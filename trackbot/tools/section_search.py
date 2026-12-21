# section_search.py — "is there a faster way through THIS part of the lap?" asked in the real game.
#
# The game is deterministic and can save/restore its whole state. So we drive the best lap up to
# the start of a section, save that moment, and then try many changed button sequences for the
# section, each time going back to the saved moment. After the section the trained brain drives on
# (greedy, no random buttons) to a judge point, and we score where the car is then:
#
#     predicted finish = race time at the judge point + speed_weight * (ref_kmh - speed there)
#
# (1 km/h more at 30 % of A01 is worth ~20 ms at the finish: fitted on 353 laps of the diary,
#  2026-12-14.) --judge 1 judges at the finish line itself (score = the real finish time; best for
# sections near the end). A change is kept when it beats the best so far (hill climbing). At the end
# the best --top DIFFERENT windows of all tries are driven to the finish for real (a good score at
# 30 % does not always survive: 2 of 4 went wrong later on 2026-12-14), and the fastest full lap is
# replayed from the start line to prove it (same buttons from the start -> same lap, and the game's
# own input record must match what we pressed).
#
#   .venv\Scripts\python.exe trackbot\tools\section_search.py tm_A01_v3 --lap <lap json>
#                            --from 140 --to 200 --judge 0.30 --iters 300
#
# Training must be stopped (one connection to the game). Reads the brain only; never changes it,
# the laps or the run. Writes results/section_search_<date>/search_<time>.json.
# A lap found here is a SEARCH-made lap. It only counts as the bot's own once the brain has learned
# it and drives it by itself in training.

import argparse
import dataclasses
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))

N_BUTTONS = 12


def decode(a):
    """button number -> (steer -1/0/1, gas 0/1, brake 0/1); same order as config.ACTIONS_PRO"""
    brake, rest = divmod(int(a), 6)
    gas = 1 if rest < 3 else 0
    steer = rest % 3 - 1
    return steer, gas, brake


def encode(steer, gas, brake):
    return brake * 6 + (0 if gas else 3) + (steer + 1)


def mutate(window, rng, max_points=3):
    """A changed copy of `window` (list of button numbers): one of four kinds of change.
    point  - 1..max_points steps get another steering key (or gas/brake toggled)
    shift  - a key change moves one step earlier or later (timing)
    hold   - a short run of steps holds one steering key with the gas on
    swap   - two neighbouring different steps swap places"""
    w = list(window)
    n = len(w)
    kind = rng.choice(("point", "point", "shift", "hold", "swap"))
    if kind == "point":
        for _ in range(rng.randint(1, max_points)):
            i = rng.randrange(n)
            s, g, b = decode(w[i])
            r = rng.random()
            if r < 0.7:
                s = rng.choice([x for x in (-1, 0, 1) if x != s])
            elif r < 0.85:
                g = 1 - g
            else:
                b = 1 - b
            w[i] = encode(s, g, b)
    elif kind == "shift":
        edges = [i for i in range(1, n) if w[i] != w[i - 1]]
        if edges:
            i = rng.choice(edges)
            if rng.random() < 0.5:
                w[i - 1] = w[i]          # the change comes one step earlier
            else:
                w[i] = w[i - 1]          # ... or one step later
    elif kind == "hold":
        i = rng.randrange(n)
        k = rng.randint(2, 6)
        s = rng.choice((-1, 0, 1))
        for j in range(i, min(n, i + k)):
            w[j] = encode(s, 1, 0)
    else:
        pairs = [i for i in range(n - 1) if w[i] != w[i + 1]]
        if pairs:
            i = rng.choice(pairs)
            w[i], w[i + 1] = w[i + 1], w[i]
    return w


def crossing_time(steps_before, p_prev, p_now, target):
    """Race time (s) at which progress `target` was passed between two 50 ms steps."""
    frac = 0.0 if p_now <= p_prev else (target - p_prev) / (p_now - p_prev)
    return (steps_before + min(max(frac, 0.0), 1.0)) * 0.05


def predicted_finish(t_judge, kmh_judge, ref_kmh, speed_weight):
    """time at the judge point, corrected for speed there (faster = sooner finish later on)"""
    return t_judge + speed_weight * (ref_kmh - kmh_judge)


class Searcher:
    """Plays windows of buttons from a saved moment and scores them (needs a real env + brain)."""

    def __init__(self, env, act, start_snap, judge_m, line_len, ref_kmh, speed_weight, max_dev=20.0):
        self.env, self.act = env, act
        self.snap, self.judge_m = start_snap, judge_m
        self.ref_kmh, self.w = ref_kmh, speed_weight
        self.line_len = line_len
        self.evals = 0
        # Off the course: progress is measured ALONG the line, so a car flying off the side
        # still "progresses" (real case: 40-68 m off the course, faster at the 99% point).
        # Once the base path is recorded (record_path), a try more than max_dev metres to the
        # side of where the base lap was, at the same distance along the line, is thrown out.
        self.max_dev = max_dev
        self.ref_path = None                   # (progress m, lateral m) arrays of the base lap

    def _off_path(self, info):
        if self.ref_path is None or info.get("lateral_m") is None:
            return False
        ref_lat = float(np.interp(info["progress_m"], *self.ref_path))
        return abs(info["lateral_m"] - ref_lat) > self.max_dev

    def drive(self, window, to_finish=False, record=False, record_path=False):
        """Window buttons from the saved moment, then the brain. Returns a dict with the score
        (predicted finish, s), time and speed at the judge point, and the finish time if driven
        to the end. None when the run ends badly (stuck, fell, out of time, off the base path)
        first. judge_m None = judge at the finish line itself: the score is the real finish time.
        record_path: this run is the base: remember its path for the off-the-course check."""
        env = self.env
        obs, info = env.reset(start=self.snap)
        self.evals += 1
        p_prev, steps = info["progress_m"], env.steps
        out, buttons = {}, []
        path = [(info["progress_m"], info.get("lateral_m") or 0.0)] if record_path else None
        at_finish = self.judge_m is None
        i = 0
        while True:
            a = window[i] if i < len(window) else int(self.act(obs))
            i += 1
            buttons.append(a)
            obs, _, term, trunc, info = env.step(a)
            p_now = info["progress_m"]
            if path is not None:
                path.append((p_now, info.get("lateral_m") or 0.0))
            elif self._off_path(info):
                return None
            if not at_finish and "t_judge" not in out and p_now >= self.judge_m:
                out["t_judge"] = crossing_time(env.steps - 1, p_prev, p_now, self.judge_m)
                out["kmh_judge"] = info["speed_kmh"]
                out["score"] = predicted_finish(out["t_judge"], out["kmh_judge"], self.ref_kmh, self.w)
                if not to_finish:
                    break
            p_prev = p_now
            if term or trunc:
                if info.get("finished"):
                    out["finish_s"] = info["race_time_s"]
                    if at_finish:
                        out["t_judge"] = out["score"] = info["race_time_s"]
                        out["kmh_judge"] = info["speed_kmh"]
                elif "t_judge" not in out or to_finish:
                    return None
                break
        if record:
            out["buttons"] = buttons
        if path is not None:                  # progress must rise for interp: keep the first of each
            path.sort(key=lambda p: p[0])
            xs, ys = [], []
            for s, lat in path:
                if not xs or s > xs[-1]:
                    xs.append(s)
                    ys.append(lat)
            self.ref_path = (np.asarray(xs), np.asarray(ys))
        return out


def main(argv=None):
    import numpy as np
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from agent import DQNAgent               # noqa: E402
    from config import Settings, shape_for   # noqa: E402
    import gamewin                           # noqa: E402

    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--lap", required=True, help="a lap json with 'actions' (runs/<run>/laps/...)")
    p.add_argument("--lap-key", default="actions", help="where the buttons are in that json, e.g. best.actions")
    p.add_argument("--from", dest="k0", type=int, required=True, help="first step of the section")
    p.add_argument("--to", dest="k1", type=int, required=True, help="step after the section")
    p.add_argument("--judge", type=float, default=0.30,
                   help="judge point, fraction of the line; 1 = the finish line (score = real finish time)")
    p.add_argument("--speed-weight", type=float, default=0.020, help="s per km/h at the judge point")
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--top", type=int, default=10, help="best different windows driven to the finish at the end")
    p.add_argument("--speed", type=float, default=1.5, help="game speed")
    p.add_argument("--ckpt", default="last.pt")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-dev", type=float, default=20.0,
                   help="a try more than this many metres to the side of the base lap's path is "
                        "thrown out (off the course)")
    p.add_argument("--tail", choices=("brain", "base"), default="brain",
                   help="after the window, during the search: the brain drives, or the base lap's own "
                        "later buttons are replayed (use 'base' when the brain drives that part worse)")
    a = p.parse_args(argv)

    run = ROOT / "runs" / a.run
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") == "training":
        sys.exit("Training is running: stop it first (one connection to the game).")
    cfg = status["config"]
    names = {f.name for f in dataclasses.fields(Settings)}
    settings = Settings(**{k: v for k, v in cfg.items() if k in names})
    settings.time_limit_s = max(cfg.get("time_limit_s", 33), 33)
    n_in = shape_for(settings)[0]
    agent = DQNAgent.from_settings(settings, n_in, N_BUTTONS)
    agent.load(run / a.ckpt)
    torch.set_grad_enabled(False)
    torch.set_num_threads(1)          # one small situation at a time: 1 thread is ~3x faster (measured)
    lap = json.loads(Path(a.lap).read_text(encoding="utf-8"))
    found = lap
    for part in a.lap_key.split("."):
        found = found[part]
    base = [int(x) for x in found]
    lap_time = lap.get("race_time_s") or (lap.get("best") or {}).get("finish_s")
    if not 0 < a.k0 < a.k1 <= len(base):
        sys.exit(f"--from/--to must be inside the lap (1..{len(base)})")

    hwnd, _ = gamewin.find()
    if hwnd is None:
        sys.exit("The Trackmania window was not found.")
    gamewin.show_without_focus(hwnd)          # visible (screen sharing), no focus taken
    from envs.tm_env import TrackmaniaEnv
    env = TrackmaniaEnv(settings, line_path=cfg.get("line"), game_speed=a.speed, port=cfg.get("port") or 8478)
    out_dir = ROOT / "results" / f"section_search_{datetime.now():%Y-%m-%d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"search_{datetime.now():%H%M%S}.json"
    # Stopping early: create this file. Never kill the process: a killed search leaves the car
    # driving with nobody connected, it crosses the line and the game waits on its end screen.
    stop_file = out_dir / "STOP"
    if stop_file.exists():
        stop_file.unlink()                   # an old request, from an earlier search
    print(f"to stop early: create {stop_file}", flush=True)
    res = {"lap": str(a.lap), "lap_key": a.lap_key, "lap_time": lap_time, "from": a.k0, "to": a.k1,
           "judge": a.judge, "speed_weight": a.speed_weight, "ckpt": a.ckpt, "game_speed": a.speed}
    rng = random.Random(a.seed)
    act = lambda obs: agent.act(obs, greedy=True)              # noqa: E731
    try:
        env.reset()                                            # throwaway reset
        # 1. the base lap, open loop from the start line: proves it replays, and saves the moment
        obs, info = env.reset()
        snap = None
        for i, b in enumerate(base):
            if i == a.k0:
                snap = env.snapshot()
            obs, _, term, trunc, info = env.step(b)
            if term or trunc:
                break
        res["base_replay"] = {"finish_s": info.get("race_time_s") if info.get("finished") else None,
                              "glitch_ticks": env.input_glitches()}
        print("base lap replayed from the start:", res["base_replay"], flush=True)
        line_len = env.line.length
        judge_m = None if a.judge >= 1.0 else a.judge * line_len
        searcher = Searcher(env, act, snap, judge_m, line_len, ref_kmh=0.0, speed_weight=a.speed_weight,
                            max_dev=a.max_dev)
        # 2. reference: the base window, then the brain (or the base lap's own later buttons)
        window0 = base[a.k0:a.k1]
        tail = base[a.k1:] if a.tail == "base" else []
        res["tail"] = a.tail
        ref = searcher.drive(window0 + tail, to_finish=True, record_path=True)   # also: the base path
        if ref is None:
            sys.exit("the base window + brain did not finish: pick another section")
        if "t_judge" not in ref:
            sys.exit("the car finished before the judge point: use a smaller --judge")
        searcher.ref_kmh = ref["kmh_judge"]
        ref["score"] = ref["t_judge"]
        res["reference"] = ref
        ref_tail = searcher.drive(base[a.k0:], to_finish=True)       # the base lap itself, from the moment
        ref["finish_base_tail_s"] = ref_tail.get("finish_s") if ref_tail else None
        print(f"reference: judge {ref['t_judge']:.3f} s at {ref['kmh_judge']:.1f} km/h, "
              f"finish {ref.get('finish_s')} s (after the window: {a.tail}), {ref['finish_base_tail_s']} s "
              f"with the base lap's own buttons", flush=True)
        # 3. hill climbing on the window
        best_w, best_s = window0, ref["score"]
        tried, kept = [], [(best_s, window0)]
        pool = {}                                  # every window that scored: window -> score
        t0 = time.time()
        stopped = False
        for it in range(1, a.iters + 1):
            if stop_file.exists():
                stopped = True
                print(f"  stop file found after {it - 1} tries: ending early", flush=True)
                break
            cand = mutate(best_w, rng)
            if cand == best_w:
                continue
            r = searcher.drive(cand + tail)
            s = r["score"] if r else None
            tried.append(s)
            if s is not None:
                pool[tuple(cand)] = s
            if s is not None and s < best_s - 1e-4:
                best_w, best_s = cand, s
                kept.append((s, cand))
                print(f"  iter {it}: better {s:.3f} (judge {r['t_judge']:.3f} s, {r['kmh_judge']:.1f} km/h)"
                      f"  [{time.time() - t0:.0f}s]", flush=True)
            elif it % 25 == 0:
                print(f"  iter {it}: best still {best_s:.3f}  [{time.time() - t0:.0f}s]", flush=True)
        res["iters"] = len(tried)
        res["failed"] = sum(1 for s in tried if s is None)
        res["top_windows"] = [{"score": round(s, 4), "window": list(w)}
                              for w, s in sorted(pool.items(), key=lambda kv: kv[1])[: a.top]]
        if stopped:
            res["stopped_early"] = True
            return                           # (finally: save + close, the car goes back to the start)
        # 4. drive the best few DIFFERENT windows (from every try, not only the kept chain) to the finish,
        #    two ways: the base lap's own later buttons (open loop), and the brain. Keep the faster.
        finals = []
        for w, s in sorted(pool.items(), key=lambda kv: kv[1])[: a.top]:
            w = list(w)
            got = []
            for tail_name, plan in (("base tail", w + base[a.k1:]), ("brain", w)):
                r = searcher.drive(plan, to_finish=True, record=True)
                if r and r.get("finish_s"):
                    got.append((r["finish_s"], tail_name, base[:a.k0] + r["buttons"]))
            if got:
                fin, tail_name, full = min(got)
                finals.append({"score": round(s, 4), "finish_s": fin, "tail": tail_name, "window": w,
                               "actions": full, "both": {name: t for t, name, _ in got}})
                print(f"  window scored {s:.3f} -> finish {fin:.2f} s ({tail_name}; "
                      + ", ".join(f"{name} {t:.2f}" for t, name, _ in got) + ")", flush=True)
        res["finals"] = finals
        # 5. replay the fastest one from the start line, open loop, and check the game's input record
        if finals:
            best = min(finals, key=lambda f: f["finish_s"])
            obs, info = env.reset()
            for b in best["actions"]:
                obs, _, term, trunc, info = env.step(b)
                if term or trunc:
                    break
            best["replay_finish_s"] = info.get("race_time_s") if info.get("finished") else None
            best["replay_glitch_ticks"] = env.input_glitches()
            res["best"] = best
            print(f"BEST: {best['finish_s']:.2f} s; replayed from the start line: {best['replay_finish_s']} s, "
                  f"input glitches {best['replay_glitch_ticks']}  (reference {ref.get('finish_s')} s)", flush=True)
        res["evals"] = searcher.evals
        res["seconds"] = round(time.time() - t0)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("saved", out)
        env.close()


if __name__ == "__main__":
    main()
