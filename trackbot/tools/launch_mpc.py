# launch_mpc.py — "is there a faster launch?" asked in the real game by lookahead search.
#
# The game is deterministic and can save/restore its whole state, so from any moment we can try
# several button plans for the next 0.3 s, look at how far the car got, go back, and play the
# best one (receding-horizon search, a.k.a. model-predictive control). Doing that for the first
# N steps of the lap (gas always on, steering L/N/R) gives the best launch this search can find.
# Then the trained brain takes over from there and drives the rest, to see if the WHOLE lap beats
# the brain's own ~24.53-24.57.  (The ramp splice taught us the hand-over matters, so we try
# several hand-over points.)
#
#   .venv\Scripts\python.exe trackbot\tools\launch_mpc.py tm_A01_v3 --handover 80,120,200
#
# Training must be stopped. Reads the brain only. Writes results/launch_mpc_<date>/mpc_<time>.json.
# A lap that wins here is a search-made lap (a demo), NOT one the bot drove by itself.

import argparse
import dataclasses
import itertools
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import DQNAgent               # noqa: E402
from config import Settings              # noqa: E402
import gamewin                           # noqa: E402
from ramp_probe import encode            # noqa: E402
from ramp_probe_closed import N_IN, N_ACT   # noqa: E402

STEERS = (-1, 0, 1)                      # -1 = left key


def plan_score(env, snap, plan):
    """play `plan` (list of buttons) from `snap`; return (progress metres, kmh, ended badly?)"""
    env.reset(start=snap)
    info = {}
    for a in plan:
        _, _, term, trunc, info = env.step(a)
        if term or trunc:
            return info.get("progress_m", 0.0), info.get("speed_kmh", 0.0), not info.get("finished")
    return info["progress_m"], info["speed_kmh"], False


def search(env, n_steps, seg=3, log_every=10):
    """greedy receding-horizon search: 9 plans (steer a for `seg` steps, then steer b for `seg`),
    keep the one that got furthest after 2*seg steps, play its first `seg` steps for real"""
    env.reset()
    snap = env.snapshot()
    actions, snaps = [], {0: snap}
    t0 = time.time()
    while len(actions) < n_steps:
        best = None
        for a, b in itertools.product(STEERS, STEERS):
            plan = [encode(a, 1, 0)] * seg + [encode(b, 1, 0)] * seg
            prog, kmh, bad = plan_score(env, snap, plan)
            if bad:
                continue
            key = (round(prog, 2), -abs(a) - abs(b))            # further wins; tie -> straighter
            if best is None or key > best[0]:
                best = (key, a, b)
        a = best[1] if best else 0
        env.reset(start=snap)
        for _ in range(seg):
            env.step(encode(a, 1, 0))
        snap = env.snapshot()
        actions += [encode(a, 1, 0)] * seg
        snaps[len(actions)] = snap
        if (len(actions) // seg) % log_every == 0:
            print(f"  step {len(actions)}: progress {best[0][0] if best else '?'} m  ({time.time() - t0:.0f}s)", flush=True)
    return actions, snaps


def replay_open_loop(env, actions):
    """from the start line, with the game's own button check; time to pass 500 m and the speed there"""
    env.reset()
    t500 = None
    for i, a in enumerate(actions):
        _, _, term, trunc, info = env.step(a)
        if t500 is None and info["progress_m"] >= 500.0:
            t500 = (i + 1) * 0.05
        if term or trunc:
            break
    return {"steps": len(actions), "t_500m_s": t500, "progress_m": round(info["progress_m"], 1),
            "kmh": round(info["speed_kmh"]), "glitch_ticks": env.input_glitches()}


def brain_from(env, agent, snap):
    obs, info = env.reset(start=snap)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(agent.act(obs, greedy=True))
        done = term or trunc
    return (info["race_time_s"] if info.get("finished") else None), info.get("end"), round(info["progress_m"])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--speed", type=float, default=1.5)
    p.add_argument("--ckpt", default="last.pt")
    p.add_argument("--n", type=int, default=201, help="steps to search (50 ms each): 201 = first ~10 s")
    p.add_argument("--handover", default="75,120,201", help="steps after which the brain takes over")
    a = p.parse_args(argv)

    run = ROOT / "runs" / a.run
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") == "training":
        sys.exit("Training is running: stop it first (one connection to the game).")
    cfg = status["config"]
    names = {f.name for f in dataclasses.fields(Settings)}
    settings = Settings(**{k: v for k, v in cfg.items() if k in names})
    settings.time_limit_s = max(cfg.get("time_limit_s", 33), 33)
    agent = DQNAgent.from_settings(settings, N_IN, N_ACT)
    agent.load(run / a.ckpt)
    torch.set_grad_enabled(False)

    hwnd, _ = gamewin.find()
    if hwnd is None:
        sys.exit("The Trackmania window was not found.")
    gamewin.wake_quietly(hwnd)
    from envs.tm_env import TrackmaniaEnv
    env = TrackmaniaEnv(settings, line_path=cfg.get("line"), game_speed=a.speed, port=cfg.get("port") or 8478)
    out_dir = ROOT / "results" / f"launch_mpc_{datetime.now():%Y-%m-%d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"mpc_{datetime.now():%H%M%S}.json"
    res = {}
    try:
        env.reset()                                           # throwaway reset
        env.reset()
        _, _, term, trunc, info = None, None, False, False, {}
        # baseline: the brain alone, and where it is after the same steps
        obs, info = env.reset()
        done, steps = False, 0
        base_at = {}
        while not done:
            obs, _, term, trunc, info = env.step(agent.act(obs, greedy=True))
            steps += 1
            if steps in (75, 120, 201):
                base_at[steps] = (round(info["progress_m"], 1), round(info["speed_kmh"]))
            done = term or trunc
        res["brain_alone"] = {"time_s": info.get("race_time_s") if info.get("finished") else None, "at": base_at}
        print("brain alone:", res["brain_alone"], flush=True)

        print(f"searching the first {a.n} steps ...", flush=True)
        t0 = time.time()
        actions, snaps = search(env, a.n)
        print(f"search took {time.time() - t0:.0f}s", flush=True)
        res["mpc_actions"] = actions
        res["open_loop"] = replay_open_loop(env, actions)
        print("MPC launch replayed from the start line:", res["open_loop"], flush=True)
        for H in [int(x) for x in a.handover.split(",")]:
            H = min((H // 3) * 3, max(snaps))
            snap = snaps[H]
            t, end, prog = brain_from(env, agent, snap)
            res[f"H{H}"] = {"time_s": t, "end": end, "end_m": prog}
            print(f"hand over to the brain after {H} steps -> "
                  f"{'%.2f s' % t if t else 'ended ' + str(end) + ' at ' + str(prog) + ' m'}", flush=True)
            out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("saved", out)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        env.close()


if __name__ == "__main__":
    main()
