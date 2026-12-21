# ramp_probe.py — test "what if the best lap did X at the ramp jump" in the real game.
#
# The game is deterministic: the same buttons from the same start give the same lap. So we can
# take the saved best lap (runs/<run>/best_run.json), change a few buttons around the big
# downhill ramp jump (e.g. lift the gas, tap the brake, steady the steering, lean to one side),
# replay it, and see what the clock says. The buttons AFTER the change are replayed unchanged
# ("open loop"), so a change that moves the landing may also wreck the rest of the lap; that
# is part of the answer, but it means a loss here does not prove the idea is bad, and a win is
# a human-edited lap (a demo), not something the bot drove by itself.
#
#   .venv\Scripts\python.exe trackbot\tools\ramp_probe.py tm_A01_v3
#   .venv\Scripts\python.exe trackbot\tools\ramp_probe.py tm_A01_v3 --only lift,brake
#
# Training must be stopped first (the game takes one connection). Writes
# results/ramp_probe_<date>/probe_<time>.json and prints a table.

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
from config import BUTTON_NAMES as BUTTONS, Settings   # noqa: E402
import gamewin                                          # noqa: E402

RUNS = ROOT / "runs"


def decode(a):
    """button index -> (steer -1/0/+1, gas 0/1, brake 0/1)  (-1 = left key)"""
    brake, r = divmod(a, 6)
    gas, steer = (1, r - 0) if r < 3 else (0, r - 3)
    return steer - 1, gas, brake


def encode(steer, gas, brake):
    return brake * 6 + (0 if gas else 3) + (steer + 1)


def edit(actions, lo, hi, fn):
    """copy of actions with fn(steer, gas, brake, i) applied on steps lo..hi-1"""
    out = list(actions)
    for i in range(max(0, lo), min(len(out), hi)):
        s, g, b = decode(out[i])
        s, g, b = fn(s, g, b, i)
        out[i] = encode(s, g, b)
    return out


def run_lap(env, actions):
    """replay actions from the start; per-step log + result"""
    env.reset()
    log, info = [], {}
    # an edited lap may be a little slower and run out of buttons just before the line:
    # keep pressing plain gas (up to 2 s) so the clock still reads a finish time
    for a in list(actions) + [1] * 40:
        _, _, term, trunc, info = env.step(a)
        log.append((info["speed_kmh"], info["progress_m"], info["wheels_down"],
                    info["lateral_m"], info["travel_deg"]))
        if term or trunc:
            break
    glitch = env.input_glitches()
    return log, info, glitch


def takeoff_of(log, min_m=1600.0):
    """first step of the longest stretch with no wheel on the ground, past min_m metres"""
    best, cur, start = (0, None), 0, None
    for i, (_, m, w, _, _) in enumerate(log):
        if m >= min_m and w == 0:
            if cur == 0:
                start = i
            cur += 1
            if cur > best[0]:
                best = (cur, start)
        else:
            cur = 0
    return best[1], best[0]          # (first airborne step, steps in the air)


def summarise(log, info, T=None, air=None):
    res = {"finished": bool(info.get("finished")), "time_s": info.get("race_time_s"),
           "end_m": round(log[-1][1], 1) if log else 0.0, "end": info.get("end"), "steps": len(log)}
    t, n = takeoff_of(log)
    if t is not None:
        res.update(T=t, air_steps=n, takeoff_kmh=round(log[t][0]), takeoff_m=round(log[t][1], 1),
                   takeoff_lat=round(log[t][3], 1), takeoff_deg=round(log[t][4], 1))
        land = min(len(log) - 1, t + n)
        res.update(land_m=round(log[land][1], 1), land_kmh=round(log[land][0]),
                   land_lat=round(log[land][3], 1))
        k = min(len(log) - 1, land + 30)
        res["kmh_1_5s_after_landing"] = round(log[k][0])
    return res


def variants(base, T):
    """name -> edited actions, built around take-off step T"""
    V = {}
    V["base"] = base
    # 1. steady steering before take-off (user: "it wiggles in between and loses speed")
    def hold_majority(lo, hi):
        pos = sum(1 for i in range(lo, hi) if decode(base[i])[0] > 0)
        neg = sum(1 for i in range(lo, hi) if decode(base[i])[0] < 0)
        s = 1 if pos > neg else -1 if neg > pos else 0
        return lambda st, g, b, i: (s, g, b)
    for k in (30, 50, 70):
        V[f"steady_{k}"] = edit(base, T - k, T, hold_majority(T - k, T))
    for k in (30, 50, 70):
        V[f"straight_{k}"] = edit(base, T - k, T, lambda s, g, b, i: (0, g, b))
    def smooth(lo, hi, w=9):
        # each step takes the majority direction of the w steps around it (kills 1-step flips)
        sm = {}
        for i in range(lo, hi):
            tot = sum(decode(base[j])[0] for j in range(max(0, i - w // 2), min(len(base), i + w // 2 + 1)))
            sm[i] = 1 if tot > 1 else -1 if tot < -1 else 0
        return lambda st, g, b, i: (sm[i], g, b)
    for k in (50, 70):
        V[f"smooth9_{k}"] = edit(base, T - k, T, smooth(T - k, T))
    # 2. lift the gas (coast) for k steps ending `off` steps before take-off
    for k in (1, 2, 4, 8):
        for off in (0, 6, 12):
            V[f"lift_k{k}_off{off}"] = edit(base, T - off - k, T - off, lambda s, g, b, i: (s, 0, b))
    # 3. brake tap
    for k in (1, 2, 4):
        for off in (0, 6):
            V[f"brake_k{k}_off{off}"] = edit(base, T - off - k, T - off, lambda s, g, b, i: (s, 0, 1))
    # 4. lean to a side for the last steps before take-off (-1 = left key, +1 = right key)
    for k in (3, 6, 10):
        V[f"left_k{k}"] = edit(base, T - k, T, lambda s, g, b, i: (-1, g, b))
        V[f"right_k{k}"] = edit(base, T - k, T, lambda s, g, b, i: (1, g, b))
    return V


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--speed", type=float, default=1.8)
    p.add_argument("--only", default="", help="comma list of name prefixes, e.g. lift,brake")
    p.add_argument("--port", type=int, default=None)
    a = p.parse_args(argv)

    best_file = RUNS / a.run / "best_run.json"
    best = json.loads(best_file.read_text(encoding="utf-8"))
    status = json.loads((best_file.parent / "status.json").read_text(encoding="utf-8"))
    cfg = status.get("config", {})
    port = a.port or cfg.get("port") or 8478
    base = list(best["actions"])

    from envs.tm_env import TrackmaniaEnv
    settings = Settings()
    settings.techniques = bool(cfg.get("techniques", False))
    settings.vision3d = bool(cfg.get("vision3d", False))
    settings.time_limit_s = max(cfg.get("time_limit_s", 60), best["race_time_s"] + 5)
    hwnd, _ = gamewin.find()
    if hwnd is None:
        sys.exit("The Trackmania window was not found.")
    gamewin.wake_quietly(hwnd)                       # un-minimise, but stay behind your windows
    env = TrackmaniaEnv(settings, line_path=best.get("line") or cfg.get("line"),
                        game_speed=a.speed, port=port)
    out_dir = ROOT / "results" / f"ramp_probe_{datetime.now():%Y-%m-%d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"probe_{datetime.now():%H%M%S}.json"
    rows = {}
    try:
        env.reset()                                  # throwaway reset, as replay_best.py does
        log, info, glitch = run_lap(env, base)
        r = summarise(log, info)
        r["glitch_ticks"] = glitch
        rows["base"] = r
        T = r.get("T")
        print(f"base: {r}  (saved lap said {best['race_time_s']})")
        if T is None or not r["finished"]:
            sys.exit("The base replay did not finish or no take-off was found: not probing.")
        # a short speed profile around the take-off, for the record
        print("steps before take-off (speed km/h, steer, gas):")
        print("  " + " ".join(f"{log[i][0]:.0f}" for i in range(T - 70, T + 1, 5)))
        print("  steer:", "".join("<" if decode(base[i])[0] < 0 else ">" if decode(base[i])[0] > 0 else "-"
                                 for i in range(T - 70, T + 1)))
        want = [w for w in a.only.split(",") if w]
        for name, acts in variants(base, T).items():
            if name == "base" or (want and not any(name.startswith(w) for w in want)):
                continue
            t0 = time.time()
            log, info, glitch = run_lap(env, acts)
            r = summarise(log, info)
            r["glitch_ticks"] = glitch
            rows[name] = r
            res = f"{r['time_s']:.2f}s" if r["finished"] else f"ended {r['end_m']:.0f} m ({r['end']})"
            print(f"{name:18s} {res:20s} takeoff {r.get('takeoff_kmh')} km/h lat {r.get('takeoff_lat')} "
                  f"deg {r.get('takeoff_deg')} air {r.get('air_steps')} land {r.get('land_m')} m "
                  f"land {r.get('land_kmh')} km/h (+1.5s {r.get('kmh_1_5s_after_landing')}) "
                  f"glitch {glitch} ({time.time() - t0:.0f}s)", flush=True)
            out.write_text(json.dumps({"base_time": best["race_time_s"], "rows": rows}, indent=1),
                           encoding="utf-8")
        out.write_text(json.dumps({"base_time": best["race_time_s"], "rows": rows,
                                   "base_actions": base}, indent=1), encoding="utf-8")
        print(f"saved {out}")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        env.close()


if __name__ == "__main__":
    main()
