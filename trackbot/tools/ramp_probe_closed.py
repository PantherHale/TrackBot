# ramp_probe_closed.py — the CLOSED-LOOP version of ramp_probe.py.
#
# ramp_probe.py replays the saved buttons with an edit, so everything after the edit is blind
# ("open loop"): a changed landing wrecks the rest. Here the trained brain drives the WHOLE lap
# (greedy, like an exam) and we only override a few of its buttons near the big jump; after the
# override the brain reacts to the new situation by itself. That answers "is there a faster way
# through the jump that the brain could drive?", which the open-loop probe could not.
#
#   .venv\Scripts\python.exe trackbot\tools\ramp_probe_closed.py tm_A01_v3
#   .venv\Scripts\python.exe trackbot\tools\ramp_probe_closed.py tm_A01_v3 --only lift,hold
#
# Needs the training STOPPED (one connection to the game) and last.pt saved. Reads the brain
# only; changes nothing in the run. Writes results/ramp_probe_<date>/closed_<time>.json.
#
# Variants (T = the brain's own take-off step, found from its un-edited lap):
#   lift_k_off : gas off for k steps ending `off` steps before take-off
#   brake_k_off: brake (gas off) for k steps
#   hold_m     : steering may change at most every m steps in the 60 steps before take-off
#                (tests "it wiggles and loses speed")
#   left_k / right_k : push the steering left/right for the last k steps before take-off

import argparse
import dataclasses
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import DQNAgent               # noqa: E402
from config import Settings              # noqa: E402
import gamewin                           # noqa: E402
from ramp_probe import decode, encode, summarise, takeoff_of   # noqa: E402

N_IN, N_ACT = 48, 12


def make_policy_lap(env, agent, override=None):
    """One lap driven by the brain; override(step, action, last_applied) -> action may edit it."""
    obs, info = env.reset()
    log, last, done, step = [], 1, False, 0
    while not done:
        a = agent.act(obs, greedy=True)
        if override is not None:
            a = override(step, a, last)
        last = a
        obs, _, term, trunc, info = env.step(a)
        log.append((info["speed_kmh"], info["progress_m"], info["wheels_down"],
                    info["lateral_m"], info["travel_deg"]))
        step += 1
        done = term or trunc
    return log, info, env.input_glitches()


def variants(T):
    V = {"base": None}

    def window(lo, hi, fn):
        def ov(step, a, last):
            if lo <= step < hi:
                s, g, b = decode(a)
                s, g, b = fn(s, g, b)
                return encode(s, g, b)
            return a
        return ov
    for k in (1, 2, 3, 4, 6):
        for off in (0, 10, 20, 30):
            V[f"lift_k{k}_off{off}"] = window(T - off - k, T - off, lambda s, g, b: (s, 0, b))
    for k in (1, 2, 3):
        for off in (0, 10):
            V[f"brake_k{k}_off{off}"] = window(T - off - k, T - off, lambda s, g, b: (s, 0, 1))
    for m in (2, 3, 4):
        state = {"since": 99}

        def make(m):
            st = {"since": 99}

            def ov(step, a, last):
                if not (T - 60 <= step < T):
                    return a
                s, g, b = decode(a)
                ls = decode(last)[0]
                if s != ls and st["since"] < m:
                    st["since"] += 1
                    return encode(ls, g, b)
                st["since"] = 0 if s != ls else st["since"] + 1
                return a
            return ov
        V[f"hold_m{m}"] = make(m)
    for k in (2, 4):
        V[f"left_k{k}"] = window(T - k, T, lambda s, g, b: (-1, g, b))
        V[f"right_k{k}"] = window(T - k, T, lambda s, g, b: (1, g, b))
    return V


def variants_launch():
    """edits in the first seconds: the start dither (steps 8-26) and the 100 km/h gear change"""
    V = {"base": None}

    def window(lo, hi, fn):
        def ov(step, a, last):
            if lo <= step < hi:
                s, g, b = decode(a)
                s, g, b = fn(s, g, b)
                return encode(s, g, b)
            return a
        return ov
    for k in (10, 20, 30, 40, 60):
        V[f"straight_{k}"] = window(0, k, lambda s, g, b: (0, 1, 0))
    for st in (30, 33, 35, 37, 40):
        for k in (1, 2):
            V[f"lift_s{st}_k{k}"] = window(st, st + k, lambda s, g, b: (s, 0, b))
    for st in (33, 35):
        V[f"brake_s{st}_k1"] = window(st, st + 1, lambda s, g, b: (s, 0, 1))
    return V


def variants_nobrake():
    """take away the few brake / no-gas moments of the best lap (steps 150-153, 170, 225, 384-385)"""
    V = {"base": None}

    def window(lo, hi):
        def ov(step, a, last):
            if lo <= step < hi:
                s, g, b = decode(a)
                return encode(s, 1, 0)
            return a
        return ov
    V["nobrake_148_156"] = window(148, 156)
    V["nobrake_169_172"] = window(169, 172)
    V["nobrake_224_227"] = window(224, 227)
    V["nobrake_382_388"] = window(382, 388)
    V["nobrake_383_387_late"] = window(383, 387)
    V["nobrake_all"] = window(0, 480)
    V["gas_380_400"] = window(380, 400)
    return V


def variants_side(T):
    """steer toward one side for k steps ending `off` steps before take-off (-1 = left key)"""
    V = {"base": None}

    def window(lo, hi, side):
        def ov(step, a, last):
            if lo <= step < hi:
                s, g, b = decode(a)
                return encode(side, g, b)
            return a
        return ov
    for k in (3, 6, 10, 15):
        for off in (5, 15, 30, 45):
            V[f"L_k{k}_off{off}"] = window(T - off - k, T - off, -1)
    for k in (3, 6):
        for off in (15, 30):
            V[f"R_k{k}_off{off}"] = window(T - off - k, T - off, 1)
    return V


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--speed", type=float, default=1.8)
    p.add_argument("--only", default="")
    p.add_argument("--ckpt", default="last.pt")
    p.add_argument("--side", action="store_true", help="probe leaning left/right before the jump")
    p.add_argument("--nobrake", action="store_true", help="probe removing the brake taps / lifts of the lap")
    p.add_argument("--launch", action="store_true", help="probe the start (first seconds) instead of the jump")
    p.add_argument("--repeat-base", type=int, default=2, help="un-edited laps first (checks it is deterministic)")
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
    out_dir = ROOT / "results" / f"ramp_probe_{datetime.now():%Y-%m-%d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{'launch' if a.launch else 'nobrake' if a.nobrake else 'side' if a.side else 'closed'}_{datetime.now():%H%M%S}.json"
    rows = {}
    try:
        env.reset()                                   # throwaway reset (as in replay_best.py)
        base = None
        for i in range(a.repeat_base):
            log, info, gl = make_policy_lap(env, agent)
            r = summarise(log, info); r["glitch_ticks"] = gl
            print(f"base lap {i + 1}: {r}", flush=True)
            base = base or r
            rows[f"base{i + 1}"] = r
        if not base.get("finished") or base.get("T") is None:
            sys.exit("The un-edited brain lap did not finish / no take-off found: not probing.")
        T = base["T"]
        want = [w for w in a.only.split(",") if w]
        for name, ov in (variants_launch() if a.launch else variants_nobrake() if a.nobrake else variants_side(T) if a.side else variants(T)).items():
            if name == "base" or (want and not any(name.startswith(w) for w in want)):
                continue
            t0 = time.time()
            log, info, gl = make_policy_lap(env, agent, ov)
            r = summarise(log, info); r["glitch_ticks"] = gl
            rows[name] = r
            res = f"{r['time_s']:.2f}s" if r["finished"] else f"ended {r['end_m']:.0f} m ({r['end']})"
            print(f"{name:16s} {res:18s} takeoff {r.get('takeoff_kmh')} km/h air {r.get('air_steps')} "
                  f"land {r.get('land_m')} m {r.get('land_kmh')} km/h glitch {gl} ({time.time() - t0:.0f}s)",
                  flush=True)
            out.write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
        print(f"saved {out}")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        env.close()


if __name__ == "__main__":
    main()
