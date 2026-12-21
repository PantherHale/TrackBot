# build_lap_demos.py — turn the saved speedslide laps into extra lessons for the brain.
#
# train.py saves every clean finished lap with >= 0.8 s of speedslide as buttons only
# (runs/<run>/laps/*.json). The brain's best-lap lesson needs what the bot SAW at every moment,
# so this tool replays the chosen laps in the real game (the game is deterministic: the same
# buttons from the start give the same lap), keeps (what it saw, button, reward) at every step,
# checks the replay really reproduced the lap (same finish time, no dropped buttons), works out
# the reward really collected from each moment to the finish, and writes
#   runs/<run>/extra_demos.npz      (states, actions, returns, lap_time, lap_len)
# train.py reads that file at start and adds those moments to the best-lap lesson
# (the large-margin lesson: the lap's button must score above the others at those moments).
#
#   .venv\Scripts\python.exe trackbot\tools\build_lap_demos.py tm_A01_v3 --n 5 --min-ss 1.0
#
# Training must be stopped (one connection to the game). Never changes the brain or the laps.

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
from config import Settings      # noqa: E402
import gamewin                    # noqa: E402


def pick_laps(folder, n, min_ss, max_time):
    laps = []
    for f in sorted(folder.glob("lap_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("finished") and d.get("speedslide_s", 0) >= min_ss and d["race_time_s"] <= max_time:
            laps.append((d["race_time_s"], f, d))
    laps.sort(key=lambda x: x[0])
    return laps


def lessons(moments, gamma):
    """same as train.demo_lessons: G_t = r_t + gamma * G_t+1, worked out backwards"""
    g, out = 0.0, []
    for obs, action, reward in reversed(moments):
        g = reward + gamma * g
        out.append(g)
    return out[::-1]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--n", type=int, default=5, help="how many laps to keep")
    p.add_argument("--min-ss", type=float, default=1.0, help="at least this many seconds of speedslide")
    p.add_argument("--max-time", type=float, default=25.0, help="only laps at least this fast")
    p.add_argument("--speed", type=float, default=1.0)
    a = p.parse_args(argv)

    run = ROOT / "runs" / a.run
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") == "training":
        sys.exit("Training is running: stop it first (one connection to the game).")
    cfg = status["config"]
    settings = Settings()
    settings.techniques = bool(cfg.get("techniques", False))
    settings.vision3d = bool(cfg.get("vision3d", False))
    settings.time_limit_s = 40.0
    gamma = float(cfg.get("gamma", 0.99))
    cands = pick_laps(run / "laps", a.n, a.min_ss, a.max_time)
    if not cands:
        sys.exit("No saved lap matches.")
    print("candidates (fastest first):", [(t, f.name) for t, f, _ in cands[:a.n + 5]], flush=True)

    hwnd, _ = gamewin.find()
    if hwnd is None:
        sys.exit("The Trackmania window was not found.")
    gamewin.wake_quietly(hwnd)
    from envs.tm_env import TrackmaniaEnv
    env = TrackmaniaEnv(settings, line_path=cfg.get("line"), game_speed=a.speed, port=cfg.get("port") or 8478)
    S, A, G, T, L = [], [], [], [], []
    try:
        env.reset()                                               # throwaway reset
        for t_saved, f, d in cands:
            if len(L) >= a.n:
                break
            obs, _ = env.reset()
            moments, info = [], {}
            for act in d["actions"]:
                nxt, r, term, trunc, info = env.step(int(act))
                moments.append((np.array(obs, dtype=np.float32), int(act), float(r)))
                obs = nxt
                if term or trunc:
                    break
            glitch = env.input_glitches()
            same = bool(info.get("finished")) and abs(info["race_time_s"] - t_saved) < 0.03
            print(f"{f.name}: saved {t_saved:.2f} s, replay {info.get('race_time_s')} s, "
                  f"glitch {glitch} -> {'KEEP' if same and not glitch else 'skip'}", flush=True)
            if not (same and not glitch):
                continue
            g = lessons(moments, gamma)
            S += [m[0] for m in moments]; A += [m[1] for m in moments]; G += g
            T.append(t_saved); L.append(len(moments))
    finally:
        env.close()
    if not L:
        sys.exit("No lap replayed cleanly: nothing written.")
    out = run / "extra_demos.npz"
    tmp = run / "extra_demos.tmp.npz"
    np.savez(tmp, states=np.asarray(S, dtype=np.float32), actions=np.asarray(A, dtype=np.int64),
             returns=np.asarray(G, dtype=np.float32), lap_time=np.asarray(T, dtype=np.float64),
             lap_len=np.asarray(L, dtype=np.int64))
    os.replace(tmp, out)
    print(f"wrote {out}: {len(L)} laps {T}, {len(A)} moments")


if __name__ == "__main__":
    main()
