# teach_lap.py — make a faster lap (e.g. one found by section_search.py) the brain's best-lap lesson.
#
# train.py teaches the brain its best lap with the large-margin lesson: at every moment of that lap,
# the lap's button must score above the others. The lesson lives in runs/<run>/best_demo.npz
# (what the bot saw, the button, the reward, at every step) and is loaded when training resumes.
# This tool replays the given buttons from the start line in the real game, checks that the replay
# really drives the expected lap (same finish time, the game applied every button), keeps a backup
# of the old lesson in runs/<run>/keep/, and writes the new lesson in train.py's own format.
#
#   .venv\Scripts\python.exe trackbot\tools\teach_lap.py tm_A01_v3
#        --from results\section_search_2026-12-14\search_031500.json --key best.actions --expect 24.45
#
# Training must be stopped (one connection to the game). The lap only counts as the bot's own
# once the brain drives it by itself (status.json best_full_time_s is never touched here).

import argparse
import dataclasses
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))


def dig(data, key):
    """data['best']['actions'] for key 'best.actions'"""
    for part in key.split("."):
        data = data[part]
    return data


def main(argv=None):
    from config import Settings          # noqa: E402
    import gamewin                        # noqa: E402

    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--from", dest="src", required=True, help="json file holding the buttons")
    p.add_argument("--key", default="actions", help="where the button list is in that file, e.g. best.actions")
    p.add_argument("--expect", type=float, required=True, help="finish time the replay must give (s)")
    p.add_argument("--speed", type=float, default=1.5)
    a = p.parse_args(argv)

    run = ROOT / "runs" / a.run
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") == "training":
        sys.exit("Training is running: stop it first (one connection to the game).")
    cfg = status["config"]
    names = {f.name for f in dataclasses.fields(Settings)}
    settings = Settings(**{k: v for k, v in cfg.items() if k in names})
    settings.time_limit_s = max(cfg.get("time_limit_s", 33), 33)
    actions = [int(x) for x in dig(json.loads(Path(a.src).read_text(encoding="utf-8")), a.key)]

    hwnd, _ = gamewin.find()
    if hwnd is None:
        sys.exit("The Trackmania window was not found.")
    gamewin.show_without_focus(hwnd)          # visible (screen sharing), no focus taken
    from envs.tm_env import TrackmaniaEnv
    env = TrackmaniaEnv(settings, line_path=cfg.get("line"), game_speed=a.speed, port=cfg.get("port") or 8478)
    try:
        env.reset()                                            # throwaway reset
        obs, info = env.reset()
        moments = []
        for act in actions:
            nxt, r, term, trunc, info = env.step(act)
            moments.append((np.array(obs, dtype=np.float32), int(act), float(r)))
            obs = nxt
            if term or trunc:
                break
        glitch = env.input_glitches()
    finally:
        env.close()
    t = info.get("race_time_s") if info.get("finished") else None
    print(f"replay from the start line: {t} s (expected {a.expect}), input glitches {glitch}, "
          f"{len(moments)} steps", flush=True)
    if t is None or abs(t - a.expect) > 0.015 or glitch:
        sys.exit("The replay did not drive the expected lap: nothing written.")

    lesson = run / "best_demo.npz"
    keep = run / "keep"
    keep.mkdir(exist_ok=True)
    if lesson.exists():
        with np.load(lesson) as d:
            old_t = float(d["race_time"])
        backup = keep / f"best_demo_{old_t:.2f}s_{datetime.now():%Y%m%d_%H%M%S}.npz"
        shutil.copy2(lesson, backup)
        print("old lesson kept as", backup)
    tmp = run / "best_demo.tmp.npz"
    np.savez(tmp,
             states=np.asarray([m[0] for m in moments], dtype=np.float32),
             actions=np.asarray([m[1] for m in moments], dtype=np.int64),
             rewards=np.asarray([m[2] for m in moments], dtype=np.float32),
             race_time=np.float64(t), episode=np.int64(-1))     # -1: not one of the bot's own runs
    os.replace(tmp, lesson)
    print(f"wrote {lesson}: the best-lap lesson is now this {t:.2f} s lap ({len(moments)} moments)")


if __name__ == "__main__":
    main()
