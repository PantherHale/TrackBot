# replay_laps.py — replay (and film) the clean speedslide laps that train.py saves in
# runs/<run>/laps/*.json (every finished lap from the start line with >= 0.8 s of speedslide).
#
#   .venv\Scripts\python.exe trackbot\tools\replay_laps.py tm_A01_v3 --n 5 --video
#
# Training must be STOPPED first (the game takes one connection). Replays the newest N laps,
# one after the other, at --speed (default 1.0 = what you would see live). With --video each
# lap is filmed with ffmpeg to runs/<run>/videos and copied to Videos\TrackBot.
# The game is deterministic: the same buttons from the same start give the same lap, unless the
# PC is so busy that the game drops buttons (then the printed time differs from the saved one).

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
from config import Settings            # noqa: E402
import gamewin                          # noqa: E402
from replay_best import start_video, stop_video, share_copy   # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--n", type=int, default=5, help="how many of the newest laps")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--video", action="store_true")
    a = p.parse_args(argv)

    run = ROOT / "runs" / a.run
    laps = sorted((run / "laps").glob("lap_*.json"))[-a.n:]
    if not laps:
        sys.exit(f"No saved speedslide laps yet in {run / 'laps'} (they are saved while training runs).")
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") == "training":
        sys.exit("Training is running: stop it first (one connection to the game).")
    cfg = status.get("config", {})
    settings = Settings()
    settings.techniques = bool(cfg.get("techniques", False))
    settings.vision3d = bool(cfg.get("vision3d", False))
    settings.time_limit_s = 40.0
    hwnd, title = gamewin.find()
    if hwnd is None:
        sys.exit("The Trackmania window was not found.")
    gamewin.show_without_focus(hwnd)
    from envs.tm_env import TrackmaniaEnv
    env = TrackmaniaEnv(settings, line_path=laps and json.loads(laps[0].read_text(encoding="utf-8")).get("line")
                        or cfg.get("line"), game_speed=a.speed, port=cfg.get("port") or 8478)
    try:
        env.reset()                                   # throwaway reset (as in replay_best.py)
        for f in laps:
            lap = json.loads(f.read_text(encoding="utf-8"))
            print(f"{f.name}: run {lap['episode']}, saved {lap['race_time_s']:.2f} s, "
                  f"speedslide {lap.get('speedslide_s')} s", flush=True)
            env.reset()
            video = out = None
            if a.video:
                vdir = run / "videos"; vdir.mkdir(exist_ok=True)
                out = vdir / f"{f.stem}_{datetime.now():%H%M%S}.mp4"
                video = start_video(title, out)
            info = {}
            for action in lap["actions"]:
                _, _, term, trunc, info = env.step(action)
                if term or trunc:
                    break
            same = info.get("finished") and abs(info["race_time_s"] - lap["race_time_s"]) < 0.06
            print(f"   replayed: {'FINISH %.2f s' % info['race_time_s'] if info.get('finished') else 'no finish'}"
                  f"{'' if same else '  (differs from the saved lap: the game dropped buttons?)'}", flush=True)
            if video:
                time.sleep(1.5); stop_video(video)
                share = share_copy(out, a.run, lap)
                print(f"   video: {out}" + (f"\n   copy: {share}" if share else ""), flush=True)
    except KeyboardInterrupt:
        print("stopped")
    finally:
        env.close()


if __name__ == "__main__":
    main()
