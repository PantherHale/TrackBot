# replay_best.py — replay the BEST lap of a run in the real game, and optionally film it.
#
# During training, every time the AI drives its best lap so far, train.py saves the exact
# buttons it pressed in runs/<run>/best_run.json. Trackmania is deterministic: pressing the
# same buttons from the same start gives the very same lap. So this replays it, live, in
# the game window, at normal speed.
#
#   .venv\Scripts\python.exe trackbot\replay_best.py tm_A01              (watch it)
#   .venv\Scripts\python.exe trackbot\replay_best.py tm_A01 --video      (and film it to MP4)
# Options: --speed 1.0 (0.5 = slow motion), --loops 3 (play it several times)
# Needs: the game open via "TM for Bot" with the SAME map loaded; the window not minimized.

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BUTTON_NAMES as BUTTONS, Settings
import gamewin

RUNS = Path(__file__).resolve().parents[1] / "runs"


game_window = gamewin.find


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    pkgs = Path.home() / "AppData/Local/Microsoft/WinGet/Packages"
    hits = sorted(pkgs.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe")) if pkgs.exists() else []
    return str(hits[-1]) if hits else None


def start_video(title, out_path):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        print("ffmpeg not found: no video this time (the replay still plays).")
        return None
    cmd = [ffmpeg, "-loglevel", "error", "-y", "-f", "gdigrab", "-framerate", "30", "-i", f"title={title}",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    time.sleep(1.0)
    return proc


SHARE_DIR = Path.home() / "Videos" / "TrackBot"


def share_copy(video, run, best):
    """Copy a finished video to Videos\\TrackBot with a clear name, ready to send to anyone."""
    try:
        if not video.is_file() or video.stat().st_size == 0:
            return None
        SHARE_DIR.mkdir(parents=True, exist_ok=True)
        what = f"{best['race_time_s']:.2f}s" if best.get("finished") else f"{best.get('progress', 0):.0%}"
        dest = SHARE_DIR / f"TrackBot_{run}_best_lap_{what}_{datetime.now():%Y-%m-%d_%H%M}.mp4"
        shutil.copy2(video, dest)
        return dest
    except OSError as e:
        print(f"(Could not copy the video to {SHARE_DIR}: {e})")
        return None


def stop_video(proc):
    if proc is None:
        return
    try:
        proc.communicate(b"q", timeout=20)             # 'q' = finish the file properly
    except subprocess.TimeoutExpired:
        proc.kill()


def main(argv=None):
    p = argparse.ArgumentParser(description="Replay a run's best lap in the real game.")
    p.add_argument("run", help="run name, e.g. tm_A01 (or a path to best_run.json)")
    p.add_argument("--speed", type=float, default=1.0, help="game speed (1 = normal, 0.5 = slow motion)")
    p.add_argument("--loops", type=int, default=1, help="how many times to play it")
    p.add_argument("--video", action="store_true", help="film the game window to runs/<run>/videos/*.mp4")
    p.add_argument("--port", type=int, default=None)
    a = p.parse_args(argv)

    src = Path(a.run)
    best_file = src if src.suffix == ".json" else RUNS / a.run / "best_run.json"
    if not best_file.exists():
        sys.exit(f"No best lap saved yet: {best_file} does not exist. Train a bit first.")
    best = json.loads(best_file.read_text(encoding="utf-8"))
    if best.get("env") != "tm":
        sys.exit("This best lap is from the simulator. Use watch_sim.py for simulator runs.")
    status = json.loads((best_file.parent / "status.json").read_text(encoding="utf-8"))
    cfg = status.get("config", {})
    line = best.get("line") or cfg.get("line")
    port = a.port or cfg.get("port") or 8478

    what = (f"FINISH in {best['race_time_s']:.2f}s" if best["finished"]
            else f"{best['progress']:.1%} of the track (no finish yet)")
    print(f"Best lap of '{best_file.parent.name}': attempt {best['episode'] + 1}, {what}, "
          f"{len(best['actions'])} button presses. Saved {best.get('saved', '?')}.")

    from envs.tm_env import TrackmaniaEnv
    settings = Settings()
    settings.techniques = bool(cfg.get("techniques", False))   # the lap's buttons: 6 or 12 of them
    settings.vision3d = bool(cfg.get("vision3d", False))
    settings.time_limit_s = max(cfg.get("time_limit_s", 60), best["race_time_s"] + 5)
    hwnd, title = game_window()
    if hwnd is None:
        if a.video:
            sys.exit("The Trackmania window was not found, so there is nothing to film. "
                     "Start the game with the 'TM for Bot' shortcut.")
        print("(Trackmania window not found: trying to connect anyway.)")
    gamewin.show_without_focus(hwnd)       # visible, but never grabs your keyboard/mouse
    env = TrackmaniaEnv(settings, line_path=line, game_speed=a.speed, port=port)
    video = None
    try:
        # The very first reset grabs the start moment; every later reset rewinds to it and
        # takes one step. Training's best laps were all "later" resets, so do one throwaway
        # reset first: the replay then starts on exactly the same tick as in training.
        env.reset()
        for loop in range(1, a.loops + 1):
            env.reset()
            if a.video and loop == 1:
                vdir = best_file.parent / "videos"
                vdir.mkdir(exist_ok=True)
                out = vdir / f"best_attempt{best['episode'] + 1}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                video = start_video(title, out)
            done, step, info = False, 0, {}
            for action in best["actions"]:
                _, _, term, trunc, info = env.step(action)
                step += 1
                if step % 20 == 0:
                    print(f"  {info['race_time_s']:6.2f}s  {info['speed_kmh']:5.0f} km/h  "
                          f"{info['progress']:5.1%}  {BUTTONS[action]}")
                if term or trunc:
                    break
            result = (f"FINISH {info['race_time_s']:.2f}s" if info.get("finished")
                      else f"ended at {info.get('progress', 0):.1%}")
            same = abs(info.get("race_time_s", 0) - best["race_time_s"]) < 0.06 or not best["finished"]
            print(f"Replay {loop}: {result}" + ("" if same else "  (differs from training: was the same map loaded?)"))
            if video:
                time.sleep(1.5)                       # a moment of the finish on screen
                stop_video(video); video = None
                print(f"Video saved: {out}")
                share = share_copy(out, best_file.parent.name, best)
                if share:
                    print(f"Copy to share: {share}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        stop_video(video)
        env.close()


if __name__ == "__main__":
    main()
