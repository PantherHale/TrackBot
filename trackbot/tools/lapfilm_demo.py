# lapfilm_demo.py — show HOW the film recording works: replay ONE saved lap at normal speed with
# the game visible, print where the car is every second, and save game screenshots on the way.
#
#   .venv\Scripts\python.exe trackbot\tools\lapfilm_demo.py tm_A01_v3

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
from config import Settings              # noqa: E402
from envs.tm_bridge import read_car      # noqa: E402
import gamewin                           # noqa: E402


def main():
    run = ROOT / "runs" / (sys.argv[1] if len(sys.argv) > 1 else "tm_A01_v3")
    out = ROOT / "results" / "lapfilm" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    laps = sorted((run / "laps").glob("lap_*.json"))
    f = laps[-1]                                      # the newest saved lap
    lap = json.loads(f.read_text(encoding="utf-8"))
    cfg = json.loads((run / "status.json").read_text(encoding="utf-8"))["config"]
    s = Settings()
    s.techniques, s.vision3d, s.time_limit_s = True, bool(cfg.get("vision3d")), 40.0

    hwnd, _ = gamewin.find()
    gamewin.show_without_focus(hwnd)
    from PIL import ImageGrab
    import ctypes
    from ctypes import wintypes

    def shot(name):
        r = wintypes.RECT()
        ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(r))
        ImageGrab.grab(bbox=(r.left, r.top, r.right, r.bottom), all_screens=True).save(out / name)

    from envs.tm_env import TrackmaniaEnv
    env = TrackmaniaEnv(s, line_path=cfg["line"], game_speed=1.0, port=cfg.get("port") or 8478)
    try:
        env.reset()
        env.reset()
        print(f"Replaying {f.name}: attempt {lap['episode']}, {len(lap['actions'])} button presses, "
              f"saved time {lap['race_time_s']:.2f} s\n")
        print(" time   button   x (m)     z (m)    height  heading")
        info = {}
        for step, action in enumerate(lap["actions"]):
            _, _, term, trunc, info = env.step(action)
            c = read_car(env.game_state)
            if step % 20 == 0:                        # every second of race time
                x, y, z = c["position"]
                print(f"{step * 0.05:5.1f} s   {action:>3}   {x:8.1f}  {z:8.1f}  {y:6.1f}   {c['yaw']:+.2f}")
            if step in (40, 200, 400):
                shot(f"game_{step * 0.05:04.1f}s.png")
            if term or trunc:
                break
        print(f"\nFinished: {info.get('race_time_s', 0):.2f} s (saved lap said {lap['race_time_s']:.2f} s)")
    finally:
        env.close()


if __name__ == "__main__":
    main()
