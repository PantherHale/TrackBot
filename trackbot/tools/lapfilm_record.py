# lapfilm_record.py — replay every saved lap in runs/<run>/laps and record WHERE the car was
# (x, z, heading) every 50 ms, for the "all laps at once" film (lapfilm_render.py).
#
#   .venv\Scripts\python.exe trackbot\tools\lapfilm_record.py tm_A01_v3 --speed 4
#
# Training must be stopped (one connection to the game). Resumable: laps already recorded are
# skipped. Order: a spread-out first pass (every K-th lap), then fills the gaps, so a good film
# can be made early. Output: results/lapfilm/<run>/paths/<lap stem>.npz

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
from config import Settings              # noqa: E402
from envs.tm_bridge import read_car      # noqa: E402


def snap(env):
    c = read_car(env.game_state)
    x, y, z = c["position"]
    return (x, z, y, c["yaw"])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--speed", type=float, default=4.0)
    p.add_argument("--spread", type=int, default=8, help="first pass takes every K-th lap")
    p.add_argument("--limit", type=int, default=0, help="stop after this many new laps (0 = all)")
    a = p.parse_args(argv)

    run = ROOT / "runs" / a.run
    out = ROOT / "results" / "lapfilm" / a.run / "paths"
    out.mkdir(parents=True, exist_ok=True)
    laps = sorted((run / "laps").glob("lap_*.json"))
    order = sorted(range(len(laps)), key=lambda i: (i % a.spread != 0, i))
    def good(f):
        z = out / (f.stem + ".npz")
        if not z.exists():
            return False
        d = np.load(z)
        return bool(d["finished"]) and abs(float(d["race_time"]) - float(d["saved_time"])) < 0.06
    todo = [laps[i] for i in order if not good(laps[i])]
    print(f"{len(laps)} laps, {len(todo)} still to record", flush=True)

    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") == "training":
        sys.exit("Training is running: stop it first.")
    cfg = status.get("config", {})
    s = Settings()
    s.techniques = bool(cfg.get("techniques", False))
    s.vision3d = bool(cfg.get("vision3d", False))
    s.time_limit_s = 40.0
    import gamewin
    hwnd, _ = gamewin.find()
    gamewin.wake_quietly(hwnd)                # the plugin only talks while the game draws
    from envs.tm_env import TrackmaniaEnv
    env = TrackmaniaEnv(s, line_path=cfg.get("line"), game_speed=a.speed, port=cfg.get("port") or 8478)
    t0, done, same = time.monotonic(), 0, 0
    try:
        env.reset()
        for f in todo:
            lap = json.loads(f.read_text(encoding="utf-8"))
            for tries, speed in enumerate((a.speed, 3.0)):
                if tries:
                    env.bridge.set_speed(speed)       # the game dropped buttons: once more, slower
                env.reset()
                pts, info = [snap(env)], {}
                for action in lap["actions"]:
                    _, _, term, trunc, info = env.step(action)
                    pts.append(snap(env))
                    if term or trunc:
                        break
                fin = bool(info.get("finished"))
                rt = float(info.get("race_time_s", 0.0))
                if tries:
                    env.bridge.set_speed(a.speed)
                if fin and abs(rt - lap["race_time_s"]) < 0.06:
                    break
            np.savez_compressed(out / (f.stem + ".npz"), pts=np.array(pts, np.float32),
                                episode=lap["episode"], saved_time=lap["race_time_s"],
                                finished=fin, race_time=rt)
            done += 1
            same += fin and abs(rt - lap["race_time_s"]) < 0.06
            if done % 25 == 0:
                el = time.monotonic() - t0
                print(f"{done}/{len(todo)}  {el / done:.2f} s/lap  matched {same}/{done}  "
                      f"eta {(len(todo) - done) * el / done / 60:.0f} min", flush=True)
            if a.limit and done >= a.limit:
                break
    except KeyboardInterrupt:
        print("stopped")
    finally:
        env.close()
    print(f"recorded {done}, matched saved time {same}", flush=True)


if __name__ == "__main__":
    main()
