# ghost_save_test.py — TEST: turn a few saved bot laps into real Trackmania replays (.Replay.Gbx)
# with TMInterface's save_replay command, so the game itself can show them as ghost cars.
#
#   .venv\Scripts\python.exe trackbot\tools\ghost_save_test.py tm_A01_v3 --n 5

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
from config import Settings              # noqa: E402
import gamewin                           # noqa: E402

REPLAYS = Path.home() / "Documents" / "TrackMania" / "Tracks" / "Replays"


def newest_replays(since):
    return sorted((p for p in REPLAYS.rglob("*.Replay.Gbx") if p.stat().st_mtime >= since),
                  key=lambda p: p.stat().st_mtime)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--speed", type=float, default=4.0)
    a = p.parse_args(argv)
    run = ROOT / "runs" / a.run
    laps = sorted((run / "laps").glob("lap_*.json"))
    pick = [laps[round(i * (len(laps) - 1) / max(1, a.n - 1))] for i in range(a.n)]
    cfg = json.loads((run / "status.json").read_text(encoding="utf-8"))["config"]
    s = Settings()
    s.techniques, s.vision3d, s.time_limit_s = True, bool(cfg.get("vision3d")), 40.0
    hwnd, _ = gamewin.find()
    gamewin.wake_quietly(hwnd)
    from envs.tm_env import TrackmaniaEnv
    a01 = Path.home() / "Documents" / "TrackMania" / "Tracks" / "Challenges" / "A01bot.Challenge.Gbx"
    env = TrackmaniaEnv(s, line_path=cfg["line"], game_speed=a.speed, port=cfg.get("port") or 8478)
    t0 = time.time()
    try:
        env.reset()
        for f in pick:
            lap = json.loads(f.read_text(encoding="utf-8"))
            env.reset()
            info = {}
            for action in lap["actions"]:
                _, _, term, trunc, info = env.step(action)
                if term or trunc:
                    break
            name = f"bot_{lap['episode']:05d}_{lap['race_time_s']:.2f}s"
            before = time.time() - 1
            env.bridge.execute_command(f"save_replay {name}")
            time.sleep(1.5)
            got = newest_replays(before)
            print(f"{f.name}: finished {info.get('finished')} {info.get('race_time_s')}  ->  "
                  f"{[str(g.relative_to(REPLAYS)) + ' ' + str(g.stat().st_size) for g in got] or 'no file'}",
                  flush=True)
    finally:
        env.close()
    print("all new replays:", [str(g.relative_to(REPLAYS)) for g in newest_replays(t0)])


if __name__ == "__main__":
    main()
