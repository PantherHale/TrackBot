# record_line.py — record the RACING LINE by driving the map yourself, once.
#   .venv\Scripts\python.exe trackbot\record_line.py my_map
# Then drive the map from start to finish with your keyboard (cleanly, no need to
# be fast: the bot only uses the line to measure "how far along the track am I"
# and to see the road ahead). When you cross the finish line the line is saved to
#   trackbot\lines\my_map.npy
# and you train with:
#   .venv\Scripts\python.exe trackbot\train.py --env tm --line trackbot\lines\my_map.npy

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envs.tm_bridge import DEFAULT_PORT, TMBridge, read_car
from envs.tm_env import LINES_DIR


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "my_map"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_PORT
    b = TMBridge(port=port)
    print("Connecting to Trackmania...")
    # A human is driving: the game may sit in a menu or pause for a long time.
    # Wait up to an hour for the next update instead of giving up after 30 s.
    b.connect(step_period_ms=50, io_timeout_s=3600)
    b.set_speed(1.0)
    b.give_up()
    print("Connected. The race restarts: drive to the finish with your keyboard!")
    print("(Press Delete / Backspace in game to restart if you mess up: recording restarts too.)")

    points = []
    finished = False

    def on_cp(msg):
        nonlocal finished
        print(f"  checkpoint {msg.current}/{msg.target}")
        if msg.is_finish:
            finished = True
            # Keep the game stepping after the finish line, otherwise it stops
            # sending steps and we'd wait forever.
            b.prevent_simulation_finish()

    last_time = -10**9
    while not finished:
        msg = b.wait_for_run_step(on_cp)
        if msg.race_time < last_time:               # race was restarted
            print("  restart detected: recording again from the start")
            points = []
        last_time = msg.race_time
        if msg.race_time >= 0 and not finished:
            car = read_car(b.get_simulation_state())
            p = car["position"]
            if not points or np.linalg.norm(np.subtract(p, points[-1])) > 0.5:   # every ~0.5 m
                points.append(p)
            if len(points) % 100 == 0 and points:
                print(f"  {msg.race_time / 1000:5.1f}s  {car['speed_kmh']:5.0f} km/h  {len(points)} points")
        b.acknowledge(msg)
    b.close()

    pts = np.array(points, dtype=np.float64)
    length = np.linalg.norm(np.diff(pts[:, [0, 2]], axis=0), axis=1).sum()
    LINES_DIR.mkdir(exist_ok=True)
    out = LINES_DIR / f"{name}.npy"
    np.save(out, pts)
    print(f"\nFinished! Saved {len(pts)} points, {length:.0f} m of racing line -> {out}")


if __name__ == "__main__":
    main()
