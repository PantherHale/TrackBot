# tm_check.py — "is the phone line to Trackmania working?"
# Run it with the game open (TMInterface + Python_Link.as loaded, a map on screen):
#   .venv\Scripts\python.exe trackbot\tm_check.py
# What it does:
#   1. connects to the plugin and restarts the race
#   2. holds GAS for 2 seconds, then GAS + LEFT for 1.5 seconds (YOU don't touch anything)
#   3. prints speed / position / heading as it goes
#   4. checks that "forward speed" is positive while accelerating, and measures
#      which way the heading turns when steering LEFT -> saves lines/calibration.json
#      (our maths uses "left = heading angle goes up"; if the game's axes are
#      mirrored we flip one axis so the bot sees the world the same way as in the simulator)

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from envs.tm_bridge import DEFAULT_PORT, TMBridge, read_car
from envs.tm_env import CALIBRATION, LINES_DIR


def main(port=DEFAULT_PORT):
    b = TMBridge(port=port)
    print(f"Connecting on 127.0.0.1:{port} ... (waiting up to 60 s for the game)")
    b.connect(step_period_ms=50)
    print("Connected! Restarting the race. Hands off the keyboard for 5 seconds.")
    b.set_speed(1.0)
    b.give_up()

    yaws, fwd_speeds = [], []
    seen_countdown = False
    while True:
        msg = b.wait_for_run_step()
        if msg.race_time < 0 or not seen_countdown:  # countdown (or an old step from before the restart)
            seen_countdown = seen_countdown or msg.race_time < 0
            b.set_input(False, False, False, False)
            b.acknowledge(msg)
            continue
        car = read_car(b.get_simulation_state())
        t = msg.race_time / 1000
        left = t >= 2.0
        b.set_input(left=left, right=False, accelerate=True, brake=False)
        fx, _, fz = car["forward"]
        yaws.append((t, math.atan2(fz, fx)))
        fwd_speeds.append(car["forward_speed_ms"])
        if int(msg.race_time) % 500 == 0:
            x, y, z = car["position"]
            print(f"t={t:4.1f}s  speed {car['speed_kmh']:6.1f} km/h  forward {car['forward_speed_ms']:6.1f} m/s  "
                  f"pos ({x:7.1f},{y:6.1f},{z:7.1f})  gear {car['gear']}  wheels {sum(car['wheels_on_ground'])}/4  "
                  f"{'LEFT' if left else ''}")
        b.acknowledge(msg)
        if t >= 3.5:
            break
    b.set_input(False, False, False, False)
    b.give_up()
    b.close()

    print()
    ok = True
    if max(fwd_speeds) < 2:
        print("PROBLEM: the car didn't move. Is a map loaded and the race running?")
        ok = False
    elif fwd_speeds[len(fwd_speeds) // 2] < 0:
        print("PROBLEM: forward speed is negative while accelerating -> the 'forward' axis is backwards.")
        print("         Fix: read_car() in envs/tm_bridge.py must use -forward.")
        ok = False
    else:
        print("OK: forward speed is positive while accelerating.")

    # Heading change while steering left (from t=2.0 to the end).
    turn = [y for (t, y) in yaws if t >= 2.0]
    d = sum((b2 - a2 + math.pi) % (2 * math.pi) - math.pi for a2, b2 in zip(turn, turn[1:]))
    flip = d < 0                                    # left should make the angle go UP
    LINES_DIR.mkdir(exist_ok=True)
    CALIBRATION.write_text(json.dumps({"flip_z": flip, "measured": True, "left_turn_rad": round(d, 3)}, indent=2))
    print(f"Steering left turned the heading by {math.degrees(d):+.0f} degrees -> flip_z = {flip}")
    print(f"Saved {CALIBRATION}")
    print("\nALL GOOD! Next: record your racing line with trackbot\\record_line.py" if ok else
          "\nSomething is off: see the messages above.")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PORT)
