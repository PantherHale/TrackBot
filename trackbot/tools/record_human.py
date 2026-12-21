# record_human.py — WATCH a human drive and save what they did (the bot sends no buttons).
#
#   .venv\Scripts\python.exe trackbot\tools\record_human.py
#
# Training must be stopped (the game takes one connection). You just drive A01 in the game
# as normal; every 50 ms this tool saves the car state (position, speed, wheels, buttons the
# game applied) and, when a run ends (finish, or you press Delete to restart), writes one file:
#   results/human_ramp/run_<time>_<racetime>.json   (+ the game's own input list, if it gives one)
# Stop it by creating an empty file results/human_ramp/STOP (or by ending the process by its id).
# It never presses a button, never moves the window, never changes game speed after connecting.

import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
from envs.tm_bridge import TMBridge, read_car, MessageType   # noqa: E402

OUT = ROOT / "results" / "human_ramp"


def save_run(rows, inputs_text, finished, tag):
    if len(rows) < 20:
        return None
    last = rows[-1]
    rt = last["t_ms"] / 1000.0
    name = f"run_{datetime.now():%H%M%S}_{rt:05.2f}{'_FIN' if finished else ''}.json"
    (OUT / name).write_text(json.dumps({
        "finished": finished, "race_time_s": rt, "step_ms": 50, "tag": tag,
        "inputs_text": inputs_text, "rows": rows}), encoding="utf-8")
    return name


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stop = OUT / "STOP"
    stop.unlink(missing_ok=True)
    bridge = TMBridge()
    # No setup commands: leave the game exactly as the human has it. 1.0 = real time.
    bridge.connect(wait_s=60, io_timeout_s=120, plugin_timeout_ms=120_000,
                   step_period_ms=50, setup_commands=())
    print("connected: drive A01 now (nothing is pressed for you). Delete = restart is fine.", flush=True)
    rows, prev_t, saved = [], -10**9, 0
    inputs_text, finished_now = "", False

    def on_cp(msg):
        nonlocal inputs_text, finished_now
        if msg.is_finish:
            finished_now = True
            try:
                inputs_text = bridge.get_inputs()
            except Exception as e:                       # noqa: BLE001
                inputs_text = f"(get_inputs failed: {e})"

    try:
        while not stop.exists():
            step = bridge.wait_for_run_step(on_checkpoint=on_cp)
            t = step.race_time
            if finished_now or (t < prev_t - 100 and rows):      # run ended, or restarted
                name = save_run(rows, inputs_text, finished_now, "end")
                if name:
                    saved += 1
                    print(f"saved {name} ({len(rows)} steps)", flush=True)
                rows, inputs_text, finished_now = [], "", False
            prev_t = t
            if t >= 0:
                c = read_car(bridge.get_simulation_state())
                rows.append({
                    "t_ms": t, "pos": [round(v, 3) for v in c["position"]],
                    "kmh": round(c["speed_kmh"], 2), "yaw": round(c["yaw"], 4),
                    "wheels": sum(c["wheels_on_ground"]), "slide": sum(c["wheels_sliding"]),
                    "steer": round(c["steer_input"], 3), "gas": round(c["gas_input"], 2),
                    "brake": round(c["brake_input"], 2), "gear": c["gear"]})
            bridge.acknowledge(step)
    except KeyboardInterrupt:
        pass
    finally:
        name = save_run(rows, inputs_text, finished_now, "last")
        if name:
            print(f"saved {name}", flush=True)
        bridge.close()
        print(f"done, {saved} runs saved in {OUT}", flush=True)


if __name__ == "__main__":
    main()
