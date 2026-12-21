# ghost_maker.py — turn saved bot laps (runs/<run>/laps/*.json, the buttons only) into REAL
# Trackmania replays (.Replay.Gbx), so the game itself can show hundreds of them as ghost cars.
#
# How: each lap's buttons are written as a TMInterface input file (Documents\TMInterface\Scripts),
# loaded with "load", and the race is restarted: the game drives a normal race from the countdown
# with those exact buttons and records it like any lap. At the finish, "save_replay" writes it,
# with TMInterface's high sample rate (smooth ghosts). The Python link only sends the commands.
#
#   .venv\Scripts\python.exe trackbot\tools\ghost_maker.py tm_A01_v3 --n 10
#
# A01 must be loaded and sitting in a race. Training must be stopped.

import argparse
import json
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
from config import ACTIONS_PRO            # noqa: E402
from envs.tm_bridge import TMBridge, MessageType   # noqa: E402
import gamewin                            # noqa: E402

DOCS = Path.home() / "Documents"
SCRIPTS = DOCS / "TMInterface" / "Scripts"
REPLAYS = DOCS / "TrackMania" / "Tracks" / "Replays"
SUB = "TrackBotGhosts"
STOP = ROOT / "results" / "lapfilm" / "ghosts_STOP"   # create this file to stop cleanly                    # replays go to Tracks\Replays\TrackBotGhosts


def to_script(actions, step_ms=50):
    """Bot buttons (one per 50 ms) -> TMInterface input file text (press/rel at race times)."""
    lines, held = [], {"left": False, "right": False, "up": False, "down": False}
    for i, a in enumerate(actions):
        steer, gas, brake = ACTIONS_PRO[int(a)]
        want = {"left": steer < 0, "right": steer > 0, "up": bool(gas), "down": bool(brake)}
        for k in ("left", "right", "up", "down"):
            if want[k] != held[k]:
                lines.append(f"{i * step_ms} {'press' if want[k] else 'rel'} {k}")
                held[k] = want[k]
    end = len(actions) * step_ms
    lines += [f"{end} rel {k}" for k in held if held[k]]
    return "\n".join(lines) + "\n"


class Driver:
    def __init__(self, port, speed, step_ms=500):
        for attempt in range(4):                  # the plugin can ignore the first try after a hang
            self.b = TMBridge(port=port)
            try:
                self.b.connect(wait_s=15.0, step_period_ms=step_ms)
                break
            except (OSError, ConnectionError):
                try:
                    self.b.close()
                except OSError:
                    pass
                time.sleep(2)
        else:
            raise ConnectionError("the game did not answer: is A01 loaded and the car on the track?")
        self.speed = speed
        self.pending = None                       # a run step we hold (not yet acknowledged)

    def step(self, timeout=20.0):
        """Next message (acknowledged unless it is a run step, which is returned un-acked)."""
        self.b.sock.settimeout(timeout)
        while True:
            m = self.b.wait_message()
            if m.type == MessageType.SC_RUN_STEP_SYNC:
                return m
            if m.type == MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC and m.current == m.target:
                self.finish_at = int(self.b.get_simulation_state().race_time)
                self.b.prevent_simulation_finish()   # keep the race (and our link) running
            self.b.acknowledge(m)

    def run_lap(self, script_name, replay_name, expect_s, limit_s=45):
        b = self.b
        m = self.pending or self.step()           # frozen at a run step: give orders now
        self.pending = None
        b.execute_command(f"load {script_name}")
        b.set_speed(self.speed)
        b.give_up()                               # restart the race: countdown, then the inputs
        b.acknowledge(m)
        self.finish_at, self.last_t = None, -10_000
        started = False
        t0 = time.time()
        while time.time() - t0 < limit_s * 3 + 30:
            m = self.step()
            if m.race_time < 0:
                started = True
            if started:
                self.last_t = m.race_time
            if self.finish_at is not None:
                t = self.finish_at / 1000.0
                if abs(t - expect_s) < 0.06:      # only the true lap is kept as a replay
                    b.execute_command(f"save_replay {SUB}/{replay_name}")
                    b.acknowledge(m)
                    for _ in range(4):            # let the game run a moment to write the file
                        b.acknowledge(self.step())
                    self.pending = self.step()    # keep one step: the next lap starts from it
                else:
                    self.pending = m
                return t
            if started and m.race_time > limit_s * 1000:
                self.pending = m
                return None
            b.acknowledge(m)
        return None

    def close(self):
        """Leave the game as we found it: no input file, race restarted, normal speed."""
        b = self.b
        try:
            m = self.pending or self.step(timeout=10)
            self.pending = None
            b.execute_command("unload")
            b.set_input(False, False, False, False)
            b.set_speed(1.0)
            b.give_up()
            b.acknowledge(m)
        except OSError:
            pass
        b.close()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--n", type=int, default=10, help="how many laps, spread evenly over training")
    p.add_argument("--speed", type=float, default=2.0)
    p.add_argument("--step-ms", type=int, default=500, help="how often the game checks in with us")
    p.add_argument("--port", type=int, default=8478)
    p.add_argument("--files", nargs="*", help="exact lap .json files to make instead of --n")
    a = p.parse_args(argv)

    run = ROOT / "runs" / a.run
    laps = sorted((run / "laps").glob("lap_*.json"))
    pick = [laps[round(i * (len(laps) - 1) / max(1, a.n - 1))] for i in range(a.n)]
    if a.files:
        pick = [Path(f) for f in a.files]
    SCRIPTS.mkdir(parents=True, exist_ok=True)
    (REPLAYS / SUB).mkdir(parents=True, exist_ok=True)

    hwnd, _ = gamewin.find()
    gamewin.wake_quietly(hwnd)
    d = Driver(a.port, a.speed, a.step_ms)
    d.b.execute_command("set high_replay_sample_rate true")
    have = {int(g.name.split("_")[1]) for g in (REPLAYS / SUB).glob("bot_*.Replay.Gbx")}
    todo = [f for f in pick if int(f.name.split("_")[1]) not in have]
    print(f"{len(pick)} laps picked, {len(pick) - len(todo)} already saved, {len(todo)} to make", flush=True)
    ok = done = 0
    t0 = time.time()
    try:
        for f in todo:
            if STOP.exists():
                print("STOP file found: stopping cleanly", flush=True)
                STOP.unlink()
                break
            lap = json.loads(f.read_text(encoding="utf-8"))
            name = f"bot_{lap['episode']:05d}"
            (SCRIPTS / f"{name}.txt").write_text(to_script(lap["actions"]), encoding="utf-8")
            t = d.run_lap(f"{name}.txt", f"{name}_{lap['race_time_s']:.2f}s", lap["race_time_s"])
            same = t is not None and abs(t - lap["race_time_s"]) < 0.06
            ok += same
            done += 1
            if not same or done % 10 == 0 or done <= 5:
                el = time.time() - t0
                print(f"[{done}/{len(todo)}] run {lap['episode']}: {lap['race_time_s']:.2f} s -> "
                      f"{'%.2f s' % t if t else 'no finish'}{'  saved' if same else '  SKIPPED (different)'}"
                      f"   {el / done:.1f} s/lap, eta {(len(todo) - done) * el / done / 60:.0f} min", flush=True)
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        d.close()
    time.sleep(2)
    files = sorted((REPLAYS / SUB).glob("*.Replay.Gbx"))
    print(f"{ok}/{len(pick)} laps matched; {len(files)} replay files in {REPLAYS / SUB}")


if __name__ == "__main__":
    main()
