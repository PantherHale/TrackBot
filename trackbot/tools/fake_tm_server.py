# fake_tm_server.py — a STAND-IN for "Trackmania + TMInterface + Python_Link.as".
#
# Why? The real game needs TMLoader/TMInterface installed (your morning job). Until
# then, this program pretends to be the game so the WHOLE Trackmania code path
# (tm_bridge.py, tm_env.py, tm_check.py, record_line.py, train.py --env tm) can be
# tested and even trained end to end, byte for byte the same conversation.
#
# What it does:
#   * listens on 127.0.0.1:8478 like Python_Link.as and says hello (type 5)
#   * runs the practice-world car physics (sim_track.py) in 10 ms ticks
#   * reports the car in TRACKMANIA style: 3D, Y is up, ground is X/Z, and the ground
#     is MIRRORED (z = -y) on purpose, so tm_check.py must detect it (flip_z = True)
#   * 3-2-1 countdown after a restart, a RUN STEP every 50 ms, a finish checkpoint,
#     rewinding to saved snapshots, freezing until the client answers
#   * --autopilot: when nobody presses buttons, a simple driver drives (plays the
#     role of YOU driving the map for record_line.py)
#
#   .venv\Scripts\python.exe trackbot\tools\fake_tm_server.py --track 0 --autopilot

import argparse
import math
import socket
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ACTIONS, Settings
from envs.sim_track import SimTrackEnv
from envs.tm_bridge import MessageType as M
from tminterface import constants as C
from tminterface.structs import SimStateData

HEIGHT = 10.0          # the fake road is flat, 10 m above zero
COUNTDOWN_MS = -1500   # race clock after a restart (negative = countdown)
BUTTONS = ("left", "right", "up", "down")


def inputs_text(ticks):
    """The game's own text record of the buttons (what get_inputs returns), in TMInterface's
    format: one line per press, e.g. '0.20-7.55 press up' = held from 0.20 s up to (not
    including) 7.55 s. ticks: [(tick start in ms, (left, right, up, down)), ...], in order."""
    lines = []
    for b, name in enumerate(BUTTONS):
        start = None
        for t, keys in ticks:
            if keys[b] and start is None:
                start = t
            elif not keys[b] and start is not None:
                lines.append((start, f"{start / 1000:.2f}-{t / 1000:.2f} press {name}"))
                start = None
        if start is not None:
            lines.append((start, f"{start / 1000:.2f}-{(ticks[-1][0] + 10) / 1000:.2f} press {name}"))
    return "\n".join(text for _, text in sorted(lines, key=lambda x: x[0]))


class FakeTrackmania:
    def __init__(self, track_seed=0, autopilot=False, port=8478, verbose=True):
        self.sim = SimTrackEnv(Settings(), track_seed=track_seed)
        self.sim.reset()
        self.autopilot = autopilot
        self.port = port
        self.verbose = verbose
        self.server = socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", port))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        self._restart(countdown=True)

    # ---------------------------------------------------------------- the race
    def _restart(self, countdown):
        self.sim.reset()
        self.race_time = COUNTDOWN_MS if countdown else 0
        self.inputs = None                 # (left, right, gas, brake) from the client
        self.cp_sent = False
        self.finished = False
        self.record = []                   # (tick start ms, buttons) of this race, for get_inputs

    def _tick(self):
        """One 10 ms physics tick with the current buttons."""
        brake = 0
        if self.inputs is None:
            if not self.autopilot:
                steer, gas = 0, 0
            else:
                steer, gas = self._autopilot()
        else:
            left, right, gas, brake = self.inputs
            steer = -1 if left and not right else (1 if right and not left else 0)
        self.sim._physics_tick(steer, gas, brake)

    def _autopilot(self):
        car = self.sim._car()
        s, lateral, heading = self.sim.line.project(car["xy"])
        ahead = self.sim.line.point_at(s + 10.0)
        dx, dy = ahead[0] - car["xy"][0], ahead[1] - car["xy"][1]
        rel = (math.atan2(dy, dx) - car["yaw"] + math.pi) % (2 * math.pi) - math.pi
        steer = -1 if rel > 0.05 else (1 if rel < -0.05 else 0)
        return steer, 1 if car["v_fwd"] < 25 else 0

    def _advance(self, ms):
        """Let the game run for 'ms' milliseconds."""
        for _ in range(ms // 10):
            self.race_time += 10
            if self.race_time > 0:
                self._tick()
                self.record.append((self.race_time - 10, self.inputs or (False,) * 4))

    def _progress(self):
        s, _, _ = self.sim.line.project((self.sim.x, self.sim.y))
        return s

    # ---------------------------------------------------------------- 2D <-> 3D
    def _state_bytes(self):
        sim = self.sim
        c, s = math.cos(sim.yaw), math.sin(sim.yaw)
        st = SimStateData()
        st.flags = (C.SIM_HAS_TIMERS | C.SIM_HAS_DYNA | C.SIM_HAS_SCENE_MOBIL |
                    C.SIM_HAS_SIMULATION_WHEELS | C.SIM_HAS_PLAYER_INFO)
        cur = st.dyna.current_state
        cur.position = [sim.x, HEIGHT, -sim.y]                   # mirrored ground
        cur.linear_speed = [sim.vx, 0.0, -sim.vy]
        cur.angular_speed = [0.0, sim.yaw_rate, 0.0]
        right, up, fwd = (s, 0.0, c), (0.0, 1.0, 0.0), (c, 0.0, -s)
        cur.rotation = np.array([right, up, fwd]).T               # columns = car axes
        st.player_info.race_time = self.race_time
        st.player_info.race_finished = self.finished
        st.player_info.cur_cp_count = 1 if self.finished else 0
        speed = math.hypot(sim.vx, sim.vy)
        st.scene_mobil.engine.gear = min(5, 1 + int(speed / 10))
        for i in range(4):
            st.simulation_wheels[i].real_time_state.has_ground_contact = True
            st.simulation_wheels[i].real_time_state.is_sliding = bool(sim.sliding)
        return bytes(st.data)

    def _load_state(self, blob):
        st = SimStateData(blob)
        cur = st.dyna.current_state
        x, _, z = (float(v) for v in cur.position)
        vx, _, vz = (float(v) for v in cur.linear_speed)
        rot = np.array(cur.rotation.to_numpy(), dtype=float).reshape(3, 3)
        fwd = rot[:, 2]
        sim = self.sim
        sim.x, sim.y, sim.vx, sim.vy = x, -z, vx, -vz
        sim.yaw = math.atan2(-fwd[2], fwd[0])
        sim.yaw_rate = float(cur.angular_speed[1])
        sim.line.project((sim.x, sim.y), window=None)            # find the car again
        self.race_time = int(st.player_info.race_time)
        self.finished = bool(st.player_info.race_finished)
        self.cp_sent = self.finished
        # A clean game: the record keeps only what happened before the moment we went back to.
        self.record = [(t, keys) for t, keys in self.record if t < self.race_time]

    # ---------------------------------------------------------------- the protocol
    def _read(self, n):
        buf = b""
        while len(buf) < n:
            chunk = self.conn.recv(n - len(buf))
            if not chunk:
                raise EOFError
            buf += chunk
        return buf

    def _i32(self):
        return struct.unpack("<i", self._read(4))[0]

    def _announce_next(self):
        """Run until the next RUN STEP (and finish checkpoint), then freeze and announce."""
        step = 10 if self.race_time < 0 else self.period
        self._advance(step)
        if not self.cp_sent and self.race_time > 0 and self._progress() >= self.sim.finish_s:
            self.cp_sent = self.finished = True
            self.conn.sendall(struct.pack("<iii", M.SC_CHECKPOINT_COUNT_CHANGED_SYNC, 1, 1))
            self.cp_pending = True        # like the real game: frozen at the line until answered
            return                        # (the client may read the state meanwhile)
        self.conn.sendall(struct.pack("<ii", M.SC_RUN_STEP_SYNC, self.race_time))

    def serve_forever(self):
        if self.verbose:
            print(f"Fake Trackmania listening on 127.0.0.1:{self.port} (track {self.sim.track_seed})")
        while True:
            try:
                self.conn, _ = self.server.accept()
            except OSError:
                return
            self.period = 10
            if self.verbose:
                print("client connected")
            try:
                self.conn.sendall(struct.pack("<i", M.SC_ON_CONNECT_SYNC))
                self._session()
            except (EOFError, OSError):
                pass
            if self.verbose:
                print("client disconnected")
            self.conn.close()

    def _session(self):
        while True:
            t = self._i32()
            if t in (M.SC_ON_CONNECT_SYNC, M.SC_RUN_STEP_SYNC):
                self._announce_next()                     # "continue" -> run, freeze again
            elif t in (M.SC_CHECKPOINT_COUNT_CHANGED_SYNC, M.SC_LAP_COUNT_CHANGED_SYNC):
                if getattr(self, "cp_pending", False):    # checkpoint answered: on to the step
                    self.cp_pending = False
                    self.conn.sendall(struct.pack("<ii", M.SC_RUN_STEP_SYNC, self.race_time))
            elif t == M.C_SET_SPEED:
                self._read(4)                             # we always run flat out
            elif t == M.C_SET_INPUT_STATE:
                self.inputs = tuple(bool(b) for b in self._read(4))
            elif t == M.C_GET_SIMULATION_STATE:
                data = self._state_bytes()
                self.conn.sendall(struct.pack("<i", len(data)) + data)
            elif t == M.C_REWIND_TO_STATE:
                # Like the real game (measured 2026-12-10): the snapshot is loaded AT ONCE, at
                # the step we are frozen at; the next "continue" runs 50 ms from it.
                self._load_state(self._read(self._i32()))
            elif t == M.C_REWIND_TO_CURRENT_STATE:
                pass
            elif t == M.C_GIVE_UP:
                self._restart(countdown=True)
            elif t == M.C_PREVENT_SIMULATION_FINISH:
                pass
            elif t == M.C_EXECUTE_COMMAND:
                self._read(self._i32())
            elif t == M.C_SET_TIMEOUT:
                self._read(4)
            elif t == M.C_SET_ON_STEP_PERIOD:
                self.period = self._i32()
            elif t == M.C_RACE_FINISHED:
                self.conn.sendall(struct.pack("<i", int(self.finished)))
            elif t == M.C_IS_IN_MENUS:
                self.conn.sendall(struct.pack("<i", 0))
            elif t == M.C_GET_INPUTS:
                text = inputs_text(self.record).encode("utf-8")
                self.conn.sendall(struct.pack("<i", len(text)) + text)
            elif t == M.C_SHUTDOWN:
                return
            else:
                raise EOFError(f"unknown message {t}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--track", type=int, default=0)
    p.add_argument("--port", type=int, default=8478)
    p.add_argument("--autopilot", action="store_true")
    a = p.parse_args()
    FakeTrackmania(a.track, a.autopilot, a.port).serve_forever()
