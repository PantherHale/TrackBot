"""End-to-end test of the REAL-game world (envs/tm_env.py) against a FAKE game.

The fake game below speaks the Python_Link.as byte protocol and pretends to be
Trackmania: a car on a straight 100 m road that speeds up while 'accelerate' is
pressed. It announces RUN STEPs by itself, counts down after a restart, sends the
finish checkpoint at 100 m, and teleports back on rewind. That lets us test
reset / step / rewards / run ends / training WITHOUT the game installed.
"""
import json
import socket
import struct
import threading
import time

import numpy as np
import pytest

import envs.tm_env as tm_env
from config import Settings
from envs.tm_bridge import MessageType as M
from tminterface import constants as C
from tminterface.structs import SimStateData
from tools.fake_tm_server import inputs_text


class FakeGame:
    def __init__(self):
        self.server = socket.socket()
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        self.z, self.v, self.gas = 0.0, 0.0, False
        self.keys = (False,) * 4                       # (left, right, gas, brake) as last set
        self.race_time = 0
        self.period = 50
        self.finish_sent = False
        self.commands = []
        self.record = []                               # (tick start ms, keys): the game's input record
        self.drop_gas_at = None                        # a tick (ms) where the game "loses" the gas
        self.side_v = 0.0                              # sideways speed (m/s): a slide that never moves it
        self.x = 0.0                                   # sideways position (m) ...
        self.steer_drift = 0.0                         # ... moved this much per tick while "left" is held
        # Like the real game under load (measured 2026-12-10): after it sat frozen longer than
        # this (seconds), the first step it runs loses our buttons. None = never.
        self.freeze_glitch_s = None
        self.last_step_wall = time.monotonic()         # when it last froze at a step
        threading.Thread(target=self._serve, daemon=True).start()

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

    def _state(self):
        s = SimStateData()
        s.flags = (C.SIM_HAS_TIMERS | C.SIM_HAS_DYNA | C.SIM_HAS_SCENE_MOBIL |
                   C.SIM_HAS_SIMULATION_WHEELS | C.SIM_HAS_PLAYER_INFO)
        cur = s.dyna.current_state
        cur.position = [self.x, 10.0, self.z]
        cur.linear_speed = [self.side_v, 0.0, self.v]
        cur.rotation = np.eye(3)                       # nose along +z
        # frozen at the finish line: the clock shows the tick the car crossed it
        s.player_info.race_time = self.cp_time if getattr(self, "cp_pending", False) else self.race_time
        s.scene_mobil.engine.gear = 2
        for i in range(4):
            s.simulation_wheels[i].real_time_state.has_ground_contact = True
        return bytes(s.data)

    def _advance(self):
        """The game runs one step of 50 ms (5 ticks of 10 ms), then freezes and announces it."""
        step = 10 if self.race_time < 0 else self.period
        crossed = False
        lost = (self.freeze_glitch_s is not None
                and time.monotonic() - self.last_step_wall > self.freeze_glitch_s)
        for _ in range(step // 10):
            self.race_time += 10
            if self.race_time > 0:
                keys = (False,) * 4 if lost else self.keys    # a long freeze: this step loses them
                if self.race_time - 10 == self.drop_gas_at:   # like the real game's glitch
                    keys = (keys[0], keys[1], False, keys[3])
                self.record.append((self.race_time - 10, keys))
                self.v = min(30.0, self.v + 0.2) if keys[2] else max(0.0, self.v - 0.1)
                self.z += self.v * 0.01
                if keys[0]:
                    self.x += self.steer_drift
            if self.z >= 100 and not self.finish_sent and not crossed:
                crossed, self.cp_time = True, self.race_time    # the tick it crossed the line
        self.last_step_wall = time.monotonic()
        if crossed:
            self.finish_sent = True
            self.conn.sendall(struct.pack("<iii", M.SC_CHECKPOINT_COUNT_CHANGED_SYNC, 1, 1))
            self.cp_pending = True                     # frozen at the line until answered
            return
        self.conn.sendall(struct.pack("<ii", M.SC_RUN_STEP_SYNC, self.race_time))

    def _serve(self):
        try:
            self.conn, _ = self.server.accept()
            self.conn.sendall(struct.pack("<i", M.SC_ON_CONNECT_SYNC))
            while True:
                t = self._i32()
                if t in (M.SC_ON_CONNECT_SYNC, M.SC_RUN_STEP_SYNC):
                    self._advance()                       # ack -> game continues
                elif t == M.SC_CHECKPOINT_COUNT_CHANGED_SYNC:
                    if getattr(self, "cp_pending", False):  # answered: on to the next step
                        self.cp_pending = False
                        self.last_step_wall = time.monotonic()
                        self.conn.sendall(struct.pack("<ii", M.SC_RUN_STEP_SYNC, self.race_time))
                elif t == M.C_SET_SPEED:
                    self._read(4)
                elif t == M.C_SET_INPUT_STATE:
                    self.keys = tuple(bool(b) for b in self._read(4))
                    self.gas = self.keys[2]
                elif t == M.C_GET_SIMULATION_STATE:
                    data = self._state()
                    self.conn.sendall(struct.pack("<i", len(data)) + data)
                elif t == M.C_GET_INPUTS:
                    text = inputs_text(self.record).encode()
                    self.conn.sendall(struct.pack("<i", len(text)) + text)
                elif t == M.C_REWIND_TO_STATE:
                    # like the real game: back at the start (race time 0) AT ONCE;
                    # the next "continue" runs 50 ms from there
                    self._read(self._i32())
                    self.z, self.v, self.race_time, self.finish_sent = 0.0, 0.0, 0, False
                    self.x = 0.0
                    self.record = []
                elif t == M.C_GIVE_UP:
                    self.z, self.v, self.race_time, self.finish_sent = 0.0, 0.0, -100, False
                    self.x = 0.0
                    self.record = []
                elif t == M.C_EXECUTE_COMMAND:
                    self.commands.append(self._read(self._i32()).decode())
                elif t == M.C_SET_TIMEOUT:
                    self._read(4)
                elif t == M.C_SET_ON_STEP_PERIOD:
                    self.period = self._i32()
                elif t == M.C_PREVENT_SIMULATION_FINISH:
                    pass
                elif t == M.C_SHUTDOWN:
                    return
        except (EOFError, OSError):
            pass


@pytest.fixture
def game(tmp_path, monkeypatch):
    monkeypatch.setattr(tm_env, "load_calibration", lambda: {"flip_z": False, "measured": True})
    g = FakeGame()
    line = tmp_path / "straight.npy"
    np.save(line, np.array([[0, 10, z] for z in range(0, 101)], dtype=float))
    yield g, line
    g.server.close()


def test_full_gas_finishes_and_coasting_gets_stuck(game):
    g, line = game
    env = tm_env.TrackmaniaEnv(Settings(time_limit_s=30), line_path=str(line), port=g.port)
    obs, info = env.reset()
    assert obs.shape == (26,) and info["progress"] == pytest.approx(0, abs=0.01)
    total = 0
    for _ in range(400):
        obs, r, term, trunc, info = env.step(1)          # straight + gas
        total += r
        if term or trunc:
            break
    assert term and info["finished"] and info["progress"] == 1.0
    assert obs[0] > 0.3                                   # forward speed seen as positive
    assert total > 1.5                                    # +1 bonus + ~1 for 100 m

    obs, info = env.reset()                               # rewind to the start snapshot
    assert info["progress"] < 0.01
    for _ in range(400):
        obs, r, term, trunc, info = env.step(4)           # coast: never moves
        if term or trunc:
            break
    assert term and not info["finished"] and r < -0.9     # stuck for 2 s -> ended, -1
    env.close()


def test_our_clock_is_the_games_clock_and_laps_use_its_finish_time(game):
    # Measured in the real game (2026-12-10): a rewind lands AT ONCE; "continue" then runs 50 ms.
    # So after a reset there must be no hidden step: race time 0, and steps x 50 ms ever after.
    from envs.tm_bridge import read_car
    g, line = game
    env = tm_env.TrackmaniaEnv(Settings(time_limit_s=30), line_path=str(line), port=g.port)
    trails = []
    for attempt in range(2):                          # the first run after launch, then a rewind
        env.reset()
        assert read_car(env.game_state)["race_time_ms"] == 0
        trail = []
        for _ in range(400):
            obs, r, term, trunc, info = env.step(1)
            assert read_car(env.game_state)["race_time_ms"] == env.steps * 50
            trail.append(read_car(env.game_state)["position"][2])
            if term or trunc:
                break
        assert info["finished"]
        assert info["race_time_s"] == pytest.approx(g.cp_time / 1000)     # the game's time at the line
        assert env.steps * 0.05 - 0.05 < info["race_time_s"] <= env.steps * 0.05
        trails.append(trail)
    assert trails[0] == trails[1]                     # same buttons, same lap: first run or rewound
    env.close()


def test_input_check_counts_the_ticks_the_game_got_wrong(game):
    g, line = game
    env = tm_env.TrackmaniaEnv(Settings(time_limit_s=30), line_path=str(line), port=g.port)
    env.reset()
    for _ in range(40):
        env.step(1)                                       # straight + gas
    assert env.input_glitches() == 0                      # the game applied exactly our buttons
    assert env.glitch_at_s is None
    snap = env.snapshot()
    g.drop_gas_at = 1000                                  # the game "loses" the gas at 1.00 s
    env.reset()
    for _ in range(40):
        env.step(1)
    assert env.input_glitches() == 1                      # one 10 ms tick without the gas
    assert env.glitch_at_s == pytest.approx(1.0)          # ...and where: race time of the first wrong tick
    env.reset(start=snap)                                 # a Go-Explore start: not checkable
    env.step(1)
    assert env.input_glitches() is None
    assert env.glitch_at_s is None
    env.close()


def _lap_after_a_wait(env, wait_s, steps=20):
    """The trainer's rhythm: a run, then the game waits (lessons catching up), then a new run."""
    env.reset()
    for _ in range(steps):
        env.step(1)
    first = env.input_glitches()
    time.sleep(wait_s)
    env.reset()
    from envs.tm_bridge import read_car
    starts_at = read_car(env.game_state)["race_time_ms"]
    for _ in range(steps):
        env.step(1)
    return first, starts_at, env.input_glitches()


def test_the_fake_game_loses_the_first_step_after_a_long_freeze(game, monkeypatch):
    # The control: with settling switched off, the fake game shows the real bug.
    g, line = game
    monkeypatch.setattr(tm_env, "SETTLE_AFTER_S", 1e9)
    env = tm_env.TrackmaniaEnv(Settings(time_limit_s=30), line_path=str(line), port=g.port)
    g.freeze_glitch_s = 0.1
    first, starts_at, second = _lap_after_a_wait(env, 0.3)
    assert first == 0 and starts_at == 0
    assert second == 5                                    # one whole step (5 ticks) without our buttons
    assert env.glitch_at_s == pytest.approx(0.0)          # ...the very first one
    assert not env.settled_now
    env.close()


def test_a_long_freeze_is_settled_at_the_start_line_before_the_run(game, monkeypatch):
    g, line = game
    monkeypatch.setattr(tm_env, "SETTLE_AFTER_S", 0.2)
    env = tm_env.TrackmaniaEnv(Settings(time_limit_s=30), line_path=str(line), port=g.port)
    g.freeze_glitch_s = 0.1
    env.reset()
    for _ in range(20):
        env.step(1)
    env.reset()                                           # straight on: no long freeze, no settling
    assert not env.settled_now
    first, starts_at, second = _lap_after_a_wait(env, 0.3)
    assert env.settled_now                                # it waited 0.3 s: settled first...
    assert starts_at == 0                                 # ...and the run still starts at 0 s, at the line
    assert second == 0                                    # ...and got every one of our buttons
    env.close()


def test_3d_vision_reads_heights_from_the_line_and_the_car(game, tmp_path):
    g, _ = game
    ramp = tmp_path / "ramp.npy"                          # 100 m straight; the road climbs after 50 m
    np.save(ramp, np.array([[0, 10 + max(0, z - 50) * 0.5, z] for z in range(0, 101)], dtype=float))
    env = tm_env.TrackmaniaEnv(Settings(vision3d=True), line_path=str(ramp), port=g.port)
    obs, _ = env.reset()
    assert obs.shape == (26 + 17,)
    extra = obs[26:]
    assert np.allclose(extra[:6] * 20, [0, 0, 0, 0, 0, 5], atol=1e-4)   # the car (10 m up) sees the ramp
    assert extra[15] == pytest.approx(0.0, abs=1e-4)                     # sitting at the road's height
    env.close()


def test_training_loop_runs_on_fake_game(game, tmp_path, monkeypatch):
    import logger
    import train
    g, line = game
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path / "runs")
    run_dir = train.train(train.parse_args([
        "--env", "tm", "--quick", "--episodes", "3", "--run-name", "fake_tm",
        "--line", str(line), "--port", str(g.port)]))
    assert (run_dir / "last.pt").exists()
    rows = [json.loads(r) for r in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert all(r["glitch_ticks"] == 0 for r in rows)      # every run checked, all clean
    assert all(r["end"] in ("finish", "fell", "stuck", "time") for r in rows)   # why each ended
    assert all(r["end_m"] is not None and "end_lat_m" in r for r in rows)       # ...and where
    assert not any(r.get("settled") for r in rows)        # quick runs: the game never waited long


def test_training_marks_the_runs_that_were_settled(game, tmp_path, monkeypatch):
    import logger
    import train
    g, line = game
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(tm_env, "SETTLE_AFTER_S", 0.0)    # every wait counts as long
    run_dir = train.train(train.parse_args([
        "--env", "tm", "--quick", "--episodes", "3", "--run-name", "fake_tm_settle",
        "--line", str(line), "--port", str(g.port)]))
    rows = [json.loads(r) for r in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert "settled" not in rows[0]                       # the first run follows the countdown
    assert all(r.get("settled") for r in rows[1:])
    assert all(r["glitch_ticks"] == 0 for r in rows)
