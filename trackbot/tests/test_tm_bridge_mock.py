"""Tests for envs/tm_bridge.py using a FAKE plugin (no game needed).

The fake plugin below is a tiny socket server that speaks the same byte protocol as
Python_Link.as.  It records every command it receives so the tests can check that
TMBridge wrote exactly the right bytes, and it can announce RUN STEP / checkpoint
events the way the real plugin does.
"""
import socket
import struct
import threading
import queue

import numpy as np
import pytest

from envs.tm_bridge import MessageType as M, TMBridge, read_car
from tminterface import constants as C
from tminterface.structs import SimStateData


def make_state(race_time=1230, cp=2, finished=False) -> bytes:
    """Build a fake game snapshot (same binary layout the real game sends)."""
    s = SimStateData()
    s.flags = C.SIM_HAS_TIMERS | C.SIM_HAS_DYNA | C.SIM_HAS_SCENE_MOBIL | \
        C.SIM_HAS_SIMULATION_WHEELS | C.SIM_HAS_PLAYER_INFO
    cur = s.dyna.current_state
    cur.position = [10.0, 9.0, 30.0]
    cur.linear_speed = [0.0, 0.0, 20.0]
    cur.angular_speed = [0.0, 0.5, 0.0]
    cur.rotation = np.eye(3)
    s.player_info.race_time = race_time
    s.player_info.cur_cp_count = cp
    s.player_info.race_finished = finished
    s.scene_mobil.engine.gear = 3
    s.scene_mobil.engine.actual_rpm = 7000.0
    for i in (0, 1):                       # only the two front wheels touch the ground
        s.simulation_wheels[i].real_time_state.has_ground_contact = True
    return bytes(s.data)


class FakePlugin:
    """Plays the role of Python_Link.as on a random free localhost port."""

    # payload sizes of client->server messages, to parse the byte stream like the real plugin
    def __init__(self, state_bytes: bytes):
        self.state_bytes = state_bytes
        self.server = socket.socket()
        self.server.bind(("127.0.0.1", 0))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        self.received = queue.Queue()      # (name, payload) of every client command
        self.acks = queue.Queue()          # type numbers the client wrote back
        self.conn = None
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    # ---- server side plumbing --------------------------------------------------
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

    def _serve(self):
        try:
            self.conn, _ = self.server.accept()
            self.conn.sendall(struct.pack("<i", M.SC_ON_CONNECT_SYNC))     # the hello
            while True:
                t = self._i32()
                if t in (M.SC_RUN_STEP_SYNC, M.SC_CHECKPOINT_COUNT_CHANGED_SYNC,
                         M.SC_LAP_COUNT_CHANGED_SYNC, M.SC_ON_CONNECT_SYNC):
                    self.acks.put(t)
                elif t == M.C_SET_SPEED:
                    self.received.put(("set_speed", struct.unpack("<f", self._read(4))[0]))
                elif t == M.C_SET_INPUT_STATE:
                    self.received.put(("set_input", tuple(self._read(4))))
                elif t == M.C_GET_SIMULATION_STATE:
                    self.conn.sendall(struct.pack("<i", len(self.state_bytes)) + self.state_bytes)
                    self.received.put(("get_state", None))
                elif t == M.C_REWIND_TO_STATE:
                    n = self._i32()
                    self.received.put(("rewind", self._read(n)))
                elif t == M.C_EXECUTE_COMMAND:
                    n = self._i32()
                    self.received.put(("command", self._read(n).decode()))
                elif t == M.C_SET_TIMEOUT:
                    self.received.put(("timeout", struct.unpack("<I", self._read(4))[0]))
                elif t == M.C_SET_ON_STEP_PERIOD:
                    self.received.put(("step_period", self._i32()))
                elif t == M.C_RACE_FINISHED:
                    self.conn.sendall(struct.pack("<i", 1))
                    self.received.put(("race_finished", None))
                elif t == M.C_IS_IN_MENUS:
                    self.conn.sendall(struct.pack("<i", 0))
                elif t in (M.C_GIVE_UP, M.C_REWIND_TO_CURRENT_STATE, M.C_PREVENT_SIMULATION_FINISH):
                    self.received.put((M(t).name, None))
                elif t == M.C_SHUTDOWN:
                    self.received.put(("shutdown", None))
                    return
                else:
                    self.received.put(("UNKNOWN", t))
        except (EOFError, OSError):
            pass

    # ---- things the real game would announce ------------------------------------
    def announce_run_step(self, race_time):
        self.conn.sendall(struct.pack("<ii", M.SC_RUN_STEP_SYNC, race_time))

    def announce_checkpoint(self, current, target):
        self.conn.sendall(struct.pack("<iii", M.SC_CHECKPOINT_COUNT_CHANGED_SYNC, current, target))

    def get(self, timeout=5):
        return self.received.get(timeout=timeout)


@pytest.fixture
def plugin():
    p = FakePlugin(make_state())
    yield p
    p.server.close()


@pytest.fixture
def bridge(plugin):
    b = TMBridge(port=plugin.port)
    b.connect(wait_s=5, io_timeout_s=5)
    yield b
    b.close()


def test_handshake_setup_and_ack(plugin):
    b = TMBridge(port=plugin.port)
    b.connect(wait_s=5, io_timeout_s=5, plugin_timeout_ms=45000, step_period_ms=50)
    try:
        assert b.registered
        # The setup messages arrive BEFORE the hello is acknowledged, in this order.
        assert plugin.get() == ("timeout", 45000)
        assert plugin.get() == ("step_period", 50)
        assert plugin.get() == ("set_speed", 1.0)
        cmds = []
        while len(cmds) < 5:
            name, val = plugin.get()
            assert name == "command"
            cmds.append(val)
        assert "set autorewind false" in cmds
        assert plugin.acks.get(timeout=5) == M.SC_ON_CONNECT_SYNC   # hello answered
    finally:
        b.close()
    assert plugin.get()[0] == "shutdown"


def drain_setup(plugin):
    for _ in range(3 + 5):
        plugin.get()
    assert plugin.acks.get(timeout=5) == M.SC_ON_CONNECT_SYNC   # the hello answer


def test_set_speed_and_set_input(plugin, bridge):
    drain_setup(plugin)
    bridge.set_speed(2.5)
    assert plugin.get() == ("set_speed", 2.5)
    bridge.set_input(left=True, right=False, accelerate=True, brake=False)
    assert plugin.get() == ("set_input", (1, 0, 1, 0))
    bridge.set_steer(0.9, accelerate=True, brake=False)       # right
    assert plugin.get() == ("set_input", (0, 1, 1, 0))
    bridge.set_steer(0.1, accelerate=False, brake=True)       # inside dead zone: straight
    assert plugin.get() == ("set_input", (0, 0, 0, 1))


def test_state_round_trip_and_read_car(plugin, bridge):
    drain_setup(plugin)
    state = bridge.get_simulation_state()
    car = read_car(state)
    assert car["position"] == pytest.approx((10.0, 9.0, 30.0))
    assert car["velocity"] == pytest.approx((0.0, 0.0, 20.0))
    assert car["speed_kmh"] == pytest.approx(72.0)
    assert car["forward_speed_ms"] == pytest.approx(20.0)
    assert car["yaw"] == pytest.approx(0.0)
    assert car["wheels_on_ground"] == [True, True, False, False]
    assert car["gear"] == 3 and car["rpm"] == pytest.approx(7000.0)
    assert car["race_time_ms"] == 1230
    assert car["cp_count"] == 2 and car["finished"] is False
    assert car["angular_velocity"] == pytest.approx((0.0, 0.5, 0.0))

    # rewinding sends back exactly the same bytes that the state came from
    bridge.rewind_to_state(state)
    assert plugin.get()[0] == "get_state"
    name, payload = plugin.get()
    assert name == "rewind" and payload == plugin.state_bytes


def test_run_step_loop_and_finish_detection(plugin, bridge):
    drain_setup(plugin)
    seen_cp = []

    plugin.announce_run_step(-100)
    step = bridge.wait_for_run_step()
    assert step.race_time == -100
    bridge.acknowledge(step)
    assert plugin.acks.get(timeout=5) == M.SC_RUN_STEP_SYNC

    # A checkpoint event arrives before the next run step; the bridge handles it.
    plugin.announce_checkpoint(1, 3)
    plugin.announce_run_step(50)
    step = bridge.wait_for_run_step(on_checkpoint=seen_cp.append)
    assert step.race_time == 50
    assert bridge.last_checkpoint == (1, 3) and not bridge.finished
    assert plugin.acks.get(timeout=5) == M.SC_CHECKPOINT_COUNT_CHANGED_SYNC
    assert len(seen_cp) == 1 and not seen_cp[0].is_finish
    bridge.acknowledge(step)

    # Finish = current == target.
    plugin.announce_checkpoint(3, 3)
    plugin.announce_run_step(100)
    bridge.wait_for_run_step()
    assert bridge.finished and bridge.last_checkpoint == (3, 3)


def test_misc_commands(plugin, bridge):
    drain_setup(plugin)
    bridge.execute_command("cam 1")
    assert plugin.get() == ("command", "cam 1")
    bridge.give_up()
    assert plugin.get() == ("C_GIVE_UP", None)
    bridge.rewind_to_current_state()
    assert plugin.get() == ("C_REWIND_TO_CURRENT_STATE", None)
    assert bridge.race_finished() is True
    assert bridge.is_in_menus() is False
    with pytest.raises(ValueError):
        bridge.set_on_step_period(55)
