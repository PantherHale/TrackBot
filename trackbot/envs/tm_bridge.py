"""
tm_bridge.py -- a small "telephone line" from Python to the real Trackmania game.

Adapted from Linesight (MIT License):
  https://github.com/Linesight-RL/linesight  (trackmania_rl/tmi_interaction/tminterface2.py
  and game_instance_manager.py).  Re-written and heavily commented for a beginner.

THE BIG PICTURE (read this first)
---------------------------------
  Trackmania Nations Forever (the game)
      + TMInterface (a mod by "donadigo" that lets scripts control the game)
      + Python_Link.as (a tiny plugin, in trackbot/tm_plugin/, that runs INSIDE TMInterface)
  The plugin opens a "socket" (think: a private phone line that only exists inside
  your own computer, address 127.0.0.1) and WAITS for Python to call.
  This file is the Python end of that phone line.

  The plugin is the boss of timing.  While the race runs, every so often (we choose
  how often) the game FREEZES and shouts "RUN STEP! race time is now T!".  It stays
  frozen until Python answers.  While frozen, Python can look at the car, press
  buttons, and only then say "ok, continue".  That makes learning perfectly
  repeatable: the game never moves on without us.

HOW THE GAME CLOCK WORKS
------------------------
  * The physics runs in "ticks" of 10 milliseconds (100 ticks per second).
  * race_time is in milliseconds.  It is NEGATIVE during the 3-2-1 countdown
    (about -2500 ... 0) and 0 means "GO!".
  * To act 20 times per second we ask for one RUN STEP every 50 ms of race time
    (set_on_step_period(50)).  During the countdown the plugin sends a step every
    tick (10 ms) no matter what.
  * set_speed(1.0) is normal speed, set_speed(10) is 10x faster, set_speed(0) pauses.

THE MESSAGE PROTOCOL  (all numbers are little-endian; "int32" = 4 bytes)
------------------------------------------------------------------------
  Direction: S->C = plugin (server) to Python (client),  C->S = Python to plugin.
  After every S->C message that says "(wait for ack)" the game is FROZEN until
  Python writes back that same int32 type number (see acknowledge()).

  id  name                            dir   payload after the id                    reply
  --  ------------------------------  ----  --------------------------------------  -------------------------
   1  SC_RUN_STEP_SYNC                S->C  int32 race_time_ms                      (wait for ack: write 1)
   2  SC_CHECKPOINT_COUNT_CHANGED     S->C  int32 current, int32 target             (wait for ack: write 2)
   3  SC_LAP_COUNT_CHANGED            S->C  int32 current, int32 target             (wait for ack: write 3)
   4  SC_REQUESTED_FRAME_SYNC         S->C  W*H*4 bytes of screenshot (BGRA)        (wait for ack: write 4)
   5  SC_ON_CONNECT_SYNC              S->C  nothing  ("hello, you connected")       (wait for ack: write 5)
   6  C_SET_SPEED                     C->S  float32 speed                           none
   7  C_REWIND_TO_STATE               C->S  int32 n, then n bytes of saved state    none
   8  C_REWIND_TO_CURRENT_STATE       C->S  nothing                                 none
   9  C_GET_SIMULATION_STATE          C->S  nothing                                 S->C: int32 n + n bytes
  10  C_SET_INPUT_STATE               C->S  4 x uint8: left,right,accelerate,brake  none
  11  C_GIVE_UP                       C->S  nothing  (restart the run)              none
  12  C_PREVENT_SIMULATION_FINISH     C->S  nothing  (don't let the race end)       none
  13  C_SHUTDOWN                      C->S  nothing  ("I'm hanging up")             none
  14  C_EXECUTE_COMMAND               C->S  int32 n, then n bytes of text           none
  15  C_SET_TIMEOUT                   C->S  uint32 milliseconds                     none
  16  C_RACE_FINISHED                 C->S  nothing                                 S->C: int32 (1 = finished)
  17  C_REQUEST_FRAME                 C->S  int32 width, int32 height               a type-4 message later
  18  C_RESET_CAMERA                  C->S  nothing                                 none
  19  C_SET_ON_STEP_PERIOD            C->S  int32 milliseconds                      none
  20  C_UNREQUEST_FRAME               C->S  nothing                                 none
  21  C_TOGGLE_INTERFACE              C->S  int32 (1 show / 0 hide the race UI)     none
  22  C_IS_IN_MENUS                   C->S  nothing                                 S->C: int32 (1 = in menus)
  23  C_GET_INPUTS                    C->S  nothing                                 S->C: int32 n + n bytes text

  Handshake: you connect -> the plugin sends type 5 -> you may send setup
  messages (timeouts, commands...) -> you write 5 back.  If you do not answer
  within the plugin's timeout (2000 ms by default!) the plugin HANGS UP on you.
  Use set_timeout() to make the timeout longer (connect() does this for you).

  The "state" blob (type 9 reply) is a raw copy of the game's memory about the car
  (about 8 KB).  The pip package `tminterface` knows its layout (SimStateData), so
  we hand the bytes to it instead of decoding them ourselves.

COORDINATES AND UNITS IN TRACKMANIA (TMNF)
------------------------------------------
  * Position: metres.  Y is UP (height).  X and Z are the flat ground plane.
  * Velocity: metres per second, same axes.   1 m/s = 3.6 km/h.
  * Angular velocity: radians per second.
  * rotation matrix: 3x3; the COLUMNS are the car's own axes written in world
    coordinates: column 0 = car "x" (sideways), column 1 = car "y" (up out of the
    roof), column 2 = car "z" (we believe FORWARD, see read_car()).  Linesight uses
    rotation.T to turn world vectors into "car's point of view" vectors.
  * Wheels: index 0..3 = front-left, front-right, rear-right, rear-left (believed).

TYPICAL USE (see test_tm_bridge_mock.py for a runnable example)
---------------------------------------------------------------
      bridge = TMBridge(port=8478)
      bridge.connect()                  # waits for the game, does the handshake
      bridge.set_speed(1.0)
      while True:
          msg = bridge.wait_for_run_step()     # game is now FROZEN at msg.race_time
          if msg.race_time >= 0:               # countdown is over
              car = read_car(bridge.get_simulation_state())
              ...decide...
              bridge.set_input(left=False, right=False, accelerate=True, brake=False)
          bridge.acknowledge(msg)              # unfreeze the game for 50 ms
"""

from __future__ import annotations

import socket
import struct
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, List, Optional, Sequence

import numpy as np

try:  # The pip package `tminterface` (by donadigo, GPL3) knows how to read the state bytes.
    from tminterface.structs import CheckpointData, SimStateData
except ImportError as _err:  # pragma: no cover - only if the package is missing
    raise ImportError("tm_bridge needs the pip package 'tminterface' (and its helper 'bytefield'). "
                      "See downloads/SECURITY_CHECK.md for the inspected copies.") from _err

HOST = "127.0.0.1"          # "this computer only" -- nothing leaves your machine.
DEFAULT_PORT = 8478         # Linesight's default (config user_config.base_tmi_port).
TICK_MS = 10                # one physics tick = 10 milliseconds of game time.


# ---------------------------------------------------------------------------
# 1. The list of message numbers.  They MUST match the enum in Python_Link.as.
# ---------------------------------------------------------------------------
class MessageType(IntEnum):
    SC_RUN_STEP_SYNC = 1
    SC_CHECKPOINT_COUNT_CHANGED_SYNC = 2
    SC_LAP_COUNT_CHANGED_SYNC = 3
    SC_REQUESTED_FRAME_SYNC = 4
    SC_ON_CONNECT_SYNC = 5
    C_SET_SPEED = 6
    C_REWIND_TO_STATE = 7
    C_REWIND_TO_CURRENT_STATE = 8
    C_GET_SIMULATION_STATE = 9
    C_SET_INPUT_STATE = 10
    C_GIVE_UP = 11
    C_PREVENT_SIMULATION_FINISH = 12
    C_SHUTDOWN = 13
    C_EXECUTE_COMMAND = 14
    C_SET_TIMEOUT = 15
    C_RACE_FINISHED = 16
    C_REQUEST_FRAME = 17
    C_RESET_CAMERA = 18
    C_SET_ON_STEP_PERIOD = 19
    C_UNREQUEST_FRAME = 20
    C_TOGGLE_INTERFACE = 21
    C_IS_IN_MENUS = 22
    C_GET_INPUTS = 23


@dataclass
class Message:
    """One 'event' announced by the game (the game is frozen until you acknowledge it).

    type       -- which kind of event (a MessageType).
    race_time  -- for RUN_STEP: the race clock in ms (negative during the countdown).
    current / target -- for CHECKPOINT / LAP events: checkpoints passed so far, and how
                  many are needed to finish.  current == target means FINISHED.
    frame      -- for REQUESTED_FRAME: the screenshot as a numpy array (H, W, 4) uint8.
    """
    type: MessageType
    race_time: int = 0
    current: int = 0
    target: int = 0
    frame: Optional[np.ndarray] = None

    @property
    def is_finish(self) -> bool:
        return self.type == MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC and self.current == self.target


# Console commands Linesight sends right after connecting.  They are plain TMInterface
# console commands (the same text you could type in the in-game console).
DEFAULT_SETUP_COMMANDS = (
    "set unfocused_fps_limit false",   # keep full speed even if the window is not in front
    "set skip_map_load_screens true",  # don't wait on loading screens
    "set disable_forced_camera true",  # don't let the game force a cinematic camera
    "set autorewind false",            # we do our own rewinding, TMInterface must not
    "set auto_reload_plugins false",   # don't reload the plugin (would drop our connection)
)


class TMBridge:
    """Python end of the phone line to Python_Link.as.  One TMBridge = one game window."""

    def __init__(self, port: int = DEFAULT_PORT, host: str = HOST):
        self.port = port
        self.host = host
        self.sock: Optional[socket.socket] = None
        self.registered = False          # True once connected (same word Linesight uses)
        self._frame_size = (0, 0)        # (W, H) of the last requested screenshot
        self.last_checkpoint = (0, 0)    # (current, target) from the latest checkpoint event
        self.finished = False            # becomes True when a finish event was seen

    # ------------------------------------------------------------------
    # Connecting and hanging up
    # ------------------------------------------------------------------
    def connect(self,
                wait_s: float = 60.0,
                io_timeout_s: float = 30.0,
                plugin_timeout_ms: int = 60_000,
                step_period_ms: int = 50,
                setup_commands: Sequence[str] = DEFAULT_SETUP_COMMANDS,
                handshake: bool = True) -> None:
        """Dial the plugin, do the handshake, and put the game in a known setup.

        wait_s            -- how long to keep retrying while the game/plugin isn't listening yet.
        io_timeout_s      -- Python gives up on a silent game after this many seconds.
        plugin_timeout_ms -- how long the PLUGIN waits for our answers before hanging up on us.
        step_period_ms    -- ask for a RUN STEP every N ms of race time (50 ms = 20 actions/sec).
                             Must be a multiple of 10 (the tick length).
        setup_commands    -- console commands to run once on connect.
        handshake         -- False = only open the socket (used by tests / manual control).
        """
        deadline = time.monotonic() + wait_s
        while True:
            try:
                sock = socket.create_connection((self.host, self.port), timeout=5.0)
                break
            except (ConnectionRefusedError, socket.timeout, OSError):
                if time.monotonic() > deadline:
                    raise ConnectionError(
                        f"Could not reach the Trackmania plugin on {self.host}:{self.port}. "
                        "Is the game running with TMInterface and Python_Link.as loaded, "
                        "and was it started with 'set custom_port %d'?" % self.port)
                time.sleep(0.5)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # send small messages at once
        sock.settimeout(io_timeout_s)
        self.sock = sock
        self.registered = True
        self.finished = False
        if not handshake:
            return

        # The plugin says hello (type 5).  If the game is still starting up it only says
        # hello once the main menu appears, so this read may take a while -> generous timeout.
        sock.settimeout(max(io_timeout_s, wait_s))
        hello = self.wait_message()
        if hello.type != MessageType.SC_ON_CONNECT_SYNC:
            raise ConnectionError(f"Expected the plugin hello (type 5) but got {hello.type!r}")
        sock.settimeout(io_timeout_s)

        # Setup messages are allowed BEFORE we answer the hello (the plugin is waiting for us).
        self.set_timeout(plugin_timeout_ms)
        self.set_on_step_period(step_period_ms)
        self.set_speed(1.0)
        for cmd in setup_commands:
            self.execute_command(cmd)
        self.acknowledge(hello)    # "ok, I'm ready" -> the game continues

    def close(self) -> None:
        """Politely hang up (tells the plugin to start listening for a new client)."""
        if self.sock is not None:
            try:
                self._send(struct.pack("<i", MessageType.C_SHUTDOWN))
            except OSError:
                pass
            try:
                self.sock.close()
            finally:
                self.sock = None
        self.registered = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------
    # Listening to the game  (the run-step loop lives on these)
    # ------------------------------------------------------------------
    def wait_message(self) -> Message:
        """Block until the game announces something, and return it as a Message.

        The game is FROZEN afterwards until you call acknowledge(message).
        """
        mtype = MessageType(self._read_int32())
        if mtype == MessageType.SC_RUN_STEP_SYNC:
            return Message(mtype, race_time=self._read_int32())
        if mtype in (MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC, MessageType.SC_LAP_COUNT_CHANGED_SYNC):
            cur = self._read_int32()
            tgt = self._read_int32()
            return Message(mtype, current=cur, target=tgt)
        if mtype == MessageType.SC_REQUESTED_FRAME_SYNC:
            w, h = self._frame_size
            raw = self._read_exact(w * h * 4)
            return Message(mtype, frame=np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 4)))
        return Message(mtype)   # SC_ON_CONNECT_SYNC has no payload

    def acknowledge(self, msg: Message) -> None:
        """Tell the game 'I'm done with this event, carry on'.  (Writes the type number back.)"""
        self._send(struct.pack("<i", int(msg.type)))

    def wait_for_run_step(self, on_checkpoint: Optional[Callable[[Message], None]] = None) -> Message:
        """Wait until the next RUN STEP.  Other events are handled for you on the way:

        * checkpoint events: remembered in self.last_checkpoint / self.finished, your optional
          on_checkpoint(msg) callback is called (the game is still frozen there, so you may
          read the state at the exact moment of the checkpoint), then they are acknowledged.
        * lap / frame / hello events: acknowledged immediately.

        The returned RUN STEP is NOT acknowledged yet.  Do your thinking (get state, set
        inputs...) and then call acknowledge(step).
        """
        while True:
            msg = self.wait_message()
            if msg.type == MessageType.SC_RUN_STEP_SYNC:
                return msg
            if msg.type == MessageType.SC_CHECKPOINT_COUNT_CHANGED_SYNC:
                self.last_checkpoint = (msg.current, msg.target)
                if msg.is_finish:
                    self.finished = True
                if on_checkpoint is not None:
                    on_checkpoint(msg)
            self.acknowledge(msg)

    # ------------------------------------------------------------------
    # Commands to the game  (fire-and-forget unless a reply is mentioned)
    # ------------------------------------------------------------------
    def set_speed(self, speed: float) -> None:
        """Game speed: 1.0 = real time, 10.0 = ten times faster, 0 = paused."""
        self._send(struct.pack("<if", MessageType.C_SET_SPEED, float(speed)))

    def set_input(self, left: bool, right: bool, accelerate: bool, brake: bool) -> None:
        """Press/release the 4 keyboard-style buttons.  They stay as set until you change them."""
        self._send(struct.pack("<iBBBB", MessageType.C_SET_INPUT_STATE,
                               int(bool(left)), int(bool(right)), int(bool(accelerate)), int(bool(brake))))

    def set_steer(self, steer: float, accelerate: bool, brake: bool, deadzone: float = 0.33) -> None:
        """Convenience: turn a steer number in [-1, 1] (-1 = full left) into left/right buttons.
        The plugin only has ON/OFF buttons (like a keyboard), so small values mean 'straight'."""
        self.set_input(left=steer < -deadzone, right=steer > deadzone, accelerate=accelerate, brake=brake)

    def get_simulation_state(self) -> SimStateData:
        """Ask the game for a full snapshot of the car and race, right now.  (Returns a reply.)"""
        self._send(struct.pack("<i", MessageType.C_GET_SIMULATION_STATE))
        n = self._read_int32()
        state = SimStateData(self._read_exact(n))
        # The checkpoint lists have a variable length; tell the parser how long they really are.
        state.cp_data.resize(CheckpointData.cp_states_field, state.cp_data.cp_states_length)
        state.cp_data.resize(CheckpointData.cp_times_field, state.cp_data.cp_times_length)
        return state

    def rewind_to_state(self, state: SimStateData) -> None:
        """Teleport the whole race back to a snapshot taken earlier with get_simulation_state()."""
        data = bytes(state.data)
        self._send(struct.pack("<ii", MessageType.C_REWIND_TO_STATE, len(data)) + data)

    def rewind_to_current_state(self) -> None:
        """Re-load the state the game is in right now (Linesight does this to 'settle' the game)."""
        self._send(struct.pack("<i", MessageType.C_REWIND_TO_CURRENT_STATE))

    def give_up(self) -> None:
        """Same as pressing Delete: restart the run from the start line (new countdown)."""
        self._send(struct.pack("<i", MessageType.C_GIVE_UP))

    respawn = give_up

    def prevent_simulation_finish(self) -> None:
        """Stop the race from ending when the finish line is crossed (keeps the game stepping)."""
        self._send(struct.pack("<i", MessageType.C_PREVENT_SIMULATION_FINISH))

    def execute_command(self, command: str) -> None:
        """Run a TMInterface console command, e.g. 'map C:\\\\path\\\\A01-Race.Challenge.Gbx' or 'cam 1'."""
        raw = command.encode("utf-8")
        self._send(struct.pack("<ii", MessageType.C_EXECUTE_COMMAND, len(raw)) + raw)

    def load_map(self, map_path: str) -> None:
        """Load a track file (.Challenge.Gbx) -- the same as typing 'map <path>' in the console."""
        self.execute_command(f"map {map_path}")

    def set_timeout(self, milliseconds: int) -> None:
        """How long the PLUGIN waits for one of our answers before it hangs up on us."""
        self._send(struct.pack("<iI", MessageType.C_SET_TIMEOUT, int(milliseconds)))

    def set_on_step_period(self, milliseconds: int) -> None:
        """Send a RUN STEP every N ms of race time (50 -> 20 per second).  Multiples of 10 only."""
        if milliseconds % TICK_MS != 0 or milliseconds <= 0:
            raise ValueError("step period must be a positive multiple of 10 ms")
        self._send(struct.pack("<ii", MessageType.C_SET_ON_STEP_PERIOD, int(milliseconds)))

    def race_finished(self) -> bool:
        """Has the car finished the race?  (Returns a reply.)"""
        self._send(struct.pack("<i", MessageType.C_RACE_FINISHED))
        return self._read_int32() > 0

    def is_in_menus(self) -> bool:
        """True while the game is sitting in its menus (no map loaded).  (Returns a reply.)"""
        self._send(struct.pack("<i", MessageType.C_IS_IN_MENUS))
        return self._read_int32() > 0

    def get_inputs(self) -> str:
        """Text list of all inputs recorded so far in this run (TMInterface .inputs format)."""
        self._send(struct.pack("<i", MessageType.C_GET_INPUTS))
        n = self._read_int32()
        return self._read_exact(n).decode("utf-8")

    def toggle_interface(self, show: bool) -> None:
        """Show/hide the race HUD (hiding it makes screenshots cleaner)."""
        self._send(struct.pack("<ii", MessageType.C_TOGGLE_INTERFACE, int(bool(show))))

    def reset_camera(self) -> None:
        self._send(struct.pack("<i", MessageType.C_RESET_CAMERA))

    def request_frame(self, width: int, height: int) -> None:
        """Ask for a screenshot of the next step; it arrives as a SC_REQUESTED_FRAME_SYNC event."""
        self._frame_size = (int(width), int(height))
        self._send(struct.pack("<iii", MessageType.C_REQUEST_FRAME, int(width), int(height)))

    def unrequest_frame(self) -> None:
        self._send(struct.pack("<i", MessageType.C_UNREQUEST_FRAME))

    # ------------------------------------------------------------------
    # Low-level socket helpers (you normally never touch these)
    # ------------------------------------------------------------------
    def _send(self, data: bytes) -> None:
        if self.sock is None:
            raise ConnectionError("TMBridge is not connected (call connect() first)")
        self.sock.sendall(data)

    def _read_exact(self, n: int) -> bytes:
        """Read exactly n bytes (TCP may deliver them in pieces, so we loop)."""
        if self.sock is None:
            raise ConnectionError("TMBridge is not connected (call connect() first)")
        chunks: List[bytes] = []
        remaining = n
        while remaining > 0:
            chunk = self.sock.recv(remaining)
            if not chunk:
                raise ConnectionError("The game closed the connection")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _read_int32(self) -> int:
        return struct.unpack("<i", self._read_exact(4))[0]


# ---------------------------------------------------------------------------
# 2. Turning the raw game snapshot into plain numbers
# ---------------------------------------------------------------------------
def read_car(state: SimStateData) -> dict:
    """Pick the useful facts out of a SimStateData and return an ordinary dict.

    Units: metres, metres/second, radians, milliseconds.  World axes: Y is UP.

      position          (x, y, z)  metres.  y = height above the map's zero level.
      velocity          (x, y, z)  m/s in WORLD axes.
      speed_ms / speed_kmh         length of the velocity vector.
      forward_speed_ms             part of the speed pointing where the car's nose points
                                   (negative = rolling backwards).
      rotation          3x3 list.  Columns = car axes in world coordinates.
      right / up / forward         the three car axes as (x, y, z) unit vectors
                                   (= columns 0, 1, 2 of the rotation matrix).
      yaw               radians, heading on the ground: atan2(forward_x, forward_z).
                        0 = nose along +Z, grows towards +X.  Wraps at +-pi.
      pitch, roll       radians (nose up positive-ish / lean) from the game's own formula.
      angular_velocity  (x, y, z) rad/s, world axes.
      wheels_on_ground  [FL, FR, RR, RL] list of 4 bools (True = tyre touches the road).
      wheels_sliding    [..4 bools..] True = that tyre is skidding.
      gear              int (0..5ish), rpm float.
      steer_input / gas_input / brake_input   what the game currently applies (floats).
      race_time_ms      int. Negative during the countdown, 0 = GO.
      cp_count          checkpoints passed so far (finish line counts as the last one).
      cp_target         checkpoints needed to finish (0 if the list isn't available).
      finished          True once the race is finished.
      respawns          number of respawns so far.

    NOTE (uncertain until tested in the real game): that the car's nose is column 2
    ('forward').  Sanity check: while accelerating forward_speed_ms must be POSITIVE.
    If it is negative, swap in -forward (and report it!).
    """
    cur = state.dyna.current_state
    rot = np.array(cur.rotation.to_numpy(), dtype=np.float64).reshape(3, 3)
    pos = tuple(float(v) for v in cur.position)
    vel = np.array([float(v) for v in cur.linear_speed], dtype=np.float64)
    ang = tuple(float(v) for v in cur.angular_speed)

    right, up, forward = rot[:, 0], rot[:, 1], rot[:, 2]
    speed = float(np.linalg.norm(vel))
    yaw = float(np.arctan2(forward[0], forward[2]))
    ypr = state.yaw_pitch_roll          # the game's own formula: [yaw, pitch, roll]

    wheels = [state.simulation_wheels[i].real_time_state for i in range(4)]
    mobil = state.scene_mobil
    pinfo = state.player_info
    cp_times = state.cp_data.cp_times_length if state.cp_data is not None else 0

    return {
        "position": pos,
        "velocity": tuple(float(v) for v in vel),
        "speed_ms": speed,
        "speed_kmh": speed * 3.6,
        "forward_speed_ms": float(vel @ forward),
        "rotation": rot.tolist(),
        "right": tuple(float(v) for v in right),
        "up": tuple(float(v) for v in up),
        "forward": tuple(float(v) for v in forward),
        "yaw": yaw,
        "pitch": float(ypr[1]),
        "roll": float(ypr[2]),
        "angular_velocity": ang,
        "wheels_on_ground": [bool(w.has_ground_contact) for w in wheels],
        "wheels_sliding": [bool(w.is_sliding) for w in wheels],
        "gear": int(mobil.engine.gear),
        "rpm": float(mobil.engine.actual_rpm),
        "steer_input": float(mobil.input_steer),
        "gas_input": float(mobil.input_gas),
        "brake_input": float(mobil.input_brake),
        "race_time_ms": int(state.race_time),
        "cp_count": int(pinfo.cur_cp_count),
        "cp_target": int(cp_times),
        "finished": bool(pinfo.race_finished),
        "respawns": int(state.num_respawns),
    }
