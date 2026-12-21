# tm_env.py — the REAL Trackmania as a world for the bot.
# It speaks exactly the same language as the practice world (sim_track.py):
#   obs, info = env.reset()
#   obs, reward, terminated, truncated, info = env.step(action)
# Same 26 numbers (features.py), same 6 buttons (config.ACTIONS), same reward,
# same 3 ways a run ends. So train.py doesn't care which world it's in.
#
# How one step works (20 times per second of GAME time):
#   1. the game is FROZEN at a "run step" (the plugin waits for us)
#   2. we press the buttons the brain chose (set_input)
#   3. we say "continue" -> the game runs 50 ms (5 physics ticks) and freezes again
#   4. we read the car (position, speed...) and turn it into the 26 numbers
# Because the game waits for us, the brain can take its time to learn between
# steps without the car crashing meanwhile.
#
# Starting a run: the first time, we restart the race and wait for the "GO!"
# (race time 0), then save a snapshot of that moment. Every next run, we simply
# teleport back to that snapshot (rewind_to_state): no countdown, no menus.

import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

from config import Settings, actions_for
from features import RefLine, build_observation, speedslide_quality, step_reward
from envs.tm_bridge import DEFAULT_PORT, TMBridge, read_car

# Racing lines + calibration live here. Tests point TRACKBOT_LINES_DIR elsewhere so they
# never overwrite your real game's calibration.
LINES_DIR = Path(os.environ.get("TRACKBOT_LINES_DIR", Path(__file__).resolve().parents[1] / "lines"))
CALIBRATION = LINES_DIR / "calibration.json"

# Measured 2026-12-10 under PC load: when the game sat frozen for seconds before a run (the
# trainer waiting for its lessons), the first step it ran lost our buttons (34 of 36 such
# runs glitched, 1 of 10 runs that came straight after an exam, which has no wait). So after
# a freeze longer than SETTLE_AFTER_S, reset() first lets the game run SETTLE_STEPS idle
# steps at the start line, then starts the run as always.
SETTLE_AFTER_S = 0.5
SETTLE_STEPS = 4


def load_calibration():
    """flip_z: Trackmania's ground axes may be mirrored compared to our maths
    (x right, y up, angles counter-clockwise). tm_check.py measures it once
    by steering left and checking which way the heading turns."""
    if CALIBRATION.exists():
        return json.loads(CALIBRATION.read_text())
    return {"flip_z": False, "measured": False}


def ground_xy(position, flip_z):
    """3D game position (x, y=height, z) -> 2D point on the ground for our maths."""
    x, _, z = position
    return (x, -z if flip_z else z)


def slide_speeds(car):
    """What the speedslide bonus needs (features.step_reward), from read_car()'s dict: the
    car's sideways and forward speed in its OWN 3D frame (m/s; exact on a ramp too, like
    Linesight's) and its 4 tyres on the ground (1/0)."""
    vel = np.asarray(car["velocity"], dtype=np.float64)
    return {"v_side": float(vel @ np.asarray(car["right"])),
            "v_fwd": float(vel @ np.asarray(car["forward"])),
            "wheels": [float(w) for w in car["wheels_on_ground"]]}


def slide_quality(car):
    """Linesight's speedslide quality right now (features.speedslide_quality): 1 = perfect.
    0 unless all 4 tyres are on the ground, like the bonus."""
    s = slide_speeds(car)
    return speedslide_quality(s["v_side"], s["v_fwd"]) if min(s["wheels"]) >= 1 else 0.0


BUTTONS = ("left", "right", "up", "down")
_PRESS = re.compile(r"^(\d+(?:\.\d+)?)(?:-(\d+(?:\.\d+)?))?\s+press\s+(left|right|up|down)$")


def glitch_mask(text, pressed, step_ms=50, tick_ms=10):
    """Compare the game's own record of the buttons (get_inputs text, lines like
    '0.20-7.55 press up', or '8.85 press up' when still held at the end) with what we pressed
    at each step: [(left, right, up, down), ...]. Returns one bool per 10 ms tick of the run:
    True where the game applied other buttons. The last step is skipped: it may stop early
    at the finish line. Lines in any other form are ignored."""
    per_step = step_ms // tick_ms
    n = (len(pressed) - 1) * per_step
    if n <= 0:
        return np.zeros(0, dtype=bool)
    ours = np.repeat(np.asarray(pressed[:-1], dtype=bool).reshape(-1, 4), per_step, axis=0)
    game = np.zeros_like(ours)
    for line in text.splitlines():
        m = _PRESS.match(line.strip())
        if not m:
            continue
        lo = round(float(m.group(1)) * 1000) // tick_ms
        hi = n if m.group(2) is None else round(float(m.group(2)) * 1000) // tick_ms
        if lo < min(hi, n):
            game[lo:min(hi, n), BUTTONS.index(m.group(3))] = True
    return (game != ours).any(axis=1)


def count_glitches(text, pressed, step_ms=50, tick_ms=10):
    """How many 10 ms ticks differ (0 = the game applied exactly our buttons)."""
    return int(glitch_mask(text, pressed, step_ms, tick_ms).sum())


class TrackmaniaEnv:
    STEP_MS = 50                      # one decision every 50 ms of game time

    def __init__(self, settings=None, line_path=None, game_speed=4.0, port=DEFAULT_PORT,
                 map_path=None):
        if not line_path:
            raise ValueError("Trackmania needs a racing line: record one with "
                             "trackbot\\record_line.py, then pass --line trackbot\\lines\\<name>.npy")
        self.settings = settings or Settings()
        self.actions = actions_for(self.settings)          # 6 buttons, or 12 in technique mode
        self.idle = tuple(0 for _ in self.actions[0])       # "nothing pressed" in that format
        self.calib = load_calibration()
        raw = np.load(line_path)                               # N x 3 positions (x, y, z)
        self.min_height = float(raw[:, 1].min())
        self.line = RefLine([ground_xy(p, self.calib["flip_z"]) for p in raw],
                            heights=raw[:, 1])                 # the road's height, for 3D vision
        self.finish_s = self.line.length - 2.0

        self.bridge = TMBridge(port=port)
        print(f"Connecting to Trackmania on port {port} (start the game + plugin if you haven't)...")
        self.bridge.connect(step_period_ms=self.STEP_MS)
        if map_path:
            self.bridge.load_map(map_path)
        self.bridge.set_speed(game_speed)
        self.start_state = None
        self.msg = None                                        # the step we are frozen at
        self._frozen_at = time.monotonic()                     # ...and since when (wall clock)
        self.settled_now = False                               # this run began with a settle (see reset)
        self.finish_ms = None                                  # the game's time at the finish line
        self.pressed = None                                    # our buttons this run (input_glitches)
        self.glitch_at_s = None                                # race time of the first wrong tick

    # -- the two standard methods -------------------------------------------
    def reset(self, seed=None, start=None):
        """start=None: the start line. start=a snapshot(): continue from that saved moment."""
        b = self.bridge
        b.finished = False
        self.finish_ms = None
        self.settled_now = False
        if self.start_state is None:
            self._capture_start()                              # the very first run: find GO!
        else:
            self._settle_if_frozen_long()                      # the game waited long: settle it first
            if start is not None:
                return self._restore(start)
        b.set_input(False, False, False, False)
        # EVERY run, the first one too, starts from the saved GO! moment. The game applies a
        # rewind AT ONCE, at the step it is frozen at: stay frozen there, so the first button
        # counts from race time 0. (Measured 2026-12-10: "continue" here ran one hidden 50 ms
        # step with no buttons, so every lap started 50 ms late and our clock read 50 ms short.
        # And the live first run after the countdown drifts 0.1 m from rewound runs by 2.7 s,
        # so its buttons would not replay: now all runs start the same way.)
        b.rewind_to_state(self.start_state)
        self.pressed = []                                      # our buttons, step by step (glitch check)
        self.line.reset()
        self.steps = 0
        self.last_action = self.idle
        self.stuck_steps = 0
        self.game_state = b.get_simulation_state()
        car = read_car(self.game_state)
        self.prev_yaw = self._yaw2d(car)
        self.yaw_before = self.prev_yaw
        obs, self.s, self.lateral = build_observation(self.line, self._car(car), self.last_action,
                                                      self.settings)
        self.best_s = self.s
        self.path = [self.xy]
        return obs, self._info(car, False)

    # -- Go-Explore: save a moment, come back to it later -------------------------
    def snapshot(self):
        """The game's own snapshot of this moment (read anyway every step, so it costs nothing)
        plus our bookkeeping: time so far, where we are on the line, the last button."""
        return {"game": self.game_state, "steps": self.steps, "last_action": self.last_action,
                "line_at": self.line._last, "yaw_before": self.yaw_before,
                "best_s": self.best_s, "stuck_steps": self.stuck_steps}

    def _restore(self, snap):
        b = self.bridge
        b.set_input(False, False, False, False)
        b.rewind_to_state(snap["game"])                        # teleport the whole race
        # No "continue": we stay frozen AT the saved moment, so the clock (steps) and the game
        # agree, and the saved buttons + new buttons replay the very same lap from the start.
        self.finish_ms = None
        self.pressed = None          # the game's record before this point is another run's: no check
        self.steps = snap["steps"]
        self.last_action = snap["last_action"]
        self.best_s, self.stuck_steps = snap["best_s"], snap["stuck_steps"]   # same "stuck" timer
        self.line._last = snap["line_at"]
        self.game_state = b.get_simulation_state()
        car = read_car(self.game_state)
        self.prev_yaw = self.yaw_before = snap["yaw_before"]  # so the turning rate reads the same
        obs, self.s, self.lateral = build_observation(self.line, self._car(car), self.last_action,
                                                      self.settings)
        self.path = [self.xy]
        return obs, self._info(car, False)

    def step(self, action):
        self.send(action)
        return self.receive()

    # step() in two halves:  env.send(button)  ...other work...  env.receive().
    # Measured 2026-12-10: the game keeps a real-time schedule (at speed 4, 50 ms of race in
    # 12.5 ms of wall time). If our work per step takes LONGER than that, it falls behind,
    # catches up in bursts, and drops held buttons for 1-3 ticks in those bursts; a glitch
    # can even fire again in the next run. Sending early does not help: what keeps laps clean
    # is a game speed slow enough that one step (50 ms / speed) outlasts our work per step.
    # (With async_learn the lessons run in their own thread, learner.py: our work per step is
    #  then only picking a button, a few ms.)
    def send(self, action):
        """Press the buttons for the next 50 ms and let the game drive them right away."""
        b = self.bridge
        prev_steer = self.last_action[0]
        self.last_action = self.actions[int(action)]
        steer, gas = self.last_action[0], self.last_action[1]
        # wiggle cost: paid in receive() for this step, when the steering key differs from the step before
        self._steer_pen = (getattr(self.settings, "steer_change_cost", 0.0) if steer != prev_steer else 0.0)
        brake = self.last_action[2] if len(self.last_action) > 2 else 0
        keys = (steer < 0, steer > 0, bool(gas), bool(brake))
        b.set_input(*keys)
        if self.pressed is not None:
            self.pressed.append(keys)
        msg, self.msg = self.msg, None                         # "continue" for the frozen step
        if msg is not None:
            b.acknowledge(msg)

    def input_glitches(self):
        """How many 10 ms ticks of this run the game applied OTHER buttons than we pressed,
        read from the game's own input record (0 = clean). None when it can't be checked:
        a run that started from a Go-Explore point, or the game is not frozen at a step.
        Also sets glitch_at_s: the race time of the first wrong tick (None if clean)."""
        self.glitch_at_s = None
        if not self.pressed or self.msg is None:
            return None
        wrong = glitch_mask(self.bridge.get_inputs(), self.pressed, self.STEP_MS)
        if wrong.any():
            self.glitch_at_s = round(int(wrong.argmax()) * 0.01, 2)     # ticks are 10 ms
        return int(wrong.sum())

    def receive(self):
        """Wait until the game has driven those 50 ms (frozen again), then read the result."""
        b = self.bridge
        brake = self.last_action[2] if len(self.last_action) > 2 else 0
        self._wait_step()
        self.steps += 1

        self.game_state = b.get_simulation_state()
        car = read_car(self.game_state)
        self.yaw_before = self.prev_yaw
        old_s = self.s
        obs, self.s, self.lateral = build_observation(self.line, self._car(car), self.last_action,
                                                      self.settings)
        reward = step_reward(self.s - old_s, self.settings, self.lateral, brake, car=slide_speeds(car))
        reward -= getattr(self, "_steer_pen", 0.0)
        self._steer_pen = 0.0
        self.path.append(self.xy)

        terminated = truncated = False
        finished = b.finished or car["finished"]
        if finished:                                           # 1. crossed the finish
            reward += self.settings.finish_bonus
            terminated = True
        if self.s > self.best_s + 0.5:
            self.best_s, self.stuck_steps = self.s, 0
        else:
            self.stuck_steps += 1
        fell = car["position"][1] < self.min_height - 15.0     # fell off the map
        if not finished and (fell or self.stuck_steps * 0.05 >= self.settings.stuck_seconds):
            reward -= self.settings.stuck_penalty              # 2. stuck / fell: ends for real
            terminated = True
        if not terminated and self.steps * 0.05 >= self.settings.time_limit_s:
            truncated = True                                   # 3. out of time: cut short
        info = self._info(car, finished)
        if terminated or truncated:                            # why it ended, for the lap's row
            info["end"] = ("finish" if finished else "fell" if fell else
                           "stuck" if terminated else "time")
        return obs, float(reward), terminated, truncated, info

    def close(self):
        try:
            if self.msg is not None:
                self.bridge.set_input(False, False, False, False)
                if self.start_state is not None:
                    # Leave the car back at the start, never on the finish line: otherwise
                    # the game shows its end screen and waits for a click on "Improve".
                    self.bridge.rewind_to_state(self.start_state)
                self.bridge.acknowledge(self.msg)
                self.msg = None
        except OSError:
            pass
        finally:
            self.bridge.close()

    # -- helpers ----------------------------------------------------------------
    def _continue(self):
        """Say "continue" for the step we're frozen at (exactly once), then wait for the next one."""
        msg, self.msg = self.msg, None
        if msg is not None:
            self.bridge.acknowledge(msg)
        self._wait_step()

    def _wait_step(self):
        self.msg = self.bridge.wait_for_run_step(self._on_checkpoint)
        self._frozen_at = time.monotonic()                     # frozen again from now on

    def _settle_if_frozen_long(self):
        """After a long freeze, the first step the game runs loses our buttons (see
        SETTLE_AFTER_S). So let that step, and a few more, happen at the start line with
        nothing pressed: the car stands still there, so there is nothing to cross or hit.
        reset() then rewinds to the start (or to a Go-Explore point) as always."""
        if self.msg is None or time.monotonic() - self._frozen_at < SETTLE_AFTER_S:
            return
        b = self.bridge
        b.rewind_to_state(self.start_state)
        for _ in range(SETTLE_STEPS):
            b.set_input(False, False, False, False)
            self._continue()
        b.finished, self.finish_ms = False, None               # (nothing was crossed: to be sure)
        self.settled_now = True

    def _capture_start(self):
        """Restart the race, wait for GO!, and save that moment as the start snapshot.
        We only trust a GO! that comes AFTER a countdown: a step that was already on its
        way before the restart (mid-race) must not become the start snapshot."""
        b = self.bridge
        b.give_up()
        seen_countdown = False
        while True:
            self._continue()
            if self.msg.race_time < 0:
                seen_countdown = True
                b.set_input(False, False, False, False)
            elif seen_countdown:
                break
        self.start_state = b.get_simulation_state()

    def _on_checkpoint(self, msg):
        if msg.is_finish:
            # The game is frozen at the very tick the car crossed the line: its race clock
            # there is the official lap time (10 ms steps), finer than our 50 ms steps.
            self.finish_ms = int(self.bridge.get_simulation_state().race_time)
            # Don't let the game show its end screen: we rewind ourselves.
            self.bridge.prevent_simulation_finish()

    def _yaw2d(self, car):
        fx, _, fz = car["forward"]
        if self.calib["flip_z"]:
            fz = -fz
        return math.atan2(fz, fx)                              # heading on our 2D ground

    def _car(self, car):
        """Turn read_car()'s 3D facts into the same dict the simulator gives features.py."""
        self.xy = ground_xy(car["position"], self.calib["flip_z"])
        yaw = self._yaw2d(car)
        # Turning rate measured from how much the heading changed since last step:
        # works whatever way the game's axes point.
        d = (yaw - self.prev_yaw + math.pi) % (2 * math.pi) - math.pi
        self.prev_yaw = yaw
        vel = np.asarray(car["velocity"])
        vx, vz = vel[0], (-vel[2] if self.calib["flip_z"] else vel[2])
        c, s = math.cos(yaw), math.sin(yaw)
        return {
            "xy": self.xy, "yaw": yaw,
            "v_fwd": vx * c + vz * s, "v_side": -vx * s + vz * c,
            "v_up": float(vel @ np.asarray(car["up"])),
            "yaw_rate": d / 0.05,
            "wheels": [float(w) for w in car["wheels_on_ground"]],
            "gear": car["gear"],
            "sliding": [float(w) for w in car["wheels_sliding"]],   # the game's own "tyre skids" flag
            "height": float(car["position"][1]),                    # for 3D vision
        }

    def _info(self, car, finished):
        a = self.last_action
        return {
            "progress": min(1.0, max(0.0, self.s / self.finish_s)) if not finished else 1.0,
            "progress_m": self.s,
            "finished": bool(finished),
            # a finished lap: the game's own time at the line; otherwise our 50 ms steps
            "race_time_s": (self.finish_ms / 1000 if finished and self.finish_ms is not None
                            else self.steps * 0.05),
            "speed_kmh": car["speed_kmh"],
            "xy": self.xy,
            # for the technique monitor (techniques.py)
            "tyres_sliding": sum(bool(w) for w in car["wheels_sliding"]),
            "wheels_down": sum(bool(w) for w in car["wheels_on_ground"]),
            "steer": a[0], "brake": a[2] if len(a) > 2 else 0,
            "slide_q": slide_quality(car),                   # speedslide quality (1 = perfect)
            "lateral_m": self.lateral,                       # metres beside the line (+ = left)
            "travel_deg": self._travel_deg(car),             # moving along the line = 0
        }

    def _travel_deg(self, car):
        """The direction the car is MOVING, against the line where it is, in degrees
        (0 = along the line, + = towards its left). Read from the velocity, not from where
        the nose points, so it is right in a slide and in the air too: at take-off it says
        where the jump will go."""
        vel = car["velocity"]
        vx, vz = vel[0], (-vel[2] if self.calib["flip_z"] else vel[2])
        if math.hypot(vx, vz) < 1.0:                           # standing still: no direction
            return 0.0
        k = min(self.line._last, len(self.line.headings) - 1)
        d = math.atan2(vz, vx) - self.line.headings[k]
        return math.degrees((d + math.pi) % (2 * math.pi) - math.pi)

    def map_data(self):
        return {"track": self.line.points[::4].round(2).tolist(), "width": None}
