# sim_track.py — a small, fast PRACTICE WORLD for the bot.
# It is NOT Trackmania and doesn't copy it: it's a simple top-down track with
# a car that has grip, sliding and walls. Why have it?
#   * it runs ~50x faster than the real game, so we can test the whole bot
#     (brain, memory, reward, logging, dashboard) in minutes;
#   * it speaks EXACTLY the same language as the real game environment
#     (tm_env.py): same 26 inputs, same 6 buttons, same reward, same run ends.
# When the bot learns here, we know every piece works. Then we swap the world.
#
# The "env" contract (same as Gymnasium, which you used with CartPole):
#   obs, info = env.reset()
#   obs, reward, terminated, truncated, info = env.step(action)

import math

import numpy as np

from config import Settings, actions_for
from envs.circuits import CIRCUITS, make_circuit
from features import RefLine, build_observation, step_reward


def parse_track(value):
    """'7' or 7 -> 7 (random track number); 'aurora' -> 'aurora' (named circuit)."""
    if isinstance(value, str) and not value.lstrip("-").isdigit():
        if value not in CIRCUITS:
            raise ValueError(f"unknown circuit '{value}'. Known: {', '.join(CIRCUITS)} or any number")
        return value
    return int(value)


# ---------------------------------------------------------------- the track
def make_track(seed, target_length=800.0, min_radius=45.0, width=16.0):
    """Builds a random point-to-point track from straights and smooth corners.
    Returns a list of (x, y) centre-line points, one per metre."""
    rng = np.random.default_rng(seed)
    for attempt in range(200):
        x, y, heading = 0.0, 0.0, 0.0
        pts = [(x, y)]
        total = 0.0
        while total < target_length:
            length = rng.uniform(40, 120)
            if rng.random() < 0.35:
                curvature = 0.0                                     # a straight
            else:
                curvature = rng.choice([-1, 1]) / rng.uniform(min_radius, 3 * min_radius)
                length = min(length, rng.uniform(0.4, 1.6) * math.pi / 2 / abs(curvature))
            for _ in range(int(length)):                            # walk 1 m at a time
                heading += curvature
                x += math.cos(heading)
                y += math.sin(heading)
                pts.append((x, y))
            total += int(length)
        pts = np.array(pts)
        if not _crosses_itself(pts, width * 2.5):
            return pts
        rng = np.random.default_rng(seed * 1000 + attempt + 1)     # try another shape
    raise RuntimeError("could not build a track that doesn't cross itself")


def _crosses_itself(pts, clearance):
    sub = pts[::5]
    d = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=2)
    idx = np.arange(len(sub))
    far_apart_on_track = np.abs(idx[:, None] - idx[None, :]) * 5 > clearance * 2
    return bool((d[far_apart_on_track] < clearance).any())


# ---------------------------------------------------------------- the world
class SimTrackEnv:
    TICK = 0.01          # physics runs in 10 ms ticks, like Trackmania
    TICKS_PER_STEP = 5   # the bot decides every 5 ticks = 50 ms = 20 times a second

    # car "personality" (made-up numbers that feel reasonable)
    ENGINE = 14.0        # m/s² of push at low speed
    TOP_SPEED = 50.0     # m/s (180 km/h)
    DRAG = 0.0009        # air resistance
    ROLLING = 0.4        # m/s² of rolling resistance
    GRIP = 16.0          # m/s² of sideways grip before the car slides
                         # (tuned so flat-out driving hits walls: the bot must learn to lift)
    WHEELBASE = 2.6      # metres
    WALL_KEEP = 0.75     # hitting a wall keeps 75 % of your speed
    BRAKE = 20.0         # m/s² of braking
    BRAKE_GRIP = 0.55    # braking leaves the tyres only 55 % of their grip: the car slides (drift)
    SLIDE_MS = 1.0       # sideways speed above 1 m/s = the tyres count as sliding

    def __init__(self, settings=None, track_seed=0, width=16.0):
        self.settings = settings or Settings()
        self.actions = actions_for(self.settings)          # 6 buttons, or 12 in technique mode
        self.idle = tuple(0 for _ in self.actions[0])       # "nothing pressed" in that format
        self.track_seed = track_seed
        self.width = width
        self.set_track(track_seed)

    def set_track(self, track_seed):
        """track_seed: a number = a random point-to-point track,
        a name like "aurora" = a hand-designed closed circuit (envs/circuits.py)."""
        self.track_seed = parse_track(track_seed)
        self.time_limit = self.settings.time_limit_s
        if isinstance(self.track_seed, str):
            self.track, self.width, self.time_limit = make_circuit(self.track_seed)
        else:
            self.track = make_track(self.track_seed, width=self.width)
        self.line = RefLine(self.track)
        self.finish_s = self.line.length - 2.0

    # -- the two standard methods -------------------------------------------
    def reset(self, seed=None, start=None):
        """start=None: the start line. start=a snapshot(): continue from that saved moment."""
        if start is not None:
            return self._restore(start)
        self.line.reset()
        p0, p1 = self.line.points[0], self.line.points[3]
        self.x, self.y = float(p0[0]), float(p0[1])
        self.yaw = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        self.vx = self.vy = 0.0                    # velocity in the world
        self.yaw_rate = 0.0
        self.sliding = False
        self.steps = 0
        self.last_action = self.idle
        self.best_s = 0.0                          # furthest point reached
        self.stuck_steps = 0
        self.path = [(self.x, self.y)]
        obs, self.s, self.lateral = build_observation(self.line, self._car(), self.last_action, self.settings)
        return obs, self._info(False)

    # -- Go-Explore: save a moment, come back to it later -------------------------
    SNAP_FIELDS = ("x", "y", "vx", "vy", "yaw", "yaw_rate", "sliding", "steps", "last_action",
                   "best_s", "stuck_steps")

    def snapshot(self):
        """Everything needed to put the car back exactly here (go_explore.py)."""
        snap = {k: getattr(self, k) for k in self.SNAP_FIELDS}
        snap["line_at"] = self.line._last                     # where the line search was
        return snap

    def _restore(self, snap):
        for k in self.SNAP_FIELDS:
            setattr(self, k, snap[k])
        self.line._last = snap["line_at"]
        self.path = [(self.x, self.y)]
        obs, self.s, self.lateral = build_observation(self.line, self._car(), self.last_action, self.settings)
        return obs, self._info(False)

    def step(self, action):
        self.last_action = self.actions[int(action)]
        steer, gas = self.last_action[0], self.last_action[1]
        brake = self.last_action[2] if len(self.last_action) > 2 else 0
        for _ in range(self.TICKS_PER_STEP):
            self._physics_tick(steer, gas, brake)
        self.steps += 1
        self.path.append((self.x, self.y))

        old_s = self.s
        obs, self.s, self.lateral = build_observation(self.line, self._car(), self.last_action, self.settings)
        reward = step_reward(self.s - old_s, self.settings, self.lateral, brake)

        # --- the 3 ways a run can end (see system plan) ---
        terminated = truncated = False
        finished = self.s >= self.finish_s
        if finished:                                           # 1. crossed the finish
            reward += self.settings.finish_bonus
            terminated = True
        if self.s > self.best_s + 0.5:                         # made real progress?
            self.best_s, self.stuck_steps = self.s, 0
        else:
            self.stuck_steps += 1
        if not finished and self.stuck_steps * 0.05 >= self.settings.stuck_seconds:
            reward -= self.settings.stuck_penalty              # 2. stuck: ends for real
            terminated = True
        if not terminated and self.steps * 0.05 >= self.time_limit:
            truncated = True                                   # 3. out of time: cut short
        return obs, float(reward), terminated, truncated, self._info(finished)

    # -- helpers ----------------------------------------------------------------
    def _physics_tick(self, steer, gas, brake=0):
        dt = self.TICK
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        speed_fwd = self.vx * c + self.vy * s

        # 1. Steering turns the car's NOSE. The faster you go, the less the wheels
        #    turn (like a real car). steer -1 = left = heading angle goes UP.
        wheel_angle = -steer * 0.45 / (1.0 + abs(speed_fwd) / 18.0)
        target_rate = speed_fwd * math.tan(wheel_angle) / self.WHEELBASE
        self.yaw_rate += (target_rate - self.yaw_rate) * min(1.0, dt * 12.0)
        self.yaw += self.yaw_rate * dt

        # 2. The car's MOMENTUM didn't turn with the nose. Seen from the new nose
        #    direction, part of the speed is now sideways = sliding.
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        v_fwd = self.vx * c + self.vy * s            # speed along the car's nose
        v_side = -self.vx * s + self.vy * c          # speed sideways (sliding)

        # 3. Tyres fight the slide, but only up to GRIP m/s². Corner too fast and
        #    the grip can't keep up: the car drifts wide, toward the wall.
        #    Grip only ROTATES the speed toward the nose (total speed is kept),
        #    minus a little lost to tyre scrub.
        #    Braking takes grip away (BRAKE_GRIP): the back steps out, the car drifts.
        grip = self.GRIP * (self.BRAKE_GRIP if brake else 1.0)
        fix = max(-grip * dt, min(grip * dt, v_side))
        total_sq = v_fwd * v_fwd + v_side * v_side
        v_side -= fix
        v_fwd = math.copysign(math.sqrt(max(0.0, total_sq - v_side * v_side)), v_fwd)
        v_fwd -= abs(fix) * 0.1
        self.sliding = abs(v_side) > self.SLIDE_MS

        # 4. Engine, brake and resistance (forward direction only).
        #    Gas + brake together: half the brake (the engine still pushes).
        push = self.ENGINE * gas * max(0.0, 1.0 - v_fwd / self.TOP_SPEED)
        stop = self.BRAKE * (0.5 if gas else 1.0) * brake * (v_fwd > 0.5)
        resist = self.DRAG * v_fwd * abs(v_fwd) + self.ROLLING * math.copysign(1.0, v_fwd) * (abs(v_fwd) > 0.1)
        v_fwd += (push - stop - resist) * dt

        # 5. Back to world velocity, then move.
        self.vx = v_fwd * c - v_side * s
        self.vy = v_fwd * s + v_side * c
        self.x += self.vx * dt
        self.y += self.vy * dt
        self._walls()

    def _walls(self):
        s, lateral, heading = self.line.project((self.x, self.y))
        half = self.width / 2
        if abs(lateral) <= half:
            return
        # Push the car back onto the road and remove the speed going into the wall.
        nx, ny = -math.sin(heading), math.cos(heading)          # "left" normal of the road
        side = math.copysign(1.0, lateral)
        self.x -= nx * (abs(lateral) - half) * side
        self.y -= ny * (abs(lateral) - half) * side
        into_wall = (self.vx * nx + self.vy * ny) * side
        if into_wall > 0:
            self.vx -= nx * into_wall * side
            self.vy -= ny * into_wall * side
            self.vx *= self.WALL_KEEP
            self.vy *= self.WALL_KEEP

    def _car(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        v_fwd = self.vx * c + self.vy * s
        return {
            "xy": (self.x, self.y), "yaw": self.yaw,
            "v_fwd": v_fwd, "v_side": -self.vx * s + self.vy * c, "v_up": 0.0,
            "yaw_rate": self.yaw_rate, "wheels": (1, 1, 1, 1),
            "gear": min(5, 1 + int(abs(v_fwd) / 10)),
            "sliding": (float(self.sliding),) * 4,          # the sim has one grip for all 4 tyres
        }

    def _info(self, finished):
        speed = math.hypot(self.vx, self.vy)
        return {
            "progress": min(1.0, self.s / self.finish_s),
            "progress_m": self.s,
            "finished": finished,
            "race_time_s": self.steps * 0.05,
            "speed_kmh": speed * 3.6,
            "xy": (self.x, self.y),
            # for the technique monitor (techniques.py)
            "tyres_sliding": 4 * int(self.sliding), "wheels_down": 4,
            "steer": self.last_action[0], "brake": self.last_action[2] if len(self.last_action) > 2 else 0,
        }

    def map_data(self):
        """Track shape for the dashboard's map."""
        return {"track": self.line.points[::4].round(2).tolist(), "width": self.width}
