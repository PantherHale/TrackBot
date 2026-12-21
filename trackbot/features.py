# features.py — the bot's EYES.
# Turns raw car data (position, speed, heading...) into the 26 numbers the
# brain sees. The simulator AND the real Trackmania use this same file, so
# a brain trained on one sees the world in exactly the same way on the other.
#
# Key idea: the "racing line" (RefLine). It is a list of points along the
# middle of the track. From it we can answer:
#   - how far along the track am I?          -> progress (for the reward)
#   - how far am I from the line, sideways?  -> distance off the line
#   - what does the road ahead look like?    -> the next 6 line points

import math

import numpy as np

from config import shape_for

FAR_AHEAD_M = (100.0, 160.0, 250.0)   # 3D vision: the far points, in metres ahead of the car


class RefLine:
    """The racing line: a chain of points, re-spaced to one point per metre.
    heights (optional, one per point): how high the road is there, for 3D vision.
    Without them the line is flat (height 0 everywhere), like the simulator's tracks."""

    def __init__(self, points, spacing=1.0, heights=None):
        pts = np.asarray(points, dtype=np.float64)[:, :2]
        hs = np.zeros(len(pts)) if heights is None else np.asarray(heights, dtype=np.float64)
        # Re-space the points evenly (a recorded line can be uneven).
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        keep = np.concatenate([[True], seg > 1e-6])      # drop duplicate points
        pts, hs = pts[keep], hs[keep]
        dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        n = max(2, int(dist[-1] / spacing) + 1)
        even = np.linspace(0.0, dist[-1], n)
        self.points = np.stack([np.interp(even, dist, pts[:, 0]),
                                np.interp(even, dist, pts[:, 1])], axis=1)
        self.heights = np.interp(even, dist, hs)         # road height at every metre
        self.cum = even                                  # metres from the start, per point
        self.length = float(even[-1])                    # total length in metres
        d = np.diff(self.points, axis=0)
        self.headings = np.arctan2(d[:, 1], d[:, 0])     # direction of each little piece
        self._last = 0                                   # where we found the car last time

    def reset(self):
        self._last = 0

    def project(self, xy, window=20):
        """Find where the car is relative to the line.
        Returns (metres along the line, sideways offset in metres (+ = left), heading of the line there).
        Only searches near the last known spot: fast, and it can't jump to another part of the track."""
        # window=None searches the WHOLE line (slower; for teleports / first placement).
        if window is None:
            lo, hi = 0, len(self.points) - 1
        else:
            lo = max(0, self._last - window)
            hi = min(len(self.points) - 1, self._last + window)
        seg_a = self.points[lo:hi]
        seg_b = self.points[lo + 1:hi + 1]
        ab = seg_b - seg_a
        ap = np.asarray(xy) - seg_a
        t = np.clip((ap * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0.0, 1.0)
        closest = seg_a + ab * t[:, None]
        d2 = ((np.asarray(xy) - closest) ** 2).sum(1)
        i = int(np.argmin(d2))
        self._last = lo + i
        k = lo + i
        s = self.cum[k] + t[i] * (self.cum[k + 1] - self.cum[k])
        cross = ab[i, 0] * ap[i, 1] - ab[i, 1] * ap[i, 0]
        lateral = math.copysign(math.sqrt(d2[i]), cross)
        return float(s), float(lateral), float(self.headings[k])

    def point_at(self, s):
        """The (x, y) point at 's' metres along the line (clamped to the ends)."""
        s = np.clip(s, 0.0, self.length)
        return np.stack([np.interp(s, self.cum, self.points[:, 0]),
                         np.interp(s, self.cum, self.points[:, 1])], axis=-1)

    def height_at(self, s):
        """How high the road is 's' metres along the line (clamped to the ends)."""
        return np.interp(np.clip(s, 0.0, self.length), self.cum, self.heights)


def to_car_frame(points_xy, car_xy, yaw):
    """Rotate world points so the car looks along +x ("forward") and +y is "left"."""
    rel = np.asarray(points_xy) - np.asarray(car_xy)
    c, s = math.cos(yaw), math.sin(yaw)
    fwd = rel[..., 0] * c + rel[..., 1] * s
    left = -rel[..., 0] * s + rel[..., 1] * c
    return np.stack([fwd, left], axis=-1)


def build_observation(line, car, last_action, settings):
    """The 26 numbers (31 in technique mode, +17 with 3D vision). 'car' is a dict with:
         xy (x, y) on the ground plane, yaw (radians, 0 = +x, counter-clockwise),
         v_fwd, v_side, v_up (m/s, in the car's own frame), yaw_rate (rad/s),
         wheels (4 values 0/1), gear (0..5), and in technique mode sliding (4 values 0/1),
         and for 3D vision height (metres; 0 if missing, like in the flat simulator).
       last_action: (steer, gas) or (steer, gas, brake).
       Every number is scaled to roughly -1..1 so the brain learns easily.
       Returns (observation, progress_metres, lateral_offset_metres)."""
    s, lateral, line_heading = line.project(car["xy"])
    angle = line_heading - car["yaw"]                       # am I pointing along the line?
    ahead_s = s + settings.lookahead_spacing_m * np.arange(1, settings.lookahead_points + 1)
    ahead = to_car_frame(line.point_at(ahead_s), car["xy"], car["yaw"])
    reach = settings.lookahead_spacing_m * settings.lookahead_points
    steer, gas = last_action[0], last_action[1]

    parts = [
        [car["v_fwd"] / 50.0, car["v_side"] / 10.0, car["v_up"] / 10.0],   # 3 speeds
        [car["yaw_rate"] / 2.0],                                            # 1 turning rate
        [math.sin(angle), math.cos(angle)],                                 # 2 angle to line
        [lateral / 10.0],                                                   # 1 distance off line
        (ahead / reach).ravel(),                                            # 12 points ahead
        np.asarray(car["wheels"], dtype=np.float64),                        # 4 wheels on ground
        [car["gear"] / 5.0],                                                # 1 gear
        [steer, gas],                                                       # 2 last action
    ]
    if getattr(settings, "techniques", False):
        # Technique mode: 5 more numbers, added at the END so the first 26 keep their places
        # (a brain grown from a 26-input brain still finds every old number where it was).
        brake = last_action[2] if len(last_action) > 2 else 0
        parts += [[brake],                                                  # 1 brake held
                  np.asarray(car.get("sliding", (0, 0, 0, 0)), dtype=np.float64)]  # 4 tyres sliding
    if getattr(settings, "vision3d", False):
        # 3D vision: 17 more numbers, again at the END (a 31-input brain can be grown into it).
        # The flat points above can't show a ramp, a drop or a jump coming: these can.
        h = car.get("height", 0.0)                                          # the car's height
        far_s = s + np.asarray(FAR_AHEAD_M)
        far = to_car_frame(line.point_at(far_s), car["xy"], car["yaw"])
        parts += [(line.height_at(ahead_s) - h) / 20.0,                     # 6 road heights 10-60 m ahead
                  (far / FAR_AHEAD_M[-1]).ravel(),                          # 6 far points (forward, left)
                  (line.height_at(far_s) - h) / 50.0,                       # 3 their heights
                  [(h - line.height_at(s)) / 20.0],                         # 1 car above the road here
                  [s / line.length]]                                        # 1 how far round the lap
    obs = np.concatenate(parts).astype(np.float32)
    assert obs.shape == (shape_for(settings)[0],), obs.shape
    return np.clip(obs, -5.0, 5.0), s, lateral


def speedslide_quality(v_side, v_fwd):
    """How good a speedslide this is, on tarmac: Linesight's formula, which comes from
    Tomashu's notes on the game's physics. Speeds in m/s, in the car's own frame.
      0       no speedslide (the tyres grip, or slide too little)
      1       a perfect speedslide: all the speed it can give
      above 1 sliding too much: it starts to cost speed (steer less)
    The tyres hold up to a side force that falls as the car gets faster (80 up to 100 km/h,
    60 at 400, 55 at 500 km/h). The slide gains speed beyond that, best at twice the limit."""
    limit = float(np.interp(abs(v_fwd) * 3.6, [0, 100, 200, 300, 400, 500], [80, 80, 75, 67, 60, 55]))
    side = 20.0 * abs(v_side)
    return (side - limit) / limit if side > limit else 0.0


def step_reward(metres_gained, settings, lateral=None, brake=0, car=None):
    """The reward for one step: +0.01 per metre gained, -0.004 for the time spent.
    Racing-line bonus: metres gained CLOSE to the recorded racing line count a bit more
    (up to +line_bonus, fading to nothing line_band_m away). It is paid per METRE, never
    per step, so driving slowly along the line earns nothing extra: speed still wins.
    Brake cost: each step with the brake held costs brake_cost extra (0 = off), so the
    brake must earn its place: worth it before a corner, not as a habit.
    Speedslide bonus: with all 4 tyres on the ground, up to speedslide_bonus extra (0 = off),
    the most for a perfect speedslide (quality 1), nothing at 0 or 2 and beyond.
    'car' is the dict build_observation() gets (v_side, v_fwd, wheels); None = no bonus."""
    per_metre = settings.reward_per_metre
    bonus = getattr(settings, "line_bonus", 0.0)
    if lateral is not None and bonus > 0 and metres_gained > 0:
        closeness = max(0.0, 1.0 - abs(lateral) / max(settings.line_band_m, 1e-6))
        per_metre *= 1.0 + bonus * closeness
    brake_cost = getattr(settings, "brake_cost", 0.0) if brake else 0.0
    reward = per_metre * metres_gained - settings.time_cost - brake_cost
    slide_bonus = getattr(settings, "speedslide_bonus", 0.0)
    if car is not None and slide_bonus > 0 and min(car["wheels"]) >= 1:
        quality = speedslide_quality(car["v_side"], car["v_fwd"])
        reward += slide_bonus * max(0.0, 1.0 - abs(quality - 1.0))
    return reward
