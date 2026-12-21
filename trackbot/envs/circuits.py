# circuits.py — hand-designed race circuits for the practice world.
#
# The random tracks (make_track) are point-to-point. These are proper closed
# CIRCUITS like a Formula 1 track: start/finish on the main straight, one lap,
# with named corners. They are original designs (not copies of real circuits).
#
# How a circuit is made: we place ~40 "control points" by hand (in metres), then a
# smooth curve (a Catmull-Rom spline) is drawn through them, like bending a flexible
# ruler through pins on a board. The result is resampled to one point per metre.

import numpy as np

# "Aurora Ring" — about 2.4 km, 11 corners.
AURORA_RING = {
    "width": 14.0,
    "time_limit_s": 120.0,
    "points": [
        (0, 0), (150, 0), (300, 0), (450, 0), (560, 0),          # main straight (start/finish)
        (625, 12), (652, 48), (640, 88), (600, 102),             # T1: tight hairpin (left)
        (545, 92), (500, 80),                                    # short run west
        (462, 96), (448, 135),                                   # T2: left kink
        (470, 180), (520, 208), (585, 224),                      # T3: fast right sweeper
        (650, 250), (698, 300), (712, 365),                      # T4: long left curve, flat out
        (690, 425), (632, 455), (570, 450),                      # T5: double-apex left
        (532, 425), (495, 452), (458, 425), (420, 452),          # T6-T8: the esses
        (370, 470), (270, 476), (170, 470),                      # back straight
        (110, 452), (95, 412),                                   # T9: heavy braking chicane in
        (130, 385), (125, 345), (85, 320),                       # ... and out
        (40, 290), (-15, 250), (-55, 200),                       # T10: long right
        (-70, 135), (-62, 72), (-40, 25), (-20, 5),              # T11: final corner onto the straight
    ],
}


def _rounded_rectangle(length, height, r):
    """Control points for a simple loop: two long straights joined by four easy
    corners (a rounded rectangle). Start/finish is on the bottom straight."""
    import math
    pts = []

    def straight(a, b, n):
        for i in range(n):
            t = i / n
            pts.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))

    def arc(cx, cy, a0, a1):
        for k in range(9):                         # every 10 degrees
            a = math.radians(a0 + (a1 - a0) * k / 9)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))

    straight((0, 0), (length, 0), 10)              # main straight (start/finish)
    arc(length, r, -90, 0)                         # corner 1 (left)
    straight((length + r, r), (length + r, height - r), 3)
    arc(length, height - r, 0, 90)                 # corner 2 (left)
    straight((length, height), (0, height), 10)    # back straight
    arc(0, height - r, 90, 180)                    # corner 3 (left)
    straight((-r, height - r), (-r, r), 3)
    arc(0, r, 180, 270)                            # corner 4 (left), back onto the straight
    return pts


# "Starter Loop" - about 0.8 km: two straights and four easy corners. The first
# track to train on: the bot usually finishes laps here within minutes.
STARTER_LOOP = {
    "width": 16.0,
    "time_limit_s": 60.0,
    "points": _rounded_rectangle(260, 130, 38),
}

CIRCUITS = {"starter": STARTER_LOOP, "aurora": AURORA_RING}


def catmull_rom_closed(points, samples_per_segment=40):
    """A smooth closed curve through every control point (centripetal Catmull-Rom)."""
    p = np.asarray(points, dtype=np.float64)
    n = len(p)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[(i - 1) % n], p[i], p[(i + 1) % n], p[(i + 2) % n]
        # centripetal spacing avoids loops and cusps in tight corners
        t0 = 0.0
        t1 = t0 + np.linalg.norm(p1 - p0) ** 0.5
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5
        for t in np.linspace(t1, t2, samples_per_segment, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(out[0])                              # close the loop: back to the start
    return np.array(out)


def make_circuit(name):
    """Returns (centre-line points, width, time limit) for a named circuit."""
    c = CIRCUITS[name]
    return catmull_rom_closed(c["points"]), c["width"], c["time_limit_s"]
