# lap_check.py — two checks on saved laps. No game needed, it only reads files.
#
#   python tools/lap_check.py ../runs/tm_A01_v3          every saved lap of that run
#   python tools/lap_check.py ../runs/tm_A01_v3 50       ...in 50 m pieces (default 100)
#
# 1. The clock check. A lap's time is counted as steps x 50 ms. That is only true if every
#    step really lasted 50 ms of game time. So: in each step, did the car move as far as its
#    speed allows in that time? A ratio near 1 = an honest lap time. Steps that moved much
#    further hid game time (the problem the clock fix solved, walkthrough 8).
# 2. Split times. The time each lap needed for every piece of the line, and its speed at the
#    end of the piece, side by side. Shows WHERE one lap is faster than another.
#
# Laps read: best_run.json, any saved lap in keep/ (*.json with a "path"), and the recent
# finished laps the dashboard map keeps (map.json). A path point is (x, y, speed km/h).
import json
import sys
from pathlib import Path

import numpy as np

FAR_STEP = 1.5      # a step that moved 1.5x further than its speed allows hid game time


def clock_check(points, dt):
    """(median ratio, steps that moved FAR_STEP x too far, hidden game seconds) for one lap.
    ratio = metres moved in a step / (speed x dt). Slow steps (< 50 m/s) are skipped: there
    the 2D distance is too small to judge."""
    p = np.asarray(points, dtype=np.float64)
    moved = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
    speed = (p[:-1, 2] + p[1:, 2]) / 2 / 3.6                    # m/s, mean of both ends
    fast = speed > 50
    if not fast.any():
        return None, 0, 0.0
    ratio = moved[fast] / (speed[fast] * dt)
    hidden = float(np.sum(np.clip(ratio - 1, 0, None)) * dt)
    return float(np.median(ratio)), int(np.sum(ratio > FAR_STEP)), hidden


class Line:
    """The centre line as a chain of (x, y) points with metres along it."""

    def __init__(self, xy):
        self.pts = np.asarray(xy, dtype=np.float64)
        self.seg = np.diff(self.pts, axis=0)
        self.seg_len = np.linalg.norm(self.seg, axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])

    def along(self, points, back=5, ahead=40):
        """Metres along the line for every point of a lap. The search only looks near the last
        match (back/ahead pieces), so a bridge over the track can't make it jump."""
        out, i0 = [], 0
        for x, y, *_ in points:
            lo, hi = max(0, i0 - back), min(len(self.seg), i0 + ahead)
            a, ab = self.pts[lo:hi], self.seg[lo:hi]
            t = np.clip(((np.array([x, y]) - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
            d = np.linalg.norm(np.array([x, y]) - (a + ab * t[:, None]), axis=1)
            k = int(np.argmin(d))
            i0 = lo + k
            out.append(self.cum[i0] + t[k] * self.seg_len[i0])
        return np.array(out)


def split_times(line, points, dt, piece_m=100.0):
    """(marks in metres, seconds spent on each piece, speed at each mark) for one lap.
    The time a mark is passed is interpolated between the two points either side of it."""
    m = np.maximum.accumulate(line.along(points))              # never count a step backwards
    speed = np.asarray(points, dtype=np.float64)[:, 2]
    marks = np.arange(piece_m, line.length, piece_m)
    marks = marks[marks <= m[-1]]
    j = np.searchsorted(m, marks)                              # first point at or past the mark
    j = np.clip(j, 1, len(m) - 1)
    f = (marks - m[j - 1]) / np.maximum(m[j] - m[j - 1], 1e-9)
    t = (j - 1 + np.clip(f, 0, 1)) * dt
    return marks, np.diff(np.concatenate([[0.0], t])), speed[j]


def load_line(path, first_xy):
    """The line file has (x, height, z) columns. The game's map is (x, -z) or (x, z): pick the
    one whose start is nearer the lap's first point."""
    raw = np.load(path)
    flipped, plain = np.stack([raw[:, 0], -raw[:, 2]], 1), np.stack([raw[:, 0], raw[:, 2]], 1)
    near = lambda xy: np.linalg.norm(xy[0] - np.asarray(first_xy[:2]))
    return Line(flipped if near(flipped) <= near(plain) else plain)


def load_laps(run_dir):
    """[(name, points, dt, line file)] for every finished lap saved in the run folder."""
    run_dir, laps = Path(run_dir), []
    files = [run_dir / "best_run.json"] + sorted((run_dir / "keep").glob("*.json"))
    for f in files:
        if f.exists():
            b = json.loads(f.read_text())
            if b.get("finished") and b.get("path"):
                laps.append((f"{f.stem[:14]} {b['race_time_s']}", b["path"],
                             b.get("step_ms", 50) / 1000, b.get("line")))
    mp = run_dir / "map.json"
    if mp.exists():
        line_file = laps[0][3] if laps else None
        for p in json.loads(mp.read_text()).get("paths", []):
            if p.get("finished"):
                tag = "exam" if p.get("eval") else "run"
                laps.append((f"{tag} {p['episode']} {p['race_time_s']}", p["points"], p["dt"], line_file))
    return laps


def main(run_dir, piece_m=100.0):
    laps = load_laps(run_dir)
    if not laps:
        print("No finished laps saved in", run_dir)
        return
    print("Clock check (ratio = metres moved / speed x step time; 1 = honest):")
    for name, pts, dt, _ in laps:
        med, far, hidden = clock_check(pts, dt)
        print(f"  {name:28s} median {med:5.3f}   steps >{FAR_STEP}x: {far:3d}   hidden game time {hidden:5.2f} s")
    line = load_line(laps[0][3], laps[0][1][0])
    rows = [(name, *split_times(line, pts, dt, piece_m)) for name, pts, dt, _ in laps]
    n = min(len(r[1]) for r in rows)
    print(f"\nSplit times, {piece_m:.0f} m pieces (seconds on the piece / km/h at its end):")
    print("     m  " + "".join(f"{r[0][:13]:>14}" for r in rows))
    for i in range(n):
        print(f"{rows[0][1][i]:6.0f}  " + "".join(f"{r[2][i]:7.2f}/{r[3][i]:4.0f} " for r in rows))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 100.0)
