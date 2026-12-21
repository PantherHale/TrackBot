# lapfilm_render.py — the "every lap at once" film, Yosh style: no text, no voice, just the cars.
#
# Reads the car paths recorded by lapfilm_record.py and draws them top-down on A01 in real time:
#   intro (whole map, zoom in) -> waves of laps in training order, red (early) -> green (late)
#   -> every lap at once -> the best lap alone -> zoom out over every line driven -> fade.
#
#   .venv\Scripts\python.exe trackbot\tools\lapfilm_render.py tm_A01_v3            (full film)
#   .venv\Scripts\python.exe trackbot\tools\lapfilm_render.py tm_A01_v3 --still 30 (one test frame)

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
sys.path.insert(0, str(ROOT / "trackbot" / "tools"))

PX = 16.0           # screen pixels per metre at zoom 1 (2560 px wide = 160 m)
DT = 0.05           # recorded sample spacing (game time)
GRASS = (62, 128, 86)          # BGR
ASPHALT = (112, 108, 104)
BORDER = (235, 235, 235)

# --- car drawing, car-local metres: +x = forward, +y = left -------------------------------
BODY = np.array([(2.25, 0), (1.7, .32), (.8, .5), (.2, .78), (-1.55, .8), (-2.0, .62),
                 (-2.0, -.62), (-1.55, -.8), (.2, -.78), (.8, -.5), (1.7, -.32)])
DARK_PARTS = [
    np.array([(2.05, .95), (2.3, .95), (2.3, -.95), (2.05, -.95)]),          # front wing
    np.array([(-1.85, 1.0), (-2.2, 1.0), (-2.2, -1.0), (-1.85, -1.0)]),      # rear wing
    np.array([(.1, .3), (.5, .2), (.5, -.2), (.1, -.3), (-.6, -.3), (-.6, .3)]),  # cockpit
]
for sx, sy, ln, wd in ((1.3, .95, .75, .42), (-1.25, 1.0, .85, .48)):
    for side in (1, -1):
        DARK_PARTS.append(np.array([(sx + ln / 2, side * sy + wd / 2), (sx - ln / 2, side * sy + wd / 2),
                                    (sx - ln / 2, side * sy - wd / 2), (sx + ln / 2, side * sy - wd / 2)]))
CAR_SCALE = 1.08


def gen_color(f):
    """0 = earliest lap (red) ... 1 = latest (green), via orange and yellow. BGR."""
    h = 120 * f ** 0.9                         # hue degrees: 0 red, 60 yellow, 120 green
    hsv = np.uint8([[[h / 2, 235, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


# --- data ---------------------------------------------------------------------------------
def load_laps(paths_dir, line_xy, line_h):
    laps = []
    for f in sorted(paths_dir.glob("lap_*.npz")):
        d = np.load(f)
        if not bool(d["finished"]):
            continue
        p = d["pts"].astype(np.float64)                 # x, z, y, yaw (game axes)
        gx, gy = p[:, 0], -p[:, 1]                       # ground plane (flip_z calibration)
        yaw = p[:, 3]
        ang = np.unwrap(np.arctan2(-np.cos(yaw), np.sin(yaw)))   # heading in the ground plane
        dist = ((gx[:, None] - line_xy[None, :, 0]) ** 2 + (gy[:, None] - line_xy[None, :, 1]) ** 2)
        idx = dist.argmin(1)
        h = np.clip(p[:, 2] - line_h[idx], 0, 25)
        laps.append({"ep": int(d["episode"]), "t": float(d["race_time"]),
                     "x": gx, "y": gy, "a": ang, "h": h, "prog": np.maximum.accumulate(idx)})
    laps.sort(key=lambda L: L["ep"])
    return laps


def sample(L, t):
    """Position, heading, height of lap L at race time t (linear between 50 ms samples)."""
    u = t / DT
    i = int(u)
    n = len(L["x"])
    if i >= n - 1:
        return None
    f = u - i
    lerp = lambda k: L[k][i] * (1 - f) + L[k][i + 1] * f
    return lerp("x"), lerp("y"), lerp("a"), lerp("h"), lerp("prog")


# --- the map ------------------------------------------------------------------------------
LOW = 2.0           # px per metre of the soft layers (shadows, trails)


def periodic_noise(n, sigma_px, rng):
    """Seamless (wrap-around) smooth noise, n x n, mean 0, std 1."""
    f = np.fft.fft2(rng.standard_normal((n, n)))
    k = np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None, :] ** 2
    out = np.real(np.fft.ifft2(f * np.exp(-2 * (np.pi * sigma_px) ** 2 * k)))
    return ((out - out.mean()) / out.std()).astype(np.float32)


def mips(tile):
    levels = [tile]
    while levels[-1].shape[0] > 64:
        levels.append(cv2.resize(levels[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
    return levels


class Map:
    TILE_M = 64.0               # one texture tile = 64 m
    TILE_PX = 2048              # -> 32 px per metre at the finest level

    def __init__(self, laps, line_xy, line_h):
        allx = np.concatenate([L["x"] for L in laps] + [line_xy[:, 0]])
        ally = np.concatenate([L["y"] for L in laps] + [line_xy[:, 1]])
        m = 120
        self.x0, self.x1 = allx.min() - m, allx.max() + m
        self.y0, self.y1 = ally.min() - m, ally.max() + m
        rng = np.random.default_rng(3)

        # 1) road shape, traced at 5 px/m into smooth outlines (drawn sharp at any zoom)
        P = 5.0
        W, H = int((self.x1 - self.x0) * P), int((self.y1 - self.y0) * P)
        road = np.zeros((H, W), np.uint8)
        to = lambda xs, ys, k: np.stack([(xs - self.x0) * k, (self.y1 - ys) * k], 1)
        cv2.polylines(road, [to(line_xy[:, 0], line_xy[:, 1], P).astype(np.int32)], False, 255,
                      int(26 * P), cv2.LINE_AA)
        for L in laps[:: max(1, len(laps) // 800)]:
            cv2.polylines(road, [to(L["x"], L["y"], P)[::2].astype(np.int32)], False, 255,
                          int(10 * P), cv2.LINE_AA)
        road = cv2.GaussianBlur(road, (0, 0), 2.5 * P)          # round off the wobbles
        _, road = cv2.threshold(road, 127, 255, cv2.THRESH_BINARY)
        cs, _ = cv2.findContours(road, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        self.outlines = []
        for c in cs:
            c = c[:, 0, :].astype(np.float64)
            if len(c) < 20:
                continue
            k = 7                                                  # smooth the traced edge
            ker = np.ones(k) / k
            c = np.stack([np.convolve(np.r_[c[-k:, i], c[:, i], c[:k, i]], ker, "same")[k:-k]
                          for i in (0, 1)], 1)
            c = c[::2]
            self.outlines.append(np.stack([c[:, 0] / P + self.x0, self.y1 - c[:, 1] / P], 1))

        # 2) soft layers at LOW px/m: shadows under raised road, and height for asphalt tint
        Wl, Hl = int((self.x1 - self.x0) * LOW), int((self.y1 - self.y0) * LOW)
        self.low_size = (Wl, Hl)
        hmin = float(line_h.min())
        shade = np.zeros((Hl, Wl), np.float32)
        for lo in np.arange(hmin, line_h.max() + 1, 4):
            sel = (line_h >= lo) & (line_h < lo + 4)
            if not sel.any():
                continue
            layer = np.zeros((Hl, Wl), np.float32)
            pts = to(line_xy[:, 0], line_xy[:, 1], LOW)
            for i in np.nonzero(sel[:-1])[0]:
                cv2.line(layer, tuple(pts[i].astype(int)), tuple(pts[i + 1].astype(int)), 1.0,
                         int(24 * LOW))
            off = min(9.0, (lo + 2 - hmin) * 0.08 + 1.5) * LOW
            M = np.float32([[1, 0, off], [0, 1, off]])
            shade = np.maximum(shade, cv2.warpAffine(layer, M, (Wl, Hl)))
        shade = cv2.GaussianBlur(shade, (0, 0), 3.0 * LOW)
        self.shadow = (255 - shade * 0.42 * 255).astype(np.uint8)    # multiply layer

        # 3) seamless textures: mowed grass and fine asphalt
        n = self.TILE_PX
        yy, xx = np.mgrid[0:n, 0:n]
        stripe = (((xx + yy) * self.TILE_M / n // 16) % 2).astype(np.float32)
        stripe = cv2.GaussianBlur(stripe, (0, 0), 3)
        big = periodic_noise(n, 60, rng) * 2.0 + periodic_noise(n, 8, rng) * 1.2 + periodic_noise(n, 1.2, rng) * 3.5
        grass = np.stack([GRASS[c] + stripe * 8 + big for c in range(3)], -1)
        self.grass = mips(np.clip(grass, 0, 255).astype(np.uint8))
        grain = periodic_noise(n, 1.0, rng) * 4 + periodic_noise(n, 50, rng) * 1.2
        asph = np.stack([ASPHALT[c] + grain for c in range(3)], -1)
        self.asphalt = mips(np.clip(asph, 0, 255).astype(np.uint8))
        self.trails = None

    def add_trails(self, laps, colors):
        """Every line driven, thin, on a LOW px/m layer (for the ending)."""
        Wl, Hl = self.low_size
        k = LOW * 2                                             # draw at 2x, then shrink: smoother
        col = np.zeros((int(Hl * 2), int(Wl * 2), 3), np.uint8)
        for L, c in zip(laps, colors):
            pts = np.stack([(L["x"] - self.x0) * k, (self.y1 - L["y"]) * k], 1)
            cv2.polylines(col, [(pts * 16).astype(np.int32)], False, c, 1, cv2.LINE_AA, shift=4)
        col = cv2.resize(col, (Wl, Hl), interpolation=cv2.INTER_AREA)
        alpha = np.clip(col.max(2).astype(np.float32) / 255 * 2.2, 0, 1)
        self.trails = (col, alpha)


# --- one frame ----------------------------------------------------------------------------
class Painter:
    def __init__(self, gmap, W, H):
        self.m, self.W, self.H = gmap, W, H
        self._tiled = {}

    def _tile(self, levels, cx, cy, s):
        """A seamless texture laid on the world, seen with camera (cx, cy) at s px/m."""
        src_ppm = self.m.TILE_PX / self.m.TILE_M
        for tex in levels:                                       # fast path: 1 texel = 1 pixel
            ppm = tex.shape[0] / self.m.TILE_M
            if abs(ppm - s) < 1e-6:
                key = id(tex)
                big = self._tiled.get(key)
                if big is None:
                    n = tex.shape[0]
                    reps = (self.H // n + 2, self.W // n + 2, 1)
                    big = self._tiled[key] = np.tile(tex, reps)
                n = tex.shape[0]
                ox = int(round(cx * ppm - self.W / 2)) % n
                oy = int(round(-cy * ppm - self.H / 2)) % n
                return big[oy:oy + self.H, ox:ox + self.W].copy()
        lv = 0
        while lv < len(levels) - 1 and src_ppm / 2 ** (lv + 1) >= s:
            lv += 1
        tex = levels[lv]
        ppm = tex.shape[0] / self.m.TILE_M
        sc = s / ppm
        bx, by = cx * ppm, -cy * ppm                             # texture px of the camera
        M = np.float32([[sc, 0, self.W / 2 - bx * sc], [0, sc, self.H / 2 - by * sc]])
        return cv2.warpAffine(tex, M, (self.W, self.H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_WRAP)

    def _low(self, img, cx, cy, s, border):
        sc = s / LOW
        bx, by = (cx - self.m.x0) * LOW, (self.m.y1 - cy) * LOW
        M = np.float32([[sc, 0, self.W / 2 - bx * sc], [0, sc, self.H / 2 - by * sc]])
        return cv2.warpAffine(img, M, (self.W, self.H), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=border)

    def background(self, cx, cy, z, trails=0.0):
        s = PX * z
        frame = self._tile(self.m.grass, cx, cy, s)
        sh = self._low(self.m.shadow, cx, cy, s, 255)
        rows = np.nonzero(sh.min(1) < 255)[0]
        if len(rows):                                           # only where a shadow falls
            r0, r1 = rows[0], rows[-1] + 1
            frame[r0:r1] = cv2.multiply(frame[r0:r1], cv2.merge([sh[r0:r1]] * 3), scale=1 / 255)
        polys = [(np.stack([(o[:, 0] - cx) * s + self.W / 2, (cy - o[:, 1]) * s + self.H / 2], 1) * 16)
                 .astype(np.int32) for o in self.m.outlines]
        runs = []                                               # border: only the on-screen bits
        mg = 40 * 16
        for q in polys:
            on = ((q[:, 0] > -mg) & (q[:, 0] < self.W * 16 + mg) & (q[:, 1] > -mg) & (q[:, 1] < self.H * 16 + mg))
            if on.all():
                runs.append(np.vstack([q, q[:1]]))
                continue
            idx = np.nonzero(on)[0]
            if not len(idx):
                continue
            cuts = np.nonzero(np.diff(idx) > 1)[0]
            for seg in np.split(idx, cuts + 1):
                lo, hi = max(seg[0] - 1, 0), min(seg[-1] + 2, len(q))
                runs.append(q[lo:hi])
        mask = np.zeros((self.H, self.W), np.uint8)
        cv2.fillPoly(mask, polys, 255, cv2.LINE_8, shift=4)
        asph = self._tile(self.m.asphalt, cx, cy, s)
        cv2.copyTo(asph, mask, frame)
        if runs:
            cv2.polylines(frame, runs, False, BORDER, max(2, int(round(1.1 * s))), cv2.LINE_AA, shift=4)
        if trails > 0 and self.m.trails is not None:
            col, alpha = self.m.trails
            c = self._low(col, cx, cy, s, (0, 0, 0))
            al = self._low(alpha, cx, cy, s, 0) * trails
            dim = 1 - 0.35 * trails
            frame = (frame.astype(np.float32) * dim * (1 - al[..., None]) + c.astype(np.float32) * al[..., None])
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame

    def cars(self, frame, cars, cx, cy, z):
        """cars: list of (x, y, ang, h, color) drawn in list order (later = on top)."""
        if not cars:
            return frame
        s = PX * z
        arr = np.array([c[:4] for c in cars], np.float64)
        sx = (arr[:, 0] - cx) * s + self.W / 2
        sy = (cy - arr[:, 1]) * s + self.H / 2
        keep = (sx > -60) & (sx < self.W + 60) & (sy > -60) & (sy < self.H + 60)
        if not keep.any():
            return frame
        idx = np.nonzero(keep)[0]
        ca, sa = np.cos(arr[idx, 2]), np.sin(arr[idx, 2])
        hh = arr[idx, 3]
        scale = s * CAR_SCALE * (1 + hh * 0.012)

        def place(shape, dx=0.0, dy=0.0):
            # car-local -> screen (screen y is down, so the local left (+y) flips)
            lx, ly = shape[:, 0][None, :], shape[:, 1][None, :]
            X = sx[idx, None] + (lx * ca[:, None] - ly * sa[:, None]) * scale[:, None] + dx
            Y = sy[idx, None] - (lx * sa[:, None] + ly * ca[:, None]) * scale[:, None] + dy
            return (np.stack([X, Y], -1) * 16).astype(np.int32)

        # shadows (one soft layer for all cars)
        off = (0.7 + hh * 0.5) * s
        shadow_polys = place(BODY * 1.05)
        shadow_polys[:, :, 0] += (off[:, None] * 16).astype(np.int32)
        shadow_polys[:, :, 1] += (off[:, None] * 16).astype(np.int32)
        mask = np.zeros((self.H // 2, self.W // 2), np.uint8)
        cv2.fillPoly(mask, list(shadow_polys // 2), 255, cv2.LINE_8, shift=4)
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, 0.18 * s))
        mask = cv2.resize(mask, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        inv = 255 - (mask.astype(np.uint16) * 110 // 255).astype(np.uint8)
        inv = cv2.merge([inv] * 3)
        frame = cv2.multiply(frame, inv, scale=1 / 255)

        body = place(BODY)
        darks = [place(p) for p in DARK_PARTS]
        cols = [cars[i][4] for i in idx]
        # draw in runs of equal colour, keeping the order (older under newer)
        start = 0
        n = len(idx)
        lw = 1 if s < 10 else 2
        while start < n:
            end = start + 1
            while end < n and cols[end] == cols[start]:
                end += 1
            sl = slice(start, end)
            dark = [d for part in darks for d in part[sl]]
            cv2.fillPoly(frame, dark, (28, 28, 30), cv2.LINE_AA, shift=4)
            cv2.fillPoly(frame, list(body[sl]), cols[start], cv2.LINE_AA, shift=4)
            cv2.polylines(frame, list(body[sl]), True, (20, 20, 20), lw, cv2.LINE_AA, shift=4)
            cv2.fillPoly(frame, list(darks[2][sl]), (35, 35, 38), cv2.LINE_AA, shift=4)
            start = end
        return frame


# --- the film -------------------------------------------------------------------------------
def ease(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def build_timeline(laps, waves):
    """Groups of laps in training order; each wave lasts its slowest lap + a short tail."""
    groups = np.array_split(np.arange(len(laps)), waves)
    return [list(g) for g in groups if len(g)]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--width", type=int, default=2560)
    p.add_argument("--height", type=int, default=1440)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--waves", type=int, default=16)
    p.add_argument("--still", type=float, default=None, help="only save one frame at this film second")
    p.add_argument("--stills", type=str, default=None, help="comma list of film seconds to save")
    p.add_argument("--out", default=None)
    p.add_argument("--crf", type=int, default=14)
    p.add_argument("--seconds", type=float, default=None, help="only the first N seconds (test)")
    p.add_argument("--music", default=None, help="a wav to use instead of making one")
    p.add_argument("--parallel", type=int, default=1, help="render in N processes, then join")
    p.add_argument("--part", type=int, default=None, help="(internal) render only part k of N")
    a = p.parse_args(argv)

    from envs.tm_env import load_calibration
    flip = load_calibration().get("flip_z", True)
    status = json.loads((ROOT / "runs" / a.run / "status.json").read_text(encoding="utf-8"))
    raw = np.load(status["config"]["line"])
    line_xy = np.stack([raw[:, 0], -raw[:, 2] if flip else raw[:, 2]], 1)
    line_h = raw[:, 1]

    base = ROOT / "results" / "lapfilm" / a.run
    t0 = time.time()
    laps = load_laps(base / "paths", line_xy, line_h)
    print(f"{len(laps)} laps loaded ({time.time() - t0:.0f} s)", flush=True)
    e0, e1 = laps[0]["ep"], laps[-1]["ep"]
    colors = [gen_color((L["ep"] - e0) / max(1, e1 - e0)) for L in laps]
    # quantise colours a little so equal-colour runs are long (fast drawing)
    colors = [tuple(int(round(v / 6) * 6) for v in c) for c in colors]

    gmap = Map(laps, line_xy, line_h)
    gmap.add_trails(laps, colors)
    print(f"map ready ({time.time() - t0:.0f} s)", flush=True)
    W, H, FPS = a.width, a.height, a.fps
    painter = Painter(gmap, W * 1, H * 1)
    zoom_scale = W / 2560                         # keep the same framing at other sizes

    # overview zoom: whole map fits
    mw, mh = gmap.x1 - gmap.x0, gmap.y1 - gmap.y0
    z_over = min(W / (mw * PX), H / (mh * PX)) * 0.98
    mid = ((gmap.x0 + gmap.x1) / 2, (gmap.y0 + gmap.y1) / 2)
    start_pt = (laps[0]["x"][0], laps[0]["y"][0])
    Z = 1.0 * zoom_scale

    # ---- segments: (kind, duration, payload)
    segs = [("intro", 5.0, None)]
    for g in build_timeline(laps, a.waves):
        segs.append(("wave", max(laps[i]["t"] for i in g) + 1.2, g))
    segs.append(("wave", max(L["t"] for L in laps) + 1.2, list(range(len(laps)))))
    best = min(range(len(laps)), key=lambda i: laps[i]["t"])
    segs.append(("best", laps[best]["t"] + 1.5, [best]))
    segs.append(("outro", 9.0, None))
    total = sum(s[1] for s in segs)
    print(f"film length {total / 60:.1f} min, {len(segs) - 3} waves, best lap {laps[best]['t']:.2f} s "
          f"(run {laps[best]['ep']})", flush=True)

    stills = None
    if a.still is not None:
        stills = [a.still]
    if a.stills:
        stills = [float(v) for v in a.stills.split(",")]
    out = Path(a.out) if a.out else base / f"TrackBot_every_lap_{len(laps)}.mp4"
    nframes = int((min(total, a.seconds) if a.seconds else total) * FPS)

    # ---- pass 1: the camera for every frame (cheap: a sample of each wave steers it) ----
    cams = np.zeros((nframes, 5))                 # cx, cy, z, fade, trails
    seg_of = np.zeros(nframes, np.int32)
    seg_start = np.zeros(nframes)
    seg_i, seg_t0, cam, last_cam = 0, 0.0, None, start_pt
    kf = 1 - math.exp(-(1 / FPS) / 0.55)
    steer = {}
    for fi in range(nframes):
        T = fi / FPS
        while seg_i < len(segs) - 1 and T >= seg_t0 + segs[seg_i][1]:
            seg_t0 += segs[seg_i][1]
            seg_i += 1
            cam = None
        kind, dur, g = segs[seg_i]
        u = T - seg_t0
        seg_of[fi], seg_start[fi] = seg_i, seg_t0
        trails = 0.0
        if kind == "intro":
            k = ease((u - 1.5) / 3.5)
            z = z_over + (Z - z_over) * k
            cx = mid[0] + (start_pt[0] - mid[0]) * k
            cy = mid[1] + (start_pt[1] - mid[1]) * k
            fade = min(1.0, u / 1.2)
        elif kind == "outro":
            k = ease(u / 3.5)
            z = Z + (z_over - Z) * k
            cx = last_cam[0] + (mid[0] - last_cam[0]) * k
            cy = last_cam[1] + (mid[1] - last_cam[1]) * k
            trails = ease((u - 2.5) / 2.5)
            fade = min(1.0, (dur - u) / 2.5)
        else:
            if seg_i not in steer:
                steer[seg_i] = g[:: max(1, len(g) // 150)]
            race_t = max(0.0, u - 0.4)
            prog = []
            for i in steer[seg_i]:
                smp = sample(laps[i], race_t)
                if smp is not None:
                    prog.append((smp[4], smp[0], smp[1], smp[2]))
            if prog:
                prog.sort()
                q = prog[len(prog) // 2] if kind == "wave" else prog[0]
                tx, ty = q[1] + math.cos(q[3]) * 14, q[2] + math.sin(q[3]) * 14
                if cam is None:
                    cam = [tx, ty]
                else:
                    cam[0] += (tx - cam[0]) * kf
                    cam[1] += (ty - cam[1]) * kf
            elif cam is None:
                cam = list(start_pt)
            cx, cy = cam
            z = Z
            last_cam = (cx, cy)
            fade = min(1.0, u / 0.35, max(0.0, (dur - u) / 0.35))
        cams[fi] = (cx, cy, z, fade, trails)

    def render(fi):
        cx, cy, z, fade, trails = cams[fi]
        kind, dur, g = segs[seg_of[fi]]
        cars = []
        if kind in ("wave", "best"):
            race_t = fi / FPS - seg_start[fi] - 0.4
            for i in g:
                L = laps[i]
                smp = (L["x"][0], L["y"][0], L["a"][0], 0.0) if race_t < 0 else sample(L, race_t)
                if smp is not None:
                    cars.append((smp[0], smp[1], smp[2], smp[3], colors[i]))
        frame = painter.background(cx, cy, z, trails)
        frame = painter.cars(frame, cars, cx, cy, z)
        if fade < 1:
            frame = cv2.convertScaleAbs(frame, alpha=max(0.0, fade))
        return frame

    if stills is not None:
        for t in stills:
            fi = min(nframes - 1, int(t * FPS))
            path = base / f"still_{t:07.2f}.png"
            cv2.imwrite(str(path), render(fi))
            print("saved", path, flush=True)
        return

    from replay_best import find_ffmpeg
    ff = find_ffmpeg()
    if a.part is None and a.parallel > 1:
        # ---- orchestrator: N renderers side by side, then join and add the music ----
        music = Path(a.music) if a.music else base / f"music_{int(total) + 1}s.wav"
        if not music.exists():
            from lapfilm_music import make, save
            print("making the music...", flush=True)
            save(music, make(total + 1))
        parts = [base / f"part_{k}.mp4" for k in range(a.parallel)]
        procs = []
        for k in range(a.parallel):
            cmd = [sys.executable, "-u", __file__] + [x for x in (argv or sys.argv[1:])] + \
                  ["--part", str(k)]
            procs.append(subprocess.Popen(cmd, stdout=open(base / f"part_{k}.log", "w"),
                                          stderr=subprocess.STDOUT))
        for pr in procs:
            pr.wait()
        if any(pr.returncode for pr in procs):
            sys.exit("a part failed: see part_*.log")
        lst = base / "parts.txt"
        lst.write_text("".join(f"file '{q.as_posix()}'\n" for q in parts))
        subprocess.run([ff, "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-i", str(music), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                        "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart",
                        str(out)], check=True)
        print("wrote", out, flush=True)
        return

    k = a.part or 0
    n = a.parallel if a.part is not None else 1
    f0, f1 = nframes * k // n, nframes * (k + 1) // n
    target = base / f"part_{k}.mp4" if a.part is not None else out
    cmd = [ff, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf), "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-tune", "film", "-g", str(FPS * 2), str(target)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    tstart = time.time()
    for fi in range(f0, f1):
        proc.stdin.write(render(fi).tobytes())
        done = fi - f0 + 1
        if done % (FPS * 10) == 0:
            el = time.time() - tstart
            print(f"part {k}: {done}/{f1 - f0} frames  {done / el:.1f} fps  "
                  f"eta {(f1 - f0 - done) / (done / el) / 60:.0f} min", flush=True)
    proc.stdin.close()
    proc.wait()
    print("wrote", target, flush=True)


if __name__ == "__main__":
    main()
