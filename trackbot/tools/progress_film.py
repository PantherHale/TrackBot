# progress_film.py — the "how TrackBot learned A01" showcase film (1920x1080, 60 fps).
#
# Story, all numbers read from the run's own metrics.jsonl (nothing typed in by hand):
#   1. title
#   2. "learning to finish": the track lights up as far as the bot has ever reached, attempt by attempt
#   3. "getting faster": typical lap time (median + 10-90 % band) across every attempt, record marked
#   4. top-down replay of its laps        (existing clip, captioned)
#   5. 200 of its laps as ghosts in-game  (existing clip, captioned)
#   6. end card with the run's totals
#
#   .venv\Scripts\python.exe trackbot\tools\progress_film.py tm_A01_v3 out.mp4 [--music music.wav]
#   .venv\Scripts\python.exe trackbot\tools\progress_film.py tm_A01_v3 still.png --still 25   (one frame)

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
W, H, FPS = 1920, 1080, 60
VIDEOS = Path.home() / "Videos" / "TrackBot"
TOPDOWN = VIDEOS / "TrackBot_every_lap_PREVIEW.mp4"
INGAME = VIDEOS / "TrackBot_200_cars_A01_smooth60.mp4"

BG = (11, 14, 20)
GRID = (32, 38, 50)
TEXT = (232, 236, 242)
MUTED = (138, 147, 163)
RED = (255, 59, 48)
GREEN = (52, 199, 89)

FONT = "C:/Windows/Fonts/bahnschrift.ttf"
MONO = "C:/Windows/Fonts/consola.ttf"


def font(size, weight="Regular", path=FONT):
    f = ImageFont.truetype(path, size)
    if path == FONT:
        f.set_variation_by_name(weight)
    return f


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------------------------- data
def load_run(run):
    eps = []
    with open(ROOT / "runs" / run / "metrics.jsonl") as f:
        for line in f:
            d = json.loads(line)
            eps.append((d["episode"], d["progress"], d["finished"], d["race_time_s"]))
    status = json.load(open(ROOT / "runs" / run / "status.json"))
    best = json.load(open(ROOT / "runs" / run / "best_run.json"))
    return eps, status, best


def lap_bands(eps, window=600, step=100):
    """Rolling 25/50/75 % lap time of finished laps (window of attempts, centred)."""
    ep = np.array([e[0] for e in eps])
    fin = np.array([e[2] for e in eps])
    t = np.array([e[3] for e in eps])
    rows = []
    for c in range(0, int(ep[-1]) + 1, step):
        m = (ep >= c - window // 2) & (ep < c + window // 2) & fin
        if m.sum() >= 20:
            p25, p50, p75 = np.percentile(t[m], [25, 50, 75])
            rows.append((c, p25, p50, p75))
    return np.array(rows)


def track_xy(box):
    """A01 centre line, top-down (x, z), fitted into box=(x0, y0, x1, y1); plus cumulative fraction."""
    a = np.load(ROOT / "trackbot" / "lines" / "A01.npy")
    p = a[:, [0, 2]].astype(float)
    p[:, 1] = -p[:, 1]
    x0, y0, x1, y1 = box
    lo, hi = p.min(0), p.max(0)
    s = min((x1 - x0) / (hi[0] - lo[0]), (y1 - y0) / (hi[1] - lo[1]))
    off = np.array([x0 + (x1 - x0 - s * (hi[0] - lo[0])) / 2, y0 + (y1 - y0 - s * (hi[1] - lo[1])) / 2])
    q = (p - lo) * s + off
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return q, seg / seg[-1]


# ------------------------------------------------------------------------------- drawing
class Canvas:
    def __init__(self, base=None):
        self.img = Image.new("RGB", (W, H), BG) if base is None else base.convert("RGB")
        self.d = ImageDraw.Draw(self.img, "RGBA")

    def text(self, xy, s, f, fill=TEXT, anchor="la", alpha=1.0):
        self.d.text(xy, s, font=f, fill=fill + (int(255 * alpha),), anchor=anchor)

    def array(self):
        return np.asarray(self.img)


def fade(frame, k):
    return (frame.astype(np.float32) * k).astype(np.uint8) if k < 1 else frame


def section_header(c, num, title, alpha=1.0):
    c.text((120, 110), f"{num:02d}", font(34, "Bold"), RED, alpha=alpha)
    c.text((186, 110), title.upper(), font(34, "SemiBold"), TEXT, alpha=alpha)
    c.d.line([(120, 160), (420, 160)], fill=GRID + (int(255 * alpha),), width=2)


def caption(c, num, title, sub, alpha):
    if alpha <= 0:
        return
    f1, f2 = font(40, "SemiBold"), font(26)
    w = max(c.d.textlength(title, font=f1), c.d.textlength(sub, font=f2)) + 150
    x, y = 80, H - 210
    c.d.rounded_rectangle([x, y, x + w, y + 130], 18, fill=(8, 10, 15, int(205 * alpha)))
    c.d.rectangle([x, y + 22, x + 6, y + 108], fill=RED + (int(255 * alpha),))
    c.text((x + 34, y + 26), f"{num:02d}", font(40, "Bold"), RED, alpha=alpha)
    c.text((x + 96, y + 26), title, f1, TEXT, alpha=alpha)
    c.text((x + 96, y + 80), sub, f2, MUTED, alpha=alpha)


# ------------------------------------------------------------------------------- sections
def sec_title(n, ctx):
    q = ctx["track_title"]
    for i in range(n):
        t = i / FPS
        c = Canvas()
        k = ease(t / 2.2)
        upto = max(2, int(len(q) * k))
        arr = c.array().copy()
        cv2.polylines(arr, [q[:upto].astype(np.int32)], False, (40, 46, 60), 10, cv2.LINE_AA)
        c = Canvas(Image.fromarray(arr))
        a = ease((t - 0.6) / 1.0)
        c.text((W // 2, 450), "TRACKBOT", font(150, "Bold"), TEXT, "mm", a)
        c.text((W // 2, 560), "A reinforcement-learning driver that taught itself Trackmania",
               font(40, "Light"), MUTED, "mm", ease((t - 1.2) / 1.0))
        c.text((W // 2, 640), "MAP A01  ·  TRAINED ON A LAPTOP CPU  ·  NO GPU",
               font(26, "SemiBold"), RED, "mm", ease((t - 1.8) / 1.0))
        out = ease((n / FPS - t) / 0.5)
        yield fade(c.array(), out)


def sec_finish(n, ctx):
    eps = ctx["eps"]
    first = next(e for e in eps if e[2])
    best = np.maximum.accumulate([e[1] for e in eps[: first[0] + 1]])
    q, frac = ctx["track_q"], ctx["track_frac"]
    base = Canvas()
    arr = base.array().copy()
    cv2.polylines(arr, [q.astype(np.int32)], False, (44, 50, 64), 26, cv2.LINE_AA)
    cv2.polylines(arr, [q.astype(np.int32)], False, (24, 28, 38), 18, cv2.LINE_AA)
    base_img = Image.fromarray(arr)
    grow = n - int(2.5 * FPS)
    for i in range(n):
        t = i / FPS
        k = ease(i / grow) if i < grow else 1.0
        att = int(round(k * first[0]))
        prog = float(best[att])
        done = i >= grow
        arr = np.asarray(base_img).copy()
        upto = max(2, int(np.searchsorted(frac, prog)))
        col = GREEN if done else RED
        glow = np.zeros_like(arr)
        cv2.polylines(glow, [q[:upto].astype(np.int32)], False, col, 30, cv2.LINE_AA)
        glow = cv2.GaussianBlur(glow, (0, 0), 14)
        arr = cv2.add(arr, (glow * 0.8).astype(np.uint8))
        cv2.polylines(arr, [q[:upto].astype(np.int32)], False, col, 10, cv2.LINE_AA)
        hx, hy = q[upto - 1].astype(int)
        cv2.circle(arr, (hx, hy), 14, (255, 255, 255), -1, cv2.LINE_AA)
        c = Canvas(Image.fromarray(arr))
        a = ease(t / 0.6)
        section_header(c, 1, "Learning to finish", a)
        c.text((120, 260), "ATTEMPT", font(28, "SemiBold"), MUTED, alpha=a)
        c.text((120, 296), f"{max(att, 1):,}", font(130, "Bold"), TEXT, alpha=a)
        c.text((120, 470), "FURTHEST IT HAS EVER DRIVEN", font(28, "SemiBold"), MUTED, alpha=a)
        c.text((120, 506), f"{prog * 100:.0f}%", font(110, "Bold"), col, alpha=a)
        if done:
            b = ease((i - grow) / (0.5 * FPS))
            c.text((120, 700), "FIRST FINISH", font(46, "Bold"), GREEN, alpha=b)
            c.text((120, 760), f"attempt {first[0]:,}  ·  {first[3]:.1f} s", font(36), TEXT, alpha=b)
        else:
            c.text((120, 700), "It starts knowing nothing:", font(32, "Light"), MUTED, alpha=a)
            c.text((120, 744), "no rules, no example laps, just trial and error.", font(32, "Light"),
                   MUTED, alpha=a)
        yield fade(c.array(), ease((n / FPS - t) / 0.4))


def sec_faster(n, ctx):
    rows, eps, rec = ctx["bands"], ctx["eps"], ctx["record"]
    x0, x1, y0, y1 = 200, 1800, 330, 900
    hi_x = eps[-1][0]
    t_lo, t_hi = 24.0, 30.0

    def px(a):
        return x0 + np.asarray(a) / hi_x * (x1 - x0)

    def py(s):
        return y1 - (np.clip(s, t_lo, t_hi) - t_lo) / (t_hi - t_lo) * (y1 - y0)

    base = Canvas()
    for s in range(24, 31, 1):
        base.d.line([(x0, py(s)), (x1, py(s))], fill=GRID, width=1)
        base.text((x0 - 20, py(s)), f"{s} s", font(24), MUTED, "rm")
    for a in range(0, hi_x + 1, 5000):
        if True:
            base.d.line([(px(a), y1), (px(a), y1 + 10)], fill=MUTED, width=2)
            base.text((px(a), y1 + 22), f"{a:,}", font(24), MUTED, "mt")
    base.text(((x0 + x1) / 2, y1 + 66), "ATTEMPT", font(22, "SemiBold"), MUTED, "mt")

    xs = px(rows[:, 0])
    band = np.r_[np.c_[xs, py(rows[:, 1])], np.c_[xs, py(rows[:, 3])][::-1]]
    med = np.c_[xs, py(rows[:, 2])]
    full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fd = ImageDraw.Draw(full)
    fd.polygon([tuple(p) for p in band], fill=RED + (60,))
    fd.line([tuple(p) for p in med], fill=RED + (255,), width=6, joint="curve")

    rx, ry = px(rec[0]), py(rec[1])
    sweep = n - int(3.5 * FPS)
    for i in range(n):
        t = i / FPS
        k = ease(i / sweep) if i < sweep else 1.0
        cx = x0 + k * (x1 - x0)
        img = base.img.copy().convert("RGBA")
        layer = full.crop((0, 0, int(cx) + 1, H))
        img.alpha_composite(layer, (0, 0))
        c = Canvas(img)
        a = ease(t / 0.6)
        section_header(c, 2, "Getting faster", a)
        cur = int(np.argmin(np.abs(xs - cx)))
        if k < 1:
            c.d.line([(cx, y0), (cx, y1)], fill=TEXT + (90,), width=2)
            c.d.ellipse([xs[cur] - 9, py(rows[cur, 2]) - 9, xs[cur] + 9, py(rows[cur, 2]) + 9], fill=RED)
        c.text((W - 120, 110), "TYPICAL LAP", font(28, "SemiBold"), MUTED, "ra", a)
        c.text((W - 120, 146), f"{rows[cur, 2]:.1f} s", font(90, "Bold"), TEXT, "ra", a)
        c.text((x0, y0 - 60), "line = typical (median) lap  ·  shaded = middle half of laps",
               font(24), MUTED, alpha=a)
        if cx >= rx:
            b = ease((cx - rx) / 60) if k < 1 else 1.0
            c.d.line([(x0, ry), (x1, ry)], fill=GREEN + (int(200 * b),), width=3)
            c.d.ellipse([rx - 12, ry - 12, rx + 12, ry + 12], fill=GREEN + (int(255 * b),))
            ly = py(29.2)
            c.d.line([(rx, ly + 80), (rx, ry - 14)], fill=GREEN + (int(160 * b),), width=2)
            c.text((rx, ly), f"RECORD {rec[1]:.2f} s", font(40, "Bold"), GREEN, "ma", b)
            c.text((rx, ly + 46), f"attempt {rec[0]:,}  ·  best verified lap", font(24), TEXT, "ma", b)
        yield fade(c.array(), ease((n / FPS - t) / 0.4))


def clip_frames(path, start, n):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-frames:v", str(n),
           "-vf", f"scale={W}:{H},fps={FPS}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H * 3
    last = np.zeros((H, W, 3), np.uint8)
    for _ in range(n):
        buf = p.stdout.read(size)
        if len(buf) == size:
            last = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        yield last
    p.stdout.close()
    p.wait()


def sec_clip(path, start, num, title, sub):
    def gen(n, ctx):
        for i, fr in enumerate(clip_frames(path, start, n)):
            t, left = i / FPS, (n - i) / FPS
            c = Canvas(Image.fromarray(fr))
            caption(c, num, title, sub, ease((t - 0.6) / 0.6) * ease((left - 1.0) / 0.6))
            yield fade(c.array(), ease(t / 0.5) * ease(left / 0.5))
    return gen


def sec_end(n, ctx):
    st, rec = ctx["status"], ctx["record"]
    stats = [(f"{st['episodes']:,}", "attempts"),
             (f"{st['total_steps'] / 1e6:.1f} M", "driving decisions"),
             (f"{st['finishes'] / st['episodes'] * 100:.0f}%", "of attempts finished"),
             (f"{rec[1]:.2f} s", "best verified lap")]
    for i in range(n):
        t = i / FPS
        c = Canvas()
        c.text((W // 2, 200), "TRACKBOT", font(90, "Bold"), TEXT, "mm", ease(t / 0.6))
        for j, (big, small) in enumerate(stats):
            a = ease((t - 0.4 - 0.25 * j) / 0.6)
            x = 300 + j * 440
            c.text((x, 430), big, font(84, "Bold"), GREEN if j == 3 else TEXT, "mm", a)
            c.text((x, 500), small.upper(), font(24, "SemiBold"), MUTED, "mm", a)
        a = ease((t - 1.6) / 0.6)
        c.text((W // 2, 640), "M-IQN  ·  Go-Explore restarts  ·  SimBa network  ·  PyTorch on CPU",
               font(32), TEXT, "mm", a)
        c.text((W // 2, 700), "github.com/PantherHale/TrackBot", font(40, "SemiBold"), RED, "mm", a)
        c.text((W // 2, 930), "Tool-assisted runs, never submitted to leaderboards.  "
               "Game link adapted from Linesight's Python_Link plugin for TMInterface.", font(24), MUTED, "mm",
               ease((t - 2.2) / 0.6))
        yield fade(c.array(), ease((n / FPS - t) / 1.0))


PLAN = [  # (seconds, generator)
    (6.0, sec_title),
    (14.0, sec_finish),
    (20.0, sec_faster),
    (20.0, sec_clip(TOPDOWN, 6.0, 3, "Its laps, replayed together",
                    "top-down view  ·  each car is one of its laps")),
    (29.5, sec_clip(INGAME, 0.2, 4, "200 of its laps as ghosts",
                    "real game footage  ·  Trackmania Nations Forever, map A01")),
    (9.5, sec_end),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--music")
    ap.add_argument("--still", type=float)
    ap.add_argument("--crf", type=int, default=16)
    args = ap.parse_args()

    eps, status, best = load_run(args.run)
    ctx = {"eps": eps, "status": status, "bands": lap_bands(eps),
           "record": (best["episode"], best["race_time_s"])}
    ctx["track_q"], ctx["track_frac"] = track_xy((780, 200, 1820, 900))
    ctx["track_title"], _ = track_xy((360, 140, 1560, 940))

    if args.still is not None:
        t0 = 0.0
        for secs, gen in PLAN:
            if args.still < t0 + secs:
                k = int((args.still - t0) * FPS)
                for i, fr in enumerate(gen(int(secs * FPS), ctx)):
                    if i == k:
                        Image.fromarray(fr).save(args.out)
                        return
            t0 += secs
        return

    total = sum(s for s, _ in PLAN)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-"]
    if args.music:
        cmd += ["-i", args.music, "-af", f"afade=t=out:st={total - 4}:d=4", "-c:a", "aac", "-b:a", "256k",
                "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "slow", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", args.out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    done = 0
    for secs, gen in PLAN:
        n = int(round(secs * FPS))
        for fr in gen(n, ctx):
            p.stdin.write(np.ascontiguousarray(fr).tobytes())
            done += 1
        print(f"{done / FPS:5.1f}/{total:.1f} s rendered", flush=True)
    p.stdin.close()
    p.wait()
    print("saved", args.out)


if __name__ == "__main__":
    main()
