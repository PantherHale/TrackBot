# report.py — picture report of a run: PNG charts + a short text summary.
#
#   .venv\Scripts\python.exe trackbot\report.py tm_A01
#
# Writes runs/<run>/report/:
#   1_learning.png   how far each attempt got, over time (+ rolling average, exams marked)
#   2_best_lap.png   the best attempt drawn on the track, coloured by speed
#   3_progress.png   how far attempts got: early half vs late half of the run
#   4_laps.png       the last attempts overlaid on the track (where they crash)
#   summary.json / summary.txt   the numbers, for reading or for further analysis
# Only reads the run's files; never touches the brain or the game.

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

RUNS = Path(__file__).resolve().parents[1] / "runs"
BG, INK, MUTED, ACCENT = "#15171a", "#e6e6e6", "#8a8f98", "#f2a33a"


def _style(ax, title):
    ax.set_facecolor(BG)
    ax.set_title(title, color=INK, loc="left", fontsize=12)
    ax.tick_params(colors=MUTED, labelsize=9)
    for s in ax.spines.values():
        s.set_color("#2a2d33")
    ax.grid(color="#24272c", linewidth=0.6)


def _fig(w=10, h=5):
    fig, ax = plt.subplots(figsize=(w, h), dpi=110)
    fig.patch.set_facecolor(BG)
    return fig, ax


def _track(ax, m):
    t = np.asarray(m.get("track") or [])
    if len(t):
        ax.plot(t[:, 0], t[:, 1], color="#3a3e45", linewidth=max(2, (m.get("width") or 12) / 2),
                solid_capstyle="round", zorder=1)
        ax.plot(t[:1, 0], t[:1, 1], "o", color=INK, markersize=6, zorder=4)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])


def _speed_line(ax, pts, vmax):
    p = np.asarray(pts, dtype=float)
    if len(p) < 2:
        return None
    segs = np.stack([p[:-1, :2], p[1:, :2]], axis=1)
    lc = LineCollection(segs, cmap="plasma", norm=plt.Normalize(0, vmax), linewidth=3, zorder=3)
    lc.set_array(p[:-1, 2])
    ax.add_collection(lc)
    return lc


def _wall_hours(rows):
    """wall_s is a clock since each (re)start: add up its rises, restarting on resets."""
    total, prev = 0.0, 0.0
    for r in rows:
        w = r.get("wall_s", 0) or 0
        total += w - prev if w >= prev else w
        prev = w
    return total / 3600


def make(run):
    rdir = RUNS / run if not Path(run).exists() else Path(run)
    rows = [json.loads(l) for l in (rdir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        sys.exit("No attempts logged yet.")
    m = json.loads((rdir / "map.json").read_text(encoding="utf-8")) if (rdir / "map.json").exists() else {}
    best = json.loads((rdir / "best_run.json").read_text(encoding="utf-8")) if (rdir / "best_run.json").exists() else None
    out = rdir / "report"
    out.mkdir(exist_ok=True)

    ep = np.array([r["episode"] for r in rows]) + 1
    prog = np.array([r["progress"] for r in rows]) * 100
    fin = np.array([bool(r.get("finished")) for r in rows])
    ex = np.array([bool(r.get("eval")) for r in rows])
    speed = np.array([r.get("avg_speed_kmh", 0) for r in rows])

    # 1. learning curve
    fig, ax = _fig()
    _style(ax, "How far each attempt got")
    ax.scatter(ep[~ex], prog[~ex], s=6, color=MUTED, alpha=0.5, label="practice (some random buttons)")
    ax.scatter(ep[ex], prog[ex], s=18, color=ACCENT, label="exam (no randomness)")
    win = max(5, len(rows) // 30)
    if len(rows) >= win:
        roll = np.convolve(prog, np.ones(win) / win, mode="valid")
        ax.plot(ep[win - 1:], roll, color=INK, linewidth=2, label=f"average of {win}")
    if fin.any():
        ax.scatter(ep[fin], prog[fin], s=40, marker="*", color="#6fd08c", label="finished")
    ax.set_xlabel("attempt", color=MUTED); ax.set_ylabel("% of track", color=MUTED)
    ax.set_ylim(0, 105)
    ax.legend(facecolor=BG, edgecolor="#2a2d33", labelcolor=INK, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "1_learning.png", facecolor=BG); plt.close(fig)

    # 2. best lap on the track
    vmax = 1
    if best and best.get("path"):
        vmax = max(1, max(p[2] for p in best["path"]))
        fig, ax = _fig(9, 7)
        _style(ax, f"Best attempt #{best['episode'] + 1}: "
                   + (f"finished in {best['race_time_s']:.2f}s" if best["finished"]
                      else f"{best['progress']:.0%} of the track"))
        _track(ax, m)
        lc = _speed_line(ax, best["path"], vmax)
        end = best["path"][-1]
        ax.plot(end[0], end[1], "x", color="#ff5a5a", markersize=10, mew=2, zorder=5)
        if lc is not None:
            cb = fig.colorbar(lc, ax=ax, fraction=0.03); cb.set_label("km/h", color=MUTED)
            cb.ax.tick_params(colors=MUTED)
        ax.autoscale()
        fig.tight_layout(); fig.savefig(out / "2_best_lap.png", facecolor=BG); plt.close(fig)

    # 3. progress distribution, early vs late
    fig, ax = _fig()
    _style(ax, "Where attempts end: first half vs second half of training")
    half = len(prog) // 2
    bins = np.linspace(0, 100, 21)
    if half:
        ax.hist(prog[:half], bins=bins, color=MUTED, alpha=0.6, label=f"attempts 1-{half}")
    ax.hist(prog[half:], bins=bins, color=ACCENT, alpha=0.7, label=f"attempts {half + 1}-{len(prog)}")
    ax.set_xlabel("% of track reached", color=MUTED); ax.set_ylabel("attempts", color=MUTED)
    ax.legend(facecolor=BG, edgecolor="#2a2d33", labelcolor=INK, fontsize=8)
    fig.tight_layout(); fig.savefig(out / "3_progress.png", facecolor=BG); plt.close(fig)

    # 4. last laps overlaid: where do they crash?
    paths = m.get("paths") or []
    if paths:
        fig, ax = _fig(9, 7)
        _style(ax, f"Last {len(paths)} attempts (x = where each one ended)")
        _track(ax, m)
        vmax2 = max(1, max((p[2] for pa in paths for p in pa["points"]), default=1))
        for pa in paths:
            _speed_line(ax, pa["points"], vmax2)
            e = pa["points"][-1]
            ax.plot(e[0], e[1], "x", color="#ff5a5a", markersize=6, alpha=0.8, zorder=5)
        ax.autoscale()
        fig.tight_layout(); fig.savefig(out / "4_laps.png", facecolor=BG); plt.close(fig)

    # summary numbers
    def avg(a):
        return round(float(np.mean(a)), 1) if len(a) else None
    tenth = max(1, len(prog) // 10)
    s = {
        "run": rdir.name, "made": datetime.now().isoformat(timespec="seconds"),
        "attempts": len(rows), "total_steps": rows[-1].get("total_steps"),
        "training_hours": round(_wall_hours(rows), 2),
        "finishes": int(fin.sum()),
        "best_time_s": min((r["race_time_s"] for r in rows if r.get("finished")), default=None),
        "best_progress_pct": round(float(prog.max()), 1),
        "avg_progress_first10pct": avg(prog[:tenth]), "avg_progress_last10pct": avg(prog[-tenth:]),
        "avg_exam_progress_last10": avg(prog[ex][-10:]),
        "avg_speed_last10pct_kmh": avg(speed[-tenth:]),
        "epsilon_now": rows[-1].get("epsilon"),
        "best_attempt": (best or {}).get("episode", -1) + 1 if best else None,
        "images": sorted(p.name for p in out.glob("*.png")),
    }
    (out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    (out / "summary.txt").write_text("\n".join(f"{k}: {v}" for k, v in s.items()), encoding="utf-8")
    print(f"Report written to {out}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Make a picture report of a run.")
    p.add_argument("run", help="run name, e.g. tm_A01")
    make(p.parse_args(argv).run)


if __name__ == "__main__":
    main()
