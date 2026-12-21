"""Offline A/B test of the best-lap lesson. No game, no trainer needed.

Every arm starts from the same place: one saved brain, the run's diary (memory.npz), one best lap, the same
random seeds. Only the best-lap lesson differs:
  new   = scored with the driver's own 32 luck levels (what runs since 2026-12-10 22:17)
  old   = scored with 8 coarser luck levels (what ran before that)
  none  = no best-lap lesson at all (margin_weight 0)
Every 100 lessons it reports the DRIVER's agreement with the best lap (the share of the lap's moments where
the driver's own scoring picks the lap's button) and the lesson's error as the driver sees it.

It only reads files: nothing is written into the run folder. It uses 2 CPU threads for about 45 s per arm
(the diary is 80 MB, the brain 22 MB), so run it while the trainer is stopped or the PC is idle.

  .venv\\Scripts\\python trackbot\\tools\\offline_ab.py [--run tm_A01_v3] [--ckpt ep_07900.pt]
                                                      [--demo best_demo.npz] [--lessons 1500] [--arms new,old,none]

--ckpt is a file name inside <run>/checkpoints, --demo a path (default <run>/best_demo.npz, the run's current
best lap), --arms picks which arms to run (for a quick check: --lessons 100 --arms new).
The brain's settings come from <run>/status.json, so the arms use the run's real margin_weight and demo_margin.
The first published result is in TrackBot_Clean_Inputs_and_BestLap_Lesson_Walkthrough.md, Part D, Step 20."""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
from agent import DQNAgent, IQNAgent   # noqa: E402
from config import Settings            # noqa: E402

N_IN, N_ACT, EVERY = 48, 12, 100
TAUS8 = (torch.arange(8, dtype=torch.float32) + 0.5) / 8
NEW_MARGIN_ERROR = IQNAgent.margin_error


def old_margin_error(self, states, buttons):
    """The lesson's scoring before 2026-12-10 22:17: 8 luck levels instead of the driver's 32."""
    q = self.q_net(states, TAUS8.expand(len(buttons), -1)).mean(dim=1)
    q_lap = q.gather(1, buttons.unsqueeze(1)).squeeze(1)
    margins = torch.full_like(q, self.demo_margin)
    margins.scatter_(1, buttons.unsqueeze(1), 0.0)
    return ((q + margins).max(dim=1).values - q_lap).mean()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Offline A/B test of the best-lap lesson (reads files only).")
    p.add_argument("--run", default="tm_A01_v3", help="run folder name under runs/")
    p.add_argument("--ckpt", default="ep_07900.pt", help="brain file inside <run>/checkpoints")
    p.add_argument("--demo", default=None, help="best-lap file (.npz with states and actions); default <run>/best_demo.npz")
    p.add_argument("--lessons", type=int, default=1500, help="lessons per arm")
    p.add_argument("--arms", default="new,old,none", help="comma list of: new, old, none")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    run = ROOT / "runs" / a.run
    ckpt = run / "checkpoints" / a.ckpt
    demo_file = Path(a.demo) if a.demo else run / "best_demo.npz"
    wanted = [x.strip() for x in a.arms.split(",") if x.strip()]
    unknown = [x for x in wanted if x not in ("new", "old", "none")]
    if unknown or not wanted:
        sys.exit(f"--arms must be a comma list of new, old, none (got {a.arms!r})")
    for f in (ckpt, demo_file, run / "memory.npz", run / "status.json"):
        if not f.exists():
            sys.exit(f"missing file: {f}")

    cfg = json.loads((run / "status.json").read_text(encoding="utf-8"))["config"]
    names = {f.name for f in dataclasses.fields(Settings)}
    settings = Settings(**{k: v for k, v in cfg.items() if k in names})
    print(f"margin_weight {settings.margin_weight}, demo_margin {settings.demo_margin}, sil_weight {settings.sil_weight}, "
          f"async_learn {settings.async_learn}; start {ckpt.name}; {a.lessons} lessons per arm", flush=True)

    with np.load(demo_file) as d:
        states, actions = d["states"].astype(np.float32), d["actions"].astype(np.int64)
    print(f"best lap used: {len(actions)} moments ({demo_file.name})", flush=True)

    def build():
        torch.manual_seed(0)
        np.random.seed(0)
        ag = DQNAgent.from_settings(settings, N_IN, N_ACT)
        ag.load(ckpt)
        n = ag.memory.load(run / "memory.npz")
        ag.set_demo(states, actions, np.zeros(len(actions), dtype=np.float32))
        return ag, n

    def driver_error(ag):
        ds, da, _ = ag.demo
        with torch.no_grad():
            return float(NEW_MARGIN_ERROR(ag, ds, da))

    def arm(label, margin_error, weight):
        ag, n = build()
        ag.margin_weight = weight
        IQNAgent.margin_error = margin_error
        try:
            torch.manual_seed(1)
            np.random.seed(1)
            pts = [(0, ag.demo_agreement(), driver_error(ag))]
            t0 = time.time()
            for i in range(1, a.lessons + 1):
                ag.learn()
                if i % EVERY == 0:
                    pts.append((i, ag.demo_agreement(), driver_error(ag)))
        finally:
            IQNAgent.margin_error = NEW_MARGIN_ERROR
        print(f"\n[{label}] diary {n} moments, {time.time() - t0:.0f} s", flush=True)
        print("  lessons: " + " ".join(f"{p[0]:5d}" for p in pts))
        print("  agree  : " + " ".join(f"{p[1]:5.3f}" for p in pts))
        print("  error  : " + " ".join(f"{p[2]:5.3f}" for p in pts), flush=True)
        return pts

    arms = {"new": ("new: 32 levels", NEW_MARGIN_ERROR, settings.margin_weight),
            "old": ("old: 8 levels", old_margin_error, settings.margin_weight),
            "none": ("none: no best-lap lesson", NEW_MARGIN_ERROR, 0.0)}
    res = {k: arm(*arms[k]) for k in wanted}
    first = next(iter(res.values()))
    print("\nfinal driver agreement after", a.lessons, "lessons:",
          {k: round(v[-1][1], 3) for k, v in res.items()}, " (start", round(first[0][1], 3), ")")
    return res


if __name__ == "__main__":
    main()
