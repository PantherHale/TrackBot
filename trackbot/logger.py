# logger.py — the bot's LOGBOOK.
# Writes three files per training run into RL/runs/<run name>/ that the
# dashboard reads every 2 seconds:
#   status.json    — a summary card: how many runs, best progress, state...
#   metrics.jsonl  — one line per run (episode): reward, progress, epsilon...
#   map.json       — the track shape + the last few paths the car drove

import json
import os
import time
from datetime import datetime
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _write_json(path, data):
    # Write to a temporary file first, then swap it in, so the dashboard
    # never reads a half-written file. (On Windows the swap can fail for a
    # moment if the dashboard is reading it: then just write directly.)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    for _ in range(5):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05)
    path.write_text(json.dumps(data), encoding="utf-8")
    tmp.unlink(missing_ok=True)


def is_full_finish(row):
    """A finished lap driven in one go from the start line by the bot itself: not a
    Go-Explore restart, and not a demo lap (the best lap's buttons replayed as a lesson)."""
    return bool(row.get("finished")) and not row.get("start_m") and not row.get("demo")


class RunLogger:
    def __init__(self, run_name, env_name, config, map_data, keep_paths=24, resume_from=None):
        """resume_from = None for a fresh run, or the episode number we continue from."""
        self.dir = RUNS_DIR / run_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.dir / "metrics.jsonl"
        resume = resume_from is not None and resume_from > 0
        if not resume:
            self.metrics_path.write_text("", encoding="utf-8")   # fresh run: empty file
        elif self.metrics_path.exists():
            # Keep only the runs that happened BEFORE the saved brain (a crash may have
            # logged a few runs after the last save: those would appear twice).
            kept = []
            for line in self.metrics_path.read_text(encoding="utf-8").splitlines():
                try:
                    if json.loads(line)["episode"] < resume_from:
                        kept.append(line)
                except (ValueError, KeyError):
                    pass                                          # skip a broken line
            self.metrics_path.write_text("".join(l + "\n" for l in kept), encoding="utf-8")
        self.start = time.time()
        self.keep_paths = keep_paths
        self.map = dict(map_data, paths=[])
        self.status = {
            "run": run_name, "env": env_name, "state": "training",
            "started": _now(), "updated": _now(), "episodes": 0, "total_steps": 0,
            "best_progress": 0.0, "best_time_s": None, "finishes": 0,
            # best_time_s counts every finish, also Go-Explore ones (an earlier run drove the
            # first part); best_full_time_s only counts laps driven in one go from the start
            "best_full_time_s": None,
            "message": "warming up: filling the memory with random driving",
            "config": config,
        }
        if resume and (self.dir / "status.json").exists():
            try:
                old = json.loads((self.dir / "status.json").read_text(encoding="utf-8"))
            except ValueError:
                old = {}                                          # damaged file: start the card fresh
            for k in ("best_progress", "best_time_s", "best_full_time_s", "finishes", "started"):
                self.status[k] = old.get(k, self.status[k])
            if self.status["best_full_time_s"] is None and self.metrics_path.exists():
                # a run from before this number existed: work it out from its laps
                full = []
                for line in self.metrics_path.read_text(encoding="utf-8").splitlines():
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if is_full_finish(r):
                        full.append(r["race_time_s"])
                self.status["best_full_time_s"] = min(full) if full else None
        _write_json(self.dir / "status.json", self.status)
        _write_json(self.dir / "map.json", self.map)

    @property
    def wall_s(self):
        return time.time() - self.start

    def episode(self, row, path_xy):
        """Record one finished run (episode)."""
        row = dict(row, wall_s=round(self.wall_s, 1))
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        st = self.status
        st["episodes"] = row["episode"] + 1
        st["total_steps"] = row["total_steps"]
        st["best_progress"] = max(st["best_progress"], row["progress"])
        if row["finished"]:
            st["finishes"] += 1
            if st["best_time_s"] is None or row["race_time_s"] < st["best_time_s"]:
                st["best_time_s"] = row["race_time_s"]
            if is_full_finish(row) and (st.get("best_full_time_s") is None
                                        or row["race_time_s"] < st["best_full_time_s"]):
                st["best_full_time_s"] = row["race_time_s"]
        st["updated"] = _now()
        _write_json(self.dir / "status.json", st)

        # Keep the last few driven paths for the map (the dashboard's "swarm" replays
        # them all at once). Each point: [x, y, speed km/h]; at most ~300 points a
        # path, and "dt" says how many seconds of race time lie between two points.
        stride = max(3, -(-len(path_xy) // 300))
        pts = [[round(p[0], 1), round(p[1], 1), round(p[2]) if len(p) > 2 else 0] for p in path_xy[::stride]]
        step_s = row["race_time_s"] / row["steps"] if row.get("steps") else 0.05
        self.map["paths"].append({"episode": row["episode"], "progress": row["progress"],
                                  "finished": row["finished"], "race_time_s": row["race_time_s"],
                                  "eval": bool(row.get("eval")), "dt": round(step_s * stride, 4),
                                  "points": pts})
        self.map["paths"] = self.map["paths"][-self.keep_paths:]
        _write_json(self.dir / "map.json", self.map)

    # ---- live feed: where the car is RIGHT NOW (the dashboard reads it ~10x a second)
    LIVE_EVERY_S = 0.1

    def live_due(self):
        return time.time() - getattr(self, "_live_t", 0.0) >= self.LIVE_EVERY_S

    def live(self, data):
        self._live_t = time.time()
        _write_json(self.dir / "live.json", dict(data, t=round(self._live_t, 3), state=self.status["state"]))

    def set_state(self, state, message=""):
        self.status["state"] = state
        self.status["message"] = message
        self.status["updated"] = _now()
        _write_json(self.dir / "status.json", self.status)

    def message(self, text):
        self.status["message"] = text
