"""TrackBot Studio server: the control room for training and racing the driver.

A tiny web server that lets you WATCH and CONTROL everything in your browser.
It uses ONLY Python's standard library (nothing to install) and listens on
127.0.0.1 (your own computer) so nobody else on the network can reach it.

Start it with:
    .venv\\Scripts\\python.exe trackbot\\dashboard\\serve.py --open

Then visit http://127.0.0.1:8765

What it serves (GET):
    /                                   the page (index.html + style.css + *.js)
    /api/runs                           list of runs + status.json + small extras
    /api/run/<name>/metrics?since=<n>   metric rows from line n onwards
    /api/run/<name>/map                 the track map JSON (paths are [x, y, speed_kmh])
    /api/run/<name>/live                where the car is right now (written ~10x a second while training)
    /api/tracks                         the simulator tracks (shape + length)
    /api/schema                         the algorithms and every setting (type, default, group)
    /api/tm/status?port=<p>             Trackmania setup checklist (files, calibration, lines, game port)
    /api/jobs?tail=<n>, /api/job/<id>?tail=<n>   programs this server started (+ output lines)

What it does (POST, JSON body, header "X-TrackBot: 1" required):
    /api/train                          {env, track, minutes, run_name, algo?, settings?, from_run?,
                                         line?, port?, game_speed?, time_limit?}
    /api/run/<name>/stop                asks training to stop after the current episode
    /api/run/<name>/notes               {text}  save a short note about the run
    /api/run/<name>/delete              move the run to runs/.trash (refused while it trains)
    /api/run/<name>/continue            {minutes}  continue from last.pt
    /api/run/<name>/exam                {track, runs?}  exam best.pt with evaluate.py
    /api/tm/check                       {port?}   run tm_check.py
    /api/tm/record                      {name, port?}   run record_line.py
    /api/tests                          run the automatic tests
    /api/job/<id>/stop                  stop a program this server started

Safety rules:
  * only 127.0.0.1 (and the Host header must say so: blocks "DNS rebinding");
  * every POST needs the custom header X-TrackBot: 1 and Content-Type application/json.
    A web page on another site cannot send that header without our permission,
    and we never send CORS headers, so other sites cannot call the API;
  * programs are started with a fixed argument list (never through a shell),
    and every value is checked against a whitelist / pattern / number range first.
"""

import argparse
import json
import math
import mimetypes
import os
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

# The folder this file lives in (index.html, style.css, *.js are here too).
DASH_DIR = Path(__file__).resolve().parent
RL_ROOT = DASH_DIR.parents[1]                       # the RL folder
TRACKBOT_DIR = RL_ROOT / "trackbot"
TRAIN_PY = TRACKBOT_DIR / "train.py"
EVAL_PY = TRACKBOT_DIR / "evaluate.py"
REPLAY_PY = TRACKBOT_DIR / "replay_best.py"
TM_CHECK_PY = TRACKBOT_DIR / "tm_check.py"
RECORD_PY = TRACKBOT_DIR / "record_line.py"
LINES_DIR = TRACKBOT_DIR / "lines"
TESTS_DIR = TRACKBOT_DIR / "tests"
JOBS_DIR = DASH_DIR / "jobs"                        # one .log file per started program

# Default place where the trainer writes runs: <RL root>/runs
DEFAULT_RUNS_DIR = RL_ROOT / "runs"

# A run name may only contain letters, digits, underscore, dot and dash.
# This blocks things like "../../windows" (path traversal).
RUN_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
NEW_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,60}$")   # names we allow when CREATING a run
LINE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")        # racing line name (without .npy)
LINE_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}\.npy$")
TRACK_RE = re.compile(r"^(starter|aurora|[0-9]{1,3})$")
JOB_ID_RE = re.compile(r"^[a-z0-9_]{1,24}$")

MIN_MINUTES, MAX_MINUTES = 1, 600
MAX_BODY = 10 * 1024                                # POST bodies bigger than this are refused
MAX_TRAIN_JOBS = 2                                  # laptop limit: at most 2 trainings from here
MAX_EXAM_JOBS = 2
MAX_JOBS_KEPT = 60
MAX_SETTINGS = 40
ACTIVE_WINDOW_S = 90                                # status.json updated this recently = training
DEFAULT_TM_PORT = 8478

# Only these static files may be downloaded from the dashboard folder.
STATIC_EXTENSIONS = {".html", ".css", ".js", ".svg", ".png", ".ico", ".txt"}

CSP = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data:; media-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class ApiError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


# ------------------------------------------------------------------ files
def read_json_file(path):
    """Read a JSON file. Returns None if it is missing or half-written."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        # The trainer may be in the middle of writing it; just try next poll.
        return None


def safe_run_dir(runs_dir, name):
    """Return the folder of run `name`, or None if the name is not safe."""
    if not isinstance(name, str) or not RUN_NAME_RE.match(name) or name.startswith("."):
        return None
    candidate = (runs_dir / name).resolve()
    # The resolved path must still be directly inside the runs folder.
    if candidate.parent != runs_dir.resolve() or not candidate.is_dir():
        return None
    return candidate


def run_is_active(run_dir):
    """True if the run's status.json says 'training' and was touched very recently."""
    st = read_json_file(run_dir / "status.json") or {}
    if st.get("state") != "training":
        return False
    try:
        age = time.time() - (run_dir / "status.json").stat().st_mtime
    except OSError:
        return False
    return age < ACTIVE_WINDOW_S


def list_runs(runs_dir, busy_runs=()):
    """All runs (subfolders), newest first, each with its status.json and a few flags."""
    runs = []
    if runs_dir.is_dir():
        for sub in runs_dir.iterdir():
            if not sub.is_dir() or not RUN_NAME_RE.match(sub.name) or sub.name.startswith("."):
                continue
            status = read_json_file(sub / "status.json") or {}
            try:
                mtime = max(
                    (p.stat().st_mtime for p in (sub / "status.json", sub / "metrics.jsonl") if p.exists()),
                    default=sub.stat().st_mtime,
                )
            except OSError:
                mtime = 0
            runs.append({
                "name": sub.name, "mtime": mtime, "status": status,
                "has_best": (sub / "best.pt").is_file(),
                "has_last": (sub / "last.pt").is_file(),
                "stop_requested": (sub / "STOP").exists(),
                "notes": read_notes(sub),
                "checkpoints": list_checkpoints(sub),
                "best_run": best_run_info(sub),
                "videos": sorted(p.name for p in (sub / "videos").glob("*.mp4")) if (sub / "videos").is_dir() else [],
                "active": run_is_active(sub) or sub.name in busy_runs,
            })
    runs.sort(key=lambda r: r["mtime"], reverse=True)
    return runs


def read_metrics(run_dir, since):
    """Rows of metrics.jsonl from line number `since` onwards.

    Returns (rows, next_line). `next_line` is what the page should ask for next
    time. A last line that is not finished yet (no newline / bad JSON) is
    skipped and NOT counted, so we pick it up again on the next poll.
    """
    path = run_dir / "metrics.jsonl"
    rows = []
    if not path.exists():
        return rows, since
    line_no = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                if not raw.endswith("\n"):
                    break  # partial last line: wait for the trainer to finish it
                if line_no >= since:
                    text = raw.strip()
                    if text:
                        try:
                            rows.append(json.loads(text))
                        except ValueError:
                            break  # corrupt/partial line: stop here, retry later
                line_no += 1
    except OSError:
        pass
    return rows, line_no


# ------------------------------------------------------------------ config (algorithms + settings)
_schema_cache = None


def load_config_module():
    if str(TRACKBOT_DIR) not in sys.path:
        sys.path.append(str(TRACKBOT_DIR))
    try:
        import config                                   # trackbot/config.py (standard library only)
    except Exception as exc:
        raise ApiError(500, f"cannot load trackbot/config.py ({type(exc).__name__}: {exc})")
    return config


def build_schema():
    """{"algorithms": [...], "settings": [...]} straight from trackbot/config.py (cached)."""
    global _schema_cache
    if _schema_cache is None:
        cfg = load_config_module()
        algos = [{"key": k, "name": v["name"], "about": v["about"], "switches": v["switches"]}
                 for k, v in cfg.ALGORITHMS.items()]
        _schema_cache = {"algorithms": algos, "settings": cfg.settings_schema()}
    return _schema_cache


# Sensible limits so a typo cannot ask a laptop for 40 GB of memory or a 1 hour batch.
SETTING_LIMITS = {
    "hidden": (8, 2048), "batch_size": (1, 2048), "memory_size": (1000, 2_000_000),
    "learn_start": (0, 2_000_000), "learn_every": (1, 1000), "target_every": (1, 1_000_000),
    "n_step": (1, 20), "eps_decay_steps": (1, 100_000_000), "eval_every": (1, 100_000),
    "gamma": (0.0, 1.0), "eps_start": (0.0, 1.0), "eps_end": (0.0, 1.0), "lr": (1e-8, 1.0),
    "stuck_seconds": (0.1, 600.0), "time_limit_s": (1.0, 3600.0), "lookahead_spacing_m": (0.5, 200.0),
}


def cast_setting(info, value):
    """Check one setting value against its schema entry and return it as text for --set."""
    key, kind = info["key"], info["type"]
    bad = ApiError(400, f"setting '{key}' must be a {kind}")
    if kind == "bool":
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            return value.strip().lower()
        raise bad
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise bad
    if kind == "str":
        if not isinstance(value, str) or not re.match(r"^[A-Za-z0-9_.-]{1,60}$", value):
            raise bad
        return value
    try:
        num = float(value)
    except (TypeError, ValueError):
        raise bad
    if not math.isfinite(num):
        raise bad
    if kind == "int":
        if num != int(num):
            raise ApiError(400, f"setting '{key}' must be a whole number")
        num = int(num)
    lo, hi = SETTING_LIMITS.get(key, (-1e6, 1e9))
    if not (lo <= num <= hi):
        raise ApiError(400, f"setting '{key}' must be between {lo:g} and {hi:g}")
    return str(num) if kind == "int" else repr(float(num))


def check_algo(value):
    if value in (None, ""):
        return None
    cfg = load_config_module()
    if not isinstance(value, str) or value not in cfg.ALGORITHMS:
        raise ApiError(400, "unknown algorithm. Known: " + ", ".join(cfg.ALGORITHMS))
    return value


def check_settings(value):
    """Validate the settings object and return ['key=value', ...] for repeated --set."""
    if value in (None, {}):
        return []
    if not isinstance(value, dict):
        raise ApiError(400, "settings must be an object of key: value")
    if len(value) > MAX_SETTINGS:
        raise ApiError(400, f"too many settings (max {MAX_SETTINGS})")
    schema = {s["key"]: s for s in build_schema()["settings"]}
    pairs = []
    for key, raw in value.items():
        info = schema.get(key) if isinstance(key, str) else None
        if info is None:
            raise ApiError(400, f"unknown setting '{key}'")
        if info["locked"]:
            raise ApiError(400, f"setting '{key}' is locked (it would change the shape of the brain)")
        if key == "algorithm":
            raise ApiError(400, "choose the algorithm with the 'algo' field, not in settings")
        pairs.append(f"{key}={cast_setting(info, raw)}")
    return pairs


# ------------------------------------------------------------------ tracks
_tracks_cache = None
_tracks_lock = threading.Lock()


def build_tracks():
    """Shape of every track we offer: Aurora Ring + random tracks 0..20 (cached)."""
    global _tracks_cache
    with _tracks_lock:
        if _tracks_cache is not None:
            return _tracks_cache
        if str(TRACKBOT_DIR) not in sys.path:
            sys.path.append(str(TRACKBOT_DIR))
        try:
            from envs.sim_track import SimTrackEnv      # needs numpy (the project venv has it)
        except Exception as exc:
            raise ApiError(500, f"cannot load the simulator ({type(exc).__name__}: {exc}). "
                                f"Start the dashboard with the project's .venv python.")
        out = []
        specs = [("starter", "Starter Loop", "simple loop"), ("aurora", "Aurora Ring", "F1-style circuit")] + \
                [(str(i), f"Track {i}", "random track") for i in range(21)]
        for tid, name, kind in specs:
            env = SimTrackEnv(track_seed=tid if not tid.isdigit() else int(tid))
            pts = env.line.points
            step = max(1, int(len(pts) // 180))
            small = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts[::step]]
            closed = bool(((pts[0] - pts[-1]) ** 2).sum() ** 0.5 < 10)
            if closed and small[-1] != small[0]:
                small.append(small[0])
            out.append({"id": tid, "name": name, "kind": kind, "closed": closed,
                        "length_m": round(float(env.line.length), 1),
                        "width_m": float(env.width), "points": small})
        _tracks_cache = out
        return out


# ------------------------------------------------------------------ Trackmania status
_line_len_cache = {}          # (name, mtime, size) -> (points, length_m)


def line_info(path):
    """Points and length (metres, x/z plane) of a recorded racing line, or None when unreadable."""
    try:
        st = path.stat()
    except OSError:
        return None
    key = (path.name, st.st_mtime_ns, st.st_size)
    if key in _line_len_cache:
        return _line_len_cache[key]
    info = {"name": path.name, "points": None, "length_m": None}
    try:
        import numpy as np
        pts = np.load(path, allow_pickle=False)
        info["points"] = int(len(pts))
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 1:
            info["length_m"] = round(float(np.linalg.norm(np.diff(pts[:, [0, 2]], axis=0), axis=1).sum()), 1)
    except Exception:
        pass
    if len(_line_len_cache) > 200:
        _line_len_cache.clear()
    _line_len_cache[key] = info
    return info


def list_lines():
    out = []
    if LINES_DIR.is_dir():
        for p in sorted(LINES_DIR.glob("*.npy")):
            if LINE_FILE_RE.match(p.name) and p.is_file():
                info = line_info(p)
                if info:
                    out.append(info)
    return out


def port_reachable(port, host="127.0.0.1", timeout=0.3):
    """Is something LISTENING on the port? We ask Windows (netstat) and never connect:
    the game plugin treats any connection as the bot and waits for it, which would
    block a real training run that starts right after this check."""
    try:
        out = subprocess.run(["netstat", "-an", "-p", "TCP"], capture_output=True, text=True,
                             timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[0] == "TCP" and parts[1].endswith(f":{port}") and parts[3] == "LISTENING":
            return True
    return False


def check_port(value, default=DEFAULT_TM_PORT):
    if value in (None, ""):
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ApiError(400, "port must be a whole number from 1024 to 65535")
    try:
        f = float(value)
    except ValueError:
        raise ApiError(400, "port must be a whole number from 1024 to 65535")
    if not math.isfinite(f) or f != int(f) or not (1024 <= f <= 65535):
        raise ApiError(400, "port must be a whole number from 1024 to 65535")
    return int(f)


def tm_status(port):
    local = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    loader = Path(local) / "TMLoader"
    home = Path(os.environ.get("USERPROFILE") or Path.home())
    plugin_candidates = [home / "Documents" / "TMInterface" / "Plugins" / "Python_Link.as",
                         home / "OneDrive" / "Documents" / "TMInterface" / "Plugins" / "Python_Link.as"]
    plugin = next((p for p in plugin_candidates if p.is_file()), plugin_candidates[0])
    calib_path = LINES_DIR / "calibration.json"
    calib = read_json_file(calib_path) if calib_path.is_file() else None
    calib_ok = isinstance(calib, dict) and "flip_z" in calib
    lines = list_lines()
    return {
        "tmloader": {"ok": loader.is_dir(), "path": str(loader)},
        "plugin": {"ok": plugin.is_file(), "path": str(plugin)},
        "calibration": {"ok": calib_ok, "path": str(calib_path),
                        "flip_z": calib.get("flip_z") if calib_ok else None},
        "lines": {"ok": len(lines) > 0, "path": str(LINES_DIR), "items": lines},
        "port": {"ok": port_reachable(port), "port": port},
        "setup_doc": "downloads\\TM_SETUP_STEPS.md",
    }


# ------------------------------------------------------------------ validation
def need_dict(body):
    if not isinstance(body, dict):
        raise ApiError(400, "the request body must be a JSON object")
    return body


def check_track(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ApiError(400, "track must be 'starter', 'aurora' or a whole number 0-999")
    text = str(value).strip().lower()
    if not TRACK_RE.match(text):
        raise ApiError(400, "track must be 'starter', 'aurora' or a whole number 0-999")
    return text if not text.isdigit() else str(int(text))


def check_minutes(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ApiError(400, f"minutes must be a whole number {MIN_MINUTES}-{MAX_MINUTES}")
    try:
        f = float(value)
    except ValueError:
        raise ApiError(400, f"minutes must be a whole number {MIN_MINUTES}-{MAX_MINUTES}")
    if not math.isfinite(f) or f != int(f) or not (MIN_MINUTES <= f <= MAX_MINUTES):
        raise ApiError(400, f"minutes must be a whole number {MIN_MINUTES}-{MAX_MINUTES}")
    return int(f)


def check_number(value, lo, hi, what):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ApiError(400, f"{what} must be a number from {lo:g} to {hi:g}")
    try:
        f = float(value)
    except ValueError:
        raise ApiError(400, f"{what} must be a number from {lo:g} to {hi:g}")
    if not math.isfinite(f) or not (lo <= f <= hi):
        raise ApiError(400, f"{what} must be a number from {lo:g} to {hi:g}")
    return f


def check_new_run_name(value):
    if not isinstance(value, str) or not NEW_RUN_NAME_RE.match(value) or set(value) <= {"."}:
        raise ApiError(400, "run name: 1-60 characters, letters, digits, _ . - only")
    return value


def check_line_file(value):
    """A racing line must be a plain *.npy file name that exists directly inside trackbot/lines."""
    if not isinstance(value, str) or not LINE_FILE_RE.match(value) or value.startswith("."):
        raise ApiError(400, "line must be the file name of a recorded racing line (*.npy)")
    target = (LINES_DIR / value).resolve()
    if target.parent != LINES_DIR.resolve() or not target.is_file():
        raise ApiError(400, "that racing line does not exist in trackbot\\lines")
    return target


def read_tail(path, n):
    """Last n lines of a text file (reads only the last 48 KB)."""
    if n <= 0:
        return []
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 48_000))
            data = f.read()
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return text.rstrip("\n").split("\n")[-n:] if text.strip() else []


def tail_arg(query, default):
    try:
        return max(0, min(200, int(query.get("tail", [default])[0])))
    except ValueError:
        return default


# ------------------------------------------------------------------ jobs (programs we started)
class Jobs:
    """Remembers the programs this server started and how they are doing."""

    def __init__(self):
        self.lock = threading.Lock()
        self.items = {}          # id -> job dict (insertion ordered)

    def _state(self, job):
        code = job["proc"].poll()
        if code is None:
            return "running", None
        if job.get("ended") is None:
            job["ended"] = time.time()
        if code == 0:
            return "finished", code
        return ("stopped" if job.get("terminated") else "failed"), code

    def snapshot(self, job, tail=30):
        status, code = self._state(job)
        end = job.get("ended") or time.time()
        return {
            "id": job["id"], "kind": job["kind"], "run": job["run"], "label": job["label"],
            "track": job.get("track"), "env": job.get("env"),
            "status": status, "exit_code": code,
            "stop_requested": bool(job.get("stop_requested")),
            "started": datetime.fromtimestamp(job["started"]).isoformat(timespec="seconds"),
            "elapsed_s": round(end - job["started"], 1),
            "command": job["display"],
            "tail": read_tail(job["log"], tail),
        }

    def running(self, kinds=None):
        with self.lock:
            return [j for j in self.items.values()
                    if j["proc"].poll() is None and (kinds is None or j["kind"] in kinds)]

    def busy_runs(self):
        return {j["run"] for j in self.running(("train", "continue")) if j["run"]}

    def start(self, kind, run, args, track=None, label=None, env=None):
        """Start `python -u <script> args...` detached from this server. No shell involved."""
        JOBS_DIR.mkdir(exist_ok=True)
        jid = kind[0] + secrets.token_hex(4)
        log_path = JOBS_DIR / f"{jid}.log"
        cmd = [sys.executable, "-u"] + args
        flags = 0
        if os.name == "nt":
            # own process group + no console window: Ctrl+C in this window won't kill
            # the training, and closing the dashboard leaves the training running.
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc_env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        with open(log_path, "wb") as log:
            proc = subprocess.Popen(cmd, cwd=str(RL_ROOT), stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, shell=False, creationflags=flags, env=proc_env)
        shown = []
        for i, a in enumerate(args):
            a = str(a)
            if i == 0 and a.lower().endswith(".py"):
                a = Path(a).name
            elif a.startswith(str(RL_ROOT)):
                a = a[len(str(RL_ROOT)):].lstrip("\\/")
            shown.append(a)
        job = {"id": jid, "kind": kind, "run": run, "label": label or run or kind, "track": track, "env": env,
               "proc": proc, "log": log_path, "started": time.time(), "display": "python " + " ".join(shown)}
        def mark_end():                                      # remember exactly when it ended
            proc.wait()
            job["ended"] = time.time()
        threading.Thread(target=mark_end, daemon=True).start()
        with self.lock:
            self.items[jid] = job
            while len(self.items) > MAX_JOBS_KEPT:           # forget the oldest finished ones
                for old_id, old in list(self.items.items()):
                    if old["proc"].poll() is not None:
                        del self.items[old_id]
                        break
                else:
                    break
        return job

    def all(self, tail=8):
        with self.lock:
            jobs = list(self.items.values())
        return [self.snapshot(j, tail) for j in reversed(jobs)]

    def get(self, jid, tail=60):
        with self.lock:
            job = self.items.get(jid)
        return self.snapshot(job, tail) if job else None

    def stop(self, jid, runs_dir):
        with self.lock:
            job = self.items.get(jid)
        if job is None:
            raise ApiError(404, "unknown job")
        if job["proc"].poll() is not None:
            raise ApiError(409, "this job has already ended")
        job["stop_requested"] = True
        if job["kind"] in ("train", "continue") and job["run"]:
            run_dir = safe_run_dir(runs_dir, job["run"])
            if run_dir is None:
                raise ApiError(404, "the run folder of this training is missing")
            (run_dir / "STOP").write_bytes(b"")
            return {"ok": True, "how": "stop-file",
                    "message": "Stop requested: training ends after the current episode."}
        job["terminated"] = True
        try:
            job["proc"].terminate()
        except OSError:
            pass
        return {"ok": True, "how": "terminate", "message": "Job stopped."}


JOBS = Jobs()


# ------------------------------------------------------------------ actions
def too_many(kinds, limit, what):
    if len(JOBS.running(kinds)) >= limit:
        raise ApiError(429, f"already {limit} {what} running from this dashboard. Wait for one to finish.")


def other_active_runs(runs_dir, exclude=()):
    if not runs_dir.is_dir():
        return []
    return [d.name for d in runs_dir.iterdir()
            if d.is_dir() and RUN_NAME_RE.match(d.name) and d.name not in exclude and run_is_active(d)]


def game_busy(runs_dir):
    """The game serves one program at a time: refuse a second Trackmania job. Also counts
    trainings started outside this page (e.g. by overnight.py)."""
    if any(j.get("env") == "tm" for j in JOBS.running(("train", "continue", "replay"))):
        raise ApiError(429, "the game is already busy with a Trackmania job (one at a time)")
    for name in other_active_runs(runs_dir):
        st = read_json_file(runs_dir / name / "status.json") or {}
        if st.get("env") == "tm":
            raise ApiError(429, f"the game is busy: '{name}' is training on it. Stop that first.")


def action_train(runs_dir, body):
    body = need_dict(body)
    env = body.get("env", "sim")
    if env not in ("sim", "tm"):
        raise ApiError(400, "env must be 'sim' or 'tm'")
    minutes = check_minutes(body.get("minutes", 30))
    name = check_new_run_name(body.get("run_name"))
    algo = check_algo(body.get("algo"))
    set_pairs = check_settings(body.get("settings"))
    from_run = body.get("from_run")
    too_many(("train", "continue"), MAX_TRAIN_JOBS, "trainings")
    if name in JOBS.busy_runs():
        raise ApiError(409, f"'{name}' is already being trained by a running job")
    if (runs_dir / name).exists():
        raise ApiError(409, f"a run called '{name}' already exists. Pick another name, or use Continue on it.")

    args = [str(TRAIN_PY), "--env", env, "--minutes", str(minutes), "--run-name", name]
    track = None
    if env == "sim":
        track = check_track(body.get("track", "starter"))
        args += ["--track", track]
    else:
        line = check_line_file(body.get("line"))
        port = check_port(body.get("port"))
        speed = check_number(body.get("game_speed", 1.3), 0.5, 20, "game_speed")
        limit = check_number(body.get("time_limit", 60), 5, 600, "time_limit")
        game_busy(runs_dir)
        track = line.stem
        args += ["--line", str(line), "--port", str(port), "--game-speed", f"{speed:g}",
                 "--time-limit", f"{limit:g}"]
    if algo:
        args += ["--algo", algo]
    for pair in set_pairs:
        args += ["--set", pair]
    if from_run not in (None, ""):
        src = safe_run_dir(runs_dir, from_run)
        if src is None or not (src / "best.pt").is_file():
            raise ApiError(400, "'start from brain': that run does not exist or has no best.pt")
        args += ["--resume", str(src / "best.pt"), "--brain-only"]
    others = other_active_runs(runs_dir)
    job = JOBS.start("train", name, args, track, env=env)
    resp = {"ok": True, "job": JOBS.snapshot(job)}
    if others:
        resp["warning"] = "Other training is already running (" + ", ".join(others[:3]) + "): this laptop may slow down."
    return resp


NOTES_MAX = 500


def best_run_info(run_dir):
    """Summary of the saved best lap (without the long list of button presses)."""
    d = read_json_file(run_dir / "best_run.json")
    if not isinstance(d, dict):
        return None
    return {k: d.get(k) for k in ("episode", "finished", "race_time_s", "progress", "env", "saved")}


def read_notes(run_dir):
    try:
        return (run_dir / "notes.txt").read_text(encoding="utf-8")[:NOTES_MAX]
    except OSError:
        return ""


def list_checkpoints(run_dir):
    """Brain snapshots saved during training: [{"episode": n, "file": "ep_00100.pt"}]."""
    d = run_dir / "checkpoints"
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("ep_*.pt")):
        try:
            out.append({"episode": int(p.stem[3:]), "file": p.name})
        except ValueError:
            pass
    return out


def action_notes(runs_dir, name, body):
    body = need_dict(body)
    run_dir = safe_run_dir(runs_dir, name)
    if run_dir is None:
        raise ApiError(404, "unknown run")
    text = body.get("text", "")
    if not isinstance(text, str):
        raise ApiError(400, "notes must be text")
    text = text.replace("\r", "")[:NOTES_MAX]
    (run_dir / "notes.txt").write_text(text, encoding="utf-8")
    return {"ok": True, "notes": text}


def action_delete(runs_dir, name, body):
    """Moves the run into runs/.trash (not gone for good: it can be moved back by hand)."""
    need_dict(body)
    run_dir = safe_run_dir(runs_dir, name)
    if run_dir is None:
        raise ApiError(404, "unknown run")
    if run_is_active(run_dir) or name in JOBS.busy_runs():
        raise ApiError(409, "this run is training right now: stop it first")
    trash = runs_dir / ".trash"
    trash.mkdir(exist_ok=True)
    target = trash / f"{name}_{datetime.now():%Y%m%d_%H%M%S}"
    try:
        os.replace(run_dir, target)
    except OSError as exc:
        raise ApiError(409, f"could not move the run ({exc.strerror or exc}); is a file in it still open?")
    return {"ok": True, "message": f"Moved {name} to runs\\.trash"}


def action_stop(runs_dir, name, body):
    need_dict(body)
    run_dir = safe_run_dir(runs_dir, name)
    if run_dir is None:
        raise ApiError(404, "unknown run")
    (run_dir / "STOP").write_bytes(b"")
    return {"ok": True, "active": run_is_active(run_dir) or name in JOBS.busy_runs(),
            "message": "Stop requested: training ends after the current episode."}


def action_continue(runs_dir, name, body):
    body = need_dict(body)
    run_dir = safe_run_dir(runs_dir, name)
    if run_dir is None:
        raise ApiError(404, "unknown run")
    minutes = check_minutes(body.get("minutes", 30))
    st = read_json_file(run_dir / "status.json") or {}
    cfg = st.get("config") if isinstance(st.get("config"), dict) else {}
    if not (run_dir / "last.pt").is_file():
        raise ApiError(400, "this run has no last.pt checkpoint to continue from")
    if run_is_active(run_dir) or name in JOBS.busy_runs():
        raise ApiError(409, "this run is training right now")
    too_many(("train", "continue"), MAX_TRAIN_JOBS, "trainings")
    if st.get("env", "sim") == "tm":
        # Real game: same racing line, port, speed and lap time limit as before (or as given).
        line_name = body.get("line") or Path(str(cfg.get("line") or "")).name
        line_file = LINES_DIR / check_line_file(line_name)
        if not line_file.is_file():
            raise ApiError(400, "racing line not found: pass {\"line\": \"<name>.npy\"}")
        port = check_port(body.get("port", cfg.get("port")))
        speed = check_number(body.get("game_speed", cfg.get("game_speed", 1.3)), 0.5, 20, "game_speed")
        limit = check_number(body.get("time_limit", cfg.get("time_limit_s", 60)), 5, 600, "time_limit")
        game_busy(runs_dir)
        track = line_file.stem
        args = [str(TRAIN_PY), "--env", "tm", "--line", str(line_file), "--port", str(port),
                "--game-speed", str(speed), "--time-limit", str(limit), "--minutes", str(minutes),
                "--run-name", name, "--resume", str(run_dir / "last.pt")]
        env = "tm"
    else:
        track = check_track(body["track"]) if body.get("track") not in (None, "") else check_track(cfg.get("track", "0"))
        args = [str(TRAIN_PY), "--env", "sim", "--track", track, "--minutes", str(minutes),
                "--run-name", name, "--resume", str(run_dir / "last.pt")]
        env = "sim"
    (run_dir / "STOP").unlink(missing_ok=True)       # an old stop request must not end the new session
    job = JOBS.start("continue", name, args, track, env=env)
    resp = {"ok": True, "job": JOBS.snapshot(job)}
    others = other_active_runs(runs_dir, exclude=(name,))
    if others:
        resp["warning"] = "Other training is already running (" + ", ".join(others[:3]) + "): this laptop may slow down."
    return resp


def action_exam(runs_dir, name, body):
    body = need_dict(body)
    run_dir = safe_run_dir(runs_dir, name)
    if run_dir is None:
        raise ApiError(404, "unknown run")
    if not (run_dir / "best.pt").is_file():
        raise ApiError(400, "this run has no best.pt yet (it is saved when a test run beats the record)")
    st = read_json_file(run_dir / "status.json") or {}
    cfg = st.get("config") if isinstance(st.get("config"), dict) else {}
    track = check_track(body["track"]) if body.get("track") not in (None, "") else check_track(cfg.get("track", "0"))
    too_many(("exam",), MAX_EXAM_JOBS, "exams")
    for j in JOBS.running(("exam",)):
        if j["run"] == name:
            raise ApiError(409, "an exam for this run is already running")
    args = [str(EVAL_PY), str(run_dir / "best.pt"), "--track", track]
    if body.get("runs") not in (None, ""):
        n = check_number(body["runs"], 1, 50, "runs")
        if n != int(n):
            raise ApiError(400, "runs must be a whole number from 1 to 50")
        args += ["--runs", str(int(n))]
    job = JOBS.start("exam", name, args, track, env="sim")
    return {"ok": True, "job": JOBS.snapshot(job)}


def action_tm_check(body):
    body = need_dict(body)
    port = check_port(body.get("port"))
    too_many(("tm_check", "record_line"), 1, "Trackmania connection jobs")
    job = JOBS.start("tm_check", None, [str(TM_CHECK_PY), str(port)], label="Connection check", env="tm")
    return {"ok": True, "job": JOBS.snapshot(job)}


def action_tm_record(body):
    body = need_dict(body)
    name = body.get("name")
    if not isinstance(name, str) or not LINE_NAME_RE.match(name):
        raise ApiError(400, "line name: 1-40 characters, letters, digits, _ and - only")
    port = check_port(body.get("port"))
    if (LINES_DIR / f"{name}.npy").exists():
        raise ApiError(409, f"a racing line called '{name}' already exists. Pick another name.")
    too_many(("tm_check", "record_line"), 1, "Trackmania connection jobs")
    job = JOBS.start("record_line", None, [str(RECORD_PY), name, str(port)],
                     label=f"Record line {name}", env="tm")
    return {"ok": True, "job": JOBS.snapshot(job)}


def action_replay(runs_dir, name, body):
    """Replay the run's best lap in the real game (optionally filmed to MP4)."""
    body = need_dict(body)
    run_dir = safe_run_dir(runs_dir, name)
    if run_dir is None:
        raise ApiError(404, "unknown run")
    if not (run_dir / "best_run.json").is_file():
        raise ApiError(400, "no best lap saved for this run yet")
    # The game can only serve one program at a time.
    busy = [j["run"] or j["label"] for j in JOBS.running(("train", "continue", "tm_check", "record_line", "replay"))
            if j.get("env") == "tm"]
    if busy:
        raise ApiError(409, "the game is busy (" + ", ".join(busy[:2]) + "): stop that first")
    game_busy(runs_dir)
    speed = check_number(body.get("speed", 1.0), 0.25, 4, "speed")
    loops = int(check_number(body.get("loops", 1), 1, 20, "loops"))
    args = [str(REPLAY_PY), name, "--speed", str(speed), "--loops", str(loops)]
    if body.get("video") is True:
        args.append("--video")
    job = JOBS.start("replay", name, args, label=f"Replay best lap {name}", env="tm")
    return {"ok": True, "job": JOBS.snapshot(job)}


def action_tests(body):
    need_dict(body)
    too_many(("tests",), 1, "test runs")
    args = ["-m", "pytest", "trackbot/tests", "-q", "-p", "no:cacheprovider"]
    job = JOBS.start("tests", None, args, label="Automatic tests")
    return {"ok": True, "job": JOBS.snapshot(job)}


SHARE_DIR = Path.home() / "Videos" / "TrackBot"     # copies of every video, for sharing
VIDEO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,120}\.mp4$")
HOST_RE = re.compile(r"^(127\.0\.0\.1|localhost)(:[0-9]{1,5})?$", re.I)
ORIGIN_RE = re.compile(r"^https?://(127\.0\.0\.1|localhost)(:[0-9]{1,5})?$", re.I)


class Handler(BaseHTTPRequestHandler):
    runs_dir = DEFAULT_RUNS_DIR  # set in main()
    protocol_version = "HTTP/1.0"

    # ---- small helpers -------------------------------------------------
    def common_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", CSP)
        # note: no Access-Control-* headers anywhere, on purpose (no cross-site access)

    def send_bytes(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.common_headers()
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, code=200, extra_headers=None):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.common_headers()
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def not_found(self, msg="not found"):
        self.send_json({"error": msg}, 404)

    def host_ok(self):
        return bool(HOST_RE.match(self.headers.get("Host", "")))

    # ---- routing -------------------------------------------------------
    def do_GET(self):
        try:
            if not self.host_ok():
                return self.send_json({"error": "bad Host header"}, 403)
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path.startswith("/api/"):
                self.handle_api(path, parse_qs(parsed.query))
            else:
                self.handle_static(path)
        except ApiError as e:
            self.send_json({"error": e.message}, e.code)
        except (BrokenPipeError, ConnectionResetError):
            pass  # browser closed the tab mid-request; nothing to do
        except Exception as exc:  # never crash the server on one bad request
            try:
                self.send_json({"error": str(exc)}, 500)
            except OSError:
                pass

    def do_POST(self):
        try:
            # 1. who is asking? Only a page that can set our custom header (= our own page).
            if not self.host_ok():
                return self.send_json({"error": "bad Host header"}, 403)
            if self.headers.get("X-TrackBot") != "1":
                return self.send_json({"error": "missing X-TrackBot: 1 header"}, 403)
            origin = self.headers.get("Origin")
            if origin and not ORIGIN_RE.match(origin):
                return self.send_json({"error": "foreign origin"}, 403)
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return self.send_json({"error": "Content-Type must be application/json"}, 415)
            # 2. the body: small, valid JSON
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self.send_json({"error": "Content-Length required"}, 411)
            if length < 0 or length > MAX_BODY:
                self.close_connection = True
                return self.send_json({"error": f"body too large (max {MAX_BODY} bytes)"}, 413)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except (ValueError, UnicodeDecodeError):
                return self.send_json({"error": "body is not valid JSON"}, 400)
            # 3. do it
            path = unquote(urlparse(self.path).path)
            parts = [p for p in path.split("/") if p]
            if parts == ["api", "train"]:
                return self.send_json(action_train(self.runs_dir, body))
            if parts == ["api", "tm", "check"]:
                return self.send_json(action_tm_check(body))
            if parts == ["api", "tm", "record"]:
                return self.send_json(action_tm_record(body))
            if parts == ["api", "tests"]:
                return self.send_json(action_tests(body))
            if parts == ["api", "videos", "open"]:
                need_dict(body)
                SHARE_DIR.mkdir(parents=True, exist_ok=True)
                os.startfile(str(SHARE_DIR))          # opens File Explorer on that folder
                return self.send_json({"ok": True, "folder": str(SHARE_DIR)})
            if len(parts) == 4 and parts[:2] == ["api", "run"] and parts[3] in ("stop", "continue", "exam", "notes", "delete", "replay"):
                fn = {"stop": action_stop, "continue": action_continue, "exam": action_exam,
                      "notes": action_notes, "delete": action_delete, "replay": action_replay}[parts[3]]
                return self.send_json(fn(self.runs_dir, parts[2], body))
            if len(parts) == 4 and parts[:2] == ["api", "job"] and parts[3] == "stop":
                need_dict(body)
                if not JOB_ID_RE.match(parts[2]):
                    return self.not_found("unknown job")
                return self.send_json(JOBS.stop(parts[2], DEFAULT_RUNS_DIR))
            self.not_found()
        except ApiError as e:
            self.send_json({"error": e.message}, e.code)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            try:
                self.send_json({"error": f"{type(exc).__name__}: {exc}"}, 500)
            except OSError:
                pass

    def handle_api(self, path, query):
        parts = [p for p in path.split("/") if p]  # ['api', 'run', name, 'metrics']
        if parts == ["api", "runs"]:
            return self.send_json(list_runs(self.runs_dir, JOBS.busy_runs()))
        if parts == ["api", "tracks"]:
            return self.send_json(build_tracks())
        if parts == ["api", "schema"]:
            return self.send_json(build_schema())
        if parts == ["api", "tm", "status"]:
            return self.send_json(tm_status(check_port(query.get("port", [None])[0])))
        if parts == ["api", "jobs"]:
            return self.send_json(JOBS.all(tail_arg(query, 8)))
        if len(parts) == 3 and parts[:2] == ["api", "job"]:
            snap = JOBS.get(parts[2], tail_arg(query, 60)) if JOB_ID_RE.match(parts[2]) else None
            return self.send_json(snap) if snap else self.not_found("unknown job")

        if len(parts) == 4 and parts[0] == "api" and parts[1] == "run":
            run_dir = safe_run_dir(self.runs_dir, parts[2])
            if run_dir is None:
                return self.send_json({"error": "bad or unknown run name"}, 400)
            if parts[3] == "metrics":
                try:
                    since = max(0, int(query.get("since", ["0"])[0]))
                except ValueError:
                    since = 0
                rows, next_line = read_metrics(run_dir, since)
                # The next line number goes in a header so the body stays a plain array.
                return self.send_json(rows, extra_headers={"X-Next-Since": str(next_line)})
            if parts[3] == "live":
                data = read_json_file(run_dir / "live.json")
                if data is None:
                    return self.not_found("no live data yet")
                data["age_s"] = round(time.time() - data.get("t", 0), 2) if isinstance(data.get("t"), (int, float)) else None
                return self.send_json(data)
            if parts[3] == "map":
                data = read_json_file(run_dir / "map.json")
                if data is None:
                    return self.not_found("no map yet")
                return self.send_json(data)
        if len(parts) == 5 and parts[:2] == ["api", "run"] and parts[3] == "video":
            run_dir = safe_run_dir(self.runs_dir, parts[2])
            if run_dir is None or not VIDEO_RE.match(parts[4]):
                return self.send_json({"error": "bad run or video name"}, 400)
            target = run_dir / "videos" / parts[4]
            if not target.is_file():
                return self.not_found("no such video")
            return self.send_video(target)
        self.not_found()

    def send_video(self, target):
        """An MP4, with byte ranges so the player can seek."""
        size = target.stat().st_size
        start, end = 0, size - 1
        m = re.match(r"^bytes=(\d*)-(\d*)$", self.headers.get("Range", "").strip())
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:                                   # "bytes=-N": the last N bytes
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.common_headers(); self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        length = end - start + 1
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.common_headers()
        self.end_headers()
        with open(target, "rb") as f:
            f.seek(start)
            while length > 0:
                chunk = f.read(min(256 * 1024, length))
                if not chunk:
                    break
                self.wfile.write(chunk)
                length -= len(chunk)

    def handle_static(self, path):
        name = "index.html" if path in ("", "/") else path.lstrip("/")
        # Plain file names only: no folders, no "C:" drives, no "\\server" network paths.
        if any(ch in name for ch in ("\\", "/", ":")):
            return self.not_found()
        target = (DASH_DIR / name).resolve()
        # Only files directly inside the dashboard folder, with allowed extensions.
        if target.parent != DASH_DIR or target.suffix.lower() not in STATIC_EXTENSIONS or not target.is_file():
            return self.not_found()
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix.lower() == ".js":
            ctype = "text/javascript"
        if ctype.startswith("text/") or ctype == "application/javascript":
            ctype += "; charset=utf-8"
        self.send_bytes(200, target.read_bytes(), ctype)

    def log_message(self, fmt, *args):
        pass  # keep the terminal quiet (the page polls every 2 seconds)


def main():
    ap = argparse.ArgumentParser(description="TrackBot Studio (dashboard + control room)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    ap.add_argument("--open", action="store_true", help="open the browser automatically")
    args = ap.parse_args()

    Handler.runs_dir = args.runs_dir.resolve()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"TrackBot Studio: {url}   (runs folder: {Handler.runs_dir})")
    if Handler.runs_dir != DEFAULT_RUNS_DIR.resolve():
        print("note: trainings started from the page always write to", DEFAULT_RUNS_DIR)
    print("Press Ctrl+C to stop. (Trainings started from the page keep running.)")
    if args.open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
