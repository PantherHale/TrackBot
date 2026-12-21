# overnight.py — keeps a Trackmania training run going until a set time, safely.
#
#   .venv\Scripts\python.exe trackbot\overnight.py tm_A01 --until 12:05 --pid 29540
#
# What it does:
#   * waits while training runs;
#   * if training CRASHES (error, or the process dies), it continues from the last saved
#     brain, for the time left (at most --max-restarts times) ...
#   * ... but only once a restart can work: while the game is not drawing (laptop lid closed,
#     display off, game stuck) or the PC is busy, it WAITS, and waiting does not use up a
#     restart (readiness.py; switch off with --no-wait);
#   * holds the PC awake (no sleep, no blank screen) all night, also between trainers;
#   * if YOU stop it (Stop button / STOP file), it leaves it stopped;
#   * never brings the game in front of you: the game is un-minimized behind your windows
#     only while reconnecting, then minimized again;
#   * at the end: makes the picture report (runs/<run>/report/) and, only if nobody has
#     touched the PC for 10+ minutes, films the best lap (runs/<run>/videos/).
# Everything it does is written to runs/<run>/overnight.log.

import argparse
import ctypes
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gamewin  # noqa: E402
import readiness  # noqa: E402

ROOT = HERE.parent
RUNS = ROOT / "runs"
PY = ROOT / ".venv" / "Scripts" / "python.exe"


class Minder:
    POLL_DRAWING_S = 10     # between two looks while the game draws (each look also measures the CPU, about 8 s)
    POLL_WAITING_S = 30     # between two looks while the game is frozen or closed

    def __init__(self, a):
        self.a = a
        self.dir = RUNS / a.run
        self.logf = self.dir / "overnight.log"
        self.until = self._parse_until(a.until)
        self.launched_at = None
        self.hit = set()
        self.goals = sorted(getattr(a, "goals", None) or [], reverse=True)   # easiest first

    # ---- small helpers
    def log(self, msg):
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
        print(line, flush=True)
        with open(self.logf, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    @staticmethod
    def _parse_until(text):
        h, m = (int(x) for x in text.split(":"))
        t = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
        return t if t > datetime.now() else t + timedelta(days=1)

    def status(self):
        try:
            return json.loads((self.dir / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def live_age(self):
        try:
            return time.time() - (self.dir / "live.json").stat().st_mtime
        except OSError:
            return 1e9

    @staticmethod
    def pid_alive(pid):
        if not pid:
            return False
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x00100000, False, int(pid))        # SYNCHRONIZE
        if not h:
            return False
        try:
            return k32.WaitForSingleObject(h, 0) == 0x102         # WAIT_TIMEOUT = still running
        finally:
            k32.CloseHandle(h)

    def trainer_running(self, pid):
        # alive if our process lives, or if SOME trainer (e.g. started from the
        # dashboard) is writing the live feed right now
        return self.pid_alive(pid) or self.live_age() < 60

    def minutes_left(self):
        if self.goals_left() and (self.until - datetime.now()).total_seconds() < 600:
            self.until += timedelta(days=1)          # a lap-time goal is still open: keep going
            self.log(f"Goal {self.goals_left()[0]:.2f} s not beaten yet: training on until "
                     f"{self.until:%Y-%m-%d %H:%M} (or until the goals are beaten).")
        return (self.until - datetime.now()).total_seconds() / 60

    # ---- lap-time goals (seconds): log each one when beaten, stop after the last
    def goals_left(self):
        return [g for g in self.goals if g not in self.hit]

    def check_goals(self):
        """True once every goal is beaten. Only full laps count: driven in one go from the
        start, not a Go-Explore restart where an earlier run drove the first part."""
        best = self.status().get("best_full_time_s")
        if not isinstance(best, (int, float)):
            return False
        for g in self.goals_left():
            if best < g:
                self.hit.add(g)
                self.log(f"GOAL BEATEN: best full lap {best:.2f} s is under {g:.2f} s.")
        return bool(self.goals) and not self.goals_left()

    # ---- one training session
    def launch(self, minutes):
        cfg = self.status().get("config", {})
        cmd = [str(PY), "-u", str(HERE / "train.py"), "--env", "tm",
               "--line", cfg.get("line") or str(HERE / "lines" / "A01.npy"),
               "--port", str(cfg.get("port") or 8478),
               "--game-speed", str(cfg.get("game_speed") or 4.0),
               "--time-limit", str(self.a.time_limit or cfg.get("time_limit_s") or 60),
               "--minutes", f"{minutes:.0f}",
               "--run-name", self.a.run,
               "--resume", str(self.dir / "last.pt")]
        hwnd, _ = gamewin.find()
        if hwnd is None:
            self.log("The game window is not open, so training can't continue. (Open it with 'TM for Bot'.)")
            return None
        if self.a.show:
            gamewin.show_without_focus(hwnd)     # visible (screen sharing), no focus taken
        else:
            gamewin.wake_quietly(hwnd)           # behind your windows, no focus taken
        out = open(self.dir / "overnight_train.log", "a", encoding="utf-8")
        out.write(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {' '.join(cmd)}\n"); out.flush()
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.log(f"Training continues (pid {proc.pid}) for {minutes:.0f} min, "
                 f"time limit {cmd[cmd.index('--time-limit') + 1]} s.")
        # wait for it to talk to the game, then minimize the game again
        t0 = time.time()
        while time.time() - t0 < 300:
            if proc.poll() is not None:
                self.log(f"Training exited straight away (code {proc.returncode}). See overnight_train.log.")
                return proc
            if self.live_age() < 5:
                self.log("Connected to the game.")
                time.sleep(5)
                if self.a.show:
                    gamewin.show_without_focus(gamewin.find()[0])
                else:
                    gamewin.tuck_away(gamewin.find()[0])
                return proc
            time.sleep(2)
        self.log("Could not connect to the game in 5 minutes; ending that try.")
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        proc.wait(timeout=30)
        return proc

    def stop_current_cleanly(self, pid):
        """Ask the running trainer to stop (it saves first), wait, then clear the STOP file."""
        stop = self.dir / "STOP"
        stop.write_text("restart by overnight.py", encoding="utf-8")
        self.log("Asking the current training to stop and save (to restart it with the new settings)...")
        t0 = time.time()
        while self.trainer_running(pid) and time.time() - t0 < 600:
            time.sleep(3)
        stop.unlink(missing_ok=True)
        self.log("It stopped and saved.")

    # ---- is a restart going to work right now?  (readiness.py has the decisions)
    def look(self):
        return readiness.look()

    def wait_until_ready(self):
        """Wait, WITHOUT using up a restart, until the game is drawing and the PC is calm.
        Returns "go", "stopped" (you pressed Stop) or "over" (the night ended while waiting).

        Why: on 2026-12-10 a busy PC (22:13) and a closed laptop lid (01:10) each made the trainer
        fail again and again until the minder had used up its restarts and given up; restarting into
        either only fails again, so they are waited out. If nothing is wrong the answer is "go" at
        the first look. After trouble, the PC must stay calm for CALM_FOR_S in a row. Two safety
        nets: if the check itself breaks the answer is "go" (it may delay, never block), and a
        picture that stays frozen for a long time gets one more try (it may be a false alarm)."""
        streak = readiness.CalmStreak(0)
        waited = frozen_for = 0.0
        last_key, last_told = None, 0.0
        while True:
            if (self.dir / "STOP").exists():
                return "stopped"
            if self.minutes_left() < 10:
                self.log("Less than 10 minutes left: not restarting.")
                return "over"
            lk = self.look()
            if lk.game == "unknown":
                self.log("Could not check the game and the PC; restarting anyway.")
                return "go"
            ok, why = readiness.verdict(lk)
            poll = self.POLL_DRAWING_S if lk.game == "drawing" else self.POLL_WAITING_S
            step = lk.seconds + poll
            frozen_for = frozen_for + step if lk.game == "frozen" else 0.0
            if not ok:
                streak.need_s = readiness.CALM_FOR_S      # trouble seen: now insist on a calm stretch
            if streak.update(ok, step):
                if waited:
                    self.log(f"{why}: restarting after waiting {waited / 60:.0f} min.")
                return "go"
            if lk.game == "frozen" and frozen_for >= readiness.frozen_patience_s(lk):
                self.log(f"The game's picture has not changed for {frozen_for / 60:.0f} min. That may be a "
                         "false alarm, so I'll try a restart anyway.")
                return "go"
            key = (lk.game, ok)
            if key != last_key or waited - last_told >= 600:
                if ok:
                    self.log(f"{why}; waiting for {readiness.CALM_FOR_S / 60:.0f} calm minutes in a row "
                             f"before restarting ({streak.have_s / 60:.0f} so far).")
                else:
                    self.log(f"Waiting before restarting: {why}"
                             + (f" ({waited / 60:.0f} min so far)." if waited >= 60 else "."))
                last_key, last_told = key, waited
            time.sleep(poll)
            waited += step

    @staticmethod
    def keep_awake(on):
        """Windows: don't let the PC sleep or turn the screen off while the minder runs, also in the
        gaps between trainers (the trainer asks for the same while it runs). Released automatically
        when the minder ends, even if it crashes."""
        if sys.platform != "win32":
            return
        flags = 0x80000000 | (0x1 | 0x2 if on else 0)    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(flags)
        except (AttributeError, OSError):
            pass

    # ---- the whole night
    def run(self):
        a = self.a
        self.log(f"Overnight minder started for '{a.run}', until {self.until:%H:%M}.")
        if getattr(a, "keep_awake", False):
            self.keep_awake(True)
        pid = a.pid
        if a.restart_now and self.trainer_running(pid):
            self.stop_current_cleanly(pid)
            pid = None
            force = True
        else:
            force = False
        restarts = 0
        user_stopped = False
        goals_done = False
        while True:
            while self.trainer_running(pid):
                if self.check_goals():
                    goals_done = True
                    self.log("Every goal is beaten: stopping the training cleanly.")
                    self.stop_current_cleanly(pid)
                    break
                time.sleep(20)
            if goals_done:
                break
            st = self.status()
            state = st.get("state")
            if self.launched_at and st.get("updated", "") < self.launched_at:
                state = "error"              # our trainer died before writing anything
            if not force:
                if state == "stopped" or (self.dir / "STOP").exists():
                    self.log("You stopped the training: leaving it stopped.")
                    user_stopped = True
                    break
                if state == "done":
                    self.log(f"Training finished its time ({st.get('episodes')} attempts).")
                    if self.minutes_left() < 10:
                        break
                else:
                    self.log(f"Training ended unexpectedly (state '{state}': {st.get('message', '')}).")
            planned, force = force, False        # a planned restart (new settings, the game is fine) doesn't wait
            if self.minutes_left() < 10:
                self.log("Less than 10 minutes left: not restarting.")
                break
            if restarts >= a.max_restarts:
                self.log(f"Already restarted {restarts} times: giving up for tonight to be safe.")
                break
            if getattr(a, "wait_ready", False) and not planned:
                answer = self.wait_until_ready()
                if answer == "stopped":
                    self.log("You stopped the training: leaving it stopped.")
                    user_stopped = True
                    break
                if answer == "over":
                    break
            if restarts:
                time.sleep(15)               # give the game a moment
            if state != "done" or force or not self.launched_at:
                restarts += 1                # only crashes count; a planned new day doesn't
            self.launched_at = datetime.now().isoformat(timespec="seconds")
            proc = self.launch(self.minutes_left())
            if proc is None:
                break
            pid = proc.pid
        if getattr(a, "keep_awake", False):
            self.keep_awake(False)
        self.finish(user_stopped)

    def finish(self, user_stopped):
        st = self.status()
        self.log(f"Night over: {st.get('episodes')} attempts, best {st.get('best_progress', 0):.0%} of the track, "
                 f"{st.get('finishes', 0)} finishes, best time {st.get('best_time_s')}.")
        try:
            import report
            report.make(self.a.run)
            self.log(f"Picture report: {self.dir / 'report'}")
        except Exception as e:      # a report problem must never hurt the run
            self.log(f"Report failed: {e}")
        if user_stopped or self.a.no_video:
            return
        if not (self.dir / "best_run.json").exists():
            self.log("No best lap saved: nothing to film.")
            return
        idle = gamewin.idle_seconds()
        if idle < 600:
            self.log(f"Someone used the PC {idle / 60:.0f} min ago: not filming now, so the game "
                     "doesn't pop up. Use 'Film best lap' on the dashboard when you like.")
            return
        hwnd, _ = gamewin.find()
        if hwnd is None:
            self.log("Game not open: can't film.")
            return
        self.log("Filming the best lap (the PC is idle)...")
        try:
            r = subprocess.run([str(PY), str(HERE / "replay_best.py"), self.a.run, "--video"],
                               cwd=str(ROOT), capture_output=True, text=True, timeout=600,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            for line in (r.stdout + r.stderr).splitlines():
                if "Video saved" in line or "Replay" in line or "Error" in line:
                    self.log(line.strip())
        except subprocess.TimeoutExpired:
            self.log("Filming took too long and was stopped.")
        if not self.a.show:
            gamewin.tuck_away(gamewin.find()[0])


def main(argv=None):
    p = argparse.ArgumentParser(description="Keep a Trackmania run training overnight, safely.")
    p.add_argument("run")
    p.add_argument("--until", default="12:00", help="clock time to stop, e.g. 12:05")
    p.add_argument("--pid", type=int, default=None, help="process id of training already running")
    p.add_argument("--time-limit", type=float, default=None, help="seconds per attempt for restarts")
    p.add_argument("--restart-now", action="store_true",
                   help="stop the current training cleanly and restart it with the new settings")
    p.add_argument("--max-restarts", type=int, default=6)
    p.add_argument("--no-wait", action="store_true",
                   help="restart a crashed trainer right away, even if the game is not drawing (lid "
                        "closed, display off) or the PC is busy; the default is to wait those out")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--show", action="store_true",
                   help="keep the game window visible (screen sharing): never minimize it; "
                        "bring it up without taking focus")
    p.add_argument("--goals", type=float, nargs="*", default=[],
                   help="lap times in seconds, e.g. 23.9 23.8: keep training past --until until the "
                        "best lap beats each one, then stop cleanly")
    args = p.parse_args(argv)
    args.wait_ready = not args.no_wait          # the tests build a Minder without these two: off there
    args.keep_awake = True
    Minder(args).run()


if __name__ == "__main__":
    main()
