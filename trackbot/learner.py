# learner.py — lessons in their own thread, so the game never waits for one.
#
# The game keeps a real-time schedule: at game speed 2, one 50 ms step lasts 25 ms of wall
# time. One lesson takes about 30 ms on this laptop. When the trainer learned between two
# steps, the game fell behind and dropped held buttons (measured: see tm_env.py, send()).
#
# Here the lessons run beside the driving. The driver only picks buttons (a few ms per step),
# on its own copy of the brain that the learner refreshes after every lesson
# (agent.start_async). The pace stays exactly as before: the trainer earns 1 lesson per
# learn_every practice steps, none during exams. If the learner falls behind during a run,
# the trainer waits for it between runs, when the game is not driving.
import contextlib
import threading
import time


class BackgroundLearner:
    def __init__(self, agent):
        self.agent = agent
        self._cv = threading.Condition()     # one lock + "something changed" signal for all below
        self._earned = 0                     # lessons earned so far
        self._done = 0                       # lessons finished
        self._paused = False
        self._busy = False                   # a lesson is running right now
        self._stopping = False
        self._results = []                   # (loss, mean Q) of the lessons since collect()
        self.error = None                    # what went wrong in a lesson, if anything
        self._thread = threading.Thread(target=self._run, name="learner", daemon=True)
        self._thread.start()

    # ---- the trainer's side
    def earn(self, n=1):
        """n more lessons may be done (the driver took learn_every practice steps)."""
        with self._cv:
            self._earned += n
            self._cv.notify_all()

    def pause(self):
        """No new lesson starts, and the running one is finished first. The brain then stands
        still: safe to save, or to drive an exam with. (It never raises: a crash handler
        pauses it before its last save. catch_up() and check() report a failed lesson.)"""
        with self._cv:
            self._paused = True
            while self._busy:
                self._cv.wait()

    def resume(self):
        with self._cv:
            self._paused = False
            self._cv.notify_all()

    @contextlib.contextmanager
    def held(self):
        """Hold the learner for a moment (to save the brain), then carry on as before."""
        with self._cv:
            was_paused = self._paused
        self.pause()
        try:
            yield
        finally:
            if not was_paused:
                self.resume()

    def catch_up(self, max_wait_s=None):
        """Wait until every lesson earned so far is done (between runs: the game waits).
        max_wait_s caps the wait. The game's plugin hangs up after 60 s without an answer:
        on 10 Dec at 17:02, with another program unpacking archives, the backlog took over
        90 s, and the plugin never took a new connection after that. Lessons still owed are
        not lost: the learner keeps doing them during the next run."""
        deadline = None if max_wait_s is None else time.monotonic() + max_wait_s
        with self._cv:
            while self._done < self._earned and not self._paused and self.error is None:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    break
                self._cv.wait(left)
        self.check()

    def collect(self):
        """The (loss, mean Q) of every lesson finished since the last call."""
        with self._cv:
            out, self._results = self._results, []
        return out

    def check(self):
        """A lesson that failed stops the trainer too (the minder then restarts it)."""
        if self.error is not None:
            raise RuntimeError(f"a lesson failed: {self.error!r}") from self.error

    def stop(self):
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        self._thread.join(timeout=60)

    def alive(self):
        return self._thread.is_alive()

    # ---- the learner's side
    def _run(self):
        while True:
            with self._cv:
                while not self._stopping and (self._paused or self._done >= self._earned):
                    self._cv.wait()
                if self._stopping:
                    return
                self._busy = True
            try:
                out = self.agent.learn()
            except BaseException as e:       # handed to the trainer by check()
                with self._cv:
                    self.error = e
                    self._busy = False
                    self._stopping = True
                    self._cv.notify_all()
                return
            with self._cv:
                self._busy = False
                self._done += 1
                if out:
                    self._results.append(out)
                self._cv.notify_all()
