# Lessons in their own thread (learner.py). The game keeps a real-time schedule, and a lesson
# (about 30 ms) is longer than one game step, so when the trainer learned between two steps
# the game fell behind and dropped buttons. Now the driver only picks buttons, using its own
# copy of the brain, while a learner thread does the lessons at the old pace: 1 per
# learn_every practice steps, none during exams. The trainer waits for it between runs.
import json
import sys
import threading
import time

import numpy as np
import pytest
import torch

import agent as agent_module
from agent import IQNAgent
from config import ALGO_KEYS, ACTIONS, Settings
from learner import BackgroundLearner
from memory import ReplayMemory


class CountingAgent:
    """Stands in for the brain: every lesson counts itself, and waits at `gate` if one is set."""

    def __init__(self, gate=None, fail_at=None):
        self.lessons = 0
        self.gate = gate
        self.fail_at = fail_at
        self.started = threading.Event()

    def learn(self):
        self.started.set()
        if self.gate is not None:
            assert self.gate.wait(5)
        self.lessons += 1
        if self.lessons == self.fail_at:
            raise ValueError("a bad lesson")
        return 0.1 * self.lessons, 1.0


def test_setting_exists_and_survives_restarts():
    assert Settings().async_learn is False             # off unless switched on
    assert "async_learn" in ALGO_KEYS


def test_learner_does_exactly_the_lessons_earned():
    ag = CountingAgent()
    learner = BackgroundLearner(ag)
    try:
        learner.earn(5)
        learner.catch_up()
        assert ag.lessons == 5
        time.sleep(0.05)
        assert ag.lessons == 5                         # never more than were earned
        assert [round(loss, 1) for loss, _ in learner.collect()] == [0.1, 0.2, 0.3, 0.4, 0.5]
        assert learner.collect() == []                 # each result is handed out once
    finally:
        learner.stop()


def test_pause_waits_for_the_running_lesson_and_holds_new_ones():
    gate = threading.Event()
    ag = CountingAgent(gate=gate)
    learner = BackgroundLearner(ag)
    try:
        learner.earn(3)
        assert ag.started.wait(5)                      # lesson 1 is running, held at the gate
        paused = threading.Event()
        t = threading.Thread(target=lambda: (learner.pause(), paused.set()))
        t.start()
        time.sleep(0.05)
        assert not paused.is_set()                     # pause() waits for the running lesson...
        gate.set()
        assert paused.wait(5)
        time.sleep(0.05)
        assert ag.lessons == 1                         # ...and no new one starts while paused
        learner.resume()
        learner.catch_up()
        assert ag.lessons == 3
        t.join(5)
    finally:
        gate.set()
        learner.stop()


def test_a_failing_lesson_stops_the_trainer():
    ag = CountingAgent(fail_at=2)
    learner = BackgroundLearner(ag)
    try:
        learner.earn(3)
        with pytest.raises(RuntimeError) as e:
            learner.catch_up()
        assert isinstance(e.value.__cause__, ValueError)
        assert ag.lessons == 2                         # nothing after the failing lesson
        with pytest.raises(RuntimeError):
            learner.check()                            # and it keeps saying so
    finally:
        learner.stop()


def test_catch_up_never_holds_the_game_too_long():
    # 10 Dec 17:02: with another program unpacking archives, the lessons fell 90+ s behind and
    # the game's plugin hung up on us (it waits 60 s for an answer). Now the wait between runs
    # can be capped; the lessons still owed carry on in the background and are never lost.
    gate = threading.Event()
    ag = CountingAgent(gate=gate)
    learner = BackgroundLearner(ag)
    try:
        learner.earn(3)
        t0 = time.monotonic()
        learner.catch_up(max_wait_s=0.2)               # lesson 1 is stuck at the gate
        assert 0.15 <= time.monotonic() - t0 < 2.0      # gave up waiting after about 0.2 s
        assert ag.lessons == 0
        gate.set()
        learner.catch_up()                              # no cap: waits for every one
        assert ag.lessons == 3                          # the owed lessons were still done
    finally:
        gate.set()
        learner.stop()


def test_the_trainer_caps_the_wait_well_below_the_plugins_patience(tmp_path, monkeypatch):
    import inspect

    import logger
    import train
    from envs.tm_bridge import TMBridge
    patience_s = inspect.signature(TMBridge.connect).parameters["plugin_timeout_ms"].default / 1000
    assert train.CATCH_UP_MAX_S <= patience_s / 2       # room left for the saves between runs
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    caps = []
    real = BackgroundLearner.catch_up
    monkeypatch.setattr(BackgroundLearner, "catch_up",
                        lambda self, max_wait_s=None: (caps.append(max_wait_s), real(self, max_wait_s))[1])
    train.train(train.parse_args([
        "--env", "sim", "--quick", "--episodes", "2", "--run-name", "capped", "--track", "1",
        "--algo", "m_iqn", "--set", "go_explore=0", "--set", "async_learn=1"]))
    assert caps and set(caps) == {train.CATCH_UP_MAX_S}


def test_stop_ends_the_thread():
    learner = BackgroundLearner(CountingAgent())
    learner.stop()
    assert not learner.alive()


def test_memory_pages_stay_whole_while_another_thread_reads():
    """Page k holds state k, reward k and next state k + 1. A page half-written by one thread
    and read by the other would mix two pages."""
    mem = ReplayMemory(40, 6)

    def page(k):
        return np.full(6, k, np.float32), k % 5, float(k), np.full(6, k + 1, np.float32), False, 0.99

    for k in range(40):
        mem.remember(*page(k))
    stop = threading.Event()

    def writer():
        k = 40
        while not stop.is_set():
            mem.remember(*page(k))
            k += 1

    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)                        # switch threads as often as possible
    t = threading.Thread(target=writer)
    t.start()
    try:
        mixed = 0
        for _ in range(3000):
            s, a, r, s2, ended, disc = mem.sample(16)
            mixed += int(np.sum((s[:, 0] != r) | (s2[:, 0] != r + 1) | (s.min(1) != s.max(1))))
        assert mixed == 0
    finally:
        stop.set()
        t.join()
        sys.setswitchinterval(old)


def small_agent():
    torch.manual_seed(0)
    np.random.seed(0)
    return IQNAgent(4, 3, hidden=32, lr=3e-3, memory_size=2000, batch_size=32, learn_start=50,
                    munchausen=True, m_tau=0.03, brain="simba", simba_blocks=1, spr_weight=1.0)


def feed(ag, n, seed):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        s = rng.normal(size=4) * 3 + 1
        ag.remember(s, int(rng.integers(3)), 0.0, s + 0.1, False)


def test_driver_uses_a_copy_kept_in_step_with_the_lessons():
    ag = small_agent()
    feed(ag, 300, 0)
    ag.start_async()
    assert ag.actor_net is not ag.q_net
    for _ in range(5):
        ag.learn()
    for mine, learned in zip(ag.actor_net.state_dict().values(), ag.q_net.state_dict().values()):
        assert torch.equal(mine, learned)              # refreshed after every lesson, buffers too
    s = np.ones(4)
    before = ag.q_values(s).copy()
    with torch.no_grad():
        for p in ag.q_net.parameters():                # a lesson half-way through...
            p.add_(1.0)
    assert np.allclose(ag.q_values(s), before)         # ...is never seen by the driver


def test_inputs_are_measured_as_before(tmp_path):
    """Brain v3 measures every input it sees. With the learner in its own thread, the driver
    only queues them and the learner folds them in: the result must be the same."""
    a, b = small_agent(), small_agent()
    b.start_async()
    feed(a, 300, 1)
    feed(b, 300, 1)
    b.learn()
    na, nb = a.q_net.body.norm, b.q_net.body.norm
    assert float(na.count) == float(nb.count) == 300
    assert torch.allclose(na.mean, nb.mean, atol=1e-5) and torch.allclose(na.var, nb.var, atol=1e-4)
    feed(b, 7, 2)                                      # seen after the last lesson...
    b.save(tmp_path / "brain.pt")
    saved = torch.load(tmp_path / "brain.pt", weights_only=False)["q_net"]
    assert float(saved["body.norm.count"]) == 307      # ...still counted when the brain is saved


def scripted_driver(obs):
    """A hand-written driver for the practice track (same as in test_best_lap_lesson)."""
    left, far = obs[8], obs[16]
    steer = -1 if left > 0.03 else (1 if left < -0.03 else 0)
    gas = 1 if obs[0] * 50 < 28 - 10 * abs(far) else 0
    return ACTIONS.index((steer, gas))


def test_training_with_lessons_in_their_own_thread(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    # The same scripted driver every run: both trainings drive exactly the same laps.
    monkeypatch.setattr(agent_module.DQNAgent, "act", lambda self, obs, greedy=False: scripted_driver(obs))
    # Here we compare the lessons themselves, so the wait between runs must not be capped:
    # on a busy PC a capped wait leaves lessons owed when this short training ends
    # (measured 2026-12-10 at 100% CPU: 1204 of 1722 done). The cap has its own tests above.
    monkeypatch.setattr(train, "CATCH_UP_MAX_S", None)

    def run(name, *extra):
        out = train.train(train.parse_args([
            "--env", "sim", "--quick", "--episodes", "4", "--run-name", name, "--track", "1",
            "--algo", "m_iqn", "--set", "eval_every=3", "--set", "go_explore=0", *extra]))
        rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
        return rows, torch.load(out / "last.pt", weights_only=False), out

    sync_rows, sync_brain, _ = run("sync")
    rows, brain, out = run("async", "--set", "async_learn=1")
    assert [r["steps"] for r in rows] == [r["steps"] for r in sync_rows]
    assert brain["learn_steps"] == sync_brain["learn_steps"] > 0      # the same number of lessons
    assert all(r["loss"] is None for r in rows if r["eval"])           # none during exams
    assert any(r["loss"] is not None for r in rows if not r["eval"])
    assert json.loads((out / "status.json").read_text())["config"]["async_learn"] is True
