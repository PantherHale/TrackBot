# test_core.py â€” automatic checks that every piece of the bot does its job.
# Run all tests:  .venv\Scripts\python.exe -m pytest trackbot\tests -q
# A test is a tiny program that says "this should be true" and shouts if it isn't.

import json
import math

import numpy as np
import pytest

from agent import DQNAgent
from config import ACTIONS, N_ACTIONS, N_INPUTS, Settings
from envs.sim_track import SimTrackEnv, make_track
from features import RefLine, build_observation, to_car_frame
from memory import ReplayMemory


# ---------------------------------------------------------------- the eyes
def test_refline_straight_line_projection():
    line = RefLine([(0, 0), (100, 0)])
    s, lateral, heading = line.project((30.0, 2.0), window=None)
    assert s == pytest.approx(30.0, abs=1e-6)       # 30 m along the line
    assert lateral == pytest.approx(2.0, abs=1e-6)  # 2 m to the LEFT (+)
    assert heading == pytest.approx(0.0)
    s, lateral, _ = line.project((31.0, -3.0))  # nearby: the fast local search finds it
    assert lateral == pytest.approx(-3.0, abs=1e-6)  # right side is negative


def test_car_frame_forward_and_left():
    # Car at origin facing +y (yaw 90Â°). A point at (0, 10) is straight ahead,
    # a point at (-5, 0) is on its left.
    pts = to_car_frame([(0, 10), (-5, 0)], (0, 0), math.pi / 2)
    assert pts[0] == pytest.approx([10, 0], abs=1e-9)
    assert pts[1] == pytest.approx([0, 5], abs=1e-9)


def test_observation_has_26_sane_numbers():
    line = RefLine([(0, 0), (200, 0)])
    car = {"xy": (10, 0), "yaw": 0.0, "v_fwd": 30, "v_side": 1, "v_up": 0,
           "yaw_rate": 0.2, "wheels": (1, 1, 1, 1), "gear": 3}
    obs, s, lateral = build_observation(line, car, (0, 1), Settings())
    assert obs.shape == (N_INPUTS,) and obs.dtype == np.float32
    assert np.all(np.isfinite(obs)) and np.all(np.abs(obs) <= 5)
    assert obs[5] == pytest.approx(1.0)              # cos(angle to line) = 1: pointing along it


# ---------------------------------------------------------------- the world
def test_track_is_valid_and_repeatable():
    a, b = make_track(3), make_track(3)
    assert np.allclose(a, b)                          # same seed -> same track
    assert 700 < RefLine(a).length < 1000


def test_sim_env_contract_and_run_end_rules():
    env = SimTrackEnv(Settings(time_limit_s=5.0), track_seed=0)
    obs, info = env.reset()
    assert obs.shape == (N_INPUTS,)
    total = 0
    for _ in range(1000):
        obs, r, terminated, truncated, info = env.step(4)   # coast: never moves
        total += 1
        if terminated or truncated:
            break
    # Standing still for 2 s = stuck: ends FOR REAL (terminated) with the -1 penalty.
    assert terminated and not truncated
    assert total == 40 and r < -0.9


def test_sim_time_limit_is_truncation():
    env = SimTrackEnv(Settings(time_limit_s=3.0), track_seed=0)
    env.reset()
    for _ in range(1000):
        _, _, terminated, truncated, info = env.step(1)     # full gas, straight
        if terminated or truncated:
            break
    assert truncated and not terminated                    # out of time != the bot's fault
    assert info["progress"] > 0.05


def test_scripted_driver_finishes():
    # A hand-written "follow the line" driver must be able to finish: proves the track is drivable.
    env = SimTrackEnv(track_seed=1)
    obs, info = env.reset()
    for _ in range(2000):
        left, far = obs[8], obs[16]
        steer = -1 if left > 0.03 else (1 if left < -0.03 else 0)
        gas = 1 if obs[0] * 50 < 28 - 10 * abs(far) else 0
        obs, r, term, trunc, info = env.step(ACTIONS.index((steer, gas)))
        if term or trunc:
            break
    assert info["finished"]


# ---------------------------------------------------------------- memory + brain
def test_memory_ring_buffer_wraps():
    m = ReplayMemory(3, 2)
    for i in range(5):
        m.remember([i, i], i % 2, float(i), [i + 1, i + 1], False, 0.99)
    assert len(m) == 3
    assert sorted(m.rewards.tolist()) == [2.0, 3.0, 4.0]   # oldest two were overwritten
    s, a, r, s2, e, d = m.sample(8)
    assert s.shape == (8, 2) and a.dtype == np.int64


def test_n_step_pages_add_up_rewards():
    ag = DQNAgent(2, 2, hidden=8, memory_size=100, n_step=3, gamma=0.5)
    for t in range(4):                                     # rewards 1, 1, 1, 1 ...
        ag.remember([t, 0], 0, 1.0, [t + 1, 0], terminated=(t == 3))
    m = ag.memory
    # page 0: 1 + 0.5 + 0.25 = 1.75, then guess with discount 0.5^3
    assert m.rewards[0] == pytest.approx(1.75)
    assert m.discounts[0] == pytest.approx(0.125)
    assert m.ended[0] == 0
    # last pages flushed at the end of the run, marked as ended
    assert len(m) == 4 and m.ended[3] == 1 and m.rewards[3] == pytest.approx(1.0)


def test_truncation_flushes_without_ending():
    ag = DQNAgent(2, 2, hidden=8, memory_size=100, n_step=3)
    ag.remember([0, 0], 0, 1.0, [1, 0], terminated=False, truncated=True)
    assert len(ag.memory) == 1 and ag.memory.ended[0] == 0 and not ag.recent


def test_brain_learns_a_tiny_problem():
    # Two "situations": in one, button 0 pays +1; in the other, button 1 pays +1.
    torch_seed = 0
    np.random.seed(torch_seed)
    ag = DQNAgent(2, 2, hidden=32, lr=1e-2, memory_size=1000, batch_size=32,
                  learn_start=50, eps_decay_steps=200, target_every=50, double_dqn=True)
    for t in range(600):
        s = np.array([1, 0] if t % 2 else [0, 1], dtype=np.float32)
        a = ag.act(s)
        r = 1.0 if a == (t % 2) else 0.0
        ag.remember(s, a, r, s, terminated=True)
        ag.learn()
    assert ag.act(np.array([1, 0], np.float32), greedy=True) == 1
    assert ag.act(np.array([0, 1], np.float32), greedy=True) == 0


def test_save_and_resume(tmp_path):
    ag = DQNAgent(N_INPUTS, N_ACTIONS, hidden=16)
    ag.epsilon, ag.steps = 0.3, 1234
    ag.save(tmp_path / "b.pt", {"episode": 7})
    ag2 = DQNAgent(N_INPUTS, N_ACTIONS, hidden=16)
    extra = ag2.load(tmp_path / "b.pt")
    x = np.random.rand(N_INPUTS).astype(np.float32)
    assert np.allclose(ag.q_values(x), ag2.q_values(x))
    assert ag2.epsilon == 0.3 and ag2.steps == 1234 and extra["episode"] == 7


# ---------------------------------------------------------------- the whole loop
def test_training_end_to_end(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    run_dir = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "3",
                                            "--run-name", "t"]))
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and {"reward", "progress", "epsilon", "eval"} <= rows[0].keys()
    status = json.loads((run_dir / "status.json").read_text())
    assert status["state"] == "done" and status["episodes"] == 3
    assert (run_dir / "last.pt").exists()
    # ... and it can continue from where it stopped
    run_dir2 = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "2",
                                             "--run-name", "t", "--resume", str(run_dir / "last.pt")]))
    rows = [json.loads(l) for l in (run_dir2 / "metrics.jsonl").read_text().splitlines()]
    assert [r["episode"] for r in rows] == [0, 1, 2, 3, 4]


# ---------------------------------------------------------------- fixes from the code review
def test_resume_drops_runs_logged_after_the_last_save(tmp_path, monkeypatch):
    import logger
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    log = logger.RunLogger("r", "sim", {}, {"track": [], "width": None})
    for ep in range(6):
        log.episode({"episode": ep, "total_steps": ep, "progress": 0.1, "finished": False,
                     "race_time_s": 1.0}, [(0, 0)])
    # brain was saved after run 3 -> continue from run 4: runs 4 and 5 must not appear twice
    logger.RunLogger("r", "sim", {}, {"track": [], "width": None}, resume_from=4)
    eps = [json.loads(l)["episode"] for l in (tmp_path / "r" / "metrics.jsonl").read_text().splitlines()]
    assert eps == [0, 1, 2, 3]


def test_nan_is_written_as_null():
    from train import finite
    assert finite(float("nan"), 3) is None and finite(1.23456, 2) == 1.23


def test_aurora_circuit_is_a_closed_drivable_loop():
    env = SimTrackEnv(track_seed="aurora")
    pts = env.line.points
    assert 2400 < env.line.length < 2800
    assert np.linalg.norm(pts[0] - pts[-1]) < 1.0          # closed: the end meets the start
    assert env.width == 14.0 and env.time_limit == 120.0
    from envs.sim_track import parse_track
    assert parse_track("7") == 7 and parse_track("aurora") == "aurora"
    with pytest.raises(ValueError):
        parse_track("monza")


# ---------------------------------------------------------------- algorithm menu
def test_algorithm_presets_and_overrides():
    from config import ALGORITHMS, apply_algorithm, apply_overrides, settings_schema
    s = apply_algorithm(Settings(), "dqn")
    assert (s.double_dqn, s.dueling, s.n_step) == (False, False, 1)
    s = apply_overrides(Settings(), ["algorithm=dueling_double_dqn", "lr=0.0003", "double_dqn=false"])
    assert s.dueling and s.lr == 0.0003 and s.double_dqn is False
    with pytest.raises(ValueError):
        apply_overrides(Settings(), ["lookahead_points=8"])      # would break the brain's shape
    keys = {row["key"] for row in settings_schema()}
    assert {"lr", "gamma", "algorithm", "dueling"} <= keys and len(ALGORITHMS) >= 4


def test_dueling_brain_learns_and_reloads(tmp_path):
    np.random.seed(0)
    ag = DQNAgent(2, 2, hidden=32, lr=1e-2, memory_size=1000, batch_size=32, learn_start=50,
                  eps_decay_steps=200, target_every=50, double_dqn=True, dueling=True)
    for t in range(600):
        s = np.array([1, 0] if t % 2 else [0, 1], dtype=np.float32)
        a = ag.act(s)
        ag.remember(s, a, 1.0 if a == (t % 2) else 0.0, s, terminated=True)
        ag.learn()
    assert ag.act(np.array([1, 0], np.float32), greedy=True) == 1
    ag.save(tmp_path / "d.pt")
    assert DQNAgent.read_arch(tmp_path / "d.pt") == {"hidden": 32, "dueling": True}
    driver = DQNAgent.for_driving(tmp_path / "d.pt", 2, 2)
    assert driver.act(np.array([0, 1], np.float32)) == 0


def test_train_with_algo_flag(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    run_dir = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "2", "--run-name", "a",
                                            "--algo", "dueling_double_dqn", "--set", "gamma=0.98"]))
    status = json.loads((run_dir / "status.json").read_text())
    assert status["config"]["dueling"] is True and status["config"]["gamma"] == 0.98
