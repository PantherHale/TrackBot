# test_upgrade.py — checks for the brain upgrade: IQN, Munchausen, resets, warm start, Go-Explore.
# Run:  .venv\Scripts\python.exe -m pytest trackbot\tests\test_upgrade.py -q

import json
import random
import threading

import numpy as np
import pytest
import torch

from agent import DQNAgent, IQNAgent
from config import N_ACTIONS, N_INPUTS, Settings, apply_algorithm
from envs.sim_track import SimTrackEnv
from go_explore import GoExplore


def two_situations(agent, steps=600):
    """Situation A: button 0 pays +1. Situation B: button 1 pays +1. (Same as test_core.)"""
    for t in range(steps):
        s = np.array([1, 0] if t % 2 else [0, 1], dtype=np.float32)
        a = agent.act(s)
        agent.remember(s, a, 1.0 if a == (t % 2) else 0.0, s, terminated=True)
        agent.learn()


@pytest.mark.parametrize("munchausen", [False, True])
def test_iqn_learns_a_tiny_problem(munchausen):
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    ag = IQNAgent(2, 2, hidden=32, lr=1e-2, memory_size=1000, batch_size=32, learn_start=50,
                  eps_decay_steps=200, target_every=50, double_dqn=True, munchausen=munchausen)
    two_situations(ag)
    assert ag.act(np.array([1, 0], np.float32), greedy=True) == 1
    assert ag.act(np.array([0, 1], np.float32), greedy=True) == 0


def test_iqn_learns_the_spread_not_just_the_average():
    # One situation, one button, a coin flip: reward 0 or 1. The average is 0.5,
    # but IQN must learn that bad luck (tau 0.1) gives ~0 and good luck (tau 0.9) gives ~1.
    torch.manual_seed(0); np.random.seed(0)
    ag = IQNAgent(1, 1, hidden=32, lr=5e-3, memory_size=2000, batch_size=64, learn_start=100,
                  target_every=100)
    s = np.ones(1, np.float32)
    for _ in range(1500):
        ag.remember(s, 0, float(np.random.rand() < 0.5), s, terminated=True)
        ag.learn()
    with torch.no_grad():
        z = ag.q_net(torch.ones(1, 1), torch.tensor([[0.1, 0.5, 0.9]]))[0, :, 0]
    assert z[0] < 0.25 and z[2] > 0.75                     # the two outcomes are seen apart
    assert abs(ag.q_values(s)[0] - 0.5) < 0.15              # ...and the average is still right


def test_munchausen_bonus_penalises_distrusted_buttons():
    # Button 0 is clearly better: the target for pressing button 1 must include a penalty.
    ag = IQNAgent(2, 2, hidden=16, memory_size=10, munchausen=True, m_tau=0.03)
    with torch.no_grad():
        ag.target_net.advantage.bias.copy_(torch.tensor([1.0, 0.0]))
        q = ag._mean_q(ag.target_net, torch.zeros(1, 2))
        logpi = torch.log_softmax(q / ag.m_tau, dim=1)[0]
    bonus = ag.m_alpha * ag.m_tau * logpi.clamp(ag.m_clip, 0.0)
    assert bonus[0] == pytest.approx(0.0, abs=1e-4)         # trusted button: no penalty
    assert bonus[1] == pytest.approx(-ag.m_alpha * ag.m_tau)  # distrusted: full (clipped) penalty


def test_iqn_save_reload_and_drive(tmp_path):
    ag = IQNAgent(N_INPUTS, N_ACTIONS, hidden=16, munchausen=True)
    ag.save(tmp_path / "i.pt", {"episode": 3})
    assert DQNAgent.read_arch(tmp_path / "i.pt") == {"hidden": 16, "dueling": True, "iqn": True}
    driver = DQNAgent.for_driving(tmp_path / "i.pt", N_INPUTS, N_ACTIONS)
    assert isinstance(driver, IQNAgent)
    x = np.random.rand(N_INPUTS).astype(np.float32)
    assert np.allclose(driver.q_values(x), ag.q_values(x))  # same answers: driving is repeatable
    q, h1, h2 = driver.peek(x)                              # the dashboard's brain view still works
    assert q.shape == (N_ACTIONS,) and h1.shape == h2.shape == (16,)


def test_warm_start_copies_the_old_body(tmp_path):
    old = DQNAgent(N_INPUTS, N_ACTIONS, hidden=16)
    old.save(tmp_path / "old.pt")
    new = IQNAgent(N_INPUTS, N_ACTIONS, hidden=16)
    assert new.warm_start(tmp_path / "old.pt") == 2
    assert torch.equal(new.q_net.body[0].weight, old.q_net[0].weight)
    assert torch.equal(new.q_net.body[2].weight, old.q_net[2].weight)
    assert torch.equal(new.target_net.body[2].bias, old.q_net[2].bias)
    small = IQNAgent(N_INPUTS, N_ACTIONS, hidden=8)          # wrong size: copies nothing
    assert small.warm_start(tmp_path / "old.pt") == 0


def test_reset_wipes_the_head_and_keeps_the_body():
    torch.manual_seed(0)
    ag = IQNAgent(2, 2, hidden=16, memory_size=1000, batch_size=16, learn_start=20, reset_every=100)
    two_situations(ag, steps=99 + 20)                       # 99 lessons: no reset yet
    body = ag.q_net.body[0].weight.clone()
    head = ag.q_net.head[0].weight.clone()
    target = ag.target_net.head[0].weight.clone()
    ag.remember(np.zeros(2, np.float32), 0, 0.0, np.zeros(2, np.float32), terminated=True)
    ag.learn()                                              # lesson 100 -> reset
    assert ag.resets == 1
    assert not torch.allclose(ag.q_net.head[0].weight, head)          # head: fresh dials
    assert torch.allclose(ag.q_net.body[0].weight, body, atol=1e-2)   # body: kept (one lesson moved it a bit)
    assert torch.equal(ag.target_net.head[0].weight, target)          # frozen copy untouched


def test_go_explore_keeps_the_fastest_arrival():
    ge = GoExplore(share=1.0, cell_m=50.0, finish_m=500.0)
    assert not ge.offer(20.0, 10, lambda: "start", [], [])           # start cell: never saved
    assert ge.offer(60.0, 30, lambda: "slow", [1] * 30, [])
    assert not ge.offer(70.0, 40, lambda: "slower", [], [])          # same cell, later: ignored
    assert ge.offer(55.0, 25, lambda: "fast", [2] * 25, [])          # same cell, sooner: replaces
    assert not ge.offer(480.0, 90, lambda: "finish", [], [])         # last 50 m: never saved
    pick = ge.choose()
    assert pick["snap"] == "fast" and pick["actions"] == [2] * 25 and pick["picks"] == 1
    assert GoExplore(share=0.0).choose() is None                     # share 0: always the start line


def test_sim_snapshot_gives_the_same_future():
    # Drive 60 steps, snapshot, drive 80 more. Then teleport back and press the same 80 buttons:
    # everything must come out identical. (This is why a Go-Explore lap is a real lap.)
    rng = np.random.default_rng(0)
    first, second = rng.integers(0, 2, 60).tolist(), rng.integers(0, 3, 80).tolist()
    env = SimTrackEnv(Settings(), track_seed=1)
    env.reset()
    for a in first:
        env.step(a)
    snap = env.snapshot()
    future = [env.step(a) for a in second]
    env.reset()                                                      # somewhere else in between
    env.step(1)
    obs, info = env.reset(start=snap)
    assert info["race_time_s"] == pytest.approx(60 * 0.05)          # the clock continues
    again = [env.step(a) for a in second]
    for (o1, r1, *_), (o2, r2, *_) in zip(future, again):
        assert np.allclose(o1, o2) and r1 == pytest.approx(r2)


def test_tm_snapshot_through_the_game_link(tmp_path, monkeypatch):
    # The same check through the real-game code path, against the stand-in game.
    import envs.tm_env as tm_env
    from tools.fake_tm_server import FakeTrackmania
    monkeypatch.setattr(tm_env, "load_calibration", lambda: {"flip_z": True, "measured": True})
    game = FakeTrackmania(track_seed=1, port=0, verbose=False)
    threading.Thread(target=game.serve_forever, daemon=True).start()
    line = tmp_path / "line.npy"
    np.save(line, np.array([[x, 10.0, -y] for x, y in game.sim.line.points]))
    env = tm_env.TrackmaniaEnv(Settings(), line_path=str(line), port=game.port)
    try:
        env.reset()
        for _ in range(60):
            env.step(1)
        snap = env.snapshot()
        future = [env.step(a) for a in [1, 2, 2, 1, 0, 1, 1, 5, 1, 1]]
        env.reset()
        obs, info = env.reset(start=snap)
        assert info["race_time_s"] == pytest.approx(3.0)
        from envs.tm_bridge import read_car                              # ...and the game agrees:
        assert read_car(env.game_state)["race_time_ms"] == 3000         # no hidden step after a restore
        again = [env.step(a) for a in [1, 2, 2, 1, 0, 1, 1, 5, 1, 1]]
        for (o1, r1, *_), (o2, r2, *_) in zip(future, again):
            assert np.allclose(o1, o2, atol=1e-3) and r1 == pytest.approx(r2, abs=1e-3)
    finally:
        env.close()
        game.server.close()


def test_train_with_the_full_upgrade_and_resume(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    old = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "2", "--run-name", "old"]))
    run_dir = train.train(train.parse_args([
        "--env", "sim", "--quick", "--episodes", "12", "--run-name", "up", "--track", "1",
        "--algo", "m_iqn_reset_explore", "--set", "reset_every=300", "--set", "go_explore=1.0", "--set", "ge_cell_m=5",
        "--warm-start", str(old / "last.pt")]))
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 12
    assert any("start_m" in r for r in rows)                         # Go-Explore starts happened
    assert not any("start_m" in r for r in rows if r["eval"])        # ...never on exams
    assert any(r.get("resets") for r in rows)                        # resets happened
    for r in rows:                                                   # a Go-Explore run is a whole lap
        assert r["race_time_s"] == pytest.approx(r["steps"] * 0.05, abs=0.01)
    # Continue it the way the overnight minder does (only --resume): the algorithm must survive.
    again = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "up",
                                          "--track", "1", "--resume", str(run_dir / "last.pt")]))
    cfg = json.loads((again / "status.json").read_text())["config"]
    assert cfg["iqn"] and cfg["munchausen"] and cfg["go_explore"] == 1.0 and cfg["reset_every"] == 300


def test_dashboard_style_start_from_old_brain_becomes_warm_start(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    old = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "o"]))
    new = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "n",
                                        "--algo", "m_iqn", "--resume", str(old / "last.pt"), "--brain-only"]))
    assert DQNAgent.read_arch(new / "last.pt").get("iqn") is True


def test_presets_exist():
    s = apply_algorithm(Settings(), "m_iqn_reset_explore")
    assert s.iqn and s.munchausen and s.reset_every == 250_000 and s.go_explore == 0.5
    assert isinstance(DQNAgent.from_settings(s, N_INPUTS, N_ACTIONS), IQNAgent)
    assert type(DQNAgent.from_settings(Settings(), N_INPUTS, N_ACTIONS)) is DQNAgent
