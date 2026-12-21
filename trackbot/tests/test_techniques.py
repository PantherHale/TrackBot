# test_techniques.py — checks for technique mode: the brake buttons, the tyre-slide inputs,
# growing an old brain into a technique brain, and the technique monitor.
# Run:  .venv\Scripts\python.exe -m pytest trackbot\tests\test_techniques.py -q

import json
import threading

import numpy as np
import pytest
import torch

from agent import DQNAgent, IQNAgent
from config import (ACTIONS, ACTIONS_PRO, N_ACTIONS, N_INPUTS, N_INPUTS_PRO, Settings,
                    actions_for, shape_for)
from envs.sim_track import SimTrackEnv
from techniques import TechniqueMeter


def test_twelve_buttons_start_with_the_classic_six():
    assert len(ACTIONS_PRO) == 12 and shape_for(Settings(techniques=True)) == (31, 12)
    assert shape_for(Settings()) == (N_INPUTS, N_ACTIONS)
    assert [a[:2] for a in ACTIONS_PRO[:6]] == ACTIONS                # same order, no brake
    assert all(a[2] == 0 for a in ACTIONS_PRO[:6]) and all(a[2] == 1 for a in ACTIONS_PRO[6:])
    assert actions_for(Settings()) is ACTIONS


def test_technique_inputs_add_five_numbers_at_the_end():
    classic = SimTrackEnv(Settings(), track_seed=1)
    tech = SimTrackEnv(Settings(techniques=True), track_seed=1)
    o1, _ = classic.reset()
    o2, _ = tech.reset()
    assert o1.shape == (N_INPUTS,) and o2.shape == (N_INPUTS_PRO,)
    for a in [1] * 30:                                                # same driving in both worlds
        o1, *_ = classic.step(a)
        o2, *_ = tech.step(a)
    assert np.allclose(o1, o2[:N_INPUTS])                             # the first 26 are unchanged


def test_braking_in_a_corner_makes_the_sim_car_slide():
    env = SimTrackEnv(Settings(techniques=True), track_seed=1)
    env.reset()
    for _ in range(60):
        env.step(1)                                                   # build up speed
    fast = env._info(False)["speed_kmh"]
    slid = 0
    for _ in range(10):
        obs, _, _, _, info = env.step(9)                              # left + brake
        slid += info["tyres_sliding"] >= 2
        assert info["brake"] == 1 and info["steer"] == -1
    assert slid > 0                                                   # the back stepped out
    assert obs[N_INPUTS] == 1.0                                       # it SEES that it braked
    assert info["speed_kmh"] < fast                                   # and it slowed down


def test_meter_counts_each_technique():
    m = TechniqueMeter()
    step = lambda **k: m.step({"speed_kmh": 200, "tyres_sliding": 0, "wheels_down": 4,
                               "steer": 0, "brake": 0, **k})
    step()
    step(speed_kmh=205, tyres_sliding=2, steer=1)                     # slide + drift + speedslide
    step(speed_kmh=200, tyres_sliding=4, steer=1, brake=1)            # slide + drift + brake (slower)
    step(speed_kmh=200, wheels_down=0)                                # air
    step(speed_kmh=180)                                               # -20 km/h, no brake: a hit
    s = m.summary()
    assert s["slide_s"] == pytest.approx(0.10) and s["drift_s"] == pytest.approx(0.10)
    assert s["speedslide_s"] == pytest.approx(0.05) and s["brake_s"] == pytest.approx(0.05)
    assert s["air_s"] == pytest.approx(0.05) and s["hits"] == 1 and s["top_kmh"] == 205


@pytest.mark.parametrize("kind", [IQNAgent, DQNAgent])
def test_grown_brain_drives_exactly_like_the_old_one(tmp_path, kind):
    torch.manual_seed(0)
    old = kind(N_INPUTS, N_ACTIONS, hidden=16, dueling=True)
    old.learn_steps = 1234
    old.save(tmp_path / "old.pt")
    new = kind(N_INPUTS_PRO, len(ACTIONS_PRO), hidden=16, dueling=True)
    assert new.grow_from(tmp_path / "old.pt") == (N_INPUTS, N_ACTIONS)
    assert new.learn_steps == 1234                                    # reset schedule carries on
    for _ in range(20):
        x = np.random.randn(N_INPUTS).astype(np.float32)
        x_pro = np.concatenate([x, np.random.rand(5).astype(np.float32)])   # any brake/slide values
        q_old, q_new = old.q_values(x), new.q_values(x_pro)
        assert q_new.argmax() == q_old.argmax()                       # same choice as before
        assert np.allclose(q_new[:6] - q_new[:6].mean(), q_old - q_old.mean(), atol=1e-5)
        assert (q_new[6:] < q_new[:6]).all()                          # brake twins: a bit lower
    assert torch.equal(new.target_net.advantage.weight, new.q_net.advantage.weight)


def test_grow_carries_the_optimizer_memory(tmp_path):
    torch.manual_seed(0)
    old = IQNAgent(N_INPUTS, N_ACTIONS, hidden=16, memory_size=500, batch_size=16, learn_start=20)
    for t in range(60):                                               # a few lessons: Adam has memory
        s = np.random.rand(N_INPUTS).astype(np.float32)
        old.remember(s, t % 6, 0.1, s, terminated=True)
        old.learn()
    old.save(tmp_path / "old.pt")
    new = IQNAgent(N_INPUTS_PRO, 12, hidden=16)
    new.grow_from(tmp_path / "old.pt")
    old_st = old.optimizer.state[old.q_net.body[2].weight]            # an unchanged layer: copied
    new_st = new.optimizer.state[new.q_net.body[2].weight]
    assert torch.equal(new_st["exp_avg_sq"], old_st["exp_avg_sq"])
    first = new.optimizer.state[new.q_net.body[0].weight]["exp_avg"]  # the input layer: grown
    assert torch.equal(first[:, :N_INPUTS], old.optimizer.state[old.q_net.body[0].weight]["exp_avg"])
    assert (first[:, N_INPUTS:] == 0).all()
    adv = new.optimizer.state[new.q_net.advantage.weight]["exp_avg"]  # brake twins copy their twin
    assert torch.equal(adv[6:], adv[:6])
    s = np.random.rand(N_INPUTS_PRO).astype(np.float32)               # and it can keep learning
    for _ in range(30):
        new.remember(s, 7, 0.1, s, terminated=True)
    new.learn_start = 10
    assert new.learn() is not None


def test_grow_refuses_a_different_kind_of_brain(tmp_path):
    DQNAgent(N_INPUTS, N_ACTIONS, hidden=16).save(tmp_path / "plain.pt")
    with pytest.raises(ValueError):
        IQNAgent(N_INPUTS_PRO, 12, hidden=16).grow_from(tmp_path / "plain.pt")


def test_train_grows_a_classic_run_into_technique_mode(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    old = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "2", "--run-name", "old",
                                        "--algo", "m_iqn_reset_explore", "--set", "reset_every=777"]))
    assert DQNAgent.read_shape(old / "last.pt") == (N_INPUTS, N_ACTIONS)
    rows = [json.loads(l) for l in (old / "metrics.jsonl").read_text().splitlines()]
    assert "drift_s" in rows[0] and "hits" in rows[0]                 # the monitor runs in every mode
    # Switch technique mode on for the old brain: it is grown, not replaced.
    tech = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "3", "--run-name", "tech",
                                         "--resume", str(old / "last.pt"), "--set", "techniques=true"]))
    assert DQNAgent.read_shape(tech / "last.pt") == (N_INPUTS_PRO, 12)
    cfg = json.loads((tech / "status.json").read_text())["config"]
    assert cfg["grow_from"] and cfg["iqn"] and cfg["reset_every"] == 777   # algorithm kept
    # The overnight minder continues with --resume only: still a technique run.
    again = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "tech",
                                          "--resume", str(tech / "last.pt")]))
    cfg = json.loads((again / "status.json").read_text())["config"]
    assert cfg["techniques"] is True and not cfg["grow_from"]
    driver = DQNAgent.for_driving(again / "last.pt", N_INPUTS, N_ACTIONS)    # shape read from the file
    assert driver.n_actions == 12


def test_car_mode_names_what_the_car_is_doing():
    from techniques import car_mode
    assert car_mode({"wheels_down": 0, "tyres_sliding": 0}) == "air"
    assert car_mode({"wheels_down": 4, "tyres_sliding": 3}) == "slide"
    assert car_mode({"wheels_down": 4, "tyres_sliding": 1}) == "grip"


def test_go_explore_keeps_one_point_per_stretch_and_car_state():
    from go_explore import GoExplore
    ge = GoExplore(share=1.0, cell_m=50.0, finish_m=500.0)
    assert ge.offer(60.0, 30, lambda: "grip", [1] * 30, [], "grip")
    assert ge.offer(70.0, 34, lambda: "slide", [2] * 34, [], "slide")   # same stretch, new state
    assert not ge.offer(75.0, 40, lambda: "slower slide", [], [], "slide")
    assert ge.offer(65.0, 32, lambda: "faster slide", [3] * 32, [], "slide")
    assert ge.count() == {"grip": 1, "slide": 1, "air": 0}
    picks = {ge.choose()["snap"] for _ in range(40)}
    assert picks == {"grip", "faster slide"}                              # both get practised


def test_train_with_car_state_cells(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    run = train.train(train.parse_args([
        "--env", "sim", "--quick", "--episodes", "14", "--run-name", "cells", "--track", "1",
        "--algo", "m_iqn_reset_explore", "--set", "techniques=true", "--set", "ge_modes=true",
        "--set", "go_explore=1.0", "--set", "ge_cell_m=5", "--epsilon", "0.5"]))
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    starts = [r for r in rows if "start_m" in r]
    assert starts and all(r["start_mode"] in ("grip", "slide", "air") for r in starts)
    assert rows[-1]["archive"]["grip"] > 0
    cfg = json.loads((run / "status.json").read_text())["config"]
    assert cfg["ge_modes"] is True
    # A restart with only --resume keeps the car-state cells switched on.
    again = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "cells",
                                          "--track", "1", "--resume", str(run / "last.pt")]))
    assert json.loads((again / "status.json").read_text())["config"]["ge_modes"] is True


def test_brake_reaches_the_game(tmp_path, monkeypatch):
    # Technique mode through the real-game code path, against the stand-in game.
    import envs.tm_env as tm_env
    from tools.fake_tm_server import FakeTrackmania
    monkeypatch.setattr(tm_env, "load_calibration", lambda: {"flip_z": True, "measured": True})
    game = FakeTrackmania(track_seed=1, port=0, verbose=False)
    threading.Thread(target=game.serve_forever, daemon=True).start()
    line = tmp_path / "line.npy"
    np.save(line, np.array([[x, 10.0, -y] for x, y in game.sim.line.points]))
    env = tm_env.TrackmaniaEnv(Settings(techniques=True), line_path=str(line), port=game.port)
    try:
        obs, _ = env.reset()
        assert obs.shape == (N_INPUTS_PRO,)
        for _ in range(60):
            env.step(1)
        fast = env.step(1)[4]["speed_kmh"]
        for _ in range(10):
            obs, _, _, _, info = env.step(10)                         # brake
        assert game.inputs[3] is True                                 # the game got the brake
        assert info["brake"] == 1 and obs[N_INPUTS] == 1.0
        assert info["speed_kmh"] < fast - 10
        assert "tyres_sliding" in info and "wheels_down" in info
    finally:
        env.close()
        game.server.close()
