# test_vision3d.py — 3D vision: the bot sees the HEIGHT of the road ahead (ramps, drops,
# the A01 jump), 3 far points of the line (100-250 m) and how far round the lap it is.
# 17 numbers added at the END, so a 31-input brain can be grown into a 48-input one.
# Run:  .venv\Scripts\python.exe -m pytest trackbot\tests\test_vision3d.py -q
import json

import numpy as np
import pytest

from agent import DQNAgent, IQNAgent
from config import (N_ACTIONS, N_INPUTS, N_INPUTS_PRO, N_VISION3D, Settings, flags_for_shape,
                    shape_for)
from envs.sim_track import SimTrackEnv
from features import RefLine, build_observation


def test_3d_vision_adds_17_numbers_and_the_shape_tells_the_mode():
    assert N_VISION3D == 17
    assert shape_for(Settings(vision3d=True)) == (N_INPUTS + 17, N_ACTIONS)
    assert shape_for(Settings(techniques=True, vision3d=True)) == (N_INPUTS_PRO + 17, 12)
    assert flags_for_shape(N_INPUTS_PRO + 17, 12) == (True, True)
    assert flags_for_shape(N_INPUTS_PRO, 12) == (True, False)
    assert flags_for_shape(N_INPUTS + 17, N_ACTIONS) == (False, True)
    assert flags_for_shape(N_INPUTS, N_ACTIONS) == (False, False)


def ramp_line(car_x=0.0):
    """A straight 400 m road along +x: flat for 100 m, then climbing 1 m every 2 m.
    The line only searches near the car's last spot, so place the car first (full search)."""
    xs = np.arange(0, 401, 5.0)
    heights = np.where(xs < 100, 0.0, (xs - 100) * 0.5)
    line = RefLine(np.stack([xs, np.zeros_like(xs)], 1), heights=heights)
    line.project((car_x, 0.0), window=None)
    return line


def car_at(x, height):
    return {"xy": (x, 0.0), "yaw": 0.0, "v_fwd": 30.0, "v_side": 0.0, "v_up": 0.0, "yaw_rate": 0.0,
            "wheels": [1, 1, 1, 1], "gear": 3, "sliding": [0, 0, 0, 0], "height": height}


def test_3d_vision_sees_the_ramp_ahead_and_where_it_is():
    flat, _, _ = build_observation(ramp_line(50), car_at(50, 0.0), (0, 1, 0), Settings(techniques=True))
    obs, s, _ = build_observation(ramp_line(50), car_at(50, 0.0), (0, 1, 0),
                                  Settings(techniques=True, vision3d=True))
    assert obs.shape == (N_INPUTS_PRO + 17,) and s == pytest.approx(50)
    assert np.allclose(obs[:N_INPUTS_PRO], flat)                   # the old 31 keep their places
    extra = obs[N_INPUTS_PRO:]
    assert np.allclose(extra[:6] * 20, [0, 0, 0, 0, 0, 5])         # 60..110 m: only 110 m is up the ramp
    far = extra[6:12].reshape(3, 2) * 250                          # 100, 160, 250 m ahead, straight on
    assert np.allclose(far, [[100, 0], [160, 0], [250, 0]], atol=1e-3)
    assert np.allclose(extra[12:15] * 50, [25, 55, 100])           # their heights: up the ramp
    assert extra[15] == pytest.approx(0.0)                         # the car is at the road's height
    assert extra[16] == pytest.approx(50 / 400)                    # an eighth of the way round


def test_3d_vision_in_the_air_and_past_the_end():
    obs, _, _ = build_observation(ramp_line(380), car_at(380, 150.0), (0, 1, 0), Settings(vision3d=True))
    extra = obs[N_INPUTS:]
    assert extra[15] == pytest.approx((150 - 140) / 20)            # flying 10 m above the road
    assert extra[16] == pytest.approx(380 / 400)
    far = extra[6:12].reshape(3, 2) * 250                          # far points stop at the finish
    assert np.allclose(far[:, 0], [20, 20, 20], atol=1e-3)
    assert np.all(np.abs(obs) <= 5)


def test_a_line_without_heights_is_flat():
    line = RefLine([(0, 0), (100, 0)])
    assert line.height_at(50) == 0.0 and line.heights.shape == (len(line.points),)


def test_heights_follow_the_dropped_duplicate_points():
    line = RefLine([(0, 0), (0, 0), (10, 0)], heights=[1.0, 99.0, 3.0])  # a repeated point is dropped
    assert line.height_at(0) == pytest.approx(1.0) and line.height_at(10) == pytest.approx(3.0)


def test_sim_world_with_3d_vision_keeps_the_old_numbers():
    plain = SimTrackEnv(Settings(techniques=True), track_seed=1)
    v3d = SimTrackEnv(Settings(techniques=True, vision3d=True), track_seed=1)
    o1, _ = plain.reset()
    o2, _ = v3d.reset()
    for a in [1] * 25:
        o1, *_ = plain.step(a)
        o2, *_ = v3d.step(a)
    assert o2.shape == (N_INPUTS_PRO + 17,) and np.allclose(o2[:N_INPUTS_PRO], o1)
    assert np.allclose(o2[N_INPUTS_PRO:N_INPUTS_PRO + 6], 0)       # the sim is flat


def test_grown_3d_brain_drives_exactly_like_the_old_one(tmp_path):
    old = IQNAgent(N_INPUTS_PRO, 12, hidden=16, brain="simba", simba_blocks=1, spr_weight=1.0)
    old.epsilon, old.steps = 0.02, 4321
    old.save(tmp_path / "old.pt")
    new = IQNAgent(N_INPUTS_PRO + 17, 12, hidden=16, brain="simba", simba_blocks=1, spr_weight=1.0)
    assert new.grow_from(tmp_path / "old.pt") == (N_INPUTS_PRO, 12)
    assert new.epsilon == 0.02 and new.steps == 4321                # its randomness and step count
    for _ in range(10):
        x = np.random.randn(N_INPUTS_PRO).astype(np.float32)
        x3 = np.concatenate([x, np.random.randn(17).astype(np.float32)])   # whatever it sees in 3D
        assert np.allclose(old.q_values(x), new.q_values(x3), atol=1e-5)


def test_switching_3d_vision_on_grows_the_brain_inside_the_same_run(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    run = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "3", "--run-name", "r",
                                        "--algo", "trackbot_v3", "--set", "eps_end=0.02"]))
    assert DQNAgent.read_shape(run / "last.pt") == (N_INPUTS_PRO, 12)
    eps_before = json.loads((run / "metrics.jsonl").read_text().splitlines()[-1])["epsilon"]
    train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "2", "--run-name", "r",
                                  "--resume", str(run / "last.pt"), "--set", "vision3d=true"]))
    assert DQNAgent.read_shape(run / "last.pt") == (N_INPUTS_PRO + 17, 12)
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["episode"] for r in rows] == [0, 1, 2, 3, 4]          # history kept, numbering goes on
    assert rows[3]["epsilon"] <= eps_before                        # no new buttons: no extra randomness
    # the minder restarts with --resume only: it stays a 3D brain
    train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "r",
                                  "--resume", str(run / "last.pt")]))
    cfg = json.loads((run / "status.json").read_text())["config"]
    assert cfg["vision3d"] is True and cfg["techniques"] is True and not cfg["grow_from"]


def test_growing_into_a_new_run_still_starts_at_attempt_0(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    a = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "2", "--run-name", "a",
                                      "--algo", "trackbot_v3"]))
    b = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "b",
                                      "--resume", str(a / "last.pt"), "--set", "vision3d=true"]))
    assert [json.loads(l)["episode"] for l in (b / "metrics.jsonl").read_text().splitlines()] == [0]
