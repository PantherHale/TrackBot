# test_brain_v3.py — checks for Brain v3: the SimBa body and the self-prediction lesson.
# Run:  .venv\Scripts\python.exe -m pytest trackbot\tests\test_brain_v3.py -q

import json

import numpy as np
import pytest
import torch

from agent import DQNAgent, IQNAgent, RunningNorm, SimbaBody
from config import N_INPUTS_PRO, Settings, apply_algorithm


def test_running_norm_matches_the_true_average_and_spread():
    torch.manual_seed(0)
    data = torch.randn(1000, 5) * torch.tensor([1., 10., .1, 3., 50.]) + torch.tensor([0., 5., -2., 100., 7.])
    norm = RunningNorm(5)
    for chunk in torch.split(data, 37):                     # uneven batches, like real driving
        norm.update(chunk)
    for row in data[:3]:
        norm.update(row)                                    # and single steps
    full = torch.cat([data, data[:3]])
    assert torch.allclose(norm.mean, full.mean(0), atol=1e-3)
    assert torch.allclose(norm.var, full.var(0, unbiased=False), rtol=1e-3)
    out = norm(full)
    assert torch.allclose(out.mean(0), torch.zeros(5), atol=1e-3)
    assert torch.allclose(out.std(0, unbiased=False), torch.ones(5), atol=1e-3)


def test_simba_body_shapes_and_steady_size():
    body = SimbaBody(31, 64, blocks=2)
    x = torch.randn(8, 31) * 100                            # wild inputs...
    h = body(x)
    assert h.shape == (8, 64)
    assert torch.allclose(h.mean(1), torch.zeros(8), atol=1e-4)   # ...steady output (LayerNorm)
    h1, h2 = body.trace(x[0])
    assert h1.shape == h2.shape == (64,)


def test_v3_learns_a_tiny_problem_and_self_prediction_improves():
    # Two situations, each with its own best button, and a next situation that depends on the
    # button: the self-prediction error must fall as the body learns the "physics".
    torch.manual_seed(0); np.random.seed(0)
    ag = IQNAgent(4, 2, hidden=32, lr=3e-3, memory_size=2000, batch_size=32, learn_start=50,
                  eps_decay_steps=300, target_every=50, munchausen=True,
                  brain="simba", simba_blocks=1, spr_weight=1.0)
    errors = []
    for t in range(900):
        s = np.array([1, 0, 0, 0] if t % 2 else [0, 1, 0, 0], np.float32)
        a = ag.act(s)
        s2 = np.array([0, 0, 1, 0] if a == 0 else [0, 0, 0, 1], np.float32)   # button decides the future
        ag.remember(s, a, 1.0 if a == (t % 2) else 0.0, s2, terminated=True)
        ag.learn()
        if ag.spr_loss is not None:
            errors.append(ag.spr_loss)
    assert ag.act(np.array([1, 0, 0, 0], np.float32), greedy=True) == 1
    assert ag.act(np.array([0, 1, 0, 0], np.float32), greedy=True) == 0
    assert np.mean(errors[-50:]) < 0.5 * np.mean(errors[:50])          # it learned to predict


def test_v3_save_reload_drive(tmp_path):
    ag = IQNAgent(N_INPUTS_PRO, 12, hidden=32, brain="simba", simba_blocks=2, spr_weight=1.0)
    for _ in range(10):
        ag.remember(np.random.randn(N_INPUTS_PRO).astype(np.float32), 0, 0.0,
                    np.zeros(N_INPUTS_PRO, np.float32), terminated=True)
    ag.save(tmp_path / "v3.pt")
    arch = DQNAgent.read_arch(tmp_path / "v3.pt")
    assert arch["brain"] == "simba" and arch["simba_blocks"] == 2 and arch["spr"] is True
    driver = DQNAgent.for_driving(tmp_path / "v3.pt", 26, 6)          # shape comes from the file
    x = np.random.randn(N_INPUTS_PRO).astype(np.float32)
    assert np.allclose(driver.q_values(x), ag.q_values(x), atol=1e-6)  # incl. the input measurements
    q, h1, h2 = driver.peek(x)
    assert q.shape == (12,) and h1.shape == h2.shape == (16,)


def test_old_brains_keep_their_old_label(tmp_path):
    ag = IQNAgent(26, 6, hidden=16)
    assert ag.arch() == {"hidden": 16, "dueling": True, "iqn": True}


def test_app_style_start_from_an_old_brain_keeps_v3(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    old = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "o",
                                        "--algo", "m_iqn"]))
    new = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "n",
                                        "--algo", "trackbot_v3", "--resume", str(old / "last.pt"), "--brain-only"]))
    assert DQNAgent.read_arch(new / "last.pt").get("brain") == "simba"


def test_preset_and_resume_keep_brain_v3(tmp_path, monkeypatch):
    import logger
    import train
    s = apply_algorithm(Settings(), "trackbot_v3")
    assert s.brain == "simba" and s.spr_weight > 0 and s.techniques and s.ge_modes
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    run = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "3", "--run-name", "v3",
                                        "--track", "1", "--algo", "trackbot_v3", "--set", "ge_cell_m=5"]))
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    assert any("spr_loss" in r for r in rows)
    again = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "v3",
                                          "--track", "1", "--resume", str(run / "last.pt")]))
    cfg = json.loads((again / "status.json").read_text())["config"]
    assert cfg["brain"] == "simba" and cfg["spr_weight"] > 0 and cfg["techniques"]
