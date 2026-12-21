# The best-lap lesson: the moments of the bot's best own lap (what it saw, the button it
# pressed) are kept, and in those moments its button must beat every other button by a margin.
# Nothing is replayed in the game: the lap's moments are recorded while it is driven.
import json

import numpy as np
import pytest
import torch

import agent as agent_module
from agent import IQNAgent
from config import ACTIONS, ALGO_KEYS, Settings
from logger import is_full_finish


def small_agent(margin_weight, demo_margin=0.05):
    torch.manual_seed(0)
    np.random.seed(0)
    ag = IQNAgent(4, 3, hidden=32, lr=3e-3, memory_size=2000, batch_size=32, learn_start=50,
                  munchausen=True, m_tau=0.03, brain="simba", simba_blocks=1, spr_weight=1.0,
                  margin_weight=margin_weight, demo_margin=demo_margin)
    rng = np.random.default_rng(0)
    for _ in range(300):                       # ordinary moments that earn nothing
        s = rng.normal(size=4)
        ag.remember(s, int(rng.integers(3)), 0.0, s + 0.1, False)
    demo_states = rng.normal(size=(20, 4)) + 3.0
    ag.set_demo(demo_states, [2] * 20, [1.0] * 20)      # the best lap pressed button 2
    return ag, demo_states


def demo_q(ag, states):
    with torch.no_grad():
        return ag._mean_q(ag.q_net, torch.as_tensor(states, dtype=torch.float32)).numpy()


def test_settings_exist_and_survive_restarts():
    s = Settings()
    assert s.margin_weight == 0.0 and s.demo_margin == 0.03      # off unless switched on
    assert {"margin_weight", "demo_margin"} <= set(ALGO_KEYS)


def test_margin_lesson_makes_the_best_laps_button_win():
    ag, states = small_agent(margin_weight=1.0)
    for _ in range(300):
        ag.learn()
    q = demo_q(ag, states)
    lead = q[:, 2] - np.maximum(q[:, 0], q[:, 1])
    assert ag.demo_agreement() == 1.0                  # it presses the best lap's button everywhere
    assert np.median(lead) > 0.04                      # ...and clearly: by about the margin (0.05)
    assert ag.margin_loss is not None and ag.margin_loss < 0.02


def test_margin_lesson_is_zero_once_the_button_wins():
    ag, states = small_agent(margin_weight=1.0)
    for _ in range(300):
        ag.learn()
    ag.demo_margin = 0.001                             # it already wins by far more than this
    ag.learn()
    assert ag.margin_loss == 0.0                       # so the lesson leaves the brain alone


class RareDisaster(torch.nn.Module):
    """A made-up brain for 3 buttons. Buttons 0 and 1 score 1.0 at every luck level.
    Button 2 scores 1.1, except at the unluckiest luck levels (tau below 1/32): -10 there,
    a rare disaster (e.g. a jump that sometimes lands in the wall)."""

    def forward(self, s, taus, h=None):
        q = torch.ones(s.shape[0], taus.shape[1], 3)
        q[..., 2] = torch.where(taus < 1 / 32, torch.tensor(-10.0), torch.tensor(1.1))
        return q


def test_margin_lesson_judges_the_buttons_like_the_driver():
    # Measured 2026-12-10 on run tm_A01_v3: the lesson scored buttons at 8 luck levels (the
    # unluckiest 1 in 16), the driver at 32 (down to 1 in 64). Where a button risks a rare
    # disaster, the two disagree: the lesson saw its button winning by the margin (error 0,
    # nothing to fix) while the driver pressed another button, so the lap's choice slipped
    # away unseen. The lesson must look through the driver's own eyes.
    ag, states = small_agent(margin_weight=1.0, demo_margin=0.03)
    ag.q_net = RareDisaster()
    s = torch.as_tensor(states[:4], dtype=torch.float32)
    lap_buttons = torch.tensor([2, 2, 2, 2])
    driver_picks = ag._mean_q(ag.q_net, s).argmax(1)
    assert (driver_picks != 2).all()                   # the driver sees the disaster...
    expected = 1.0 + 0.03 - (31 * 1.1 - 10.0) / 32    # ...so the lap's button is short by this
    assert float(ag.margin_error(s, lap_buttons)) == pytest.approx(expected, abs=1e-4)


def test_without_the_lesson_nothing_pulls_the_button_up():
    ag, states = small_agent(margin_weight=0.0)
    for _ in range(300):
        ag.learn()
    assert ag.margin_loss is None                      # never computed
    assert ag.demo_agreement() < 1.0                   # button 2 is not singled out


def test_best_lesson_file_round_trip_and_bad_files(tmp_path):
    import train
    moments = [(np.full(26, k, dtype=np.float32), k % 6, 0.01 * k) for k in range(40)]
    path = tmp_path / "best_demo.npz"
    train.save_best_demo(path, moments, {"race_time_s": 25.5, "episode": 7})
    got, race_time = train.load_best_demo(path, 26)
    assert race_time == 25.5 and len(got) == 40
    assert [m[1] for m in got] == [m[1] for m in moments]
    assert np.allclose(got[5][0], moments[5][0]) and abs(got[5][2] - 0.05) < 1e-6
    assert not (tmp_path / "best_demo.tmp.npz").exists()            # the temp file was swapped in
    assert train.load_best_demo(path, 31) is None                   # made for a different brain
    assert train.load_best_demo(tmp_path / "missing.npz", 26) is None
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip file at all")
    assert train.load_best_demo(bad, 26) is None                    # damaged: ignored, no crash


def scripted_driver(obs):
    """A hand-written driver for the practice track (same as in test_self_imitation)."""
    left, far = obs[8], obs[16]
    steer = -1 if left > 0.03 else (1 if left < -0.03 else 0)
    gas = 1 if obs[0] * 50 < 28 - 10 * abs(far) else 0
    return ACTIONS.index((steer, gas))


def test_best_own_lap_becomes_the_lesson_and_survives_a_restart(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    # Every run is driven by the scripted driver, so every run finishes in the same time.
    monkeypatch.setattr(agent_module.DQNAgent, "act", lambda self, obs, greedy=False: scripted_driver(obs))
    run = train.train(train.parse_args([
        "--env", "sim", "--quick", "--episodes", "4", "--run-name", "lesson", "--track", "1",
        "--algo", "m_iqn", "--set", "margin_weight=1.0", "--set", "eval_every=3",
        "--set", "go_explore=0"]))
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    assert all(r["finished"] for r in rows)
    assert [r["episode"] for r in rows if r.get("lesson")] == [0]     # the first finish; ties don't replace it
    assert all("demo_agree" in r for r in rows)                       # a lesson exists from then on
    saved = np.load(run / "best_demo.npz")
    assert len(saved["actions"]) == rows[0]["steps"]                  # every moment of that lap
    assert float(saved["race_time"]) == rows[0]["race_time_s"]
    assert all(is_full_finish(r) for r in rows)
    # A restart with --resume picks the lesson up again from the file.
    again = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "lesson",
                                          "--track", "1", "--resume", str(run / "last.pt")]))
    more = [json.loads(l) for l in (again / "metrics.jsonl").read_text().splitlines()]
    assert "demo_agree" in more[-1] and not more[-1].get("lesson")    # restored, not re-learned
    assert more[-1]["eval"]                   # a restart begins with an exam of the restored brain
    cfg = json.loads((again / "status.json").read_text())["config"]
    assert cfg["margin_weight"] == 1.0
