# Self-imitation: the best lap so far is replayed now and then, and its buttons are taught
# as "worth at least what they really earned". The replayed laps never count as the bot's own.
import json

import numpy as np
import pytest
import torch

from agent import IQNAgent
from config import ACTIONS, ALGO_KEYS, Settings
from envs.sim_track import SimTrackEnv
from logger import is_full_finish


def small_agent(sil_weight):
    torch.manual_seed(0)
    np.random.seed(0)
    ag = IQNAgent(4, 3, hidden=32, lr=3e-3, memory_size=2000, batch_size=32, learn_start=50,
                  munchausen=True, m_tau=0.03, brain="simba", simba_blocks=1, spr_weight=1.0,
                  sil_weight=sil_weight)
    rng = np.random.default_rng(0)
    for _ in range(300):                       # ordinary moments that earn nothing
        s = rng.normal(size=4)
        ag.remember(s, int(rng.integers(3)), 0.0, s + 0.1, False)
    demo_states = rng.normal(size=(20, 4)) + 3.0
    ag.set_demo(demo_states, [2] * 20, [1.0] * 20)      # the best lap pressed button 2 and earned 1.0
    return ag, demo_states


def demo_q(ag, states):
    with torch.no_grad():
        return ag._mean_q(ag.q_net, torch.as_tensor(states, dtype=torch.float32)).numpy()


def test_settings_exist_and_survive_restarts():
    s = Settings()
    assert s.demo_every == 0 and s.sil_weight == 0.0          # off unless switched on
    assert {"demo_every", "sil_weight"} <= set(ALGO_KEYS)


def test_self_imitation_lifts_the_best_laps_buttons():
    with_sil, states = small_agent(sil_weight=1.0)
    without, _ = small_agent(sil_weight=0.0)
    for _ in range(300):
        with_sil.learn()
        without.learn()
    q_with, q_without = demo_q(with_sil, states), demo_q(without, states)
    assert q_with[:, 2].mean() > 0.6                           # pulled up toward the 1.0 it earned
    assert q_without[:, 2].mean() < 0.3                        # nothing pulls it without the lesson
    assert with_sil.demo_agreement() == 1.0                    # now it presses the best lap's button
    assert with_sil.sil_loss is not None


def test_self_imitation_never_pushes_down():
    ag, states = small_agent(sil_weight=1.0)
    ag.set_demo(states, [2] * 20, [-50.0] * 20)                # earned far LESS than the brain thinks
    ag.learn()
    assert ag.sil_loss == 0.0                                  # only ever lifts, never lowers


def test_no_demo_means_no_agreement():
    ag = IQNAgent(4, 3, hidden=16)
    assert ag.demo_agreement() is None


def scripted_lap(track_seed=1):
    """A hand-written driver's finished lap on the practice track: its buttons and time."""
    env = SimTrackEnv(Settings(), track_seed=track_seed)
    obs, info = env.reset()
    actions = []
    for _ in range(2000):
        left, far = obs[8], obs[16]
        steer = -1 if left > 0.03 else (1 if left < -0.03 else 0)
        gas = 1 if obs[0] * 50 < 28 - 10 * abs(far) else 0
        a = ACTIONS.index((steer, gas))
        actions.append(a)
        obs, r, term, trunc, info = env.step(a)
        if term or trunc:
            break
    assert info["finished"]
    return actions, info["race_time_s"]


def test_demo_laps_replay_the_best_run_and_never_count_as_the_bots_own(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    actions, lap_time = scripted_lap()
    run_dir = tmp_path / "demo"
    run_dir.mkdir()
    (run_dir / "best_run.json").write_text(json.dumps({
        "episode": 0, "finished": True, "race_time_s": lap_time, "progress": 1.0,
        "steps": len(actions), "eval": False, "actions": actions, "path": []}))
    run = train.train(train.parse_args([
        "--env", "sim", "--quick", "--episodes", "7", "--run-name", "demo", "--track", "1",
        "--algo", "m_iqn", "--set", "demo_every=2", "--set", "sil_weight=1.0", "--set", "eval_every=5"]))
    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    demos = [r for r in rows if r.get("demo")]
    assert [r["episode"] for r in demos] == [0, 2, 4]           # 1 in 2 practice runs; never an exam (5)
    for r in demos:                                              # pressing the same buttons...
        assert r["finished"] and r["race_time_s"] == pytest.approx(lap_time)   # ...gives the same lap
        assert not r["eval"] and "start_m" not in r
        assert not is_full_finish(r)                             # a replay is not the bot's own lap
    # A replay never becomes the lesson (only the bot's own laps do), so agreement is only
    # logged once an own lap has finished.
    assert all(0.0 <= r["demo_agree"] <= 1.0 for r in rows if "demo_agree" in r)
    assert not any(r.get("lesson") for r in demos)
    status = json.loads((run / "status.json").read_text())
    own = [r["race_time_s"] for r in rows if is_full_finish(r)]
    assert status["best_full_time_s"] == (min(own) if own else None)   # only the bot's own laps count
    # A restart with only --resume keeps self-imitation on.
    again = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "demo",
                                          "--track", "1", "--resume", str(run / "last.pt")]))
    cfg = json.loads((again / "status.json").read_text())["config"]
    assert cfg["demo_every"] == 2 and cfg["sil_weight"] == 1.0


def test_is_full_finish_skips_demo_laps():
    assert is_full_finish({"finished": True})
    assert not is_full_finish({"finished": True, "demo": True})
    assert not is_full_finish({"finished": True, "start_m": 600.0})
