# Restarts should cost nothing: the diary (replay memory) and the tuned settings come back.
import json

import numpy as np

from config import ALGO_KEYS
from memory import ReplayMemory


def test_memory_saves_and_reloads_in_order(tmp_path):
    m = ReplayMemory(3, 2)
    for i in range(5):                                   # wraps around: keeps pages 2, 3, 4
        m.remember([i, i], i % 2, float(i), [i + 1, i + 1], i == 4, 0.99)
    m.save(tmp_path / "memory.npz")

    back = ReplayMemory(3, 2)
    assert back.load(tmp_path / "memory.npz") == 3
    assert back.rewards.tolist() == [2.0, 3.0, 4.0]      # oldest first
    assert back.states[0].tolist() == [2.0, 2.0] and back.next_states[2].tolist() == [5.0, 5.0]
    assert back.ended.tolist() == [0.0, 0.0, 1.0] and back.actions.tolist() == [0, 1, 0]
    back.remember([9, 9], 0, 9.0, [9, 9], False, 0.99)  # the next page replaces the OLDEST one
    assert sorted(back.rewards.tolist()) == [3.0, 4.0, 9.0]

    small = ReplayMemory(2, 2)                           # a smaller diary keeps the newest pages
    assert small.load(tmp_path / "memory.npz") == 2 and small.rewards.tolist() == [3.0, 4.0]
    other = ReplayMemory(3, 5)                           # another brain's diary: start empty
    assert other.load(tmp_path / "memory.npz") == 0 and len(other) == 0


def test_resume_brings_the_diary_back(tmp_path, monkeypatch, capsys):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    run = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "2", "--run-name", "d"]))
    with np.load(run / "memory.npz") as d:
        saved = d["rewards"].size
    assert saved > 0
    capsys.readouterr()
    train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "d",
                                  "--resume", str(run / "last.pt")]))
    assert f"Diary restored: {saved} moments" in capsys.readouterr().out


def test_tuned_settings_survive_a_restart(tmp_path, monkeypatch):
    import logger
    import train
    assert {"eps_end", "eval_every", "line_bonus", "lr"} <= set(ALGO_KEYS)
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    run = train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "k",
                                        "--set", "eps_end=0.02", "--set", "eval_every=4",
                                        "--set", "line_bonus=0.1", "--set", "lr=0.00005"]))
    # the minder restarts with --resume only: the brain file must carry the tuned values
    train.train(train.parse_args(["--env", "sim", "--quick", "--episodes", "1", "--run-name", "k",
                                  "--resume", str(run / "last.pt")]))
    cfg = json.loads((run / "status.json").read_text())["config"]
    assert (cfg["eps_end"], cfg["eval_every"], cfg["line_bonus"], cfg["lr"]) == (0.02, 4, 0.1, 5e-5)


def test_a_new_learning_rate_wins_over_the_saved_one(tmp_path):
    from agent import DQNAgent, IQNAgent
    for kind in (DQNAgent, IQNAgent):
        kind(4, 2, hidden=8, lr=1e-4).save(tmp_path / "b.pt")
        b = kind(4, 2, hidden=8, lr=5e-5)
        b.load(tmp_path / "b.pt")                         # the saved optimizer remembers 1e-4...
        assert [g["lr"] for g in b.optimizer.param_groups] == [5e-5] * len(b.optimizer.param_groups)
