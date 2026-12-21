# Go-Explore aimed at the hard part. Saved points just BEFORE the place where recent full laps
# failed are picked more often, so the bot practises that part many more times (on A01: the
# last jump and its landing). Off by default (ge_fail_focus = 0): the old even spread.
import json
import random
from collections import Counter

import agent as agent_module
import go_explore
from config import ACTIONS, ALGO_KEYS, Settings
from go_explore import GoExplore


def archive(focus):
    ge = GoExplore(share=1.0, cell_m=50.0, finish_m=2200.0, rng=random.Random(0), fail_focus=focus)
    for m in range(60, 2150, 50):                    # a saved point every 50 m: 42 of them
        ge.offer(float(m), m // 5, lambda m=m: m, [], [])
    return ge


def share_near_the_end(ge, n=4000):
    """Share of starts from the last 6 saved points (1860 m and on)."""
    got = Counter(ge.choose()["snap"] >= 1850 for _ in range(n))
    return got[True] / n


def test_setting_exists_off_by_default():
    assert Settings().ge_fail_focus == 0.0
    assert "ge_fail_focus" in ALGO_KEYS              # kept across restarts


def test_off_keeps_the_even_spread_even_with_failures():
    ge = archive(0.0)
    for _ in range(40):
        ge.note_lap(2150.0, finished=False)
    assert 0.10 < share_near_the_end(ge) < 0.19       # 6 of 42 points: about 0.14


def test_focus_aims_the_starts_just_before_the_failures():
    ge = archive(8.0)
    for k in range(100):                             # 30 of the last 100 full laps failed at 2150 m
        ge.note_lap(2150.0 if k % 10 < 3 else 2200.0, finished=k % 10 >= 3)
    assert ge.failure_rate_ahead(1860.0) == 0.3      # 2150 m is within 300 m after it
    assert ge.failure_rate_ahead(1700.0) == 0.0      # ...but not after this one
    assert share_near_the_end(ge) > 0.22             # was about 0.14 with the even spread


def test_focus_fades_once_laps_stop_failing():
    ge = archive(8.0)
    for _ in range(100):
        ge.note_lap(2150.0, finished=False)
    for _ in range(GoExplore.LAPS_KEPT):             # then only finished laps
        ge.note_lap(2200.0, finished=True)
    assert ge.failure_rate_ahead(1860.0) == 0.0
    assert share_near_the_end(ge) < 0.19


def test_reach_is_a_setting_so_the_aim_can_cover_the_ramp():
    # A01: the jump is decided on the ramp (1550-1716 m) but laps fail where they come down,
    # 300-500 m further on. A longer reach puts the extra practice on the ramp too.
    assert Settings().ge_fail_window_m == 300.0      # default: the old reach
    assert "ge_fail_window_m" in ALGO_KEYS           # kept across restarts
    short = GoExplore(share=1.0, fail_focus=8.0)
    wide = GoExplore(share=1.0, fail_focus=8.0, fail_window_m=500.0)
    for ge in (short, wide):
        for _ in range(10):
            ge.note_lap(2050.0, finished=False)
    assert short.failure_rate_ahead(1600.0) == 0.0   # 450 m before the failures: out of reach
    assert wide.failure_rate_ahead(1600.0) == 1.0    # ...but in reach of the longer one
    assert wide.failure_rate_ahead(1500.0) == 0.0    # 550 m before: out of both


def scripted_driver(obs):
    left, far = obs[8], obs[16]
    steer = -1 if left > 0.03 else (1 if left < -0.03 else 0)
    gas = 1 if obs[0] * 50 < 28 - 10 * abs(far) else 0
    return ACTIONS.index((steer, gas))


def test_trainer_reports_only_full_laps(tmp_path, monkeypatch):
    import logger
    import train
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(agent_module.DQNAgent, "act", lambda self, obs, greedy=False: scripted_driver(obs))
    told = []
    real = go_explore.GoExplore.note_lap
    monkeypatch.setattr(go_explore.GoExplore, "note_lap",
                        lambda self, m, finished: (told.append((m, finished, self.fail_window_m)),
                                                   real(self, m, finished))[1])
    out = train.train(train.parse_args([
        "--env", "sim", "--quick", "--episodes", "6", "--run-name", "focus", "--track", "1",
        "--algo", "m_iqn", "--set", "go_explore=0.9", "--set", "ge_fail_focus=4",
        "--set", "ge_fail_window_m=450"]))
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    full = [r for r in rows if not r.get("start_m")]
    assert len(told) == len(full) and any(r.get("start_m") for r in rows)   # Go-Explore runs: not told
    assert [f for _, f, _ in told] == [r["finished"] for r in full]
    assert {w for _, _, w in told} == {450.0}        # the reach setting gets to the archive
