# section_search.py: the button changes it tries, how it scores a try, and that a try played
# from a saved moment in the (fake) game is scored at the judge point.
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import envs.tm_env as tm_env                                   # noqa: E402
from config import ACTIONS_PRO, Settings                        # noqa: E402
from section_search import (Searcher, crossing_time, decode, encode, mutate,   # noqa: E402
                            predicted_finish)
from tests.test_tm_env_fakegame import game  # noqa: E402,F401  (the fake-game fixture)


def test_button_numbers_match_the_12_button_list():
    for i, (steer, gas, brake) in enumerate(ACTIONS_PRO):
        assert decode(i) == (steer, gas, brake)
        assert encode(steer, gas, brake) == i


def test_every_change_keeps_length_and_valid_buttons_and_usually_differs():
    rng = random.Random(0)
    base = [1] * 10 + [0] * 5 + [2] * 5 + [1] * 10
    changed = 0
    for _ in range(500):
        w = mutate(base, rng)
        assert len(w) == len(base)
        assert all(0 <= b < 12 for b in w)
        changed += w != base
    assert changed > 400                        # a few changes can land back on the same buttons


def test_mutate_never_changes_its_input():
    base = [1, 1, 0, 0, 2, 2]
    keep = list(base)
    mutate(base, random.Random(3))
    assert base == keep


def test_crossing_time_interpolates_between_steps():
    # 10 steps done when at 100 m, 11 steps at 110 m: 105 m was passed half way -> 10.5 steps
    assert crossing_time(10, 100.0, 110.0, 105.0) == pytest.approx(0.525)
    assert crossing_time(10, 100.0, 100.0, 105.0) == pytest.approx(0.5)     # no progress: no crash


def test_more_speed_at_the_judge_point_predicts_a_sooner_finish():
    assert predicted_finish(11.60, 368.0, 368.0, 0.02) == pytest.approx(11.60)
    assert predicted_finish(11.60, 378.0, 368.0, 0.02) == pytest.approx(11.40)  # +10 km/h = 0.2 s
    assert predicted_finish(11.50, 358.0, 368.0, 0.02) == pytest.approx(11.70)


def test_a_try_from_a_saved_moment_is_scored_at_the_judge_point(game):  # noqa: F811
    g, line = game
    s = Settings(time_limit_s=30)
    env = tm_env.TrackmaniaEnv(s, line_path=str(line), port=g.port)
    env.reset()
    for _ in range(5):
        env.step(1)                                             # straight + gas
    snap = env.snapshot()
    brain = lambda obs: 1                                       # noqa: E731  (always gas)
    sr = Searcher(env, brain, snap, judge_m=50.0, line_len=env.line.length, ref_kmh=0.0, speed_weight=0.0)
    gas = sr.drive([1] * 5)
    coast = sr.drive([4] * 5)                                   # coasting first: later at 50 m
    assert gas["t_judge"] < coast["t_judge"]
    assert gas["t_judge"] > 5 * 0.05                            # the clock goes on from the saved moment
    full = sr.drive([1] * 5, to_finish=True, record=True)
    assert full["finish_s"] > gas["t_judge"]
    assert full["buttons"][:5] == [1] * 5 and len(full["buttons"]) > 5
    assert sr.evals == 3
    env.close()


def test_a_try_that_leaves_the_base_path_is_thrown_out(game):  # noqa: F811
    # Real case (2026-12-14): ramp windows that flew the car 40-68 m off the side of the course
    # still passed the 99% judge point early (progress is measured along the line) -> fake gains.
    g, line = game
    g.steer_drift = 0.05                    # metres sideways per 10 ms tick while "left" is held
    env = tm_env.TrackmaniaEnv(Settings(time_limit_s=30), line_path=str(line), port=g.port)
    env.reset()
    for _ in range(5):
        env.step(1)
    snap = env.snapshot()
    sr = Searcher(env, lambda obs: 1, snap, judge_m=60.0, line_len=env.line.length,
                  ref_kmh=0.0, speed_weight=0.0, max_dev=3.0)
    assert sr.drive([1] * 5, to_finish=True, record_path=True) is not None    # the base: straight
    assert sr.ref_path is not None
    assert sr.drive([1] * 5) is not None                       # the same path: kept
    assert sr.drive([0] * 20) is None                          # left+gas 1 s = 5 m off the path: out
    assert sr.drive([0] * 4) is not None                       # 1 m off: still on the path, kept
    env.close()


def test_judging_at_the_finish_scores_the_real_finish_time(game):  # noqa: F811
    g, line = game
    env = tm_env.TrackmaniaEnv(Settings(time_limit_s=30), line_path=str(line), port=g.port)
    env.reset()
    for _ in range(5):
        env.step(1)
    snap = env.snapshot()
    sr = Searcher(env, lambda obs: 1, snap, judge_m=None, line_len=env.line.length,
                  ref_kmh=0.0, speed_weight=0.02)
    r = sr.drive([1] * 5)
    assert r["score"] == r["finish_s"] == r["t_judge"]
    slow = sr.drive([4] * 5)                                    # coast first: finishes later
    assert slow["score"] > r["score"]
    env.close()
