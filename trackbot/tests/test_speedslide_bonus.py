# The speedslide bonus (Settings.speedslide_bonus): a small extra reward for every step the
# car slides at the angle that GAINS speed, scored with Linesight's quality formula.
import pytest

import envs.tm_env as tm_env
from config import ALGO_KEYS, SETTING_INFO, Settings
from features import speedslide_quality, step_reward
from tests.test_tm_env_fakegame import game  # noqa: F401  (the fake-game fixture)

KMH = 1 / 3.6


def test_quality_is_zero_on_grip_and_one_at_the_perfect_slide():
    v = 400 * KMH                                   # at 400 km/h the limit is 60: 3 m/s sideways
    assert speedslide_quality(0.0, v) == 0.0
    assert speedslide_quality(3.0, v) == 0.0        # right at the limit: not yet a speedslide
    assert speedslide_quality(4.5, v) == pytest.approx(0.5)
    assert speedslide_quality(6.0, v) == pytest.approx(1.0)
    assert speedslide_quality(-6.0, v) == pytest.approx(1.0)     # either side
    assert speedslide_quality(9.0, v) == pytest.approx(2.0)


def test_the_limit_falls_with_speed():
    # limit 80 up to 100 km/h, 55 at 500 km/h: when fast, a perfect slide needs less sideways speed
    assert speedslide_quality(8.0, 50 * KMH) == pytest.approx(1.0)
    assert speedslide_quality(5.5, 500 * KMH) == pytest.approx(1.0)
    assert speedslide_quality(5.5, 600 * KMH) == pytest.approx(1.0)   # flat beyond 500


def car(v_side, kmh=400, wheels=(1, 1, 1, 1)):
    return {"v_side": v_side, "v_fwd": kmh * KMH, "wheels": list(wheels)}


def test_off_by_default_and_kept_across_restarts():
    s = Settings()
    assert s.speedslide_bonus == 0.0
    assert step_reward(4.0, s, car=car(6.0)) == step_reward(4.0, s)
    assert "speedslide_bonus" in ALGO_KEYS
    assert SETTING_INFO["speedslide_bonus"][0] == "Reward"


def test_bonus_peaks_at_the_perfect_slide_and_needs_all_four_tyres_down():
    s = Settings(speedslide_bonus=0.004)
    base = step_reward(4.0, s)
    assert step_reward(4.0, s, car=car(6.0)) - base == pytest.approx(0.004)    # quality 1
    assert step_reward(4.0, s, car=car(4.5)) - base == pytest.approx(0.002)    # quality 0.5
    assert step_reward(4.0, s, car=car(7.5)) - base == pytest.approx(0.002)    # quality 1.5: too much
    assert step_reward(4.0, s, car=car(9.0)) == pytest.approx(base)            # quality 2: nothing
    assert step_reward(4.0, s, car=car(0.5)) == pytest.approx(base)            # grip: nothing
    assert step_reward(4.0, s, car=car(6.0, wheels=(1, 1, 1, 0))) == pytest.approx(base)  # a tyre up
    assert step_reward(4.0, s, car=None) == base


def test_slide_speeds_are_in_the_cars_own_frame_even_on_a_ramp():
    import numpy as np
    up30 = np.radians(30)                           # nose 30 degrees up a ramp, along +z
    forward = (0.0, np.sin(up30), np.cos(up30))
    right = (1.0, 0.0, 0.0)
    v = 400 * KMH
    vel = tuple(v * f + 6.0 * r for f, r in zip(forward, right))   # 400 km/h up the ramp, 6 m/s sideways
    car = {"velocity": vel, "forward": forward, "right": right, "wheels_on_ground": [True] * 4}
    seen = tm_env.slide_speeds(car)
    assert seen["v_fwd"] == pytest.approx(v)       # not the flat-ground part (v x cos 30)
    assert seen["v_side"] == pytest.approx(6.0)
    assert seen["wheels"] == [1.0] * 4
    assert speedslide_quality(seen["v_side"], seen["v_fwd"]) == pytest.approx(1.0)


def test_the_meter_counts_good_speedslides():
    from techniques import TechniqueMeter
    meter = TechniqueMeter()
    base = {"speed_kmh": 400.0, "wheels_down": 4, "tyres_sliding": 0, "steer": 0, "brake": 0}
    for q in (0.0, 0.4, 0.5, 1.0, 1.5, 1.6, 3.0):    # 3 of these are between 0.5 and 1.5
        meter.step(dict(base, slide_q=q))
    meter.step(dict(base))                          # no quality reported (e.g. the simulator)
    assert meter.summary()["ss_quality_s"] == pytest.approx(3 * 0.05)


def test_the_real_game_world_reports_the_quality(game):  # noqa: F811
    g, line = game
    env = tm_env.TrackmaniaEnv(Settings(time_limit_s=30), line_path=str(line), port=g.port)
    obs, info = env.reset()
    assert info["slide_q"] == 0.0                   # standing still, no slide
    g.side_v = 7.0                                  # now the fake car slides sideways at 7 m/s
    for _ in range(20):
        obs, _, _, _, info = env.step(1)
    env.close()
    assert info["slide_q"] == pytest.approx(speedslide_quality(obs[1] * 10, obs[0] * 50), abs=1e-4)
    assert 0.5 < info["slide_q"] < 1.0              # 7 m/s sideways at ~100 km/h: about 0.75


def test_the_real_game_world_pays_the_bonus(game):  # noqa: F811
    g, line = game
    g.side_v = 7.0                                  # the fake car slides sideways at 7 m/s
    s = Settings(time_limit_s=30)
    env = tm_env.TrackmaniaEnv(s, line_path=str(line), port=g.port)
    laps = []
    for bonus in (0.0, 0.004):                      # the same lap twice: without, then with
        s.speedslide_bonus = bonus
        env.reset()
        rewards, seen = [], []
        for _ in range(60):
            obs, r, term, trunc, _ = env.step(1)
            rewards.append(r)
            seen.append(obs)
            if term or trunc:
                break
        laps.append((rewards, seen))
    env.close()
    (plain, _), (paid, seen) = laps
    n = min(len(plain), len(paid))
    extra = [paid[i] - plain[i] for i in range(n)]
    # obs[0] = forward speed / 50, obs[1] = sideways speed / 10 (features.py)
    want = [0.004 * max(0.0, 1 - abs(speedslide_quality(o[1] * 10, o[0] * 50) - 1)) for o in seen[:n]]
    assert sum(want) > 0.05                         # the slide really scored
    assert extra == pytest.approx(want, abs=1e-5)
