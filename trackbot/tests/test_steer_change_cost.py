# The wiggle cost (Settings.steer_change_cost): every step where the steering key differs from
# the step before pays a small fee, so the bot stops flicking left-right for nothing.
import pytest

import envs.tm_env as tm_env
from config import ALGO_KEYS, SETTING_INFO, Settings
from tests.test_tm_env_fakegame import game  # noqa: F401  (the fake-game fixture)


def test_off_by_default_and_kept_across_restarts():
    assert Settings().steer_change_cost == 0.0
    assert "steer_change_cost" in ALGO_KEYS
    assert SETTING_INFO["steer_change_cost"][0] == "Reward"


def test_every_key_change_pays_once_and_holding_a_key_is_free(game):  # noqa: F811
    g, line = game
    s = Settings(time_limit_s=30)
    env = tm_env.TrackmaniaEnv(s, line_path=str(line), port=g.port)
    # 6 buttons: 0 left+gas, 1 gas, 2 right+gas. Keys: none, none, L, L, R, none -> 3 changes
    plan = [1, 1, 0, 0, 2, 1]
    laps = []
    for cost in (0.0, 0.01):                        # the same lap twice: without, then with
        s.steer_change_cost = cost
        env.reset()
        laps.append([env.step(a)[1] for a in plan])
    env.close()
    plain, paid = laps
    fee = [round(p - q, 6) for p, q in zip(plain, paid)]
    assert fee == pytest.approx([0.0, 0.0, 0.01, 0.0, 0.01, 0.01], abs=1e-5)
