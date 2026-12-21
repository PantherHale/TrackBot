# Every lap's row says how its big jump went and why the run ended, so a failed lap can be
# read from metrics.jsonl alone, with no heavy analysis next to the running game
# (walkthrough 10, Part F: on A01 the failed laps leave the ramp a few degrees off).
import math

import pytest

import envs.tm_env as tm_env
from config import Settings
from techniques import TechniqueMeter
from tests.test_tm_env_fakegame import game  # noqa: F401  (the fake-game fixture)


def drive(meter, n, **k):
    base = {"speed_kmh": 400.0, "wheels_down": 4, "tyres_sliding": 0, "steer": 0, "brake": 0,
            "progress_m": 0.0, "lateral_m": 0.0, "travel_deg": 0.0}
    for _ in range(n):
        meter.step(dict(base, **k))


def test_the_longest_flight_is_the_jump():
    m = TechniqueMeter()
    drive(m, 10, progress_m=1700.0)
    drive(m, 1, wheels_down=0, speed_kmh=438.0, travel_deg=-5.3, progress_m=1716.0)   # take-off
    drive(m, 29, wheels_down=0, speed_kmh=380.0, travel_deg=-5.0, progress_m=1850.0)  # flying
    drive(m, 1, progress_m=1970.0, lateral_m=-21.0)                                    # touch-down
    drive(m, 5, wheels_down=0, progress_m=2000.0)                                      # a short hop
    drive(m, 1, progress_m=2010.0, end="finish")
    s = m.summary()
    assert s["jump_s"] == pytest.approx(1.5)                    # 30 steps in the air
    assert (s["jump_kmh"], s["jump_deg"], s["jump_from_m"]) == (438.0, -5.3, 1716.0)
    assert (s["jump_to_m"], s["jump_lat_m"]) == (1970.0, -21.0)
    assert s["end"] == "finish"
    assert s["air_s"] == pytest.approx(1.75)                    # the old count is unchanged


def test_a_lap_that_ends_in_the_air_still_reports_its_jump():
    m = TechniqueMeter()
    drive(m, 5, progress_m=1700.0)
    drive(m, 40, wheels_down=0, speed_kmh=430.0, travel_deg=-10.0, progress_m=1725.0)
    drive(m, 1, wheels_down=0, progress_m=1725.0, end="fell")
    s = m.summary()
    assert s["jump_s"] == pytest.approx(2.05) and s["jump_deg"] == -10.0
    assert s["jump_to_m"] is None and s["jump_lat_m"] is None and s["end"] == "fell"


def test_the_row_says_where_and_how_fast_the_run_ended():
    # So every failed lap can be placed on the track from its row alone (map.json keeps
    # only the last 24 paths), and a finished lap shows how fast it crossed the line.
    m = TechniqueMeter()
    drive(m, 10, progress_m=2100.0, lateral_m=-9.5, speed_kmh=300.0)
    drive(m, 1, progress_m=2155.44, lateral_m=-11.26, speed_kmh=12.0, end="stuck")
    s = m.summary()
    assert (s["end"], s["end_m"], s["end_lat_m"], s["end_kmh"]) == ("stuck", 2155.4, -11.3, 12.0)
    m.reset()
    drive(m, 5)
    assert "end_m" not in m.summary()                           # still going: no end yet


def test_bumps_are_not_jumps_and_the_simulator_adds_nothing():
    m = TechniqueMeter()
    drive(m, 10)
    drive(m, 19, wheels_down=0)                                 # under 1 s in the air: a bump
    drive(m, 3)
    s = m.summary()
    assert "jump_s" not in s and "end" not in s                 # no jump, no end reason given
    m.reset()
    m.step({"speed_kmh": 100.0})                                # the simulator's few numbers
    assert "jump_s" not in m.summary()


def test_the_real_game_world_reports_direction_offset_and_why_it_ended(game):  # noqa: F811
    g, line = game
    s = Settings(time_limit_s=30)
    env = tm_env.TrackmaniaEnv(s, line_path=str(line), port=g.port)
    env.reset()
    for _ in range(20):
        obs, r, term, trunc, info = env.step(1)                 # straight + gas, along the line
    assert info["travel_deg"] == pytest.approx(0.0, abs=1e-6)
    assert info["lateral_m"] == pytest.approx(0.0, abs=1e-6)
    assert "end" not in info                                    # still going
    g.side_v = 5.0                                              # now it slides to the right too
    obs, r, term, trunc, info = env.step(1)
    assert info["travel_deg"] == pytest.approx(-math.degrees(math.atan2(5.0, g.v)), abs=1e-3)
    g.side_v = 0.0
    while not (term or trunc):
        obs, r, term, trunc, info = env.step(1)
    assert info["finished"] and info["end"] == "finish"

    env.reset()
    term = trunc = False
    while not (term or trunc):
        obs, r, term, trunc, info = env.step(4)                 # coast: never moves
    assert info["end"] == "stuck"

    s.time_limit_s = 1.0                                        # 20 steps: too short to finish
    env.reset()
    term = trunc = False
    while not (term or trunc):
        obs, r, term, trunc, info = env.step(1)
    assert trunc and info["end"] == "time"
    env.close()
