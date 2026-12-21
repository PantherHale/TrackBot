# Tests for tools/lap_check.py: the clock check and the split times, on made-up laps.
import json

import numpy as np

from tools.lap_check import Line, clock_check, load_laps, load_line, split_times


def straight_lap(speed_kmh=360.0, steps=200, dt=0.05):
    """A car going straight along +x at a constant speed: (x, y, km/h) every step."""
    v = speed_kmh / 3.6
    return [(i * v * dt, 0.0, speed_kmh) for i in range(steps + 1)]


def test_an_honest_lap_has_ratio_one_and_hides_nothing():
    med, far, hidden = clock_check(straight_lap(), 0.05)
    assert abs(med - 1.0) < 1e-6 and far == 0 and hidden < 1e-6


def test_a_step_that_ran_twice_as_long_is_found():
    lap = straight_lap()
    v = 100.0                                          # 360 km/h = 100 m/s: 5 m per step
    lap = lap[:50] + [(x + 5.0, y, s) for x, y, s in lap[50:]]   # step 49->50 moved 10 m
    med, far, hidden = clock_check(lap, 0.05)
    assert far == 1
    assert abs(hidden - 0.05) < 1e-6                   # one extra step's worth of game time
    assert abs(med - 1.0) < 1e-6                       # the median doesn't see it: the mean does


def test_slow_laps_are_not_judged():
    assert clock_check(straight_lap(speed_kmh=36.0), 0.05) == (None, 0, 0.0)


def test_split_times_on_a_straight_line():
    line = Line([(0.0, 0.0), (1000.0, 0.0)])
    marks, secs, kmh = split_times(line, straight_lap(speed_kmh=360.0, steps=200), 0.05, 100.0)
    assert list(marks) == [100.0 * k for k in range(1, 10)]
    assert np.allclose(secs, 1.0)                      # 100 m at 100 m/s
    assert np.allclose(kmh, 360.0)


def test_a_backwards_wobble_does_not_count_twice():
    line = Line([(0.0, 0.0), (1000.0, 0.0)])
    lap = straight_lap(speed_kmh=360.0, steps=200)     # 5 m per step: the 100 m mark is point 20
    lap[21] = (85.0, 0.0, 360.0)                       # just past the mark, one point jumps back 20 m
    marks, secs, _ = split_times(line, lap, 0.05, 100.0)
    assert abs(secs[0] - 1.0) < 1e-6                   # the mark is passed once, at 1.0 s
    assert (secs > 0).all() and abs(secs.sum() - 9.0) < 1e-6


def test_the_line_file_is_flipped_when_the_map_is(tmp_path):
    raw = np.array([[0.0, 90.0, 688.0], [10.0, 90.0, 688.0], [20.0, 90.0, 688.0]])
    np.save(tmp_path / "line.npy", raw)
    line = load_line(tmp_path / "line.npy", (0.0, -688.0, 0))
    assert np.allclose(line.pts[:, 1], -688.0)         # map y = -z here
    line = load_line(tmp_path / "line.npy", (0.0, 688.0, 0))
    assert np.allclose(line.pts[:, 1], 688.0)


def test_load_laps_reads_best_keep_and_map(tmp_path):
    (tmp_path / "keep").mkdir()
    lap = {"finished": True, "race_time_s": 25.39, "step_ms": 50, "line": "x.npy", "path": straight_lap()}
    (tmp_path / "best_run.json").write_text(json.dumps(lap))
    (tmp_path / "keep" / "old.json").write_text(json.dumps({**lap, "race_time_s": 24.25}))
    (tmp_path / "keep" / "notes.json").write_text(json.dumps({"finished": True}))   # no path: skipped
    paths = [{"episode": 7, "finished": True, "eval": True, "race_time_s": 26.0, "dt": 0.15, "points": [[0, 0, 0]]},
             {"episode": 8, "finished": False, "eval": False, "race_time_s": 33.0, "dt": 0.15, "points": [[0, 0, 0]]}]
    (tmp_path / "map.json").write_text(json.dumps({"paths": paths}))
    names = [name for name, *_ in load_laps(tmp_path)]
    assert names == ["best_run 25.39", "old 24.25", "exam 7 26.0"]
