"""overnight.py decisions: respect the user's Stop, restart after crashes, never loop forever."""
import json
import types

import overnight
import readiness


def make_minder(tmp_path, monkeypatch, state, max_restarts=3, crash_every_time=True):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    (run / "status.json").write_text(json.dumps({"state": state, "updated": "2000-01-01T00:00:00"}))
    monkeypatch.setattr(overnight, "RUNS", tmp_path / "runs")
    a = types.SimpleNamespace(run="r", until="23:59", pid=None, time_limit=None, restart_now=False,
                              max_restarts=max_restarts, no_video=True)
    m = overnight.Minder(a)
    m.minutes_left = lambda: 120
    m.trainer_running = lambda pid: False
    calls = {"launch": 0, "finish": None}

    def fake_launch(minutes):
        calls["launch"] += 1
        if not crash_every_time:   # pretend the restarted trainer ran to the end
            (run / "status.json").write_text(json.dumps({"state": "done", "updated": "2999-01-01T00:00:00"}))
            m.minutes_left = lambda: 5
        return types.SimpleNamespace(pid=None)

    m.launch = fake_launch
    m.finish = lambda user_stopped: calls.__setitem__("finish", user_stopped)
    monkeypatch.setattr(overnight.time, "sleep", lambda s: None)
    return m, calls


def test_line_bonus_pays_per_metre_not_per_step():
    from config import Settings
    from features import step_reward
    s = Settings()
    on, off = step_reward(4.0, s, lateral=0.0), step_reward(4.0, s, lateral=10.0)
    assert off == step_reward(4.0, s)                    # far off the line: no change
    assert on > off and on - off <= 0.2 * 0.01 * 4.0 + 1e-9   # at most +20 % of the progress reward
    assert step_reward(0.0, s, lateral=0.0) == step_reward(0.0, s, lateral=10.0)  # standing still: no bonus


def test_brake_cost_only_when_braking_and_only_when_on():
    from config import ALGO_KEYS, Settings
    from features import step_reward
    s = Settings()
    assert step_reward(4.0, s, brake=1) == step_reward(4.0, s)           # off by default
    s.brake_cost = 0.002
    assert abs(step_reward(4.0, s, brake=1) - (step_reward(4.0, s) - 0.002)) < 1e-12
    assert step_reward(4.0, s, brake=0) == step_reward(4.0, s)           # no brake, no cost
    assert "brake_cost" in ALGO_KEYS and "time_cost" in ALGO_KEYS        # kept across restarts


def test_full_laps_are_told_apart_from_go_explore_laps(tmp_path, monkeypatch):
    import logger
    monkeypatch.setattr(logger, "RUNS_DIR", tmp_path)
    log = logger.RunLogger("r", "tm", {}, {"track": []})
    base = {"total_steps": 1, "progress": 1.0, "finished": True, "steps": 10}
    log.episode(dict(base, episode=0, race_time_s=25.0), [])
    log.episode(dict(base, episode=1, race_time_s=24.0, start_m=1600.0), [])   # Go-Explore restart
    assert log.status["best_time_s"] == 24.0 and log.status["best_full_time_s"] == 25.0
    # an old run's status without the new number: worked out again from its laps
    st = json.loads((tmp_path / "r" / "status.json").read_text())
    st.pop("best_full_time_s")
    (tmp_path / "r" / "status.json").write_text(json.dumps(st))
    again = logger.RunLogger("r", "tm", {}, {"track": []}, resume_from=2)
    assert again.status["best_full_time_s"] == 25.0


def test_user_stop_is_respected(tmp_path, monkeypatch):
    m, calls = make_minder(tmp_path, monkeypatch, "stopped")
    m.run()
    assert calls == {"launch": 0, "finish": True}


def test_crash_is_resumed_once_then_done(tmp_path, monkeypatch):
    m, calls = make_minder(tmp_path, monkeypatch, "error", crash_every_time=False)
    m.run()
    assert calls == {"launch": 1, "finish": False}


def test_goals_stop_the_run_once_beaten(tmp_path, monkeypatch):
    m, calls = make_minder(tmp_path, monkeypatch, "training")
    m.goals = [23.9, 23.8]
    st = tmp_path / "runs" / "r" / "status.json"
    # a Go-Explore lap (an earlier run drove the first part) never counts toward a goal
    st.write_text(json.dumps({"state": "training", "best_time_s": 23.5, "best_full_time_s": None}))
    assert m.check_goals() is False and m.goals_left() == [23.9, 23.8]
    st.write_text(json.dumps({"state": "training", "best_time_s": 23.5, "best_full_time_s": 23.85}))
    assert m.check_goals() is False and m.goals_left() == [23.8]      # 23.9 beaten, 23.8 not yet
    stops = []
    m.stop_current_cleanly = lambda pid: stops.append(pid)
    m.trainer_running = lambda pid: True
    st.write_text(json.dumps({"state": "training", "best_time_s": 23.5, "best_full_time_s": 23.79}))
    m.run()
    assert stops == [None] and calls == {"launch": 0, "finish": False}
    assert m.goals_left() == []


def test_open_goal_keeps_training_past_the_end_time(tmp_path, monkeypatch):
    m, _ = make_minder(tmp_path, monkeypatch, "training")
    del m.minutes_left                                 # use the real one
    m.goals = [23.8]
    from datetime import datetime, timedelta
    m.until = datetime.now() + timedelta(minutes=5)
    assert m.minutes_left() > 23 * 60                  # pushed on by a day
    m.goals = []
    m.until = datetime.now() + timedelta(minutes=5)
    assert m.minutes_left() < 10                       # no goals: stops on time as before


def test_restarts_are_limited(tmp_path, monkeypatch):
    m, calls = make_minder(tmp_path, monkeypatch, "error", max_restarts=3)
    m.run()
    assert calls == {"launch": 3, "finish": False}


# ---- waiting out a busy PC or a closed lid instead of using up the restarts (readiness.py)
FROZEN_LID = readiness.Look("frozen", display_on=False, lid_open=False, seconds=2.0)
BUSY = readiness.Look("drawing", others_cores=9.9, seconds=8.0)
CALM = readiness.Look("drawing", others_cores=1.0, seconds=8.0)


def waiting_minder(tmp_path, monkeypatch, looks, max_restarts=1):
    """A minder whose trainer just crashed, that must pass the readiness check before it restarts.
    `looks` is what the PC looks like at each check (the last one repeats). Records how many checks
    had been made when each restart happened."""
    m, calls = make_minder(tmp_path, monkeypatch, "error", max_restarts=max_restarts)
    m.a.wait_ready = True
    night = iter([120] * 1000)                   # a wait that never ends fails the test instead of hanging it
    m.minutes_left = lambda: next(night, 5)
    calls["looks"] = 0
    calls["launched_after"] = []

    def fake_look():
        calls["looks"] += 1
        return looks[min(calls["looks"], len(looks)) - 1]
    m.look = fake_look
    first_launch = m.launch

    def launch(minutes):
        calls["launched_after"].append(calls["looks"])
        return first_launch(minutes)
    m.launch = launch
    return m, calls


def test_a_restart_waits_for_a_drawing_game_and_a_calm_pc(tmp_path, monkeypatch):
    m, calls = waiting_minder(tmp_path, monkeypatch, [FROZEN_LID] * 40 + [BUSY] * 10 + [CALM] * 100)
    m.run()
    need = int(readiness.CALM_FOR_S // (CALM.seconds + m.POLL_DRAWING_S)) + 1     # calm looks in a row
    assert calls["launched_after"] == [50 + need]            # not while frozen, not while busy
    assert calls["finish"] is False


def test_nothing_is_started_while_the_lid_is_closed_when_the_night_ends(tmp_path, monkeypatch):
    m, calls = waiting_minder(tmp_path, monkeypatch, [FROZEN_LID])
    left = iter([120] * 30)                                  # 30 looks later the night is over
    m.minutes_left = lambda: next(left, 5)
    m.run()
    assert calls["launched_after"] == [] and calls["launch"] == 0 and calls["looks"] >= 20
    assert calls["finish"] is False
    log = (tmp_path / "runs" / "r" / "overnight.log").read_text(encoding="utf-8")
    assert "lid is closed" in log and "Waiting before restarting" in log


def test_a_healthy_pc_restarts_at_once(tmp_path, monkeypatch):
    """No trouble seen = no waiting: a crash on a calm PC with a drawing game is restarted straight away."""
    m, calls = waiting_minder(tmp_path, monkeypatch, [CALM])
    m.run()
    assert calls["launched_after"] == [1]


def test_one_busy_look_in_the_middle_restarts_the_calm_count(tmp_path, monkeypatch):
    need = int(readiness.CALM_FOR_S // (CALM.seconds + overnight.Minder.POLL_DRAWING_S)) + 1
    # trouble first (so a calm stretch is demanded), almost enough calm, a spike, then calm again
    looks = [BUSY] + [CALM] * (need - 1) + [BUSY] + [CALM] * 100
    m, calls = waiting_minder(tmp_path, monkeypatch, looks)
    m.run()
    assert calls["launched_after"] == [2 * need + 1]         # the whole count started again after the spike


def test_pressing_stop_while_waiting_is_respected(tmp_path, monkeypatch):
    m, calls = waiting_minder(tmp_path, monkeypatch, [FROZEN_LID])
    stop = tmp_path / "runs" / "r" / "STOP"
    real_look = m.look

    def look_then_stop():
        out = real_look()
        if calls["looks"] == 3:
            stop.write_text("")                              # the dashboard's Stop button
        return out
    m.look = look_then_stop
    m.run()
    assert calls["launched_after"] == [] and calls["finish"] is True


def test_a_frozen_picture_gets_one_more_try_after_the_patience(tmp_path, monkeypatch):
    still = readiness.Look("frozen", display_on=True, lid_open=True, seconds=2.0)
    monkeypatch.setattr(readiness, "FROZEN_PATIENCE_DISPLAY_ON_S", 100.0)
    m, calls = waiting_minder(tmp_path, monkeypatch, [still])
    m.run()
    step = still.seconds + m.POLL_WAITING_S
    assert calls["launched_after"] == [int(100 // step) + 1]  # tried anyway, once the patience ran out


def test_a_closed_lid_is_not_tried_anyway_within_the_patience_of_a_frozen_picture(tmp_path, monkeypatch):
    monkeypatch.setattr(readiness, "FROZEN_PATIENCE_DISPLAY_ON_S", 100.0)     # short for a still picture...
    m, calls = waiting_minder(tmp_path, monkeypatch, [FROZEN_LID])           # ...but this is a closed lid
    left = iter([120] * 200)
    m.minutes_left = lambda: next(left, 5)
    m.run()
    assert calls["launched_after"] == []                     # 200 looks (about 1.8 h) and still waiting


def test_a_failed_check_restarts_straight_away(tmp_path, monkeypatch):
    m, calls = waiting_minder(tmp_path, monkeypatch, [readiness.Look("unknown")])
    m.run()
    assert calls["launched_after"] == [1]


def test_a_planned_restart_does_not_wait(tmp_path, monkeypatch):
    """--restart-now (new settings, the game is fine) restarts at once, as it always did."""
    m, calls = waiting_minder(tmp_path, monkeypatch, [FROZEN_LID], max_restarts=1)
    m.a.restart_now = True
    running = iter([True])                                   # the trainer is running only at the first look
    m.trainer_running = lambda pid: next(running, False)
    m.stop_current_cleanly = lambda pid: None
    m.run()
    assert calls["launched_after"] == [0]
