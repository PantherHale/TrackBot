"""readiness.py: when is it worth restarting the trainer? The decisions (plain functions), not the
Windows calls. Background: on 2026-12-10 a busy PC (22:13) and a closed laptop lid (01:10) each made
the trainer fail until the minder had used up its restarts."""
import os
import sys
import time

import pytest

import readiness
from readiness import Look


def test_a_closed_lid_is_waited_out_and_named():
    ok, why = readiness.verdict(Look("frozen", display_on=False, lid_open=False))
    assert not ok and "lid is closed" in why


def test_a_dark_display_is_waited_out_and_named():
    ok, why = readiness.verdict(Look("frozen", display_on=False, lid_open=True))
    assert not ok and "display is off" in why


def test_a_frozen_picture_with_the_screen_on_is_waited_out_too():
    ok, why = readiness.verdict(Look("frozen", display_on=True, lid_open=True))
    assert not ok and "not changing" in why


def test_a_game_that_is_not_open_is_waited_for():
    ok, why = readiness.verdict(Look("gone"))
    assert not ok and "not open" in why


def test_a_busy_pc_is_waited_out_but_a_calm_one_is_not():
    assert readiness.verdict(Look("drawing", others_cores=readiness.CALM_CORES + 0.1))[0] is False
    assert readiness.verdict(Look("drawing", others_cores=readiness.CALM_CORES - 0.1))[0] is True


def test_you_being_away_allows_more_load():
    load = (readiness.CALM_CORES + readiness.AWAY_CORES) / 2        # too busy while you are there...
    assert readiness.verdict(Look("drawing", others_cores=load, idle_s=60))[0] is False
    assert readiness.verdict(Look("drawing", others_cores=load, idle_s=readiness.AWAY_S))[0] is True
    assert readiness.verdict(Look("drawing", others_cores=readiness.AWAY_CORES,
                                  idle_s=readiness.AWAY_S))[0] is False       # ...but not unlimited


def test_a_failed_check_never_blocks_training():
    assert readiness.verdict(Look("unknown"))[0] is True


def test_calm_must_be_unbroken():
    s = readiness.CalmStreak(300)
    assert not s.update(True, 120) and not s.update(True, 120)       # 240 s so far
    assert not s.update(False, 20)                                   # one busy look: back to zero
    assert not s.update(True, 120) and not s.update(True, 120)
    assert s.update(True, 120)                                       # 360 s in a row


def test_a_closed_lid_gets_much_more_patience_than_a_frozen_picture():
    lid = readiness.frozen_patience_s(Look("frozen", display_on=False, lid_open=False))
    dark = readiness.frozen_patience_s(Look("frozen", display_on=False))
    still = readiness.frozen_patience_s(Look("frozen", display_on=True, lid_open=True))
    unknown = readiness.frozen_patience_s(Look("frozen"))            # nothing known about the screen
    assert lid == dark == readiness.FROZEN_PATIENCE_DISPLAY_OFF_S
    assert still == unknown == readiness.FROZEN_PATIENCE_DISPLAY_ON_S
    assert lid > still


def test_the_check_itself_failing_gives_unknown_not_a_crash(monkeypatch):
    import gamewin

    def boom():
        raise RuntimeError("the check broke")
    monkeypatch.setattr(gamewin, "idle_seconds", boom)
    assert readiness.look().game == "unknown"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows measurements")
def test_the_windows_cpu_numbers_are_sane():
    import winprobe
    me = os.getpid()
    before = winprobe.process_cpu_s(me)
    t = time.perf_counter()
    while time.perf_counter() - t < 0.25:                            # burn a quarter second of CPU
        pass
    assert winprobe.process_cpu_s(me) - before >= 0.15
    assert winprobe.system_busy_s() > 0
    assert winprobe.others_cores(me, 0.3) >= 0.0
    assert winprobe.process_cpu_s(0x7FFFFFF0) == 0.0                 # a process that doesn't exist
