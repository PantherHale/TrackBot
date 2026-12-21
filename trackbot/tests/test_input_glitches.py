# The glitch check: the game's own record of the buttons (get_inputs) is compared, tick by
# tick, with what the bot pressed. Measured 2026-12-10 in the real game: when it falls behind
# its real-time schedule it drops held buttons for 1-3 ticks, e.g. "7.60-8.34 press up" then
# "8.35-8.80 press up" where the bot held the gas the whole time.
from envs.tm_env import count_glitches
from tools.fake_tm_server import inputs_text

RIGHT_GAS, GAS, NOTHING = (False, True, True, False), (False, False, True, False), (False,) * 4


def steps():
    """10 steps of 50 ms: right + gas, gas, gas, nothing, then gas (the real game's first lines)."""
    return [RIGHT_GAS, GAS, GAS, NOTHING] + [GAS] * 6


def test_a_clean_record_counts_zero():
    record = "0.00-0.05 press right\n0.00-0.15 press up\n0.20-0.50 press up"
    assert count_glitches(record, steps()) == 0


def test_a_button_still_held_at_the_end_has_no_end_time():
    assert count_glitches("0.00-0.05 press right\n0.00-0.15 press up\n0.20 press up", steps()) == 0


def test_one_dropped_tick_of_gas_is_one_glitch():
    record = "0.00-0.05 press right\n0.00-0.15 press up\n0.20-0.34 press up\n0.35-0.50 press up"
    assert count_glitches(record, steps()) == 1


def test_a_lost_step_is_five_glitch_ticks():
    # the "5.00 s" glitch seen in the game: a whole 50 ms step without the gas
    record = "0.00-0.05 press right\n0.00-0.15 press up\n0.20-0.25 press up\n0.30-0.50 press up"
    assert count_glitches(record, steps()) == 5


def test_an_extra_press_is_a_glitch_too():
    record = "0.00-0.05 press right\n0.00-0.50 press up"            # gas never released at 0.15
    assert count_glitches(record, steps()) == 5


def test_other_lines_are_ignored_and_the_last_step_is_not_checked():
    record = "# a comment\n0.00-0.05 press right\n0.00-0.15 press up\n0.20-0.45 press up\n0.10 steer 6000"
    assert count_glitches(record, steps()) == 0                     # 0.45-0.50 is the last step
    assert count_glitches("", [GAS]) == 0                           # one step: nothing to check


def test_the_fake_games_record_reads_back_clean():
    ticks = [(t, keys) for k, keys in enumerate(steps()) for t in range(k * 50, k * 50 + 50, 10)]
    assert inputs_text(ticks).splitlines()[:2] == ["0.00-0.05 press right", "0.00-0.15 press up"]
    assert count_glitches(inputs_text(ticks), steps()) == 0
