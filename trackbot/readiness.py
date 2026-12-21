# readiness.py — is it worth restarting the trainer right now?  (operations only, no learning code)
#
# Two outages on the night of 2026-12-10 each cost hours, and both were the kind you wait out:
#   * 22:13  the PC got busy (a game of Roblox, about 3 CPU cores): the game stalled for 30 s at a time,
#            the trainer died of TimeoutError 7 times and the minder used up its 6 restarts at 22:53;
#   * 01:10  the laptop lid was closed (display off): the game stopped drawing, and the bot's plugin only
#            answers while the game is drawing, so every restart failed to connect.
# Restarting into either only fails again. So before a restart the minder asks `look()`:
#   "gone"     the game window is not open                 -> wait (a person has to open it)
#   "frozen"   the picture of the game is not changing     -> wait (lid closed, display off, game stuck)
#   "drawing"  the game is drawing; the CPU used by every other program is measured too
#   "unknown"  the check itself failed                     -> never block training because of that
# and `verdict()` says whether that is good enough. The decisions are plain functions so they can be
# tested; `look()` is the only part that touches Windows (through winprobe.py).

import time
from dataclasses import dataclass
from typing import Optional

CALM_CORES = 4.0                 # others may use this many CPU cores (this laptop has 12 logical ones)...
AWAY_CORES = 6.0                 # ...or this many when nobody has touched the PC for AWAY_S
AWAY_S = 20 * 60
CALM_FOR_S = 5 * 60              # the PC must stay calm this long, unbroken, before a restart
MIN_CHANGED_PIXELS = 20          # fewer changed pixels between two captures than this = frozen picture
FROZEN_PATIENCE_DISPLAY_ON_S = 20 * 60       # a frozen picture with the screen on: try anyway after this
FROZEN_PATIENCE_DISPLAY_OFF_S = 3 * 3600     # ...with the screen off or the lid closed: try after this


@dataclass
class Look:
    game: str                            # 'gone' | 'drawing' | 'frozen' | 'unknown'
    others_cores: float = 0.0            # CPU used by everything except the game (measured while drawing)
    idle_s: float = 0.0                  # seconds since the last key or mouse move
    seconds: float = 0.0                 # how long the look took
    display_on: Optional[bool] = None    # None = could not tell
    lid_open: Optional[bool] = None


def calm_limit(idle_s):
    """How many CPU cores the other programs may use before the PC counts as busy."""
    return AWAY_CORES if idle_s >= AWAY_S else CALM_CORES


def screen_is_off(look):
    return look.lid_open is False or look.display_on is False


def verdict(look):
    """(ok, why): is it worth restarting the trainer given what we saw?"""
    if look.game == "gone":
        return False, "the game window is not open (open it with 'TM for Bot')"
    if look.game == "frozen":
        if look.lid_open is False:
            return False, "the laptop lid is closed, so the screen is off and the game stops drawing"
        if look.display_on is False:
            return False, "the display is off, so the game stops drawing"
        return False, "the game's picture is not changing (the game may be stuck)"
    if look.game != "drawing":
        return True, "could not check the game, going ahead"
    limit = calm_limit(look.idle_s)
    if look.others_cores >= limit:
        return False, f"the PC is busy: other programs use {look.others_cores:.1f} CPU cores (limit {limit:.1f})"
    return True, f"the game is drawing and the PC is calm ({look.others_cores:.1f} cores used by others)"


def frozen_patience_s(look):
    """How long a frozen picture is waited out before one more try (it may be a false alarm: a still
    menu doesn't change either). A closed lid is waited out much longer: that is not a false alarm."""
    return FROZEN_PATIENCE_DISPLAY_OFF_S if screen_is_off(look) else FROZEN_PATIENCE_DISPLAY_ON_S


class CalmStreak:
    """Counts seconds of calm in a row; one busy look sends it back to zero."""

    def __init__(self, need_s):
        self.need_s = need_s
        self.have_s = 0.0

    def update(self, calm, seconds):
        self.have_s = self.have_s + seconds if calm else 0.0
        return self.have_s >= self.need_s


def look(sample_s=8.0):
    """One look at the game and the PC. Never raises: if the check itself fails, the game is 'unknown'.
    A minimized game is woken quietly first (behind your windows, no focus taken), the same way the
    minder wakes it for a restart, because a minimized window cannot show whether it is drawing."""
    t0 = time.time()
    idle = 0.0
    try:
        import gamewin
        import winprobe
        idle = gamewin.idle_seconds()
        hwnd, _ = gamewin.find()
        if hwnd is None:
            return Look("gone", idle_s=idle, seconds=time.time() - t0)
        display_on = lid_open = None
        try:
            power = winprobe.display_state()
            display_on = None if "display" not in power else power["display"] != 0     # dimmed = on
            lid_open = None if "lid" not in power else power["lid"] != 0
        except Exception:        # it only explains a frozen game; the check must not fail because of it
            pass
        if gamewin.is_minimized(hwnd):
            gamewin.wake_quietly(hwnd)
            time.sleep(2.0)
        if winprobe.picture_changes(hwnd) < MIN_CHANGED_PIXELS:
            return Look("frozen", 0.0, idle, time.time() - t0, display_on, lid_open)
        others = winprobe.others_cores(winprobe.window_pid(hwnd), sample_s)
        return Look("drawing", others, idle, time.time() - t0, display_on, lid_open)
    except Exception:            # noqa: BLE001 - see the docstring: the gate may delay, never block
        return Look("unknown", idle_s=idle, seconds=time.time() - t0)
