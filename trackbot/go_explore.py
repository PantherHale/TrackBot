# go_explore.py — practise the hard parts: start some runs from saved points on the track.
#
# Idea from Go-Explore (Ecoffet et al., "First return, then explore", Nature 2021):
#   keep an ARCHIVE of places you have reached; FIRST RETURN to one of them (no wandering
#   on the way), THEN EXPLORE from there.
#
# For TrackBot a "place" (a cell) is a 50 m stretch of the track. For each cell we keep
# the FASTEST arrival seen so far:
#   * a snapshot of the game at that moment (to teleport back to it),
#   * the buttons pressed to get there, and the car's trail.
# Keeping the buttons means a run started from a saved point is still a REAL lap:
# saved buttons + new buttons, from the real start line. So its lap time is honest
# and replay_best.py can replay it.
#
# Which saved point to start from? Go-Explore's rule: points chosen less often are more
# likely, weight 1 / sqrt(1 + times chosen). So every part of the track gets practice.
#
# TrackBot's own twin: CAR-STATE CELLS (ge_modes setting). A cell can also say what the car
# was DOING there: "grip" (tyres holding), "slide" (2+ tyres skidding) or "air" (no tyre
# down). So the same 50 m stretch can hold up to 3 saved points: the fastest arrival while
# gripping, the fastest while sliding, the fastest while flying. Restarting from a "slide"
# point drops the bot straight into the middle of a drift, so it practises the hard part
# (catching and exiting a slide) many times, the way a driver repeats one tricky corner.
#
# AIMED AT THE HARD PART (ge_fail_focus setting, 0 = off): the trainer tells the archive where
# each full lap from the start line ended (note_lap). A saved point is then picked
# (1 + ge_fail_focus x failure rate ahead of it) times more often, where the failure rate
# ahead = the share of the last 100 full laps that failed within 300 m after the point. On A01
# that is the last jump and its landing. As the laps stop failing there, the aim fades.
# The 300 m is a setting (ge_fail_window_m): on A01 the jump is decided on the ramp, but a
# lap that leaves it a few degrees off fails where it comes down, 300-500 m later. Only a
# longer reach (500 m) puts the extra practice on the ramp, where the bot can still steer.

import math
import random
from collections import deque

MODES = ("grip", "slide", "air")


class GoExplore:
    LAPS_KEPT = 100          # the last 100 full laps decide where the hard part is...
    FAIL_WINDOW_M = 300.0    # ...and a point counts as "before it" up to 300 m ahead (default)

    def __init__(self, share, cell_m=50.0, finish_m=None, rng=None, fail_focus=0.0,
                 fail_window_m=FAIL_WINDOW_M):
        self.share = share              # 0.5 = half of the practice runs start from a saved point
        self.cell_m = cell_m
        self.finish_m = finish_m        # no saved points in the last cell before the finish
        self.rng = rng or random.Random(0)
        self.cells = {}                 # (cell number, mode) -> {"snap", "steps", "actions", "path", "picks", "mode"}
        self.fail_focus = fail_focus
        self.fail_window_m = float(fail_window_m)
        self.laps = deque(maxlen=self.LAPS_KEPT)   # where recent full laps failed (None = finished)

    def offer(self, progress_m, steps, take_snapshot, actions, path, mode="grip"):
        """Called after every step. Saves a point if the car is in this cell, doing this
        (mode), for the first time, or got there in fewer steps than before.
        take_snapshot() is only called when needed. With mode always "grip" this is plain
        Go-Explore: one point per 50 m."""
        cell = int(progress_m // self.cell_m)
        if cell <= 0:                                           # nothing to gain at the start line
            return False
        if self.finish_m is not None and progress_m > self.finish_m - self.cell_m:
            return False
        key = (cell, mode)
        old = self.cells.get(key)
        if old is not None and steps >= old["steps"]:
            return False
        self.cells[key] = {"snap": take_snapshot(), "steps": steps, "actions": list(actions),
                           "path": list(path), "picks": old["picks"] if old else 0, "mode": mode}
        return True

    def count(self):
        """How many saved points of each kind, e.g. {"grip": 40, "slide": 22, "air": 3}."""
        out = dict.fromkeys(MODES, 0)
        for cell, mode in self.cells:
            out[mode] = out.get(mode, 0) + 1
        return out

    def note_lap(self, progress_m, finished):
        """A full lap from the start line ended: remember where it failed (or that it finished)."""
        self.laps.append(None if finished else float(progress_m))

    def failure_rate_ahead(self, position_m):
        """Share of the recent full laps that failed within fail_window_m after position_m."""
        if not self.laps:
            return 0.0
        hits = sum(1 for m in self.laps
                   if m is not None and position_m < m <= position_m + self.fail_window_m)
        return hits / len(self.laps)

    def choose(self):
        """A saved point to start the next practice run from, or None for the normal start."""
        if not self.cells or self.rng.random() >= self.share:
            return None
        keys = list(self.cells)
        weights = [self._aim(k[0]) / math.sqrt(1 + self.cells[k]["picks"]) for k in keys]
        cell = self.rng.choices(keys, weights)[0]
        self.cells[cell]["picks"] += 1
        return self.cells[cell]

    def _aim(self, cell):
        """1 normally; more for a point just before the place where recent laps failed."""
        if self.fail_focus <= 0:
            return 1.0
        return 1.0 + self.fail_focus * self.failure_rate_ahead(cell * self.cell_m)
