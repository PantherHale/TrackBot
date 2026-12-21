# techniques.py — the TECHNIQUE MONITOR.
# Watches every 50 ms step of a lap and counts what the car did, the way a coach
# would: did it drift? did it speedslide? did it brake, fly, or hit a wall?
# train.py adds the totals to every lap's row in metrics.jsonl, so we can see WHEN
# the bot starts using a technique and whether its lap times drop when it does.
#
# What counts as what (one step = 0.05 s):
#   slide       2+ tyres skidding while the car is on the ground
#   drift       a slide while steering (the car swung sideways on purpose)
#   speedslide  a slide where the car GAINED speed, above 150 km/h, without the brake:
#               the Trackmania speedslide (a small slide angle that accelerates you)
#   brake       the brake button held
#   air         no tyre touching the ground
#   hit         lost 12+ km/h in one step without braking: almost always a wall
#   ss_quality  a speedslide by Linesight's quality score (between 0.5 and 1.5, 1 = perfect,
#               all 4 tyres down; features.speedslide_quality). Only the real game reports it.
#
# The lap's JUMP: its longest flight, if it lasted 1 s or more (A01's last jump: about 3.3 s).
#   jump_s       seconds in the air
#   jump_kmh     speed at take-off
#   jump_deg     direction of travel at take-off against the line (0 = along it, + = to its
#                left). On A01, laps that leave the ramp 4+ degrees off miss the platform.
#   jump_from_m  where it took off, metres along the line
#   jump_to_m    where it came down (None: the run ended in the air)
#   jump_lat_m   how far beside the line it came down (+ = left)
# And why the run ended (end): finish, fell, stuck or time. Only the real game reports these.
# With it: where (end_m along the line, end_lat_m beside it, + = left) and how fast (end_kmh):
# a failed lap can be placed on the track, and a finished one shows its speed over the line.

STEP_S = 0.05
SPEEDSLIDE_MIN_KMH = 150.0
HIT_DROP_KMH = 12.0
JUMP_MIN_STEPS = 20          # 1 s in the air: a jump, not a bump


def car_mode(info):
    """What the car is doing right now, in one word: "air", "slide" or "grip".
    Used by Go-Explore's car-state cells (go_explore.py)."""
    if info.get("wheels_down", 4) == 0:
        return "air"
    if info.get("tyres_sliding", 0) >= 2:
        return "slide"
    return "grip"


class TechniqueMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.n = {"slide": 0, "drift": 0, "speedslide": 0, "brake": 0, "air": 0, "ss_quality": 0}
        self.hits = 0
        self.top_kmh = 0.0
        self.prev_kmh = None
        self.flight = None           # the flight going on now
        self.jump = None             # the longest flight of the lap so far
        self.end = None              # why the run ended
        self.end_at = None           # ...and where: (metres along the line, metres beside it, km/h)

    def _flight_over(self):
        if self.jump is None or self.flight["steps"] > self.jump["steps"]:
            self.jump = self.flight
        self.flight = None

    def step(self, info):
        """Feed one step's info dict (from env.step)."""
        kmh = float(info["speed_kmh"])
        down = info.get("wheels_down", 4)
        braking = bool(info.get("brake", 0))
        slide = info.get("tyres_sliding", 0) >= 2 and down >= 3
        if slide:
            self.n["slide"] += 1
            if info.get("steer", 0) != 0:
                self.n["drift"] += 1
            if (self.prev_kmh is not None and kmh > self.prev_kmh and kmh >= SPEEDSLIDE_MIN_KMH
                    and not braking):
                self.n["speedslide"] += 1
        if 0.5 <= info.get("slide_q", 0.0) <= 1.5:
            self.n["ss_quality"] += 1
        if braking:
            self.n["brake"] += 1
        if down == 0:
            self.n["air"] += 1
            if self.flight is None:              # take-off: how fast, which way, from where
                self.flight = {"steps": 0, "kmh": kmh, "deg": info.get("travel_deg"),
                               "from_m": info.get("progress_m"), "to_m": None, "lat_m": None}
            self.flight["steps"] += 1
        elif self.flight is not None:            # touch-down: where, and how far off the line
            self.flight["to_m"] = info.get("progress_m")
            self.flight["lat_m"] = info.get("lateral_m")
            self._flight_over()
        if info.get("end"):
            self.end = info["end"]
            self.end_at = (info.get("progress_m"), info.get("lateral_m"), kmh)
            if self.flight is not None:          # it ended in the air
                self._flight_over()
        if self.prev_kmh is not None and not braking and self.prev_kmh - kmh >= HIT_DROP_KMH:
            self.hits += 1
        self.top_kmh = max(self.top_kmh, kmh)
        self.prev_kmh = kmh

    def summary(self):
        """Seconds spent in each technique this lap, plus wall hits and top speed."""
        out = {f"{k}_s": round(v * STEP_S, 2) for k, v in self.n.items()}
        out["hits"] = self.hits
        out["top_kmh"] = round(self.top_kmh, 1)
        r = lambda v, d=1: None if v is None else round(float(v), d)   # noqa: E731
        j = self.jump
        if j is not None and j["steps"] >= JUMP_MIN_STEPS and j["deg"] is not None:
            out.update(jump_s=round(j["steps"] * STEP_S, 2), jump_kmh=r(j["kmh"]),
                       jump_deg=r(j["deg"]), jump_from_m=r(j["from_m"]),
                       jump_to_m=r(j["to_m"]), jump_lat_m=r(j["lat_m"]))
        if self.end is not None:
            out["end"] = self.end
            m, lat, kmh = self.end_at
            out.update(end_m=r(m), end_lat_m=r(lat), end_kmh=r(kmh))
        return out
