# config.py — every setting of the bot in ONE place.
# If you want to change how the bot learns, this is the file to open.
# The numbers come from the system plan (system_plan.html, "Brain and
# learning settings, tuned for your laptop").

from dataclasses import dataclass, asdict


# The 6 buttons the bot can press, 20 times a second.
#             (steer, gas)   steer: -1 = left, 0 = straight, +1 = right
ACTIONS = [
    (-1, 1),  # 0: left  + gas
    (0, 1),   # 1: straight + gas
    (1, 1),   # 2: right + gas
    (-1, 0),  # 3: left, no gas
    (0, 0),   # 4: nothing (coast)
    (1, 0),   # 5: right, no gas
]
N_ACTIONS = len(ACTIONS)   # 6
N_INPUTS = 26              # the 26 numbers the bot "sees" (see features.py)

# Technique mode (Settings.techniques = True): 12 buttons = the 6 above with no brake,
# plus the same 6 WITH the brake held.        (steer, gas, brake)
# In Trackmania, braking while turning breaks the back tyres loose: the drift humans use
# to swing the car round tight corners. Gas + brake together drifts while keeping power.
ACTIONS_PRO = [(s, g, 0) for s, g in ACTIONS] + [
    (-1, 1, 1),  # 6:  left + gas + brake   (power drift left)
    (0, 1, 1),   # 7:  gas + brake
    (1, 1, 1),   # 8:  right + gas + brake  (power drift right)
    (-1, 0, 1),  # 9:  left + brake         (brake drift left)
    (0, 0, 1),   # 10: brake
    (1, 0, 1),   # 11: right + brake        (brake drift right)
]
# ...and 5 more numbers to see with: was the brake held + is each of the 4 tyres sliding.
N_INPUTS_PRO = N_INPUTS + 5    # 31
BUTTON_NAMES = ["left + gas", "gas", "right + gas", "left", "coast", "right",
                "left + gas + brake", "gas + brake", "right + gas + brake",
                "left + brake", "brake", "right + brake"]


# 3D vision (Settings.vision3d = True): 17 more numbers, added at the very END (features.py):
# the road's height 10-60 m ahead (6), 3 far points of the line 100-250 m ahead (6) and their
# heights (3), the car's height above the road here (1), and how far round the lap it is (1).
N_VISION3D = 17


def actions_for(settings):
    """The button list a world uses: 12 with technique mode on, the classic 6 otherwise."""
    return ACTIONS_PRO if getattr(settings, "techniques", False) else ACTIONS


def shape_for(settings):
    """(numbers the brain sees, buttons it can press) for these settings."""
    tech = getattr(settings, "techniques", False)
    n_in = (N_INPUTS_PRO if tech else N_INPUTS) + (N_VISION3D if getattr(settings, "vision3d", False) else 0)
    return n_in, (len(ACTIONS_PRO) if tech else N_ACTIONS)


def flags_for_shape(n_inputs, n_actions):
    """The other way round: (techniques, vision3d) of a saved brain with this shape."""
    tech = n_actions == len(ACTIONS_PRO)
    return tech, n_inputs == (N_INPUTS_PRO if tech else N_INPUTS) + N_VISION3D


@dataclass
class Settings:
    # ---- the brain (agent.py) ----
    algorithm: str = "double_dqn_nstep"  # a preset from ALGORITHMS below (sets the 3 switches)
    dueling: bool = False          # split the brain's last layer: "how good is this moment" + "how much better is each button"
    hidden: int = 256              # width of the brain's layers (live brain: 48 inputs -> 256 -> 2 residual blocks -> 12 buttons, ~1.35M params)
    lr: float = 1e-4               # learning rate: how big each dial turn is
    gamma: float = 0.99            # how much the future matters (~5 s ahead)
    n_step: int = 3                # look 3 moments ahead before guessing
    double_dqn: bool = True        # the "two opinions" fix for over-optimism
    batch_size: int = 64           # diary pages reread per lesson
    memory_size: int = 200_000     # diary size (~3 hours of driving)
    learn_start: int = 5_000       # fill the diary a bit before learning
    learn_every: int = 1           # 1 lesson per game step
    async_learn: bool = False      # lessons in their own thread (learner.py): the game never waits for one
    target_every: int = 2_000      # refresh the frozen copy every N lessons
    eps_start: float = 1.0         # 100 % random buttons at the start
    eps_end: float = 0.05          # 5 % random at the end
    eps_decay_steps: int = 100_000 # how fast randomness shrinks

    # ---- the upgrade (IQNAgent in agent.py, go_explore.py) ----
    iqn: bool = False              # distributional brain: learns the range of outcomes, not just the average
    n_quantiles: int = 8           # IQN: luck levels sampled per lesson
    munchausen: bool = False       # add the brain's own opinion to every reward (M-IQN)
    m_alpha: float = 0.9           # Munchausen: how strongly
    m_tau: float = 0.03            # Munchausen: how sharp the brain's opinion is (smaller = sharper)
    reset_every: int = 0           # wipe the last layers every N lessons (0 = never)
    go_explore: float = 0.0        # share of practice runs that start from a saved point (0 = never)
    ge_cell_m: float = 50.0        # Go-Explore: one saved point per this many metres of track
    ge_modes: bool = False         # Go-Explore car-state cells: separate saved points for gripping / sliding / flying
    ge_fail_focus: float = 0.0     # Go-Explore aimed at where full laps fail: points up to 300 m before it picked (1 + this x failure rate) times more
    ge_fail_window_m: float = 300.0  # ...how far before a failure a point counts as "before it" (A01: 500 reaches back to the ramp)
    techniques: bool = False       # 12 buttons (adds the brake) + sees its tyres sliding: can learn drifts

    # ---- Brain v3 (agent.py: SimbaBody, IQNNet self-prediction) ----
    brain: str = "mlp"             # "mlp" = the classic 2-layer body, "simba" = SimBa residual body
    simba_blocks: int = 2          # SimBa: how many residual blocks
    spr_weight: float = 0.0        # self-prediction lesson weight (0 = off): predict what it will see next

    # ---- self-imitation (train.py demo laps, agent.py IQNAgent.learn) ----
    demo_every: int = 0            # 1 in N practice runs replays the best lap's buttons (0 = off)
    sil_weight: float = 0.0        # lesson: the best lap's buttons are worth AT LEAST what they earned
    margin_weight: float = 0.0     # lesson: in the best lap's own moments, its button must WIN (0 = off)
    demo_margin: float = 0.03      # ...by this much (button scores; typical gaps are ~0.007)

    # ---- the reward (features.py / envs) ----
    reward_per_metre: float = 0.01 # +0.01 for every metre gained along the line
    time_cost: float = 0.004       # -0.004 every step: "hurry up"
    finish_bonus: float = 1.0      # crossing the finish line
    stuck_penalty: float = 1.0     # no progress for 2 s: run ends, -1
    stuck_seconds: float = 2.0
    time_limit_s: float = 60.0     # run is cut short (truncated) after this
    line_bonus: float = 0.2        # a metre driven ON the racing line pays up to 20 % extra
    line_band_m: float = 4.0       # ... fading to 0 extra at 4 m off the line
    brake_cost: float = 0.0        # extra cost of every step with the brake held (0 = off)
    speedslide_bonus: float = 0.0  # extra reward per step of a speed-GAINING slide, all 4 tyres down (0 = off)
    steer_change_cost: float = 0.0  # cost of every step where the steering key differs from the step before (0 = off)

    # ---- what the bot sees ----
    lookahead_points: int = 6      # next 6 points of the racing line
    lookahead_spacing_m: float = 10.0  # ... 10 m apart (60 m ahead)
    vision3d: bool = False         # + road heights ahead, 3 far points (100-250 m), lap progress (17 more)

    # ---- logging ----
    eval_every: int = 10           # every 10 runs, one "exam" run with no randomness
    save_every: int = 25           # save the brain every 25 runs

    def as_dict(self):
        return asdict(self)


# ---- the algorithm menu ----------------------------------------------------
# Each algorithm = a combination of switches on the same DQN brain.
# Adding a new algorithm later (e.g. IQN) = a new entry here + its code in agent.py.
ALGORITHMS = {
    "dqn": {
        "name": "DQN",
        "about": "The original Deep Q-Network: one network picks AND scores the next move, 1 step ahead.",
        "switches": {"double_dqn": False, "dueling": False, "n_step": 1},
    },
    "double_dqn": {
        "name": "Double DQN",
        "about": "One network picks the next move, the frozen copy scores it. Less over-optimism.",
        "switches": {"double_dqn": True, "dueling": False, "n_step": 1},
    },
    "double_dqn_nstep": {
        "name": "Double DQN + 3-step",
        "about": "Default. Double DQN that adds up 3 real rewards before guessing: rewards travel back faster.",
        "switches": {"double_dqn": True, "dueling": False, "n_step": 3},
    },
    "dueling_double_dqn": {
        "name": "Dueling Double DQN + 3-step",
        "about": "Splits the brain into 'how good is this moment' and 'how much better is each button'. "
                 "Learns faster when many buttons are about equally good (long straights).",
        "switches": {"double_dqn": True, "dueling": True, "n_step": 3},
    },
    "iqn": {
        "name": "IQN + 3-step",
        "about": "Learns the whole range of outcomes per button (bad luck to good luck), not just the "
                 "average. Dueling head, Double target. What Linesight uses.",
        "switches": {"iqn": True, "munchausen": False, "double_dqn": True, "dueling": True, "n_step": 3},
    },
    "m_iqn": {
        "name": "Munchausen-IQN + 3-step",
        "about": "IQN that also adds its own opinion to every reward, so it commits to a line "
                 "instead of flip-flopping between near-equal buttons.",
        "switches": {"iqn": True, "munchausen": True, "dueling": True, "n_step": 3},
    },
    "m_iqn_reset_explore": {
        "name": "M-IQN + resets + Go-Explore",
        "about": "Munchausen-IQN, a reset of the last layers every 250k lessons, and half of the "
                 "practice runs started from saved points along the track.",
        "switches": {"iqn": True, "munchausen": True, "dueling": True, "n_step": 3,
                     "reset_every": 250_000, "go_explore": 0.5, "learn_every": 2},
    },
    "trackbot_v3": {
        "name": "TrackBot v3: SimBa M-IQN + self-prediction",
        "about": "Munchausen-IQN on a SimBa body (running input normalization, residual blocks, "
                 "LayerNorm) that also learns to predict what it will see 3 steps ahead. Brake "
                 "buttons and tyre sensing on, Go-Explore restarts by track stretch and car state.",
        "switches": {"iqn": True, "munchausen": True, "dueling": True, "n_step": 3,
                     "brain": "simba", "simba_blocks": 2, "spr_weight": 1.0,
                     "techniques": True, "go_explore": 0.5, "ge_modes": True,
                     "reset_every": 0, "learn_every": 2},
    },
}
# Settings that belong to the algorithm: saved inside every brain file, so a restarted run
# (overnight minder, dashboard "continue") keeps using the same algorithm. The last lines are
# the values tuned during a run (reward, randomness, exams): a crash restart must not undo them.
ALGO_KEYS = ("algorithm", "iqn", "n_quantiles", "munchausen", "m_alpha", "m_tau",
             "double_dqn", "n_step", "reset_every", "go_explore", "ge_cell_m", "learn_every",
             "techniques", "ge_modes", "brain", "simba_blocks", "spr_weight", "brake_cost", "time_cost",
             "eps_end", "eval_every", "line_bonus", "lr", "demo_every", "sil_weight",
             "margin_weight", "demo_margin", "async_learn", "ge_fail_focus", "speedslide_bonus",
             "ge_fail_window_m", "steer_change_cost")


def apply_algorithm(settings, key):
    """Set the switches of a named algorithm on a Settings object."""
    if key not in ALGORITHMS:
        raise ValueError(f"unknown algorithm '{key}'. Known: {', '.join(ALGORITHMS)}")
    settings.algorithm = key
    for k, v in ALGORITHMS[key]["switches"].items():
        setattr(settings, k, v)
    return settings


# Plain-English description + group of every setting, for the dashboard and for --set.
SETTING_INFO = {
    "algorithm": ("Brain", "Which learning algorithm (see the algorithm menu)"),
    "dueling": ("Brain", "Dueling network head (value + advantage)"),
    "hidden": ("Brain", "Neurons in each of the 2 hidden layers"),
    "lr": ("Learning", "Learning rate: size of each dial turn"),
    "gamma": ("Learning", "How much the future matters (0.99 ≈ 5 s ahead)"),
    "n_step": ("Learning", "Real rewards added up before guessing the rest"),
    "double_dqn": ("Learning", "Double DQN target (two opinions)"),
    "batch_size": ("Learning", "Diary pages reread per lesson"),
    "memory_size": ("Learning", "Diary size in steps"),
    "learn_start": ("Learning", "Steps of driving before the first lesson"),
    "learn_every": ("Learning", "Game steps per lesson"),
    "async_learn": ("Learning", "Lessons in their own thread, so the game never waits for one"),
    "target_every": ("Learning", "Lessons between refreshes of the frozen copy"),
    "iqn": ("Brain", "Distributional brain (IQN): learns the range of outcomes"),
    "n_quantiles": ("Learning", "IQN: luck levels sampled per lesson"),
    "munchausen": ("Learning", "Munchausen: add the brain's own opinion to every reward"),
    "m_alpha": ("Learning", "Munchausen: strength"),
    "m_tau": ("Learning", "Munchausen: sharpness of the brain's opinion"),
    "reset_every": ("Learning", "Wipe the last layers every N lessons (0 = never)"),
    "techniques": ("Brain", "Technique mode: brake buttons + tyre-slide sensing (12 buttons, 31 inputs)"),
    "go_explore": ("Exploration","Share of practice runs started from a saved point (0-1)"),
    "ge_cell_m": ("Exploration", "Metres of track per saved point"),
    "brain": ("Brain", "Body of the brain: mlp (classic) or simba (residual blocks + normalization)"),
    "simba_blocks": ("Brain", "SimBa: number of residual blocks"),
    "spr_weight": ("Learning", "Self-prediction: weight of the 'predict what I'll see next' lesson (0 = off)"),
    "ge_modes": ("Exploration","Car-state cells: separate saved points for gripping, sliding and flying"),
    "ge_fail_focus": ("Exploration", "Aim saved-point starts at where full laps fail (0 = even spread)"),
    "ge_fail_window_m": ("Exploration", "Aimed starts: metres before a failure that count as its lead-up"),
    "demo_every": ("Exploration", "1 in N practice runs replays the best lap's buttons (0 = off)"),
    "sil_weight": ("Learning", "Self-imitation: the best lap's buttons are worth at least what they earned (0 = off)"),
    "margin_weight": ("Learning", "Best-lap lesson: in the best lap's moments, its button must win (0 = off)"),
    "demo_margin": ("Learning", "Best-lap lesson: by how much the best lap's button must win"),
    "eps_start": ("Exploration", "Random-button chance at the start"),
    "eps_end": ("Exploration", "Random-button chance at the end"),
    "eps_decay_steps": ("Exploration", "Steps to shrink from start to end"),
    "reward_per_metre": ("Reward", "Reward for each metre of progress"),
    "time_cost": ("Reward", "Cost of every 50 ms step"),
    "brake_cost": ("Reward", "Extra cost of every step with the brake held (0 = off)"),
    "speedslide_bonus": ("Reward", "Extra reward per step of a speedslide (the slide angle that gains speed), "
                                   "scaled by how close to perfect it is (0 = off)"),
    "steer_change_cost": ("Reward", "Cost of every step where the steering key changes (left/none/right) against the step before: less wiggling (0 = off)"),
    "finish_bonus": ("Reward", "Bonus for crossing the finish"),
    "stuck_penalty": ("Reward", "Penalty when stuck (run ends)"),
    "stuck_seconds": ("Reward", "Seconds without progress = stuck"),
    "time_limit_s": ("Reward", "Seconds before a run is cut short"),
    "line_bonus": ("Reward", "Extra reward per metre when on the racing line (0.2 = +20 %)"),
    "line_band_m": ("Reward", "Metres off the racing line where that extra fades to 0"),
    "lookahead_points": ("Vision", "Racing-line points the bot sees ahead (changes the brain's input size: fixed at 6)"),
    "lookahead_spacing_m": ("Vision", "Metres between those points"),
    "vision3d": ("Vision", "3D vision: road heights ahead, 3 far points and lap progress (17 more inputs; "
                           "an existing brain is grown, not replaced)"),
    "eval_every": ("Logging", "An exam run every N runs"),
    "save_every": ("Logging", "(kept for older runs)"),
}
LOCKED_SETTINGS = {"lookahead_points", "save_every"}   # changing these would break the brain's shape


def settings_schema():
    """Every setting with its type, default, group and description (used by the dashboard)."""
    out = []
    for k, v in Settings().as_dict().items():
        group, about = SETTING_INFO.get(k, ("Other", ""))
        out.append({"key": k, "type": type(v).__name__, "default": v, "group": group,
                    "about": about, "locked": k in LOCKED_SETTINGS})
    return out


def apply_overrides(settings, pairs):
    """--set key=value (several allowed). Values are converted to the setting's type."""
    for pair in pairs or []:
        key, _, raw = pair.partition("=")
        key = key.strip()
        if not hasattr(settings, key) or key in LOCKED_SETTINGS:
            raise ValueError(f"cannot set '{key}'")
        if key == "algorithm":
            apply_algorithm(settings, raw.strip()); continue
        kind = type(getattr(settings, key))
        if kind is bool:
            val = raw.strip().lower() in ("1", "true", "yes", "on")
        else:
            val = kind(raw.strip())
        setattr(settings, key, val)
    return settings


def quick_test_settings():
    # Smaller numbers for the automatic tests: everything happens fast.
    return Settings(memory_size=5_000, learn_start=200, eps_decay_steps=2_000,
                    target_every=200, hidden=64, lr=5e-4)
