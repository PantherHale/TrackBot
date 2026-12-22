# TrackBot

**A reinforcement-learning agent that learns to drive Trackmania Nations Forever, trained entirely on a laptop CPU.**

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Platform: Windows](https://img.shields.io/badge/platform-Windows-lightgrey)
![License: GPL v3 or later](https://img.shields.io/badge/license-GPLv3%2B-green)

<p align="center">
  <img src="docs/media/ingame_start_straight.jpg" width="860" alt="Hundreds of TrackBot's laps replayed together as ghost cars on the start straight of map A01">
  <br><sub>TrackBot's own laps on map A01, replayed together as ghost cars in the game.</sub>
</p>

TrackBot controls the car from 48 numeric inputs rather than screen pixels, choosing one of 12 key combinations
every 50 ms. In a single training run of 35,087 attempts on map A01, it went from no driving ability to a verified
lap of **24.36 s**.

The repository contains the learning algorithm, the game environment, a supervisor for unattended training, a local
web dashboard and a test suite that runs without the game.

**Contents:** [Results](#results) · [How it works](#how-it-works) · [Getting started](#getting-started) ·
[Repository layout](#repository-layout) · [Acknowledgements](#acknowledgements) · [License](#license)

## Results

One training run on map A01, 9–20 December 2026:

| Metric | Value |
|---|---|
| Best verified lap | **24.36 s** (attempt 25,500) |
| Median evaluation lap, from attempt 25,000 | 24.38 s (97% of evaluation laps finished) |
| Attempts | 35,087 (90% finished) |
| Agent decisions | 15.2 million |
| First finish from the start line | Attempt 236 (37.1 s) |
| Hardware | Intel Core i7-1355U laptop, 16 GB RAM, no GPU |

Evaluation laps start from the start line and always use the agent's preferred action, with no random exploration.
The best lap is one of these.

<p align="center">
  <img src="docs/media/progress_chart.png" width="860" alt="Median lap time over 35,087 attempts, with the 24.36 s record marked at attempt 25,500">
  <br><sub>Median lap time during training. The shaded band covers the middle half of laps.</sub>
</p>

The chart includes practice laps, which are slower because they contain random exploration. The rise after about
18,000 attempts coincides with an increase in the exploration rate from 2% to 5%.

### Limitations

- **Not world-record pace.** Projects such as [Linesight](https://github.com/Linesight-RL/linesight) reach that level
  with far more compute.
- **One map, one run.** The results have not been repeated with other random seeds or on other maps.
- **Assisted for part of the run.** Between roughly attempts 18,000 and 22,200, the agent also imitated a 24.39 s lap
  produced by an automated search over its own inputs. That lap was then replaced with the agent's own best lap
  (24.41 s at the time), and the 24.36 s record came afterwards.
- **Tuned during training.** Reward weights, exploration and other settings were adjusted along the way, so the
  commands below do not reproduce the run exactly.

All runs are tool-assisted and are never submitted to official leaderboards.

## How it works

```
                 48 inputs                     1 of 12 actions
 Trackmania ───────────────────▶   agent   ───────────────────▶ Trackmania
 (TMInterface)                       ▲
      │                              │ updated weights
      └── transitions ──▶ replay memory ── batches ──▶ learner
```

**Inputs.** Speed, orientation, tyre contact and slip, position relative to a recorded reference line, the shape and
height of the road ahead, and the previous action.

**Actions.** Every combination of steering (left, straight, right), accelerator and brake.

**Reward.** Progress along the track and a bonus for finishing, minus a small cost per time step. Smaller terms
discourage braking and reward speed-slides, a technique that gains speed.

| Component | Description | Source |
|---|---|---|
| Algorithm | Munchausen-IQN, a distributional form of Q-learning, with 3-step returns | [`agent.py`](trackbot/agent.py) |
| Network | SimBa residual network with dueling heads and an auxiliary loss that predicts future inputs | [`agent.py`](trackbot/agent.py) |
| Exploration | Go-Explore: about half of practice attempts start from saved states along the track | [`go_explore.py`](trackbot/go_explore.py) |
| Self-imitation | Optional auxiliary loss that reinforces the agent's best lap | [`agent.py`](trackbot/agent.py) |
| Game environment | Synchronous stepping and state restore through TMInterface | [`envs/`](trackbot/envs) |
| Supervisor | Restarts training after crashes, and waits when the game is frozen or the PC is busy | [`overnight.py`](trackbot/overnight.py) |
| Technique monitor | Records drifts, speed-slides, braking and air time for every lap | [`techniques.py`](trackbot/techniques.py) |
| Dashboard | Live charts, car position and training controls, served only on the local machine | [`dashboard/`](trackbot/dashboard) |
| Simulator | Lightweight 2D driving environment for testing without the game | [`envs/sim_track.py`](trackbot/envs/sim_track.py) |

## Getting started

### Requirements

- Windows and Python 3.11
- For training in the game: Trackmania Nations Forever, TMLoader and TMInterface 2.1

### Installation

```powershell
git clone https://github.com/PantherHale/TrackBot.git
cd TrackBot
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
```

### Try it without the game

```powershell
# Run the test suite
.venv\Scripts\python -m pytest trackbot\tests -q

# Train in the 2D simulator for 30 minutes
.venv\Scripts\python trackbot\train.py --env sim --minutes 30

# Open the dashboard at http://127.0.0.1:8765
.venv\Scripts\python trackbot\dashboard\serve.py --open
```

### Train in Trackmania

Follow the [setup guide](docs/SETUP.md) to connect the game, then run:

```powershell
.venv\Scripts\python trackbot\train.py --env tm --line trackbot\lines\A01.npy --algo trackbot_v3 --set vision3d=true --run-name tm_A01
```

`--set vision3d=true` adds the road-height and long-range inputs, for the full set of 48. Without it, the
`trackbot_v3` preset uses 31.

`TrackBot.bat` opens a menu of common tasks.

## Repository layout

```
trackbot/
├── agent.py, memory.py, learner.py   Agent, replay memory and background learner
├── features.py, config.py            Inputs, rewards, actions and algorithm presets
├── train.py, overnight.py            Training loop and supervisor
├── go_explore.py, techniques.py      Exploration and technique monitor
├── envs/                             Trackmania and simulator environments
├── dashboard/                        Local web dashboard
├── lines/                            Reference line for A01
├── tm_plugin/                        TMInterface plugin
├── tools/                            Replay, video and diagnostic tools
└── tests/                            Test suite
docs/                                 Setup guide and media
```

## Acknowledgements

- [Linesight](https://github.com/Linesight-RL/linesight): the TMInterface plugin and game-link protocol are adapted
  from this project, and its write-ups informed many design choices.
- [TMInterface](https://donadigo.com/tminterface/) and the `tminterface` Python package, by donadigo.
- Research this project builds on: IQN (Dabney et al., 2018), Munchausen RL (Vieillard et al., 2020),
  Go-Explore (Ecoffet et al., 2021) and SimBa (Lee et al., 2024).

Trackmania is a trademark of Ubisoft Nadeo. This project is not affiliated with or endorsed by Ubisoft Nadeo.

## License

Copyright (C) 2026 PantherHale.

TrackBot is free software, licensed under the GNU General Public License, version 3 or (at your option) any later
version. It is distributed without any warranty. See [LICENSE](LICENSE) for the full terms.

The TMInterface plugin and game-link protocol are adapted from Linesight under the MIT License. See
[LICENSE_Linesight.txt](trackbot/tm_plugin/LICENSE_Linesight.txt).
