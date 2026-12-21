# TrackBot

**A reinforcement-learning driver that taught itself Trackmania Nations Forever, trained entirely on a laptop CPU.**

<p align="center">
  <img src="docs/media/ingame_start_straight.jpg" width="860" alt="Hundreds of TrackBot's laps replayed together as ghost cars on the start straight of A01, in Trackmania">
  <br><br>
  <img src="docs/media/ingame_loop.jpg" width="860" alt="TrackBot's ghost cars streaming through the loop on A01">
  <br><sub>Real game screenshots: TrackBot's own laps replayed together as ghost cars in Trackmania Nations Forever on map A01.</sub>
</p>

TrackBot starts with no knowledge of driving. It sees 48 numbers about the car and the road ahead (no screen
pixels), presses one of 12 button combinations every 50 ms, and learns only from the reward it gets for making
progress quickly. Everything (the game link, the learning algorithm, the training supervisor and a live dashboard)
was built from scratch for this project and runs on an ordinary laptop with no GPU.

## Results on A01 (one training run, 9–20 Dec 2026)

| | |
|---|---|
| Attempts | **35,087** |
| Driving decisions (50 ms steps) | **15.2 million** |
| First finish | attempt **214** (35.4 s) |
| Attempts that finished | **90 %** |
| Typical lap (median), attempts 9k–18k | **≈ 25.2 s** |
| Best verified lap | **24.36 s** (attempt 25,500) |
| Hardware | Intel i7-1355U laptop, 16 GB RAM, no GPU |

<p align="center">
  <img src="docs/media/progress_chart.png" width="860" alt="Typical lap time over 35,087 attempts">
</p>

**Honest notes.** 24.36 s is a good amateur time on A01, not a world-class one: projects such as
[Linesight](https://github.com/Linesight-RL/linesight) reach world-record level with far more compute. Progress
plateaued after about 10,000 attempts (see the chart), and later changes to exploration made the typical lap
slightly slower while the best lap stayed at 24.36 s. The record is a full greedy "exam" lap; one earlier
"24.25 s" reading turned out to be a clock error and is not counted.

All runs are tool-assisted and are never submitted to official leaderboards.

## What is different here

* **CPU only.** The network, replay memory and learner are sized to train in real time on a laptop CPU
  (PyTorch, one thread, a background learner thread).
* **Numbers, not pixels.** 48 inputs: speed, yaw, slip and tyre contact, the car's position against the track's
  centre line, points of the road ahead (including heights, so it "sees" jumps), and its last action.
* **Learns driving techniques.** Brake buttons and tyre sensing are part of the action and input space, and a
  technique monitor logs drift, speed-slide, braking and air time on every lap.
* **Supervised overnight.** A minder restarts training after game freezes or crashes, keeps the best brain,
  and runs regular greedy "exam" laps.

## How it works

```
 Trackmania + TMInterface ──48 numbers──▶  brain  ──1 of 12 buttons──▶ Trackmania
        (Python_Link plugin, 20 Hz)          │
            └── reward, next numbers ──▶ replay memory (200k steps) ── batches ──▶ learner
```

| Part | What it does | Where |
|---|---|---|
| Algorithm | **Munchausen-IQN**: learns the whole spread of possible future rewards, not just the average, with a small bonus tied to its own action probabilities that steadies learning | `agent.py` |
| Network | **SimBa** body (running input normalisation, residual blocks, LayerNorm), dueling heads, plus a self-prediction loss (guess what it will see 3 steps ahead) | `agent.py` |
| Exploration | **Go-Explore** restarts: half the practice runs start from saved states along the track, chosen by track stretch and car state, with extra focus where it keeps failing | `go_explore.py` |
| Reward | progress per metre − a small cost per step + a finish bonus; small shaping terms for braking and speed-slides | `features.py`, `config.py` |
| Game link | synchronous stepping, rewind-to-start snapshots, adapted from Linesight's `Python_Link` | `envs/tm_bridge.py`, `envs/tm_env.py` |
| Supervisor | overnight minder, freeze detection, exam laps, best-brain keeping | `overnight.py`, `readiness.py` |
| Dashboard | local web app (127.0.0.1) with live charts, a top-down replay of the car and training controls | `dashboard/` |
| Practice world | a fast built-in 2D track with grip/slide physics, used to test the brain before the real game | `envs/sim_track.py` |

The training run above used the `trackbot_v3` preset (`config.py`).

<p align="center">
  <img src="docs/media/first_finish.png" width="760" alt="Furthest point reached, attempt by attempt, until the first finish">
  <br><sub>How far it had ever driven, attempt by attempt, until its first finish at attempt 214.</sub>
</p>

## Run it

Windows, Python 3.11.

```
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest trackbot\tests -q                        # automatic checks, no game needed
.venv\Scripts\python trackbot\train.py --env sim --minutes 30           # practice world
.venv\Scripts\python trackbot\dashboard\serve.py --open                 # live dashboard
```

Real game: follow [docs/SETUP.md](docs/SETUP.md) (TMNF + TMLoader + TMInterface 2.1), then

```
.venv\Scripts\python trackbot\train.py --env tm --line trackbot\lines\A01.npy --algo trackbot_v3 --run-name tm_A01
```

`TrackBot.bat` opens a numbered menu with the same commands.

## Repository layout

```
trackbot/
  agent.py, memory.py, learner.py      brain, replay memory, background learner
  features.py, config.py               inputs, actions, rewards, algorithm presets
  train.py, overnight.py               training loop and overnight supervisor
  envs/                                Trackmania link and the practice world
  techniques.py, go_explore.py         technique monitor, Go-Explore restarts
  dashboard/                           local web dashboard
  tools/                               lap films, ghost replays, diagnostics
  tm_plugin/Python_Link.as             TMInterface plugin (from Linesight, MIT)
  tests/                               pytest suite (runs against a stand-in game server)
docs/                                  setup guide and media
```

## Credits

* [Linesight](https://github.com/Linesight-RL/linesight): the TMInterface plugin and game-link protocol are
  adapted from it (MIT), and its write-ups shaped many design choices.
* [TMInterface](https://donadigo.com/tminterface/) and the `tminterface` Python package by donadigo.
* Ideas from the papers behind IQN (Dabney et al., 2018), Munchausen RL (Vieillard et al., 2020),
  Go-Explore (Ecoffet et al., 2021) and SimBa (Lee et al., 2024).

Trackmania is a trademark of Ubisoft Nadeo. This project is not affiliated with or endorsed by them.

## License

Copyright (C) 2026 PantherHale.

TrackBot is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License, version 3 (or, at your option, any later version). See [LICENSE](LICENSE).
It is distributed WITHOUT ANY WARRANTY.

`trackbot/tm_plugin/Python_Link.as` and the game-link protocol are adapted from Linesight (MIT);
see [trackbot/tm_plugin/LICENSE_Linesight.txt](trackbot/tm_plugin/LICENSE_Linesight.txt).

<p align="center">
  <img src="docs/media/ghosts_start_ingame.jpg" width="860" alt="TrackBot's ghost cars packed together just after the start of A01">
  <br><sub>Real game screenshot: TrackBot's ghost laps packed together just after the start of A01.</sub>
</p>
