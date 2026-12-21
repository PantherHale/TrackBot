# train.py — the TRAINING LOOP. This is where everything comes together:
#
#     world (env) --26 numbers--> brain (agent) --button 0-5--> world
#          \                                                     /
#           `---- reward + next 26 numbers --> diary (memory) --'
#                                                |
#                         brain rereads random pages and improves
#
# How to run it (from the RL folder):
#   Practice world:   .venv\Scripts\python.exe trackbot\train.py --env sim
#   Real Trackmania:  .venv\Scripts\python.exe trackbot\train.py --env tm --line trackbot\lines\my_map.npy
#   Continue a run:   add  --resume runs\<run name>\last.pt
#   Stop nicely:      press Ctrl+C, or create an empty file named STOP in the run folder.
# Watch it live:      .venv\Scripts\python.exe trackbot\dashboard\serve.py --open

import argparse
import contextlib
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # find our own files

from agent import DQNAgent
from config import (ALGO_KEYS, ALGORITHMS, Settings, apply_algorithm, flags_for_shape,
                    apply_overrides, quick_test_settings, shape_for)
from go_explore import GoExplore
from learner import BackgroundLearner
from logger import RunLogger, is_full_finish
from techniques import TechniqueMeter, car_mode


CATCH_UP_MAX_S = 20.0    # between runs the game waits for us; its plugin hangs up after 60 s
SNAPSHOT_EVERY = 100     # also keep a copy of the brain every 100 attempts...
SNAPSHOTS_KEPT = 20      # ...the newest 20 of them (runs/<name>/checkpoints)


def make_env(args, settings):
    if args.env == "sim":
        from envs.sim_track import SimTrackEnv
        return SimTrackEnv(settings, track_seed=args.track)
    from envs.tm_env import TrackmaniaEnv               # only needed for the real game
    return TrackmaniaEnv(settings, line_path=args.line, game_speed=args.game_speed,
                         port=args.port, map_path=args.map)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the TrackBot driver.")
    p.add_argument("--env", choices=["sim", "tm"], default="sim", help="sim = practice world, tm = real Trackmania")
    p.add_argument("--episodes", type=int, default=100_000, help="stop after this many runs")
    p.add_argument("--minutes", type=float, default=None, help="stop after this many minutes")
    p.add_argument("--run-name", default=None, help="folder name inside RL/runs")
    p.add_argument("--resume", default=None, help="a .pt checkpoint to continue from")
    p.add_argument("--brain-only", action="store_true",
                   help="with --resume: load the driving skill only (fresh exploration/optimizer), e.g. new track")
    p.add_argument("--epsilon", type=float, default=None, help="override the starting randomness (0-1)")
    p.add_argument("--track", type=str, default="0", help="sim: which random track (seed)")
    p.add_argument("--line", default=None, help="tm: racing line file (.npy) recorded with record_line.py")
    # 1.3: one 50 ms step lasts 38 ms of wall time, longer than one lesson (~30 ms). Faster,
    # and the game falls behind its schedule while we learn and drops buttons (tm_env.py).
    p.add_argument("--game-speed", type=float, default=1.3, help="tm: game speed multiplier")
    p.add_argument("--time-limit", type=float, default=None,
                   help="seconds before a run is cut short (default 60; use more for long maps)")
    p.add_argument("--port", type=int, default=8478, help="tm: plugin port (set custom_port in TMInterface)")
    p.add_argument("--map", default=None, help="tm: optional map file to load (.Challenge.Gbx)")
    p.add_argument("--seed", type=int, default=0, help="random seed (for repeatable experiments)")
    p.add_argument("--quick", action="store_true", help="tiny settings for automatic tests")
    p.add_argument("--algo", default=None, choices=sorted(ALGORITHMS),
                   help="learning algorithm preset (see config.ALGORITHMS)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="change any setting from config.py, e.g. --set lr=0.0003 (repeatable)")
    p.add_argument("--warm-start", default=None,
                   help="a .pt brain whose two body layers are copied into the NEW brain (e.g. DQN -> IQN)")
    p.add_argument("--grow-from", default=None,
                   help="a smaller .pt brain of the same kind to GROW into this one, keeping all it "
                        "learned (e.g. classic -> technique mode). --resume does this by itself.")
    return p.parse_args(argv)


def train(args):
    settings = quick_test_settings() if args.quick else Settings()
    if args.algo:
        apply_algorithm(settings, args.algo)
    apply_overrides(settings, args.set)
    if args.time_limit:
        settings.time_limit_s = args.time_limit
    if args.resume:
        arch = DQNAgent.read_arch(args.resume)
        if args.brain_only and settings.iqn and (not arch.get("iqn") or arch.get("brain", "mlp") != settings.brain):
            # (also: "start from" an older brain with a DIFFERENT body, e.g. mlp -> SimBa:
            #  the warm start copies whatever fits, which for a new body is nothing)
            # "Start from" an old DQN brain with the new IQN algorithm: the shapes differ,
            # so copy the body layers (warm start) instead of loading the whole brain.
            args.warm_start, args.resume, args.brain_only = args.resume, None, False
        else:
            # A saved brain has a fixed shape: use it, whatever the settings say.
            settings.hidden, settings.dueling = arch["hidden"], arch["dueling"]
            settings.iqn = bool(arch.get("iqn", False))
            # Keep the algorithm the saved brain was trained with (unless asked otherwise).
            chosen = {p.partition("=")[0].strip() for p in args.set}
            if args.algo:
                chosen |= {"algorithm", *ALGORITHMS[args.algo]["switches"]}
            for k, v in DQNAgent.read_extra(args.resume).get("algo_settings", {}).items():
                if k in ALGO_KEYS and k not in chosen and k != "iqn":
                    setattr(settings, k, v)
            # Brain v3: the saved brain's body and self-prediction parts decide too.
            settings.brain = arch.get("brain", "mlp")
            settings.simba_blocks = arch.get("simba_blocks", settings.simba_blocks)
            if not arch.get("spr"):
                settings.spr_weight = 0.0
            elif settings.spr_weight <= 0:
                settings.spr_weight = 1.0
            # Technique mode and 3D vision: the saved brain's shape decides... unless one was
            # just switched ON for a brain without it: then GROW the brain (technique mode:
            # 5 more inputs + 6 brake buttons; 3D vision: 17 more inputs).
            shape = DQNAgent.read_shape(args.resume)
            if shape:
                saved = flags_for_shape(*shape)
                wanted = (settings.techniques or saved[0], settings.vision3d or saved[1])
                settings.techniques, settings.vision3d = wanted
                if wanted != saved:
                    args.grow_from, args.resume, args.brain_only = args.resume, None, False
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    env = make_env(args, settings)
    n_inputs, n_actions = shape_for(settings)
    agent = DQNAgent.from_settings(settings, n_inputs, n_actions)
    start_episode = 0
    best_exam = (-1.0, float("inf"))      # (progress, time) of the best exam run
    if args.warm_start:
        copied = agent.warm_start(args.warm_start)
        print(f"Warm start: copied {copied} of 2 body layers from {args.warm_start}")
        if copied:                        # it can already 'see' the road: less randomness needed
            agent.epsilon = 0.2
            agent.eps_step = (0.2 - settings.eps_end) / 20_000
    run_name = args.run_name or f"{args.env}_{datetime.now():%Y%m%d_%H%M%S}"
    if args.grow_from:
        old_in, old_act = agent.grow_from(args.grow_from)
        print(f"Grew the brain from {args.grow_from}: {old_in} -> {n_inputs} inputs, "
              f"{old_act} -> {n_actions} buttons (everything it learned is kept)")
        if old_act < n_actions:
            # It already drives; only the brake is new. 10 % random buttons (half of them brake
            # buttons) shrinking to 5 % over 100k steps, so it tries the brake in every corner.
            agent.epsilon = max(settings.eps_end, 0.10)
            agent.eps_step = (agent.epsilon - settings.eps_end) / 100_000
        # (only new inputs: it keeps its own randomness, carried over by grow_from)
        extra = DQNAgent.read_extra(args.grow_from)
        if extra.get("run") == run_name:
            # Grown inside its OWN run (e.g. 3D vision switched on mid-run): carry on with the
            # attempt numbers and the best exam, so the run's history is kept, not wiped.
            start_episode = extra.get("episode", -1) + 1
            best_exam = tuple(extra.get("best_exam", best_exam))
    if args.resume:
        extra = agent.load(args.resume, weights_only_brain=args.brain_only)
        if args.brain_only:
            # A brain that can already drive doesn't need 100 % random buttons:
            # start at 20 % and shrink over 20k steps.
            agent.epsilon = 0.2
            agent.eps_step = (0.2 - settings.eps_end) / 20_000
        else:
            start_episode = extra.get("episode", -1) + 1
            best_exam = tuple(extra.get("best_exam", best_exam))
    if args.epsilon is not None:
        agent.epsilon = args.epsilon

    config = dict(settings.as_dict(), env=args.env, track=args.track, seed=args.seed,
                  resume=args.resume, brain_only=args.brain_only, warm_start=args.warm_start,
                  grow_from=args.grow_from)
    if args.env == "tm":     # what is needed to continue this run or replay its best lap later
        config.update(line=str(args.line), game_speed=args.game_speed, port=args.port)
    log = RunLogger(run_name, args.env, config, env.map_data(),
                    resume_from=start_episode if start_episode > 0 else None)
    print(f"Run '{run_name}' -> {log.dir}")
    print("Watch live: .venv\\Scripts\\python.exe trackbot\\dashboard\\serve.py --open\n")

    # The diary (replay memory) is kept next to the brain, so a restart doesn't start it empty.
    memory_file = log.dir / "memory.npz"
    if args.resume and not args.brain_only and memory_file.exists():
        try:
            print(f"Diary restored: {agent.memory.load(memory_file)} moments from {memory_file.name}")
        except (OSError, ValueError, KeyError) as e:     # a damaged file: just start empty
            print(f"(diary not restored: {e})")

    # The best-lap lesson: the moments of the best own lap so far (best_demo.npz), kept on disk
    # so a restart keeps teaching the same lap. A fresh run starts without one.
    best_demo_file = log.dir / "best_demo.npz"
    best_demo_time = float("inf")
    # Extra lessons: a few other clean laps (speedslide laps, built by tools/build_lap_demos.py),
    # taught together with the best lap. Missing file = no extras = as before.
    extra_demos = load_extra_demos(log.dir / "extra_demos.npz", agent.n_inputs)
    if extra_demos is not None:
        print(f"Extra lessons: {len(extra_demos[1])} moments from extra_demos.npz")
    if hasattr(agent, "set_demo") and args.resume and not args.brain_only:
        saved = load_best_demo(best_demo_file, agent.n_inputs)
        if saved is not None:
            moments, best_demo_time = saved
            agent.set_demo(*lesson_set(moments, settings.gamma, extra_demos))
            print(f"Best-lap lesson restored: {best_demo_time:.2f} s, {len(moments)} moments")

    learner = None                       # lessons in their own thread (learner.py), if switched on

    def standing_still():
        """Nothing may learn while the brain or the diary is written to disk."""
        return learner.held() if learner is not None else contextlib.nullcontext()

    def save_memory():
        try:
            with standing_still():
                agent.memory.save(memory_file)
        except OSError as e:                             # e.g. a full disk: keep training anyway
            print(f"(diary not saved: {e})")

    deadline = time.time() + args.minutes * 60 if args.minutes is not None else None
    keep_awake(True)                     # long (overnight) runs: don't let the laptop go to sleep
    best_run_file = log.dir / "best_run.json"
    best_run_score = load_best_run_score(best_run_file)
    stop_file = log.dir / "STOP"
    stop_file.unlink(missing_ok=True)    # an old STOP file must not stop the new run
    last_done = start_episode - 1        # the last run that fully finished
    state = "done"

    algo_settings = {k: getattr(settings, k) for k in ALGO_KEYS}

    def save(path):
        with standing_still():
            agent.save(path, {"episode": last_done, "run": run_name, "best_exam": list(best_exam),
                              "algo_settings": algo_settings})

    # Go-Explore: some practice runs start from a saved point (go_explore.py).
    explorer = None
    if settings.go_explore > 0 and hasattr(env, "snapshot"):
        explorer = GoExplore(settings.go_explore, settings.ge_cell_m, env.finish_s,
                             random.Random(args.seed), getattr(settings, "ge_fail_focus", 0.0),
                             getattr(settings, "ge_fail_window_m", GoExplore.FAIL_WINDOW_M))
    # Self-imitation: 1 in demo_every practice runs replays the best lap's buttons
    # (the first practice run after a start, then every demo_every-th).
    practice_runs = 0
    # A restart begins with an exam: the restored brain drives one greedy lap BEFORE any new
    # lesson changes it, so we see what it really can do (and, with the best-lap lesson on,
    # its lap is the first lesson when there is none on disk yet).
    exam_first = bool(args.resume) and not args.brain_only
    # Lessons in their own thread: the driver only picks buttons (with its own copy of the
    # brain), so the game never waits for a lesson. Same pace as before: 1 lesson per
    # learn_every practice steps, none during exams; the trainer waits for it between runs.
    switch_interval = sys.getswitchinterval()
    if getattr(settings, "async_learn", False):
        agent.start_async()
        learner = BackgroundLearner(agent)
        learner.pause()                  # it starts with the first practice run
        sys.setswitchinterval(0.001)     # the driver gets Python back from the learner within 1 ms
        driver_first(True)               # ...and a CPU core ahead of the lessons' threads

    try:
        for episode in range(start_episode, start_episode + args.episodes):
            exam = exam_first or (episode > 0 and episode % settings.eval_every == 0)
            exam_first = False
            if learner is not None and not exam:
                learner.resume()         # (exams: it stays paused, no lessons, as always)
            demo_actions = None
            if not exam:
                if settings.demo_every > 0 and practice_runs % settings.demo_every == 0:
                    demo_actions = load_demo(best_run_file)      # None: no finished best lap yet
                practice_runs += 1
            start = None if (exam or demo_actions or explorer is None) else explorer.choose()
            obs, info = env.reset(start=start["snap"]) if start else env.reset()
            moments = []                         # (what it saw, button, reward) at every step
            ep_reward, losses, qs = 0.0, [], []
            if start:      # the run so far = the saved buttons + trail that led to this point
                actions, path, steps = list(start["actions"]), list(start["path"]), start["steps"]
            else:
                actions, path, steps = [], [(*info["xy"], info["speed_kmh"])], 0
            start_m = round(info["progress_m"], 1) if start else 0.0
            speeds = []
            meter = TechniqueMeter()             # counts drifts, speedslides, brakes, hits...
            done = False
            while not done:
                if demo_actions is not None and steps < len(demo_actions):
                    action = demo_actions[steps]         # demo lap: the best lap's own button
                else:
                    action = agent.act(obs, greedy=exam)
                next_obs, reward, terminated, truncated, info = env.step(action)
                moments.append((np.array(obs, dtype=np.float32), int(action), float(reward)))
                meter.step(info)
                actions.append(int(action))
                agent.remember(obs, action, reward, next_obs, terminated, truncated)
                if not exam and agent.steps % settings.learn_every == 0:
                    if learner is None:
                        out = agent.learn()
                        if out:
                            losses.append(out[0]); qs.append(out[1])
                    elif len(agent.memory) >= agent.learn_start:
                        learner.earn()           # done beside the driving
                if learner is not None:
                    learner.check()              # a failed lesson stops training
                obs = next_obs
                ep_reward += reward
                steps += 1
                path.append((*info["xy"], info["speed_kmh"]))
                speeds.append(info["speed_kmh"])
                done = terminated or truncated
                if explorer is not None and not done:
                    # car-state cells: also file the point under what the car is doing
                    mode = car_mode(info) if settings.ge_modes else "grip"
                    explorer.offer(info["progress_m"], steps, env.snapshot, actions, path, mode)
                if log.live_due() or done:
                    send_live(log, agent, episode, exam, steps, ep_reward, action, obs, info, path, done)

            if learner is not None:
                learner.catch_up(CATCH_UP_MAX_S)  # every lesson this run earned is done (at most 20 s)...
                for out in learner.collect():
                    losses.append(out[0]); qs.append(out[1])
                learner.pause()                  # ...and the brain stands still until the next practice run

            # Real game: did it apply exactly our buttons? (its own input record, tick by tick;
            # a game that falls behind its schedule drops buttons, see tm_env.py)
            glitches = None
            if hasattr(env, "input_glitches"):
                try:
                    glitches = env.input_glitches()
                except (OSError, ValueError) as e:
                    print(f"(input check skipped: {e})")
            row = {
                "episode": episode, "total_steps": agent.steps,
                "reward": round(ep_reward, 3), "progress": round(info["progress"], 4),
                "finished": bool(info["finished"]), "race_time_s": round(info["race_time_s"], 2),
                "steps": steps, "epsilon": round(agent.epsilon, 4),
                "loss": finite(np.mean(losses), 5) if losses else None,
                "q_mean": finite(np.mean(qs), 4) if qs else None,
                "avg_speed_kmh": round(float(np.mean(speeds)), 1), "eval": exam,
            }
            row.update(meter.summary())          # slide_s, drift_s, speedslide_s, brake_s, air_s, hits, top_kmh
            if hasattr(env, "actions"):          # how often the steering key changed (the wiggle)
                keys = [env.actions[a][0] for a in actions]
                row["steer_changes"] = sum(1 for i in range(1, len(keys)) if keys[i] != keys[i - 1])
            if glitches is not None:
                row["glitch_ticks"] = glitches            # 0 = the game applied exactly our buttons
                if glitches and getattr(env, "glitch_at_s", None) is not None:
                    row["glitch_at_s"] = env.glitch_at_s  # race time of the first wrong tick
            if getattr(env, "settled_now", False):
                row["settled"] = True                     # the game had waited long: settled first (tm_env)
            if getattr(agent, "spr_loss", None) is not None:
                row["spr_loss"] = round(agent.spr_loss, 4)   # self-prediction error: falls as it learns physics
            if start:
                row["start_m"] = start_m                  # Go-Explore: started this far along
                row["start_mode"] = start["mode"]         # ...gripping, sliding or in the air
            if demo_actions is not None:
                row["demo"] = True                        # the best lap replayed: not the bot's own
            if (hasattr(agent, "set_demo") and is_full_finish(row)
                    and row["race_time_s"] < best_demo_time):
                # A new best own lap from the start line (practice or exam): its moments, as
                # they were really driven, become the lesson. Saved, so a restart keeps it.
                best_demo_time = row["race_time_s"]
                agent.set_demo(*lesson_set(moments, settings.gamma, extra_demos))
                save_best_demo(best_demo_file, moments, row)
                row["lesson"] = True                      # this lap is now the best-lap lesson
            if getattr(agent, "demo", None) is not None:
                row["demo_agree"] = round(agent.demo_agreement(), 3)   # presses the best lap's button
                if agent.sil_loss is not None:
                    row["sil_loss"] = round(agent.sil_loss, 5)
                if getattr(agent, "margin_loss", None) is not None:
                    row["margin_loss"] = round(agent.margin_loss, 5)
            if explorer is not None and settings.ge_modes:
                row["archive"] = explorer.count()         # saved points of each kind so far
            if explorer is not None and not start and demo_actions is None:
                explorer.note_lap(info["progress_m"], row["finished"])   # where full laps fail
            if getattr(agent, "resets", 0):
                row["resets"] = agent.resets
            if len(agent.memory) < settings.learn_start:
                log.message(f"warming up: memory {len(agent.memory)}/{settings.learn_start}")
            else:
                log.message("learning")
            log.episode(row, path)

            tag = "EXAM " if exam else ("DEMO " if demo_actions is not None else "     ")
            print(f"{tag}run {episode:5d} | progress {row['progress']:6.1%} | "
                  f"{'FINISH ' + format(row['race_time_s'], '.2f') + 's' if row['finished'] else 'no finish     '} | "
                  f"reward {row['reward']:7.2f} | random {agent.epsilon:4.0%} | steps {agent.steps}")

            last_done = episode
            score = run_score(row)
            if score > best_run_score:           # the best lap so far: keep its exact inputs
                best_run_score = score
                save_best_run(best_run_file, row, actions, path, args, getattr(env, "STEP_MS", 50))
            if (is_full_finish(row) and row.get("speedslide_s", 0) >= LAP_KEEP_SPEEDSLIDE_S
                    and not row.get("glitch_ticks")):
                # a clean lap from the start line with real speedslide: keep its buttons so it can
                # be replayed and filmed later (tools/replay_laps.py). Small files, never pruned.
                save_lap(log.dir / "laps", row, actions, args, getattr(env, "STEP_MS", 50))
            if exam and (row["progress"], -row["race_time_s"]) > (best_exam[0], -best_exam[1]):
                best_exam = (row["progress"], row["race_time_s"])
                save(log.dir / "best.pt")
            save(log.dir / "last.pt")        # every run: a crash never loses progress
            if episode > 0 and episode % SNAPSHOT_EVERY == 0:
                snap_dir = log.dir / "checkpoints"
                snap_dir.mkdir(exist_ok=True)
                save(snap_dir / f"ep_{episode:05d}.pt")
                for old in sorted(snap_dir.glob("ep_*.pt"))[:-SNAPSHOTS_KEPT]:
                    old.unlink(missing_ok=True)
                save_memory()                    # a hard crash loses at most 100 runs of diary
            if stop_file.exists():
                state = "stopped"; break
            if deadline and time.time() > deadline:
                break
    except KeyboardInterrupt:
        state = "stopped"
        print("\nStopped by you (Ctrl+C). Saving...")
    except Exception as e:  # keep the dashboard honest if something breaks
        log.set_state("error", f"{type(e).__name__}: {e}")
        save(log.dir / "last.pt")
        save_memory()
        raise
    finally:
        keep_awake(False)
        if learner is not None:
            learner.stop()               # finishes the running lesson, then ends the thread
            sys.setswitchinterval(switch_interval)
            driver_first(False)
        if hasattr(env, "close"):
            env.close()                  # never leave the game frozen waiting for us
    save(log.dir / "last.pt")
    save_memory()
    log.set_state(state, f"{state} after {last_done + 1} runs")
    print(f"\nSaved brain: {log.dir / 'last.pt'}  (best exam: {log.dir / 'best.pt'})")
    return log.dir


def keep_awake(on):
    """Windows only: ask the PC not to sleep (or turn the screen off) while training runs.
    Released automatically when training ends, even if it crashes."""
    if sys.platform != "win32":
        return
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x1, 0x2
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if on else 0)
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except (AttributeError, OSError):
        pass


def driver_first(on):
    """Windows only: with lessons in their own thread, the driving thread (it picks the buttons
    and talks to the game) runs one notch above normal priority, so the lessons' threads never
    keep the game waiting. It sleeps most of the time, waiting for the game, so nothing else
    is slowed down. Undone when training ends."""
    if sys.platform != "win32":
        return
    import ctypes
    try:
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentThread.restype = ctypes.c_void_p          # a handle is pointer-sized
        k32.SetThreadPriority.argtypes = (ctypes.c_void_p, ctypes.c_int)
        k32.SetThreadPriority(k32.GetCurrentThread(), 1 if on else 0)   # 1 = ABOVE_NORMAL
    except (AttributeError, OSError):
        pass


def run_score(row):
    """Which lap is better: any finish beats no finish; faster finish beats slower;
    without a finish, further is better."""
    return (1, -row["race_time_s"]) if row["finished"] else (0, row["progress"])


def load_best_run_score(path):
    try:
        import json
        d = json.loads(path.read_text(encoding="utf-8"))
        return run_score(d)
    except (OSError, ValueError, KeyError):
        return (-1, 0.0)


def load_demo(path):
    """The best lap's buttons, if it is a finished lap: the demo lap replays them."""
    try:
        import json
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    acts = d.get("actions") if d.get("finished") else None
    return [int(a) for a in acts] if acts else None


def demo_lessons(moments, gamma):
    """Turn the best lap's moments into lessons: for every moment, what the bot saw, the
    button pressed and G = the discounted reward really collected from there to the finish
    (worked out backwards: G_t = r_t + gamma * G_t+1)."""
    states, buttons, earned = [], [], []
    g = 0.0
    for obs, action, reward in reversed(moments):
        g = reward + gamma * g
        states.append(obs); buttons.append(action); earned.append(g)
    return states[::-1], buttons[::-1], earned[::-1]


BEST_LAP_COPIES = 3      # the best lap counts 3x in the lesson, so the extra laps never outvote it


def lesson_set(moments, gamma, extra):
    """The best lap's lessons (BEST_LAP_COPIES times) plus the extra laps' lessons, if any."""
    s, a, g = demo_lessons(moments, gamma)
    if extra is None:
        return s, a, g
    es, ea, eg = extra
    return (list(s) * BEST_LAP_COPIES + list(es), list(a) * BEST_LAP_COPIES + list(ea),
            list(g) * BEST_LAP_COPIES + list(eg))


def load_extra_demos(path, n_inputs):
    """(states, buttons, returns) of the extra lesson laps from extra_demos.npz, or None when
    there is no file, it is damaged, or it was made for a brain with a different number of inputs."""
    import zipfile
    try:
        with np.load(path) as d:                         # plain numbers only (no pickles)
            states, actions, returns = d["states"], d["actions"], d["returns"]
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return None
    if states.ndim != 2 or states.shape[1] != n_inputs or not len(states) == len(actions) == len(returns):
        return None
    return list(states), actions.tolist(), returns.tolist()


def save_best_demo(path, moments, row):
    """Keep the best own lap's moments (what it saw, button, reward) for the best-lap lesson.
    Written to a temporary file first and then swapped in, so a crash or a full disk never
    leaves half a file behind (the old lesson stays until the new one is complete)."""
    import os
    tmp = path.with_name(path.stem + ".tmp.npz")
    try:
        np.savez(tmp,
                 states=np.asarray([m[0] for m in moments], dtype=np.float32),
                 actions=np.asarray([m[1] for m in moments], dtype=np.int64),
                 rewards=np.asarray([m[2] for m in moments], dtype=np.float32),
                 race_time=np.float64(row["race_time_s"]), episode=np.int64(row["episode"]))
        os.replace(tmp, path)
    except OSError as e:                                 # e.g. a full disk: keep training anyway
        print(f"(best-lap lesson not saved: {e})")


def load_best_demo(path, n_inputs):
    """The saved best-lap lesson: (moments, race time), or None when there is no file, it is
    damaged, or it was made for a brain that sees a different number of inputs."""
    import zipfile
    try:
        with np.load(path) as d:                         # plain numbers only (no pickles)
            states, actions, rewards = d["states"], d["actions"], d["rewards"]
            race_time = float(d["race_time"])
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return None
    if states.ndim != 2 or states.shape[1] != n_inputs or not len(states) == len(actions) == len(rewards):
        return None
    return list(zip(states, actions.tolist(), rewards.tolist())), race_time


def save_best_run(path, row, actions, trail, args, step_ms):
    """The best lap's exact button presses (replay_best.py). Pressing them again from the
    same start drives the same lap only if the game applies every press on time (it drops
    presses when it falls behind its schedule: see tm_env.py, send())."""
    import json
    data = {
        "episode": row["episode"], "finished": row["finished"], "race_time_s": row["race_time_s"],
        "progress": row["progress"], "steps": row["steps"], "eval": row["eval"],
        "env": args.env, "track": args.track, "line": str(args.line) if args.line else None,
        "step_ms": step_ms, "saved": datetime.now().isoformat(timespec="seconds"),
        "actions": actions,
        "path": [[round(p[0], 1), round(p[1], 1), round(p[2])] for p in trail],
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    import os
    os.replace(tmp, path)


LAP_KEEP_SPEEDSLIDE_S = 0.8     # seconds of speedslide a finished lap needs to be kept as a clip


def save_lap(folder, row, actions, args, step_ms):
    """One lap's exact button presses, in its own small file (like save_best_run, no trail)."""
    import json
    import os
    folder.mkdir(parents=True, exist_ok=True)
    data = {
        "episode": row["episode"], "finished": row["finished"], "race_time_s": row["race_time_s"],
        "progress": row["progress"], "steps": row["steps"], "eval": row["eval"],
        "speedslide_s": row.get("speedslide_s"), "slide_s": row.get("slide_s"),
        "env": args.env, "track": args.track, "line": str(args.line) if args.line else None,
        "step_ms": step_ms, "saved": datetime.now().isoformat(timespec="seconds"),
        "actions": [int(a) for a in actions],
    }
    path = folder / f"lap_{row['episode']:06d}_{row['race_time_s']:.2f}s_ss{row.get('speedslide_s', 0):.1f}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def send_live(log, agent, episode, exam, steps, ep_reward, action, obs, info, path, done):
    """Tell the dashboard what the car is doing right now (about 10 times a second)."""
    stride = max(1, len(path) // 400)                  # keep the trail to ~400 points
    trail = [[round(p[0], 1), round(p[1], 1), round(p[2])] for p in path[::stride]]
    if trail and tuple(trail[-1][:2]) != (round(path[-1][0], 1), round(path[-1][1], 1)):
        p = path[-1]; trail.append([round(p[0], 1), round(p[1], 1), round(p[2])])
    q, h1, h2 = agent.peek(obs)
    log.live({
        "episode": episode, "exam": exam, "step": steps, "total_steps": agent.steps,
        "x": round(float(info["xy"][0]), 2), "y": round(float(info["xy"][1]), 2),
        "speed_kmh": round(float(info["speed_kmh"]), 1), "progress": round(float(info["progress"]), 4),
        "race_time_s": round(float(info["race_time_s"]), 2), "reward": round(ep_reward, 3),
        "action": int(action), "q": [finite(v, 3) for v in q],
        "obs": [finite(v, 3) for v in obs],                 # the 26 numbers the brain sees
        "h1": [finite(v, 3) for v in h1], "h2": [finite(v, 3) for v in h2],
        "epsilon": round(agent.epsilon, 4), "memory": len(agent.memory),
        "lap_over": bool(done), "finished": bool(info["finished"]), "trail": trail,
    })


def finite(x, digits):
    # NaN / infinity would break the dashboard's JSON: write "null" instead.
    x = float(x)
    return round(x, digits) if np.isfinite(x) else None


if __name__ == "__main__":
    train(parse_args())
