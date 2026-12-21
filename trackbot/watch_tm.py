# watch_tm.py — WATCH a trained brain drive the REAL game, at normal speed.
# No learning, no random buttons: just the brain driving, lap after lap,
# so you can see in the Trackmania window exactly what it learned.
#
#   .venv\Scripts\python.exe trackbot\watch_tm.py runs\tm_A01\best.pt --line trackbot\lines\A01.npy
# Options: --laps 5, --speed 1.0 (game speed: 1 = normal, 0.5 = slow motion)
# Needs: the game open via "TM for Bot", the same map loaded as the racing line.
# Stop: Ctrl+C.

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import DQNAgent
from config import BUTTON_NAMES as BUTTONS, N_ACTIONS, N_INPUTS, Settings, flags_for_shape


def main(argv=None):
    p = argparse.ArgumentParser(description="Watch a trained brain drive the real game.")
    p.add_argument("checkpoint", help="a saved brain, e.g. runs\\tm_A01\\best.pt")
    p.add_argument("--line", required=True, help="the racing line of the loaded map (.npy)")
    p.add_argument("--laps", type=int, default=5)
    p.add_argument("--speed", type=float, default=1.0, help="game speed (1 = normal)")
    p.add_argument("--time-limit", type=float, default=None, help="seconds before a lap is cut short")
    p.add_argument("--port", type=int, default=8478)
    a = p.parse_args(argv)

    from envs.tm_env import TrackmaniaEnv          # only needed for the real game
    settings = Settings()
    if a.time_limit:
        settings.time_limit_s = a.time_limit
    agent = DQNAgent.for_driving(a.checkpoint, N_INPUTS, N_ACTIONS)
    # a technique brain needs the brake, a 3D brain its 17 extra numbers
    settings.techniques, settings.vision3d = flags_for_shape(agent.n_inputs, agent.n_actions)
    env = TrackmaniaEnv(settings, line_path=a.line, game_speed=a.speed, port=a.port)
    print(f"Watching {a.checkpoint} drive {a.laps} laps at {a.speed}x speed. Look at the game window.\n")
    times = []
    try:
        for lap in range(1, a.laps + 1):
            obs, info = env.reset()
            done, step = False, 0
            while not done:
                q = agent.q_values(obs)
                action = int(q.argmax())
                obs, r, term, trunc, info = env.step(action)
                done = term or trunc
                step += 1
                if step % 20 == 0:          # about once a second of game time
                    print(f"  lap {lap}  {info['race_time_s']:6.2f}s  {info['speed_kmh']:5.0f} km/h  "
                          f"{info['progress']:5.1%}  pressing: {BUTTONS[action]}")
            result = f"FINISH {info['race_time_s']:.2f}s" if info["finished"] else f"no finish ({info['progress']:.1%})"
            print(f"Lap {lap}: {result}\n")
            if info["finished"]:
                times.append(info["race_time_s"])
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        env.close()                          # never leave the game frozen waiting for us
    if times:
        print(f"Finished {len(times)} laps, best {min(times):.2f}s")


if __name__ == "__main__":
    main()
