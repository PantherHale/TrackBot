# evaluate.py — give a saved brain an EXAM: several runs with no random buttons.
#   .venv\Scripts\python.exe trackbot\evaluate.py runs\gen1_sim_track0\best.pt --track 0 --runs 10
# Prints how often it finishes, its times, and compares with a simple hand-written driver.
# Why several runs? One good lap can be luck; 10 out of 10 is skill.
# (In the simulator every exam run is identical unless --noise > 0 adds small random
#  button presses, which tests how well the brain recovers from mistakes.)

import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import DQNAgent
from config import ACTIONS, N_ACTIONS, N_INPUTS, Settings, flags_for_shape
from envs.sim_track import SimTrackEnv


def scripted_driver(obs):
    """A hand-written 'follow the line' driver, to compare with the AI."""
    left, far = obs[8], obs[16]
    steer = -1 if left > 0.03 else (1 if left < -0.03 else 0)
    gas = 1 if obs[0] * 50 < 34 - 10 * abs(far) else 0
    return ACTIONS.index((steer, gas))


def exam(env, policy, runs, noise):
    results = []
    for _ in range(runs):
        obs, info = env.reset()
        done = False
        while not done:
            a = random.randrange(len(env.actions)) if random.random() < noise else policy(obs)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        results.append((info["finished"], info["race_time_s"], info["progress"]))
    return results


def report(name, results):
    fin = [t for f, t, _ in results if f]
    prog = np.mean([p for _, _, p in results])
    line = f"{name:<16} finished {len(fin):2d}/{len(results)}  avg progress {prog:6.1%}"
    if fin:
        line += f"  best {min(fin):6.2f}s  avg {np.mean(fin):6.2f}s"
    print(line)
    return len(fin), (min(fin) if fin else None)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--track", type=str, default="0")
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--noise", type=float, default=0.03, help="chance of a random button each step")
    a = p.parse_args(argv)
    random.seed(0)
    agent = DQNAgent.for_driving(a.checkpoint, N_INPUTS, N_ACTIONS)
    # A technique brain (31 inputs) drives the 12-button world; the first 6 buttons are the
    # same in both, so the hand-written driver works in either.
    tech, v3d = flags_for_shape(agent.n_inputs, agent.n_actions)    # the brain's shape tells its mode
    env = SimTrackEnv(Settings(techniques=tech, vision3d=v3d), track_seed=a.track)
    print(f"Exam on track {a.track}, {a.runs} runs, {a.noise:.0%} random mistakes:")
    ai = report("AI brain", exam(env, lambda o: agent.act(o, greedy=True), a.runs, a.noise))
    report("hand-written", exam(env, scripted_driver, a.runs, a.noise))
    return ai


if __name__ == "__main__":
    main()
