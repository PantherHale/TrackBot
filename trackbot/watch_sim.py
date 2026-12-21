# watch_sim.py — WATCH a trained brain drive the practice track.
#   .venv\Scripts\python.exe trackbot\watch_sim.py runs\gen1_sim_track0\best.pt
# Options: --track 0 (which track), --laps 3, --random 0.0 (chance of random buttons)
# Keys: SPACE = pause, R = restart, ESC = quit.

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import DQNAgent
from config import ACTIONS, N_ACTIONS, N_INPUTS, Settings, flags_for_shape
from envs.sim_track import SimTrackEnv

BG = (10, 12, 28)
ROAD = (36, 42, 78)
EDGE = (90, 110, 200)
CYAN = (64, 220, 255)
PINK = (255, 92, 200)
TEXT = (230, 236, 255)
DIM = (140, 150, 190)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--track", type=str, default="0")
    p.add_argument("--laps", type=int, default=3)
    p.add_argument("--random", type=float, default=0.0)
    a = p.parse_args()

    agent = DQNAgent.for_driving(a.checkpoint, N_INPUTS, N_ACTIONS)
    tech, v3d = flags_for_shape(agent.n_inputs, agent.n_actions)  # technique brain: 12 buttons
    settings = Settings(techniques=tech, vision3d=v3d)
    env = SimTrackEnv(settings, track_seed=a.track)
    agent.epsilon = a.random

    pygame.init()
    W, H = 1100, 760
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("TrackBot — watching the brain drive")
    font = pygame.font.SysFont("segoeui", 20)
    big = pygame.font.SysFont("segoeui", 30, bold=True)
    clock = pygame.time.Clock()

    pts = env.line.points
    lo, hi = pts.min(0) - 20, pts.max(0) + 20
    scale = min((W - 340) / (hi[0] - lo[0]), (H - 60) / (hi[1] - lo[1]))

    def to_px(xy):  # world metres -> screen pixels (y up)
        return (int(30 + (xy[0] - lo[0]) * scale), int(H - 30 - (xy[1] - lo[1]) * scale))

    # Pre-draw the road.
    road = pygame.Surface((W, H), pygame.SRCALPHA)
    track_px = [to_px(q) for q in pts[::2]]
    pygame.draw.lines(road, EDGE, False, track_px, max(2, int(env.width * scale) + 4))
    pygame.draw.lines(road, ROAD, False, track_px, max(2, int(env.width * scale)))
    pygame.draw.circle(road, (80, 255, 170), track_px[-1], 8)

    lap, times = 0, []
    obs, info = env.reset()
    trail, paused = [], False
    while lap < a.laps:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit(); return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                paused = not paused
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                obs, info = env.reset(); trail = []
        if paused:
            clock.tick(20); continue

        q = agent.q_values(obs)
        action = agent.act(obs)
        obs, r, term, trunc, info = env.step(action)
        trail.append(to_px(info["xy"]))

        screen.fill(BG)
        screen.blit(road, (0, 0))
        if len(trail) > 1:
            pygame.draw.lines(screen, PINK, False, trail[-400:], 2)
        cx, cy = to_px(info["xy"])
        ang = env.yaw
        nose = (cx + 10 * math.cos(ang), cy - 10 * math.sin(ang))
        pygame.draw.circle(screen, CYAN, (cx, cy), 7)
        pygame.draw.line(screen, TEXT, (cx, cy), nose, 3)

        # Side panel: what the brain is thinking.
        x0 = W - 300
        screen.blit(big.render(f"{info['speed_kmh']:5.0f} km/h", True, TEXT), (x0, 30))
        screen.blit(font.render(f"time {info['race_time_s']:5.2f} s   progress {info['progress']:4.0%}", True, DIM), (x0, 72))
        screen.blit(font.render("Q-values (score per button)", True, DIM), (x0, 120))
        names = ["left + gas", "gas", "right + gas", "left", "coast", "right"]
        qmin, qmax = float(q.min()), float(q.max())
        for i, n in enumerate(names):
            y = 150 + i * 34
            w = 0 if qmax == qmin else int(160 * (q[i] - qmin) / (qmax - qmin))
            col = CYAN if i == action else (70, 80, 130)
            pygame.draw.rect(screen, col, (x0 + 110, y + 6, max(4, w), 16), border_radius=6)
            screen.blit(font.render(n, True, TEXT if i == action else DIM), (x0, y))
        for i, t in enumerate(times[-5:]):
            screen.blit(font.render(f"lap {i + 1}: {t:.2f} s", True, (80, 255, 170)), (x0, 380 + i * 28))
        pygame.display.flip()
        clock.tick(20)   # 20 decisions per second = real time

        if term or trunc:
            if info["finished"]:
                times.append(info["race_time_s"])
            lap += 1
            obs, info = env.reset(); trail = []
    pygame.time.wait(1500)
    pygame.quit()
    print("finish times:", times)


if __name__ == "__main__":
    main()
