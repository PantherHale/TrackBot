# ramp_splice_probe.py — "your ramp drive + the bot's driving everywhere else", in the real game.
#
# record_human.py saved a human run (buttons at 10 ms in the game's own input list). The game is
# deterministic, so playing the SAME buttons from the start line reproduces the human's path
# (up to the rounding of 10 ms key events to the bot's 50 ms steps). This probe plays the human's
# buttons for the first H steps (through the downhill ramp) and then hands the car to the trained
# brain (greedy, like an exam). If the lap time beats the brain's own ~24.53, the human's ramp
# line is worth teaching; if not, it is not (or the brain cannot take over from that spot).
#
#   .venv\Scripts\python.exe trackbot\tools\ramp_splice_probe.py tm_A01_v3 results\human_ramp\run_234525_34.15_FIN.json
#
# Training must be stopped. Reads the brain only. Writes results/ramp_probe_<date>/splice_<time>.json
# A lap that wins here is a human-spliced lap (a demo), NOT a lap the bot drove by itself.

import argparse
import dataclasses
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import DQNAgent               # noqa: E402
from config import Settings              # noqa: E402
import gamewin                           # noqa: E402
from ramp_probe import encode            # noqa: E402
from features import build_observation   # noqa: E402
from envs.tm_bridge import read_car      # noqa: E402
from ramp_probe_closed import make_policy_lap, N_IN, N_ACT   # noqa: E402

EV = re.compile(r"^(\d+\.\d+)(?:-(\d+\.\d+))?\s+press\s+(\w+)")


def parse_inputs(text):
    """TMInterface input list -> {key: [(t0_ms, t1_ms)]}; a lone time means a single tick."""
    ev = {"up": [], "down": [], "left": [], "right": []}
    for line in text.splitlines():
        m = EV.match(line.strip())
        if not m:
            continue
        a = int(round(float(m.group(1)) * 1000))
        b = int(round(float(m.group(2)) * 1000)) if m.group(2) else a + 10
        if m.group(3) in ev:
            ev[m.group(3)].append((a, b))
    return ev


def held(ev, key, t_ms):
    return any(a <= t_ms <= b for a, b in ev[key])


def splice_lap(env, agent, ev, H):
    """Play the human's buttons at the game's own 10 ms ticks for H bot-steps (50 ms each), then
    hand the car to the brain. (Rounding the human's key taps to 50 ms put the car in the wall
    after the first turn, so the human part runs tick by tick.)"""
    obs, info = env.reset()                      # frozen at race time 0, one step message pending
    b = env.bridge
    msg = env.msg
    b.set_on_step_period(10)
    for tick in range(5 * H):
        t = 10 * tick
        b.set_input(held(ev, "left", t), held(ev, "right", t), held(ev, "up", t), held(ev, "down", t))
        b.acknowledge(msg)
        msg = b.wait_for_run_step(env._on_checkpoint)
        if tick % 5 == 4:                        # keep the env's line tracking in step with the car
            env._car(read_car(b.get_simulation_state()))
            env.line.project(env.xy)
    b.set_on_step_period(50)
    t = 50 * H
    steer = (1 if held(ev, "right", t - 10) else 0) - (1 if held(ev, "left", t - 10) else 0)
    last = encode(steer, int(held(ev, "up", t - 10)), int(held(ev, "down", t - 10)))
    env.msg, env.steps, env.pressed = msg, H, None
    env.last_action = env.actions[last]
    env.game_state = b.get_simulation_state()
    car = read_car(env.game_state)
    obs, env.s, env.lateral = build_observation(env.line, env._car(car), env.last_action, env.settings)
    env.best_s, env.stuck_steps, env.path = env.s, 0, [env.xy]
    at = {"race_time_ms": msg.race_time, "pos": [round(v, 2) for v in car["position"]],
          "kmh": round(car["speed_kmh"])}
    log, done = [], False
    while not done:
        obs, _, term, trunc, info = env.step(agent.act(obs, greedy=True))
        log.append((info["speed_kmh"], info["progress_m"], info["wheels_down"],
                    info["lateral_m"], info["travel_deg"]))
        done = term or trunc
    return log, info, at


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("human", help="results/human_ramp/run_*.json written by record_human.py")
    p.add_argument("--speed", type=float, default=1.2)
    p.add_argument("--ckpt", default="last.pt")
    p.add_argument("--handover", default="190,210,230,250", help="steps of human buttons before the brain takes over")
    a = p.parse_args(argv)

    human = json.loads(Path(a.human).read_text(encoding="utf-8"))
    ev = parse_inputs(human["inputs_text"])
    run = ROOT / "runs" / a.run
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if status.get("state") == "training":
        sys.exit("Training is running: stop it first (one connection to the game).")
    cfg = status["config"]
    names = {f.name for f in dataclasses.fields(Settings)}
    settings = Settings(**{k: v for k, v in cfg.items() if k in names})
    settings.time_limit_s = max(cfg.get("time_limit_s", 33), 33)
    agent = DQNAgent.from_settings(settings, N_IN, N_ACT)
    agent.load(run / a.ckpt)
    torch.set_grad_enabled(False)

    hwnd, _ = gamewin.find()
    if hwnd is None:
        sys.exit("The Trackmania window was not found.")
    gamewin.wake_quietly(hwnd)
    from envs.tm_env import TrackmaniaEnv
    env = TrackmaniaEnv(settings, line_path=cfg.get("line"), game_speed=a.speed, port=cfg.get("port") or 8478)
    out_dir = ROOT / "results" / f"ramp_probe_{datetime.now():%Y-%m-%d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"splice_{datetime.now():%H%M%S}.json"
    rows = {}
    try:
        env.reset()                                           # throwaway reset
        log, info, gl = make_policy_lap(env, agent)
        base_t = info.get("race_time_s") if info.get("finished") else None
        print(f"brain alone: {base_t} (glitch {gl})", flush=True)
        rows["brain_alone"] = {"time_s": base_t, "glitch_ticks": gl}
        hrows = {x["t_ms"]: x for x in human["rows"]}
        for H in [int(x) for x in a.handover.split(",")]:
            t0 = time.time()
            log, info, at = splice_lap(env, agent, ev, H)
            h = hrows.get(50 * H)
            res = f"{info['race_time_s']:.2f}s" if info.get("finished") else f"ended {log[-1][1]:.0f} m ({info.get('end')})"
            name = f"H{H}"
            rows[name] = {"time_s": info.get("race_time_s") if info.get("finished") else None,
                          "end_m": round(log[-1][1], 1), "end": info.get("end"), "at_handover": at,
                          "human_there": {"pos": h["pos"], "kmh": h["kmh"]} if h else None}
            print(f"{name:6s} {res:22s} handover {at} | human {rows[name]['human_there']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            out.write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
        print(f"saved {out}")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        env.close()


if __name__ == "__main__":
    main()
