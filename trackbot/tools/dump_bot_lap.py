# dump_bot_lap.py — replay the saved best lap and write its world path (x,y,z, speed, wheels,
# buttons) every 50 ms, in the same format as record_human.py, so the two can be compared.
#   .venv\Scripts\python.exe trackbot\tools\dump_bot_lap.py tm_A01_v3
# Training and record_human.py must be stopped (one connection to the game). Read-only on the run.

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "trackbot"))
from config import Settings                       # noqa: E402
import gamewin                                     # noqa: E402
from envs.tm_bridge import read_car                # noqa: E402
from ramp_probe import decode, run_lap             # noqa: E402  (same folder)


def main():
    run = sys.argv[1]
    best = json.loads((ROOT / "runs" / run / "best_run.json").read_text(encoding="utf-8"))
    cfg = json.loads((ROOT / "runs" / run / "status.json").read_text(encoding="utf-8")).get("config", {})
    settings = Settings()
    settings.techniques = bool(cfg.get("techniques", False))
    settings.vision3d = bool(cfg.get("vision3d", False))
    settings.time_limit_s = best["race_time_s"] + 8
    hwnd, _ = gamewin.find()
    gamewin.wake_quietly(hwnd)
    from envs.tm_env import TrackmaniaEnv
    env = TrackmaniaEnv(settings, line_path=best.get("line") or cfg.get("line"),
                        game_speed=1.8, port=cfg.get("port") or 8478)
    rows = []
    try:
        env.reset()
        env.reset()
        for i, a in enumerate(list(best["actions"]) + [1] * 40):
            _, _, term, trunc, info = env.step(a)
            c = read_car(env.bridge.get_simulation_state())
            s, g, b = decode(a)
            rows.append({"t_ms": (i + 1) * 50, "pos": [round(v, 3) for v in c["position"]],
                         "kmh": round(c["speed_kmh"], 2), "yaw": round(c["yaw"], 4),
                         "wheels": sum(c["wheels_on_ground"]), "slide": sum(c["wheels_sliding"]),
                         "steer": s, "gas": g, "brake": b, "gear": c["gear"],
                         "progress_m": round(info["progress_m"], 1), "lateral_m": round(info["lateral_m"], 2)})
            if term or trunc:
                break
        print("replayed:", info.get("race_time_s"), "finished", info.get("finished"))
    finally:
        env.close()
    out = ROOT / "results" / "human_ramp" / "bot_best_lap.json"
    out.write_text(json.dumps({"race_time_s": info.get("race_time_s"), "rows": rows}), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
