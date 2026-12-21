"""The WHOLE Trackmania workflow, start to finish, against the stand-in game
(tools/fake_tm_server.py): exactly what you'll do in the morning with the real game.

  1. tm_check.py     -> connects, measures the axes (the stand-in is mirrored: flip_z must be True)
  2. record_line.py  -> the stand-in's autopilot drives a lap, the racing line is saved
  3. train.py --env tm -> a few training runs through tm_env.py + tm_bridge.py
"""
import json
import sys
import threading

import numpy as np

import envs.tm_env as tm_env
import record_line
import tm_check
from tools.fake_tm_server import FakeTrackmania


def test_check_record_train(tmp_path, monkeypatch):
    # Never touch the real calibration / lines folder.
    monkeypatch.setattr(tm_env, "LINES_DIR", tmp_path)
    monkeypatch.setattr(tm_env, "CALIBRATION", tmp_path / "calibration.json")
    monkeypatch.setattr(tm_check, "LINES_DIR", tmp_path)
    monkeypatch.setattr(tm_check, "CALIBRATION", tmp_path / "calibration.json")
    monkeypatch.setattr(record_line, "LINES_DIR", tmp_path)

    game = FakeTrackmania(track_seed=0, autopilot=True, port=0, verbose=False)
    threading.Thread(target=game.serve_forever, daemon=True).start()
    try:
        # 1. connection check + calibration
        tm_check.main(game.port)
        calib = json.loads((tmp_path / "calibration.json").read_text())
        assert calib["measured"] and calib["flip_z"] is True

        # 2. record the racing line (the autopilot plays the human driver)
        monkeypatch.setattr(sys, "argv", ["record_line.py", "standin", str(game.port)])
        record_line.main()
        line = np.load(tmp_path / "standin.npy")
        length = np.linalg.norm(np.diff(line[:, [0, 2]], axis=0), axis=1).sum()
        assert 700 < length < 900                      # the track is ~800 m long

        # 3. a few training runs through the real-game code path
        import logger
        import train
        monkeypatch.setattr(logger, "RUNS_DIR", tmp_path / "runs")
        run_dir = train.train(train.parse_args([
            "--env", "tm", "--quick", "--episodes", "3", "--run-name", "standin",
            "--line", str(tmp_path / "standin.npy"), "--port", str(game.port)]))
        rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
        assert len(rows) == 3 and all(r["steps"] > 0 for r in rows)

        # 4. the best lap's exact inputs were saved, and replay in the game
        best = json.loads((run_dir / "best_run.json").read_text())
        assert best["env"] == "tm" and len(best["actions"]) == best["steps"] > 0
        import replay_best
        replay_best.main([str(run_dir / "best_run.json"), "--port", str(game.port)])

        # 5. watch the trained brain drive the game (no learning, normal speed)
        import watch_tm
        watch_tm.main([str(run_dir / "last.pt"), "--line", str(tmp_path / "standin.npy"),
                       "--laps", "1", "--time-limit", "5", "--port", str(game.port)])
    finally:
        game.server.close()
