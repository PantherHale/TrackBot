# menu.py — a simple numbered menu so you never have to remember commands.
# Started by double-clicking TrackBot.bat in the RL folder.

import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # the RL folder
PY = sys.executable                                 # the .venv python running this menu
RUNS = ROOT / "runs"


def run(args, new_window=False):
    cmd = [PY] + args
    print("\n>", " ".join(str(a) for a in cmd), "\n")
    if new_window:  # the dashboard keeps running in its own window
        subprocess.Popen(cmd, cwd=ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE)
    else:
        try:
            subprocess.run(cmd, cwd=ROOT)
        except KeyboardInterrupt:
            pass


def pick_run(want="best.pt"):
    runs = sorted([d for d in RUNS.glob("*") if (d / want).exists() or (d / "last.pt").exists()],
                  key=lambda d: d.stat().st_mtime, reverse=True)
    if not runs:
        print("No trained brains yet. Train first (option 1).")
        return None
    for i, d in enumerate(runs[:9], 1):
        print(f"  {i}. {d.name}")
    choice = input("Which one? [1] ").strip() or "1"
    d = runs[int(choice) - 1]
    return d / want if (d / want).exists() else d / "last.pt"


def ask(text, default):
    v = input(f"{text} [{default}] ").strip()
    return v or str(default)


MENU = """
==================== TrackBot ====================
 1. Train in the practice world (simulator)
 2. Open the live dashboard (charts in your browser)
 3. Watch a trained brain drive (simulator)
 4. Continue training a saved brain
 5. Try a trained brain on a NEW track (does it adapt?)
 6. Run all automatic tests
 7. Trackmania: check the connection to the game
 8. Trackmania: record your racing line (you drive once)
 9. Trackmania: train on the real game
10. Give a trained brain an EXAM (10 runs vs a hand-written driver)
11. Trackmania: WATCH a trained brain drive in the game (normal speed)
 0. Quit
==================================================
Tip: while training, press Ctrl+C to stop. It saves the brain."""


def main():
    while True:
        print(MENU)
        c = input("Choose a number: ").strip().lstrip("﻿")   # ignore an invisible marker some terminals add
        if c == "1":
            minutes = ask("How many minutes?", 30)
            track = ask("Which track number (any whole number = a different track)?", 0)
            from config import ALGORITHMS
            keys = list(ALGORITHMS)
            for i, k in enumerate(keys, 1):
                print(f"  {i}. {ALGORITHMS[k]['name']}: {ALGORITHMS[k]['about']}")
            algo = keys[int(ask("Which algorithm?", keys.index("double_dqn_nstep") + 1)) - 1]
            name = ask("Name for this run (no spaces)?", f"sim_track{track}_{algo}")
            run(["trackbot/train.py", "--env", "sim", "--minutes", minutes, "--track", track,
                 "--algo", algo, "--run-name", name])
        elif c == "2":
            run(["trackbot/dashboard/serve.py"], new_window=True)
            webbrowser.open("http://127.0.0.1:8765/")
        elif c == "3":
            brain = pick_run("best.pt")
            if brain:
                track = ask("Which track?", 0)
                run(["trackbot/watch_sim.py", str(brain), "--track", track])
        elif c == "4":
            brain = pick_run("last.pt")
            if brain:
                minutes = ask("How many more minutes?", 30)
                track = ask("Which track? (use the same one as before)", 0)
                run(["trackbot/train.py", "--env", "sim", "--resume", str(brain), "--minutes", minutes,
                     "--track", track, "--run-name", brain.parent.name])
        elif c == "5":
            brain = pick_run("best.pt")
            if brain:
                track = ask("New track number?", 5)
                minutes = ask("How many minutes?", 15)
                run(["trackbot/train.py", "--env", "sim", "--resume", str(brain), "--brain-only",
                     "--epsilon", "0.2", "--track", track, "--minutes", minutes,
                     "--run-name", f"transfer_to_track{track}"])
        elif c == "6":
            run(["-m", "pytest", "trackbot/tests", "-q"])
        elif c == "7":
            run(["trackbot/tm_check.py"])
        elif c == "8":
            name = ask("Name of the map (no spaces)?", "A01")
            run(["trackbot/record_line.py", name])
        elif c == "9":
            lines = sorted((ROOT / "trackbot" / "lines").glob("*.npy"))
            if not lines:
                print("No racing line yet: use option 8 first.")
                continue
            for i, l in enumerate(lines, 1):
                print(f"  {i}. {l.stem}")
            l = lines[int(ask("Which line?", 1)) - 1]
            minutes = ask("How many minutes?", 60)
            limit = ask("Max seconds per run (a bit more than a slow lap of your map)?", 60)
            run(["trackbot/train.py", "--env", "tm", "--line", str(l), "--minutes", minutes,
                 "--time-limit", limit, "--run-name", f"tm_{l.stem}"])
        elif c == "10":
            brain = pick_run("best.pt")
            if brain:
                track = ask("Which track?", 0)
                run(["trackbot/evaluate.py", str(brain), "--track", track])
        elif c == "11":
            brain = pick_run("best.pt")
            lines = sorted((ROOT / "trackbot" / "lines").glob("*.npy"))
            if brain and lines:
                for i, l in enumerate(lines, 1):
                    print(f"  {i}. {l.stem}")
                l = lines[int(ask("Which line (the map loaded in the game)?", 1)) - 1]
                laps = ask("How many laps?", 5)
                run(["trackbot/watch_tm.py", str(brain), "--line", str(l), "--laps", laps])
            elif not lines:
                print("No racing line yet: use option 8 first.")
        elif c == "0":
            return
        else:
            print("Type one of the numbers above.")


if __name__ == "__main__":
    main()
