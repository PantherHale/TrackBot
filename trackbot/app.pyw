# app.pyw — opens TrackBot Studio as an app (the desktop icon runs this).
#
# 1. If the dashboard server isn't running yet, start it quietly (no black window).
# 2. Open the dashboard in its own app window (Microsoft Edge "app mode": no tabs, no
#    address bar). Falls back to the normal browser if Edge isn't found.
# Closing the window does NOT stop trainings; open the icon again any time.

import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PORT = 8765
URL = f"http://127.0.0.1:{PORT}/#control"
LOG = ROOT / "runs" / "dashboard_server.log"


def server_up():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/runs", timeout=1.5) as r:
            return r.status == 200
    except OSError:
        return False


def start_server():
    pyw = ROOT / ".venv" / "Scripts" / "pythonw.exe"
    py = pyw if pyw.exists() else Path(sys.executable)
    LOG.parent.mkdir(exist_ok=True)
    log = open(LOG, "a", encoding="utf-8")
    flags = 0x00000008 | 0x00000200 | 0x08000000     # DETACHED, NEW_PROCESS_GROUP, NO_WINDOW
    subprocess.Popen([str(py), str(ROOT / "trackbot" / "dashboard" / "serve.py"), "--port", str(PORT)],
                     cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                     creationflags=flags, close_fds=True)
    for _ in range(60):                               # up to ~15 s (the first start loads PyTorch)
        if server_up():
            return True
        time.sleep(0.25)
    return False


def open_window():
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        edge = Path(base or "") / "Microsoft" / "Edge" / "Application" / "msedge.exe"
        if base and edge.exists():
            subprocess.Popen([str(edge), f"--app={URL}", "--window-size=1500,950"], close_fds=True)
            return
    webbrowser.open(URL)


def main():
    if not server_up() and not start_server():
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, f"The dashboard server did not start.\nSee {LOG}",
                                         "TrackBot Studio", 0x10)
        return
    open_window()


if __name__ == "__main__":
    main()
