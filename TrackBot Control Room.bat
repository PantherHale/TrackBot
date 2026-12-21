@echo off
rem Double-click me: opens the TrackBot control room in your browser.
rem Keep this black window open while you use it (closing it closes the control room).
cd /d "%~dp0"
echo Starting the TrackBot control room... your browser will open.
echo Keep this window open. Close it when you're done.
".venv\Scripts\python.exe" trackbot\dashboard\serve.py --open
pause
