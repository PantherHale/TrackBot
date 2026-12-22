# Connecting TrackBot to Trackmania Nations Forever

About 30 minutes. You need TMNF (free on Steam), **TMLoader** and the **TMInterface 2.1** mod.
TMLoader is unsigned, so Windows will warn you; it is the launcher that the TMInterface author and
the Linesight project both point to. The practice world (`--env sim`) works without any of this.

## 1. Game and account
Start TMNF once from Steam and log in with an **online** account (an offline account gets stuck at
the login screen later). Quit the game.

## 2. TMLoader + TMInterface
1. Install TMLoader from https://tomashu.dev/software/tmloader/ (keep the default install folder).
2. Start TMLoader, let it find your game, then install and tick **TMInterface** (version **2.1.0** is what
   Linesight documents) in your profile, usually called `default`.

## 3. The plugin
Copy `trackbot/tm_plugin/Python_Link.as` into `Documents/TMInterface/Plugins/`
(the folder appears after the first start with TMInterface; create `Plugins` if missing).

## 4. Start the game with the bot's port
Make a shortcut to:

```
"%LOCALAPPDATA%\TMLoader\TMLoader.exe" run TmForever "default" /configstring="set custom_port 8478"
```

In the TMInterface console (`` ` `` key) you should see `Port set to 8478`. Windowed mode, low settings,
and keep the window visible (not minimised) while the bot runs.

## 5. Check, record a line, train
Open a map (e.g. Campaign A01), stay on the start line, then from the repository folder:

```
.venv\Scripts\python.exe trackbot\tm_check.py                 # holds gas, checks axes, prints ALL GOOD
.venv\Scripts\python.exe trackbot\record_line.py A01          # drive one clean lap yourself (speed does not matter)
.venv\Scripts\python.exe trackbot\train.py --env tm --line trackbot\lines\A01.npy --algo trackbot_v3 --set vision3d=true --run-name tm_A01
```

A recorded A01 centre line is already included (`trackbot/lines/A01.npy`). It is used to measure
progress along the track and to describe the road ahead to the bot.

## Troubleshooting
* **Could not reach the plugin on :8478**: the game was not started with the shortcut, or Python Link is not
  loaded (TMInterface Plugins menu → Python Link → reload).
* **The car does not move**: the bot only gets steps while a race is running; be on the track, not in a menu.
* **Plugin errors after upgrading TMInterface**: go back to 2.1.0 / 2.1.1 in TMLoader.
* **Python was force-closed and the game now hangs**: close the game and start it again with the shortcut.
