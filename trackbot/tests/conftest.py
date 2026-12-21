# Lets the tests import the bot's files (config, agent, envs...) by name.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
