# memory.py — the bot's DIARY (called a "replay memory" or "replay buffer").
# Every moment of driving is written down here. Later the brain rereads
# random pages of the diary to learn from them.
#
# Version 2: the pages are stored in big pre-made numpy tables (fast) instead
# of a Python list (slow). Same idea, ~10x faster when the diary holds 200,000 pages.
# Version 3: the diary can be saved to disk and reloaded (save/load), so a restart
# doesn't throw away the last 200,000 moments of driving.
# Version 4: a lock, so the driver can write pages while the learner thread reads
# (learner.py): a page is never read half-written.

import os
import threading
from pathlib import Path

import numpy as np


class ReplayMemory:
    def __init__(self, capacity, obs_size):
        # One row per moment. When the diary is full, we wrap around and
        # overwrite the OLDEST page (a "ring buffer").
        self.lock = threading.Lock()      # one thread at a time writes or reads pages
        self.capacity = capacity
        self.states = np.zeros((capacity, obs_size), dtype=np.float32)
        self.next_states = np.zeros((capacity, obs_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.ended = np.zeros(capacity, dtype=np.float32)
        # "discount" = how much the moment AFTER next_state still counts.
        # Normally gamma (0.99). With 3-step returns it's gamma^3. 0 is never stored:
        # a real ending is marked with ended = 1 instead.
        self.discounts = np.zeros(capacity, dtype=np.float32)
        self.pos = 0          # where the next page will be written
        self.size = 0         # how many pages are filled

    def remember(self, state, action, reward, next_state, ended, discount):
        # One "moment" = what I saw, what I did, what score I got,
        # what I saw next, and whether the run really ended (finish / stuck).
        with self.lock:
            i = self.pos
            self.states[i] = state
            self.actions[i] = action
            self.rewards[i] = reward
            self.next_states[i] = next_state
            self.ended[i] = float(ended)
            self.discounts[i] = discount
            self.pos = (self.pos + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        # Pick RANDOM pages, not the latest ones: consecutive moments are
        # almost identical, and learning only from them makes the brain
        # forget everything else. (Fancy indexing copies the rows, so the
        # batch stays intact after the lock is released.)
        with self.lock:
            idx = np.random.randint(0, self.size, size=batch_size)
            return (self.states[idx], self.actions[idx], self.rewards[idx],
                    self.next_states[idx], self.ended[idx], self.discounts[idx])

    def __len__(self):
        # Lets us write len(memory) to ask "how many pages so far?"
        return self.size

    # -- keeping the diary across restarts ----------------------------------------
    # Without this, every restart starts with an EMPTY diary: the brain then rereads
    # only its last few laps and forgets the rest of the track for ~30-60 minutes.
    def _oldest_first(self):
        """Row numbers from the oldest page to the newest (the ring buffer wraps around)."""
        return (self.pos - self.size + np.arange(self.size)) % self.capacity

    def save(self, path):
        """Write every page to one .npz file, oldest first (about 50 MB when full).
        Crash-proof: a side file first, then swapped in one step."""
        path = Path(path)
        tmp = path.with_name(path.stem + ".tmp.npz")     # np.savez wants the .npz ending
        with self.lock:
            i = self._oldest_first()
            np.savez(tmp, states=self.states[i], next_states=self.next_states[i], actions=self.actions[i],
                     rewards=self.rewards[i], ended=self.ended[i], discounts=self.discounts[i])
        from agent import replace_with_retry
        replace_with_retry(tmp, path)

    def load(self, path):
        """Refill the diary from save(). Keeps the NEWEST pages if it holds more than fit.
        A diary from a brain with another number of inputs is ignored (returns 0)."""
        with self.lock, np.load(path) as d:              # plain numbers only: no pickled code
            if d["states"].shape[1:] != self.states.shape[1:]:
                return 0
            n = len(d["actions"])
            keep = slice(max(0, n - self.capacity), n)
            m = min(n, self.capacity)
            self.states[:m] = d["states"][keep]
            self.next_states[:m] = d["next_states"][keep]
            self.actions[:m] = d["actions"][keep]
            self.rewards[:m] = d["rewards"][keep]
            self.ended[:m] = d["ended"][keep]
            self.discounts[:m] = d["discounts"][keep]
            self.size, self.pos = m, m % self.capacity
        return m
