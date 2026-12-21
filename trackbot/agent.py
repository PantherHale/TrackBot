# agent.py — the bot's BRAIN (a DQN: Deep Q-Network).
# The same file drives CartPole, the simulator and the real Trackmania.
# Only two numbers change: how many inputs it sees (CartPole 4, racing 26)
# and how many buttons it can press (CartPole 2, racing 6).
#
# Version 2 adds the two "small add-ons" from the system plan:
#   * Double DQN  — one network PICKS the best next button, the other one
#                   SCORES it. Stops the brain from being over-optimistic.
#   * n-step returns — instead of learning from 1 moment ahead, add up the
#                   real rewards of the next 3 moments, then guess the rest.
#                   Rewards travel back through time 3x faster.
#
# Version 3 adds a second brain, IQNAgent (further down), for the upgrade:
#   * IQN         — learns the whole RANGE of outcomes per button, not just the average.
#   * Munchausen  — adds the brain's own opinion to every reward, so it stops flip-flopping.
#   * resets      — every so often wipes the last layers so old habits can't freeze it.
# The old DQNAgent stays exactly as it was: old runs keep working.
#
# Version 4: lessons can run in their own thread (start_async + learner.py). The driver then
# picks buttons with its own copy of the brain, so the game never waits for a lesson.

import contextlib
import copy
import math
import os
import random
import threading
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from memory import ReplayMemory

torch.set_num_threads(1)  # measured fastest on this laptop (2026-12-07)


def build_network(n_inputs, n_actions, hidden, dueling=False):
    # The neural network: numbers in -> layers of "dials" -> one score per
    # action. The score (a "Q-value") means: "how much total reward do I
    # expect if I press this button now and play well afterwards?"
    if dueling:
        return DuelingNet(n_inputs, n_actions, hidden)
    return nn.Sequential(
        nn.Linear(n_inputs, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, n_actions),
    )



def replace_with_retry(tmp, path, tries=20, wait_s=0.5):
    """os.replace that waits and tries again when Windows says "Access is denied": another
    program (the virus scanner, a backup, a file viewer) can hold the target for a moment.
    2026-12-13 08:51: one such moment crashed the trainer at a routine save. After `tries`
    attempts (10 s) the error is raised as before."""
    import time
    for attempt in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
            time.sleep(wait_s)


class DuelingNet(nn.Module):
    """Dueling DQN (Wang et al., 2016). The last layer is split in two:
         V(s)    = how good is this moment overall?       (1 number)
         A(s, a) = how much better is each button than average? (6 numbers)
       Q(s, a) = V(s) + A(s, a) - mean(A).
    On a long straight every button is about equally good: the brain can learn
    "this moment is great" (V) without having to learn it 6 times, once per button."""

    def __init__(self, n_inputs, n_actions, hidden):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_inputs, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.value = nn.Linear(hidden, 1)
        self.advantage = nn.Linear(hidden, n_actions)

    def forward(self, x):
        h = self.body(x)
        a = self.advantage(h)
        return self.value(h) + a - a.mean(dim=-1, keepdim=True)


class DQNAgent:
    def __init__(self, n_inputs, n_actions, hidden=256, lr=5e-4, gamma=0.99,
                 memory_size=50_000, batch_size=64, learn_start=1_000,
                 eps_start=1.0, eps_end=0.05, eps_decay_steps=10_000,
                 target_every=500, n_step=1, double_dqn=False, dueling=False):
        self.n_inputs = n_inputs
        self.hidden = hidden
        self.dueling = dueling
        self.n_actions = n_actions
        self.gamma = gamma                  # how much the future matters
        self.batch_size = batch_size        # diary pages reread per lesson
        self.learn_start = learn_start      # fill the diary a bit first
        self.target_every = target_every    # refresh the frozen copy
        self.n_step = n_step                # how many real rewards to add up
        self.double_dqn = double_dqn

        # Exploration: epsilon = chance of pressing a RANDOM button.
        # Starts at 100% (knows nothing), shrinks to eps_end.
        self.epsilon = eps_start
        self.eps_end = eps_end
        self.eps_step = (eps_start - eps_end) / eps_decay_steps

        # Two copies of the network. q_net learns every step.
        # target_net is a frozen copy used to compute the "right answers",
        # so the answers don't wobble while the student is learning.
        self.q_net = self._make_net()
        self.target_net = self._make_net()
        self.target_net.load_state_dict(self.q_net.state_dict())

        # The optimizer is the mechanic that turns the dials.
        self.lr = lr
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.memory = ReplayMemory(memory_size, n_inputs)
        self.recent = deque()     # the last few moments, waiting to become n-step pages
        self.steps = 0            # game steps seen
        self.learn_steps = 0      # lessons done
        # Lessons in their own thread (start_async): off until switched on. Until then the
        # driver and the lessons share q_net, exactly as before.
        self.async_learning = False
        self.actor_net = None                     # the driver's own copy of the brain
        self.act_lock = contextlib.nullcontext()  # guards that copy while it is refreshed
        self.seen_inputs = None                   # inputs seen since the last lesson (Brain v3)

    def _make_net(self):
        return build_network(self.n_inputs, self.n_actions, self.hidden, self.dueling)

    @classmethod
    def from_settings(cls, settings, n_inputs, n_actions):
        """Build the brain the settings ask for: IQNAgent if settings.iqn, else the classic DQN."""
        s = settings
        common = dict(hidden=s.hidden, lr=s.lr, gamma=s.gamma,
                      memory_size=s.memory_size, batch_size=s.batch_size,
                      learn_start=s.learn_start, eps_start=s.eps_start, eps_end=s.eps_end,
                      eps_decay_steps=s.eps_decay_steps, target_every=s.target_every,
                      n_step=s.n_step, double_dqn=s.double_dqn, dueling=s.dueling)
        if getattr(s, "iqn", False):
            return IQNAgent(n_inputs, n_actions, n_quantiles=s.n_quantiles, munchausen=s.munchausen,
                            m_alpha=s.m_alpha, m_tau=s.m_tau, reset_every=s.reset_every,
                            brain=getattr(s, "brain", "mlp"), simba_blocks=getattr(s, "simba_blocks", 2),
                            spr_weight=getattr(s, "spr_weight", 0.0),
                            sil_weight=getattr(s, "sil_weight", 0.0),
                            margin_weight=getattr(s, "margin_weight", 0.0),
                            demo_margin=getattr(s, "demo_margin", 0.03), **common)
        return DQNAgent(n_inputs, n_actions, **common)

    # ------------------------------------------------------------- acting
    def act(self, state, greedy=False):
        # Explore (random button) or exploit (best-scoring button).
        # greedy=True is for "exam" runs: never press random buttons.
        if not greedy and random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        return int(self.q_values(state).argmax())

    @property
    def driver(self):
        """The brain that picks the buttons: q_net itself, or its own copy once lessons run in
        their own thread (start_async)."""
        return self.actor_net if self.async_learning else self.q_net

    def q_values(self, state):
        with torch.no_grad(), self.act_lock:  # just asking, not learning: skip the maths
            return self.driver(torch.as_tensor(state, dtype=torch.float32)).numpy()

    def peek(self, state, cells=16):
        """For the dashboard's brain view: the button scores plus a sample of the
        brain cells (neurons) in both hidden layers, as plain lists."""
        with self.act_lock:
            net = self.driver
            body = net.body if isinstance(net, (DuelingNet, IQNNet)) else net[:4]
            with torch.no_grad():
                x = torch.as_tensor(state, dtype=torch.float32)
                if isinstance(body, SimbaBody):          # Brain v3: first layer + final cells
                    h1, h2 = body.trace(x)
                else:
                    h1 = body[:2](x)
                    h2 = body[2:4](h1)
            pick = torch.linspace(0, h1.shape[-1] - 1, cells).long()
            return self.q_values(state), h1[pick].numpy(), h2[pick].numpy()

    # ------------------------------------------------------------- lessons in their own thread
    def start_async(self):
        """Lessons move to their own thread (learner.py). From here on the driver picks buttons
        with its own copy of the brain, refreshed after every lesson, so picking a button
        never waits for a lesson. Call it once the brain is loaded (or grown)."""
        self.actor_net = copy.deepcopy(self.q_net).requires_grad_(False)
        self.act_lock = threading.RLock()        # RLock: peek() asks q_values() while holding it
        self.seen_inputs = deque()
        self.async_learning = True

    def _refresh_driver(self):
        """After a lesson: copy what was learned into the driver's copy (about 1 ms)."""
        if self.async_learning:
            with self.act_lock:
                self.actor_net.load_state_dict(self.q_net.state_dict())

    def _measure_seen_inputs(self):
        """Brain v3 measures every input it sees (IQNAgent). The classic brain doesn't."""

    # ------------------------------------------------------------- remembering
    def remember(self, state, action, reward, next_state, terminated, truncated=False):
        # Called once per game step. Also shrinks the randomness a little.
        self.steps += 1
        self.epsilon = max(self.eps_end, self.epsilon - self.eps_step)

        self.recent.append((state, action, reward))
        if terminated or truncated:
            # The run is over: turn every waiting moment into a page now.
            while self.recent:
                self._write_page(next_state, terminated)
                self.recent.popleft()
        elif len(self.recent) == self.n_step:
            self._write_page(next_state, False)
            self.recent.popleft()

    def _write_page(self, last_next_state, ended):
        # n-step page: start state + action, the SUM of the next rewards
        # (each one counted a bit less: 1, 0.99, 0.98...), and the state we
        # landed in. The rest of the future is guessed by the brain, discounted
        # by gamma^k where k = how many real rewards we added up.
        total, k = 0.0, 0
        for (_, _, r) in self.recent:
            total += (self.gamma ** k) * r
            k += 1
        s0, a0, _ = self.recent[0]
        self.memory.remember(s0, a0, total, last_next_state, ended, self.gamma ** k)

    # ------------------------------------------------------------- learning
    def learn(self):
        """One lesson from a random batch of diary pages. Returns (loss, mean Q) or None."""
        if len(self.memory) < self.learn_start:
            return None
        self.learn_steps += 1

        s, a, r, s2, ended, discount = (torch.as_tensor(x) for x in
                                        self.memory.sample(self.batch_size))

        # 1. What the brain currently predicts for the buttons it pressed.
        q_all = self.q_net(s)
        predicted = q_all.gather(1, a.unsqueeze(1)).squeeze(1)

        # 2. The "right answer" (Bellman equation):
        #    rewards collected + discount x value of where we landed.
        #    If the run ENDED there is no future, so (1 - ended) = 0.
        with torch.no_grad():
            if self.double_dqn:
                # Double DQN: the learning brain PICKS the best next button,
                # the frozen brain SCORES it. Two opinions = less over-optimism.
                best_action = self.q_net(s2).argmax(1, keepdim=True)
                best_next = self.target_net(s2).gather(1, best_action).squeeze(1)
            else:
                best_next = self.target_net(s2).max(1).values
            target = r + discount * best_next * (1 - ended)

        # 3. How wrong was it? Then turn the dials to be less wrong.
        loss = nn.functional.smooth_l1_loss(predicted, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)   # no giant dial turns
        self.optimizer.step()

        # 4. Every few thousand lessons, refresh the frozen copy.
        if self.learn_steps % self.target_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        self._refresh_driver()
        return loss.item(), q_all.mean().item()

    # ------------------------------------------------------------- saving
    def arch(self):
        return {"hidden": self.hidden, "dueling": self.dueling}

    def save(self, path, extra=None):
        # Saves EVERYTHING needed to continue training later (not the diary:
        # it's big, and refills quickly).
        # Crash-proof: write to a side file first, then swap it in one step. A power cut
        # mid-save leaves the old file untouched instead of a half-written one.
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        self._measure_seen_inputs()      # (lessons in their own thread: count the last inputs too)
        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "steps": self.steps,
            "learn_steps": self.learn_steps,
            "shape": [self.n_inputs, self.n_actions],
            "arch": self.arch(),                                        # what kind of brain this is
            "extra": extra or {},
        }, tmp)
        replace_with_retry(tmp, path)

    @classmethod
    def for_driving(cls, path, n_inputs, n_actions):
        """Load a saved brain just to DRIVE (exams, watching): right shape, no learning.
        The file's own shape wins over n_inputs/n_actions (a technique brain is 31 -> 12)."""
        arch = cls.read_arch(path)
        n_inputs, n_actions = cls.read_shape(path) or (n_inputs, n_actions)
        if arch.get("iqn"):
            agent = IQNAgent(n_inputs, n_actions, hidden=arch["hidden"], memory_size=1,
                             brain=arch.get("brain", "mlp"), simba_blocks=arch.get("simba_blocks", 2),
                             spr_weight=1.0 if arch.get("spr") else 0.0)
        else:
            agent = DQNAgent(n_inputs, n_actions, hidden=arch["hidden"], dueling=arch["dueling"], memory_size=1)
        agent.load(path, weights_only_brain=True)
        agent.epsilon = 0.0
        return agent

    @staticmethod
    def read_arch(path):
        """What kind of brain is saved in this file? (old files: plain 256, not dueling)"""
        data = torch.load(path, weights_only=False)
        if isinstance(data, dict) and "arch" in data:
            return data["arch"]
        return {"hidden": 256, "dueling": False}

    @staticmethod
    def read_shape(path):
        """(inputs, buttons) of a saved brain, or None for very old files that didn't record it."""
        data = torch.load(path, weights_only=False)
        if isinstance(data, dict) and "shape" in data:
            return tuple(int(n) for n in data["shape"])
        return None

    @staticmethod
    def read_extra(path):
        """The notes saved next to the brain (episode, best exam, algorithm settings)."""
        data = torch.load(path, weights_only=False)
        return data.get("extra", {}) if isinstance(data, dict) else {}

    def warm_start(self, path):
        """Copy the two learned body layers (26 -> 256 -> 256) of another saved brain into this
        one. They already 'understand' the road; only the new parts start from zero.
        Returns how many layers were copied (0 if the shapes don't match)."""
        data = torch.load(path, weights_only=False)
        old = data["q_net"] if isinstance(data, dict) and "q_net" in data else data
        prefix = "body." if any(k.startswith("body.") for k in old) else ""
        body = self.q_net.body if hasattr(self.q_net, "body") else self.q_net
        if isinstance(body, SimbaBody):                    # a different body: nothing fits
            return 0
        copied = 0
        for i in (0, 2):                                   # the two Linear layers of the body
            w, b = old.get(f"{prefix}{i}.weight"), old.get(f"{prefix}{i}.bias")
            if w is not None and w.shape == body[i].weight.shape:
                with torch.no_grad():
                    body[i].weight.copy_(w); body[i].bias.copy_(b)
                copied += 1
        self.target_net.load_state_dict(self.q_net.state_dict())
        return copied

    def grow_from(self, path, new_button_margin=0.05):
        """Brain surgery: load a SMALLER saved brain of the same kind (e.g. 26 inputs, 6 buttons)
        into this bigger one (31 inputs, 12 buttons), keeping everything it learned.
          * new inputs:  their dials in the first layer start at 0, so at first the brain
                         ignores them and drives exactly as before; learning turns them up.
          * new buttons: each starts as a copy of its twin without the brake (button 6 copies
                         button 0, 7 copies 1...), scored new_button_margin lower, so the old
                         habits still win until the brake has proved itself.
          * every other layer has the same shape and is copied as it is.
        Returns the old (inputs, buttons)."""
        data = torch.load(path, weights_only=False)
        old = data["q_net"] if isinstance(data, dict) and "q_net" in data else data
        new = self.q_net.state_dict()
        first = next(k for k in new if k.endswith("weight"))          # the input layer
        out = "advantage" if "advantage.weight" in new else \
            next(k for k in reversed(list(new)) if k.endswith("weight")).rsplit(".", 1)[0]
        grown = {}
        for k, t in new.items():
            o = old.get(k)
            if o is None:
                raise ValueError(f"{path} has no '{k}': not the same kind of brain")
            if o.shape == t.shape:
                grown[k] = o.clone()
            elif k.endswith(("norm.mean", "norm.var")) and o.shape[0] < t.shape[0]:
                g = t.clone()                                           # SimBa input measurements:
                g[:o.shape[0]] = o                                      # new inputs start at 0 / 1
                grown[k] = g
            elif k == first and o.shape[0] == t.shape[0] and o.shape[1] < t.shape[1]:
                g = torch.zeros_like(t)
                g[:, :o.shape[1]] = o                                   # old inputs, same places
                grown[k] = g
            elif k.startswith(out + ".") and o.shape[0] < t.shape[0] and o.shape[1:] == t.shape[1:]:
                n_old = o.shape[0]
                g = o[torch.arange(t.shape[0]) % n_old].clone()         # button i copies i % 6
                if k.endswith("bias"):
                    g[n_old:] -= new_button_margin
                grown[k] = g
            else:
                raise ValueError(f"cannot grow '{k}' from {tuple(o.shape)} to {tuple(t.shape)}")
        self.q_net.load_state_dict(grown)
        self.target_net.load_state_dict(grown)
        if isinstance(data, dict):
            self.learn_steps = data.get("learn_steps", 0)     # keeps the reset schedule in step
            self.steps = data.get("steps", self.steps)        # the step count carries on...
            self.epsilon = data.get("epsilon", self.epsilon)  # ...and its randomness (train.py raises
                                                              #    it again when new buttons need trying)
            if "optimizer" in data:
                self._grow_optimizer(data["optimizer"], first, out)
        return old[first].shape[1], old[out + ".weight"].shape[0]

    def _grow_optimizer(self, old_opt, first, out):
        """Carry the optimizer's memory over too, grown the same way as the dials.
        Adam remembers, for every dial, its recent push (exp_avg) and how bumpy that push
        has been (exp_avg_sq). A FRESH Adam has no memory, so its first few thousand turns
        are full-size for every dial at once: the trained brain gets shaken (it then brakes
        everywhere). With the memory carried over, the old dials keep their calm, careful
        steps; only the brand-new dials (brake inputs, brake buttons) start from zero."""
        names = [n for n, _ in self.q_net.named_parameters()]
        params = dict(self.q_net.named_parameters())
        old_state = old_opt.get("state", {})
        for i, name in enumerate(names):
            st = old_state.get(i)
            if not st or "exp_avg" not in st:
                continue
            p = params[name]
            new_st = {"step": st["step"].clone() if torch.is_tensor(st["step"]) else st["step"]}
            for k in ("exp_avg", "exp_avg_sq"):
                o = st[k]
                if o.shape == p.shape:
                    g = o.clone()
                elif name == first:
                    g = torch.zeros_like(p); g[:, :o.shape[1]] = o
                elif name.startswith(out + "."):
                    g = o[torch.arange(p.shape[0]) % o.shape[0]].clone()
                else:
                    continue
                new_st[k] = g
            if "exp_avg" in new_st and "exp_avg_sq" in new_st:
                self.optimizer.state[p] = new_st

    def load(self, path, weights_only_brain=False):
        data = torch.load(path, weights_only=False)
        if "q_net" not in data:                    # old format: just the network
            self.q_net.load_state_dict(data)
            self.target_net.load_state_dict(data)
            return {}
        self.q_net.load_state_dict(data["q_net"])
        self.target_net.load_state_dict(data["target_net"])
        if not weights_only_brain:
            self.optimizer.load_state_dict(data["optimizer"])
            for group in self.optimizer.param_groups:     # the saved optimizer remembers its old
                group["lr"] = self.lr                      # learning rate: the configured one wins
            self.epsilon = data["epsilon"]
            self.steps = data["steps"]
            self.learn_steps = data["learn_steps"]
        return data.get("extra", {})


# =============================================================================
#  The upgrade: IQN + Munchausen + resets
# =============================================================================

# =============================================================================
#  Brain v3: the SimBa body (Lee et al., "SimBa: Simplicity Bias for Scaling Up
#  Parameters in Deep Reinforcement Learning", ICLR 2025)
# =============================================================================

class RunningNorm(nn.Module):
    """Part 1 of SimBa: keeps a running average and spread of every input number, and
    rescales each input to "average 0, spread 1" before the brain sees it.
    The numbers are measured while driving, not learned, so they live in 'buffers'
    (saved with the brain, but never turned by the optimizer)."""

    def __init__(self, n, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(n))
        self.register_buffer("var", torch.ones(n))
        self.register_buffer("count", torch.zeros(()))

    @torch.no_grad()
    def update(self, x):
        """Fold a batch of inputs [B, n] into the running numbers (Chan et al.'s parallel
        formula: exact, whatever the batch sizes)."""
        x = x.reshape(-1, self.mean.shape[0]).float()
        b = x.shape[0]
        b_mean, b_var = x.mean(0), x.var(0, unbiased=False)
        total = self.count + b
        delta = b_mean - self.mean
        self.mean += delta * b / total
        self.var = (self.var * self.count + b_var * b + delta ** 2 * self.count * b / total) / total
        self.count = total

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps)


class ResidualBlock(nn.Module):
    """Part 2 of SimBa: out = x + MLP(LayerNorm(x)). The '+ x' is a shortcut: the input
    passes straight through, and the MLP only learns a CORRECTION on top. So the block
    starts out simple (close to doing nothing) and only gets complicated where it helps.
    The MLP widens to 4x (256 -> 1024 -> 256), like a Transformer's feed-forward part."""

    def __init__(self, hidden, expand=4):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden * expand), nn.ReLU(),
                                 nn.Linear(hidden * expand, hidden))

    def forward(self, x):
        return x + self.mlp(self.norm(x))


class SimbaBody(nn.Module):
    """The SimBa body: normalize inputs -> one layer to 256 -> residual blocks ->
    Part 3: a final LayerNorm, which keeps the 256 numbers at a steady size however
    long training runs (big drifting numbers are one cause of a brain going stale)."""

    def __init__(self, n_inputs, hidden, blocks=2):
        super().__init__()
        self.norm = RunningNorm(n_inputs)
        self.inp = nn.Linear(n_inputs, hidden)
        self.blocks = nn.Sequential(*[ResidualBlock(hidden) for _ in range(blocks)])
        self.out_norm = nn.LayerNorm(hidden)

    def forward(self, x):
        return self.out_norm(self.blocks(self.inp(self.norm(x))))

    def trace(self, x):
        """For the dashboard's brain view: the first layer's cells and the final cells."""
        h1 = self.inp(self.norm(x))
        return h1, self.out_norm(self.blocks(h1))


class IQNNet(nn.Module):
    """Implicit Quantile Network (Dabney et al., 2018), with a dueling head.

    The old brain answers: "pressing button a here is worth Q on AVERAGE".
    This brain gets a second input, tau (a number from 0 to 1), and answers:
    "pressing button a here is worth Z in the tau-th luckiest case".
        tau = 0.1 -> a bad-luck outcome, tau = 0.5 -> the typical one, tau = 0.9 -> a lucky one.
    Asking with many taus shows the whole spread of outcomes; their average is the old Q.

        26 inputs -> body (256 -> 256) ------------------.
                                                          x (multiply) -> head 256 -> V + A -> 6 buttons
        tau -> 64 cosines -> 256 -------------------------'
    """

    def __init__(self, n_inputs, n_actions, hidden, n_cos=64, brain="mlp", blocks=2, spr=False):
        super().__init__()
        self.n_actions = n_actions
        if brain == "simba":                 # Brain v3: SimBa body
            self.body = SimbaBody(n_inputs, hidden, blocks)
        else:
            # Same shape as the old brain's body, so a warm start can copy it in.
            self.body = nn.Sequential(nn.Linear(n_inputs, hidden), nn.ReLU(),
                                      nn.Linear(hidden, hidden), nn.ReLU())
        if spr:
            # Self-prediction: from "what I see now" + "the button I press", guess what
            # the body will see 3 steps later. transition = the guess, predictor = a small
            # extra layer only the student side has (it keeps the guess from collapsing
            # to "everything looks the same", the trick from BYOL / SPR).
            self.transition = nn.Sequential(nn.Linear(hidden + n_actions, hidden), nn.ReLU(),
                                            nn.Linear(hidden, hidden))
            self.predictor = nn.Linear(hidden, hidden)
        # tau is ONE number: too little for the brain to use. Turn it into 64 waves
        # cos(pi * i * tau), i = 0..63 (slow waves and fast waves), then into 256 numbers.
        self.register_buffer("freqs", torch.arange(n_cos, dtype=torch.float32) * math.pi)
        self.tau_embed = nn.Sequential(nn.Linear(n_cos, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU())
        self.value = nn.Linear(hidden, 1)                  # how good is this moment (at this luck)
        self.advantage = nn.Linear(hidden, n_actions)      # how much better is each button

    def forward(self, x, taus, h=None):
        """x: [batch, 26] situations, taus: [batch, N] luck levels -> [batch, N, 6] outcomes.
        h: the body's output for x, if it was already computed (saves running it twice)."""
        if h is None:
            h = self.body(x)                                        # [B, 256]
        waves = torch.cos(taus.unsqueeze(-1) * self.freqs)          # [B, N, 64]
        e = self.tau_embed(waves)                                   # [B, N, 256]
        z = self.head(h.unsqueeze(1) * e)                           # mix "situation" with "luck"
        a = self.advantage(z)
        return self.value(z) + a - a.mean(dim=-1, keepdim=True)     # dueling, like DuelingNet

    def resettable(self):
        """The 'last layers' a primacy-bias reset wipes: everything after the body."""
        return [self.head[0], self.value, self.advantage]

    def predict_next(self, h, actions):
        """Self-prediction: the guess of the body's output 3 steps later, for body output h
        and the buttons pressed. actions: [B] button numbers -> [B, 256]."""
        onehot = nn.functional.one_hot(actions, self.n_actions).float()   # button 2 -> [0,0,1,0..]
        return self.predictor(self.transition(torch.cat([h, onehot], dim=1)))


class IQNAgent(DQNAgent):
    """Same job as DQNAgent (act, remember, learn, save), with a distributional brain.

    Three switches on top of IQN:
      munchausen=True  -> Munchausen-IQN (Vieillard et al., 2020)
      reset_every=N    -> primacy-bias resets every N lessons (Nikishin et al., 2022)
      double_dqn=True  -> (without Munchausen) the learning brain picks the next button
    Remembering (n-step pages) and exploring (epsilon) are inherited unchanged."""

    ACT_TAUS = 32            # luck levels averaged when DRIVING (fixed, evenly spaced)
    SIL_BATCH = 32           # moments of the best lap reread per lesson (self-imitation)
    MARGIN_BATCH = 16        # moments of the best lap reread per lesson (best-lap lesson),
                             # scored at the driver's own 32 luck levels (see margin_error)

    def __init__(self, n_inputs, n_actions, hidden=256, n_quantiles=8, munchausen=False,
                 m_alpha=0.9, m_tau=0.03, m_clip=-1.0, reset_every=0, kappa=1.0,
                 brain="mlp", simba_blocks=2, spr_weight=0.0, sil_weight=0.0,
                 margin_weight=0.0, demo_margin=0.03, **kw):
        kw["dueling"] = True                     # IQN here always has the dueling head
        self.brain, self.simba_blocks = brain, simba_blocks     # Brain v3: which body
        self.spr_weight = spr_weight             # Brain v3: weight of the self-prediction lesson
        self.spr_loss = None                     # last self-prediction error (for the log)
        self.sil_weight = sil_weight             # weight of the self-imitation lesson (0 = off)
        self.sil_loss = None                     # last self-imitation error (for the log)
        self.margin_weight = margin_weight       # weight of the best-lap lesson (0 = off)
        self.demo_margin = demo_margin           # by how much the best lap's button must win
        self.margin_loss = None                  # last best-lap error (for the log)
        self.demo = None                         # the best lap: (what it saw, buttons, earned)
        # Each IQN lesson pushes 8x more rows through the brain than DQN, so it uses more than
        # 1 CPU thread. Measured 2026-12-10 with Brain v3 (SimBa + self-prediction) on this
        # laptop: 2 threads 27-29 ms per lesson, 1 thread 35, 3 threads 37, 4 threads 33-39,
        # 8 threads 36-45 (its small cores slow the others down). DQN stays on 1.
        torch.set_num_threads(2)
        self.n_quantiles = n_quantiles           # luck levels sampled per lesson
        self.munchausen = munchausen
        self.m_alpha, self.m_tau, self.m_clip = m_alpha, m_tau, m_clip
        self.reset_every = reset_every
        self.kappa = kappa                       # Huber loss: small errors squared, big ones linear
        self.resets = 0
        super().__init__(n_inputs, n_actions, hidden=hidden, **kw)
        # 32 evenly spaced luck levels: 1/64, 3/64, ... 63/64. Fixed, so driving is repeatable.
        self.act_taus = (torch.arange(self.ACT_TAUS, dtype=torch.float32) + 0.5) / self.ACT_TAUS

    def _make_net(self):
        return IQNNet(self.n_inputs, self.n_actions, self.hidden, brain=self.brain,
                      blocks=self.simba_blocks, spr=self.spr_weight > 0)

    def arch(self):
        a = {"hidden": self.hidden, "dueling": True, "iqn": True}
        if self.brain != "mlp" or self.spr_weight > 0:      # old brains keep their old label
            a.update(brain=self.brain, simba_blocks=self.simba_blocks, spr=self.spr_weight > 0)
        return a

    def remember(self, state, action, reward, next_state, terminated, truncated=False):
        """As before, plus: a SimBa body measures every input it sees (running average/spread).
        With lessons in their own thread, the driver only queues the input and the learner
        measures it at its next lesson, so the brain never changes under a running lesson."""
        if self.brain == "simba":
            if self.async_learning:
                self.seen_inputs.append(np.array(state, dtype=np.float32))
            else:
                self.q_net.body.norm.update(torch.as_tensor(state, dtype=torch.float32))
        super().remember(state, action, reward, next_state, terminated, truncated)

    def _measure_seen_inputs(self):
        """Fold the queued inputs into the running average and spread, all at once (Chan's
        formula gives exactly what one-by-one would)."""
        if not self.seen_inputs:
            return
        seen = [self.seen_inputs.popleft() for _ in range(len(self.seen_inputs))]
        self.q_net.body.norm.update(torch.as_tensor(np.stack(seen)))

    # ------------------------------------------------------------- acting
    def _mean_q(self, net, s):
        """Q = the average outcome over the 32 fixed luck levels. s: [B, 26] -> [B, 6]."""
        taus = self.act_taus.expand(s.shape[0], -1)
        return net(s, taus).mean(dim=1)

    def q_values(self, state):
        with torch.no_grad(), self.act_lock:
            s = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            return self._mean_q(self.driver, s)[0].numpy()

    # ------------------------------------------------------------- self-imitation
    def set_demo(self, states, actions, returns):
        """The best lap so far, as lessons: what it saw at each moment, the button it pressed,
        and the discounted reward it REALLY collected from there to the finish."""
        self.demo = (torch.as_tensor(np.asarray(states), dtype=torch.float32),
                     torch.as_tensor(np.asarray(actions), dtype=torch.int64),
                     torch.as_tensor(np.asarray(returns), dtype=torch.float32))

    def demo_agreement(self):
        """Share of the best lap's moments where the brain would press the same button (0-1)."""
        if self.demo is None:
            return None
        s, a, _ = self.demo
        with torch.no_grad(), self.act_lock:
            return float((self._mean_q(self.driver, s).argmax(1) == a).float().mean())

    def margin_error(self, states, buttons):
        """The best-lap lesson's error for these moments of the lap (0 = nothing to fix).
        The buttons are scored exactly as the driver scores them: the same 32 fixed luck
        levels (_mean_q). Until 2026-12-10 the lesson used 8 coarser ones (the unluckiest
        1 in 16, not 1 in 64), to be cheaper. A button with a rare disaster then looked fine
        to the lesson but not to the driver: the lesson saw nothing to fix while the driver
        pressed another button, and the lap's choice slipped away (run tm_A01_v3: agreement
        97 % for the driver, 99.6 % for the lesson; the exams drifted to a slower jump)."""
        q = self._mean_q(self.q_net, states)                                   # [k, buttons]
        q_lap = q.gather(1, buttons.unsqueeze(1)).squeeze(1)                    # [k]
        margins = torch.full_like(q, self.demo_margin)
        margins.scatter_(1, buttons.unsqueeze(1), 0.0)                         # its own button: no margin
        return ((q + margins).max(dim=1).values - q_lap).mean()

    # ------------------------------------------------------------- learning
    def learn(self):
        """One lesson. Returns (loss, mean Q) or None, like DQNAgent.learn."""
        self._measure_seen_inputs()      # (lessons in their own thread: the inputs queued meanwhile)
        if len(self.memory) < self.learn_start:
            return None
        self.learn_steps += 1
        s, a, r, s2, ended, discount = (torch.as_tensor(x) for x in
                                        self.memory.sample(self.batch_size))
        B, N = s.shape[0], self.n_quantiles
        if self.brain == "simba":
            # the frozen copy uses the same input measurements as the learner
            self.target_net.body.norm.load_state_dict(self.q_net.body.norm.state_dict())

        # 1. Prediction: the outcome of the button pressed, at N random luck levels.
        taus = torch.rand(B, N)
        h = self.q_net.body(s)                                        # what it "sees" now [B, 256]
        z = self.q_net(s, taus, h=h)                                  # [B, N, 6]
        z_pressed = z.gather(2, a.view(B, 1, 1).expand(B, N, 1)).squeeze(2)   # [B, N]

        # 2. The "right answers": N new luck levels for the moment we landed in.
        with torch.no_grad():
            taus2 = torch.rand(B, N)
            h2 = self.target_net.body(s2)                             # what it saw 3 steps later
            z2 = self.target_net(s2, taus2, h=h2)                     # [B, N, 6]
            alive = (discount * (1 - ended)).unsqueeze(1)             # 0 if the run ended
            if self.munchausen:
                # Munchausen: the brain's opinion becomes a "policy" pi = softmax(Q / m_tau):
                # a high-Q button gets most of the probability, a bad one almost none.
                # (Q is the average over the 8 luck levels already sampled: cheap, and what the
                #  paper's reference code does. 32 fixed levels are only used for driving.)
                q2 = z2.mean(dim=1)                                   # [B, 6]
                logpi2 = torch.log_softmax(q2 / self.m_tau, dim=1)
                pi2 = logpi2.exp()
                # (a) next moment: the average over buttons, weighted by pi, minus a little
                #     for "certainty" (keeps a bit of doubt until the brain is sure).
                next_z = (pi2.unsqueeze(1) * (z2 - self.m_tau * logpi2.unsqueeze(1))).sum(2)
                # (b) the Munchausen bonus: m_alpha * m_tau * log pi(pressed button).
                #     log pi is ~0 for the trusted button and very negative for a bad one,
                #     so this is a small PENALTY for pressing buttons it doesn't believe in.
                #     Clipped at m_clip so one silly button can't blow up the numbers.
                q_now = self.target_net(s, taus2).mean(dim=1)         # [B, 6]
                logpi = torch.log_softmax(q_now / self.m_tau, dim=1)
                bonus = self.m_alpha * self.m_tau * logpi.gather(1, a.unsqueeze(1)).squeeze(1).clamp(self.m_clip, 0.0)
                target = (r + bonus).unsqueeze(1) + alive * next_z    # [B, N]
            else:
                picker_z = self.q_net(s2, taus2) if self.double_dqn else z2
                best = picker_z.mean(dim=1).argmax(1)                 # Double: learner picks...
                next_z = z2.gather(2, best.view(B, 1, 1).expand(B, N, 1)).squeeze(2)  # ...frozen scores
                target = r.unsqueeze(1) + alive * next_z

        # 3. Quantile Huber loss: compare EVERY prediction with EVERY right answer (N x N).
        #    For luck level tau, guessing too low costs tau, guessing too high costs (1 - tau).
        #    So tau = 0.9 is pushed up to where 90 % of the answers are below it.
        err = target.unsqueeze(1) - z_pressed.unsqueeze(2)            # [B, N, N]
        abs_err = err.abs()
        huber = torch.where(abs_err <= self.kappa, 0.5 * err ** 2, self.kappa * (abs_err - 0.5 * self.kappa))
        weight = (taus.unsqueeze(2) - (err.detach() < 0).float()).abs()
        loss = (weight * huber / self.kappa).mean(2).sum(1).mean()

        # 4. Brain v3, self-prediction lesson: from what it sees now + the button it pressed,
        #    guess what the frozen copy's body sees 3 steps later. Scored by direction only
        #    (cosine similarity, 1 = same direction): error = 2 - 2 x cosine, 0 when perfect.
        #    The guess can only be good if the body has understood how the car moves, so this
        #    lesson teaches the body physics, even on steps where the reward says little.
        if self.spr_weight > 0:
            guess = nn.functional.normalize(self.q_net.predict_next(h, a), dim=1)
            truth = nn.functional.normalize(h2, dim=1)                # no_grad above: a fixed target
            spr = (2 - 2 * (guess * truth).sum(1)).mean()
            self.spr_loss = spr.item()
            loss = loss + self.spr_weight * spr

        # 5. Self-imitation lesson (Oh et al., "Self-Imitation Learning", 2018). The best lap
        #    really earned G from each of its moments, so its button there is worth AT LEAST G.
        #    The lesson only pulls UP, and only where the brain thinks less: max(0, G - Q)^2.
        #    Where the brain already expects more (it found something better), it does nothing.
        #    (Measured 2026-12-10: with Munchausen on, the brain's scores include a small bonus
        #     for keeping options open, so they sit above G almost everywhere and this lesson
        #     stays near 0. The best-lap lesson below does not compare with G at all.)
        if self.demo is not None and self.sil_weight > 0:
            ds, da, dg = self.demo
            pick = torch.randint(len(da), (self.SIL_BATCH,))
            q_demo = self.q_net(ds[pick], torch.rand(len(pick), N)).mean(dim=1)      # [k, buttons]
            q_pressed = q_demo.gather(1, da[pick].unsqueeze(1)).squeeze(1)          # [k]
            short = (dg[pick] - q_pressed).clamp(min=0.0)                           # how much it underrates them
            sil = 0.5 * (short ** 2).mean()
            self.sil_loss = sil.item()
            loss = loss + self.sil_weight * sil

        # 6. Best-lap lesson (large margin: Hester et al., "Deep Q-learning from
        #    Demonstrations", 2018). In the best lap's own moments, its button must score at
        #    least demo_margin above every other button. Score gaps between buttons are tiny
        #    (median ~0.007), so a few thousand ordinary lessons can quietly change the favourite
        #    button and the driving slides back. This lesson keeps the best lap's choices on top
        #    until a better lap replaces it.
        #    error = the highest of (score + margin) over the buttons, with margin 0 for the
        #            lap's own button, minus the score of the lap's button.
        #    It is 0 once the lap's button wins by the margin, so it then leaves the brain alone.
        if self.demo is not None and self.margin_weight > 0:
            ds, da, _ = self.demo
            pick = torch.randint(len(da), (self.MARGIN_BATCH,))
            jm = self.margin_error(ds[pick], da[pick])
            self.margin_loss = jm.item()
            loss = loss + self.margin_weight * jm

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        if self.learn_steps % self.target_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        if self.reset_every and self.learn_steps % self.reset_every == 0:
            self.reset_head()
        self._refresh_driver()
        return loss.item(), z.mean().item()

    def reset_head(self):
        """Primacy-bias reset: give the last layers fresh random dials and a fresh optimizer.
        The body (the road understanding) and the memory (200k moments) are kept, so the
        head relearns in minutes, without the habits it formed early on.
        The frozen target copy is NOT reset: it keeps giving sensible answers meanwhile."""
        for layer in self.q_net.resettable():
            layer.reset_parameters()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.lr)
        self.resets += 1
