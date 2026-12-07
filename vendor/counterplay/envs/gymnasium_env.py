"""Gymnasium single-agent environment: one player against a fixed (possibly mixed) rival.

This is the environment of the follower audit (the rival's problem once the
deviation is fixed) and of response-robust training (T4). Requires
``gymnasium`` (``pip install counterplay[envs]``).
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..games.base import RepeatedGame
from ..policies import as_mixed

__all__ = ["FixedRivalEnv"]


class FixedRivalEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        game: RepeatedGame,
        rival_policy: np.ndarray,
        *,
        focal: int = 0,
        max_steps: int = 1000,
        reward: str = "profit",
        render_mode: str | None = None,
    ):
        if focal not in (0, 1):
            raise ValueError("focal must be 0 or 1")
        if reward not in ("profit", "delta"):
            raise ValueError("reward must be 'profit' or 'delta'")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}")
        self.game = game
        self.focal = focal
        self.max_steps = int(max_steps)
        self.reward_kind = reward
        self.render_mode = render_mode
        self._sigma = as_mixed(rival_policy, game.rival_actions(focal))
        self._cdf = np.cumsum(self._sigma, axis=1)
        self.observation_space = spaces.Discrete(game.n_states)
        self.action_space = spaces.Discrete(game.focal_actions(focal))
        self._state = 0
        self._t = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._t = 0
        if options and "state" in options:
            self._state = int(options["state"])
        else:
            self._state = int(self.np_random.integers(self.game.n_states))
        return np.int64(self._state), {"last_actions": self.game.decode_state(self._state)}

    def step(self, action):
        a = int(action)
        u = self.np_random.random()
        b = int(
            min(np.searchsorted(self._cdf[self._state], u, side="right"), self._sigma.shape[1] - 1)
        )
        a0, a1 = (a, b) if self.focal == 0 else (b, a)
        profit = float(self.game.payoffs[self.focal, a0, a1])
        r = (
            profit
            if self.reward_kind == "profit"
            else float(self.game.delta_units(profit, self.focal))
        )
        self._state = self.game.state_index(a0, a1)
        self._t += 1
        truncated = self._t >= self.max_steps
        info = {"rival_action": b, "profit": profit, "last_actions": (a0, a1)}
        return np.int64(self._state), r, False, truncated, info

    def render(self):
        if self.render_mode != "ansi":
            return None
        a0, a1 = self.game.decode_state(self._state)
        return f"t={self._t} actions=({a0}, {a1})"
