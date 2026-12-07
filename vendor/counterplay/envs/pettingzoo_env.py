"""PettingZoo ParallelEnv for any :class:`~counterplay.games.RepeatedGame`.

Both agents observe the state (last action pair, as one integer) and act
simultaneously; each receives its own stage payoff. Requires ``pettingzoo``
(``pip install counterplay[envs]``).
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from ..games.base import RepeatedGame

__all__ = ["RepeatedGameParallelEnv"]


class RepeatedGameParallelEnv(ParallelEnv):
    metadata = {
        "name": "counterplay_repeated_game_v0",
        "render_modes": ["ansi"],
        "is_parallelizable": True,
    }

    def __init__(
        self, game: RepeatedGame, *, max_cycles: int = 1000, render_mode: str | None = None
    ):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']}")
        self.game = game
        self.max_cycles = int(max_cycles)
        self.render_mode = render_mode
        self.possible_agents = ["player_0", "player_1"]
        self.agents: list[str] = []
        self._obs_space = spaces.Discrete(game.n_states)
        self._act_spaces = {
            a: spaces.Discrete(m) for a, m in zip(self.possible_agents, game.n_actions, strict=True)
        }
        self._rng = np.random.default_rng()
        self._state = 0
        self._t = 0
        self._last: tuple[int, int] | None = None

    def observation_space(self, agent: str) -> spaces.Discrete:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Discrete:
        return self._act_spaces[agent]

    def _info(self) -> dict:
        a0, a1 = self.game.decode_state(self._state)
        return {
            "last_actions": (a0, a1),
            "last_values": (
                float(self.game.action_values[0][a0]),
                float(self.game.action_values[1][a1]),
            ),
        }

    def reset(self, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.agents = self.possible_agents[:]
        self._t = 0
        self._last = None
        if options and "state" in options:
            self._state = int(options["state"])
        else:
            self._state = int(self._rng.integers(self.game.n_states))
        obs = {a: np.int64(self._state) for a in self.agents}
        infos = {a: self._info() for a in self.agents}
        return obs, infos

    def step(self, actions: dict):
        if not self.agents:
            raise RuntimeError("step() called after the episode ended; call reset()")
        a0 = int(actions["player_0"])
        a1 = int(actions["player_1"])
        pay = self.game.payoffs[:, a0, a1]
        rewards = {"player_0": float(pay[0]), "player_1": float(pay[1])}
        self._state = self.game.state_index(a0, a1)
        self._last = (a0, a1)
        self._t += 1
        truncated = self._t >= self.max_cycles
        obs = {a: np.int64(self._state) for a in self.agents}
        terminations = {a: False for a in self.agents}
        truncations = {a: truncated for a in self.agents}
        delta = [float(self.game.delta_units(pay[i], i)) for i in (0, 1)]
        infos = {a: {**self._info(), "delta": delta[i]} for i, a in enumerate(self.agents)}
        if truncated:
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    def state(self) -> np.ndarray:
        return np.array(self.game.decode_state(self._state), dtype=np.int64)

    def render(self):
        if self.render_mode != "ansi":
            return None
        a0, a1 = self.game.decode_state(self._state)
        return f"t={self._t} actions=({a0}, {a1}) values=({self.game.action_values[0][a0]:.3f}, {self.game.action_values[1][a1]:.3f})"

    def close(self) -> None:
        pass
