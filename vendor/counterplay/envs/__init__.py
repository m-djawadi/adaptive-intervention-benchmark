"""Environment interfaces (optional dependencies: ``pip install counterplay[envs]``).

- :class:`RepeatedGameParallelEnv` — PettingZoo ParallelEnv, both players learn.
- :class:`FixedRivalEnv` — Gymnasium Env, one player against a fixed rival policy.
"""

from __future__ import annotations

__all__ = ["RepeatedGameParallelEnv", "FixedRivalEnv"]


def __getattr__(name: str):
    if name == "RepeatedGameParallelEnv":
        try:
            from .pettingzoo_env import RepeatedGameParallelEnv
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ImportError(
                "RepeatedGameParallelEnv needs pettingzoo: pip install 'counterplay[envs]'"
            ) from exc
        return RepeatedGameParallelEnv
    if name == "FixedRivalEnv":
        try:
            from .gymnasium_env import FixedRivalEnv
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise ImportError(
                "FixedRivalEnv needs gymnasium: pip install 'counterplay[envs]'"
            ) from exc
        return FixedRivalEnv
    raise AttributeError(name)
