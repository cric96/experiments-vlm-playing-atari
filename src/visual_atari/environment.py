"""Thin wrapper around a Gymnasium/ALE Atari environment.

Keeps the rest of the codebase from depending on Gymnasium specifics, and exposes the
two things the agent layer needs: the current RGB frame, and a human-readable list of
the legal actions (so the model can be told what it's allowed to do).
"""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

# Registers the ALE/* environment ids with Gymnasium on import.
import ale_py  # noqa: F401

from .config import EnvironmentConfig


@dataclass
class StepResult:
    frame: np.ndarray  # HxWx3 uint8 RGB
    reward: float
    terminated: bool
    truncated: bool

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class AtariEnvironment:
    """Owns the gym env and the latest frame.

    Not thread-safe by itself; the runner is the single writer (game thread). The agent
    thread only ever reads frames through the shared state, never touches this directly.
    """

    def __init__(self, cfg: EnvironmentConfig):
        self.cfg = cfg
        render_mode = "human" if cfg.render else "rgb_array"
        self._env = gym.make(
            cfg.env_id,
            render_mode=render_mode,
            frameskip=cfg.frameskip,
        )
        self._last_frame: np.ndarray | None = None

    # --- action space introspection (fed to the model so it knows its options) ---

    @property
    def num_actions(self) -> int:
        return int(self._env.action_space.n)

    @property
    def action_meanings(self) -> list[str]:
        """e.g. ['NOOP', 'FIRE', 'RIGHT', 'LEFT'] — the model's action menu."""
        return list(self._env.unwrapped.get_action_meanings())

    @property
    def noop_action(self) -> int:
        meanings = self.action_meanings
        return meanings.index("NOOP") if "NOOP" in meanings else 0

    # --- lifecycle ---

    def reset(self, seed: int | None = None) -> np.ndarray:
        obs, _info = self._env.reset(seed=seed)
        self._last_frame = self._to_rgb(obs)
        return self._last_frame

    def step(self, action: int) -> StepResult:
        obs, reward, terminated, truncated, _info = self._env.step(int(action))
        frame = self._to_rgb(obs)
        self._last_frame = frame
        return StepResult(frame, float(reward), bool(terminated), bool(truncated))

    @property
    def last_frame(self) -> np.ndarray | None:
        return self._last_frame

    def close(self) -> None:
        self._env.close()

    @staticmethod
    def _to_rgb(obs: np.ndarray) -> np.ndarray:
        # ALE v5 already yields HxWx3 uint8; guard anyway.
        arr = np.asarray(obs)
        if arr.ndim == 2:  # grayscale fallback
            arr = np.stack([arr] * 3, axis=-1)
        return arr.astype(np.uint8)
