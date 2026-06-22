"""The agent contract.

An agent maps a single RGB frame to a discrete action. Crucially, ``decide`` is allowed
to be *slow* — it runs in its own thread, and the game keeps moving while it thinks. The
returned :class:`AgentDecision` carries enough metadata to study that latency afterwards.
"""

from __future__ import annotations

import abc
from collections import deque
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger("visual_atari.agent")


def get_default_ad_hoc_instruction(env_id: str) -> str | None:
    """Retrieve default ad-hoc play instructions for known Atari games."""
    # Extract clean game name from env_id, e.g., "ALE/Breakout-v5" -> "breakout"
    name = env_id.split("/")[-1]
    name = re.sub(r"[-_]v\d+", "", name, flags=re.IGNORECASE)
    name = re.sub(r"noframeskip", "", name, flags=re.IGNORECASE)
    name = re.sub(r"deterministic", "", name, flags=re.IGNORECASE)
    game_key = name.lower().strip()

    instructions = {
        "breakout": "This is Breakout. Move the paddle (bottom of screen) to keep it under the ball and bounce it back. If there is no ball visible (or at the start), press FIRE to launch a new ball.",
        "pong": "This is Pong. Move your paddle up and down to keep it in front of the ball and bounce it past the opponent.",
        "spaceinvaders": "This is Space Invaders. Move left or right and use FIRE to shoot down the descending alien waves while avoiding their laser fire.",
        "mspacman": "This is Ms. Pac-Man. Navigate the maze to eat all the dots while avoiding the colored ghosts. Eat large flashing power pellets to temporarily make ghosts vulnerable and eat them for bonus points.",
        "pacman": "This is Pac-Man. Navigate the maze to eat all the dots while avoiding the colored ghosts. Eat large flashing power pellets to temporarily make ghosts vulnerable and eat them for bonus points.",
        "seaquest": "This is Seaquest. Control your submarine to shoot enemy sharks and subs, rescue divers swimming in the water, and surface to replenish your oxygen before it runs out.",
        "asteroids": "This is Asteroids. Control your spaceship to shoot and destroy asteroids and enemy flying saucers while avoiding colliding with them. Use thrust to move and hyperspace as a last resort.",
        "boxing": "This is Boxing. Move close to your opponent and use FIRE to throw punches. Guard yourself and try to land more hits than your opponent.",
    }
    return instructions.get(game_key)


@dataclass
class AgentDecision:
    """One action choice plus everything needed to analyse it later."""

    action: int
    # Wall-clock seconds spent inside ``decide`` (the latency we are studying).
    latency_s: float
    # Free-form per-agent metadata: raw model text, token usage, parse status, etc.
    info: dict[str, Any] = field(default_factory=dict)


class VisualAgent(abc.ABC):
    """Base class for anything that turns a frame into an action."""

    def __init__(
        self,
        *,
        num_actions: int,
        action_meanings: list[str],
        env_id: str | None = None,
        ad_hoc_instruction: str | None = None,
        action_history_len: int = 0,
        action_history_prompt_template: str = "Your recent action history (oldest to newest): {history}.",
    ):
        self.num_actions = num_actions
        self.action_meanings = action_meanings
        # The image(s) most recently shown to the model, as one RGB array (for the GUI).
        # Vision agents set ``_last_view`` to their processed/composited input; for agents
        # that don't process frames it falls back to the raw frame they were handed.
        self._last_view: np.ndarray | None = None
        self._last_input_frame: np.ndarray | None = None
        self.env_id = env_id

        # Determine the ad-hoc instruction.
        if ad_hoc_instruction is not None:
            self.ad_hoc_instruction = ad_hoc_instruction
        elif env_id is not None:
            self.ad_hoc_instruction = get_default_ad_hoc_instruction(env_id)
        else:
            self.ad_hoc_instruction = None

        self.action_history_len = action_history_len
        self.action_history_prompt_template = action_history_prompt_template
        self.action_history = deque(maxlen=action_history_len) if action_history_len > 0 else None

        self._logged_system_prompt = False

    def format_action_history(self) -> str:
        if self.action_history is None or len(self.action_history) == 0:
            return ""
        history_meanings = [
            self.action_meanings[act] if 0 <= act < len(self.action_meanings) else str(act)
            for act in self.action_history
        ]
        history_str = " -> ".join(history_meanings)
        return self.action_history_prompt_template.format(history=history_str)


    @property
    def frames_needed(self) -> int:
        """How many of the most-recent *consecutive game frames* this agent wants.

        The runner buffers exactly this many in the game thread and hands them to
        ``decide`` (oldest first, newest last). Default 1 — vision agents that encode
        motion override this to their perception's needed history.
        """
        return 1

    def last_view_image(self) -> np.ndarray | None:
        return self._last_view if self._last_view is not None else self._last_input_frame

    @abc.abstractmethod
    def _decide(self, frames: list[np.ndarray]) -> AgentDecision:
        """Subclass hook: choose an action given recent game frames. May block."""

    def decide(self, frames: list[np.ndarray]) -> AgentDecision:
        """Time the decision and guarantee a valid action comes back.

        ``frames`` are the most recent consecutive game frames (oldest→newest), up to
        ``frames_needed``; ``frames[-1]`` is the current frame. Any exception inside
        ``_decide`` (network blip, parse failure) is swallowed into a safe fallback action
        so one bad inference never kills the run — the failure is recorded in ``info``.
        """
        if hasattr(self, "system_prompt") and self.system_prompt and not getattr(self, "_logged_system_prompt", False):
            logger.info("System prompt sent to model:\n%s\n%s\n%s", "="*40, self.system_prompt, "="*40)
            self._logged_system_prompt = True

        start = time.perf_counter()
        self._last_input_frame = frames[-1]  # GUI fallback view for non-vision agents
        try:
            decision = self._decide(frames)
        except Exception as exc:  # noqa: BLE001 - resilience is the point here
            latency = time.perf_counter() - start
            decision = AgentDecision(
                action=self.fallback_action(),
                latency_s=latency,
                info={"error": repr(exc)},
            )
            self._log(decision)
            return decision
        # Trust _decide's own latency if set, else use the measured wall clock.
        if decision.latency_s == 0.0:
            decision.latency_s = time.perf_counter() - start
        decision.action = self._sanitize(decision.action)
        if self.action_history is not None:
            self.action_history.append(decision.action)
        self._log(decision)
        return decision

    def _log(self, decision: AgentDecision) -> None:
        """Emit one line per generation so a run can be watched live.

        INFO carries the headline (action, latency, observation/error); DEBUG adds the
        raw model output and token counts. Enable with ``--log-level`` (see experiment.py)
        or by configuring the ``visual_atari.agent`` logger.
        """
        info = decision.info
        name = (
            self.action_meanings[decision.action]
            if 0 <= decision.action < len(self.action_meanings)
            else "?"
        )
        if info.get("error"):
            logger.warning(
                "gen FAILED in %.2fs -> fallback action=%d (%s) | %s",
                decision.latency_s, decision.action, name, info["error"],
            )
            return
        obs = info.get("observation")
        logger.info(
            "gen %.2fs -> action=%d (%s)%s%s",
            decision.latency_s,
            decision.action,
            name,
            f" | obs: {obs}" if obs else "",
            (
                f" | tok in/out={info.get('input_tokens')}/{info.get('output_tokens')}"
                if info.get("output_tokens") is not None
                else ""
            ),
        )
        # Full raw payload only when you ask for it.
        if "raw" in info:
            logger.debug("raw: %r", info["raw"])

    def fallback_action(self) -> int:
        return 0  # NOOP is index 0 for all standard ALE action sets.

    def _sanitize(self, action: int) -> int:
        if not isinstance(action, int) or not (0 <= action < self.num_actions):
            return self.fallback_action()
        return action

    def reset(self) -> None:
        """Clear any per-episode state. Override if your agent keeps history."""
        self._logged_system_prompt = False
        if self.action_history is not None:
            self.action_history.clear()
