"""Random baseline agent.

This is the control condition. Any vision model worth reporting must beat it. It also
lets you exercise the whole async pipeline with zero API cost. ``think_time_s`` lets you
*simulate* model latency so you can validate the asynchronous machinery (does the game
really keep moving while a slow agent thinks?) before spending tokens.
"""

from __future__ import annotations

import random
import time

import numpy as np

from .base import AgentDecision, VisualAgent


class RandomAgent(VisualAgent):
    def __init__(
        self,
        *,
        num_actions: int,
        action_meanings: list[str],
        env_id: str | None = None,
        ad_hoc_instruction: str | None = None,
        action_history_len: int = 0,
        action_history_prompt_template: str = "Your recent action history (oldest to newest): {history}.",
        seed: int = 0,
        think_time_s: float = 0.0,
    ):
        super().__init__(
            num_actions=num_actions,
            action_meanings=action_meanings,
            env_id=env_id,
            ad_hoc_instruction=ad_hoc_instruction,
            action_history_len=action_history_len,
            action_history_prompt_template=action_history_prompt_template,
        )
        self._rng = random.Random(seed)
        self.think_time_s = think_time_s

    def _decide(self, frames: list[np.ndarray]) -> AgentDecision:
        if self.think_time_s > 0:
            time.sleep(self.think_time_s)  # simulate inference latency
        return AgentDecision(
            action=self._rng.randrange(self.num_actions),
            latency_s=0.0,  # filled in by VisualAgent.decide
            info={"policy": "uniform_random"},
        )
