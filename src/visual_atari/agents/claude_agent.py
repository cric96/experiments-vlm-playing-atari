"""Claude vision agent: the system under test.

Sends recent frame(s) to a Claude vision model and asks for the next action. Uses
structured outputs so the reply is always a valid action index.

Perception strategy (single / stack / temporal / alpha) is shared with the OpenAI agent
via :mod:`visual_atari.perception`. ``observe_first`` adds a describe-then-decide field.

The places that determine whether the agent plays well are marked ``# GAP``.
"""

from __future__ import annotations

import json
import time

import numpy as np

from ..perception import Perception, encode_png_b64, montage
from .base import AgentDecision, VisualAgent


class ClaudeVisualAgent(VisualAgent):
    def __init__(
        self,
        *,
        num_actions: int,
        action_meanings: list[str],
        env_id: str | None = None,
        ad_hoc_instruction: str | None = None,
        action_history_len: int = 0,
        action_history_prompt_template: str = "Your recent action history (oldest to newest): {history}.",
        model: str = "claude-opus-4-8",
        # GAP: latency vs. capability is THE core tradeoff. claude-haiku-4-5 is far
        # faster and may score better in real time precisely because it acts sooner.
        max_tokens: int = 256,
        image_upscale: int = 3,
        system_prompt: str | None = None,
        # Perception strategy — see visual_atari/perception.py.
        perception: str = "single",  # single | stack | temporal | alpha
        history: int = 4,
        # Describe-then-decide in one call (an "observation" field before "action").
        observe_first: bool = False,
    ):
        super().__init__(
            num_actions=num_actions,
            action_meanings=action_meanings,
            env_id=env_id,
            ad_hoc_instruction=ad_hoc_instruction,
            action_history_len=action_history_len,
            action_history_prompt_template=action_history_prompt_template,
        )
        import anthropic  # lazy: a non-Claude run needs no anthropic install / API key

        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self.model = model
        self.max_tokens = max_tokens
        self.observe_first = observe_first
        self._perception = Perception(
            mode=perception, history=history, image_upscale=image_upscale
        )
        self.system_prompt = system_prompt or self._default_system_prompt()

    @property
    def frames_needed(self) -> int:
        return self._perception.needed_history

    # ------------------------------------------------------------------ #
    # GAP 1 — Tell the model what game it's playing and what "good" means.
    # A generic prompt plays generically. Describe the objective, the sprites,
    # and a heuristic ("keep the paddle under the ball") per game.
    # ------------------------------------------------------------------ #
    def _default_system_prompt(self) -> str:
        menu = "\n".join(f"  {i}: {name}" for i, name in enumerate(self.action_meanings))
        instruction_str = ""
        if self.ad_hoc_instruction:
            instruction_str = f"Game-specific strategy:\n{self.ad_hoc_instruction}\n\n"
        return (
            "You are playing an Atari 2600 game from screenshots. "
            "The game does NOT pause while you think, so decide quickly and commit.\n\n"
            f"{instruction_str}"
            "Your available actions (respond with the integer index):\n"
            f"{menu}\n\n"
            "Choose the single best action for the current situation."
        )

    def _schema(self) -> dict:
        props: dict = {}
        if self.observe_first:  # observe before act
            props["observation"] = {"type": "string"}
        props["action"] = {"type": "integer", "enum": list(range(self.num_actions))}
        return {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        }

    def _decide(self, frames: list[np.ndarray]) -> AgentDecision:
        start = time.perf_counter()
        # `frames` are the last K consecutive game frames (oldest->newest) from the runner.
        images, hint = self._perception.build(frames)
        if getattr(self, "action_history_len", 0) > 0:
            history_hint = self.format_action_history()
            if history_hint:
                hint = (hint + "\n" + history_hint).strip()
        self._last_view = montage(images)  # exactly what the model is about to see

        content: list[dict] = []
        for img in images:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": encode_png_b64(img),
                    },
                }
            )
        content.append(
            {"type": "text", "text": (hint + "\nWhat action do you take? Be decisive.").strip()}
        )

        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": content}],
            output_config={"format": {"type": "json_schema", "schema": self._schema()}},
        )

        text = next((b.text for b in response.content if b.type == "text"), "{}")
        parsed = json.loads(text)
        latency = time.perf_counter() - start
        return AgentDecision(
            action=int(parsed["action"]),
            latency_s=latency,
            info={
                "model": self.model,
                "perception": self._perception.mode,
                "observation": parsed.get("observation", ""),
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            },
        )
