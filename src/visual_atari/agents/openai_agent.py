"""OpenAI-compatible vision agent — works with local Ollama, LM Studio, vLLM, OpenAI.

Any server that speaks the OpenAI ``/v1/chat/completions`` API with image input works
here: point ``base_url`` at it. The default targets a local Ollama instance.

Perception strategy (single / stack / temporal / alpha) is delegated to
:mod:`visual_atari.perception`, so motion-aware encodings are shared with the Claude
agent. ``observe_first`` adds a cheap describe-then-decide step inside one call.
"""

from __future__ import annotations

import json
import os
import re
import time

import numpy as np

from ..perception import Perception, encode_png_b64, montage
from .base import AgentDecision, VisualAgent


class OpenAICompatibleAgent(VisualAgent):
    def __init__(
        self,
        *,
        num_actions: int,
        action_meanings: list[str],
        env_id: str | None = None,
        ad_hoc_instruction: str | None = None,
        action_history_len: int = 0,
        action_history_prompt_template: str = "Your recent action history (oldest to newest): {history}.",
        model: str = "llava",  # GAP: any local vision model — qwen2.5vl, gemma, ...
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",  # ignored by Ollama but the SDK needs a non-empty value
        max_tokens: int = 256,
        temperature: float = 0.0,
        image_upscale: int = 3,
        system_prompt: str | None = None,
        # Structured-output mode (servers disagree on what they accept):
        #   "json_schema" -> OpenAI, LM Studio   "json_object" -> Ollama, OpenAI
        #   "text"/"none" -> everything (relies on the prompt + robust parsing)
        response_format: str = "json_schema",
        # Perception strategy — see visual_atari/perception.py.
        perception: str = "single",  # single | stack | temporal | alpha
        history: int = 4,
        # Describe-then-decide in one call: the model emits an "observation" field
        # before "action", grounding the choice. Helps non-thinking models.
        observe_first: bool = False,
        # SUPER-FAST mode: output ONLY the bare action integer — no JSON, no observation,
        # ultra-short prompt, tiny max_tokens. For real-time play where a slow model can't
        # keep up. Overrides observe_first/response_format. The big latency win on models
        # that "think" is also disabling their reasoning — see reasoning_effort below.
        fast: bool = False,
        # Passed through only when set. For Gemini set reasoning_effort="none" to switch
        # off thinking (the main latency cost). Servers that don't support it will error,
        # so leave it None for LM Studio/Ollama unless you know they accept it.
        reasoning_effort: str | None = None,
        extra_body: dict | None = None,  # provider-specific escape hatch
        extra_headers: dict | None = None,  # e.g. OpenRouter's optional HTTP-Referer/X-Title
    ):
        super().__init__(
            num_actions=num_actions,
            action_meanings=action_meanings,
            env_id=env_id,
            ad_hoc_instruction=ad_hoc_instruction,
            action_history_len=action_history_len,
            action_history_prompt_template=action_history_prompt_template,
        )
        from openai import OpenAI  # lazy: a Claude/random run needs no openai install

        self._client = OpenAI(base_url=base_url, api_key=self._resolve_secret(api_key))
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.fast = fast
        self.reasoning_effort = reasoning_effort
        self.extra_body = extra_body
        self.extra_headers = extra_headers
        # In fast mode there is no structured output and no observation step.
        self.response_format = "text" if fast else response_format
        self.observe_first = observe_first and not fast
        self._perception = Perception(
            mode=perception, history=history, image_upscale=image_upscale
        )
        self.system_prompt = system_prompt or self._default_system_prompt()

    @property
    def frames_needed(self) -> int:
        return self._perception.needed_history

    @staticmethod
    def _resolve_secret(value: str) -> str:
        """Let api_key reference an env var so real keys stay out of the YAML.

        Accepts ``${GEMINI_API_KEY}``, ``env:GEMINI_API_KEY``, or the bare name of a set
        env var (``GEMINI_API_KEY``). Anything else is used verbatim (paste a literal key
        if you must). Keeps secrets out of committed config files.
        """
        if value.startswith("${") and value.endswith("}"):
            return os.environ.get(value[2:-1], "")
        if value.startswith("env:"):
            return os.environ.get(value[4:], "")
        if value in os.environ:  # e.g. api_key: GEMINI_API_KEY  + export GEMINI_API_KEY=...
            return os.environ[value]
        return value

    # ------------------------------------------------------------------ #
    # GAP 1 — describe the game and a strategy here (see claude_agent.py).
    # ------------------------------------------------------------------ #
    def _default_system_prompt(self) -> str:
        menu = "\n".join(f"  {i}: {name}" for i, name in enumerate(self.action_meanings))
        instruction_str = ""
        if self.ad_hoc_instruction:
            instruction_str = f"Game-specific strategy:\n{self.ad_hoc_instruction}\n\n"

        if self.fast:
            return (
                "You control an Atari game in real time. Respond INSTANTLY with ONLY the "
                f"integer index (0-{self.num_actions - 1}) of the best action — a single "
                "number, no words, no JSON, no punctuation.\n"
                f"{instruction_str}"
                f"{menu}"
            )
        shape = (
            '{"observation": "<one short sentence on what you see>", "action": <int>}'
            if self.observe_first
            else '{"action": <int>}'
        )
        return (
            "You are playing an Atari 2600 game from screenshots. "
            "The game does NOT pause while you think, so decide quickly.\n\n"
            f"{instruction_str}"
            "Available actions (use the integer index):\n"
            f"{menu}\n\n"
            f"Reply with ONLY a JSON object of the form {shape}, "
            f"action between 0 and {self.num_actions - 1}. No other text."
        )

    def _response_format(self) -> dict | None:
        if self.response_format == "json_object":
            return {"type": "json_object"}
        if self.response_format == "json_schema":
            props: dict = {}
            if self.observe_first:  # property order matters: observe before act
                props["observation"] = {"type": "string"}
            props["action"] = {
                "type": "integer",
                "minimum": 0,
                "maximum": self.num_actions - 1,
            }
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": "atari_action",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": props,
                        "required": list(props),
                        "additionalProperties": False,
                    },
                },
            }
        return None  # "text" / "none": no constraint, parser does the work

    def _decide(self, frames: list[np.ndarray]) -> AgentDecision:
        start = time.perf_counter()
        # `frames` are the last K consecutive game frames (oldest->newest) from the runner.
        images, hint = self._perception.build(frames)
        if getattr(self, "action_history_len", 0) > 0:
            history_hint = self.format_action_history()
            if history_hint:
                hint = (hint + "\n" + history_hint).strip()
        self._last_view = montage(images)  # exactly what the model is about to see

        ask = "Action number:" if self.fast else "What action do you take?"
        content: list[dict] = [{"type": "text", "text": (hint + "\n" + ask).strip()}]
        for img in images:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encode_png_b64(img)}"},
                }
            )

        kwargs: dict = {}
        fmt = self._response_format()
        if fmt is not None:
            kwargs["response_format"] = fmt
        if self.reasoning_effort is not None:  # e.g. "none" to disable Gemini thinking
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        if self.extra_headers:
            kwargs["extra_headers"] = self.extra_headers

        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": content},
            ],
            **kwargs,
        )
        

        text = resp.choices[0].message.content or ""
        action, observation = self._parse(text)
        latency = time.perf_counter() - start
        usage = getattr(resp, "usage", None)
        return AgentDecision(
            action=action,
            latency_s=latency,
            info={
                "model": self.model,
                "perception": self._perception.mode,
                "observation": observation,
                "raw": text,
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
            },
        )

    def _parse(self, text: str) -> tuple[int, str]:
        """Pull (action, observation) out of a possibly-messy local-model reply."""
        try:
            obj = json.loads(text)
            return int(obj["action"]), str(obj.get("observation", ""))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass
        for match in re.findall(r"-?\d+", text):
            value = int(match)
            if 0 <= value < self.num_actions:
                return value, ""
        return self.fallback_action(), ""
