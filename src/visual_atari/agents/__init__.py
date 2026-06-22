"""Agent implementations and the factory that builds them from config."""

from __future__ import annotations

from ..config import AgentConfig
from .base import AgentDecision, VisualAgent
from .random_agent import RandomAgent


def build_agent(
    cfg: AgentConfig,
    *,
    num_actions: int,
    action_meanings: list[str],
    env_id: str | None = None,
) -> VisualAgent:
    """Instantiate the agent named by ``cfg.kind``.

    Register new agents here. Keep the import of heavy/optional backends (e.g. the
    Anthropic client) inside the branch so a random-agent run needs no API key.
    """
    if cfg.kind == "random":
        return RandomAgent(
            num_actions=num_actions,
            action_meanings=action_meanings,
            env_id=env_id,
            **cfg.params,
        )
    if cfg.kind == "claude":
        from .claude_agent import ClaudeVisualAgent

        return ClaudeVisualAgent(
            num_actions=num_actions,
            action_meanings=action_meanings,
            env_id=env_id,
            **cfg.params,
        )
    if cfg.kind == "local":
        from .local_agent import LocalVLMAgent

        return LocalVLMAgent(
            num_actions=num_actions,
            action_meanings=action_meanings,
            env_id=env_id,
            **cfg.params,
        )
    if cfg.kind in ("openai", "ollama"):
        # OpenAI-compatible backend: OpenAI proper, or any local server (Ollama, vLLM,
        # LM Studio) that exposes the /v1 chat-completions API with image input.
        from .openai_agent import OpenAICompatibleAgent

        return OpenAICompatibleAgent(
            num_actions=num_actions,
            action_meanings=action_meanings,
            env_id=env_id,
            **cfg.params,
        )
    raise ValueError(f"Unknown agent kind: {cfg.kind!r}")


__all__ = ["AgentDecision", "VisualAgent", "RandomAgent", "build_agent"]
