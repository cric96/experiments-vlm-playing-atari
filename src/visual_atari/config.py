"""Experiment configuration.

Everything that defines *what* an experiment is lives here as plain dataclasses, so a
run is fully described by one serialisable object. That object is written next to the
results, which is what makes a run reproducible and citable.

Load from YAML with :func:`load_config`; see ``configs/default.yaml``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvironmentConfig:
    """The Atari environment under test."""

    # ALE / Gymnasium id, e.g. "ALE/Breakout-v5", "ALE/Pong-v5", "ALE/SpaceInvaders-v5".
    env_id: str = "ALE/Breakout-v5"
    # Game frames per second the world advances at. Real Atari is 60; lower it to give
    # a slow model a fighting chance, raise it to make the latency pressure brutal.
    game_fps: float = 15.0
    # Frames the env auto-repeats per agent step (ALE "frameskip"). Keep modest.
    frameskip: int = 4
    # Hard cap on game steps so a run always terminates.
    max_steps: int = 2_000
    # Optional: render a live window while running (needs the [viz] extra).
    render: bool = False


@dataclass
class AgentConfig:
    """The decision-maker.

    ``kind`` selects an implementation from :mod:`visual_atari.agents`. ``params`` is
    passed through to that agent's constructor, so each agent type documents its own
    knobs without bloating this schema.
    """

    kind: str = "random"  # "random" | "claude" | <your own>
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunConfig:
    """How the asynchronous loop is driven and observed."""

    # Independent random seed for this run; vary it across repeats for statistics.
    seed: int = 0
    # How many full episodes (game-overs / max_steps) to play in this run.
    episodes: int = 3
    # If the model is mid-inference, what action does the game keep applying?
    #   "repeat" -> keep the last chosen action (sticky)
    #   "noop"   -> apply NOOP until a fresh action arrives
    on_stale_action: str = "repeat"
    # Where results + the frozen config get written.
    output_dir: str = "results"
    # Open the two live windows: "Simulation" (world advancing) + "LLM view" (what the
    # model sees and decides). Needs a display + OpenCV. Independent of environment.render.
    visualize: bool = False
    sim_scale: int = 3  # upscale factor for the simulation window


@dataclass
class ExperimentConfig:
    """A complete, reproducible experiment specification."""

    name: str = "unnamed"
    # One-line statement of what this run is meant to test. Forces you to write the
    # hypothesis down before you look at the numbers.
    hypothesis: str = ""
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    run: RunConfig = field(default_factory=RunConfig)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an :class:`ExperimentConfig` from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return ExperimentConfig(
        name=raw.get("name", "unnamed"),
        hypothesis=raw.get("hypothesis", ""),
        environment=EnvironmentConfig(**(raw.get("environment") or {})),
        agent=AgentConfig(**(raw.get("agent") or {})),
        run=RunConfig(**(raw.get("run") or {})),
    )
