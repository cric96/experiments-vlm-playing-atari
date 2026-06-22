"""Orchestration: take a config, run the episodes, write reproducible results.

This is the entry point (`run-experiment` / `python -m visual_atari.experiment`). It is
deliberately thin — all the science lives in the config, the agent, and the runner. What
it guarantees is reproducibility: the exact config and the per-step raw data are written
next to the summary so any number in a paper can be traced back to the run that produced it.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

from .agents import build_agent
from .config import ExperimentConfig, load_config
from .environment import AtariEnvironment
from .metrics import summarize
from .runner import AsyncRunner


def run_experiment(cfg: ExperimentConfig) -> dict:
    env = AtariEnvironment(cfg.environment)
    agent = build_agent(
        cfg.agent,
        num_actions=env.num_actions,
        action_meanings=env.action_meanings,
        env_id=cfg.environment.env_id,
    )
    runner = AsyncRunner(cfg, env, agent)

    results = []
    try:
        for ep in range(cfg.run.episodes):
            # Derive a per-episode seed so repeats are independent yet reproducible.
            seed = cfg.run.seed + ep
            print(f"[episode {ep + 1}/{cfg.run.episodes}] seed={seed} ...", flush=True)
            ep_result = runner.run_episode(ep, seed)
            print(
                f"  return={ep_result.total_reward:.1f} "
                f"steps={ep_result.steps} decisions={ep_result.decisions_made}",
                flush=True,
            )
            results.append(ep_result)
    finally:
        env.close()

    summary = summarize(results)
    out_dir = _write_outputs(cfg, results, summary)
    print(f"\nSummary: {json.dumps(summary.as_row(), indent=2)}")
    print(f"Results written to: {out_dir}")
    return summary.as_row()


def _write_outputs(cfg, results, summary) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(cfg.run.output_dir) / f"{cfg.name}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. The frozen config: what was run.
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    # 2. The headline numbers.
    (out_dir / "summary.json").write_text(
        json.dumps({"hypothesis": cfg.hypothesis, **summary.as_row()}, indent=2)
    )

    # 3. Raw per-step data — the audit trail for every reported metric.
    with (out_dir / "steps.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["episode", "frame_id", "action", "reward", "action_age_frames", "wall_time_s"]
        )
        for r in results:
            for rec in r.records:
                writer.writerow(
                    [r.episode, rec.frame_id, rec.action, rec.reward,
                     rec.action_age_frames, round(rec.wall_time_s, 4)]
                )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Visual Atari experiment.")
    parser.add_argument(
        "config",
        nargs="?",
        default="configs/default.yaml",
        help="Path to the experiment YAML config.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="INFO logs one line per model generation; DEBUG also logs the raw output.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
        datefmt="%H:%M:%S",
    )
    # Keep DEBUG focused on our own generation logs, not HTTP-client chatter.
    for noisy in ("httpx", "httpcore", "openai", "anthropic", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(args.config)
    run_experiment(cfg)


if __name__ == "__main__":
    main()
