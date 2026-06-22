"""Turn raw episode records into the numbers a results section reports.

Keep computation here (not in the runner) so you can re-derive metrics from saved raw
data without re-running expensive episodes.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from .runner import EpisodeResult


@dataclass
class RunSummary:
    episodes: int
    mean_return: float
    std_return: float
    returns: list[float]
    # Latency: the variable this whole experiment exists to study.
    mean_decision_latency_s: float
    p95_decision_latency_s: float
    # How stale, on average, the acted-upon action was (in game frames). The "latency tax".
    mean_action_age_frames: float
    # Decisions the model made per 100 game frames — its effective control rate.
    decisions_per_100_frames: float

    def as_row(self) -> dict[str, float | int]:
        return {
            "episodes": self.episodes,
            "mean_return": round(self.mean_return, 3),
            "std_return": round(self.std_return, 3),
            "mean_decision_latency_s": round(self.mean_decision_latency_s, 4),
            "p95_decision_latency_s": round(self.p95_decision_latency_s, 4),
            "mean_action_age_frames": round(self.mean_action_age_frames, 2),
            "decisions_per_100_frames": round(self.decisions_per_100_frames, 2),
        }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, int(round((pct / 100) * (len(ordered) - 1)))))
    return ordered[k]


def summarize(results: list[EpisodeResult]) -> RunSummary:
    returns = [r.total_reward for r in results]
    all_latencies = [lat for r in results for lat in r.decision_latencies_s]
    all_ages = [rec.action_age_frames for r in results for rec in r.records]
    total_frames = sum(r.steps for r in results)
    total_decisions = sum(r.decisions_made for r in results)

    return RunSummary(
        episodes=len(results),
        mean_return=statistics.fmean(returns) if returns else 0.0,
        std_return=statistics.pstdev(returns) if len(returns) > 1 else 0.0,
        returns=returns,
        mean_decision_latency_s=statistics.fmean(all_latencies) if all_latencies else 0.0,
        p95_decision_latency_s=_percentile(all_latencies, 95),
        mean_action_age_frames=statistics.fmean(all_ages) if all_ages else 0.0,
        decisions_per_100_frames=(100.0 * total_decisions / total_frames) if total_frames else 0.0,
    )
