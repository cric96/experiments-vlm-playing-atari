"""The asynchronous core: the game and the model run as concurrent threads.

    ┌───────────────────────────┐         ┌────────────────────────────┐
    │  GAME THREAD              │  frame  │  AGENT THREAD              │
    │  - steps env at game_fps │ ──────► │  - reads latest frame      │
    │  - applies current action│         │  - calls model.decide()    │
    │  - never waits for model │ ◄────── │  - writes back an action   │
    └───────────────────────────┘ action └────────────────────────────┘
                 │                                     ▲
                 └──────────  SharedState  ────────────┘
                          (mutex-guarded)

The whole point: the game advances on a fixed wall clock. While the model is busy
thinking about frame *t*, the game has already moved to frame *t+k*. The model's chosen
action is applied *late*, and the action it acts on is *stale*. Studying that gap — and
whether the model can still win despite it — is the experiment.

This is deliberately NOT the textbook "step the env, call the policy, repeat" loop. That
loop hides latency by freezing time. Here time does not freeze.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .agents.base import VisualAgent
from .config import ExperimentConfig
from .environment import AtariEnvironment


@dataclass
class SharedState:
    """The only memory shared between the two threads. Guard every access with ``lock``."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    # Ring buffer of the last K *consecutive game frames* (oldest->newest), maintained by
    # the game thread. The agent decides on a snapshot of this — so a frame stack is true
    # consecutive game motion, NOT the sparse frames the slow agent happened to grab.
    frame_history: deque = field(default_factory=deque)
    latest_frame_id: int = 0  # increments each game step; lets the agent detect staleness
    current_action: int = 0
    # Bookkeeping the agent thread writes and the game thread reads for logging.
    action_decided_for_frame: int = 0  # which frame_id the current action was chosen on
    # Live snapshot of the last decision, for the GUI "LLM view" window.
    agent_view: np.ndarray | None = None  # the exact image shown to the model
    agent_view_action: int = 0
    agent_view_observation: str = ""
    agent_view_latency_s: float = 0.0
    stop: threading.Event = field(default_factory=threading.Event)


@dataclass
class StepRecord:
    """One game step. Rows of these become the experiment's raw data table."""

    frame_id: int
    action: int
    reward: float
    # How many frames old the acting action was when applied (0 = fresh). The latency tax.
    action_age_frames: int
    wall_time_s: float


@dataclass
class EpisodeResult:
    episode: int
    total_reward: float
    steps: int
    records: list[StepRecord]
    # Per-decision latency samples (seconds) gathered from the agent thread.
    decision_latencies_s: list[float]
    # Number of decisions the model managed to make during the episode.
    decisions_made: int


class AsyncRunner:
    """Runs one episode with the game and agent on separate threads."""

    def __init__(self, cfg: ExperimentConfig, env: AtariEnvironment, agent: VisualAgent):
        self.cfg = cfg
        self.env = env
        self.agent = agent

    def run_episode(self, episode: int, seed: int) -> EpisodeResult:
        self.agent.reset()
        first_frame = self.env.reset(seed=seed)

        state = SharedState()
        # Buffer exactly as many consecutive game frames as the agent asks for.
        state.frame_history = deque(maxlen=max(1, self.agent.frames_needed))
        state.frame_history.append(first_frame)
        state.current_action = self.env.noop_action

        records: list[StepRecord] = []
        latencies: list[float] = []
        decisions = [0]  # boxed int so the agent thread can mutate it

        agent_thread = threading.Thread(
            target=self._agent_loop,
            args=(state, latencies, decisions),
            name="agent-loop",
            daemon=True,
        )
        viz = None
        if self.cfg.run.visualize:
            from .visualize import DualViewVisualizer  # lazy: needs cv2 + a display

            viz = DualViewVisualizer(sim_scale=self.cfg.run.sim_scale)

        agent_thread.start()
        try:
            total_reward = self._game_loop(state, records, episode, seed, viz)
        finally:
            state.stop.set()
            agent_thread.join(timeout=5.0)
            if viz is not None:
                viz.close()

        return EpisodeResult(
            episode=episode,
            total_reward=total_reward,
            steps=len(records),
            records=records,
            decision_latencies_s=latencies,
            decisions_made=decisions[0],
        )

    # ----------------------------- game thread ----------------------------- #
    def _game_loop(
        self,
        state: SharedState,
        records: list[StepRecord],
        episode: int,
        seed: int,
        viz=None,
    ) -> float:
        period = 1.0 / self.cfg.environment.game_fps
        noop = self.env.noop_action
        total_reward = 0.0
        start_wall = time.perf_counter()
        next_tick = time.perf_counter()

        for frame_id in range(1, self.cfg.environment.max_steps + 1):
            # Read the action the agent thread has currently committed to.
            with state.lock:
                action = state.current_action
                decided_for = state.action_decided_for_frame
                if self.cfg.run.on_stale_action == "noop" and decided_for < frame_id - 1:
                    # Policy choice: if the action wasn't refreshed last frame, idle.
                    action = noop

            result = self.env.step(action)
            total_reward += result.reward

            with state.lock:
                state.frame_history.append(result.frame)  # keep last K consecutive frames
                state.latest_frame_id = frame_id

            records.append(
                StepRecord(
                    frame_id=frame_id,
                    action=action,
                    reward=result.reward,
                    action_age_frames=max(0, frame_id - decided_for),
                    wall_time_s=time.perf_counter() - start_wall,
                )
            )

            if viz is not None:
                with state.lock:
                    view = state.agent_view
                    action_idx = state.agent_view_action
                    meta = {
                        "action_name": (
                            self.env.action_meanings[action_idx]
                            if 0 <= action_idx < len(self.env.action_meanings)
                            else "?"
                        ),
                        "latency_s": state.agent_view_latency_s,
                        "observation": state.agent_view_observation,
                        "age_frames": max(0, frame_id - state.action_decided_for_frame),
                    }
                viz.update(result.frame, view, meta)

            if result.done:
                break

            # Hold the fixed game clock. The game waits for the *clock*, never the model.
            next_tick += period
            sleep_for = next_tick - time.perf_counter()
            if sleep_for > 0:
                time.sleep(sleep_for)
            else:
                # We're behind real time (env.step too slow for game_fps). Don't spiral.
                next_tick = time.perf_counter()

        return total_reward

    # ----------------------------- agent thread ---------------------------- #
    def _agent_loop(
        self,
        state: SharedState,
        latencies: list[float],
        decisions: list[int],
    ) -> None:
        last_seen = -1
        while not state.stop.is_set():
            with state.lock:
                # Snapshot the last K consecutive game frames the runner has buffered.
                frames = list(state.frame_history)
                frame_id = state.latest_frame_id

            if not frames or frame_id == last_seen:
                # No new frame yet; yield briefly rather than busy-spin.
                time.sleep(0.001)
                continue
            last_seen = frame_id

            decision = self.agent.decide(frames)

            with state.lock:
                state.current_action = decision.action
                state.action_decided_for_frame = frame_id
                state.agent_view = self.agent.last_view_image()
                state.agent_view_action = decision.action
                state.agent_view_observation = decision.info.get("observation", "")
                state.agent_view_latency_s = decision.latency_s

            latencies.append(decision.latency_s)
            decisions[0] += 1
