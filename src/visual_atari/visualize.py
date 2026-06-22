"""Two live windows that make the asynchrony visible.

  Window 1 "Simulation"  — the game as it actually advances (every game tick).
  Window 2 "LLM view"    — the exact image the model last received, with an overlay of
                            its chosen action, latency, observation, and how many game
                            frames have passed since (its staleness, live).

The simulation window updates smoothly; the LLM-view window jumps only when the agent
manages a new decision and lags behind — that visible gap *is* the latency tax.

Until the (often slow) first decision lands there is no model view yet, so the LLM window
shows a dimmed live frame labelled "waiting for first decision…" rather than going black.

Both windows are driven from the game thread (the main thread), as OpenCV's HighGUI
requires. Import is lazy so headless runs never touch cv2.
"""

from __future__ import annotations

import cv2
import numpy as np


class DualViewVisualizer:
    SIM_WIN = "Simulation (the world advancing)"
    LLM_WIN = "LLM view (what the model sees + decides)"

    def __init__(self, sim_scale: int = 3):
        self.sim_scale = sim_scale
        cv2.namedWindow(self.SIM_WIN, cv2.WINDOW_NORMAL)
        cv2.namedWindow(self.LLM_WIN, cv2.WINDOW_NORMAL)

    def update(self, sim_frame: np.ndarray, agent_view: np.ndarray | None, meta: dict) -> None:
        cv2.imshow(self.SIM_WIN, self._scaled_bgr(sim_frame, self.sim_scale))
        cv2.imshow(self.LLM_WIN, self._llm_image(sim_frame, agent_view, meta))
        cv2.waitKey(1)  # let HighGUI pump events / repaint

    def close(self) -> None:
        cv2.destroyWindow(self.SIM_WIN)
        cv2.destroyWindow(self.LLM_WIN)
        cv2.waitKey(1)

    # --- image composition (pure; no window calls, so it's unit-testable) ---

    def _llm_image(self, sim_frame: np.ndarray, agent_view: np.ndarray | None, meta: dict) -> np.ndarray:
        """BGR image for the LLM window — the model's view, or a 'waiting' placeholder."""
        if agent_view is None:
            # No decision yet: show the live frame dimmed so the window is never blank.
            placeholder = self._scaled_bgr(sim_frame, self.sim_scale)
            placeholder = (placeholder * 0.35).astype(np.uint8)
            self._put_lines(placeholder, ["waiting for first decision..."])
            return placeholder
        view = self._scaled_bgr(agent_view, 1)  # already upscaled by the perception
        self._put_lines(view, self._meta_lines(meta))
        return view

    @staticmethod
    def _meta_lines(meta: dict) -> list[str]:
        lines = [
            f"action: {meta.get('action_name', '?')}",
            f"latency: {meta.get('latency_s', 0.0):.2f}s   stale: {meta.get('age_frames', 0)} frames",
        ]
        obs = meta.get("observation") or ""
        if obs:
            lines += ["obs: " + obs[i : i + 38] for i in range(0, min(len(obs), 152), 38)]
        return lines

    # --- helpers ---

    @staticmethod
    def _scaled_bgr(rgb: np.ndarray, scale: int) -> np.ndarray:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if scale > 1:
            bgr = cv2.resize(
                bgr, (bgr.shape[1] * scale, bgr.shape[0] * scale),
                interpolation=cv2.INTER_NEAREST,
            )
        return bgr

    @staticmethod
    def _put_lines(bgr: np.ndarray, lines: list[str]) -> None:
        y = 18
        for line in lines:
            # black outline for readability over any background, then white text
            cv2.putText(bgr, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(bgr, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            y += 20
