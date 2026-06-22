"""Frame-encoding strategies: how the agent's recent history becomes model input.

A single static Atari frame hides motion — you cannot tell which way the ball is going.
These strategies turn a short history of frames into the image(s) sent to the model, so
it can perceive velocity. They are backend-agnostic: each strategy returns plain PIL
images plus a one-line hint, and each agent encodes those in its own wire format.

Strategies (select with ``mode``):

  single    one image, the latest frame. The naive baseline.
  stack     the last N frames as N separate images, oldest first. Lets the model
            reason across frames. Costs N images of input per decision.
  temporal  ONE image with N grayscale frames packed into the R/G/B channels. A
            moving object leaves a coloured trail (red=oldest ... blue=newest).
            The classic cheap motion encoding — one image, motion visible.
  alpha     ONE image: the frames alpha-composited with older frames faded out, so
            moving sprites leave a ghost trail. One image, intuitive to read.

The frames passed in are the last K *consecutive game frames* (oldest first), buffered by
the runner's game thread — so a stack/temporal/alpha view shows true frame-to-frame game
motion, independent of how slowly the agent decides. (Consecutive game steps are
``frameskip`` ALE frames apart, so motion is visible but quantised by the frameskip.)
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image


def encode_png_b64(img: Image.Image) -> str:
    """PIL image -> base64-encoded PNG string (no data-URL prefix)."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


def montage(images: list[Image.Image]) -> np.ndarray:
    """Combine the image(s) sent to the model into one RGB array for display.

    For ``stack`` mode (N images) they're laid side by side, separated by a thin line,
    so you literally see what the LLM was shown this decision.
    """
    if len(images) == 1:
        return np.asarray(images[0].convert("RGB"))
    arrays = [np.asarray(im.convert("RGB")) for im in images]
    h = max(a.shape[0] for a in arrays)
    sep = np.full((h, 2, 3), 60, dtype=np.uint8)  # grey divider
    padded: list[np.ndarray] = []
    for i, a in enumerate(arrays):
        if a.shape[0] < h:  # pad shorter frames to common height
            a = np.pad(a, ((0, h - a.shape[0]), (0, 0), (0, 0)))
        padded.append(a)
        if i < len(arrays) - 1:
            padded.append(sep)
    return np.concatenate(padded, axis=1)


@dataclass
class Perception:
    mode: str = "single"  # single | stack | temporal | alpha
    history: int = 4  # how many frames to keep / combine
    image_upscale: int = 3  # Atari frames are tiny; models read them better enlarged

    def __post_init__(self) -> None:
        if self.mode not in {"single", "stack", "temporal", "alpha"}:
            raise ValueError(f"Unknown perception mode: {self.mode!r}")

    @property
    def needed_history(self) -> int:
        """How many frames the agent should buffer for this mode."""
        if self.mode == "single":
            return 1
        if self.mode == "temporal":
            return 3  # one per RGB channel
        return self.history

    def build(self, frames: list[np.ndarray]) -> tuple[list[Image.Image], str]:
        """Turn recent frames (oldest first) into images + a hint for the prompt."""
        if not frames:
            raise ValueError("Perception.build called with no frames")

        if self.mode == "single":
            return [self._up(Image.fromarray(frames[-1]))], ""

        if self.mode == "stack":
            recent = frames[-self.history :]
            imgs = [self._up(Image.fromarray(f)) for f in recent]
            hint = (
                f"You are given the last {len(imgs)} frames in time order "
                "(first image = oldest, last image = most recent). Use the change "
                "between them to judge motion and direction."
            )
            return imgs, hint

        if self.mode == "temporal":
            return [self._up(self._temporal_rgb(frames))], (
                "This single image packs the last 3 frames into colour channels: "
                "RED = oldest, GREEN = middle, BLUE = newest. A moving object appears "
                "as separated red/green/blue ghosts — the red→blue direction is its "
                "direction of travel. Stationary objects stay grey/white."
            )

        # alpha
        return [self._up(self._alpha_trails(frames))], (
            "This single image overlays the last frames with older frames faded out, "
            "so moving objects leave a fading trail. The brightest copy is the current "
            "position; the trail points back to where it came from."
        )

    # --- encodings ---

    def _temporal_rgb(self, frames: list[np.ndarray]) -> Image.Image:
        recent = frames[-3:]
        while len(recent) < 3:  # pad at the start of an episode
            recent = [recent[0]] + recent
        grays = [np.asarray(Image.fromarray(f).convert("L"), dtype=np.uint8) for f in recent]
        return Image.fromarray(np.stack(grays, axis=-1), mode="RGB")

    def _alpha_trails(self, frames: list[np.ndarray]) -> Image.Image:
        recent = frames[-self.history :]
        # Geometric weights: newest brightest, older frames fade out.
        weights = np.array([0.5 ** (len(recent) - 1 - i) for i in range(len(recent))])
        weights = weights / weights.sum()
        acc = np.zeros_like(np.asarray(recent[-1], dtype=np.float32))
        for w, f in zip(weights, recent):
            acc += w * np.asarray(f, dtype=np.float32)
        return Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8))

    def _up(self, img: Image.Image) -> Image.Image:
        if self.image_upscale > 1:
            img = img.resize(
                (img.width * self.image_upscale, img.height * self.image_upscale),
                Image.NEAREST,
            )
        return img
