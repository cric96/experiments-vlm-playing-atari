"""In-process local vision model — no HTTP, no server, lowest possible latency.

Loads a small vision-language model with HuggingFace ``transformers`` and runs inference
in the same Python process, so there is zero network round-trip. The default is
``SmolVLM-256M-Instruct`` — the smallest capable VLM — which runs fast on CPU and fits an
APU easily.

Device:
  * ``auto`` picks CUDA/ROCm if ``torch`` sees it, else CPU.
  * On an AMD APU (e.g. Radeon 890M), plain CPU is the reliable path. For iGPU
    acceleration install a ROCm build of torch and export
    ``HSA_OVERRIDE_GFX_VERSION=11.0.0`` (gfx115x), then set ``device: cuda`` — ROCm
    presents the iGPU as a CUDA device. See the README for the Vulkan/llama.cpp route.

Install: ``uv sync --extra local`` (pulls a CPU build of torch + transformers).
"""

from __future__ import annotations

import re
import time

import numpy as np

from ..perception import Perception, montage
from .base import AgentDecision, VisualAgent


class LocalVLMAgent(VisualAgent):
    def __init__(
        self,
        *,
        num_actions: int,
        action_meanings: list[str],
        env_id: str | None = None,
        ad_hoc_instruction: str | None = None,
        action_history_len: int = 0,
        action_history_prompt_template: str = "Your recent action history (oldest to newest): {history}.",
        model: str = "HuggingFaceTB/SmolVLM-256M-Instruct",  # GAP: try -500M / moondream2
        device: str = "auto",  # auto | cpu | cuda
        max_new_tokens: int = 8,  # we only need a tiny integer out
        perception: str = "single",  # single | stack | temporal | alpha
        history: int = 4,
        image_upscale: int = 1,  # Atari frames are tiny; don't enlarge -> fewer vision tokens
        # SmolVLM/Idefics3 tile each image into many crops by default (huge token count).
        # Atari frames don't need it; off = far fewer vision tokens = much faster.
        image_splitting: bool = False,
        system_prompt: str | None = None,
    ):
        super().__init__(
            num_actions=num_actions,
            action_meanings=action_meanings,
            env_id=env_id,
            ad_hoc_instruction=ad_hoc_instruction,
            action_history_len=action_history_len,
            action_history_prompt_template=action_history_prompt_template,
        )
        import torch  # lazy: only the local backend needs torch/transformers
        import transformers
        from transformers import AutoProcessor

        # transformers >=4.49 renamed AutoModelForVision2Seq -> AutoModelForImageTextToText.
        AutoVLM = getattr(transformers, "AutoModelForImageTextToText", None) or getattr(
            transformers, "AutoModelForVision2Seq"
        )

        self._torch = torch
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        )
        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.processor = AutoProcessor.from_pretrained(model)
        # Disable per-image tiling where the processor supports it (SmolVLM/Idefics3).
        img_proc = getattr(self.processor, "image_processor", None)
        if img_proc is not None and hasattr(img_proc, "do_image_splitting"):
            img_proc.do_image_splitting = image_splitting
        self.model = AutoVLM.from_pretrained(model, torch_dtype=dtype).to(self.device).eval()
        self.model_name = model
        self.max_new_tokens = max_new_tokens
        self._perception = Perception(mode=perception, history=history, image_upscale=image_upscale)
        self.system_prompt = system_prompt or self._default_prompt()

    @property
    def frames_needed(self) -> int:
        return self._perception.needed_history

    def _default_prompt(self) -> str:
        menu = ", ".join(f"{i}={name}" for i, name in enumerate(self.action_meanings))
        instruction_str = ""
        if self.ad_hoc_instruction:
            instruction_str = f"Strategy: {self.ad_hoc_instruction} "
        return (
            "You control an Atari game. Look at the image and reply with ONLY the integer "
            f"index of the best action (0-{self.num_actions - 1}). Actions: {menu}. "
            f"{instruction_str}"
            "Answer with a single digit, nothing else."
        )

    def _decide(self, frames: list[np.ndarray]) -> AgentDecision:
        start = time.perf_counter()
        images, hint = self._perception.build(frames)  # list[PIL.Image]
        if getattr(self, "action_history_len", 0) > 0:
            history_hint = self.format_action_history()
            if history_hint:
                hint = (hint + "\n" + history_hint).strip()
        self._last_view = montage(images)

        content = [{"type": "image"} for _ in images]
        content.append({"type": "text", "text": (self.system_prompt + " " + hint).strip()})
        chat = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], add_generation_prompt=True
        )
        inputs = self.processor(text=chat, images=images, return_tensors="pt").to(self.device)

        with self._torch.no_grad():
            generated = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        # Decode only the newly generated tokens.
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

        latency = time.perf_counter() - start
        return AgentDecision(
            action=self._parse_action(text),
            latency_s=latency,
            info={"model": self.model_name, "device": self.device, "raw": text},
        )

    def _parse_action(self, text: str) -> int:
        for match in re.findall(r"\d+", text):
            value = int(match)
            if 0 <= value < self.num_actions:
                return value
        return self.fallback_action()
