# Visual Atari — can a vision LLM play Atari in *real time*?

A small scientific harness for measuring whether vision language models (Claude) can
play Atari games when the game **does not pause to let them think**.

## The idea

Most "LLM plays a game" demos cheat: they freeze the world, ask the model for a move,
apply it, and repeat. That hides the one thing that actually matters for embodied agents
— **latency**. A real robot's camera keeps streaming while the policy computes.

Here the game and the model run as **two concurrent threads**:

- **Game thread** advances the emulator on a fixed wall clock (`game_fps`) and applies
  whatever action the model has *currently* committed to.
- **Agent thread** grabs the latest frame, calls the model (slow!), and writes back a
  new action whenever it finishes.

While the model thinks about frame *t*, the game is already at frame *t + k*. The action
it eventually returns is applied **late and stale**. The experiment measures the score it
achieves anyway, and how that score collapses as you turn the game speed up.

See `src/visual_atari/runner.py` for the two-thread core (the diagram at the top says it
all).

## Install (uv)

```bash
uv sync                 # core deps
uv sync --extra viz     # + live rendering / plotting (optional)
```

Set your key for the Claude agent:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

## Run

```bash
# Zero-cost control: random agent. Validates the whole async pipeline.
uv run run-experiment configs/default.yaml

# The real thing: Claude vision plays Breakout.
uv run run-experiment configs/claude_breakout.yaml

# Local / offline / free: a vision model served by Ollama (OpenAI-compatible API).
#   ollama pull llava          # or qwen2.5vl, llama3.2-vision
uv run run-experiment configs/ollama_breakout.yaml

# Local vision model via LM Studio (OpenAI-compatible server on :1234).
uv run run-experiment configs/lmstudio_breakout.yaml

# Watch it play in a live window (random agent, free).
uv run run-experiment configs/render_demo.yaml
```

### Watching what the model generates (logs)

Every run logs one line per model decision. `--log-level DEBUG` also prints the raw model
output (third-party HTTP chatter is silenced so you only see the model):

```bash
uv run run-experiment configs/lmstudio_smart.yaml --log-level DEBUG
# 10:14:45 INFO gen 2.39s -> action=0 (NOOP) | obs: small colored dots lower-left... | tok in/out=310/31
# 10:14:45 DEBUG raw: '{"observation": "...", "action": 0}'
```

### Watching it play (GUI)

**Single window** — set `environment.render: true` in any config to open gym's live game
window.

**Two windows (recommended)** — set `run.visualize: true` to open *both*:

- **Simulation** — the world advancing on its fixed clock (every game tick).
- **LLM view** — the exact image the model last received (the processed perception:
  `temporal` shows the red/green/blue motion ghosts, `stack` shows the frames side by
  side), overlaid with the chosen action, latency, observation, and a live
  `stale: N frames` counter.

The Simulation window runs smoothly; the LLM view jumps only when the agent finishes a
decision and visibly lags — that gap **is** the latency the experiment measures.

```bash
uv run run-experiment configs/dual_view.yaml        # free: random agent, simulated 1s latency
uv run run-experiment configs/lmstudio_dual.yaml    # gemma-4 + temporal motion view
```

Tip: in `dual_view.yaml` the random agent's `think_time_s: 1.0` makes the lag obvious
without spending a token.

### Backends

Pick the agent with `agent.kind` in the config:

| `kind` | backend | needs |
|---|---|---|
| `random` | uniform baseline (control) | nothing |
| `claude` | Anthropic vision (`claude_agent.py`) | `ANTHROPIC_API_KEY` |
| `openai` / `ollama` | **any OpenAI-compatible `/v1` server** (`openai_agent.py`) | a running server |
| `local` | **in-process VLM, no server, lowest latency** (`local_agent.py`) | `uv sync --extra local` |

The `openai`/`ollama` backend talks to anything that speaks the OpenAI
`chat/completions` API with image input. Set `base_url` / `model` / `api_key` in the
config's `agent.params`:

| server | `base_url` | `model` (example) |
|---|---|---|
| Ollama | `http://localhost:11434/v1` | `llava`, `qwen2.5vl` |
| LM Studio | `http://localhost:1234/v1` | `google/gemma-4-e4b` |
| vLLM | `http://localhost:8000/v1` | (whatever you serve) |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o` |
| Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | `gemini-2.5-flash` |
| OpenRouter | `https://openrouter.ai/api/v1` | `google/gemini-2.5-flash`, `qwen/qwen2.5-vl-72b-instruct` |

For OpenRouter, **pick a model whose modalities include image** — text-only models (e.g.
the code-apply `morph/morph-v3-large`) can't see the screenshots and fall back to NOOP.
Optional ranking headers go in `agent.params.extra_headers` (`HTTP-Referer` / `X-Title`).

The model must be a **vision-capable** build for image input to work; if it can't see
images the agent safely falls back to NOOP (visible in the results as a flat score).

**Keys without hardcoding** — `api_key` resolves an env var when you give it the var's
name (`GEMINI_API_KEY`), `${GEMINI_API_KEY}`, or `env:GEMINI_API_KEY`; a literal key is
also accepted. So for Gemini: `export GEMINI_API_KEY=...` then
`uv run run-experiment configs/gemini_breakout.yaml`.

Each run writes a timestamped folder under `results/` containing:

- `config.json` — the exact, frozen experiment spec (reproducibility)
- `summary.json` — headline metrics + your hypothesis
- `steps.csv` — every game step (the audit trail behind every reported number)

## Perception strategies (`perception.py`)

A single static Atari frame hides motion — you can't tell which way the ball moves. Set
`agent.params.perception` (works for both `claude` and `openai`/`ollama` backends):

| mode | what the model receives | cost |
|---|---|---|
| `single` | the latest frame (naive baseline) | 1 image |
| `stack` | the last `history` frames as separate images, oldest→newest | N images |
| `temporal` | **one** image with 3 grayscale frames in the R/G/B channels — moving objects show coloured ghosts (red=old → blue=new) | 1 image |
| `alpha` | **one** image: recent frames alpha-composited, older ones faded → motion trails | 1 image |

Plus `observe_first: true` — a describe-then-decide step inside a single call: the model
emits an `observation` field before `action`, grounding the choice (helps non-thinking
models). The chosen `observation` is saved per decision for debugging.

```yaml
agent:
  kind: openai
  params:
    perception: temporal     # single | stack | temporal | alpha
    history: 4               # frames for stack/alpha
    observe_first: true
```

A natural experiment: hold everything else fixed and sweep `perception` across the four
modes — does motion encoding actually raise the score? See `configs/lmstudio_smart.yaml`.

## Ad-hoc Play Instructions (`ad_hoc_instruction`)

You can provide game-specific, ad-hoc strategy tips to the agents to guide their decisions (e.g. telling them how to start a game or keep the paddle aligned).

If no custom instructions are specified, **the harness automatically detects the Atari game being played** from the environment name and injects optimal default ad-hoc play instructions (supporting `Breakout`, `Pong`, `Space Invaders`, `Ms. Pac-Man`, `Seaquest`, `Asteroids`, and `Boxing`).

To override these defaults with your own custom instructions, simply pass `ad_hoc_instruction` inside `agent.params` in your YAML config:

```yaml
agent:
  kind: claude
  params:
    model: claude-3-5-sonnet-latest
    ad_hoc_instruction: "When there is no ball in play, make sure to press FIRE to start/launch the ball."
```


## Local in-process model (zero network latency)

Remote APIs have a ~1s network floor per decision. To get under it, run a tiny
vision-language model **in the same Python process** — no HTTP, no server:

```bash
uv sync --extra local        # torch (ROCm channel) + transformers
uv run run-experiment configs/local_smolvlm.yaml
```

Default model is `SmolVLM-256M-Instruct` (the smallest capable VLM).

**Measured on the Radeon 890M (gfx1150), single 160×210 frame, splitting off:**

| backend | latency / decision |
|---|---|
| iGPU (ROCm, `device: cuda`) | **~235 ms** |
| CPU (24-thread Ryzen) | ~516 ms |
| remote API (Gemini/etc.) | ~1000 ms |

A full run on the iGPU reached **83 decisions per 100 game frames** (action age ~2.3
frames) — the agent finally keeps up with the game clock.

> ⚠️ **Two settings make or break local latency** (both default-on in the model, both
> turned off in `configs/local_smolvlm.yaml`): `image_splitting: false` and
> `image_upscale: 1`. SmolVLM tiles each image into many crops by default — leaving that
> on made decisions **~2.6 s** instead of 235 ms. Keep the frame small and untiled.

### AMD APU (Radeon iGPU) acceleration

`torch` is pulled from the ROCm channel (`pyproject.toml` → `[tool.uv]`, `rocm6.4`). On
this box `torch 2.9.1+rocm6.4` detected **gfx1150** out of the box (`device: cuda`,
"AMD Radeon 890M"). If your ROCm build doesn't bind the iGPU, force it with the override
(set before torch imports):

```bash
HSA_OVERRIDE_GFX_VERSION=11.0.0 uv run run-experiment configs/local_smolvlm.yaml
```

The per-decision log shows `device: cuda` when it's on the GPU; otherwise it falls back to
CPU (still works, slower). Alternative iGPU path: **llama.cpp + Vulkan** (RADV works on the
890M) — heavier to set up, a fallback if ROCm won't bind gfx1150.

> transformers is pinned `<5` — 5.x broke SmolVLM's processor loading.

## Super-fast mode (`fast: true`)

For real-time play where the model can't keep up, the `openai`/`ollama` backend has a
fast preset that minimises per-decision latency:

- output is **only the bare action integer** — no JSON, no `observation`, terse prompt,
  tiny `max_tokens`;
- optionally disable the model's reasoning, which is the **main** latency cost on models
  that think — pass `reasoning_effort: none` (Gemini) or a provider `extra_body`.

```yaml
agent:
  kind: openai
  params:
    fast: true
    reasoning_effort: none   # Gemini: switch off thinking — the big win
    max_tokens: 16
    perception: single
```

⚠️ **Caveat (measured):** fast mode only helps if the model isn't a heavy *thinker* or
you can turn thinking off. `gemma-4-e4b` via LM Studio is a thinking model with no
off-switch, so fast mode there is actually *slower* (it reasons to ~700 tokens before
emitting the integer). Use fast mode with non-thinking models or where `reasoning_effort`
is honoured (e.g. `configs/gemini_fast.yaml`). It pairs naturally with `perception:
single` (least to upload).

## What gets measured (`metrics.py`)

| metric | meaning |
|---|---|
| `mean_return` / `std_return` | game score across episodes |
| `mean_decision_latency_s`, `p95...` | how long the model takes per decision |
| `mean_action_age_frames` | how *stale* the acted-on action was — the latency tax |
| `decisions_per_100_frames` | the model's effective control rate |

## Project layout

```
configs/                experiment specs (YAML) — one file = one experiment
src/visual_atari/
  config.py             dataclasses describing a run; YAML loader
  environment.py        Gymnasium/ALE wrapper (frames + action menu)
  agents/
    base.py             VisualAgent contract (decide() may block)
    random_agent.py     control baseline (+ simulated latency)
    claude_agent.py     Anthropic vision backend  ← most GAPs live here
    openai_agent.py     OpenAI-compatible backend (Ollama / vLLM / OpenAI)
  perception.py         frame-encoding strategies (single/stack/temporal/alpha)
  visualize.py          the two live windows (Simulation + LLM view)
  runner.py             the two-thread async core  ← read this first
  metrics.py            raw records → reported numbers
  experiment.py         orchestration + result writing (entry point)
```

## Gaps for you to fill (search the code for `# GAP`)

The scaffold runs end-to-end today, but the *research* decisions are left to you:

1. **Game-specific prompt** (`claude_agent.py::_default_system_prompt`) — a generic prompt
   plays generically. Describe the objective and a strategy per game.
2. **Model / latency tradeoff** (`claude_breakout.yaml`, `claude_agent.py`) — sweep
   `model` (opus vs haiku) and `max_tokens`. Faster may beat smarter in real time.
3. **Game-speed sweep** (`game_fps`) — the core independent variable. Run {2, 5, 10, 30}
   and plot score vs. `mean_action_age_frames` to show the staleness/score curve.
4. **Stale-action policy** (`run.on_stale_action`) — does repeating the last action beat
   idling (NOOP) while the model thinks?
5. **Perception strategy** — single static frames are barely playable (no motion). The
   `stack` / `temporal` / `alpha` modes (above) give the agent the last K **consecutive
   game frames** (buffered by the runner's game thread, so it's true game motion — not the
   sparse frames the slow agent happened to grab). Sweep the modes and report which wins.
6. **Statistics** — bump `run.episodes` and vary `run.seed` for error bars; add a
   significance test in `metrics.py` when comparing two agents.

## Suggested first experiments

1. `uv run run-experiment configs/default.yaml` — confirm the random floor.
2. Set `agent.params.think_time_s: 2.0` on the random agent and watch the game keep
   moving — proof the asynchrony works before you spend a token.
3. Run `configs/claude_breakout.yaml` at `game_fps: 2`, then `10`, then `30`. Plot the
   collapse.
