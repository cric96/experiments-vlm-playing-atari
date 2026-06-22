"""Visual Atari: measuring whether vision LLMs can play Atari games in real time.

The central design choice of this experiment is *asynchrony*: the game advances on
its own fixed clock, and the model decides actions in a separate thread. The model
never pauses the world to think. This mirrors the real constraint on embodied agents
(a robot, a self-driving stack): perception/decision latency is non-negotiable, and
the environment does not wait.

See ``runner.AsyncRunner`` for the two-thread core and ``experiment.py`` for the
orchestration of a full scientific run.
"""

__version__ = "0.1.0"
