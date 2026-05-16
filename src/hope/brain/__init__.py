"""Hope's brain-dispatch primitives.

This package centralises the ways Hope hands a prompt to a Claude Code
brain. The two siblings here are:

* ``hope.brain.one_shot`` — ephemeral specialist for one-off prompts that
  used to live on ``claude -p``. Spawns interactive ``claude`` in a
  sibling tmux pane, sends the prompt, reads the reply, kills the pane.
  Stays on Joel's Max subscription; never bills tokens.
* ``hope.voice.brain_session`` (sibling package) — long-lived interactive
  session against the main brain pane, used by the voice loop.

Both pathways are interactive ``claude`` invocations. Hope never calls
``claude -p`` or the Anthropic SDK directly — that's the whole point.
See ``docs/billing-isolation.md`` (if/when it exists) for the why.
"""

from hope.brain.one_shot import one_shot_via_specialist

__all__ = ["one_shot_via_specialist"]
