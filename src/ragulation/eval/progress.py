"""How long-running eval code reports its progress.

`generate.py` and `runner.py` only call a function with a `Progress` value; they
don't know about terminals. `cli.py` passes in a function that draws a progress
bar, and tests pass one that collects the values in a list. It's the same idea
as an `onProgress` callback in Node.
"""

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Progress:
    step: str  # what is happening now, e.g. "lookup" or "Judge"
    done: int
    total: int
    rejected: int = 0  # drafts thrown away by the checks (generation only)


# The type of the callback: `(progress: Progress) => void` in TypeScript.
OnProgress = Callable[[Progress], None]


def ignore_progress(progress: Progress) -> None:
    """The default callback: do nothing."""
