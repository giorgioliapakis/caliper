"""Progress for long commands, on stderr (D193).

`--json` keeps stdout for the one envelope, so a person or agent watching a long fit
(a Meridian reference fit on Modal takes about 15 minutes for the demo) still sees that
it's alive: a line when it starts, one every `CALIPER_PROGRESS_SECONDS` (default 30)
while it runs, and one when it ends. `CALIPER_PROGRESS_SECONDS=0` turns them off.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TextIO

DEFAULT_EVERY = 30.0


def _every() -> float:
    try:
        return float(os.environ.get("CALIPER_PROGRESS_SECONDS", DEFAULT_EVERY))
    except ValueError:
        return DEFAULT_EVERY


def elapsed(seconds: float) -> str:
    """'45s', '2m05s', '1h03m'."""
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


@contextmanager
def ticking(label: str, *, note: str | None = None, stream: TextIO | None = None) -> Iterator[None]:
    """Report `label` on stderr when it starts, every few seconds while it runs, and when
    it ends (with how long it took, and whether it failed)."""
    every = _every()
    out = stream or sys.stderr
    if every <= 0:
        yield
        return
    t0 = time.monotonic()
    done = threading.Event()

    def write(line: str) -> None:
        try:
            out.write(f"caliper: {line}\n")
            out.flush()
        except (OSError, ValueError):  # a closed stream must never fail the command
            pass

    write(f"{label}: started" + (f". {note}" if note else ""))

    def tick() -> None:
        while not done.wait(every):
            write(f"{label}: still running ({elapsed(time.monotonic() - t0)})")

    thread = threading.Thread(target=tick, name="caliper-progress", daemon=True)
    thread.start()
    ok = False
    try:
        yield
        ok = True
    finally:
        done.set()
        thread.join(timeout=1)
        write(f"{label}: {'done' if ok else 'failed'} after {elapsed(time.monotonic() - t0)}")


__all__ = ["elapsed", "ticking"]
