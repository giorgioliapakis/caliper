"""Today, in a brand's timezone, from one injectable clock.

The validator ("is complete.end over yet?") and the demo export ("--end yesterday")
must agree on what today is. Both ask this module, in the dataset's timezone, so a
machine whose local date is already tomorrow (Sydney, while New York is still on
today) doesn't make the demo's complete range land in the future.

`CALIPER_TODAY=YYYY-MM-DD` pins today for every caller: tests and demos are then
deterministic on any date.
"""

from __future__ import annotations

import os
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

ENV = "CALIPER_TODAY"


def today(timezone: str = "UTC", now: datetime | None = None) -> date:
    """Today's date in `timezone`: `CALIPER_TODAY` if set, else the clock's (or `now`'s)."""
    pinned = os.environ.get(ENV)
    if pinned:
        return date.fromisoformat(pinned)
    moment = now if now is not None else datetime.now(UTC)
    return moment.astimezone(ZoneInfo(timezone)).date()
