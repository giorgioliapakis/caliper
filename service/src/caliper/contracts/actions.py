"""The actions log: what the brand did about a report's suggestions (D647).

An agent appends to `context/actions.yaml` when a person (or the agent) acts on one of
`caliper report`'s suggestions, naming it by its id. `caliper report --actions` reads the
log, and the next report says, for each suggestion acted on, whether it has been resolved
and how the numbers it was about moved.
"""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, ConfigDict, Field


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suggestion: str = Field(
        min_length=1,
        description="The suggestion's id from report.json (`suggestions[].id`), e.g. "
        "`geo_test:meta`",
    )
    date: dt.date = Field(description="When it was done (or started), YYYY-MM-DD")
    note: str | None = Field(
        default=None, description="What was done, in a sentence: a test's dates, a data fix"
    )
    by: str | None = Field(default=None, description="Who did it: a person's role, or an agent")


class ActionLog(BaseModel):
    """`context/actions.yaml`: every action taken on a suggestion, oldest first."""

    model_config = ConfigDict(extra="forbid")

    actions_version: str = "1"
    actions: list[Action] = Field(default_factory=list)
