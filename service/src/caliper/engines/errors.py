"""Errors a fit request is refused with before anything runs, each with its envelope code.

Shared by the Caliper engine and the reference adapters (`caliper_adapters.errors`
re-exports them), so the same problem gets the same code and hint whichever engine
is asked.
"""

from __future__ import annotations


class FitInputError(ValueError):
    """A fit request refused locally. `code` and `hint` go into the CLI envelope."""

    code = "E_DATASET"

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint


class UnsupportedSpecError(FitInputError):
    """The spec asks for something this engine can't express."""

    code = "E_UNSUPPORTED_SPEC"


class TimeGrainError(FitInputError):
    """The calendar contradicts the spec's time grain, or has gaps."""

    code = "E_TIME_GRAIN"


class GeoInvariantError(FitInputError):
    """With one knot per period, an input that is the same in every geo can't be told apart
    from the time baseline (Meridian calls the model unidentifiable, D161)."""

    code = "E_GEO_INVARIANT"


class BadOptionError(FitInputError):
    """An option that doesn't apply to the engine asked for (e.g. --gpu for the Caliper engine)."""

    code = "E_BAD_OPTION"


class IncompatibleRunError(FitInputError):
    """A recorded run whose inputs this checkout maps to the engine differently, so
    rerunning it wouldn't test the same fit (e.g. after an input-mapping change)."""

    code = "E_RUN_INCOMPATIBLE"


class CollinearChannelsError(FitInputError):
    """Two or more channels' spend moves in (near) perfect lockstep, so no model can split
    credit between them (Meridian's EDA refuses such data too, D273, D310)."""

    code = "E_COLLINEAR_CHANNELS"


class NoSpendChannelError(FitInputError):
    """A channel in the spec has no spend in the weeks fitted, so the model has nothing to
    estimate its effect from (and no spend to measure a ROI against): D627."""

    code = "E_CHANNEL_NO_SPEND"
