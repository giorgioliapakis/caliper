"""Scenario programmes: the plug-in point for programmes that aren't geo-test grids (D254).

The experiment programmes of `grid.PROGRAMMES` are geo tests run after the history.
Other questions a brand asks ("what happens if we scale spend up?", a growth-loop
business's launch) need their own simulation and their own truth. A *scenario* is
that: given one world unit's context (the world, its history as loaded, the shared
fit, the arms estimated so far), it simulates what it needs and returns per-channel
estimates for the arms it scores, with the truth to score them against.

To add one:

1. write a class with `name`, `applies(task) -> bool` and `run(ctx) -> ScenarioResult`
   (in this package, so the record's source hash covers it, D225);
2. add an instance to `SCENARIOS` below;
3. re-freeze the eval manifest with `caliper lab freeze --extend` (D255), which adds
   it to the manifest without touching the frozen worlds or settings.

`run_all` scores each result's arms with `score.score` against both truths and
stores it in the record under `scenarios[name]`; the atlas reads those rows as
programme `scenario:<name>` (aggregated like any programme, never paired against
"no tests" unless the scenario says its truth is the world's own). A scenario that
raises is recorded as an error, and the rest of the world's record is kept.

A refit (e.g. a model given more weeks of data) goes through `Context.refit`, which
keeps the world's time budget (D253) and is refused on worlds past the extra-fit
index (D252).
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any, Protocol

from caliper_sim.lab import score


@dataclass
class ScenarioResult:
    """`arms`: name -> `score.Arm`. `truth`: {"business": Truth, "estimand": Truth}, or
    None to score against the world's own truth (then `paired` is true and the atlas
    may pair it against the same world's model with no tests). `info`: JSON-able
    details kept in the record."""

    arms: dict[str, dict]
    truth: dict[str, dict] | None = None
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Context:
    """What a scenario can read on one world unit. `fit` is the main core fit (with
    its spec under `_spec` and conformed data under `_wk`), or None when it was
    refused or too slow; `draws` is (channels, roi draws, mroi draws) or None."""

    task: Any
    settings: Any
    config: Any
    world: Any
    n_hist: int
    dataset: Any
    kpi_def: dict | None
    truth: dict[str, dict]
    arms: dict[str, dict]
    fit: dict[str, Any] | None
    draws: tuple | None
    extra_fits: bool

    def refit(self, spec, wk=None) -> dict[str, Any]:
        """A core fit of `spec` (on `wk`, default the main fit's data) within the
        world's time budget: `status` ok (with `_roi` / `_mroi` draws), too_slow or
        skipped."""
        from caliper_sim.lab.loop import _run_fit

        if self.fit is None or not self.extra_fits:
            return {"status": "skipped", "reason": "no main fit, or past the extra-fit index"}
        clock = self.fit["_clock"]
        if not clock.room_for(self.fit.get("seconds") or 0.0):
            return {"status": "too_slow", "reason": "not started: no room in the budget"}
        return _run_fit(spec, wk if wk is not None else self.fit["_wk"], clock.deadline())


class Scenario(Protocol):
    name: str

    def applies(self, task) -> bool: ...

    def run(self, ctx: Context) -> ScenarioResult: ...


class ScaleUp:
    """The scale-up scenario (D236-D239, D242) on growth-loop worlds (D262): "if paid
    media rises to `target_monthly` a month, what happens, and how well does each way
    of measuring predict it?" `caliper_sim.lab.scaleup.run_task` simulates the truth
    and runs its approaches (three fits of its own); the result is a prediction of
    extra revenue per spend level, not per-channel ROI, so it scores no ROI arm and is
    kept whole in `info["record"]` for `atlas.scale_up` to summarise."""

    name = "scale_up"
    business_models = ("plg",)
    #: core fits the scenario runs: the MMM on the history, after the ramp, and the
    #: refit control
    n_fits = 3

    def __init__(self, target_monthly: float | None = None) -> None:
        from caliper_sim.lab import scaleup

        self.target_monthly = target_monthly or scaleup.TARGET_MONTHLY

    def applies(self, task) -> bool:
        return task.business_model in self.business_models

    def run(self, ctx: Context) -> ScenarioResult:
        from caliper_sim.lab import scaleup

        info: dict[str, Any] = {"target_monthly": self.target_monthly}
        if ctx.fit is None or not ctx.extra_fits:
            return ScenarioResult(
                arms={}, info={**info, "status": "skipped", "reason": "no main fit"}
            )
        clock = ctx.fit["_clock"]
        if not clock.room_for(ctx.fit.get("seconds") or 0.0):
            return ScenarioResult(
                arms={}, info={**info, "status": "too_slow", "reason": "not started: no room"}
            )
        # every fit gets what is left of the world's budget (D253, D263)
        rec = scaleup.run_task(ctx.task, ctx.settings, self.target_monthly, deadline=clock.deadline)
        st = rec.get("approach_status") or {}
        if rec.get("skipped"):
            status = "skipped"
        elif any(v == "ok" for v in st.values()):
            status = "ok"  # some approaches may be too slow: `approach_status` says which
        elif any(v == "too_slow" for v in st.values()):
            status = "too_slow"
        else:
            status = "error"
        return ScenarioResult(
            arms={}, info={**info, "status": status, "approach_status": st, "record": rec}
        )


#: The scenarios every world unit runs (where they apply).
SCENARIOS: tuple[Scenario, ...] = (ScaleUp(),)


def names() -> list[str]:
    return [s.name for s in SCENARIOS]


def run_all(ctx: Context, errors: list[str], which=None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for sc in SCENARIOS if which is None else which:
        if not sc.applies(ctx.task):
            continue
        try:
            res = sc.run(ctx)
        except Exception as exc:  # noqa: BLE001 - one scenario never loses the record
            tb = traceback.format_exc()
            errors.append(f"scenario {sc.name}: " + tb[-600:])
            msg = f"{type(exc).__name__}: {exc}"[:400]
            # the same shape as a scenario that ran, so it is counted (D263)
            out[sc.name] = {
                "paired": False,
                "info": {"status": "error", "error": msg},
                "arms": {},
                "truth": None,
                "scores": {},
                "error": msg,
                "failed": tb[-2000:],
            }
            continue
        truth = res.truth if res.truth is not None else ctx.truth
        out[sc.name] = {
            "paired": res.truth is None,
            "info": res.info,
            "arms": res.arms,
            "truth": res.truth,
            "scores": {
                arm: {
                    k: score.score(est, truth[k], ctx.settings.close)
                    for k in ("business", "estimand")
                    if k in truth
                }
                for arm, est in res.arms.items()
            },
        }
    return out
