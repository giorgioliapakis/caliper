"""Runners and the run registry.

A runner turns a manifest into a result. Every runner must be a pure function
of its manifest (spec, params, seeds, data snapshot), so replay can check it.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from caliper.contracts import Actor, Diagnostics, Estimate, RunManifest, RunResult, RunStatus
from caliper.manifest import result_hash

Runner = Callable[[RunManifest], RunResult]
RUNNERS: dict[str, Runner] = {}
#: Engines whose `replay --no-cache` is a fresh, recorded refit (a new run with a parent),
#: not a rerun of the same run. fn(run_id, actor) -> envelope data; see caliper_adapters.runs.
REFITTERS: dict[str, Callable[[str, Actor | None], dict]] = {}


@dataclass(frozen=True)
class Caller:
    """Who asked for a run to execute (e.g. `caliper replay --token`), for runners that need to know."""

    actor: Actor | None
    workspace_id: str | None


_CALLER: ContextVar[Caller | None] = ContextVar("caliper_run_caller", default=None)


@contextlib.contextmanager
def as_caller(actor: Actor | None, workspace_id: str | None) -> Iterator[None]:
    token = _CALLER.set(Caller(actor, workspace_id))
    try:
        yield
    finally:
        _CALLER.reset(token)


def current_caller() -> Caller | None:
    return _CALLER.get()


def register(name: str) -> Callable[[Runner], Runner]:
    def deco(fn: Runner) -> Runner:
        RUNNERS[name] = fn
        return fn

    return deco


#: Modules that register runners when imported.
PLUGINS = (
    "caliper.analyses",
    "caliper.engines.caliper_rust",
    "caliper.experiments",
    "caliper.guard.lift",
)


def _find(registry: dict, name: str):
    import importlib

    for mod in PLUGINS:
        importlib.import_module(mod)
    found = registry.get(name)
    if found is None:
        from caliper.plugins import load_plugins

        load_plugins()
        found = registry.get(name)
    return found


def refitter(engine_name: str):
    return _find(REFITTERS, engine_name)


def execute(manifest: RunManifest) -> RunResult:
    runner = _find(RUNNERS, manifest.engine.name)
    if runner is None:
        raise KeyError(f"No runner registered for engine {manifest.engine.name!r}")
    return runner(manifest)


@register("toy")
def toy_runner(manifest: RunManifest) -> RunResult:
    """Deterministic stand-in engine: draws fake ROI posteriors from the seed.

    Exists so the manifest, storage and replay path can be tested before the
    real engines land. Its numbers mean nothing.
    """
    seed = manifest.seeds.get("engine", 0)
    rng = np.random.default_rng(seed)
    channels = [c.name for c in manifest.spec.channels] if manifest.spec else ["channel"]
    estimates = []
    for name in channels:
        draws = rng.lognormal(mean=0.0, sigma=0.4, size=2000)
        lo, mid, hi = np.quantile(draws, [0.05, 0.5, 0.95])
        estimates.append(
            Estimate(
                channel=name, metric="roi", estimate=float(mid), ci_low=float(lo), ci_high=float(hi)
            )
        )
    done = manifest.model_copy(
        update={"status": RunStatus.SUCCEEDED, "finished_at": datetime.now(UTC)}
    )
    return RunResult(
        manifest=done,
        diagnostics=Diagnostics(
            rhat_max=1.0, ess_bulk_min=2000, ess_tail_min=2000, divergences=0, converged=True
        ),
        estimates=estimates,
        result_hash=result_hash(estimates),
    )
