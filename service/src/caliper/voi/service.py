"""`recommend_test` for a recorded fit: the CLI's, the MCP tool's and replay's one path (D358).

The fit's draws are read from object storage; when they aren't there (an older run, or
another store), the recommendation refits its manifest on its frozen snapshot with its own seed (the core is bit-identical
per seed, so these are the run's draws; the result hash is checked) and caches the
draws in object storage under the run id. Later recommendations read the cache.

The recommendation is itself recorded as an analysis run (`recommend_test`, kind
analysis) on the fit's snapshot, its options in the params, so `caliper replay`
recomputes it; the timing is left out of the hashed output.
"""

from __future__ import annotations

import contextlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from caliper.voi.gate import LOSS_GUARD

#: What the recommendation needs from the draws (kept in the cache).
_NEEDED = ("roi", "beta_gm", "incremental_outcome")
_NEEDED_PREFIX = ("alpha_m.", "ec_m.", "roi_m.")


DESIGNS = ("go_dark", "heavy_up", "flighting")


class VoiError(Exception):
    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.hint = hint


@dataclass(frozen=True)
class Options:
    """Everything a recommendation depends on besides the fit (recorded in the params)."""

    weeks: tuple[int, ...] = (4, 8)
    shares: tuple[float, ...] = (0.2, 0.3)
    designs: tuple[str, ...] = ("go_dark", "heavy_up", "flighting")
    horizon_weeks: int = 26
    tail_weeks: int = 8
    max_multiplier: float = 1.5
    min_multiplier: float = 0.5
    cap_monthly: float | None = None
    adjustable: tuple[str, ...] | None = None
    #: growth loop: mean lag in days, and the brand's uncertainty about it (log sd)
    loop_k: float | None = None
    loop_lag_days: float | None = None
    loop_sd_log_k: float = 0.5
    #: posterior widening (D355): `None` (as fitted), a flat tau, or "calibrated"
    widen: str | float | None = 0.5
    pool: float = 0.5
    min_ess: float = 200.0
    n_outer: int = 512
    seed: int = 0
    currency: str | None = None
    #: opt-in confidence gate on today's re-plan (D476): keep a channel's change only if
    #: the posterior is at least this sure it pays; None: no gated plan
    gate: float | None = None
    #: the loss guard on the gated plan (D678, default since its holdout passed, D679):
    #: (percentile, share of planned spend) or None. Runs recorded before it had none.
    loss_guard: tuple[float, float] | None = LOSS_GUARD

    def __post_init__(self) -> None:
        """Reject what the ranking can't use, the same for the CLI, MCP and replay."""
        bad = [d for d in self.designs if d not in DESIGNS]
        if bad or not self.designs:
            raise ValueError(f"designs are {', '.join(DESIGNS)}")
        if not self.weeks or any(int(w) != w or w < 1 for w in self.weeks):
            raise ValueError("weeks are whole numbers of at least 1")
        if not self.shares or any(not 0 < x < 1 for x in self.shares):
            raise ValueError("shares of regions are between 0 and 1")
        if not (self.horizon_weeks >= 1 and self.tail_weeks >= 0):
            raise ValueError("the horizon is at least a week, the tail at least zero")
        if not (0 <= self.min_multiplier <= 1 <= self.max_multiplier):
            raise ValueError("min multiplier is in [0, 1], max multiplier at least 1")
        if self.cap_monthly is not None and not self.cap_monthly > 0:
            raise ValueError("the monthly cap is positive")
        if self.loop_k is not None and not (self.loop_k >= 0 and self.loop_sd_log_k >= 0):
            raise ValueError("the loop's k and its log sd are non-negative")
        if self.loop_lag_days is not None and not self.loop_lag_days > 0:
            raise ValueError("the loop's mean lag is positive")
        if not (0 <= self.pool <= 1 and self.min_ess >= 0):
            raise ValueError("pool is in [0, 1], min_ess non-negative")
        if not (1 <= self.n_outer <= 100_000):
            raise ValueError("n_outer is between 1 and 100000")
        parse_widen(self.widen)
        if self.gate is not None and not (0.5 <= self.gate < 1):
            raise ValueError("the gate is a confidence between 0.5 and 1 (0.9 was measured)")
        if self.loss_guard is not None:
            pct, share = self.loss_guard
            if not (0 < pct < 50 and 0 <= share <= 1):
                raise ValueError(
                    "the loss guard is a percentile in (0, 50) and a share of planned spend "
                    "in [0, 1]"
                )

    def to_params(self) -> dict:
        d = asdict(self)
        for k in ("weeks", "shares", "designs", "adjustable", "loss_guard"):
            if d[k] is not None:
                d[k] = list(d[k])
        return d

    @classmethod
    def from_params(cls, d: dict) -> Options:
        d = dict(d)
        for k in ("weeks", "shares", "designs", "adjustable", "loss_guard"):
            if d.get(k) is not None:
                d[k] = tuple(float(x) for x in d[k]) if k == "loss_guard" else tuple(d[k])
        # strict: a recorded run replays with exactly its own options, and a field this
        # version doesn't know (or lacks) is an error, not a silent default
        fields = set(cls.__dataclass_fields__)
        # runs recorded before the gate existed (D476) had no gate
        # and runs recorded before the loss guard (D678) had none
        if set(d) <= fields and fields - set(d) <= {"gate", "loss_guard"}:
            for k in fields - set(d):
                d[k] = None
        if set(d) != fields:
            raise ValueError(
                f"recorded options don't match this version's (unknown "
                f"{sorted(set(d) - fields)}, missing {sorted(fields - set(d))})"
            )
        return cls(**d)


def parse_widen(x) -> str | float | None:
    """`--widen`: none, a model-error tau, or "calibrated"."""
    if x is None or x == "" or x == "none":
        return None
    if x == "calibrated":
        return x
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError("widen is a number (a model-error tau) or 'calibrated'") from None
    if not (v >= 0 and v < 10):
        raise ValueError("a model-error tau is between 0 and 10")
    return v


@dataclass
class Loaded:
    spec: Any
    weekly: Any
    daily: Any
    draws: dict[str, np.ndarray]
    diagnostics: dict = field(default_factory=dict)
    cached: bool = False


def _fit_manifest(session, run_id: str):
    from caliper.runs.store import load_manifest

    got = load_manifest(session, run_id)
    if got is None:
        raise VoiError("E_RUN_NOT_FOUND", f"No run {run_id}.", hint="List fits: caliper runs list")
    manifest, result_hash = got
    if str(manifest.kind) != "fit":
        raise VoiError("E_NOT_A_FIT", f"Run {run_id} is a {manifest.kind}, not a fit.")
    if manifest.engine.name != "caliper":
        raise VoiError(
            "E_VOI_ENGINE",
            f"Run {run_id} was fitted by {manifest.engine.name}; test ranking needs the Caliper "
            "engine's posterior draws.",
            hint="Fit the same spec with --engine caliper, then rank tests on that run.",
        )
    return manifest, result_hash


def _unflatten(table) -> dict[str, np.ndarray]:
    """Draws from the stored long table (`storage._flatten`), as (1, N, ...) arrays of
    the parameters VOI needs."""
    cols = table.column_names
    out: dict[str, np.ndarray] = {}
    groups: dict[str, list[tuple[tuple[int, ...], str]]] = {}
    for c in cols:
        if c in ("chain", "draw"):
            continue
        m = re.fullmatch(r"(.+)\[([\d,]+)\]", c)
        name, idx = (m.group(1), tuple(int(i) for i in m.group(2).split(","))) if m else (c, ())
        if name in _NEEDED or name.startswith(_NEEDED_PREFIX):
            groups.setdefault(name, []).append((idx, c))
    n = table.num_rows
    for name, items in groups.items():
        if items[0][0] == ():
            out[name] = np.asarray(table.column(items[0][1]), float).reshape(1, n)
            continue
        shape = tuple(max(i[k] for i, _ in items) + 1 for k in range(len(items[0][0])))
        arr = np.empty((n, *shape))
        for idx, c in items:
            arr[(slice(None), *idx)] = np.asarray(table.column(c), float)
        out[name] = arr.reshape(1, n, *shape)
    return out


def load_fit(session, run_id: str, refit: bool = False, write_cache: bool = True) -> Loaded:
    """The fit's spec, data (weekly as fitted, and the daily snapshot) and draws.
    `write_cache=False` (the MCP tool) never writes: a refit's draws aren't cached."""
    from caliper import storage
    from caliper.datasets import load_snapshot
    from caliper.engines.caliper_rust import ENGINE, load_fit_data

    manifest, result_hash = _fit_manifest(session, run_id)
    weekly = load_fit_data(session, manifest)
    daily = load_snapshot(session, manifest.data_snapshot_id)
    if len(daily.dates) < 2 or (daily.dates[1] - daily.dates[0]).days != 1:
        raise VoiError(
            "E_VOI_GRAIN",
            "Test ranking needs the daily history: it calibrates each test's noise with "
            "placebo tests on the brand's own days.",
            hint="Load the data at daily grain and fit on that snapshot.",
        )
    draws, cached = None, False
    if not refit:
        try:
            draws, cached = _unflatten(storage.get_draws_table(run_id)), True
        except Exception:  # noqa: BLE001 - no cache yet (or unreadable): refit
            draws = None
    # the fit's own recorded diagnostics, whether the draws come from the cache or a
    # refit, so a replay sees the same warnings and calibration features
    from caliper.db.models import Run

    row = session.get(Run, run_id)
    rd = (row.diagnostics or {}) if row is not None else {}
    diag = {"rhat_max": rd.get("rhat_max"), "converged": rd.get("converged", True)}
    if draws is None:
        from caliper.manifest import result_hash as hash_of

        out = ENGINE.fit(manifest.spec, weekly, seed=manifest.seeds.get("engine"))
        if result_hash and hash_of(out.estimates) != result_hash:
            raise VoiError(
                "E_VOI_REFIT",
                f"Refitting run {run_id} didn't reproduce its result (hash mismatch), so these "
                "wouldn't be its draws.",
                hint="Check `caliper replay` on the run; fit again if the data or engine changed.",
            )
        draws = {k: v for k, v in out.draws.items() if k in _NEEDED or k.startswith(_NEEDED_PREFIX)}
        # the cache is an optimisation: a store that can't take it changes nothing
        if write_cache:
            with contextlib.suppress(Exception):
                storage.put_draws(run_id, draws)
    return Loaded(manifest.spec, weekly, daily, draws, diag, cached)


def _widening(opt: Options, d, loaded: Loaded):
    from caliper.voi import widen

    if opt.widen in (None, "", "none", 0, 0.0):
        return None, None
    if opt.widen == "calibrated":
        try:
            from caliper import interval_calibration as ic
        except ImportError:
            return None, (
                "No interval calibration is installed (it arrives with branch `coverage`); "
                "ranked on the posterior as fitted."
            )
        n_weeks = len(loaded.weekly.dates)
        spec = loaded.spec.model_dump(mode="json")
        f = ic.Features(
            n_geos=len(loaded.weekly.geos),
            n_weeks=n_weeks,
            n_channels=len(loaded.weekly.channels),
            rhat_max=loaded.diagnostics.get("rhat_max"),
            # a configuration the table never saw gets its widest widening here too (D390)
            unsupported=tuple(ic.unsupported_config(spec, {}, n_weeks)),
        )
        return widen.from_calibration(d.roi, d.channels, f, module=ic, mode="mean"), None
    return widen.flat(d.channels, float(opt.widen), mode="mean"), None


def decision_settings(opt: Options, widening):
    """The decision and ranking settings `opt` stands for (a ranking and a forecast built
    on the same advice run share them)."""
    from caliper.voi import Decision, Settings

    dec = Decision(
        horizon_weeks=opt.horizon_weeks,
        tail_weeks=opt.tail_weeks,
        max_multiplier=opt.max_multiplier,
        min_multiplier=opt.min_multiplier,
        cap_monthly=opt.cap_monthly,
        adjustable=opt.adjustable,
    )
    settings = Settings(
        n_outer=opt.n_outer, seed=opt.seed, widening=widening, min_ess=opt.min_ess, pool=opt.pool
    )
    return dec, settings


def recommend_for_run(
    session, run_id: str, opt: Options | None = None, write_cache: bool = True
) -> tuple[dict, list[str]]:
    """The ranking for a recorded fit, and warnings. Computes only: recording it is
    `record_recommendation`'s; with `write_cache=False` nothing at all is written."""
    opt = opt or Options()
    from caliper.voi import Panel, draws_from_fit, recommend
    from caliper.voi.loop import Loop

    loaded = load_fit(session, run_id, write_cache=write_cache)
    warnings: list[str] = []
    d = draws_from_fit(loaded.spec, loaded.weekly, loaded.draws, {"run_id": run_id})
    panel = Panel.from_dataset(loaded.daily, d.channels)
    wd, note = _widening(opt, d, loaded)
    if note:
        warnings.append(note)
    loop = None
    if opt.loop_k is not None:
        if opt.loop_lag_days is None:
            raise VoiError("E_VOI_LOOP", "A growth loop needs its mean lag (--loop-lag-days).")
        loop = Loop.from_mean_lag(opt.loop_k, opt.loop_sd_log_k, opt.loop_lag_days)
    dec, settings = decision_settings(opt, wd)
    try:
        out, ctx = recommend(
            d,
            panel,
            dec,
            loop=loop,
            settings=settings,
            candidate_options={
                "weeks": tuple(opt.weeks),
                "shares": tuple(opt.shares),
                "designs": tuple(opt.designs),
            },
            currency=opt.currency,
        )
    except ValueError as exc:
        raise VoiError("E_VOI_SETUP", str(exc)) from exc
    if opt.gate is not None:
        from caliper.voi import gate

        try:
            g = gate.gated_plan(ctx.problem, opt.gate, d.channels, guard=opt.loss_guard)
        except ValueError as exc:  # a solver refusal: an envelope error, not a crash
            raise VoiError("E_VOI_SETUP", f"the gated plan: {exc}") from exc
        out["gated"] = {**g, "sentence": gate.sentence(g)}
    out["fit_run_id"] = run_id
    out["draws_cached"] = loaded.cached
    if loaded.diagnostics.get("converged") is False:
        warnings.append("The fit didn't converge; the ranking inherits its unreliability.")
    if wd is None and not note:
        warnings.append(
            "Ranked on the posterior as fitted. Fitted intervals are too narrow on simulated "
            "brands (D301), so values are likely understated; the default widening (0.5) "
            "corrects for that."
        )
    return out, warnings


def replay_output(manifest, session) -> dict:
    """The `recommend_test` analysis's output: the ranking with its warnings, without
    timing or cache state, so a replay hashes the same."""
    p = manifest.params
    out, warnings = recommend_for_run(session, p["fit_run_id"], Options.from_params(p["options"]))
    out.pop("timing", None)
    out.pop("draws_cached", None)
    out["warnings"] = warnings
    return out


def check_fit_in_workspace(session, run_id: str, workspace: str) -> None:
    from caliper.db.models import Run

    row = session.get(Run, run_id)
    if row is None or (row.workspace_id is not None and row.workspace_id != workspace):
        raise VoiError(
            "E_RUN_NOT_FOUND",
            f"No fit {run_id} in workspace {workspace}.",
            hint="List fits: caliper runs list",
        )


def compute_recommendation(session, run_id: str, opt: Options, workspace: str) -> dict:
    """The ranking for fit `run_id` in `workspace`, read-only (the MCP tool, brief 6.6:
    `propose` is its only write): no analysis run recorded, no draws cached."""
    check_fit_in_workspace(session, run_id, workspace)
    out, warnings = recommend_for_run(session, run_id, opt, write_cache=False)
    out.pop("draws_cached", None)
    return {**out, "warnings": warnings}


def record_recommendation(
    session, run_id: str, opt: Options, actor, workspace: str
) -> tuple[str, dict, float]:
    """Rank tests on fit `run_id` and record it as a `recommend_test` analysis run in
    `workspace` (the fit must belong to it). Returns (analysis run id, output, seconds)."""
    import time

    from caliper import analyses

    check_fit_in_workspace(session, run_id, workspace)
    manifest, _ = _fit_manifest(session, run_id)
    t0 = time.perf_counter()
    rid, out = analyses.record(
        session,
        "recommend_test",
        manifest.data_snapshot_id,
        actor,
        workspace_id=workspace,
        params={"fit_run_id": run_id, "options": opt.to_params()},
        reason="recommend test",
    )
    return rid, out, time.perf_counter() - t0


def slim(out: dict, top: int | None) -> dict:
    """The output with the candidate list cut to `top` (None or 0: all)."""
    if not top:
        return out
    return {**out, "candidates": out["candidates"][:top], "n_candidates": len(out["candidates"])}
