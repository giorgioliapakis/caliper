"""`screen()`: Robyn-style screening of a snapshot (D150).

The snapshot's daily geo arrays become a national weekly series
(`caliper.screen.data`); experiments become lift studies (`studies`); the
Rust engine (`engine/screen`) searches the hyperparameter space, fits every
model in parallel and selects the Pareto fronts. `to_model_specs` turns the
best of them into ModelSpecs for the Bayesian core.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

import numpy as np

from caliper.contracts.data import ExperimentRow, KpiDefinition
from caliper.contracts.screen import (
    ScreenChannel,
    ScreenChannelHyper,
    ScreenData,
    ScreenEngine,
    ScreenLift,
    ScreenModel,
    ScreenObjectives,
    ScreenResult,
    ScreenSettings,
    ScreenSkipped,
    ScreenSpace,
    ScreenStudy,
    ScreenTerm,
    ScreenTiming,
)
from caliper.contracts.spec import (
    Adstock,
    AdstockFamily,
    ChannelSpec,
    LogNormalPrior,
    ModelSpec,
)
from caliper.engines import MMMDataset
from caliper.screen.data import WEEK, Weekly, decompose, weekly
from caliper.screen.errors import ScreenError

EPOCH = date(1970, 1, 1)
ENGINE_VERSION = "1"


def _day(d: date) -> int:
    return (d - EPOCH).days


def _num(v: Any) -> float | None:
    """Engine floats: numbers, or "inf"/"-inf"/"nan" strings. Non-finite -> None."""
    if v is None:
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _load_params(session, snapshot_id: str, workspace_id: str) -> dict:  # noqa: ANN001
    """The params of this workspace's latest load of the snapshot ({} if none)."""
    from caliper.data.load import _loads
    from caliper.db.models import Run

    q = (
        _loads(workspace_id)
        .where(Run.data_snapshot_id == snapshot_id)
        .order_by(Run.created_at.desc(), Run.id.desc())
        .limit(1)
    )
    run = session.scalars(q).first()
    return {} if run is None else dict(run.manifest.get("params", {}))


def experiments_for(session, snapshot_id: str, workspace_id: str) -> list[dict]:  # noqa: ANN001
    """The experiments recorded with this workspace's load of the snapshot
    (the data contract's `experiments` table, kept in the load run's params)."""
    return list(_load_params(session, snapshot_id, workspace_id).get("experiments") or [])


def kpi_for(session, snapshot_id: str, workspace_id: str) -> dict | None:  # noqa: ANN001
    """The KPI definition (`dataset.yaml`'s `kpi`) the snapshot was loaded with."""
    m = _load_params(session, snapshot_id, workspace_id).get("manifest") or {}
    return m.get("kpi")


def _window(w: Weekly, space: ScreenSpace) -> tuple[int, int]:
    s, e = 0, w.n - 1
    if space.window_start is not None:
        s = next((i for i, d in enumerate(w.dates) if d >= space.window_start), w.n)
    if space.window_end is not None:
        e = max((i for i, d in enumerate(w.dates) if d <= space.window_end), default=-1)
    if e - s + 1 < 8:
        raise ScreenError(
            "E_SCREEN_WINDOW",
            f"The modelling window has {max(e - s + 1, 0)} weeks; screening needs at least 8.",
            hint="Widen window_start/window_end, or load more history.",
        )
    return s, e


def _spend_over(
    ds: MMMDataset, channel: int, start: date, end: date, geos: list[int] | None
) -> float:
    idx = [t for t, d in enumerate(ds.dates) if start <= d <= end]
    if not idx:
        return 0.0
    g = slice(None) if geos is None else geos
    cover = ds.geo_coverage.get(ds.channels[channel], 1.0) or 1.0
    total = float(ds.spend[g][:, idx, channel].sum())
    return total / cover if geos is None else total


def studies(
    ds: MMMDataset,
    w: Weekly,
    experiments: Sequence[ExperimentRow | dict],
    paid: list[str],
    window: tuple[int, int],
    kpi: KpiDefinition | None = None,
) -> tuple[list[dict], list[ScreenStudy], list[ScreenSkipped]]:
    """Experiments as Robyn lift studies (national incremental KPI over the
    test's days, "immediate" scope: a test sees the response to spend during
    the test), D157.

    An experiment must measure the snapshot's KPI (`kpi_name` equal to the
    loaded KPI's name); others are skipped, as is everything when the KPI
    definition isn't known. Units: `incremental_kpi` is in the KPI's units
    and used as is; `roi` is revenue per unit of spend, so it is multiplied by
    the channel's spend over the test, and divided by `revenue_per_kpi` when
    the KPI isn't revenue (skipped if that's unknown); `relative_lift` is
    skipped (it needs a baseline the screen doesn't estimate). A test on some
    geos is scaled to national by spend: national spend over the test / spend
    in the treated geos (the response is assumed proportional to spend). A
    study must span at least two weeks of rows (D157)."""
    out, used, skipped = [], [], []
    rpk = None
    if kpi is not None and not kpi.is_revenue:
        rpk = kpi.revenue_per_kpi or ds.revenue_per_kpi
    first = w.dates[window[0]]
    last = w.dates[window[1]] + timedelta(days=WEEK - 1)
    for raw in experiments:
        e = raw if isinstance(raw, ExperimentRow) else ExperimentRow.model_validate(raw)

        def skip(reason: str, e: ExperimentRow = e) -> None:
            skipped.append(ScreenSkipped(experiment_id=e.experiment_id, reason=reason))

        if kpi is None:
            skip(
                "the snapshot's KPI definition is unknown, so the experiment's KPI can't be checked"
            )
            continue
        if e.kpi_name != kpi.name:
            skip(f"it measures {e.kpi_name!r}; the screen models {kpi.name!r}")
            continue
        if e.channel_id not in paid:
            skip(f"channel {e.channel_id} is not a modelled paid channel")
            continue
        if e.start_date < first or e.end_date > last:
            skip("the test isn't inside the modelling window")
            continue
        k = ds.channels.index(e.channel_id)
        geos = None
        if e.geo_ids:
            ids = [g.strip() for g in e.geo_ids.split(";") if g.strip()]
            unknown = [g for g in ids if g not in ds.geos]
            if unknown:
                skip(f"unknown geos {unknown}")
                continue
            geos = [ds.geos.index(g) for g in ids]
        if e.unit == "relative_lift":
            skip("relative lift needs a baseline the screen doesn't estimate")
            continue
        lift = e.estimate
        if e.unit == "roi":
            if not kpi.is_revenue and rpk is None:
                skip("an ROI (revenue per spend) needs revenue_per_kpi for a non-revenue KPI")
                continue
            lift = e.estimate * _spend_over(ds, k, e.start_date, e.end_date, geos)
            if not kpi.is_revenue:
                lift /= rpk
        if geos is not None:
            treated = _spend_over(ds, k, e.start_date, e.end_date, geos)
            national = _spend_over(ds, k, e.start_date, e.end_date, None)
            if treated <= 0:
                skip("no spend in the treated geos during the test")
                continue
            lift *= national / treated
        if not math.isfinite(lift) or lift == 0:
            skip("the lift is zero or not finite")
            continue
        rows = [i for i, d in enumerate(w.dates) if e.start_date <= d <= e.end_date]
        on_row = e.start_date in w.dates
        stamps = len(rows) + (0 if on_row or not rows or rows[0] == 0 else 1)
        if stamps < 2:
            skip(
                "the test spans fewer than two weekly rows, too short to scale the "
                "model's effect to its days"
            )
            continue
        out.append(
            {
                "channels": [paid.index(e.channel_id)],
                "start_day": _day(e.start_date),
                "end_day": _day(e.end_date),
                "lift_abs": float(lift),
                "scope": "immediate",
            }
        )
        used.append(
            ScreenStudy(
                experiment_id=e.experiment_id,
                channels=[e.channel_id],
                start_date=e.start_date,
                end_date=e.end_date,
                lift_abs=float(lift),
                scope="immediate",
            )
        )
    return out, used, skipped


def _inputs(
    ds: MMMDataset,
    space: ScreenSpace,
    experiments: Sequence[ExperimentRow | dict],
    kpi: KpiDefinition | None = None,
) -> dict[str, Any]:
    w = weekly(ds)
    window = _window(w, space)
    s, e = window
    warnings = list(w.warnings)
    variables: list[dict] = []
    decomposition: list[str] = []
    if space.decomposition == "builtin":
        for name, col in decompose(w.dates, w.kpi).items():
            variables.append(
                {"name": name, "role": "prophet", "sign": "default", "values": col.tolist()}
            )
            decomposition.append(name)
    controls = list(w.control_names) if space.controls is None else list(space.controls)
    missing = [c for c in controls if c not in w.control_names]
    if missing:
        raise ScreenError("E_SCREEN_SPACE", f"Controls not in the snapshot: {missing}.")
    for c in controls:
        col = w.controls[:, w.control_names.index(c)]
        if np.ptp(col[s : e + 1]) == 0:
            warnings.append(f"control {c} is constant over the window: left out")
            continue
        variables.append(
            {
                "name": c,
                "role": "context",
                "sign": space.control_signs.get(c, "default"),
                "values": col.tolist(),
            }
        )
    paid, spend = [], []
    source: dict[str, str] = {}  # what each channel was modelled on
    for k, c in enumerate(w.channels):
        sp = w.spend[:, k]
        if sp[s : e + 1].sum() <= 0:
            warnings.append(f"channel {c} has no spend in the window: left out")
            continue
        vals = sp
        source[c] = "spend"
        if space.use_exposure:
            if w.exposure is None or w.exposure[s : e + 1, k].sum() <= 0:
                warnings.append(f"channel {c} has no exposure data: modelled on spend")
            else:
                vals = w.exposure[:, k]
                source[c] = "exposure"
        paid.append(c)
        spend.append(sp.tolist())
        variables.append({"name": c, "role": "paid", "sign": "positive", "values": vals.tolist()})
    if not paid:
        raise ScreenError("E_SCREEN_NO_MEDIA", "No channel has spend in the modelling window.")
    st, used, skipped = ([], [], [])
    if space.calibrate and experiments:
        st, used, skipped = studies(ds, w, experiments, paid, window, kpi)
        warnings += [f"experiment {k.experiment_id} not used: {k.reason}" for k in skipped]
    data = {
        "dep": w.kpi.tolist(),
        "days": [_day(d) for d in w.dates],
        "day_interval": WEEK,
        "window": [s, e],
        "vars": variables,
        "spend": spend,
    }
    config = {
        "adstock": space.adstock,
        "intercept": space.intercept,
        "intercept_sign": space.intercept_sign,
        "rssd_zero_penalty": space.rssd_zero_penalty,
        "ts_validation": space.ts_validation,
        "solver": {"kind": "glmnet", "thresh": 1e-7, "maxit": 100000}
        if space.solver == "glmnet"
        else {"kind": "exact"},
    }
    rng = lambda r: {"lo": r.lo, "hi": r.hi}  # noqa: E731
    media_space = []
    for c in paid:
        cs = space.channel(c)
        m = {"alpha": rng(cs.alpha), "gamma": rng(cs.gamma)}
        if space.adstock == "geometric":
            m["theta"] = rng(cs.theta)
        else:
            m["shape"] = rng(cs.shape)
            m["scale"] = rng(cs.scale)
        media_space.append(m)
    search_space = {
        "media": media_space,
        "lambda": rng(space.lambda_hp),
        "train_size": rng(space.train_size),
    }
    meta = ScreenData(
        weeks=w.n,
        first_week=w.dates[0],
        last_week=w.dates[-1],
        window_start=w.dates[s],
        window_end=w.dates[e],
        kpi_name=None if kpi is None else kpi.name,
        kpi_is_revenue=ds.revenue_per_kpi is None if kpi is None else kpi.is_revenue,
        revenue_per_kpi=ds.revenue_per_kpi,
        channels=paid,
        controls=[v["name"] for v in variables if v["role"] == "context"],
        decomposition=decomposition,
        studies=used,
        skipped_experiments=skipped,
    )
    return {
        "data": data,
        "config": config,
        "studies": st,
        "space": search_space,
        "meta": meta,
        "warnings": warnings,
        "paid": paid,
        "source": source,
    }


def screen(
    snapshot: MMMDataset,
    spec_space: ScreenSpace | dict | None = None,
    iterations: int = 2000,
    trials: int = 5,
    seed: int = 0,
    *,
    experiments: Sequence[ExperimentRow | dict] = (),
    kpi: KpiDefinition | dict | None = None,
) -> ScreenResult:
    """Screen model specifications on a snapshot, as Robyn does: `trials`
    searches of `iterations` ridge fits each, then the Pareto fronts over
    (NRMSE, DECOMP.RSSD), with MAPE.LIFT when experiments calibrate it.

    Deterministic: the same snapshot, space, iterations, trials and seed
    give the same result on any machine and thread count.

    `kpi` is the snapshot's KPI definition (`dataset.yaml`'s `kpi`, see
    `kpi_for`): experiments are used only if they measure that KPI."""
    from _caliper_engine import screen_search

    space = ScreenSpace.model_validate(spec_space or {})
    if iterations < 1 or trials < 1:
        raise ScreenError("E_SCREEN_SETTINGS", "iterations and trials must be at least 1.")
    kdef = None if kpi is None else KpiDefinition.model_validate(kpi)
    inp = _inputs(snapshot, space, experiments, kdef)
    search_cfg = {
        "iterations": iterations,
        "trials": trials,
        "workers": space.workers,
        "seed": seed,
        "algo": space.algo,
    }
    pareto_cfg = {"fronts": space.pareto_fronts, "min_candidates": space.min_candidates}
    t0 = time.perf_counter()
    raw = json.loads(
        screen_search(
            json.dumps(inp["data"]),
            json.dumps(inp["config"]),
            json.dumps(inp["studies"]),
            json.dumps(inp["space"]),
            json.dumps(search_cfg),
            json.dumps(pareto_cfg),
        )
    )
    seconds = time.perf_counter() - t0
    return _result(raw, inp, space, iterations, trials, seed, snapshot.snapshot_id, seconds)


def _result(
    raw: dict,
    inp: dict,
    space: ScreenSpace,
    iterations: int,
    trials: int,
    seed: int,
    snapshot_id: str | None,
    seconds: float,
) -> ScreenResult:
    meta: ScreenData = inp["meta"]
    paid: list[str] = inp["paid"]
    rows = {m["sol_id"]: m for m in raw["models"]}
    clusters = raw.get("clusters") or {}
    cluster_of = dict(zip(clusters.get("sol_ids", []), clusters.get("cluster", []), strict=True))
    tops = set(clusters.get("top", []))
    rpk = meta.revenue_per_kpi
    calibrated = bool(inp["studies"])
    models = []
    for sel in raw["selected"]:
        row = rows[sel["sol_id"]]
        f = sel["fit"]
        hyper = {}
        for k, c in enumerate(paid):
            h = row["hyper"]["media"][k]
            hyper[c] = ScreenChannelHyper(
                theta=h["theta"] if space.adstock == "geometric" else None,
                shape=h["shape"] if space.adstock != "geometric" else None,
                scale=h["scale"] if space.adstock != "geometric" else None,
                alpha=h["alpha"],
                gamma=h["gamma"],
                inflexion=_num(f["inflexions"][k]),
            )
        terms = [
            ScreenTerm(
                term=t["name"],
                coef=float(t["coef"]),
                contribution=float(t["xdecomp_agg"]),
                share=_num(t["xdecomp_perc"]),
            )
            for t in f["decomp"]
        ]
        contrib = {t.term: t.contribution for t in terms}
        channels = []
        for k, c in enumerate(paid):
            roi = _num(f["roi_total"][k])
            channels.append(
                ScreenChannel(
                    channel_id=c,
                    variable=inp["source"][c],
                    spend=float(f["total_spend"][k]),
                    contribution=contrib[c],
                    roi=roi,
                    revenue_roi=None if roi is None else (roi if rpk is None else roi * rpk),
                    effect_share=_num(f["effect_share"][k]),
                    spend_share=_num(f["spend_share"][k]),
                )
            )
        lift = [
            ScreenLift(
                experiment_id=st.experiment_id,
                measured=st.lift_abs,
                modelled=_num(lr["decomp_abs_scaled"]),
                mape=_num(lr["mape_lift"]),
            )
            for st, lr in zip(meta.studies, f["lift"], strict=True)
        ]
        models.append(
            ScreenModel(
                sol_id=row["sol_id"],
                trial=row["trial"],
                front=row["front"],
                cluster=cluster_of.get(row["sol_id"]),
                top_in_cluster=row["sol_id"] in tops,
                objectives=ScreenObjectives(
                    nrmse=_num(f["nrmse"]),
                    nrmse_train=_num(f["nrmse_train"]),
                    nrmse_val=_num(f["nrmse_val"]),
                    nrmse_test=_num(f["nrmse_test"]),
                    decomp_rssd=_num(f["decomp_rssd"]),
                    mape_lift=_num(f["mape"]) if calibrated else None,
                    rsq_train=_num(f["rsq_train"]),
                    error_score=_num(row["error_score"]),
                ),
                hyperparameters=hyper,
                ridge_lambda=float(f["lambda"]),
                lambda_hp=float(row["lambda_hp"]),
                train_size=float(f["train_size"]),
                decomposition=terms,
                channels=channels,
                lift=lift,
            )
        )
    models.sort(
        key=lambda m: (
            math.inf if m.objectives.error_score is None else m.objectives.error_score,
            m.sol_id,
        )
    )
    n = len(raw["models"])
    return ScreenResult(
        snapshot_id=snapshot_id,
        engine=ScreenEngine(version=ENGINE_VERSION),
        settings=ScreenSettings(iterations=iterations, trials=trials, seed=seed, space=space),
        data=meta,
        n_models=n,
        failed_fits=int(raw["failed"]),
        pareto_fronts=int(raw["fronts"]),
        n_clusters=clusters.get("k"),
        models=models,
        timing=ScreenTiming(
            seconds=seconds, fits_per_second=(n + raw["failed"]) / max(seconds, 1e-9)
        ),
        warnings=[*inp["warnings"], *raw["warnings"]],
    )


#: Weight below which a lag no longer counts towards `max_lag` (share of the
#: largest weight of the adstock's impulse response).
LAG_CUTOFF = 0.01
MAX_LAG = 52
#: The core's limit on `max_lag` (ModelSpec's `Adstock.max_lag`).
MAX_LAG_DAYS = 365
_CHANNEL_NAME = re.compile(r"^[a-z0-9_]+$")


def _max_lag(space: ScreenSpace, h: ScreenChannelHyper, weeks: int) -> int:
    """Weeks until the weekly adstock's impulse response drops below 1% of its
    peak (at least 1, at most 52). The response is computed over the screened
    series' length, `weeks`: Robyn's Weibull scale is a share of it, so a
    shorter impulse would understate Weibull lags."""
    from _caliper_engine import screen_transform

    impulse = np.zeros(max(weeks, 2))
    impulse[0] = 1.0
    kw = (
        {"theta": h.theta or 0.0}
        if space.adstock == "geometric"
        else {"shape": h.shape or 0.0, "scale": h.scale or 0.0}
    )
    resp = np.asarray(screen_transform(space.adstock, impulse, **kw)["x_decayed"])
    if resp.max() <= 0:
        return 1
    above = np.flatnonzero(resp >= LAG_CUTOFF * resp.max())
    return int(min(max(above.max(), 1), MAX_LAG))


def to_model_specs(
    result: ScreenResult,
    n: int = 3,
    *,
    kpi: str | None = None,
    roi_priors: bool = False,
    prior_sigma: float = 0.5,
) -> list[ModelSpec]:
    """ModelSpecs for the Bayesian core (`caliper.engines.caliper_rust`, Meridian's
    geo model in Rust) from the best screened models: each cluster's top model
    first (by error score), then the rest by error score (D158).

    The core fits the snapshot itself: geo by day, geometric adstock with Hill
    saturation, one `max_lag` for all channels, knot seasonality with about
    one knot per four screened weeks (one per day, the default, would make
    national controls collinear with the baseline, D161). A screen is
    national and weekly, so each spec's `max_lag` is in days: 7 times the
    longest lag (in weeks) at which any channel's screened adstock still
    carries at least 1% of its peak, whatever the screened family (at most
    365). Channel names are the snapshot's channel ids, which the core needs.
    Each channel keeps the media the screen modelled it on: `exposure_column`
    is set only where the screen used exposure (with `use_exposure`, a
    channel without exposure data falls back to spend, and so does its spec).

    `roi_priors=True` centres a log-normal prior on each channel's screened
    revenue ROI (the core's ROI; `sigma` = `prior_sigma`). That uses the same
    data twice (once to screen, once to fit), so the posterior will be
    overconfident; prefer experiment priors, and use this only to start a
    search. `kpi` defaults to the screened snapshot's KPI name."""
    ordered = [m for m in result.models if m.top_in_cluster] + [
        m for m in result.models if not m.top_in_cluster
    ]
    specs = []
    space = result.settings.space
    for m in ordered[:n]:
        weeks = max(
            _max_lag(space, m.hyperparameters[c.channel_id], result.data.weeks) for c in m.channels
        )
        lag = min(7 * weeks, MAX_LAG_DAYS)
        channels = []
        for c in m.channels:
            if not _CHANNEL_NAME.match(c.channel_id):
                raise ScreenError(
                    "E_SCREEN_CHANNEL_NAME",
                    f"channel id {c.channel_id!r} is not a valid ModelSpec channel name",
                    "Channel ids must match ^[a-z0-9_]+$ for the core model.",
                )
            prior = None
            roi = c.revenue_roi
            if roi_priors and roi is not None and roi > 0:
                prior = LogNormalPrior(mu=math.log(roi), sigma=prior_sigma)
            channels.append(
                ChannelSpec(
                    name=c.channel_id,
                    spend_column=c.channel_id,
                    exposure_column=c.channel_id if c.variable == "exposure" else None,
                    adstock=Adstock(family=AdstockFamily.GEOMETRIC, max_lag=lag),
                    roi_prior=prior,
                )
            )
        specs.append(
            ModelSpec(
                kpi=kpi or result.data.kpi_name or "kpi",
                kpi_is_revenue=result.data.kpi_is_revenue,
                time_grain="day",
                channels=channels,
                controls=list(result.data.controls),
                seasonality="knots",
                knots=max(1, round(result.data.weeks / 4)),
            )
        )
    return specs
