"""Geo engines: the Rust port (default) and meridian-geox itself.

An engine takes the long frame and a request and returns the contract
objects, so the two can run side by side on the same data.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, timedelta
from typing import Any, Protocol

import numpy as np
import pandas as pd

from caliper.contracts.geo import (
    GeoAssignment,
    GeoCellDesign,
    GeoCellReadout,
    GeoCumulativePoint,
    GeoDesign,
    GeoDesignRequest,
    GeoDesignSet,
    GeoEffect,
    GeoExperimentType,
    GeoMethod,
    GeoMethodReadout,
    GeoQualityReport,
    GeoReadout,
    GeoReadoutRequest,
    GeoTestType,
)
from caliper.geo.data import (
    GeoPanel,
    add_cell_spend,
    cell_spend_column,
    check_quality,
    normalise_frame,
)


class GeoEngine(Protocol):
    name: str

    def version(self) -> str: ...

    def design(self, frame: pd.DataFrame, request: GeoDesignRequest) -> GeoDesignSet: ...

    def readout(self, frame: pd.DataFrame, request: GeoReadoutRequest) -> GeoReadout: ...


def _engine():
    import _caliper_engine  # built with `make engine`

    return _caliper_engine


def _design_id(mask: np.ndarray, geos: list[str], request: GeoDesignRequest, data_hash: str) -> str:
    """Stable id of a design: its assignment, geo names, request and data."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(mask, dtype=np.uint32).tobytes())
    h.update(json.dumps(geos).encode())
    h.update(request.model_dump_json().encode())
    h.update(data_hash.encode())
    return "geo-" + h.hexdigest()[:12]


def _finite(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def _prepare_design_frame(frame: pd.DataFrame, request: GeoDesignRequest):
    """Exclusions, then the quality checks, then the checks' exclusions."""
    df = add_cell_spend(normalise_frame(frame, request.kpi), request.cells)
    excluded_geos = set(request.excluded_geos)
    excluded_dates = {pd.Timestamp(d) for d in request.excluded_dates}
    df = df[~df["geo"].isin(excluded_geos) & ~df["date"].isin(excluded_dates)]
    quality = check_quality(
        df,
        request.kpi,
        request.cells,
        is_design=True,
        exclude_outlier_dates=request.exclude_outlier_dates,
        exclude_geos_no_response=request.exclude_geos_no_response,
    )
    if request.exclude_geos_no_response:
        excluded_geos |= set(quality.outlier_geos)
    if request.exclude_outlier_dates:
        excluded_dates |= {pd.Timestamp(d) for d in quality.outlier_dates}
    df = df[~df["geo"].isin(excluded_geos) & ~df["date"].isin(excluded_dates)]
    quality.excluded_geos = sorted(excluded_geos)
    quality.excluded_dates = sorted(d.date() for d in excluded_dates)
    return df, quality


def _design_config(request: GeoDesignRequest) -> dict[str, Any]:
    return {
        "experiment_duration": request.experiment_duration_days,
        "cells": [
            {
                "experiment_type": c.experiment_type.value,
                "cost_per_incremental_conversion": c.cost_per_incremental_conversion,
                "budget": c.budget,
                "budget_pct": c.budget_pct,
            }
            for c in request.cells
        ],
        "assignment": request.assignment.value,
        "alpha": request.alpha,
        "power": request.power,
        "test_type": request.test_type.value,
        "design_output_count": request.design_output_count,
        "n_candidates": request.n_candidates,
        "n_ranked_candidates": request.n_ranked_candidates,
        "max_candidate_generation_retries": request.max_candidate_generation_retries,
        "seed": request.seed,
        "slope_tolerance": request.slope_tolerance,
        "min_r2": request.min_r2,
        "num_strata": request.num_strata,
        "k_means_iterations": request.k_means_iterations,
        "max_conversions_percent": request.max_conversions_percent,
    }


def _spend_cols(request: GeoDesignRequest) -> list[str]:
    return [c for c in (cell_spend_column(c) for c in request.cells) if c is not None]


class RustGeoEngine:
    """The Rust port of meridian-geox 1.0.1 (`engine/geo`)."""

    name = "caliper"

    def version(self) -> str:
        return _engine().GEO_ENGINE_VERSION

    # -- design ---------------------------------------------------------------

    def design(self, frame: pd.DataFrame, request: GeoDesignRequest) -> GeoDesignSet:
        df, quality = _prepare_design_frame(frame, request)
        panel = GeoPanel.from_frame(df, request.kpi, _spend_cols(request))
        if unknown := set(request.included_control_geos) - set(panel.geos):
            dropped = sorted(unknown & set(quality.outlier_geos))
            if dropped:
                raise ValueError(
                    f"included_control_geos {dropped} were left out because they have spend but "
                    "no response; fix their data or set exclude_geos_no_response=False"
                )
            raise ValueError(f"included_control_geos not in the data: {sorted(unknown)}")
        forced = [g in set(request.included_control_geos) for g in panel.geos]
        spend = [panel.spend[col] if (col := cell_spend_column(c)) else None for c in request.cells]
        r = _engine().geo_run_design(panel.kpi, spend, forced, json.dumps(_design_config(request)))
        strata = r["geo_strata"]
        data_hash = panel.content_hash()
        designs = []
        for i in range(r["masks"].shape[0]):
            mask = r["masks"][i]
            cells = []
            for j, c in enumerate(request.cells):
                cells.append(
                    GeoCellDesign(
                        cell=f"cell_{j + 1}",
                        experiment_type=c.experiment_type,
                        channel_ids=c.channel_ids,
                        treatment_geos=[
                            g for g, m in zip(panel.geos, mask, strict=True) if m == j + 1
                        ],
                        mde=float(r["mde"][i, j]),
                        mde_abs=float(r["mde_abs"][i, j]),
                        p_value_aa=float(r["p_value_aa"][i, j]),
                        r2=float(r["r2"][i, j]),
                        budget=float(r["budget"][i, j]),
                        design_implied_cpic=float(r["design_implied_cpic"][i, j]),
                        treatment_conversions_pct=float(r["treatment_conversions_pct"][i, j]),
                        treatment_geo_count=int(r["treatment_geo_count"][i, j]),
                    )
                )
            designs.append(
                GeoDesign(
                    design_id=_design_id(mask, panel.geos, request, data_hash),
                    rank=i + 1,
                    max_mde=float(r["max_mde"][i]),
                    cells=cells,
                    control_geos=[g for g, m in zip(panel.geos, mask, strict=True) if m == 0],
                    excluded_geos=quality.excluded_geos,
                    excluded_dates=quality.excluded_dates,
                    geo_strata=None
                    if strata is None
                    else {g: int(s) for g, s in zip(panel.geos, strata, strict=True)},
                    data_start=panel.dates[0],
                    data_end=panel.dates[-1],
                    data_hash=data_hash,
                    request=request,
                )
            )
        return GeoDesignSet(
            designs=designs,
            n_candidates=r["n_candidates"],
            n_scored=r["n_scored"],
            n_passed_r2=r["n_passed_r2"],
            n_passed_aa=r["n_passed_aa"],
            warnings=list(r["warnings"]),
            quality=quality,
            engine=f"{self.name} {self.version()}",
            data_hash=data_hash,
        )

    # -- readout --------------------------------------------------------------

    def readout(self, frame: pd.DataFrame, request: GeoReadoutRequest) -> GeoReadout:
        d = request.design
        drq = d.request
        alpha = request.alpha if request.alpha is not None else drq.alpha
        test_type = request.test_type or drq.test_type
        spend_cols = _spend_cols(drq)
        base = add_cell_spend(normalise_frame(frame, drq.kpi), drq.cells)

        # Analysis data: the design's excluded geos and the requested excluded
        # dates, then pre-test outlier dates.
        excluded = {pd.Timestamp(x) for x in request.excluded_dates}
        adf = base[~base["geo"].isin(set(d.excluded_geos)) & ~base["date"].isin(excluded)]
        design_geos = set(d.control_geos).union(*(c.treatment_geos for c in d.cells))
        if (have := set(adf["geo"].unique())) != design_geos:
            raise ValueError(
                "the analysis data's geos don't match the design's (geos only in the data: "
                f"{sorted(have - design_geos)}; only in the design: {sorted(design_geos - have)})"
            )
        pretest_end = request.pretest_end or (request.analysis_start - timedelta(days=1))
        # meridian-geox counts pre-test dates after the requested exclusions
        # but before outlier dates are dropped.
        n_pre = int(adf.loc[adf["date"] <= pd.Timestamp(pretest_end), "date"].nunique())
        quality = check_quality(
            adf,
            drq.kpi,
            drq.cells,
            is_design=False,
            pretest_end=pretest_end,
            exclude_outlier_dates=request.exclude_outlier_dates,
        )
        if request.exclude_outlier_dates and quality.outlier_dates:
            adf = adf[~adf["date"].isin([pd.Timestamp(x) for x in quality.outlier_dates])]
        quality.excluded_dates = sorted(
            set(request.excluded_dates)
            | (set(quality.outlier_dates) if request.exclude_outlier_dates else set())
        )
        quality.excluded_geos = list(d.excluded_geos)
        panel = GeoPanel.from_frame(adf, drq.kpi, spend_cols)
        dates = np.array(panel.dates)
        pre_keep = dates <= pretest_end
        test_keep = (dates >= request.analysis_start) & (dates <= request.analysis_end)
        n_val = drq.experiment_duration_days
        if n_pre < 3 * n_val:
            raise ValueError(
                f"the pre-test (the days before the test that the regression learns from) has "
                f"{n_pre} dates; the readout needs at least 3 x the experiment "
                f"duration, {3 * n_val} dates"
            )
        if not test_keep.any():
            raise ValueError("no data between analysis_start and analysis_end")
        warnings: list[str] = []
        if request.analysis_start <= d.data_end:
            warnings.append(
                f"analysis_start {request.analysis_start} is inside the design data (which ends "
                f"{d.data_end}), so the design's checks saw part of the test period."
            )
        span = (request.analysis_end - request.analysis_start).days + 1
        if int(test_keep.sum()) < span:
            warnings.append(
                f"the test window spans {span} days but the data has {int(test_keep.sum())} of "
                "them (missing, excluded or past the last date)."
            )
        pre, test = panel.rows(pre_keep), panel.rows(test_keep)

        mask = np.zeros(len(panel.geos), dtype=np.uint32)
        index = {g: i for i, g in enumerate(panel.geos)}
        for j, cell in enumerate(d.cells):
            if missing := [g for g in cell.treatment_geos if g not in index]:
                raise ValueError(f"{cell.cell} treatment geos missing from the data: {missing}")
            for g in cell.treatment_geos:
                mask[index[g]] = j + 1

        cfg = self._analysis_config(request, alpha, test_type)
        methods: dict[str, list[GeoMethodReadout]] = {c.cell: [] for c in d.cells}
        n_placebos = 0
        if GeoMethod.TBR in request.methods:
            placebos = self._placebos(base, d, panel, mask, cfg, warnings)
            warnings += list(placebos["warnings"])
            n_placebos = int(placebos["masks"].shape[0])
            spend = [
                (pre.spend[col], test.spend[col]) if (col := cell_spend_column(c)) else None
                for c in drq.cells
            ]
            out = _engine().geo_readout(
                pre.kpi, test.kpi, spend, mask, placebos["masks"], json.dumps(cfg)
            )
            for cell, r in zip(d.cells, out, strict=True):
                methods[cell.cell].append(_tbr_method(r, test.dates, alpha))
        if GeoMethod.CLASSIC_TBR in request.methods:
            for j, cell in enumerate(d.cells):
                methods[cell.cell].append(
                    _classic_method(
                        pre.kpi,
                        test.kpi,
                        mask,
                        j + 1,
                        cell.experiment_type,
                        test.dates,
                        alpha,
                        test_type,
                    )
                )
        if GeoMethod.TBR_HAC in request.methods:
            for j, cell in enumerate(d.cells):
                methods[cell.cell].append(
                    _tbr_hac_method(
                        pre,
                        test,
                        mask,
                        j + 1,
                        cell.experiment_type,
                        test.dates,
                        alpha,
                        test_type,
                        cell_spend_column(drq.cells[j]),
                    )
                )
        if GeoMethod.RATIO in request.methods:
            pretest = request.ratio_pretest_days or 3 * n_val
            for j, cell in enumerate(d.cells):
                methods[cell.cell].append(
                    _ratio_method(
                        pre,
                        test,
                        mask,
                        j + 1,
                        cell.experiment_type,
                        test.dates,
                        alpha,
                        test_type,
                        cell_spend_column(drq.cells[j]),
                        pretest,
                    )
                )
        if GeoMethod.SYNTHETIC_CONTROL in request.methods:
            from caliper.geo.synth import synthetic_control_method

            for j, cell in enumerate(d.cells):
                methods[cell.cell].append(
                    synthetic_control_method(
                        pre,
                        test,
                        mask,
                        j + 1,
                        cell.experiment_type,
                        test.dates,
                        alpha,
                        test_type,
                        cell_spend_column(drq.cells[j]),
                        model=request.synth_model,
                        fixed_effects=request.synth_fixed_effects,
                        pretest_days=request.synth_pretest_days,
                        permutation=request.synth_permutation,
                    )
                )
        if GeoMethod.SYNTHDID in request.methods:
            for j, cell in enumerate(d.cells):
                methods[cell.cell].append(
                    _synthdid_method(
                        pre,
                        test,
                        mask,
                        j + 1,
                        cell.experiment_type,
                        test.dates,
                        alpha,
                        test_type,
                        cell_spend_column(drq.cells[j]),
                    )
                )
        if GeoMethod.TRIMMED_MATCH in request.methods:
            from caliper.geo.trimmed_match import trimmed_match_method

            for j, cell in enumerate(d.cells):
                methods[cell.cell].append(
                    trimmed_match_method(
                        pre,
                        test,
                        mask,
                        j + 1,
                        cell.experiment_type,
                        alpha,
                        test_type,
                        cell_spend_column(drq.cells[j]),
                    )
                )

        from caliper.geo.service import agreement

        cells = [
            GeoCellReadout(
                cell=c.cell,
                experiment_type=c.experiment_type,
                treatment_geos=c.treatment_geos,
                methods=methods[c.cell],
                agreement=agreement(
                    methods[c.cell], one_sided=test_type is not GeoTestType.TWO_SIDED
                ),
            )
            for c in d.cells
        ]
        return GeoReadout(
            design_id=d.design_id,
            analysis_start=request.analysis_start,
            analysis_end=request.analysis_end,
            cells=cells,
            n_placebos=n_placebos,
            warnings=warnings,
            quality=quality,
            engine=f"{self.name} {self.version()}",
            data_hash=panel.content_hash(),
        )

    @staticmethod
    def _analysis_config(
        request: GeoReadoutRequest, alpha: float, test_type: GeoTestType
    ) -> dict[str, Any]:
        drq = request.design.request
        return {
            "experiment_duration": drq.experiment_duration_days,
            "cells": [c.experiment_type.value for c in drq.cells],
            "assignment": drq.assignment.value,
            "alpha": alpha,
            "test_type": test_type.value,
            "seed": drq.seed,
            "n_placebo_candidates": request.n_placebo_candidates,
            "n_top_placebos": request.n_top_placebos,
            "min_placebo_r2": request.min_placebo_r2,
            "min_placebo_count_warning": request.min_placebo_count_warning,
            "min_placebo_count_error": request.min_placebo_count_error,
            "max_conversions_percent": drq.max_conversions_percent,
            "max_candidate_generation_retries": drq.max_candidate_generation_retries,
            "slope_tolerance": drq.slope_tolerance,
        }

    @staticmethod
    def _placebos(
        base: pd.DataFrame,
        d: GeoDesign,
        panel: GeoPanel,
        mask: np.ndarray,
        cfg: dict,
        warnings: list[str],
    ) -> dict:
        """Placebo designs from the design-period data (as meridian-geox does)."""
        drq = d.request
        ddf = base[
            (base["date"] >= pd.Timestamp(d.data_start))
            & (base["date"] <= pd.Timestamp(d.data_end))
            & ~base["geo"].isin(set(d.excluded_geos))
            & ~base["date"].isin([pd.Timestamp(x) for x in d.excluded_dates])
        ]
        design_geos = sorted(ddf["geo"].unique())
        if design_geos != panel.geos:
            raise ValueError(
                "the design-period data and the analysis data have different geos; placebos "
                f"need the same set (only in design: {sorted(set(design_geos) - set(panel.geos))}, "
                f"only in analysis: {sorted(set(panel.geos) - set(design_geos))})"
            )
        dp = GeoPanel.from_frame(ddf, drq.kpi, _spend_cols(drq), geos=panel.geos)
        if dp.dates[0] != d.data_start or dp.dates[-1] != d.data_end:
            raise ValueError(
                f"the data doesn't cover the design window {d.data_start} to {d.data_end}, "
                "which the placebo tests are drawn from"
            )
        if d.data_hash and dp.content_hash() != d.data_hash:
            warnings.append(
                "the design-period data differs from what the design was made on (restated "
                "or edited), so the placebo tests differ from the design's."
            )
        forced = [g in set(drq.included_control_geos) for g in panel.geos]
        spend = [dp.spend[col] if (col := cell_spend_column(c)) else None for c in drq.cells]
        strata = None
        if drq.assignment is GeoAssignment.STRATIFIED_SAMPLING:
            if d.geo_strata is None:
                raise ValueError("a stratified design needs geo_strata for its placebos")
            strata = np.array([d.geo_strata[g] for g in panel.geos], dtype=np.uint32)
        return _engine().geo_placebo_masks(dp.kpi, spend, forced, mask, strata, json.dumps(cfg))


def _tbr_method(r: dict, test_dates: list[date], alpha: float) -> GeoMethodReadout:
    effects = []
    # meridian-geox's "icpd" is lift / incremental spend: Caliper calls it iROAS.
    for metric, key in (("lift", "lift"), ("percent_lift", "percent_lift"), ("iroas", "icpd")):
        e = r[key]
        if e is None:
            continue
        effects.append(
            GeoEffect(
                metric=metric,
                estimate=float(e["point_estimate"]),
                ci_low=_finite(e["lower_bound"]),
                ci_high=_finite(e["upper_bound"]),
                ci_level=1 - alpha,
                standard_deviation=_finite(e["standard_deviation"]),
                p_value=_finite(e["p_value"]),
            )
        )
    cum = [
        GeoCumulativePoint(
            date=dt, estimate=float(row[0]), ci_low=_finite(row[1]), ci_high=_finite(row[2])
        )
        for dt, row in zip(test_dates, np.asarray(r["cumulative_lift"]), strict=True)
    ]
    return GeoMethodReadout(
        method=GeoMethod.TBR,
        effects=effects,
        cumulative_lift=cum,
        notes=[
            f"Time-based regression on group means; interval and p-value from {r['n_placebos']} "
            "placebo tests on control geos.",
            "On simulated tests with a known effect, this interval contained the true lift "
            "less often than its stated level (about 6-7 times in 10 for a 90% interval; "
            "DECISIONS D98). Read it as a lower bound on the uncertainty and compare it with "
            "classic TBR's.",
        ],
    )


def _classic_method(
    pre: np.ndarray,
    test: np.ndarray,
    mask: np.ndarray,
    cell: int,
    experiment_type: GeoExperimentType,
    test_dates: list[date],
    alpha: float,
    test_type: GeoTestType,
) -> GeoMethodReadout:
    """Classic TBR (matched_markets) on group totals. Go-dark effects are
    negated, as in meridian-geox, so a positive lift means the ads worked."""
    sign = -1.0 if experiment_type is GeoExperimentType.GO_DARK else 1.0
    t_pre, c_pre = sign * pre[:, mask == cell].sum(axis=1), pre[:, mask == 0].sum(axis=1)
    t_test, c_test = sign * test[:, mask == cell].sum(axis=1), test[:, mask == 0].sum(axis=1)
    tails = 2 if test_type is GeoTestType.TWO_SIDED else 1
    r = _engine().geo_classic_tbr(t_pre, c_pre, t_test, c_test, 1 - alpha, tails, 0.0)
    est, lo, hi = r["estimate"], r["lower"], r["upper"]
    n = len(est)
    effect = GeoEffect(
        metric="lift",
        estimate=float(est[n - 1]),
        ci_low=_finite(lo[n - 1]),
        ci_high=_finite(hi[n - 1]),
        ci_level=1 - alpha,
        standard_deviation=_finite(r["scale"][n - 1]),
        p_value=None,
    )
    cum = [
        GeoCumulativePoint(date=dt, estimate=float(e), ci_low=_finite(a), ci_high=_finite(b))
        for dt, e, a, b in zip(test_dates, est, lo, hi, strict=True)
    ]
    notes = [
        "Classic TBR (Kerman, Wang and Vaver 2017): regression on daily group totals, "
        f"analytic Student t interval with {r['df']:.0f} degrees of freedom."
    ]
    if sign * r["slope"] < 0:
        notes.append(
            "The pre-test slope is negative (treatment and control move in opposite "
            "directions); TBR clamps it at 0, so the two TBR estimates differ."
        )
    return GeoMethodReadout(
        method=GeoMethod.CLASSIC_TBR, effects=[effect], cumulative_lift=cum, notes=notes
    )


#: The ratio readout's interval needs at least this many placebo windows (D276).
RATIO_MIN_PLACEBOS = 2


def _ratio_method(
    pre: GeoPanel,
    test: GeoPanel,
    mask: np.ndarray,
    cell: int,
    experiment_type: GeoExperimentType,
    test_dates: list[date],
    alpha: float,
    test_type: GeoTestType,
    spend_col: str | None,
    pretest_days: int,
) -> GeoMethodReadout:
    """Caliper's ratio readout (D276): the treatment geos' pre-test share of the control
    geos' total carries them through the test; the interval comes from placebo windows
    before the test. Go-dark effects are negated, so a positive lift means the ads
    worked. iROAS divides by the spend change against the spend's own ratio
    counterfactual (the treatment geos' pre-test share of the control geos' spend)."""
    sign = -1.0 if experiment_type is GeoExperimentType.GO_DARK else 1.0
    treated, control = mask == cell, mask == 0
    t = np.concatenate([pre.kpi[:, treated].sum(axis=1), test.kpi[:, treated].sum(axis=1)])
    c = np.concatenate([pre.kpi[:, control].sum(axis=1), test.kpi[:, control].sum(axis=1)])
    n_pre = len(pre.dates)
    tails = 2 if test_type is GeoTestType.TWO_SIDED else 1
    try:
        r = _engine().geo_ratio_readout(
            sign * t, c, n_pre, pretest_days, 1 - alpha, tails, RATIO_MIN_PLACEBOS
        )
    except ValueError as exc:
        return GeoMethodReadout(
            method=GeoMethod.RATIO, effects=[], notes=[f"The ratio readout couldn't run: {exc}"]
        )
    est, lo, hi, scale = r["estimate"], r["lower"], r["upper"], r["scale"]
    pv = r["p_value"]
    n = len(est)
    last = n - 1

    def effect(metric: str, k: float) -> GeoEffect:
        a, b = _finite(lo[last] * k), _finite(hi[last] * k)
        p = _finite(pv[last])
        if k < 0:
            a, b = b, a
            if tails == 1 and p is not None:
                p = 1.0 - p  # the one-sided test is of the other direction now
        return GeoEffect(
            metric=metric,
            estimate=float(est[last] * k),
            ci_low=a,
            ci_high=b,
            ci_level=1 - alpha,
            standard_deviation=_finite(abs(scale[last] * k)),
            p_value=p,
        )

    effects = [effect("lift", 1.0)]
    # Percent lift is lift over the counterfactual, which is itself estimated: the
    # counterfactual is observed - sign * lift, so each bound of the lift maps through
    # lift / (observed - sign * lift), increasing in lift while that is positive.
    observed = float(t[n_pre:].sum())

    def pct(x: float) -> float | None:
        if not math.isfinite(x):
            return None
        den = observed - sign * x
        return x / den if den > 0 else None

    if pct(float(est[last])) is not None:
        effects.append(
            GeoEffect(
                metric="percent_lift",
                estimate=float(pct(float(est[last]))),
                ci_low=pct(float(lo[last])),
                ci_high=pct(float(hi[last])),
                ci_level=1 - alpha,
                standard_deviation=None,
                p_value=_finite(pv[last]),
            )
        )
    notes = [
        f"Ratio readout: the treatment geos' share of the control geos' total over the last "
        f"{r['pretest_len']} pre-test dates ({abs(r['ratio']):.4g}), times the control total "
        "during the test, is the counterfactual. No line is fitted, so noisy daily counts "
        "don't flatten it.",
    ]
    if math.isfinite(scale[last]):
        notes.append(
            f"Interval from {int(r['n_placebos'][last])} placebo windows of the test's length "
            "before it, where nothing changed (root mean square relative error, Student t with "
            f"{r['df'][last]:.1f} degrees of freedom: about the number that don't overlap)."
        )
    else:
        notes.append(
            "No interval: the history before the test is too short for placebo windows "
            f"(it needs the {r['pretest_len']} pre-test dates plus the test's length, more "
            "than once)."
        )
    if spend_col is not None:
        s = np.concatenate(
            [
                pre.spend[spend_col][:, treated].sum(axis=1),
                test.spend[spend_col][:, treated].sum(axis=1),
            ]
        )
        sc = np.concatenate(
            [
                pre.spend[spend_col][:, control].sum(axis=1),
                test.spend[spend_col][:, control].sum(axis=1),
            ]
        )
        s_cf = _engine().geo_ratio_counterfactual(list(s), list(sc), n_pre, pretest_days)
        delta = float(s[n_pre:].sum() - s_cf)  # the spend change the test made
        # lift is sign * (observed - counterfactual); iROAS = (observed - cf) / delta
        if abs(delta) > 1e-12 * max(1.0, abs(s_cf)):
            effects.append(effect("iroas", sign / delta))
        else:
            notes.append("The spend didn't change against its counterfactual, so no iROAS.")
    cum = [
        GeoCumulativePoint(date=dt, estimate=float(e), ci_low=_finite(a), ci_high=_finite(b))
        for dt, e, a, b in zip(test_dates, est, lo, hi, strict=True)
    ]
    return GeoMethodReadout(
        method=GeoMethod.RATIO, effects=effects, cumulative_lift=cum, notes=notes
    )


def _tbr_hac_se(
    y_t: np.ndarray, y_c: np.ndarray, x_test_sum: float, n_test: int, max_lag: int = 14
) -> tuple[float, float, float]:
    """Return `(se_combined, se_hac, se_lbo)` for the cumulative `n_test`-day TBR lift (D714).

    Combines Newey-West Bartlett-kernel HAC long-run variance (corrects daily residual
    autocorrelation) with rolling out-of-sample leave-block-out placebo RMSE (corrects
    post-selection optimism from choosing the best pre-period geo split).
    """
    n = len(y_t)
    X = np.column_stack([np.ones(n), y_c])
    beta = np.linalg.lstsq(X, y_t, rcond=None)[0]
    e = y_t - X @ beta
    denom = max(n - 2, 1)
    gamma0 = float(np.dot(e, e)) / denom
    lag_cap = min(max_lag, max(n - 2, 0))
    lrv = gamma0
    for lag in range(1, lag_cap + 1):
        w = 1.0 - lag / (lag_cap + 1)
        g = float(np.dot(e[lag:], e[:-lag])) / denom
        lrv += 2.0 * w * g
    lrv = max(lrv, gamma0)
    x_bar = float(np.mean(y_c))
    sxx = max(float(np.sum((y_c - x_bar) ** 2)), 1e-12)
    x_test_bar = x_test_sum / max(n_test, 1)
    var_hac = lrv * (n_test + (n_test**2) / n + (n_test**2) * ((x_test_bar - x_bar) ** 2) / sxx)
    se_hac = math.sqrt(max(var_hac, 0.0))

    # Rolling out-of-sample leave-block-out placebo windows of length n_test.
    errs: list[float] = []
    step = max(1, n_test // 5)
    for start in range(0, n - n_test + 1, step):
        end = start + n_test
        keep = np.ones(n, dtype=bool)
        keep[start:end] = False
        if int(keep.sum()) < 20:
            continue
        X_tr = np.column_stack([np.ones(int(keep.sum())), y_c[keep]])
        b_tr = np.linalg.lstsq(X_tr, y_t[keep], rcond=None)[0]
        pred = b_tr[0] + b_tr[1] * y_c[start:end]
        errs.append(float(np.sum(y_t[start:end] - pred)))
    se_lbo = float(np.sqrt(np.mean(np.square(errs)))) if len(errs) >= 3 else se_hac
    return max(se_hac, se_lbo), se_hac, se_lbo


def _tbr_hac_method(
    pre: GeoPanel,
    test: GeoPanel,
    mask: np.ndarray,
    cell: int,
    exp_type: GeoExperimentType,
    test_dates: list[date],
    alpha: float,
    test_type: GeoTestType,
    spend_col: str | None,
) -> GeoMethodReadout:
    """Autocorrelation- and selection-robust TBR readout (D714).

    Uses the standard OLS TBR counterfactual on daily treated vs control sums, paired with
    `max(Newey-West HAC SE, rolling leave-block-out placebo SE)`. Fixes upstream
    meridian-geox TBR's ~61% undercoverage at nominal 90% without synthetic lookup tables.
    """
    from scipy import stats

    treated = mask == cell
    control = mask == 0
    sign = -1.0 if exp_type == GeoExperimentType.GO_DARK else 1.0
    pre_t = pre.kpi[:, treated].sum(axis=1).astype(float)
    pre_c = pre.kpi[:, control].sum(axis=1).astype(float)
    test_t = test.kpi[:, treated].sum(axis=1).astype(float)
    test_c = test.kpi[:, control].sum(axis=1).astype(float)

    n_pre = len(pre_t)
    n_test = len(test_t)
    if n_pre < 10 or n_test < 1:
        return GeoMethodReadout(
            method=GeoMethod.TBR_HAC,
            effects=[],
            notes=["TBR-HAC needs at least 10 pre-test days and 1 test day."],
        )

    X = np.column_stack([np.ones(n_pre), pre_c])
    beta = np.linalg.lstsq(X, pre_t, rcond=None)[0]
    pred_test = beta[0] + beta[1] * test_c
    daily_lift = sign * (test_t - pred_test)
    cum_est = np.cumsum(daily_lift)
    df = max(n_pre - 2, 5)
    two_sided = test_type == GeoTestType.TWO_SIDED
    q = 1.0 - alpha / 2.0 if two_sided else 1.0 - alpha
    z = float(stats.t.ppf(q, df=df))

    se_total, se_hac, se_lbo = _tbr_hac_se(pre_t, pre_c, float(test_c.sum()), n_test)
    est_last = float(cum_est[-1])
    lo_last = est_last - z * se_total if two_sided else est_last - z * se_total
    hi_last = est_last + z * se_total if two_sided else math.inf
    if se_total > 0:
        t_stat = est_last / se_total
        p_val = (
            float(2.0 * stats.t.sf(abs(t_stat), df=df))
            if two_sided
            else float(stats.t.sf(t_stat, df=df))
        )
    else:
        p_val = None

    def _eff(metric: str, k: float) -> GeoEffect:
        a = _finite(lo_last * k)
        b = _finite(hi_last * k)
        p = _finite(p_val) if p_val is not None else None
        if k < 0:
            a, b = b, a
            if not two_sided and p is not None:
                p = 1.0 - p
        return GeoEffect(
            metric=metric,
            estimate=float(est_last * k),
            ci_low=a,
            ci_high=b,
            ci_level=1.0 - alpha,
            standard_deviation=_finite(abs(se_total * k)),
            p_value=p,
        )

    effects = [_eff("lift", 1.0)]
    observed = float(test_t.sum())

    def _pct(x: float) -> float | None:
        if not math.isfinite(x):
            return None
        den = observed - sign * x
        return x / den if den > 0 else None

    if _pct(est_last) is not None:
        effects.append(
            GeoEffect(
                metric="percent_lift",
                estimate=float(_pct(est_last)),
                ci_low=_pct(lo_last),
                ci_high=_pct(hi_last),
                ci_level=1.0 - alpha,
                standard_deviation=None,
                p_value=_finite(p_val) if p_val is not None else None,
            )
        )

    notes = [
        f"TBR-HAC readout: OLS TBR counterfactual (slope {beta[1]:.4g}) with SE = "
        f"max(Newey-West HAC={se_hac:.4g}, rolling block-placebo={se_lbo:.4g}) = {se_total:.4g}."
    ]
    if spend_col is not None and spend_col in pre.spend and spend_col in test.spend:
        sp_pre_t = pre.spend[spend_col][:, treated].sum(axis=1).astype(float)
        sp_pre_c = pre.spend[spend_col][:, control].sum(axis=1).astype(float)
        sp_test_t = test.spend[spend_col][:, treated].sum(axis=1).astype(float)
        sp_test_c = test.spend[spend_col][:, control].sum(axis=1).astype(float)
        Xs = np.column_stack([np.ones(n_pre), sp_pre_c])
        bs = np.linalg.lstsq(Xs, sp_pre_t, rcond=None)[0]
        s_cf = float(np.sum(bs[0] + bs[1] * sp_test_c))
        delta = float(sp_test_t.sum() - s_cf)
        if abs(delta) > 1e-12 * max(1.0, abs(s_cf)):
            effects.append(_eff("iroas", sign / delta))
        else:
            notes.append("The spend didn't change against its counterfactual, so no iROAS.")

    cum = []
    for k_idx, dt in enumerate(test_dates):
        frac = math.sqrt((k_idx + 1) / n_test)
        se_k = se_total * frac
        e_k = float(cum_est[k_idx])
        cum.append(
            GeoCumulativePoint(
                date=dt,
                estimate=e_k,
                ci_low=_finite(e_k - z * se_k),
                ci_high=_finite(e_k + z * se_k) if two_sided else None,
            )
        )
    return GeoMethodReadout(
        method=GeoMethod.TBR_HAC, effects=effects, cumulative_lift=cum, notes=notes
    )


def _synthdid_method(
    pre: GeoPanel,
    test: GeoPanel,
    mask: np.ndarray,
    cell: int,
    exp_type: GeoExperimentType,
    test_dates: list[date],
    alpha: float,
    test_type: GeoTestType,
    spend_col: str | None,
    n_placebo: int = 200,
    seed: int = 0,
) -> GeoMethodReadout:
    """Synthetic Difference-in-Differences (Arkhangelsky et al. 2021) in Rust (D717)."""
    from scipy import stats

    treated = mask == cell
    control = mask == 0
    keep = treated | control
    if int(treated.sum()) < 1 or int(control.sum()) < 2:
        return GeoMethodReadout(
            method=GeoMethod.SYNTHDID,
            effects=[],
            notes=["SDID needs at least 1 treated geo and 2 control geos."],
        )

    sign = -1.0 if exp_type == GeoExperimentType.GO_DARK else 1.0
    y_full = np.concatenate([pre.kpi[:, keep], test.kpi[:, keep]], axis=0).T
    y_full = np.ascontiguousarray(y_full, dtype=np.float64)
    treated_mask = [bool(v) for v in treated[keep]]
    t0 = pre.kpi.shape[0]
    n_test = test.kpi.shape[0]

    try:
        raw = json.loads(_engine().geo_synthdid_readout(y_full, treated_mask, t0, n_placebo, seed))
    except ValueError as exc:
        return GeoMethodReadout(
            method=GeoMethod.SYNTHDID,
            effects=[],
            notes=[f"SDID readout failed: {exc}"],
        )

    est_last = sign * float(raw["total_lift"])
    se_total = float(raw["se_total"]) if raw.get("se_total") is not None else float("nan")
    two_sided = test_type == GeoTestType.TWO_SIDED
    q = 1.0 - alpha / 2.0 if two_sided else 1.0 - alpha
    z = float(stats.norm.ppf(q))

    if math.isfinite(se_total) and se_total > 0:
        lo_last = est_last - z * se_total
        hi_last = est_last + z * se_total if two_sided else math.inf
        z_stat = est_last / se_total
        p_val: float | None = (
            float(2.0 * stats.norm.sf(abs(z_stat))) if two_sided else float(stats.norm.sf(z_stat))
        )
    else:
        lo_last, hi_last, p_val = math.nan, math.nan, None

    def _eff(metric: str, k: float) -> GeoEffect:
        a = _finite(lo_last * k)
        b = _finite(hi_last * k)
        p = _finite(p_val) if p_val is not None else None
        if k < 0:
            a, b = b, a
            if not two_sided and p is not None:
                p = 1.0 - p
        return GeoEffect(
            metric=metric,
            estimate=float(est_last * k),
            ci_low=a,
            ci_high=b,
            ci_level=1.0 - alpha,
            standard_deviation=_finite(abs(se_total * k)) if math.isfinite(se_total) else None,
            p_value=p,
        )

    effects = [_eff("lift", 1.0)]
    observed = float(test.kpi[:, treated].sum())

    def _pct(x: float) -> float | None:
        if not math.isfinite(x):
            return None
        den = observed - sign * x
        return x / den if den > 0 else None

    if _pct(est_last) is not None:
        effects.append(
            GeoEffect(
                metric="percent_lift",
                estimate=float(_pct(est_last)),
                ci_low=_pct(lo_last),
                ci_high=_pct(hi_last),
                ci_level=1.0 - alpha,
                standard_deviation=None,
                p_value=_finite(p_val) if p_val is not None else None,
            )
        )

    notes = [
        f"Synthetic Diff-in-Diff (SDID, Arkhangelsky et al. 2021): ATT={sign * float(raw['att']):.4g} "
        f"per treated geo-day; {raw['se_method']} SE ({raw['n_replicates']} replicates)."
    ]
    if spend_col is not None and spend_col in pre.spend and spend_col in test.spend:
        sp_pre_t = pre.spend[spend_col][:, treated].sum(axis=1).astype(float)
        sp_pre_c = pre.spend[spend_col][:, control].sum(axis=1).astype(float)
        sp_test_t = test.spend[spend_col][:, treated].sum(axis=1).astype(float)
        sp_test_c = test.spend[spend_col][:, control].sum(axis=1).astype(float)
        Xs = np.column_stack([np.ones(len(sp_pre_c)), sp_pre_c])
        bs = np.linalg.lstsq(Xs, sp_pre_t, rcond=None)[0]
        s_cf = float(np.sum(bs[0] + bs[1] * sp_test_c))
        delta = float(sp_test_t.sum() - s_cf)
        if abs(delta) > 1e-12 * max(1.0, abs(s_cf)):
            effects.append(_eff("iroas", sign / delta))

    cum_raw = raw["cumulative_lift"]
    cum = []
    for k_idx, dt in enumerate(test_dates):
        e_k = sign * float(cum_raw[k_idx])
        se_k = (
            se_total * math.sqrt((k_idx + 1) / max(n_test, 1))
            if math.isfinite(se_total)
            else math.nan
        )
        cum.append(
            GeoCumulativePoint(
                date=dt,
                estimate=e_k,
                ci_low=_finite(e_k - z * se_k) if math.isfinite(se_k) else None,
                ci_high=_finite(e_k + z * se_k) if (two_sided and math.isfinite(se_k)) else None,
            )
        )
    return GeoMethodReadout(
        method=GeoMethod.SYNTHDID, effects=effects, cumulative_lift=cum, notes=notes
    )


class MeridianGeoxEngine:
    """meridian-geox 1.0.1 itself (needs `uv sync --group geo-oracle`).

    Design only: a reference readout needs meridian-geox's own `Design`
    object, which its design search returns, so compare readouts through
    `oracles/test_geo.py` instead.
    """

    name = "meridian-geox"

    def version(self) -> str:
        import importlib.metadata as md

        return md.version("meridian-geox")

    @staticmethod
    def to_reference(frame: pd.DataFrame, request: GeoDesignRequest):
        """The frame and request in meridian-geox's terms: (data, config, constraints, quality)."""
        import datetime as dt

        from meridian_geox import api

        df = add_cell_spend(normalise_frame(frame, request.kpi), request.cells)
        data = pd.DataFrame(
            {"date": df["date"], "location": df["geo"], "conversions": df[request.kpi]}
        )
        spend_cols = [cell_spend_column(c) for c in request.cells]
        if len(request.cells) == 1:
            if spend_cols[0]:
                data["spend"] = df[spend_cols[0]].to_numpy()
        else:
            for j, col in enumerate(spend_cols):
                if col:
                    data[f"spend_cell_{j + 1}"] = df[col].to_numpy()
        names = [f"cell_{j + 1}" for j in range(len(request.cells))]
        etype = {c.value: getattr(api.ExperimentType, c.name) for c in GeoExperimentType}
        types = {
            n: etype[c.experiment_type.value] for n, c in zip(names, request.cells, strict=True)
        }
        cpic = {
            n: c.cost_per_incremental_conversion
            for n, c in zip(names, request.cells, strict=True)
            if c.cost_per_incremental_conversion is not None
        }
        budgets = {}
        for n, c in zip(names, request.cells, strict=True):
            if c.budget is not None or c.budget_pct is not None:
                budgets[n] = api.Budget(budget=c.budget, budget_pct=c.budget_pct)
        config = api.DesignConfig(
            experiment_duration=dt.timedelta(days=request.experiment_duration_days),
            experiment_types=types,
            geo_assignment_rule=getattr(api.GeoAssignmentRule, request.assignment.name),
            test_type=getattr(api.TestType, request.test_type.name),
            alpha=request.alpha,
            power=request.power,
            cell_count=len(names),
            design_output_count=request.design_output_count,
            n_candidates=request.n_candidates,
            n_ranked_candidates=request.n_ranked_candidates,
            max_candidate_generation_retries=request.max_candidate_generation_retries,
            seed=request.seed,
            slope_tolerance=request.slope_tolerance,
            min_r2=request.min_r2,
            num_strata=request.num_strata,
            k_means_iterations=request.k_means_iterations,
            **({"cost_per_incremental_conversion": cpic} if cpic else {}),
        )
        constraints = api.Constraints(
            excluded_geos=set(request.excluded_geos),
            included_control_geos=set(request.included_control_geos),
            excluded_dates={pd.Timestamp(d) for d in request.excluded_dates},
            budget_constraint=budgets or None,
            max_conversions_percent=request.max_conversions_percent,
        )
        quality = api.QualityCheckConfig(
            exclude_geos_no_response=request.exclude_geos_no_response,
            exclude_outlier_dates=request.exclude_outlier_dates,
        )
        return data, config, constraints, quality

    def design(self, frame: pd.DataFrame, request: GeoDesignRequest) -> GeoDesignSet:
        from meridian_geox import design as ref_design

        data, config, constraints, quality_cfg = self.to_reference(frame, request)
        ds = ref_design.run_design(data, config, constraints, quality_cfg)
        m = ds.design_metrics
        geos = sorted(data["location"].unique())
        designs = []
        ids = list(dict.fromkeys(m["design_id"].astype(str)))
        for rank, did in enumerate(ids, start=1):
            ref = ds.designs[did]
            rows = m[m["design_id"].astype(str) == did]
            cells = []
            treated: set[str] = set()
            for j, c in enumerate(request.cells):
                name = f"cell_{j + 1}"
                row = rows[rows["cell"] == name].iloc[0]
                tg = sorted(ref.designs[name].treatment_geos)
                treated |= set(tg)
                cells.append(
                    GeoCellDesign(
                        cell=name,
                        experiment_type=c.experiment_type,
                        channel_ids=c.channel_ids,
                        treatment_geos=tg,
                        mde=float(row["mde"]),
                        mde_abs=float(row["mde_abs"]),
                        p_value_aa=float(row["p_value (AA)"]),
                        r2=float(row["r2"]),
                        budget=float(row["budget"]),
                        design_implied_cpic=float(row["design_implied_cpic"]),
                        treatment_conversions_pct=float(row["treatment_conversions_pct"]),
                        treatment_geo_count=int(row["treatment_geo_count"]),
                    )
                )
            excluded = sorted(ref.excluded_geos)
            strata = ref.geo_stratum_labels
            kept = [g for g in geos if g not in set(excluded)]
            ex_dates = {pd.Timestamp(x) for x in (ref.excluded_dates or [])}
            used = sorted(x for x in pd.to_datetime(data["date"].unique()) if x not in ex_dates)
            designs.append(
                GeoDesign(
                    design_id=did,
                    rank=rank,
                    max_mde=float(rows["mde"].max()),
                    cells=cells,
                    control_geos=[g for g in kept if g not in treated],
                    excluded_geos=excluded,
                    excluded_dates=sorted(x.date() for x in ex_dates),
                    geo_strata=None
                    if strata is None
                    else {g: int(s) for g, s in zip(kept, np.asarray(strata), strict=True)},
                    data_start=used[0].date(),
                    data_end=used[-1].date(),
                    request=request,
                )
            )
        return GeoDesignSet(
            designs=designs,
            n_candidates=request.n_candidates,
            n_scored=None,
            n_passed_r2=None,
            n_passed_aa=None,
            warnings=[
                "meridian-geox doesn't report its search counts or quality checks here; "
                "n_scored, n_passed_r2, n_passed_aa and quality are not available."
            ],
            quality=GeoQualityReport(),
            engine=f"{self.name} {self.version()}",
            data_hash="",
        )

    def readout(self, frame: pd.DataFrame, request: GeoReadoutRequest) -> GeoReadout:
        raise NotImplementedError(
            "meridian-geox readouts need its own Design object; use the caliper engine "
            "(checked against meridian-geox in oracles/test_geo.py)"
        )


ENGINES: dict[str, GeoEngine] = {"caliper": RustGeoEngine(), "meridian-geox": MeridianGeoxEngine()}


def get_engine(engine: GeoEngine | str) -> GeoEngine:
    if isinstance(engine, str):
        try:
            return ENGINES[engine]
        except KeyError:
            raise KeyError(f"unknown geo engine {engine!r}; known: {sorted(ENGINES)}") from None
    return engine
