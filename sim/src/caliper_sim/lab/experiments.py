"""Geo experiments in the lab: design, run in the simulator, read out, score (D214).

Tests run *after* the history the MMM sees, in the next months, the way a brand
with X weeks of data would run Y tests next. The world is simulated over the
history plus `future_days`; the MMM gets only the history. Test slot k starts
`end_margin_days + k * (high_power_days + slot_gap_days)` days after the
history ends; a test is designed on every day before its slot (meridian-geox's
TBR design, `caliper.geo.design`), run in the simulator as an `Intervention`
(go-dark of one channel in the design's treatment geos), and read out with TBR,
classic TBR, trimmed match and the ratio readout (`caliper.geo.readout`, D276).

The truth for a test is exact (common random numbers): the KPI the treated geos
lose when the channel goes dark *cleanly*, over the test window, per unit of
the spend removed (true iROAS). Leaky and contaminated runs are scored against
the clean truth, because the clean effect is what the brand wants to learn.

- leaky: `leak_fraction` of the removed delivery still reaches the treated geos;
  the readout doesn't know.
- contaminated: another channel (the biggest other geo channel) has its spend
  multiplied in the treated geos for the last two thirds of the test (a
  campaign created mid-test); the readout doesn't know.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from caliper.contracts import Intervention, WorldConfig
from caliper_sim.lab.settings import Settings

METHODS = ("tbr", "classic_tbr", "trimmed_match", "ratio")
#: The readout a brand acts on, first that has an interval (D277): the ratio readout,
#: whose placebo interval held the truth near its 90% on dev tests of every business
#: model, then the lab's earlier order.
PRIMARY = ("ratio", "tbr", "classic_tbr", "trimmed_match")
#: Readouts a runner adds only when asked (`Runner(..., extra_methods=...)`), so the lab's
#: settings and results are unchanged by default: GeoLift's synthetic control (D430-D439),
#: compared with the ratio readout in bench/geolift.
OPTIONAL_METHODS = ("synthetic_control",)
#: Classic TBR and trimmed match read out on the last `PRETEST_MULTIPLE` x the test's
#: length before it: the readout's own minimum pre-test (D234).
PRETEST_MULTIPLE = 3
#: z for a two-sided 90% interval (the readouts' level with alpha 0.1)
Z90 = 1.6448536269514722


def future_days(s: Settings) -> int:
    g = s.geo
    return g.end_margin_days + 3 * (g.high_power_days + g.slot_gap_days)


def slot_start(s: Settings, n_hist: int, slot: int) -> int:
    g = s.geo
    return n_hist + g.end_margin_days + slot * (g.high_power_days + g.slot_gap_days)


def frame(world) -> pd.DataFrame:
    """A world's daily geo panel as caliper.geo reads it: date, geo, `kpi` (as reported;
    unobserved days are 0, the KPI's tracking gap shows up as a dip) and one spend
    column per channel."""
    kpi = world.kpi.to_pandas()
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(kpi["date"]),
            "geo": kpi["geo_id"].astype(str),
            "kpi": np.nan_to_num(kpi["value"].to_numpy(dtype=float), nan=0.0),
        }
    )
    media = world.media.to_pandas()
    idx = pd.MultiIndex.from_arrays([df["date"], df["geo"]])
    for ch in sorted(media["channel_id"].unique()):
        m = media[media["channel_id"] == ch]
        s = pd.Series(
            m["spend"].to_numpy(dtype=float),
            index=pd.MultiIndex.from_arrays([pd.to_datetime(m["date"]), m["geo_id"].astype(str)]),
        )
        s = s.groupby(level=[0, 1]).sum()
        df[ch] = s.reindex(idx).fillna(0.0).to_numpy()
    return df


@dataclass
class TestSpec:
    channel: str
    slot: int
    power: str


def candidates(cfg: WorldConfig, n_hist: int) -> list[str]:
    """Geo-targetable channels a brand could hold out, biggest spend first: they have
    per-geo delivery and were running before the history's midpoint."""
    chans = [
        c
        for c in cfg.channels
        if c.has_geo and c.launch_day < n_hist // 2 and c.mean_daily_spend > 0
    ]
    return [c.channel_id for c in sorted(chans, key=lambda c: -c.mean_daily_spend)]


def programme_tests(cands: list[str], n_tests: int, size: str, power: str) -> list[TestSpec]:
    """The tests a programme runs: the biggest (or smallest) `n_tests` channels, one per
    slot in rank order (fewer if the world has fewer geo channels)."""
    if n_tests == 0 or not cands:
        return []
    ranked = cands if size == "big" else list(reversed(cands))
    return [TestSpec(ch, k, power) for k, ch in enumerate(ranked[:n_tests])]


class Runner:
    """Designs, runs and reads out tests on one world, caching shared work."""

    def __init__(
        self,
        cfg: WorldConfig,
        base_world,
        n_hist: int,
        s: Settings,
        rpk: float | None,
        seed: int,
        extra_methods: tuple[str, ...] = (),
        synth_options: dict[str, Any] | None = None,
    ) -> None:
        if unknown := set(extra_methods) - set(OPTIONAL_METHODS):
            raise ValueError(f"unknown optional readouts {sorted(unknown)}")
        self.extra_methods = tuple(extra_methods)
        #: GeoReadoutRequest's synth_* fields for the synthetic control readout
        self.synth_options = dict(synth_options or {})
        allowed = {"synth_model", "synth_fixed_effects", "synth_pretest_days", "synth_permutation"}
        if bad := set(self.synth_options) - allowed:
            raise ValueError(f"unknown synth_options {sorted(bad)}; allowed: {sorted(allowed)}")
        if self.synth_options and "synthetic_control" not in self.extra_methods:
            raise ValueError("synth_options need extra_methods=('synthetic_control',)")
        self.cfg, self.base, self.n_hist, self.s = cfg, base_world, n_hist, s
        self.rpk = 1.0 if rpk is None else float(rpk)
        self.seed = seed
        self.base_frame = frame(base_world)
        self.base_kpi = base_world.kpi.to_pandas()
        self.base_kpi["date"] = pd.to_datetime(self.base_kpi["date"])
        self.geos = [g.geo_id for g in cfg.geos]
        self.cands = candidates(cfg, n_hist)
        self._designs: dict[tuple, Any] = {}
        self._worlds: dict[tuple, Any] = {}
        self._results: dict[tuple, dict] = {}

    # --- pieces ---------------------------------------------------------------

    def _window(self, t: TestSpec) -> tuple[int, int]:
        start = slot_start(self.s, self.n_hist, t.slot)
        days = self.s.geo.high_power_days if t.power == "high" else self.s.geo.low_power_days
        return start, start + days

    def _date(self, day: int) -> pd.Timestamp:
        return pd.Timestamp(self.cfg.start_date) + pd.Timedelta(days=day)

    def design(self, t: TestSpec):
        """(design, method, why). meridian-geox's TBR design first; if no design passes
        its checks, once more with relaxed settings (more ranked candidates, a looser
        slope check); if that fails too, a volume-matched random holdout a practitioner
        might run anyway (`fallback`), so the test still runs and the atlas can say how
        such tests fare. `why` says why the formal design failed."""
        key = (t.channel, t.slot, t.power)
        if key in self._designs:
            return self._designs[key]
        from caliper.contracts.geo import GeoCell, GeoDesignRequest
        from caliper.geo import design

        g = self.s.geo
        start, end = self._window(t)
        pre = self.base_frame[self.base_frame["date"] < self._date(start)]
        req = GeoDesignRequest(
            kpi="kpi",
            cells=[GeoCell(experiment_type="go_dark", channel_ids=[t.channel])],
            experiment_duration_days=end - start,
            n_candidates=g.n_candidates,
            design_output_count=1,
            min_r2=g.min_r2,
            alpha=g.alpha,
            max_conversions_percent=g.high_power_share if t.power == "high" else g.low_power_share,
            seed=(self.seed + 7919 * t.slot) % (2**31),
        )
        why = None
        out = None
        for method, r in (
            ("tbr_design", req),
            (
                "tbr_design_relaxed",
                req.model_copy(update={"n_ranked_candidates": 500, "slope_tolerance": 0.5}),
            ),
        ):
            try:
                ds = design(pre, r)
                if ds.designs:
                    out = (ds.designs[0], method, why)
                    break
                why = why or "no design passed the R² and A/A checks"
            except Exception as exc:  # noqa: BLE001 - a failed design is a result
                why = why or f"{type(exc).__name__}: {exc}"[:300]
        if out is None:
            d = self._fallback_design(pre, req)
            out = (d, "fallback", why) if d is not None else (None, None, why)
        self._designs[key] = out
        return out

    def _fallback_design(self, pre: pd.DataFrame, req):
        """Treat about the design's share of volume: geos sorted by KPI volume, every
        k-th from a seeded offset, until the share is reached (at least one geo, and at
        least one control geo)."""
        from caliper.contracts.geo import GeoAssignment, GeoCellDesign, GeoDesign

        vol = pre.groupby("geo")["kpi"].sum().sort_values(ascending=False)
        geos = list(vol.index)
        if len(geos) < 2 or vol.sum() <= 0:
            return None
        share = req.max_conversions_percent
        k = max(2, int(round(1 / share)))
        rng = np.random.default_rng(req.seed)
        offset = int(rng.integers(k))
        treated, acc = [], 0.0
        for i, gname in enumerate(geos):
            if (i - offset) % k == 0 and acc + vol[gname] <= share * vol.sum() * 1.5:
                treated.append(gname)
                acc += vol[gname]
        if not treated:
            treated = [geos[-1]]
            acc = float(vol[geos[-1]])
        control = [x for x in geos if x not in set(treated)]
        if not control:
            return None
        dates = sorted(pre["date"].unique())
        r = req.model_copy(update={"assignment": GeoAssignment.RANDOM})
        cell = GeoCellDesign(
            cell="cell_1",
            experiment_type="go_dark",
            channel_ids=list(req.cells[0].channel_ids),
            treatment_geos=sorted(treated),
            mde=float("nan"),
            mde_abs=float("nan"),
            p_value_aa=float("nan"),
            r2=float("nan"),
            budget=0.0,
            design_implied_cpic=float("nan"),
            treatment_conversions_pct=100.0 * acc / float(vol.sum()),
            treatment_geo_count=len(treated),
        )
        return GeoDesign(
            design_id=f"fallback-{req.seed}-{len(treated)}",
            rank=1,
            max_mde=float("nan"),
            cells=[cell],
            control_geos=sorted(control),
            excluded_geos=[],
            data_start=pd.Timestamp(dates[0]).date(),
            data_end=pd.Timestamp(dates[-1]).date(),
            data_hash="",
            request=r,
        )

    def _world(self, t: TestSpec, quality: str, treated: list[str]):
        key = (t.channel, t.slot, t.power, quality)
        if key in self._worlds:
            return self._worlds[key]
        from caliper_sim.worlds import simulate

        g = self.s.geo
        start, end = self._window(t)
        ivs = [
            Intervention(
                channel_id=t.channel,
                geo_ids=treated,
                start_day=start,
                end_day=end,
                spend_multiplier=0.0,
                leak_fraction=g.leak_fraction if quality == "leaky" else 0.0,
                label=f"test {t.channel} slot {t.slot}",
            )
        ]
        contaminant = None
        if quality == "contaminated":
            others = [c for c in self.cands if c != t.channel]
            if others:
                contaminant = others[0]
                ivs.append(
                    Intervention(
                        channel_id=contaminant,
                        geo_ids=treated,
                        start_day=start + int(round(g.contamination_start * (end - start))),
                        end_day=end,
                        spend_multiplier=g.contamination_multiplier,
                        label="campaign created mid-test",
                    )
                )
        w = simulate(self.cfg, ivs)
        self._worlds[key] = (w, contaminant)
        return w, contaminant

    def run(self, t: TestSpec, quality: str) -> dict:
        """One test, run with `quality`: design, simulate, read out, score. Cached."""
        key = (t.channel, t.slot, t.power, quality)
        if key in self._results:
            return self._results[key]
        res = self._run(t, quality)
        self._results[key] = res
        return res

    def _run(self, t: TestSpec, quality: str) -> dict:
        from caliper.contracts.geo import GeoReadoutRequest
        from caliper.geo import readout

        start, end = self._window(t)
        out: dict[str, Any] = {
            "channel": t.channel,
            "slot": t.slot,
            "power": t.power,
            "quality": quality,
            "start_day": start,
            "days": end - start,
            "rank_by_spend": self.cands.index(t.channel) + 1,
            "n_candidates": len(self.cands),
        }
        d, dmethod, why = self.design(t)
        out.update(design_method=dmethod, design_problem=why)
        if d is None:
            out.update(ran=False, reason=why)
            return out
        treated = list(d.cells[0].treatment_geos)
        mde = float(d.cells[0].mde)
        out.update(
            treated_geos=len(treated),
            n_geos=len(self.geos),
            treated_share=float(d.cells[0].treatment_conversions_pct) / 100.0,
            design_mde=mde if math.isfinite(mde) else None,
        )
        w, contaminant = self._world(t, quality, treated)
        clean = w if quality == "clean" else self._world(t, "clean", treated)[0]
        out["contaminant"] = contaminant
        d0, d1 = self._date(start), self._date(end - 1)
        # truth: KPI the treated geos lose when the channel goes dark cleanly
        k_clean = clean.kpi.to_pandas()
        k_clean["date"] = pd.to_datetime(k_clean["date"])
        sel = (
            self.base_kpi["geo_id"].isin(treated)
            & (self.base_kpi["date"] >= d0)
            & (self.base_kpi["date"] <= d1)
        )
        sel_c = k_clean["geo_id"].isin(treated) & (k_clean["date"] >= d0) & (k_clean["date"] <= d1)
        lost = float(
            self.base_kpi.loc[sel, "true_value"].sum() - k_clean.loc[sel_c, "true_value"].sum()
        )
        bf = self.base_frame
        bsel = bf["geo"].isin(treated) & (bf["date"] >= d0) & (bf["date"] <= d1)
        spend_removed = float(bf.loc[bsel, t.channel].sum())
        kept = float(k_clean.loc[sel_c, "true_value"].sum())
        out.update(
            true_lift=lost,
            true_relative_lift=lost / kept if kept > 0 else None,
            spend_removed=spend_removed,
            true_iroas=self.rpk * lost / spend_removed if spend_removed > 0 else None,
        )
        # what the analyst sees: the world with the test as it really ran
        full = frame(w)
        # the planned spend change: the treated geos' spend over the same number of
        # days just before the test (observable)
        pre_sel = (
            bf["geo"].isin(treated)
            & (bf["date"] >= self._date(start - (end - start)))
            & (bf["date"] < d0)
        )
        planned = float(bf.loc[pre_sel, t.channel].sum())
        from caliper.contracts.geo import GeoMethod

        # TBR (meridian-geox) learns from the design's whole window, as published.
        # Classic TBR and trimmed match learn from a recent pre-test only (D234): with
        # noisy daily counts, classic TBR's regression on the control total is
        # attenuated (errors in variables), and over a long pre-test in a growing
        # business the attenuated line extrapolates badly, which biased go-dark tests
        # towards "the ads hurt" (docs/research/saas-experiments.md).
        pre_days = PRETEST_MULTIPLE * (end - start)
        recent = full[full["date"] >= self._date(start - pre_days)]
        out["classic_pretest_days"] = pre_days
        tbr_problem = None
        found = []
        # The ratio readout (D276) learns its ratio from the same recent pre-test, and its
        # interval from placebo windows over the whole history before the test.
        passes = [
            (full, [GeoMethod.TBR]),
            (recent, [GeoMethod.CLASSIC_TBR, GeoMethod.TRIMMED_MATCH]),
            (full, [GeoMethod.RATIO]),
        ]
        if "synthetic_control" in self.extra_methods:
            passes.append((full, [GeoMethod.SYNTHETIC_CONTROL]))
        for frame_, methods in passes:
            try:
                ro = readout(
                    frame_,
                    GeoReadoutRequest(
                        design=d,
                        analysis_start=d0.date(),
                        analysis_end=d1.date(),
                        methods=methods,
                        n_placebo_candidates=self.s.geo.n_placebo_candidates,
                        ratio_pretest_days=pre_days,
                        **(self.synth_options if GeoMethod.SYNTHETIC_CONTROL in methods else {}),
                    ),
                )
                found.extend(ro.cells[0].methods)
            except Exception as exc:  # noqa: BLE001 - a failed readout is a result
                tbr_problem = tbr_problem or f"{type(exc).__name__}: {exc}"[:300]
        out["readout_problem"] = tbr_problem
        if not found:
            out.update(ran=False, reason=f"readout: {tbr_problem}")
            return out
        out["ran"] = True
        out["methods"] = {}
        alpha = self.s.geo.alpha
        for m in found:
            eff = {e.metric: e for e in m.effects}
            lift = eff.get("lift")
            if lift is None or not math.isfinite(lift.estimate):
                continue
            if "iroas" in eff and math.isfinite(eff["iroas"].estimate) and lift.estimate != 0:
                ir = eff["iroas"]
                est, lo, hi = ir.estimate, ir.ci_low, ir.ci_high
            elif planned > 0 and m.method not in (GeoMethod.RATIO, GeoMethod.SYNTHETIC_CONTROL):
                # The ratio readout leaves iROAS out when the spend didn't change against
                # its counterfactual (a flight that had ended): no spend to divide by.
                est = lift.estimate / planned
                lo = None if lift.ci_low is None else lift.ci_low / planned
                hi = None if lift.ci_high is None else lift.ci_high / planned
            else:
                continue
            est, lo, hi = (
                self.rpk * est,
                None if lo is None else self.rpk * lo,
                None if hi is None else self.rpk * hi,
            )
            sig = lo is not None and hi is not None and (lo > 0 or hi < 0)
            se = None
            if lo is not None and hi is not None and hi > lo:
                se = (hi - lo) / (2 * Z90)
            out["methods"][m.method.value] = {
                "iroas": est,
                "ci_low": lo,
                "ci_high": hi,
                "se": se,
                "p_value": lift.p_value,
                "significant": bool(sig),
                "lift": lift.estimate,
            }
        out["alpha"] = alpha
        if not out["methods"]:
            out.update(ran=False, reason="no readout method gave a usable estimate")
        return out


def primary(test: dict) -> tuple[str, dict] | tuple[None, None]:
    """The readout the brand would act on, the first of `PRIMARY` with an interval: the
    ratio readout (D277), else TBR (meridian-geox's), classic TBR, trimmed match."""
    for m in PRIMARY:
        r = (test.get("methods") or {}).get(m)
        if r is not None and r.get("se") is not None:
            return m, r
    return None, None


def experiment_row(test: dict, kpi_name: str, start_date, method: str = "tbr") -> dict | None:
    """A read-out test as an `experiments` row (unit roi), for the screen's calibration."""
    m = (test.get("methods") or {}).get(method)
    if not test.get("ran") or m is None:
        return None
    return {
        "experiment_id": f"lab_{test['channel']}_{test['slot']}_{test['power']}_{test['quality']}",
        "channel_id": test["channel"],
        "kind": "geo_holdout",
        "start_date": start_date + timedelta(days=test["start_day"]),
        "end_date": start_date + timedelta(days=test["start_day"] + test["days"] - 1),
        "kpi_name": kpi_name,
        "estimate": m["iroas"],
        "ci_low": m["ci_low"],
        "ci_high": m["ci_high"],
        "ci_level": 0.9,
        "unit": "roi",
    }
