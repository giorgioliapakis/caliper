"""Interval calibration (D300-D305): an explicit second interval, never a changed posterior."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from caliper import interval_calibration as ic
from caliper_sim.lab.same import assert_same

F = ic.Features(n_geos=20, n_weeks=104, n_channels=6, rhat_max=1.01)


def _rows(n_worlds=200, channels=5, seed=0, bias_sd=1.0):
    """Synthetic calibration rows: tight raw intervals (h = 0.2) around a centre that is
    off the truth by N(0, bias_sd) on the log scale, so raw coverage is poor."""
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(n_worlds):
        for _c in range(channels):
            truth = float(np.exp(rng.normal(0.5, 0.7)))
            centre = math.log(truth) + rng.normal(0, bias_sd)
            h = 0.2
            rows.append(
                {
                    "world_id": f"w{w}",
                    "lo": math.exp(centre - h),
                    "hi": math.exp(centre + h),
                    "truth": truth,
                    "features": F,
                }
            )
    return pd.DataFrame(rows)


def _table(asymmetric=False, **kw):
    return ic.fit_table(
        _rows(**kw), scheme="width", asymmetric=asymmetric, metric="roi",
        calibration_set={"name": "synthetic"},
    )  # fmt: skip


def _coverage(table, rows):
    hit = []
    for r in rows.itertuples():
        iv = ic.widen(r.lo, r.hi, r.features, table)
        hit.append(iv.ci_low <= r.truth <= iv.ci_high)
    return float(np.mean(hit))


def test_needed_tau_is_zero_inside_and_one_sided_outside():
    assert ic.needed_tau(1.0, 4.0, 2.0) == (0.0, 0.0)
    lo_side, hi_side = ic.needed_tau(1.0, 4.0, 0.25)
    assert lo_side > 0 and hi_side == 0
    # exactly enough: widening by that tau puts the truth on the bound
    t = ic.widen(1.0, 4.0, F, {"scheme": "global", "regimes": {"all": {
        "worlds": 99, "channels": 99, "raw_coverage": 0.5, "tau_low": lo_side,
        "tau_high": 0.0}}, "widest_tau": 9, "range": _range(), "level": 0.9})  # fmt: skip
    assert t.ci_low == pytest.approx(0.25)
    assert t.ci_high == pytest.approx(4.0)


def _range():
    return {"n_geos": [2, 60], "n_weeks": [26, 156], "n_channels": [3, 15], "fit_size": [1, 40000]}


def test_widening_reaches_nominal_on_fresh_worlds_and_contains_the_raw_interval():
    table = _table()
    fresh = _rows(seed=1)
    raw = np.mean([(r.lo <= r.truth <= r.hi) for r in fresh.itertuples()])
    assert raw < 0.3
    assert 0.87 <= _coverage(table, fresh) <= 0.94
    for r in fresh.head(20).itertuples():
        iv = ic.widen(r.lo, r.hi, r.features, table)
        assert iv.ci_low <= r.lo and iv.ci_high >= r.hi  # only ever wider
        assert iv.in_range and iv.regime == "h<0.25"
        # symmetric: the centre on the log scale is kept, the estimate doesn't move
        centre = (math.log(r.lo) + math.log(r.hi)) / 2
        assert (math.log(iv.ci_low) + math.log(iv.ci_high)) / 2 == pytest.approx(centre)


def test_asymmetric_table_covers_each_tail():
    table = _table(asymmetric=True)
    fresh = _rows(seed=2)
    below = above = 0
    for r in fresh.itertuples():
        iv = ic.widen(r.lo, r.hi, r.features, table)
        below += r.truth < iv.ci_low
        above += r.truth > iv.ci_high
    assert below / len(fresh) < 0.08 and above / len(fresh) < 0.08


def test_unknown_regimes_get_the_widest_widening():
    table = _table()
    known = ic.widen(1.0, 1.5, F, table)
    big = ic.widen(1.0, 1.5, ic.Features(500, 104, 6, 1.01), table)  # more regions than seen
    other = ic.widen(1.0, 1.5, ic.Features(20, 104, 6, 1.01, engine="meridian"), table)
    old = ic.widen(1.0, 1.5, ic.Features(None, None, None, 1.01), table)
    # a raw width no calibration world had: its regime has no entry
    wide = ic.widen(0.1, 30.0, F, table)
    for iv in (big, other, old, wide):
        assert not iv.in_range
        assert iv.tau_low == iv.tau_high == table["widest_tau"]
        assert "widest" in iv.note
    assert known.in_range and known.tau_low <= table["widest_tau"]
    assert "more regions" in big.note and "meridian" in other.note and "shape" in old.note


def test_a_regime_with_too_few_worlds_is_widest():
    rows = _rows(n_worlds=ic.MIN_WORLDS - 1)
    with pytest.raises(ValueError, match="no regime"):
        ic.fit_table(rows, scheme="width", asymmetric=False, metric="roi", calibration_set={})
    few = _rows(n_worlds=3, seed=9)
    few = few.assign(hi=few.lo * math.exp(1.4), world_id="x" + few.world_id)  # h = 0.7
    t = ic.fit_table(
        pd.concat([_rows(), few]), scheme="width", asymmetric=False, metric="roi",
        calibration_set={},
    )  # fmt: skip
    assert "too few" in t["regimes"]["h<1"]["status"]
    iv = ic.widen(1.0, math.exp(1.4), F, t)
    assert not iv.in_range and iv.tau_low == t["widest_tau"]


def test_bad_raw_intervals_are_not_calibrated():
    table = _table()
    assert ic.widen(0.0, 2.0, F, table) is None
    assert ic.widen(-1.0, 2.0, F, table) is None
    assert ic.widen(1.0, float("inf"), F, table) is None


def test_shipped_table_loads_with_its_provenance():
    body = ic.load_table()
    assert body is not None and body["format"] == ic.FORMAT
    assert set(body["metrics"]) == {"roi", "mroi"}
    p = ic.provenance()
    assert p["version"] and p["calibration_set"]["name"].startswith("caliper exam-rehearsal dev")
    assert p["estimand"] == ic.FINITE_WINDOW  # the final exam's truth (D629, D632)
    for t in body["metrics"].values():
        assert t["widest_tau"] >= max(
            max(e.get("tau_low", 0), e.get("tau_high", 0)) for e in t["regimes"].values()
        )
    assert ic.calibrate("contribution", 1.0, 2.0, 0.9, F) is None
    assert ic.calibrate("roi", 1.0, 2.0, 0.8, F) is None  # not a 90% interval
    iv = ic.calibrate("roi", 1.0, 2.0, 0.9, F)
    assert iv.ci_low <= 1.0 and iv.ci_high >= 2.0 and iv.version == body["version"]


def test_a_written_table_declares_its_estimand_and_round_trips(tmp_path):
    """D629: a table says which truth it was fitted against (the final exam's pin reads
    `estimand`), and `table_bytes` is exactly what `write_table` writes, so a cited
    SHA-256 can be checked against the file."""
    t = _table(asymmetric=True)
    p = tmp_path / "t.json"
    ic.write_table({"roi": t}, p, version="v-test", estimand=ic.FINITE_WINDOW)
    body = json.loads(p.read_text())
    assert body["estimand"] == "finite_window_counterfactual" and body["version"] == "v-test"
    assert p.read_bytes() == ic.table_bytes(ic.table_body({"roi": t}, "v-test", ic.FINITE_WINDOW))
    assert ic.provenance(p)["estimand"] == "finite_window_counterfactual"
    ic.write_table({"roi": t}, p, version="v-test")  # an older table declares none
    ic._CACHE.clear()
    assert "estimand" not in json.loads(p.read_text()) and ic.provenance(p)["estimand"] is None


def test_features_for_run_reads_the_recorded_shape():
    m = {
        "engine": {"name": "caliper"},
        "params": {"data_shape": {"geos": 4, "periods": 364, "time_grain": "day", "channels": 2}},
    }
    f = ic.features_for_run(m, {"rhat_max": 1.02})
    assert (f.n_geos, f.n_weeks, f.n_channels, f.rhat_max) == (4, 52, 2, 1.02)
    assert ic.features_for_run({"engine": {"name": "caliper"}}, None).size is None
    assert json.dumps(ic.calibrated_block("roi", 1.0, 2.0, 0.9, f, True))  # serialisable


def _dataset(seed: int = 21, geos: int = 4, weeks: int = 52):
    from datetime import date, timedelta

    from caliper.engines import MMMDataset

    rng = np.random.default_rng(seed)
    pop = rng.uniform(2e5, 1e6, geos)
    spend = rng.uniform(100, 1000, (geos, weeks, 2)) * (rng.uniform(size=(geos, weeks, 2)) > 0.1)
    effect = 0.8 * spend.sum(-1) / (1 + spend.sum(-1) / 2000)
    kpi = pop[:, None] * 0.01 * (1 + 0.1 * rng.normal(size=(geos, weeks))) + effect
    start = date(2025, 1, 6)
    return MMMDataset(
        dates=[start + timedelta(weeks=i) for i in range(weeks)],
        geos=[f"g{i}" for i in range(geos)],
        channels=["meta", "google"],
        kpi=kpi,
        spend=spend,
        population=pop,
    )


@pytest.mark.db
def test_runs_show_keeps_the_raw_interval_and_adds_a_labelled_one(db_engine, tmp_path, monkeypatch):
    """Through `caliper fit` and `caliper runs show --estimates`: the raw interval and the
    result hash are the posterior's, the calibrated interval sits beside them with its
    version, regime and calibration set, and replay still matches."""
    pytest.importorskip("_caliper_engine")
    import uuid

    from typer.testing import CliRunner

    from caliper import analyses
    from caliper.cli.main import app
    from caliper.contracts import Actor, ModelSpec
    from caliper.data.load import LOAD_ENGINE
    from caliper.datasets import freeze
    from caliper.db import session_scope

    def cli(*args):
        r = CliRunner().invoke(app, [*args, "--json"], env={"CALIPER_TOKEN": ""})
        return r.exit_code, json.loads(r.stdout)

    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path}")
    ws = f"ws_ivc_{uuid.uuid4().hex[:6]}"
    code, env = cli("workspace", "create", ws, "--admin", "a@example.com")
    assert code == 0, env
    token = env["data"]["admin_token"]
    with session_scope() as s:
        snap = freeze(s, _dataset(), ws)
        analyses.record(
            s, LOAD_ENGINE, snap, Actor(kind="system", id="test"), workspace_id=ws,
            params={"origin": "test"}, reason="test load",
        )  # fmt: skip
    spec = ModelSpec.model_validate(
        {
            "kpi": "revenue",
            "channels": [
                {"name": "meta", "spend_column": "meta_spend"},
                {"name": "google", "spend_column": "google_spend"},
            ],
            "sampler": {"chains": 2, "warmup": 200, "draws": 200, "seed": 5},
        }
    )
    (tmp_path / "spec.json").write_text(spec.model_dump_json())
    code, fit = cli(
        "fit", "--spec", str(tmp_path / "spec.json"), "--snapshot", snap, "-w", ws,
        "--token", token,
    )  # fmt: skip
    assert code == 0, fit
    run_id = fit["data"]["run_id"]
    raw = {(e["channel"], e["metric"]): e for e in fit["data"]["estimates"]}
    code, shown = cli("runs", "show", run_id, "--estimates")
    assert code == 0, shown
    data = shown["data"]
    prov = data["interval_calibration"]
    assert prov["version"] == ic.load_table()["version"]
    # the shipped table's own calibration set (cover-5: the exam rehearsal's dev worlds, D632)
    assert prov["calibration_set"] == ic.load_table()["metrics"]["roi"]["calibration_set"]
    assert prov["calibration_set"]["name"].startswith("caliper exam-rehearsal dev worlds")
    for ch in ("meta", "google"):
        for metric in ("roi", "mroi"):
            e = data["channels"][ch][metric]
            r = raw[(ch, metric)]
            assert (e["ci_low"], e["ci_high"]) == (r["ci_low"], r["ci_high"])  # raw kept
            cal = e["calibrated_interval"]
            assert cal["ci_low"] <= e["ci_low"] and cal["ci_high"] >= e["ci_high"]
            assert "not the posterior" in cal["label"] and cal["version"] == prov["version"]
            assert cal["in_range"] is False  # 4 regions x 52 weeks x 2 channels: too few channels
            # decision-ready is the calibrated interval's (D309); the raw verdict is kept
            assert e["decision_interval"] == "calibrated"
            assert e["decision_ready"] is cal["decision_ready"]
            assert (
                isinstance(e["raw_decision_ready"], bool)
                and "not calibrated" in e["interval_label"]
            )
        assert "calibrated_interval" not in data["channels"][ch]["contribution"]
    code, full = cli("runs", "show", run_id)
    assert full["data"]["manifest"]["params"]["data_shape"] == {
        "geos": 4, "periods": 52, "time_grain": "week", "channels": 2,
    }  # fmt: skip
    assert full["data"]["result_hash"] == fit["data"]["result_hash"]
    code, env = cli("replay", run_id)
    assert code == 0 and env["data"]["match"] is True, env


def test_conformal_quantile_out_of_reach_gives_the_widest_not_a_clipped_tau():
    """16 equally weighted worlds can't give a 95%-per-side quantile (16/17 < 0.95): the
    regime falls back to the widest tau instead of clipping to its largest score."""
    rows = _rows(n_worlds=16, channels=1, seed=4)
    big = _rows(n_worlds=200, channels=1, seed=5)
    big = big.assign(hi=big.lo * math.exp(1.4), world_id="b" + big.world_id)  # h = 0.7
    t = ic.fit_table(
        pd.concat([rows, big]), scheme="width", asymmetric=True, metric="roi",
        calibration_set={},
    )  # fmt: skip
    assert "conformal" in t["regimes"]["h<0.25"]["status"]
    iv = ic.widen(1.0, 1.5, F, t)
    assert not iv.in_range and iv.tau_low == iv.tau_high == t["widest_tau"]


def test_equal_tails_hold_each_side_with_unequal_world_masses():
    """Worlds with 1 to 9 channels in the regime (unequal masses): on fresh worlds of the
    same kind each side misses at most about 5%, weighting worlds equally."""
    rng = np.random.default_rng(11)

    def worlds(n, tag):
        out = []
        for w in range(n):
            k = int(rng.integers(1, 10))
            bias = rng.normal(0, 1.0)  # one shared error per world: clustered misses
            for _c in range(k):
                truth = float(np.exp(rng.normal(0.5, 0.7)))
                centre = math.log(truth) + bias + rng.normal(0, 0.3)
                out.append({"world_id": f"{tag}{w}", "lo": math.exp(centre - 0.2),
                            "hi": math.exp(centre + 0.2), "truth": truth, "features": F})  # fmt: skip
        return pd.DataFrame(out)

    t = ic.fit_table(
        worlds(60, "c"), scheme="width", asymmetric=True, metric="roi", calibration_set={}
    )
    fresh = worlds(3000, "f")
    below, above = [], []
    for r in fresh.itertuples():
        iv = ic.widen(r.lo, r.hi, r.features, t)
        below.append(r.truth < iv.ci_low)
        above.append(r.truth > iv.ci_high)
    fresh = fresh.assign(below=below, above=above)
    per = fresh.groupby("world_id")[["below", "above"]].mean().mean()
    assert per.below <= 0.07 and per.above <= 0.07


def test_configurations_the_calibration_never_saw_get_the_widest_on_both_sides():
    table = _table(asymmetric=True)
    spec = {
        "time_grain": "week",
        "channels": [{"name": "a", "adstock": {"family": "geometric", "max_lag": 8}}],
        "knots": 26,  # one per 4 of the 104 weeks, as the calibration fits had
        "geo_scale": "kpi",
        "sampler": {"chains": 4, "warmup": 1000, "draws": 1000, "seed": 3},
    }
    shape = {"geos": 20, "periods": 104, "time_grain": "week", "channels": 6}
    ok = {"engine": {"name": "caliper"}, "spec": spec, "params": {"data_shape": shape}}
    assert ic.features_for_run(ok, {"rhat_max": 1.0}).unsupported == ()
    assert ic.widen(1.0, 1.5, ic.features_for_run(ok, {"rhat_max": 1.0}), table).in_range
    variants = {
        "daily": {**spec, "time_grain": "day"},
        "prior": {**spec, "channels": [{"name": "a", "roi_prior": {"mu": 0, "sigma": 1}}]},
        "tests": {**spec, "channels": [{"name": "a", "calibration": {"roi": 2}}]},
        "sampler": {**spec, "sampler": {"chains": 2, "warmup": 200, "draws": 200}},
        "likelihood": {**spec, "likelihood": "poisson"},
        "one knot": {**spec, "knots": 1},
        "knot per week": {**spec, "knots": None},
        "no carryover": {**spec, "channels": [{"name": "a", "adstock": {"max_lag": 0}}]},
        "population scaling": {**spec, "geo_scale": None},
        "population scaling, explicit": {**spec, "geo_scale": "population"},
        "no spec": None,
    }
    for name, sp in variants.items():
        m = {**ok, "spec": sp}
        f = ic.features_for_run(m, {"rhat_max": 1.0})
        assert f.unsupported, name
        iv = ic.widen(1.0, 1.5, f, table)
        assert not iv.in_range and iv.tau_low == iv.tau_high == table["widest_tau"], name
    cal = {**ok, "params": {"data_shape": shape, "calibration": {"used": ["x"]}}}
    assert "experiments" in " ".join(ic.features_for_run(cal, None).unsupported)


def test_decision_ready_reads_the_calibrated_interval_for_roi():
    """D309: for ROI and mROI the flag is the calibrated interval's; the raw interval's own
    verdict is kept beside it; contributions keep the rule on their own interval."""
    from caliper import claims

    f = ic.Features(n_geos=20, n_weeks=104, n_channels=6, rhat_max=1.0)
    assert claims.DECISION_INTERVAL == "calibrated"
    # tight and above break-even: the raw interval clears it, the calibrated one doesn't
    # (on dev worlds such intervals were mostly overestimates)
    cal = ic.calibrated_block("roi", 1.6, 2.2, 0.9, f, True)
    r = claims.ruling("roi", 1.6, 2.2, True, 0.9, cal)
    assert r == {"ready": cal["decision_ready"], "reason": cal["decision_ready_reason"],
                 "interval": "calibrated", "raw_ready": True}  # fmt: skip
    assert r["ready"] is False and cal["ci_low"] < 1
    # wide but wholly above break-even, in a regime whose lower side needs no widening:
    # decision-ready on the calibrated interval too
    cal = ic.calibrated_block("roi", 1.3, 12.0, 0.9, f, True)
    assert cal["in_range"] and cal["ci_low"] > 1
    r = claims.ruling("roi", 1.3, 12.0, True, 0.9, cal)
    assert r["ready"] and r["interval"] == "calibrated"
    # no calibrated interval: never decision-ready, and the reason says why
    r = claims.ruling("roi", 1.6, 2.2, True, 0.9, None)
    assert r["ready"] is False and r["raw_ready"] and "no calibrated interval" in r["reason"]
    r = claims.ruling("roi", 1.6, 2.2, True, 0.8, None)  # an 80% interval says so
    assert r["ready"] is False and "80% interval" in r["reason"]
    # not calibrated: the raw rule
    r = claims.ruling("contribution", 5.0, 9.0, True, 0.9, None)
    assert r == {"ready": True, "reason": claims.reason("contribution", 5.0, 9.0, True, 0.9),
                 "interval": "raw", "raw_ready": True}  # fmt: skip
    # unconverged: not ready either way
    cal = ic.calibrated_block("roi", 1.3, 12.0, 0.9, f, False)
    assert claims.ruling("roi", 1.3, 12.0, False, 0.9, cal)["ready"] is False


def test_the_raw_label_names_the_recorded_level():
    from caliper.queries import raw_label

    assert raw_label(0.9) == "the model's own 90% posterior interval (not calibrated)"
    assert raw_label(0.8).startswith("the model's own 80% posterior")
    assert "90%" in raw_label(None)  # older rows, read as 90%


def test_out_of_range_runs_never_get_less_widening_than_cover_2():
    """D390: a run outside the table (another configuration, engine or shape) gets at
    least cover-2's widest tau, whatever a later table learned in range."""
    body = ic.load_table()
    for metric, floor in ic.WIDEST_TAU_FLOOR.items():
        t = body["metrics"][metric]
        assert t["widest_tau"] >= floor
        narrow = {**t, "widest_tau": 0.5}
        f = ic.Features(20, 104, 6, 1.0, engine="meridian")
        iv = ic.widen(1.0, 1.5, f, narrow)
        assert not iv.in_range and iv.tau_low == iv.tau_high == floor, metric
    # cover-2's own values, the widest master shipped before D390
    assert ic.WIDEST_TAU_FLOOR["roi"] >= 3.4804943792237317
    assert ic.WIDEST_TAU_FLOOR["mroi"] >= 3.6888906992774078


def test_archived_tables_keep_their_frozen_widening():
    """D392: the floor is part of a table, not of the code. cover-3 as frozen has none."""
    root = Path(__file__).resolve().parents[2]
    old = ic.load_table(root / "bench" / "coverage" / "tables" / "cover-3.json")
    for metric in ("roi", "mroi"):
        t = old["metrics"][metric]
        assert "widest_tau_floor" not in t
        f = ic.Features(20, 104, 6, 1.0, engine="meridian")
        iv = ic.widen(1.0, 1.5, f, t)
        assert iv.tau_low == iv.tau_high == t["widest_tau"] < ic.WIDEST_TAU_FLOOR[metric]


def test_rescoring_the_converge_eval_reproduces_its_committed_numbers():
    """D392: the committed channel rows, widened by each arm's frozen table, give exactly
    the calibrated numbers in `bench/converge/results_eval.json`."""
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import sys

    import pandas as pd

    root = Path(__file__).resolve().parents[2]
    for sub in ("converge", "coverage"):
        sys.path.insert(0, str(root / "bench" / sub))
    import eval as conv_eval
    import study

    committed = json.loads((root / "bench" / "converge" / "results_eval.json").read_text())
    df = pd.read_parquet(conv_eval.CHANNELS)
    keys = ("coverage", "coverage_raw", "width_ratio", "clears_n", "wrong_clears_n",
            "ready_n", "wrong_n", "clears_n_raw", "wrong_clears_n_raw")  # fmt: skip
    for arm, table in conv_eval.ARMS.items():
        rows = df[df.arm == arm]
        for metric in ("roi", "mroi"):
            for truth in ("business", "estimand"):
                s = conv_eval.calibrated_rows(rows, table, metric, truth)
                got = study.summary(s, "cal").iloc[0].to_dict()
                want = committed[arm]["metrics"][f"{metric}/{truth}"]["all"]
                for k in keys:
                    assert got[k] == pytest.approx(want[k], rel=1e-9, abs=1e-12), (arm, k)
    new = committed[conv_eval.NEW]["metrics"]["roi/business"]["all"]
    assert (new["clears_n"], new["wrong_clears_n"]) == (17, 1)


def test_the_archived_cover_4_table_is_what_its_committed_evidence_measured():
    """D629: cover-4's evidence (archived with it: it failed its registered holdout) is what
    its committed records give. `table.py` now makes cover-5 (D632), so this rebuilds
    cover-4 with the script's own functions: its ROI taus from `calib-tune`'s rows (global,
    symmetric), and every evidence row from those rows widened by the archived table."""
    import hashlib
    import sys

    root = Path(__file__).resolve().parents[2]
    ev = json.loads((root / "bench" / "calib" / "evidence_fit_cover4.json").read_text())
    assert ev["estimand"] == ic.FINITE_WINDOW and ev["config"]["sampler"] == ev["sampler"]
    assert ev["sampler"] == ic.CALIBRATED_CONFIG["sampler"]
    archive = root / "bench" / "coverage" / "tables" / "cover-4.json"
    assert ev["table_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert ev["table_sha256"] != hashlib.sha256(ic.TABLE_PATH.read_bytes()).hexdigest()
    sys.path.insert(0, str(root / "bench" / "calib"))
    import table

    t4 = json.loads(archive.read_text())["metrics"]["roi"]
    d = table.rows(ev["measure"]["args"][2])
    again = table.fit_roi(d, "global", "symmetric")
    for k in ("regimes", "widest_tau", "range", "scheme", "asymmetric", "level"):
        assert again[k] == t4[k], k
    pw = table.per_world(table.widened(d, t4)).sort_values("seed")
    rows = [
        {
            "seed": int(r.seed),
            "metrics": {
                "interval_coverage": float(r.interval_coverage),
                "interval_width_rel": float(r.interval_width_rel),
                "roi_abs_rel_error": float(r.roi_abs_rel_error),
            },
        }
        for r in pw.itertuples()
    ]
    assert rows == ev["results"]
    assert ev["results_sha256"] == table._digest(ev["results"])
    assert all(s < 2**31 for s in ev["seeds"]) and len(set(ev["seeds"])) == len(ev["results"])


def _rerun_fit_evidence(tmp_path):
    import sys

    root = Path(__file__).resolve().parents[2]
    ev = json.loads((root / "bench" / "calib" / "evidence_fit.json").read_text())
    sys.path.insert(0, str(root / "bench" / "calib"))
    import table

    out = tmp_path / "again.json"
    table.main([*ev["measure"]["args"], "--out", str(out)])  # refuses unless the table matches
    return ev, json.loads(out.read_text()), table


def test_the_shipped_table_is_what_its_committed_evidence_measured(tmp_path):
    """D632: the fit evidence's committed command rebuilds the shipped table byte for byte
    from committed records, and its results are the committed ones (D638: floats to 1e-9,
    everything else exact)."""
    import hashlib

    ev, again, table = _rerun_fit_evidence(tmp_path)
    assert ev["estimand"] == ic.FINITE_WINDOW and ev["config"]["sampler"] == ev["sampler"]
    assert ev["sampler"] == ic.CALIBRATED_CONFIG["sampler"]
    assert ev["table_sha256"] == hashlib.sha256(ic.TABLE_PATH.read_bytes()).hexdigest()
    assert ev["table_version"] == ic.load_table()["version"]
    assert_same(again["results"], ev["results"])
    assert ev["results_sha256"] == table._digest(ev["results"])
    assert all(s < 2**31 for s in ev["seeds"]) and len(set(ev["seeds"])) == len(ev["results"])


def test_the_pin_reproduces_the_fit_evidence_on_any_machine():
    """D653 (replacing D638's macOS-only digest check): the exam's pin re-runs the fit
    evidence's committed command and compares its results with the committed ones, keys,
    seeds and counts exact and floats to 1e-9, so evidence written on the owner's Mac is
    accepted by a pin on Linux and the other way round."""
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    path = root / "bench" / "final-exam" / "exam.py"
    spec = importlib.util.spec_from_file_location("exam_for_pin", path)
    exam = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(exam)
    assert exam.reproduce_evidence("fit", root / "bench" / "calib" / "evidence_fit.json") == []


# --- a fit calibrated with experiments (D639) -------------------------------------------------


#: 104 weeks from a Monday: the fitted window's days
WINDOW = {"start": "2024-01-01", "end": "2025-12-28"}


def _calibrated_run(prior_rule="product", prior=None, shape=None, params_cal=True, periods=None):
    """A recorded fit like `caliper fit --calibrate` makes: channel `a` calibrated by a test
    dated to the fitted window (as D636's harness dated it), `b` and `c` not, the shipped
    configuration otherwise."""
    prior = prior or {"family": "lognormal", "mu": 0.2, "sigma": 0.9}
    cal = {"roi": 2.0, "roi_se": 0.3, "periods": periods or [WINDOW], "experiments": [],
           "prior_rule": prior_rule}  # fmt: skip
    base = {"adstock": {"family": "geometric", "max_lag": 8}}
    spec = {
        "time_grain": "week",
        "channels": [
            {"name": "a", **base, "roi_prior": prior, "calibration": cal},
            {"name": "b", **base},
            {"name": "c", **base},
        ],
        "knots": 26,
        "geo_scale": "kpi",
        "sampler": {"chains": 4, "warmup": 1000, "draws": 1000, "seed": 3},
    }
    shape = shape or {"geos": 20, "periods": 104, "time_grain": "week", "channels": 3}
    params = {"data_shape": shape}
    if params_cal:
        params["calibration"] = {"channels": [{"channel": "a"}], "skipped": []}
    return {"engine": {"name": "caliper"}, "spec": spec, "params": params}


def test_a_tested_channel_gets_the_experiment_widening_and_the_others_the_base_table():
    exp = ic.experiment_table()
    base = ic.load_table()
    assert exp["base_table"] == base["version"] and exp["metric"] == "roi"
    run = _calibrated_run()
    f = ic.features_for_run(run, {"rhat_max": 1.0})
    assert f.tested == ("a",) and f.unsupported == (ic.EXPERIMENT_REASON,)
    # the same fit as if it had no test: what an untested channel is read as
    plain = ic.features_for_run(
        {**run, "spec": {**run["spec"], "channels": run["spec"]["channels"][1:]}},
        {"rhat_max": 1.0},
    )
    plain = ic.Features(plain.n_geos, plain.n_weeks, 3, plain.rhat_max)
    assert plain.unsupported == ()
    lo, hi = 1.2, 2.0
    tested = ic.calibrate("roi", lo, hi, 0.9, f, channel="a")
    assert tested.in_range and tested.regime == "tested"
    assert tested.version == f"{base['version']}+{exp['version']}"
    assert (tested.tau_low, tested.tau_high) == (exp["tau_low"], exp["tau_high"])
    c, h = math.log(math.sqrt(lo * hi)), math.log(hi / lo) / 2
    z = ic.Z90
    assert tested.ci_low == pytest.approx(math.exp(c - math.hypot(h, z * exp["tau_low"])))
    assert tested.ci_high == pytest.approx(math.exp(c + math.hypot(h, z * exp["tau_high"])))
    untested = ic.calibrate("roi", lo, hi, 0.9, f, channel="b")
    assert (untested.ci_low, untested.ci_high, untested.tau_low) == (
        ic.calibrate("roi", lo, hi, 0.9, plain).ci_low,
        ic.calibrate("roi", lo, hi, 0.9, plain).ci_high,
        ic.calibrate("roi", lo, hi, 0.9, plain).tau_low,
    )
    assert untested.in_range
    # marginal ROI, or a caller that doesn't say whose estimate it is: the widest
    widest = base["metrics"]["roi"]["widest_tau"]
    for iv in (
        ic.calibrate("roi", lo, hi, 0.9, f),
        ic.calibrate("mroi", lo, hi, 0.9, f, channel="a"),
        ic.calibrate("mroi", lo, hi, 0.9, f, channel="b"),
    ):
        assert not iv.in_range and iv.tau_low >= widest and "experiments" in iv.note
    block = ic.calibrated_block("roi", lo, hi, 0.9, f, True, channel="a")
    assert block["regime"] == "tested" and json.dumps(block)


def test_experiment_widening_needs_the_product_rule_the_default_prior_and_the_range():
    widest = ic.load_table()["metrics"]["roi"]["widest_tau"]
    cases = {
        "meridian rule": _calibrated_run(prior_rule=None),
        "custom base prior": _calibrated_run(prior={"family": "lognormal", "mu": 0, "sigma": 1}),
        "more regions than calibrated": _calibrated_run(
            shape={"geos": 500, "periods": 104, "time_grain": "week", "channels": 3}
        ),
        "daily grain": {
            **_calibrated_run(),
            "spec": {**_calibrated_run()["spec"], "time_grain": "day"},
        },
        # a test dated to its own eight weeks inside the history: never measured (D639)
        "test over its own weeks": _calibrated_run(
            periods=[{"start": "2025-03-03", "end": "2025-04-27"}]
        ),
        "no recorded shape": {**_calibrated_run(), "params": {}},
    }
    mixed = _calibrated_run()
    mixed["spec"]["channels"][1] = {
        **mixed["spec"]["channels"][1],
        "roi_prior": {"family": "lognormal", "mu": 1.0, "sigma": 0.5},
        "calibration": {**mixed["spec"]["channels"][0]["calibration"], "prior_rule": None},
    }
    cases["one product-rule and one Meridian-rule channel"] = mixed
    neighbour = _calibrated_run()
    neighbour["spec"]["channels"][1] = {
        **neighbour["spec"]["channels"][1],
        "roi_prior": {"family": "lognormal", "mu": 0.0, "sigma": 1.0},
    }
    cases["an untested channel with a custom prior"] = neighbour
    for name, run in cases.items():
        f = ic.features_for_run(run, {"rhat_max": 1.0})
        for ch in ("a", "b"):
            iv = ic.calibrate("roi", 1.2, 2.0, 0.9, f, channel=ch)
            assert not iv.in_range and iv.tau_low >= widest, (name, ch)
    # the run's calibration report isn't needed: the spec is what was fitted
    f = ic.features_for_run(_calibrated_run(params_cal=False), None)
    assert f.tested == ("a",)


def test_a_product_calibration_over_the_window_is_read_as_tested_end_to_end():
    """`caliper.calibration.calibrate` over the whole fitted window, serialised as a run's
    manifest records it, gives a tested channel; over the test's own weeks, none."""
    from datetime import date, timedelta

    from caliper.calibration import calibrate
    from caliper.contracts import ModelSpec
    from caliper.contracts.data import KpiDefinition
    from caliper.engines import MMMDataset

    rng = np.random.default_rng(1)
    start, days = date(2024, 1, 1), 728
    dates = [start + timedelta(days=7 * i) for i in range(days // 7)]
    data = MMMDataset(
        dates=dates, geos=["g0", "g1"], channels=["meta", "tv", "search"],
        kpi=rng.uniform(1e4, 2e4, (2, len(dates))), spend=rng.uniform(50, 150, (2, len(dates), 3)),
        population=np.array([1e6, 2e6]),
    )  # fmt: skip
    spec = ModelSpec.model_validate({
        "kpi": "revenue", "time_grain": "week", "knots": 26, "geo_scale": "kpi",
        "channels": [{"name": "meta", "spend_column": "meta"}, {"name": "tv", "spend_column": "tv"},
                     {"name": "search", "spend_column": "search"}],
    })  # fmt: skip
    kpi = KpiDefinition(name="revenue", is_revenue=True)
    exp = {"experiment_id": "e1", "channel_id": "meta", "kind": "geo_holdout",
           "kpi_name": "revenue", "estimate": 2.0, "ci_low": 1.5, "ci_high": 2.5,
           "ci_level": 0.9, "unit": "roi"}  # fmt: skip
    shape = {"geos": 2, "periods": len(dates), "time_grain": "week", "channels": 3}
    whole = {**exp, "start_date": dates[0], "end_date": dates[-1] + timedelta(days=6)}
    own = {**exp, "start_date": "2025-03-03", "end_date": "2025-04-27"}
    for row, want in ((whole, ("meta",)), (own, ())):
        cspec, _ = calibrate(spec, data, [row], kpi, prior="product")
        m = {"engine": {"name": "caliper"}, "spec": cspec.model_dump(mode="json"),
             "params": {"data_shape": shape}}  # fmt: skip
        f = ic.features_for_run(m, {"rhat_max": 1.0})
        assert f.tested == want
        iv = ic.calibrate("roi", 1.2, 2.0, 0.9, f, channel="meta")
        assert iv.in_range == bool(want) and (iv.regime == "tested") == bool(want)


def test_untested_channels_of_a_calibrated_fit_say_so():
    f = ic.features_for_run(_calibrated_run(), {"rhat_max": 1.0})
    iv = ic.calibrate("roi", 1.2, 2.0, 0.9, f, channel="b")
    assert "another channel" in iv.note and "+" in iv.version


def test_experiment_table_for_another_base_table_is_not_used(tmp_path):
    body = {**ic.experiment_table(), "base_table": "cover-0"}
    p = tmp_path / "exp.json"
    p.write_text(json.dumps(body))
    f = ic.features_for_run(_calibrated_run(), {"rhat_max": 1.0})
    iv = ic.calibrate("roi", 1.2, 2.0, 0.9, f, channel="a", experiment_path=p)
    assert not iv.in_range


def test_the_experiment_table_is_the_studys_tuning_table():
    """The product's tested-channel widening is the one D636 learned on its tuning run."""
    study = json.loads((Path(__file__).parents[2] / "bench/exploop/table.json").read_text())
    exp = ic.experiment_table()
    assert exp["tau_low"] == study["tested"]["tau_low"]
    assert exp["tau_high"] == study["tested"]["tau_high"]
    assert exp["worlds"] == study["tested"]["worlds"]
    assert exp["channels"] == study["tested"]["channels"]
    assert study["untested_rule"] == "cover5"
