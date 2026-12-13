"""The trust report's acceptance study (bench/trust/trust.py, D500-D519): the stress cases,
the cut-offs, the bars, the study's spend cap, the frozen sets' seeds, and every
committed result is what the committed records rescore to."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from caliper_sim.lab.same import assert_same

BENCH = Path(__file__).resolve().parents[2] / "bench"
TRUST = BENCH / "trust"


@pytest.fixture(scope="module")
def trust():
    spec = importlib.util.spec_from_file_location("trust_under_test", TRUST / "trust.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --- the sets -----------------------------------------------------------------------------------


def test_every_business_model_gets_the_same_worlds(trust):
    dev = trust.dev_tasks()
    ev, st = trust.fresh_tasks()
    assert (len(dev), len(ev), len(st)) == (96, 144, 128)
    for tasks, n in ((dev, 12), (ev, 18), (st, 16)):
        per = {bm: sum(t.business_model == bm for t in tasks) for bm in trust.BUSINESS_MODELS}
        assert set(per.values()) == {n}, per
    assert all(t.seed == t.index and t.index >= trust.DEV_START for t in dev)
    seeds = [t.seed for t in ev + st]
    assert len(set(seeds)) == len(seeds) and min(seeds) >= 2**31
    assert {t.case for t in st} == set(trust.STRESS_CASES)


def test_fresh_seeds_are_disjoint_from_every_other_study(trust):
    ev, st = trust.fresh_tasks()
    taken = trust.used_seeds()
    if trust.MANIFEST.exists():
        m = json.loads(trust.MANIFEST.read_text())
        assert {w["seed"] for w in m["worlds"]} == {t.seed for t in ev + st}
    assert not {t.seed for t in ev + st} & set(taken)


# --- the stress cases ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def base(trust):
    return trust.Task("dev", "dtc", "typical", "sampled", 400, 400)


def test_stress_cases_make_the_world_hard_in_one_way(trust, base):
    cfg = base.config()

    def case(c):
        return trust.Task(**{**base.to_dict(), "case": c}).config()

    assert case("short_history").n_days == 182 < cfg.n_days
    one = case("one_region")
    assert len(one.geos) == 1
    assert one.geos[0].population == max(g.population for g in cfg.geos)
    assert all(c.geo_ids is None or set(c.geo_ids) <= {one.geos[0].geo_id} for c in one.channels)
    assert len(case("two_regions").geos) == 2
    gaps = case("missing_weeks").kpi_gaps[len(cfg.kpi_gaps) :]
    assert len(gaps) == 6 and all(g.days == 7 and g.geo_ids is None for g in gaps)
    lock = case("lockstep")
    a, b = trust._geo_channels(cfg)[:2]
    pa, pb = (next(c for c in lock.channels if c.channel_id == x.channel_id) for x in (a, b))
    assert pa.spend_policy == pb.spend_policy and pa.cpm_noise_sd == pb.cpm_noise_sd == 0
    assert any(
        set(x.channels) == {a.channel_id, b.channel_id} and x.rho == 0.995
        for x in lock.correlations
    )
    promo = case("promo_heavy")
    assert len(promo.promos) >= 10 and all(p.lift == 0.6 for p in promo.promos)
    flat = next(c for c in case("flat_spend").channels if c.channel_id == a.channel_id)
    assert flat.spend_policy.kind == "calendar" and flat.spend_policy.params["burst"] == 0
    br = case("structural_break").breaks[len(cfg.breaks) :]
    assert {b.kind for b in br} == {"level_shift", "effect_decay"}
    # the base world is untouched, and a case is deterministic
    assert base.config().world_hash() == cfg.world_hash()
    assert case("lockstep").world_hash() == lock.world_hash()
    with pytest.raises(ValueError):
        case("no_such_case")


# --- grading choices on dev ---------------------------------------------------------------------


def test_cutoffs_split_dev_points_into_quarters(trust):
    pts = [0] * 25 + [1] * 25 + [2] * 25 + [3] * 25
    assert trust.cutoffs(pts) == {"A": 0, "B": 1, "C": 2}
    # lumpy points: the nearest shares, each cut-off above the last
    pts = [0] * 10 + [1] * 50 + [2] * 10 + [4] * 30
    c = trust.cutoffs(pts)
    assert c["A"] < c["B"] < c["C"] and c == {"A": 0, "B": 1, "C": 2}
    # too few distinct points: cut-offs still increase as far as the points go
    c = trust.cutoffs([0] * 50 + [1] * 50)
    assert c["A"] == 0 and c["B"] == 1


def _rows(trust, grades_errs):
    """Claim rows, one world per claim."""
    return [
        {"world": f"w{i}", "grade": g, "err": e, "raw_cover": cov, "cal_cover": cov,
         "business_model": "dtc", "decision_ready": False, "ready_wrong": False}
        for i, (g, e, cov) in enumerate(grades_errs)
    ]  # fmt: skip


def test_bars_pass_when_grades_track_error_and_fail_when_they_dont(trust):
    rng = np.random.default_rng(0)
    good = []
    for g, mu, cov in (("A", 0.1, 0.95), ("B", 0.3, 0.9), ("C", 0.6, 0.8), ("D", 1.2, 0.5)):
        good += [(g, abs(rng.normal(mu, 0.05)), rng.uniform() < cov) for _ in range(40)]
    acc = trust.acceptance(_rows(trust, good))
    assert acc["passes"] and all(acc["bars"].values())
    flat = [(g, abs(rng.normal(0.5, 0.2)), rng.uniform() < 0.8) for g in "ABCD" for _ in range(40)]
    acc = trust.acceptance(_rows(trust, flat))
    assert not acc["passes"]
    # reversed: A worse than D
    rev = [("ABCD"[3 - "ABCD".index(g)], e, c) for g, e, c in good]
    acc = trust.acceptance(_rows(trust, rev))
    assert not acc["bars"]["G1_A_closer_than_D"] and not acc["bars"]["G2_monotone"]


def test_an_undefined_judged_statistic_fails_its_bar(trust):
    """D508: a judged statistic undefined in over 5% of resamples fails. With only A
    and D claims, every adjacent step (A->B, B->C, C->D) is undefined everywhere: G1
    and the Spearman pass, G2 must not."""
    rng = np.random.default_rng(1)
    rows = [("A", abs(rng.normal(0.1, 0.05)), True) for _ in range(40)]
    rows += [("D", abs(rng.normal(1.2, 0.05)), False) for _ in range(40)]
    acc = trust.acceptance(_rows(trust, rows))
    assert acc["bars"]["G1_A_closer_than_D"] and acc["spearman_grade_error"]["lo"] > 0
    assert all(v["undefined_share"] == 1.0 for v in acc["adjacent_median_error_steps"].values())
    assert acc["adjacent_undefined"] == ["AB", "BC", "CD"]
    assert not acc["bars"]["G2_monotone"] and not acc["passes"]
    # a few undefined resamples (under 5%) don't: one B claim in 80 worlds is drawn in
    # all but (79/80)^80, about 37%, of resamples, so that does fail; 20 B and C pass
    more = rows + [("B", 0.4, True)] * 20 + [("C", 0.7, True)] * 20
    acc = trust.acceptance(_rows(trust, more))
    assert acc["adjacent_undefined"] == [] and acc["bars"]["G2_monotone"]
    one_b = rows + [("B", 0.4, True), ("C", 0.7, True)]
    acc = trust.acceptance(_rows(trust, one_b))
    assert "AB" in acc["adjacent_undefined"] and not acc["bars"]["G2_monotone"]


def test_world_bootstrap_keeps_claims_of_a_world_together(trust):
    rows = [{"world": "w0", "x": 1.0}] * 5 + [{"world": "w1", "x": 0.0}]
    b = trust._boot(rows, lambda s: float(np.mean([r["x"] for r in s])), n=200)
    assert b["n_worlds"] == 2
    # a resample is two whole worlds: claim means are 0, 5/6 or 1, nothing else
    assert b["lo"] in (0.0, 5 / 6, 1.0) or b["lo"] == pytest.approx(5 / 6)


# --- spend ----------------------------------------------------------------------------------------


def test_the_study_cap_fails_closed(trust):
    for bad in (math.nan, math.inf, -math.inf, -1.0):
        with pytest.raises(SystemExit):
            trust.check_trust_cap(bad)
    assert trust.check_trust_cap(100.0) == trust.TRUST_CAP_USD == 20.0
    usd_s, factor = 6.1e-5, 1.4
    one = 600 * usd_s * factor
    assert trust.admit(0.0, 10, 600, usd_s, factor, 20.0) == pytest.approx(10 * one)
    with pytest.raises(SystemExit, match="over"):
        trust.admit(20.0 - one / 2, 1, 600, usd_s, factor, 20.0)
    with pytest.raises(SystemExit):
        trust.admit(0.0, 1, 600, usd_s, factor, math.nan)
    with pytest.raises(SystemExit):
        trust.trust_limit(math.nan)


def test_released_reservations_elsewhere_dont_widen_the_study_share(trust):
    """D477's fix, here: the limit is recomputed under the ledger lock at every
    reservation, so another batch releasing its reservation can't take trust past $20."""
    from caliper_sim.lab import budget

    budget.record_batch({"batch_id": "other", "measured_usd": 0.0, "reserved_usd": 50.0})
    budget.record_batch(
        {"batch_id": "trust_old", "trust": True, "measured_usd": 0.0, "reserved_usd": 6.0}
    )
    limit = trust.trust_limit(20.0)
    budget.reserve({"batch_id": "trust_new", "trust": True}, 2.0, cap=budget.CAP_USD, limit=limit)
    with pytest.raises(budget.BudgetError):
        budget.reserve(
            {"batch_id": "trust_x", "trust": True}, 12.5, cap=budget.CAP_USD, limit=limit
        )
    budget.update_batch("other", reserved_usd=0.0)
    n, _ = budget.reserve_chunk(
        "trust_new", 0.0, 40, 1.0, lambda n: 0.0, cap=budget.CAP_USD, limit=limit
    )
    assert n == 14  # 20 - 6 (the other trust batch): never the 50 the other study released
    with budget.locked() as led:
        assert trust.trust_spent(led) == pytest.approx(20.0)


# --- committed results ------------------------------------------------------------------------------

RESULTS = sorted(TRUST.glob("results_*.json"))


@pytest.mark.parametrize("path", RESULTS, ids=[p.stem for p in RESULTS])
def test_committed_results_rescore(trust, path):
    """Every committed result is what the committed records give, through the product's
    grading code and the committed grading table."""
    committed = json.loads(path.read_text())
    if committed.get("kind") == "dev_selection":
        res = trust.select(committed["tag"])
        res = {k: res[k] for k in committed if k != "kind" and k != "tag"}
        committed = {k: v for k, v in committed.items() if k not in ("kind", "tag")}
    else:
        res = trust.analyse(committed["eval_tag"], committed.get("stress_tag"))
    assert json.loads(json.dumps(trust._clean(res))) == committed


def test_break_worlds_are_scored_against_the_historys_average(trust):
    """D507/D515: a structural-break world's truth is the business ROI averaged over the
    history, not over history and the post-break future. The committed file is what the
    frozen worlds regenerate to, and the analysis refuses records it doesn't cover."""
    if not trust.BREAK_TRUTH.exists():
        pytest.skip("no stress records yet")
    body = json.loads(trust.BREAK_TRUTH.read_text())
    recs = trust.load(body["tag"])
    k = "eval_structural_break_dtc_typical_0"
    got = trust.break_truth(recs[k])
    assert_same(json.loads(json.dumps(trust._clean(got))), body["worlds"][k])  # D638
    # no funnel: the history's business ROI is its estimand ROI exactly
    for c, v in got.items():
        assert v["business_roi"] == pytest.approx(recs[k]["truth"][c]["estimand_roi"], rel=1e-9)
    assert got["paid_social"]["business_roi"] == pytest.approx(5.782, abs=1e-3)
    assert got["paid_social"]["business_roi_full_window"] == pytest.approx(5.289, abs=1e-3)
    fixed = trust.with_break_truth(recs, body["tag"])
    assert fixed[k]["truth"]["paid_social"]["business_roi"] == got["paid_social"]["business_roi"]
    other = next(x for x in recs if "structural_break" not in x)
    assert fixed[other] is recs[other]
    with pytest.raises(SystemExit):
        trust.with_break_truth({x: r for x, r in recs.items() if x != k}, body["tag"])


def test_the_installed_grading_table_is_the_dev_choice(trust):
    from caliper.trust.grade import GRADING_PATH

    if not GRADING_PATH.exists() or not (TRUST / "records" / "dev").exists():
        pytest.skip("not selected yet")
    body = json.loads(GRADING_PATH.read_text())
    sel = trust.select("dev")
    assert body["thresholds"] == sel["table"]["thresholds"]
    assert body["cutoffs"] == sel["table"]["cutoffs"]
    assert body["missing"] == sel["table"]["missing"]
    if trust.MANIFEST.exists():
        import hashlib

        m = json.loads(trust.MANIFEST.read_text())
        assert m["grading_sha256"] == hashlib.sha256(GRADING_PATH.read_bytes()).hexdigest()
