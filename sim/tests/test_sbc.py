"""SBC's Python side: the self-check, a tiny local run end to end, the local limit,
the Modal path against a fake backend and a test ledger, the brand-shaped summary,
and the report (D330-D339)."""

from __future__ import annotations

import contextlib
import json

import numpy as np
import pytest

from caliper_sim.lab import budget
from caliper_sim.sbc import analysis, commands, exact, remote, report

TINY = {"chains": 2, "warmup": 100, "draws": 100, "n_post": 19}


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CALIPER_SBC_DIR", str(tmp_path / "cache"))


def test_selfcheck_passes():
    data, warns = commands.selfcheck(reps=300)
    assert data["passed"] and not warns
    assert {c["verdict"] for c in data["cases"]} >= {
        "calibrated",
        "too_narrow",
        "too_wide",
        "biased_high",
    }


def test_parse_design():
    assert commands.parse_design("synthetic") == {"kind": "synthetic"}
    s = commands.parse_design("synthetic:5x104x3")
    assert (s["n_geos"], s["n_times"], s["n_channels"]) == (5, 104, 3)
    s = commands.parse_design("lab:dtc/typical/500")
    assert s == {"kind": "lab", "business_model": "dtc", "profile": "typical", "seed": 500,
                 "variant": "sampled"}  # fmt: skip
    for bad in ("lab:dtc/typical", "synthetic:5x1", "nope"):
        with pytest.raises(commands.SbcError):
            commands.parse_design(bad)


def test_tiny_local_run_resumes_and_summarises():
    data, _ = commands.run_exact("synthetic", "informative", 25, 3, **TINY, log=lambda *_: None)
    s = data["summary"]
    assert s["exact_sbc"] and s["n_ok"] + s["n_failed"] == 25
    names = {h["name"] for h in s["headline"]}
    assert {"roi_m.1", "alpha_m.1", "ec_m.1", "sigma", "baseline", "log_lik"} <= names
    assert all(h["verdict"] for h in s["headline"])
    # resuming runs nothing new: the same ranks come back
    again, _ = commands.run_exact("synthetic", "informative", 25, 3, **TINY, log=lambda *_: None)
    assert [h["mean_rank"] for h in again["summary"]["headline"]] == [
        h["mean_rank"] for h in s["headline"]
    ]


def test_local_limit():
    with pytest.raises(commands.SbcError) as e:
        commands.run_exact("synthetic", "product", commands.LOCAL_MAX_FITS + 1, 1, **TINY)
    assert e.value.code == "E_SBC_LOCAL_LIMIT"


class FakeBackend:
    """Runs the Modal functions here, in-process."""

    def __init__(self) -> None:
        self.calls = 0

    @contextlib.contextmanager
    def session(self):
        yield "ap-fake"

    def map(self, fn, args):
        from caliper_sim.sbc import designs

        for job in args:
            self.calls += 1
            if fn == "exact_chunk":
                d = designs.from_spec(job["design"])
                reps = exact.replicates(d, job["settings"], job["seed"], job["start"], job["count"])
                yield {"job": job, "replicates": reps, "seconds": 1.0}
            else:
                raise AssertionError(fn)


def test_modal_path_records_an_sbc_batch():
    fake = FakeBackend()
    data, _ = commands.run_exact(
        "synthetic", "product", 30, 5, target="modal", **TINY, log=lambda *_: None, backend=fake
    )
    assert data["summary"]["n_replicates"] == 30
    assert fake.calls == 2  # 3 pilot replicates locally, 27 in chunks of 20
    led = budget.load_ledger()
    b = [b for b in led["batches"] if b.get("sbc")]
    assert len(b) == 1 and b[0]["ended"] and b[0]["n_done"] == 2
    assert remote.sbc_committed(led) > 0


class BusyNeighbour(FakeBackend):
    """Another agent records a $10 batch on the shared ledger after the first call."""

    def map(self, fn, args):
        for res in super().map(fn, args):
            yield res
            if self.calls == 1:
                budget.record_batch({
                    "batch_id": "other", "measured_usd": 0, "reserved_usd": 0,
                    "actual_usd": 10.0, "billing_final": True,
                })  # fmt: skip


def test_others_spend_mid_batch_does_not_use_up_the_share(monkeypatch):
    # The cap is re-read per chunk: others' new spend moves it, SBC's share stays.
    monkeypatch.setattr(remote, "CHUNK", 1)
    fake = BusyNeighbour()
    data, _ = commands.run_exact(
        "synthetic", "product", 30, 7, target="modal", **TINY, log=lambda *_: None, backend=fake
    )
    assert fake.calls == 2 and data["summary"]["n_replicates"] == 30


def test_modal_path_refuses_past_the_share(monkeypatch):
    monkeypatch.setattr(commands, "PLATFORM_MARGIN", 1e9)  # an absurd projection
    with pytest.raises(commands.SbcError) as e:
        commands.run_exact(
            "synthetic", "product", 30, 6, target="modal", **TINY, log=lambda *_: None,
            backend=FakeBackend(),
        )  # fmt: skip
    assert e.value.code == "H_SBC_BUDGET"
    assert not [b for b in budget.load_ledger()["batches"] if b.get("sbc")]


def test_cap_for_is_others_plus_share():
    led = {"batches": [
        {"batch_id": "a", "measured_usd": 0, "reserved_usd": 0, "actual_usd": 20.0, "billing_final": True},
        {"batch_id": "b", "sbc": True, "measured_usd": 0, "reserved_usd": 0, "actual_usd": 3.0,
         "billing_final": True},
    ]}  # fmt: skip
    assert remote.cap_for(led) == pytest.approx(20.0 + remote.SBC_SHARE_USD)
    assert remote.cap_for(led, share=50.0) == pytest.approx(20.0 + remote.SBC_SHARE_USD)


def _brand_records(n: int, scale: float, seed: int = 0) -> list[dict]:
    """Fake brand records whose posterior sd is `scale` times the honest one."""
    rng = np.random.default_rng(seed)
    import _caliper_engine as eng

    recs = []
    for i in range(n):
        truth = float(rng.lognormal(0, 0.5))
        mean = truth + rng.normal(0, 0.3)
        draws = rng.normal(mean, 0.3 * scale, 99)
        rank = eng.sbc_ranks(np.array([truth]), draws[:, None], i)[0]
        row = {"truth": truth, "rank": int(rank), "mean": float(draws.mean()), "sd": float(draws.std()),
               "quantiles": []}  # fmt: skip
        recs.append({
            "status": "ok", "fit": {"converged": True},
            "task": {"business_model": "dtc", "profile": "typical", "variant": "sampled", "seed": i},
            "channels": [{"channel": "c", "spend": 1.0, "roi": row, "mroi": row}],
        })  # fmt: skip
    return recs


def test_brand_summary_sees_overconfidence():
    good = analysis.summarise_brand(_brand_records(300, 1.0))
    bad = analysis.summarise_brand(_brand_records(300, 0.4))
    g = next(x for x in good["groups"]["roi"] if x["group"] == "all")
    b = next(x for x in bad["groups"]["roi"] if x["group"] == "all")
    assert not good["exact_sbc"] and not g["flagged"]
    assert b["flagged"] and b["verdict"] == "too_narrow"
    assert b["coverage_90"]["observed"] < 0.6 < g["coverage_90"]["observed"]


def test_report_builds(tmp_path):
    data, _ = commands.run_exact("synthetic", "informative", 25, 3, **TINY, log=lambda *_: None)
    name = data["summary"]["name"]
    out = tmp_path / "bench"
    out.mkdir()
    (out / "plan.json").write_text(json.dumps({"exact": [name], "brand": None}))
    (out / "README.md").write_text(
        "# x\n\nprose\n\n<!-- tables:start -->\nold\n<!-- tables:end -->\n\nmore\n"
    )
    res = report.build(out)
    assert res["exact_runs"] == [name]
    text = (out / "README.md").read_text()
    assert "prose" in text and "more" in text and "old" not in text and "roi_m.1" in text
    assert (out / "results" / f"{name}.json").exists() and (out / f"{name}.png").exists()


@pytest.mark.parametrize("cmd", ["exact", "brand", "check", "report"])
def test_cli_help_renders(cmd):
    # Rich markup in help text (e.g. "[/x]") crashes --help; keep every command's help printable.
    from typer.testing import CliRunner

    from caliper.cli.main import app

    res = CliRunner().invoke(app, ["sbc", cmd, "--help"])
    assert res.exit_code == 0, res.output


def test_exact_quantities_skip_nonfinite_moments():
    reps = [
        {"truth": [1.0, -3.0], "ranks": [1, 2], "post_var": [0.1, v], "post_var_log": [0.2, None],
         "ess_bulk": [500.0, 500.0]}
        for v in (0.5, None, 0.7)
    ]  # fmt: skip
    q = analysis.exact_quantities(
        {"names": ["sigma", "log_joint"], "settings": {"n_post": 99}}, reps
    )
    assert q[1]["mean_post_var"] == pytest.approx(0.6)


def test_brand_projection_uses_modal_times_as_measured(monkeypatch):
    recs = [
        {
            "status": "ok",
            "task": {"profile": "typical"},
            "seconds": 10.0,
            "platform": "Darwin-arm64",
        },
        {
            "status": "ok",
            "task": {"profile": "typical"},
            "seconds": 20.0,
            "platform": "Linux-x86_64",
        },
        {"status": "ok", "task": {"profile": "small"}, "seconds": 2.0, "platform": "Linux-x86_64"},
    ]
    monkeypatch.setattr(commands, "brand_records", lambda *a: recs)
    seen = {}
    monkeypatch.setattr(remote, "dispatch", lambda fn, jobs, proj, *a, **k: seen.update(proj=proj))
    todo = [{"profile": "typical"}, {"profile": "small"}, {"profile": "hard"}]
    commands._brand_modal(todo, None, "", lambda *_: None, None)
    m = commands.PLATFORM_MARGIN
    assert seen["proj"] == [max(10.0 * m, 20.0), 2.0, max(10.0 * m, 20.0)]


def test_log_contraction_uses_replicates_that_have_it():
    rng = np.random.default_rng(0)
    truth = rng.lognormal(0, 1, 40)
    reps = [{"truth": [t], "ranks": [0], "post_var": [1e6], "post_var_log": [0.25] if i >= 10 else [None],
             "ess_bulk": [500.0]}
            for i, t in enumerate(truth)]  # fmt: skip
    for r in reps[:10]:
        del r["post_var_log"]
    q = analysis.exact_quantities({"names": ["roi_m.1"], "settings": {"n_post": 99}}, reps)[0]
    assert q["mean_post_var"] == pytest.approx(0.25)
    assert q["prior_var"] == pytest.approx(np.var(np.log(truth[10:]), ddof=1))


class _Echo:
    """A backend whose calls return at once."""

    @contextlib.contextmanager
    def session(self):
        yield "ap-echo"

    def map(self, fn, args):
        yield from (1.0 for _ in args)


def test_share_is_enforced_inside_the_reservation_lock(monkeypatch):
    # Another batch held $50 when SBC read the ledger, then released it. A cap computed
    # from that stale read would let SBC reserve far past its share; the in-lock limit
    # keeps SBC's own reservations within it.
    real = budget.load_ledger
    stale = {
        "batches": [
            {"batch_id": "big", "measured_usd": 0, "reserved_usd": 50.0, "actual_usd": None}
        ]
    }
    stale = {**real(), "batches": real()["batches"] + stale["batches"]}
    monkeypatch.setattr(budget, "load_ledger", lambda *a, **k: stale)
    seen = []
    orig = budget.reserve_chunk

    def spy(*a, **k):
        out = orig(*a, **k)
        seen.append(remote.sbc_committed(real()))
        return out

    monkeypatch.setattr(budget, "reserve_chunk", spy)
    remote.dispatch("exact_chunk", [{}] * 60, [1.0] * 60, lambda r: 1.0, note="t", log=lambda *_: None,
                    backend=_Echo())  # fmt: skip
    assert seen and max(seen) <= remote.SBC_SHARE_USD + 1e-9


def test_reserve_chunk_limit_reads_the_locked_ledger():
    budget.record_batch({"batch_id": "x", "sbc": True, "measured_usd": 0, "reserved_usd": 0,
                         "actual_usd": None})  # fmt: skip
    n, _ = budget.reserve_chunk("x", 0.0, 100, 1.0, lambda n: 0.0, budget.CAP_USD,
                                limit=lambda led: remote.cap_for(led, 3.0))  # fmt: skip
    assert n == 3


def test_inconclusive_ranks_are_left_out():
    # recorded flags win; without them (runs before D340) the recorded ESS decides
    reps = [
        {"truth": [1.0], "ranks": [5], "post_var": [1.0], "ess_bulk": [50.0], "conclusive": [True]},
        {
            "truth": [2.0],
            "ranks": [6],
            "post_var": [1.0],
            "ess_bulk": [500.0],
            "conclusive": [False],
        },
        {"truth": [3.0], "ranks": [7], "post_var": [1.0], "ess_bulk": [50.0]},
        {"truth": [4.0], "ranks": [8], "post_var": [1.0], "ess_bulk": [150.0]},
        {"truth": [5.0], "ranks": [9], "post_var": [1.0], "ess_bulk": [None]},
    ]
    run = {"names": ["sigma"], "settings": {"n_post": 99}}
    q = analysis.exact_quantities(run, reps)[0]
    assert q["ranks"] == [5, 8] and q["n_inconclusive"] == 3
    q = analysis.exact_quantities(run, reps, rule=False)[0]
    assert q["ranks"] == [5, 6, 7, 8, 9] and q["n_inconclusive"] == 0


def test_brand_intervals_are_clustered_by_world():
    # Ten copies of each channel add no information: the interval must not shrink.
    one = _brand_records(60, 1.0, seed=3)
    many = [{**r, "channels": r["channels"] * 10} for r in one]
    a = analysis.cluster_stats(
        [(r["task"], c) for r in one for c in r["channels"]], "roi", 99, seed=1
    )
    b = analysis.cluster_stats(
        [(r["task"], c) for r in many for c in r["channels"]], "roi", 99, seed=1
    )
    width = lambda s: s["coverage_90"]["high"] - s["coverage_90"]["low"]  # noqa: E731
    assert a["n_worlds"] == b["n_worlds"] == 60
    assert width(b) > 0.7 * width(a)
    assert abs(b["bias_z"] - a["bias_z"]) < 1e-6  # the cluster-robust z ignores copies


def test_off_model_variant_shares_its_worlds_cluster():
    t = {"business_model": "dtc", "profile": "typical", "seed": 500}
    assert analysis.cluster_key({**t, "variant": "sampled"}) == analysis.cluster_key(
        {**t, "variant": "off_model"}
    )
    assert analysis.cluster_key(t) != analysis.cluster_key({**t, "profile": "small"})


def _worlds(n: int, rank: int, truth: float = 1.0, mean: float = 1.0) -> list[tuple[dict, dict]]:
    return [
        ({"business_model": "dtc", "profile": "typical", "seed": i, "variant": "sampled"},
         {"roi": {"rank": rank, "truth": truth, "mean": mean, "sd": 0.1}})
        for i in range(n)
    ]  # fmt: skip


def test_zero_cluster_spread_is_never_a_pass():
    # every truth below every draw: 0% coverage with no spread at all must fail
    rows = [analysis.cluster_stats(_worlds(30, 0), "roi", 99, seed=1)]
    analysis._holm_brand(rows, 0.05)
    assert rows[0]["coverage_90"]["observed"] == 0.0
    assert rows[0]["flagged"] and rows[0]["verdict"] != "calibrated"
    # a test that can't be computed is inconclusive, not calibrated
    rows = [{**rows[0], "p_combined": float("nan")}]
    analysis._holm_brand(rows, 0.05)
    assert rows[0]["verdict"] == "inconclusive" and not rows[0]["flagged"]


def test_zero_spread_on_the_null_is_inconclusive():
    # no spread and a mean exactly on the null can't be tested: NaN, never p = 1
    x = np.array([0.25, 0.75] * 30)
    cid = np.repeat(np.arange(30), 2)
    assert np.isnan(analysis._cr_z(x, cid, 0.5))
    assert np.isinf(analysis._cr_z(np.full(60, 0.9), cid, 0.5))


def _fake_run(n: int, conclusive: bool) -> dict:
    rng = np.random.default_rng(0)
    names = ["sigma", "roi_m.1", "eta_m.1"]
    reps = [
        {"index": i, "status": "ok", "ranks": [int(x) for x in rng.integers(0, 100, 3)],
         "truth": [1.0, 2.0, 0.5], "post_mean": [1.0] * 3, "post_var": [0.1] * 3, "post_var_log": [0.1] * 3,
         "ess_bulk": [400.0] * 3, "rhat": [1.0] * 3, "divergences": 0, "seconds": 1.0, "n_gradients": 10,
         "conclusive": [conclusive] * 3}
        for i in range(n)
    ]  # fmt: skip
    return {"name": "fake", "design": {}, "design_label": "fake", "channels": ["c"], "prior_set": "product",
            "settings": {"n_post": 99, "sampler": {"chains": 4, "warmup": 1, "draws": 1}}, "seed": 1,
            "sbc_version": "t", "names": names, "replicates": reps}  # fmt: skip


def test_all_inconclusive_summarises_cleanly(tmp_path):
    s = analysis.summarise_exact(_fake_run(40, conclusive=False))
    assert {h["verdict"] for h in s["headline"]} == {"inconclusive"}
    assert all(h["band"] is None and not h["flagged"] for h in s["headline"])
    assert "inconclusive" in " ".join(s["summary"])
    report.exact_table(s)  # renders without ranks
    report._chart_exact(s, tmp_path / "x.png")


def test_each_quantity_gets_the_band_for_its_own_rank_count():
    run = _fake_run(60, conclusive=True)
    for r in run["replicates"][:5]:
        r["conclusive"] = [True, False, True]  # roi_m.1 keeps 55 ranks, sigma 60
    s = analysis.summarise_exact(run)
    by = {h["name"]: h for h in s["headline"]}
    assert by["sigma"]["band"]["n"] == 60 and by["roi_m.1"]["band"]["n"] == 55
    assert by["roi_m.1"]["n"] == 55 and by["roi_m.1"]["n_inconclusive"] == 5
