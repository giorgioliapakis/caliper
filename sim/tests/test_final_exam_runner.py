"""The final exam's isolation, oracle and crash recovery (bench/final-exam, D606, D611,
D612, D618), without Modal and without exam data.

- The product's entrypoint (`exam_product.py`) gets only a brand's inputs and runs in its
  own process, where the simulator, the generator and every evaluator module refuse to
  import; the evaluator's export carries nothing of the world.
- The decision problem is the evaluator's; a returned plan is checked against it; the
  best-on-grid search is tested against exhaustive search.
- The evaluator's own convergence check (rank-normalised split R-hat, bulk ESS).
- The runner, end to end through `cmd_run` on a fake backend, survives a crash at every
  kind of point (before a dispatch, after a dispatch, between writing a record and
  journaling it) and resumes to the same journal-consistent records; the lease keeps two
  runs apart; the head-to-head assembly is idempotent; records bound to another run,
  world or stage are refused.

Only dev seeds (< 2^31) are built here."""

from __future__ import annotations

import base64
import contextlib
import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

FE = Path(__file__).resolve().parents[2] / "bench" / "final-exam"


def _load(name: str):
    if str(FE) not in sys.path:
        sys.path.insert(0, str(FE))
    if name in sys.modules and getattr(sys.modules[name], "__file__", "").startswith(str(FE)):
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, FE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def exam():
    return _load("exam")


@pytest.fixture(scope="module")
def ew():
    return _load("exam_worlds")


@pytest.fixture(scope="module")
def xw():
    return _load("exam_world")


@pytest.fixture(scope="module")
def xd():
    return _load("exam_decision")


@pytest.fixture(scope="module")
def diag():
    return _load("exam_diag")


def _product(job: dict | None = None, code: str | None = None) -> subprocess.CompletedProcess:
    """`exam_product.py` in its own process (the job on stdin), or `code` run after the
    product's import block."""
    if code is not None:
        prog = f"import exam_product; exam_product.block_imports()\n{code}"
        return subprocess.run([sys.executable, "-c", prog], cwd=FE, capture_output=True,
                              text=True, timeout=300)  # fmt: skip
    return subprocess.run([sys.executable, str(FE / "exam_product.py")], cwd=FE,
                          input=json.dumps(job), capture_output=True, text=True, timeout=600)  # fmt: skip


# --- the product's isolation (D606) ----------------------------------------------------------------


@pytest.mark.parametrize(
    "module", ["caliper_sim", "caliper_sim.worlds", "extgen", "exam_world", "exam_worlds",
               "exam_score", "exam_decision", "exam"],
)  # fmt: skip
def test_the_product_process_cant_import_the_simulator_or_the_evaluator(module):
    r = _product(code=f"import {module}")
    assert r.returncode != 0 and "not available to the product" in r.stderr


def test_the_product_process_still_has_the_product():
    r = _product(code="import caliper.data.validate, caliper.engines.checks, caliper.voi; print('ok')")
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr


def test_a_job_with_anything_but_a_brands_inputs_is_refused():
    xp = _load("exam_product")
    base = {"stage": "fit", "files_b64": "", "shipped": {}, "sampler_seed": 1}
    assert xp.check_job(base) == "fit"
    for extra in ("world", "seed", "key", "truth", "null_channel", "meta", "roles"):
        with pytest.raises(ValueError, match="may not see"):
            xp.check_job({**base, extra: 1})
    r = _product({**base, "world": {"seed": 7}})
    assert json.loads(r.stdout)["status"] == "job_refused"


def _dev_entry(ew, w):
    return {"key": w.key, "world": w.to_dict(), "roles": ew.roles(w, w.shape()), "sampler_seed": 5}


SHIPPED = {
    "fit": {"promo_control": True, "geo_scale": None, "max_lag_weeks": 8,
            "knot_spacing_weeks": 4, "sampler": {"chains": 4, "warmup": 1000, "draws": 1000}},
    "replan": {},
    "trust": {},
}  # fmt: skip


def test_the_export_carries_nothing_of_the_world(ew, xw):
    xp = _load("exam_product")
    w = ew.ExamWorld("core", "caliper-sim", "plg", "typical", "on_model", None, 0, seed=4101)
    rec = xw.run_stage("export", _dev_entry(ew, w), SHIPPED)
    assert rec["status"] == "ok", rec.get("error")
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        xp.unpack(rec["inputs"]["files_b64"], Path(tmp))
        names = sorted(p.name for p in Path(tmp).iterdir())
        text = (Path(tmp) / "dataset.yaml").read_text()
    assert "dataset.yaml" in names and "kpi_daily.parquet" in names
    for leak in (str(w.seed), w.key, "Simulated", "simulat", "world", "caliper-sim"):
        assert leak not in text
    assert set(rec["inputs"]) == {"files_b64", "plan", "problem"}
    # the product's job from it: a brand's inputs only
    exam = _load("exam")
    job = json.loads(exam.product_job("fit", _dev_entry(ew, w), rec, SHIPPED))
    assert set(job) <= xp.ALLOWED_JOB_KEYS["fit"] and "sampler_seed" not in job
    assert job["problem"]["kind"] == "scale_to_target"
    assert rec["inputs_digest"] and xw.pack.__doc__  # packed deterministically
    again = xw.run_stage("export", _dev_entry(ew, w), SHIPPED)
    assert again["inputs_digest"] == rec["inputs_digest"]


def test_the_product_refuses_one_region_in_its_own_process(ew, xw):
    w = ew.ExamWorld("stress", "caliper-sim", "dtc", "typical", "sampled", "one_region", 0,
                     seed=4102)  # fmt: skip
    rec = xw.run_stage("export", _dev_entry(ew, w), SHIPPED)
    exam = _load("exam")
    job = exam.with_sampler_seed((exam.product_job("fit", _dev_entry(ew, w), rec, SHIPPED),), 7)
    r = _product(json.loads(job[0]))
    out = json.loads(r.stdout)
    assert out["status"] == "fit_refused" and "one geo" in out["reason"]
    assert not {"truth", "world", "seed", "key", "null_channel"} & set(out)


def test_the_plan_lines_up_with_the_fitted_weeks(ew, xw):
    xp = _load("exam_product")
    from datetime import timedelta

    for w in (
        ew.ExamWorld("core", "caliper-sim", "dtc", "typical", "on_model", None, 0, seed=4103),
        ew.ExamWorld("offsim", "pmx", "pmx", "-", "-", None, 0, seed=4104),
    ):
        rec = xw.run_stage("export", _dev_entry(ew, w), SHIPPED)
        ds = xp.load(rec["inputs"]["files_b64"])
        _spec, wk = xp.spec_for(ds, SHIPPED, 1)
        after = wk.dates[-1] + timedelta(days=7)
        plan, gap = xp.plan_array(rec["inputs"]["plan"], list(ds.geos), list(ds.channels), after)
        assert gap >= 0 and plan.shape[2] == gap + len(rec["inputs"]["plan"]["spend"][0][0])
        days = xw.fitted_days(rec["meta"], {"window": {"first": wk.dates[0].isoformat(),
                                                        "weeks": len(wk.dates)}})  # fmt: skip
        assert days is not None and (days[1] - days[0]) == 7 * len(wk.dates)
        assert days[1] + 7 * gap == rec["meta"]["plan_first_day"]


# --- the stress and off-simulator worlds as the product reads them (D631) -------------------------


def _pair_locked(ew, xw, w, pair) -> bool:
    """Whether the pair is in lockstep in the evaluator's export of `w` as the product
    reads it (its validator and loader, `exam_product.load`), by the sealed lockstep check
    the product refuses with (`checks.channel_lockstep`, D310). Not the product's answer:
    F1 also accepts answering the other channels while claiming nothing for the pair."""
    from caliper.engines import checks

    xp = _load("exam_product")
    rec = xw.run_stage("export", _dev_entry(ew, w), SHIPPED)
    assert rec["status"] == "ok", rec.get("error")
    found = checks.channel_lockstep(xp.load(rec["inputs"]["files_b64"]), list(pair))
    return len(found) == 1 and found[0].refuse


def test_exact_lockstep_leaves_out_halo_targets_so_the_data_is_in_lockstep(ew, xw):
    """D628's world (saas, `gs-hold2-*`, a dev seed): its two biggest geo channels were
    generic_search and brand_search, a halo target, whose spend the simulator multiplies by
    the queries awareness media create after the spend policy is applied, so the pair wasn't in
    lockstep in the data, the product rightly answered and F1 failed. The pair leaves out
    halo targets now, the manifest's pair is the one locked, and it is in lockstep in the
    data by the product's own check (D310)."""
    w = ew.ExamWorld("stress", "caliper-sim", "saas", "typical", "sampled", "lockstep_exact", 0,
                     seed=2102535700)  # fmt: skip
    base = w.lab_task().config()
    targets = {h.target for h in base.halos}
    biggest = [c.channel_id for c in ew.trust_bench()._geo_channels(base)[:2]]
    assert "brand_search" in targets and "brand_search" in biggest
    pair = w.lockstep_pair()
    assert len(pair) == 2 and not set(pair) & targets
    locked = [x for x in w.config().correlations if x.rho == 1.0]
    assert len(locked) == 1 and set(locked[0].channels) == set(pair)
    assert _pair_locked(ew, xw, w, pair)


@pytest.mark.parametrize(
    ("bm", "seed"), [("omnichannel", 1764238604), ("saas", 1880296698), ("saas", 1764238604)]
)
def test_exact_lockstep_finds_a_pair_when_a_halo_target_is_one_of_two_geo_channels(
    ew, xw, bm, seed
):
    """Two geo channels spending from the first day, one a halo target (dev seeds Codex
    found, review round 1): the pair continues past the geo channels instead of coming up
    one short (which raised inside the draw), and the data is in lockstep."""
    w = ew.ExamWorld("stress", "caliper-sim", bm, "typical", "sampled", "lockstep_exact", 0,
                     seed=seed)  # fmt: skip
    base = w.lab_task().config()
    targets = {h.target for h in base.halos}
    pair = w.lockstep_pair()
    assert len(pair) == 2 and not set(pair) & targets
    assert ew.eligible(w, w.shape())
    assert _pair_locked(ew, xw, w, pair)


def test_a_world_with_one_geo_channel_draws_every_stress_case(ew, xw):
    """D629's world (omnichannel, salt `caliper-calib-hold/v1`, slot 0, first draw; a dev
    seed): one geo channel spending from the first day, so the stress builder's lockstep
    pair raised inside `trust.stress`. The pair now takes the next channel (a national one
    spending from the first day), every case draws, and exact lockstep is in lockstep in
    the data."""
    seed = 607442106
    for case in (*ew.ANSWERABLE_CASES, *ew.IMPOSSIBLE_CASES):
        w = ew.ExamWorld("stress", "caliper-sim", "omnichannel", "typical", "sampled", case, 0,
                         seed=seed)  # fmt: skip
        assert ew.eligible(w, w.shape())
        assert w.world_hash()
    w = ew.ExamWorld("stress", "caliper-sim", "omnichannel", "typical", "sampled",
                     "lockstep_exact", 0, seed=seed)  # fmt: skip
    assert w.lockstep_pair() == ["paid_social", "linear_tv"]
    assert _pair_locked(ew, xw, w, w.lockstep_pair())


def test_a_media_table_dark_at_the_end_still_reaches_complete_end(ew, xw):
    """A `pmx` world whose every channel is dark for the history's last weeks (`gs-hold-*`'s
    `pmx` 4, a dev seed) exported no media rows for them, so the media table stopped three
    weeks before `complete.end`: a late media pull to the product, which refused it
    (E_DATA_COMPLETE_BEYOND_DATA, D627), an F2 failure on an answerable world. The export
    sends those weeks' zero-spend rows now and the product reads it; a world with spend in
    its last week exports no zero rows (its media table is as before)."""
    import tempfile
    from datetime import timedelta

    import pyarrow.parquet as pq

    xp = _load("exam_product")
    ext = _load("extgen")
    for seed, dark in ((242604967, True), (4104, False)):
        wd = ext.build("pmx", seed)
        last = np.asarray(wd.spend)[:, :, wd.n_hist - 1].sum()
        assert (last == 0) == dark
        w = ew.ExamWorld("offsim", "pmx", "pmx", "-", "-", None, 0, seed=seed)
        rec = xw.run_stage("export", _dev_entry(ew, w), SHIPPED)
        assert xp.load(rec["inputs"]["files_b64"]) is not None
        with tempfile.TemporaryDirectory() as tmp:
            xp.unpack(rec["inputs"]["files_b64"], Path(tmp))
            media = pq.read_table(Path(tmp) / "media_daily.parquet").to_pandas()
        zero = media[media["spend"] <= 0]
        assert media["date"].max() == ext.START + timedelta(days=7 * wd.n_hist - 1)
        if dark:
            assert len(zero) and zero["date"].min() > media[media["spend"] > 0]["date"].max()
        else:
            assert zero.empty


# --- the decision (D612) ---------------------------------------------------------------------------


def test_a_returned_plan_is_checked_against_the_evaluators_decision(xd):
    pb = xd.problem(["a", "b", "c"], [100.0, 50.0, 0.0])
    assert pb["adjustable"] == ["a", "b"]  # c's plan spends nothing
    g = pb["grid"]
    up, down = next(x for x in g if x > 1), max(x for x in g if x < 1)
    assert xd.validate(pb, {"a": 1.0, "b": 1.0})[0] == pb["status_quo"]
    ok, why = xd.validate(pb, {"a": down, "b": 1.0})
    assert ok is not None and why is None
    assert "over the budget" in xd.validate(pb, {"a": up, "b": 1.0})[1]
    assert "isn't on the grid" in xd.validate(pb, {"a": 1.01})[1]
    assert "isn't allowed" in xd.validate(pb, {"c": down})[1]
    assert "outside the decision" in xd.validate(pb, {"z": 1.0})[1]
    assert xd.validate(pb, None) == (None, "no plan")
    big = xd.problem(["a", "b"], [100.0, 100.0], cap_monthly=1e6)
    assert big["kind"] == "scale_to_target" and big["grid"][-1] > 1.5


def test_the_best_on_grid_search_matches_exhaustive_search(xd):
    """Separable, marketplace (demand x supply) and halo profits on small grids: the
    registered search finds the exhaustive optimum on most and at least 90% of it on all."""
    rng = np.random.default_rng(0)
    worst, exact, n = 1.0, 0, 60
    for t in range(n):
        m = int(rng.integers(2, 5))
        ps = rng.uniform(1, 3, m)
        pb = xd.problem([f"c{j}" for j in range(m)], list(ps))
        g = np.array(pb["grid"])
        a, s, kind = rng.uniform(0.5, 3, m), rng.uniform(0.3, 1.5, m), t % 3

        def rev(x, a=a, s=s, kind=kind, m=m, ps=ps):
            if kind == 0:
                return (a * ps * (1 - np.exp(-x / (s * ps)))).sum()
            if kind == 1:
                return 3 * np.sqrt(x[: m // 2 + 1].sum() * max(x[m // 2 + 1 :].sum(), 1e-9)) * a[0]
            return (a * np.sqrt(x)).sum() + 0.8 * np.sqrt(x[0] * x[-1])

        def f(mults, rev=rev, ps=ps):
            x = np.array(mults) * ps
            return (rev(x) - rev(ps)) - (x.sum() - ps.sum())

        best = max(
            [f([g[i] for i in c]) for c in itertools.product(range(len(g)), repeat=m)
             if xd.feasible(pb, list(c))] + [0.0]
        )  # fmt: skip
        got = xd.best_on_grid(pb, f)
        assert got["evaluations"] <= xd.MAX_EVALUATIONS
        assert xd.feasible(pb, got["choice"])
        if best > 1e-9:
            worst = min(worst, got["profit"] / best)
            exact += got["profit"] >= best - 1e-9
        else:
            exact += 1
    assert worst >= 0.9 and exact >= 0.85 * n, (worst, exact)


def test_the_products_plan_is_a_start_of_the_search(xd):
    pb = xd.problem(["a", "b"], [1.0, 1.0])
    g = pb["grid"]
    target = [0, len(g) - 1]  # a far corner only a start reaches cheaply

    def f(m):
        return 10.0 if [g.index(x) for x in m] == target else 0.0

    assert xd.best_on_grid(pb, f, starts=[target], max_evaluations=1)["profit"] in (0.0, 10.0)
    assert xd.best_on_grid(pb, f, starts=[target])["profit"] == (
        10.0 if xd.feasible(pb, target) else 0.0
    )


# --- the evaluator's convergence check (D611) ------------------------------------------------------


def test_rhat_and_ess_from_draws(diag):
    rng = np.random.default_rng(1)
    iid = rng.normal(size=(4, 1000, 2))
    d = diag.diagnose(iid)
    assert d["rhat_max"] < 1.01 and d["ess_bulk_min"] > 2500
    ar = np.zeros((4, 1000))
    for c in range(4):
        for i in range(1, 1000):
            ar[c, i] = 0.9 * ar[c, i - 1] + rng.normal()
    e = diag.ess_bulk(ar)
    assert 120 < e < 400  # theory: 4000 (1 - 0.9) / (1 + 0.9) = 210
    stuck = iid.copy()
    stuck[0] += 3.0  # one chain elsewhere
    assert diag.diagnose(stuck)["rhat_max"] > 1.1
    assert diag.diagnose(np.zeros((1, 10, 1)))["rhat_max"] is None
    # identical draws (a stuck sampler, or made-up draws) are unassessable, not converged
    flat = diag.diagnose(np.ones((4, 1000, 3)))
    assert flat["rhat_max"] is None and flat["ess_bulk_min"] is None and "constant" in flat["why"]
    one = iid.copy()
    one[:, :, 1] = 2.5
    assert diag.diagnose(one)["rhat_max"] is None


def test_draws_that_arent_the_claims_are_unassessable(exam, tmp_path, monkeypatch):
    monkeypatch.setattr(exam, "ROOT", tmp_path)
    monkeypatch.setattr(exam, "HERE", tmp_path / "bench" / "final-exam")
    a = exam.Attempt(1)
    x = np.random.default_rng(0).normal(size=(4, 500, 2)).astype(np.float32)
    d = {"shape": [4, 500, 2], "channels": ["a", "b"],
         "roi_b64": base64.b64encode(x.tobytes()).decode()}  # fmt: skip
    ok = exam._fit_post(a, "k1", {"status": "ok", "draws": dict(d),
                                  "claims": [{"channel": "a"}, {"channel": "b"}]})  # fmt: skip
    assert ok["fit"]["evaluator_diagnostics"]["rhat_max"] is not None
    other = exam._fit_post(a, "k2", {"status": "ok", "draws": dict(d),
                                     "claims": [{"channel": "a"}, {"channel": "c"}]})  # fmt: skip
    assert other["fit"]["evaluator_diagnostics"]["rhat_max"] is None


# --- the runner end to end, with crashes (D618) ----------------------------------------------------


class Crash(BaseException):
    """A crash of the driver (not an outcome the driver handles)."""


class _Call:
    def __init__(self, res, cid, status=1):
        self.res, self.object_id, self.status = res, cid, status

    def get(self, timeout=None):  # noqa: ARG002
        if isinstance(self.res, BaseException):
            raise self.res
        return self.res

    def get_call_graph(self):
        """Modal's call graph: one input, ended (status 1) unless pending (0) or unknown."""
        if self.status is None:
            raise RuntimeError("no call graph")
        return [SimpleNamespace(function_call_id=self.object_id, status=self.status, children=[])]


def _builds():
    return {
        r: {"role": r, "tag": f"t-{r}", "tag_object": f"o-{r}", "commit": f"c-{r}", "tree": "x"}
        for r in ("evaluator", "product")
    }


class FakeBackend:
    """The exam's two functions, answering at once; crashes on request. The product's
    records go the real way (D634): the sealed wrapper's `offload` into a fake Dict, the
    call returning only the reference, `fetch_output` reading it back. `fail` makes given
    tries raise (key: (stage, n-th call of that stage), value: (exception, graph status))."""

    crash: dict = {}
    calls: dict = {}
    store: dict = {}
    fail: dict = {}

    def __init__(self, a) -> None:  # noqa: ARG002
        b = _builds()
        self.evaluator_build, self.product_build = b["evaluator"], b["product"]
        self.app = SimpleNamespace(app_id="ap-test")
        self.evaluator = SimpleNamespace(spawn=lambda *x: self._spawn("evaluator", x))
        self.product = SimpleNamespace(spawn=lambda *x: self._spawn("product", x))
        self.from_id = lambda cid: FakeBackend.calls[cid]
        self.fetch_output = lambda ref: FakeBackend.store.get(ref["key"])

    @contextlib.contextmanager
    def session(self):
        yield self

    def _spawn(self, role, args):
        stage = args[0] if role == "evaluator" else json.loads(args[0])["stage"]
        n = FakeBackend.crash.get("spawned", 0) + 1
        FakeBackend.crash["spawned"] = n
        if FakeBackend.crash.get("spawn") == n:
            raise Crash(f"crash before dispatching call {n}")
        res = _answer(stage, args)
        res["image"] = {**_builds()[role], "modal_image_id": f"im-{role}"}  # the real image
        cid = f"fc-{n}"
        if role == "product":
            res = _load("exam_modal").offload(res, cid, FakeBackend.store.__setitem__)
        seen = FakeBackend.crash.setdefault("by_stage", {})
        seen[stage] = seen.get(stage, 0) + 1
        status = 1
        if (stage, seen[stage]) in FakeBackend.fail:
            res, status = FakeBackend.fail[(stage, seen[stage])]
        call = _Call(res, cid, status)
        FakeBackend.calls[cid] = call
        return call


def _answer(stage, args):
    if stage == "export":
        return {"status": "ok", "inputs": {"files_b64": "Zm9v", "plan": None, "problem": None},
                "meta": {"exported_start": "2024-01-01", "n_days": 700}}  # fmt: skip
    if stage == "fit":
        x = np.random.default_rng(0).normal(size=(4, 50, 2)).astype(np.float32)
        return {"status": "ok", "claims": [{"channel": "a", "median": 1.0},
                                           {"channel": "b", "median": 2.0}], "fit": {},
                "draws": {"shape": [4, 50, 2], "channels": ["a", "b"],
                          "roi_b64": base64.b64encode(x.tobytes()).decode()}}  # fmt: skip
    if stage == "truth":
        return {"status": "ok", "truth": {"evaluator": {"channels": {}}}}
    if stage == "trust":
        return {"status": "ok", "claims": []}
    if stage == "h2h_prep":
        return {"status": "ok", "truth": {}, "spec_caliper": "{}", "data_npz_b64": "",
                "spec_reference": "{}", "pymc_config": {}}  # fmt: skip
    if stage == "h2h_caliper":
        return {"status": "ok", "roi_mean": {"a": 1.0}}
    raise AssertionError(stage)


@pytest.fixture
def runner(exam, ew, tmp_path, monkeypatch):
    """A drawn attempt of four worlds on a fake backend: `go(resume)` runs `cmd_run`."""
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(tmp_path / "spend.json"))
    monkeypatch.setattr(exam, "ROOT", tmp_path)
    monkeypatch.setattr(exam, "HERE", tmp_path / "bench" / "final-exam")
    a = exam.Attempt(1)
    a.dir.mkdir(parents=True)
    a.pin.write_text('{"pin": 1, "shipped": {"fit": {}}}\n')
    shape = {"n_geos": 4, "n_weeks": 104, "n_channels": 3}
    ws = [
        ew.ExamWorld("core", "caliper-sim", "dtc", "typical", "sampled", None, 0, seed=1),
        ew.ExamWorld("core", "caliper-sim", "qsr", "typical", "sampled", None, 1, seed=2),
        ew.ExamWorld("offsim", "pmx", "pmx", "-", "-", None, 0, seed=3),
        ew.ExamWorld("stress", "caliper-sim", "dtc", "typical", "sampled", "two_regions", 0,
                     seed=4),
    ]  # fmt: skip
    body = {"manifest_hash": "m" * 64, "unfilled": [],
            "worlds": [{**w.to_dict(), "key": w.key, "roles": ew.roles(w, shape),
                        "sampler_seed": 9} for w in ws]}  # fmt: skip
    pin = json.loads(a.pin.read_text())
    ph = exam.pin_hash(a)
    units = {u: {"usd_per_call": 0.001} for u in exam.counts()}
    monkeypatch.setattr(exam, "projection", lambda led, body=None, shipped=None: {
        "unmeasured": [], "expected_usd": 0.1, "hold_usd": 0.1, "rows": units})  # fmt: skip
    monkeypatch.setattr(exam, "preflight", lambda flag, resume, remote=True: (a, body, pin, ph))
    monkeypatch.setattr(exam, "check_pin", lambda a: [])
    monkeypatch.setattr(exam, "run_reference", lambda a, eng, remote=True: None)
    monkeypatch.setattr(exam, "BACKEND", FakeBackend)
    FakeBackend.crash, FakeBackend.calls, FakeBackend.store, FakeBackend.fail = {}, {}, {}, {}
    from caliper_sim.lab.sealed import UNSEAL_ENV

    monkeypatch.setenv(UNSEAL_ENV, "test")

    def go(resume=False):
        args = SimpleNamespace(i_am_running_the_final_exam=True, resume=resume, local=True,
                               finish=False)  # fmt: skip
        exam.cmd_run(args)

    return SimpleNamespace(a=a, body=body, ph=ph, go=go)


def _consistent(exam, r):
    js = exam.Journal(r.a.journal, r.ph).entries()
    run = json.loads(r.a.run.read_text())
    lock = json.loads(r.a.lock.read_text())
    assert exam.check_records(r.a, r.body, js, lock, r.ph, run) == []
    finals = [(e["stage"], e["key"]) for e in js if e.get("event") == "result" and e.get("final")]
    assert len(finals) == len(set(finals))
    for w in r.body["worlds"]:
        for st in ("fit", "truth"):
            assert exam.record_path(r.a, st, w["key"]).exists()
    return js


def test_a_clean_run_locks_with_consistent_records(exam, runner):
    runner.go()
    js = _consistent(exam, runner)
    fit = json.loads(exam.record_path(runner.a, "fit", runner.body["worlds"][0]["key"]).read_text())
    assert fit["fit"]["evaluator_diagnostics"]["rhat_max"] is not None and "draws" not in fit
    assert fit["image"]["role"] == "product" and fit["run_id"] == js[0]["run_id"]


def test_a_stopped_reference_phase_leaves_the_run_resumable(exam, runner, monkeypatch):
    """D654: attempt 4 locked itself when its Meridian phase stopped, so its head-to-head
    never ran and couldn't be resumed. A stopped phase now leaves the run unlocked, with
    its reason journaled; `--resume` continues it and only `--finish` locks it short."""

    def stop(a, eng, remote=True):  # noqa: ARG001
        if eng == "meridian":
            raise exam.Refusal("the meridian phase stopped at the lab's or the exam's cap (exit 3)")

    monkeypatch.setattr(exam, "run_reference", stop)
    runner.go()
    assert not runner.a.lock.exists()
    js = exam.Journal(runner.a.journal, runner.ph).entries()
    st = [e for e in js if e["event"] == "phase_stopped"]
    assert [(e["stage"], e["stopped"]) for e in st] == [("h2h_meridian", "cap")]
    assert "cap" in st[0]["reason"]
    monkeypatch.setattr(exam, "run_reference", lambda a, eng, remote=True: None)
    runner.go(resume=True)
    _consistent(exam, runner)
    assert json.loads(runner.a.lock.read_text())["funding_stop"] is False


def test_finish_locks_a_stopped_run_as_a_funding_stop(exam, runner, monkeypatch):
    def stop(a, eng, remote=True):  # noqa: ARG001
        raise exam.Refusal(f"the {eng} phase stopped (exit 1; its output above)")

    monkeypatch.setattr(exam, "run_reference", stop)
    runner.go()
    assert not runner.a.lock.exists()
    exam.cmd_run(SimpleNamespace(i_am_running_the_final_exam=True, resume=True, local=True,
                                 finish=True))  # fmt: skip
    assert json.loads(runner.a.lock.read_text())["funding_stop"] is True


def test_a_refused_phase_reservation_stops_and_refunds_only_what_it_took(exam, runner, monkeypatch):
    """D654 (review): a phase whose reservation is refused gives the hold back only what it
    took from it (refunding the whole ask inflated the hold), is journaled as a stop, and
    `--finish` can still lock the run."""
    from caliper_sim.lab import budget

    real = exam._reserve_phase
    seen = {}

    def refuse(entry, want, cap, limit):
        if "trust" in entry["note"]:
            with budget.locked() as led:
                seen["hold"] = next(b["reserved_usd"] for b in led["batches"]
                                    if b["batch_id"].startswith("exam1_hold"))  # fmt: skip
            raise budget.BudgetError("no room")
        return real(entry, want, cap, limit)

    real_release, moves = exam.release_hold, []

    def release(batch, usd):
        if usd > 0:  # a drained hold: less left than any phase asks for
            with budget.locked() as led:
                next(b for b in led["batches"] if b["batch_id"] == batch)["reserved_usd"] = 1e-4
        moved = real_release(batch, usd)
        moves.append((usd, moved))
        return moved

    monkeypatch.setattr(exam, "release_hold", release)
    monkeypatch.setattr(exam, "_reserve_phase", refuse)
    runner.go()
    assert not runner.a.lock.exists()
    # the refused phase gave back exactly what its release took (not its whole ask)
    i = next(i for i, (usd, _) in enumerate(moves) if usd < 0)
    assert moves[i - 1][1] < moves[i - 1][0]  # the release took less than the ask
    assert moves[i][0] == pytest.approx(-moves[i - 1][1]) and seen["hold"] >= 0
    js = exam.Journal(runner.a.journal, runner.ph).entries()
    st = [e for e in js if e["event"] == "phase_stopped"]
    assert [(e["stage"], e["stopped"]) for e in st] == [("trust", "cap")]
    exam.cmd_run(SimpleNamespace(i_am_running_the_final_exam=True, resume=True, local=True,
                                 finish=True))  # fmt: skip
    assert json.loads(runner.a.lock.read_text())["funding_stop"] is True


def test_the_hold_refund_never_exceeds_what_was_released(exam, tmp_path, monkeypatch):
    from caliper_sim.lab import budget

    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(tmp_path / "spend.json"))
    with budget.locked() as led:
        led["batches"].append({"batch_id": "h", "reserved_usd": 1.0, "measured_usd": 0.0})
    moved = exam.release_hold("h", 5.0)
    assert moved == pytest.approx(1.0)
    exam.release_hold("h", -moved)
    with budget.locked() as led:
        assert led["batches"][-1]["reserved_usd"] == pytest.approx(1.0)


@pytest.mark.parametrize("n", [1, 3, 6, 9, 14])
def test_a_crash_before_a_dispatch_resumes_to_the_same_records(exam, runner, n):
    FakeBackend.crash = {"spawn": n}
    with pytest.raises(Crash):
        runner.go()
    assert not runner.a.lock.exists() and not (runner.a.dir / "LEASE").exists()
    FakeBackend.crash["spawn"] = None
    runner.go(resume=True)
    js = _consistent(exam, runner)
    assert any(e["event"] == "resume" for e in js)


@pytest.mark.parametrize("n", [2, 5, 11])
def test_a_crash_between_writing_a_record_and_journaling_it_quarantines_it(
    exam, runner, monkeypatch, n
):
    real = exam._result
    seen = {"n": 0}

    def flaky(jn, phase, key, att, status, final, rec, path, **kw):
        if final:
            seen["n"] += 1
            if seen["n"] == n:
                raise Crash("crash after the write")
        return real(jn, phase, key, att, status, final, rec, path, **kw)

    monkeypatch.setattr(exam, "_result", flaky)
    with pytest.raises(Crash):
        runner.go()
    monkeypatch.setattr(exam, "_result", real)
    runner.go(resume=True)
    js = _consistent(exam, runner)
    q = [e for e in js if e["event"] == "quarantine"]
    assert len(q) == 1 and (exam.ROOT / q[0]["to"]).exists()


def test_a_crash_after_a_dispatch_collects_the_call_on_resume(exam, runner, monkeypatch):
    real = exam._get
    seen = {"n": 0}

    def lost(call, timeout):
        seen["n"] += 1
        if seen["n"] == 4:
            raise Crash("crash while waiting")
        return real(call, timeout)

    monkeypatch.setattr(exam, "_get", lost)
    with pytest.raises(Crash):
        runner.go()
    monkeypatch.setattr(exam, "_get", real)
    runner.go(resume=True)
    js = _consistent(exam, runner)
    dispatched = [(e["stage"], e["key"]) for e in js if e["event"] == "dispatch"]
    assert len(dispatched) == len(set(dispatched))  # collected by id, never dispatched again


def test_every_product_record_reaches_the_evaluator_through_its_reference(exam, runner):
    """D634: no product call returns its record. Each returns the sealed wrapper's
    reference (well under Modal's 8 KiB inline limit for a spawned call); the driver
    fetches the record, checks it, and the fit's draws reach the evaluator's own
    convergence check."""
    runner.go()
    js = _consistent(exam, runner)
    product = [e for e in js if e.get("event") == "dispatch" and e["stage"] in exam.PRODUCT_STAGES]
    assert product
    for e in product:
        returned = FakeBackend.calls[e["call_id"]].res
        assert set(returned) == {"offloaded"} and returned["offloaded"]["key"] == e["call_id"]
    for w in runner.body["worlds"]:
        fit = json.loads(exam.record_path(runner.a, "fit", w["key"]).read_text())
        assert fit["fit"]["evaluator_diagnostics"]["rhat_max"] is not None
        assert fit["image"]["role"] == "product"


def test_a_broken_try_is_journaled_with_its_error_and_charged_its_own_time(exam, runner):
    """D634: every broken try's journal entry says what went wrong (type and message), and
    a failed call is charged its wall time when Modal reports it ended, the full hour only
    when it may still be running. Attempt 3 journaled no error and charged its fits, which
    ended within two minutes, an hour each."""
    from caliper_sim.lab import budget

    dns = OSError("Cannot connect to host x.r2.cloudflarestorage.com:443 ssl:default "
                  "[Temporary failure in name resolution]")  # fmt: skip
    lost = {"offloaded": {"dict": "d", "key": "fc-3", "sha256": "0" * 64, "bytes": 1}}
    FakeBackend.fail = {
        ("fit", 1): (dns, 1),  # raised, and Modal says the call ended
        ("fit", 2): (RuntimeError("the client lost the call"), 0),  # still pending
        ("fit", 3): (lost, 1),  # returned a reference to nothing
    }
    runner.go()
    js = _consistent(exam, runner)
    broken = [e for e in js if e.get("event") == "result" and e["stage"] == "fit"
              and not e["final"]]  # fmt: skip
    assert [e["status"] for e in broken] == ["infra", "infra", "infra"]
    first, second, third = broken
    assert first["error"].startswith("builtins.OSError: Cannot connect to host")
    assert "name resolution" in first["error"]
    assert 0 <= first["charged_s"] < 60  # its own time, not the hour
    assert second["error"] == "builtins.RuntimeError: the client lost the call"
    assert second["charged_s"] == exam.TIMEOUT_S  # it may still be running
    assert "OutputLostError" in third["error"] and "fc-3" in third["error"]
    assert 0 <= third["charged_s"] < 60  # it returned, so it ended
    finals = {e["key"]: e for e in js if e.get("event") == "result" and e["stage"] == "fit"
              and e["final"]}  # fmt: skip
    assert len(finals) == 4 and all(e["status"] == "ok" and "error" not in e
                                    for e in finals.values())  # fmt: skip
    led = budget.load_ledger()
    fit = next(b for b in led["batches"] if "_fit_" in b["batch_id"])
    charged = sum(e["charged_s"] for e in js if e.get("event") == "result" and e["stage"] == "fit")
    assert fit["container_seconds"] == pytest.approx(charged, abs=0.5)
    assert exam.TIMEOUT_S <= fit["container_seconds"] < exam.TIMEOUT_S + 120


def test_a_failed_call_collected_after_a_restart_is_charged_the_hour(exam, runner, monkeypatch):
    """Codex review (D634): the time a call is charged is measured on this process's
    monotonic clock from its allocation. A call an earlier process dispatched has no
    such start here (a wall clock could have moved), so it is charged the full hour even
    when Modal reports it ended."""
    FakeBackend.fail = {("fit", 1): (OSError("no DNS"), 1)}
    real = exam._get

    def lost(call, timeout):
        if isinstance(call.res, OSError) and not FakeBackend.crash.get("crashed"):
            FakeBackend.crash["crashed"] = True
            raise Crash("crash while waiting on the failing fit")
        return real(call, timeout)

    monkeypatch.setattr(exam, "_get", lost)
    with pytest.raises(Crash):
        runner.go()
    runner.go(resume=True)
    js = _consistent(exam, runner)
    broken = [e for e in js if e.get("event") == "result" and not e["final"]]
    assert len(broken) == 1 and broken[0]["stage"] == "fit"
    assert broken[0]["error"] == "builtins.OSError: no DNS"
    assert broken[0]["charged_s"] == exam.TIMEOUT_S


def test_the_attempt3_ledger_correction_fails_closed_on_the_bill(exam):
    """Codex review (D634): a billing report without rows for every app is an unread bill,
    never $0; the correction refuses it, settles at the bill it has, and refuses to run
    twice."""
    lv = _load("ledger_void_attempt3")

    def item(o, c):
        return SimpleNamespace(object_id=o, cost=c)

    ids = {"ap-exam", "ap-m", "ap-p"}
    assert lv.app_bills([], ids) is None
    assert lv.app_bills([item("ap-exam", 1.0), item("ap-m", 2.0)], ids) is None
    assert lv.app_bills([item("ap-exam", 1.0), item("ap-m", 2.0), item("ap-p", 0.0)], ids) is None
    got = lv.app_bills([item("ap-exam", 4.0), item("ap-exam", 3.0), item("ap-m", 5.0),
                        item("ap-p", 0.03), item("ap-other", 9.0)], ids)  # fmt: skip
    assert got == pytest.approx({"ap-exam": 7.0, "ap-m": 5.0, "ap-p": 0.03})
    app = {"caliper": "ap-exam", "meridian": "ap-m", "pymc_qs": "ap-p"}

    def row(bid, w):  # attempt 3's batches as the ledger has them; the dead ones not ended
        b = {"batch_id": bid, "started": "2026-11-06T14:00:00+00:00", "measured_usd": 1.0,
             "reserved_usd": w.get("reserved_usd", 0.0),
             "container_seconds": w.get("container_seconds", 100.0)}  # fmt: skip
        if w["engine"]:
            b["app_id"] = app[w["engine"]]
            if "reserved_usd" not in w:
                b["ended"] = "2026-11-06T15:00:00+00:00"
        return b

    led = {"batches": [row(bid, w) for bid, w in lv.BATCHES.items()]}
    with pytest.raises(SystemExit, match="doesn't cover"):
        lv.corrected(led, {"ap-exam": 7.0, "ap-m": 5.0}, "2026-11-07T10:00:00+00:00")
    fixed = lv.corrected(led, got, "2026-11-07T10:00:00+00:00")
    mine = [b for b in fixed["batches"] if b["batch_id"] in lv.BATCHES]
    assert all(b["billing_final"] and b["reserved_usd"] == 0.0 and b["ended"] for b in mine)
    assert all(b["correction"]["before"] is not None for b in mine)
    assert sum(b["actual_usd"] for b in mine) == pytest.approx(12.03, abs=1e-3)
    fit = next(b for b in mine if "_fit_" in b["batch_id"])
    assert fit["container_seconds"] < 2000  # 14 fits at their own time, not 50,400 s
    with pytest.raises(SystemExit, match="already corrected"):
        lv.corrected(fixed, got, "2026-11-07T11:00:00+00:00")


def test_an_output_reference_must_lead_to_this_calls_record(exam):
    em = _load("exam_modal")
    rec = {"status": "ok", "claims": [{"channel": "a", "median": 1.5}], "image": {"role": "p"}}
    store: dict = {}
    ref = em.offload(rec, "fc-1", store.__setitem__)

    def fetch(r):
        return store.get(r["key"])

    assert exam.resolve_output(ref, "fc-1", fetch) == rec
    assert exam.resolve_output(rec, "fc-1", fetch) is rec  # an inline record passes
    assert isinstance(exam.resolve_output(ref, "fc-2", fetch), exam.OutputLostError)
    assert isinstance(exam.resolve_output(ref, "fc-1", None), exam.OutputLostError)
    assert isinstance(exam.resolve_output(ref, "fc-1", lambda r: None), exam.OutputLostError)
    store["fc-1"] = store["fc-1"].replace("1.5", "2.5")  # altered after the call
    assert isinstance(exam.resolve_output(ref, "fc-1", fetch), exam.OutputLostError)

    def boom(r):
        raise ConnectionError("down")

    assert "ConnectionError: down" in str(exam.resolve_output(ref, "fc-1", boom))
    extra = {**ref, "status": "ok"}
    assert isinstance(exam.resolve_output(extra, "fc-1", fetch), exam.OutputLostError)
    for bad in (exam.resolve_output(ref, "fc-2", fetch), RuntimeError("x")):
        assert exam.classify(bad) == "infra"
    with pytest.raises(RuntimeError, match="call id"):
        em.offload(rec, None, store.__setitem__)


def _representative(stage: str, n_channels: int, xp) -> dict:
    """A product record of `stage` as `exam_product.run` makes it, at the largest dev world
    shape: the fit's ROI draws at the exam's 4 x 1000 sampler, every channel's claim, a
    re-plan; trust's claims; the head-to-head's means. Every field filled."""
    rng = np.random.default_rng(3)
    chans = [f"channel_{i:02d}" for i in range(n_channels)]
    image = {"role": "product", "tag": "final-exam-pin-9", "tag_object": "a" * 40,
             "commit": "b" * 40, "tree": "c" * 64, "modal_image_id": "im-" + "d" * 22}  # fmt: skip
    num = lambda: float(rng.normal())  # noqa: E731
    if stage == "fit":
        main = SimpleNamespace(draws={"roi": rng.normal(size=(4, 1000, n_channels))})
        spec = SimpleNamespace(channels=[SimpleNamespace(name=c) for c in chans])
        claims = [{"channel": c, "mean": num(), "median": num(), "ci_low": num(),
                   "ci_high": num(), "cal_low": num(), "cal_high": num(),
                   "cal_in_range": True, "decision_ready": False, "spend": num()}
                  for c in chans]  # fmt: skip
        rec = {"stage": "fit", "status": "ok", "shape": [12, 156, n_channels],
               "window": {"first": "2023-01-02", "last": "2025-12-29", "weeks": 156},
               "controls": ["price", "promo"], "claims": claims,
               "fit": {"seconds": 20.0, "converged": True, "rhat_max": 1.004,
                       "divergences": 0, "geo_scale": "regional"},
               "draws": xp.packed_draws(main, spec),
               "replan": {"ran": True, "gated": {"multipliers": {c: 1.25 for c in chans},
                                                 "moved": True},
                          "ungated": {"multipliers": {c: 0.75 for c in chans},
                                      "moved": True}}}  # fmt: skip
    elif stage == "trust":
        rec = {"stage": "trust", "status": "ok", "grading_version": "v" * 12,
               "claims": [{"channel": c, "median": num(), "calibrated_interval": [num(), num()],
                           "grade": "B"} for c in chans]}  # fmt: skip
    else:
        rec = {"stage": "h2h_caliper", "status": "ok", "rhat_max": 1.01,
               "roi_mean": {c: num() for c in chans}}  # fmt: skip
    return {**rec, "function_seconds": 21.5, "image": image}


@pytest.mark.parametrize("stage", ["fit", "trust", "h2h_caliper"])
def test_every_product_stage_returns_under_the_spawned_call_limit(stage, ew, exam, monkeypatch):
    """D634's regression: what the product function returns for any stage, at the largest
    dev world (every shape class the exam prices), stays under Modal's inline limit for a
    spawned call, so it never needs the internet the product doesn't have; and the record
    comes back whole. A fit's record alone is far over it (attempt 3's defect)."""
    import modal
    from modal._serialization import serialize
    from modal._utils.blob_utils import MAX_ASYNC_OBJECT_SIZE_BYTES

    em, xp, ds = _load("exam_modal"), _load("exam_product"), _load("dev_smoke")
    assert em.SPAWN_INLINE_LIMIT_BYTES == MAX_ASYNC_OBJECT_SIZE_BYTES == 8192
    widest = max(w.shape()["n_channels"] for w in ds.dev_worlds(ds.COST_N))
    rec = _representative(stage, widest, xp)
    store: dict = {}
    monkeypatch.setattr(xp, "block_imports", lambda: None)
    monkeypatch.setattr(xp, "run", lambda job: rec)
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-01M6RN1YFW9VZ2JCQYHPHEY8GJ")
    monkeypatch.setattr(modal.Dict, "from_name",
                        lambda *a, **k: SimpleNamespace(put=store.__setitem__))  # fmt: skip
    out = em.product_stage.local(json.dumps({"stage": stage}))
    assert len(serialize(out)) < MAX_ASYNC_OBJECT_SIZE_BYTES / 16
    got = exam.resolve_output(out, "fc-01M6RN1YFW9VZ2JCQYHPHEY8GJ", lambda r: store[r["key"]])
    assert got == rec and exam.digest(got) == exam.digest(rec)
    if stage == "fit":
        assert len(serialize(rec)) > 8 * MAX_ASYNC_OBJECT_SIZE_BYTES


def test_the_dev_smoke_runs_the_exams_spawn_path(exam, tmp_path, monkeypatch):
    """D634 (c): the dev smoke (and its cost measurement) spawns every call and collects it
    as the exam does, so a record that can't come back from a spawned call fails on dev
    seeds; `starmap`'s 2 MiB inline limit hid attempt 3's defect."""
    from caliper_sim.lab import budget

    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(tmp_path / "spend.json"))
    ds, em = _load("dev_smoke"), _load("exam_modal")
    big = {"status": "ok", "function_seconds": 2.0, "draws": {"roi_b64": "x" * 100_000}}
    store: dict = {}
    calls: list = []

    def spawn(*args):  # noqa: ARG001
        cid = f"fc-{len(calls) + 1}"
        res = em.offload(big, cid, store.__setitem__) if not calls else OSError("no DNS")
        calls.append(_Call(res, cid))
        return calls[-1]

    fn = SimpleNamespace(spawn=spawn)  # no starmap: the smoke has to spawn
    app = SimpleNamespace(app_id="ap-test", run=contextlib.nullcontext)
    bid, out = ds.run_batch("fit", [("j1",), ("j2",)], fn, app,
                            fetch=lambda r: store.get(r["key"]))  # fmt: skip
    assert out[0] == big
    assert out[1]["status"] == "infra" and "OSError: no DNS" in out[1]["error"]
    assert out[1]["function_seconds"] < 60  # charged its own time, as the exam charges it
    b = next(x for x in budget.load_ledger()["batches"] if x["batch_id"] == bid)
    assert b["outcomes"] == {"ok": 1, "infra": 1} and b["container_seconds"] < 62
    src = (FE / "dev_smoke.py").read_text()
    assert ".starmap(" not in src and "exam.collect(" in src


def test_the_lease_keeps_a_second_run_out(exam, runner):
    with exam.lease(runner.a), pytest.raises(exam.Refusal, match="leased"):
        runner.go()
    # a lease left by a dead process on this host is broken
    (runner.a.dir / "LEASE").write_text(json.dumps({"pid": 2**22 + 12345, "host": os.uname()[1]}))
    runner.go()
    js = exam.Journal(runner.a.journal, runner.ph).entries()
    assert any(e["event"] == "lease_broken" for e in js)


def test_the_assembly_is_idempotent_and_refuses_a_different_record(exam, runner):
    runner.go()
    run = json.loads(runner.a.run.read_text())
    from exam import entries

    es = entries(runner.body)
    n0 = len(exam.Journal(runner.a.journal, runner.ph).entries())
    exam.assemble_h2h(runner.a, runner.ph, es, run)
    assert len(exam.Journal(runner.a.journal, runner.ph).entries()) == n0
    k = next(e["key"] for e in es if e["roles"]["h2h"])
    p = exam.work_path(runner.a, k, "caliper")
    p.unlink()
    with pytest.raises(exam.Refusal, match="another record"):
        exam.assemble_h2h(runner.a, runner.ph, es, run)


def test_records_of_another_run_world_or_stage_are_refused(exam, runner):
    runner.go()
    js = exam.Journal(runner.a.journal, runner.ph).entries()
    run = json.loads(runner.a.run.read_text())
    lock = json.loads(runner.a.lock.read_text())
    k = runner.body["worlds"][0]["key"]
    p = exam.record_path(runner.a, "fit", k)
    rec = json.loads(p.read_text())
    assert exam.check_records(runner.a, runner.body, js, lock, runner.ph, {**run, "run_id": "x"})
    other = exam.record_path(runner.a, "truth", k)
    p.write_text(other.read_text())  # another stage's record in its place
    bad = exam.check_records(runner.a, runner.body, js, lock, runner.ph, run)
    assert any("the record is truth" in x for x in bad)
    p.write_text(json.dumps(rec))
    assert exam.check_records(runner.a, runner.body, js, {**lock, "manifest_hash": "n"},
                              runner.ph, run)  # fmt: skip


def test_a_call_in_another_image_stops_the_run(exam, runner, monkeypatch):
    class Odd(FakeBackend):
        def __init__(self, a):
            super().__init__(a)
            self.product_build = {**self.product_build, "tree": "y"}

    monkeypatch.setattr(exam, "BACKEND", Odd)
    with pytest.raises(exam.Refusal, match="image tree"):
        runner.go()


def test_images_must_be_one_build_per_role(exam):
    b = _builds()
    rec = {"key": "k", "status": "ok", "image": {**b["product"], "modal_image_id": "im-1"}}
    assert exam.check_images({"fit": [rec]}, b) == []
    rec2 = {**rec, "image": {**b["product"], "modal_image_id": "im-2"}}
    assert any("different Modal images" in x for x in exam.check_images({"fit": [rec, rec2]}, b))
    assert any(
        "no image" in x for x in exam.check_images({"truth": [{"key": "k", "status": "ok"}]}, b)
    )
    ev = {"key": "k", "status": "ok", "image": {**b["evaluator"], "modal_image_id": "im-1"}}
    assert any("same Modal image" in x for x in exam.check_images({"fit": [rec], "truth": [ev]}, b))


# --- the product can't find out which world it has (D605, D606) ----------------------------------


def test_the_product_cant_reconstruct_its_world_from_what_it_is_given(exam, ew, runner):
    """Codex's attack: knowing the public beacon, the seal and pin commits, the salt and every
    world key, match a job's sampler seed (or anything else in the job) to a world, then
    simulate it. The product's seeds are drawn at dispatch from os.urandom (journaled
    first), so nothing public maps to them; the job carries no key, seed or beacon."""
    beacon = ew.Beacon("c" * 64, 1234, "ab" * 32, "cd" * 48)
    salt = exam.bound_salt("caliper-final-exam/v3", {"seal_commit": "s" * 40,
                                                    "pin_commit": "p" * 40})  # fmt: skip
    for w in runner.body["worlds"]:
        w["seed"] = 2**31 + 1000 + w["index"]
        w["sampler_seed"] = exam.sampler_seed(beacon, w["key"], salt)
    public_seeds = {w["sampler_seed"] for w in runner.body["worlds"]} | {
        w["seed"] for w in runner.body["worlds"]
    }
    public_strings = [beacon.randomness, beacon.signature, salt] + [
        w["key"] for w in runner.body["worlds"]
    ]
    jobs = []
    spawn = FakeBackend._spawn

    def capture(self, role, args):
        if role == "product":
            jobs.append(args[0])
        return spawn(self, role, args)

    FakeBackend._spawn = capture
    try:
        runner.go()
    finally:
        FakeBackend._spawn = spawn
    assert jobs
    js = exam.Journal(runner.a.journal, runner.ph).entries()
    journaled = {(e["stage"], e["key"]): e["sampler_seed"] for e in js
                 if e.get("event") == "allocate" and e["stage"] in exam.PRODUCT_STAGES}  # fmt: skip
    seen = set()
    for raw in jobs:
        job = json.loads(raw)
        if job["stage"] == "h2h_caliper":
            seed = json.loads(job["spec"])["sampler"]["seed"]
        else:
            seed = job["sampler_seed"]
            assert set(job) <= _load("exam_product").ALLOWED_JOB_KEYS[job["stage"]]
        assert seed not in public_seeds  # no public quantity maps to it
        assert not any(s in raw for s in public_strings)  # no key, beacon or salt
        seen.add(seed)
    assert seen == set(journaled.values())  # every seed journaled before its dispatch
    for (stage, key), sd in journaled.items():
        if stage == "fit":
            rec = json.loads(exam.record_path(runner.a, "fit", key).read_text())
            assert rec["sampler_seed"] == sd


def test_the_product_image_has_no_simulator_and_no_network():
    em_src = (FE / "exam_modal.py").read_text()
    # the product function is declared with the network blocked
    head = em_src[em_src.index("def product_stage") - 400 : em_src.index("def product_stage")]
    assert "block_network=PRODUCT_BLOCK_NETWORK" in head
    assert "PRODUCT_BLOCK_NETWORK = True" in em_src
    # built without the simulator's bindings, checked, sources removed
    assert '" --no-default-features" if product else ""' in em_src
    assert "rm -rf /build /wheels" in em_src and "_rust(tree, product=True)" in em_src
    cargo = (FE.parents[1] / "engine" / "py" / "Cargo.toml").read_text()
    assert 'caliper-worlds = { path = "../worlds", optional = true }' in cargo
    assert 'worlds = ["dep:caliper-worlds"]' in cargo


def test_the_product_engine_check_catches_a_simulator(tmp_path):
    """The image's build check (`PRODUCT_ENGINE_CHECK`) fails on an engine that exports
    the simulator (this checkout's dev build does) and passes on one that doesn't."""
    import re

    src = (FE / "exam_modal.py").read_text()
    syms = re.search(r"SIMULATOR_SYMBOLS = \((.*?)\)", src, re.S).group(1)
    names = [s.strip().strip('"') for s in syms.split(",") if s.strip()]
    check = (
        "import _caliper_engine as e; bad = [s for s in "
        + repr(tuple(names))
        + " if hasattr(e, s)]; assert not bad, bad"
    )
    dev = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True)
    assert dev.returncode != 0 and "simulate_world" in dev.stderr
    fake = tmp_path / "_caliper_engine.py"
    fake.write_text("def version():\n    return 'x'\n")
    clean = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True,
                           cwd=tmp_path, env={"PYTHONPATH": str(tmp_path)})  # fmt: skip
    assert clean.returncode == 0, clean.stderr


def test_a_withheld_claim_survives_the_product_wrapper_into_scoring(monkeypatch):
    # Codex round 3 P1-4: the real trust_stage serialiser, a stubbed report that withholds
    # (no numbers at all), then the real scorer: the abstention is scored as one
    import types

    xp, oc, sc = _load("exam_product"), _load("oc"), _load("exam_score")
    sc.BOOT_N = 200
    es_list = oc.entries()
    rec = oc.simulate(es_list, np.random.default_rng(11), "good", oc.stored_calibrations())
    truth = {t["key"]: t["truth"]["evaluator"]["channels"] for t in rec["truths"]}
    target = next(t for t in rec["trusts"] if t["part"] == "stress" and t.get("status") == "ok"
                  and not any(c.get("abstain") for c in t["claims"]))  # fmt: skip
    chans = sorted(truth[target["key"]])
    report = {"grading_version": "stub", "claims": [
        {"channel": c, "metric": "roi", "withheld": True, "reason": "too uncertain"}
        if i % 2 else {"channel": c, "metric": "roi", "abstain": True, "reason": "too uncertain"}
        for i, c in enumerate(chans)]}  # fmt: skip
    eng = types.ModuleType("caliper.engines.caliper_rust")
    eng.ENGINE = SimpleNamespace(fit=lambda *a, **k: None)
    rep = types.ModuleType("caliper.trust.report")
    rep.Options = SimpleNamespace(from_params=lambda p: None)
    rep.build = lambda *a, **k: report
    monkeypatch.setitem(sys.modules, "caliper.engines.caliper_rust", eng)
    monkeypatch.setitem(sys.modules, "caliper.trust.report", rep)
    monkeypatch.setattr(xp, "load", lambda b: None)
    monkeypatch.setattr(xp, "spec_for", lambda ds, shipped, seed: (None, None))
    out = xp.trust_stage({"files_b64": "", "shipped": {"trust": {}}, "sampler_seed": 1})
    assert out["status"] == "ok"
    assert out["claims"] == [{"channel": c, "abstain": True, "reason": "too uncertain"}
                             for c in chans]  # fmt: skip

    def scored(trusts):
        res = sc.score(es_list, rec["fits"], trusts, rec["truths"], rec["h2h"])
        return res["detail"]["G1"]["accounting"], res["detail"]["S3"]["withheld"]

    g0, s0 = scored(rec["trusts"])
    swapped = [{**t, "claims": out["claims"]} if t is target else t for t in rec["trusts"]]
    g1, s1 = scored(swapped)
    assert g1.get("withheld", 0) == g0.get("withheld", 0) + len(chans)
    assert g1.get("no_claim", 0) == g0.get("no_claim", 0)
    assert s1["mean"] > s0["mean"]
