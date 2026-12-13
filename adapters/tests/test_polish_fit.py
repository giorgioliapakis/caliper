"""Polish from the M2 acceptance run, fit side.

- The Caliper (Rust) engine is the default `caliper fit` engine, registered like the
  reference engines, recorded the same way, with no Modal (D160).
- Inputs that are the same in every geo are refused before any remote call, the same
  way by every engine, and `knots` fixes it (D161).
- Parameters an engine holds fixed for a spec (Meridian's `slope_m`) aren't a
  convergence failure; a parameter that is stuck is (D162).
- A failed remote fit keeps the cost of its Modal calls (D163).
- A cache hit, or any refit with an identical result, is labelled and isn't a new
  model (D164). Fits are audited (D171).
"""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
from adapter_fixtures import (
    FakeRemote,
    cli,
    freeze_dataset,
    install_fake,
    make_dataset,
    make_spec,
    make_tokens,
    run_job,
)

from caliper.engines import DEFAULT_FIT_ENGINE, MMMDataset, fit_engines
from caliper.engines.checks import geo_invariant_inputs, require_geo_variation
from caliper.engines.errors import GeoInvariantError, UnsupportedSpecError

QUICK = {"chains": 2, "warmup": 100, "draws": 50, "seed": 7}


def _national_controls(**kw) -> MMMDataset:
    """Controls that are the same in every geo (a national price index, holidays)."""
    d = make_dataset(**kw)
    rng = np.random.default_rng(1)
    c = rng.normal(size=(1, len(d.dates), 2))
    d.controls = np.repeat(c, len(d.geos), axis=0)
    return d


# ------------------------------------------------------------ registry (D160)
def test_every_fit_engine_is_registered_and_caliper_is_the_default():
    engines = fit_engines()
    assert {"caliper", "meridian", "pymc-marketing"} <= set(engines)
    assert DEFAULT_FIT_ENGINE == "caliper"
    pytest.importorskip("_caliper_engine")
    from caliper_adapters.runs import is_remote, make_engine

    assert not is_remote(make_engine("caliper")) and is_remote(make_engine("meridian"))
    with pytest.raises(KeyError, match="unknown engine"):
        make_engine("robyn")


def test_the_caliper_engine_honours_exposure_per_channel():
    pytest.importorskip("_caliper_engine")
    from caliper.engines.caliper_rust import arrays

    d = make_dataset()
    spec = make_spec(exposure=False)
    spec = spec.model_copy(
        update={
            "channels": [
                spec.channels[0].model_copy(update={"exposure_column": "ch0_imps"}),
                spec.channels[1],
            ]
        }
    )
    a = arrays(spec, d)
    assert np.array_equal(a["media"][:, :, 0], d.exposure[:, :, 0])  # impressions
    assert np.array_equal(a["media"][:, :, 1], d.spend[:, :, 1])  # spend
    no_exposure = make_dataset(exposure=None)
    with pytest.raises(UnsupportedSpecError, match="exposure"):
        arrays(spec, no_exposure)


# -------------------------------------------------------- geo invariance (D161)
def test_geo_invariant_inputs_by_meridians_rule():
    spec = make_spec(exposure=False)
    assert geo_invariant_inputs(spec, make_dataset()) == {"controls": [], "channels": []}
    assert geo_invariant_inputs(spec, _national_controls())["controls"] == ["price", "promo"]
    # national media spread across geos by population: per person, it's the same everywhere
    d = make_dataset()
    per_person = np.random.default_rng(2).gamma(2.0, 1e-3, size=(1, len(d.dates), 1))
    d.spend[:, :, :1] = per_person * d.population[:, None, None]
    assert geo_invariant_inputs(spec, d)["channels"] == ["ch0"]
    # modelled on impressions, it's the impressions that count
    with_exposure = make_spec(exposure=True)
    assert geo_invariant_inputs(with_exposure, d)["channels"] == []


def test_fewer_knots_or_no_seasonality_make_national_inputs_fine():
    d = _national_controls()
    spec = make_spec(exposure=False)
    with pytest.raises(GeoInvariantError) as err:
        require_geo_variation(spec, d)
    assert "price, promo" in str(err.value) and '"knots": 3' in err.value.hint
    assert "Nothing was fitted or spent" in err.value.hint
    require_geo_variation(spec.model_copy(update={"knots": 3}), d)
    require_geo_variation(spec.model_copy(update={"seasonality": "none"}), d)
    with pytest.raises(UnsupportedSpecError, match="only 12 periods"):
        require_geo_variation(spec.model_copy(update={"knots": 13}), d)


def _mixing_fake(monkeypatch):  # noqa: ANN001, ANN202
    """A fake Modal whose draws converge with `_converging_spec` (Meridian's slope_m fixed)."""
    fake = FakeRemote()
    fake.extra_draws = {"slope_m": np.ones((4, 500, 2))}
    return install_fake(monkeypatch, fake)


def _spec_file(tmp_path, **overrides) -> str:
    spec = make_spec(exposure=False, **{"sampler": QUICK, **overrides})
    path = tmp_path / f"spec_{abs(hash(json.dumps(overrides, sort_keys=True)))}.json"
    path.write_text(spec.model_dump_json())
    return str(path)


@pytest.mark.db
@pytest.mark.parametrize("engine", ["caliper", "meridian"])
def test_national_controls_are_refused_before_any_fit(
    engine, monkeypatch, compute_on, db_engine, tmp_path
):
    pytest.importorskip("_caliper_engine")
    fake = install_fake(monkeypatch)
    t = make_tokens("ws_geo")
    sid = freeze_dataset(_national_controls(), t["ws"])
    code, env = cli(
        "fit", "--engine", engine, "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 1 and env["errors"][0]["code"] == "E_GEO_INVARIANT", env
    assert '"knots"' in env["errors"][0]["hint"]
    assert fake.calls == 0
    if engine == "caliper":  # and the hint's fix works
        code, env = cli(
            "fit", "--spec", _spec_file(tmp_path, knots=3), "--snapshot", sid,
            "-w", t["ws"], "--token", t["agent"],
        )  # fmt: skip
        assert code == 0, env
        assert env["data"]["compute_calls"] == [] and fake.calls == 0


@pytest.mark.db
def test_caliper_engine_options_that_dont_apply_are_refused(db_engine, tmp_path):
    pytest.importorskip("_caliper_engine")
    t = make_tokens("ws_opts")
    sid = freeze_dataset(make_dataset(), t["ws"])
    args = ["--snapshot", sid, "-w", t["ws"], "--token", t["agent"]]
    code, env = cli("fit", "--spec", _spec_file(tmp_path), "--gpu", *args)
    assert code == 1 and env["errors"][0]["code"] == "E_BAD_OPTION", env
    code, env = cli("fit", "--spec", _spec_file(tmp_path, knots=40), *args)
    assert code == 1 and env["errors"][0]["code"] == "E_UNSUPPORTED_SPEC", env


def test_pymc_refuses_a_knot_count():
    from caliper_adapters.pymc.convert import plan
    from caliper_adapters.summarize import UnsupportedSpecError as AdapterUnsupported

    with pytest.raises(AdapterUnsupported, match="knots"):
        plan(make_spec(exposure=False, knots=3), make_dataset())


# --------------------------------------------------- fixed parameters (D162)
def test_a_fixed_parameter_is_not_a_convergence_failure_but_a_stuck_one_is():
    from caliper.diagnostics import check_draws

    rng = np.random.default_rng(0)
    draws = {"roi": rng.normal(size=(4, 500, 2)), "slope_m": np.ones((4, 500, 2))}
    fixed = check_draws(draws, fixed=("slope_m",), estimate_params=("roi",))
    assert not any("slope_m" in p for p in fixed.problems), fixed.problems
    stuck = check_draws(draws, estimate_params=("roi",))
    assert not stuck.converged and any("slope_m" in p for p in stuck.problems)
    moving = {**draws, "slope_m": rng.normal(size=(4, 500, 2))}
    wrong = check_draws(moving, fixed=("slope_m",))
    assert not wrong.converged
    assert any("expected to be fixed" in p for p in wrong.problems), wrong.problems


def test_meridian_holds_slope_m_fixed_and_the_others_dont():
    from caliper_adapters.runs import make_engine

    spec = make_spec()
    assert make_engine("meridian").fixed_for(spec) == ("slope_m",)
    assert make_engine("pymc-marketing").fixed_for(spec) == ()


# ------------------------------------------------ failed remote fits (D163)
class FailingRemote(FakeRemote):
    def __call__(self, engine, spec_json, dataset_npz):  # noqa: ANN001, ANN204
        self.calls += 1
        raise RuntimeError("the remote container ran out of memory")


def _audit(run_id: str, action: str) -> list:
    from sqlalchemy import select

    from caliper.db import session_scope
    from caliper.db.models import AuditLog

    with session_scope() as s:
        rows = s.scalars(
            select(AuditLog).where(AuditLog.action == action, AuditLog.target == run_id)
        ).all()
        return [(r.actor_kind, r.actor_id, dict(r.payload or {})) for r in rows]


@pytest.mark.db
def test_a_failed_remote_fit_keeps_its_modal_calls(monkeypatch, compute_on, db_engine, tmp_path):
    fake = install_fake(monkeypatch, FailingRemote())
    t = make_tokens("ws_fail")
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 1 and env["errors"][0]["code"] == "E_FIT_FAILED", env
    assert fake.calls == 1 and "Modal calls" in env["errors"][0]["hint"]
    run_id = re.search(r"Run (\S+) is marked failed", env["errors"][0]["hint"]).group(1)
    code, shown = cli("runs", "show", run_id)
    m = shown["data"]["manifest"]
    assert m["status"] == "failed" and "out of memory" in m["failure"]
    assert len(m["compute_calls"]) == 1
    assert {"function", "wall_seconds", "estimated_usd"} <= set(m["compute_calls"][0])
    ((kind, who, payload),) = _audit(run_id, "fit.fail")
    assert (kind, who) == ("agent", "fitter") and payload["compute_calls"] == 1


@pytest.mark.db
def test_a_failed_fit_job_keeps_every_attempts_calls(monkeypatch, compute_on, db_engine, tmp_path):
    from caliper import jobs

    fake = install_fake(monkeypatch, FailingRemote())
    t = make_tokens("ws_failjob")
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "--async", "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 0, env
    run_id, job_id = env["data"]["run_id"], env["data"]["job_id"]
    code, status = cli("jobs", "status", job_id)
    assert status["data"]["status"] == "queued" and status["data"]["run_id"] == run_id
    info = run_job(db_engine, job_id)
    assert info["status"] == "failed" and info["attempts"] == jobs.MAX_ATTEMPTS
    assert fake.calls == jobs.MAX_ATTEMPTS
    code, shown = cli("runs", "show", run_id)
    m = shown["data"]["manifest"]
    assert m["status"] == "failed" and len(m["compute_calls"]) == jobs.MAX_ATTEMPTS


# --------------------------------------------- cache hits and estimates (D164)
@pytest.mark.db
def test_a_cache_hit_is_labelled_and_isnt_a_new_model(monkeypatch, compute_on, db_engine, tmp_path):
    from datetime import date

    from caliper import decisions
    from caliper.auth import scoped
    from caliper.contracts import Actor
    from caliper.contracts.proposal import BudgetChange, ChannelBudget, ProposalIn
    from caliper.db import session_scope
    from caliper.queries import latest_fit
    from caliper.workspaces import set_budget

    fake = _mixing_fake(monkeypatch)  # the proposal must cite a converged fit (D190)
    t = make_tokens("ws_hit")
    sid = freeze_dataset(make_dataset(), t["ws"])
    args = ["--engine", "meridian", "--spec", _converging_spec(tmp_path), "--snapshot", sid]
    args += ["-w", t["ws"], "--token", t["agent"]]
    code, first = cli("fit", *args)
    assert code == 0 and first["data"]["cache_hit"] is False and first["data"]["new_model"]
    first_id = first["data"]["run_id"]
    with session_scope() as s:
        set_budget(s, t["ws"], "ch0", 1000.0, date(2026, 1, 1), source="test")
        p = decisions.create(
            s,
            t["ws"],
            scoped(Actor(kind="agent", id="fitter"), t["ws"]),
            ProposalIn(
                payload=BudgetChange(
                    changes=[
                        ChannelBudget(channel="ch0", current_daily=1000.0, proposed_daily=1050.0)
                    ],
                    effective_from="2099-01-01",
                ),
                evidence_run_ids=[first_id],
                reason="test",
            ),
        )
    code, again = cli("fit", *args)
    assert code == 0 and fake.calls == 1  # from the cache: nothing paid
    d = again["data"]
    assert d["cache_hit"] is True and d["same_result_as"] == first_id and not d["new_model"]
    assert d["compute_calls"] == [] and d["estimated_usd"] == 0
    with session_scope() as s:
        assert latest_fit(s, t["ws"]).id == first_id
        assert (
            decisions.get_proposal(s, p.id, Actor(kind="user", id="admin@example.com")).status
            == "pending"
        )
    code, runs = cli("runs", "list")
    labelled = {r["run_id"]: r for r in runs["data"]}
    assert labelled[d["run_id"]]["same_result_as"] == first_id

    ((kind, who, payload),) = _audit(d["run_id"], "fit.run")
    assert (kind, who) == ("agent", "fitter")
    assert payload["cache_hit"] is True and payload["same_result_as"] == first_id
    assert payload["engine"] == "meridian" and payload["data_snapshot_id"] == sid


@pytest.mark.db
def test_runs_show_estimates_gives_each_channels_numbers_with_intervals(
    monkeypatch, compute_on, db_engine, tmp_path
):
    install_fake(monkeypatch)
    t = make_tokens("ws_est")
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 0, env
    run_id = env["data"]["run_id"]
    assert f"caliper runs show {run_id} --estimates" in env["next_steps"]
    code, shown = cli("runs", "show", run_id, "--estimates")
    assert code == 0, shown
    data = shown["data"]
    assert data["run_id"] == run_id and data["engine"]["name"] == "meridian"
    assert data["data_snapshot_id"] == sid and data["cache_hit"] is False
    assert set(data["channels"]) == {"ch0", "ch1"}
    for ch in data["channels"].values():
        e = ch["roi"]
        assert e["ci_low"] <= e["estimate"] <= e["ci_high"] and e["ci_level"] == 0.9
    code, full = cli("runs", "show", run_id)
    assert {"manifest", "diagnostics", "estimates", "summary"} <= set(full["data"])


# ----------------------------------------------- run status during retries (D163)
class FlakyRemote(FakeRemote):
    """Fails the first `fail_first` calls (still billed), then fits."""

    def __init__(self, fail_first: int):
        super().__init__()
        self.fail_first = fail_first

    def __call__(self, engine, spec_json, dataset_npz):  # noqa: ANN001, ANN204
        if self.calls < self.fail_first:
            self.calls += 1
            raise RuntimeError("the remote container was preempted")
        return super().__call__(engine, spec_json, dataset_npz)


def _run_status(run_id: str) -> tuple[str, int]:
    code, shown = cli("runs", "show", run_id)
    m = shown["data"]["manifest"]
    return m["status"], len(m["compute_calls"])


@pytest.mark.db
def test_a_retried_fit_job_reads_running_until_it_finishes(
    monkeypatch, compute_on, db_engine, tmp_path
):
    """Between attempts the run is running (not failed), keeps each attempt's paid call,
    and isn't audited as failed; the attempt that works completes it with every call."""
    from sqlalchemy.orm import Session

    from caliper import jobs

    fake = install_fake(monkeypatch, FlakyRemote(fail_first=1))
    t = make_tokens("ws_retry")
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "--async", "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    run_id, job_id = env["data"]["run_id"], env["data"]["job_id"]
    with Session(db_engine) as s:
        jobs.run_one(s, ["fit"])
        s.commit()
        assert jobs.get(s, job_id)["status"] == "queued"
    assert _run_status(run_id) == ("running", 1)
    assert _audit(run_id, "fit.fail") == []
    info = run_job(db_engine, job_id)
    assert info["status"] == "succeeded" and fake.calls == 2
    assert _run_status(run_id) == ("succeeded", 2)
    assert _audit(run_id, "fit.fail") == [] and len(_audit(run_id, "fit.run")) == 1


@pytest.mark.db
def test_a_fit_job_that_fails_for_good_is_audited_once(
    monkeypatch, compute_on, db_engine, tmp_path
):
    from caliper import jobs

    install_fake(monkeypatch, FailingRemote())
    t = make_tokens("ws_failonce")
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "--async", "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    run_id = env["data"]["run_id"]
    assert run_job(db_engine, env["data"]["job_id"])["status"] == "failed"
    assert _run_status(run_id) == ("failed", jobs.MAX_ATTEMPTS)
    ((_, _, payload),) = _audit(run_id, "fit.fail")
    assert payload["compute_calls"] == jobs.MAX_ATTEMPTS


# ------------------------------------------- saving the result fails (D163)
def _failing_save(monkeypatch):  # noqa: ANN001, ANN202
    from caliper_adapters import runs

    real = runs.finish_fit

    def finish(session, result, out, workspace_id=None):  # noqa: ANN001, ANN202
        real(session, result, out, workspace_id)
        raise RuntimeError("the connection dropped while saving")

    monkeypatch.setattr(runs, "finish_fit", finish)


@pytest.mark.db
def test_a_fit_whose_result_cant_be_saved_keeps_its_paid_call(
    monkeypatch, compute_on, db_engine, tmp_path
):
    install_fake(monkeypatch)
    _failing_save(monkeypatch)
    t = make_tokens("ws_nosave")
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 1 and env["errors"][0]["code"] == "E_FIT_NOT_SAVED", env
    run_id = re.search(r"run (\S+) is marked failed", env["errors"][0]["hint"]).group(1)
    assert _run_status(run_id) == ("failed", 1)


@pytest.mark.db
def test_a_fit_job_whose_result_cant_be_saved_keeps_its_paid_call(
    monkeypatch, compute_on, db_engine, tmp_path
):
    """The first attempt pays and stores the fit's result, then can't save the run; the
    retries reuse the stored result (no new Modal call), and the run keeps the one call."""
    from caliper import jobs

    fake = install_fake(monkeypatch)
    _failing_save(monkeypatch)
    t = make_tokens("ws_nosavejob")
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "--async", "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    run_id = env["data"]["run_id"]
    info = run_job(db_engine, env["data"]["job_id"])
    assert info["status"] == "failed" and info["attempts"] == jobs.MAX_ATTEMPTS
    assert fake.calls == 1
    assert _run_status(run_id) == ("failed", 1)


# ------------------------------- same_result_as only for the current model (D164)
@pytest.mark.db
def test_a_cache_hit_on_an_older_spec_is_a_new_model_again(
    monkeypatch, compute_on, db_engine, tmp_path
):
    """A (spec 1), then B (spec 2), then C (spec 1, from the cache, same result as A): C
    isn't labelled, it replaces B as the latest model, and B's proposals expire."""
    from datetime import date

    from caliper import decisions
    from caliper.auth import scoped
    from caliper.contracts import Actor
    from caliper.contracts.proposal import BudgetChange, ChannelBudget, ProposalIn
    from caliper.db import session_scope
    from caliper.queries import latest_fit
    from caliper.workspaces import set_budget

    fake = _mixing_fake(monkeypatch)  # the proposal must cite a converged fit (D190)
    t = make_tokens("ws_abc")
    sid = freeze_dataset(make_dataset(), t["ws"])
    common = ["--engine", "meridian", "--snapshot", sid, "-w", t["ws"], "--token", t["agent"]]
    spec1 = _converging_spec(tmp_path)
    spec2 = _converging_spec(tmp_path, holdout={"last_n_periods": 2})
    code, a = cli("fit", "--spec", spec1, *common)
    code, b = cli("fit", "--spec", spec2, *common)
    assert b["data"]["new_model"] and b["data"]["same_result_as"] is None
    with session_scope() as s:
        set_budget(s, t["ws"], "ch0", 1000.0, date(2026, 1, 1), source="test")
        p = decisions.create(
            s,
            t["ws"],
            scoped(Actor(kind="agent", id="fitter"), t["ws"]),
            ProposalIn(
                payload=BudgetChange(
                    changes=[
                        ChannelBudget(channel="ch0", current_daily=1000.0, proposed_daily=1050.0)
                    ],
                    effective_from="2099-01-01",
                ),
                evidence_run_ids=[b["data"]["run_id"]],
                reason="test",
            ),
        )
    code, c = cli("fit", "--spec", spec1, *common)
    d = c["data"]
    assert d["cache_hit"] is True and fake.calls == 2  # C cost nothing
    assert d["result_hash"] == a["data"]["result_hash"]
    assert d["same_result_as"] is None and d["new_model"] is True
    admin = Actor(kind="user", id="admin@example.com")
    with session_scope() as s:
        assert latest_fit(s, t["ws"]).id == d["run_id"]
        assert decisions.get_proposal(s, p.id, admin).status == "expired"


# --------------------------------------- replay after a mapping change (D160)
@pytest.mark.db
def test_a_caliper_run_from_another_input_mapping_isnt_replayed(db_engine, tmp_path):
    pytest.importorskip("_caliper_engine")
    from caliper.db import session_scope
    from caliper.db.models import Run

    t = make_tokens("ws_mapping")
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--spec", _spec_file(tmp_path), "--snapshot", sid, "-w", t["ws"],
        "--token", t["agent"],
    )  # fmt: skip
    assert code == 0, env
    run_id = env["data"]["run_id"]
    code, again = cli("replay", run_id)
    assert code == 0 and again["data"]["match"] is True
    with session_scope() as s:  # as a run recorded before the mapping version was
        row = s.get(Run, run_id)
        m = dict(row.manifest)
        m["params"] = {k: v for k, v in m["params"].items() if k != "input_mapping"}
        row.manifest = m
    code, old = cli("replay", run_id)
    assert code == 1 and old["errors"][0]["code"] == "E_RUN_INCOMPATIBLE", old
    assert "input mapping 1" in old["errors"][0]["message"]


# ----------------------------- a worker killed while waiting on Modal (D163)
class KilledWhileWaiting(FakeRemote):
    """The first call starts on Modal (app and call ids known), then the worker dies while
    waiting on it. Later calls fit normally."""

    def __call__(self, engine, spec_json, dataset_npz):  # noqa: ANN001, ANN204
        if self.calls == 0:
            self.calls += 1
            engine.started_remote("ap-orphan", "fc-orphan")
            raise KeyboardInterrupt  # stands in for SIGKILL: nothing after this runs
        return super().__call__(engine, spec_json, dataset_npz)


def _dispatches(run_id: str) -> list[tuple[str, str | None]]:
    from sqlalchemy import select

    from caliper.db import session_scope
    from caliper.db.models import ComputeDispatch

    with session_scope() as s:
        rows = s.scalars(
            select(ComputeDispatch)
            .where(ComputeDispatch.run_id == run_id)
            .order_by(ComputeDispatch.started_at)
        ).all()
        return [(r.status, r.provider_ref) for r in rows]


def _orphan(db_engine, job_id: str, attempts: int | None = None) -> None:  # noqa: ANN001
    from datetime import UTC, datetime

    from sqlalchemy.orm import Session

    from caliper import jobs
    from caliper.db.models import Job

    with Session(db_engine) as s:
        job = s.get(Job, job_id)
        assert job.status == "running"  # the dead worker's claim
        job.heartbeat_at = datetime.now(UTC) - jobs.STALE_AFTER * 2
        if attempts is not None:
            job.attempts = attempts
        s.commit()


def _killed_fit_job(monkeypatch, tmp_path, prefix: str):  # noqa: ANN001, ANN202
    from caliper import jobs
    from caliper_adapters import compute

    fake = install_fake(monkeypatch, KilledWhileWaiting())
    cancelled: list[str] = []
    monkeypatch.setattr(compute, "_cancel_remote", lambda ref: cancelled.append(ref) or True)
    t = make_tokens(prefix)
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "--async", "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    run_id, job_id = env["data"]["run_id"], env["data"]["job_id"]
    with pytest.raises(KeyboardInterrupt):
        jobs.work_one(["fit"])
    # what the dead worker left: its claim, and the call it was waiting on, written down
    assert _dispatches(run_id) == [("dispatched", "ap-orphan")]
    return fake, cancelled, run_id, job_id


@pytest.mark.db
def test_a_call_orphaned_by_a_killed_worker_is_recorded_before_the_retry(
    monkeypatch, compute_on, db_engine, tmp_path
):
    from caliper import jobs

    fake, cancelled, run_id, job_id = _killed_fit_job(monkeypatch, tmp_path, "ws_killed")
    _orphan(db_engine, job_id)
    info = jobs.work_one(["fit"])  # reclaims it: settles the orphaned call, then retries
    assert info["job_id"] == job_id and info["status"] == "succeeded" and info["attempts"] == 2
    assert cancelled == ["fc-orphan"] and fake.calls == 2
    code, shown = cli("runs", "show", run_id)
    m = shown["data"]["manifest"]
    assert m["status"] == "succeeded" and len(m["compute_calls"]) == 2
    orphan = m["compute_calls"][0]
    assert orphan["provider_ref"] == "ap-orphan" and orphan["estimated_usd"] >= 0
    assert [s for s, _ in _dispatches(run_id)] == ["reconciled", "recorded"]


@pytest.mark.db
def test_a_call_orphaned_on_the_last_attempt_is_recorded_on_the_failed_run(
    monkeypatch, compute_on, db_engine, tmp_path
):
    from caliper import jobs

    fake, cancelled, run_id, job_id = _killed_fit_job(monkeypatch, tmp_path, "ws_killedlast")
    _orphan(db_engine, job_id, attempts=jobs.MAX_ATTEMPTS)
    assert jobs.work_one(["fit"]) is None  # nothing left to run
    assert fake.calls == 1 and cancelled == ["fc-orphan"]
    assert _run_status(run_id) == ("failed", 1)
    ((_, _, payload),) = _audit(run_id, "fit.fail")
    assert payload["compute_calls"] == 1
    assert _dispatches(run_id) == [("reconciled", "ap-orphan")]


@pytest.mark.db
def test_an_exhausted_orphan_is_failed_properly_by_a_fresh_worker(
    monkeypatch, compute_on, db_engine, tmp_path
):
    """A new worker process, with no plugins loaded yet, still runs the fit's reclaim and
    failure hooks: the run is failed and audited, not left running."""
    import os
    import subprocess
    import sys

    from caliper import jobs

    install_fake(monkeypatch)
    t = make_tokens("ws_fresh")
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "--async", "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    run_id, job_id = env["data"]["run_id"], env["data"]["job_id"]
    from sqlalchemy.orm import Session

    with Session(db_engine) as s:  # a worker claimed it and died
        assert jobs.claim(s, ["fit"]).id == job_id
        s.commit()
    _orphan(db_engine, job_id, attempts=jobs.MAX_ATTEMPTS)
    probe = (
        "from caliper import jobs; assert 'fit' not in jobs.ON_FAILURE; "
        "print(jobs.work_one(['fit']))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], env=dict(os.environ), capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    with Session(db_engine) as s:
        info = jobs.get(s, job_id)
    assert info["status"] == "failed" and "stopped responding" in info["error"]
    assert _run_status(run_id) == ("failed", 0)
    assert len(_audit(run_id, "fit.fail")) == 1


# ------------------------------------------ storage fails after a paid fit (D163)
@pytest.mark.db
def test_a_storage_failure_after_a_paid_fit_keeps_the_call(
    monkeypatch, compute_on, db_engine, tmp_path
):
    import caliper.storage

    install_fake(monkeypatch)

    def broken(run_id, draws):  # noqa: ANN001, ANN202
        raise OSError("object store unreachable")

    monkeypatch.setattr(caliper.storage, "put_draws", broken)
    t = make_tokens("ws_store")
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid,
        "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 1 and env["errors"][0]["code"] == "E_FIT_FAILED", env
    assert "object store unreachable" in env["errors"][0]["message"]
    run_id = re.search(r"Run (\S+) is marked failed", env["errors"][0]["hint"]).group(1)
    assert _run_status(run_id) == ("failed", 1)


# ----------------------------- what counts as the same model (D164, review)
def _converging_spec(tmp_path, **kw) -> str:  # noqa: ANN001
    return _spec_file(
        tmp_path, **{"sampler": {"chains": 4, "warmup": 100, "draws": 500, "seed": 7}, **kw}
    )


@pytest.mark.db
def test_the_same_estimates_with_a_new_convergence_verdict_are_a_new_model(
    monkeypatch, compute_on, db_engine, tmp_path
):
    """A cached fit re-diagnosed after a fix (Meridian's fixed slope_m, D162) has the same
    estimates but a new verdict: it's a new model, not `same_result_as` the old one."""
    from caliper.db import session_scope
    from caliper.queries import latest_fit
    from caliper_adapters.meridian import MeridianEngine

    fake = FakeRemote()
    fake.extra_draws = {"slope_m": np.ones((4, 500, 2))}
    install_fake(monkeypatch, fake)
    t = make_tokens("ws_verdict")
    sid = freeze_dataset(make_dataset(), t["ws"])
    args = ["--engine", "meridian", "--spec", _converging_spec(tmp_path), "--snapshot", sid]
    args += ["-w", t["ws"], "--token", t["agent"]]
    with monkeypatch.context() as m:  # before the fix: slope_m wasn't known to be fixed
        m.setattr(MeridianEngine, "fixed_params", ())
        code, before = cli("fit", *args)
    assert code == 0 and before["data"]["diagnostics"]["converged"] is False
    code, after = cli("fit", *args)
    d = after["data"]
    assert d["cache_hit"] is True and fake.calls == 1
    assert d["result_hash"] == before["data"]["result_hash"]
    assert d["diagnostics"]["converged"] is True
    assert d["same_result_as"] is None and d["new_model"] is True
    with session_scope() as s:
        assert latest_fit(s, t["ws"]).id == d["run_id"]


@pytest.mark.db
def test_the_same_estimates_on_other_compute_are_a_new_model(
    monkeypatch, compute_on, db_engine, tmp_path
):
    install_fake(monkeypatch)
    t = make_tokens("ws_variant")
    sid = freeze_dataset(make_dataset(), t["ws"])
    args = ["--engine", "meridian", "--spec", _spec_file(tmp_path), "--snapshot", sid]
    args += ["-w", t["ws"], "--token", t["agent"]]
    code, cpu = cli("fit", *args)
    code, gpu = cli("fit", *args, "--gpu")
    assert code == 0, gpu
    assert gpu["data"]["result_hash"] == cpu["data"]["result_hash"]  # the fake ignores it
    assert gpu["data"]["same_result_as"] is None and gpu["data"]["new_model"] is True
