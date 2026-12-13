"""`caliper expect` and the atlas quote in readiness and the plan (D221), on a small
hand-written atlas; and the lab's cap at the CLI (D218, D280)."""

from __future__ import annotations

import json

import pytest
import yaml
from typer.testing import CliRunner

runner = CliRunner()


def _cli(*args: str) -> tuple[int, dict]:
    from caliper.cli.main import app

    res = runner.invoke(app, [*args, "--json"])
    return res.exit_code, json.loads(res.stdout)


def _entry(bm: str, profile: str, programme: str, ape: float, variant: str = "sampled"):
    mmm = {
        "roi_ape": ape,
        "roi_ape_se": 0.02,
        "roi_coverage": 0.7,
        "roi_coverage_se": 0.05,
        "direction": 0.8,
        "direction_se": 0.04,
        "move_correct": 0.6,
        "move_correct_se": 0.05,
        "rank_spearman": 0.5,
        "rank_spearman_se": 0.06,
        "false_confidence": 0.1,
        "false_confidence_se": 0.03,
    }
    value, arms = {}, {"mmm": mmm}
    if programme != "none":
        value = {"pooled": {"d_roi_ape": -0.05, "d_roi_ape_se": 0.01, "d_move_correct": 0.04}}
        # the arm a brand with tests would use: the model with the tests pooled in
        arms["pooled"] = {**mmm, "roi_ape": ape / 2, "move_correct": None}
    return {
        "business_model": bm,
        "profile": profile,
        "variant": variant,
        "programme": programme,
        "n_worlds": 12,
        "arms": arms,
        "arms_converged": {},
        "value": value,
        "converged_share": 0.5,
        "fit_refused_share": 0.0,
    }


@pytest.fixture
def atlas(tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    entries = []
    for bm in ("dtc", "all"):
        for profile in ("small", "typical", "large", "hard"):
            for prog in ("none", "1x_big_clean_high", "3x_big_clean_high"):
                entries.append(_entry(bm, profile, prog, 0.3))
                entries.append(_entry(bm, profile, prog, 0.6, variant="off_model"))
    doc = {
        "atlas_version": "1",
        "generated": "2026-10-17T00:00:00+00:00",
        "set": "eval",
        "eval_manifest_hash": "0" * 64,
        "settings_hash": "1" * 64,
        "n_worlds": 96,
        "truth": "business",
        "business_models": {"dtc": "direct to consumer"},
        "arms_pending": {"calibrated": {"waits_for": "ms-core"}},
        "expectations": entries,
    }
    p = tmp_path / "atlas.json"
    p.write_text(json.dumps(doc))
    monkeypatch.setenv("CALIPER_ATLAS", str(p))
    return doc


def test_expect_from_an_explicit_profile(atlas) -> None:  # noqa: ANN001
    code, env = _cli(
        "expect",
        "--history-days",
        "730",
        "--geos",
        "30",
        "--channels",
        "6",
        "--kpi-type",
        "revenue",
        "--business-model",
        "an online shop on Shopify",
    )
    assert code == 0 and env["ok"], env["errors"]
    d = env["data"]
    assert d["matched"] == {**d["matched"], "business_model": "dtc", "profile": "typical"}
    assert d["matched"]["programme"] == "none" and d["matched"]["arm"] == "mmm"
    assert d["expectations"]["now"]["arms"]["mmm"]["roi_ape"] == 0.3
    assert d["expectations"]["off_model"]["arms"]["mmm"]["roi_ape"] == 0.6
    assert d["expectations"]["if_data_is_hard"]["profile"] == "hard"
    assert any("off by a median 30%" in s for s in d["summary"])
    assert any("geo test" in s for s in d["summary"])
    assert d["pending_arms"] == atlas["arms_pending"]


def test_expect_falls_back_to_all_models_with_a_warning(atlas) -> None:  # noqa: ANN001
    code, env = _cli(
        "expect", "--history-days", "300", "--geos", "5", "--channels", "4",
        "--business-model", "saas", "--experiments", "3",
    )  # fmt: skip
    assert code == 0, env
    d = env["data"]
    assert d["matched"]["business_model"] == "saas"
    assert d["matched"]["profile"] == "small"
    assert d["matched"]["programme"] == "3x_big_clean_high"
    assert d["expectations"]["now"]["business_model"] == "all"
    # a brand running tests is quoted the arm it would use, and the output says which
    assert d["matched"]["arm"] == "pooled"
    assert any("tests' results pooled in" in s and "median 15%" in s for s in d["summary"])
    assert not any("n/a of channels" in s for s in d["summary"])
    assert {w["code"] for w in env["warnings"]} == {"W_EXPECT"}


def test_expect_without_an_atlas(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setenv("CALIPER_ATLAS", str(tmp_path / "missing.json"))
    code, env = _cli("expect", "--history-days", "300")
    assert code != 0 and env["errors"][0]["code"] == "E_NO_ATLAS"


@pytest.fixture
def no_dispatch(monkeypatch):  # noqa: ANN001, ANN201
    """These tests must be refused at the CLI. If one ever gets past it, fail instead of
    starting a Modal batch (a fixed --cap 60 did, once the cap rose to $100: D280)."""
    from caliper_sim.lab import commands

    def refuse(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("the CLI let a cap test through to the runner")

    monkeypatch.setattr(commands, "run", refuse)


def test_lab_run_refuses_a_cap_over_the_approved_one(no_dispatch) -> None:  # noqa: ANN001
    from caliper_sim.lab import budget

    cap = str(budget.CAP_USD + 10)
    code, env = _cli("lab", "run", "--target", "modal", "--cap", cap)
    assert code != 0 and env["errors"][0]["code"] == "H_LAB_CAP"


@pytest.mark.parametrize("cap", ["nan", "inf", "-1"])
def test_lab_run_refuses_a_cap_that_is_not_a_finite_amount(cap: str, no_dispatch) -> None:  # noqa: ANN001
    code, env = _cli("lab", "run", "--target", "modal", "--cap", cap)
    assert code != 0 and env["errors"][0]["code"] == "E_LAB_CAP_INVALID"


def test_expect_refuses_an_atlas_not_built_from_the_eval_set(atlas, tmp_path, monkeypatch):  # noqa: ANN001, ANN201
    p = tmp_path / "dev.json"
    p.write_text(json.dumps({**atlas, "set": "dev"}))
    monkeypatch.setenv("CALIPER_ATLAS", str(p))
    code, env = _cli("expect", "--history-days", "300")
    assert code != 0 and env["errors"][0]["code"] == "E_ATLAS_NOT_EVAL"


def test_lab_run_progress_stays_off_stdout(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """stdout is one JSON envelope: progress goes to stderr."""
    from caliper.cli.main import app
    from caliper_sim.lab import commands
    from caliper_sim.lab.settings import DEFAULT

    monkeypatch.setenv("CALIPER_LAB_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(commands, "resolve", lambda *a, **k: ([], DEFAULT))
    res = runner.invoke(app, ["lab", "run", "--set", "dev", "--json"])
    env = json.loads(res.stdout)  # the whole of stdout is the envelope
    assert env["ok"], env
    assert "lab: 0 tasks" in res.stderr


@pytest.mark.db
def test_readiness_and_plan_quote_the_atlas_and_replay(  # noqa: ANN201
    tmp_path,
    db_engine,
    atlas,
    monkeypatch,  # noqa: ANN001
):
    pytest.importorskip("_caliper_engine")
    from caliper.config import SafetyCaps
    from caliper.db import session_scope
    from caliper.workspaces import ensure_workspace
    from caliper_sim.serve import main as sim

    ws = "ws_expect_quote"
    with session_scope() as s:
        ensure_workspace(s, ws, "Expect tests", SafetyCaps())
    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    demo = tmp_path / "demo"
    assert sim(["export", "--world", "us_dtc", "--n-days", "180", "--out", str(demo)]) == 0
    code, env = _cli("data", "load", "-w", ws, str(demo))
    assert code == 0, env["errors"]
    snap = env["data"]["snapshot_id"]

    code, ready = _cli("readiness", "-w", ws, "--snapshot", snap)
    assert code == 0, ready["errors"]
    q = ready["data"]["expectations"]
    assert q["matched"]["profile"] == "typical" and q["matched"]["arm"] == "mmm"
    assert q["now"]["arm"] == "mmm" and q["now"]["metrics"]["roi_ape"] == 0.3
    assert q["summary"]

    intake = tmp_path / "intake.yaml"
    intake.write_text(
        yaml.safe_dump(
            {
                "brand": "Northwind Goods",
                "business_model": "DTC",
                "regions": "US states",
                "kpis": [{"name": "revenue", "is_revenue": True, "source": "warehouse"}],
                "channels": [{"name": c["channel"]} for c in ready["data"]["channels"]],
            }
        )
    )
    code, plan = _cli("plan", "-w", ws, "--intake", str(intake), "--snapshot", snap, "--write")
    assert code == 0, plan["errors"]
    assert plan["data"]["expectations"]["matched"]["business_model"] == "dtc"
    md = (tmp_path / "measurement-plan.md").read_text()
    assert "What to expect (from the expectations atlas)" in md

    # replay quotes what was recorded, even with the atlas gone
    monkeypatch.setenv("CALIPER_ATLAS", str(tmp_path / "gone.json"))
    for run in (ready["data"]["run_id"], plan["data"]["run_id"]):
        code, out = _cli("replay", run)
        assert code == 0 and out["data"]["match"] is True, out


def test_a_dev_atlas_never_overwrites_the_eval_atlas(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from caliper_sim.lab import commands, report

    monkeypatch.setattr(commands, "ATLAS_DIR", tmp_path / "atlas")
    monkeypatch.setattr(commands, "records_for", lambda *a: [{"settings_hash": "h"}])
    monkeypatch.setattr(commands, "upgrade_records", lambda recs: recs)
    wrote = {}
    monkeypatch.setattr(report, "write", lambda recs, out, meta: wrote.update(out=out, meta=meta))
    code, env = _cli("lab", "atlas", "--set", "dev")
    assert code == 0, env
    assert wrote["out"] == tmp_path / "atlas" / "dev" and wrote["meta"]["set"] == "dev"


def test_a_dev_atlas_refuses_an_out_that_is_the_eval_atlas(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    from caliper_sim.lab import commands, report

    monkeypatch.setattr(commands, "ATLAS_DIR", tmp_path / "atlas")
    monkeypatch.setattr(commands, "records_for", lambda *a: [{"settings_hash": "h"}])
    monkeypatch.setattr(commands, "upgrade_records", lambda recs: recs)
    monkeypatch.setattr(report, "write", lambda *a: pytest.fail("wrote an atlas"))
    (tmp_path / "atlas").mkdir()
    monkeypatch.chdir(tmp_path)
    code, env = _cli("lab", "atlas", "--set", "dev", "--out", "./atlas/../atlas")
    assert code != 0 and env["errors"][0]["code"] == "E_LAB_ATLAS_OUT"


def test_refused_and_too_slow_brands_are_said_separately() -> None:
    from caliper.expect import sentences

    e = _entry("dtc", "large", "none", 0.3)
    e.update(fit_refused_share=0.05, too_slow_share=0.4)
    text = " ".join(sentences(e, "large dtc brands"))
    assert "refused 5%" in text and "40% were too slow" in text
    e.update(fit_refused_share=0.0, too_slow_share=0.0)
    text = " ".join(sentences(e, "large dtc brands"))
    assert "refused" not in text and "too slow" not in text
