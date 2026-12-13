"""The prepare-budget-proposal skill's commands and example, run exactly as written: read
the fit's estimates, the caps, record the ledger (with an admin's token), dry-run the
example proposal, submit it and find it pending."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest
from adapter_fixtures import cli, freeze_dataset, make_dataset, make_spec, make_tokens
from typer.testing import CliRunner

from caliper.contracts.proposal import ProposalIn

SKILL = (
    Path(__file__).resolve().parents[2]
    / ".agents"
    / "skills"
    / "prepare-budget-proposal"
    / "SKILL.md"
)

pytestmark = pytest.mark.db


def _blocks(lang: str) -> list[str]:
    return re.findall(rf"```{lang}\n(.*?)```", SKILL.read_text(), flags=re.S)


def test_the_example_proposal_matches_the_schema_the_skill_links():
    (example,) = _blocks("json")
    ProposalIn.model_validate_json(example.replace("<fit_run_id>", "fit_x"))
    (link,) = set(re.findall(r"\]\(([^)]*proposal_in\.schema\.json)\)", SKILL.read_text()))
    assert (SKILL.parent / link).resolve().is_file()


def test_prepare_budget_proposal_skill_end_to_end(db_engine, tmp_path, monkeypatch, compute_on):
    """A quick fit that didn't converge can't back the proposal (D190); a converged fit
    of the current model (a fake Meridian fit, whose draws mix) can."""
    pytest.importorskip("_caliper_engine")
    import numpy as np
    from adapter_fixtures import FakeRemote, install_fake

    from caliper.cli.main import app

    t = make_tokens("ws_propose")
    channels = ["meta", "google_search"]
    sid = freeze_dataset(make_dataset(channels=channels), t["ws"])
    spec = make_spec(exposure=False, sampler={"chains": 2, "warmup": 100, "draws": 50, "seed": 1})
    spec = spec.model_copy(
        update={
            "channels": [
                c.model_copy(update={"name": n, "spend_column": n})
                for c, n in zip(spec.channels, channels, strict=True)
            ]
        }
    )
    (tmp_path / "spec.json").write_text(spec.model_dump_json())
    code, fit = cli(
        "fit", "--spec", str(tmp_path / "spec.json"), "--snapshot", sid,
        "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 0 and fit["data"]["diagnostics"]["converged"] is False, fit
    quick_fit = fit["data"]["run_id"]

    fake = FakeRemote()
    fake.extra_draws = {"slope_m": np.ones((4, 500, 2))}
    install_fake(monkeypatch, fake)
    converging = spec.model_copy(
        update={
            "sampler": spec.sampler.model_validate(
                {"chains": 4, "warmup": 100, "draws": 500, "seed": 7}
            )
        }
    )
    (tmp_path / "spec_ref.json").write_text(converging.model_dump_json())
    code, fit = cli(
        "fit", "--engine", "meridian", "--spec", str(tmp_path / "spec_ref.json"),
        "--snapshot", sid, "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 0 and fit["data"]["diagnostics"]["converged"] is True, fit

    monkeypatch.chdir(tmp_path)
    values = {
        "<token>": t["agent"],
        "<workspace-id>": t["ws"],
        "<admin_token>": t["admin"],
        "<fit_run_id>": fit["data"]["run_id"],
    }
    (example,) = _blocks("json")
    for k, v in values.items():
        example = example.replace(k, v)
    Path("proposal.json").write_text(example)

    unconverged = Path("unconverged.json")
    unconverged.write_text(example.replace(values["<fit_run_id>"], quick_fit))
    code, refused = cli(
        "proposals", "create", str(unconverged), "-w", t["ws"], "--dry-run", "--token", t["agent"]
    )
    codes = {e["code"] for e in refused["errors"]}  # no ledger yet either: H_NO_BASELINE too
    assert code != 0 and "E_EVIDENCE_NOT_CONVERGED" in codes, refused

    env: dict[str, str] = {}
    out: dict[str, dict] = {}
    for block in _blocks("bash"):
        for line in block.strip().splitlines():
            line = line.strip()
            for k, v in values.items():
                line = line.replace(k, v)
            assert "<" not in line, f"unfilled placeholder in {line!r}"
            if line.startswith("export "):
                name, value = line.removeprefix("export ").split("=", 1)
                env[name] = value
                continue
            words = shlex.split(line)
            assert words[:3] == ["uv", "run", "caliper"], line
            res = CliRunner().invoke(app, words[3:], env=env)
            assert res.exit_code == 0, (line, res.stdout)
            got = json.loads(res.stdout)
            assert got["ok"], (line, got)
            out[" ".join(w for w in words[3:] if not w.startswith(("crf_", "ws_")))] = got

    shown = next(v for k, v in out.items() if k.startswith("runs show"))
    assert set(shown["data"]["channels"]) == set(channels)
    ledger = next(v for k, v in out.items() if k.startswith("budgets list"))
    on_record = {c["channel"]: c["daily"] for c in ledger["data"]["channels"]}
    proposed = ProposalIn.model_validate_json(Path("proposal.json").read_text())
    assert on_record == {c.channel: c.current_daily for c in proposed.payload.changes}
    dry = next(v for k, v in out.items() if "--dry-run" in k)
    assert [e["converged"] for e in dry["data"]["evidence"]] == [True]
    assert dry["data"]["within_caps"] is True
    listed = next(v for k, v in out.items() if k.startswith("proposals list"))
    (pending,) = listed["data"]
    assert pending["status"] == "pending" and pending["created_by"] == "agent:fitter"
    assert pending["evidence_run_ids"] == [fit["data"]["run_id"]]
