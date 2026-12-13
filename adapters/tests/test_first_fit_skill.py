"""The first-fit skill's commands, run exactly as written.

The skill follows first-load: its demo block exports the simulated world (with its KPI
tracking gap: the Caliper engine leaves those days out, D127), validates it and loads it
into the workspace (daily, as a brand's own data is). The skill's weekly spec is fitted
on that load with the default engine, on this machine (no Modal call at all), first as
the default newest load, then by snapshot id as a job. The optional Meridian reference
block (```sh) runs against a fake Modal on a complete-KPI load.

The fits run the skill's spec with a smaller sampler, so the test takes seconds; the
spec itself is checked as written.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest
from adapter_fixtures import cli, install_fake, make_tokens
from typer.testing import CliRunner

from caliper.contracts import ModelSpec

SKILL = Path(__file__).resolve().parents[2] / ".agents" / "skills" / "first-fit" / "SKILL.md"
#: The sampler the end-to-end fits use instead of the skill's 4 x 1000 x 1000.
QUICK = {"chains": 2, "warmup": 100, "draws": 100, "seed": 1}
#: "Today" for the demo's `--end yesterday` and the validator alike (`caliper.clock`), so
#: the test reads the same on any date. `sim/tests/test_export_clock.py` checks the
#: commands work unpinned and on other dates.
TODAY = "2026-10-17"

pytestmark = pytest.mark.db


def _blocks(text: str, lang: str) -> list[str]:
    return re.findall(rf"```{lang}\n(.*?)```", text, flags=re.S)


def _skill_spec() -> str:
    (example,) = _blocks(SKILL.read_text(), "json")
    return example


def _quick_spec(path: Path) -> ModelSpec:
    spec = ModelSpec.model_validate_json(_skill_spec())
    quick = spec.model_copy(update={"sampler": spec.sampler.model_validate(QUICK)})
    path.write_text(quick.model_dump_json())
    return spec


def test_skill_links_the_model_spec_schema():
    text = SKILL.read_text()
    (link,) = re.findall(r"\]\(([^)]*model_spec\.schema\.json)\)", text)
    assert (SKILL.parent / link).resolve().is_file()
    ModelSpec.model_validate_json(_skill_spec())


def test_skill_says_the_caliper_engine_is_the_default_and_meridian_optional():
    text = SKILL.read_text()
    main = "\n".join(_blocks(text, "bash"))
    assert "caliper fit --spec spec.json" in main
    assert "--engine" not in main  # the main path uses the default engine
    assert "--clean" not in main  # data readiness accepts is fitted as loaded
    (reference,) = _blocks(text, "sh")
    assert "--engine meridian" in reference


def _run(line: str, env: dict[str, str]) -> tuple[list[str], dict | None]:
    from caliper.cli.main import app

    words = shlex.split(line)
    assert words[:2] == ["uv", "run"] and words[2] in ("caliper", "caliper-sim"), line
    if words[2] == "caliper-sim":
        from caliper_sim.serve import main as sim

        assert sim(words[3:]) == 0, line
        return words[2:], None
    res = CliRunner().invoke(app, words[3:], env=env)
    out = json.loads(res.stdout) if "--json" in words else None
    assert res.exit_code == 0, (line, res.stdout, res.stderr if res.stderr_bytes else "")
    return words[3:], out


def _run_blocks(blocks: list[str], values: dict[str, str], env: dict[str, str]):
    outputs: list[tuple[list[str], dict | None]] = []
    for block in blocks:
        for line in block.strip().splitlines():
            line = line.strip()
            for k, v in values.items():
                line = line.replace(k, v)
            assert "<" not in line, f"unfilled placeholder in {line!r}"
            if line.startswith("export "):
                name, value = line.removeprefix("export ").split("=", 1)
                env[name] = value
                continue
            words, out = _run(line, env)
            outputs.append((words, out))
            data = (out or {}).get("data") or {}
            if words[:2] == ["data", "load"]:
                values["<snapshot_id>"] = data["snapshot_id"]
            elif "run_id" in data and "<run_id>" not in values:
                values["<run_id>"] = data["run_id"]
            if "job_id" in data:
                values["<job_id>"] = data["job_id"]
    return outputs


def test_first_fit_skill_end_to_end(monkeypatch, db_engine, tmp_path):
    """Readiness accepts the demo as loaded, KPI gap and all, and the default engine fits it
    without --clean and without Modal; the queued refit of the same inputs is labelled as
    the same result, not a new model."""
    pytest.importorskip("_caliper_engine")
    pytest.importorskip("caliper_sim")
    from caliper.datasets import load_snapshot
    from caliper.db import session_scope

    monkeypatch.setenv("CALIPER_TODAY", TODAY)
    fake = install_fake(monkeypatch)  # paid compute is off too: any Modal call would fail
    t = make_tokens("ws_skill")
    monkeypatch.chdir(tmp_path)
    spec = _quick_spec(Path("spec.json"))

    env: dict[str, str] = {}
    values = {"<token>": t["agent"], "<workspace-id>": t["ws"]}
    outputs = _run_blocks(_blocks(SKILL.read_text(), "bash"), values, env)

    by_cmd = {" ".join(words[:2]): out for words, out in outputs}
    snap = values["<snapshot_id>"]
    with session_scope() as s:
        observed = load_snapshot(s, snap).kpi_observed
    assert observed is not None and not observed.all()  # the tracking gap is in the load

    code, ready = cli("readiness", "-w", t["ws"], "--snapshot", snap)
    assert code == 0 and ready["ok"], ready

    fits = [out["data"] for words, out in outputs if words[0] == "fit"]
    fit = fits[0]  # no --snapshot: the newest load
    assert fit["engine"]["name"] == "caliper" and fit["engine"]["implementation"] == "rust"
    assert fit["data_snapshot_id"] == snap and fit["compute_calls"] == []
    assert fit["aggregation"]["to"] == "week" and fit["aggregation"]["weeks"] >= 50
    assert {e["channel"] for e in fit["estimates"]} == {c.name for c in spec.channels}
    assert fit["new_model"] is True and fit["same_result_as"] is None

    status = by_cmd["jobs status"]["data"]
    queued = fits[1]  # the queued fit by snapshot id: same inputs, same seed
    assert status["status"] == "succeeded" and status["run_id"] == queued["run_id"]
    assert queued["run_id"] != fit["run_id"]
    code, again = cli("runs", "show", queued["run_id"], "--estimates")
    assert code == 0 and again["data"]["same_result_as"] == fit["run_id"], again

    shown = by_cmd["runs show"]["data"]
    assert shown["run_id"] == fit["run_id"] and shown["data_snapshot_id"] == snap
    assert isinstance(shown["converged"], bool)
    for ch in spec.channels:
        for metric in ("roi", "mroi", "contribution"):
            e = shown["channels"][ch.name][metric]
            assert e["ci_low"] <= e["estimate"] <= e["ci_high"] and e["ci_level"] == 0.9
    assert by_cmd["replay " + values["<run_id>"]]["data"]["match"] is True
    assert fake.calls == 0  # nothing went to Modal


def test_the_optional_meridian_reference_block(monkeypatch, compute_on, db_engine, tmp_path):
    """The reference block, as written, against a fake Modal: the complete-KPI copy (the
    demo exported --clean) is loaded --no-promote and fitted by id, with one paid call and no
    problem from Meridian's fixed Hill slope, while the workspace's current data stays the
    real load with its gap."""
    pytest.importorskip("_caliper_engine")
    import numpy as np
    from adapter_fixtures import FakeRemote

    from caliper.data.load import latest_snapshot
    from caliper.db import session_scope
    from caliper_sim.serve import main as sim

    fake = FakeRemote()
    fake.extra_draws = {"slope_m": np.ones((QUICK["chains"], QUICK["draws"], 4))}
    install_fake(monkeypatch, fake)
    t = make_tokens("ws_skill_ref")
    monkeypatch.chdir(tmp_path)
    _quick_spec(Path("spec.json"))
    assert sim(["export", "--world", "us_dtc", "--out", "gappy"]) == 0
    code, env = cli("data", "load", "gappy", "-w", t["ws"])
    assert code == 0, env
    current = env["data"]["snapshot_id"]
    values = {"<workspace-id>": t["ws"]}
    run_env = {"CALIPER_TOKEN": t["agent"], "CALIPER_WORKSPACE": t["ws"]}
    outputs = _run_blocks(_blocks(SKILL.read_text(), "sh"), values, run_env)
    (load,) = [out for words, out in outputs if words[:2] == ["data", "load"]]
    assert load["data"]["promoted"] is False
    reference = load["data"]["snapshot_id"]
    assert reference != current
    data = outputs[-1][1]["data"]
    assert data["engine"]["name"] == "meridian" and fake.calls == 1
    assert data["data_snapshot_id"] == reference
    assert len(data["compute_calls"]) == 1 and data["cache_hit"] is False
    assert not any("slope_m" in p for p in data["diagnostics"]["problems"]), data["diagnostics"]
    with session_scope() as s:
        assert latest_snapshot(s, t["ws"]) == current  # still the real data


def test_the_demo_with_its_tracking_gap_is_refused_by_meridian(
    monkeypatch, compute_on, db_engine, tmp_path
):
    """Meridian can't mask the demo's KPI gap: refused before Modal, with a hint that names
    the default engine and no windowing option that doesn't exist."""
    pytest.importorskip("_caliper_engine")
    from caliper_sim.serve import main as sim

    fake = install_fake(monkeypatch)
    t = make_tokens("ws_skill_gap")
    _quick_spec(tmp_path / "spec.json")
    demo = tmp_path / "us_dtc"
    assert sim(["export", "--world", "us_dtc", "--out", str(demo)]) == 0
    code, env = cli("data", "load", str(demo), "-w", t["ws"])
    assert code == 0, env
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", str(tmp_path / "spec.json"),
        "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 1 and env["errors"][0]["code"] == "E_KPI_UNOBSERVED", env
    hint = env["errors"][0]["hint"]
    assert "--engine caliper" in hint and "window" not in hint
    assert fake.calls == 0
