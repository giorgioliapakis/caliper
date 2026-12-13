"""`caliper report`: one command from a data folder to a plain-English report (D644).

Each step is the CLI command a person or an agent would run by hand, run as its own
process with `--json`, so every number in the report comes from a recorded, replayable
run (load, readiness, fit, trust report, re-plan and test advice) and the report names
them. Steps run in order; a step that fails ends the pipeline, and the report says which
step failed and what its error says.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Test-advice options passed to `caliper recommend-test`: the shipped confident re-plan
#: (D624) and the advice ranking (D643), with the command's defaults otherwise.
REPLAN_GATE = 0.8
#: Test candidates kept in the report's bundle (the ranking is advice, D643).
TOP_TESTS = 5


class StepFailedError(Exception):
    def __init__(self, step: str, envelope: dict[str, Any]):
        self.step = step
        self.envelope = envelope
        errs = envelope.get("errors") or []
        super().__init__(f"{step}: {errs[0]['message'] if errs else 'failed'}")


@dataclass
class Settings:
    source: Path
    workspace: str
    token: str | None
    spec_file: Path | None = None
    out: Path | None = None  # where the default spec is written (spec.json)
    trust: bool = True
    business_model: str | None = None
    calibrate: str = "auto"  # auto | off | window | test
    seed: int = 1
    #: the intake's goals and budget limits (`goals_from_intake`), or None (D646)
    goals: dict[str, Any] | None = None
    #: check the earlier predictions in `out` against this data first (D696)
    check: bool = True


def goals_from_intake(intake: Any, path: Path) -> dict[str, Any]:
    """What `caliper report --intake` takes from the intake (`caliper.contracts.intake.Intake`):
    the targets, the budget limits and the channels whose spend is fixed (D646)."""
    g = intake.goals
    return {
        "intake": str(path),
        "target_roi": None if g is None else g.target_roi,
        "target_cost_per_kpi": None if g is None else g.target_cost_per_kpi,
        "monthly_budget": None if g is None else g.monthly_budget,
        "max_channel_growth": 1.5 if g is None else g.max_channel_growth,
        "min_channel_cut": 0.5 if g is None else g.min_channel_cut,
        "fixed_channels": sorted(c.name for c in intake.channels if c.fixed_budget),
    }


def plan_limits(goals: dict[str, Any], channels: list[str]) -> dict[str, Any]:
    """The budget limits for the model's channels: the `recommend-test` options and what
    the report says about them. A fixed channel the model doesn't have is named, not
    passed (the command would refuse it). When every channel is fixed nothing may move,
    and the monthly budget is left out: it couldn't be met by moving nothing."""
    fixed = [c for c in goals["fixed_channels"] if c in channels]
    unknown = [c for c in goals["fixed_channels"] if c not in channels]
    free = [c for c in channels if c not in fixed]
    if not free:
        args = ["--max-multiplier", "1", "--min-multiplier", "1"]
        budget = None
    else:
        args = [
            "--max-multiplier",
            f"{goals['max_channel_growth']:g}",
            "--min-multiplier",
            f"{goals['min_channel_cut']:g}",
        ]
        if fixed:
            args += ["--adjustable", ",".join(free)]
        budget = goals["monthly_budget"]
        if budget is not None:
            args += ["--cap-monthly", f"{budget:.10g}"]
    return {
        "args": args,
        "fixed": fixed,
        "fixed_not_in_model": unknown,
        "all_fixed": not free,
        "monthly_budget_used": budget,
    }


#: A runner takes a command's arguments (without --json) and the token, if the command
#: needs one, and returns its envelope.
Runner = Callable[[list[str], str | None], dict[str, Any]]


#: The `caliper` console script's entry point (`python -m caliper.cli.main` would import the
#: CLI module twice).
_ENTRY = "import sys; sys.argv[0] = 'caliper'; from caliper.cli.main import main; main()"


def cli(args: list[str], token: str | None = None) -> dict[str, Any]:
    """Run one `caliper` command with --json and return its envelope. stderr (progress)
    passes through to ours. The token goes in the child's environment (CALIPER_TOKEN), never
    on its command line, where other local users could read it."""
    cmd = [sys.executable, "-c", _ENTRY, *args, "--json"]
    env = {k: v for k, v in os.environ.items() if k != "CALIPER_TOKEN"}
    if token:
        env["CALIPER_TOKEN"] = token
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=None, text=True, env=env)
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        tail = (proc.stdout or "").strip().splitlines()[-3:]
        out = {
            "ok": False,
            "data": None,
            "warnings": [],
            "errors": [
                {
                    "code": "E_STEP_OUTPUT",
                    "message": f"`caliper {args[0]}` printed no envelope (exit "
                    f"{proc.returncode}): {' '.join(tail)}",
                    "hint": None,
                }
            ],
        }
    return out


@dataclass
class Collected:
    """Every step's envelope, in order, plus what the report is built from."""

    steps: list[dict[str, Any]] = field(default_factory=list)
    failed: dict[str, Any] | None = None
    dataset: dict[str, Any] = field(default_factory=dict)
    #: the intake's goals and the limits the budget shift used (D646), or None
    goals: dict[str, Any] | None = None

    def bundle(self, st: Settings, generated_on: str) -> dict[str, Any]:
        """What the report is rendered from (`render.build`), recorded in the report run."""
        out = {
            "generated_on": generated_on,
            "source": str(st.source),
            "workspace": st.workspace,
            "dataset": self.dataset,
            "steps": [_slim(x) for x in self.steps],
            "failed": None if self.failed is None else _slim(self.failed),
        }
        if self.goals is not None:  # absent without --intake, as before D646
            out["goals"] = self.goals
        return out

    def add(
        self, name: str, command: str | None, env: dict[str, Any], *, fatal: bool = True
    ) -> dict[str, Any]:
        self.steps.append(
            {
                "step": name,
                "command": command,
                "ok": bool(env.get("ok")),
                "data": env.get("data"),
                "warnings": env.get("warnings") or [],
                "errors": env.get("errors") or [],
            }
        )
        if not env.get("ok") and fatal:
            self.failed = self.steps[-1]
            raise StepFailedError(name, env)
        return env.get("data") or {}

    def get(self, name: str) -> dict[str, Any] | None:
        for s in self.steps:
            if s["step"] == name:
                return s
        return None


#: What the report reads from each step's data; the rest (a load's full validation report,
#: the advice's settings and loop terms) stays in that step's own run.
_KEEP = {
    "load": (
        "snapshot_id",
        "run_id",
        "first_day",
        "last_day",
        "days",
        "geos",
        "channels",
        "kpi_observed_share",
        "controls",
        "has_exposure",
    ),
    "advice": ("run_id", "decision", "today", "candidates", "headline", "advice_note", "gated"),
    "readiness": ("run_id", "status", "summary", "channels"),
    "fit": ("run_id", "diagnostics", "calibration", "data_snapshot_id", "result_hash"),
    "fit_not_converged": ("run_id", "diagnostics", "data_snapshot_id", "result_hash"),
    "estimates": ("run_id", "converged", "channels", "interval_calibration"),
    "validate": (),
    "check": ("ledger", "prediction_sets", "checked", "counted", "summary"),
}

#: What the report keeps of each checked forecast (`caliper check`'s `checked[]`).
_CHECK_KEEP = (
    "key",
    "plan",
    "issued_on",
    "window",
    "median",
    "ranges",
    "status",
    "data_end",
    "actual",
    "held",
    "side",
    "log_error",
    "plan_ran",
    "fit_converged",
    "checked_on",
)


def _slim(step: dict[str, Any]) -> dict[str, Any]:
    keep = _KEEP.get(step["step"])
    d = step.get("data")
    if keep is None or not isinstance(d, dict):
        return step
    d = {k: d[k] for k in keep if k in d}
    if step["step"] == "readiness":
        d["channels"] = [
            {k: c.get(k) for k in ("channel", "status", "action")} for c in d.get("channels") or []
        ]
    if step["step"] == "advice":
        d["candidates"] = [
            {
                "candidate": {"key": (c.get("candidate") or {}).get("key")},
                "sentence": c.get("sentence"),
                "worth_it": c.get("worth_it"),
            }
            for c in d.get("candidates") or []
        ]
        d["today"] = {"planned_spend": (d.get("today") or {}).get("planned_spend")}
    if step["step"] == "check":
        d["checked"] = [
            {
                **{k: e.get(k) for k in _CHECK_KEEP},
                "spend": None
                if e.get("spend") is None
                else {
                    k: e["spend"].get(k)
                    for k in ("total_change", "mix_distance", "unassumed", "close")
                },
            }
            for e in d.get("checked") or []
        ]
    if step["step"] == "estimates" and isinstance(d.get("interval_calibration"), dict):
        d["interval_calibration"] = {
            k: d["interval_calibration"].get(k) for k in ("version", "engine", "scheme")
        }
    return {**step, "data": d}


def _write_spec(spec, out: Path | None, name: str = "spec.json") -> Path:
    """The default spec as a file the fit reads, kept beside the report so it can be refit."""
    import tempfile

    if out is None:
        out = Path(tempfile.mkdtemp(prefix="caliper-report-"))
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    path.write_text(spec.model_dump_json(indent=2) + "\n")
    return path


def _manifest(source: Path):
    import yaml

    from caliper.contracts.data import DataManifest
    from caliper.data.source import MANIFEST_FILE

    return DataManifest.model_validate(yaml.safe_load((source / MANIFEST_FILE).read_text()))


def step_warnings(got: Collected) -> list[dict[str, Any]]:
    """Every step's warnings, each once (a load validates again, so its warnings repeat
    validate's), and a `W_<STEP>_FAILED` for a step allowed to fail (the trust report)."""
    out, seen = [], set()
    for x in got.steps:
        if not x.get("ok") and x is not got.failed:
            for e in x.get("errors") or [{}]:
                out.append(
                    {
                        "code": f"W_{x['step'].upper()}_FAILED",
                        "message": f"{x['step']} failed: {e.get('message') or e.get('code')}",
                        "hint": e.get("hint"),
                    }
                )
        for w in x.get("warnings") or []:
            if x["step"] == "check" and w.get("code") == "W_CHECK_DATA":
                continue  # the same data's warnings, already listed by validate
            if (w.get("code"), w.get("message")) in seen:
                continue
            seen.add((w.get("code"), w.get("message")))
            out.append(
                {
                    "code": w.get("code") or "W_STEP",
                    "message": f"{x['step']}: {w.get('message')}",
                    "hint": w.get("hint"),
                }
            )
    return out


#: The files the loader reads as the experiments table (`caliper.data.source`).
EXPERIMENT_FILES = ("experiments.parquet", "experiments.csv")


def has_experiments(source: Path) -> bool:
    return source.is_dir() and any((source / f).is_file() for f in EXPERIMENT_FILES)


def has_predictions(out: Path | None) -> bool:
    """Whether a report folder holds a predictions file an earlier report wrote (D693)."""
    from caliper.contracts.forecast import Predictions

    if out is None or not out.is_dir():
        return False
    for f in [out / "predictions.json", *sorted((out / "predictions").glob("*.json"))]:
        try:
            Predictions.model_validate_json(f.read_text())
            return True
        except (OSError, ValueError):
            continue
    return False


def _converged(fit: dict[str, Any]) -> bool | None:
    return (fit.get("diagnostics") or {}).get("converged")


def run(st: Settings, runner: Runner = cli, log: Callable[[str], None] | None = None) -> Collected:
    """Run every step. Returns what was collected; on a failed step, `failed` is set and
    the later steps didn't run (the trust report excepted: without it the report still has
    the estimates, the re-plan and the advice, and says the grades are missing)."""
    from caliper.brand_report.spec import default_spec

    log = log or (lambda m: sys.stderr.write(f"caliper report: {m}\n"))
    got = Collected()
    if st.goals is not None:  # the limits are filled in once the model's channels are known
        got.goals = {**st.goals, "limits": None}
    ws = ["-w", st.workspace]
    src = str(st.source)

    def step(name: str, args: list[str], *, token: bool = False, fatal: bool = True):
        log(name)
        tok = st.token if token else None
        shown = "caliper " + " ".join(args) + (" --token <token>" if tok else "")
        return got.add(name, shown, runner(args, tok), fatal=fatal)

    def spec_step(path: Path, origin: str, dropped: list[str], retried: bool = False) -> None:
        data = {
            "origin": origin,
            "file": str(path),
            "spec": json.loads(path.read_text()),
            "dropped_channels": dropped,
            "retried": retried,
        }
        for x in got.steps:
            if x["step"] == "spec":
                x["data"] = data
                return
        got.steps.append(
            {
                "step": "spec",
                "command": None,
                "ok": True,
                "data": data,
                "warnings": [],
                "errors": [],
            }
        )

    try:
        step("validate", ["data", "validate", src])
        if st.check and has_predictions(st.out):
            # the folder's earlier predictions against this data, before this report adds
            # its own (D696): re-forecast under the spend that ran, scored, kept in checks.json
            step("check", ["check", str(st.out), src, "--as-run", *ws], token=True, fatal=False)
        man = _manifest(st.source)
        got.dataset = {
            "brand": man.brand,
            "reporting_currency": man.reporting_currency,
            "kpi": man.kpi.name,
            "kpi_is_revenue": bool(man.kpi.is_revenue),
            "revenue_per_kpi": None if man.kpi.is_revenue else man.kpi.revenue_per_kpi,
            "geo_unit": man.geo_unit,
        }
        load = step("load", ["data", "load", src, *ws], token=True)
        snap = load["snapshot_id"]
        step("readiness", ["readiness", *ws, "--snapshot", snap])
        dropped = [
            c["channel_id"]
            for c in load.get("channels") or []
            if not (c.get("spend_in_geos") or 0) > 0
        ]
        if st.spec_file is None and len(dropped) == len(load.get("channels") or []):
            got.add(
                "spec",
                None,
                {
                    "ok": False,
                    "errors": [
                        {
                            "code": "E_CHANNEL_NO_SPEND",
                            "message": "no channel has any spend in the loaded data, so there "
                            "is nothing to model",
                            "hint": "Check media_daily: spend in the complete dates, in known "
                            "regions (skill prepare-data).",
                        }
                    ],
                },
            )
        if st.spec_file is not None:
            spec_path, origin, dropped = st.spec_file, "given", []
        else:
            spec_path, origin = (
                _write_spec(default_spec(man, load, seed=st.seed), st.out),
                "default",
            )
        spec_step(spec_path, origin, dropped)
        scope = None
        if st.calibrate in ("window", "test"):
            scope = st.calibrate
        elif st.calibrate == "auto" and has_experiments(st.source):
            scope = "window"
        cal = ["--calibrate", "--calibrate-scope", scope] if scope else []

        def fit_with(path: Path) -> dict[str, Any]:
            return step(
                "fit",
                [
                    "fit",
                    "--spec",
                    str(path),
                    "--snapshot",
                    snap,
                    *cal,
                    *ws,
                    "--reason",
                    "caliper report",
                ],
                token=True,
            )

        fit = fit_with(spec_path)
        if st.spec_file is None and _converged(fit) is False:
            # first-fit, step 4: a fit that misses convergence gets another seed, once; the
            # first stays recorded and the report names it (D644)
            got.steps[-1]["step"] = "fit_not_converged"
            log(f"fit didn't converge with seed {st.seed}; refitting with seed {st.seed + 1}")
            path = _write_spec(
                default_spec(man, load, seed=st.seed + 1), st.out, f"spec-seed{st.seed + 1}.json"
            )
            spec_step(path, origin, dropped, retried=True)
            fit = fit_with(path)
        fit_id = fit["run_id"]
        est = step("estimates", ["runs", "show", fit_id, "--estimates"])
        advice = [
            "recommend-test",
            fit_id,
            "--gate",
            str(REPLAN_GATE),
            "--top",
            str(TOP_TESTS),
        ]
        lim: dict[str, Any] | None = None
        if st.goals is not None:
            lim = plan_limits(st.goals, sorted((est.get("channels") or {}).keys()))
            got.goals = {**st.goals, "limits": lim}
        if lim is not None and lim["monthly_budget_used"] is not None:
            # a budget the plan can't meet (below fixed spend plus every cut at its limit) is
            # refused; the report then plans within today's total and says why (D646)
            step("advice_budget", [*advice, *lim["args"], *ws], token=True, fatal=False)
            last = got.steps[-1]
            if last["ok"]:
                last["step"] = "advice"
            else:
                errs = last["errors"]
                lim["budget_refused"] = errs[0].get("message") if errs else "refused"
                lim["monthly_budget_used"] = None
                cap = lim["args"].index("--cap-monthly")
                lim["args"] = lim["args"][:cap] + lim["args"][cap + 2 :]
                step("advice", [*advice, *lim["args"], *ws], token=True)
        else:
            step("advice", [*advice, *(lim["args"] if lim else []), *ws], token=True)
        adv = got.get("advice")
        adv_id = ((adv or {}).get("data") or {}).get("run_id") if (adv or {}).get("ok") else None
        if adv_id and _converged(fit) is not False:
            # dated predictions a later dataset can check (D693); an unconverged fit makes none
            step("forecast", ["forecast", adv_id, *ws], token=True, fatal=False)
            # the standard budget what-ifs (D700)
            step("scenario", ["scenario", adv_id, *ws], token=True, fatal=False)
        if st.trust:
            bm = ["--business-model", st.business_model] if st.business_model else []
            step("trust", ["trust", "run", fit_id, *bm, *ws], token=True, fatal=False)
    except StepFailedError:
        pass
    return got
