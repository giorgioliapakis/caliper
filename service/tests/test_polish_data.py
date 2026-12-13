"""Polish from the M2 acceptance run on the demo brand: how a channel's spend
ends (validator and readiness agree), history thresholds, recently launched
channels, the plan reading the intake's budget answers, and unknown intake keys."""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pytest
import yaml
from data_kit import DAYS, base, day, write
from typer.testing import CliRunner

from caliper.contracts.intake import Intake, unknown_keys
from caliper.data import to_dataset, validate
from caliper.data.rules import LATE_DATA_DAYS, spend_end
from caliper.engines import MMMDataset
from caliper.plan import BUDGET_ACTIONS, build_plan
from caliper.readiness import (
    MIN_DAYS_GREEN,
    RECORD_BUDGETS,
    ChannelReadiness,
    Check,
    ReadinessReport,
    assess,
)


# ---------------------------------------------------------------- how spend ends
def test_spend_end_rule() -> None:
    on = np.ones(60)
    assert spend_end(on) is None
    late = on.copy()
    late[-2:] = 0
    assert spend_end(late).kind == "late" and spend_end(late).days == 2
    dark = on.copy()
    dark[-22:] = 0
    assert spend_end(dark).kind == "dark" and spend_end(dark).days == 22
    # a flighted channel quiet for a few days is between flights, not late
    flighted = np.tile([1.0] * 7 + [0.0] * 7, 5)[:60]
    flighted[-3:] = 0
    assert spend_end(flighted) is None
    # ... but quiet for longer than a week at the end it has gone dark (the
    # acceptance run: TikTok, flighted, silent for 22 days, wasn't flagged)
    flighted[-22:] = 0
    assert spend_end(flighted).kind == "dark"
    assert spend_end(np.zeros(60)) is None
    edge = on.copy()
    edge[-LATE_DATA_DAYS:] = 0
    assert spend_end(edge).kind == "late"
    edge[-LATE_DATA_DAYS - 1 :] = 0
    assert spend_end(edge).kind == "dark"


def _flighted_tv(t, last_day):  # noqa: ANN001, ANN202
    """TV on alternate weeks, nothing from `last_day` on."""
    t["media_daily"] = [
        r
        for r in t["media_daily"]
        if r["channel_id"] != "tv"
        or (((r["date"] - day(0)).days // 7) % 2 == 0 and r["date"] < day(last_day))
    ]


@pytest.mark.parametrize(
    ("case", "expect"),
    [
        ("meta_late", {"meta": "W_DATA_CHANNEL_ENDS_EARLY"}),
        ("meta_dark", {"meta": "W_DATA_CHANNEL_WENT_DARK"}),
        ("tv_flight_gap", {}),
        ("tv_dark", {"tv": "W_DATA_CHANNEL_WENT_DARK"}),
    ],
)
def test_validator_and_readiness_agree_on_how_spend_ends(tmp_path, case, expect) -> None:  # noqa: ANN001
    m, t = base()
    if case == "meta_late":
        t["media_daily"] = [
            r for r in t["media_daily"] if r["channel_id"] != "meta" or r["date"] < day(DAYS - 2)
        ]
    elif case == "meta_dark":
        t["media_daily"] = [
            r for r in t["media_daily"] if r["channel_id"] != "meta" or r["date"] < day(DAYS - 22)
        ]
    elif case == "tv_flight_gap":
        _flighted_tv(t, DAYS)  # last flight ends 7 days before the end: a normal gap
    else:
        _flighted_tv(t, DAYS - 22)
    report, src = validate(write(tmp_path / "d", m, t))
    assert report.ok
    ends = {
        f.examples[0]["channel_id"]: f.code
        for f in report.findings
        if f.code in ("W_DATA_CHANNEL_ENDS_EARLY", "W_DATA_CHANNEL_WENT_DARK")
    }
    assert ends == expect
    for f in report.findings:
        if f.code in expect.values():
            assert f.hint and "context/data-sources.md" in f.hint
    r = assess(to_dataset(src, report.manifest))
    recent = {c.channel: next(k for k in c.checks if k.name == "recent_spend") for c in r.channels}
    assert {c for c, k in recent.items() if k.status != "green"} == set(expect)
    for c, code in expect.items():
        k = recent[c]
        assert k.status == "amber"
        if code == "W_DATA_CHANNEL_ENDS_EARLY":
            assert "may not have arrived" in k.explanation
        else:
            assert "paused" in k.explanation and f"last {int(k.value)} days" in k.explanation


# ---------------------------------------------------------------- history
def _ds(days: int, channels: dict[str, np.ndarray], seed: int = 0) -> MMMDataset:
    rng = np.random.default_rng(seed)
    G = 4
    pop = np.array([4e6, 3e6, 2e6, 1e6])
    share = pop / pop.sum()
    national = np.column_stack([channels[c] for c in channels])  # (T, C)
    spend = share[:, None, None] * national[None] * rng.lognormal(0, 0.2, (G, days, len(channels)))
    kpi = share[:, None] * 5e4 * rng.lognormal(0, 0.05, (G, days)) + 1.5 * spend.sum(axis=2)
    return MMMDataset(
        dates=[date(2024, 1, 1) + timedelta(days=i) for i in range(days)],
        geos=[f"g{i}" for i in range(G)],
        channels=list(channels),
        kpi=kpi,
        spend=spend,
        population=pop,
    )


def _pulsed(days: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.lognormal(0, 0.5, days // 7 + 1).repeat(7)[:days] * 1000


def _history(r: ReadinessReport, name: str) -> Check:
    ch = next(c for c in r.channels if c.channel == name)
    return next(k for k in ch.checks if k.name == "history")


def test_a_year_of_full_weeks_is_green_and_the_message_agrees() -> None:
    assert MIN_DAYS_GREEN == 364  # 52 full weeks: the model is weekly
    for days, status in ((364, "green"), (363, "amber")):
        h = _history(assess(_ds(days, {"a": _pulsed(days)})), "a")
        assert (h.value, h.status) == (days, status)
        assert f"aim for {MIN_DAYS_GREEN}+" in h.explanation


def test_history_runs_to_the_end_of_the_data() -> None:
    # the acceptance run: Pinterest stopped 2 days before the end of a 365-day
    # export and was shown "363 days of spend history (aim for 365+)" in amber
    s = _pulsed(365)
    s[-2:] = 0
    h = _history(assess(_ds(365, {"a": _pulsed(365, seed=2), "b": s})), "b")
    assert (h.value, h.status) == (365, "green")


def test_a_recently_launched_channel_isnt_told_to_backfill() -> None:
    days = 400
    late = _pulsed(days, seed=3)
    late[:250] = 0  # launched 250 days in: 150 days of history
    r = assess(_ds(days, {"a": _pulsed(days), "late": late}))
    ch = next(c for c in r.channels if c.channel == "late")
    h = _history(r, "late")
    assert h.value == 150 and h.status == "red"
    assert "since it launched on 2024-09-07" in h.explanation
    assert "launched recently" in ch.action and "history will build up" in ch.action
    assert "Backfill" not in ch.action


def test_a_short_dataset_still_gets_the_backfill_advice() -> None:
    days = 150
    r = assess(_ds(days, {"a": _pulsed(days)}))
    ch = r.channels[0]
    h = _history(r, "a")
    assert h.status == "red" and "launched" not in h.explanation
    assert ch.action.startswith("Backfill more history")


# ---------------------------------------------------------------- the plan and the intake
def _readiness(action: str) -> ReadinessReport:
    def ch(name: str) -> ChannelReadiness:
        return ChannelReadiness(
            channel=name,
            status="amber",
            action=action,
            checks=[Check(name="demand_following", value=0.9, status="amber", explanation="x")],
        )

    return ReadinessReport(
        status="amber",
        summary="s",
        channels=[ch(n) for n in ("meta", "search", "tv")],
        groups=[],
        n_days=365,
        n_geos=4,
    )


def _intake(**channels: str | None) -> Intake:
    return Intake.model_validate(
        {
            "brand": "Demo",
            "business_model": "DTC",
            "regions": "US states",
            "kpis": [{"name": "revenue", "is_revenue": True, "source": "shopify"}],
            "channels": [
                {"name": n} | ({"budget_set_by": b} if b else {}) for n, b in channels.items()
            ],
        }
    )


def test_the_plan_only_asks_how_budgets_are_set_when_the_intake_doesnt_say() -> None:
    plan = build_plan(
        _intake(meta="auto_bidding", search="fixed_plan", tv=None), _readiness(RECORD_BUDGETS)
    )
    actions = {i["channel"]: i["action"] for i in plan["model_with_caveats"]}
    assert actions["meta"] == BUDGET_ACTIONS["auto_bidding"]
    assert actions["search"] == BUDGET_ACTIONS["fixed_plan"]
    assert "Record how budgets are set in the intake" in actions["tv"]
    plan = build_plan(_intake(meta="agency", search="follows_sales", tv="fixed_plan"),
                      _readiness(RECORD_BUDGETS))  # fmt: skip
    assert not any("Record how budgets" in i["action"] for i in plan["model_with_caveats"])
    # any other action passes through untouched
    plan = build_plan(_intake(meta="agency", search=None, tv=None), _readiness("Pulse it."))
    assert {i["action"] for i in plan["model_with_caveats"]} == {"Pulse it."}


def test_unknown_intake_keys_are_found_at_any_depth() -> None:
    raw = {
        "brand": "Demo",
        "budgets": "monthly",
        "kpis": [{"name": "revenue", "is_revenue": True, "source": "shopify", "curency": "USD"}],
        "channels": [{"name": "meta"}, {"name": "tv", "budget": 100, "notes": "ok"}],
        "data_sources": [{"name": "GA4", "status": "connected", "owner": "x"}],
        "past_experiments": [],
        "approvers": ["a@example.com"],
    }
    assert unknown_keys(raw) == [
        "budgets",
        "kpis[0].curency",
        "channels[1].budget",
        "data_sources[0].owner",
    ]
    assert unknown_keys(None) == [] and unknown_keys(["brand"]) == []
    good = _intake(meta="agency").model_dump(mode="json")
    assert unknown_keys(good) == []


WS = "ws_polish_data"


@pytest.mark.db
def test_cli_plan_warns_about_unknown_intake_keys(tmp_path, db_engine, monkeypatch) -> None:  # noqa: ANN001
    from caliper.cli.main import app
    from caliper.config import SafetyCaps
    from caliper.db import session_scope
    from caliper.workspaces import ensure_workspace

    with session_scope() as s:
        ensure_workspace(s, WS, "Polish data tests", SafetyCaps())
    monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp_path / 'objects'}")
    runner = CliRunner()

    def cli(*args: str) -> tuple[int, dict]:
        res = runner.invoke(app, [*args, "--json"])
        return res.exit_code, json.loads(res.stdout)

    code, env = cli("data", "load", "-w", WS, str(write(tmp_path / "d", *base())))
    assert code == 0, env["errors"]
    snap = env["data"]["snapshot_id"]
    raw = _intake(meta="agency", tv=None).model_dump(mode="json")
    intake = tmp_path / "intake.yaml"
    intake.write_text(yaml.safe_dump(raw))
    code, env = cli("plan", "-w", WS, "--intake", str(intake), "--snapshot", snap)
    assert code == 0 and env["ok"] and env["warnings"] == []

    raw["channels"][1]["budgt"] = "fixed_plan"
    raw["decision_cadance"] = "weekly"
    intake.write_text(yaml.safe_dump(raw))
    code, env = cli("plan", "-w", WS, "--intake", str(intake), "--snapshot", snap)
    assert code == 0 and env["ok"]
    warned = {w["code"] for w in env["warnings"]}
    assert warned == {"W_INTAKE_UNKNOWN_KEY"}
    messages = " ".join(w["message"] for w in env["warnings"])
    assert "channels[1].budgt" in messages and "decision_cadance" in messages
    assert all("contracts/schemas/intake.schema.json" in w["hint"] for w in env["warnings"])
