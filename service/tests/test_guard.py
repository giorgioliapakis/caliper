"""The experiment guard (package 7, D410-D415) against the simulators only.

The catalogue's M3 cases (`caliper_sim.cases`): a holdout leak in week 2, a campaign
created mid-test without exclusions, Performance Max ignoring exclusions. The leak and
new-campaign chaos reaches every excluded region, so each case runs on the regions the
design picks (the catalogue's example regions are US-OR and US-NV). Then the setup
checks a clean account passes and a messy one fails (presence targeting, shared budgets,
a conflicting experiment), edits and delivery drops mid-test, lift-study import, and
the safety rules: simulator hosts only, read-only tokens only, secrets never shown.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from guard_kit import GuardWorld, cli

pytestmark = pytest.mark.db


def _case_world(case_id: str, tmp_path, monkeypatch) -> GuardWorld:  # noqa: ANN001
    pytest.importorskip("_caliper_engine")
    from caliper_sim.cases import build_case_env, load_catalogue

    case = load_catalogue().get(case_id)
    return GuardWorld(build_case_env(case), tmp_path, monkeypatch)


def _world(preset: str, n_days: int, today: date, chaos: dict, tmp_path, monkeypatch):  # noqa: ANN001, ANN202
    pytest.importorskip("_caliper_engine")
    from caliper_sim.brands.presets import preset as make
    from caliper_sim.chaos import Chaos
    from caliper_sim.env import SimEnv

    env = SimEnv(
        make(preset, n_days=n_days),
        chaos={k: Chaos.model_validate(v) for k, v in chaos.items()},
        today=today,
    )
    return GuardWorld(env, tmp_path, monkeypatch)


def _checks(audit: dict) -> dict[str, dict]:
    return {c["check"]: c for c in audit["checks"]}


def _set_up(gw: GuardWorld, channel: str, platform: str, start: date) -> dict:
    """The day before the start: load, design, audit (the exclusions are the launch's
    own changes, so they're pending, not a failure), launch. The company's agent applies
    the launch list, each change on its day; on the first day the audit sees them."""
    gw.set_today(start - timedelta(days=1))
    gw.load()
    # a short post-period: Meta's own lift study in these worlds starts 18 days after
    d = gw.design(channel, start, 14, "--post-days", "3")
    gw.eid = d["experiment_id"]
    code, a = gw.guard("audit", gw.eid, agent=True)
    assert code == 0 and a["ok"], a["errors"]
    first = a["data"]
    assert first["status"] != "fail", [c for c in first["checks"] if c["status"] == "fail"]
    pending = _checks(first)["holdout_exclusions"]
    assert pending["status"] == "pass" and "yet" in pending["message"], pending
    assert first["proposal_id"] is None  # nothing to fix
    rec = gw.launch(d)
    assert rec["audited"] and rec["platform_writes"] == 0
    assert gw.agent_apply(rec["change_list"], platform) == 0  # effective from the first day
    geos = d["treatment_geos"]
    gw.set_today(start)
    code, a = gw.guard("audit", gw.eid)
    second = a["data"]
    done = _checks(second)["holdout_exclusions"]
    assert done["status"] == "pass" and "yet" not in done["message"], second
    assert second["status"] != "fail", [c for c in second["checks"] if c["status"] == "fail"]
    return {"design": d, "first": first, "second": second, "geos": geos}


def _alerts(runs: list[dict], kind: str) -> list[tuple[date, dict]]:
    return [(r["today"], a) for r in runs for a in r["new_alerts"] if a["kind"] == kind]


def test_holdout_leak_in_week_two_is_caught_within_three_days(db_engine, tmp_path, monkeypatch):  # noqa: ANN001
    gw = _case_world("holdout_leak_week2", tmp_path, monkeypatch)
    start = gw.env.clock.today  # the catalogue's day: the exclusions take effect on it
    out = _set_up(gw, "meta", "meta", start)
    runs = gw.monitor_until(date(2025, 3, 14))
    leaks = _alerts(runs, "leak")
    assert leaks, [r["days"] for r in runs]
    seen, alert = leaks[0]
    leak_starts = date(2025, 3, 8)  # the catalogue's expectation
    assert date.fromisoformat(alert["day"]) >= leak_starts  # no false alarm before it
    assert (seen - leak_starts).days <= 3
    assert set(alert["geos"]) <= set(out["design"]["treatment_geos"])
    assert alert["value"] == pytest.approx(0.15, abs=0.05)  # 15% of usual delivery
    # the alert is in the audit log and became a fix proposal for a person
    assert alert["proposal_id"]
    code, show = cli("experiments", "show", gw.eid, "-w", gw.ws)
    assert any(a["kind"] == "leak" for a in show["data"]["alerts"])
    assert {m["status"] for m in show["data"]["monitoring"]} >= {"ok", "leak"}
    # the same leak on later days is one alert, not one a day
    assert len(leaks) == 1


def test_campaign_created_mid_test_without_exclusions(db_engine, tmp_path, monkeypatch):  # noqa: ANN001
    from caliper.db import session_scope
    from caliper.db.models import Proposal

    gw = _case_world("new_campaign_mid_test", tmp_path, monkeypatch)
    _set_up(gw, "meta", "meta", gw.env.clock.today)
    runs = gw.monitor_until(date(2025, 3, 12))
    missing = _alerts(runs, "campaign_missing_exclusions")
    assert len(missing) == 1
    seen, alert = missing[0]
    assert seen == date(2025, 3, 10)  # the day the campaign appears in the account
    with session_scope() as s:
        p = s.get(Proposal, alert["proposal_id"])
        assert p.type == "test_fix" and p.payload["kind"] == "add_geo_exclusions"
        assert p.payload["platform"] == "meta" and p.status == "pending"
    fix = gw.approve(alert["proposal_id"])
    assert fix["platform_writes"] == 0
    assert gw.agent_apply(fix["change_list"], "meta") == 1
    runs = gw.monitor_until(date(2025, 3, 15))
    assert not _alerts(runs, "campaign_missing_exclusions")
    assert runs[-1]["days"][-1]["status"] == "ok"


def test_performance_max_ignoring_exclusions(db_engine, tmp_path, monkeypatch):  # noqa: ANN001
    gw = _case_world("pmax_ignores_exclusions", tmp_path, monkeypatch)
    start = gw.env.clock.today
    out = _set_up(gw, "google_search", "google", start)
    auto = _checks(out["first"])["automated_campaigns"]
    assert auto["status"] == "warn" and "PERFORMANCE_MAX" in auto["message"]  # plan warning
    runs = gw.monitor_until(start + timedelta(days=5))
    leaks = _alerts(runs, "leak")
    assert leaks and (leaks[0][0] - start).days <= 3
    assert "PERFORMANCE_MAX" in leaks[0][1]["message"]


def test_audit_finds_presence_shared_budgets_and_conflicting_tests(
    db_engine, tmp_path, monkeypatch
):  # noqa: ANN001
    today = date(2025, 5, 1)
    gw = _world(
        "au_brand",
        150,
        today,
        {
            "google": {
                "interest_targeting": True,
                "shared_budget_channels": ["google_search", "youtube"],
                "portfolio_bidding_channels": ["google_search", "youtube"],
                "experiments": [
                    {"channel_id": "google_search", "start": "2025-05-20", "end": "2025-06-10"}
                ],
                "account_timezone": "UTC",
            }
        },
        tmp_path,
        monkeypatch,
    )
    gw.load()
    d = gw.design("google_search", today + timedelta(days=1))
    eid = d["experiment_id"]
    code, a = gw.guard("audit", eid, agent=True)
    checks = _checks(a["data"])
    for name in ("location_presence", "shared_budgets", "portfolio_bidding",
                 "conflicting_experiments"):  # fmt: skip
        assert checks[name]["status"] == "fail", (name, checks[name])
    assert checks["holdout_exclusions"]["status"] == "pass"  # pending: the launch adds them
    assert checks["account_timezone_currency"]["status"] == "warn"
    actions = {c["action"] for c in a["data"]["change_list"]["changes"]}
    assert actions == {
        "set_location_presence",
        "separate_shared_budget",
        "separate_portfolio_bidding",
        "end_conflicting_test",
    }
    # a launch is refused while the last audit failed
    from caliper.decisions import DecisionError

    with pytest.raises(DecisionError) as exc:
        gw.launch(d)
    assert exc.value.problems[0].code == "E_AUDIT_FAILED"
    # the fixes are one setup_fix proposal: nothing changes until a person approves it
    pid = a["data"]["proposal_id"]
    from caliper.db import session_scope
    from caliper.db.models import Proposal

    with session_scope() as s:
        p = s.get(Proposal, pid)
        assert p.type == "test_fix" and p.payload["kind"] == "setup_fix"
        assert p.status == "pending"
        assert set(p.payload["finding_ids"]) >= {"audit:google:location_presence"}
    fix = gw.approve(pid)
    assert fix["platform_writes"] == 0
    # the agent fixes what it can in the simulator; the presence check then passes
    gw.agent_apply(fix["change_list"], "google")
    code, a = gw.guard("audit", eid)
    checks = _checks(a["data"])
    assert checks["location_presence"]["status"] == "pass"


def test_edits_and_delivery_drops_mid_test(db_engine, tmp_path, monkeypatch):  # noqa: ANN001
    today = date(2025, 3, 1)
    gw = _world(
        "us_dtc",
        120,
        today,
        {
            "meta": {
                "campaign_edits": [{"channel_id": "meta", "on": "2025-03-05", "budget_factor": 2}],
                "delivery_drops": [{"channel_id": "meta", "start": "2025-03-08", "days": 3}],
            }
        },
        tmp_path,
        monkeypatch,
    )
    _set_up(gw, "meta", "meta", today + timedelta(days=1))
    runs = gw.monitor_until(date(2025, 3, 11))
    (seen, edit), = _alerts(runs, "mid_test_edit")  # fmt: skip
    assert seen == date(2025, 3, 5) and "daily_budget" in edit["message"]
    (seen, drop), = _alerts(runs, "delivery_drop")  # fmt: skip
    assert seen == date(2025, 3, 9) and drop["value"] < 0.5


def test_lift_studies_import_and_replay(db_engine, tmp_path, monkeypatch):  # noqa: ANN001
    gw = _case_world("lift_vs_mmm", tmp_path, monkeypatch)
    gw.load()
    code, out = gw.guard("import-lift", "--platform", "meta")
    assert code == 0 and out["ok"], out["errors"]
    (row,) = out["data"]["experiments"]
    assert row["kind"] == "platform_lift" and row["unit"] == "incremental_kpi"
    assert row["channel_id"] == "meta" and row["ci_low"] < row["estimate"] < row["ci_high"]
    code, rep = cli("replay", out["data"]["run_id"])
    assert rep["data"]["match"], rep
    from caliper.db import session_scope
    from caliper.experiments.store import readout_rows

    with session_scope() as s:  # what `caliper fit --calibrate --readout <run>` reads
        assert readout_rows(s, gw.ws, [out["data"]["run_id"]]) == [row]


def test_guard_refuses_real_hosts_and_write_tokens_and_hides_secrets(
    db_engine, tmp_path, monkeypatch
):  # noqa: ANN001
    from caliper.guard.errors import GuardError
    from caliper.guard.transport import Transport

    with pytest.raises(GuardError) as exc:
        Transport("https://graph.facebook.com")
    assert exc.value.code == "E_GUARD_REAL_API"

    gw = _case_world("holdout_leak_week2", tmp_path, monkeypatch)
    gw.load()
    code, out = gw.guard("check")
    assert code == 0 and out["ok"], out["errors"]
    assert out["data"]["meta"]["scopes"] == ["ads_read", "public_profile"]
    assert out["data"]["google"]["ok"] and out["data"]["tiktok"]["ok"]

    # a token that can change the account is refused (needs a person: exit 2)
    gw.configure({"meta": {"ads_read", "ads_management"}})
    code, out = gw.guard("check")
    assert code == 2 and out["errors"][0]["code"] == "H_CREDENTIAL_TOO_BROAD"

    # a real host in the config is refused before any request
    path = tmp_path / "real.toml"
    path.write_text(
        '[guard.platforms.meta]\nbase_url = "https://graph.facebook.com"\n'
        'token_env = "CALIPER_TEST_META_TOKEN"\n'
    )
    monkeypatch.setenv("CALIPER_CONFIG", str(path))
    code, out = gw.guard("check")
    assert out["errors"][0]["code"] == "E_GUARD_REAL_API"

    # a refused token's error never shows the token
    gw.configure()
    secret = "SIM-meta-at-not-a-real-token-1234567890"
    monkeypatch.setenv("CALIPER_TEST_META_TOKEN", secret)
    code, out = gw.guard("check")
    assert code == 2 and out["errors"][0]["code"] == "H_TOKEN_EXPIRED"
    assert secret not in str(out)
    t = Transport("http://testserver/meta", [__import__("pydantic").SecretStr(secret)])
    assert t.scrub(f"bad token {secret}") == "bad token ***"


def test_late_delivery_is_read_again_and_an_operator_run_hands_over(
    db_engine, tmp_path, monkeypatch
):  # noqa: ANN001
    """A small leak in days that arrive incomplete is only visible once the platform
    fills them in, so the last days are read again (and their rows replaced). The
    operator's runs alert without proposing; the next agent run proposes the fix."""
    from caliper.db import session_scope
    from caliper.db.models import TestMonitoringDaily

    today = date(2025, 3, 1)
    chaos = {"meta": {"late_days": 3, "leak_rules": [{"campaigns": "all", "fraction": 0.03,
                                                       "delay_days": 2}]}}  # fmt: skip
    gw = _world("us_dtc", 120, today, chaos, tmp_path, monkeypatch)
    _set_up(gw, "meta", "meta", today)
    runs = gw.monitor_until(date(2025, 3, 8), agent=False)
    (seen, leak), = _alerts(runs, "leak")  # fmt: skip
    assert leak["proposal_id"] is None
    # yesterday arrives at about half its delivery: 3% reads as under 2% that morning
    assert seen > date.fromisoformat(leak["day"]) + timedelta(days=1)
    assert date.fromisoformat(leak["day"]) >= date(2025, 3, 3)  # no alarm before the leak
    with session_scope() as s:
        days = [m.day for m in s.query(TestMonitoringDaily).filter_by(experiment_id=gw.eid)]
    assert len(days) == len(set(days))  # each day once, however often it was read
    runs = gw.monitor_until(date(2025, 3, 9))
    assert len(runs[-1]["proposals"]) == 1 and not runs[-1]["new_alerts"]


def test_one_proposal_per_finding_and_no_fixes_after_the_last_day(db_engine, tmp_path, monkeypatch):  # noqa: ANN001
    """The first run reads many leak days at once: one alert, one proposal. Once the
    last day has passed, an audit proposes no change, only the end."""
    gw = _case_world("holdout_leak_week2", tmp_path, monkeypatch)
    start = gw.env.clock.today
    _set_up(gw, "meta", "meta", start)
    gw.set_today(date(2025, 3, 13))
    code, out = gw.guard("monitor", gw.eid, agent=True)
    assert code == 0 and out["ok"], out["errors"]
    kinds = [a["kind"] for a in out["data"]["new_alerts"]]
    assert kinds.count("leak") == 1
    assert len(out["data"]["proposals"]) == len(kinds)
    code, again = gw.guard("monitor", gw.eid, agent=True)
    assert again["data"]["proposals"] == [] and again["data"]["new_alerts"] == []
    gw.set_today(start + timedelta(days=15))  # the test ran 14 days and wasn't ended
    code, a = gw.guard("audit", gw.eid, agent=True)
    assert a["data"]["change_list"] is None and a["data"]["proposal_id"] is None
    assert _checks(a["data"])["test_window"]["status"] == "warn"


def test_lift_import_refuses_another_outcome(db_engine, tmp_path, monkeypatch):  # noqa: ANN001
    from caliper.guard.clients import LiftStudy
    from caliper.guard.lift import mismatch

    def study(**kw):  # noqa: ANN003, ANN202
        base = {"id": "s", "name": "s", "start": date(2025, 1, 1), "end": date(2025, 1, 28),
                "campaigns": [], "estimate": 1.0, "ci_low": 0.5, "ci_high": 1.5,
                "ci_level": 0.9, "objective": "revenue", "measure": "value", "currency": "USD"}  # fmt: skip
        return LiftStudy(**{**base, **kw})

    revenue = {"name": "revenue", "is_revenue": True}
    signups = {"name": "signups", "is_revenue": False}
    assert mismatch(study(), revenue, "USD", None) is None
    assert "EUR" in mismatch(study(currency="EUR"), revenue, "USD", None)
    assert "count" in mismatch(study(objective="signups"), signups, "USD", None)
    assert "--objective" in mismatch(study(objective="purchase"), revenue, "USD", None)
    assert mismatch(study(objective="Purchase value"), revenue, "USD", "purchase value") is None
    assert mismatch(study(objective="signups", measure="count"), signups, None, None) is None

    gw = _case_world("lift_vs_mmm", tmp_path, monkeypatch)
    gw.load()
    code, out = gw.guard("import-lift", "--platform", "meta", "--objective", "add_to_cart")
    assert code == 1 and out["errors"][0]["code"] == "E_LIFT_KPI_MISMATCH", out


def _ctx(treatment_type: str = "geo_holdout", multiplier: float = 0.0):  # noqa: ANN202
    from types import SimpleNamespace

    from caliper.config import GuardConfig
    from caliper.guard.clients import CampaignInfo

    camp = CampaignInfo(id="c1", name="Meta prospecting", channel="meta", automated=False,
                        type_label="MANUAL", created_on=None, excluded={"T1"})  # fmt: skip
    inputs = SimpleNamespace(treatment_type=treatment_type, channel="meta",
                             start_date=date(2025, 3, 1), end_date=date(2025, 3, 14),
                             treatment_geos=["T1"])  # fmt: skip
    ctx = SimpleNamespace(
        platform="meta", channel="meta", treatment={"T1"}, control={"C1"},
        td=SimpleNamespace(inputs=inputs, spend_multiplier=multiplier, experiment_id="exp_1"),
        guard=GuardConfig(), row=SimpleNamespace(id="exp_1", design={}),
        test_campaigns=lambda cs: cs,
    )  # fmt: skip
    return ctx, camp


def test_monitor_catches_free_delivery_and_a_scale_change_not_live():
    from caliper.guard.clients import DeliveryRow
    from caliper.guard.monitor import _day_findings

    day = date(2025, 3, 5)
    base = {"treatment_daily_spend": 100.0, "treatment_daily_impressions": 10_000.0,
            "control_daily_spend": 400.0}  # fmt: skip

    def rows(t_spend: float, t_imps: float) -> list[DeliveryRow]:
        return [DeliveryRow(day, "c1", "T1", t_spend, t_imps),
                DeliveryRow(day, "c1", "C1", 400.0, 40_000.0)]  # fmt: skip

    ctx, camp = _ctx()
    found, *_ = _day_findings(ctx, day, rows(0.0, 900.0), [camp], base)  # impressions only
    (leak,) = found
    assert leak.kind == "leak" and leak.value == pytest.approx(0.09)
    assert _day_findings(ctx, day, rows(0.0, 100.0), [camp], base)[0] == []  # 1%: under 2%

    camp.excluded = set()
    for m, spent, off in ((1.5, 100.0, True), (1.5, 140.0, False), (0.5, 95.0, True),
                          (0.5, 55.0, False)):  # fmt: skip
        ctx, _ = _ctx("geo_scale", m)
        found, *_ = _day_findings(ctx, day, rows(spent, spent * 100), [camp], base)
        assert [f.kind for f in found] == (["treatment_off_target"] if off else []), (m, spent)


def test_a_control_region_excluded_mid_test_is_an_edit_and_each_leak_is_its_own():
    # a targeting change that biases the test is caught even if control delivery holds
    # up, and a second campaign leaking gets its own finding (and fix), not the first's
    from caliper.guard.clients import CampaignInfo, DeliveryRow
    from caliper.guard.monitor import _day_findings, _fix

    day = date(2025, 3, 5)
    base = {"treatment_daily_spend": 100.0, "treatment_daily_impressions": 10_000.0,
            "control_daily_spend": 400.0, "excluded": {"c1": []}}  # fmt: skip
    ctx, camp = _ctx()
    camp.excluded = {"T1", "C1"}
    found, *_ = _day_findings(ctx, day, [DeliveryRow(day, "c1", "C1", 380.0, 0.0)], [camp], base)
    (edit,) = found
    assert edit.kind == "mid_test_edit" and edit.geos == ["C1"]
    fix = _fix(ctx, edit, {"c1": camp}, day)
    assert [(c["action"], c["geos"]) for c in fix["changes"]] == [("remove_geo_exclusions", ["C1"])]
    held = [DeliveryRow(day, "c1", "C1", 380.0, 0.0)]  # excluded at the audit: no edit
    assert _day_findings(ctx, day, held, [camp], {**base, "excluded": {"c1": ["C1"]}})[0] == []

    camp.excluded = {"T1"}
    other = CampaignInfo(id="c2", name="Meta retargeting", channel="meta", automated=False,
                         type_label="MANUAL", created_on=None, excluded={"T1"})  # fmt: skip
    one = held + [DeliveryRow(day, "c1", "T1", 10.0, 0.0)]
    two = one + [DeliveryRow(day, "c2", "T1", 10.0, 0.0)]
    (a,) = _day_findings(ctx, day, one, [camp, other], base)[0]
    (b,) = _day_findings(ctx, day, two, [camp, other], base)[0]
    assert a.kind == b.kind == "leak" and a.finding_id != b.finding_id
    assert b.campaigns == ["c1", "c2"]
    # a campaign's leak fix covers every test region, so a later leak into another one
    # (the same finding id) is already covered by its proposal
    ctx.treatment = {"T1", "T2"}
    fix = _fix(ctx, a, {"c1": camp, "c2": other}, day)
    assert fix["changes"][0]["geos"] == ["T1", "T2"]


def test_a_finding_after_the_last_day_changes_nothing(monkeypatch):  # noqa: ANN001
    from caliper.contracts.experiment import Finding, FindingKind
    from caliper.guard.monitor import _fix

    ctx, camp = _ctx()
    f = Finding(finding_id="leak:meta", kind=FindingKind.LEAK, platform="meta",
                first_seen=date(2025, 3, 14), day=date(2025, 3, 14), campaigns=["c1"],
                geos=["T1"], message="leak")  # fmt: skip
    after = _fix(ctx, f, {"c1": camp}, date(2025, 3, 15))
    assert after["changes"] == [] and any("experiments end" in n for n in after["notes"])
    during = _fix(ctx, f, {"c1": camp}, date(2025, 3, 10))
    assert during["changes"][0]["action"] == "stop_holdout_delivery"


def test_a_campaign_excludes_a_region_only_if_every_ad_set_does(monkeypatch):  # noqa: ANN001
    from caliper.config import PlatformConnection
    from caliper.guard.clients import MetaClient, TikTokClient

    monkeypatch.setenv("CALIPER_TEST_TOKEN", "sim-token")
    names = {"T1": {"name": "Tee", "country": "US"}, "T2": {"name": "Two", "country": "US"}}

    def conn(platform: str) -> PlatformConnection:
        return PlatformConnection(base_url=f"http://testserver/{platform}",
                                  token_env="CALIPER_TEST_TOKEN", account_id="1",
                                  channels=["meta"])  # fmt: skip

    meta = MetaClient(conn("meta"), names)
    meta._geo_loaded = True
    meta.geos.add("k1", "Tee", "US")
    meta.geos.add("k2", "Two", "US")
    adsets = [
        {"campaign_id": "c1", "targeting": {"excluded_geo_locations": {"regions": [
            {"key": "k1"}, {"key": "k2"}]}}},
        {"campaign_id": "c1", "targeting": {}},  # a second ad set with no exclusions
        {"campaign_id": "c2", "targeting": {"excluded_geo_locations": {"regions": [
            {"key": "k1"}]}}},
        {"campaign_id": "c2", "targeting": {"excluded_geo_locations": {"regions": [
            {"key": "k1"}, {"key": "k2"}]}}},
    ]  # fmt: skip

    def meta_all(path: str, **_: object) -> list[dict]:
        if path.endswith("/campaigns"):
            return [{"id": "c1", "name": "meta a"}, {"id": "c2", "name": "meta b"}]
        return adsets

    monkeypatch.setattr(meta, "_all", meta_all)
    got = {c.id: (c.excluded, c.excluded_any) for c in meta.campaigns()}
    # held out only where every ad set excludes it; a control region excluded on any
    # ad set still loses delivery, so the audit sees that too
    assert got == {"c1": (set(), {"T1", "T2"}), "c2": ({"T1"}, {"T1", "T2"})}

    tt = TikTokClient(conn("tiktok"), names)
    tt._geo_loaded = True
    tt.geos.add("1", "Tee", "US")
    groups = [{"campaign_id": "c1", "excluded_location_ids": ["1"]},
              {"campaign_id": "c1", "excluded_location_ids": []}]  # fmt: skip

    def tt_pages(path: str, **_: object) -> list[dict]:
        if path.startswith("/campaign/"):
            return [{"campaign_id": "c1", "campaign_name": "meta tt"}]
        return groups

    monkeypatch.setattr(tt, "_pages", tt_pages)
    assert tt.campaigns()[0].excluded == set()
