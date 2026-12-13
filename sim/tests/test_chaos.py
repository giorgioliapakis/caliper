"""Every misbehaviour, in each platform's own error shape and status code."""

from __future__ import annotations

import json
from datetime import date, timedelta

import pytest

from caliper_sim.chaos import Chaos, Outage, RateLimit
from caliper_sim.probes import Probe

TR = json.dumps({"since": "2025-03-01", "until": "2025-03-03"})


def meta_get(sc, token, path="/v25.0/me/adaccounts", **params):
    return sc.http.get(sc.url("meta", path), params={"access_token": token, **params})


def meta_insights(sc, token):
    act = f"act_{sc.env.meta.account.id}"
    return meta_get(
        sc, token, f"/v25.0/{act}/insights", level="campaign", time_increment="1", time_range=TR
    )


def google_search(sc, token, query="SELECT customer.id FROM customer", **extra):
    core = sc.env.google
    return sc.http.post(
        sc.url("google", f"/v21/customers/{core.cid}/googleAds:search"),
        headers={"Authorization": f"Bearer {token}", "developer-token": core.developer_token},
        json={"query": query, **extra},
    )


def tiktok_get(sc, token, path="/open_api/v1.3/campaign/get/", **params):
    return sc.http.get(
        sc.url("tiktok", path),
        headers={"Access-Token": token},
        params={"advertiser_id": sc.env.tiktok.account.id, **params},
    )


def google_code(r) -> dict:
    return r.json()["error"]["details"][0]["errors"][0]["errorCode"]


# ---------------------------------------------------------------- tokens
def test_meta_token_errors(make_client) -> None:
    sc = make_client()
    r = meta_get(sc, None)
    assert r.status_code == 400 and r.json()["error"]["code"] == 104
    r = meta_get(sc, "SIM-not-a-token")
    assert r.json()["error"]["code"] == 190 and r.json()["error"]["type"] == "OAuthException"
    tok = sc.env.meta.tokens.issue()
    sc.env.meta.tokens.expire(tok.access_token)
    err = meta_get(sc, tok.access_token).json()["error"]
    assert (err["code"], err["error_subcode"]) == (190, 463)
    assert set(err) >= {"message", "type", "code", "error_subcode", "fbtrace_id"}
    tok2 = sc.env.meta.tokens.issue()
    sc.env.meta.tokens.revoke(tok2.access_token)
    err = meta_get(sc, tok2.access_token).json()["error"]
    assert (err["code"], err["error_subcode"]) == (190, 458)


def test_meta_oauth_flow(make_client) -> None:
    sc = make_client()
    t = sc.env.meta.tokens
    code = sc.http.get(
        sc.url("meta", "/oauth/authorize"), params={"client_id": t.client_id}
    ).json()["code"]
    r = sc.http.get(
        sc.url("meta", "/v25.0/oauth/access_token"),
        params={"client_id": t.client_id, "client_secret": t.client_secret, "code": code},
    )
    body = r.json()
    assert body["token_type"] == "bearer" and body["access_token"].startswith("SIM-meta-")
    long = sc.http.get(
        sc.url("meta", "/v25.0/oauth/access_token"),
        params={
            "client_id": t.client_id,
            "client_secret": t.client_secret,
            "grant_type": "fb_exchange_token",
            "fb_exchange_token": body["access_token"],
        },
    ).json()
    assert long["expires_in"] > 50 * 86400
    assert meta_get(sc, long["access_token"]).status_code == 200
    bad = sc.http.get(
        sc.url("meta", "/v25.0/oauth/access_token"),
        params={"client_id": t.client_id, "client_secret": "wrong", "code": code},
    )
    assert bad.status_code == 400


def test_google_token_errors_and_refresh(make_client) -> None:
    sc = make_client()
    core = sc.env.google
    tok = core.tokens.issue()
    core.tokens.advance(core.tokens.ttl_seconds + 1)  # time passes: the token expires
    r = google_search(sc, tok.access_token)
    assert r.status_code == 401 and r.json()["error"]["status"] == "UNAUTHENTICATED"
    assert google_code(r) == {"authenticationError": "OAUTH_TOKEN_EXPIRED"}
    assert "GoogleAdsFailure" in r.json()["error"]["details"][0]["@type"]
    new = sc.http.post(
        sc.url("google", "/oauth/token"),
        data={
            "grant_type": "refresh_token",
            "client_id": core.tokens.client_id,
            "client_secret": core.tokens.client_secret,
            "refresh_token": tok.refresh_token,
        },
    ).json()
    assert new["token_type"] == "Bearer" and new["expires_in"] > 3000
    assert google_search(sc, new["access_token"]).status_code == 200
    core.tokens.revoke()
    r = google_search(sc, new["access_token"])
    assert google_code(r) == {"authenticationError": "OAUTH_TOKEN_REVOKED"}
    r = sc.http.post(
        sc.url("google", "/oauth/token"),
        data={
            "grant_type": "refresh_token",
            "client_id": core.tokens.client_id,
            "client_secret": core.tokens.client_secret,
            "refresh_token": tok.refresh_token,
        },
    )
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant"


def test_google_needs_developer_token(make_client) -> None:
    sc = make_client()
    r = sc.http.post(
        sc.url("google", f"/v21/customers/{sc.env.google.cid}/googleAds:search"),
        headers={"Authorization": f"Bearer {sc.token('google')}"},
        json={"query": "SELECT customer.id FROM customer"},
    )
    assert r.status_code == 401
    assert google_code(r) == {"authenticationError": "DEVELOPER_TOKEN_PARAMETER_MISSING"}


def test_tiktok_token_errors_and_refresh(make_client) -> None:
    sc = make_client()
    core = sc.env.tiktok
    assert tiktok_get(sc, "").json()["code"] == 40104
    assert tiktok_get(sc, "SIM-bogus").json()["code"] == 40105
    tok = core.tokens.issue()
    core.tokens.expire(tok.access_token)
    r = tiktok_get(sc, tok.access_token)
    assert r.status_code == 200 and r.json()["code"] == 40102
    assert set(r.json()) == {"code", "message", "request_id", "data"}
    body = sc.http.post(
        sc.url("tiktok", "/open_api/v1.3/oauth2/refresh_token/"),
        json={
            "app_id": core.tokens.client_id,
            "secret": core.tokens.client_secret,
            "refresh_token": tok.refresh_token,
        },
    ).json()
    assert body["code"] == 0
    assert tiktok_get(sc, body["data"]["access_token"]).json()["code"] == 0
    core.tokens.revoke()
    assert tiktok_get(sc, body["data"]["access_token"]).json()["code"] == 40105


def test_token_expires_after_n_requests(make_client) -> None:
    sc = make_client(chaos={"meta": Chaos(token_expires_after_requests=2)})
    tok = sc.token("meta")
    assert meta_get(sc, tok).status_code == 200
    assert meta_get(sc, tok).status_code == 200
    assert meta_get(sc, tok).json()["error"]["error_subcode"] == 463
    assert meta_get(sc, sc.token("meta")).status_code == 200  # a fresh token works


# ---------------------------------------------------------------- permissions
def test_missing_permissions_in_each_shape(make_client) -> None:
    sc = make_client(
        chaos={
            "meta": Chaos(missing_permissions=["ads_management"]),
            "google": Chaos(missing_permissions=["read"]),
            "tiktok": Chaos(missing_permissions=["reporting"]),
            "shopify": Chaos(missing_permissions=["read_orders"]),
            "ga4": Chaos(
                missing_permissions=["https://www.googleapis.com/auth/analytics.readonly"]
            ),
            "stripe": Chaos(missing_permissions=["charges_read"]),
        }
    )
    env = sc.env
    c = env.meta.visible_campaigns()[0]
    tok = sc.token("meta")
    assert meta_get(sc, tok).status_code == 200  # reads still work
    r = sc.http.post(sc.url("meta", f"/v25.0/{env.meta.adset_id(c)}"), data={"access_token": tok})
    assert r.status_code == 403 and r.json()["error"]["code"] == 200
    assert "ads_management" in r.json()["error"]["message"]
    r = google_search(sc, sc.token("google"))
    assert r.status_code == 403 and google_code(r) == {
        "authorizationError": "USER_PERMISSION_DENIED"
    }
    assert tiktok_get(sc, sc.token("tiktok")).json()["code"] == 40001
    r = sc.http.post(
        sc.url("shopify", "/admin/api/2026-10/graphql.json"),
        headers={"X-Shopify-Access-Token": sc.token("shopify")},
        json={"query": "{ shop { name } }"},
    )
    assert r.json()["errors"][0]["extensions"]["code"] == "ACCESS_DENIED"
    r = sc.http.post(
        sc.url("ga4", f"/v1beta/properties/{env.ga4.property_id}:runReport"),
        headers={"Authorization": f"Bearer {sc.token('ga4')}"},
        json={"metrics": [{"name": "purchaseRevenue"}]},
    )
    assert r.status_code == 403 and r.json()["error"]["status"] == "PERMISSION_DENIED"
    r = sc.http.get(
        sc.url("stripe", "/v1/charges"), headers={"Authorization": f"Bearer {sc.token('stripe')}"}
    )
    assert r.status_code == 403 and r.json()["error"]["type"] == "invalid_request_error"


def test_wrong_account_is_a_permission_error(make_client) -> None:
    sc = make_client()
    core = sc.env.google
    r = sc.http.post(
        sc.url("google", "/v21/customers/1234567890/googleAds:search"),
        headers={
            "Authorization": f"Bearer {sc.token('google')}",
            "developer-token": core.developer_token,
        },
        json={"query": "SELECT customer.id FROM customer"},
    )
    assert r.status_code == 403
    assert tiktok_get(sc, sc.token("tiktok"), advertiser_id="1").json()["code"] == 40001


# ---------------------------------------------------------------- rate limits
def storm(n: int = 1) -> Chaos:
    return Chaos(rate_limit=RateLimit(probability=1.0, burst=n, retry_after_seconds=45))


def test_rate_limits_in_each_shape(make_client) -> None:
    sc = make_client(
        chaos={p: storm() for p in ("meta", "google", "tiktok", "shopify", "ga4", "stripe")}
    )
    env = sc.env
    r = meta_insights(sc, sc.token("meta"))
    err = r.json()["error"]
    assert r.status_code == 400 and err["code"] == 80000 and err["is_transient"]
    usage = json.loads(r.headers["X-Business-Use-Case-Usage"])
    assert usage[env.meta.account.id][0]["type"] == "ads_insights"
    err = meta_get(sc, sc.token("meta")).json()["error"]
    assert (err["code"], err["error_subcode"]) == (17, 2446079)
    r = google_search(sc, sc.token("google"))
    assert r.status_code == 429 and r.json()["error"]["status"] == "RESOURCE_EXHAUSTED"
    assert google_code(r) == {"quotaError": "RESOURCE_EXHAUSTED"}
    assert r.headers["Retry-After"] == "45"
    assert (
        r.json()["error"]["details"][0]["errors"][0]["details"]["quotaErrorDetails"]["retryDelay"]
        == "45s"
    )
    r = tiktok_get(sc, sc.token("tiktok"))
    assert r.status_code == 200 and r.json()["code"] == 40100
    r = sc.http.post(
        sc.url("shopify", "/admin/api/2026-10/graphql.json"),
        headers={"X-Shopify-Access-Token": sc.token("shopify")},
        json={"query": "{ shop { name } }"},
    )
    assert r.json()["errors"][0]["extensions"]["code"] == "THROTTLED"
    assert "throttleStatus" in r.json()["extensions"]["cost"]
    r = sc.http.post(
        sc.url("ga4", f"/v1beta/properties/{env.ga4.property_id}:runReport"),
        headers={"Authorization": f"Bearer {sc.token('ga4')}"},
        json={"metrics": [{"name": "purchaseRevenue"}]},
    )
    assert r.status_code == 429 and r.json()["error"]["status"] == "RESOURCE_EXHAUSTED"
    r = sc.http.get(
        sc.url("stripe", "/v1/charges"), headers={"Authorization": f"Bearer {sc.token('stripe')}"}
    )
    assert r.status_code == 429 and r.json()["error"]["code"] == "rate_limit"


def test_storms_are_bursts_and_deterministic(make_client) -> None:
    def pattern() -> list[int]:
        sc = make_client(
            chaos={"google": Chaos(seed=7, rate_limit=RateLimit(probability=0.2, burst=4))}
        )
        tok = sc.token("google")
        return [google_search(sc, tok).status_code for _ in range(60)]

    a = pattern()
    assert a == pattern()
    assert 429 in a and 200 in a
    runs = "".join("x" if s == 429 else "." for s in a).split(".")
    complete = runs[:-1]  # the last run may be cut off by the end of the window
    assert all(len(r) >= 4 for r in complete if r), "storms come in bursts of at least `burst`"


# ---------------------------------------------------------------- outages
@pytest.mark.parametrize("status", [500, 503])
def test_outages_in_each_shape(make_client, status: int) -> None:
    always = Chaos(outage=Outage(probability=1.0, status=status, scope="all"))
    sc = make_client(chaos={p: always for p in ("meta", "google", "tiktok", "shopify")})
    err = meta_get(sc, sc.token("meta"))
    assert err.status_code == status and err.json()["error"]["is_transient"] is True
    assert err.json()["error"]["code"] == (1 if status == 500 else 2)
    r = google_search(sc, sc.token("google"))
    assert r.status_code == status
    assert google_code(r) == {
        "internalError": "INTERNAL_ERROR" if status == 500 else "TRANSIENT_ERROR"
    }
    assert tiktok_get(sc, sc.token("tiktok")).json()["code"] == (50000 if status == 500 else 60001)
    r = sc.http.post(
        sc.url("shopify", "/admin/api/2026-10/graphql.json"),
        headers={"X-Shopify-Access-Token": sc.token("shopify")},
        json={"query": "{ shop { name } }"},
    )
    assert r.status_code == status


def test_outage_scope_reports_only(make_client) -> None:
    sc = make_client(chaos={"meta": Chaos(outage=Outage(probability=1.0))})
    tok = sc.token("meta")
    assert meta_get(sc, tok).status_code == 200
    assert meta_insights(sc, tok).status_code == 503


def test_meta_async_job_fails(make_client) -> None:
    sc = make_client(chaos={"meta": Chaos(outage=Outage(probability=0.0, fail_async_jobs=True))})
    tok = sc.token("meta")
    act = f"act_{sc.env.meta.account.id}"
    run = sc.http.post(
        sc.url("meta", f"/v25.0/{act}/insights"),
        data={"access_token": tok, "time_range": TR, "level": "campaign"},
    ).json()["report_run_id"]
    for _ in range(3):
        status = meta_get(sc, tok, f"/v25.0/{run}").json()
    assert status["async_status"] == "Job Failed"
    assert meta_get(sc, tok, f"/v25.0/{run}/insights").json()["error"]["code"] == 100


# ---------------------------------------------------------------- data shape
def test_unknown_geo_shapes_on_google_and_tiktok(make_client) -> None:
    chaos = Chaos(unknown_geo_fraction=0.05)
    sc = make_client("adversarial", chaos={"google": chaos, "tiktok": chaos})
    s, e = date(2025, 3, 1), date(2025, 3, 7)
    g = Probe(sc, "google").google(s, e)
    assert any(r.geo is None for r in g)  # rows without segments.geoTargetRegion
    body = google_search(
        sc,
        sc.token("google"),
        "SELECT segments.date, segments.geo_target_region, metrics.cost_micros FROM "
        "user_location_view WHERE segments.date = '2025-03-01'",
    ).json()
    assert any("geoTargetRegion" not in r["segments"] for r in body["results"])
    t = Probe(sc, "tiktok").tiktok(s, e)
    assert any(r.geo is None for r in t)


def test_late_data_and_restatement_respect_clock(make_client) -> None:
    sc = make_client(today=date(2025, 3, 20), chaos={"meta": Chaos(late_days=2)})
    a = Probe(sc, "meta").meta(date(2025, 3, 15), date(2025, 3, 19))
    sc.env.clock.advance(5)
    b = Probe(sc, "meta").meta(date(2025, 3, 15), date(2025, 3, 19))
    tot = lambda rows, d: sum(r.cents for r in rows if r.date == d)  # noqa: E731
    assert tot(a, date(2025, 3, 19)) < tot(b, date(2025, 3, 19))
    assert tot(a, date(2025, 3, 18)) < tot(b, date(2025, 3, 18))
    assert tot(a, date(2025, 3, 17)) == tot(b, date(2025, 3, 17))


def test_timezone_shift_moves_spend_between_days(make_client) -> None:
    sc = make_client("au_brand", chaos={"meta": Chaos(account_timezone="Asia/Tokyo")})
    assert sc.env.meta.delta_hours == -2  # Tokyo is 2h behind Sydney in January (AEDT)
    rows = Probe(sc, "meta").meta(date(2025, 1, 1), date(2025, 3, 31))
    world = sum(
        int(round(r["spend"] * 100))
        for r in sc.env.backend.world.media.to_pylist()
        if r["channel_id"] == "meta"
    )
    got = sum(r.cents for r in rows)
    assert got < world  # the first two hours of 1 January fall before the account's history
    assert world - got < world / 90 * 2 / 24 * 1.5 + 100


def test_lift_study_runs_until_end(make_client) -> None:
    sc = make_client()
    s = sc.env.meta.studies[0]
    sc.env.clock.set(s.end)
    tok = sc.token("meta")
    body = meta_get(sc, tok, f"/v25.0/{s.id}", fields="name,type,objectives").json()
    assert body["type"] == "LIFT" and body["objectives"]["data"][0]["results"] == []
    sc.env.clock.set(s.end + timedelta(days=1))
    body = meta_get(sc, tok, f"/v25.0/{s.id}", fields="objectives").json()
    res = body["objectives"]["data"][0]["results"][0]
    assert (
        res["incremental_value_lower"] < res["incremental_value"] < res["incremental_value_upper"]
    )


def _study_result(sc, s) -> dict:
    sc.env.clock.set(s.end + timedelta(days=1))
    body = meta_get(sc, sc.token("meta"), f"/v25.0/{s.id}", fields="objectives").json()
    return body["objectives"]["data"][0]["results"][0]


def long_carryover_brand():
    from caliper.contracts import WorldConfig
    from caliper_sim.brands.presets import preset

    b = preset("us_dtc", n_days=120)
    cfg = b.world.model_dump()
    for ch in cfg["channels"]:
        if ch["channel_id"] == "meta":
            ch["adstock"]["params"]["decay"] = 0.99
    return b.model_copy(update={"world": WorldConfig.model_validate(cfg)})


def test_lift_truth_is_the_study_window_effect(make_client) -> None:
    """Review M1 #2: with long carryover, the study's truth is the KPI difference
    from removing Meta during the study only, not the channel's contributions
    in the window (which include carryover from before it)."""
    from caliper.contracts import Intervention
    from caliper_sim.worlds import NATIONAL_GEO_ID, simulate

    sc = make_client(long_carryover_brand())
    s = sc.env.meta.studies[0]
    s0 = sc.env.config.start_date
    lo, hi = (s.start - s0).days, (s.end - s0).days + 1
    removed = Intervention(
        channel_id="meta",
        geo_ids=[NATIONAL_GEO_ID],
        start_day=lo,
        end_day=hi,
        spend_multiplier=0.0,
    )
    now = sc.env.backend.world
    cf = simulate(sc.env.config, [*now.interventions, removed])

    def window(w) -> float:
        return sum(r["true_value"] for r in w.kpi.to_pylist() if s.start <= r["date"] <= s.end)

    truth = window(now) - window(cf)
    contributions = sum(
        r["value"]
        for r in now.contributions.to_pylist()
        if r["channel_id"] == "meta" and s.start <= r["date"] <= s.end
    )
    assert contributions > 2 * truth > 0, "the scenario has heavy pre-study carryover"
    got = _study_result(sc, s)["incremental_value"]
    assert abs(got / truth - 1) <= 0.05 + 1e-9, f"lift {got:.0f} vs truth {truth:.0f}"


def test_auto_lift_study_uses_the_worlds_meta_channel(make_client) -> None:
    """Review M1 #4: the automatic study covers the actual Meta channel."""
    from caliper_sim.brands.presets import Brand
    from caliper_sim.worlds.presets import meridian_like

    cfg = meridian_like(n_geos=2, n_weeks=12)
    sc = make_client(Brand(brand_id="m", name="M", timezone="UTC", world=cfg))
    (s,) = sc.env.meta.studies
    assert s.channel_id == "channel0"
    assert _study_result(sc, s)["incremental_value"] > 0
    with pytest.raises(ValueError, match="not a Meta channel"):
        sc.env.meta.add_lift_study(s.start, s.end, channel_id="channel1")
    with pytest.raises(ValueError, match="not a Meta channel"):
        sc.env.meta.add_lift_study(s.start, s.end, channel_id="nope")


def test_lift_disagrees_check_uses_the_window_effect(make_client) -> None:
    """Review M1 #2: the case checker scores the lift against the same
    study-window counterfactual, so a 2x-biased study reads as 2x."""
    from caliper_sim.cases.checks import CHECKS

    sc = make_client(long_carryover_brand(), chaos={"meta": Chaos(lift_bias=2.0)})
    sc.env.clock.set(sc.env.meta.studies[0].end + timedelta(days=1))
    CHECKS["lift_disagrees"](sc, bias=2.0, tolerance=0.11)
