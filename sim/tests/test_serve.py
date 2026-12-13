"""The runner: one app with every simulator, admin endpoints, and the CLI."""

from __future__ import annotations

import json
from datetime import date

import pytest

from caliper_sim import serve
from caliper_sim.backend import SavedWorldBackend, SimulatedWorldBackend, WorldBackend
from caliper_sim.brands.presets import PRESETS, preset
from caliper_sim.testing import sim_client
from caliper_sim.worlds import simulate


def test_admin_endpoints(make_client) -> None:
    sc = make_client()
    info = sc.http.get("/_sim/info").json()
    assert set(info["platforms"]) == {"meta", "google", "tiktok", "shopify", "ga4", "stripe"}
    assert info["platforms"]["google"]["developer_token"].startswith("SIM-")
    assert all(p["client_secret"].startswith("SIM-") for p in info["platforms"].values())
    assert sc.http.post("/_sim/clock", json={"today": "2025-02-01"}).json() == {
        "today": "2025-02-01"
    }
    assert sc.http.post("/_sim/clock", json={"advance_days": 3}).json() == {"today": "2025-02-04"}
    tok = sc.http.post("/_sim/tokens/tiktok", json={}).json()
    assert tok["access_token"].startswith("SIM-tiktok-")
    assert sc.http.post("/_sim/tokens/tiktok/expire").json() == {"ok": True}
    r = sc.http.get(
        "/tiktok/open_api/v1.3/campaign/get/",
        headers={"Access-Token": tok["access_token"]},
        params={"advertiser_id": sc.env.tiktok.account.id},
    )
    assert r.json()["code"] == 40102
    xw = sc.http.get("/_sim/crosswalk").json()
    assert len(xw) == len(sc.env.config.geos) and xw[0]["google_resource"].startswith(
        "geoTargetConstants/"
    )
    fx = sc.http.get(
        "/_sim/fx", params={"on": "2025-02-01", "from_currency": "USD", "to_currency": "AUD"}
    )
    assert 1.4 < fx.json()["rate"] < 1.6
    assert sc.http.get("/_sim/interventions").json() == []
    assert sc.http.post("/_sim/tokens/nope", json={}).status_code == 404


def test_meta_geo_search_feeds_the_crosswalk(make_client) -> None:
    sc = make_client()
    body = sc.http.get(
        "/meta/v25.0/search",
        params={
            "access_token": sc.token("meta"),
            "type": "adgeolocation",
            "location_types": json.dumps(["region", "comscore_market"]),
            "q": "cali",
            "limit": "10",
        },
    ).json()
    assert {d["type"] for d in body["data"]} == {"region", "comscore_market"}
    region = next(d for d in body["data"] if d["type"] == "region")
    assert region["key"] == sc.env.crosswalk.by_geo["US-CA"].meta_region_key


def test_tiktok_region_tool(make_client) -> None:
    sc = make_client()
    body = sc.http.get(
        "/tiktok/open_api/v1.3/tool/region/",
        headers={"Access-Token": sc.token("tiktok")},
        params={"advertiser_id": sc.env.tiktok.account.id},
    ).json()
    ids = {r["location_id"] for r in body["data"]["region_info"]}
    assert ids == {g.tiktok_location_id for g in sc.env.crosswalk.geos}


def test_cli_cases(capsys) -> None:
    assert serve.main(["cases"]) == 0
    cases = json.loads(capsys.readouterr().out)
    assert len(cases) >= 20


def test_cli_serve_with_case(monkeypatch) -> None:
    seen = {}

    def fake_run(app, host, port, log_level):  # noqa: ANN001
        seen.update(app=app, host=host, port=port)

    monkeypatch.setattr("uvicorn.run", fake_run)
    assert (
        serve.main(["serve", "--world", "us_dtc", "--port", "8901", "--chaos", "restated_week"])
        == 0
    )
    assert seen["port"] == 8901
    env = seen["app"].state.env
    assert env.meta.chaos.restatement is not None and env.clock.today == date(2025, 4, 20)
    assert serve.main(["serve", "--world", "au_brand", "--n-days", "60"]) == 0
    assert seen["app"].state.env.config.n_days == 60


def test_make_env_rejects_unknown_preset() -> None:
    with pytest.raises(ValueError, match="unknown brand preset"):
        serve.make_env("nope")


def test_saved_world_dir(tmp_path) -> None:
    brand = preset("us_dtc", n_days=40)
    simulate(brand.world).save(tmp_path / "w")
    (tmp_path / "w" / "brand.json").write_text(brand.model_dump_json())
    env = serve.make_env(str(tmp_path / "w"))
    assert isinstance(env.backend, WorldBackend) and isinstance(env.backend, SavedWorldBackend)
    sc = sim_client(env)
    assert sc.http.get("/_sim/info").json()["brand"] == "us_dtc"
    saved = env.backend.world
    # a write re-simulates the saved config through the generator
    env.clock.set(date(2025, 1, 20))
    for c in env.meta.campaigns:
        env.meta.set_exclusions(c.id, {"US-CA"})
    assert env.backend.interventions and env.backend.world is not saved
    ca = [
        r
        for r in env.backend.world.media.to_pylist()
        if r["geo_id"] == "US-CA" and r["channel_id"] == "meta" and r["date"] >= date(2025, 1, 20)
    ]
    assert ca and all(r["spend"] == 0 for r in ca)
    assert env.backend.retract("") and env.backend.world is saved


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_cli_serves_every_world_preset(monkeypatch, name: str) -> None:
    seen = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: seen.update(app=app))
    assert serve.main(["serve", "--world", name, "--n-days", "45"]) == 0
    env = seen["app"].state.env
    assert isinstance(env.backend, SimulatedWorldBackend)
    assert env.config.preset == name and env.config.n_days == 45
    sc = sim_client(env)
    info = sc.http.get("/_sim/info").json()
    assert info["brand"] == name


def test_saved_interventions_survive_new_writes(tmp_path) -> None:
    """Review M1 #1: a saved world's interventions stay applied when a new write
    re-simulates it, and `baseline()` is the no-intervention counterfactual."""
    from caliper.contracts import Intervention

    brand = preset("us_dtc", n_days=120)
    meta_holdout = Intervention(
        channel_id="meta",
        geo_ids=["US-OR"],
        start_day=20,
        end_day=80,
        spend_multiplier=0.0,
        label="saved:meta",
    )
    simulate(brand.world, [meta_holdout]).save(tmp_path / "w")
    be = SavedWorldBackend(tmp_path / "w")
    assert be.interventions == [meta_holdout]

    def meta_or(world, day: int) -> float:
        d0 = world.config.start_date
        return sum(
            r["spend"]
            for r in world.media.to_pylist()
            if r["channel_id"] == "meta" and r["geo_id"] == "US-OR" and (r["date"] - d0).days == day
        )

    assert meta_or(be.world, 30) == 0.0
    be.apply(
        Intervention(
            channel_id="google_search",
            geo_ids=["US-NV"],
            start_day=60,
            end_day=70,
            spend_multiplier=0.0,
            label="google:exclusions",
        )
    )
    assert meta_or(be.world, 30) == 0.0, "an unrelated write undid the saved holdout"
    assert be.world.interventions == be.interventions
    assert [i.label for i in be.interventions] == ["saved:meta", "google:exclusions"]
    assert meta_or(be.baseline(), 30) > 0 and be.baseline().interventions == []
    be.retract("google:")
    assert meta_or(be.world, 30) == 0.0 and be.interventions == [meta_holdout]
