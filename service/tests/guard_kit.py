"""A simulated brand for the experiment guard's tests (package 7).

`GuardWorld` puts a simulated brand's ad platforms (`caliper_sim`, in-process) behind the
guard's read-only clients, loads the brand's data as it stood on a day into a
workspace, and plays the company's own agent: the one that applies approved change
lists with its own write access, each change on its effective day. Caliper never writes
to the platforms; only this test agent does, and only to the simulators.
"""

from __future__ import annotations

import json
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

runner = CliRunner()


def cli(*args: str, env: dict | None = None) -> tuple[int, dict]:
    from caliper.cli.main import app

    res = runner.invoke(app, [*args, "--json"], env={"CALIPER_TOKEN": "", **(env or {})})
    try:
        return res.exit_code, json.loads(res.stdout)
    except json.JSONDecodeError:
        raise AssertionError(f"no envelope: {res.stdout!r} {res.exception!r}") from None


class GuardWorld:
    def __init__(self, env, tmp: Path, monkeypatch, *, cap: float = 20.0) -> None:  # noqa: ANN001
        from service_testkit import agent_token

        from caliper.auth import issue
        from caliper.config import SafetyCaps
        from caliper.contracts import Actor
        from caliper.db import session_scope
        from caliper.guard import transport
        from caliper.workspaces import ensure_workspace, grant
        from caliper_sim.testing import sim_client

        self.env, self.tmp, self.mp = env, tmp, monkeypatch
        self.sc = sim_client(env)
        monkeypatch.setenv("CALIPER_STORAGE_URL", f"file://{tmp / 'objects'}")
        monkeypatch.setattr(transport, "CLIENT_FACTORY", lambda: self.sc.http)
        monkeypatch.setattr(transport, "BACKOFF_S", 0.0)
        self.ws = f"ws_guard_{uuid.uuid4().hex[:6]}"
        with session_scope() as s:
            ensure_workspace(s, self.ws, "Guard", SafetyCaps(max_holdout_revenue_pct=cap))
            grant(s, self.ws, "boss@example.com", "approver")
            self.boss = issue(
                s, Actor(kind="user", id="boss@example.com"), "t", workspace_id=self.ws
            )
        self.agent = agent_token(self.ws)
        self.loads = 0
        self.pending: list[tuple[str, dict]] = []  # approved changes not effective yet
        self.configure()
        self.set_today(env.clock.today)

    # the guard's connections: read-only tokens in environment variables -------------
    def configure(self, scopes: dict[str, set[str]] | None = None) -> None:
        lines = []
        for p in ("meta", "google", "tiktok"):
            core = self.env.platform(p)
            tok = self.sc.token(p, (scopes or {}).get(p, {core.read_scope}))
            var = f"CALIPER_TEST_{p.upper()}_TOKEN"
            self.mp.setenv(var, tok)
            mount = {"meta": "/meta", "google": "/google-ads", "tiktok": "/tiktok"}[p]
            lines += [
                f"[guard.platforms.{p}]",
                f'base_url = "http://testserver{mount}"',
                f'token_env = "{var}"',
            ]
            if p == "google":
                self.mp.setenv("CALIPER_TEST_GOOGLE_DEV", self.env.google.developer_token)
                lines.append('developer_token_env = "CALIPER_TEST_GOOGLE_DEV"')
            lines.append("")
        path = self.tmp / "caliper.toml"
        path.write_text("\n".join(lines))
        self.mp.setenv("CALIPER_CONFIG", str(path))

    def set_today(self, d: date) -> None:
        """The simulators' day and Caliper's (`CALIPER_TODAY`) move together."""
        self.env.clock.set(d)
        self.mp.setenv("CALIPER_TODAY", d.isoformat())
        due = [(p, c) for p, c in getattr(self, "pending", []) if self._due(c)]
        if due:
            self.pending = [x for x in self.pending if x not in due]
            for p, c in due:
                self._apply_one(c, p)

    def day(self, i: int) -> date:
        return self.env.config.start_date + timedelta(days=i)

    # the brand's data as it stood today ---------------------------------------------
    def load(self) -> str:
        """Export the world up to yesterday and load it; returns the snapshot id."""
        from caliper_sim.export import export_world
        from caliper_sim.lab.loop import _history

        n = (self.env.clock.today - self.env.config.start_date).days
        self.loads += 1
        out = self.tmp / f"data{self.loads}"
        export_world(self.env.brand, _history(self.env.backend.world, n), out, warts=False)
        code, env = cli("data", "load", "-w", self.ws, str(out))
        assert code == 0 and env["ok"], env["errors"]
        return env["data"]["snapshot_id"]

    def design(self, channel: str, start: date, days: int = 14, *extra: str) -> dict:
        code, env = cli(
            "design", "-w", self.ws, "--channel", channel, "--start", start.isoformat(),
            "--end", (start + timedelta(days=days - 1)).isoformat(), "--candidates", "5000",
            *extra,
        )  # fmt: skip
        assert code == 0 and env["ok"], env["errors"]
        return env["data"]

    def guard(self, *args: str, agent: bool = False) -> tuple[int, dict]:
        extra = ("--token", self.agent) if agent else ()
        return cli("guard", *args, "-w", self.ws, *extra)

    def approve(self, proposal_id: str) -> dict:
        """A person approves a proposal and applies it: the issued change list."""
        from caliper.contracts import Actor
        from caliper.db import session_scope
        from caliper.decisions import apply, approve

        boss = Actor(kind="user", id="boss@example.com")
        with session_scope() as s:
            approve(s, proposal_id, boss)
            return apply(s, proposal_id, boss)

    def launch(self, design: dict) -> dict:
        """The agent proposes the launch; a person approves and applies it."""
        from caliper.auth import resolve
        from caliper.contracts import Actor
        from caliper.contracts.proposal import ProposalIn
        from caliper.db import session_scope
        from caliper.decisions import apply, approve, create

        boss = Actor(kind="user", id="boss@example.com")
        with session_scope() as s:
            p = create(
                s,
                self.ws,
                resolve(s, self.agent),
                ProposalIn.model_validate(design["launch_proposal"]),
            )
            approve(s, p.id, boss)
            return apply(s, p.id, boss)

    # the company's agent, with its own write access to the (simulated) accounts -------
    def _due(self, c: dict) -> bool:
        when = c.get("effective_from")
        return when is None or date.fromisoformat(when) <= self.env.clock.today

    def agent_apply(self, change_list: dict, platform: str) -> int:
        """Apply an approved change list on one platform: each change on its effective
        day (the later ones as the clock reaches them). Returns how many campaigns it
        changed now. Only the simulators are written to."""
        changed = 0
        for c in change_list["changes"]:
            if c.get("platform") not in (None, platform):
                continue
            if self._due(c):
                changed += self._apply_one(c, platform)
            else:
                self.pending.append((platform, c))
        return changed

    def _apply_one(self, c: dict, platform: str) -> int:
        core = self.env.platform(platform)
        token = self.sc.token(platform, {core.read_scope, core.write_scope})
        xw = self.env.crosswalk.by_geo
        changed = 0
        camps = [
            k
            for k in core.visible_campaigns()
            if k.channel_id == c["channel"] and (c["campaigns"] is None or k.id in c["campaigns"])
        ]
        for k in camps:
            now = set(core.excluded_geos(k.id))
            if c["action"] == "exclude_geos":
                want = now | set(c["geos"])
            elif c["action"] == "remove_geo_exclusions":
                want = now - set(c["geos"])
            elif c["action"] == "set_location_presence" and platform == "google":
                self._google_presence(token, k.id)
                changed += 1
                continue
            else:
                continue
            if want != now:
                self._set_exclusions(platform, token, k, want, xw)
                changed += 1
        return changed

    def spend_in(self, platform: str, channel: str, geos: list[str], day: date) -> float:
        """What the platform reports the channel spent in some regions on a day (the
        simulator's own delivery, for checking the agent applied changes on time)."""
        import numpy as np

        core = self.env.platform(platform)
        d = core.delivery()
        gi = {g.geo_id: i for i, g in enumerate(self.env.config.geos)}
        camps = [i for i, k in enumerate(core.campaigns) if k.channel_id == channel]
        mask = (
            (d.day == (day - self.env.config.start_date).days)
            & np.isin(d.geo, [gi[g] for g in geos])
            & np.isin(d.campaign, camps)
        )
        return float(d.spend_cents[mask].sum()) / 100

    def _set_exclusions(self, platform: str, token: str, k, want: set[str], xw) -> None:  # noqa: ANN001
        http, url = self.sc.http, self.sc.url
        if platform == "meta":
            regions = [{"key": xw[g].meta_region_key} for g in sorted(want)]
            r = http.post(
                url("meta", f"/v25.0/{self.env.meta.adset_id(k)}"),
                data={
                    "access_token": token,
                    "targeting": json.dumps({"excluded_geo_locations": {"regions": regions}}),
                },
            )
        elif platform == "google":
            cid = self.env.google.cid
            now = set(self.env.google.excluded_geos(k.id))
            ops: list[dict[str, Any]] = [
                {
                    "create": {
                        "campaign": f"customers/{cid}/campaigns/{k.id}",
                        "negative": True,
                        "location": {"geoTargetConstant": xw[g].google_resource},
                    }
                }
                for g in sorted(want - now)
            ] + [
                {"remove": f"customers/{cid}/campaignCriteria/{k.id}~{xw[g].google_criterion_id}"}
                for g in sorted(now - want)
            ]
            r = http.post(
                url("google", f"/v21/customers/{cid}/campaignCriteria:mutate"),
                json={"operations": ops},
                headers={
                    "Authorization": f"Bearer {token}",
                    "developer-token": self.env.google.developer_token,
                },
            )
        else:
            r = http.post(
                url("tiktok", "/open_api/v1.3/adgroup/update/"),
                json={
                    "advertiser_id": self.env.tiktok.account.id,
                    "adgroup_id": self.env.tiktok.adgroup_id(k),
                    "excluded_location_ids": [xw[g].tiktok_location_id for g in sorted(want)],
                },
                headers={"Access-Token": token},
            )
        assert r.status_code == 200, r.text
        if platform == "tiktok":
            assert r.json()["code"] == 0, r.text

    def _google_presence(self, token: str, campaign_id: str) -> None:
        cid = self.env.google.cid
        r = self.sc.http.post(
            self.sc.url("google", f"/v21/customers/{cid}/campaigns:mutate"),
            json={
                "operations": [
                    {
                        "update": {
                            "resourceName": f"customers/{cid}/campaigns/{campaign_id}",
                            "geoTargetTypeSetting": {"positiveGeoTargetType": "PRESENCE"},
                        },
                        "updateMask": "geo_target_type_setting.positive_geo_target_type",
                    }
                ]
            },
            headers={
                "Authorization": f"Bearer {token}",
                "developer-token": self.env.google.developer_token,
            },
        )
        assert r.status_code == 200, r.text

    def monitor_until(self, last: date, *, agent: bool = True) -> list[dict]:
        """Advance one day at a time to `last`, monitoring each morning (with the agent
        token, or as the operator); returns each run's data."""
        runs = []
        d = self.env.clock.today
        while d < last:
            d += timedelta(days=1)
            self.set_today(d)
            code, env = self.guard("monitor", self.eid, agent=agent)
            assert code == 0 and env["ok"], env["errors"]
            runs.append({"today": d, **env["data"]})
        return runs

    eid: str = ""
