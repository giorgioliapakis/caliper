"""One process serving every simulator for a brand.

    caliper-sim serve --world us_dtc --port 8900
    caliper-sim serve --world ./worlds/my_world --chaos restated_week
    caliper-sim cases            # list the edge-case catalogue

Mounts: `/meta`, `/google-ads`, `/tiktok`, `/shopify`, `/ga4`, `/stripe`, and
`/_sim` (clock, tokens, crosswalk, FX, interventions) for tests and demos.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from caliper_sim import fx
from caliper_sim.backend import SavedWorldBackend, SimulatedWorldBackend, WorldBackend
from caliper_sim.brands import ga4, shopify, stripe
from caliper_sim.brands.presets import PRESETS, Brand, preset
from caliper_sim.env import MONEY_ONLY_SOURCES, SimEnv
from caliper_sim.platforms import google_ads, meta, tiktok

MOUNTS = {
    "meta": "/meta",
    "google": "/google-ads",
    "tiktok": "/tiktok",
    "shopify": "/shopify",
    "ga4": "/ga4",
    "stripe": "/stripe",
}


class ClockBody(BaseModel):
    today: date | None = None
    advance_days: int | None = None


class TokenBody(BaseModel):
    scopes: list[str] | None = None
    ttl_seconds: int | None = None


def build_app(env: SimEnv) -> FastAPI:
    app = FastAPI(title="Caliper simulators", docs_url=None, redoc_url=None)
    app.mount(MOUNTS["meta"], meta.create_app(env.meta))
    app.mount(MOUNTS["google"], google_ads.create_app(env.google))
    app.mount(MOUNTS["tiktok"], tiktok.create_app(env.tiktok))
    if not env.count_kpi:  # Shopify and Stripe model money only (D185)
        app.mount(MOUNTS["shopify"], shopify.create_app(env.shopify))
        app.mount(MOUNTS["stripe"], stripe.create_app(env.stripe))
    app.mount(MOUNTS["ga4"], ga4.create_app(env.ga4))
    app.state.env = env

    def core(name: str) -> Any:
        try:
            return env.platform(name)
        except KeyError:
            raise HTTPException(404, f"unknown platform {name}") from None
        except ValueError as e:  # a money-only source on a count-KPI world
            raise HTTPException(404, str(e)) from None

    @app.get("/_sim/info")
    def info() -> dict[str, Any]:
        out: dict[str, Any] = {
            "brand": env.brand.brand_id,
            "world_id": env.config.world_id,
            "today": env.clock.today.isoformat(),
            "platforms": {},
        }
        for name, prefix in MOUNTS.items():
            if env.count_kpi and name in MONEY_ONLY_SOURCES:
                continue  # not mounted (D185)
            c = env.platform(name)
            p: dict[str, Any] = {
                "base_path": prefix,
                "client_id": c.tokens.client_id,
                "client_secret": c.tokens.client_secret,
            }
            if hasattr(c, "account"):
                p.update(
                    account_id=c.account.id,
                    currency=c.account.currency,
                    timezone=c.account.timezone,
                )
            if name == "google":
                p["developer_token"] = env.google.developer_token
            if name in ("shopify", "ga4", "stripe"):
                p["property_id"] = c.property_id
            out["platforms"][name] = p
        return out

    @app.post("/_sim/clock")
    def clock(body: ClockBody) -> dict[str, str]:
        if body.today:
            env.clock.set(body.today)
        if body.advance_days:
            env.clock.advance(body.advance_days)
        return {"today": env.clock.today.isoformat()}

    @app.post("/_sim/tokens/{platform}")
    def issue(platform: str, body: TokenBody | None = None) -> dict[str, Any]:
        c = core(platform)
        body = body or TokenBody()
        tok = c.tokens.issue(set(body.scopes) if body.scopes else None, body.ttl_seconds)
        return {
            "access_token": tok.access_token,
            "refresh_token": tok.refresh_token,
            "scopes": sorted(tok.scopes),
            "expires_in": int(tok.expires_at - c.tokens.now()),
        }

    @app.post("/_sim/tokens/{platform}/expire")
    def expire(platform: str) -> dict[str, bool]:
        core(platform).tokens.expire()
        return {"ok": True}

    @app.post("/_sim/tokens/{platform}/revoke")
    def revoke(platform: str) -> dict[str, bool]:
        core(platform).tokens.revoke()
        return {"ok": True}

    @app.get("/_sim/crosswalk")
    def crosswalk() -> list[dict[str, Any]]:
        return [g.__dict__ | {"google_resource": g.google_resource} for g in env.crosswalk.geos]

    @app.get("/_sim/fx")
    def fx_rate(on: date, from_currency: str, to_currency: str) -> dict[str, Any]:
        return {"date": on.isoformat(), "rate": fx.rate(on, from_currency, to_currency)}

    @app.get("/_sim/interventions")
    def interventions() -> list[dict[str, Any]]:
        return [i.model_dump(mode="json") for i in env.backend.interventions]

    return app


def load_brand(
    world: str, n_days: int | None = None, *, seed: int = 0, profile: str = "typical"
) -> tuple[Brand, WorldBackend]:
    """A saved world directory, a demo brand preset, or a business model (sampled
    from `profile` at `seed`)."""
    path = Path(world)
    if path.is_dir():
        backend = SavedWorldBackend(path)
        cfg = backend.config
        brand = Brand(brand_id=cfg.world_id, name=cfg.world_id, timezone="UTC", world=cfg)
        if (path / "brand.json").exists():
            brand = Brand.model_validate_json((path / "brand.json").read_text())
        return brand, backend
    from caliper_sim.worlds.business import BUSINESS_MODELS, sample

    if world in BUSINESS_MODELS:
        # A scenario-lab business model (D181): a sampled world, not a demo brand.
        overrides = {"history_days": n_days} if n_days else {}
        cfg = sample(world, profile, seed, **overrides).config
        brand = Brand(
            brand_id=cfg.world_id,
            name=f"Lab {world.replace('_', ' ')} brand",
            timezone="UTC",
            world=cfg,
        )
        return brand, SimulatedWorldBackend(cfg)
    kwargs = {"n_days": n_days} if n_days else {}
    brand = preset(world, **kwargs)
    return brand, SimulatedWorldBackend(brand.world)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="caliper-sim", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve every simulator in one process")
    s.add_argument("--world", default="us_dtc", help=f"saved world dir or preset {sorted(PRESETS)}")
    s.add_argument("--port", type=int, default=8900)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--chaos", default=None, help="edge-case id from the catalogue")
    s.add_argument("--n-days", type=int, default=None)
    s.add_argument("--today", type=date.fromisoformat, default=None)
    sub.add_parser("cases", help="list edge cases as JSON")
    e = sub.add_parser("export", help="write a world as a Caliper data-contract dataset")
    e.add_argument(
        "--world",
        default="us_dtc",
        help=f"saved world dir, demo brand {sorted(PRESETS)} or business model "
        "(dtc, omnichannel, saas, mobile_app, b2b, marketplace, qsr)",
    )
    e.add_argument("--seed", type=int, default=0, help="business models: which world to draw")
    e.add_argument(
        "--profile",
        default="typical",
        help="business models: data profile (typical, any, clean, small, large, hard)",
    )
    e.add_argument(
        "--kpi",
        default=None,
        help="funnel worlds: the stage the manifest models (e.g. signups, paid, revenue); "
        "default the world's kpi_name. Every stage is written to kpi_daily",
    )
    e.add_argument(
        "--out", type=Path, required=True, help="directory to write (e.g. data/demo/us_dtc)"
    )
    e.add_argument(
        "--n-days",
        type=int,
        default=None,
        help="days in the complete range (preset worlds; 2 provisional days are added after it)",
    )
    e.add_argument("--format", choices=["parquet", "csv"], default="parquet")
    e.add_argument("--clean", action="store_true", help="leave out the deliberate warts")
    e.add_argument(
        "--messy",
        action="store_true",
        help="add the messy-data dry run's messes (a channel paused, a tracking break, a "
        "spend export gap, KPI gaps, control outliers; caliper_sim.messy, D650)",
    )
    e.add_argument(
        "--end",
        default=None,
        help="move the calendar so the last day of data is this day (YYYY-MM-DD or "
        "'yesterday'), as if pulled the day after; complete.end is 3 days before the pull",
    )
    e.add_argument(
        "--today",
        type=date.fromisoformat,
        default=None,
        help="what 'yesterday' is relative to (default: today in the brand's timezone, or "
        "CALIPER_TODAY), so the export and `caliper data validate` agree on the date",
    )
    tw = sub.add_parser(
        "twin",
        help="read a dataset's shape and build simulated brands shaped like it (D680)",
    )
    tw.add_argument("dataset", type=Path, help="a data-contract dataset directory")
    tw.add_argument("--salt", required=True, help="this twin set's own salt (never reuse one)")
    tw.add_argument("--n", type=int, default=8, help="twins to build")
    tw.add_argument(
        "--out", type=Path, default=None, help="write shape.json and twins/<i>.json here"
    )
    tw.add_argument(
        "--type",
        action="append",
        default=[],
        metavar="CHANNEL=TYPE",
        help="override a channel's inferred type (e.g. tv_brand=linear_tv)",
    )
    tw.add_argument("--compare", action="store_true", help="simulate twin 0 and compare its shape")
    tw.add_argument(
        "--fit",
        default=None,
        metavar="SETUPS",
        help="fit these model setups (comma-separated, or 'all') on every twin and score them "
        "against the twins' truth (D681; needs --out, resumes from its records; about 1.5-3 "
        "min a fit on a year of 50 regions)",
    )
    tw.add_argument(
        "--sampler",
        default=None,
        metavar="CHAINS,WARMUP,DRAWS",
        help="override the calibrated 4,1000,1000 sampler for --fit (quick checks only: the "
        "shown intervals are then the widest)",
    )
    args = parser.parse_args(argv)

    if args.cmd == "twin":
        return _twin(args, parser)

    from caliper_sim.cases import load_catalogue

    if args.cmd == "export":
        from datetime import timedelta
        from inspect import signature

        from caliper import clock
        from caliper_sim.brands.presets import PRESETS as BRANDS
        from caliper_sim.export import PROVISIONAL_DAYS, export_world

        # simulate the provisional days on top, so the complete range is --n-days long
        n_days = args.n_days
        if args.world in BRANDS:
            default = signature(BRANDS[args.world]).parameters["n_days"].default
            n_days = (n_days or default) + PROVISIONAL_DAYS
        elif n_days:
            n_days += PROVISIONAL_DAYS
        brand, backend = load_brand(args.world, n_days, seed=args.seed, profile=args.profile)
        world, messy = backend.world, None
        if args.messy:
            if args.clean:
                parser.error("--messy and --clean together make no sense")
            from caliper_sim.messy import messy_world
            from caliper_sim.worlds import simulate

            cfg, interventions, messy = messy_world(world.config)
            brand = brand.model_copy(update={"world": cfg})
            world = simulate(cfg, interventions)
        end = None
        if args.end == "yesterday":
            # the brand's today, as the validator reads it (not this machine's local date)
            today = args.today or clock.today(brand.timezone)
            end = today - timedelta(days=1)
        elif args.end:
            end = date.fromisoformat(args.end)
        out = export_world(
            brand,
            world,
            args.out,
            fmt=args.format,
            warts=not args.clean,
            end=end,
            kpi=args.kpi,
            messy=messy,
        )
        json.dump(out, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
        return 0
    if args.cmd == "cases":
        cat = load_catalogue()
        json.dump([c.model_dump(mode="json") for c in cat.cases], sys.stdout, indent=2)
        return 0
    env = make_env(args.world, chaos_case=args.chaos, n_days=args.n_days, today=args.today)
    import uvicorn

    uvicorn.run(build_app(env), host=args.host, port=args.port, log_level="info")
    return 0


def _twin(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    import math
    import tempfile

    from caliper.contracts.envelope import Envelope
    from caliper_sim.twin import (
        ShapeError,
        TwinUnsupportedError,
        compare,
        describe,
        read_shape,
        twin_set,
        twin_shape,
    )

    def emit(env: Envelope) -> int:
        def clean(v):  # noqa: ANN001, ANN202 - NaN and inf aren't JSON
            if isinstance(v, float) and not math.isfinite(v):
                return None
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            if isinstance(v, list):
                return [clean(x) for x in v]
            return v

        sys.stdout.write(json.dumps(clean(env.model_dump(mode="json")), indent=2) + "\n")
        return int(env.exit_code)

    types = {}
    for item in args.type:
        cid, sep, kind = item.partition("=")
        if not sep:
            parser.error(f"--type wants CHANNEL=TYPE, got {item!r}")
        types[cid] = kind
    from caliper_sim.twin import score as twin_score

    setups: list[str] = []
    if args.fit is not None:
        setups = (
            list(twin_score.SETUPS)
            if args.fit.strip() == "all"
            else [x.strip() for x in args.fit.split(",") if x.strip()]
        )
        bad = [x for x in setups if x not in twin_score.SETUPS]
        if bad or not setups:
            return emit(
                Envelope.failure(
                    "E_TWIN_SETUP",
                    f"Unknown setup(s): {', '.join(bad) or '(none given)'}.",
                    f"Choose from {', '.join(twin_score.SETUPS)}, or 'all'.",
                )
            )
        if args.out is None:
            return emit(
                Envelope.failure(
                    "E_TWIN_OUT",
                    "--fit writes one record per twin and setup and needs --out.",
                    "Pass --out <dir>; a rerun with the same --out resumes.",
                )
            )
    sampler = None
    if args.sampler is not None:
        try:
            c, w, d = (int(x) for x in args.sampler.split(","))
            if c < 1 or w < 1 or d < 1:
                raise ValueError
            sampler = (c, w, d)
        except ValueError:
            return emit(
                Envelope.failure(
                    "E_TWIN_SAMPLER",
                    f"--sampler wants three positive whole numbers, got {args.sampler!r}.",
                    "Pass CHAINS,WARMUP,DRAWS, e.g. 4,1000,1000 (the calibrated sampler).",
                )
            )
        if not setups:
            return emit(
                Envelope.failure(
                    "E_TWIN_SAMPLER", "--sampler only applies to --fit.", "Add --fit, or drop it."
                )
            )
    if not args.salt.strip():
        return emit(
            Envelope.failure(
                "E_TWIN_SALT", "A twin set needs its own salt.", "Pass a new --salt, never reused."
            )
        )
    try:
        shape = read_shape(args.dataset, types=types)
        with tempfile.TemporaryDirectory() as tmp:
            twins = twin_set(shape, args.salt, args.n, workdir=Path(tmp))
    except ShapeError as e:
        return emit(
            Envelope.failure(
                "E_TWIN_SHAPE", str(e), "Run `caliper data validate` on it, or fix --type."
            )
        )
    except TwinUnsupportedError as e:
        return emit(Envelope.failure("E_TWIN_UNSUPPORTED", str(e), None))
    except (ValueError, RuntimeError) as e:  # a config the generator refuses, no seed left
        return emit(
            Envelope.failure(
                "E_TWIN_BUILD", f"A twin couldn't be built: {e}", "Try another --salt."
            )
        )
    data: dict = {
        "shape": shape.to_dict(),
        "described": describe(shape),
        "twins": [
            {
                "index": t.index,
                "world_id": t.config.world_id,
                "media_share": t.media_share,
                "media_share_drawn": t.media_share_drawn,
                "roi_targets": t.roi_targets,
                "types": t.types,
                "unmatched_controls": t.unmatched_controls,
            }
            for t in twins
        ],
    }
    if args.compare and twins:
        with tempfile.TemporaryDirectory() as tmp:
            data["compare_twin_0"] = compare(shape, twin_shape(twins[0], Path(tmp) / "t0"))
    if args.out:
        try:
            (args.out / "twins").mkdir(parents=True, exist_ok=True)
            (args.out / "shape.json").write_text(json.dumps(shape.to_dict(), indent=2) + "\n")
            for t in twins:
                (args.out / "twins" / f"{t.index}.json").write_text(
                    t.config.canonical_json() + "\n"
                )
        except OSError as e:
            return emit(Envelope.failure("E_TWIN_WRITE", f"Couldn't write {args.out}: {e}", None))
    if setups:
        work = args.out / "fits"
        try:
            recs = twin_score.run(
                twins,
                shape,
                setups,
                work,
                sampler=sampler,
                log=lambda m: print(m, file=sys.stderr, flush=True),
            )
        except Exception as e:  # noqa: BLE001 - a twin the loader or engine refuses
            return emit(
                Envelope.failure(
                    "E_TWIN_FIT",
                    f"Fitting the twins stopped: {type(e).__name__}: {e}",
                    "Records written so far are kept; rerun with the same --out to resume.",
                )
            )
        if "report" in setups:
            from caliper_sim.twin.leans import leans as twin_leans

            doc = twin_leans(shape, recs, salt=args.salt, n_twins=len(twins), sampler=sampler)
            lp = args.out / "twin_leans.json"
            try:
                lp.write_text(doc.model_dump_json(indent=2) + "\n")
            except OSError as e:
                return emit(Envelope.failure("E_TWIN_WRITE", f"Couldn't write {lp}: {e}", None))
            data["leans"] = {
                "file": str(lp),
                "validated": doc.validated,
                "not_validated_because": doc.not_validated_because,
                "over": [c.channel for c in doc.channels if c.lean == "over"],
                "under": [c.channel for c in doc.channels if c.lean == "under"],
                "next": f"caliper report <folder> -w <ws> --twin {lp}",
            }
        data["fits"] = {
            "records": str(work / "records"),
            "sampler": list(sampler) if sampler else None,
            "summary": twin_score.summarise(recs),
            "note": "Scores against the twins' known truth. No setup is chosen and no error "
            "level is claimed for the brand (D682, D683); only the report setup's channel "
            "leans (sign only) are carried to the report, as twin_leans.json (D684, D685).",
        }
    return emit(Envelope.success(data))


def make_env(
    world: str,
    chaos_case: str | None = None,
    n_days: int | None = None,
    today: date | None = None,
    backend_factory: Any = None,
) -> SimEnv:
    """Build an environment for the CLI. `world` is a brand preset name or a
    saved world directory; `backend_factory(config)` overrides the world backend
    for presets and cases."""
    from caliper_sim.cases import build_case_env, load_catalogue

    if chaos_case:
        case = load_catalogue().get(chaos_case)
        return build_case_env(case, backend_factory=backend_factory, today=today)
    brand, backend = load_brand(world, n_days)
    if backend_factory is not None and not Path(world).is_dir():
        backend = backend_factory(brand.world)
    return SimEnv(brand, backend, today=today)


if __name__ == "__main__":
    raise SystemExit(main())
