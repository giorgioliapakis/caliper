"""Synthetic datasets and specs for adapter tests (importable from test modules)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from caliper.contracts import Diagnostics, ModelSpec
from caliper.engines import FitOutput, MMMDataset


def make_dataset(
    n_geos: int = 3, n_periods: int = 12, n_channels: int = 2, seed: int = 0, **overrides
) -> MMMDataset:
    rng = np.random.default_rng(seed)
    g, t, c = n_geos, n_periods, n_channels
    spend = rng.gamma(2.0, 100.0, size=(g, t, c))
    kw = dict(
        dates=[date(2024, 1, 1) + timedelta(weeks=i) for i in range(t)],
        geos=[f"geo{i}" for i in range(g)],
        channels=[f"ch{i}" for i in range(c)],
        kpi=1000 + spend.sum(axis=2) * 1.5 + rng.normal(0, 10, size=(g, t)),
        spend=spend,
        population=rng.uniform(1e4, 1e5, size=g),
        exposure=spend * 50,
        controls=rng.normal(size=(g, t, 2)),
        control_names=["price", "promo"],
        snapshot_id="synthetic",
    )
    kw.update(overrides)
    return MMMDataset(**kw)


def make_spec(n_channels: int = 2, exposure: bool = True, **overrides) -> ModelSpec:
    kw = dict(
        kpi="revenue",
        channels=[
            {
                "name": f"ch{i}",
                "spend_column": f"ch{i}_spend",
                **({"exposure_column": f"ch{i}_imps"} if exposure else {}),
            }
            for i in range(n_channels)
        ],
        controls=["price", "promo"],
        sampler={"chains": 2, "warmup": 100, "draws": 50, "seed": 7},
    )
    kw.update(overrides)
    return ModelSpec.model_validate(kw)


def set_compute(tmp_path, monkeypatch, *, enabled: bool):
    """Point CALIPER_CONFIG at a caliper.toml with `[compute] modal_enabled` set as given."""
    cfg = tmp_path / "caliper.toml"
    cfg.write_text(f"[compute]\nmodal_enabled = {'true' if enabled else 'false'}\n")
    monkeypatch.setenv("CALIPER_CONFIG", str(cfg))
    return cfg


class FakeRemote:
    """Stands in for `ModalEngine.remote_fit`: a deterministic FitOutput from the request.

    Counts calls. `roi_scale` multiplies ROI draws, so successive refits can differ
    (set it between calls). Diagnostics claim convergence; Caliper recomputes them locally.
    """

    def __init__(self, version: str = "2.1.0"):
        self.calls = 0
        self.version = version
        self.roi_scale = 1.0
        self.extra_draws: dict[str, np.ndarray] = {}

    def __call__(self, engine, spec_json: str, dataset_npz: bytes) -> bytes:
        from caliper_adapters.summarize import channel_estimates
        from caliper_adapters.wire import dataset_from_npz, fit_to_npz

        self.calls += 1
        spec = ModelSpec.model_validate_json(spec_json)
        data = dataset_from_npz(dataset_npz)
        rng = np.random.default_rng(spec.sampler.seed)
        chans = [c.name for c in spec.channels]
        roi = rng.lognormal(0, 0.3, size=(spec.sampler.chains, spec.sampler.draws, len(chans)))
        roi *= data.kpi.mean() / data.spend.mean() / 10 * self.roi_scale
        return fit_to_npz(
            FitOutput(
                estimates=channel_estimates("roi", roi, chans),
                diagnostics=Diagnostics(
                    rhat_max=1.0, ess_bulk_min=500, ess_tail_min=500, divergences=0, converged=True
                ),
                draws={"roi": roi, "sigma": rng.normal(size=roi.shape[:2]), **self.extra_draws},
                engine_version=self.version,
                wall_seconds=1.0,
            )
        )


def install_fake(monkeypatch, fake: FakeRemote | None = None) -> FakeRemote:
    from caliper_adapters.remote import ModalEngine

    fake = fake or FakeRemote()
    monkeypatch.setattr(ModalEngine, "remote_fit", lambda self, s, d: fake(self, s, d))
    return fake


def cli(*args):
    """Invoke the caliper CLI with --json; (exit code, envelope)."""
    import json

    from typer.testing import CliRunner

    from caliper.cli.main import app

    res = CliRunner().invoke(app, [*args, "--json"])
    return res.exit_code, json.loads(res.stdout)


def make_tokens(ws_prefix: str = "ws_fit"):
    """A workspace with an admin, a viewer, an analyst and an agent; returns their tokens."""
    import uuid

    ws = f"{ws_prefix}_{uuid.uuid4().hex[:6]}"
    code, env = cli("workspace", "create", ws, "--admin", "admin@example.com")
    assert code == 0, env
    admin = env["data"]["admin_token"]
    out = {"ws": ws, "admin": admin}
    for who, role in (("viewer", "viewer"), ("analyst", "analyst")):
        cli("workspace", "grant", f"{who}@example.com", role, "-w", ws, "--token", admin)
        tok = cli("auth", "token", "--for", f"user:{who}@example.com", "-w", ws, "--token", admin)
        out[who] = tok[1]["data"]["token"]
    out["agent"] = cli("auth", "token", "--for", "agent:fitter", "-w", ws, "--token", admin)[1][
        "data"
    ]["token"]
    return out


def freeze_dataset(
    data: MMMDataset, workspace_id: str | None = None, *, record_load: bool = True
) -> str:
    """Freeze through the service's snapshot store and record the load run in the
    workspace, as `caliper data load` does; the snapshot id. `record_load=False`
    leaves a snapshot that no workspace loaded."""
    from caliper import analyses
    from caliper.contracts import Actor
    from caliper.data.load import LOAD_ENGINE
    from caliper.datasets import freeze
    from caliper.db import session_scope

    with session_scope() as s:
        sid = freeze(s, data, workspace_id)
        if record_load:
            analyses.record(
                s,
                LOAD_ENGINE,
                sid,
                Actor(kind="system", id="test"),
                workspace_id=workspace_id,
                params={"origin": "test"},
                reason="test load",
            )
        return sid


def daily_dataset(n_geos: int = 3, n_days: int = 56, seed: int = 0, **overrides) -> MMMDataset:
    """Daily data (no controls), as a brand's own snapshot would be."""
    from datetime import date, timedelta

    kw = dict(
        dates=[date(2025, 1, 6) + timedelta(days=i) for i in range(n_days)],
        controls=None,
        control_names=[],
        kpi_observed=None,
    )
    kw.update(overrides)
    d = make_dataset(n_geos=n_geos, n_periods=n_days, seed=seed, **kw)
    if d.kpi_observed is None:
        d.kpi_observed = np.ones(d.kpi.shape, dtype=bool)
    return d


def run_job(db_engine, job_id: str, max_rounds: int = 10) -> dict:
    """Work the queue until `job_id` finishes (succeeded, or failed after its retries)."""
    from sqlalchemy.orm import Session

    from caliper import jobs

    for _ in range(max_rounds):
        with Session(db_engine) as s:
            jobs.run_one(s, ["fit"])
            s.commit()
            info = jobs.get(s, job_id)
        if info["status"] in ("succeeded", "failed"):
            return info
    raise AssertionError(f"job {job_id} still {info['status']}")
