"""The lockstep check on simulated worlds (D310): the adversarial stress world, whose
meta and tiktok spend move in perfect lockstep (Meridian refused it, D273), is refused
by the Caliper engine and flagged red by readiness; a sampled world is not."""

from __future__ import annotations

import pytest

pytest.importorskip("_caliper_engine")


def _loaded(cell, index):
    from caliper_sim.lab import grid, loop
    from caliper_sim.worlds import simulate

    t = grid.WorldTask("dev", *cell, seed=grid.seed_for("dev", cell, index), index=index)
    cfg = t.config()
    ds, _, _ = loop._load(loop._history(simulate(cfg), cfg.n_days))
    return ds


def test_adversarial_world_is_refused_and_red():
    from caliper.readiness import assess
    from caliper_sim.lab import grid, loop
    from caliper_sim.lab.settings import DEFAULT

    ds = _loaded(grid.ADVERSARIAL, 50)  # the h2h's adversarial world
    prep, refused = loop._prepare(ds, DEFAULT, 51)
    assert prep is None
    assert "CollinearChannelsError" in refused["reason"]
    assert "meta and tiktok move in lockstep" in refused["reason"]
    by = {c.channel: {k.name: k for k in c.checks} for c in assess(ds).channels}
    assert by["meta"]["lockstep"].status == "red"
    assert by["tiktok"]["lockstep"].status == "red"
    assert by["google_search"]["lockstep"].status != "red"


def test_a_sampled_world_is_not_refused():
    from caliper_sim.lab import loop
    from caliper_sim.lab.settings import DEFAULT

    ds = _loaded(("dtc", "typical", "sampled"), 200)
    prep, refused = loop._prepare(ds, DEFAULT, 201)
    assert prep is not None, refused
