"""Review M2 #6 (fits read immutable snapshots, by id) and #7 (a refit never replaces the original)."""

from __future__ import annotations

import pytest
from adapter_fixtures import cli, freeze_dataset, install_fake, make_dataset, make_spec, make_tokens

from caliper_adapters import cache, results
from caliper_adapters.wire import dataset_to_npz

pytestmark = pytest.mark.db


@pytest.fixture
def fake(monkeypatch):
    return install_fake(monkeypatch)


@pytest.fixture
def t(db_engine):
    return make_tokens()


def _fit(tmp_path, t, *source, token="agent", spec=None):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text((spec or make_spec()).model_dump_json())
    return cli(
        "fit", "--engine", "meridian", "--spec", str(spec_path), *source,
        "-w", t["ws"], "--token", t[token],
    )  # fmt: skip


def _roi(env):
    return {e["channel"]: e["estimate"] for e in env["data"]["estimates"] if e["metric"] == "roi"}


# --- #6 -----------------------------------------------------------------------


def test_fit_freezes_its_input_and_replays_after_the_file_is_gone(fake, compute_on, t, tmp_path):
    from caliper.datasets import load_snapshot
    from caliper.db import session_scope

    path = tmp_path / "data.npz"
    data = make_dataset()
    path.write_bytes(dataset_to_npz(data))
    code, env = _fit(tmp_path, t, "--dataset", str(path))
    assert code == 0, env
    sid, run_id = env["data"]["data_snapshot_id"], env["data"]["run_id"]
    with session_scope() as s:
        frozen = load_snapshot(s, sid)
    assert frozen.content_hash() == data.content_hash()

    # the reviewer's scenario: the input file is refreshed, then deleted
    path.write_bytes(dataset_to_npz(make_dataset(seed=3)))
    code, env = cli("replay", run_id)
    assert code == 0 and env["data"]["match"] is True, env
    path.unlink()
    code, env = cli("replay", run_id)
    assert code == 0 and env["data"]["match"] is True, env
    assert fake.calls == 1


def test_fit_accepts_the_services_frozen_snapshot_format(fake, compute_on, t, tmp_path):
    """`--dataset` on a snapshot file written by caliper.datasets.freeze (was KeyError('__meta__'))."""
    import obstore

    from caliper.storage import get_store

    sid = freeze_dataset(make_dataset(), t["ws"])
    store, _ = get_store()
    path = tmp_path / f"{sid}.npz"
    path.write_bytes(bytes(obstore.get(store, f"snapshots/{sid}.npz").bytes()))
    code, env = _fit(tmp_path, t, "--dataset", str(path))
    assert code == 0, env
    assert env["data"]["data_snapshot_id"] == sid  # content-addressed: same data, same id


def test_fit_by_snapshot_id(fake, compute_on, t, tmp_path):
    sid = freeze_dataset(make_dataset(), t["ws"])
    code, env = _fit(tmp_path, t, "--snapshot", sid)
    assert code == 0 and env["data"]["data_snapshot_id"] == sid, env
    code, env = _fit(tmp_path, t, "--snapshot", sid, "--dataset", "meridian-sample")
    assert code == 1 and env["errors"][0]["code"] == "E_DATASET"


def test_fit_defaults_to_the_workspaces_newest_load(fake, compute_on, t, tmp_path):
    """No --snapshot: the newest `caliper data load` in this workspace, as readiness does."""
    other = make_tokens("ws_other")
    freeze_dataset(make_dataset(seed=1), t["ws"])
    newest = freeze_dataset(make_dataset(seed=2), t["ws"])
    freeze_dataset(make_dataset(seed=3), other["ws"])  # newer, but another workspace's
    code, env = _fit(tmp_path, t)
    assert code == 0, env
    assert env["data"]["data_snapshot_id"] == newest


def test_snapshot_must_be_loaded_into_the_callers_workspace(fake, compute_on, t, tmp_path):
    """Snapshot ids are global content addresses; a workspace may fit only what it loaded."""
    other = make_tokens("ws_other")
    theirs = freeze_dataset(make_dataset(seed=4), other["ws"])
    code, env = _fit(tmp_path, t, "--snapshot", theirs)
    assert code == 1 and env["errors"][0]["code"] == "E_SNAPSHOT_NOT_IN_WORKSPACE", env
    assert f"-w {t['ws']}" in env["errors"][0]["hint"]
    assert fake.calls == 0

    # frozen but never loaded anywhere: still not this workspace's
    orphan = freeze_dataset(make_dataset(seed=5), t["ws"], record_load=False)
    code, env = _fit(tmp_path, t, "--snapshot", orphan)
    assert code == 1 and env["errors"][0]["code"] == "E_SNAPSHOT_NOT_IN_WORKSPACE"

    # the same data loaded here too: now it is ours (one content-addressed row, two loads)
    assert freeze_dataset(make_dataset(seed=4), t["ws"]) == theirs
    code, env = _fit(tmp_path, t, "--snapshot", theirs)
    assert code == 0 and env["data"]["data_snapshot_id"] == theirs, env

    # a legacy load with no workspace belongs to nobody: refused (D115)
    from sqlalchemy import delete

    from caliper.db import session_scope
    from caliper.db.models import Run

    shared = freeze_dataset(make_dataset(seed=6), None)
    before = fake.calls
    try:
        code, env = _fit(tmp_path, t, "--snapshot", shared)
        assert code == 1 and env["errors"][0]["code"] == "E_SNAPSHOT_NOT_IN_WORKSPACE", env
        assert fake.calls == before
    finally:
        with session_scope() as s:
            s.execute(
                delete(Run).where(
                    Run.data_snapshot_id == shared,
                    Run.workspace_id.is_(None),
                    Run.engine == "data_load",
                )
            )


def test_a_dataset_frozen_by_a_fit_can_be_refitted_by_id(
    fake, compute_on, t, tmp_path, monkeypatch
):
    from caliper_adapters import datasets

    sample = make_dataset(n_geos=4, n_periods=10, seed=7, snapshot_id="meridian-sample@x:4x10")
    monkeypatch.setattr(datasets, "meridian_sample", lambda g=None, t_=None: sample)
    code, env = _fit(tmp_path, t, "--dataset", "meridian-sample:4x10")
    assert code == 0, env
    sid = env["data"]["data_snapshot_id"]
    code, env = _fit(tmp_path, t, "--snapshot", sid)
    assert code == 0 and env["data"]["data_snapshot_id"] == sid, env
    other = make_tokens("ws_other")
    code, env = _fit(tmp_path, other, "--snapshot", sid)
    assert code == 1 and env["errors"][0]["code"] == "E_SNAPSHOT_NOT_IN_WORKSPACE"


def test_a_tampered_snapshot_is_refused_on_replay(fake, compute_on, t, tmp_path):
    import obstore

    from caliper.datasets import _to_npz
    from caliper.storage import get_store

    code, env = _fit(tmp_path, t, "--snapshot", freeze_dataset(make_dataset(), t["ws"]))
    sid, run_id = env["data"]["data_snapshot_id"], env["data"]["run_id"]
    store, _ = get_store()
    obstore.put(store, f"snapshots/{sid}.npz", _to_npz(make_dataset(seed=9)))
    code, env = cli("replay", run_id)
    assert code == 1 and env["errors"][0]["code"] == "E_REPLAY_FAILED", env
    assert "doesn't match its recorded hash" in env["errors"][0]["message"]


def test_meridian_sample_goes_through_the_same_freeze(fake, compute_on, t, tmp_path, monkeypatch):
    from caliper.datasets import load_snapshot
    from caliper.db import session_scope
    from caliper.db.models import DataSnapshot
    from caliper_adapters import datasets

    sample = make_dataset(n_geos=4, n_periods=10, snapshot_id="meridian-sample@4229a279581b:4x10")
    monkeypatch.setattr(datasets, "meridian_sample", lambda g=None, t_=None: sample)
    code, env = _fit(tmp_path, t, "--dataset", "meridian-sample:4x10")
    assert code == 0, env
    sid = env["data"]["data_snapshot_id"]
    code, shown = cli("runs", "show", env["data"]["run_id"])
    ref = shown["data"]["manifest"]["params"]["dataset"]
    assert ref == {
        "source": "meridian-sample",
        "n_geos": 4,
        "n_periods": 10,
        "pinned": "meridian-sample@4229a279581b:4x10",
    }
    with session_scope() as s:
        row = s.get(DataSnapshot, sid)
        assert row.uri.endswith(f"snapshots/{sid}.npz")
        assert load_snapshot(s, sid).content_hash() == sample.content_hash()


# --- #7 -----------------------------------------------------------------------


def test_refit_is_a_new_run_and_never_replaces_the_original(fake, compute_on, t, tmp_path):
    """The reviewer's scenario: original ROI 1, refit ROI 2, then a plain replay."""
    from caliper.db import session_scope
    from caliper.db.models import Run

    code, env = _fit(tmp_path, t, "--snapshot", freeze_dataset(make_dataset(), t["ws"]))
    assert code == 0, env
    run_id, original_roi, original_hash = (
        env["data"]["run_id"],
        _roi(env),
        env["data"]["result_hash"],
    )
    key_path = cache.cache_root() / "reference_fits"
    cached = {p: p.read_bytes() for p in key_path.rglob("*.npz")}

    fake.roi_scale = 2.0  # the next Modal call returns a different posterior
    code, env = cli("replay", run_id, "--no-cache", "--token", t["analyst"])
    new_id = env["data"]["run_id"]
    assert new_id != run_id and env["data"]["parent_run_id"] == run_id
    assert env["data"]["match"] is False and env["data"]["within_mc_error"] is False
    assert code == 1 and env["errors"][0]["code"] == "E_REFIT_DIFFERS", env
    for item in env["data"]["comparison"]["items"]:
        assert item["z"] > 3 and item["within"] is False and item["mcse"] > 0
    refit_roi = _roi(env)
    assert all(refit_roi[c] == pytest.approx(2 * original_roi[c]) for c in original_roi)

    # the original is untouched: its stored result, its cache entry, its record
    code, env = cli("replay", run_id)
    assert (
        code == 0 and env["data"]["match"] is True and env["data"]["replay_hash"] == original_hash
    )
    assert {e.channel: e.estimate for e in results.get(run_id).estimates} == original_roi
    assert {p: p.read_bytes() for p in key_path.rglob("*.npz")} == cached
    with session_scope() as s:
        new = s.get(Run, new_id)
        assert new.parent_run_id == run_id and new.status == "succeeded"
        assert new.manifest["comparison"]["parent_run_id"] == run_id
        assert new.manifest["reason"] == f"refit of {run_id} without the cache"
        assert len(new.manifest["compute_calls"]) == 1
        assert s.get(Run, run_id).result_hash == original_hash
    assert fake.calls == 2


def test_refit_within_monte_carlo_error_is_ok(fake, compute_on, t, tmp_path):
    code, env = _fit(tmp_path, t, "--snapshot", freeze_dataset(make_dataset(), t["ws"]))
    run_id = env["data"]["run_id"]
    fake.roi_scale = 1.0 + 1e-6  # a different, but statistically indistinguishable, posterior
    code, env = cli("replay", run_id, "--no-cache", "--token", t["agent"])
    assert code == 0, env
    assert env["data"]["match"] is False and env["data"]["within_mc_error"] is True
    assert all(i["within"] for i in env["data"]["comparison"]["items"])


def test_fit_no_cache_keeps_the_first_cache_entry(fake, compute_on, t, tmp_path):
    code, env = _fit(tmp_path, t, "--snapshot", freeze_dataset(make_dataset(), t["ws"]))
    first = _roi(env)
    fake.roi_scale = 2.0
    spec_path = tmp_path / "spec.json"
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", str(spec_path), "--snapshot",
        env["data"]["data_snapshot_id"], "--no-cache", "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 0 and _roi(env) != first
    import os

    os.environ.pop("CALIPER_NO_CACHE", None)  # `fit --no-cache` sets it in-process
    code, env = cli(
        "fit", "--engine", "meridian", "--spec", str(spec_path), "--snapshot",
        env["data"]["data_snapshot_id"], "-w", t["ws"], "--token", t["agent"],
    )  # fmt: skip
    assert code == 0 and env["data"]["cache_hit"] is True and _roi(env) == first
