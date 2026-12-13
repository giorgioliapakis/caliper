import subprocess
import sys

import numpy as np
from adapter_fixtures import make_dataset, make_spec

from caliper.contracts import Diagnostics, Estimate
from caliper.engines import FitOutput
from caliper_adapters import cache
from caliper_adapters.wire import (
    dataset_from_npz,
    dataset_hash,
    dataset_to_npz,
    fit_from_npz,
    fit_to_npz,
)


def _same(a, b):
    assert a.dates == b.dates and a.geos == b.geos and a.channels == b.channels
    assert a.control_names == b.control_names and a.revenue_per_kpi == b.revenue_per_kpi
    assert a.snapshot_id == b.snapshot_id
    for name in ("kpi", "spend", "population", "exposure", "controls"):
        x, y = getattr(a, name), getattr(b, name)
        assert (x is None) == (y is None), name
        if x is not None:
            np.testing.assert_array_equal(x, y)


def test_dataset_round_trip(dataset):
    back = dataset_from_npz(dataset_to_npz(dataset))
    _same(dataset, back)
    assert dataset_hash(back) == dataset_hash(dataset)


def test_dataset_round_trip_without_optional_arrays():
    d = make_dataset(exposure=None, controls=None, control_names=[], revenue_per_kpi=2.5)
    back = dataset_from_npz(dataset_to_npz(d))
    _same(d, back)
    assert back.exposure is None and back.controls is None and back.revenue_per_kpi == 2.5


def test_npz_has_no_pickles(dataset):
    # allow_pickle=False on load would raise if any array were an object array
    blob = dataset_to_npz(dataset)
    with np.load(__import__("io").BytesIO(blob), allow_pickle=False) as z:
        assert all(z[k].dtype != object for k in z.files)


def test_dataset_hash_tracks_content_not_name(dataset):
    h = dataset_hash(dataset)
    renamed = make_dataset(snapshot_id="another-name")
    assert dataset_hash(renamed) == h
    changed = make_dataset()
    changed.kpi[0, 0] += 1e-9
    assert dataset_hash(changed) != h
    relabelled = make_dataset(geos=["a", "b", "c"])
    assert dataset_hash(relabelled) != h


def test_fit_output_round_trip():
    rng = np.random.default_rng(1)
    out = FitOutput(
        estimates=[Estimate(channel="ch0", metric="roi", estimate=1.2, ci_low=0.5, ci_high=2.0)],
        diagnostics=Diagnostics(
            rhat_max=1.004, ess_bulk_min=812.0, ess_tail_min=640.0, divergences=0, converged=True
        ),
        draws={"roi": rng.normal(size=(2, 50, 3)), "sigma": rng.normal(size=(2, 50))},
        engine_version="2.1.0",
        wall_seconds=12.5,
        extra={"devices": ["cpu:0"]},
    )
    back = fit_from_npz(fit_to_npz(out))
    assert back.estimates == out.estimates and back.diagnostics == out.diagnostics
    assert back.engine_version == "2.1.0" and back.wall_seconds == 12.5
    assert back.extra == {"devices": ["cpu:0"]}
    assert set(back.draws) == {"roi", "sigma"}
    for k in out.draws:
        np.testing.assert_array_equal(back.draws[k], out.draws[k])


def test_cache_key_is_deterministic(dataset, spec):
    h = dataset_hash(dataset)
    k = cache.cache_key(spec, h, "cpu")
    assert k == cache.cache_key(make_spec(), dataset_hash(make_dataset()), "cpu")
    assert len(k) == 64
    # ... and the same in a fresh interpreter (no hash randomisation, no process state)
    code = (
        "import sys; sys.path.insert(0, 'adapters/tests');"
        "from adapter_fixtures import make_dataset, make_spec;"
        "from caliper_adapters import cache; from caliper_adapters.wire import dataset_hash;"
        "print(cache.cache_key(make_spec(), dataset_hash(make_dataset()), 'cpu'))"
    )
    other = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert other == k


def test_cache_key_changes_with_each_input(dataset, spec):
    h = dataset_hash(dataset)
    base = cache.cache_key(spec, h, "cpu")
    reseeded = spec.model_copy(update={"sampler": spec.sampler.model_copy(update={"seed": 8})})
    assert cache.cache_key(reseeded, h, "cpu") != base
    assert cache.cache_key(spec, h, "gpu") != base
    assert cache.cache_key(spec, dataset_hash(make_dataset(seed=1)), "cpu") != base
    assert cache.cache_key(make_spec(seasonality="none"), h, "cpu") != base


def test_cache_put_get_and_no_cache(monkeypatch):
    assert cache.get("meridian", "2.1.0", "k") is None
    path = cache.put("meridian", "2.1.0", "k", b"blob")
    assert path.parts[-4:] == ("reference_fits", "meridian", "2.1.0", "k.npz")
    assert cache.get("meridian", "2.1.0", "k") == b"blob"
    monkeypatch.setenv("CALIPER_NO_CACHE", "1")
    assert cache.get("meridian", "2.1.0", "k") is None
