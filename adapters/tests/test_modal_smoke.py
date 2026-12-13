"""Real reference fits on Modal. Skipped unless CALIPER_RUN_MODAL=1.

Uses the real fit cache (data/cache/reference_fits), so a second run costs
nothing; set CALIPER_NO_CACHE=1 as well to force fresh fits.
"""

import numpy as np
import pytest

from caliper.contracts import Actor
from caliper_adapters import compute
from caliper_adapters.fixtures import SMOKE_DATASET, smoke_spec
from caliper_adapters.runs import load_dataset, make_engine, parse_dataset_arg

pytestmark = pytest.mark.modal


@pytest.fixture(autouse=True)
def _paid_compute():
    """Real fits pass the same gate as any other: compute on in caliper.toml, and a grant."""
    if not compute.modal_enabled():
        pytest.fail(
            "set [compute] modal_enabled = true in caliper.toml to run the Modal smoke tests"
        )
    with compute.granted(compute.Grant(Actor(kind="agent", id="smoke-test"), None, via="fit")):
        yield


@pytest.fixture(scope="module")
def sample():
    return load_dataset(parse_dataset_arg(SMOKE_DATASET))


def _check(out, spec, *, expect_decay: bool = True):
    chans = [c.name for c in spec.channels]
    s = spec.sampler
    d = out.diagnostics
    assert d.rhat_max is not None and np.isfinite(d.rhat_max) and d.rhat_max >= 0.99
    assert d.ess_bulk_min is not None and d.ess_bulk_min > 0
    assert d.ess_tail_min is not None and d.ess_tail_min > 0
    assert d.divergences is not None and d.divergences >= 0

    by_metric = {}
    for e in out.estimates:
        assert np.isfinite([e.estimate, e.ci_low, e.ci_high]).all(), e
        assert e.ci_low <= e.estimate <= e.ci_high, e
        assert e.ci_level == 0.9
        by_metric.setdefault(e.metric, {})[e.channel] = e
    metrics = {"roi", "mroi", "contribution"} | ({"adstock_decay"} if expect_decay else set())
    assert metrics <= set(by_metric)
    for m in metrics:
        assert set(by_metric[m]) == set(chans), m
    for e in by_metric["roi"].values():
        assert e.estimate > 0 and e.ci_low > 0
    for e in by_metric.get("adstock_decay", {}).values():
        assert e.ci_low >= 0 and e.ci_high <= 1

    for name in ("roi", "mroi", "incremental_outcome"):
        assert out.draws[name].shape == (s.chains, s.draws, len(chans)), name
    assert all(v.shape[:2] == (s.chains, s.draws) for v in out.draws.values())
    assert out.wall_seconds > 0


def test_meridian_fits_on_modal(sample):
    spec = smoke_spec()
    out = make_engine("meridian", "cpu").fit(spec, sample)
    _check(out, spec)
    assert out.engine_version == "2.1.0"
    for name in ("alpha_m", "ec_m", "slope_m", "beta_m", "sigma"):
        assert name in out.draws
    assert out.draws["alpha_m"].shape == (2, 200, 5) and out.draws["sigma"].shape == (2, 200)


def test_pymc_marketing_fits_on_modal(sample):
    spec = smoke_spec(exposure=False)  # PyMC-Marketing fits on spend
    out = make_engine("pymc-marketing", "cpu").fit(spec, sample)
    _check(out, spec)
    assert out.engine_version == "1.2.0" and out.extra["sampler"] == "nutpie"
    assert "adstock_alpha" in out.draws and "y_sigma" in out.draws
