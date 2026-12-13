"""Spec -> engine mapping: what each adapter accepts, and clear errors for what it can't express."""

import numpy as np
import pytest
from adapter_fixtures import make_dataset, make_spec

from caliper.contracts import ModelSpec
from caliper_adapters.meridian import convert as mconv
from caliper_adapters.pymc import convert as pconv
from caliper_adapters.summarize import UnsupportedSpecError, channel_estimates


def _edit(spec, **update):
    """A validated copy (model_copy(update=) would skip validation)."""
    return ModelSpec.model_validate({**spec.model_dump(), **update})


def _with_channel(spec, i=0, **update):
    chans = spec.model_dump()["channels"]
    chans[i] = {**chans[i], **update}
    return _edit(spec, channels=chans)


# --- Meridian ---------------------------------------------------------------


def test_meridian_plan_maps_spec(spec, dataset):
    p = mconv.plan(spec, dataset)
    assert p.channels == ["ch0", "ch1"] and p.channel_idx == [0, 1]
    assert p.control_idx == [0, 1] and p.kpi_type == "revenue"
    assert p.max_lag == 8 and p.adstock_decay_spec == {"ch0": "geometric", "ch1": "geometric"}
    assert p.knots is None  # Meridian default: one knot per period for geo models
    assert (p.n_chains, p.n_adapt, p.n_burnin, p.n_keep, p.seed) == (2, 50, 50, 50, 7)
    assert p.roi_mu == [mconv.DEFAULT_ROI_MU] * 2 and p.roi_sigma == [mconv.DEFAULT_ROI_SIGMA] * 2


def test_meridian_roi_prior_and_channel_subset(dataset):
    from caliper.contracts.spec import LogNormalPrior

    spec = make_spec(n_channels=1, controls=[], seasonality="none")
    spec = _with_channel(spec, 0, name="ch1", roi_prior=LogNormalPrior(mu=0.5, sigma=0.3))
    p = mconv.plan(spec, dataset)
    assert p.channel_idx == [1] and p.roi_mu == [0.5] and p.roi_sigma == [0.3]
    assert p.knots == 1 and p.control_idx == []


def test_meridian_media_uses_exposure_only_where_asked(dataset):
    spec = _with_channel(make_spec(), 1, exposure_column=None)
    media, spend = mconv.media_arrays(mconv.plan(spec, dataset), dataset)
    np.testing.assert_array_equal(media[..., 0], dataset.exposure[..., 0])
    np.testing.assert_array_equal(media[..., 1], dataset.spend[..., 1])
    np.testing.assert_array_equal(spend, dataset.spend)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: _with_channel(s, 0, saturation={"family": "logistic"}), "only supports Hill"),
        (lambda s: _with_channel(s, 0, adstock={"family": "weibull_cdf"}), "geometric or binomial"),
        (lambda s: _with_channel(s, 1, adstock={"max_lag": 4}), "one max_lag"),
        (lambda s: _with_channel(s, 0, name="tv"), "channel 'tv' is not in the dataset"),
        (lambda s: _edit(s, controls=["weather"]), "control 'weather'"),
        (lambda s: _edit(s, seasonality="fourier"), "knots"),
        (lambda s: _edit(s, time_grain="day"), "weekly"),
        (lambda s: _edit(s, kpi_is_revenue=False), "revenue_per_kpi"),
        (
            lambda s: _edit(s, holdout={"last_n_periods": 12}),
            "leaves no training data",
        ),
    ],
)
def test_meridian_rejects_what_it_cant_express(spec, dataset, change, message):
    with pytest.raises(UnsupportedSpecError, match=message):
        mconv.plan(change(spec), dataset)


def test_meridian_reports_every_problem_at_once(spec, dataset):
    bad = _edit(_with_channel(spec, 0, saturation={"family": "tanh"}), seasonality="fourier")
    with pytest.raises(UnsupportedSpecError) as exc:
        mconv.plan(bad, dataset)
    assert "Hill" in str(exc.value) and "knots" in str(exc.value)


def test_meridian_needs_geos_and_exposure():
    spec = make_spec()
    with pytest.raises(UnsupportedSpecError, match="one geo"):
        mconv.plan(spec, make_dataset(n_geos=1))
    with pytest.raises(UnsupportedSpecError, match="wants exposure"):
        mconv.plan(spec, make_dataset(exposure=None))


def test_meridian_non_revenue_kpi_with_revenue_per_kpi():
    spec = make_spec(kpi="conversions", kpi_is_revenue=False)
    p = mconv.plan(spec, make_dataset(revenue_per_kpi=40.0))
    assert p.kpi_type == "non_revenue" and p.revenue_per_kpi == 40.0


# --- PyMC-Marketing ---------------------------------------------------------


@pytest.fixture
def pymc_spec():
    """Spend-based: the PyMC-Marketing adapter refuses exposure (see test_checks)."""
    return make_spec(exposure=False)


def test_pymc_plan_maps_spec(pymc_spec, dataset):
    p = pconv.plan(pymc_spec, dataset)
    assert p.adstock == "GeometricAdstock" and p.saturation == "HillSaturationSigmoid"
    assert p.max_lag == 8 and p.time_varying_intercept and p.yearly_seasonality is None
    assert (p.chains, p.tune, p.draws, p.seed) == (2, 100, 50, 7)
    assert p.revenue_per_kpi == 1.0 and p.train_periods == 12


def test_pymc_seasonality_holdout_and_logistic(dataset):
    spec = make_spec(exposure=False, seasonality="fourier", holdout={"last_n_periods": 4})
    spec = _with_channel(
        _with_channel(spec, 0, saturation={"family": "logistic"}),
        1,
        saturation={"family": "logistic"},
    )
    p = pconv.plan(spec, dataset)
    assert p.saturation == "LogisticSaturation" and p.yearly_seasonality == 2
    assert not p.time_varying_intercept and p.train_periods == 8


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda s: _with_channel(s, 0, roi_prior={"mu": 0.1, "sigma": 0.5}),
            "doesn't support ROI priors",
        ),
        (lambda s: _with_channel(s, 0, adstock={"family": "delayed"}), "one adstock"),
        (lambda s: _with_channel(s, 0, saturation={"family": "logistic"}), "one saturation"),
        (lambda s: _with_channel(s, 1, adstock={"max_lag": 3}), "one max_lag"),
        (lambda s: _edit(s, controls=["weather"]), "control 'weather'"),
        (lambda s: _edit(s, kpi_is_revenue=False), "revenue_per_kpi"),
    ],
)
def test_pymc_rejects_what_it_cant_express(pymc_spec, dataset, change, message):
    with pytest.raises(UnsupportedSpecError, match=message):
        pconv.plan(change(pymc_spec), dataset)


def test_pymc_long_frames(pymc_spec):
    pytest.importorskip("pandas")
    data = make_dataset()
    X, y = pconv.long_frames(pconv.plan(pymc_spec, data), data)
    assert len(X) == len(y) == 3 * 12
    assert list(X.columns) == ["date", "geo", "ch0", "ch1", "price", "promo"]
    assert abs(X["price"].mean()) < 1e-9 and abs(X["price"].std(ddof=0) - 1) < 1e-9


# --- summaries --------------------------------------------------------------


def test_channel_estimates_are_median_and_central_90():
    draws = np.arange(1, 1001, dtype=float).reshape(2, 500, 1)
    (e,) = channel_estimates("roi", draws, ["tv"])
    assert e.channel == "tv" and e.metric == "roi" and e.ci_level == 0.9
    assert e.estimate == pytest.approx(500.5)
    assert e.ci_low == pytest.approx(np.quantile(draws, 0.05))
    assert e.ci_high == pytest.approx(np.quantile(draws, 0.95))
    with pytest.raises(ValueError, match="expected"):
        channel_estimates("roi", draws, ["tv", "search"])
