import pytest
from pydantic import ValidationError

from caliper.contracts import ChannelSpec, Envelope, ExitCode, ModelSpec, Problem


def _spec(**kw):
    base = dict(
        kpi="revenue",
        kpi_is_revenue=True,
        time_grain="week",
        channels=[ChannelSpec(name="search", spend_column="search_spend")],
    )
    base.update(kw)
    return ModelSpec(**base)


def test_envelope_exit_codes():
    assert Envelope.success({"a": 1}).exit_code == ExitCode.OK
    assert Envelope.failure("E_X", "boom").exit_code == ExitCode.ERROR
    env = Envelope(ok=False, errors=[Problem(code="H_APPROVAL", message="needs sign-off")])
    assert env.exit_code == ExitCode.NEEDS_HUMAN


def test_spec_hash_is_stable_and_sensitive():
    a, b = _spec(), _spec()
    assert a.spec_hash() == b.spec_hash()
    assert _spec(time_grain="day").spec_hash() != a.spec_hash()


def test_spec_rejects_duplicate_channels():
    ch = ChannelSpec(name="tv", spend_column="tv_spend")
    with pytest.raises(ValidationError):
        _spec(channels=[ch, ch])


def test_channel_name_pattern():
    with pytest.raises(ValidationError):
        ChannelSpec(name="Paid Social", spend_column="x")


def _world(**kw):
    from datetime import date

    from caliper.contracts import WorldConfig

    base = dict(
        world_id="w1",
        seed=1,
        start_date=date(2025, 1, 1),
        n_days=365,
        geos=[{"geo_id": "g1", "name": "G1", "population": 1000}],
        channels=[
            {"channel_id": "meta", "platform": "meta", "mean_daily_spend": 100, "true_roi": 2}
        ],
    )
    base.update(kw)
    return WorldConfig(**base)


def test_world_hash_stable_and_references_checked():
    assert _world().world_hash() == _world().world_hash()
    assert _world(seed=2).world_hash() != _world().world_hash()
    with pytest.raises(ValidationError):
        _world(correlations=[{"channels": ["meta", "tv"], "rho": 0.9}])


def test_intervention_window_must_be_ordered():
    from caliper.contracts import Intervention

    with pytest.raises(ValidationError):
        Intervention(
            channel_id="meta", geo_ids=["g1"], start_day=10, end_day=10, spend_multiplier=0
        )
