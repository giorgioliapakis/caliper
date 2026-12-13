import numpy as np

from caliper.config import CaliperConfig, StorageConfig
from caliper.storage import get_draws_table, put_draws


def test_draws_round_trip(tmp_path):
    cfg = CaliperConfig(storage=StorageConfig(url=f"file://{tmp_path}"))
    rng = np.random.default_rng(0)
    draws = {"roi": rng.normal(size=(2, 5, 3)), "sigma": rng.normal(size=(2, 5))}
    uri = put_draws("fit_abc", draws, cfg)
    assert uri.endswith("draws/fit_abc.parquet")
    t = get_draws_table("fit_abc", cfg)
    assert t.num_rows == 10
    np.testing.assert_array_equal(t["roi[2]"].to_numpy().reshape(2, 5), draws["roi"][:, :, 2])
    np.testing.assert_array_equal(t["sigma"].to_numpy().reshape(2, 5), draws["sigma"])
