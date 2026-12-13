"""D659's model-side dev study: its committed result rescores from its records, and arm P's
prior has the mean and sd Meridian's total-media-share rule asks for."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "bench" / "offsim-accuracy"


@pytest.fixture(scope="module")
def arms():
    sys.path[:0] = [str(HERE), str(ROOT / "bench" / "exam-dev"), str(ROOT / "bench" / "final-exam")]
    import model_arms

    return model_arms


def test_committed_result_is_what_the_records_rescore_to(arms):
    want = json.loads(arms.OUT.read_text())
    by_arm = {a: arms.rows(a) for a in arms.ARMS}
    keys = set.intersection(*({r["key"] for r in rs} for rs in by_arm.values()))
    assert len(keys) == want["common_worlds"]
    for part, d in want["parts"].items():
        for a, s in d.items():
            rs = [r for r in by_arm[a] if r["key"] in keys and part in ("all", r["part"])]
            assert arms.summary(rs) == s


def test_share_prior_has_meridians_mean_and_sd():
    sys.path.insert(0, str(HERE))
    import arm_product

    rng = np.random.default_rng(0)
    wk = SimpleNamespace(kpi=rng.uniform(50, 100, (3, 20)), kpi_observed=None,
                         revenue_per_kpi=2.0, spend=rng.uniform(0, 5, (3, 20, 4)))  # fmt: skip
    mu, sigma = arm_product.share_prior(wk, 0.4, 0.2)
    total = wk.kpi.sum() * 2.0
    sp = wk.spend.sum(axis=(0, 1))
    mean, var = math.exp(mu + sigma**2 / 2), (math.exp(sigma**2) - 1) * math.exp(2 * mu + sigma**2)
    assert mean == pytest.approx(0.4 * total / sp.sum())
    assert math.sqrt(var) == pytest.approx(0.2 * total / math.sqrt((sp**2).sum()))
