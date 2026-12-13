"""Reference-engine fixtures recorded on Modal (caliper_adapters.fixtures) are well formed.

They are what later Rust ports compare against, so a malformed or hand-edited
fixture should fail here, not in a port's oracle test.
"""

import numpy as np
import pytest

from caliper.contracts import Diagnostics, Estimate, ModelSpec
from oracles.harness import FIXTURES, load_reference

CASES = [
    ("meridian", "sample_10x52_2x200", "google-meridian", "2.1.0"),
    ("pymc_marketing", "sample_10x52_2x200", "pymc-marketing", "1.2.0"),
]


@pytest.mark.parametrize(("oracle", "case", "name", "version"), CASES)
def test_reference_fixture(oracle, case, name, version):
    assert (FIXTURES / oracle / f"{case}.json").is_file()
    ref = load_reference(oracle, case)
    assert ref["reference"] == {"name": name, "version": version}
    spec = ModelSpec.model_validate(ref["inputs"]["spec"])
    assert len(ref["inputs"]["dataset_hash"]) == 64
    channels = {c.name for c in spec.channels}

    estimates = [Estimate.model_validate(e) for e in ref["outputs"]["estimates"]]
    metrics = {e.metric for e in estimates}
    assert {"roi", "mroi", "contribution", "adstock_decay"} <= metrics
    for m in metrics:
        assert {e.channel for e in estimates if e.metric == m} == channels
    for e in estimates:
        assert np.isfinite([e.estimate, e.ci_low, e.ci_high]).all()
        assert e.ci_low <= e.estimate <= e.ci_high
    assert all(e.estimate > 0 for e in estimates if e.metric == "roi")

    d = Diagnostics.model_validate(ref["outputs"]["diagnostics"])
    assert d.rhat_max is not None and d.ess_bulk_min is not None and d.divergences is not None
