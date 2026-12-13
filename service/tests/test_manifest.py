from caliper.contracts import Actor, EngineInfo, Estimate, RunKind
from caliper.manifest import build_manifest, result_hash
from caliper.runs import execute


def _manifest(seed: int):
    return build_manifest(
        RunKind.FIT,
        EngineInfo(name="toy", version="1"),
        Actor(kind="system", id="test"),
        seeds={"engine": seed},
    )


def test_manifest_records_provenance():
    m = _manifest(1)
    assert m.git_commit  # running inside the repo
    assert "uv.lock" in m.lockfile_hashes
    assert m.machine.cpu_count >= 1
    assert len(m.machine.hostname_hash) == 16


def test_toy_runner_is_deterministic_per_seed():
    m = _manifest(3)
    assert execute(m).result_hash == execute(m).result_hash
    assert execute(_manifest(4)).result_hash != execute(m).result_hash


def test_result_hash_ignores_order_and_float_noise():
    a = Estimate(channel="a", metric="roi", estimate=1.0, ci_low=0.5, ci_high=1.5)
    b = Estimate(channel="b", metric="roi", estimate=2.0, ci_low=1.0, ci_high=3.0)
    b_noisy = b.model_copy(update={"estimate": 2.0 + 1e-13})
    assert result_hash([a, b]) == result_hash([b_noisy, a])
