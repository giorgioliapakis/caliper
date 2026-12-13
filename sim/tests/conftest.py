"""Test fixtures for the simulators.

Every simulator test runs on real worlds from the Rust generator
(`caliper_sim.worlds.simulate`, built with `maturin develop`), using the demo
brand presets. Tests that need hand-built tables build a `World` directly.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from caliper.contracts import WorldConfig
from caliper_sim.backend import SimulatedWorldBackend, WorldBackend
from caliper_sim.brands.presets import Brand, preset
from caliper_sim.chaos import Chaos
from caliper_sim.env import SimEnv
from caliper_sim.testing import SimClient, sim_client


@pytest.fixture(scope="session")
def backend_factory() -> Callable[[WorldConfig], WorldBackend]:
    return SimulatedWorldBackend


@pytest.fixture
def make_env(backend_factory: Callable[[WorldConfig], WorldBackend]) -> Callable[..., SimEnv]:
    def _make(
        brand: Brand | str = "us_dtc",
        *,
        chaos: dict[str, Chaos] | None = None,
        n_days: int = 90,
        today=None,  # noqa: ANN001
    ) -> SimEnv:
        b = preset(brand, n_days=n_days) if isinstance(brand, str) else brand
        return SimEnv(b, backend_factory(b.world), chaos=chaos, today=today)

    return _make


@pytest.fixture
def make_client(make_env: Callable[..., SimEnv]) -> Callable[..., SimClient]:
    def _make(*args, **kwargs) -> SimClient:  # noqa: ANN002, ANN003
        return sim_client(make_env(*args, **kwargs))

    return _make


@pytest.fixture(autouse=True)
def _no_real_ledger(monkeypatch, tmp_path_factory):  # noqa: ANN001, ANN202
    """No test may read or write the clone's shared spend ledger (D320): each gets its own,
    empty. Tests that need one set `CALIPER_LAB_LEDGER` themselves."""
    monkeypatch.setenv("CALIPER_LAB_LEDGER", str(tmp_path_factory.mktemp("ledger") / "spend.json"))


@pytest.fixture(autouse=True)
def _no_real_modal(monkeypatch):  # noqa: ANN001, ANN202
    """No test may start a real Modal app: the lab's runner gets a backend that fails at
    once. Tests that exercise the runner pass their own fake backend (D280)."""
    from caliper_sim.lab import runner

    def refuse():  # noqa: ANN202
        raise AssertionError("a test reached the real Modal backend")

    monkeypatch.setattr(runner, "ModalBackend", refuse)


@pytest.fixture(autouse=True)
def _no_real_sbc_modal(monkeypatch):  # noqa: ANN001, ANN202
    """Likewise for SBC's Modal path (D336): tests pass a fake backend."""
    from caliper_sim.sbc import remote

    def refuse():  # noqa: ANN202
        raise AssertionError("a test reached the real SBC Modal backend")

    monkeypatch.setattr(remote, "ModalBackend", refuse)
