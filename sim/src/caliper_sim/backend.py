"""Where the simulators get their world from.

Platforms and brands never call `simulate()` directly. They hold a
`WorldBackend`: a config, the interventions applied so far, and the current
`World`. A geo exclusion written to a simulated platform becomes interventions
on the backend; the world is re-simulated lazily the next time it's read.

`SimulatedWorldBackend` is the backend everything uses (the Rust generator
via `caliper_sim.worlds.simulate`); `CachingBackend` takes any simulate
function, so a test can serve hand-built tables through the same interface.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from caliper.contracts import Intervention, WorldConfig
from caliper_sim.worlds import World, simulate

SimulateFn = Callable[[WorldConfig, Sequence[Intervention]], World]


@runtime_checkable
class WorldBackend(Protocol):
    """A world that can be changed by interventions.

    `version` increases on every change so readers can cache derived data.
    """

    @property
    def config(self) -> WorldConfig: ...

    @property
    def interventions(self) -> list[Intervention]: ...

    @property
    def version(self) -> int: ...

    @property
    def world(self) -> World:
        """The current world (re-simulated lazily after a change)."""
        ...

    def apply(self, intervention: Intervention) -> None:
        """Add one intervention."""
        ...

    def retract(self, label_prefix: str) -> list[Intervention]:
        """Remove every intervention whose label starts with `label_prefix`; return them."""
        ...

    def baseline(self) -> World:
        """The same world with no interventions (the counterfactual)."""
        ...


class CachingBackend:
    """Shared bookkeeping: interventions, version counter, lazy re-simulation."""

    def __init__(self, config: WorldConfig, simulate_fn: SimulateFn) -> None:
        self._config = config
        self._simulate = simulate_fn
        self._interventions: list[Intervention] = []
        self._version = 0
        self._world: World | None = None
        self._baseline: World | None = None

    @property
    def config(self) -> WorldConfig:
        return self._config

    @property
    def interventions(self) -> list[Intervention]:
        return list(self._interventions)

    @property
    def version(self) -> int:
        return self._version

    @property
    def world(self) -> World:
        if self._world is None:
            if not self._interventions:
                self._world = self.baseline()
            else:
                self._world = self._simulate(self._config, list(self._interventions))
        return self._world

    def baseline(self) -> World:
        if self._baseline is None:
            self._baseline = self._simulate(self._config, [])
        return self._baseline

    def apply(self, intervention: Intervention) -> None:
        self._interventions.append(intervention)
        self._changed()

    def apply_many(self, interventions: Sequence[Intervention]) -> None:
        if interventions:
            self._interventions.extend(interventions)
            self._changed()

    def retract(self, label_prefix: str) -> list[Intervention]:
        removed = [i for i in self._interventions if (i.label or "").startswith(label_prefix)]
        if removed:
            self._interventions = [i for i in self._interventions if i not in removed]
            self._changed()
        return removed

    def _changed(self) -> None:
        self._version += 1
        self._world = None


class SimulatedWorldBackend(CachingBackend):
    """Production backend: the Rust world generator."""

    def __init__(self, config: WorldConfig) -> None:
        super().__init__(config, simulate)


class SavedWorldBackend(CachingBackend):
    """A world saved with `World.save`, including the interventions it was
    generated with. Those stay applied: new writes compose with them and the
    generator re-simulates the saved config with the whole list. The saved
    tables are served while the list is exactly the saved one. `baseline()` is
    the no-intervention counterfactual, simulated on demand."""

    def __init__(self, directory: Path, simulate_fn: SimulateFn = simulate) -> None:
        saved = World.load(directory)
        super().__init__(saved.config, simulate_fn)
        self._saved = saved
        self._interventions = list(saved.interventions)

    def baseline(self) -> World:
        if not self._saved.interventions:
            return self._saved
        return super().baseline()

    @property
    def world(self) -> World:
        if self._interventions == self._saved.interventions:
            return self._saved
        return super().world
