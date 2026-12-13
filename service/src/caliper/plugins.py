"""Optional packages (e.g. caliper-adapters) register engines, runners and job handlers
through the `caliper.plugins` entry-point group. They load lazily, on first need."""

from __future__ import annotations

import warnings
from importlib.metadata import entry_points

_loaded = False


def load_plugins() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    for ep in entry_points(group="caliper.plugins"):
        try:
            ep.load()
        except Exception as exc:  # noqa: BLE001 - a broken plugin must not break the core
            warnings.warn(f"caliper plugin {ep.name!r} failed to load: {exc}", stacklevel=2)
