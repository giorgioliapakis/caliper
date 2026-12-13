"""Brand twins (queue item 5d, D680): simulated brands shaped like a real dataset, with
known truth, to measure how well a model setup recovers brands like it.

`read_shape` summarises a data-contract dataset; `twin_config` / `twin_set` build
simulator worlds from that summary under a salt; `twin_shape` and `compare` read a
twin back so the user can see how alike they are."""

from caliper_sim.twin.build import (
    Twin,
    TwinUnsupportedError,
    media_share,
    twin_config,
    twin_set,
    twin_shape,
)
from caliper_sim.twin.shape import BrandShape, ShapeError, compare, describe, read_shape

__all__ = [
    "BrandShape",
    "ShapeError",
    "Twin",
    "TwinUnsupportedError",
    "compare",
    "describe",
    "media_share",
    "read_shape",
    "twin_config",
    "twin_set",
    "twin_shape",
]
