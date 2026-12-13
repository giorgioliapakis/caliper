"""The lab's grid: world cells, experiment programmes, and the dev and eval seed sets.

A *world cell* is business model x data profile x variant:
- 7 business models (`caliper_sim.worlds.business.BUSINESS_MODELS`);
- 4 data profiles: small, typical, large, hard (`PROFILES`);
- 2 variants: `sampled` (as the sampler draws them, which already mixes in
  blocks the core doesn't assume: Weibull TV carryover, Michaelis-Menten and
  tanh saturation, national channels, demand-following spend, halos, funnels)
  and `off_model` (one of `off_model_variants`, by seed, applied to every
  channel: tanh saturation, demand-following spend, Weibull carryover, or tanh
  with demand-following);
plus one stress cell, the `adversarial` preset (collinear, demand-following
spend with an unobserved confounder), brief 7.6's honesty rule.

An *experiment programme* is what the brand tests (`PROGRAMMES`): none, or
1 or 3 geo go-dark tests x big or small channels (by spend rank) x clean,
leaky or contaminated x well or under powered. Every programme is run on
every world: the experiments are cheap and the MMM fit is shared (D212).

Seeds (D213): the dev set uses seeds 0, 1, 2, ...; the eval set uses seeds
hashed from the cell and an index into [2^31, 2^32), so the two never overlap.
The eval set is frozen into `bench/atlas/eval_manifest.json` with each world's
config hash; it is never used to tune settings.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from itertools import product
from typing import Literal

from caliper.contracts import WorldConfig

BUSINESS_MODELS = ("dtc", "omnichannel", "saas", "mobile_app", "b2b", "marketplace", "qsr")
PROFILES = ("small", "typical", "large", "hard")
VARIANTS = ("sampled", "off_model")
OFF_MODEL_KINDS = ("tanh", "demand_following", "weibull", "tanh_demand")
#: The stress cell: brief 7.6 names `adversarial` next to `off_model_variants`.
ADVERSARIAL = ("adversarial", "preset", "sampled")


@dataclass(frozen=True)
class ExtraCell:
    """A world cell outside the business model x profile x variant product: the plug-in
    point for a new business model or a stress world (D254). `build` is
    "module:function", called as function(profile=..., seed=...) and returning a
    `WorldConfig`; None samples the business model with `caliper_sim.worlds.sample`
    (so a business model added there joins with one line here). Adding a cell changes
    the eval set: `caliper lab freeze --extend` adds its worlds (D255)."""

    business_model: str
    profile: str
    variant: str = "sampled"
    build: str | None = None

    @property
    def cell(self) -> tuple[str, str, str]:
        return (self.business_model, self.profile, self.variant)


#: Cells beyond the grid, in order (the adversarial stress world first, as frozen in v1).
EXTRA_CELLS: tuple[ExtraCell, ...] = (
    ExtraCell(*ADVERSARIAL, build="caliper_sim.lab.grid:_adversarial"),
    # the growth-loop business (D232), on the data sizes it is cheap to run (D262)
    ExtraCell("plg", "small"),
    ExtraCell("plg", "typical"),
)

#: The eval set's seed salt. v1 drew manifests v1-v2 (atlas v1); v2 draws a fresh set,
#: disjoint from v1's and from dev (D259). Earlier salts are retired: the manifest
#: lists them and a fresh freeze checks its seeds against theirs.
EVAL_SALT = "caliper-atlas-eval/v2"
RETIRED_SALTS: tuple[str, ...] = ("caliper-atlas-eval/v1",)

SetName = Literal["dev", "eval"]


def world_cells() -> list[tuple[str, str, str]]:
    return [*product(BUSINESS_MODELS, PROFILES, VARIANTS), *(c.cell for c in EXTRA_CELLS)]


def _extra(cell: tuple[str, str, str]) -> ExtraCell | None:
    return next((c for c in EXTRA_CELLS if c.cell == cell), None)


def _adversarial(profile: str, seed: int) -> WorldConfig:  # noqa: ARG001 - one preset
    from caliper_sim.worlds.presets import adversarial

    return adversarial(seed=seed)


@dataclass(frozen=True)
class Programme:
    """What a brand tests. `size`: the tested channels are the biggest (`big`) or
    smallest (`small`) geo-targetable channels by spend. `quality`: `clean`,
    `leaky` (part of the removed delivery still reaches the treated geos) or
    `contaminated` (another channel's spend rises in the treated geos mid-test).
    `power`: `high` (8 weeks, up to 30% of volume) or `low` (3 weeks, 10%)."""

    n_tests: int
    size: str = "-"
    quality: str = "-"
    power: str = "-"

    @property
    def id(self) -> str:
        if self.n_tests == 0:
            return "none"
        return f"{self.n_tests}x_{self.size}_{self.quality}_{self.power}"


PROGRAMMES: tuple[Programme, ...] = (
    Programme(0),
    *(
        Programme(n, size, quality, power)
        for n, size, quality, power in product(
            (1, 3), ("big", "small"), ("clean", "leaky", "contaminated"), ("high", "low")
        )
    ),
)
PROGRAMME_IDS = tuple(p.id for p in PROGRAMMES)


def programme(pid: str) -> Programme:
    for p in PROGRAMMES:
        if p.id == pid:
            return p
    raise KeyError(pid)


@dataclass(frozen=True)
class WorldTask:
    """One world unit to run."""

    set: str
    business_model: str
    profile: str
    variant: str
    seed: int
    index: int

    @property
    def cell(self) -> tuple[str, str, str]:
        return (self.business_model, self.profile, self.variant)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> WorldTask:
        return cls(**{k: d[k] for k in cls.__dataclass_fields__})

    @property
    def off_model_kind(self) -> str | None:
        if self.variant != "off_model":
            return None
        return OFF_MODEL_KINDS[self.seed % len(OFF_MODEL_KINDS)]

    def config(self) -> WorldConfig:
        """The world's config: deterministic in the task."""
        extra = _extra(self.cell)
        if extra is not None and extra.build is not None:
            import importlib

            mod, fn = extra.build.split(":")
            return getattr(importlib.import_module(mod), fn)(profile=self.profile, seed=self.seed)
        from caliper_sim.worlds import sample

        cfg = sample(self.business_model, self.profile, self.seed).config
        kind = self.off_model_kind
        if kind is not None:
            from caliper_sim.worlds.presets import off_model_variants

            cfg = off_model_variants(cfg)[kind]
        return cfg


def seed_for(set_: str, cell: tuple[str, str, str], index: int, salt: str | None = None) -> int:
    """Dev seeds are the index (< 2^31); eval seeds come from the salt, in [2^31, 2^32),
    so the two sets never share a seed."""
    if set_ == "dev":
        return index
    if set_ != "eval":
        raise ValueError(f"unknown set {set_!r} (dev or eval)")
    h = hashlib.sha256(f"{salt or EVAL_SALT}/{'/'.join(cell)}/{index}".encode()).digest()
    return 2**31 + int.from_bytes(h[:4], "little") % (2**31)


def tasks(
    set_: str,
    per_cell: int,
    cells: list[tuple[str, str, str]] | None = None,
    start: int = 0,
    salt: str | None = None,
) -> list[WorldTask]:
    """`per_cell` worlds in every cell (indices `start` .. `start + per_cell - 1`); None
    is every cell, [] none. `salt`: the eval salt (default `EVAL_SALT`)."""
    out = []
    for cell in world_cells() if cells is None else cells:
        for i in range(start, start + per_cell):
            out.append(WorldTask(set_, *cell, seed=seed_for(set_, cell, i, salt), index=i))
    return out
