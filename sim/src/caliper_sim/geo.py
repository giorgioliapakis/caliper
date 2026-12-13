"""Platform geo keys for a world's geos.

Each platform names places its own way: Meta region keys and names (and DMA
then Comscore Market keys), Google geo target constants, TikTok location IDs.
Keys here are synthetic but stable: the same world always gets the same keys,
and keys never collide within a platform. The ground-truth crosswalk is
exposed for tests; connectors must discover keys through the platforms' own
location search endpoints, as they would in production.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from caliper.contracts import WorldConfig
from caliper_sim.chaos import int_hash


@dataclass(frozen=True)
class PlatformGeo:
    geo_id: str
    country_code: str
    region_code: str
    name: str
    meta_region_key: str
    meta_dma_key: str
    meta_dma_name: str
    meta_comscore_key: str
    meta_comscore_name: str
    google_criterion_id: int
    tiktok_location_id: str

    @property
    def google_resource(self) -> str:
        return f"geoTargetConstants/{self.google_criterion_id}"


#: World geo-id prefixes that aren't ISO 3166 country codes (platforms use ISO).
COUNTRY_ALIASES = {"UK": "GB"}

#: ISO 3166-1 numeric codes for the countries global lab worlds use
#: (`caliper_sim.worlds.business.COUNTRIES`). Google's country criterion id is 2000
#: plus this code.
ISO_NUMERIC = {
    "US": 840, "IN": 356, "BR": 76, "ID": 360, "JP": 392, "DE": 276, "GB": 826, "FR": 250,
    "MX": 484, "IT": 380, "ES": 724, "CA": 124, "KR": 410, "AU": 36, "NL": 528, "TR": 792,
    "PL": 616, "PH": 608, "VN": 704, "TH": 764, "AR": 32, "CO": 170, "ZA": 710, "NG": 566,
    "EG": 818, "SA": 682, "AE": 784, "SE": 752, "CH": 756, "BE": 56, "AT": 40, "NO": 578,
    "DK": 208, "FI": 246, "IE": 372, "PT": 620, "CZ": 203, "RO": 642, "HU": 348, "GR": 300,
    "IL": 376, "SG": 702, "MY": 458, "NZ": 554, "CL": 152, "PE": 604, "PK": 586, "BD": 50,
    "KE": 404, "MA": 504, "UA": 804, "TW": 158, "HK": 344, "SK": 703, "BG": 100, "HR": 191,
    "RS": 688, "LT": 440, "EE": 233, "LV": 428,
}  # fmt: skip


def split_geo_id(geo_id: str) -> tuple[str, str]:
    """`US-CA` → ("US", "CA"); `UK-NE` → ("GB", "NE"). Ids without a country
    prefix default to US."""
    head, _, tail = geo_id.partition("-")
    if tail and len(head) == 2 and head.isalpha():
        return COUNTRY_ALIASES.get(head.upper(), head.upper()), tail.upper()
    return "US", geo_id.upper()


class GeoCrosswalk:
    def __init__(self, config: WorldConfig) -> None:
        self._config = config

    @cached_property
    def home_country(self) -> str:
        """The country with the most geos: where national campaigns report."""
        counts: dict[str, int] = {}
        for g in self.geos:
            counts[g.country_code] = counts.get(g.country_code, 0) + 1
        return max(sorted(counts), key=lambda cc: counts[cc])

    @cached_property
    def geos(self) -> list[PlatformGeo]:
        used: dict[str, set[int]] = {}

        def key(system: str, geo_id: str, lo: int, span: int) -> int:
            taken = used.setdefault(system, set())
            k = lo + int_hash(self._config.world_id, system, geo_id, mod=span)
            while k in taken:
                k += 1
            taken.add(k)
            return k

        out = []
        for g in sorted(self._config.geos, key=lambda g: g.geo_id):
            country, region = split_geo_id(g.geo_id)
            out.append(
                PlatformGeo(
                    geo_id=g.geo_id,
                    country_code=country,
                    region_code=region,
                    name=g.name,
                    meta_region_key=str(key("meta_region", g.geo_id, 1000, 8000)),
                    meta_dma_key=str(key("meta_dma", g.geo_id, 500, 400)),
                    meta_dma_name=g.name,
                    meta_comscore_key=str(key("meta_comscore", g.geo_id, 10000, 80000)),
                    meta_comscore_name=f"{g.name} Market",
                    google_criterion_id=key("google", g.geo_id, 20000, 9000),
                    tiktok_location_id=str(key("tiktok", g.geo_id, 1_000_000, 8_000_000)),
                )
            )
        return out

    @cached_property
    def by_geo(self) -> dict[str, PlatformGeo]:
        return {g.geo_id: g for g in self.geos}

    def lookup(self, attr: str, value: object) -> PlatformGeo | None:
        for g in self.geos:
            if getattr(g, attr) == value:
                return g
        return None
