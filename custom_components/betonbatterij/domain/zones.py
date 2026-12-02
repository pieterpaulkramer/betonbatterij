"""Single source of truth for canonical BetonBatterij zones and topology.

Pure leaf module depending only on `domain/contracts.py` (`ZoneId`) with zero
`homeassistant.*`, `numpy`, or `scipy` imports (`"requirements": []`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

from custom_components.betonbatterij.domain import contracts

ManifoldNodeId = Literal["bg_heishamon", "verdeler_1e", "verdeler_2e"]

# Single source of truth for the house-wide minimum / frost-guard air floor [°C]
# across active, inactive, and Away rooms (never applied to ManualOff).
EMERGENCY_MIN_AIR_C: float = 15.0


class ZoneArchetype(StrEnum):
    """Four thermal and comfort archetypes across the 9 canonical zones."""

    BETONBATTERIJ = "betonbatterij"
    SLAAP_KINDER = "slaap_kinder"
    BADKAMER = "badkamer"
    HYBRIDE_KANTOOR = "hybride_kantoor"


class ZoneKey(StrEnum):
    """Canonical HACS-neutral zone identifiers across all 3 floors."""

    WK = "wk"
    SLAAPKAMER = "slaapkamer"
    BADKAMER = "badkamer"
    WERKKAMER_1E = "werkkamer_1e"
    KAMER_1E_MIDDEN = "kamer_1e_midden"
    KAMER_1E_ZUID = "kamer_1e_zuid"
    KANTOOR = "kantoor"
    BADKAMER_BOVEN = "badkamer_boven"
    LOGEERKAMER = "logeerkamer"

    @property
    def spec(self) -> ZoneSpec:
        """Returns the immutable static `ZoneSpec` for this zone."""
        return ZONE_REGISTRY[self]

    @property
    def twin_zone_id(self) -> contracts.ZoneId | None:
        """Returns Layer-1 twin ID (`'wk'` or `'kt'`), or `None`."""
        return ZONE_REGISTRY[self].twin_zone_id

    @property
    def archetype(self) -> ZoneArchetype:
        """Returns the thermal/comfort `ZoneArchetype` for this zone."""
        return ZONE_REGISTRY[self].archetype

    @property
    def manifold_node_id(self) -> ManifoldNodeId:
        """Returns the manifold controller node owning this zone's valve."""
        return ZONE_REGISTRY[self].manifold_node_id

    @property
    def hydraulic_groups(self) -> tuple[str, ...]:
        """Returns the Layer-1 hydraulic group keys served by this zone."""
        return ZONE_REGISTRY[self].hydraulic_groups

    @property
    def hydraulic_sink_key(self) -> str:
        """Returns the valve/sink key (`'bg'` for `wk`, else `str(self)`)."""
        return "bg" if self is ZoneKey.WK else str(self)


@dataclass(frozen=True, slots=True)
class ZoneSpec:
    """Static physical topology and Day-1 comfort defaults for a zone."""

    key: ZoneKey
    archetype: ZoneArchetype
    manifold_node_id: ManifoldNodeId
    twin_zone_id: contracts.ZoneId | None
    hydraulic_groups: tuple[str, ...]
    default_comfort_c: float
    default_inactive_c: float
    default_away_c: float
    guests_controlled: bool = False
    default_bathroom_bonus: bool = False


_ZONE_SPECS: tuple[ZoneSpec, ...] = (
    ZoneSpec(
        ZoneKey.WK,
        ZoneArchetype.BETONBATTERIJ,
        "bg_heishamon",
        "wk",
        ("wk", "gang"),
        19.5,
        17.5,
        15.5,
    ),
    ZoneSpec(
        ZoneKey.SLAAPKAMER,
        ZoneArchetype.SLAAP_KINDER,
        "verdeler_1e",
        None,
        ("slaapkamer",),
        18.0,
        17.5,
        15.5,
    ),
    ZoneSpec(
        ZoneKey.BADKAMER,
        ZoneArchetype.BADKAMER,
        "verdeler_1e",
        None,
        ("badkamer",),
        20.5,
        19.5,
        15.5,
        default_bathroom_bonus=True,
    ),
    ZoneSpec(
        ZoneKey.WERKKAMER_1E,
        ZoneArchetype.SLAAP_KINDER,
        "verdeler_1e",
        None,
        ("werkkamer_1e",),
        20.0,
        16.5,
        15.5,
    ),
    ZoneSpec(
        ZoneKey.KAMER_1E_MIDDEN,
        ZoneArchetype.SLAAP_KINDER,
        "verdeler_1e",
        None,
        ("kamer_1e_midden",),
        18.5,
        17.5,
        15.5,
    ),
    ZoneSpec(
        ZoneKey.KAMER_1E_ZUID,
        ZoneArchetype.SLAAP_KINDER,
        "verdeler_1e",
        None,
        ("kamer_1e_zuid",),
        18.5,
        17.5,
        15.5,
    ),
    ZoneSpec(
        ZoneKey.KANTOOR,
        ZoneArchetype.HYBRIDE_KANTOOR,
        "verdeler_2e",
        "kt",
        ("kantoor",),
        20.0,
        16.0,
        15.5,
    ),
    ZoneSpec(
        ZoneKey.BADKAMER_BOVEN,
        ZoneArchetype.BADKAMER,
        "verdeler_2e",
        None,
        ("badkamer_boven",),
        15.5,
        15.5,
        15.5,
        guests_controlled=True,
        default_bathroom_bonus=True,
    ),
    ZoneSpec(
        ZoneKey.LOGEERKAMER,
        ZoneArchetype.SLAAP_KINDER,
        "verdeler_2e",
        None,
        ("logeerkamer",),
        15.5,
        15.5,
        15.5,
        guests_controlled=True,
    ),
)

ZONE_REGISTRY: Mapping[ZoneKey, ZoneSpec] = MappingProxyType(
    {spec.key: spec for spec in _ZONE_SPECS}
)
CANONICAL_ZONE_KEYS: tuple[ZoneKey, ...] = tuple(ZoneKey)

__all__ = [
    "CANONICAL_ZONE_KEYS",
    "EMERGENCY_MIN_AIR_C",
    "ZONE_REGISTRY",
    "ManifoldNodeId",
    "ZoneArchetype",
    "ZoneKey",
    "ZoneSpec",
]
