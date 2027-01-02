"""Single source of truth for canonical BetonBatterij zones and topology.

Pure leaf module with zero intra-domain imports and zero `homeassistant.*`,
`numpy`, or `scipy` imports (`"requirements": []`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final, Literal

ManifoldNodeId = Literal["bg_heishamon", "verdeler_1e", "verdeler_2e"]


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
    def has_twin_model(self) -> bool:
        """Returns True when this zone has a 2R2C thermal twin model."""
        return ZONE_REGISTRY[self].has_twin_model

    @property
    def archetype(self) -> ZoneArchetype:
        """Returns the thermal/comfort `ZoneArchetype` for this zone."""
        return ZONE_REGISTRY[self].archetype

    @property
    def manifold_node_id(self) -> ManifoldNodeId:
        """Returns the manifold controller node owning this zone's valve."""
        return ZONE_REGISTRY[self].manifold_node_id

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
    default_comfort_c: float
    default_inactive_c: float
    default_away_c: float
    has_twin_model: bool = False
    guests_controlled: bool = False
    default_flex_margin_c: float = 0.0


_ZONE_SPECS: tuple[ZoneSpec, ...] = (
    ZoneSpec(
        ZoneKey.WK,
        ZoneArchetype.BETONBATTERIJ,
        "bg_heishamon",
        19.5,
        17.5,
        15.5,
        has_twin_model=True,
        default_flex_margin_c=1.5,
    ),
    ZoneSpec(
        ZoneKey.SLAAPKAMER,
        ZoneArchetype.SLAAP_KINDER,
        "verdeler_1e",
        18.0,
        17.5,
        15.5,
        default_flex_margin_c=1.0,
    ),
    ZoneSpec(
        ZoneKey.BADKAMER,
        ZoneArchetype.BADKAMER,
        "verdeler_1e",
        20.5,
        19.5,
        15.5,
        default_flex_margin_c=1.5,
    ),
    ZoneSpec(
        ZoneKey.WERKKAMER_1E,
        ZoneArchetype.SLAAP_KINDER,
        "verdeler_1e",
        20.0,
        16.5,
        15.5,
        default_flex_margin_c=0.5,
    ),
    ZoneSpec(
        ZoneKey.KAMER_1E_MIDDEN,
        ZoneArchetype.SLAAP_KINDER,
        "verdeler_1e",
        18.5,
        17.5,
        15.5,
        default_flex_margin_c=0.5,
    ),
    ZoneSpec(
        ZoneKey.KAMER_1E_ZUID,
        ZoneArchetype.SLAAP_KINDER,
        "verdeler_1e",
        18.5,
        17.5,
        15.5,
        default_flex_margin_c=0.5,
    ),
    ZoneSpec(
        ZoneKey.KANTOOR,
        ZoneArchetype.HYBRIDE_KANTOOR,
        "verdeler_2e",
        20.0,
        16.0,
        15.5,
        has_twin_model=True,
        default_flex_margin_c=0.5,
    ),
    ZoneSpec(
        ZoneKey.BADKAMER_BOVEN,
        ZoneArchetype.BADKAMER,
        "verdeler_2e",
        15.5,
        15.5,
        15.5,
        guests_controlled=True,
        default_flex_margin_c=1.5,
    ),
    ZoneSpec(
        ZoneKey.LOGEERKAMER,
        ZoneArchetype.SLAAP_KINDER,
        "verdeler_2e",
        15.5,
        15.5,
        15.5,
        guests_controlled=True,
        default_flex_margin_c=0.0,
    ),
)

ZONE_REGISTRY: Final[Mapping[ZoneKey, ZoneSpec]] = MappingProxyType(
    {spec.key: spec for spec in _ZONE_SPECS}
)
CANONICAL_ZONE_KEYS: tuple[ZoneKey, ...] = tuple(ZoneKey)
