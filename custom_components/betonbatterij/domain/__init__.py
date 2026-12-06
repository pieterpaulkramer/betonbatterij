"""Pure-Python Domain Layer for BetonBatterij (Layer-1 Twin & Layer-2a Control).

Exposes core domain submodules plus the top-level Layer-1 facade types
(`DigitalTwinEngine`, `ThermalTwinProtocol`, `TwinPlanningSnapshot`). Contains
zero `homeassistant.*`, `numpy`, `scipy`, or `house_config` dependencies.
"""

from __future__ import annotations

from custom_components.betonbatterij.domain import (
    contracts,
    engine,
    layer2_codec,
    layer2_contracts,
    primitives,
    priors,
    time_utils,
    zones,
)

DigitalTwinEngine = engine.DigitalTwinEngine
ThermalTwinProtocol = contracts.ThermalTwinProtocol
TwinPlanningSnapshot = engine.TwinPlanningSnapshot

__all__ = [
    "DigitalTwinEngine",
    "ThermalTwinProtocol",
    "TwinPlanningSnapshot",
    "contracts",
    "engine",
    "layer2_codec",
    "layer2_contracts",
    "primitives",
    "priors",
    "time_utils",
    "zones",
]
