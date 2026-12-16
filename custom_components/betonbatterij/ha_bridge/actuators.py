"""Narrow Home Assistant actuator adapter with single-point `active_control` gate.

Only module permitted to invoke HA heating, valve, EC-pump, DHW operating-mode,
split-AC, or Sonoff immersion-element services. Built-in heat-pump freeze
protection (main power switch) is architecturally unreachable. Enforces hard
step-dependency barriers and per-bucket failure feedback for execution rollback.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any

from homeassistant.core import HomeAssistant

from ..domain.control_contracts import (
    CANONICAL_ZONE_KEYS,
    ActuatorStepPlan,
    DhwOperatingModeIntent,
    ExecutionTelemetry,
    ManifoldNodeId,
    MhiAcCommand,
    ZoneKey,
)
from ..house_config import HOUSE_ENTITIES, HouseEntityConfig
from .ha_state_reader import get_state
from .row_utils import OFFLINE_HA_STATES

_LOGGER = logging.getLogger(__name__)
_ACTUATOR_CALL_TIMEOUT_S: float = 15.0
_ACTUATOR_APPLY_BUDGET_S: float = 20.0
_OP_MODE_MATCH: Mapping[DhwOperatingModeIntent, tuple[tuple[str, ...], str]] = {
    "heat_only": (("heat", "heatonly"), "Heat only"),
    "heat_dhw": (
        (
            "heat+dhw",
            "heatdhw",
            "heatplusdhw",
            "heatanddhw",
            "heat+tank",
            "heattank",
        ),
        "Heat+DHW",
    ),
    "dhw_only": (("dhw", "dhwonly", "tank", "tankonly"), "DHW only"),
}
_ServiceCall = tuple[str, str, dict[str, Any]]
_STEP_BUCKET_ORDER: tuple[str, ...] = (
    "sonoff_off",
    "z1_off",
    "pump_off",
    "valves_open",
    "pump_on",
    "dhw_start",
    "dhw_safe",
    "dhw_target",
    "z1_heat",
    "mhi_ac",
    "valves_close",
    "sonoff_on",
)
ALL_STEP_BUCKETS: frozenset[str] = frozenset(_STEP_BUCKET_ORDER)


def _normalize_option(raw_text: str) -> str:
    return raw_text.strip().lower().replace(" ", "").replace("-", "").replace("_", "")


class ActuatorAdapter:
    """Thin HA service dispatcher with single-point `active_control` gate."""

    def __init__(
        self,
        hass: HomeAssistant,
        entities: HouseEntityConfig = HOUSE_ENTITIES,
    ) -> None:
        """Initialize the actuator adapter bound to `entities`."""
        self.hass = hass
        self.entities = entities
        self._apply_deadline_mono: float | None = None

    def _online_valves(
        self,
        zone_key: ZoneKey,
        offline_manifolds: frozenset[ManifoldNodeId],
    ) -> tuple[str, ...]:
        if zone_key.manifold_node_id in offline_manifolds:
            return ()
        online_entity_ids: list[str] = []
        for entity_id in self.entities.zone_valves.get(zone_key, ()):
            if not entity_id:
                continue
            ha_state = get_state(self.hass, entity_id)
            if (
                ha_state is not None
                and str(ha_state.state).strip().lower() in OFFLINE_HA_STATES
            ):
                continue
            online_entity_ids.append(entity_id)
        return tuple(online_entity_ids)

    def _resolve_option(
        self,
        entity_id: str,
        attr_name: str,
        targets: Sequence[str],
        default: str,
    ) -> str:
        ha_state = get_state(self.hass, entity_id)
        attrs = ha_state.attributes if ha_state is not None else None
        available_options = attrs.get(attr_name) if isinstance(attrs, Mapping) else None
        if isinstance(available_options, (list, tuple)):
            for target in targets:
                for option_label in available_options:
                    if (
                        isinstance(option_label, str)
                        and _normalize_option(option_label) == target
                    ):
                        return option_label
        return default

    def _build_ac_calls(
        self,
        ac_command: MhiAcCommand,
        live_telemetry: ExecutionTelemetry,
    ) -> list[_ServiceCall]:
        ac_entity_id = self.entities.ac_kantoor_climate
        if ac_command.hvac_mode == "off":
            return [
                (
                    "climate",
                    "set_hvac_mode",
                    {"entity_id": ac_entity_id, "hvac_mode": "off"},
                )
            ]
        step_calls: list[_ServiceCall] = []
        if (
            live_telemetry.ac_hvac_mode is None
            or _normalize_option(live_telemetry.ac_hvac_mode) != "heat"
        ):
            step_calls.append(
                (
                    "climate",
                    "set_hvac_mode",
                    {"entity_id": ac_entity_id, "hvac_mode": "heat"},
                )
            )
        if ac_command.target_temp_c is not None and (
            live_telemetry.ac_target_temp_c is None
            or abs(live_telemetry.ac_target_temp_c - ac_command.target_temp_c) > 0.1
        ):
            step_calls.append(
                (
                    "climate",
                    "set_temperature",
                    {
                        "entity_id": ac_entity_id,
                        "temperature": float(ac_command.target_temp_c),
                    },
                )
            )
        if ac_command.fan_mode is not None:
            fan_option = self._resolve_option(
                ac_entity_id,
                "fan_modes",
                (_normalize_option(ac_command.fan_mode),),
                ac_command.fan_mode,
            )
            if live_telemetry.ac_fan_mode is None or _normalize_option(
                live_telemetry.ac_fan_mode
            ) != _normalize_option(fan_option):
                step_calls.append(
                    (
                        "climate",
                        "set_fan_mode",
                        {"entity_id": ac_entity_id, "fan_mode": fan_option},
                    )
                )
        if ac_command.swing_mode is not None:
            swing_option = self._resolve_option(
                ac_entity_id,
                "swing_modes",
                (_normalize_option(ac_command.swing_mode),),
                ac_command.swing_mode,
            )
            live_swing_mode = live_telemetry.ac_swing_mode
            if (
                not isinstance(live_swing_mode, str)
                or not live_swing_mode.strip()
                or _normalize_option(live_swing_mode) != _normalize_option(swing_option)
            ):
                step_calls.append(
                    (
                        "climate",
                        "set_swing_mode",
                        {"entity_id": ac_entity_id, "swing_mode": swing_option},
                    )
                )
        return step_calls

    def _collect_valve_ids(
        self,
        plan: ActuatorStepPlan,
        offline_manifolds: frozenset[ManifoldNodeId],
    ) -> tuple[list[str], list[str]]:
        open_ids: list[str] = []
        close_ids: list[str] = []
        for zone_key in CANONICAL_ZONE_KEYS:
            if zone_key not in plan.valve_cmds:
                continue
            online_ids = self._online_valves(zone_key, offline_manifolds)
            if plan.valve_cmds[zone_key]:
                open_ids.extend(online_ids)
            else:
                close_ids.extend(online_ids)
        return list(dict.fromkeys(open_ids)), list(dict.fromkeys(close_ids))

    def _append_heatpump_steps(
        self,
        steps: dict[str, list[_ServiceCall]],
        plan: ActuatorStepPlan,
    ) -> None:
        entities = self.entities
        if plan.wp_dhw_mode_cmd == "on":
            steps["dhw_start"].append(
                ("water_heater", "turn_on", {"entity_id": entities.wp_water_heater})
            )
        elif plan.wp_dhw_mode_cmd == "off":
            steps["dhw_safe"].append(
                ("water_heater", "turn_off", {"entity_id": entities.wp_water_heater})
            )
        if plan.wp_operating_mode_cmd is not None:
            match_targets, default_option = _OP_MODE_MATCH[plan.wp_operating_mode_cmd]
            resolved_option = self._resolve_option(
                entities.wp_operating_mode, "options", match_targets, default_option
            )
            service_call: _ServiceCall = (
                "select",
                "select_option",
                {"entity_id": entities.wp_operating_mode, "option": resolved_option},
            )
            target_step = (
                "dhw_start"
                if plan.wp_operating_mode_cmd in ("heat_dhw", "dhw_only")
                else "dhw_safe"
            )
            steps[target_step].append(service_call)
        if plan.wp_force_dhw_cmd:
            steps["dhw_start"].append(
                ("switch", "turn_on", {"entity_id": entities.wp_force_dhw_switch})
            )
        if plan.wp_dhw_target_cmd is not None:
            steps["dhw_target"].append(
                (
                    "water_heater",
                    "set_temperature",
                    {
                        "entity_id": entities.wp_water_heater,
                        "temperature": int(plan.wp_dhw_target_cmd),
                    },
                )
            )
        if plan.wp_z1_mode_cmd == "heat":
            steps["z1_heat"].append(
                (
                    "climate",
                    "set_hvac_mode",
                    {"entity_id": entities.wp_z1_climate, "hvac_mode": "heat"},
                )
            )
        if plan.wp_z1_target_cmd is not None:
            # Hard physical safety clamp: <= 34 °C protects concrete slab / PVC
            # adhesive from overtemp; >= 24 °C avoids low-delta-T HP faults.
            clamped_target_c = max(24, min(34, int(plan.wp_z1_target_cmd)))
            steps["z1_heat"].append(
                (
                    "climate",
                    "set_temperature",
                    {
                        "entity_id": entities.wp_z1_climate,
                        "temperature": clamped_target_c,
                    },
                )
            )

    def _build_steps(
        self,
        plan: ActuatorStepPlan,
        live_telemetry: ExecutionTelemetry,
    ) -> dict[str, list[_ServiceCall]]:
        entities = self.entities
        unique_open_ids, unique_close_ids = self._collect_valve_ids(
            plan, live_telemetry.offline_manifolds
        )
        steps: dict[str, list[_ServiceCall]] = {
            bucket: [] for bucket in _STEP_BUCKET_ORDER
        }
        if plan.sonoff_cmd is False:
            steps["sonoff_off"].append(
                (
                    "switch",
                    "turn_off",
                    {"entity_id": entities.sonoff_dhw_heater_switch},
                )
            )
        if plan.wp_z1_mode_cmd == "off":
            steps["z1_off"].append(
                (
                    "climate",
                    "set_hvac_mode",
                    {"entity_id": entities.wp_z1_climate, "hvac_mode": "off"},
                )
            )
        if plan.ec_pump_cmd is False:
            steps["pump_off"].append(
                ("switch", "turn_off", {"entity_id": entities.pump_secondary_switch})
            )
        if unique_open_ids:
            steps["valves_open"].append(
                ("switch", "turn_on", {"entity_id": unique_open_ids})
            )
        if plan.ec_pump_cmd is True:
            steps["pump_on"].append(
                ("switch", "turn_on", {"entity_id": entities.pump_secondary_switch})
            )
        if unique_close_ids:
            steps["valves_close"].append(
                ("switch", "turn_off", {"entity_id": unique_close_ids})
            )
        if plan.sonoff_cmd is True:
            steps["sonoff_on"].append(
                ("switch", "turn_on", {"entity_id": entities.sonoff_dhw_heater_switch})
            )
        self._append_heatpump_steps(steps, plan)
        if plan.mhi_ac_cmd is not None:
            steps["mhi_ac"].extend(
                self._build_ac_calls(plan.mhi_ac_cmd, live_telemetry)
            )
        return steps

    async def _async_call(
        self,
        domain: str,
        service: str,
        payload: dict[str, Any],
    ) -> bool:
        timeout_s = _ACTUATOR_CALL_TIMEOUT_S
        if self._apply_deadline_mono is not None:
            remaining_s = self._apply_deadline_mono - time.monotonic()
            if remaining_s <= 0.0:
                _LOGGER.warning(
                    "Actuator %s.%s skipped for %s: apply deadline exceeded",
                    domain,
                    service,
                    payload.get("entity_id"),
                )
                return False
            timeout_s = min(timeout_s, remaining_s)
        _LOGGER.debug("Dispatching actuator %s.%s: %s", domain, service, payload)
        try:
            async with asyncio.timeout(timeout_s):
                await self.hass.services.async_call(
                    domain, service, payload, blocking=True
                )
            return True
        except Exception as err:
            _LOGGER.warning(
                "Actuator %s.%s failed for %s: %s",
                domain,
                service,
                payload.get("entity_id"),
                err,
            )
            return False

    async def _dispatch_all(
        self,
        step_calls: Sequence[_ServiceCall],
        *,
        fail_fast: bool = False,
    ) -> bool:
        all_succeeded = True
        for domain, service, payload in step_calls:
            call_succeeded = await self._async_call(domain, service, payload)
            all_succeeded = call_succeeded and all_succeeded
            if not call_succeeded and fail_fast:
                return False
        return all_succeeded

    async def _dispatch_step(
        self,
        step_name: str,
        steps: Mapping[str, list[_ServiceCall]],
        failed_steps: set[str],
        *,
        completed_steps: set[str] | None = None,
        blocked_reason: str | None = None,
        fail_fast: bool = False,
    ) -> bool:
        """Dispatch `steps[step_name]`, returning True if blocked or failed."""
        step_calls = steps[step_name]
        if not step_calls:
            if completed_steps is not None:
                completed_steps.add(step_name)
            return False
        if blocked_reason is not None:
            _LOGGER.warning("%s", blocked_reason)
            failed_steps.add(step_name)
            return True
        if not await self._dispatch_all(step_calls, fail_fast=fail_fast):
            failed_steps.add(step_name)
            return True
        if completed_steps is not None:
            completed_steps.add(step_name)
        return False

    async def async_apply(
        self,
        plan: ActuatorStepPlan,
        *,
        live_telemetry: ExecutionTelemetry,
        active_control: bool = False,
        completed_steps: set[str] | None = None,
    ) -> frozenset[str]:
        """Apply `plan` via single-point `active_control` gate with 4 hard barriers.

        Steps execute sequentially (with fail-fast within the ordered heat-pump
        buckets `dhw_start`, `dhw_safe`, and `z1_heat`) and four physical
        failure barriers:
        - Barrier 1 (`sonoff_off` -> `dhw_start`): blocks WP DHW start if the
          2.8 kW Sonoff failed to turn off (Phase-2 breaker mutex with 3 kW WP
          backup heater).
        - Barrier 2 (`pump_off` -> `valves_close`): blocks closing valves if the
          EC pump failed to stop or remains running with no remaining flow path
          (prevents deadheading the secondary pump).
        - Barrier 3 (`valves_open` -> `pump_on`): blocks starting the EC pump if
          opening valves failed and no online valve is already open (deadhead).
        - Barrier 4 (`dhw_safe` -> `z1_heat`, `sonoff_on`): blocks starting Z1
          space heating (prevents unintended `Heat+DHW`) and energizing the
          Sonoff element (Phase-2 mutex) if disabling WP DHW or normalizing
          operating mode (`water_heater.turn_off` / `heat_only`) failed.
          `dhw_target` (`water_heater.set_temperature`) runs in its own
          non-blocking bucket right after `dhw_safe` so a failed target write
          never blocks `z1_heat` or `sonoff_on`.
        """
        if not active_control:
            return frozenset()  # Single-point gate: strictly 0 HA service calls!

        steps = self._build_steps(plan, live_telemetry)
        failed_steps: set[str] = set()
        self._apply_deadline_mono = time.monotonic() + _ACTUATOR_APPLY_BUDGET_S
        try:
            # Step 1: Safety shutdowns (Sonoff mutex -> z1 off -> EC pump off).
            sonoff_off_failed = await self._dispatch_step(
                "sonoff_off", steps, failed_steps, completed_steps=completed_steps
            )
            await self._dispatch_step(
                "z1_off", steps, failed_steps, completed_steps=completed_steps
            )
            pump_off_failed = await self._dispatch_step(
                "pump_off", steps, failed_steps, completed_steps=completed_steps
            )

            # Step 2: Open valves (fail closed when requested valves are all offline).
            want_open = any(
                should_open is True for should_open in plan.valve_cmds.values()
            )
            if want_open and not steps["valves_open"]:
                failed_steps.add("valves_open")
                valve_open_failed = True
            else:
                valve_open_failed = await self._dispatch_step(
                    "valves_open", steps, failed_steps, completed_steps=completed_steps
                )

            # Step 3: Start EC pump behind Barrier 3 (never dead-head closed valves).
            any_open = any(
                live_telemetry.valve_open_by_zone.get(zone_key, False)
                for zone_key in CANONICAL_ZONE_KEYS
                if zone_key.manifold_node_id not in live_telemetry.offline_manifolds
            )
            await self._dispatch_step(
                "pump_on",
                steps,
                failed_steps,
                completed_steps=completed_steps,
                blocked_reason=(
                    "Barrier 3 aborted EC pump start: "
                    "valve turn_on failed and no valve is open"
                    if valve_open_failed and not any_open
                    else None
                ),
            )

            # Steps 4-6: Heat sources (WP DHW behind Barrier 1, DHW safe,
            # non-blocking DHW target, z1 heat behind Barrier 4, AC).
            await self._dispatch_step(
                "dhw_start",
                steps,
                failed_steps,
                completed_steps=completed_steps,
                blocked_reason=(
                    "Barrier 1 aborted WP DHW start: "
                    "Sonoff turn_off failed (2.8 kW + 3 kW mutex)"
                    if sonoff_off_failed
                    else None
                ),
                fail_fast=True,
            )
            dhw_safe_failed = await self._dispatch_step(
                "dhw_safe",
                steps,
                failed_steps,
                completed_steps=completed_steps,
                fail_fast=True,
            )
            await self._dispatch_step(
                "dhw_target", steps, failed_steps, completed_steps=completed_steps
            )
            await self._dispatch_step(
                "z1_heat",
                steps,
                failed_steps,
                completed_steps=completed_steps,
                blocked_reason=(
                    "Barrier 4 aborted Z1 heat start: "
                    "WP DHW safe-mode switch failed (prevents Heat+DHW)"
                    if dhw_safe_failed
                    else None
                ),
                fail_fast=True,
            )
            await self._dispatch_step(
                "mhi_ac", steps, failed_steps, completed_steps=completed_steps
            )

            # Step 7: Close valves behind Barrier 2 (never dead-head running pump).
            remaining_open_valves = any(
                (
                    live_telemetry.valve_open_by_zone.get(zone_key, False)
                    or (plan.valve_cmds.get(zone_key) is True and not valve_open_failed)
                )
                and plan.valve_cmds.get(zone_key) is not False
                for zone_key in CANONICAL_ZONE_KEYS
                if zone_key.manifold_node_id not in live_telemetry.offline_manifolds
            )
            pump_still_on_deadhead = (
                not steps["pump_off"]
                and live_telemetry.ec_pump_on is True
                and (not remaining_open_valves or not plan.desired.ec_pump_on)
            )
            close_blocked_reason: str | None = None
            if pump_off_failed:
                close_blocked_reason = (
                    "Barrier 2 aborted valve closures: EC pump turn_off failed"
                )
            elif pump_still_on_deadhead:
                close_blocked_reason = (
                    "Barrier 2 aborted valve closures: EC pump is still running"
                )
            await self._dispatch_step(
                "valves_close",
                steps,
                failed_steps,
                completed_steps=completed_steps,
                blocked_reason=close_blocked_reason,
            )

            # Step 8: Sonoff ON behind Barrier 4 (WP DHW safe-mode mutex).
            await self._dispatch_step(
                "sonoff_on",
                steps,
                failed_steps,
                completed_steps=completed_steps,
                blocked_reason=(
                    "Barrier 4 aborted Sonoff start: "
                    "WP DHW safe-mode switch failed (mutex)"
                    if dhw_safe_failed
                    else None
                ),
            )
        finally:
            self._apply_deadline_mono = None
        return frozenset(failed_steps)


__all__ = ["ALL_STEP_BUCKETS", "ActuatorAdapter"]
