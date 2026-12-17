"""Single owner of Dutch Home Assistant UI status strings and sensor presenters.

Maps all canonical `ReasonCode` values to concise Dutch text, formats Hub
status, day-plan state, DHW status, and per-zone thermostat reasons (`<= 255`
chars), and builds pure `CoordinatorSnapshot`-driven sensor attribute payloads
and chart slot arrays. Zero `homeassistant.*` imports (`"requirements": []`).
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any

from .. import const
from ..domain import (
    primitives,
    time_utils,
)
from ..domain.control_contracts import (
    CANONICAL_ZONE_KEYS,
    ActiveTarget,
    ActuatorStepPlan,
    ControlIntent,
    DayPlan,
    DhwPlan,
    EffectiveModeSnapshot,
    GlobalStop,
    LegionellaPlan,
    ManualOff,
    ManualOffOverride,
    OfficeMode,
    PrimaryActivity,
    ReasonCode,
    SecondaryActivity,
    SensorLockout,
    SystemMode,
    ValveIntentKind,
    ZoneDemand,
    ZoneIntent,
    ZoneKey,
)
from .snapshot import CoordinatorSnapshot

MAX_HA_STATE_LEN: int = 255
_DEFAULT_NL: str = "Status onbekend"

REASON_CODE_NL: Mapping[ReasonCode, str] = MappingProxyType(
    {
        ReasonCode.SUMMER: "Zomerstand actief",
        ReasonCode.WP_COOLING: "Warmtepomp koelt — verwarming gepauzeerd",
        ReasonCode.SENSOR_STALE: "Kamersensor niet actueel — klep geblokkeerd",
        ReasonCode.MANIFOLD_OFFLINE: "Verdeler offline — klep onbereikbaar",
        ReasonCode.MANUAL_OFF: "Handmatig uitgeschakeld",
        ReasonCode.FROST_GUARD: "Vorstbeveiliging actief (< 15 °C)",
        ReasonCode.AWAY: "Afwezig — energiebesparingsstand actief",
        ReasonCode.VACATION_PREHEAT: "Voorverwarmen voor terugkeer van vakantie",
        ReasonCode.BOOST_ACTIVE: "Nu warm-boost actief tot 23:00",
        ReasonCode.MANUAL_OVERRIDE: "Handmatige instelling actief tot 23:00",
        ReasonCode.GUESTS_ACTIVE: "Logeestand actief",
        ReasonCode.SCHEDULE_ACTIVE: "Comfortschema actief",
        ReasonCode.SCHEDULE_INACTIVE: "Buiten comfortschema (nachtverlaging)",
        ReasonCode.SCHEDULE_PREHEAT: "Voorverwarmen richting volgend schemablok",
        ReasonCode.FIXED_COMFORT: "Vaste comforttemperatuur",
        ReasonCode.EPEX_CHARGING: "Laden op goedkope EPEX-stroom",
        ReasonCode.PRIMARY_DEMAND: "Verwarmt naar doeltemperatuur",
        ReasonCode.UPPER_PIGGYBACK: "Lift mee met draaiende warmtepomp",
        ReasonCode.BATHROOM_BONUS: "Badkamerbonus — extra warmte tijdens run",
        ReasonCode.ANTI_SHORT_CYCLE_SINK: "Extra warmteafname tegen kort pendelen",
        ReasonCode.WAITING_FOR_LIVING_ROOM: "Wacht op woonkamer-verwarmingsblok",
        ReasonCode.WAITING_FOR_SINK: "Uitgesteld — onvoldoende warmteafname",
        ReasonCode.BUFFER_HARVEST: "Benut restwarmte uit het buffervat",
        ReasonCode.SUMMER_EXERCISE: "Zomergymnastiek voor kleppen en pomp",
        ReasonCode.OFFICE_AC_PREHEAT: "Airco warmt kantoor snel voor",
        ReasonCode.OFFICE_AC_MAINTAIN: "Airco houdt kantoor op temperatuur",
        ReasonCode.OFFICE_FLOOR_PIGGYBACK: "Kantoorvloer lift mee met warmtepomp",
        ReasonCode.OFFICE_OVERRIDE: "Handmatige airco-bediening actief",
        ReasonCode.OFFICE_AC_DEFROST: "Kantoorairco ontdooit — pauze",
        ReasonCode.DHW_ACTIVE: "Warmtapwater wordt opgewarmd",
        ReasonCode.DHW_PLANNED: "Warmtapwater gepland op goedkoop uur",
        ReasonCode.DHW_SKIPPED_HOT: "Warmtapwater nog warm genoeg",
        ReasonCode.DHW_SKIPPED_INTERVAL: "Warmtapwater recent al opgewarmd",
        ReasonCode.LEGIONELLA_ACTIVE: "Legionellacyclus actief (element)",
        ReasonCode.LEGIONELLA_PLANNED: "Legionellacyclus gepland",
        ReasonCode.LEGIONELLA_SKIPPED_7D: "Boiler afgelopen 7 dagen al ≥ 60 °C",
        ReasonCode.ON_TARGET: "Op temperatuur",
        ReasonCode.SAFE_HOLD: "Veilige pauze — wacht op herstel",
        ReasonCode.DEFROST_ACTIVE: "Warmtepomp ontdooit — wacht op herstel",
        ReasonCode.START_KICK: "Warmtepomp start op (start-kick)",
        ReasonCode.MIN_OFF_COOLDOWN: "Minimale rusttijd warmtepomp actief",
        ReasonCode.PVC_FLOOR_CAP: "Vloer op PVC-limiet",
    }
)
_CONTEXT_REASONS = frozenset(
    {
        ReasonCode.BOOST_ACTIVE,
        ReasonCode.MANUAL_OVERRIDE,
        ReasonCode.GUESTS_ACTIVE,
    }
)
_SWW_IDLE_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "skip_already_hot": "Boiler op temperatuur",
        "skip_away": "Gepauzeerd (afwezig)",
        "skip_min_interval": "Recent opgewarmd — wacht op volgend venster",
    }
)


def round_finite(value: object, ndigits: int = 2) -> float | None:
    """Round finite numeric values, returning `None` for missing/non-finite."""
    if not primitives.is_finite_float(value):
        return None
    return round(float(value), ndigits)


def reason_to_nl(reason: ReasonCode | str | None) -> str:
    """Resolve a `ReasonCode` (or string) to its Dutch UI label (`<= 255`)."""
    if isinstance(reason, ReasonCode):
        return REASON_CODE_NL.get(reason, _DEFAULT_NL)[:MAX_HA_STATE_LEN]
    if isinstance(reason, str):
        status_text = reason.strip()
        if status_text:
            try:
                parsed_reason = ReasonCode(status_text)
            except ValueError:
                return status_text[:MAX_HA_STATE_LEN]
            return REASON_CODE_NL.get(parsed_reason, _DEFAULT_NL)[:MAX_HA_STATE_LEN]
    return _DEFAULT_NL


def format_zone_reason_nl(
    intent: ZoneIntent | None,
    resolution: ZoneDemand | None = None,
) -> str:
    """Format a concise Dutch explanation for one room thermostat (`<= 255`)."""
    if intent is not None:
        base_text = reason_to_nl(intent.reason)
        if (
            isinstance(resolution, ActiveTarget)
            and resolution.reason is not intent.reason
            and resolution.reason in _CONTEXT_REASONS
            and intent.reason in (ReasonCode.PRIMARY_DEMAND, ReasonCode.ON_TARGET)
        ):
            context_text = reason_to_nl(resolution.reason)
            return f"{base_text} ({context_text})"[:MAX_HA_STATE_LEN]
        return base_text
    if isinstance(resolution, (GlobalStop, SensorLockout, ActiveTarget)):
        return reason_to_nl(resolution.reason)
    if isinstance(resolution, ManualOff):
        return reason_to_nl(ReasonCode.MANUAL_OFF)
    return reason_to_nl(ReasonCode.ON_TARGET)


def _format_active_heating_status_nl(
    mode: EffectiveModeSnapshot,
    day_plan: DayPlan | None,
    step_plan: ActuatorStepPlan | None,
    *,
    control_intent: ControlIntent | None = None,
) -> str:
    if step_plan is not None:
        supply_temp_c = step_plan.desired.wp_z1_target_c
    elif control_intent is not None:
        supply_temp_c = control_intent.t_sup_target_c
    else:
        supply_temp_c = None
    current_slot = day_plan.current_slot if day_plan is not None else None
    wk_intent = (
        control_intent.zone_intents.get(ZoneKey.WK)
        if control_intent is not None
        else None
    )
    away_allows_epex = (
        mode.effective_mode is not SystemMode.AFWEZIG
        or wk_intent is None
        or wk_intent.kind is ValveIntentKind.PREHEAT_EPEX
    )
    is_epex_charging = (
        mode.effective_mode is not SystemMode.ZOMER
        and away_allows_epex
        and day_plan is not None
        and day_plan.has_live_epex_prices
        and current_slot is not None
        and current_slot.wp_active
        and not current_slot.dhw_reserved
    )
    if is_epex_charging:
        if supply_temp_c is not None:
            return f"Voorverwarmen op goedkope stroom ({supply_temp_c} °C)"
        return "Voorverwarmen op goedkope stroom"
    if supply_temp_c is not None:
        return f"Verwarmt vloer op {supply_temp_c} °C"
    return "Verwarmt huis naar doeltemperatuur"


def _format_idle_status_nl(
    mode: EffectiveModeSnapshot,
    day_plan: DayPlan | None,
    dhw_plan: DhwPlan | None,
    tz_name: str,
) -> str:
    if mode.effective_mode is SystemMode.AFWEZIG:
        return REASON_CODE_NL[ReasonCode.AWAY]
    if day_plan is not None and day_plan.best_block_start_utc is not None:
        local_block_dt = time_utils.utc_to_local_dt(
            day_plan.best_block_start_utc, tz_name
        )
        block_label = "dalblok" if day_plan.has_live_epex_prices else "blok"
        return f"Op temperatuur — gepland {block_label} om {local_block_dt:%H:%M}"
    if (
        dhw_plan is not None
        and dhw_plan.action == "schedule_wp"
        and dhw_plan.block is not None
    ):
        local_dhw_dt = time_utils.utc_to_local_dt(dhw_plan.block.start_utc, tz_name)
        return f"Op temperatuur — warmtapwater gepland om {local_dhw_dt:%H:%M}"
    return "Op temperatuur — wacht op warmtevraag"


def format_hub_status_nl(
    mode: EffectiveModeSnapshot,
    day_plan: DayPlan | None,
    dhw_plan: DhwPlan | None,
    leg_plan: LegionellaPlan | None,
    step_plan: ActuatorStepPlan | None,
    *,
    active_control: bool,
    control_intent: ControlIntent | None = None,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> str:
    """Format the Hub's primary Dutch status sentence (`<= 255` chars)."""
    prefix = "" if active_control else "[Sturing uit] "
    if step_plan is not None:
        primary = step_plan.primary_activity
        secondary = step_plan.secondary_activity
        is_harvesting = secondary is SecondaryActivity.BUFFER_HARVEST or (
            secondary is SecondaryActivity.PREOPENING and bool(step_plan.harvest_zones)
        )
        intent_fallback = None
    else:
        primary = PrimaryActivity.IDLE
        secondary = SecondaryActivity.IDLE
        is_harvesting = False
        intent_fallback = control_intent
    effective_mode = mode.effective_mode

    if primary is PrimaryActivity.SAFE_HOLD:
        if step_plan is not None and step_plan.heating_mode_mismatch:
            status_text = "Veilige pauze: warmtepomp niet in directe modus"
        else:
            status_text = "Veilige pauze: warmtepomp-uitlezing onderbroken"
    elif mode.cooling_active or primary is PrimaryActivity.COOLING_PASSTHROUGH:
        status_text = "Koelstand actief — verwarming gepauzeerd"
    elif primary is PrimaryActivity.DEFROST_HOLD:
        status_text = REASON_CODE_NL[ReasonCode.DEFROST_ACTIVE]
    elif secondary is SecondaryActivity.SUMMER_EXERCISE or (
        intent_fallback is not None and intent_fallback.summer_exercise_requested
    ):
        status_text = "Zomerstand — klepgymnastiek actief"
    elif (
        (step_plan is not None and step_plan.desired.sonoff_heater_on)
        or (intent_fallback is not None and intent_fallback.legionella_heater_requested)
        or (leg_plan is not None and leg_plan.action == "hold_active_sonoff")
    ):
        status_text = REASON_CODE_NL[ReasonCode.LEGIONELLA_ACTIVE]
    elif (
        primary is PrimaryActivity.DHW
        or (intent_fallback is not None and intent_fallback.dhw_run_requested)
        or (dhw_plan is not None and dhw_plan.action == "hold_active_wp")
    ):
        if effective_mode is SystemMode.ZOMER:
            status_text = "Zomerstand — warmtapwater wordt opgewarmd"
        elif is_harvesting:
            status_text = "Warmtapwater wordt opgewarmd · restwarmte naar vloer"
        else:
            status_text = REASON_CODE_NL[ReasonCode.DHW_ACTIVE]
    elif (
        step_plan is not None
        and step_plan.eeprom_blocked_demand
        and primary is PrimaryActivity.IDLE
        and not is_harvesting
    ):
        status_text = "Gepauzeerd — EEPROM-daglimiet bereikt"
    elif effective_mode is SystemMode.ZOMER:
        status_text = "Zomerstand actief — verwarming uit"
    elif primary in (
        PrimaryActivity.CV_HEATING,
        PrimaryActivity.CV_START_KICK,
        PrimaryActivity.WAITING_VALVES,
    ) or (intent_fallback is not None and intent_fallback.cv_run_requested):
        status_text = _format_active_heating_status_nl(
            mode, day_plan, step_plan, control_intent=control_intent
        )
    elif is_harvesting:
        status_text = REASON_CODE_NL[ReasonCode.BUFFER_HARVEST]
    elif primary is PrimaryActivity.COOLDOWN:
        status_text = REASON_CODE_NL[ReasonCode.MIN_OFF_COOLDOWN]
    else:
        status_text = _format_idle_status_nl(mode, day_plan, dhw_plan, tz_name)
    return f"{prefix}{status_text}"[:MAX_HA_STATE_LEN]


def format_day_plan_state(
    day_plan: DayPlan | None,
    mode: EffectiveModeSnapshot,
) -> str:
    """Format the concise Dutch day-plan sensor state (`<= 255` chars)."""
    if mode.cooling_active:
        return "Koelstand"
    if mode.effective_mode is SystemMode.ZOMER:
        return "Zomerstand"
    if day_plan is None:
        return "Nog geen dagplan"
    n_blocks = len(day_plan.blocks)
    if n_blocks == 0 and day_plan.slots:
        in_block = False
        for current_slot in day_plan.slots:
            is_cv_heating = bool(
                current_slot.wp_active and not current_slot.dhw_reserved
            )
            if is_cv_heating and not in_block:
                n_blocks += 1
            in_block = is_cv_heating
    if n_blocks == 0:
        if mode.effective_mode is SystemMode.AFWEZIG:
            return "Afwezig"
        return "Uitdrijven"
    block_unit_label = "blok" if n_blocks == 1 else "blokken"
    if day_plan.has_live_epex_prices:
        prices_ct = [
            float(current_slot.p_kaal_eur_kwh) * 100.0
            for current_slot in day_plan.slots
            if current_slot.wp_active
            and not current_slot.dhw_reserved
            and primitives.is_finite_float(current_slot.p_kaal_eur_kwh)
        ]
        if prices_ct:
            avg_price_nl = f"{sum(prices_ct) / len(prices_ct):.1f}".replace(".", ",")
            return (f"{n_blocks} {block_unit_label} · {avg_price_nl} ct/kWh")[
                :MAX_HA_STATE_LEN
            ]
    return f"{n_blocks} {block_unit_label}"[:MAX_HA_STATE_LEN]


# ---------------------------------------------------------------------------
# Pure `CoordinatorSnapshot` Presenters & Chart Slot Serialization
# ---------------------------------------------------------------------------


def _forecast_quality_str(snapshot: CoordinatorSnapshot) -> str | None:
    return (
        str(snapshot.forecast_quality)
        if snapshot.forecast_quality is not None
        else None
    )


def serialize_plan_slots(day_plan: DayPlan | None) -> list[dict[str, Any]]:
    """Serialize day-plan quarter-hour slots for frontend chart attributes."""
    if day_plan is None or not day_plan.slots:
        return []
    return [
        {
            "ts_ms": slot.ts_utc * 1000,
            "epex_ct": (
                round_finite(slot.p_kaal_eur_kwh * 100.0, 2)
                if primitives.is_finite_float(slot.p_kaal_eur_kwh)
                else None
            ),
            "eff_heat_ct": round_finite(slot.eff_heat_ct_kwh, 2),
            "cv_active": int(slot.wp_active and not slot.dhw_reserved),
            "t_sup_c": slot.t_sup_c,
            "dhw_active": int(slot.dhw_reserved),
            "legionella_active": int(slot.legionella_planned),
        }
        for slot in day_plan.slots
    ]


def is_cv_primary_active(snapshot: CoordinatorSnapshot | None) -> bool:
    """Return whether the primary circuit is actively executing CV heating.

    Returns `True` in shadow mode (`not snapshot.active_control`) or before an
    execution `step_plan` exists so planner-intent UI display is preserved.
    """
    if snapshot is None or not snapshot.active_control or snapshot.step_plan is None:
        return True
    return snapshot.step_plan.primary_activity in (
        PrimaryActivity.CV_HEATING,
        PrimaryActivity.CV_START_KICK,
        PrimaryActivity.WAITING_VALVES,
    )


def is_zone_buffer_harvesting(
    snapshot: CoordinatorSnapshot | None,
    zone_key: ZoneKey,
) -> bool:
    """Return whether a zone is actively harvesting residual buffer heat."""
    if snapshot is None or snapshot.step_plan is None:
        return False
    if snapshot.mode.effective_mode is SystemMode.ZOMER or snapshot.mode.cooling_active:
        return False
    step_plan = snapshot.step_plan
    return (
        step_plan.secondary_activity
        in (SecondaryActivity.BUFFER_HARVEST, SecondaryActivity.PREOPENING)
        and zone_key in step_plan.harvest_zones
        and not isinstance(snapshot.zone_overrides.get(zone_key), ManualOffOverride)
    )


def format_status_value(snapshot: CoordinatorSnapshot) -> str:
    """Return the Hub status sensor native value (`<= 255` chars)."""
    return (snapshot.status_summary_nl or "Initialiseren...").strip()[:MAX_HA_STATE_LEN]


_PRIORITY_ZONE_INTENT_KINDS = frozenset(
    {
        ValveIntentKind.STALE_LOCKOUT,
        ValveIntentKind.FROST_GUARD,
    }
)


@dataclass(frozen=True, slots=True)
class ZoneUiState:
    """Resolved per-zone UI action, valve display, and Dutch reason."""

    hvac_action: str
    valve_open: bool
    reason_code: str
    reason_text_nl: str


def resolve_zone_ui_state(
    snapshot: CoordinatorSnapshot | None,
    zone_key: ZoneKey,
) -> ZoneUiState:
    """Resolve one zone's UI action, displayed valve state, and Dutch reason."""
    if snapshot is None:
        return ZoneUiState(
            hvac_action="idle",
            valve_open=False,
            reason_code=str(ReasonCode.ON_TARGET),
            reason_text_nl=reason_to_nl(ReasonCode.ON_TARGET),
        )

    control_intent = snapshot.control_intent
    zone_intent = (
        control_intent.zone_intents.get(zone_key)
        if control_intent is not None
        else None
    )
    zone_live = snapshot.zone_live_states.get(zone_key)
    live_valve_open = bool(zone_live.valve_open) if zone_live is not None else False

    if snapshot.mode.effective_mode is SystemMode.ZOMER or snapshot.mode.cooling_active:
        return ZoneUiState(
            hvac_action="off",
            valve_open=live_valve_open,
            reason_code=str(snapshot.mode.reason),
            reason_text_nl=reason_to_nl(snapshot.mode.reason),
        )

    if isinstance(snapshot.zone_overrides.get(zone_key), ManualOffOverride):
        if zone_intent is not None and zone_intent.kind in _PRIORITY_ZONE_INTENT_KINDS:
            return ZoneUiState(
                hvac_action="off",
                valve_open=live_valve_open,
                reason_code=str(zone_intent.reason),
                reason_text_nl=format_zone_reason_nl(zone_intent),
            )
        return ZoneUiState(
            hvac_action="off",
            valve_open=live_valve_open,
            reason_code=str(ReasonCode.MANUAL_OFF),
            reason_text_nl=reason_to_nl(ReasonCode.MANUAL_OFF),
        )

    if is_zone_buffer_harvesting(snapshot, zone_key):
        if zone_intent is not None and zone_intent.kind in _PRIORITY_ZONE_INTENT_KINDS:
            return ZoneUiState(
                hvac_action="heating",
                valve_open=True,
                reason_code=str(zone_intent.reason),
                reason_text_nl=format_zone_reason_nl(zone_intent),
            )
        return ZoneUiState(
            hvac_action="heating",
            valve_open=True,
            reason_code=str(ReasonCode.BUFFER_HARVEST),
            reason_text_nl=reason_to_nl(ReasonCode.BUFFER_HARVEST),
        )

    cv_active = is_cv_primary_active(snapshot)
    office_ac = (
        control_intent.office_ac_intent
        if zone_key is ZoneKey.KANTOOR and control_intent is not None
        else None
    )
    ac_has_reason = office_ac is not None and (
        office_ac.mode is not OfficeMode.OFF
        or office_ac.override_respected
        or office_ac.reason is ReasonCode.OFFICE_AC_DEFROST
    )

    if zone_intent is not None:
        if zone_intent.valve_open and not cv_active:
            valve_open = live_valve_open
            hvac_action = "idle"
        else:
            valve_open = zone_intent.valve_open
            hvac_action = str(zone_intent.hvac_action)

        if (
            hvac_action == "idle"
            and office_ac is not None
            and office_ac.hvac_mode == "heat"
        ):
            hvac_action = (
                "preheating" if office_ac.mode is OfficeMode.AC_PREHEAT else "heating"
            )

        is_priority_intent = (
            zone_intent.kind in _PRIORITY_ZONE_INTENT_KINDS
            or zone_intent.reason is ReasonCode.MANUAL_OFF
        )
        if (
            not is_priority_intent
            and ac_has_reason
            and office_ac is not None
            and (not zone_intent.valve_open or not cv_active)
        ):
            reason_code = str(office_ac.reason)
            reason_text_nl = reason_to_nl(office_ac.reason)
        else:
            reason_code = str(zone_intent.reason)
            reason_text_nl = format_zone_reason_nl(zone_intent)

        return ZoneUiState(
            hvac_action=hvac_action,
            valve_open=valve_open,
            reason_code=reason_code,
            reason_text_nl=reason_text_nl,
        )

    zone_hvac_off = zone_live is not None and zone_live.hvac_off
    hvac_action = "off" if zone_hvac_off else "idle"
    if ac_has_reason and office_ac is not None:
        reason_code = str(office_ac.reason)
        reason_text_nl = reason_to_nl(office_ac.reason)
    elif zone_hvac_off:
        reason_code = str(ReasonCode.MANUAL_OFF)
        reason_text_nl = reason_to_nl(ReasonCode.MANUAL_OFF)
    else:
        reason_code = str(snapshot.mode.reason)
        reason_text_nl = reason_to_nl(snapshot.mode.reason)

    return ZoneUiState(
        hvac_action=hvac_action,
        valve_open=live_valve_open,
        reason_code=reason_code,
        reason_text_nl=reason_text_nl,
    )


def build_status_attrs(snapshot: CoordinatorSnapshot) -> dict[str, Any]:
    """Build Hub status sensor attributes purely from `CoordinatorSnapshot`."""
    sp = snapshot.step_plan
    primary_activity = str(
        sp.primary_activity if sp is not None else PrimaryActivity.IDLE
    )
    secondary_activity = str(
        sp.secondary_activity if sp is not None else SecondaryActivity.IDLE
    )
    harvest_zones = sp.harvest_zones if sp is not None else ()
    eeprom_writes_24h = sp.eeprom_writes_24h if sp is not None else 0

    zone_intents = (
        snapshot.control_intent.zone_intents
        if snapshot.control_intent is not None
        else None
    )
    zone_summary: dict[str, dict[str, Any]] = {}
    for zone_key in CANONICAL_ZONE_KEYS:
        zone_live = snapshot.zone_live_states.get(zone_key)
        zone_intent = zone_intents.get(zone_key) if zone_intents is not None else None
        ui = resolve_zone_ui_state(snapshot, zone_key)
        zone_summary[str(zone_key)] = {
            "t_air_c": round_finite(zone_live.t_air_c, 2) if zone_live else None,
            "t_set_c": (
                round_finite(zone_intent.t_set_display_c, 1) if zone_intent else None
            ),
            "valve_open": ui.valve_open,
            "valve_intent": (
                str(zone_intent.kind) if zone_intent else str(ValveIntentKind.OFF)
            ),
            "hvac_action": ui.hvac_action,
            "sensor_stale": zone_live.sensor_stale if zone_live else False,
            "reason_code": ui.reason_code,
        }

    return {
        "execution_details": {
            "primary_activity": primary_activity,
            "secondary_activity": secondary_activity,
            "harvest_zones": [str(z) for z in harvest_zones],
            "system_mode": str(snapshot.mode.effective_mode),
            "active_control": snapshot.active_control,
            "eeprom_writes_24h": eeprom_writes_24h,
            "eeprom_daily_cap": snapshot.eeprom_daily_cap,
            "eeprom_budget_warning": sp.eeprom_warning if sp is not None else False,
            "eeprom_budget_exhausted": sp.eeprom_cap_hit if sp is not None else False,
            "heating_mode_mismatch": (
                sp.heating_mode_mismatch if sp is not None else False
            ),
            "cooling_passthrough": snapshot.mode.cooling_active,
            "ac_override_active": snapshot.mhi_override_active,
            "reasons": [str(r) for r in sp.reasons] if sp is not None else [],
        },
        "primary_activity": primary_activity,
        "secondary_activity": secondary_activity,
        "eeprom_writes_24h": eeprom_writes_24h,
        "zone_summary": zone_summary,
        "forecast_quality": _forecast_quality_str(snapshot),
    }


def format_dagplan_value(snapshot: CoordinatorSnapshot) -> str:
    """Return the Hub day-plan sensor native value."""
    return format_day_plan_state(snapshot.day_plan, snapshot.mode)


def build_dagplan_attrs(snapshot: CoordinatorSnapshot) -> dict[str, Any]:
    """Build Hub day-plan sensor attributes purely from `CoordinatorSnapshot`."""
    day_plan = snapshot.day_plan
    dhw_plan = snapshot.dhw_plan
    leg_plan = snapshot.legionella_plan
    buffer_harvesting_allowed = (
        snapshot.control_intent.buffer_harvesting_allowed
        if snapshot.control_intent is not None
        else True
    )

    if dhw_plan is not None:
        dhw_block = dhw_plan.block
        dhw_plan_attrs: dict[str, Any] = {
            "action": dhw_plan.action,
            "planned_start_utc": dhw_block.start_utc if dhw_block is not None else None,
            "planned_end_utc": dhw_block.end_utc if dhw_block is not None else None,
            "target_temp_c": round_finite(dhw_plan.target_temp_c, 1),
            "estimated_cop": round_finite(dhw_plan.estimated_cop, 2),
            "estimated_cost_eur": round_finite(dhw_plan.estimated_cost_eur, 3),
            "max_interval_forced": dhw_plan.max_interval_forced,
            "buffer_harvesting_allowed": buffer_harvesting_allowed,
            "reason": str(dhw_plan.reason),
        }
    else:
        dhw_plan_attrs = {}

    if leg_plan is not None:
        leg_block = leg_plan.block
        leg_plan_attrs: dict[str, Any] = {
            "action": leg_plan.action,
            "planned_start_utc": leg_block.start_utc if leg_block is not None else None,
            "planned_end_utc": leg_block.end_utc if leg_block is not None else None,
            "cutoff_temp_c": round_finite(leg_plan.cutoff_temp_c, 1),
            "estimated_cost_eur": round_finite(leg_plan.estimated_cost_eur, 3),
            "last_60c_utc": leg_plan.last_60c_utc,
            "due_deadline_utc": leg_plan.due_deadline_utc,
            "reason": str(leg_plan.reason),
        }
    else:
        leg_plan_attrs = {}

    best_start_utc = day_plan.best_block_start_utc if day_plan is not None else None
    best_start_local = (
        f"{time_utils.utc_to_local_dt(best_start_utc, snapshot.tz_name):%H:%M}"
        if best_start_utc is not None
        else None
    )
    has_slots = day_plan is not None and bool(day_plan.slots)
    return {
        "slots": serialize_plan_slots(day_plan),
        "objective": (
            primitives.to_jsonable(day_plan.objective) if day_plan is not None else {}
        ),
        "eff_heat_now_ct_kwh": (
            round_finite(day_plan.eff_heat_now_ct_kwh, 2)
            if day_plan is not None
            else None
        ),
        "best_block_eff_heat_ct_kwh": (
            round_finite(day_plan.best_block_eff_heat_ct_kwh, 2)
            if day_plan is not None
            else None
        ),
        "best_block_start_local": best_start_local,
        "best_block_start_utc": best_start_utc,
        "forecast_quality": _forecast_quality_str(snapshot),
        "dhw_plan": dhw_plan_attrs,
        "legionella_plan": leg_plan_attrs,
        "horizon_start_utc": (
            day_plan.slots[0].ts_utc if day_plan is not None and has_slots else None
        ),
        "horizon_end_utc": (
            day_plan.slots[-1].ts_utc + const.DT_PLAN_S
            if day_plan is not None and has_slots
            else None
        ),
        "param_epoch": day_plan.param_epoch if day_plan is not None else None,
        "total_est_eur": (
            round_finite(day_plan.objective.energy_ct / 100.0, 2)
            if day_plan is not None
            else None
        ),
    }


def build_kpi_epex_attrs(snapshot: CoordinatorSnapshot) -> dict[str, Any] | None:
    """Build KPI 1 (weighted EPEX price) sensor attributes."""
    kpi = snapshot.kpi
    if kpi is None:
        return None
    return {
        "daily_avg_ct_kwh": round_finite(kpi.epex_day_avg_ct_kwh, 2),
        "saving_pct": round_finite(kpi.epex_savings_pct, 1),
        "rolling_7d_weighted_ct_kwh": round_finite(kpi.epex_weighted_7d_ct_kwh, 2),
        "delta_ct_kwh": round_finite(kpi.epex_delta_ct_kwh, 2),
        "rolling_7d_day_avg_ct_kwh": round_finite(kpi.epex_day_avg_7d_ct_kwh, 2),
        "rolling_7d_saving_pct": round_finite(kpi.epex_savings_7d_pct, 1),
    }


def build_kpi_starts_attrs(snapshot: CoordinatorSnapshot) -> dict[str, Any]:
    """Build KPI 2 (compressor starts) sensor attributes."""
    if snapshot.kpi is None:
        return {"rolling_7d_avg_starts": None}
    return {"rolling_7d_avg_starts": round_finite(snapshot.kpi.starts_7d_avg, 2)}


def build_kpi_comfort_attrs(snapshot: CoordinatorSnapshot) -> dict[str, Any] | None:
    """Build KPI 3 (comfort band percentage) sensor attributes."""
    kpi = snapshot.kpi
    if kpi is None:
        return None
    return {
        "wk_comfort_pct": round_finite(kpi.comfort_wk_pct, 1),
        "active_zones_comfort_pct": round_finite(kpi.comfort_active_pct, 1),
        "wk_comfort_7d_pct": round_finite(kpi.comfort_wk_7d_pct, 1),
        "active_zones_comfort_7d_pct": round_finite(kpi.comfort_active_7d_pct, 1),
        "per_zone_pct": {
            str(zone_key): round_finite(pct, 1)
            for zone_key, pct in kpi.comfort_per_zone_pct.items()
        },
        "measured_quarters": kpi.comfort_measured_quarters,
    }


def format_sww_status_value(snapshot: CoordinatorSnapshot) -> str:
    """Format the DHW (Warmtapwater) status sensor Dutch label."""
    dhw_plan = snapshot.dhw_plan
    leg_plan = snapshot.legionella_plan

    if snapshot.dhw_active or (
        dhw_plan is not None and dhw_plan.action == "hold_active_wp"
    ):
        if dhw_plan is not None:
            return f"Warmtapwater wordt opgewarmd ({dhw_plan.target_temp_c:.0f} °C)"
        return "Warmtapwater wordt opgewarmd"

    if snapshot.legionella_active or (
        leg_plan is not None and leg_plan.action == "hold_active_sonoff"
    ):
        return "Legionellacyclus actief (extern element)"

    if dhw_plan is None:
        return "Wacht op SWW-planning"

    if dhw_plan.action == "schedule_wp":
        if dhw_plan.block is not None:
            local_dt = time_utils.utc_to_local_dt(
                dhw_plan.block.start_utc, snapshot.tz_name
            )
            return f"Gepland om {local_dt:%H:%M} ({dhw_plan.target_temp_c:.0f} °C)"
        return "Warmtapwater gepland"

    if leg_plan is not None and leg_plan.action == "schedule_sonoff":
        if leg_plan.block is not None:
            local_leg = time_utils.utc_to_local_dt(
                leg_plan.block.start_utc, snapshot.tz_name
            )
            return f"Legionellacyclus gepland om {local_leg:%H:%M}"
        return reason_to_nl(ReasonCode.LEGIONELLA_PLANNED)

    return _SWW_IDLE_LABELS.get(dhw_plan.action, reason_to_nl(dhw_plan.reason))


def build_sww_status_attrs(snapshot: CoordinatorSnapshot) -> dict[str, Any]:
    """Build DHW status sensor attributes purely from `CoordinatorSnapshot`."""
    dhw_plan = snapshot.dhw_plan
    if dhw_plan is not None:
        action: str | None = dhw_plan.action
        target_temp_c = round_finite(dhw_plan.target_temp_c, 1)
    else:
        action = None
        target_temp_c = round_finite(snapshot.dhw_base_target_c, 1)

    buffer_harvesting_allowed = (
        snapshot.control_intent.buffer_harvesting_allowed
        if snapshot.control_intent is not None
        else True
    )
    if snapshot.t_dhw_top_c is not None or snapshot.t_dhw_bot_c is not None:
        raw_top = snapshot.t_dhw_top_c
        raw_bot = snapshot.t_dhw_bot_c
    elif dhw_plan is not None:
        raw_top = dhw_plan.estimated_start_temp_c
        raw_bot = None
    else:
        raw_top = None
        raw_bot = None

    hours_since_last_run: float | None = (
        round(
            max(
                0.0,
                (snapshot.heartbeat_utc - snapshot.last_dhw_completed_utc) / 3600.0,
            ),
            1,
        )
        if snapshot.heartbeat_utc is not None
        and snapshot.last_dhw_completed_utc is not None
        else None
    )
    return {
        "action": action,
        "t_dhw_target_c": target_temp_c,
        "buffer_harvesting_allowed": buffer_harvesting_allowed,
        "t_dhw_top_c": round_finite(raw_top, 1),
        "t_dhw_bot_c": round_finite(raw_bot, 1),
        "hours_since_last_run": hours_since_last_run,
    }


def build_sww_slot_attrs(snapshot: CoordinatorSnapshot) -> dict[str, Any]:
    """Build DHW planned-slot sensor attributes purely from `CoordinatorSnapshot`."""
    dhw_plan = snapshot.dhw_plan
    end_iso = (
        datetime.fromtimestamp(dhw_plan.block.end_utc, tz=UTC).isoformat()
        if dhw_plan is not None and dhw_plan.block is not None
        else None
    )

    est_epex_ct_kwh: float | None = None
    if (
        dhw_plan is not None
        and primitives.is_finite_float(dhw_plan.estimated_energy_th_kwh)
        and primitives.is_finite_float(dhw_plan.estimated_cop)
        and primitives.is_finite_float(dhw_plan.estimated_cost_eur)
        and dhw_plan.estimated_energy_th_kwh > 0.0
        and dhw_plan.estimated_cop > 0.0
    ):
        estimated_el_kwh = dhw_plan.estimated_energy_th_kwh / dhw_plan.estimated_cop
        est_epex_ct_kwh = round(
            (dhw_plan.estimated_cost_eur / estimated_el_kwh) * 100.0, 2
        )

    return {
        "end_utc": end_iso,
        "est_epex_ct_kwh": est_epex_ct_kwh,
        "target_c": (
            round_finite(dhw_plan.target_temp_c, 1) if dhw_plan is not None else None
        ),
        "reason_nl": reason_to_nl(dhw_plan.reason) if dhw_plan is not None else "",
    }


def build_legionella_attrs(snapshot: CoordinatorSnapshot) -> dict[str, Any]:
    """Build Legionella last-60 °C sensor attributes."""
    leg_plan = snapshot.legionella_plan
    last_60c_utc = snapshot.last_legionella_60c_utc
    now_utc = (
        snapshot.heartbeat_utc
        if snapshot.heartbeat_utc is not None
        else int(time.time())
    )
    return {
        "next_planned_utc": (
            leg_plan.block.start_utc
            if leg_plan is not None and leg_plan.block is not None
            else None
        ),
        "days_since_60c": (
            round(max(0.0, (now_utc - last_60c_utc) / 86400.0), 2)
            if last_60c_utc is not None
            else None
        ),
        "action": leg_plan.action if leg_plan is not None else None,
    }


def build_lading_attrs(snapshot: CoordinatorSnapshot) -> dict[str, Any] | None:
    """Build thermal battery charge (`%`) sensor attributes."""
    battery = snapshot.battery_charge
    if battery is None:
        return None
    return {
        "usable_kwh": round_finite(battery.usable_kwh, 2),
        "coast_hours": round_finite(battery.coast_hours, 2),
        "t_floor_c": round_finite(battery.t_floor_now_c, 2),
        "t_surface_c": round_finite(snapshot.wk.t_surface_est_c, 2),
        "t_floor_empty_eff_c": round_finite(battery.t_floor_empty_eff_c, 2),
        "t_floor_max_eff_c": round_finite(battery.t_floor_max_eff_c, 2),
        "t_floor_max_pvc_c": round_finite(battery.t_floor_max_pvc_c, 2),
    }


def build_autonomie_attrs(snapshot: CoordinatorSnapshot) -> dict[str, Any] | None:
    """Build thermal coasting autonomy (`h`) sensor attributes."""
    battery = snapshot.battery_charge
    if battery is None:
        return None
    return {
        "coast_horizon_capped": battery.coast_horizon_capped,
        "peak_coast_t_air_c": round_finite(battery.peak_coast_t_air_c, 2),
    }


__all__ = [
    "MAX_HA_STATE_LEN",
    "REASON_CODE_NL",
    "ZoneUiState",
    "build_autonomie_attrs",
    "build_dagplan_attrs",
    "build_kpi_comfort_attrs",
    "build_kpi_epex_attrs",
    "build_kpi_starts_attrs",
    "build_lading_attrs",
    "build_legionella_attrs",
    "build_status_attrs",
    "build_sww_slot_attrs",
    "build_sww_status_attrs",
    "format_dagplan_value",
    "format_day_plan_state",
    "format_hub_status_nl",
    "format_status_value",
    "format_sww_status_value",
    "format_zone_reason_nl",
    "is_cv_primary_active",
    "is_zone_buffer_harvesting",
    "reason_to_nl",
    "resolve_zone_ui_state",
    "round_finite",
    "serialize_plan_slots",
]
