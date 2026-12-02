"""Single owner of Dutch Home Assistant UI status strings (Layer 2a).

Maps all 45 canonical `ReasonCode` values to concise Dutch text and formats Hub
status, day-plan state, and per-zone thermostat reasons (`<= 255` chars).
Zero `homeassistant.*` imports (`"requirements": []`).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from ..domain import layer2_contracts as l2
from ..domain import time_utils
from ..domain.layer2_contracts import ExecutionState, ReasonCode, SystemMode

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
        ReasonCode.LEGIONELLA_FAULT: "Storing legionella-element — geblokkeerd",
        ReasonCode.ON_TARGET: "Op temperatuur",
        ReasonCode.COASTING: "Uitdrijven op opgeslagen vloerwarmte",
        ReasonCode.BASIC_MODE: "Basis-regeling actief",
        ReasonCode.SAFE_HOLD: "Veilige pauze — wacht op herstel",
        ReasonCode.DEFROST_ACTIVE: "Warmtepomp ontdooit — wacht op herstel",
        ReasonCode.START_KICK: "Warmtepomp start op (start-kick)",
        ReasonCode.MIN_OFF_COOLDOWN: "Minimale rusttijd warmtepomp actief",
        ReasonCode.PVC_FLOOR_CAP: "Vloer op PVC-limiet (27 °C)",
    }
)
_CONTEXT_REASONS = frozenset(
    {
        ReasonCode.VACATION_PREHEAT,
        ReasonCode.BOOST_ACTIVE,
        ReasonCode.MANUAL_OVERRIDE,
        ReasonCode.GUESTS_ACTIVE,
    }
)
_FSM_NL: Mapping[ExecutionState, str] = MappingProxyType(
    {
        ExecutionState.DEFROST_HOLD: REASON_CODE_NL[ReasonCode.DEFROST_ACTIVE],
        ExecutionState.SUMMER_EXERCISE: "Zomerstand — klepgymnastiek actief",
        ExecutionState.BUFFER_HARVEST: REASON_CODE_NL[ReasonCode.BUFFER_HARVEST],
        ExecutionState.MIN_OFF_COOLDOWN: REASON_CODE_NL[ReasonCode.MIN_OFF_COOLDOWN],
    }
)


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
    intent: l2.ZoneIntent | None,
    resolution: l2.ZoneDemand | None = None,
) -> str:
    """Format a concise Dutch explanation for one room thermostat (`<= 255`)."""
    if intent is not None:
        base_text = reason_to_nl(intent.reason)
        if (
            isinstance(resolution, l2.ActiveTarget)
            and resolution.reason is not intent.reason
            and resolution.reason in _CONTEXT_REASONS
            and intent.reason in (ReasonCode.PRIMARY_DEMAND, ReasonCode.ON_TARGET)
        ):
            context_text = reason_to_nl(resolution.reason)
            return f"{base_text} ({context_text})"[:MAX_HA_STATE_LEN]
        return base_text
    if isinstance(resolution, (l2.GlobalStop, l2.SensorLockout, l2.ActiveTarget)):
        return reason_to_nl(resolution.reason)
    if isinstance(resolution, l2.ManualOff):
        return reason_to_nl(ReasonCode.MANUAL_OFF)
    return reason_to_nl(ReasonCode.ON_TARGET)


def _format_active_heating_status_nl(
    mode: l2.EffectiveModeSnapshot,
    day_plan: l2.DayPlan | None,
    step_plan: l2.ActuatorStepPlan | None,
) -> str:
    supply_temp_c = step_plan.desired.wp_z1_target_c if step_plan is not None else None
    current_slot = day_plan.current_slot if day_plan is not None else None
    is_epex_charging = (
        mode.effective_mode is SystemMode.SLIM
        and not mode.fallback_basis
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
    mode: l2.EffectiveModeSnapshot,
    day_plan: l2.DayPlan | None,
    dhw_plan: l2.DhwPlan | None,
    fsm_state: ExecutionState,
    tz_name: str,
) -> str:
    if fsm_state in _FSM_NL:
        return _FSM_NL[fsm_state]
    if mode.effective_mode is SystemMode.AFWEZIG:
        return REASON_CODE_NL[ReasonCode.AWAY]
    if day_plan is not None and day_plan.best_block_start_utc is not None:
        local_block_dt = time_utils.utc_to_local_dt(
            day_plan.best_block_start_utc, tz_name
        )
        return f"Op temperatuur — gepland dalblok om {local_block_dt:%H:%M}"
    if (
        dhw_plan is not None
        and dhw_plan.action == "schedule_wp"
        and dhw_plan.block is not None
    ):
        local_dhw_dt = time_utils.utc_to_local_dt(dhw_plan.block.start_utc, tz_name)
        return f"Op temperatuur — warmtapwater gepland om {local_dhw_dt:%H:%M}"
    if mode.fallback_basis:
        return "Basis-regeling actief (wacht op EPEX-prijzen)"
    if mode.effective_mode is SystemMode.BASIS:
        return REASON_CODE_NL[ReasonCode.BASIC_MODE]
    return "Op temperatuur — wacht op warmtevraag"


def format_hub_status_nl(
    mode: l2.EffectiveModeSnapshot,
    day_plan: l2.DayPlan | None,
    dhw_plan: l2.DhwPlan | None,
    leg_plan: l2.LegionellaPlan | None,
    step_plan: l2.ActuatorStepPlan | None,
    *,
    active_control: bool,
    tz_name: str = time_utils.DEFAULT_TZ_NAME,
) -> str:
    """Format the Hub's primary Dutch status sentence (`<= 255` chars)."""
    prefix = "" if active_control else "[Sturing uit] "
    fsm_state = (
        step_plan.fsm_state if step_plan is not None else ExecutionState.IDLE_OFF
    )
    effective_mode = mode.effective_mode

    if fsm_state is ExecutionState.SAFE_HOLD:
        if step_plan is not None and step_plan.heating_mode_mismatch:
            status_text = "Veilige pauze: warmtepomp niet in directe modus"
        else:
            status_text = "Veilige pauze: warmtepomp-uitlezing onderbroken"
    elif mode.cooling_active or fsm_state is ExecutionState.COOLING_PASSTHROUGH:
        status_text = "Koelstand actief — verwarming gepauzeerd"
    elif fsm_state in (ExecutionState.DEFROST_HOLD, ExecutionState.SUMMER_EXERCISE):
        status_text = _FSM_NL[fsm_state]
    elif (step_plan is not None and step_plan.legionella_watchdog_fault) or (
        leg_plan is not None and leg_plan.action == "fault_watchdog"
    ):
        status_text = REASON_CODE_NL[ReasonCode.LEGIONELLA_FAULT]
    elif (step_plan is not None and step_plan.desired.sonoff_heater_on) or (
        leg_plan is not None and leg_plan.action == "hold_active_sonoff"
    ):
        status_text = REASON_CODE_NL[ReasonCode.LEGIONELLA_ACTIVE]
    elif fsm_state is ExecutionState.DHW_RUNNING or (
        dhw_plan is not None and dhw_plan.action == "hold_active_wp"
    ):
        if effective_mode is SystemMode.ZOMER:
            status_text = "Zomerstand — warmtapwater wordt opgewarmd"
        else:
            status_text = REASON_CODE_NL[ReasonCode.DHW_ACTIVE]
    elif effective_mode is SystemMode.ZOMER:
        status_text = "Zomerstand actief — verwarming uit"
    elif fsm_state in (
        ExecutionState.CV_RUNNING,
        ExecutionState.START_KICK,
        ExecutionState.VALVE_PREOPEN,
    ):
        status_text = _format_active_heating_status_nl(mode, day_plan, step_plan)
    else:
        status_text = _format_idle_status_nl(
            mode, day_plan, dhw_plan, fsm_state, tz_name
        )
    return f"{prefix}{status_text}"[:MAX_HA_STATE_LEN]


def format_day_plan_state(
    day_plan: l2.DayPlan | None,
    mode: l2.EffectiveModeSnapshot,
) -> str:
    """Format the concise Dutch day-plan sensor state (`<= 255` chars)."""
    if mode.cooling_active:
        return "Koelstand"
    if mode.effective_mode is SystemMode.ZOMER:
        return "Zomerstand"
    if day_plan is None:
        return "Nog geen dagplan"
    if mode.fallback_basis or mode.effective_mode is SystemMode.BASIS:
        return "Basis"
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
    prices_ct = [
        float(current_slot.p_kaal_eur_kwh) * 100.0
        for current_slot in day_plan.slots
        if current_slot.wp_active
        and not current_slot.dhw_reserved
        and time_utils.is_finite_float(current_slot.p_kaal_eur_kwh)
    ]
    if n_blocks == 0:
        if mode.effective_mode is SystemMode.AFWEZIG:
            return "Afwezig"
        return "Uitdrijven"
    block_unit_label = "blok" if n_blocks == 1 else "blokken"
    if prices_ct:
        avg_price_nl = f"{sum(prices_ct) / len(prices_ct):.1f}".replace(".", ",")
        return (f"{n_blocks} {block_unit_label} · {avg_price_nl} ct/kWh")[
            :MAX_HA_STATE_LEN
        ]
    return f"{n_blocks} {block_unit_label}"[:MAX_HA_STATE_LEN]


__all__ = [
    "MAX_HA_STATE_LEN",
    "REASON_CODE_NL",
    "format_day_plan_state",
    "format_hub_status_nl",
    "format_zone_reason_nl",
    "reason_to_nl",
]
