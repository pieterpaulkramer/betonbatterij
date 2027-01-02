"""Isolated unit tests for Layer 3 `HydraulicSequencer` and `HydraulicStepOutcome`.

Covers wax-valve 228 s preopen, `seed_open_valves` / `sync_open_valves` /
`all_open_for`, hot-swap overlap valve selection (preferring safe `wk`, else
oldest preopened, never holding PVC-tripped `wk`), 5 s / 10 s pump-stop drain
with follow-up delays, drain cancellation, offline manifold filtering, secondary
mode mapping, and `HydraulicStepOutcome` immutability.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import FrozenInstanceError

import pytest

from custom_components.betonbatterij.domain import control_contracts as cc
from custom_components.betonbatterij.domain import zones
from custom_components.betonbatterij.domain.control import hydraulic_sequencer as hs
from tests.conftest import make_telemetry

_SA = cc.SecondaryActivity
_ZK = zones.ZoneKey


def _tel(
    *,
    ec_pump_on: bool | None = False,
    open_zones: Sequence[zones.ZoneKey] = (),
    offline_manifolds: frozenset[zones.ManifoldNodeId] = frozenset(),
) -> cc.ExecutionTelemetry:
    open_set = frozenset(open_zones)
    return make_telemetry(
        ec_pump_on=ec_pump_on,
        valve_open_by_zone={z: z in open_set for z in zones.CANONICAL_ZONE_KEYS},
        offline_manifolds=offline_manifolds,
    )


def test_hydraulic_step_outcome_is_frozen_with_immutable_valve_cmds() -> None:
    seq = hs.HydraulicSequencer()
    outcome = seq.reconcile(
        mode="cv",
        desired_valves=(_ZK.WK,),
        want_pump=True,
        open_online_zones=(),
        telemetry=_tel(ec_pump_on=False),
        pvc_overtemp_trip=False,
        monotonic_s=0.0,
    )

    assert outcome.activity is _SA.PREOPENING
    assert dict(outcome.valve_cmds) == {_ZK.WK: True}

    with pytest.raises(FrozenInstanceError):
        outcome.activity = _SA.IDLE  # type: ignore[misc]

    with pytest.raises(TypeError):
        outcome.valve_cmds[_ZK.WK] = False  # type: ignore[index]


def test_preopen_228s_lifecycle_and_readiness_helpers() -> None:
    seq = hs.HydraulicSequencer()
    assert not seq.is_preopen_ready((), 0.0)
    assert not seq.all_open_for((), 0.0, 240.0)

    # Tick 0: cold start opens wk and holds pump off.
    out0 = seq.reconcile(
        mode="cv",
        desired_valves=(_ZK.WK,),
        want_pump=True,
        open_online_zones=(),
        telemetry=_tel(ec_pump_on=False),
        pvc_overtemp_trip=False,
        monotonic_s=100.0,
    )
    assert out0.activity is _SA.PREOPENING
    assert out0.ec_pump_cmd is None
    assert dict(out0.valve_cmds) == {_ZK.WK: True}
    assert out0.follow_up_s is None

    # Tick +227 s: live telemetry shows wk open, still 1 s short of 228 s.
    seq.sync_open_valves((_ZK.WK,), 327.0)
    assert not seq.is_preopen_ready((_ZK.WK,), 327.0)
    out227 = seq.reconcile(
        mode="cv",
        desired_valves=(_ZK.WK,),
        want_pump=True,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=False, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=327.0,
    )
    assert out227.activity is _SA.PREOPENING
    assert out227.ec_pump_cmd is None
    assert dict(out227.valve_cmds) == {}

    # Tick +228 s: preopen satisfied -> pump enabled and CV_FLOW active.
    assert seq.is_preopen_ready((_ZK.WK,), 328.0)
    assert seq.all_open_for((_ZK.WK,), 328.0, hs.VALVE_PREOPEN_S)
    assert not seq.all_open_for((_ZK.WK, _ZK.SLAAPKAMER), 328.0, hs.VALVE_PREOPEN_S)
    out228 = seq.reconcile(
        mode="cv",
        desired_valves=(_ZK.WK,),
        want_pump=True,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=False, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=328.0,
    )
    assert out228.activity is _SA.CV_FLOW
    assert out228.ec_pump_cmd is True
    assert dict(out228.valve_cmds) == {}
    assert out228.follow_up_s is None


def test_seed_and_sync_open_valves_manage_timestamps() -> None:
    seq = hs.HydraulicSequencer()

    # Restored active flow marks open valves immediately preopen-ready.
    seq.seed_open_valves((_ZK.WK, _ZK.SLAAPKAMER), 500.0, preopened=True)
    assert seq.is_preopen_ready((_ZK.WK,), 500.0)
    assert seq.all_open_for((_ZK.WK, _ZK.SLAAPKAMER), 500.0, hs.VALVE_PREOPEN_S)

    # Dropping a valve in sync clears its anchor; reopening resets the 228 s timer.
    seq.sync_open_valves((_ZK.WK,), 510.0)
    assert not seq.is_preopen_ready((_ZK.SLAAPKAMER,), 510.0)
    seq.sync_open_valves((_ZK.WK, _ZK.SLAAPKAMER), 520.0)
    assert seq.is_preopen_ready((_ZK.WK,), 520.0)
    assert not seq.is_preopen_ready((_ZK.SLAAPKAMER,), 747.0)
    assert seq.is_preopen_ready((_ZK.SLAAPKAMER,), 748.0)

    # Restored idle valves (preopened=False) must still wait 228 s.
    seq.seed_open_valves((_ZK.BADKAMER,), 1000.0, preopened=False)
    assert not seq.is_preopen_ready((_ZK.BADKAMER,), 1227.0)
    assert seq.is_preopen_ready((_ZK.BADKAMER,), 1228.0)


def test_hot_swap_overlap_prefers_safe_wk_then_oldest_preopened() -> None:
    # Case 1: wk and slaapkamer both preopened -> prefers wk when safe.
    seq = hs.HydraulicSequencer()
    seq.sync_open_valves((_ZK.SLAAPKAMER,), 0.0)
    seq.sync_open_valves((_ZK.SLAAPKAMER, _ZK.WK), 50.0)

    out_swap = seq.reconcile(
        mode="cv",
        desired_valves=(_ZK.BADKAMER,),
        want_pump=True,
        open_online_zones=(_ZK.SLAAPKAMER, _ZK.WK),
        telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.SLAAPKAMER, _ZK.WK)),
        pvc_overtemp_trip=False,
        monotonic_s=300.0,
    )
    assert out_swap.activity is _SA.CV_FLOW
    assert out_swap.ec_pump_cmd is None
    assert dict(out_swap.valve_cmds) == {
        _ZK.BADKAMER: True,
        _ZK.SLAAPKAMER: False,
    }
    assert out_swap.follow_up_s is None

    # Once badkamer hits 228 s (t=528.0), held wk closes cleanly.
    out_done = seq.reconcile(
        mode="cv",
        desired_valves=(_ZK.BADKAMER,),
        want_pump=True,
        open_online_zones=(_ZK.WK, _ZK.BADKAMER),
        telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.WK, _ZK.BADKAMER)),
        pvc_overtemp_trip=False,
        monotonic_s=528.0,
    )
    assert out_done.activity is _SA.CV_FLOW
    assert dict(out_done.valve_cmds) == {_ZK.WK: False}

    # Case 2: without wk, holds oldest preopened valve (slaapkamer over kantoor).
    seq2 = hs.HydraulicSequencer()
    seq2.sync_open_valves((_ZK.SLAAPKAMER,), 10.0)
    seq2.sync_open_valves((_ZK.SLAAPKAMER, _ZK.KANTOOR), 60.0)

    out_oldest = seq2.reconcile(
        mode="harvest",
        desired_valves=(_ZK.BADKAMER,),
        want_pump=True,
        open_online_zones=(_ZK.SLAAPKAMER, _ZK.KANTOOR),
        telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.SLAAPKAMER, _ZK.KANTOOR)),
        pvc_overtemp_trip=False,
        monotonic_s=300.0,
    )
    assert out_oldest.activity is _SA.BUFFER_HARVEST
    assert dict(out_oldest.valve_cmds) == {
        _ZK.BADKAMER: True,
        _ZK.KANTOOR: False,
    }


def test_pvc_overtemp_never_holds_wk_during_overlap() -> None:
    # With another safe preopened valve (slaapkamer): closes wk, holds slaapkamer.
    seq_safe_alt = hs.HydraulicSequencer()
    seq_safe_alt.seed_open_valves((_ZK.WK, _ZK.SLAAPKAMER), 300.0, preopened=True)

    out_alt = seq_safe_alt.reconcile(
        mode="harvest",
        desired_valves=(_ZK.BADKAMER,),
        want_pump=True,
        open_online_zones=(_ZK.WK, _ZK.SLAAPKAMER),
        telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.WK, _ZK.SLAAPKAMER)),
        pvc_overtemp_trip=True,
        monotonic_s=300.0,
    )
    assert out_alt.activity is _SA.BUFFER_HARVEST
    assert out_alt.ec_pump_cmd is None
    assert dict(out_alt.valve_cmds) == {_ZK.BADKAMER: True, _ZK.WK: False}

    # With ONLY wk open: refuses overlap and enters 5 s pump-stop drain.
    seq_wk_only = hs.HydraulicSequencer()
    seq_wk_only.seed_open_valves((_ZK.WK,), 300.0, preopened=True)

    out_drain = seq_wk_only.reconcile(
        mode="harvest",
        desired_valves=(_ZK.SLAAPKAMER,),
        want_pump=True,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=True,
        monotonic_s=300.0,
    )
    assert out_drain.activity is _SA.DRAINING
    assert out_drain.ec_pump_cmd is False
    assert dict(out_drain.valve_cmds) == {}
    assert out_drain.follow_up_s == pytest.approx(5.0)

    # After 5 s with pump confirmed OFF, drain finishes into PREOPENING:
    # closes wk and opens slaapkamer on the same tick.
    out_preopen = seq_wk_only.reconcile(
        mode="harvest",
        desired_valves=(_ZK.SLAAPKAMER,),
        want_pump=True,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=False, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=True,
        monotonic_s=305.0,
    )
    assert out_preopen.activity is _SA.PREOPENING
    assert out_preopen.ec_pump_cmd is None
    assert dict(out_preopen.valve_cmds) == {_ZK.WK: False, _ZK.SLAAPKAMER: True}
    assert out_preopen.follow_up_s is None


def test_drain_5s_confirmed_off_and_10s_max_wait_fallback() -> None:
    # Path 1: pump confirms OFF before 5 s -> closes valves at t=5 s.
    seq = hs.HydraulicSequencer()
    seq.seed_open_valves((_ZK.WK,), 100.0, preopened=True)

    d0 = seq.reconcile(
        mode="idle",
        desired_valves=(),
        want_pump=False,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=100.0,
    )
    assert d0.activity is _SA.DRAINING
    assert d0.ec_pump_cmd is False
    assert dict(d0.valve_cmds) == {}
    assert d0.follow_up_s == pytest.approx(5.0)

    d2 = seq.reconcile(
        mode="idle",
        desired_valves=(),
        want_pump=False,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=False, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=102.5,
    )
    assert d2.activity is _SA.DRAINING
    assert d2.ec_pump_cmd is None
    assert d2.follow_up_s == pytest.approx(2.5)

    d5 = seq.reconcile(
        mode="idle",
        desired_valves=(),
        want_pump=False,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=False, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=105.0,
    )
    assert d5.activity is _SA.IDLE
    assert d5.ec_pump_cmd is None
    assert dict(d5.valve_cmds) == {_ZK.WK: False}
    assert d5.follow_up_s is None

    # Path 2: pump telemetry stuck True -> 2 s retries after 5 s, forced close at 10 s.
    seq2 = hs.HydraulicSequencer()
    seq2.seed_open_valves((_ZK.WK,), 200.0, preopened=True)
    for t_s, expected_follow_up in (
        (200.0, 5.0),
        (205.0, 2.0),
        (207.0, 2.0),
        (209.0, 1.0),
    ):
        step = seq2.reconcile(
            mode="idle",
            desired_valves=(),
            want_pump=False,
            open_online_zones=(_ZK.WK,),
            telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.WK,)),
            pvc_overtemp_trip=False,
            monotonic_s=t_s,
        )
        assert step.activity is _SA.DRAINING
        assert step.ec_pump_cmd is False
        assert dict(step.valve_cmds) == {}
        assert step.follow_up_s == pytest.approx(expected_follow_up)

    done = seq2.reconcile(
        mode="idle",
        desired_valves=(),
        want_pump=False,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=210.0,
    )
    assert done.activity is _SA.IDLE
    assert done.ec_pump_cmd is False
    assert dict(done.valve_cmds) == {_ZK.WK: False}
    assert done.follow_up_s is None


def test_drain_cancellation_and_no_mid_drain_overlap() -> None:
    seq = hs.HydraulicSequencer()
    seq.seed_open_valves((_ZK.WK,), 100.0, preopened=True)

    # Start draining at t=100.
    d0 = seq.reconcile(
        mode="idle",
        desired_valves=(),
        want_pump=False,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=100.0,
    )
    assert d0.activity is _SA.DRAINING

    # While draining, requesting an unpreopened zone does NOT re-enter overlap.
    d1 = seq.reconcile(
        mode="cv",
        desired_valves=(_ZK.SLAAPKAMER,),
        want_pump=True,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=101.0,
    )
    assert d1.activity is _SA.DRAINING
    assert dict(d1.valve_cmds) == {}

    # Requesting already-preopened wk cancels drain immediately and resumes flow.
    resumed = seq.reconcile(
        mode="cv",
        desired_valves=(_ZK.WK,),
        want_pump=True,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=False, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=102.0,
    )
    assert resumed.activity is _SA.CV_FLOW
    assert resumed.ec_pump_cmd is True
    assert resumed.follow_up_s is None

    # clear_drain resets an active drain timer cleanly (e.g. cooling passthrough).
    seq.reconcile(
        mode="idle",
        desired_valves=(),
        want_pump=False,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=True, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=200.0,
    )
    seq.clear_drain()
    after_clear = seq.reconcile(
        mode="idle",
        desired_valves=(),
        want_pump=False,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=False, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=201.0,
    )
    assert after_clear.activity is _SA.IDLE
    assert dict(after_clear.valve_cmds) == {_ZK.WK: False}


def test_secondary_modes_offline_manifolds_and_invalid_idle_pump() -> None:
    seq = hs.HydraulicSequencer()

    # Exercise stays SUMMER_EXERCISE during preopen (want_pump=False) and pump phase.
    ex_pre = seq.reconcile(
        mode="exercise",
        desired_valves=(_ZK.WK, _ZK.SLAAPKAMER),
        want_pump=False,
        open_online_zones=(),
        telemetry=_tel(
            ec_pump_on=None,
            offline_manifolds=frozenset({_ZK.SLAAPKAMER.manifold_node_id}),
        ),
        pvc_overtemp_trip=False,
        monotonic_s=0.0,
    )
    assert ex_pre.activity is _SA.SUMMER_EXERCISE
    assert ex_pre.ec_pump_cmd is False
    # Offline manifold zone (slaapkamer) is never commanded or tracked.
    assert dict(ex_pre.valve_cmds) == {_ZK.WK: True}
    assert not seq.is_preopen_ready((_ZK.SLAAPKAMER,), 500.0)

    ex_run = seq.reconcile(
        mode="exercise",
        desired_valves=(_ZK.WK,),
        want_pump=True,
        open_online_zones=(_ZK.WK,),
        telemetry=_tel(ec_pump_on=False, open_zones=(_ZK.WK,)),
        pvc_overtemp_trip=False,
        monotonic_s=240.0,
    )
    assert ex_run.activity is _SA.SUMMER_EXERCISE
    assert ex_run.ec_pump_cmd is True

    with pytest.raises(ValueError, match="secondary mode"):
        seq.reconcile(
            mode="idle",
            desired_valves=(_ZK.WK,),
            want_pump=True,
            open_online_zones=(_ZK.WK,),
            telemetry=_tel(ec_pump_on=False, open_zones=(_ZK.WK,)),
            pvc_overtemp_trip=False,
            monotonic_s=250.0,
        )
