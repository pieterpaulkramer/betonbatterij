"""Pure-Python 2-stage 15-minute space-heating block search and hysteresis.

Generates compact deterministic Stage-1 heating-block candidates, runs Stage-2
local neighborhood refinement, selects the optimal feasible `DayPlan`, and
applies receding-horizon hysteresis. Zero `homeassistant.*`, `numpy`, `scipy`,
`zoh_kalman`, `hydraulics`, `priors`, `const`, or `domain/twin/engine.py`
imports (`"requirements": []`).
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import time
from collections.abc import Callable, Sequence

from .. import contracts
from ..control_contracts import (
    DT_PLAN_S,
    DayPlan,
    ForecastSlot,
    HeatingBlock,
    ObjectiveBreakdown,
    PlanRequest,
    ReasonCode,
    SystemMode,
    ZoneKey,
)
from . import planner_objective, rollout_evaluator
from .rollout_evaluator import (
    EMERGENCY_MIN_AIR_C,
    TCAP_MIN_SINK_FACTOR,
    CandidateEval,
    CompiledPlanContext,
    RolloutEvaluator,
    ScheduleBlocks,
)

PLANNER_ID: str = "block_evaluator_v1"
HYSTERESIS_CT: float = 1.5

_DT_PLAN_S: float = float(DT_PLAN_S)
_SINGLE_BLOCK_LENGTHS: tuple[int, ...] = (4, 8, 12, 16, 20)
_WINTER_SINGLE_BLOCK_LENGTHS: tuple[int, ...] = (24, 32, 44, 60)
_SINGLE_BLOCK_SUPPLY_TEMPS_C: tuple[int, ...] = (26, 28, 31, 34)
_LONG_BLOCK_SUPPLY_TEMPS_C: tuple[int, ...] = (28, 31, 34)
_TWO_BLOCK_LENGTH_PAIRS: tuple[tuple[int, int], ...] = (
    (4, 4),
    (4, 8),
    (8, 4),
    (8, 8),
    (8, 12),
    (12, 12),
)
_WINTER_TWO_BLOCK_LENGTH_PAIRS: tuple[tuple[int, int], ...] = (
    (16, 12),
    (16, 16),
    (20, 16),
    (24, 16),
    (24, 24),
)


@dataclasses.dataclass(frozen=True, slots=True)
class CandidateGenerator:
    """Compact 2-stage deterministic candidate generator (~80-150 schedules)."""

    ctx: CompiledPlanContext
    request: PlanRequest
    blocked: tuple[bool, ...]
    prefix_blocked: tuple[int, ...]
    r_run: int
    r_off: int
    cur_ts: int
    min_blk: int
    min_gap: int
    base_ev: CandidateEval
    emergency: bool
    boost_now: bool

    def normalize(self, raw: Sequence[HeatingBlock]) -> ScheduleBlocks | None:
        """Enforces hardware timing, `Room XOR Tank`, `wk` block mask, and `T_sup`."""
        ctx = self.ctx
        horizon_len = len(ctx.slots)
        wp_running = self.r_run > 0 or self.request.active_cv_t_sup_c is not None
        cleaned: list[HeatingBlock] = []
        for blk in sorted(raw, key=lambda b: (b.start_slot, b.end_slot)):
            raw_start = int(blk.start_slot)
            start = (
                self.r_off
                if self.r_run == 0 and raw_start < self.r_off
                else max(0, raw_start)
            )
            end = min(horizon_len, int(blk.end_slot))
            if start >= end or self.blocked[start]:
                continue
            if self.prefix_blocked[end] > self.prefix_blocked[start]:
                end = next(i for i in range(start, end) if self.blocked[i])
            req_len = max(1, self.r_run) if wp_running and start == 0 else self.min_blk
            if (end - start) >= req_len:
                t_sup = max(ctx.t_sup_min, min(ctx.t_sup_max, int(blk.t_sup_c)))
                cleaned.append(HeatingBlock(start, end, t_sup))

        needs_mandatory = self.r_run > 0 and not (
            cleaned and cleaned[0].start_slot == 0 and cleaned[0].end_slot >= self.r_run
        )
        if needs_mandatory:
            min_after = self.r_run + self.min_gap
            cleaned = [
                HeatingBlock(0, self.r_run, self.cur_ts),
                *(c for c in cleaned if c.start_slot >= min_after),
            ]

        merged: list[HeatingBlock] = []
        for blk in cleaned:
            if not merged or (blk.start_slot - merged[-1].end_slot) >= self.min_gap:
                merged.append(blk)
            elif (
                blk.start_slot == merged[-1].end_slot
                and blk.t_sup_c == merged[-1].t_sup_c
            ):
                merged[-1] = HeatingBlock(
                    merged[-1].start_slot, blk.end_slot, blk.t_sup_c
                )
            else:
                return None
        return tuple(merged)

    def _min_sink_supply_temp_c(self, start_slot: int, end_slot: int) -> int | None:
        ctx = self.ctx
        floor_c = (
            ctx.init_state.t_floor_c
            if start_slot == 0
            else float(self.base_ev.trajectory.floor[start_slot - 1])
        )
        min_delta_c = max(ctx.t_sup_min, math.ceil(floor_c + 3.0 - 1e-9))
        if self.emergency:
            return min(ctx.t_sup_max, min_delta_c)
        mean_tout = (ctx.prefix_tout[end_slot] - ctx.prefix_tout[start_slot]) / max(
            1, end_slot - start_slot
        )
        for t_sup in range(min_delta_c, ctx.t_sup_max + 1):
            # Include Panasonic's +1.0 °C min-load outlet float (matches rollout).
            sink_w = ctx.k_hx_bg_eff * max(0.0, float(t_sup) + 1.0 - floor_c)
            if sink_w >= TCAP_MIN_SINK_FACTOR * ctx.tcap_min(mean_tout, t_sup):
                return t_sup
        return None

    def _candidate_supply_temps_c(
        self,
        min_supply_c: int | None,
        supply_grid: tuple[int, ...],
        extra_temp_c: int | None = None,
    ) -> tuple[int, ...]:
        if min_supply_c is None:
            return ()
        t_max = self.ctx.t_sup_max
        temps = {t for t in supply_grid if min_supply_c <= t <= t_max}
        temps.add(min_supply_c)
        temps.add(t_max)
        if extra_temp_c is not None and min_supply_c <= extra_temp_c <= t_max:
            temps.add(extra_temp_c)
        return tuple(sorted(temps))

    def _trim_block_for_blocked(
        self, start_slot: int, block_len: int, min_len: int
    ) -> tuple[int, int] | None:
        end_slot = min(len(self.ctx.slots), start_slot + block_len)
        if self.prefix_blocked[end_slot] > self.prefix_blocked[start_slot]:
            end_slot = next(i for i in range(start_slot, end_slot) if self.blocked[i])
        return (start_slot, end_slot) if (end_slot - start_slot) >= min_len else None

    def _add_single_block_candidates(
        self,
        start_slot: int,
        block_len: int,
        min_len: int,
        supply_grid: tuple[int, ...],
        add_candidate: Callable[[Sequence[HeatingBlock]], None],
        *,
        extra_temp_c: int | None = None,
    ) -> tuple[int, int, int] | None:
        """Trims a span, sweeps feasible `T_sup`, and returns `(s, e, min_t_sup)`."""
        span = self._trim_block_for_blocked(start_slot, block_len, min_len)
        if span is None:
            return None
        min_sup = self._min_sink_supply_temp_c(span[0], span[1])
        if min_sup is None:
            return None
        for t_sup in self._candidate_supply_temps_c(min_sup, supply_grid, extra_temp_c):
            add_candidate((HeatingBlock(span[0], span[1], t_sup),))
        return span[0], span[1], min_sup

    def _advance_past_blocked(self, slot_idx: int, min_start_slot: int) -> int | None:
        horizon_len = len(self.ctx.slots)
        cand = max(min_start_slot, slot_idx)
        while cand < horizon_len and self.blocked[cand]:
            cand += 1
        return cand if cand <= horizon_len - self.min_blk else None

    def _find_price_valleys(
        self,
        min_start_slot: int,
        max_valleys: int = 4,
        max_end_slot: int | None = None,
    ) -> list[int]:
        ctx = self.ctx
        pref_blk = self.prefix_blocked
        upper = (
            min(len(ctx.slots), max_end_slot)
            if max_end_slot is not None
            else len(ctx.slots)
        )
        scored: list[tuple[float, int]] = []
        for s in range(min_start_slot, upper - 3):
            if pref_blk[s + 4] != pref_blk[s]:
                continue
            scored.append(((ctx.prefix_s[s + 4] - ctx.prefix_s[s]) * 0.25, s))

        min_sep = 16 if upper - min_start_slot >= 48 else 8
        valleys: list[int] = []
        for _, v_slot in sorted(scored):
            if all(abs(v_slot - prev) >= min_sep for prev in valleys):
                valleys.append(v_slot)
                if len(valleys) >= max_valleys:
                    break
        return valleys

    def _best_window_start_slot(
        self, anchor_slot: int, block_len: int, min_start_slot: int
    ) -> int | None:
        ctx = self.ctx
        pref_blk = self.prefix_blocked
        low = max(min_start_slot, anchor_slot - block_len + 1)
        high = min(len(ctx.slots) - block_len, anchor_slot) + 1
        windows = [
            (ctx.prefix_s[s + block_len] - ctx.prefix_s[s], s)
            for s in range(low, high)
            if pref_blk[s + block_len] == pref_blk[s]
        ]
        return min(windows)[1] if windows else None

    def _collect_anchors(
        self, min_new_start_slot: int
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        horizon_len = len(self.ctx.slots)
        t_sets = self.request.wk_schedule.t_set_c
        base_air = self.base_ev.trajectory.air
        valleys = self._find_price_valleys(min_new_start_slot)
        step_slots: list[int] = []
        for i in range(max(1, min_new_start_slot + 1), horizon_len):
            if (
                t_sets[i] > t_sets[i - 1] + 0.50
                and base_air[i] < t_sets[i] - 0.10
                and (not step_slots or t_sets[i] > t_sets[step_slots[-1]] + 0.50)
            ):
                step_slots.append(i)
        pre_step_valleys: list[int] = []
        if step_slots:
            pre_step_valleys = self._find_price_valleys(
                min_new_start_slot, 2, max_end_slot=step_slots[-1]
            )
            for v in pre_step_valleys:
                if v not in valleys:
                    valleys.append(v)

        comfort_anchors = [
            max(min_new_start_slot, i - lead)
            for i in range(horizon_len)
            if not self.blocked[i] and base_air[i] < t_sets[i] - 0.10
            for lead in (8, 4)
        ][:2]
        comfort_anchors.extend(
            [
                max(min_new_start_slot, i - 8)
                for i in range(1, horizon_len)
                if not self.blocked[i] and t_sets[i] > t_sets[i - 1] + 0.50
            ][:1]
        )

        raw = ([0] if self.boost_now else []) + [
            min_new_start_slot,
            *valleys[:2],
            *pre_step_valleys[:1],
            *valleys[2:3],
            *comfort_anchors[:1],
            *pre_step_valleys[1:],
            *valleys[3:],
            *comfort_anchors[1:],
        ]
        max_anchors = 6
        anchors: list[int] = []
        for slot in raw:
            resolved = self._advance_past_blocked(slot, min_new_start_slot)
            if resolved is not None and resolved not in anchors:
                anchors.append(resolved)
                if len(anchors) >= max_anchors:
                    break
        return anchors, valleys, comfort_anchors, step_slots

    def _build_single_block_lengths(
        self,
        max_new_block_len: int,
        *,
        is_high_load: bool,
        has_large_setpoint_gap: bool,
    ) -> list[int]:
        lengths = list(_SINGLE_BLOCK_LENGTHS)
        if is_high_load:
            lengths.extend(
                bl for bl in _WINTER_SINGLE_BLOCK_LENGTHS if bl <= max_new_block_len
            )
        if self.emergency or has_large_setpoint_gap:
            for bl in (48, max_new_block_len):
                if (
                    self.min_blk <= bl <= max_new_block_len
                    and (bl == 48 or self.emergency)
                    and bl not in lengths
                ):
                    lengths.append(bl)
        return lengths

    def _add_single_blocks(
        self,
        anchors: Sequence[int],
        valleys: Sequence[int],
        comfort_anchors: Sequence[int],
        candidate_lengths: Sequence[int],
        min_new_start_slot: int,
        add_candidate: Callable[[Sequence[HeatingBlock]], None],
        *,
        has_large_setpoint_gap: bool,
        step_slots: Sequence[int] = (),
    ) -> None:
        max_new_block_len = len(self.ctx.slots) - min_new_start_slot
        valley_set = set(valleys)
        long_anchors = {
            a
            for a in (*anchors[:1], *valleys[:1], *comfort_anchors[:1])
            if a in anchors
        }
        for anchor in anchors:
            for block_len in candidate_lengths:
                if block_len > max_new_block_len:
                    continue
                if not (
                    block_len <= 20
                    or self.emergency
                    or has_large_setpoint_gap
                    or anchor in long_anchors
                ):
                    continue
                start = (
                    self._best_window_start_slot(anchor, block_len, min_new_start_slot)
                    if anchor in valley_set and block_len > 4
                    else anchor
                )
                if start is None:
                    continue
                grid = (
                    _LONG_BLOCK_SUPPLY_TEMPS_C
                    if block_len > 20
                    else _SINGLE_BLOCK_SUPPLY_TEMPS_C
                )
                self._add_single_block_candidates(
                    start, block_len, self.min_blk, grid, add_candidate
                )

        for step_slot in step_slots:
            for block_len in candidate_lengths:
                if block_len > max_new_block_len:
                    continue
                start = max(min_new_start_slot, step_slot - block_len)
                grid = (
                    _LONG_BLOCK_SUPPLY_TEMPS_C
                    if block_len > 20
                    else _SINGLE_BLOCK_SUPPLY_TEMPS_C
                )
                self._add_single_block_candidates(
                    start, block_len, self.min_blk, grid, add_candidate
                )

    def _add_post_min_run_followups(
        self,
        first_end: int,
        first_t_sup: int,
        valley_slot: int,
        add_candidate: Callable[[Sequence[HeatingBlock]], None],
        *,
        is_high_load: bool,
    ) -> None:
        for second_len in (8, 16) if is_high_load else (8,):
            second_start = self._best_window_start_slot(
                valley_slot, second_len, first_end + self.min_gap
            )
            if second_start is None:
                continue
            span = self._trim_block_for_blocked(second_start, second_len, self.min_blk)
            if span is None:
                continue
            min_sup = self._min_sink_supply_temp_c(span[0], span[1])
            for t_sup in self._candidate_supply_temps_c(
                min_sup, _LONG_BLOCK_SUPPLY_TEMPS_C
            ):
                add_candidate(
                    (
                        HeatingBlock(0, first_end, first_t_sup),
                        HeatingBlock(span[0], span[1], t_sup),
                    )
                )

    def _add_continuations(
        self,
        valleys: Sequence[int],
        add_candidate: Callable[[Sequence[HeatingBlock]], None],
        *,
        is_high_load: bool,
    ) -> None:
        if self.r_run > 0:
            deltas = (1, 2, 4, 8, 12, 16, 24) if is_high_load else (1, 2, 4, 8, 12)
            for delta in deltas:
                end_len = self.r_run + delta
                grid = (
                    _LONG_BLOCK_SUPPLY_TEMPS_C
                    if end_len > 20
                    else _SINGLE_BLOCK_SUPPLY_TEMPS_C
                )
                self._add_single_block_candidates(
                    0,
                    end_len,
                    self.r_run + 1,
                    grid,
                    add_candidate,
                    extra_temp_c=self.cur_ts,
                )
            return

        active_t_sup = self.request.active_cv_t_sup_c
        if active_t_sup is None or self.blocked[0]:
            return

        # Smooth 1/2/3-quarter continuations when minimum run time is already met.
        for cont_len in (1, 2, 3):
            added = self._add_single_block_candidates(
                0,
                cont_len,
                cont_len,
                _SINGLE_BLOCK_SUPPLY_TEMPS_C,
                add_candidate,
                extra_temp_c=active_t_sup,
            )
            if added is not None and len(self.ctx.slots) >= 64 and valleys:
                _, first_end, min_sup = added
                first_t_sup = (
                    active_t_sup
                    if min_sup <= active_t_sup <= self.ctx.t_sup_max
                    else min_sup
                )
                self._add_post_min_run_followups(
                    first_end,
                    first_t_sup,
                    valleys[0],
                    add_candidate,
                    is_high_load=is_high_load,
                )

    def _find_winter_early_pair_spec(
        self,
        valleys: Sequence[int],
        comfort_anchors: Sequence[int],
        min_new_start_slot: int,
        pair_specs: Sequence[tuple[int, int, tuple[tuple[int, int], ...]]],
    ) -> tuple[int, int, tuple[tuple[int, int], ...]] | None:
        horizon_len = len(self.ctx.slots)
        main_v = valleys[0]
        early_cands = [v for v in valleys[1:] if v < main_v] + [
            *comfort_anchors,
            min_new_start_slot,
        ]
        for early in early_cands:
            if not (min_new_start_slot <= early <= horizon_len - self.min_blk):
                continue
            if abs(early - main_v) < 8:
                continue
            pair = (early, main_v) if early < main_v else (main_v, early)
            if all(
                abs(pair[0] - a) >= 4 or abs(pair[1] - b) >= 4 for a, b, _ in pair_specs
            ):
                return (pair[0], pair[1], _WINTER_TWO_BLOCK_LENGTH_PAIRS)
        return None

    def _build_two_block_pair_specs(
        self,
        anchors: Sequence[int],
        valleys: Sequence[int],
        comfort_anchors: Sequence[int],
        min_new_start_slot: int,
        mean_outdoor_temp_c: float,
        *,
        is_high_load: bool,
        has_large_setpoint_gap: bool,
    ) -> list[tuple[int, int, tuple[tuple[int, int], ...]]]:
        horizon_len = len(self.ctx.slots)
        pair_anchors: list[int] = []
        for a in (*valleys, *anchors):
            if min_new_start_slot <= a <= horizon_len - self.min_blk and all(
                abs(a - prev) >= 16 for prev in pair_anchors
            ):
                pair_anchors.append(a)
                if len(pair_anchors) == 3:
                    break

        specs: list[tuple[int, int, tuple[tuple[int, int], ...]]] = []
        if len(pair_anchors) >= 2:
            len_pairs = (
                ((8, 8), (12, 12), *_WINTER_TWO_BLOCK_LENGTH_PAIRS)
                if is_high_load
                else _TWO_BLOCK_LENGTH_PAIRS
            )
            for i in range(len(pair_anchors)):
                for j in range(i + 1, len(pair_anchors)):
                    left, right = pair_anchors[i], pair_anchors[j]
                    specs.append((min(left, right), max(left, right), len_pairs))

        if self.boost_now and valleys and valleys[0] >= self.min_blk + self.min_gap:
            specs.append((0, valleys[0], _TWO_BLOCK_LENGTH_PAIRS[:4]))

        warm0 = self.request.wk_schedule.t_warm_anchor_c[0]
        winter_trigger = (
            mean_outdoor_temp_c < 5.0
            or self.base_ev.objective.cold_ct > 60.0
            or self.emergency
            or has_large_setpoint_gap
        )
        if (
            winter_trigger
            and valleys
            and self.ctx.init_state.t_air_c
            <= planner_objective.air_ceiling_c(warm0, self.ctx.wk_flex_margin_c)
            and self.ctx.init_state.t_air_c < warm0 + 1.0
        ):
            winter_spec = self._find_winter_early_pair_spec(
                valleys, comfort_anchors, min_new_start_slot, specs
            )
            if winter_spec is not None:
                specs.append(winter_spec)
        return specs

    def _add_two_block(
        self,
        anchors: Sequence[int],
        valleys: Sequence[int],
        valley_set: set[int],
        comfort_anchors: Sequence[int],
        min_new_start_slot: int,
        mean_outdoor_temp_c: float,
        add_candidate: Callable[[Sequence[HeatingBlock]], None],
        *,
        is_high_load: bool,
        has_large_setpoint_gap: bool,
    ) -> None:
        specs = self._build_two_block_pair_specs(
            anchors,
            valleys,
            comfort_anchors,
            min_new_start_slot,
            mean_outdoor_temp_c,
            is_high_load=is_high_load,
            has_large_setpoint_gap=has_large_setpoint_gap,
        )
        for a1, a2, len_pairs in specs:
            for l1, l2 in len_pairs:
                s1 = (
                    self._best_window_start_slot(a1, l1, min_new_start_slot)
                    if a1 in valley_set
                    else a1
                )
                s2 = (
                    self._best_window_start_slot(a2, l2, min_new_start_slot)
                    if a2 in valley_set
                    else a2
                )
                if s1 is None or s2 is None:
                    continue
                span1 = self._trim_block_for_blocked(s1, l1, self.min_blk)
                span2 = self._trim_block_for_blocked(s2, l2, self.min_blk)
                if (
                    span1 is None
                    or span2 is None
                    or (span2[0] - span1[1]) < self.min_gap
                ):
                    continue
                ms1 = self._min_sink_supply_temp_c(span1[0], span1[1])
                ms2 = self._min_sink_supply_temp_c(span2[0], span2[1])
                if ms1 is None or ms2 is None:
                    continue
                for t_sup in self._candidate_supply_temps_c(
                    max(ms1, ms2), _LONG_BLOCK_SUPPLY_TEMPS_C
                ):
                    add_candidate(
                        (
                            HeatingBlock(span1[0], span1[1], t_sup),
                            HeatingBlock(span2[0], span2[1], t_sup),
                        )
                    )

    def generate(self, seen: set[ScheduleBlocks]) -> list[ScheduleBlocks]:
        """Generates Stage-1 schedules across continuations, valleys, and load."""
        ctx = self.ctx
        horizon_len = len(ctx.slots)
        min_new_start = self.r_run + self.min_gap if self.r_run > 0 else self.r_off
        generated: list[ScheduleBlocks] = []

        def _add(raw_blocks: Sequence[HeatingBlock]) -> None:
            normalized = self.normalize(raw_blocks)
            if normalized is not None and normalized not in seen:
                seen.add(normalized)
                generated.append(normalized)

        anchors, valleys, comfort_anchors, step_slots = self._collect_anchors(
            min_new_start
        )
        mean_tout = ctx.prefix_tout[horizon_len] / max(1, horizon_len)
        large_gap = (
            max(self.request.wk_schedule.t_set_c[:horizon_len]) - ctx.init_state.t_air_c
        ) >= 2.0
        high_load = (
            mean_tout < 5.0
            or self.base_ev.objective.cold_ct > 10.0
            or self.emergency
            or large_gap
            or self.boost_now
        )
        self._add_continuations(valleys, _add, is_high_load=high_load)

        max_new_len = horizon_len - min_new_start
        lengths = self._build_single_block_lengths(
            max_new_len, is_high_load=high_load, has_large_setpoint_gap=large_gap
        )
        self._add_single_blocks(
            anchors,
            valleys,
            comfort_anchors,
            lengths,
            min_new_start,
            _add,
            has_large_setpoint_gap=large_gap,
            step_slots=step_slots,
        )
        if self.r_run == 0 and horizon_len >= 64 and len(anchors) >= 2:
            self._add_two_block(
                anchors,
                valleys,
                set(valleys),
                comfort_anchors,
                min_new_start,
                mean_tout,
                _add,
                is_high_load=high_load,
                has_large_setpoint_gap=large_gap,
            )
        return generated

    def refine(self, seed: ScheduleBlocks) -> list[ScheduleBlocks]:
        """Generates Stage-2 ±1 °C and ±1-quarter local neighbors."""
        horizon_len = len(self.ctx.slots)
        neighbors: list[ScheduleBlocks] = []
        for idx, blk in enumerate(seed):
            if blk.start_slot == 0 and blk.end_slot <= self.r_run:
                continue
            min_sup = self._min_sink_supply_temp_c(blk.start_slot, blk.end_slot)
            moves: list[tuple[int, int, int]] = []
            if min_sup is not None:
                for dt in (-1, 1):
                    cand_t = blk.t_sup_c + dt
                    if min_sup <= cand_t <= self.ctx.t_sup_max:
                        moves.append((blk.start_slot, blk.end_slot, cand_t))
            for ns, ne in (
                (blk.start_slot - 1, blk.end_slot),
                (blk.start_slot + 1, blk.end_slot),
                (blk.start_slot, blk.end_slot - 1),
                (blk.start_slot, blk.end_slot + 1),
            ):
                if 0 <= ns < ne <= horizon_len:
                    moves.append((ns, ne, blk.t_sup_c))
            for ns, ne, t_sup in moves:
                mutated = list(seed)
                mutated[idx] = HeatingBlock(ns, ne, t_sup)
                norm = self.normalize(mutated)
                if norm is not None:
                    neighbors.append(norm)
        return neighbors


def _resolve_context(
    twin: contracts.ThermalTwinProtocol,
    request: PlanRequest,
    precompiled: CompiledPlanContext | None,
) -> CompiledPlanContext:
    t_min = int(request.options.t_sup_min_c)
    t_max = max(t_min, int(request.options.t_sup_max_c))
    wk_flex_margin_c = request.options.zone_flex_margin_c(ZoneKey.WK)
    if (
        precompiled is not None
        and len(precompiled.slots) == len(request.horizon.slots)
        and precompiled.t0_utc == int(request.horizon.t0_utc)
        and precompiled.param_epoch == twin.param_epoch
        and precompiled.effective_mode is request.mode.effective_mode
        and precompiled.has_live_epex_prices
        == bool(request.horizon.has_live_epex_prices)
        and precompiled.t_sup_min == t_min
        and precompiled.t_sup_max == t_max
        and precompiled.wk_flex_margin_c == wk_flex_margin_c
    ):
        return precompiled
    return rollout_evaluator.compile_plan_context(twin, request)


def _build_empty_day_plan(
    request: PlanRequest, param_epoch: int, start_perf_s: float
) -> DayPlan:
    return DayPlan(
        created_ts_utc=int(request.horizon.t0_utc),
        mode=request.mode,
        param_epoch=param_epoch,
        hysteresis_kept_previous=False,
        candidates_evaluated=0,
        compute_time_ms=round((time.perf_counter() - start_perf_s) * 1000.0, 3),
        objective=ObjectiveBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        blocks=(),
        slots=(),
        has_live_epex_prices=bool(request.horizon.has_live_epex_prices),
    )


def _resolve_initial_timing_and_buffer(
    request: PlanRequest,
    context: CompiledPlanContext,
    blocked_slots: tuple[bool, ...],
    blocked_prefix_counts: tuple[int, ...],
) -> tuple[int, int, bool, float]:
    horizon_len = len(context.slots)
    r_run = max(0, min(horizon_len, int(request.remaining_min_run_slots)))
    if blocked_prefix_counts[r_run] > 0:
        r_run = next(i for i in range(r_run) if blocked_slots[i])
    wp_running = r_run > 0 or request.active_cv_t_sup_c is not None
    r_off = (
        0
        if wp_running
        else max(0, min(horizon_len, int(request.remaining_min_off_slots)))
    )
    if request.t_buf_top_cal_c is not None and math.isfinite(request.t_buf_top_cal_c):
        init_buf = float(request.t_buf_top_cal_c)
    elif request.active_cv_t_sup_c is not None:
        init_buf = float(request.active_cv_t_sup_c)
    else:
        init_buf = float(context.init_state.t_floor_c)
    return r_run, r_off, wp_running, init_buf


def _build_baseline_blocks(
    request: PlanRequest, context: CompiledPlanContext, r_run: int
) -> tuple[int, ScheduleBlocks]:
    raw_t = (
        int(request.active_cv_t_sup_c)
        if request.active_cv_t_sup_c is not None
        else math.ceil(context.init_state.t_floor_c + 3.0)
    )
    cur_t = max(context.t_sup_min, min(context.t_sup_max, raw_t))
    return cur_t, ((HeatingBlock(0, r_run, cur_t),) if r_run > 0 else ())


def _select_stage2_seeds(
    evaluated: dict[ScheduleBlocks, CandidateEval],
    r_run: int,
    *,
    is_boost_now: bool,
) -> list[CandidateEval]:
    ranked = sorted(evaluated.values(), key=lambda ev: ev.rank_key())
    seeds: list[CandidateEval] = []
    if is_boost_now:
        imm = next(
            (
                ev
                for ev in ranked
                if ev.valid and ev.blocks and ev.blocks[0].start_slot == 0
            ),
            None,
        )
        if imm is not None:
            seeds.append(imm)

    seen_blocks = {ev.blocks for ev in seeds}
    max_seeds = 3 if is_boost_now else 2
    for target_free in (None, 1, 2):
        for ev in ranked:
            if len(seeds) >= max_seeds:
                return seeds
            if ev.blocks in seen_blocks:
                continue
            free_cnt = sum(
                1 for b in ev.blocks if not (b.start_slot == 0 and b.end_slot <= r_run)
            )
            if target_free is None or free_cnt == target_free:
                seeds.append(ev)
                seen_blocks.add(ev.blocks)
                break
    return seeds


def _run_stage2_local_search(
    evaluated: dict[ScheduleBlocks, CandidateEval],
    generator: CandidateGenerator,
    eval_fn: Callable[[ScheduleBlocks], CandidateEval | None],
    r_run: int,
    *,
    is_boost_now: bool,
) -> None:
    for seed in _select_stage2_seeds(evaluated, r_run, is_boost_now=is_boost_now):
        for nbr in generator.refine(seed.blocks):
            eval_fn(nbr)

    cur_best = min(evaluated.values(), key=lambda ev: ev.rank_key())
    for _ in range(8):
        for nbr in generator.refine(cur_best.blocks):
            eval_fn(nbr)
        nxt_best = min(evaluated.values(), key=lambda ev: ev.rank_key())
        if nxt_best.blocks == cur_best.blocks:
            break
        cur_best = nxt_best


def _build_day_plan(
    request: PlanRequest,
    context: CompiledPlanContext,
    winner_eval: CandidateEval,
    candidates_evaluated: int,
    start_perf_s: float,
    *,
    kept_previous_plan: bool,
    is_feasible: bool,
    infeasible_reason: ReasonCode | None,
) -> DayPlan:
    plan_slots = winner_eval.plan_slots
    best_eff_ct: float | None = None
    best_start_utc: int | None = None
    for block in winner_eval.blocks:
        block_slots = plan_slots[block.start_slot : block.end_slot]
        if not block_slots:
            continue
        mean_eff = sum(s.eff_heat_ct_kwh for s in block_slots) / len(block_slots)
        if best_eff_ct is None or mean_eff < best_eff_ct - 1e-12:
            best_eff_ct = mean_eff
            best_start_utc = block_slots[0].ts_utc

    return DayPlan(
        created_ts_utc=context.t0_utc,
        mode=request.mode,
        param_epoch=context.param_epoch,
        hysteresis_kept_previous=kept_previous_plan,
        candidates_evaluated=candidates_evaluated,
        compute_time_ms=round((time.perf_counter() - start_perf_s) * 1000.0, 3),
        objective=dataclasses.replace(
            winner_eval.objective,
            feasible=is_feasible,
            infeasible_reason=infeasible_reason,
        ),
        blocks=winner_eval.blocks,
        slots=plan_slots,
        eff_heat_now_ct_kwh=plan_slots[0].eff_heat_ct_kwh if plan_slots else 0.0,
        best_block_eff_heat_ct_kwh=best_eff_ct,
        best_block_start_utc=best_start_utc,
        has_live_epex_prices=context.has_live_epex_prices,
    )


def _select_winner(
    evaluated: dict[ScheduleBlocks, CandidateEval],
    evaluator: RolloutEvaluator,
    *,
    is_boost_now: bool,
) -> tuple[CandidateEval, bool, ReasonCode | None, int]:
    valid_evals = [ev for ev in evaluated.values() if ev.valid]
    if valid_evals:
        imm = (
            [ev for ev in valid_evals if ev.blocks and ev.blocks[0].start_slot == 0]
            if is_boost_now
            else []
        )
        return min(imm or valid_evals, key=lambda ev: ev.rank_key()), True, None, 0

    idle_eval = evaluator.evaluate((), r_run_ov=0, check_sink_ov=False)
    best_fallback = min((*evaluated.values(), idle_eval), key=lambda ev: ev.rank_key())
    reason = (
        ReasonCode.SAFE_HOLD
        if any(not ev.upper_guardrails_ok for ev in evaluated.values())
        else ReasonCode.WAITING_FOR_SINK
    )
    return best_fallback, False, reason, 1


def _apply_hysteresis(
    best_eval: CandidateEval,
    prev_eval: CandidateEval | None,
    request: PlanRequest,
    context: CompiledPlanContext,
    *,
    is_feasible: bool,
    prev_plan_intact: bool,
    is_boost_now: bool,
) -> tuple[CandidateEval, bool]:
    prev_plan = request.previous_plan
    keep_prev = (
        not request.bypass_hysteresis
        and not is_boost_now
        and is_feasible
        and prev_plan is not None
        and prev_eval is not None
        and prev_plan_intact
        and prev_plan.param_epoch == context.param_epoch
        and prev_plan.mode.effective_mode is context.effective_mode
        and prev_plan.has_live_epex_prices == context.has_live_epex_prices
        # Bypass hysteresis when the horizon jumps >= 12 h (48 slots), e.g.
        # once day-ahead EPEX prices publish, so new slots are optimized freely.
        and (len(context.slots) - len(prev_plan.slots)) < 48
        and prev_eval.valid
        and prev_eval.objective.emergency_violation_deg_h <= 0.0
        and best_eval.objective.emergency_violation_deg_h <= 0.0
        and best_eval.objective.total_ct >= prev_eval.objective.total_ct - HYSTERESIS_CT
    )
    return (
        (prev_eval, True) if keep_prev and prev_eval is not None else (best_eval, False)
    )


def _extract_shifted_previous_blocks(
    previous_plan: DayPlan | None,
    forecast_slots: Sequence[ForecastSlot],
    blocked_slots: Sequence[bool],
) -> tuple[ScheduleBlocks | None, bool]:
    if previous_plan is None or not previous_plan.slots or not forecast_slots:
        return None, False
    ts_to_idx = {int(s.ts_utc): idx for idx, s in enumerate(forecast_slots)}
    slot_temps: list[int | None] = [None] * len(forecast_slots)
    matched = False
    overlapped = False
    for prev_slot in previous_plan.slots:
        idx = ts_to_idx.get(int(prev_slot.ts_utc))
        if idx is not None:
            matched = True
            if prev_slot.wp_active and prev_slot.t_sup_c is not None:
                overlapped = overlapped or blocked_slots[idx]
                slot_temps[idx] = int(prev_slot.t_sup_c)
    if not matched:
        return None, False

    shifted: list[HeatingBlock] = []
    for t_sup, grp in itertools.groupby(
        enumerate(slot_temps), key=lambda pair: pair[1]
    ):
        if t_sup is None:
            continue
        items = list(grp)
        if items:
            shifted.append(HeatingBlock(items[0][0], items[-1][0] + 1, t_sup))
    return tuple(shifted), overlapped


def plan_blocks(
    twin: contracts.ThermalTwinProtocol,
    request: PlanRequest,
    *,
    precompiled: CompiledPlanContext | None = None,
    enable_terminal_value: bool = True,
) -> DayPlan:
    """Computes the optimal feasible 15-min UTC `DayPlan` for zone `'wk'`."""
    start_perf_s = time.perf_counter()
    horizon_len = len(request.horizon.slots)
    if horizon_len == 0:
        return _build_empty_day_plan(request, twin.param_epoch, start_perf_s)

    context = _resolve_context(twin, request, precompiled)
    dhw_reserved = tuple(i in request.dhw_reserved_slots for i in range(horizon_len))
    raw_wk_blocked = request.wk_schedule.wk_heating_blocked
    blocked_slots = tuple(
        dhw_reserved[i]
        or (bool(raw_wk_blocked[i]) if i < len(raw_wk_blocked) else False)
        for i in range(horizon_len)
    )
    blocked_prefix = tuple(
        itertools.accumulate((int(b) for b in blocked_slots), initial=0)
    )
    r_run, r_off, wp_running, init_buf = _resolve_initial_timing_and_buffer(
        request, context, blocked_slots, blocked_prefix
    )

    effective_enable_v_term = bool(
        enable_terminal_value and request.wk_schedule.enable_terminal_value
    )
    base_evaluator = RolloutEvaluator(
        ctx=context,
        request=request,
        dhw=dhw_reserved,
        r_run=r_run,
        init_wp_run=wp_running,
        init_t_buf=init_buf,
        enable_v_term=effective_enable_v_term,
    )
    if context.effective_mode is SystemMode.ZOMER or request.mode.cooling_active:
        summer_eval = base_evaluator.evaluate(
            (), r_run_ov=0, check_sink_ov=False, record_slots=True, use_baseline=False
        )
        return _build_day_plan(
            request,
            context,
            summer_eval,
            1,
            start_perf_s,
            kept_previous_plan=False,
            is_feasible=True,
            infeasible_reason=None,
        )

    cur_ts, baseline_blocks = _build_baseline_blocks(request, context, r_run)
    if not baseline_blocks and not wp_running:
        baseline_eval, passive_prefixes = base_evaluator.evaluate_passive_baseline()
    else:
        baseline_eval = base_evaluator.evaluate(
            baseline_blocks, check_sink_ov=False, record_traj=True, use_baseline=False
        )
        passive_prefixes = None
    is_emergency = context.init_state.t_air_c < EMERGENCY_MIN_AIR_C or any(
        a < EMERGENCY_MIN_AIR_C for a in baseline_eval.trajectory.air
    )
    is_boost_now = (
        bool(request.wk_schedule.wk_boost_active)
        and context.init_state.t_air_c < request.wk_schedule.t_set_c[0]
        and r_off == 0
        and not blocked_slots[0]
    )
    evaluator = base_evaluator.with_baseline(
        baseline_eval,
        check_sink=not is_emergency,
        passive_cost_prefixes=passive_prefixes,
    )

    generator = CandidateGenerator(
        ctx=context,
        request=request,
        blocked=blocked_slots,
        prefix_blocked=blocked_prefix,
        r_run=r_run,
        r_off=r_off,
        cur_ts=cur_ts,
        min_blk=max(1, math.ceil(float(request.options.min_run_s) / _DT_PLAN_S)),
        min_gap=max(2, math.ceil(float(request.options.min_off_s) / _DT_PLAN_S)),
        base_ev=baseline_eval,
        emergency=is_emergency,
        boost_now=is_boost_now,
    )

    evaluated: dict[ScheduleBlocks, CandidateEval] = {baseline_blocks: baseline_eval}
    candidates_evaluated = 1
    has_valid = baseline_eval.valid

    def _evaluate(
        blocks: ScheduleBlocks, *, full: bool = False
    ) -> CandidateEval | None:
        nonlocal candidates_evaluated, has_valid
        cached = evaluated.get(blocks)
        if cached is not None:
            return cached
        candidates_evaluated += 1
        ev = (
            evaluator.evaluate_if_feasible(blocks)
            if has_valid and not full
            else evaluator.evaluate(blocks)
        )
        if ev is not None:
            evaluated[blocks] = ev
            has_valid = has_valid or ev.valid
        return ev

    prev_raw, prev_overlapped = _extract_shifted_previous_blocks(
        request.previous_plan, context.slots, blocked_slots
    )
    prev_eval: CandidateEval | None = None
    prev_intact = False
    if prev_raw is not None:
        prev_norm = generator.normalize(prev_raw)
        if prev_norm is not None:
            prev_intact = (not prev_overlapped) and (prev_norm == prev_raw)
            prev_eval = _evaluate(prev_norm, full=True)

    for candidate in generator.generate(set(evaluated)):
        _evaluate(candidate)

    _run_stage2_local_search(
        evaluated, generator, _evaluate, r_run, is_boost_now=is_boost_now
    )
    best_eval, is_feasible, infeasible_reason, extra_evals = _select_winner(
        evaluated, evaluator, is_boost_now=is_boost_now
    )
    winner_eval, kept_prev = _apply_hysteresis(
        best_eval,
        prev_eval,
        request,
        context,
        is_feasible=is_feasible,
        prev_plan_intact=prev_intact,
        is_boost_now=is_boost_now,
    )
    # Replay winner solely to record per-slot telemetry; feasibility is already
    # fixed above, so redundant sink-capacity checks are skipped here.
    final_eval = evaluator.evaluate(
        winner_eval.blocks,
        r_run_ov=(r_run if is_feasible else 0),
        check_sink_ov=False,
        record_slots=True,
    )
    return _build_day_plan(
        request,
        context,
        final_eval,
        candidates_evaluated + extra_evals,
        start_perf_s,
        kept_previous_plan=kept_prev,
        is_feasible=is_feasible,
        infeasible_reason=infeasible_reason,
    )
