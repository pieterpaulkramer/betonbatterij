---
name: calibration-debugging
description: >-
  Reproduce and diagnose BetonBatterij digital-twin calibration rejections,
  holdout regime vetoes, parameter bound hits, and SeasonalEpisodeBank or LTS
  data issues offline using live telemetry snapshots from
  `betonbatterij.get_telemetry_snapshot`. Activate when a calibration is
  rejected or degrades holdout metrics, when investigating why thermal (`wk`,
  `kantoor`), `K_hx`, or `COP` parameters moved unexpectedly, or when validating
  calibration fixes against real telemetry before committing.
---

# Calibration Debugging Runbook

Debug `betonbatterij` calibration runs locally in seconds by fetching a
compressed telemetry snapshot from Home Assistant and running the pure-Python
domain engine offline.

## Privacy & Workspace Guardrails (Non-Negotiable)

1. **Never write snapshots or decoded telemetry into the repository.** Keep
   cached snapshot outputs and ad-hoc analysis scripts strictly inside your
   conversation scratch directory (`<appDataDir>/brain/<id>/scratch/`).
2. **Keep tracked files PII-free.** Never copy real entity IDs, coordinates,
   site-specific dates, flow rates, schedules, or house parameter readings into
   tracked code, tests, docs, or commit messages. Use synthetic fixtures in
   `tests/`.
3. **Run offline Python sandboxed.** `custom_components/betonbatterij/domain/`
   has zero external dependencies (`requirements: []`). Run all local analysis
   and `python -m pytest` commands inside the standard sandbox
   (`BypassSandbox: false`).

---

## Step 1: Fetch a Telemetry Snapshot via Home Assistant MCP

Call the read-only Home Assistant service
`betonbatterij.get_telemetry_snapshot` through the `HomeAssistant` MCP server
(via `ha_call_write_tool` -> `ha_call_service`, sequentially — never in
parallel with other HA MCP proxy calls):

```json
{
  "name": "ha_call_service",
  "arguments": {
    "domain": "betonbatterij",
    "service": "get_telemetry_snapshot",
    "data": {
      "include_lts": true,
      "include_episode_bank": true
    },
    "return_response": true
  }
}
```

- Pass `"days": <1..90>` only when you intentionally want a shorter tail; omit
  `days` to export the full 90-day telemetry history for exact calibration
  reproduction.
- Full snapshots are several megabytes, so the host typically saves the raw
  JSON tool output to `.system_generated/steps/<step_id>/output.txt`. Reuse
  that cached file path across all subsequent offline runs instead of
  re-fetching from Home Assistant.

### Snapshot Payload Format (`schema_version: 1`)

Top-level keys under `service_response`:

- `schema_version`, `integration_version`, `captured_at_utc`, `filters`
- `ringbuffer`: `encoding: "columnar_le_u32_f32_gzip_b64"`, `row_count`,
  `int_columns` (`uint32` little-endian), `float_columns` (`float32`
  little-endian), `crc32` (of compressed gzip bytes), `data_gzip_b64`
- `flow_rates_l_min`: active manifold rotameter flow rates
- `engine_state`: serialized `DigitalTwinEngine` state (active parameters,
  `hydraulics` with `flow_rates_l_min`/`k_hx_by_group_w_k`/`buffer_offsets`,
  posterior memory, calibration history)
- `episode_bank`: `encoding: "json_gzip_b64"`, `crc32` (of compressed gzip
  bytes), `data_gzip_b64` (encodes a valid empty
  `SeasonalEpisodeBank().to_dict()` as `json_gzip_b64` on fresh install when
  `include_episode_bank: true`; `null` when `include_episode_bank: false`,
  which skips loading `episode_store`)

---

## Step 2: Reproduce Calibration Locally

Run the bundled diagnostic helper
[diagnose_calibration.py](./scripts/diagnose_calibration.py) against the cached
snapshot file (`BypassSandbox: false`):

```powershell
python .agents/skills/calibration-debugging/scripts/diagnose_calibration.py --snapshot <path-to-output.txt>
```

The CLI uses exclusively public `custom_components.betonbatterij.domain` APIs:

- Verifies compressed `crc32` integrity and decodes `ringbuffer` and
  `episode_bank`.
- Reports LTS vs. raw row counts, `compute_train_holdout_split(...)`,
  `SeasonalEpisodeBank` bucket counts before/after `from_dict()`, and raw-tail
  column coverage.
- Reconstructs `DigitalTwinEngine` from `engine_state` via `build_engine`
  (without embedding `episode_bank` inside `DigitalTwinEngine`), decodes
  `episode_bank` via `domain.calibration.episode_bank.SeasonalEpisodeBank`, runs
  `domain.calibration.pipeline.run_calibration`, and prints old vs. candidate
  parameters, candidate box-bound hits, and the full per-regime holdout table
  (`overall_6h`, `night_cooling`, `heating_and_coast`, `sunny_afternoon`,
  `airco_heating_1h`).

For deeper follow-up checks (window dumps, 1D sweeps, or counterfactuals), write
a short disposable script in your scratch directory that imports
`load_snapshot` and `build_engine` directly from `diagnose_calibration.py`
(alongside `episode_bank`, `pipeline`, and `preprocessing` from
`custom_components.betonbatterij.domain.calibration`) rather than duplicating
binary decoding logic.

> **Tip:** Always inspect `outcome.params_candidate` against
> `domain.twin.priors.PARAM_BOUNDS_WK` / `domain.twin.priors.PARAM_BOUNDS_KT`
> directly. `outcome.bound_warnings` is computed on `params_applied`
> (`params_old` when rejected), so candidate wall-hits will not appear in
> `bound_warnings` on a rejected run.

---

## Step 3: Systematic Root-Cause Triage Checklist

Work top-down so data artifacts are eliminated before tuning math or gates:

1. **LTS Backfill & `SeasonalEpisodeBank` Contamination**
   - Compare `FLAG_LTS_BACKFILL` counts against
     `domain.calibration.preprocessing.detect_lts_and_missing_prim_rows(columns)`
     — legacy backfill rows may lack `FLAG_LTS_BACKFILL`.
   - Verify `domain.calibration.preprocessing.compute_train_holdout_split(columns, is_lts_row=is_lts)`
     has sufficient raw (non-LTS) days in both train and holdout.
   - Check whether saved `episode_bank` buckets contain stale LTS episodes
     that get purged on reload or still leak into `solar`/`night` training.
2. **Exogenous Sensor Coverage & Train/Holdout Regime Shifts**
   - Review the raw-tail coverage table for `u_pump_sec`, zone `u_eff_*`,
     `p_prim_th_w`, `f_comp_hz`, `p_el_ac_kt_w`, `p_desk_kt_w`, `pir_occ_kt`,
     `screen_*_pos`, `t_bg_sup_c`/`t_bg_ret_c`, and `t_floor_surf_meas_wk_c`.
   - Look for step-changes near `train_end` (e.g., an occupancy sensor stuck
     at `1.0` and zeroed by `sanitize_stuck_pir` during train, then replaced
     with a working sensor or schedule during holdout; or an unmapped `NaN`
     internal-gain plug). Missing daytime internal gains during training are
     typically absorbed into `a_sol_m2` and then double-counted in holdout.
3. **Mixed-Excitation Training Windows & LM Cost Imbalance**
   - In a scratch script, inspect
     `domain.calibration.episode_bank.extract_clean_regime_windows` and
     `episode_bank` episodes to verify each regime isolates its target physics.
     In particular, check whether `"solar"` windows contain heavy active floor
     heating (`e_fh_wh`), which double-counts heating runs in both `heat` and
     `solar` and distorts `a_sol_m2`, `c_floor_wh_k`, and `r_fh_k_kw`.
   - Compare per-regime residuals and prior penalties (matching the exact
     `huber_delta` and `fit_param_names` in
     `domain/calibration/zone_calibration.py`) between `params_old`,
     `params_candidate`, and physical alternatives.
4. **Holdout Veto Anatomy & Error Cancellation**
   - When a sub-regime vetoes calibration, inspect the individual holdout
     rollout windows in a scratch script and count **distinct calendar days**,
     not just `n_windows` (30-minute striding generates ~8 overlapping windows
     from a single afternoon).
   - Check whether `sunny_afternoon` holdout windows actually end after sunset
     or contain active floor heating.
   - Compare the bias shift (`bias_new - bias_old`) in the vetoing regime
     against `heating_and_coast`. A matching negative shift often reveals
     **accidental error cancellation** in `params_old` (old heating overshoot
     cancelling an unmodeled afternoon offset) rather than a real physics
     regression.
5. **Counterfactual Verification Before Editing Code**
   - Test candidate fixes with short in-memory counterfactual scripts in the
     scratch directory against the cached snapshot before modifying workspace
     source files. Verify both `wk` and `kantoor` (plus `K_hx` and `COP`)
     improve or stay stable without introducing bound pathologies.

---

## Step 4: Validate Production Fixes

After implementing a confirmed fix in `custom_components/betonbatterij/`:

1. Re-run `diagnose_calibration.py --snapshot <cached-snapshot>` to confirm the
   fix resolves the rejection on real telemetry.
2. Add focused **synthetic** regression tests in `tests/` (never embed real
   snapshot telemetry in tests).
3. Run the standard offline checks (`BypassSandbox: false`):
   - `python -m ruff format --check custom_components tests local_ha_test/scripts`
   - `python -m ruff check custom_components tests local_ha_test/scripts`
   - `python -m mypy custom_components/betonbatterij`
   - `python -m pytest`
