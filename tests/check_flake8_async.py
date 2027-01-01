"""Cross-platform standalone opt-in runner for `flake8-async`."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ENABLED_CODES: str = "ASYNC102,ASYNC103,ASYNC121,ASYNC200,ASYNC231,ASYNC232"

_ASYNC200_BLOCKING_CALLS: tuple[str, ...] = (
    "*.replay_48h_from_columns->hass.async_add_executor_job",
    "replay_48h_from_columns->hass.async_add_executor_job",
    "*.compute_48h_replay->hass.async_add_executor_job",
    "compute_48h_replay->hass.async_add_executor_job",
    "*.from_state_dict->hass.async_add_executor_job",
    "*.compute_calibration_plan->hass.async_add_executor_job",
    "compute_calibration_plan->hass.async_add_executor_job",
    "*.compute_14d_evaluation_reports->hass.async_add_executor_job",
    "compute_14d_evaluation_reports->hass.async_add_executor_job",
    "*.refresh_14d_evaluation->hass.async_add_executor_job",
    "refresh_14d_evaluation->hass.async_add_executor_job",
    "*.run_calibration->hass.async_add_executor_job",
    "run_calibration->hass.async_add_executor_job",
    "*.run_planning_pipeline->hass.async_add_executor_job",
    "run_planning_pipeline->hass.async_add_executor_job",
    "*.SeasonalEpisodeBank.from_dict->hass.async_add_executor_job",
    "SeasonalEpisodeBank.from_dict->hass.async_add_executor_job",
    "*.export_csv_and_report->hass.async_add_executor_job",
    "export_csv_and_report->hass.async_add_executor_job",
    "*.export_engine_diagnostics->hass.async_add_executor_job",
    "export_engine_diagnostics->hass.async_add_executor_job",
    "sqlite3.connect->hass.async_add_executor_job",
    "*.TelemetryDatabase.open->hass.async_add_executor_job",
    "TelemetryDatabase.open->hass.async_add_executor_job",
    "*.database.append_row->hass.async_add_executor_job",
    "*.database.append_rows->hass.async_add_executor_job",
    "*.database.get_columns->hass.async_add_executor_job",
    "*.database.prune_old_rows->hass.async_add_executor_job",
    "*.append_row->hass.async_add_executor_job",
    "*.append_rows->hass.async_add_executor_job",
    "*.get_columns->hass.async_add_executor_job",
    "*.prune_old_rows->hass.async_add_executor_job",
)


def _discover_target_files(pkg_dir: Path) -> list[Path]:
    """Return sorted `.py` files under `pkg_dir`, excluding `domain/`."""
    return sorted(
        p
        for p in pkg_dir.rglob("*.py")
        if "domain" not in p.relative_to(pkg_dir).parts and "__pycache__" not in p.parts
    )


def main() -> int:
    """Run `flake8-async` on integration modules outside pure `domain/`."""
    repo_root = Path(__file__).resolve().parents[1]
    pkg_dir = repo_root / "custom_components" / "betonbatterij"
    targets = _discover_target_files(pkg_dir)
    if not targets:
        return 1

    cmd = [
        sys.executable,
        "-m",
        "flake8_async",
        "--asyncio",
        f"--enable={_ENABLED_CODES}",
        f"--async200-blocking-calls={','.join(_ASYNC200_BLOCKING_CALLS)}",
        *(str(path) for path in targets),
    ]
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
