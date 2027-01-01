"""Vulture exemptions for pytest hooks/fixtures and module dunders.

Contains ONLY pytest auto-discovered hooks, fixtures, and markers plus Python
package module dunders populated in `tests/_ha_stubs.py`. Never add `domain/`
symbols to this file; enforced by `tests/test_architectural_boundaries.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    _API: Any = None
    _ = (
        # Pytest hooks, fixtures, and markers
        _API.anyio_backend,
        _API._fail_on_asyncio_logger_warnings,
        _API._blockbuster_guard,
        _API._auto_shutdown_coordinators_async,
        _API.pytest_collection_modifyitems,
        _API.pytestmark,
        # Python module dunders set in tests/_ha_stubs.py
        _API.__path__,
        _API.__package__,
    )
