"""Pytest bootstrap installing offline Home Assistant stubs before collection.

Calls `install_ha_stubs_if_missing()` at module import time so production code
in `custom_components/betonbatterij/` can import `homeassistant.*` directly
without silent `except ImportError` fallbacks, while real Home Assistant Core
environments (e.g. Docker E2E) are never stubbed.
"""

from __future__ import annotations

from tests._ha_stubs import install_ha_stubs_if_missing

install_ha_stubs_if_missing()
