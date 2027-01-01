# Formatting, Linting, Type-Checking & Tests

Run these local verification checks before committing changes:

- **Markdown:** `python -m mdformat --wrap 80 <files>`
- **Python format:**
  `python -m ruff format custom_components tests local_ha_test/scripts` (check:
  `python -m ruff format --check custom_components tests local_ha_test/scripts`)
- **Python lint:**
  `python -m ruff check custom_components tests local_ha_test/scripts`
- **Async lint:** `python tests/check_flake8_async.py`
- **Type check:** `python -m mypy custom_components/betonbatterij`
- **Dead code:** `python -m vulture`
- **Import contracts:** `lint-imports` (add `--no-cache` if needed)
- **Unit tests:** `python -m pytest --timeout=60 --allow-hosts=127.0.0.1,::1`
  (CI runs with `PYTHONASYNCIODEBUG=1`; `pytest-randomly` shuffles order
  automatically)
- **Pre-commit hooks:** install once with `python -m pre_commit install`
  (config in `.pre-commit-config.yaml`)
