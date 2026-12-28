#!/bin/sh
# Lint, then run the page tests and the module tests at the same time. Fails if any part fails.
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-.venv/bin/python}"
"$PY" -m ruff check . --output-format concise || exit 1
LOG=$(mktemp)
"$PY" -m pytest -q -p no:cacheprovider tests/test_app.py > "$LOG" 2>&1 &
app=$!
"$PY" -m pytest -q -p no:cacheprovider --ignore tests/test_app.py
failed=$?
wait "$app" || failed=1
cat "$LOG"
rm "$LOG"
exit $failed
