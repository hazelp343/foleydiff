#!/usr/bin/env bash
# Run the full local quality gate: lint, type-check, tests.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "== ruff =="
ruff check .

echo "== ruff format (check) =="
ruff format --check .

echo "== mypy =="
mypy

echo "== pytest =="
pytest --cov=foleydiff --cov-report=term-missing

echo "All checks passed."
