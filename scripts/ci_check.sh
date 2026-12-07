#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  if command -v python3 >/dev/null 2>&1 && python3 -c "import pydantic" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif [[ -x "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3" ]]; then
    PYTHON_BIN="/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"
  else
    PYTHON_BIN="python3"
  fi
fi

echo "==> [1/5] Running strict repository & config validation..."
"$PYTHON_BIN" scripts/validate_repo.py

echo "==> [2/5] Enforcing Hexagonal boundaries & Mermaid architecture diagrams..."
"$PYTHON_BIN" scripts/validate_architecture.py

echo "==> [3/5] Checking linters & typecheckers (ruff / mypy)..."
if command -v ruff >/dev/null 2>&1; then
  ruff check src tests scripts examples
  ruff format --check src tests scripts examples
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check src tests scripts examples
  uvx ruff format --check src tests scripts examples
else
  echo "    (ruff not installed locally; enforced in GitHub Actions CI)"
fi

if command -v mypy >/dev/null 2>&1; then
  mypy src/llm_gateway
elif command -v uvx >/dev/null 2>&1; then
  uvx mypy --python-executable "$PYTHON_BIN" src/llm_gateway
else
  echo "    (mypy not installed locally; enforced in GitHub Actions CI)"
fi

echo "==> [4/5] Running test suite..."
if "$PYTHON_BIN" -m pytest --version >/dev/null 2>&1; then
  if "$PYTHON_BIN" -c "import pytest_cov" >/dev/null 2>&1; then
    PYTHONPATH=src "$PYTHON_BIN" -m pytest -v --cov=llm_gateway --cov-report=term-missing
  else
    PYTHONPATH=src "$PYTHON_BIN" -m pytest -v
  fi
else
  PYTHONPATH=src "$PYTHON_BIN" -m unittest discover -s tests -v
fi

echo "==> [5/5] Running embedded usage smoke test..."
PYTHONPATH=src "$PYTHON_BIN" examples/embedded_usage.py >/dev/null

echo "ALL CI/CD CHECKS PASSED."
