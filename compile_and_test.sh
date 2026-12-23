#!/bin/bash
# compile_and_test.sh
# Compiles the Python extension and runs the test suite.

set -euo pipefail

echo "==> Building extensions..."
uv sync --locked
uv pip install -e . --no-deps

echo "==> Running pytests..."
uv run pytest tests/

echo "==> Build and verification complete!"
