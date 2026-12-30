#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
echo "=== Running Phase 2 & 3 pytest suites ==="
python -m pytest -v python/tests/

echo "=== Running Phase 2 floating-point DSP analysis ==="
python -m python.performance_analysis

echo "=== Generating Phase 2 plots (1..9) ==="
python -m python.generate_plots

echo "=== Running Phase 3 fixed-point analysis & plot 10 ==="
python -m python.phase3_fixed_point_analysis
