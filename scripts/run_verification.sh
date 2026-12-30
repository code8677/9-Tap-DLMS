#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if [ -d "/c/oss-cad-suite/bin" ]; then
  export PATH="/c/oss-cad-suite/bin:/c/oss-cad-suite/lib:$PATH"
fi

echo "=== Running 7-case Python-vs-RTL bit-exact co-simulation ==="
python -m python.verification

echo "=== Running Yosys + nextpnr-ecp5 synthesis & timing analysis ==="
python -m python.run_synthesis
