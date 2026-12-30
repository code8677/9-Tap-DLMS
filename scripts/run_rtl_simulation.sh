#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p simulation/waveforms

if [ -d "/c/oss-cad-suite/bin" ]; then
  export PATH="/c/oss-cad-suite/bin:/c/oss-cad-suite/lib:$PATH"
fi

echo "=== Module TB: input_delay_line ==="
iverilog -g2005 -Wall -o simulation/waveforms/tb_delay_line.vvp rtl/input_delay_line.v testbench/tb_delay_line.v
vvp simulation/waveforms/tb_delay_line.vvp

echo "=== Module TB: mac_unit ==="
iverilog -g2005 -Wall -o simulation/waveforms/tb_mac_unit.vvp rtl/fixed_point_multiplier.v rtl/mac_unit.v testbench/tb_mac_unit.v
vvp simulation/waveforms/tb_mac_unit.vvp

echo "=== Module TB: error_calculator ==="
iverilog -g2005 -Wall -o simulation/waveforms/tb_error_calculator.vvp rtl/error_calculator.v testbench/tb_error_calculator.v
vvp simulation/waveforms/tb_error_calculator.vvp

echo "=== Module TB: coefficient_update ==="
iverilog -g2005 -Wall -o simulation/waveforms/tb_coefficient_update.vvp rtl/coefficient_update.v testbench/tb_coefficient_update.v
vvp simulation/waveforms/tb_coefficient_update.vvp
