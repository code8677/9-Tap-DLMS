# 9-Tap Pipelined DLMS Adaptive Equalizer

An end-to-end **DSP + FPGA/VLSI** project implementing, verifying, synthesizing, and benchmarking a **9-tap pipelined Delayed Least Mean Squares (DLMS) adaptive FIR equalizer** using Python fixed-point modeling and modular Verilog-2001 RTL.

---

## Key Highlights
- **DSP Reference:** Reproducible BPSK (and optional complex QPSK) signal generator, multipath channel (`h = [0.9, 0.5, 0.3, 0.1]`, noiseless eye margin **`0.00`**), AWGN channel, analytical Wiener solver, conventional LMS (`D = 0`), and canonical DLMS (`D >= 0`).
- **Fixed-Point Architecture:** Bit-exact `Q3.13` (`16-bit`), `Q3.13` + 24-bit `Q3.21` weight accumulator (`extW24`), `Q3.21` (`24-bit`), and scaled `Q1.15` comparison — explicit rounding, saturation, guard bits, and overflow counters (zero silent truncation).
- **Synthesizable Verilog-2001 RTL:** Modular 8-file architecture supporting non-pipelined LMS (`D = 0`), basic DLMS (`D = 1`), and pipelined DLMS (`L_out = 3`, `D = 6` / `D = 8`).
- **Bit-Exact Verification:** **12,500 / 12,500** outputs and **63 / 63** final tap weights match the Python fixed-point reference with **`0` LSB error** across 7 Icarus Verilog co-simulation cases (including `in_valid` bubble gaps).
- **Real FPGA Synthesis & Routed Timing:** Yosys 0.72 (`synth_xilinx -family xc7` & `synth_ecp5`) + `nextpnr-ecp5` (`LFE5U-85F-CABGA756-6`). Pipelining raises routed Fmax from **`14.27 MHz` (`70.08 ns`) → `59.77 MHz` (`16.73 ns`, `4.19×`)** (`67.13 MHz`, `4.70×` direct) at identical **`19` `DSP48E1`** utilization.

---

## Architecture Overview

```mermaid
flowchart LR
    X["x(n)"] --> TDL["9-Tap Input Delay Line"]
    D["d(n) = s(n-4)"] --> DAL["d FIFO (m1 = 3)"]
    TDL --> MAC["Pipelined 9-Tap MAC (m1 = 3)"]
    MAC --> Y["y(n - 3)"]
    Y --> SUB["Error Unit (m2 = 1)"]
    DAL --> SUB
    SUB --> E["e(n - 4)"]
    E --> MU["mu * e Reg (Stage 5)"]
    TDL --> XAL["x FIFO (5 cycles)"]
    MU --> GM["9 Gradient Mults (Stage 6)"]
    XAL --> GM
    GM --> WACC["9 Weight Accumulators (Q3.21)"]
    WACC -->|"Rounded Q3.13"| MAC
```

Canonical Long, Ling & Proakis (1989) formulation (`D = 0` is conventional LMS; `D = m1 + m2 + m3 = 6 + EXTRA_DELAY`):
```text
y(n)     = sum_{k=0..8} w_k(n) * x(n - k)
e(n)     = d(n) - y(n)
w_k(n+1) = w_k(n) + mu * e(n - D) * x(n - D - k)
```

---

## Verification & Benchmark Summary

| Metric | Result | Artifact |
|---|---|---|
| `pytest` (Phase 2 + Phase 3) | **12 / 12 PASS** | `python/tests/` |
| Standalone Verilog TBs (Icarus 14.0) | **4 / 4 PASS** (`102/102`, `9/9`, `10/10`, `4/4`) | `testbench/` |
| Python-vs-RTL co-simulation | **7 / 7 PASS**, **`0` LSB error**, **`0` overflows** | `results/accuracy/python_vs_rtl_verification.json` |
| BER @ 15 dB SNR (`200k` bits) | `8.12e-2` → **`6.00e-5`** (`>1,350×` drop) | `results/ber/ber_vs_snr.csv` |
| BER @ 20–25 dB SNR (`200k` bits) | `6.65e-2` / `6.21e-2` → **`0.0` (0 errors)** | `results/ber/ber_vs_snr.csv` |
| `Q3.13_extW24` vs. Float64 RMSE | **`1.44e-4`** (`0.0008 dB` SS MSE delta) | `results/accuracy/phase3_metrics.json` |
| `DLMS_D6_Q3.13_extW24` (Yosys `xc7`) | `1,201` LUT, `1,511` FF, **`19` DSP48E1**, `0` BRAM | `results/synthesis/synthesis_summary.json` |
| `DLMS_D6_Q3.13_extW24` (ECP5 PnR) | **`59.77 MHz` (`59.77 MSPS`)**, `16.73 ns` crit. path | `results/synthesis/synthesis_summary.json` |

---

## Result Plots

### Equalization & Closed-Eye Recovery (20 dB SNR)
![Equalized DLMS output](results/convergence/03_equalized_output.png)

### BER vs. SNR & 9-Tap Coefficient Evolution
![BER vs SNR](results/ber/07_ber_vs_snr.png)
![Coefficient Evolution](results/convergence/08_coefficient_evolution.png)

### Fixed-Point vs. Floating-Point Accuracy & FPGA Synthesis / Timing
![Fixed-Point Comparison](results/accuracy/10_fixed_vs_float_comparison.png)
![FPGA Resource and Timing](results/timing/11_fpga_resource_and_timing.png)

---

## Repository Structure
```text
dlms-adaptive-equalizer/
├── .github/workflows/ci.yml   # Automated pytest + Icarus Verilog CI
├── docs/                      # Math, LMS/DLMS theory, fixed-point, RTL & performance docs
├── python/                    # DSP reference, fixed-point model, verification & synthesis runners
│   └── tests/                 # Automated pytest suites (12/12 passing)
├── rtl/                       # 8 synthesizable Verilog-2001 modules
├── testbench/                 # 4 module TBs + 1 parameterized integration TB
├── simulation/                # Vector/output/waveform dirs (generated locally, gitignored)
├── scripts/                   # Reproducible bash runners
├── results/                   # Plots (1..11), JSON/CSV metrics & synthesis summary
├── requirements.txt           # Python dependencies
└── LICENSE                    # MIT License
```

---

## Quick Start

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Run Python tests, DSP sweeps, plots 1..9 & fixed-point plot 10
bash scripts/run_python.sh

# 3. Run standalone Verilog module testbenches (requires Icarus Verilog)
bash scripts/run_rtl_simulation.sh

# 4. Run 7-case Python-vs-RTL verification + Yosys/nextpnr-ecp5 synthesis & plot 11
bash scripts/run_verification.sh
```

View waveforms in GTKWave after running `python -m python.verification`:
```bash
gtkwave simulation/waveforms/d6_pipe_q3_13_extW24.vcd
```

---

## Documentation
- [Project Overview](docs/project_overview.md)
- [Phase 1 Mathematical Foundation](docs/phase1_mathematical_foundation.md)
- [LMS Theory](docs/lms_theory.md) | [DLMS Theory](docs/dlms_theory.md)
- [Adaptive Filter Architecture](docs/adaptive_filter_architecture.md)
- [Fixed-Point Design](docs/fixed_point_design.md)
- [RTL Architecture](docs/rtl_architecture.md)
- [Combined DSP & VLSI Performance Analysis](docs/performance_analysis.md)

---

## Limitations & Future Work
- **Toolchain disclosure:** Xilinx Vivado was not installed on the development machine, so `xc7` resource counts come from **Yosys 0.72 `synth_xilinx`**, routed Fmax/critical-path numbers come from **Lattice ECP5 (`nextpnr-ecp5`)**, and **FPGA power** is not estimated or measured.
- Verilator 5.055 `-Wall` notes 3 minor width-cast warnings on `CENTER_W_INIT` in `rtl/coefficient_update.v` lines 61–63 (zero functional impact).
- Next optimizations: narrow `G_W` from `24` to `18` bits to match native `DSP48E1`/`MULT18X18D` widths (`28 → 19` `MULT18X18D` on ECP5), add a clock-enable (`ce = in_valid`) stall mode for bursty AXI-Stream backpressure, and collect Vivado implementation + power reports when Vivado is available.

## License
Released under the [MIT License](LICENSE).
