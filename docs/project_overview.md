# Project Overview: 9-Tap Pipelined DLMS Adaptive Equalizer

## Objective
This project implements, verifies, and evaluates a complete industry-oriented **9-Tap Pipelined Delayed Least Mean Squares (DLMS) Adaptive Equalizer** spanning both:

- **DSP / Communication Systems:** multipath channel modeling, Inter-Symbol Interference (ISI) cancellation, AWGN analysis, LMS/DLMS convergence, stability bounds, MSE, and BER evaluation.
- **FPGA / Digital VLSI:** modular synthesizable Verilog RTL, explicit fixed-point arithmetic (Q3.13, extended 24-bit weight accumulator, Q3.21 24-bit, scaled Q1.15), pipelined 9-tap MAC, bit-exact Python-vs-RTL co-simulation, and open-source FPGA synthesis & static timing analysis.

## Problem Statement
Digital symbols $s(n) \in \{-1, +1\}$ (BPSK) transmitted through a multipath channel $h = [0.9, 0.5, 0.3, 0.1]$ experience severe ISI: the main cursor is `0.9` while worst-case destructive ISI totals `0.9`, yielding a **noiseless eye margin of `0.00`** (completely closed eye). Without equalization, BER stalls at a **~6.2% error floor** even at 25 dB SNR.

## End-to-End Methodology
1. **Phase 1:** Mathematical derivation, Wiener optimum, eigenvalue/stability analysis, and DLMS pipeline timing proof.
2. **Phase 2:** Floating-point Python DSP reference (`signal_generator.py`, `channel_model.py`, `awgn_channel.py`, `lms_equalizer.py`, `dlms_equalizer.py`, `performance_analysis.py`, `generate_plots.py`).
3. **Phase 3:** Bit-exact fixed-point Python model (`fixed_point_model.py`, `phase3_fixed_point_analysis.py`).
4. **Phase 4:** Modular synthesizable Verilog-2001 RTL blocks with standalone self-checking testbenches.
5. **Phase 5:** Full 9-tap integrated DLMS RTL (`dlms_equalizer_9tap.v`, `dlms_equalizer_top.v`) and 7-case Python-vs-RTL bit-exact verification.
6. **Phase 6:** Non-pipelined LMS (`D=0`) vs. pipelined DLMS (`D=6`, `D=8`) and 16-bit vs. 24-bit trade-offs.
7. **Phase 7:** Open-source FPGA synthesis (`yosys synth_xilinx`, `yosys synth_ecp5`) and routed timing (`nextpnr-ecp5`).
8. **Phase 8:** Final documentation, reproducible scripts, and interview-ready performance reports.
