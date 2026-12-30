# Combined DSP & VLSI Performance Analysis

All numbers in this document come directly from executed Python simulations, Icarus Verilog co-simulations, Yosys 0.72 synthesis, and `nextpnr-ecp5` place-and-route timing runs. No metrics are estimated or fabricated.

---

## 1. DSP Performance Summary (`h = [0.9, 0.5, 0.3, 0.1]`, `Δ = 4`, `20 dB SNR`)

- **Channel distortion:** `||h||² = 1.16`, `sum(|h|) = 1.80`, noiseless eye margin = **`0.00`** (closed eye).
- **Analytical Wiener MMSE floor (20 dB SNR):** `J_min = 0.01956` (**`-17.09 dB`**), `λ_min = 0.3829`, `λ_max = 3.0242`, `χ = 7.90`.

### 1.1 Convergence vs. Adaptation Delay (`μ = 0.02`, 30 trials, threshold `MSE ≤ 0.05` sustained 50 samples)
| Delay `D` | Exact Mean-Stability `μ_max` | Conv. Iter. | Steady-State MSE | SS MSE (dB) | Excess MSE |
|---|---|---|---|---|---|
| `0` (LMS) | `0.6613` | `125` | `0.02267` | `-16.45` | `0.00311` |
| `1` | `0.3307` | `125` | `0.02094` | `-16.79` | `0.00138` |
| `2` | `0.2044` | `125` | `0.02081` | `-16.82` | `0.00125` |
| `4` | `0.1148` | `125` | `0.02100` | `-16.78` | `0.00144` |
| `6` | `0.0797` | `125` | `0.02115` | `-16.75` | `0.00159` |
| `8` | `0.0610` | `125` | `0.02132` | `-16.71` | `0.00176` |

### 1.2 Step-Size Trade-Off (`DLMS D = 4`, 30 trials, `μ_max = 0.1148`)
- `μ = 0.005`: converged at `475` iter, SS MSE = `0.01972` (lowest noise, slowest)
- `μ = 0.01`: converged at `276` iter, SS MSE = `0.02003`
- `μ = 0.02`: converged at `125` iter, SS MSE = `0.02100` (balanced default)
- `μ = 0.05`: bursty spikes, converged at `737` iter, SS MSE = `0.08276`
- `μ = 0.08`: **unstable** in mean-square (diverged to `8.7e21` despite `< μ_max = 0.1148`)
- `μ = 0.15`: **unstable** (diverged to `3.7e133`)

### 1.3 BER vs. SNR (200,000 independent test bits/SNR, frozen converged weights)
| SNR (dB) | Un-equalized | LMS (`D=0`) | DLMS (`D=1`) | DLMS (`D=4`) | DLMS (`D=6`) | Ideal AWGN (no ISI) |
|---|---|---|---|---|---|---|
| `0` | `0.2339` | `0.2397` | `0.2434` | `0.2342` | `0.2394` | `0.1587` |
| `5` | `0.1501` | `0.0994` | `0.0976` | `0.1237` | `0.1148` | `0.0377` |
| `10` | `0.1026` | `0.0121` | `0.0121` | `0.0135` | `0.0125` | `7.83e-4` |
| `15` | `0.0812` | `4.50e-5` | `4.00e-5` | `6.00e-5` | `7.50e-5` | `9.36e-9` |
| `20` | `0.0665` | `0.0` | `0.0` | `0.0` | `0.0` | `7.62e-24` |
| `25` | `0.0621` | `0.0` | `0.0` | `0.0` | `0.0` | `4.80e-71` |

---

## 2. Python-vs-RTL Bit-Exact Verification (Icarus Verilog 14.0)

| Case Tag | Config | Pipelined | `L_out` | `D` | `y` Match | `e` Match | `w` Match | Max LSB Err | Status |
|---|---|---|---|---|---|---|---|---|---|
| `d0_lms_q3_13_extW24` | `Q3.13 + W24` | No | `0` | `0` | `2000/2000` | `2000/2000` | `9/9` | `0` | **PASS** |
| `d1_dlms_q3_13_extW24` | `Q3.13 + W24` | No | `0` | `1` | `2000/2000` | `2000/2000` | `9/9` | `0` | **PASS** |
| `d6_pipe_q3_13_extW24` | `Q3.13 + W24` | Yes | `3` | `6` | `2000/2000` | `2000/2000` | `9/9` | `0` | **PASS** |
| `d8_pipe_q3_13_extW24` | `Q3.13 + W24` | Yes | `3` | `8` | `2000/2000` | `2000/2000` | `9/9` | `0` | **PASS** |
| `d6_pipe_q3_13_direct` | `Q3.13 direct` | Yes | `3` | `6` | `2000/2000` | `2000/2000` | `9/9` | `0` | **PASS** |
| `d6_pipe_q3_21_24bit` | `Q3.21 24-bit` | Yes | `3` | `6` | `2000/2000` | `2000/2000` | `9/9` | `0` | **PASS** |
| `d6_pipe_gap_stream` | `Q3.13 + W24` (bubbles) | Yes | `3` | `6` clk | `500/500` | `500/500` | `9/9` | `0` | **PASS** |

Total verified: **`12,500 / 12,500` outputs**, **`12,500 / 12,500` errors**, **`63 / 63` final tap weights**, **`0` overflows**, **`0` LSB error**.

Standalone module testbenches: `tb_delay_line` (`102/102`), `tb_mac_unit` (`9/9`), `tb_error_calculator` (`10/10`), `tb_coefficient_update` (`4/4`) — all **PASS**.

---

## 3. FPGA Synthesis, Resource, Timing & Throughput Results

> **Toolchain transparency:** Xilinx Vivado was not installed on this machine. All resource and timing figures below are **real, reproducible open-source tool outputs**:
> - **Xilinx 7-series (`xc7`) synthesis:** Yosys 0.72 `synth_xilinx -family xc7`.
> - **Lattice ECP5 place-and-route & static timing (`LFE5U-85F-CABGA756-6`):** Yosys 0.72 `synth_ecp5` + `nextpnr-ecp5` (50 MHz target clock constraint).
> - **Power:** **Not reported** (no Vivado Power Analyzer or physical FPGA measurement available).

| Architecture | Mode | `L_out` | `D` | xc7 LUT | xc7 FF | DSP48E1 | CARRY4 | BRAM | ECP5 LUT4 | ECP5 FF | MULT18X18D | Routed Fmax (MHz) | Crit. Path (ns) | Sustained Throughput (MSPS) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `LMS_D0_Q3.13_extW24` | Non-pipe | `0` | `0` | `1,339` | `345` | `19` | `124` | `0` | `1,405` | `345` | `28` | `14.27` | `70.08` | `14.27` |
| `DLMS_D1_Q3.13_extW24` | Basic DLMS | `0` | `1` | `1,352` | `563` | `19` | `124` | `0` | `1,772` | `563` | `28` | `12.64` | `79.11` | `12.64` |
| `DLMS_D6_Q3.13_direct` | Pipelined | `3` | `6` | `834` | `1,359` | `19` | `79` | `0` | `817` | `1,647` | `19` | **`67.13`** | **`14.90`** | **`67.13`** |
| **`DLMS_D6_Q3.13_extW24`** | **Pipelined** | **`3`** | **`6`** | **`1,201`** | **`1,511`** | **`19`** | **`142`** | **`0`** | **`1,105`** | **`1,799`** | **`28`** | **`59.77`** | **`16.73`** | **`59.77`** |
| `DLMS_D8_Q3.13_extW24` | Pipelined | `3` | `8` | `1,201` | `1,947` | `19` | `142` | `0` | `1,105` | `2,235` | `28` | `57.69` | `17.33` | `57.69` |
| `DLMS_D6_Q3.21_24b` | Pipelined 24b | `3` | `6` | `1,237` | `2,176` | `38` | `183` | `0` | `1,892` | `2,455` | `76` | `45.68` | `21.89` | `45.68` |

### Key VLSI Trade-Offs Demonstrated
1. **Pipelining delivers `4.19×` speedup (`Q3.13_extW24`: `14.27 → 59.77 MHz`) and `4.70×` (`Q3.13_direct`: `14.27 → 67.13 MHz`) with the same `19` `DSP48E1` slices** (`9` FIR + `1` shared `μ·e` + `9` gradient).
2. **Misplaced registers do not help:** `DLMS_D1` (`12.64 MHz`) is *slower* than `LMS_D0` (`14.27 MHz`) because adding 1 register after the combinational update adds `+218` FFs without breaking the `MAC → sub → μ·e → g·x` critical path.
3. **Excess delay beyond the pipeline cutset costs area for zero speed:** `DLMS_D8` adds `+436` FFs vs. `D6` (`1,947` vs. `1,511`) while Fmax stays flat (`57.69` vs. `59.77 MHz`).
4. **16-bit (`Q3.13_extW24`) beats 24-bit (`Q3.21`) on FPGA efficiency:** 24-bit exceeds native `25×18` / `18×18` DSP widths, doubling `DSP48E1` (`19 → 38`), quadrupling ECP5 `MULT18X18D` (`19 → 76`), and dropping Fmax to `45.68 MHz`.
5. **Bottleneck identified for future optimization:** `nextpnr-ecp5` static timing reports the critical path of `Q3.13_extW24` runs from `g_reg` (24-bit) through cascaded `MULT18X18D` + rounding/saturation `CCU2C` carry chains into `dw_reg`. Constraining `G_W` to `18` bits (matching native `DSP48E1`/`MULT18X18D` width) and registering rounding/saturation separately can push Fmax higher.
