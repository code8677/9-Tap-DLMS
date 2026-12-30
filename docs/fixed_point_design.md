# Fixed-Point Design Specification & Accuracy Results

## Bit-Width Decisions (Zero Silent Truncation)
Because `h = [0.9, 0.5, 0.3, 0.1]` yields `|x(n)|` peaking above `2.0` (with 20 dB AWGN) and optimal tap `w_4* ≈ +1.084`, **naive unscaled Q1.15 (`[-1, +1)`) overflows heavily**: `1,099` input saturations, `1,222` desired saturations, `1,900` weight saturations, degrading MSE to `-9.21 dB` (a `7.7 dB` loss!).

### Primary Hardware Configuration: `Q3.13_16b_extW24`
| Signal | Format | Bits | Signed Range / Resolution |
|---|---|---|---|
| `x(n)`, `d(n)`, `y(n)`, `e(n)` | Q3.13 | `16` | `[-4, +4)`, LSB `1.2207e-4` |
| `w_k(n)` (FIR tap input) | Q3.13 | `16` | `[-4, +4)`, LSB `1.2207e-4` |
| `mu` (step size) | Q1.15 | `16` | `[-1, +1)`, LSB `3.0518e-5` (`0.02 → 655`) |
| `w_k * x(n-k)` product | Q6.26 | `32` | Full precision |
| 9-tap MAC accumulator | Q10.26 | `36` | `4` guard bits (`ceil(log2(9))`) — overflow-proof |
| `d - y` intermediate | Q4.13 | `17` | Saturated to Q3.13 with overflow flag |
| `g = mu * e_del` | Q3.21 | `24` | Avoids early quantization loss |
| `dw_k = g * x_del_k` product | Q6.34 | `40` | Full precision, rounded to Q3.21 |
| `w_acc_k` weight accumulator | Q3.21 | `24` | Eliminates small-μ update deadzone (`8` extra frac bits) |

Rounding uses hardware-friendly **round-half-toward-+∞**: `(val + (1 << (shift - 1))) >>> shift`, matching Python and Verilog bit-for-bit.

## Measured Phase 3 Comparison (`D = 4`, `μ = 0.02`, `20 dB SNR`, 2500 samples)
Float64 DLMS (`D = 4`) steady-state MSE = **`-16.927 dB`** (Wiener `J_min = -17.086 dB`).

| Configuration | `y` RMSE vs Float | `y` Max Abs Err | `w` Max Abs Err | SS MSE (dB) | Overflows |
|---|---|---|---|---|---|
| `Q3.13_16b_direct` (round) | `9.47e-4` | `3.97e-3` | `5.71e-4` | `-16.929` | `0` |
| `Q3.13_16b_direct` (trunc) | `7.53e-3` | `3.37e-2` | `4.07e-3` | `-16.927` | `0` |
| **`Q3.13_16b_extW24` (round)** | **`1.44e-4`** | **`4.84e-4`** | **`7.88e-5`** | **`-16.928`** | **`0`** |
| `Q3.13_16b_extW24` (trunc) | `2.00e-4` | `9.87e-4` | `1.09e-4` | `-16.928` | `0` |
| `Q3.21_24b` (round) | `3.82e-6` | `1.57e-5` | `1.83e-6` | `-16.927` | `0` |
| `Q1.15_16b_scaled` (`x/4, d/8, μ×16`) | `3.35e-4` | `1.75e-3` | `2.49e-4` | `-16.927` | `0` |

Note on `Q1.15_16b_scaled`: scaling `x` by `0.25` attenuates the effective physical step size by `0.25^2 = 1/16`, so `mu` must be multiplied by `16` (`0.02 → 0.32`) for identical convergence speed.
Note on small step size (`μ = 0.005, D = 6, 20 dB SNR`): `Q3.13_16b_extW24` (`-17.0669 dB`) closely matches Float64 (`-17.0670 dB`), improving over `Q3.13_16b_direct` (`-17.0655 dB`) where smaller updates hit quantization rounding thresholds sooner.
