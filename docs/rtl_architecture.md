# RTL Architecture & Module Hierarchy

All RTL is written in synthesizable **Verilog-2001** (packed flat buses on ports, synchronous active-high `rst`, no floating-point arithmetic, zero inferred latches).

## Module List
| File | Role | Pipeline Stages |
|---|---|---|
| `rtl/input_delay_line.v` | 9-tap shift register (`tap 0 = x_in` comb pass-through, `taps 1..8` registered, shifts only when `in_valid=1`) | `0` |
| `rtl/fixed_point_multiplier.v` | Full-precision signed multiplier (`A_W + B_W` bits) with optional output register | `0` or `1` |
| `rtl/mac_unit.v` | 9 parallel multipliers + balanced adder tree (`4+4+1 -> 3 -> 1`), 36-bit accumulator, round + saturate + overflow | `0` (`comb`) or `3` (`m1=3`) |
| `rtl/error_calculator.v` | `(DATA_W+1)`-bit signed `d - y` with saturation and overflow flag | `0` (`comb`) or `1` (`m2=1`) |
| `rtl/coefficient_update.v` | Shared `g = round_sat(mu*e)`, 9 parallel `dw_k = round_sat(g*x_k)`, optional `EXTRA_DELAY` FIFO, 9 `W_ACC_W` weight accumulators with center-tap init & rounded output taps (1-bit extended before rounding bias to prevent `+max` wrap) | `0` or `2 + EXTRA_DELAY` |
| `rtl/dlms_controller.v` | Synchronizes `y_valid`, `e_valid`, `use_dd_at_y`, and `err_update_en` | Matches `m1, m2` |
| `rtl/dlms_equalizer_9tap.v` | Integrates all blocks plus `d_fifo` (depth 3) and `x_fifo` (depth 5) alignment registers | `L_out=0/3`, `D=0,1,6,8` |
| `rtl/dlms_equalizer_top.v` | Top-level wrapper adding hard-decision `s_hat_bit` and sticky `overflow_sticky` flag | Same as core |

## Supported Modes (Single Parameterized Codebase)
- `PIPELINED=0, EXTRA_DELAY=0`: Non-pipelined LMS (`L_out = 0`, `D = 0`).
- `PIPELINED=0, EXTRA_DELAY=1`: Basic delayed LMS (`L_out = 0`, `D = 1`).
- `PIPELINED=1, EXTRA_DELAY=0`: **Primary Pipelined DLMS** (`L_out = 3`, `D = 6`).
- `PIPELINED=1, EXTRA_DELAY=2`: Extended-delay Pipelined DLMS (`L_out = 3`, `D = 8`).

## Constant-Rate vs. Gapped Streaming
In the free-running pipelined architecture (`PIPELINED=1`), `in_valid` gaps pass through the alignment FIFOs with zero sample loss or corruption (verified by `d6_pipe_gap_stream`, 500/500 bit-exact against the cycle-accurate model). However, keeping the algorithmic adaptation delay constant in *sample indices* (`D = 6`) requires either continuous streaming (`in_valid = 1` every cycle) or gating the pipeline clock-enable with `in_valid`.
