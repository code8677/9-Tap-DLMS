"""Bit-exact fixed-point DSP arithmetic and DLMS equalizer model.

Every integer arithmetic operation in this module mirrors the exact two's-complement
bit widths, rounding, right-shift, and saturation semantics implemented in Verilog RTL
(Phases 4–6). No silent truncation occurs anywhere in the datapath.

Supported configurations:
- Primary 16-bit datapath: signed Q3.13 (range [-4, +4), LSB = 2^-13 = 1.2207e-4)
- Optional 24-bit datapath: signed Q3.21 (range [-4, +4), LSB = 2^-21 = 4.7684e-7)
- Scaled Q1.15 baseline comparison: signed Q1.15 (range [-1, +1)) with explicit input/ref scaling
- Optional extended weight-accumulator precision (e.g. w_acc in Q3.21 driving Q3.13 FIR taps)
  to eliminate update deadzone (stalling) at small step sizes / low error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .signal_generator import build_desired_signal

RoundingMode = Literal["round_half_up", "truncate", "round_nearest_even"]


@dataclass(frozen=True)
class FixedPointConfig:
    """Explicit bit-width contract shared between Python reference and Verilog RTL."""

    name: str
    data_width: int = 16
    frac_bits: int = 13
    mu_width: int = 16
    mu_frac: int = 15
    num_taps: int = 9
    extra_weight_frac: int = 0
    g_width: int | None = None
    g_frac: int | None = None
    rounding: RoundingMode = "round_half_up"
    input_scale: float = 1.0
    desired_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.data_width < 4 or self.frac_bits < 1 or self.frac_bits >= self.data_width:
            raise ValueError("Invalid data_width/frac_bits")
        if self.mu_width < 4 or self.mu_frac < 1 or self.mu_frac >= self.mu_width:
            raise ValueError("Invalid mu_width/mu_frac")
        if self.extra_weight_frac < 0:
            raise ValueError("extra_weight_frac must be >= 0")

    @property
    def int_bits_signed(self) -> int:
        """Signed integer bits including the sign bit (e.g. Q3.13 -> 3)."""
        return self.data_width - self.frac_bits

    @property
    def scale(self) -> int:
        return 1 << self.frac_bits

    @property
    def data_min(self) -> int:
        return -(1 << (self.data_width - 1))

    @property
    def data_max(self) -> int:
        return (1 << (self.data_width - 1)) - 1

    @property
    def prod_width(self) -> int:
        return 2 * self.data_width

    @property
    def prod_frac(self) -> int:
        return 2 * self.frac_bits

    @property
    def guard_bits(self) -> int:
        return int(np.ceil(np.log2(self.num_taps)))

    @property
    def acc_width(self) -> int:
        return self.prod_width + self.guard_bits

    @property
    def err_width(self) -> int:
        return self.data_width + 1

    @property
    def eff_g_width(self) -> int:
        # Full precision for mu*e is data_width + mu_width; default trunc/round to data_width + 8
        # only if explicitly requested, else keep full mu_width + data_width - mu_frac margin.
        if self.g_width is not None:
            return self.g_width
        return self.data_width + self.extra_weight_frac

    @property
    def eff_g_frac(self) -> int:
        if self.g_frac is not None:
            return self.g_frac
        return self.frac_bits + self.extra_weight_frac

    @property
    def w_acc_width(self) -> int:
        return self.data_width + self.extra_weight_frac

    @property
    def w_acc_frac(self) -> int:
        return self.frac_bits + self.extra_weight_frac

    @property
    def w_acc_min(self) -> int:
        return -(1 << (self.w_acc_width - 1))

    @property
    def w_acc_max(self) -> int:
        return (1 << (self.w_acc_width - 1)) - 1


# Standard named configurations used throughout Phases 3–7.
CFG_Q3_13_DIRECT = FixedPointConfig(
    name="Q3.13_16b_direct",
    data_width=16,
    frac_bits=13,
    mu_width=16,
    mu_frac=15,
    extra_weight_frac=0,
)

CFG_Q3_13_EXT_ACC = FixedPointConfig(
    name="Q3.13_16b_extW24",
    data_width=16,
    frac_bits=13,
    mu_width=16,
    mu_frac=15,
    extra_weight_frac=8,
    g_width=24,
    g_frac=21,
)

CFG_Q3_21_24B = FixedPointConfig(
    name="Q3.21_24b",
    data_width=24,
    frac_bits=21,
    mu_width=24,
    mu_frac=23,
    extra_weight_frac=0,
)

# Scaled Q1.15 baseline: x scaled by 1/4 (fits |x| < 4.0) and d scaled by 1/8
# so optimal w4* = 1.11 * (1/8)/(1/4) = 0.555 fits strictly inside Q1.15 [-1, +1).
CFG_Q1_15_SCALED = FixedPointConfig(
    name="Q1.15_16b_scaled",
    data_width=16,
    frac_bits=15,
    mu_width=16,
    mu_frac=15,
    extra_weight_frac=0,
    input_scale=0.25,
    desired_scale=0.125,
)


@dataclass
class OverflowStats:
    """Counts of saturation events across each arithmetic boundary."""

    input_sat: int = 0
    desired_sat: int = 0
    mac_out_sat: int = 0
    error_sat: int = 0
    mu_err_sat: int = 0
    delta_w_sat: int = 0
    weight_sat: int = 0

    @property
    def total(self) -> int:
        return (
            self.input_sat
            + self.desired_sat
            + self.mac_out_sat
            + self.error_sat
            + self.mu_err_sat
            + self.delta_w_sat
            + self.weight_sat
        )


@dataclass
class FixedPointResult:
    """Complete bit-exact integer and real-scaled simulation trace."""

    config: FixedPointConfig
    x_q: np.ndarray
    d_q: np.ndarray
    mu_q: int
    y_q: np.ndarray
    e_q: np.ndarray
    w_history_q: np.ndarray
    w_acc_history_q: np.ndarray
    w_final_q: np.ndarray
    y_float: np.ndarray
    e_float: np.ndarray
    d_float: np.ndarray
    w_history_float: np.ndarray
    w_final_float: np.ndarray
    overflows: OverflowStats = field(default_factory=OverflowStats)
    update_applied: np.ndarray | None = None
    w_flushed_q: np.ndarray | None = None


def saturate_signed(val: int, width: int) -> tuple[int, bool]:
    """Clamp arbitrary-precision Python int to signed `width`-bit two's-complement range."""
    min_v = -(1 << (width - 1))
    max_v = (1 << (width - 1)) - 1
    if val < min_v:
        return min_v, True
    if val > max_v:
        return max_v, True
    return val, False


def round_right_shift(val: int, shift: int, mode: RoundingMode = "round_half_up") -> int:
    """Arithmetic right shift with explicit rounding (exact hardware match)."""
    if shift <= 0:
        return val << (-shift)
    if mode == "truncate":
        return val >> shift
    if mode == "round_half_up":
        return (val + (1 << (shift - 1))) >> shift
    if mode == "round_nearest_even":
        half = 1 << (shift - 1)
        mask = (1 << shift) - 1
        rem = val & mask
        base = val >> shift
        if rem > half:
            return base + 1
        if rem < half:
            return base
        return base + (base & 1)
    raise ValueError(f"Unsupported rounding mode: {mode}")


def float_to_fixed_scalar(
    value: float,
    width: int,
    frac_bits: int,
    rounding: RoundingMode = "round_half_up",
) -> tuple[int, bool]:
    """Quantize a real scalar to signed Q(width-frac_bits).frac_bits integer."""
    scaled = float(value) * float(1 << frac_bits)
    if rounding == "truncate":
        q = int(np.floor(scaled))
    elif rounding == "round_half_up":
        q = int(np.floor(scaled + 0.5))
    elif rounding == "round_nearest_even":
        q = int(np.rint(scaled))
    else:
        raise ValueError(f"Unsupported rounding mode: {rounding}")
    return saturate_signed(q, width)


def float_to_fixed_array(
    values: np.ndarray,
    width: int,
    frac_bits: int,
    rounding: RoundingMode = "round_half_up",
) -> tuple[np.ndarray, int]:
    """Quantize a 1-D real array to signed fixed-point Python ints (stored in int64)."""
    arr = np.asarray(values, dtype=np.float64)
    out = np.empty(arr.size, dtype=np.int64)
    sat_count = 0
    for i in range(arr.size):
        q, ovf = float_to_fixed_scalar(arr[i], width, frac_bits, rounding=rounding)
        out[i] = q
        if ovf:
            sat_count += 1
    return out, sat_count


def fixed_to_float(q_values: np.ndarray | int, frac_bits: int) -> np.ndarray | float:
    """Convert signed fixed-point integer(s) back to real float value(s)."""
    scale = float(1 << frac_bits)
    if isinstance(q_values, (int, np.integer)):
        return float(q_values) / scale
    return np.asarray(q_values, dtype=np.float64) / scale


def fx_mul_full(a_q: int, b_q: int) -> int:
    """Full-precision signed integer multiplication (no silent truncation)."""
    return int(a_q) * int(b_q)


def fx_mac_9tap(
    w_q: list[int] | np.ndarray,
    x_q: list[int] | np.ndarray,
    cfg: FixedPointConfig,
) -> tuple[int, int, bool]:
    """Exact N-tap fixed-point MAC returning (y_q, acc_full_q, output_overflow)."""
    acc = 0
    for k in range(cfg.num_taps):
        acc += fx_mul_full(int(w_q[k]), int(x_q[k]))
    # Guard bits guarantee acc fits strictly inside cfg.acc_width.
    acc_min = -(1 << (cfg.acc_width - 1))
    acc_max = (1 << (cfg.acc_width - 1)) - 1
    if acc < acc_min or acc > acc_max:
        raise OverflowError(f"Accumulator overflow: {acc} outside {cfg.acc_width}-bit signed range")
    shifted = round_right_shift(acc, cfg.frac_bits, mode=cfg.rounding)
    y_q, ovf = saturate_signed(shifted, cfg.data_width)
    return y_q, acc, ovf


def fx_error_calc(d_q: int, y_q: int, cfg: FixedPointConfig) -> tuple[int, bool]:
    """Compute e_q = sat(d_q - y_q) with explicit wider intermediate subtraction."""
    diff = int(d_q) - int(y_q)
    return saturate_signed(diff, cfg.data_width)


def fx_coeff_update_tap(
    w_acc_q: int,
    mu_q: int,
    e_del_q: int,
    x_del_q: int,
    cfg: FixedPointConfig,
) -> tuple[int, int, bool, bool, bool]:
    """Compute one tap update using exact bit-growth staging matching Verilog RTL.

    1. g_full = mu_q * e_del_q  (frac = mu_frac + frac_bits)
       -> round/shift to eff_g_frac, sat to eff_g_width -> g_q
    2. dw_full = g_q * x_del_q  (frac = eff_g_frac + frac_bits)
       -> round/shift to w_acc_frac, sat to w_acc_width -> dw_q
    3. w_next = sat(w_acc_q + dw_q, w_acc_width)
    """
    g_full = fx_mul_full(mu_q, e_del_q)
    g_shift = (cfg.mu_frac + cfg.frac_bits) - cfg.eff_g_frac
    g_shifted = round_right_shift(g_full, g_shift, mode=cfg.rounding)
    g_q, g_ovf = saturate_signed(g_shifted, cfg.eff_g_width)

    dw_full = fx_mul_full(g_q, x_del_q)
    dw_shift = (cfg.eff_g_frac + cfg.frac_bits) - cfg.w_acc_frac
    dw_shifted = round_right_shift(dw_full, dw_shift, mode=cfg.rounding)
    dw_q, dw_ovf = saturate_signed(dw_shifted, cfg.w_acc_width)

    w_next_q, w_ovf = saturate_signed(int(w_acc_q) + dw_q, cfg.w_acc_width)
    return w_next_q, g_q, g_ovf, dw_ovf, w_ovf


def run_fixed_point_dlms(
    x: np.ndarray,
    symbols: np.ndarray,
    mu: float = 0.02,
    delay: int = 4,
    training_delay: int = 4,
    cfg: FixedPointConfig = CFG_Q3_13_DIRECT,
    init_mode: Literal["center_tap", "zero"] = "center_tap",
    train_mask: np.ndarray | None = None,
) -> FixedPointResult:
    """Run bit-exact fixed-point DLMS (or LMS when delay=0) matching Verilog RTL."""
    if delay < 0:
        raise ValueError(f"delay must be non-negative, got {delay}")
    x_arr = np.asarray(x, dtype=np.float64)
    sym_arr = np.asarray(symbols, dtype=np.float64)
    if x_arr.size != sym_arr.size:
        raise ValueError("x and symbols must have equal length")

    n_samples = x_arr.size
    d_raw = build_desired_signal(sym_arr, training_delay)

    # Apply explicit configuration scaling (1.0 for Q3.13/Q3.21; <1.0 for scaled Q1.15).
    x_q, x_sat = float_to_fixed_array(
        x_arr * cfg.input_scale, cfg.data_width, cfg.frac_bits, rounding=cfg.rounding
    )
    d_q, d_sat = float_to_fixed_array(
        d_raw * cfg.desired_scale, cfg.data_width, cfg.frac_bits, rounding=cfg.rounding
    )
    mu_q, _ = float_to_fixed_scalar(mu, cfg.mu_width, cfg.mu_frac, rounding=cfg.rounding)

    if train_mask is None:
        mask = np.ones(n_samples, dtype=bool)
    else:
        mask = np.asarray(train_mask, dtype=bool)

    stats = OverflowStats(input_sat=x_sat, desired_sat=d_sat)

    # Initialize weight accumulator and FIR-visible weight taps.
    w_acc = [0] * cfg.num_taps
    if init_mode == "center_tap":
        init_val = cfg.desired_scale / cfg.input_scale
        w_init_q, _ = float_to_fixed_scalar(
            init_val, cfg.w_acc_width, cfg.w_acc_frac, rounding=cfg.rounding
        )
        w_acc[cfg.num_taps // 2] = w_init_q

    def _visible_weights(acc_vec: list[int]) -> list[int]:
        if cfg.extra_weight_frac == 0:
            return list(acc_vec)
        out_w: list[int] = []
        for val in acc_vec:
            s = round_right_shift(val, cfg.extra_weight_frac, mode=cfg.rounding)
            q, _ = saturate_signed(s, cfg.data_width)
            out_w.append(q)
        return out_w

    x_buf = [0] * cfg.num_taps
    x_hist_q = np.zeros((n_samples, cfg.num_taps), dtype=np.int64)
    y_q = np.zeros(n_samples, dtype=np.int64)
    e_q = np.zeros(n_samples, dtype=np.int64)
    e_valid = np.zeros(n_samples, dtype=bool)
    w_hist_q = np.zeros((n_samples, cfg.num_taps), dtype=np.int64)
    w_acc_hist_q = np.zeros((n_samples, cfg.num_taps), dtype=np.int64)
    update_applied = np.zeros(n_samples, dtype=bool)

    for n in range(n_samples):
        # 1. Shift delay line and record snapshot.
        x_buf = [int(x_q[n])] + x_buf[:-1]
        x_hist_q[n] = x_buf

        w_vis = _visible_weights(w_acc)
        w_hist_q[n] = w_vis
        w_acc_hist_q[n] = w_acc

        # 2. Exact fixed-point 9-tap MAC.
        y_n, _, mac_ovf = fx_mac_9tap(w_vis, x_buf, cfg)
        y_q[n] = y_n
        if mac_ovf:
            stats.mac_out_sat += 1

        # 3. Error calculation e(n) = d(n) - y(n).
        if n >= training_delay:
            e_n, err_ovf = fx_error_calc(int(d_q[n]), y_n, cfg)
            e_q[n] = e_n
            if err_ovf:
                stats.error_sat += 1
            if mask[n]:
                e_valid[n] = True

        # 4. Delayed weight update from src = n - D.
        src = n - delay
        if src >= 0 and e_valid[src]:
            e_src = int(e_q[src])
            # Compute g = mu * e_src once per sample (matches hardware shared multiplier).
            g_full = fx_mul_full(mu_q, e_src)
            g_shift = (cfg.mu_frac + cfg.frac_bits) - cfg.eff_g_frac
            g_shifted = round_right_shift(g_full, g_shift, mode=cfg.rounding)
            g_q, g_ovf = saturate_signed(g_shifted, cfg.eff_g_width)
            if g_ovf:
                stats.mu_err_sat += 1

            dw_shift = (cfg.eff_g_frac + cfg.frac_bits) - cfg.w_acc_frac
            for k in range(cfg.num_taps):
                dw_full = fx_mul_full(g_q, int(x_hist_q[src, k]))
                dw_shifted = round_right_shift(dw_full, dw_shift, mode=cfg.rounding)
                dw_q, dw_ovf = saturate_signed(dw_shifted, cfg.w_acc_width)
                if dw_ovf:
                    stats.delta_w_sat += 1
                w_next, w_ovf = saturate_signed(w_acc[k] + dw_q, cfg.w_acc_width)
                if w_ovf:
                    stats.weight_sat += 1
                w_acc[k] = w_next
            update_applied[n] = True

    w_final_q = np.array(_visible_weights(w_acc), dtype=np.int64)

    # Also compute post-flush weights after the remaining D in-flight updates drain
    # (matches hardware w_vec_out after flushing the pipeline at end of packet).
    w_acc_flush = list(w_acc)
    g_shift = (cfg.mu_frac + cfg.frac_bits) - cfg.eff_g_frac
    dw_shift = (cfg.eff_g_frac + cfg.frac_bits) - cfg.w_acc_frac
    for src in range(max(0, n_samples - delay), n_samples):
        if e_valid[src]:
            g_full = fx_mul_full(mu_q, int(e_q[src]))
            g_q, _ = saturate_signed(round_right_shift(g_full, g_shift, mode=cfg.rounding), cfg.eff_g_width)
            for k in range(cfg.num_taps):
                dw_full = fx_mul_full(g_q, int(x_hist_q[src, k]))
                dw_q, _ = saturate_signed(round_right_shift(dw_full, dw_shift, mode=cfg.rounding), cfg.w_acc_width)
                w_acc_flush[k], _ = saturate_signed(w_acc_flush[k] + dw_q, cfg.w_acc_width)
    w_flushed_q = np.array(_visible_weights(w_acc_flush), dtype=np.int64)

    # Convert back to unscaled physical units for apples-to-apples comparison with float.
    inv_d = 1.0 / cfg.desired_scale
    inv_w = cfg.input_scale / cfg.desired_scale
    return FixedPointResult(
        config=cfg,
        x_q=x_q,
        d_q=d_q,
        mu_q=mu_q,
        y_q=y_q,
        e_q=e_q,
        w_history_q=w_hist_q,
        w_acc_history_q=w_acc_hist_q,
        w_final_q=w_final_q,
        y_float=fixed_to_float(y_q, cfg.frac_bits) * inv_d,
        e_float=fixed_to_float(e_q, cfg.frac_bits) * inv_d,
        d_float=fixed_to_float(d_q, cfg.frac_bits) * inv_d,
        w_history_float=fixed_to_float(w_hist_q, cfg.frac_bits) * inv_w,
        w_final_float=fixed_to_float(w_final_q, cfg.frac_bits) * inv_w,
        overflows=stats,
        update_applied=update_applied,
        w_flushed_q=w_flushed_q,
    )
