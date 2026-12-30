"""Unit tests verifying Phase 3 fixed-point arithmetic and quantization behavior."""

from __future__ import annotations

import numpy as np

from python.awgn_channel import add_awgn
from python.channel_model import DEFAULT_CHANNEL, apply_channel, channel_power
from python.dlms_equalizer import run_dlms_equalizer
from python.fixed_point_model import (
    CFG_Q1_15_SCALED,
    CFG_Q3_13_DIRECT,
    CFG_Q3_13_EXT_ACC,
    CFG_Q3_21_24B,
    float_to_fixed_scalar,
    fx_coeff_update_tap,
    fx_error_calc,
    fx_mac_9tap,
    round_right_shift,
    run_fixed_point_dlms,
    saturate_signed,
)
from python.signal_generator import generate_symbols


def test_saturation_and_rounding_exactness() -> None:
    assert saturate_signed(40000, 16) == (32767, True)
    assert saturate_signed(-40000, 16) == (-32768, True)
    assert saturate_signed(1234, 16) == (1234, False)

    # Round-half-toward-+inf matches Verilog (val + (1 << (s-1))) >>> s.
    assert round_right_shift(3, 1, "round_half_up") == 2
    assert round_right_shift(-1, 1, "round_half_up") == 0
    assert round_right_shift(-3, 1, "round_half_up") == -1
    assert round_right_shift(-1, 1, "truncate") == -1

    # Q3.13 encodes +1.0 as +8192 and -1.0 as -8192.
    assert float_to_fixed_scalar(1.0, 16, 13) == (8192, False)
    assert float_to_fixed_scalar(-1.0, 16, 13) == (-8192, False)
    assert float_to_fixed_scalar(4.0, 16, 13) == (32767, True)


def test_mac_error_and_update_primitives() -> None:
    # 9 taps all equal to +1.0 * +1.0 -> y = 9.0 -> saturates to Q3.13 max (32767).
    ones = [8192] * 9
    y_sat, acc, ovf = fx_mac_9tap(ones, ones, CFG_Q3_13_DIRECT)
    assert acc == 9 * 8192 * 8192
    assert y_sat == 32767 and ovf is True

    # Center-tap 1.0 * 0.9 = 0.9 exactly inside Q3.13.
    w = [0, 0, 0, 0, 8192, 0, 0, 0, 0]
    x = [0, 0, 0, 0, float_to_fixed_scalar(0.9, 16, 13)[0], 0, 0, 0, 0]
    y_q, _, ovf = fx_mac_9tap(w, x, CFG_Q3_13_DIRECT)
    assert not ovf
    assert abs(y_q / 8192.0 - 0.9) < 2e-4

    e_q, e_ovf = fx_error_calc(8192, y_q, CFG_Q3_13_DIRECT)
    assert not e_ovf
    assert abs(e_q / 8192.0 - 0.1) < 2e-4

    # Error overflow detection on large opposite-sign operands.
    e_sat, e_sat_ovf = fx_error_calc(32767, -32768, CFG_Q3_13_DIRECT)
    assert e_sat == 32767 and e_sat_ovf is True

    # One-tap update sanity: positive e, positive x increases weight.
    mu_q, _ = float_to_fixed_scalar(0.1, 16, 15)
    w_next, g_q, g_ovf, dw_ovf, w_ovf = fx_coeff_update_tap(
        w_acc_q=8192 << 8, mu_q=mu_q, e_del_q=e_q, x_del_q=x[4], cfg=CFG_Q3_13_EXT_ACC
    )
    assert not (g_ovf or dw_ovf or w_ovf)
    assert g_q > 0
    assert w_next > (8192 << 8)


def test_fixed_point_tracks_float_with_zero_overflow() -> None:
    _, syms = generate_symbols(2000, modulation="bpsk", seed=42)
    x_noisy, _, _ = add_awgn(
        apply_channel(syms, DEFAULT_CHANNEL),
        snr_db=20.0,
        seed=101,
        signal_power=channel_power(DEFAULT_CHANNEL),
    )
    flt = run_dlms_equalizer(x_noisy, syms, mu=0.02, delay=4, num_taps=9, training_delay=4)

    fx_ext = run_fixed_point_dlms(
        x_noisy, syms, mu=0.02, delay=4, training_delay=4, cfg=CFG_Q3_13_EXT_ACC
    )
    fx_24 = run_fixed_point_dlms(
        x_noisy, syms, mu=0.02, delay=4, training_delay=4, cfg=CFG_Q3_21_24B
    )
    # Compensate step size for input_scale=0.25 so effective physical mu matches 0.02.
    fx_q15 = run_fixed_point_dlms(
        x_noisy, syms, mu=0.02 / (CFG_Q1_15_SCALED.input_scale**2), delay=4, training_delay=4, cfg=CFG_Q1_15_SCALED
    )

    assert fx_ext.overflows.total == 0
    assert fx_24.overflows.total == 0
    assert fx_q15.overflows.total == 0

    assert np.max(np.abs(fx_ext.y_float - flt.y)) < 1e-2
    assert np.max(np.abs(fx_24.y_float - flt.y)) < 1e-4
    assert np.max(np.abs(fx_q15.y_float - flt.y)) < 5e-2
    assert np.mean(fx_ext.e_float[-500:] ** 2) < 0.03
    assert np.mean(fx_24.e_float[-500:] ** 2) < 0.03


def test_extended_weight_accumulator_beats_direct_at_small_mu() -> None:
    _, syms = generate_symbols(2500, modulation="bpsk", seed=42)
    x_noisy, _, _ = add_awgn(
        apply_channel(syms, DEFAULT_CHANNEL),
        snr_db=20.0,
        seed=101,
        signal_power=channel_power(DEFAULT_CHANNEL),
    )
    fx_direct = run_fixed_point_dlms(
        x_noisy, syms, mu=0.005, delay=6, training_delay=4, cfg=CFG_Q3_13_DIRECT
    )
    fx_ext = run_fixed_point_dlms(
        x_noisy, syms, mu=0.005, delay=6, training_delay=4, cfg=CFG_Q3_13_EXT_ACC
    )
    mse_direct = float(np.mean(fx_direct.e_float[-500:] ** 2))
    mse_ext = float(np.mean(fx_ext.e_float[-500:] ** 2))
    assert mse_ext < mse_direct
