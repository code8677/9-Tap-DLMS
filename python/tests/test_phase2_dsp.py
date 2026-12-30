"""Automated unit and numerical verification tests for Phase 2 DSP modules."""

from __future__ import annotations

import numpy as np
import pytest

from python.awgn_channel import add_awgn
from python.channel_model import (
    DEFAULT_CHANNEL,
    NON_MIN_PHASE_CHANNEL,
    apply_channel,
    channel_power,
    channel_roots,
    dlms_mean_stability_limit,
    eye_margin_noiseless,
    wiener_solution,
)
from python.dlms_equalizer import run_dlms_equalizer
from python.lms_equalizer import apply_frozen_equalizer, run_lms_equalizer
from python.performance_analysis import (
    compute_ber,
    compute_mse,
    ideal_bpsk_ber_real_snr,
    run_qpsk_verification,
)
from python.signal_generator import (
    demodulate_bpsk,
    demodulate_qpsk,
    generate_frame,
    generate_symbols,
)


def test_signal_generator_reproducible_and_unit_energy() -> None:
    b1, s1 = generate_symbols(1024, modulation="bpsk", seed=7)
    b2, s2 = generate_symbols(1024, modulation="bpsk", seed=7)
    np.testing.assert_array_equal(b1, b2)
    np.testing.assert_array_equal(s1, s2)
    assert set(np.unique(s1)).issubset({-1.0, 1.0})

    qb, qs = generate_symbols(512, modulation="qpsk", seed=9)
    assert qb.size == 1024
    np.testing.assert_allclose(np.abs(qs), 1.0, atol=1e-12)
    np.testing.assert_array_equal(demodulate_qpsk(qs), qb)

    frame = generate_frame(300, 700, modulation="bpsk", seed=11)
    assert frame.symbols.size == 1000
    assert int(np.sum(frame.train_mask)) == 300
    assert np.all(frame.train_mask[:300]) and not np.any(frame.train_mask[300:])


def test_channel_model_phase1_properties() -> None:
    assert np.isclose(channel_power(DEFAULT_CHANNEL), 1.16, atol=1e-12)
    assert np.isclose(eye_margin_noiseless(DEFAULT_CHANNEL), 0.0, atol=1e-12)
    assert np.all(np.abs(channel_roots(DEFAULT_CHANNEL)) < 1.0)

    # Worst-case destructive ISI closes the eye completely with zero noise.
    wc_syms = np.array([-1.0, -1.0, -1.0, 1.0])
    x_wc = apply_channel(wc_syms, DEFAULT_CHANNEL)
    assert np.isclose(x_wc[3], 0.0, atol=1e-12)

    w_opt, j_min, r_mat = wiener_solution(DEFAULT_CHANNEL, num_taps=9, training_delay=4)
    evals = np.linalg.eigvalsh(r_mat)
    assert np.isclose(np.trace(r_mat), 10.44, atol=1e-12)
    assert np.isclose(evals[-1], 3.012602, atol=1e-5)
    assert np.isclose(j_min, 0.001228, atol=1e-5)
    assert np.isclose(w_opt[4], 1.1096, atol=1e-3)
    assert np.isclose(dlms_mean_stability_limit(evals[-1], 0), 0.663878, atol=1e-4)
    assert np.isclose(dlms_mean_stability_limit(evals[-1], 4), 0.11528, atol=1e-4)


def test_awgn_empirical_snr_real_and_complex() -> None:
    _, syms = generate_symbols(100_000, modulation="bpsk", seed=5)
    x_clean = apply_channel(syms, DEFAULT_CHANNEL)
    sig_pwr = channel_power(DEFAULT_CHANNEL)
    x_noisy, noise, nvar = add_awgn(x_clean, snr_db=10.0, seed=6, signal_power=sig_pwr)
    np.testing.assert_allclose(x_noisy - x_clean, noise)
    emp_snr_db = 10.0 * np.log10(sig_pwr / np.mean(noise**2))
    assert np.isclose(emp_snr_db, 10.0, atol=0.1)
    assert np.isclose(nvar, 0.116, atol=1e-12)

    _, qsyms = generate_symbols(50_000, modulation="qpsk", seed=15)
    _, qnoise, qnvar = add_awgn(qsyms, snr_db=15.0, seed=16, signal_power=1.0)
    emp_qsnr_db = 10.0 * np.log10(1.0 / np.mean(np.abs(qnoise) ** 2))
    assert np.isclose(emp_qsnr_db, 15.0, atol=0.12)
    assert np.isclose(qnvar, 10 ** (-1.5), atol=1e-12)


def test_dlms_d0_matches_lms_exactly() -> None:
    _, syms = generate_symbols(500, modulation="bpsk", seed=21)
    x, _, _ = add_awgn(apply_channel(syms), snr_db=15.0, seed=22)

    res_lms = run_lms_equalizer(x, syms, mu=0.02, num_taps=9, training_delay=4)
    res_dlms0 = run_dlms_equalizer(x, syms, mu=0.02, delay=0, num_taps=9, training_delay=4)

    np.testing.assert_allclose(res_dlms0.y, res_lms.y, atol=1e-14)
    np.testing.assert_allclose(res_dlms0.e, res_lms.e, atol=1e-14)
    np.testing.assert_allclose(res_dlms0.w_history, res_lms.w_history, atol=1e-14)
    np.testing.assert_allclose(res_dlms0.w_final, res_lms.w_final, atol=1e-14)


def test_dlms_matches_phase1_hand_trace() -> None:
    """Reproduce exact verified Table 8.3 numbers from Phase 1."""
    s = np.array([1, -1, 1, 1, -1, -1, 1, -1, 1, 1, -1, 1], dtype=np.float64)
    x = apply_channel(s, DEFAULT_CHANNEL)

    r0 = run_dlms_equalizer(x, s, mu=0.1, delay=0, num_taps=9, training_delay=4)
    r1 = run_dlms_equalizer(x, s, mu=0.1, delay=1, num_taps=9, training_delay=4)
    r2 = run_dlms_equalizer(x, s, mu=0.1, delay=2, num_taps=9, training_delay=4)

    assert np.isclose(r0.y[4], 0.9000, atol=1e-4)
    assert np.isclose(r0.e[4], 0.1000, atol=1e-4)
    assert np.isclose(r0.w_history[5, 4], 1.0090, atol=1e-4)
    assert np.isclose(r0.y[5], -0.3984, atol=1e-4)
    assert np.isclose(r0.e[5], -0.6016, atol=1e-4)
    assert np.isclose(r0.w_history[6, 4], 1.0331, atol=1e-4)

    assert np.isclose(r1.w_history[5, 4], 1.0000, atol=1e-4)
    assert np.isclose(r1.y[5], -0.4000, atol=1e-4)
    assert np.isclose(r1.e[5], -0.6000, atol=1e-4)
    assert np.isclose(r1.w_history[6, 4], 1.0090, atol=1e-4)
    assert np.isclose(r1.w_history[8, 4], 1.0549, atol=1e-4)

    assert np.isclose(r2.w_history[5, 4], 1.0000, atol=1e-4)
    assert np.isclose(r2.w_history[6, 4], 1.0000, atol=1e-4)
    assert np.isclose(r2.w_history[7, 4], 1.0090, atol=1e-4)
    assert np.isclose(r2.y[7], 1.2086, atol=1e-4)


def test_convergence_to_wiener_and_stability_boundary() -> None:
    _, syms = generate_symbols(5000, modulation="bpsk", seed=99)
    x_clean = apply_channel(syms, DEFAULT_CHANNEL)
    w_opt, j_min, _ = wiener_solution(DEFAULT_CHANNEL, num_taps=9, training_delay=4)

    res_stable = run_dlms_equalizer(x_clean, syms, mu=0.02, delay=4, num_taps=9, training_delay=4)
    assert np.linalg.norm(res_stable.w_final - w_opt) < 0.05
    assert compute_mse(res_stable.d, res_stable.y, start=4000) < 0.01
    assert j_min < 0.002

    # mu = 0.25 exceeds the exact D=4 mean stability limit (0.1153) -> diverges.
    res_unstable = run_dlms_equalizer(x_clean, syms, mu=0.25, delay=4, num_taps=9, training_delay=4)
    assert np.max(np.abs(res_unstable.e)) > 1e3


def test_ber_improvement_and_non_minimum_phase_precursor() -> None:
    bits, syms = generate_symbols(30_000, modulation="bpsk", seed=303)
    x_clean = apply_channel(syms, DEFAULT_CHANNEL)
    x_noisy, _, _ = add_awgn(x_clean, snr_db=15.0, seed=304, signal_power=channel_power(DEFAULT_CHANNEL))

    res = run_dlms_equalizer(x_noisy[:3000], syms[:3000], mu=0.02, delay=4, num_taps=9, training_delay=4)
    y_test, _ = apply_frozen_equalizer(x_noisy[3000:], res.w_final, modulation="bpsk")
    ber_after = compute_ber(bits[3000 + 9 : -4], demodulate_bpsk(y_test[13:]))
    ber_before = compute_ber(bits[3000:], demodulate_bpsk(x_noisy[3000:]))
    assert ber_after < ber_before
    assert ber_after < 5e-3
    assert ideal_bpsk_ber_real_snr(np.array([20.0]))[0] < 1e-6

    # Non-minimum-phase channel requires precursor taps (k < 4).
    _, s_nmp = generate_symbols(4000, modulation="bpsk", seed=404)
    x_nmp = apply_channel(s_nmp, NON_MIN_PHASE_CHANNEL)
    w_nmp_opt, _, _ = wiener_solution(NON_MIN_PHASE_CHANNEL, num_taps=9, training_delay=4)
    res_nmp = run_dlms_equalizer(x_nmp, s_nmp, mu=0.02, delay=4, num_taps=9, training_delay=4)
    assert np.linalg.norm(res_nmp.w_final[:4]) > 0.2
    assert np.linalg.norm(res_nmp.w_final - w_nmp_opt) < 0.08


def test_qpsk_complex_dlms_conjugation() -> None:
    metrics = run_qpsk_verification()
    assert metrics["lms_vs_dlms0_max_diff"] < 1e-13
    assert metrics["steady_state_mse_dlms"] < 0.05
    assert metrics["qpsk_test_ber_20db"] < 1e-3
