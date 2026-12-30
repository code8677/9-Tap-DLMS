"""DSP performance evaluation suite for LMS and DLMS adaptive equalizers.

Evaluates:
- Ensemble MSE learning curves and convergence time
- Steady-state MSE compared against analytical Wiener floor J_min
- Pre- and post-equalization BER across SNR = 0..25 dB
- Adaptation delay (D) sweep at fixed step size mu
- Step-size (mu) sweep showing speed / misadjustment / instability trade-off
- Initialization comparison (center-tap vs all-zero)
- Optional QPSK complex-domain sanity check
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erfc

from .awgn_channel import add_awgn, compute_noise_variance
from .channel_model import (
    DEFAULT_CHANNEL,
    channel_power,
    dlms_mean_stability_limit,
    eye_margin_noiseless,
    wiener_solution,
)
from .dlms_equalizer import run_dlms_equalizer
from .lms_equalizer import InitMode, run_lms_equalizer
from .signal_generator import (
    demodulate_bpsk,
    demodulate_qpsk,
    generate_symbols,
)


def compute_mse(d: np.ndarray, y: np.ndarray, start: int = 0, end: int | None = None) -> float:
    """Compute (1 / N) * sum |d(n) - y(n)|^2 over [start, end)."""
    err = np.asarray(d[start:end]) - np.asarray(y[start:end])
    return float(np.mean(np.abs(err) ** 2))


def compute_ber(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
    """Compute Bit Error Rate = incorrect_bits / total_bits."""
    tx = np.asarray(tx_bits, dtype=np.int8)
    rx = np.asarray(rx_bits, dtype=np.int8)
    if tx.size != rx.size or tx.size == 0:
        raise ValueError("tx_bits and rx_bits must be non-empty arrays of equal length")
    return float(np.mean(tx != rx))


def ideal_bpsk_ber_real_snr(snr_db: np.ndarray) -> np.ndarray:
    """Theoretical BER for ISI-free real BPSK where SNR = E_s / sigma_v^2 = 2 * E_b / N_0.

    Since sigma_v^2 = 1 / SNR_lin, P_b = Q(1 / sigma_v) = 0.5 * erfc(sqrt(SNR_lin / 2)).
    """
    snr_lin = 10.0 ** (np.asarray(snr_db, dtype=np.float64) / 10.0)
    return 0.5 * erfc(np.sqrt(snr_lin / 2.0))


def measure_convergence_time(
    mse_curve: np.ndarray,
    threshold: float,
    start_idx: int = 0,
    sustain: int = 50,
) -> int | None:
    """Return the first index n >= start_idx where mse_curve stays <= threshold for `sustain` steps."""
    curve = np.asarray(mse_curve, dtype=np.float64)
    if start_idx >= curve.size:
        return None
    below = curve[start_idx:] <= threshold
    if below.size < sustain:
        return None
    window_hits = np.convolve(below.astype(np.int32), np.ones(sustain, dtype=np.int32), mode="valid")
    matches = np.flatnonzero(window_hits == sustain)
    if matches.size == 0:
        return None
    return int(start_idx + matches[0])


def run_ensemble_learning_curve(
    h: np.ndarray = DEFAULT_CHANNEL,
    snr_db: float = 20.0,
    mu: float = 0.02,
    delay: int = 0,
    num_taps: int = 9,
    training_delay: int = 4,
    num_train: int = 2000,
    num_trials: int = 30,
    init_mode: InitMode = "center_tap",
    base_seed: int = 1000,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Run Monte Carlo ensemble average of MSE(n) and final weights."""
    sig_pwr = channel_power(h)
    mse_acc = np.zeros(num_train, dtype=np.float64)
    w_hist_acc = np.zeros((num_train, num_taps), dtype=np.float64)

    for trial in range(num_trials):
        _, syms = generate_symbols(num_train, modulation="bpsk", seed=base_seed + trial)
        x_clean = np.convolve(syms, h, mode="full")[:num_train]
        x_noisy, _, _ = add_awgn(
            x_clean, snr_db=snr_db, seed=base_seed + 10_000 + trial, signal_power=sig_pwr
        )
        res = run_dlms_equalizer(
            x_noisy,
            syms,
            mu=mu,
            delay=delay,
            num_taps=num_taps,
            training_delay=training_delay,
            init_mode=init_mode,
        )
        mse_acc += np.abs(res.e) ** 2
        w_hist_acc += res.w_history

    mse_curve = mse_acc / num_trials
    w_hist_avg = w_hist_acc / num_trials
    steady_state_mse = float(np.mean(mse_curve[-500:]))
    final_mse = float(mse_curve[-1])
    return mse_curve, w_hist_avg, steady_state_mse, final_mse


def evaluate_ber_vs_snr(
    snr_db_list: list[float] | None = None,
    h: np.ndarray = DEFAULT_CHANNEL,
    mu: float = 0.02,
    delays: tuple[int, ...] = (0, 1, 4, 6),
    num_taps: int = 9,
    training_delay: int = 4,
    num_train: int = 2500,
    num_test_per_trial: int = 50_000,
    num_trials: int = 4,
    base_seed: int = 5000,
) -> dict[str, Any]:
    """Measure pre-equalization and post-equalization BER across SNR values.

    Each trial trains fresh adaptive weights on `num_train` symbols, freezes those
    weights, and measures BER on an independent `num_test_per_trial`-symbol stream
    to guarantee zero train/test leakage.
    """
    if snr_db_list is None:
        snr_db_list = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    sig_pwr = channel_power(h)
    raw_lag = int(np.argmax(np.abs(h)))

    ber_unequalized: list[float] = []
    ber_by_delay: dict[int, list[float]] = {d: [] for d in delays}
    total_bits_per_snr = num_test_per_trial * num_trials

    for snr_idx, snr_db in enumerate(snr_db_list):
        raw_errors = 0
        eq_errors: dict[int, int] = {d: 0 for d in delays}

        for trial in range(num_trials):
            seed_train = base_seed + snr_idx * 100 + trial
            seed_test = base_seed + 50_000 + snr_idx * 100 + trial

            _, train_syms = generate_symbols(num_train, modulation="bpsk", seed=seed_train)
            x_tr_clean = np.convolve(train_syms, h, mode="full")[:num_train]
            x_tr, _, _ = add_awgn(
                x_tr_clean, snr_db=snr_db, seed=seed_train + 20_000, signal_power=sig_pwr
            )

            test_bits, test_syms = generate_symbols(
                num_test_per_trial, modulation="bpsk", seed=seed_test
            )
            x_te_clean = np.convolve(test_syms, h, mode="full")[:num_test_per_trial]
            x_te, _, _ = add_awgn(
                x_te_clean, snr_db=snr_db, seed=seed_test + 20_000, signal_power=sig_pwr
            )

            # Un-equalized BER aligned to main cursor lag (ignore transient start).
            start_raw = max(raw_lag, training_delay)
            raw_dec = demodulate_bpsk(x_te[start_raw:])
            raw_ref = test_bits[start_raw - raw_lag : num_test_per_trial - raw_lag]
            raw_errors += int(np.sum(raw_dec != raw_ref))

            # Train LMS/DLMS and evaluate frozen weights on independent test data.
            for d in delays:
                res = run_dlms_equalizer(
                    x_tr,
                    train_syms,
                    mu=mu,
                    delay=d,
                    num_taps=num_taps,
                    training_delay=training_delay,
                    init_mode="center_tap",
                )
                y_te = np.convolve(x_te, res.w_final, mode="full")[:num_test_per_trial]
                start_eq = num_taps + training_delay
                eq_dec = demodulate_bpsk(y_te[start_eq:])
                eq_ref = test_bits[start_eq - training_delay : num_test_per_trial - training_delay]
                eq_errors[d] += int(np.sum(eq_dec != eq_ref))

        eval_bits_raw = num_trials * (num_test_per_trial - max(raw_lag, training_delay))
        eval_bits_eq = num_trials * (num_test_per_trial - (num_taps + training_delay))
        ber_unequalized.append(raw_errors / eval_bits_raw)
        for d in delays:
            ber_by_delay[d].append(eq_errors[d] / eval_bits_eq)

    return {
        "snr_db": snr_db_list,
        "total_bits_per_snr": total_bits_per_snr,
        "ber_unequalized": ber_unequalized,
        "ber_by_delay": ber_by_delay,
        "ber_ideal_awgn_bpsk": ideal_bpsk_ber_real_snr(np.array(snr_db_list)).tolist(),
    }


def run_qpsk_verification(
    h: np.ndarray = DEFAULT_CHANNEL,
    snr_db: float = 20.0,
    mu: float = 0.02,
    delay: int = 4,
    num_train: int = 2500,
    num_test: int = 20_000,
    seed: int = 777,
) -> dict[str, float]:
    """Quick complex-domain QPSK verification of Hermitian DLMS conjugation."""
    sig_pwr = channel_power(h)
    _, tr_syms = generate_symbols(num_train, modulation="qpsk", seed=seed)
    x_tr = np.convolve(tr_syms, h, mode="full")[:num_train]
    x_tr, _, _ = add_awgn(x_tr, snr_db=snr_db, seed=seed + 1, signal_power=sig_pwr)

    res_lms = run_lms_equalizer(
        x_tr, tr_syms, mu=mu, num_taps=9, training_delay=4, modulation="qpsk"
    )
    res_dlms0 = run_dlms_equalizer(
        x_tr, tr_syms, mu=mu, delay=0, num_taps=9, training_delay=4, modulation="qpsk"
    )
    res_dlms = run_dlms_equalizer(
        x_tr, tr_syms, mu=mu, delay=delay, num_taps=9, training_delay=4, modulation="qpsk"
    )

    te_bits, te_syms = generate_symbols(num_test, modulation="qpsk", seed=seed + 2)
    x_te = np.convolve(te_syms, h, mode="full")[:num_test]
    x_te, _, _ = add_awgn(x_te, snr_db=snr_db, seed=seed + 3, signal_power=sig_pwr)
    y_te = np.convolve(x_te, np.conj(res_dlms.w_final), mode="full")[:num_test]
    rx_bits = demodulate_qpsk(y_te[13:])
    ref_bits = te_bits[2 * (13 - 4) : 2 * (num_test - 4)]

    return {
        "lms_vs_dlms0_max_diff": float(np.max(np.abs(res_lms.y - res_dlms0.y))),
        "steady_state_mse_dlms": float(np.mean(np.abs(res_dlms.e[-500:]) ** 2)),
        "qpsk_test_ber_20db": compute_ber(ref_bits, rx_bits),
    }


def run_full_phase2_analysis(output_root: Path | str | None = None) -> dict[str, Any]:
    """Run all Phase 2 experiments and optionally save metrics JSON/CSV files."""
    h = DEFAULT_CHANNEL
    sig_pwr = channel_power(h)
    snr_db = 20.0
    noise_var = compute_noise_variance(sig_pwr, snr_db)
    w_opt, j_min, r_mat = wiener_solution(h, num_taps=9, training_delay=4, noise_var=noise_var)
    evals = np.linalg.eigvalsh(r_mat)
    lambda_max = float(evals[-1])

    conv_threshold = 0.05  # ~ -13.0 dB MSE threshold (comfortably above J_min = 0.0196)
    delay_list = [0, 1, 2, 4, 6, 8]
    delay_summary: dict[str, Any] = {}
    for d in delay_list:
        mse_c, _, ss_mse, _ = run_ensemble_learning_curve(
            h=h, snr_db=snr_db, mu=0.02, delay=d, num_train=2000, num_trials=30
        )
        n_conv = measure_convergence_time(mse_c, threshold=conv_threshold, start_idx=4, sustain=50)
        delay_summary[str(d)] = {
            "mu_max_mean_stability": dlms_mean_stability_limit(lambda_max, d),
            "convergence_iter_mse_0p05": n_conv,
            "steady_state_mse": ss_mse,
            "steady_state_mse_db": float(10.0 * np.log10(max(ss_mse, 1e-12))),
            "excess_mse": ss_mse - j_min,
        }

    mu_list = [0.005, 0.01, 0.02, 0.05, 0.08, 0.15]
    mu_summary: dict[str, Any] = {}
    for mu in mu_list:
        mse_c, _, ss_mse, _ = run_ensemble_learning_curve(
            h=h, snr_db=snr_db, mu=mu, delay=4, num_train=2000, num_trials=30
        )
        is_unstable = bool(not np.isfinite(ss_mse) or ss_mse > 10.0)
        n_conv = (
            None
            if is_unstable
            else measure_convergence_time(mse_c, threshold=conv_threshold, start_idx=4, sustain=50)
        )
        mu_summary[str(mu)] = {
            "unstable": is_unstable,
            "convergence_iter_mse_0p05": n_conv,
            "steady_state_mse": None if not np.isfinite(ss_mse) else ss_mse,
        }

    _, _, ss_center, _ = run_ensemble_learning_curve(
        h=h, snr_db=snr_db, mu=0.02, delay=4, num_train=2000, num_trials=30, init_mode="center_tap"
    )
    mse_center, _, _, _ = run_ensemble_learning_curve(
        h=h, snr_db=snr_db, mu=0.02, delay=4, num_train=2000, num_trials=30, init_mode="center_tap"
    )
    mse_zero, _, ss_zero, _ = run_ensemble_learning_curve(
        h=h, snr_db=snr_db, mu=0.02, delay=4, num_train=2000, num_trials=30, init_mode="zero"
    )

    ber_results = evaluate_ber_vs_snr(
        snr_db_list=[0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
        h=h,
        mu=0.02,
        delays=(0, 1, 4, 6),
        num_train=2500,
        num_test_per_trial=50_000,
        num_trials=4,
    )
    qpsk_check = run_qpsk_verification(h=h, snr_db=20.0, mu=0.02, delay=4)

    summary: dict[str, Any] = {
        "channel": h.tolist(),
        "channel_power": sig_pwr,
        "noiseless_eye_margin": eye_margin_noiseless(h),
        "snr_db_convergence": snr_db,
        "noise_variance_20db": noise_var,
        "wiener_j_min_20db": j_min,
        "wiener_j_min_20db_db": float(10.0 * np.log10(j_min)),
        "wiener_w_opt_20db": w_opt.tolist(),
        "lambda_min": float(evals[0]),
        "lambda_max": lambda_max,
        "eigenvalue_spread": float(lambda_max / evals[0]),
        "convergence_threshold_mse": conv_threshold,
        "delay_sweep_mu_0p02": delay_summary,
        "mu_sweep_delay_4": mu_summary,
        "init_comparison_d4_mu0p02": {
            "center_tap_conv_iter": measure_convergence_time(
                mse_center, threshold=conv_threshold, start_idx=4, sustain=50
            ),
            "center_tap_steady_state_mse": ss_center,
            "all_zero_conv_iter": measure_convergence_time(
                mse_zero, threshold=conv_threshold, start_idx=4, sustain=50
            ),
            "all_zero_steady_state_mse": ss_zero,
        },
        "ber_vs_snr": ber_results,
        "qpsk_verification": qpsk_check,
    }

    if output_root is not None:
        root = Path(output_root)
        conv_dir = root / "results" / "convergence"
        ber_dir = root / "results" / "ber"
        conv_dir.mkdir(parents=True, exist_ok=True)
        ber_dir.mkdir(parents=True, exist_ok=True)

        with (conv_dir / "phase2_metrics.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        csv_path = ber_dir / "ber_vs_snr.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            delays_hdr = [f"ber_dlms_D{d}" for d in ber_results["ber_by_delay"]]
            writer.writerow(["snr_db", "ber_unequalized", *delays_hdr, "ber_ideal_awgn_bpsk"])
            for idx, snr in enumerate(ber_results["snr_db"]):
                row = [
                    snr,
                    ber_results["ber_unequalized"][idx],
                    *[ber_results["ber_by_delay"][d][idx] for d in ber_results["ber_by_delay"]],
                    ber_results["ber_ideal_awgn_bpsk"][idx],
                ]
                writer.writerow(row)

    return summary


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    result = run_full_phase2_analysis(output_root=project_root)
    print(json.dumps(result, indent=2))
