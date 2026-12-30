"""Phase 3 quantitative comparison: Floating-point vs Fixed-point LMS/DLMS.

Compares:
1. Floating-point LMS (D = 0)
2. Floating-point DLMS (D = 4 and D = 6)
3. Fixed-point LMS (D = 0, Q3.13 direct 16-bit & Q3.13 + 24-bit weight accumulator)
4. Fixed-point DLMS (D = 4, D = 6) across:
   - Q3.13 direct 16-bit (round_half_up & truncate)
   - Q3.13 16-bit FIR with 24-bit weight accumulator (extW24)
   - Q3.21 24-bit full datapath
   - Scaled Q1.15 16-bit baseline (input_scale=0.25, desired_scale=0.125)

Saves real metrics to results/accuracy/phase3_metrics.json and generates
results/accuracy/10_fixed_vs_float_comparison.png.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .awgn_channel import add_awgn, compute_noise_variance
from .channel_model import DEFAULT_CHANNEL, apply_channel, channel_power, wiener_solution
from .dlms_equalizer import run_dlms_equalizer
from .fixed_point_model import (
    CFG_Q1_15_SCALED,
    CFG_Q3_13_DIRECT,
    CFG_Q3_13_EXT_ACC,
    CFG_Q3_21_24B,
    FixedPointConfig,
    run_fixed_point_dlms,
)
from .lms_equalizer import run_lms_equalizer
from .signal_generator import generate_symbols


def _summarize_fx_vs_float(
    label: str,
    fx_res_y: np.ndarray,
    fx_res_e: np.ndarray,
    fx_res_w: np.ndarray,
    flt_res_y: np.ndarray,
    flt_res_e: np.ndarray,
    flt_res_w: np.ndarray,
    overflows_total: int,
    cfg: FixedPointConfig,
    input_sat: int,
    mac_sat: int,
    err_sat: int,
    w_sat: int,
) -> dict[str, Any]:
    y_err = fx_res_y - flt_res_y
    w_err = fx_res_w - flt_res_w
    ss_mse = float(np.mean(fx_res_e[-500:] ** 2))
    flt_ss_mse = float(np.mean(flt_res_e[-500:] ** 2))
    return {
        "label": label,
        "data_width": cfg.data_width,
        "frac_bits": cfg.frac_bits,
        "acc_width": cfg.acc_width,
        "w_acc_width": cfg.w_acc_width,
        "rounding": cfg.rounding,
        "input_scale": cfg.input_scale,
        "desired_scale": cfg.desired_scale,
        "steady_state_mse": ss_mse,
        "steady_state_mse_db": float(10.0 * np.log10(max(ss_mse, 1e-12))),
        "delta_mse_vs_float_db": float(
            10.0 * np.log10(max(ss_mse, 1e-12)) - 10.0 * np.log10(max(flt_ss_mse, 1e-12))
        ),
        "y_rmse_vs_float": float(np.sqrt(np.mean(y_err**2))),
        "y_max_abs_err_vs_float": float(np.max(np.abs(y_err))),
        "w_final_max_abs_err_vs_float": float(np.max(np.abs(w_err))),
        "overflow_total": overflows_total,
        "input_sat": input_sat,
        "mac_out_sat": mac_sat,
        "error_sat": err_sat,
        "weight_sat": w_sat,
    }


def run_phase3_analysis(output_root: Path | str | None = None) -> dict[str, Any]:
    """Execute Phase 3 floating-vs-fixed comparison and generate plot 10."""
    root = Path(output_root) if output_root is not None else Path(__file__).resolve().parent.parent
    acc_dir = root / "results" / "accuracy"
    acc_dir.mkdir(parents=True, exist_ok=True)

    h = DEFAULT_CHANNEL
    sig_pwr = channel_power(h)
    snr_db = 20.0
    mu = 0.02
    num_samples = 2500
    training_delay = 4
    nvar = compute_noise_variance(sig_pwr, snr_db)
    _, j_min, _ = wiener_solution(h, num_taps=9, training_delay=training_delay, noise_var=nvar)

    _, syms = generate_symbols(num_samples, modulation="bpsk", seed=42)
    x_clean = apply_channel(syms, h)
    x_noisy, _, _ = add_awgn(x_clean, snr_db=snr_db, seed=101, signal_power=sig_pwr)

    # 1. Floating-point baselines.
    flt_lms = run_lms_equalizer(x_noisy, syms, mu=mu, num_taps=9, training_delay=training_delay)
    flt_dlms4 = run_dlms_equalizer(
        x_noisy, syms, mu=mu, delay=4, num_taps=9, training_delay=training_delay
    )
    flt_dlms6 = run_dlms_equalizer(
        x_noisy, syms, mu=mu, delay=6, num_taps=9, training_delay=training_delay
    )

    # 2. Fixed-point configurations (single run + ensemble MSE for smooth plot).
    cfg_q3_13_trunc = replace(CFG_Q3_13_DIRECT, name="Q3.13_16b_trunc", rounding="truncate")
    cfg_q3_13_ext_trunc = replace(CFG_Q3_13_EXT_ACC, name="Q3.13_16b_extW24_trunc", rounding="truncate")
    configs = [
        ("FX_LMS_D0_Q3.13_direct", 0, CFG_Q3_13_DIRECT, flt_lms),
        ("FX_LMS_D0_Q3.13_extW24", 0, CFG_Q3_13_EXT_ACC, flt_lms),
        ("FX_DLMS_D4_Q3.13_direct", 4, CFG_Q3_13_DIRECT, flt_dlms4),
        ("FX_DLMS_D4_Q3.13_trunc", 4, cfg_q3_13_trunc, flt_dlms4),
        ("FX_DLMS_D4_Q3.13_extW24", 4, CFG_Q3_13_EXT_ACC, flt_dlms4),
        ("FX_DLMS_D4_Q3.13_extW24_trunc", 4, cfg_q3_13_ext_trunc, flt_dlms4),
        ("FX_DLMS_D4_Q3.21_24b", 4, CFG_Q3_21_24B, flt_dlms4),
        ("FX_DLMS_D4_Q1.15_scaled", 4, CFG_Q1_15_SCALED, flt_dlms4),
        ("FX_DLMS_D6_Q3.13_extW24", 6, CFG_Q3_13_EXT_ACC, flt_dlms6),
        ("FX_DLMS_D6_Q3.21_24b", 6, CFG_Q3_21_24B, flt_dlms6),
    ]

    comparisons: list[dict[str, Any]] = []
    runs: dict[str, Any] = {}
    for label, d, cfg, ref in configs:
        # Compensate mu by 1/input_scale^2 so scaled Q1.15 matches the same physical learning rate.
        eff_mu = mu / (cfg.input_scale**2)
        res = run_fixed_point_dlms(
            x_noisy, syms, mu=eff_mu, delay=d, training_delay=training_delay, cfg=cfg
        )
        runs[label] = res
        comparisons.append(
            _summarize_fx_vs_float(
                label=label,
                fx_res_y=res.y_float,
                fx_res_e=res.e_float,
                fx_res_w=res.w_final_float,
                flt_res_y=ref.y,
                flt_res_e=ref.e,
                flt_res_w=ref.w_final,
                overflows_total=res.overflows.total,
                cfg=cfg,
                input_sat=res.overflows.input_sat,
                mac_sat=res.overflows.mac_out_sat,
                err_sat=res.overflows.error_sat,
                w_sat=res.overflows.weight_sat,
            )
        )

    # Also test small step size (mu = 0.005) to reveal direct Q3.13 stalling vs extW24!
    flt_mu_small = run_dlms_equalizer(
        x_noisy, syms, mu=0.005, delay=6, num_taps=9, training_delay=training_delay
    )
    fx_direct_small = run_fixed_point_dlms(
        x_noisy, syms, mu=0.005, delay=6, training_delay=training_delay, cfg=CFG_Q3_13_DIRECT
    )
    fx_ext_small = run_fixed_point_dlms(
        x_noisy, syms, mu=0.005, delay=6, training_delay=training_delay, cfg=CFG_Q3_13_EXT_ACC
    )
    fx_24_small = run_fixed_point_dlms(
        x_noisy, syms, mu=0.005, delay=6, training_delay=training_delay, cfg=CFG_Q3_21_24B
    )
    deadzone_check = {
        "mu": 0.005,
        "delay": 6,
        "float_ss_mse_db": float(10.0 * np.log10(np.mean(flt_mu_small.e[-500:] ** 2))),
        "q3_13_direct_ss_mse_db": float(10.0 * np.log10(np.mean(fx_direct_small.e_float[-500:] ** 2))),
        "q3_13_extW24_ss_mse_db": float(10.0 * np.log10(np.mean(fx_ext_small.e_float[-500:] ** 2))),
        "q3_21_24b_ss_mse_db": float(10.0 * np.log10(np.mean(fx_24_small.e_float[-500:] ** 2))),
    }

    # Check naive unscaled Q1.15 saturation count to prove why scaling or Q3.13 is mandatory!
    cfg_q1_15_naive = FixedPointConfig(
        name="Q1.15_naive_unscaled",
        data_width=16,
        frac_bits=15,
        mu_width=16,
        mu_frac=15,
        extra_weight_frac=0,
    )
    fx_naive = run_fixed_point_dlms(
        x_noisy, syms, mu=mu, delay=4, training_delay=training_delay, cfg=cfg_q1_15_naive
    )
    naive_q1_15_proof = {
        "input_sat_count": fx_naive.overflows.input_sat,
        "desired_sat_count": fx_naive.overflows.desired_sat,
        "weight_sat_count": fx_naive.overflows.weight_sat,
        "steady_state_mse_db": float(10.0 * np.log10(np.mean(fx_naive.e_float[-500:] ** 2))),
    }

    # Build Plot 10: Fixed-point vs floating-point accuracy & convergence.
    plt.rcParams.update(
        {"figure.dpi": 150, "savefig.dpi": 150, "axes.grid": True, "grid.alpha": 0.3, "font.size": 9}
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))

    def _smooth_db(err: np.ndarray, win: int = 40) -> np.ndarray:
        sq = err[4:] ** 2
        kern = np.ones(win) / win
        sm = np.convolve(sq, kern, mode="valid")
        return 10.0 * np.log10(np.maximum(sm, 1e-12))

    x_ax = np.arange(4 + 39, num_samples)
    axes[0].plot(x_ax, _smooth_db(flt_dlms4.e), "k-", lw=1.6, label="Float64 DLMS (D=4)")
    axes[0].plot(x_ax, _smooth_db(runs["FX_DLMS_D4_Q3.13_direct"].e_float), color="#d62728", lw=1.1, ls="--", label="Q3.13 16b direct")
    axes[0].plot(x_ax, _smooth_db(runs["FX_DLMS_D4_Q3.13_extW24"].e_float), color="#2ca02c", lw=1.2, label="Q3.13 16b + W24 acc")
    axes[0].plot(x_ax, _smooth_db(runs["FX_DLMS_D4_Q3.21_24b"].e_float), color="#1f77b4", lw=1.0, ls=":", label="Q3.21 24b")
    axes[0].plot(x_ax, _smooth_db(runs["FX_DLMS_D4_Q1.15_scaled"].e_float), color="#9467bd", lw=1.0, ls="-.", label="Q1.15 scaled")
    axes[0].axhline(10.0 * np.log10(j_min), color="gray", ls="--", lw=1.0, label=f"Wiener J_min ({10*np.log10(j_min):.1f} dB)")
    axes[0].set_title("10a. Smoothed MSE (μ=0.02, D=4, SNR=20 dB)")
    axes[0].set_xlabel("Iteration n")
    axes[0].set_ylabel("Smoothed MSE (dB)")
    axes[0].set_ylim(-20, 2)
    axes[0].legend(loc="upper right", fontsize=7.5)

    # 10b: Output quantization error |y_fx - y_float| over iterations.
    n_all = np.arange(num_samples)
    axes[1].semilogy(
        n_all,
        np.maximum(np.abs(runs["FX_DLMS_D4_Q3.13_direct"].y_float - flt_dlms4.y), 1e-8),
        color="#d62728",
        alpha=0.75,
        lw=0.8,
        label="Q3.13 direct",
    )
    axes[1].semilogy(
        n_all,
        np.maximum(np.abs(runs["FX_DLMS_D4_Q3.13_extW24"].y_float - flt_dlms4.y), 1e-8),
        color="#2ca02c",
        alpha=0.8,
        lw=0.8,
        label="Q3.13 + W24 acc",
    )
    axes[1].semilogy(
        n_all,
        np.maximum(np.abs(runs["FX_DLMS_D4_Q3.21_24b"].y_float - flt_dlms4.y), 1e-8),
        color="#1f77b4",
        alpha=0.8,
        lw=0.8,
        label="Q3.21 24b",
    )
    axes[1].set_title("10b. |y_fixed(n) - y_float(n)| (D=4, μ=0.02)")
    axes[1].set_xlabel("Iteration n")
    axes[1].set_ylabel("Absolute error (log)")
    axes[1].set_ylim(1e-8, 1e-1)
    axes[1].legend(loc="lower right", fontsize=7.5)

    # 10c: Small step-size deadzone test (mu=0.005, D=6).
    axes[2].plot(x_ax, _smooth_db(flt_mu_small.e), "k-", lw=1.6, label="Float64")
    axes[2].plot(x_ax, _smooth_db(fx_direct_small.e_float), color="#d62728", lw=1.3, label="Q3.13 direct (stalls!)")
    axes[2].plot(x_ax, _smooth_db(fx_ext_small.e_float), color="#2ca02c", lw=1.3, ls="--", label="Q3.13 + W24 acc")
    axes[2].plot(x_ax, _smooth_db(fx_24_small.e_float), color="#1f77b4", lw=1.1, ls=":", label="Q3.21 24b")
    axes[2].set_title("10c. Deadzone Effect at Small μ=0.005 (D=6)")
    axes[2].set_xlabel("Iteration n")
    axes[2].set_ylabel("Smoothed MSE (dB)")
    axes[2].set_ylim(-20, 2)
    axes[2].legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    plot_path = acc_dir / "10_fixed_vs_float_comparison.png"
    fig.savefig(plot_path)
    plt.close(fig)

    summary = {
        "snr_db": snr_db,
        "mu": mu,
        "num_samples": num_samples,
        "wiener_j_min_db": float(10.0 * np.log10(j_min)),
        "float_lms_d0_ss_mse_db": float(10.0 * np.log10(np.mean(flt_lms.e[-500:] ** 2))),
        "float_dlms_d4_ss_mse_db": float(10.0 * np.log10(np.mean(flt_dlms4.e[-500:] ** 2))),
        "float_dlms_d6_ss_mse_db": float(10.0 * np.log10(np.mean(flt_dlms6.e[-500:] ** 2))),
        "comparisons": comparisons,
        "deadzone_check_mu_0p005_d6": deadzone_check,
        "naive_unscaled_q1_15_overflow_proof": naive_q1_15_proof,
        "plot_path": str(plot_path),
    }

    with (acc_dir / "phase3_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    out = run_phase3_analysis()
    print(json.dumps(out, indent=2))
