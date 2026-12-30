"""Generate all 9 Phase 2 DSP reference plots from real simulation outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .awgn_channel import add_awgn, compute_noise_variance
from .channel_model import (
    DEFAULT_CHANNEL,
    apply_channel,
    channel_frequency_response,
    channel_power,
    wiener_solution,
)
from .dlms_equalizer import run_dlms_equalizer
from .lms_equalizer import run_lms_equalizer
from .performance_analysis import (
    evaluate_ber_vs_snr,
    measure_convergence_time,
    run_ensemble_learning_curve,
)
from .signal_generator import generate_symbols


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
        }
    )


def _to_db(values: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(values, floor))


def generate_all_plots(output_root: Path | str | None = None) -> list[Path]:
    """Generate and save all 9 required Phase 2 plots using reproducible simulations."""
    _configure_style()
    root = Path(output_root) if output_root is not None else Path(__file__).resolve().parent.parent
    conv_dir = root / "results" / "convergence"
    ber_dir = root / "results" / "ber"
    conv_dir.mkdir(parents=True, exist_ok=True)
    ber_dir.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    h = DEFAULT_CHANNEL
    sig_pwr = channel_power(h)
    snr_db = 20.0
    noise_var = compute_noise_variance(sig_pwr, snr_db)
    w_opt, j_min, _ = wiener_solution(h, num_taps=9, training_delay=4, noise_var=noise_var)
    j_min_db = float(10.0 * np.log10(j_min))

    # Representative single run for waveforms & coefficient evolution.
    num_samples = 2000
    _, syms = generate_symbols(num_samples, modulation="bpsk", seed=42)
    x_clean = apply_channel(syms, h)
    x_noisy, _, _ = add_awgn(x_clean, snr_db=snr_db, seed=101, signal_power=sig_pwr)

    res_lms = run_lms_equalizer(x_noisy, syms, mu=0.02, num_taps=9, training_delay=4)
    res_dlms = run_dlms_equalizer(x_noisy, syms, mu=0.02, delay=4, num_taps=9, training_delay=4)

    # Plot 1: Original transmitted signal + multipath channel impulse/frequency response.
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    idx = np.arange(60)
    axes[0].stem(idx, syms[idx], basefmt="k-", linefmt="#1f77b4", markerfmt="o")
    axes[0].set_title("1a. Transmitted BPSK Symbols s(n)")
    axes[0].set_xlabel("Sample index n")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_ylim(-1.45, 1.45)

    taps = np.arange(h.size)
    axes[1].stem(taps, h, basefmt="k-", linefmt="#d62728", markerfmt="s")
    axes[1].set_title("1b. Multipath Channel h(m)")
    axes[1].set_xlabel("Tap index m")
    axes[1].set_ylabel("Coefficient")
    axes[1].set_xticks(taps)
    axes[1].set_ylim(0, 1.1)

    omega, h_freq = channel_frequency_response(h, num_points=1024)
    axes[2].plot(omega / np.pi, 20.0 * np.log10(np.abs(h_freq)), color="#2ca02c", lw=2)
    axes[2].set_title("1c. Channel Magnitude |H(e^{jω})|")
    axes[2].set_xlabel("Normalized frequency (×π rad/sample)")
    axes[2].set_ylabel("Magnitude (dB)")
    fig.tight_layout()
    p1 = conv_dir / "01_transmitted_signal.png"
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1)

    # Plot 2: Received distorted signal (multipath ISI + AWGN) vs transmitted.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    axes[0].plot(idx, syms[idx], "o--", color="#1f77b4", alpha=0.75, ms=4, label="Tx s(n)")
    axes[0].plot(idx, x_clean[idx], "s-", color="#ff7f0e", ms=3.5, lw=1.2, label="Multipath only")
    axes[0].plot(idx, x_noisy[idx], "x-", color="#d62728", ms=4, lw=1.0, label="Multipath + 20 dB AWGN")
    axes[0].axhline(0.0, color="black", lw=0.8, ls=":")
    axes[0].set_title("2a. Distorted Received Signal x(n) (First 60 Samples)")
    axes[0].set_xlabel("Sample index n")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(loc="best")

    axes[1].hist(x_noisy[200:], bins=50, color="#d62728", alpha=0.75, edgecolor="white")
    axes[1].axvline(-1.0, color="#1f77b4", ls="--", lw=1.5, label="Ideal BPSK ±1")
    axes[1].axvline(1.0, color="#1f77b4", ls="--", lw=1.5)
    axes[1].axvline(0.0, color="black", ls=":", lw=1.2, label="Decision boundary")
    axes[1].set_title("2b. Received Amplitude Distribution (Closed Eye)")
    axes[1].set_xlabel("Received sample x(n)")
    axes[1].set_ylabel("Count")
    axes[1].legend(loc="best")
    fig.tight_layout()
    p2 = conv_dir / "02_distorted_signal.png"
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2)

    # Plot 3: Equalized output after convergence.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    win = np.arange(1800, 1860)
    axes[0].plot(win, res_dlms.d[win], "o--", color="#1f77b4", ms=4.5, lw=1.0, label="Desired d(n) = s(n-4)")
    axes[0].plot(win, x_noisy[win], "x:", color="#d62728", alpha=0.65, ms=4, label="Distorted x(n)")
    axes[0].plot(win, res_dlms.y[win], "s-", color="#2ca02c", ms=3.5, lw=1.2, label="DLMS output y(n) (D=4)")
    axes[0].axhline(0.0, color="black", lw=0.8, ls=":")
    axes[0].set_title("3a. Equalized DLMS Output vs Desired (Samples 1800–1860)")
    axes[0].set_xlabel("Sample index n")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(loc="best")

    axes[1].hist(x_noisy[1500:], bins=45, color="#d62728", alpha=0.45, label="Before EQ x(n)")
    axes[1].hist(res_dlms.y[1500:], bins=45, color="#2ca02c", alpha=0.8, label="After DLMS y(n)")
    axes[1].axvline(-1.0, color="#1f77b4", ls="--", lw=1.2)
    axes[1].axvline(1.0, color="#1f77b4", ls="--", lw=1.2)
    axes[1].set_title("3b. Amplitude Separation (Last 500 Samples, 20 dB SNR)")
    axes[1].set_xlabel("Amplitude")
    axes[1].set_ylabel("Count")
    axes[1].legend(loc="best")
    fig.tight_layout()
    p3 = conv_dir / "03_equalized_output.png"
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3)

    # Plot 4: Error signal versus iterations (single run).
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    n_axis = np.arange(4, num_samples)
    ax.plot(n_axis, res_lms.e[4:], color="#1f77b4", alpha=0.55, lw=0.8, label="LMS e(n) (D=0)")
    ax.plot(n_axis, res_dlms.e[4:], color="#d62728", alpha=0.65, lw=0.8, label="DLMS e(n) (D=4)")
    ax.axhline(0.0, color="black", lw=0.8, ls=":")
    ax.set_title("4. Equalization Error Signal e(n) = d(n) - y(n) (SNR = 20 dB, μ = 0.02)")
    ax.set_xlabel("Iteration n")
    ax.set_ylabel("Error e(n)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    p4 = conv_dir / "04_error_vs_iterations.png"
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4)

    # Plot 5: Ensemble MSE versus iterations with Wiener J_min floor & threshold.
    mse_dlms4, w_hist_dlms4, ss_mse4, _ = run_ensemble_learning_curve(
        h=h, snr_db=snr_db, mu=0.02, delay=4, num_train=num_samples, num_trials=40
    )
    conv_thresh = 0.05
    n_conv = measure_convergence_time(mse_dlms4, threshold=conv_thresh, start_idx=4, sustain=50)
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    ax.plot(n_axis, _to_db(mse_dlms4[4:]), color="#2ca02c", lw=1.6, label="DLMS (D=4, μ=0.02, 40 trials)")
    ax.axhline(j_min_db, color="black", ls="--", lw=1.3, label=f"Wiener MMSE floor J_min = {j_min_db:.2f} dB")
    ax.axhline(
        10.0 * np.log10(conv_thresh),
        color="#ff7f0e",
        ls=":",
        lw=1.3,
        label=f"Convergence threshold = {10.0 * np.log10(conv_thresh):.2f} dB (MSE = 0.05)",
    )
    if n_conv is not None:
        ax.axvline(n_conv, color="#ff7f0e", ls="-.", lw=1.1, label=f"Converged at n = {n_conv}")
    ax.set_title(
        f"5. Ensemble MSE Learning Curve (9-Tap DLMS, D=4, SNR=20 dB; SS MSE = {10*np.log10(ss_mse4):.2f} dB)"
    )
    ax.set_xlabel("Iteration n")
    ax.set_ylabel("MSE (dB)")
    ax.set_ylim(-20, 4)
    ax.legend(loc="upper right")
    fig.tight_layout()
    p5 = conv_dir / "05_mse_vs_iterations.png"
    fig.savefig(p5)
    plt.close(fig)
    saved.append(p5)

    # Plot 6: LMS vs DLMS convergence comparison.
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    colors = {0: "#1f77b4", 1: "#ff7f0e", 4: "#2ca02c", 6: "#d62728"}
    for d in (0, 1, 4, 6):
        mse_d, _, ss_d, _ = run_ensemble_learning_curve(
            h=h, snr_db=snr_db, mu=0.02, delay=d, num_train=num_samples, num_trials=40
        )
        lbl = f"LMS (D=0)" if d == 0 else f"DLMS (D={d})"
        ax.plot(
            n_axis,
            _to_db(mse_d[4:]),
            color=colors[d],
            lw=1.4,
            alpha=0.9,
            label=f"{lbl} — SS: {10*np.log10(ss_d):.2f} dB",
        )
    ax.axhline(j_min_db, color="black", ls="--", lw=1.2, label=f"Wiener J_min = {j_min_db:.2f} dB")
    ax.set_title("6. Convergence Comparison: Conventional LMS vs Delayed LMS (μ = 0.02, 20 dB SNR)")
    ax.set_xlabel("Iteration n")
    ax.set_ylabel("Ensemble MSE (dB)")
    ax.set_ylim(-20, 4)
    ax.legend(loc="upper right")
    fig.tight_layout()
    p6 = conv_dir / "06_lms_vs_dlms_convergence.png"
    fig.savefig(p6)
    plt.close(fig)
    saved.append(p6)

    # Plot 7: BER vs SNR (0 to 25 dB).
    ber_data = evaluate_ber_vs_snr(
        snr_db_list=[0.0, 5.0, 10.0, 15.0, 20.0, 25.0],
        h=h,
        mu=0.02,
        delays=(0, 1, 4, 6),
        num_train=2500,
        num_test_per_trial=50_000,
        num_trials=4,
    )
    snrs = np.array(ber_data["snr_db"])
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.semilogy(snrs, np.maximum(ber_data["ber_unequalized"], 1e-6), "k-^", lw=1.8, label="Un-equalized (multipath + AWGN)")
    markers = {0: "o", 1: "s", 4: "D", 6: "v"}
    for d in (0, 1, 4, 6):
        vals = np.array(ber_data["ber_by_delay"][d])
        pos = vals > 0
        lbl = "LMS (D=0)" if d == 0 else f"DLMS (D={d})"
        ax.semilogy(snrs[pos], vals[pos], marker=markers[d], color=colors[d], lw=1.4, label=lbl)
    ideal = np.array(ber_data["ber_ideal_awgn_bpsk"])
    pos_i = ideal >= 1e-6
    ax.semilogy(snrs[pos_i], ideal[pos_i], "k--", lw=1.1, alpha=0.75, label="Ideal AWGN BPSK (no ISI)")
    ax.set_title("7. BER vs SNR (BPSK, h = [0.9, 0.5, 0.3, 0.1], 200k test bits/SNR)")
    ax.set_xlabel("SNR (dB)  [σ_x² / σ_v²]")
    ax.set_ylabel("Bit Error Rate (BER)")
    ax.set_ylim(1e-6, 0.5)
    ax.set_xticks(snrs)
    ax.legend(loc="lower left")
    ax.text(
        0.99,
        0.96,
        "Zero observed errors omitted on log axis",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        color="#444444",
    )
    fig.tight_layout()
    p7 = ber_dir / "07_ber_vs_snr.png"
    fig.savefig(p7)
    plt.close(fig)
    saved.append(p7)

    # Plot 8: Coefficient evolution over time (ensemble-averaged DLMS D=4).
    fig, ax = plt.subplots(figsize=(9.8, 4.6))
    t_axis = np.arange(num_samples)
    cmap = plt.get_cmap("tab10")
    for k in range(9):
        c = cmap(k)
        ax.plot(t_axis, w_hist_dlms4[:, k], color=c, lw=1.4, label=f"w{k}(n) → {w_opt[k]:+.3f}")
        ax.axhline(w_opt[k], color=c, ls="--", lw=0.75, alpha=0.55)
    ax.set_title("8. 9-Tap Coefficient Evolution (DLMS D=4, μ=0.02, Dashed = Wiener w*)")
    ax.set_xlabel("Iteration n")
    ax.set_ylabel("Tap weight value")
    ax.legend(loc="center right", ncol=2, bbox_to_anchor=(0.99, 0.58), framealpha=0.92)
    fig.tight_layout()
    p8 = conv_dir / "08_coefficient_evolution.png"
    fig.savefig(p8)
    plt.close(fig)
    saved.append(p8)

    # Plot 9: Delay sweep, step-size trade-off, and initialization comparison.
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    for d, col in [(0, "#1f77b4"), (2, "#9467bd"), (4, "#2ca02c"), (8, "#d62728")]:
        mse_d, _, _, _ = run_ensemble_learning_curve(
            h=h, snr_db=snr_db, mu=0.02, delay=d, num_train=num_samples, num_trials=30
        )
        axes[0].plot(n_axis, _to_db(mse_d[4:]), color=col, lw=1.3, label=f"D = {d}")
    axes[0].axhline(j_min_db, color="black", ls="--", lw=1.0, label="Wiener J_min")
    axes[0].set_title("9a. Effect of Adaptation Delay D (μ=0.02)")
    axes[0].set_xlabel("Iteration n")
    axes[0].set_ylabel("MSE (dB)")
    axes[0].set_ylim(-20, 4)
    axes[0].legend(loc="upper right")

    for mu, col in [(0.005, "#1f77b4"), (0.02, "#2ca02c"), (0.05, "#ff7f0e"), (0.15, "#d62728")]:
        mse_m, _, _, _ = run_ensemble_learning_curve(
            h=h, snr_db=snr_db, mu=mu, delay=4, num_train=num_samples, num_trials=30
        )
        lbl = f"μ={mu} (unstable)" if mu == 0.15 else f"μ={mu}"
        axes[1].plot(n_axis, np.clip(_to_db(mse_m[4:]), -22, 15), color=col, lw=1.3, label=lbl)
    axes[1].axhline(j_min_db, color="black", ls="--", lw=1.0)
    axes[1].set_title("9b. Effect of Step Size μ (DLMS D=4, μ_max≈0.115)")
    axes[1].set_xlabel("Iteration n")
    axes[1].set_ylabel("MSE (dB)")
    axes[1].set_ylim(-20, 12)
    axes[1].legend(loc="upper left")

    mse_ctr, _, _, _ = run_ensemble_learning_curve(
        h=h, snr_db=snr_db, mu=0.02, delay=4, num_train=num_samples, num_trials=30, init_mode="center_tap"
    )
    mse_zr, _, _, _ = run_ensemble_learning_curve(
        h=h, snr_db=snr_db, mu=0.02, delay=4, num_train=num_samples, num_trials=30, init_mode="zero"
    )
    axes[2].plot(n_axis, _to_db(mse_ctr[4:]), color="#2ca02c", lw=1.4, label="Center-tap (w4=1)")
    axes[2].plot(n_axis, _to_db(mse_zr[4:]), color="#8c564b", lw=1.4, label="All-zero (w=0)")
    axes[2].axhline(j_min_db, color="black", ls="--", lw=1.0, label="Wiener J_min")
    axes[2].set_title("9c. Initialization Comparison (DLMS D=4)")
    axes[2].set_xlabel("Iteration n")
    axes[2].set_ylabel("MSE (dB)")
    axes[2].set_ylim(-20, 4)
    axes[2].legend(loc="upper right")

    fig.tight_layout()
    p9 = conv_dir / "09_delay_and_stepsize_comparison.png"
    fig.savefig(p9)
    plt.close(fig)
    saved.append(p9)

    return saved


if __name__ == "__main__":
    paths = generate_all_plots()
    print(f"Generated {len(paths)} plots:")
    for p in paths:
        print(f"  - {p}")
