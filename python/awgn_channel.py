"""Reproducible Additive White Gaussian Noise (AWGN) channel model."""

from __future__ import annotations

import numpy as np


def compute_noise_variance(signal_power: float, snr_db: float) -> float:
    """Compute noise variance sigma_v^2 = signal_power * 10^(-snr_db / 10)."""
    if signal_power < 0.0:
        raise ValueError(f"signal_power must be non-negative, got {signal_power}")
    return float(signal_power * (10.0 ** (-snr_db / 10.0)))


def add_awgn(
    signal: np.ndarray,
    snr_db: float,
    seed: int = 123,
    signal_power: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Add reproducible AWGN to a real or complex baseband signal.

    Parameters
    ----------
    signal:
        Input 1-D array (real float or complex).
    snr_db:
        Target SNR in dB, defined as 10 * log10(signal_power / noise_variance).
    seed:
        Seed for ``numpy.random.default_rng``.
    signal_power:
        Optional theoretical signal power (e.g. ||h||^2 * sigma_s^2). If omitted,
        the empirical mean power E[|signal|^2] is used.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, float]
        ``(noisy_signal, noise, noise_variance)``
    """
    sig_arr = np.asarray(signal)
    if sig_arr.ndim != 1 or sig_arr.size == 0:
        raise ValueError("Input signal must be a non-empty 1-D array")

    pwr = (
        float(np.mean(np.abs(sig_arr) ** 2))
        if signal_power is None
        else float(signal_power)
    )
    noise_var = compute_noise_variance(pwr, snr_db)
    rng = np.random.default_rng(seed)

    if np.iscomplexobj(sig_arr):
        std_per_axis = np.sqrt(noise_var / 2.0)
        noise = std_per_axis * (
            rng.standard_normal(sig_arr.size) + 1j * rng.standard_normal(sig_arr.size)
        )
    else:
        std = np.sqrt(noise_var)
        noise = std * rng.standard_normal(sig_arr.size)

    return sig_arr + noise, noise, noise_var
