"""Multipath FIR channel model and analytical Wiener/stability helpers."""

from __future__ import annotations

import numpy as np

DEFAULT_CHANNEL = np.array([0.9, 0.5, 0.3, 0.1], dtype=np.float64)
NON_MIN_PHASE_CHANNEL = np.array([0.3, 0.9, 0.4, 0.1], dtype=np.float64)


def apply_channel(symbols: np.ndarray, h: np.ndarray = DEFAULT_CHANNEL) -> np.ndarray:
    """Pass symbols through a causal FIR multipath channel via linear convolution.

    Computes x(n) = sum_{m=0}^{L_h - 1} h[m] * s(n - m), truncated to len(symbols)
    so sample indices stay aligned with the transmitted sequence.
    """
    sym_arr = np.asarray(symbols)
    h_arr = np.asarray(h)
    if h_arr.ndim != 1 or h_arr.size == 0:
        raise ValueError("Channel impulse response h must be a non-empty 1-D array")
    if sym_arr.ndim != 1 or sym_arr.size == 0:
        raise ValueError("Input symbol vector must be a non-empty 1-D array")
    return np.convolve(sym_arr, h_arr, mode="full")[: sym_arr.size]


def channel_power(h: np.ndarray = DEFAULT_CHANNEL) -> float:
    """Return ||h||_2^2, the output signal power for unit-variance uncorrelated symbols."""
    h_arr = np.asarray(h)
    return float(np.sum(np.abs(h_arr) ** 2))


def eye_margin_noiseless(h: np.ndarray = DEFAULT_CHANNEL) -> float:
    """Return |h_main| - sum_{m != main} |h_m| for unit-amplitude BPSK."""
    h_abs = np.abs(np.asarray(h))
    peak_idx = int(np.argmax(h_abs))
    return float(h_abs[peak_idx] - (np.sum(h_abs) - h_abs[peak_idx]))


def channel_roots(h: np.ndarray = DEFAULT_CHANNEL) -> np.ndarray:
    """Return the Z-domain zeros of H(z); all |z| < 1 implies minimum phase."""
    return np.roots(np.asarray(h))


def channel_frequency_response(
    h: np.ndarray = DEFAULT_CHANNEL,
    num_points: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized angular frequencies w in [0, pi] and H(e^{jw})."""
    h_arr = np.asarray(h)
    freq_resp = np.fft.rfft(h_arr, n=num_points)
    omega = np.linspace(0.0, np.pi, freq_resp.size)
    return omega, freq_resp


def compute_autocorrelation_matrix(
    h: np.ndarray = DEFAULT_CHANNEL,
    num_taps: int = 9,
    symbol_var: float = 1.0,
    noise_var: float = 0.0,
) -> np.ndarray:
    """Construct the exact (num_taps x num_taps) Toeplitz autocorrelation matrix R."""
    if num_taps <= 0:
        raise ValueError(f"num_taps must be positive, got {num_taps}")
    h_arr = np.asarray(h)
    full_corr = np.correlate(h_arr, h_arr, mode="full")
    center = h_arr.size - 1
    first_row = np.zeros(num_taps, dtype=np.result_type(h_arr, np.float64))
    max_lag = min(num_taps, h_arr.size)
    for lag in range(max_lag):
        first_row[lag] = symbol_var * full_corr[center + lag]
    idx = np.arange(num_taps)
    diff = idx[:, None] - idx[None, :]
    r_mat = np.where(
        diff >= 0,
        first_row[np.abs(diff)],
        np.conj(first_row[np.abs(diff)]),
    )
    return r_mat + noise_var * np.eye(num_taps)


def wiener_solution(
    h: np.ndarray = DEFAULT_CHANNEL,
    num_taps: int = 9,
    training_delay: int = 4,
    symbol_var: float = 1.0,
    noise_var: float = 0.0,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute the optimal MMSE Wiener filter w*, minimum MSE J_min, and R matrix.

    Solves R * w* = p where p[k] = E[x(n-k) * d*(n)] = symbol_var * h*[training_delay - k].
    """
    h_arr = np.asarray(h)
    r_mat = compute_autocorrelation_matrix(
        h_arr, num_taps=num_taps, symbol_var=symbol_var, noise_var=noise_var
    )
    p_vec = np.zeros(num_taps, dtype=np.result_type(h_arr, np.float64))
    for k in range(num_taps):
        m = training_delay - k
        if 0 <= m < h_arr.size:
            p_vec[k] = symbol_var * np.conj(h_arr[m])
    w_opt = np.linalg.solve(r_mat, p_vec)
    j_min = float(np.real(symbol_var - np.vdot(p_vec, w_opt)))
    return w_opt, j_min, r_mat


def dlms_mean_stability_limit(lambda_max: float, delay: int) -> float:
    """Exact mean-weight stability upper bound on mu for scalar mode with delay D.

    From characteristic equation z^(D+1) - z^D + mu * lambda_max = 0:
        mu_max = 2 * sin(pi / (2 * (2*D + 1))) / lambda_max.
    """
    if lambda_max <= 0.0:
        raise ValueError(f"lambda_max must be positive, got {lambda_max}")
    if delay < 0:
        raise ValueError(f"delay must be non-negative, got {delay}")
    alpha_max = 2.0 * np.sin(np.pi / (2.0 * (2 * delay + 1)))
    return float(alpha_max / lambda_max)
