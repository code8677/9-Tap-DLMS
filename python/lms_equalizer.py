"""Conventional N-tap LMS adaptive FIR equalizer (D = 0 reference)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .signal_generator import Modulation, build_desired_signal, slice_symbols

InitMode = Literal["center_tap", "zero"]


@dataclass
class EqualizerResult:
    """Complete simulation trace produced by an LMS or DLMS equalizer run."""

    y: np.ndarray
    e: np.ndarray
    d: np.ndarray
    w_history: np.ndarray
    w_final: np.ndarray
    s_hat: np.ndarray
    update_applied: np.ndarray
    delay: int
    mu: float
    training_delay: int
    num_taps: int


def init_weights(
    num_taps: int,
    init_mode: InitMode = "center_tap",
    is_complex: bool = False,
) -> np.ndarray:
    """Initialize equalizer weights to center-tap identity or all zeros."""
    if num_taps <= 0:
        raise ValueError(f"num_taps must be positive, got {num_taps}")
    dtype = np.complex128 if is_complex else np.float64
    w = np.zeros(num_taps, dtype=dtype)
    if init_mode == "center_tap":
        w[num_taps // 2] = 1.0
    elif init_mode != "zero":
        raise ValueError(f"Unknown init_mode: {init_mode!r}")
    return w


def apply_frozen_equalizer(
    x: np.ndarray,
    weights: np.ndarray,
    modulation: Modulation = "bpsk",
) -> tuple[np.ndarray, np.ndarray]:
    """Filter input x with fixed weights w using Hermitian inner product y = w^H x."""
    x_arr = np.asarray(x)
    w_arr = np.asarray(weights)
    num_taps = w_arr.size
    is_complex = np.iscomplexobj(x_arr) or np.iscomplexobj(w_arr)
    dtype = np.complex128 if is_complex else np.float64

    x_buf = np.zeros(num_taps, dtype=dtype)
    y = np.zeros(x_arr.size, dtype=dtype)
    for n in range(x_arr.size):
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x_arr[n]
        y[n] = np.vdot(w_arr, x_buf) if is_complex else float(np.dot(w_arr, x_buf))
    return y, slice_symbols(y, modulation=modulation)


def run_lms_equalizer(
    x: np.ndarray,
    symbols: np.ndarray,
    mu: float = 0.02,
    num_taps: int = 9,
    training_delay: int = 4,
    init_mode: InitMode = "center_tap",
    train_mask: np.ndarray | None = None,
    decision_directed: bool = False,
    modulation: Modulation = "bpsk",
    initial_weights: np.ndarray | None = None,
) -> EqualizerResult:
    """Run conventional N-tap LMS adaptive equalization (zero adaptation delay, D = 0).

    Equations (real BPSK reduces identically from the Hermitian form):
        y(n)   = sum_{k=0}^{N-1} w_k*(n) * x(n - k) = w^H(n) * x_vec(n)
        e(n)   = d(n) - y(n)
        w(n+1) = w(n) + mu * e*(n) * x_vec(n)
    """
    x_arr = np.asarray(x)
    sym_arr = np.asarray(symbols)
    if x_arr.ndim != 1 or sym_arr.ndim != 1 or x_arr.size != sym_arr.size:
        raise ValueError("x and symbols must be 1-D arrays of equal length")
    if mu < 0.0:
        raise ValueError(f"Step size mu must be non-negative, got {mu}")

    n_samples = x_arr.size
    is_complex = np.iscomplexobj(x_arr) or np.iscomplexobj(sym_arr)
    if initial_weights is not None and np.iscomplexobj(initial_weights):
        is_complex = True
    dtype = np.complex128 if is_complex else np.float64

    x_cast = x_arr.astype(dtype, copy=False)
    d = build_desired_signal(sym_arr, training_delay).astype(dtype, copy=False)

    if train_mask is None:
        mask = np.ones(n_samples, dtype=bool)
    else:
        mask = np.asarray(train_mask, dtype=bool)
        if mask.size != n_samples:
            raise ValueError("train_mask must have the same length as x")

    if initial_weights is None:
        w = init_weights(num_taps, init_mode=init_mode, is_complex=is_complex)
    else:
        w = np.asarray(initial_weights, dtype=dtype).copy()
        if w.shape != (num_taps,):
            raise ValueError(f"initial_weights must have shape ({num_taps},)")

    x_buf = np.zeros(num_taps, dtype=dtype)
    y = np.zeros(n_samples, dtype=dtype)
    e = np.zeros(n_samples, dtype=dtype)
    w_history = np.zeros((n_samples, num_taps), dtype=dtype)
    update_applied = np.zeros(n_samples, dtype=bool)

    for n in range(n_samples):
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x_cast[n]
        w_history[n] = w

        y_n = np.vdot(w, x_buf) if is_complex else float(np.dot(w, x_buf))
        y[n] = y_n

        if n >= training_delay and mask[n]:
            e_n = d[n] - y_n
            e[n] = e_n
            w = w + mu * (np.conj(e_n) if is_complex else e_n) * x_buf
            update_applied[n] = True
        elif n >= training_delay:
            e[n] = d[n] - y_n
            if decision_directed:
                dec_n = slice_symbols(y_n, modulation=modulation)
                e_dd = dec_n - y_n
                w = w + mu * (np.conj(e_dd) if is_complex else e_dd) * x_buf
                update_applied[n] = True

    s_hat = slice_symbols(y, modulation=modulation)
    return EqualizerResult(
        y=y,
        e=e,
        d=d,
        w_history=w_history,
        w_final=w.copy(),
        s_hat=s_hat,
        update_applied=update_applied,
        delay=0,
        mu=float(mu),
        training_delay=training_delay,
        num_taps=num_taps,
    )
