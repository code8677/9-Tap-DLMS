"""Canonical N-tap Delayed LMS (DLMS) adaptive FIR equalizer.

Uses the Long, Ling & Proakis (1989) delayed-update convention selected in Phase 1:
    y(n)   = sum_{k=0}^{N-1} w_k*(n) * x(n - k) = w^H(n) * x_vec(n)
    e(n)   = d(n) - y(n)
    w(n+1) = w(n) + mu * e*(n - D) * x_vec(n - D)

Under this indexing:
    - D = 0 reproduces conventional LMS identically.
    - D = 1 applies a 1-sample delayed error/data gradient.
    - D >= 1 equals the exact number of extra pipeline stages inside the feedback loop.
"""

from __future__ import annotations

import numpy as np

from .lms_equalizer import EqualizerResult, InitMode, init_weights
from .signal_generator import Modulation, build_desired_signal, slice_symbols


def run_dlms_equalizer(
    x: np.ndarray,
    symbols: np.ndarray,
    mu: float = 0.02,
    delay: int = 1,
    num_taps: int = 9,
    training_delay: int = 4,
    init_mode: InitMode = "center_tap",
    train_mask: np.ndarray | None = None,
    decision_directed: bool = False,
    modulation: Modulation = "bpsk",
    initial_weights: np.ndarray | None = None,
) -> EqualizerResult:
    """Run canonical N-tap DLMS adaptive equalization with adaptation delay D."""
    if delay < 0:
        raise ValueError(f"Adaptation delay D must be non-negative, got {delay}")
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
    x_hist = np.zeros((n_samples, num_taps), dtype=dtype)
    y = np.zeros(n_samples, dtype=dtype)
    e = np.zeros(n_samples, dtype=dtype)
    e_grad = np.zeros(n_samples, dtype=dtype)
    grad_valid = np.zeros(n_samples, dtype=bool)
    w_history = np.zeros((n_samples, num_taps), dtype=dtype)
    update_applied = np.zeros(n_samples, dtype=bool)

    for n in range(n_samples):
        # 1. Shift input delay line and snapshot x_vec(n) and w(n).
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x_cast[n]
        x_hist[n] = x_buf
        w_history[n] = w

        # 2. Compute equalizer output y(n) and error e(n).
        y_n = np.vdot(w, x_buf) if is_complex else float(np.dot(w, x_buf))
        y[n] = y_n

        if n >= training_delay:
            e_n = d[n] - y_n
            e[n] = e_n
            if mask[n]:
                e_grad[n] = e_n
                grad_valid[n] = True
            elif decision_directed:
                dec_n = slice_symbols(y_n, modulation=modulation)
                e_grad[n] = dec_n - y_n
                grad_valid[n] = True

        # 3. Apply delayed coefficient update from source index src = n - D.
        src = n - delay
        if src >= 0 and grad_valid[src]:
            e_src = e_grad[src]
            w = w + mu * (np.conj(e_src) if is_complex else e_src) * x_hist[src]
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
        delay=delay,
        mu=float(mu),
        training_delay=training_delay,
        num_taps=num_taps,
    )
