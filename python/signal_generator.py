"""Digital signal generator for BPSK and optional QPSK adaptive equalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Modulation = Literal["bpsk", "qpsk"]


@dataclass(frozen=True)
class SignalFrame:
    """Generated symbol frame with explicit training and test regions."""

    bits: np.ndarray
    symbols: np.ndarray
    train_mask: np.ndarray
    modulation: Modulation
    num_train_symbols: int
    num_test_symbols: int
    seed: int


def generate_bits(num_bits: int, seed: int = 42) -> np.ndarray:
    """Generate reproducible uniformly random bits in {0, 1}."""
    if num_bits <= 0:
        raise ValueError(f"num_bits must be positive, got {num_bits}")
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=num_bits, dtype=np.int8)


def modulate_bpsk(bits: np.ndarray) -> np.ndarray:
    """Map bits {0 -> -1.0, 1 -> +1.0} to real-valued BPSK symbols."""
    bits_arr = np.asarray(bits)
    if not np.all((bits_arr == 0) | (bits_arr == 1)):
        raise ValueError("BPSK input bits must be in {0, 1}")
    return (2.0 * bits_arr.astype(np.float64)) - 1.0


def demodulate_bpsk(symbols: np.ndarray) -> np.ndarray:
    """Hard-decision BPSK demodulator: real(s) >= 0 -> 1, else 0."""
    return (np.real(np.asarray(symbols)) >= 0.0).astype(np.int8)


def modulate_qpsk(bits: np.ndarray) -> np.ndarray:
    """Gray-like unit-energy QPSK modulation: (b0, b1) -> (±1 ± j) / sqrt(2)."""
    bits_arr = np.asarray(bits)
    if bits_arr.size % 2 != 0:
        raise ValueError("QPSK requires an even number of bits")
    if not np.all((bits_arr == 0) | (bits_arr == 1)):
        raise ValueError("QPSK input bits must be in {0, 1}")
    pairs = bits_arr.reshape(-1, 2)
    i_comp = 2.0 * pairs[:, 0].astype(np.float64) - 1.0
    q_comp = 2.0 * pairs[:, 1].astype(np.float64) - 1.0
    return (i_comp + 1j * q_comp) / np.sqrt(2.0)


def demodulate_qpsk(symbols: np.ndarray) -> np.ndarray:
    """Hard-decision QPSK demodulator returning interleaved [I_bit, Q_bit]."""
    sym_arr = np.asarray(symbols)
    i_bits = (np.real(sym_arr) >= 0.0).astype(np.int8)
    q_bits = (np.imag(sym_arr) >= 0.0).astype(np.int8)
    return np.column_stack((i_bits, q_bits)).ravel()


def slice_symbols(symbols: np.ndarray, modulation: Modulation = "bpsk") -> np.ndarray:
    """Map soft equalizer outputs to the nearest constellation symbol."""
    sym_arr = np.asarray(symbols)
    if modulation == "bpsk":
        return np.where(np.real(sym_arr) >= 0.0, 1.0, -1.0)
    if modulation == "qpsk":
        i_dec = np.where(np.real(sym_arr) >= 0.0, 1.0, -1.0)
        q_dec = np.where(np.imag(sym_arr) >= 0.0, 1.0, -1.0)
        return (i_dec + 1j * q_dec) / np.sqrt(2.0)
    raise ValueError(f"Unsupported modulation: {modulation}")


def generate_symbols(
    num_symbols: int,
    modulation: Modulation = "bpsk",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate random bits and corresponding unit-energy constellation symbols."""
    if num_symbols <= 0:
        raise ValueError(f"num_symbols must be positive, got {num_symbols}")
    if modulation == "bpsk":
        bits = generate_bits(num_symbols, seed=seed)
        return bits, modulate_bpsk(bits)
    if modulation == "qpsk":
        bits = generate_bits(2 * num_symbols, seed=seed)
        return bits, modulate_qpsk(bits)
    raise ValueError(f"Unsupported modulation: {modulation}")


def generate_frame(
    num_train_symbols: int,
    num_test_symbols: int,
    modulation: Modulation = "bpsk",
    seed: int = 42,
) -> SignalFrame:
    """Generate a contiguous frame consisting of a training sequence followed by test data."""
    if num_train_symbols < 0 or num_test_symbols < 0:
        raise ValueError("Symbol counts must be non-negative")
    total = num_train_symbols + num_test_symbols
    bits, symbols = generate_symbols(total, modulation=modulation, seed=seed)
    train_mask = np.zeros(total, dtype=bool)
    train_mask[:num_train_symbols] = True
    return SignalFrame(
        bits=bits,
        symbols=symbols,
        train_mask=train_mask,
        modulation=modulation,
        num_train_symbols=num_train_symbols,
        num_test_symbols=num_test_symbols,
        seed=seed,
    )


def build_desired_signal(symbols: np.ndarray, training_delay: int) -> np.ndarray:
    """Construct d(n) = s(n - training_delay) with zero padding for n < training_delay."""
    if training_delay < 0:
        raise ValueError(f"training_delay must be non-negative, got {training_delay}")
    sym_arr = np.asarray(symbols)
    desired = np.zeros_like(sym_arr)
    if training_delay == 0:
        desired[:] = sym_arr
    elif training_delay < sym_arr.size:
        desired[training_delay:] = sym_arr[:-training_delay]
    return desired
