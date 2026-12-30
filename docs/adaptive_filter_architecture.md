# Adaptive Filter Architecture

## 9-Tap Symmetric Equalizer Structure
- Precursor taps: `k = 0..3` (4 taps — critical for non-minimum-phase channels such as `h = [0.3, 0.9, 0.4, 0.1]`).
- Main-cursor center tap: `k = 4` (initialized to `+1.0`, aligning with training delay `Δ = 4`).
- Postcursor taps: `k = 5..8` (4 taps — cancel trailing multipath echoes).

## Why 9 Taps Works for `h = [0.9, 0.5, 0.3, 0.1]`
The optimal 9-tap Wiener filter achieves:
- Noiseless residual MSE: `J_min = 0.001228` (`-29.11 dB`).
- At 20 dB SNR: `J_min = 0.01956` (`-17.09 dB`), with `w* ≈ [-0.001, -0.001, +0.002, +0.008, +1.084, -0.597, -0.026, +0.092, +0.004]`.
- At 15 dB SNR, BER drops from `8.12e-2` (un-equalized) to `6.00e-5` (DLMS `D=4`) — a `>1,350×` improvement.

## Optional Extensions Supported
- Complex QPSK modulation via Hermitian inner product (`y = w^H x`, `w += mu * conj(e) * x`).
- Decision-directed mode (`dd_mode = 1`, `train_en = 0` in RTL) using hard-decision BPSK target `sgn(y)`.
- Configurable `NUM_TAPS`, `DATA_W`, `EXTRA_W_FRAC`, `PIPELINED`, and `EXTRA_DELAY`.
