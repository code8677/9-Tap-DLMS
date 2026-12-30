# LMS Theory Reference

## Signal & Error Definitions
For a 9-tap FIR adaptive equalizer with tap vector $\mathbf{w}(n)$ and delay-line input vector $\mathbf{x}(n) = [x(n), x(n-1), \dots, x(n-8)]^T$:

- **Filter output (Hermitian convention for complex compatibility):**
  $$y(n) = \mathbf{w}^H(n)\mathbf{x}(n) = \sum_{k=0}^{8} w_k^*(n)x(n-k)$$
  For real-valued BPSK signals, this simplifies to $y(n) = \sum_{k=0}^{8} w_k(n)x(n-k)$.
- **Training error:** $e(n) = d(n) - y(n)$, where $d(n) = s(n - \Delta)$ and $\Delta = 4$.
- **Cost function:** $J(\mathbf{w}) = E[|e(n)|^2] = \sigma_d^2 - 2\mathbf{p}^T\mathbf{w} + \mathbf{w}^T\mathbf{R}\mathbf{w}$.

## Stochastic Gradient Update
Replacing $\nabla_{\mathbf{w}} J = -2E[e^*(n)\mathbf{x}(n)]$ with the instantaneous estimate gives Widrow–Hoff LMS:

$$w_k(n+1) = w_k(n) + \mu\,e^*(n)\,x(n-k)$$

(For real BPSK: $w_k(n+1) = w_k(n) + \mu\,e(n)\,x(n-k)$.)

## Stability & Step-Size Trade-Off
- Mean-weight stability requires $0 < \mu < 2 / \lambda_{\max}$ (conservative sufficient bound: $0 < \mu < 2 / \operatorname{tr}(\mathbf{R})$).
- For $h = [0.9, 0.5, 0.3, 0.1]$ at 20 dB SNR ($\Delta = 4$): $\lambda_{\min} = 0.3829$, $\lambda_{\max} = 3.0242$, $\chi(\mathbf{R}) = 7.90$, $J_{\min} = 0.01956$ (`-17.09 dB`).
- Increasing $\mu$ speeds convergence but increases excess MSE (misadjustment $M \approx \frac{\mu}{2}\operatorname{tr}(\mathbf{R})$) and risks mean-square divergence during correlated signal bursts.
- Center-tap initialization ($w_4(0) = 1.0$) converged in `125` iterations vs. `248` for all-zero initialization at $\mu = 0.02, D = 4$ (`~2×` faster).
