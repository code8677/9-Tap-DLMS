# DLMS Theory Reference

## Selected Canonical Indexing Convention
We standardize on the Long, Ling & Proakis (1989) formulation across Python, documentation, and RTL:

$$w_k(n+1) = w_k(n) + \mu\,e^*(n - D)\,x(n - D - k)$$

Relationship to the alternate indexing $w_k(n) = w_k(n-1) + \mu\,e(n - D_p)\,x(n - D_p - k)$:
substituting $n \leftarrow n + 1$ proves both are identical with $D = D_p - 1$. Under our chosen form:
- $D = 0$ is identically conventional LMS.
- $D = 1$ is 1-cycle delayed adaptation.
- $D = m_1 + m_2 + m_3$ equals the **exact** number of extra pipeline registers inserted into the error-feedback loop beyond the weight-accumulator register itself.

## Pipeline Latency vs. Adaptation Delay
- **Computational output latency ($L_{\text{out}}$):** $m_1 = 3$ clock cycles (cycles from $x(n)$ entering the MAC to $y(n)$ appearing on `y_out`).
- **Algorithmic adaptation delay ($D$):** $m_1 + m_2 + m_3 = 3 + 1 + 2 = 6$ clock cycles (plus optional `EXTRA_DELAY` registers).
- Critical alignment rule: `d(n)` must be delayed by $m_1 = 3$ cycles to meet `y(n)` at the subtractor, and `x_vec(n)` must be delayed by $m_1 + m_2 + 1 = 5$ cycles to meet `g_reg = mu * e(n)` at the gradient multipliers.

## Exact Mean-Stability Limit
From the delayed scalar characteristic equation $z^{D+1} - z^D + \mu\lambda_{\max} = 0$:

$$0 < \mu < \frac{2\sin\!\left(\frac{\pi}{2(2D+1)}\right)}{\lambda_{\max}}$$

At 20 dB SNR ($\lambda_{\max} = 3.0242$):
- `D = 0`: `0.6613`
- `D = 1`: `0.3307`
- `D = 2`: `0.2044`
- `D = 4`: `0.1148`
- `D = 6`: `0.0797`
- `D = 8`: `0.0610`

Stochastic gradient noise makes practical mean-square stability tighter than the mean limit (e.g., at `D = 4`, `μ = 0.08` diverged despite being below `0.1148`).
