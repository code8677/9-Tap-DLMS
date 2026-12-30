# Phase 1: Mathematical Foundation — 9-Tap Pipelined DLMS Adaptive Equalizer

> [!NOTE]
> This document completes **Phase 1: Mathematical Understanding** only. No Python or Verilog code has been written yet. Every numerical value below (convolution outputs, Wiener weights, autocorrelation eigenvalues, stability limits, and step-by-step LMS/DLMS traces) has been numerically verified for accuracy.

---

## 1. The Real-World Problem and What an Adaptive Equalizer Is

In a digital communication link, a transmitter sends discrete symbols $s(n)$ (for BPSK, $s(n) \in \{-1, +1\}$) across a physical medium such as a wireless channel, copper trace, or coaxial cable. Reflections from buildings, impedance mismatches, or bandwidth limits cause **multiple delayed, attenuated copies** of each transmitted symbol to arrive at the receiver—a phenomenon called **multipath propagation**.

The received signal becomes a smeared combination of the current symbol and several past symbols, plus thermal noise $v(n)$. An **adaptive equalizer** is a discrete-time digital filter at the receiver whose tap weights automatically adjust themselves to **invert (undo) the channel distortion** and suppress noise, recovering a clean estimate $y(n) \approx s(n - \Delta)$ of the transmitted symbol stream without requiring prior knowledge of the channel.

```mermaid
flowchart LR
    S["Tx Symbols s(n) in {-1,+1}"] --> CH["Multipath Channel h(z)"]
    CH --> ADD(("+"))
    N["AWGN v(n)"] --> ADD
    ADD --> X["Received x(n)"]
    X --> EQ["9-Tap Adaptive FIR Equalizer w(n)"]
    EQ --> Y["Output y(n)"]
    Y --> DEC["Slicer / Sign(y(n))"]
    DEC --> SH["Recovered s_hat(n-Delta)"]
    Y --> ERR(("+ / -"))
    D["Desired Training d(n) = s(n-Delta)"] --> ERR
    ERR --> E["Error e(n)"]
    E -->|"Delayed by D cycles"| UPD["DLMS Weight Update"]
    UPD -->|"Updated w(n+1)"| EQ
```

**End-to-end 8-step system chain:**
1. Generate random BPSK symbols $s(n) \in \{-1, +1\}$ (known training sequence first, then test sequence).
2. Convolve $s(n)$ with the multipath channel impulse response $h = [h_0, h_1, \dots, h_{L_h-1}]$.
3. Add white Gaussian noise $v(n) \sim \mathcal{N}(0, \sigma_v^2)$ at a specified SNR.
4. Feed the distorted sample stream $x(n)$ into the 9-tap adaptive FIR equalizer delay line.
5. Compute the equalization error $e(n) = d(n) - y(n)$ against the delayed reference $d(n) = s(n - \Delta)$.
6. Update the 9 filter weights using the Delayed LMS (DLMS) rule with explicit adaptation delay $D$.
7. Slice the equalized output $\hat{s}(n - \Delta) = \operatorname{sgn}(y(n))$ to recover binary decisions.
8. Evaluate MSE, convergence time, steady-state error, and BER across SNR, $\mu$, and $D$.

---

## 2. How a Multipath Channel Distorts the Signal

A discrete-time baseband multipath channel is modeled as an FIR filter of length $L_h$ followed by AWGN:

$$x(n) = \sum_{m=0}^{L_h - 1} h_m \, s(n - m) + v(n)$$

For our initial reference channel:

$$h = [0.9,\; 0.5,\; 0.3,\; 0.1] \quad (L_h = 4)$$

$$x(n) = \underbrace{0.9\,s(n)}_{\text{main cursor}} + \underbrace{0.5\,s(n-1) + 0.3\,s(n-2) + 0.1\,s(n-3)}_{\text{postcursor ISI}} + v(n)$$

**Key verified properties of $h = [0.9, 0.5, 0.3, 0.1]$:**

| Property | Formula | Value | Engineering Meaning |
|---|---|---|---|
| Channel energy | $\|h\|_2^2 = \sum h_m^2$ | `1.16` | Received signal power $\sigma_x^2 = 1.16\,\sigma_s^2 = 1.16$ (for BPSK, $\sigma_s^2 = 1$) |
| Peak received amplitude | $\sum \|h_m\|$ | `1.80` | **Exceeds Q1.15 range $[-1, +1)$** — critical for fixed-point design |
| Main cursor magnitude | $\|h_0\|$ | `0.90` | Desired symbol contribution at $m = 0$ |
| Worst-case ISI sum | $\sum_{m=1}^{3} \|h_m\|$ | `0.90` | Maximum destructive interference from prior symbols |
| Noiseless eye margin | $\|h_0\| - \sum_{m=1}^{3} \|h_m\|$ | **`0.00`** | **Eye is completely closed even at infinite SNR** |
| Frequency magnitude range | $\min / \max \|H(e^{j\omega})\|$ | `0.60` / `1.80` | 9.54 dB amplitude distortion (3:1 spectral tilt) |
| Z-domain roots of $H(z)$ | $0.9z^3 + 0.5z^2 + 0.3z + 0.1 = 0$ | `|z| = 0.5224, 0.5224, 0.4071` | All strictly inside unit circle → **minimum-phase** channel |

**AWGN variance for target SNR:**
Defined relative to the received signal power $\sigma_x^2 = \|h\|_2^2 \sigma_s^2$:

$$\text{SNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{\sigma_x^2}{\sigma_v^2}\right) \implies \sigma_v^2 = \sigma_x^2 \cdot 10^{-\text{SNR}_{\text{dB}}/10}$$

For $h = [0.9, 0.5, 0.3, 0.1]$ ($\sigma_x^2 = 1.16$):
- At `SNR = 20 dB`: $\sigma_v^2 = 0.01160$ ($\sigma_v \approx 0.1077$).
- At `SNR = 10 dB`: $\sigma_v^2 = 0.11600$ ($\sigma_v \approx 0.3406$).

---

## 3. What Is Inter-Symbol Interference (ISI)?

**ISI** occurs when energy from neighboring symbols spills into the sampling instant of the current symbol, shrinking or closing the decision margin around $0$.

### Numerical Example of Complete Eye Closure (Zero Noise)

Suppose the transmitter sends the sequence $[s(0), s(1), s(2), s(3)] = [-1, -1, -1, +1]$ through $h = [0.9, 0.5, 0.3, 0.1]$ with **zero noise** ($v(n) = 0$):

$$x(3) = 0.9(+1) + 0.5(-1) + 0.3(-1) + 0.1(-1) = 0.9 - 0.5 - 0.3 - 0.1 = 0.0$$

The receiver wanted to detect $s(3) = +1$, yet it observes **exactly `0.0`** — right on the BPSK decision boundary! Even the tiniest negative noise sample flips the detected bit from `+1` to `-1`. By contrast, if $[s(0), s(1), s(2), s(3)] = [+1, +1, +1, +1]$, the receiver observes `x(3) = +1.8`. So instead of two crisp levels $\{-1, +1\}$, the received signal smears across the entire interval $[-1.8, +1.8]$.

---

## 4. Why Is a 9-Tap FIR Filter Needed?

An exact zero-forcing inverse $W_{\text{ZF}}(z) = 1 / H(z)$ of an FIR multipath channel is an **Infinite Impulse Response (IIR)** filter, because dividing by a polynomial creates poles. In practice, we approximate $z^{-\Delta}/H(z)$ using a finite-length **FIR** filter (guaranteed stable and straightforward to pipeline in hardware):

$$y(n) = \sum_{k=0}^{N-1} w_k(n)\, x(n - k), \qquad N = 9$$

### Why 9 Taps Specifically (Symmetric 4 + 1 + 4 Layout)?

An equalizer with center tap $k = 4$ and training delay $\Delta = 4$ provides:

| Tap indices | Count | Role |
|---|---|---|
| $k = 0, 1, 2, 3$ | 4 | **Precursor taps** (cancel energy arriving *before* the main cursor — essential for non-minimum-phase channels) |
| $k = 4$ | 1 | **Center (main-cursor) tap** (initialized to `w_4 = 1.0`, matching an identity pass-through $y(n) = x(n - 4)$) |
| $k = 5, 6, 7, 8$ | 4 | **Postcursor taps** (cancel trailing multipath echoes arriving *after* the main cursor) |

### Delay-Line Architecture

Each tap $k$ multiplies the sample delayed by $k$ clock cycles, $x(n-k)$, by its adaptive weight $w_k(n)$:

```mermaid
flowchart LR
    X0["x(n)"] --> D1["z^-1"] --> D2["z^-1"] --> D3["z^-1"] --> D4["z^-1"]
    D4 --> D5["z^-1"] --> D6["z^-1"] --> D7["z^-1"] --> D8["z^-1"]
    X0 --> M0["* w0(n)"]
    D1 --> M1["* w1(n)"]
    D2 --> M2["* w2(n)"]
    D3 --> M3["* w3(n)"]
    D4 --> M4["* w4(n)"]
    D5 --> M5["* w5(n)"]
    D6 --> M6["* w6(n)"]
    D7 --> M7["* w7(n)"]
    D8 --> M8["* w8(n)"]
    M0 & M1 & M2 & M3 & M4 & M5 & M6 & M7 & M8 --> SUM["Sum (9-input adder tree)"]
    SUM --> Y["y(n)"]
```

### Optimal Wiener (MMSE) Solution — Proving 9 Taps Is Sufficient

Minimizing $J(\mathbf{w}) = E[|d(n) - \mathbf{w}^T\mathbf{x}(n)|^2]$ yields the Wiener–Hopf equation $\mathbf{R}\mathbf{w}^* = \mathbf{p}$, where $\mathbf{R} = E[\mathbf{x}(n)\mathbf{x}^T(n)]$ is the $9 \times 9$ Toeplitz autocorrelation matrix and $\mathbf{p} = E[d(n)\mathbf{x}(n)]$ is the cross-correlation vector.

For $h = [0.9, 0.5, 0.3, 0.1]$ (noiseless), the first 5 lags of $r_x(\ell) = \sum_m h_m h_{m+\ell}$ are:

$$r_x(0) = 1.16,\; r_x(1) = 0.63,\; r_x(2) = 0.32,\; r_x(3) = 0.09,\; r_x(\ell \ge 4) = 0$$

This gives $\operatorname{tr}(\mathbf{R}) = 9 \times 1.16 = 10.44$, eigenvalues $\lambda_{\min} = 0.3713$, $\lambda_{\max} = 3.0126$, and eigenvalue spread $\chi(\mathbf{R}) = \lambda_{\max}/\lambda_{\min} = 8.1139$.

Optimal 9-tap Wiener weights and residual MSE $J_{\min}$ across training delay $\Delta$:

| $\Delta$ | $J_{\min}$ (noiseless) | Key optimal weights $\mathbf{w}^*$ | Insight |
|---|---|---|---|
| `0` | `0.000004` | `[1.1111, -0.6173, -0.0274, 0.0975, 0.0235, -0.0425, 0.0051, 0.0087, -0.0028]` | Because $h$ is minimum-phase, its inverse is purely causal — all 9 taps work as postcursor taps. |
| `2` | `0.000051` | `[0.0, 0.0, 1.1110, -0.6173, -0.0271, 0.0973, 0.0229, -0.0420, 0.0090]` | 2 precursor + 6 postcursor taps; negligible residual ISI. |
| **`4`** | **`0.001228`** | `[-0.0001, 0.0, 0.0003, 0.0001, 1.1096, -0.6162, -0.0241, 0.0956, 0.0025]` | Standard **center-tap** layout (`w_4(0) = 1.0`). Works for *both* minimum-phase and non-minimum-phase channels; achieves `-29.1 dB` residual MSE noiseless. |

With AWGN and $\Delta = 4$:
- At `SNR = 20 dB`: $J_{\min} = 0.01956$ ($\operatorname{tr}(\mathbf{R}) = 10.5444$, $\lambda_{\max} = 3.0242$).
- At `SNR = 10 dB`: $J_{\min} = 0.15169$ ($\operatorname{tr}(\mathbf{R}) = 11.4840$, $\lambda_{\max} = 3.1286$).

> [!IMPORTANT]
> **Critical fixed-point preview:** For $h = [0.9, 0.5, 0.3, 0.1]$, the optimal main tap is $w_4^* \approx +1.11$, and peak received input is $|x(n)| \le 1.80$ (even higher with AWGN). **Both exceed the signed Q1.15 range $[-1.0, +0.99997]$**. We will address this cleanly in our architecture decision below and in Phase 3 (either widen the Q-format to Q3.13/Q4.12 or apply documented input/reference scaling).

---

## 5. How Conventional LMS Corrects the Distortion

### 5.1 Cost Function and Steepest Descent

Define the error signal during training ($d(n) = s(n - \Delta)$):

$$e(n) = d(n) - y(n) = d(n) - \mathbf{w}^T(n)\mathbf{x}(n)$$

where $\mathbf{x}(n) = [x(n), x(n-1), \dots, x(n-8)]^T$ and $\mathbf{w}(n) = [w_0(n), \dots, w_8(n)]^T$.

The Mean Squared Error (MSE) is a convex quadratic bowl in $\mathbf{w}$:

$$J(\mathbf{w}) = E\!\left[|e(n)|^2\right] = \sigma_d^2 - 2\mathbf{p}^T\mathbf{w} + \mathbf{w}^T\mathbf{R}\mathbf{w}$$

Its exact gradient with respect to $\mathbf{w}$ is:

$$\nabla_{\mathbf{w}} J(\mathbf{w}) = -2\mathbf{p} + 2\mathbf{R}\mathbf{w} = -2\,E\!\left[e(n)\mathbf{x}(n)\right]$$

Steepest descent moves opposite to the gradient: $\mathbf{w}(n+1) = \mathbf{w}(n) - \frac{\mu}{2}\nabla_{\mathbf{w}} J(\mathbf{w})$.

### 5.2 Stochastic Gradient (LMS) Approximation

Because $\mathbf{R}$ and $\mathbf{p}$ are unknown in real time, **Widrow–Hoff LMS** replaces the expectation $E[e(n)\mathbf{x}(n)]$ with the single instantaneous sample product $e(n)\mathbf{x}(n)$:

$$w_k(n+1) = w_k(n) + \mu\, e(n)\, x(n - k), \qquad k = 0, 1, \dots, 8$$

**Note on complex-valued signals (e.g., future QPSK extension):**
With the Hermitian inner-product convention $y(n) = \mathbf{w}^H(n)\mathbf{x}(n) = \sum_k w_k^*(n)x(n-k)$ and $e(n) = d(n) - y(n)$, the Wirtinger gradient gives:
$$w_k(n+1) = w_k(n) + \mu\, e^*(n)\, x(n - k)$$
(If instead $y(n) = \mathbf{w}^T(n)\mathbf{x}(n)$ is used without conjugating $w_k$, the update uses $\mu\, e(n)\, x^*(n - k)$. Either way, for real-valued BPSK both reduce identically to $\mu\, e(n)\, x(n - k)$.)

### 5.3 Step Size $\mu$, Convergence, Stability, and Misadjustment

Transform the weight error $\mathbf{v}(n) = \mathbf{w}(n) - \mathbf{w}^*$ into the eigenvector basis of $\mathbf{R}$. Each mode $i$ decays as $(1 - \mu\lambda_i)^n$, so mean-weight convergence requires:

$$0 < \mu < \frac{2}{\lambda_{\max}}$$

Since $\lambda_{\max}$ is unknown in practice, a conservative hardware-friendly sufficient bound uses the total input power $\operatorname{tr}(\mathbf{R}) = N\,\sigma_x^2$:

$$0 < \mu < \frac{2}{\operatorname{tr}(\mathbf{R})} = \frac{2}{N\,\sigma_x^2}$$

For our noiseless channel $h = [0.9, 0.5, 0.3, 0.1]$:
- Exact spectral limit: $\mu_{\max} = 2 / 3.0126 = 0.6639$.
- Conservative trace limit: $2 / 10.44 = 0.1916$.
- (Note: mean-square convergence is strictly tighter than mean convergence, typically requiring $\mu$ well below $2/\operatorname{tr}(\mathbf{R})$ — e.g., $\mu \in [0.005, 0.05]$.)

**Fundamental LMS trade-off:**
- **Smaller $\mu$:** Slower convergence (time constant $\tau_i \approx 1 / (2\mu\lambda_i)$), but lower steady-state **excess MSE** (misadjustment $M \approx \frac{\mu}{2}\operatorname{tr}(\mathbf{R})$ for small $\mu$) and lower gradient noise.
- **Larger $\mu$:** Faster initial tracking, but higher steady-state MSE jitter; exceeding $\mu_{\max}$ makes weights diverge exponentially.
- **Eigenvalue spread $\chi(\mathbf{R}) = 8.11$:** Controls how much slower the weakest mode ($\lambda_{\min} = 0.371$) converges compared to the strongest mode ($\lambda_{\max} = 3.013$).

---

## 6. Difference Between LMS and DLMS (and Exact Indexing Convention)

### 6.1 Reconciling the Two Standard DLMS Indexing Conventions

Literature writes the delayed coefficient update in two equivalent ways that differ by a shift of `1` in the definition of $D$. Choosing **one** explicitly before coding prevents off-by-one bugs between Python and RTL:

| Convention | Update Equation | When $D = 0$ | Relationship |
|---|---|---|---|
| **Formulation A — Prompt reference** | $w_k(n) = w_k(n-1) + \mu\, e(n - D_p)\, x(n - D_p - k)$ | **Non-causal / algebraic loop** ($w(n)$ depends on $e(n)$, which depends on $w(n)$!) | $D_p = 1$ gives conventional LMS |
| **Formulation B — Standard Long, Ling & Proakis (1989) *(Selected)*** | $w_k(n+1) = w_k(n) + \mu\, e(n - D)\, x(n - D - k)$ | **Conventional LMS:** $w_k(n+1) = w_k(n) + \mu\, e(n)\, x(n - k)$ | $D = D_p - 1$ |

**Why we select Formulation B (`w_k(n+1) = w_k(n) + μ e(n-D) x(n-D-k)`):**
1. Substituting $n \leftarrow n+1$ in Formulation A literally yields Formulation B with $D = D_p - 1$, so the two describe the **exact same algorithm**.
2. In Formulation B, **`D = 0` is identically conventional LMS**, **`D = 1` is 1-cycle delayed adaptation**, and **`D > 1` adds configurable delay** — matching Section 4.4 of the specification directly without any special-case discontinuity at $D = 0$.
3. In hardware, $D$ equals the **exact number of extra pipeline register stages** placed inside the error-feedback loop (beyond the single inherent weight-storage register $w(n) \to w(n+1)$).

*(Note on other DLMS variants in literature: **Transpose-form / retimed DLMS** moves delay elements along the tap chain to decouple $D$ from tap count, and **Relaxed Look-Ahead DLMS (RD-LMS)** applies a sum-relaxation approximation over $LA$ steps to improve convergence at large $D$ at the cost of extra hardware. We use the exact, unapproximated standard direct-form DLMS (Formulation B) so every coefficient matches the mathematical reference bit-for-bit.)*

### 6.2 Side-by-Side Comparison: LMS vs. DLMS

| Feature | Conventional LMS ($D = 0$) | Delayed LMS ($D \ge 1$) |
|---|---|---|
| Update equation | $w_k(n+1) = w_k(n) + \mu e(n)x(n-k)$ | $w_k(n+1) = w_k(n) + \mu e(n-D)x(n-D-k)$ |
| Feedback-loop pipeline registers | `0` (entire loop must finish in 1 clock cycle) | `D` registers distributed across MAC, error, and update |
| Critical path | Very long (all arithmetic in series) | Short (single multiply or add stage) |
| Max clock frequency ($F_{\max}$) | Low | High (can increase several× on FPGA) |
| Throughput | 1 sample/cycle at *low* $F_{\max}$ | 1 sample/cycle at *high* $F_{\max}$ |
| Stability upper bound on $\mu$ | Tightest at large $D$ (for $D=0$: $\mu\lambda_{\max} < 2$) | Decreases as $D$ grows (Section 8.2) |
| Convergence speed | Fastest per iteration | Slightly slower per iteration; **much faster in wall-clock time** due to higher $F_{\max}$ |
| Extra hardware registers | None | Pipeline regs + alignment FIFOs for $d(n)$ and $x(n-k)$ |

---

## 7. Why DLMS Is Suitable for Pipelined Hardware

In **conventional LMS ($D = 0$)**, computing $w_k(n+1)$ from $w_k(n)$ forms a **zero-slack recursive feedback loop**. Because $e(n)$ depends on $y(n)$, which depends on $w_k(n)$, standard retiming **cannot** insert registers into the loop without changing the algorithm:

$$T_{\text{crit, LMS}} = T_{\text{mult}}(w \cdot x) + T_{\text{add\_tree}}(9\text{ taps}) + T_{\text{sub}}(d - y) + T_{\text{mult}}(\mu \cdot e) + T_{\text{mult}}((\mu e) \cdot x) + T_{\text{add}}(w + \Delta w)$$

In **DLMS**, we deliberately relax the update equation by introducing $D$ units of delay in the feedback path:

$$w_k(n+1) = w_k(n) + \mu\, e(n - D)\, x(n - D - k)$$

Those $D$ delay elements ($z^{-D}$) can be **retimed (moved forward)** and sliced across the slowest combinational operators inside the loop:
- $m_1$ pipeline stages inside the 9-tap MAC (multiplier register + pipelined adder tree),
- $m_2$ pipeline stage(s) at the error subtractor $e = d - y$,
- $m_3$ pipeline stages in the coefficient-update path ($\mu \cdot e$, $(\mu e) \cdot x$, optional $\Delta w$ register).

### Crucial Distinction: Computational Latency vs. Adaptation Delay

| Quantity | Formula | Meaning |
|---|---|---|
| **Computational output latency ($L_{\text{out}}$)** | $m_1$ cycles | Cycles between input sample $x(t)$ entering the MAC and its equalized output $y(t)$ appearing at the output port |
| **Algorithmic adaptation delay ($D$)** | $m_1 + m_2 + m_3$ cycles | Total extra register stages inside the error-feedback loop (excluding the weight register itself), appearing in $e(n - D)x(n - D - k)$ |

> [!WARNING]
> **Common interview trap:** Adding $m_1$ pipeline registers to the FIR filter without delaying $d(n)$ by $m_1$ and $x(n-k)$ by $m_1 + m_2 + \text{(stage before } x\text{-mult)}$ **breaks the gradient alignment**! You do **not** get DLMS — you get an incorrect mismatch between $e$ and $x$ that can fail to converge. Every alignment FIFO must match the exact pipeline cutset.

---

## 8. How the Coefficient Update Delay Works (Proof & Traces)

### 8.1 Exact Cycle-by-Cycle Timing Proof

Consider a concrete pipelined design with **$m_1 = 3$** (1 mult reg + 2 adder-tree stages), **$m_2 = 1$** (error reg), and **$m_3 = 2$** (1 reg after $\mu \cdot e$ + 1 reg after $(\mu e) \cdot x$). Thus $D = m_1 + m_2 + m_3 = 6$ and $L_{\text{out}} = m_1 = 3$.

Track sample $t$ launching at clock cycle $t$ with weight vector $w_k(t)$:

| Clock cycle | Operation executed during cycle | Register output ready at start of next cycle |
|---|---|---|
| $t$ | Multiply $w_k(t) \cdot x(t - k)$ | $p_k(t)$ in Multiplier Reg (`stage 1`) |
| $t + 1$ | Adder tree level 1 (9 → 5 → 3) | Partial sums in Adder Reg 1 (`stage 2`) |
| $t + 2$ | Adder tree level 2 (final sum) | **$y(t)$** in Output Reg (`stage 3` — **$L_{\text{out}} = 3$**) |
| $t + 3$ | Subtract $d(t) - y(t)$ *(using $d$ delayed by $m_1 = 3$)* | **$e(t)$** in Error Reg (`stage 4`) |
| $t + 4$ | Multiply $\mu \cdot e(t)$ | $g(t) = \mu e(t)$ in Scale Reg (`stage 5`) |
| $t + 5$ | Multiply $g(t) \cdot x(t - k)$ *(using $x$ delayed by $5$)* | $\Delta w_k(t)$ in Gradient Reg (`stage 6`) |
| $t + 6$ | Accumulate $w_k(t + 6) + \Delta w_k(t)$ | **$w_k(t + 7)$** latched into Weight Reg! |

Substitute $n = t + 6$ (so $t = n - 6$):

$$w_k(n + 1) = w_k(n) + \mu\, e(n - 6)\, x(n - 6 - k)$$

The algebraic equation holds **to the exact clock cycle** with $D = 6 = m_1 + m_2 + m_3$.

*(Note: For software/verification experiments where $D > D_{\text{pipe}}$, we add $D - D_{\text{pipe}}$ FIFO delay stages to the update path. For $D = 0$, the non-pipelined $D_{\text{pipe}} = 0$ architecture is required.)*

### 8.2 Effect of Adaptation Delay $D$ on Stability

For a single uncoupled mode with eigenvalue $\lambda$, the mean weight-error recursion is $v(n+1) = v(n) - \mu\lambda\, v(n - D)$. Its characteristic equation $z^{D+1} - z^D + \mu\lambda = 0$ crosses the unit circle at $|z| = 1$, yielding the **exact** linear-delay mean stability limit:

$$0 < \mu\lambda_{\max} < 2\sin\!\left(\frac{\pi}{2(2D + 1)}\right)$$

Verified stability limits for our noiseless channel $h = [0.9, 0.5, 0.3, 0.1]$ ($\lambda_{\max} = 3.0126$):

| Adaptation Delay $D$ | Max $(\mu\lambda_{\max})$ | Max $\mu$ (mean stability) | Relative penalty vs. $D = 0$ |
|---|---|---|---|
| `0` (LMS) | `2.0000` | `0.6639` | `1.00×` |
| `1` | `1.0000` | `0.3319` | `0.50×` |
| `2` | `0.6180` | `0.2052` | `0.31×` |
| `3` | `0.4450` | `0.1477` | `0.22×` |
| `4` | `0.3473` | `0.1153` | `0.17×` |
| `8` | `0.1845` | `0.0613` | `0.09×` |
| `12` | `0.1256` | `0.0417` | `0.06×` |

> [!TIP]
> At practical step sizes such as $\mu = 0.01\text{–}0.03$, even $D = 6$ or $D = 8$ remains comfortably inside the stability region, giving massive $F_{\max}$ gains with very small convergence penalty! (Remember that mean-square stability with stochastic gradient noise is tighter than the mean bound above, which is why Phase 2 will experimentally sweep $\mu$ and $D$.)

### 8.3 Verified Step-by-Step Numerical Trace ($D = 0, 1, 2$)

Setup:
- Channel: $h = [0.9, 0.5, 0.3, 0.1]$, noiseless ($v(n) = 0$)
- Symbols: $s = [+1, -1, +1, +1, -1, -1, +1, -1, +1, +1, -1, +1]$
- Received $x = s * h = [+0.9, -0.4, +0.7, +1.2, -0.2, -1.0, +0.2, -0.8, +0.6, +1.2, -0.2, +0.8]$
- Training delay $\Delta = 4$, so $d(n) = s(n - 4)$ for $n \ge 4$: $d(4)=+1, d(5)=-1, d(6)=+1, d(7)=+1$
- Initialization: $w_4 = 1.0$, all other taps `0.0` (training updates enabled once $n - D \ge 4$)
- Step size: $\mu = 0.1$ *(chosen large here purely so weight changes are easy to read by hand)*

**First update vector computed from sample $n = 4$** (identical for all $D$, just *applied* later!):
- $x_{4} = [x(4), x(3), x(2), x(1), x(0), 0, 0, 0, 0] = [-0.2, +1.2, +0.7, -0.4, +0.9, 0, 0, 0, 0]$
- $y(4) = 1.0 \times 0.9 = +0.9000$
- $e(4) = d(4) - y(4) = +1.0 - 0.9 = +0.1000$
- $\Delta\mathbf{w}(4) = 0.1 \times 0.1 \times \mathbf{x}_4 = [-0.0020,\; +0.0120,\; +0.0070,\; -0.0040,\; +0.0090,\; 0,\; 0,\; 0,\; 0]$

Notice *when* $\Delta\mathbf{w}(4)$ lands in $\mathbf{w}(n+1)$ across $D = 0, 1, 2$:

| $n$ | $d(n)$ | $D=0$: `y(n)` / `e(n)` | $D=0$: update source & `w_4(n+1)` | $D=1$: `y(n)` / `e(n)` | $D=1$: update source & `w_4(n+1)` | $D=2$: `y(n)` / `e(n)` | $D=2$: update source & `w_4(n+1)` |
|---|---|---|---|---|---|---|---|
| `4` | `+1` | `+0.9000` / `+0.1000` | `e(4)` → **`1.0090`** | `+0.9000` / `+0.1000` | hold → `1.0000` | `+0.9000` / `+0.1000` | hold → `1.0000` |
| `5` | `-1` | `-0.3984` / `-0.6016` | `e(5)` → `1.0331` | `-0.4000` / `-0.6000` | `e(4)` → **`1.0090`** | `-0.4000` / `-0.6000` | hold → `1.0000` |
| `6` | `+1` | `+0.6901` / `+0.3099` | `e(6)` → `1.0548` | `+0.6877` / `+0.3123` | `e(5)` → `1.0330` | `+0.7000` / `+0.3000` | `e(4)` → **`1.0090`** |
| `7` | `+1` | `+1.2283` / `-0.2283` | `e(7)` → `1.0274` | `+1.2344` / `-0.2344` | `e(6)` → `1.0549` | `+1.2086` / `-0.2086` | `e(5)` → `1.0330` |

*(Full vector at `n=5` for $D=0$: `y(5) = (-0.002)(-1.0) + (0.012)(-0.2) + (0.007)(1.2) + (-0.004)(0.7) + (1.009)(-0.4) = -0.3984`, updating `w(6) = [0.0582, 0.0240, -0.0652, -0.0461, 1.0331, -0.0541, 0, 0, 0]`. Notice how the `w_4 = 1.0090` transition shifts right by exactly 1 cycle for each increment of $D$!)*

---

## 9. Complete Mathematical Architecture of the 9-Tap DLMS Equalizer

```mermaid
flowchart TB
    subgraph INPUT["Input & Alignment"]
        XN["x(n)"] --> TDL["9-Tap Input Delay Line: x(n)..x(n-8)"]
        DN["d(n) = s(n-Delta)"] --> D_AL["Delay FIFO z^-m1"]
    end

    subgraph MAC["Pipelined 9-Tap MAC (m1 stages)"]
        TDL --> MULTS["9 Parallel Multipliers: w_k(n) * x(n-k)"]
        MULTS --> R1["Pipeline Regs (mult stage)"]
        R1 --> TREE["Pipelined 9-Input Adder Tree"]
        TREE --> R2["Output Reg: y(n - m1)"]
    end

    subgraph ERR["Error Unit (m2 stages)"]
        D_AL --> SUB["Subtractor: d - y"]
        R2 --> SUB
        SUB --> RE["Error Reg: e(n - m1 - m2)"]
    end

    subgraph UPD["Coefficient Update Unit (m3 stages)"]
        TDL --> X_AL["Sample Alignment FIFO z^-(m1+m2+s)"]
        RE --> SMU["Scale: mu * e"]
        SMU --> RGE["Pipeline Reg (mu*e)"]
        RGE --> GMULT["9 Parallel Multipliers: (mu*e) * x"]
        X_AL --> GMULT
        GMULT --> RDW["Pipeline Reg (delta_w)"]
        RDW --> WACC["9 Parallel Accumulators: w_k + delta_w_k"]
        WACC --> WREG["Weight Registers: w_k(n+1)"]
    end

    WREG -->|"Feedback to MAC"| MULTS
    R2 --> YOUT["Equalized Output y (latency L_out = m1)"]
```

### Complete Governing Equations (Selected Canonical Formulation)

| Block | Equation | Alignment / Timing |
|---|---|---|
| Channel (simulation) | $x(n) = \sum_{m=0}^{L_h - 1} h_m s(n - m) + v(n)$ | $L_h = 4$ initially |
| Desired reference | $d(n) = s(n - \Delta)$ | $\Delta = 4$ (matches center tap `w_4`) |
| 9-tap FIR filter | $y(n) = \sum_{k=0}^{8} w_k(n)\, x(n - k)$ | $w_k(0) = \delta_{k,4}$ (or all-zero comparison) |
| Error signal | $e(n) = d(n) - y(n)$ | Computed during training; optional $\hat{s} - y$ for decision-directed |
| DLMS weight update | $w_k(n+1) = w_k(n) + \mu\, e(n - D)\, x(n - D - k)$ | Active when $n - D \ge \Delta$; $D = m_1 + m_2 + m_3$ |
| Hard decision (BPSK) | $\hat{s}(n - \Delta) = \begin{cases}+1 & y(n) \ge 0\\ -1 & y(n) < 0\end{cases}$ | Used for BER calculation |
| Performance metrics | $\text{MSE} = \frac{1}{M}\sum |d(n)-y(n)|^2$, $\text{BER} = \frac{\text{bit errors}}{\text{total bits}}$ | Evaluated before & after equalization |

### Summary of Module Mapping (Preview for Phases 4–6)

1. `input_delay_line` → holds $x(n) \dots x(n-8)$.
2. `fixed_point_multiplier` → signed Q-format multiplier with documented bit growth, rounding, and saturation.
3. `mac_unit` → 9-tap multiplier array + adder tree (non-pipelined `m1=0` baseline vs. pipelined `m1=3` variant).
4. `error_calculator` → aligned subtraction $e = d - y$ with valid-signal tracking (`m2=0` or `1`).
5. `coefficient_update` → alignment FIFO for $x(n-k)$, $\mu \cdot e$ scaling, 9 gradient multipliers, weight accumulators with saturation/overflow flags, and reset to center-tap `w_4 = 1.0`.
6. `dlms_controller` → reset, training enable, valid pipeline, output-valid alignment, optional decision-directed mode.
7. `dlms_equalizer_9tap` & `dlms_equalizer_top` → structural integration supporting both non-pipelined reference (`D=0`) and pipelined DLMS (`D >= D_pipe`).

---

## Key Open Decisions Before Phase 2

1. **DLMS indexing convention:** Confirm **Formulation B** ($w_k(n+1) = w_k(n) + \mu e(n-D)x(n-D-k)$, where `D = 0` is conventional LMS).
2. **Fixed-point Q-format (preview for Phase 3):** Since $|x(n)|$ reaches `1.8` (plus noise) and $w_4^* \approx 1.11$ for `h = [0.9, 0.5, 0.3, 0.1]`:
   - *Option 1 (Recommended):* Use **Q3.13** (range `[-4, +4)`) for the 16-bit datapath (and Q3.21 for the 24-bit option) so symbols, channel peaks, noise, and optimal weights fit natively without artificial scaling — while also documenting Q1.15 with input/reference scaling as a comparison.
   - *Option 2:* Strictly stay in **Q1.15** by normalizing `x(n)` by `1/4` and `d(n)` by `1/4` (wait: to make `w_4* < 1`, `d(n)` must be scaled further, e.g., `x/2` and `d/4`, giving `w_4* ≈ 0.555`!).
3. **Training delay & initialization:** Confirm $\Delta = 4$ with center-tap init $w_4(0) = 1.0$ (and compare against all-zero init in Phase 2).
4. **Execution pace:** Should we proceed strictly phase-by-phase (Phase 2 Python DSP first, wait for your review, then Phase 3, etc.), or proceed sequentially through Phases 2–6 with full verification reports at each stage?
