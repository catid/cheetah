> **Navigation:** [← Chapter Index](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 1b — Cauchy & Tower Proofs →](01b-cauchy-and-tower-proofs.md)

# Chapter 1: Reed–Solomon Erasure Coding & Artin–Schreier Finite-Field Towers

> [!NOTE]
> **What you'll learn in this chapter (§1–§2):** How polynomial evaluation achieves Maximum Distance Separable (MDS) erasure recovery, Cheetah's canonical AUTO dispatch and Row-0/Col-0 Normalized Cauchy matrix with $`O(e^2)`$ Schechter inversion, and how Cheetah builds $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$ as iterated Artin–Schreier quadratic towers over standard primitive RS $`\mathbb{F}_{2^8}`$ (`0x11D`, generator `0x02`) with the self-inverse Pascal shift isomorphism to AES GFNI, 1-XOR Frobenius conjugation, 3-multiply Karatsuba, prepared 7-point Toom-2.5, and deferred `0x1D` carryless polynomial reduction.

---

## 1. Reed–Solomon Erasure Coding from Scratch

### 1.1 The Erasure Coding Problem

Suppose we protect $`K`$ equal-sized data shards $`D_0, D_1, \dots, D_{K-1}`$ (each of length $`S`$ bytes) against the loss ("erasure") of up to $`R`$ shards. An $`(N, K)`$ **erasure code** with $`N = K + R`$ produces $`R`$ parity shards $`P_0, \dots, P_{R-1}`$ so that **any** $`K`$ surviving shards out of $`N`$ reconstruct every missing shard bit-for-bit. A code achieving this optimal bound is **Maximum Distance Separable (MDS)**. Because every 1-, 2-, or 4-byte symbol lane across the $`S`$-byte buffers is processed independently in lockstep, coding reduces to mapping $`(d_0, \dots, d_{K-1}) \in \mathbb{F}^K`$ into $`(c_0, \dots, c_{N-1}) \in \mathbb{F}^N`$ over a finite field $`\mathbb{F}`$.

### 1.2 Polynomial Evaluation & MDS Recovery

Irving Reed and Gustave Solomon ([Reed & Solomon, 1960](08-references.md#ref-rs1960)) solved this via the polynomial root bound over any finite field $`\mathbb{F}`$ with $`\lvert\mathbb{F}\rvert \ge N`$: a nonzero polynomial of degree $`\lt K`$ has at most $`K - 1`$ roots in $`\mathbb{F}`$.

Fix $`N`$ **distinct** evaluation points $`\xi_0, \dots, \xi_{N-1} \in \mathbb{F}`$, partitioned into $`K`$ data points $`\xi_0, \dots, \xi_{K-1}`$ and $`R`$ parity points $`\xi_K, \dots, \xi_{N-1}`$.

1. **Systematic Encoding:** Given data symbols $`d_0, \dots, d_{K-1} \in \mathbb{F}`$, there is a unique polynomial $`f(x) \in \mathbb{F}[x]_{\lt K}`$ satisfying $`f(\xi_k) = d_k`$ ($`0 \le k \lt K`$). The parity symbols are $`p_r = f(\xi_{K+r})`$ ($`0 \le r \lt R`$). Because original data shards appear unmodified in the codeword, the code is **systematic**.
2. **Arbitrary Erasure Decoding (MDS Guarantee):** When up to $`R`$ shards are lost, pick any $`K`$-element surviving subset $`\mathcal{I}_K \subseteq \mathcal{I}_{\mathrm{surv}}`$. Lagrange interpolation (Chinese Remainder Theorem modulo $`\prod_{i \in \mathcal{I}_K}(x - \xi_i)`$) uniquely recovers $`f`$:

```math
f(x) = \sum_{i \in \mathcal{I}_K} c_i \prod_{\substack{j \in \mathcal{I}_K \\ j \neq i}} \frac{x - \xi_j}{\xi_i - \xi_j}.
```

Evaluating $`f(\xi_e)`$ at every erased index $`e \notin \mathcal{I}_{\mathrm{surv}}`$ recovers every missing shard identically. Two distinct degree-$`\lt K`$ polynomials cannot agree at $`K`$ points, proving the code is **exact MDS**.

<a id="13-why-direct-ok-r-matrix-coding-hits-a-wall"></a>
### 1.3 Why Direct $`O(KR)`$ Matrix Coding Hits a Wall & Canonical AUTO Dispatch

In direct matrix coding, systematic parity is computed as $`p_r = \sum_{j=0}^{K-1} G_{r, j} d_j`$, costing $`O(KR)`$ field multiplies per lane (and $`O(e_D^2)`$ to $`O(e_D^3)`$ scalar inversion plus $`O(K e_D)`$ vector multiplies to recover $`e_D`$ lost data shards). At wide shard counts (e.g., $`K = 24{,}576, R = 8{,}192`$), $`K R \approx 2.01 \times 10^8`$ multiplies per 2-byte lane overwhelms direct evaluation, motivating $`O(N(1 + \log\min(K, R)))`$ additive FFTs (§3–§4).

Cheetah's **canonical AUTO wire dispatch** selects direct matrix coding only where reading each data shard once in registers beats FFT workspace overhead:

| Regime | Canonical Condition | Algebraic Code |
| :--- | :--- | :--- |
| **No-Op Zero-Parity** | $`R = 0`$, $`1 \le K \le 2^{24}`$ | Zero parity bytes (`granularity = 1`; `resolved_engine` reports `DIRECT` for $`N \le 256`$, `PHILCH16` for $`256 \lt N \le 65{,}536`$, and `PHILCH32` for $`65{,}536 \lt N \le 2^{24}`$). |
| **Regime 0 (Direct $`\mathbb{F}_{2^8}`$)** | $`N \le 256`$, $`R \ge 1`$, and ($`R \le 4`$ or $`K \le 4`$) | RAID-5 pure XOR ($`R=1`$); projective RAID-6 ($`R=2`$, $`P_0`$ pure XOR, $`P_1`$ uses $`\mathtt{0x02}^j`$ field multiplies); Row-0/Col-0 Normalized Cauchy ($`R \ge 3`$). |
| **Regime 1 ($`\mathbb{F}_{2^8}`$ LCH)** | $`N \le 256`$, $`R \gt 4`$, $`K \gt 4`$ | Two-Profile Zero-`MidRateFull` $`\mathbb{F}_{2^8}`$ LCH-FFT (§3.5). |
| **Regime 0 (Direct $`\mathbb{F}_{2^{16}}`$)** | $`256 \lt N \le 65{,}536`$ and $`1 \le R \le 2`$ | RAID-5 pure XOR ($`R=1`$); Row-0/Col-0 Normalized Cauchy over $`\mathbb{F}_{2^{16}}`$ ($`R=2`$). |
| **Regime 2B (`PhiLCH16`)** | $`256 \lt N \le 65{,}536`$ and $`R \ge 3`$ | Subfield-Collapsed Quadratic Tower-LCH (§4.1). |
| **Regime 2B (`PhiLCH32`)** | $`65{,}536 \lt N \le 2^{24}`$ and $`R \ge 1`$ | Double-Subfield-Collapsed Quartic Tower-LCH (§4.3). |

*(Unlike XOR-only RAID-5, projective RAID-6 requires nonzero $`\mathbb{F}_{2^8}`$ field multipliers $`\mathtt{0x02}^j`$ on its second parity row $`P_1`$. Under Regime 0 $`\mathbb{F}_{2^8}`$ GFNI streaming, non-temporal stores engage when $`S \ge 262{,}144`$ or ($`S \ge 65{,}536`$ and $`N \ge 12`$) on eligible aligned outputs with a single source batch of $`\le 32`$ sources — an engineering policy with unchanged generator algebra.)*

#### Row-0 & Column-0 All-Ones Normalized Cauchy Matrix

Identifying integer index $`i \in [0, N)`$ with field element $`\iota(i) \in \mathbb{F}_{2^b}`$ via its binary representation ($`0 \mapsto 0`$, bitwise `xor` = $`\oplus`$), set $`x_r = \iota(K + r)`$ and $`y_j = \iota(j)`$ ($`y_0 = 0`$). Normalizing the raw Cauchy matrix $`C_{r, j} = (x_r \oplus y_j)^{-1}`$ by $`D_R = \mathrm{diag}(x_r / x_0)`$ and $`D_C = \mathrm{diag}(x_0 \oplus y_j)`$ yields:

```math
C'_{r, j} = \frac{x_r \, (x_0 \oplus y_j)}{x_0 \, (x_r \oplus y_j)} \qquad (0 \le r < R,\; 0 \le j < K).
```

- **Zero-Multiply Row $`0`$ & Column $`0`$:** $`C'_{0, j} = 1`$ (pure RAID-5 XOR on $`P_0`$) and $`C'_{r, 0} = 1`$ (pure XOR for $`D_0`$ across all parities), removing $`K + R - 1`$ generic multiplies per lane (**$`-32.5\%`$** on $`10+4`$, **$`-29.7\%`$** on $`16+4`$, **$`-40.0\%`$** on $`10+3`$).
- **Exact MDS:** Because $`D_R`$ and $`D_C`$ have strictly nonzero diagonals ($`x_r \ne 0`$, $`x_0 \oplus y_j \ne 0`$) and every square minor of $`C`$ is nonsingular, every square minor of $`C' = D_R C D_C`$ is nonsingular.

<a id="algo-01"></a>
#### Unit-Row-0 Low-Erasure Fastpaths, $`O(e^2)`$ Schechter Inversion & $`O(e K)`$ Merged Repair

Whenever $`G_{0, j} = 1`$ for all $`j \in [0, K)`$ (RAID-5, projective RAID-6, and Normalized Cauchy $`C'`$):

1. **Single Data Erasure ($`e_D = 1`$, surviving $`P_0`$):** $`D_a = P_0 \oplus \bigoplus_{j \ne a} D_j`$ (**`0` multiplies**).
2. **Double Data Erasure ($`e_D = 2`$, surviving $`P_0, P_r`$):** Forming residuals $`S_0 = P_0 \oplus \bigoplus_{j \notin \{a, b\}} D_j = D_a \oplus D_b`$ and $`S_r = P_r \oplus \bigoplus_{j \notin \{a, b\}} G_{r, j} D_j = G_{r, a} D_a \oplus G_{r, b} D_b`$, setting $`d = (G_{r, a} \oplus G_{r, b})^{-1}`$ yields $`D_b = d (S_r \oplus G_{r, a} S_0)`$ and $`D_a = S_0 \oplus D_b`$ (**2 post-residual multiplies + 2 XORs** per lane).

**Theorem 1.1 (Schechter–Cauchy $`O(e^2)`$ Inversion & $`O(e K)`$ Merged Repair, [Schechter, 1959](08-references.md#ref-schechter1959)).** *Given $`e \le R`$ erased data indices $`\mathcal{J} = \{j_0, \dots, j_{e-1}\}`$, surviving data indices $`\mathcal{S} = [0, K) \setminus \mathcal{J}`$, and $`e`$ surviving parity rows $`\mathcal{R} = \{r_0, \dots, r_{e-1}\}`$, define monic nodal polynomials $`A(z) = \prod_{u=0}^{e-1}(z \oplus x_{r_u})`$ and $`B(z) = \prod_{v=0}^{e-1}(z \oplus y_{j_v})`$ and scalar weights*

```math
\alpha_v := \frac{A(y_{j_v})}{(x_0 \oplus y_{j_v})\, B'(y_{j_v})}, \qquad \beta_u := \frac{x_0 \, B(x_{r_u})}{x_{r_u} \, A'(x_{r_u})}, \qquad \gamma_s := (x_0 \oplus y_s)\, \frac{B(y_s)}{A(y_s)} \quad (s \in \mathcal{S}).
```

*Then the exact $`e \times e`$ inverse and merged recovery matrix $`M := (C'_{\mathcal{R}, \mathcal{J}})^{-1} C'_{\mathcal{R}, \mathcal{S}}`$ satisfy:*

```math
\big(C'_{\mathcal{R}, \mathcal{J}}\big)^{-1}_{v, u} = \frac{\alpha_v \, \beta_u}{x_{r_u} \oplus y_{j_v}}, \qquad M_{v, s} = \frac{\alpha_v \, \gamma_s}{y_{j_v} \oplus y_s},
```

*requiring $`O(e^2)`$ scalar inversion setup (using [Montgomery, 1987](08-references.md#ref-montgomery1987) batch inversion) and $`O(e K)`$ merged repair setup rather than $`O(e^3)`$ Gaussian elimination and $`O(e^2 K)`$ matrix-matrix multiplication.* (*Full proof in [Ch. 1b §1](01b-cauchy-and-tower-proofs.md#1-proof-of-theorem-11-schechtercauchy-inversion--merged-repair).*)

---

## 2. Binary Finite Fields & Artin–Schreier Towers

In characteristic $`2`$, $`a + b = a - b = a \oplus b`$, $`(a \oplus b)^{2^k} = a^{2^k} \oplus b^{2^k}`$ (**Freshman's Dream**), and the Frobenius map $`\phi_k(x) := x^{2^k}`$ is a field automorphism.

<a id="sec-2-1"></a>
### 2.1 Base Field $`\mathbb{F}_{2^8}`$ (`0x11D`) & Self-Inverse Pascal Shift Isomorphism

Cheetah builds all larger fields over the standard primitive Reed–Solomon byte field (with primitive generator $`g = x = \mathtt{0x02}`$ of full multiplicative order $`255`$):

```math
\mathbb{F}_{2^8} = \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) \qquad (\mathtt{0x11D}).
```

- **Absolute Trace:** $`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(a) := \bigoplus_{r=0}^{7} a^{2^r} \in \{0, 1\}`$ is $`\mathbb{F}_2`$-linear and splits $`\mathbb{F}_{2^8}`$ into the 7-dimensional Artin–Schreier image $`H_0 = \{x^2 \oplus x\}`$ ($`\mathrm{Tr} = 0`$) and its coset $`H_1 = \alpha \oplus H_0`$ ($`\mathrm{Tr} = 1`$). The canonical trace-1 element is $`\alpha = x^5 = \mathtt{0x20}`$.
- **Quadratic Subfield $`\mathbb{F}_4 \subset \mathbb{F}_{2^8}`$:** $`\mathbb{F}_4 = \{\mathtt{0x00}, \mathtt{0x01}, \zeta_4, \zeta_4^2\}`$ where $`\zeta_4 = \mathtt{0xD7}`$, $`\zeta_4^2 = \mathtt{0xD6} = \zeta_4 \oplus 1`$, and $`\zeta_4^3 = 1`$.
- **Self-Inverse Pascal Shift Isomorphism (`0x11D` $`\leftrightarrow`$ `0x11B`):** Substituting $`x \mapsto x \oplus 1`$ in $`\mathbb{F}_2[x]`$ maps the primitive RS modulus exactly to the AES modulus used by hardware GFNI instructions:

```math
(x \oplus 1)^8 \oplus (x \oplus 1)^4 \oplus (x \oplus 1)^3 \oplus (x \oplus 1)^2 \oplus 1 = x^8 \oplus x^4 \oplus x^3 \oplus x \oplus 1 \qquad (\mathtt{0x11D} \longleftrightarrow \mathtt{0x11B}).
```

Because $`(x \oplus 1) \oplus 1 = x`$, the induced $`8 \times 8`$ upper-triangular Pascal matrix $`T = \mathtt{0xFFAACC88F0A0C080}`$ is an exact **involution** ($`T = T^{-1}`$). Constant planar multiplies over `0x11D` execute in a single `VGF2P8AFFINEQB` instruction via the precomputed 256-entry matrix table $`M_c = T \cdot M^{\mathrm{AES}}_{T(c)} \cdot T`$, while dynamic GFNI multiplies and inversions conjugate cleanly via $`T`$ in 1–2 instructions.
- **Deferred Carryless Reduction (AArch64 NEON `PMULL.P8`):** Because modular reduction by $`f(x) = x^8 + x^4 + x^3 + x^2 + 1`$ (remainder `0x1D`, degree $`4`$) is $`\mathbb{F}_2`$-linear,

```math
\bigoplus_j \big(a_j b_j \bmod f\big) = \left(\bigoplus_j a_j b_j\right) \bmod f.
```

Unreduced byte products have degree $`\le 14`$, so baseline ARMv8.0-A `PMULL.P8` accumulates XOR sums directly in 16-bit lanes and performs a 2-step `0x1D` carryless reduction once per accumulated plane (without requiring `+crypto` `PMULL.P64`).

<a id="sec-2-2"></a>
### 2.2 Quadratic Artin–Schreier Tower $`\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)`$

For $`N \gt 256`$, Cheetah defines $`\mathbb{F}_{2^{16}}`$ as a degree-2 Artin–Schreier extension ([Artin & Schreier, 1927](08-references.md#ref-as1927); formally proved in `TowerLchShardEc.artinSchreier_irreducible_and_frobenius`):

```math
\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u] / (u^2 + u + \alpha), \qquad \mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = 1 \quad (\text{canonical } \alpha = \mathtt{0x20}).
```

```mermaid
flowchart BT
    F2["GF(2) = {0, 1} (bits / XOR)"]
    F4["GF(4) = {0, 1, 0xD7, 0xD6} (z^2 + z + 1 = 0)"]
    F8["GF(2^8) = GF(2)[x] / (0x11D) (1 byte, gen 0x02)"]
    F16["GF(2^16) = GF(2^8)[u] / (u^2 + u + 0x20) (2 bytes: a0 + a1*u)"]
    F32["GF(2^32) = GF(2^16)[v] / (v^2 + v + 0x2000) (4 bytes: a0 + a1*u + a2*v + a3*uv)"]
    F2 -->|"deg 2"| F4
    F4 -->|"deg 4"| F8
    F8 -->|"deg-2 Artin-Schreier; phi_8(u) = u + 1 (1 XOR)"| F16
    F16 -->|"deg-2 Artin-Schreier; phi_16(v) = v + 1 (2 XORs)"| F32
```

Writing $`a = a_0 + a_1 u`$ ($`a_0, a_1 \in \mathbb{F}_{2^8}`$), the condition $`\mathrm{Tr}(\alpha) = 1`$ yields $`u^{2^8} = u + 1`$ and three direct shortcuts:

1. **1-XOR Frobenius, Relative Trace & Recursive Norm Inverse:**

```math
\phi_8(a) = (a_0 \oplus a_1) + a_1 u, \qquad \mathrm{Tr}_{16/8}(a) = a_1, \qquad N_{16/8}(a) = a_0(a_0 \oplus a_1) \oplus \alpha a_1^2 \in \mathbb{F}_{2^8}, \qquad a^{-1} = \frac{\phi_8(a)}{N_{16/8}(a)}.
```

2. **Pre-Folded 3-Multiply Karatsuba Constant Product:** For fixed $`w = w_0 + w_1 u`$, precomputing $`(K_0, K_1, K_2) = (w_0, \alpha w_1, w_0 \oplus w_1)`$ gives:

```math
p_0 = a_0 K_0, \quad p_1 = a_1 K_1, \quad p_2 = (a_0 \oplus a_1) K_2, \qquad a w = (p_0 \oplus p_1) + (p_0 \oplus p_2) u
```

(**3 byte multiplies + 3 XORs** per general constant; **2 decoupled byte multiplies + 0 overhead XORs** whenever $`w \in \mathbb{F}_{2^8}`$, partitioning $`\mathbb{F}_{2^{16}}`$ into 15 sparse-constant classes).

   - **Deferred-$`\alpha`$ 3-Accumulator & Split-Half `64B-Altmap` Vectorization:** For multi-source inner products $`Y = \bigoplus_{j=0}^{K-1} w_j X_j`$, accumulating $`A_0 = \bigoplus_j w_{j,0} x_{j,0}`$, $`A_1 = \bigoplus_j w_{j,1} x_{j,1}`$, and $`A_2 = \bigoplus_j (w_{j,0} \oplus w_{j,1})(x_{j,0} \oplus x_{j,1})`$ across three independent chains defers $`\alpha`$ to a single end-of-$`K`$ fold $`Y = (A_0 \oplus \alpha A_1) + (A_0 \oplus A_2) u`$ (`0` scalar $`\alpha w_{j,1}`$ pre-multiplies, $`1.50 + 1/(2K)`$ GFNI/B). On `64B-Altmap` registers $`y = [y_{\mathrm{lo}} \mid y_{\mathrm{hi}}]`$ (`32 B` each in one `512`-bit vector), $`\mathbb{F}_2`$-linearity of byte-affine GFNI matrices ($`M(K_0 \oplus K_2) = M(K_0) \oplus M(K_2)`$) evaluates $`w y`$ in **two `VGF2P8AFFINEQB` instructions + one `32 B` lane swap** (`0` output shuffles) via per-half matrices $`M_{\mathrm{same}} = [M(K_0) \mid M(K_2)]`$ and $`M_{\mathrm{cross}} = [M(K_1) \mid M(K_0 \oplus K_2)]`$; similarly, on ARM64 NEON/SVE2, $`\mathbb{F}_2`$-linearity of nibble splitting ($`\mathrm{nib}(x_0 \oplus x_1) = \mathrm{nib}(x_0) \oplus \mathrm{nib}(x_1)`$) eliminates third-plane nibble-mask/shift instructions (`VTBL-3Ac`).

<a id="sec-2-3"></a>
### 2.3 Degree-4 Iterated Quadratic Tower $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta)`$

Stacking a second Artin–Schreier step yields $`\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta)`$ with $`\mathrm{Tr}_{16/2}(\beta) = 1`$. Selecting $`\beta = \alpha u = \mathtt{0x2000}`$ over `0x11D` makes $`\delta(\beta) := \bigoplus_{r=0}^7 \beta^{2^r} = u \oplus 1`$ identically (since the quadratic elementary symmetric sum $`e_2(\alpha, \dots, \alpha^{128}) = 1`$ for $`\alpha = \mathtt{0x20}`$, whose minimal polynomial is $`X^8 + X^7 + X^6 + X^5 + X^4 + X + 1`$), giving sparse Frobenius actions (formalized in `TowerLchShardEc.phiLCH32_quartic_frobenius_and_W24_maps` and `TowerLchShardEc.canonical_0x11D_0x20_0x2000_tower_frobenius`):

```math
\phi_8(v) = v \oplus u \oplus 1, \qquad \phi_{16}(v) = v \oplus 1, \qquad \phi_8(a_0, a_1, a_2, a_3) = \big(a_0 \oplus a_1 \oplus a_2 \oplus (1 \oplus \alpha) a_3,\; a_1 \oplus a_2 \oplus a_3,\; a_2 \oplus a_3,\; a_3\big),
```

```math
\phi_{16}(a_0, a_1, a_2, a_3) = (a_0 \oplus a_2,\; a_1 \oplus a_3,\; a_2,\; a_3).
```

On the 24-dimensional evaluation subspace $`W_{24} = \{a_0 + a_1 u + a_2 v : a_i \in \mathbb{F}_{2^8}\} = s_{16}^{-1}(\mathbb{F}_{2^8})`$ (where $`a_3 = 0`$, while payload symbols remain full 32-bit elements), both $`\phi_8`$ and $`\phi_{16}`$ cost zero multiplications.

<a id="prop-toom25"></a>
#### Tower-Native 5-Const-Mul 7-Point Toom-2.5 Multiplication in $`\mathbb{F}_{2^{32}}`$

Nested $`3 \times 3`$ Karatsuba in $`\mathbb{F}_{2^{32}}`$ costs $`9`$ byte multiplies per symbol. For multi-output linear combinations $`Y_r = \bigoplus_j w_{r, j} X_j`$ on the canonical tower $`(\alpha, \beta) = (\mathtt{0x20}, \mathtt{0x2000})`$, univariate embedding cuts bilinear inner products from **$`9`$ to $`7`$ byte multiplies** per source–output pair.

**Proposition 2.1 (Tower-Native 7-Point Toom-2.5 Isomorphism in $`\mathbb{F}_{2^{32}}`$).** *With $`\alpha = \mathtt{0x20}`$, $`\alpha^{-1} = \mathtt{0x6C}`$, $`\gamma := \sqrt{\alpha} = \mathtt{0x2E}`$, $`\zeta = \mathtt{0xD7} \in \mathbb{F}_4 \setminus \{0, 1\}`$, and $`U(t) := \alpha^{-1}(t^2 + t)`$, substituting $`u = U(v)`$ induces the ring isomorphism*

```math
\mathbb{F}_{2^{32}} \cong \mathbb{F}_{2^8}[t] / \big(U(t)^2 + U(t) + \mathtt{0x20}\big), \qquad a = a_0 + a_1 u + a_2 v + a_3 u v \longmapsto P_a(t) := a_0 + a_1 U(t) + t\big(a_2 + a_3 U(t)\big).
```

*Evaluating $`P_a(t)`$ at the seven distinct points $`t \in \{0,\; 1,\; \infty,\; \mathtt{0xD7},\; \mathtt{0xD6},\; \mathtt{0x2E},\; \mathtt{0x2F}\}`$ (scaling the $`\infty`$ coordinate to $`e_2 = a_3`$) costs **5 constant $`\mathbb{F}_{2^8}`$ multiplies** over $`\{\mathtt{0x6C}, \mathtt{0xD7}, \mathtt{0x2E}\}`$ per input vector, **7 pointwise byte products** per source–output pair, and one fixed $`4 \times 7`$ linear reconstruction $`M_{\mathrm{rec}}`$ (**18 constant-multiply terms** total, amortized once per output strip). Prepared repair plans pre-evaluate and pack all 7 coefficient planes (8 destinations per group) once across stripes; custom non-canonical towers fall back to Karatsuba or Sub16.* (*Exact evaluation equations, $`M_{\mathrm{rec}}`$ matrix, and full proof in [Ch. 1b §2](01b-cauchy-and-tower-proofs.md#2-proof-of-proposition-21-7-point-toom-25-in-gf232).*)

---

> **Navigation:** [← Chapter Index](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 1b — Cauchy & Tower Proofs →](01b-cauchy-and-tower-proofs.md)
