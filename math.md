# Cheetah-RS Math in 5 Minutes

This guide explains the core mathematical ideas that let **Cheetah-RS** encode, repair, and self-heal Reed–Solomon stripes from **`2` to `16,777,216` (`2^24`) shards** at peak terabyte-per-second speeds with **zero extra parity bytes**.

- **Want every theorem & proof step by step?** Read **[math_details.md](math_details.md)**.
- **Want the 7-ISA SIMD kernels, cache tiling & Code-to-Math source map?** Read **[code_details.md](code_details.md)**.

---

## 1. Polynomial Erasure Coding & Normalized Cauchy (`N <= 256` or Low `R`)

To protect `K` equal-sized data shards `D_0, ..., D_{K-1}` (each `S` bytes) against up to `R` lost shards, Cheetah processes each 1-, 2-, or 4-byte symbol lane independently over a binary finite field `GF(2^b)` of size `2^b >= N = K + R`.

In the introductory Reed–Solomon model, assign `N` distinct field elements `xi_0, ..., xi_{N-1}` to the `K` data shards and `R` parity shards (Cheetah's canonical wire formats include GRS scaling on normalized Cauchy/LCH codes and a projective point at infinity on `GF(2^8)` RAID-6). A polynomial of degree `< K` has `K` coefficients and is uniquely fixed by its values at **any `K` distinct points**:

```math
f(\xi_k) = d_k \quad (0 \le k < K), \qquad p_r = f(\xi_{K+r}) \quad (0 \le r < R).
```

Because two distinct polynomials of degree `< K` cannot agree at `K` points (their nonzero difference would have `>= K` roots), **any `K` surviving shards** out of `K + R` uniquely reconstruct `f(x)` and every missing shard bit-for-bit. This achieves the optimal **Maximum Distance Separable (MDS)** bound with shard-level minimum distance `d_min = R + 1`.

### Direct Normalized Cauchy Fastpath (Small `K` or `R`)

When `K` or `R` is small, evaluating parity directly in registers avoids FFT workspace memory. Expressing polynomial interpolation over disjoint parity/data point sets `{x_r}` and `{y_j}` (with `y_0 = 0`) and normalizing Row `0` and Column `0` to all-ones yields:

```math
C'_{r, j} = \frac{x_r \, (x_0 \oplus y_j)}{x_0 \, (x_r \oplus y_j)} \qquad (0 \le r < R,\; 0 \le j < K).
```

- **Zero-Multiply Row `0` & Column `0`:** `P_0` is pure RAID-5 bitwise XOR (`0` multiplies), and `D_0` accumulates across all `R` parity shards via pure XOR — eliminating `K + R - 1` multiplies per lane (`-30%` to `-40%` on typical storage shapes).
- **`O(e^2)` Schechter–Cauchy Inversion & Merged Single-Pass Repair:** Every `e x e` submatrix of `C'` inverts in closed form via nodal polynomials `A(z) = prod (z xor x_{r_u})` and `B(z) = prod (z xor y_{j_v})`:

```math
\big(C'_{\mathcal{R}, \mathcal{J}}\big)^{-1}_{v, u} = \frac{\alpha_v \, \beta_u}{x_{r_u} \oplus y_{j_v}}, \qquad M_{v, s} = \frac{\alpha_v \, \gamma_s}{y_{j_v} \oplus y_s},
```

  avoiding `O(e^3)` Gaussian elimination and `O(e^2 K)` matrix-matrix setup (and when unit parity row `0` survives, `0` multiplies for `e = 1` and `2` post-residual multiplies/lane for `e = 2`).
- *Full derivations & proofs:* **[math_details.md §1](docs/math/01-reed-solomon-and-towers.md#1-reedsolomon-erasure-coding-from-scratch)**.

---

## 2. Binary Finite Fields & Artin–Schreier Towers

In characteristic `2`, addition and subtraction both equal **bitwise XOR** (`a + b = a - b = a xor b`), and squaring distributes over XOR: `(a xor b)^2 = a^2 xor b^2` (**Freshman's Dream**). Instead of unstructured bit polynomials, Cheetah builds `GF(2^16)` and `GF(2^32)` as **iterated degree-2 Artin–Schreier extensions** over the 1-byte AES field `GF(2^8)`:

```math
\begin{aligned}
\mathbb{F}_{2^8}  &= \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x + 1) \quad (\mathtt{0x11B},\; \text{1 byte}), \\
\mathbb{F}_{2^{16}} &= \mathbb{F}_{2^8}[u] / (u^2 + u + \alpha), \quad \alpha = \mathtt{0x20} \quad (\text{2 bytes: } a_0 + a_1 u), \\
\mathbb{F}_{2^{32}} &= \mathbb{F}_{2^{16}}[v] / (v^2 + v + \beta), \quad \beta = \alpha u = \mathtt{0x2000} \quad (\text{4 bytes: } a_0 + a_1 u + a_2 v + a_3 u v).
\end{aligned}
```

Because `Tr_{GF(2^8)/GF(2)}(0x20) = 1`, repeated squaring telescopes `u^{2^8} = u + 1` and `v^{2^{16}} = v + 1`, unlocking three fast arithmetic primitives:

1. **1-XOR Frobenius Conjugation & Recursive Norm Inversion:** The `2^8`-Frobenius map acts as `phi_8(a_0 + a_1 u) = (a_0 xor a_1) + a_1 u` (**1 XOR**), reducing `GF(2^32) -> GF(2^16) -> GF(2^8)` field inversion to a single 1-byte norm inverse.
2. **Pre-Folded 3-Multiply Karatsuba in `GF(2^16)`:** Multiplying `a_0 + a_1 u` by a pre-folded constant `(K_0, K_1, K_2) = (w_0, alpha * w_1, w_0 xor w_1)` uses **3 byte multiplies** (`0.75` byte-muls/B per butterfly pair), and drops to **2 decoupled byte multiplies** (`0.50` byte-muls/B, `0` cross-byte XORs) whenever the multiplier lies in the 1-byte subfield `GF(2^8)`.
3. **Tower-Native 7-Point Toom-2.5 in `GF(2^32)`:** Substituting `u = 0x3A * (v^2 + v)` embeds `GF(2^32)` as degree-`<= 3` polynomials over `GF(2^8)`, cutting multi-output inner products from `9` to **`7` byte multiplies** per 4-byte symbol (`5` constant multiplies per input).
- *Full derivations & proofs:* **[math_details.md §2](docs/math/01-reed-solomon-and-towers.md#2-binary-finite-fields--artinschreier-towers)**.

---

## 3. Additive LCH-FFTs in Characteristic 2

At wide shard counts (such as `24,576 + 8,192`), `O(K * R)` matrix coding performs `200M+` multiplies per lane. Classical Cooley–Tukey radix-2 FFTs cannot work in binary fields because the multiplicative group `GF(2^b)^*` has **odd** order `2^b - 1` (`255`, `65,535`, ...) — it has **no nontrivial** power-of-two roots of unity.

Instead, **(GF(2^b), xor) is an additive `b`-dimensional vector space over `GF(2)`**, where every `j`-dimensional subspace `V_j = span(v_0, ..., v_{j-1})` has exact power-of-two size `2^j`. Following Cantor, Gao–Mateer, and **Lin–Chung–Han (LCH)**, Cheetah expands polynomials in the **novel subspace-vanishing basis** built from the quadratic recurrence:

```math
s_0(x) = x, \qquad s_{j+1}(x) = s_j(x)\big(s_j(x) \oplus \rho_j\big), \qquad \rho_j = s_j(v_j) \neq 0.
```

Because `s_j` is `GF(2)`-linear (`s_j(x xor y) = s_j(x) xor s_j(y)`) and constant across every coset of `V_j`:

- **Additive Radix-2/4/8 Butterflies:** Evaluating or interpolating across `N_par = 2^n` points factors into `n` stages of butterflies with twiddle `w = s_j(omega) / rho_j`:

```math
(x,\; y) \;\longmapsto\; \big(x \oplus w \, y,\;\; (x \oplus w \, y) \oplus y\big),
```

  reducing systematic Reed–Solomon coding from `O(K * R)` to **`O(N (1 + log min(K, R)))`** operations per lane.
- **Zero-Multiply Formal Derivative:** In characteristic `2`, `(s_j^2)' = 0`, so on unit-normalized Cantor chains (`rho_j = 1`) every normalized **subspace vanishing polynomial** `s_j(x)` has constant formal derivative `s'_j(x) = 1`, enabling multiplication-free (pure-XOR) differentiation of arbitrary novel-basis polynomials in Lagrange and Forney weights.
- **Cropped & Deferred-Shear Few-Loss Repair:** When only `e << R` shards are lost on a high-rate stripe, Cheetah prunes untouched inverse-FFT subtrees (`O(K (1 + log q))`) and commutes upper-field twiddle shears outside `256`-shard groups (all leaf stages pure 1-byte `GF(2^8)`) or `512`-shard groups (shifted stage `0` followed by pure 1-byte `GF(2^8)` stages `1..l-1`).
- *Full derivations & proofs:* **[math_details.md §3.1–§3.4 (Ch. 2)](docs/math/02-additive-fft-lch-basis.md#3-additive-ffts--the-linchunghan-lch-novel-basis)** & **[§3.5–§3.8 (Ch. 3)](docs/math/03-lch-layouts-and-quotient.md#35-two-profile-zero-midratefull-layout-spillover-block-0-interpolation--unified-alg-4--alg-5)**.

---

## 4. Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`)

Classic 16-bit LCH-FFT hits a hard algebraic ceiling at `65,536` shards and performs 2-byte `GF(2^16)` multiplies at every stage. Cheetah aligns its evaluation subspaces directly with the Artin–Schreier tower basis `v_j = e_j`, `v_{8+j} = e_j u`, `v_{16+j} = e_j v` (where `e_0..e_7` is the byte Cantor basis of `GF(2^8)`):

```math
s_8(a_0 + a_1 u + a_2 v) = a_1 + a_2 u \in \mathbb{F}_{2^{16}}, \qquad s_{16}(a_0 + a_1 u + a_2 v) = a_2 \in \mathbb{F}_{2^8}.
```

Because `s_8` strips `a_0` into `GF(2^16)` and `s_{16}` strips both `a_0` and `a_1` into `GF(2^8)` while preserving unit normalization `rho_j = 1` across all `24` stages, **the upper FFT stages collapse automatically into smaller subfields** (attaining the exact rank–nullity theoretical limit):

```mermaid
flowchart LR
    In["GF(2^32) Input (up to 16.7M shards)"] --> S8["Top 8 Stages: Pure 1-Byte GF(2^8) (4x decoupled, 0.50 mul/B)"]
    S8 --> S16["Middle 8 Stages: Pure 2-Byte GF(2^16) (2x decoupled, 0.75 mul/B)"]
    S16 --> S32["Bottom (n - 16 <= 8) Stages: Local GF(2^32) (<= 256 rows, L1/L2 cache!)"]
    S32 --> Out["GF(2^32) Output"]
```

- **`PhiLCH16` (`257 <= N <= 65,536`):** Collapses **all `8` upper stages** into plane-decoupled 1-byte `GF(2^8)` arithmetic, leaving only `n - 8 <= 8` inner `GF(2^16)` stages (saving a flat `2.0` byte-multiplies per payload byte in the full-parent radix-2 cost model).
- **`PhiLCH32` (`65,537 <= N <= 16,777,216 = 2^24`):** Achieves symmetric **`8 + 8 + (n - 16)` double subfield collapse** — `8` pure `GF(2^8)` stages + `8` pure `GF(2^16)` stages + at most `8` cache-local `GF(2^32)` stages (`19.0` vs `27.0` byte-muls/B at `2^24` in the full-parent radix-2 cost model, saving `8.0` byte-muls/B). Unlike a 3-byte cubic field `GF(2^24)` — which lacks an intermediate `GF(2^16)` subfield because `16` does not divide `24` — `PhiLCH32` preserves 4-byte alignment while collapsing `16` full stages.
- **Subfield-Factored Residuals & Transposed `U^T` Cauchy:** On high-rate `PhiLCH32` stripes, surviving coordinates `p < 65,536` carry `GF(2^16)` generator weights (`6` vs `9` byte-muls per `4 B`, `-33%`). For scattered multi-block losses, transposing evaluation into a binary product-tree inverse-Cauchy operator `U^T` (`O(q log q + b log^2 b)`) recovers all targets with a 1-column squaring normalization (`0` bulk derivative FFTs).
- *Full derivations & proofs:* **[math_details.md §4.1–§4.2 (Ch. 4, `PhiLCH16`)](docs/math/04-tower-lch-philch16.md#4-subfield-collapsed-tower-lch-philch16--philch32)** & **[§4.3–§4.7 (Ch. 5, `PhiLCH32`)](docs/math/05-tower-lch-philch32.md#43-philch32-scaling-to-n--16777216--224-via-symmetric-8--8--8-double-subfield-collapse)**.

---

## 5. Silent Bit-Rot Self-Healing (`2e + s <= R`, Zero Extra Parity Bytes)

<a id="5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction"></a>
<a id="51-bounded-distance-mds-decoding-contract-d_min--r--1"></a>
<a id="6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair"></a>

Storage drives and links occasionally return **silently corrupted shards** at unknown indices alongside `s` known `NULL` erasures. Because every Cheetah code has exact MDS minimum distance `d_min = R + 1`, Hamming balls of radius `e_max = floor((R - s) / 2)` are disjoint: **any `e` unknown corruptions + `s` known erasures satisfying `2e + s <= R` are uniquely located and repaired bit-for-bit over the unmodified wire format**.

Cheetah executes self-healing in four deterministic phases, extracting all syndromes directly from the `R`-row residual `Syn` without re-reading the `K` data shards during location (replaying dirty tiles only when committing multi-shard repairs):

1. **Syndrome-Only Equivalence (`H_P * Syn = H * E`):** One systematic encode pass on the received stripe `(D_tilde, P_tilde)` (with known erasures zeroed) produces the `R`-row residual `Syn = encode(D_tilde) xor P_tilde`. Since `H_D = H_P * G_sys` in characteristic `2`:

```math
H_P \cdot \mathrm{Syn} = H_P \big(G_{\text{sys}} E_D \oplus E_P\big) = H_D E_D \oplus H_P E_P = H \cdot \mathbf{E}_{\text{comb}}.
```

   `Syn == 0` certifies codeword consistency on an unerased stripe in one pass (`verify`), and all `R` Generalized Reed–Solomon (GRS) power-sum syndromes `S_0, ..., S_{R-1}` are extracted strictly from `Syn` (`O(M log M log log M)` zero-multiply basis conversion on LCH domains).

2. **Shifted Forney Key Equation & Adaptive Solver Cascade:** Multiplying `S(z)` by the known-erasure locator `Gamma(z)` and dropping the lowest `s` coefficients annihilates every known erasure (including any slot at `xi = 0`), leaving the `R' = R - s` key equation (with reciprocal locator normalized by `sigma(0) = 1`):

```math
\sigma(z) \, \tilde{S}(z) \equiv \Omega(z) \pmod{z^{R - s}}, \qquad \max(\deg \sigma,\; \deg \Omega + 1) \le \left\lfloor \frac{R - s}{2} \right\rfloor.
```

   Cheetah solves for the locator via an adaptive cascade:
   - **`e = 1, s = 0` (`O(1)` Möbius Ratio):** On any non-RAID-6 scaled-Cauchy family `G_{r,j} = R(r) C(j) / (y_r xor x_j)` (where `y_r = xi_{K+r}` are parity points and `x_j = xi_j` are data points), a single corrupted **data** shard cancels its unknown error amplitude at a witness lane with `Syn[0], Syn[1] != 0` (parity-only errors are identified directly from lone nonzero rows, and projective `GF(2^8)` RAID-6 uses discrete-log inversion):

```math
\rho = \frac{\mathrm{Syn}[1] \, R(0)}{\mathrm{Syn}[0] \, R(1)} \quad \Longrightarrow \quad x_{j^*} = \frac{y_0 \oplus \rho \, y_1}{1 \oplus \rho}.
```

   - **`e <= 4` (Narrow-Prefix Stacked Hankel):** Discovers up to `4` **prefix-active** corruptions (`s_D <= 8`) from `2h + s_D < R` surviving parity rows, followed by full-row verification that captures outside-prefix parity errors.
   - **General `e` (`O(R' log^2 R')` field multiplications, Prefix-BM & Half-GCD):** Probes geometrically growing syndrome prefixes with Berlekamp–Massey / Half-GCD and additive-FFT overlap-save tail verification, escalating to full iterative Half-GCD for large `e`.

3. **100% Deterministic Root Finding (`0` Probabilistic Hang Risk):** Extracts the roots of `Lambda(X)` via closed-form quadratic, Cardano-cubic (`0` *casus irreducibilis*), and Ferrari-quartic solvers for `L <= 4`, **Coordinate-Bit Subspace-GCD** & **`GF(2^32)/GF(2^16)` Subfield-GCD** for medium `L`, and pruned coset LCH-FFTs for large `L`.

4. **Adversarial Immunity & Verify-Then-Commit Atomicity:** Projecting `Syn` into a small number of scalar columns avoids solving millions of per-byte key equations; checking the **full-stripe residual across all `R` parity rows and all `S` bytes** (iteratively unioning the minimum failing lane if an adversary aligned errors in a projection nullspace) guarantees **zero silent miscorrection** inside `2e + s <= R`. Whenever an input is detected as uncorrectable, **zero shard bytes are modified**.
- *Full derivations & proofs:* **[math_details.md §5](docs/math/06-shard-ec-syndromes.md#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction)** & **[math_details.md §6](docs/math/07-shard-ec-solvers-and-repair.md#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair)**.

---

## 6. Deep-Dive Index & Core References

| Topic | Complete Proofs (`math_details.md`) | Implementation & SIMD (`code_details.md`) |
| :--- | :--- | :--- |
| Normalized Cauchy & `O(e^2)` Schechter Inversion | [math_details.md §1](docs/math/01-reed-solomon-and-towers.md#1-reedsolomon-erasure-coding-from-scratch) | [code_details.md §3–§4](code_details.md#3-seven-isa-cpu-dispatch-build-isolation--simd-kernels) |
| Artin–Schreier Towers & 7-Point Toom-2.5 | [math_details.md §2](docs/math/01-reed-solomon-and-towers.md#2-binary-finite-fields--artinschreier-towers) | [code_details.md §2–§3](code_details.md#2-wire-formats-planar-working-layouts--precomputed-constant-tables) |
| Cantor Chains, LCH Butterflies & Deferred Shear | [Ch. 2 (§3.1–3.4)](docs/math/02-additive-fft-lch-basis.md#3-additive-ffts--the-linchunghan-lch-novel-basis) · [Ch. 3 (§3.5–3.8)](docs/math/03-lch-layouts-and-quotient.md#35-two-profile-zero-midratefull-layout-spillover-block-0-interpolation--unified-alg-4--alg-5) | [code_details.md §3–§4](code_details.md#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers) |
| `PhiLCH16`, `PhiLCH32` (`8+8+8`) & Transposed `U^T` | [Ch. 4 (`PhiLCH16`)](docs/math/04-tower-lch-philch16.md#4-subfield-collapsed-tower-lch-philch16--philch32) · [Ch. 5 (`PhiLCH32`)](docs/math/05-tower-lch-philch32.md#43-philch32-scaling-to-n--16777216--224-via-symmetric-8--8--8-double-subfield-collapse) | [code_details.md §4](code_details.md#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers) |
| GRS Duals, `H_P * Syn = H * E` & Shard-EC Solvers | [math_details.md §5](docs/math/06-shard-ec-syndromes.md#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction) · [§6](docs/math/07-shard-ec-solvers-and-repair.md#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair) | [code_details.md §5–§6](code_details.md#5-shard-ec-execution-engine-workspace-overlays--repair-paths) |

**Foundational Literature** (complete bibliography & DOIs in **[math_details.md §7](docs/math/08-references.md#7-primary-literature--references)**):
- **Reed & Solomon** (`1960`); **Schechter** (`1959`); **Forney** (`1965`); **Berlekamp** (`1968`) & **Massey** (`1969`); **Cantor & Zassenhaus** (`1981`); **von zur Gathen & Gerhard** (`2013`).
- **Artin & Schreier** (`1927`); **Cantor** (`1989`); **Gao & Mateer** (`2010`); **Lin, Chung & Han** (`FOCS 2014`, `IEEE TIT 2016`); **Chen, Lin, Tang, Han, et al.** (`IEEE TIT 2026`).
