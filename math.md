# Cheetah-RS Math in 5 Minutes

This guide explains the core mathematical ideas that let **Cheetah-RS** encode, repair, and self-heal Reed–Solomon stripes from **`2` to `16,777,216` ($`2^{24}`$) shards** at terabyte-per-second throughput with **zero extra parity bytes**.

- **Want every theorem & proof step by step?** Read **[math_details.md](math_details.md)**.
- **Want the 7-ISA SIMD kernels, cache tiling & Code-to-Math source map?** Read **[code_details.md](code_details.md)**.
- **Want machine-checked Lean 4 proofs?** See **[proofs/tower_lch_shard_ec/](proofs/tower_lch_shard_ec/README.md)** (`35` proved theorems, `12` core definitions, Lean + Mathlib `v4.35.0-rc2`, multi-kernel verified via Lean, `nanoda`, and `con-ron`).

---

## 1. Polynomial Erasure Coding & Normalized Cauchy

To protect $`K`$ equal-sized data shards $`D_0, \dots, D_{K-1}`$ (each $`S`$ bytes) against up to $`R`$ lost shards, Cheetah processes each 1-, 2-, or 4-byte symbol lane independently over a binary finite field $`\mathbb{F}_{2^b}`$ of size $`2^b \ge N = K + R`$.

Assign $`N`$ distinct field elements $`\xi_0, \dots, \xi_{N-1}`$ to the $`K`$ data shards and $`R`$ parity shards (canonical wire formats include Generalized Reed–Solomon scaling on normalized Cauchy/LCH codes and a projective point at infinity on $`\mathbb{F}_{2^8}`$ RAID-6). A polynomial of degree $`\lt K`$ has $`K`$ coefficients and is uniquely fixed by its values at **any $`K`$ distinct points**:

```math
f(\xi_k) = d_k \quad (0 \le k < K), \qquad p_r = f(\xi_{K+r}) \quad (0 \le r < R).
```

Because two distinct polynomials of degree $`\lt K`$ cannot agree at $`K`$ points (their nonzero difference would have $`\ge K`$ roots), **any $`K`$ surviving shards** out of $`K + R`$ uniquely reconstruct $`f(x)`$ and every missing shard bit-for-bit. This attains the **Maximum Distance Separable (MDS)** bound with shard-level minimum distance $`d_{\min} = R + 1`$.

### Direct Normalized Cauchy Fastpath

Canonical AUTO dispatch selects direct matrix coding when $`N \le 256`$ with $`R \le 4`$ or $`K \le 4`$, and when $`256 \lt N \le 65{,}536`$ with $`R \le 2`$ (using RAID-5 pure XOR at $`R = 1`$, projective RAID-6 with primitive generator `0x02` at $`N \le 256, R = 2`$, and Row-0/Col-0 Normalized Cauchy otherwise). Over disjoint parity/data point sets $`\{x_r\}`$ and $`\{y_j\}`$ (with $`y_0 = 0`$), normalizing Row $`0`$ and Column $`0`$ to all-ones yields:

```math
C'_{r, j} = \frac{x_r \, (x_0 \oplus y_j)}{x_0 \, (x_r \oplus y_j)} \qquad (0 \le r < R,\; 0 \le j < K).
```

- **Zero-Multiply Row $`0`$ & Column $`0`$:** $`P_0`$ is pure RAID-5 bitwise XOR (`0` multiplies), and $`D_0`$ accumulates across all $`R`$ parity shards via pure XOR — eliminating $`K + R - 1`$ multiplies per lane (`-30%` to `-40%` on common storage shapes).
- **$`O(e^2)`$ Schechter–Cauchy Inversion & Merged Single-Pass Repair:** Every $`e \times e`$ submatrix of $`C'`$ inverts in closed form via nodal polynomials $`A(z) = \prod (z \oplus x_{r_u})`$ and $`B(z) = \prod (z \oplus y_{j_v})`$:

```math
\big(C'_{\mathcal{R}, \mathcal{J}}\big)^{-1}_{v, u} = \frac{\alpha_v \, \beta_u}{x_{r_u} \oplus y_{j_v}}, \qquad M_{v, s} = \frac{\alpha_v \, \gamma_s}{y_{j_v} \oplus y_s},
```

avoiding $`O(e^3)`$ Gaussian elimination and $`O(e^2 K)`$ matrix-matrix setup (and when unit parity row $`0`$ survives, `0` multiplies for $`e = 1`$ and `2` post-residual multiplies/lane for $`e = 2`$).
- *Full derivations & proofs:* **[Ch. 1 (§1)](docs/math/01-reed-solomon-and-towers.md#1-reedsolomon-erasure-coding-from-scratch)** and **[Ch. 1b](docs/math/01b-cauchy-and-tower-proofs.md)**.

---

## 2. Binary Finite Fields & Artin–Schreier Towers

In characteristic $`2`$, addition and subtraction both equal **bitwise XOR** ($`a + b = a - b = a \oplus b`$), and squaring distributes over XOR: $`(a \oplus b)^2 = a^2 \oplus b^2`$ (**Freshman's Dream**). Rather than unstructured bit polynomials, Cheetah builds $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$ as **iterated degree-2 Artin–Schreier extensions** over the standard primitive RS byte field $`\mathbb{F}_{2^8}`$ (`0x11D`, generator `0x02`):

```math
\begin{aligned}
\mathbb{F}_{2^8}  &= \mathbb{F}_2[x] / (x^8 + x^4 + x^3 + x^2 + 1) \quad (\mathtt{0x11D},\; \text{1 byte}), \\
\mathbb{F}_{2^{16}} &= \mathbb{F}_{2^8}[u] / (u^2 + u + \alpha), \quad \alpha = \mathtt{0x20} \quad (\text{2 bytes: } a_0 + a_1 u), \\
\mathbb{F}_{2^{32}} &= \mathbb{F}_{2^{16}}[v] / (v^2 + v + \beta), \quad \beta = \alpha u = \mathtt{0x2000} \quad (\text{4 bytes: } a_0 + a_1 u + a_2 v + a_3 u v).
\end{aligned}
```

Because $`\mathrm{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\mathtt{0x20}) = 1`$, repeated squaring telescopes $`u^{2^8} = u + 1`$ and $`v^{2^{16}} = v + 1`$, unlocking four algebraic primitives (with planar constant multiplies via GFNI `VGF2P8AFFINEQB` and dynamic GFNI via the self-inverse Pascal shift involution $`T = T^{-1} = \mathtt{0xFFAACC88F0A0C080}`$ between `0x11D` and `0x11B`):

1. **1-XOR Frobenius & Recursive Norm Inversion:** $`\phi_8(a_0 + a_1 u) = (a_0 \oplus a_1) + a_1 u`$ (**1 XOR**), reducing $`\mathbb{F}_{2^{32}} \to \mathbb{F}_{2^{16}} \to \mathbb{F}_{2^8}`$ inversion to one 1-byte norm inverse.
2. **Pre-Folded 3-Multiply Karatsuba in $`\mathbb{F}_{2^{16}}`$:** Multiplying $`a_0 + a_1 u`$ by a pre-folded constant $`(K_0, K_1, K_2) = (w_0, \alpha w_1, w_0 \oplus w_1)`$ uses **3 byte multiplies** (`0.75` byte-muls/B per butterfly pair), dropping to **2 decoupled byte multiplies** (`0.50` byte-muls/B, `0` cross-byte XORs) whenever $`w \in \mathbb{F}_{2^8}`$.
3. **Tower-Native 7-Point Toom-2.5 in $`\mathbb{F}_{2^{32}}`$:** Substituting $`u = \mathtt{0x6C}(v^2 + v)`$ embeds $`\mathbb{F}_{2^{32}}`$ as degree-$`\le 3`$ polynomials over $`\mathbb{F}_{2^8}`$, cutting multi-output inner products from `9` to **`7` byte multiplies** per 4-byte symbol (`5` constant multiplies per input, `18` reconstruction multiply terms per output). Prepared repair plans pre-evaluate coefficient planes once across all stripes.
4. **Deferred Carryless Reduction on AArch64 NEON:** Because $`\bigoplus_j (a_j b_j \bmod f) = (\bigoplus_j a_j b_j) \bmod f`$ for $`f = x^8 + x^4 + x^3 + x^2 + 1`$ (remainder `0x1D`), baseline `PMULL.P8` accumulates degree-$`\le 14`$ byte products in 16-bit lanes and reduces once per plane without `+crypto` `PMULL.P64`.
- *Full derivations & proofs:* **[Ch. 1 (§2)](docs/math/01-reed-solomon-and-towers.md#2-binary-finite-fields--artinschreier-towers)**.

---

## 3. Additive LCH-FFTs & Algebraic Factorizations

At wide shard counts (e.g., `24,576 + 8,192`), $`O(KR)`$ matrix coding performs $`2 \times 10^8`$ multiplies per lane. Classical radix-2 multiplicative FFTs fail in binary fields because $`\lvert\mathbb{F}_{2^b}^*\rvert = 2^b - 1`$ is **odd**. Instead, $`(\mathbb{F}_{2^b}, \oplus)`$ is a $`b`$-dimensional $`\mathbb{F}_2`$-vector space whose nested subspaces $`V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1})`$ have exact size $`2^j`$. Expanding in the **Lin–Chung–Han (LCH) novel basis** built from

```math
s_0(x) = x, \qquad s_{j+1}(x) = s_j(x)\big(s_j(x) \oplus \rho_j\big), \qquad \rho_j = s_j(v_j) \neq 0,
```

yields $`O(N(1 + \log\min(K, R)))`$ systematic coding through additive butterflies $`(x, y) \mapsto (x \oplus w y,\; x \oplus (w \oplus 1) y)`$ and zero-multiply formal derivatives ($`s'_j \equiv 1`$ whenever $`\rho_j = 1`$). Four key factorizations accelerate small-loss and high-rate regimes across both GFNI and portable non-GFNI backends:

- **Stage-3 Dual-Accumulation & Single-Pass $`T = 16 / 64`$ Decode:** Composing each bulk block's top inverse butterfly with Block 0's zero-twiddle forward top butterfly merges both passes into $`A_{\mathrm{lo}} = \bigoplus_b ((1 \oplus w_b) L_b \oplus w_b H_b)`$, $`A_{\mathrm{hi}} = \bigoplus_b (w_b L_b \oplus (1 \oplus w_b) H_b)`$, $`P_{\mathrm{lo}} = F_8(0) A_{\mathrm{lo}}`$, $`P_{\mathrm{hi}} = F_8(8) A_{\mathrm{hi}}`$. On $`\mathbb{F}_{2^8}`$ decode ($`T \in \{16, 64\}`$), fusing bulk accumulation, $`\mathrm{IFFT}_0`$, and dirty-block recovery inside L1d eliminates slab round-trips.
- **8-Way Barycentric Small-Loss Repair:** For $`1 \le e_D \le 12`$ ($`R \gt 1`$, $`2 e_D K \le 3 N_{\mathrm{par}}\max(1, t)`$) in $`\mathbb{F}_{2^8}`$ LCH, sharing each survivor load across 8 output accumulators avoids full FFT passes.
- **Deferred-Shear 256 / 512 / 1024-Shard Coset Grouping:** Factoring the inverse butterfly as $`B^{-1}(w \oplus h) = U(h) B^{-1}(w)`$ commutes upper-field shears $`\mathcal{U}_H = \prod_{j=j_0}^{\ell-1} U_j(\bar{s}_j(\omega_H))`$ outside cosets of size $`2^g`$ ($`g \in \{8, 9, 10\}`$, $`j_0 = g - 8`$):
  - **256-shard groups ($`g=8, j_0=0`$):** all local stages $`0 \dots \ell-1`$ run in pure $`\mathbb{F}_{2^8}`$.
  - **512-shard groups ($`g=9, j_0=1`$):** shifted stage $`0`$ plus pure-$`\mathbb{F}_{2^8}`$ stages $`1 \dots \ell-1`$.
  - **1024-shard groups ($`g=10, j_0=2`$):** since $`s_2(V_{10}) \subseteq \mathbb{F}_{2^8}`$, shifted stages $`0, 1`$ plus pure-$`\mathbb{F}_{2^8}`$ stages $`2 \dots \ell-1`$ (extending to portable non-GFNI backends for $`q \le 128`$).
- **Portable Cropped-Quotient & Direct Step-4a Recovery:** On zero-spillover portable $`\Phi_{16}`$ decodes with $`E = e_D + e_P + (T - R) \lt T`$, cropping $`Z_0`$ to $`q = 2^{\lceil \log_2 E \rceil}`$ and evaluating small bulk loss sets directly via $`M_{i, d} = \kappa_t \bar{X}_d(\omega_i) / \big(s_t(v(\mathrm{blk}(i) T)) \Lambda'(\omega_i)\big)`$ eliminates full-$`T`$ block transforms.
- *Full derivations & proofs:* **[Ch. 2 (§3.1–§3.4)](docs/math/02-additive-fft-lch-basis.md#3-additive-ffts--the-linchunghan-lch-novel-basis)**, **[Ch. 3 (§3.5–§3.8)](docs/math/03-lch-layouts-and-quotient.md#35-two-profile-zero-midratefull-layout-spillover-block-0-interpolation--unified-alg-4--alg-5)**, and **[Ch. 3b](docs/math/03b-lch-decoding-proofs.md)**.

---

## 4. Subfield-Collapsed Tower-LCH (`PhiLCH16` & `PhiLCH32`)

Aligning evaluation subspaces with the Artin–Schreier tower basis $`v_j = e_j`$, $`v_{8+j} = e_j u`$, $`v_{16+j} = e_j v`$ gives exact seam projections:

```math
s_8(a_0 + a_1 u + a_2 v) = (a_1 \oplus a_2) + a_2 u \in \mathbb{F}_{2^{16}}, \qquad s_{16}(a_0 + a_1 u + a_2 v) = a_2 \in \mathbb{F}_{2^8},
```

characterizing the 24-dimensional transform subspace as $`W_{24} = s_{16}^{-1}(\mathbb{F}_{2^8})`$ ($`s_{16}(uv) = u \notin \mathbb{F}_{2^8}`$) while preserving unit constants $`\rho_j = \kappa_j = 1`$ and $`\mathbb{F}_4`$ pairing across all 24 stages (including tower seams $`j = 7, 15`$). By rank–nullity, $`s_j(V_n) \subseteq \mathbb{F}_{2^k} \iff n - j \le k`$ at $`\gamma = 0`$:

```mermaid
flowchart LR
    In["GF(2^32) Input (up to 16.7M shards)"] --> S8["Top 8 Stages: Pure 1-Byte GF(2^8) (4x decoupled, 0.50 mul/B)"]
    S8 --> S16["Middle 8 Stages: Pure 2-Byte GF(2^16) (2x decoupled, 0.75 mul/B)"]
    S16 --> S32["Bottom (n - 16 <= 8) Stages: Local GF(2^32) (<= 256 rows, L1/L2 cache)"]
    S32 --> Out["GF(2^32) Output"]
```

- **`PhiLCH16` ($`257 \le N \le 65{,}536`$):** Collapses all $`8`$ upper stages into 1-byte $`\mathbb{F}_{2^8}`$ arithmetic ($`0.75 n - 2.0`$ byte-muls/B in the generic radix-2 model), with fused general-field Radix-8 butterflies (`12` field products, $`\le 36`$ byte products vs `24` on subfield stages) cutting memory passes 3x.
- **`PhiLCH32` ($`65{,}537 \le N \le 2^{24}`$):** Symmetric `8 + 8 + (n - 16)` double collapse (`19.0` vs `27.0` byte-muls/B at $`2^{24}`$, saving `8.0` byte-muls/B) — impossible over cubic $`\mathbb{F}_{2^{24}}`$ since $`16 \nmid 24`$.
- **Prepared Sub16/Toom-2.5/`StackLchDeferred`, Two-Level $`S = 64`$ Shear & Wide $`q = 2048`$ $`U^\top`$:** Under unshifted HighRate Zero-Spillover ($`T \le 32{,}768`$), $`p \lt 65{,}536`$ uses 3-plane Sub16 (`6` byte-muls/4B), $`p \ge 65{,}536`$ uses 7-plane Toom-2.5 (`7` byte-muls/4B), and wider `PreparedRepairPlan` repairs strip-mine 256/512-shard deferred-shear LCH (`StackLchDeferred`, `<= 12 KiB` L1d stack, `+0 B` WS). For $`S = 64`$ B ($`R = T`$, $`2 \le t \le 7`$), zero-extension $`J`$ commutes with pure-$`\mathbb{F}_{2^8}`$ stages ($`J A_{64} = A_{128} J`$) and two-level `256 -> 65,536` deferred shear cuts full $`\mathbb{F}_{2^{32}}`$ shears `256x`. For scattered multi-block losses up to $`q = 2048`$, the binary product-tree inverse Cauchy $`U^\top`$ ($`O(q \log q + b \log^2 b)`$) recovers targets with 1-column squaring normalization (`0` bulk derivative FFTs); see **[Ch. 5b](docs/math/05b-philch32-transposed-cauchy-proof.md)** for the coupled-projection group-loss rank theorem and `0x11D` certificates.
- *Full derivations & proofs:* **[Ch. 4 (`PhiLCH16`)](docs/math/04-tower-lch-philch16.md#4-subfield-collapsed-tower-lch-philch16--philch32)** and **[Ch. 5 (`PhiLCH32`)](docs/math/05-tower-lch-philch32.md#43-philch32-scaling-to-n--16777216--224-via-symmetric-8--8--8-double-subfield-collapse)**.

---

## 5. Silent Bit-Rot Self-Healing ($`2e + s \le R`$, Zero Extra Parity Bytes)

<a id="5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction"></a>
<a id="51-bounded-distance-mds-decoding-contract-d_min--r--1"></a>
<a id="6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair"></a>

Because every Cheetah code has exact MDS minimum distance $`d_{\min} = R + 1`$, closed Hamming balls of radius $`e_{\max} = \lfloor (R - s)/2 \rfloor`$ are disjoint: **any $`e`$ unknown corruptions + $`s`$ known erasures with $`2e + s \le R`$ are uniquely located and repaired bit-for-bit over the unmodified wire format**.

1. **Syndrome-Only Equivalence ($`H_P \cdot \mathrm{Syn} = H \cdot \mathbf{E}_{\mathrm{comb}}`$):** One systematic encode pass on the received stripe $`(\tilde{D}, \tilde{P})`$ (with known erasures zeroed) yields $`\mathrm{Syn} = \mathrm{encode}(\tilde{D}) \oplus \tilde{P}`$. Since $`H_D = H_P G_{\mathrm{sys}}`$ in characteristic $`2`$:

```math
H_P \cdot \mathrm{Syn} = H_P \big(G_{\mathrm{sys}} E_D \oplus E_P\big) = H_D E_D \oplus H_P E_P = H \cdot \mathbf{E}_{\mathrm{comb}}.
```

On all affine GRS wire families, all $`R`$ power-sum syndromes extract strictly from $`\mathrm{Syn}`$ via $`O(M \log M \log\log M)`$ zero-multiply Cantor-to-Monomial conversion (projective $`\mathbb{F}_{2^8}`$ RAID-6 uses $`H_P = I_2`$ and $`O(1)`$ discrete-log ratio inversion when $`s = 0`$).

2. **Shifted Forney Key Equation & Adaptive Solver Cascade:** Multiplying $`S(z)`$ by the known-erasure locator $`\Gamma(z)`$ and dropping **exactly $`s`$ coefficients** annihilates all known erasures (including $`\xi = 0`$), giving the $`R' = R - s`$ key equation with padded-reversal forward locator $`\Lambda(X) = X^{\lvert E \rvert} \sigma(1/X)`$:

```math
\sigma(z) \, \tilde{S}(z) \equiv \Omega(z) \pmod{z^{R - s}}, \qquad \max(\deg \sigma,\; \deg \Omega + 1) \le \left\lfloor \frac{R - s}{2} \right\rfloor.
```

Cheetah projects only the primary column $`p = 0`$ upfront (deferring extra columns to incremental residual deflation — extending live Path-B $`\lambda_{\mathrm{par}}`$ and retaining monotonic verified byte prefixes across retries) and dispatches through $`O(1)`$ Möbius ratio inversion ($`e = 1, s = 0`$: $`\rho = \frac{\mathrm{Syn}[1] R(0)}{\mathrm{Syn}[0] R(1)} \Rightarrow x_{j^*} = \frac{y_0 \oplus \rho y_1}{1 \oplus \rho}`$), Narrow-Prefix Stacked Hankel ($`e \le 4, s_D \le 8`$), closed forms ($`e \le 2`$), SIMD Prefix Berlekamp–Massey (`64`/`256`/`1024`), Prefix Half-GCD (`4096` $`\times 4`$ while $`p \le R'/3`$), and iterative Half-GCD ($`O(R' \log^2 R')`$), followed by strip-major single-barrier Path B repair.

3. **100% Deterministic Root Finding & Zero-Silent-Miscorrection Verification:** Closed-form quadratic, Cardano-cubic (`0` *casus irreducibilis*), and Ferrari-quartic solvers handle $`L \le 4`$; Horner ($`N \le 256`$), Coordinate-Bit Subspace-GCD & $`\mathbb{F}_{2^{32}}/\mathbb{F}_{2^{16}}`$ Subfield-GCD ($`L \le 64`$, or $`L \le 128`$ on large $`\mathbb{F}_{2^{32}}`$ domains), and pruned coset LCH-FFTs handle $`L \ge 5`$, with basis-escape Cantor–Zassenhaus fallback. Checking the **full-stripe residual across all $`R`$ parity rows and all $`S`$ bytes** guarantees **zero silent miscorrection** inside $`2e + s \le R`$, and uncorrectable inputs leave caller buffers untouched.
- *Full derivations & proofs:* **[Ch. 6 (§5)](docs/math/06-shard-ec-syndromes.md#5-shard-level-errors-and-erasures-grs-duals-syndrome-only-equivalence--fast-syndrome-extraction)**, **[Ch. 7 (§6)](docs/math/07-shard-ec-solvers-and-repair.md#6-native-packet-projection-adaptive-key-equation-solvers--2-phase-syndrome-domain-repair)**, and **[Ch. 7b](docs/math/07b-shard-ec-solvers-and-roots-proofs.md)**.

---

## 6. Deep-Dive Index & Core References

| Topic | Complete Proofs (`math_details.md`) | Implementation & SIMD (`code_details.md`) |
| :--- | :--- | :--- |
| Normalized Cauchy, Schechter & Artin–Schreier Towers | [Ch. 1](docs/math/01-reed-solomon-and-towers.md) · [Ch. 1b](docs/math/01b-cauchy-and-tower-proofs.md) | [code_details.md §2–§3](code_details.md#2-wire-formats-planar-working-layouts--precomputed-constant-tables) |
| Cantor Chains, LCH Butterflies & Deferred Shear | [Ch. 2](docs/math/02-additive-fft-lch-basis.md) · [Ch. 3](docs/math/03-lch-layouts-and-quotient.md) · [Ch. 3b](docs/math/03b-lch-decoding-proofs.md) | [code_details.md §3–§4](code_details.md#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers) |
| `PhiLCH16`, `PhiLCH32` (`8+8+8`) & Transposed $`U^\top`$ | [Ch. 4](docs/math/04-tower-lch-philch16.md) · [Ch. 5](docs/math/05-tower-lch-philch32.md) · [Ch. 5b](docs/math/05b-philch32-transposed-cauchy-proof.md) | [code_details.md §4](code_details.md#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers) |
| GRS Duals, $`H_P \mathrm{Syn} = H E`$ & Shard-EC Solvers | [Ch. 6](docs/math/06-shard-ec-syndromes.md) · [Ch. 7](docs/math/07-shard-ec-solvers-and-repair.md) · [Ch. 7b](docs/math/07b-shard-ec-solvers-and-roots-proofs.md) | [code_details.md §5–§6](code_details.md#5-shard-ec-execution-engine-workspace-overlays--repair-paths) |
| Lean 4 (35 Theorems) & References (incl. Jeff Reid correspondence) | [Ch. 8](docs/math/08-references.md) · [proofs/tower_lch_shard_ec/](proofs/tower_lch_shard_ec/README.md) | [formalization.yaml](proofs/tower_lch_shard_ec/formalization.yaml) |
