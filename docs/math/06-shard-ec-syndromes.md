> **Navigation:** [← Prev: Ch. 5b — PhiLCH32 Transposed Cauchy Proof](05b-philch32-transposed-cauchy-proof.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 7 — Solvers, Root Finders & Repair →](07-shard-ec-solvers-and-repair.md)

# Chapter 6: Shard-Level Errors-and-Erasures — GRS Duals & Fast Syndrome Extraction

> [!NOTE]
> **What you'll learn in this chapter (§5.1–§5.4):** The bounded-distance MDS decoding contract ($`2e + s \le R`$, $`d_{\min} = R + 1`$, Theorem 5.1), Syndrome-Only Equivalence ($`H_P \mathrm{Syn} = H \mathbf{E}_{\mathrm{comb}}`$, Theorem 5.2), closed-form Generalized Reed–Solomon (GRS) dual descriptors across all Direct and LCH wire families ($`N = 2 \dots 2^{24}`$), and $`O(M \log M \log\log M)`$ zero-multiply Cantor-to-Monomial basis conversion and Laurent division in syndrome extraction.

---

## 5. Shard-Level Errors-and-Erasures: GRS Duals, Syndrome-Only Equivalence & Fast Syndrome Extraction

Sections 1–4 constructed systematic MDS **erasure** codes where lost shard indices are known. In storage scrubbing, silent bit-rot self-healing, and archival verification, corrupted shards arrive at **unknown** indices alongside known erasures — solved directly over the **exact same wire formats** with zero extra parity bytes.

<a id="51-bounded-distance-mds-decoding-contract-d_min--r--1"></a>
### 5.1 Bounded-Distance MDS Decoding Contract ($`d_{\min} = R + 1`$)

Because every Cheetah code is MDS of length $`N = K + R`$ and dimension $`K`$, the Singleton bound holds with equality (formalized in `TowerLchShardEc.mdsParityCheck_minWeight_iff`): every pair of distinct codewords differs in at least

```math
d_{\min} = N - K + 1 = R + 1
```

shard positions, where **shard-level Hamming distance** counts the union of differing shard indices across all symbol lanes. Suppose a codeword $`\mathbf{c} = (D_0, \dots, D_{K-1}, P_0, \dots, P_{R-1})`$ suffers $`s`$ known erasures $`\mathcal{I}_{\mathrm{er}}`$ and $`e_{\mathrm{true}}`$ unknown surviving corruptions $`\mathcal{E}_{\mathrm{true}} \subseteq [0, N) \setminus \mathcal{I}_{\mathrm{er}}`$ with nonzero corruption vector $`\mathbf{\Delta}_{\mathrm{true}}`$.

**Theorem 5.1 (Bounded-Distance Uniqueness & Outside-Radius Semantics).** *(Formalized in `TowerLchShardEc.bounded_distance_mds_unique`.)*
1. **Exactness Inside Radius ($`2 e_{\mathrm{true}} + s \le R`$, $`R \ge 1`$):** Puncturing to the $`N - s`$ surviving coordinates gives an MDS code of minimum distance $`d'_{\min} = R - s + 1`$. Closed shard-level Hamming balls of radius $`e_{\max} := \lfloor (R - s)/2 \rfloor`$ around distinct punctured codewords are pairwise disjoint ($`2 e_{\max} \le R - s \lt d'_{\min}`$), so $`\mathbf{c}`$ is the **unique** codeword within radius $`e_{\max}`$. Bounded-distance decoding recovers $`\mathbf{c}`$ bit-for-bit across all $`S`$ bytes and identifies $`\mathcal{E}_{\mathrm{true}}`$ deterministically.
2. **Outside-Radius Behavior ($`s \gt R`$, $`R = 0`$, or $`2 e_{\mathrm{true}} + s \gt R`$):**
   - If $`s \gt R`$, insufficient surviving shards exist (`CHEETAH_NEED_MORE_DATA`); at $`R = 0, s = 0`$, no redundancy exists.
   - When $`R \gt 0`$, $`s \le R`$, and $`2 e_{\mathrm{true}} + s \gt R`$, the received surviving stripe either lies outside every radius-$`e_{\max}`$ codeword ball (rejected with zero mutation) or lies within distance $`\le e_{\max}`$ of another valid codeword, to which any bounded-distance decoder converges.
   - *Concrete $`1 + 2`$ Counterexample:* For the $`(3, 1)`$ repetition code $`\mathcal{C} = \{(x, x, x)\}`$ ($`K = 1, R = 2, d_{\min} = 3`$) starting from $`\mathbf{c} = (0, 0, 0)`$: receiving $`(1, 1, \text{erased})`$ ($`e_{\mathrm{true}} = 2, s = 1`$) sits at distance $`0`$ from $`(1, 1, 1)`$ and decodes to $`(1, 1, 1)`$; receiving $`(1, 1, 0)`$ ($`e_{\mathrm{true}} = 2, s = 0`$) sits at distance $`1 \le e_{\max} = 1`$ from $`(1, 1, 1)`$ and repairs shard $`2`$ to $`1`$. $`\blacksquare`$

<a id="sec-5-2"></a>
### 5.2 Theorem 5.2 — Syndrome-Only Equivalence ($`H_P \mathrm{Syn} = H \mathbf{E}_{\mathrm{comb}}`$)

A linear $`(N, K)`$ code over $`\mathbb{F}`$ is **Generalized Reed–Solomon** $`\mathrm{GRS}_K(\boldsymbol{\xi}, \mathbf{g})`$ if every codeword satisfies $`c_i = g_i f(\xi_i)`$ ($`\deg f \lt K`$, distinct $`\xi_i \in \mathbb{F}`$, $`g_i \in \mathbb{F}^\times`$). Its dual is $`\mathrm{GRS}_R(\boldsymbol{\xi}, \mathbf{v})`$ with parity-check matrix $`H \in \mathbb{F}^{R \times N}`$ (formalized in `TowerLchShardEc.grs_dual_orthogonality_and_mds`):

```math
H_{t, i} = v_i \, \xi_i^t \qquad (0 \le t < R,\; 0 \le i < N), \qquad v_i = \frac{1}{g_i \, W'(\xi_i)}, \qquad W(x) := \prod_{j=0}^{N-1} (x - \xi_j).
```

*Proof of GRS Duality:* For any $`\deg f \lt K`$ and $`0 \le t \lt R`$, $`\deg(x^t f(x)) \le N - 2 \lt \deg W`$. Reading the vanishing $`x^{N-1}`$ coefficient of its Lagrange expansion over $`\{\xi_i\}`$ yields $`\sum_{i=0}^{N-1} \xi_i^t f(\xi_i) / W'(\xi_i) = 0`$, i.e., $`\sum_{i=0}^{N-1} (v_i \xi_i^t)(g_i f(\xi_i)) = 0`$. Rank $`R = N - K`$ confirms exact duality. $`\blacksquare`$

Let $`(\tilde{D}, \tilde{P}) = (D \oplus E_D, P \oplus E_P)`$ be the received stripe with known-erased shards zeroed, so $`\mathbf{E}_{\mathrm{comb}} = (E_D, E_P)`$ equals the erased values on $`\mathcal{I}_{\mathrm{er}}`$ and $`\mathbf{\Delta}_{\mathrm{true}}`$ on $`\mathcal{E}_{\mathrm{true}}`$. One systematic encode pass forms the raw syndrome buffer:

```math
\mathrm{Syn}[r] := \mathrm{encode}(\tilde{D})[r] \oplus \tilde{P}[r] = \left(\bigoplus_{j=0}^{K-1} G_{r, j} E_D[j]\right) \oplus E_P[r] \qquad (0 \le r < R).
```

**Theorem 5.2 (Syndrome-Only Equivalence).** *(Formalized in `TowerLchShardEc.syndrome_only_equivalence`.) For every systematic linear code over a characteristic-2 field with parity-check matrix $`H = [H_D \mid H_P]`$ and systematic generator $`[I_K \mid G_{\mathrm{sys}}^\top]^\top`$, the full-stripe algebraic syndrome depends strictly on the $`R`$ rows of $`\mathrm{Syn}`$:*

```math
H_P \cdot \mathrm{Syn} = H \cdot \mathbf{E}_{\mathrm{comb}}, \qquad S_t = \bigoplus_{r=0}^{R-1} v_{K+r}\, \xi_{K+r}^t \, \mathrm{Syn}[r] \quad (\text{affine GRS, } 0 \le t < R).
```

*Proof:* Every systematic codeword $`(D, G_{\mathrm{sys}} D)`$ lies in $`\ker H`$, giving $`H_D = H_P G_{\mathrm{sys}}`$ in characteristic $`2`$. Left-multiplying $`\mathrm{Syn} = G_{\mathrm{sys}} E_D \oplus E_P`$ by $`H_P`$ yields $`H_P \mathrm{Syn} = H_P G_{\mathrm{sys}} E_D \oplus H_P E_P = H_D E_D \oplus H_P E_P = H \mathbf{E}_{\mathrm{comb}}`$. $`\blacksquare`$

*(Projective $`R = 2`$ RAID-6 uses an $`\infty`$ column with $`H_P = I_2`$ rather than affine GRS moments; at $`s = 0`$ it solves directly in $`O(1)`$ via discrete-log ratio, and at $`s \gt 0`$, $`e_{\max} = \lfloor (2 - s)/2 \rfloor = 0`$ bypasses error location.)*

<a id="sec-5-3"></a>
### 5.3 Exact GRS Descriptors Across All Algebraic Code Families ($`N = 2 \dots 2^{24}`$)

| Algebraic Code Family | Evaluation Points $`\xi_i`$ | Dual Weights $`v_i`$ | Systematic Generator $`G_{r, d}`$ |
| :--- | :--- | :--- | :--- |
| **RAID-5 ($`R = 1`$)** | Single parity check $`H = [1, \dots, 1]`$ | $`v_i = 1`$ | $`G_{0, d} = 1`$ |
| **Projective RAID-6 ($`\mathbb{F}_{2^8}, R = 2`$)** | $`\xi_j = g^j`$ ($`g = \mathtt{0x02}`$), $`\xi_K = 0`$, $`\xi_{K+1} = \infty`$ | Projective rows $`[1, \dots, 1, 1, 0]`$ and $`[1, \dots, g^{K-1}, 0, 1]`$ | $`G_{0, d} = 1`$, $`G_{1, d} = \mathtt{0x02}^d`$ |
| **Normalized Cauchy ($`\mathbb{F}_{2^8} R \ge 3`$; $`\mathbb{F}_{2^{16}} R \ge 2`$)** | $`\xi_j = \iota(j)`$ ($`j \lt K`$), $`\xi_{K+r} = \iota(K + r)`$ | $`v_j = \frac{\xi_K \oplus \xi_j}{B(\xi_j)}`$, $`v_{K+r} = \frac{\xi_K}{\xi_{K+r} B'(\xi_{K+r})}`$ ($`B(z) = \prod_{u=0}^{R-1}(z \oplus \xi_{K+u})`$) | $`C'_{r, d} = \frac{\xi_{K+r}(\xi_K \oplus \xi_d)}{\xi_K(\xi_{K+r} \oplus \xi_d)}`$ |
| **LCH Families ($`\mathbb{F}_{2^8}`$, `PhiLCH16`, `PhiLCH32`)** | $`\xi_i = \omega_{\mathrm{coord}(i)}`$ ($`\gamma = 0`$; $`0`$ at parity $`0`$ in HR, data $`0`$ in LR) | $`v_i = Z_{\mathrm{punc}}(\xi_i) / \kappa_n`$ ($`v_i \equiv 1`$ when $`\mathcal{I}_{\mathrm{punc}} = \emptyset`$ and $`\kappa_n = 1`$) | Scaled-Cauchy formulas below |

**Dual-Weight Derivations:**
- *Normalized Cauchy:* Lagrange-interpolating $`z^t`$ ($`0 \le t \lt R`$) on the $`R`$ roots of $`B(z)`$, evaluating at $`z = \xi_d`$, and scaling by $`(\xi_K \oplus \xi_d)/B(\xi_d)`$ yields $`\sum_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t C'_{r, d} = v_d \xi_d^t`$, proving $`H_P C' = H_D`$.
- *LCH Families:* Factoring $`s_n(x) = W(x) Z_{\mathrm{short}}(x) Z_{\mathrm{punc}}(x)`$ across wire, shortened, and punctured points writes every codeword as $`P(x) = Z_{\mathrm{short}}(x) f(x)`$ ($`\deg f \lt K`$, $`g_i = Z_{\mathrm{short}}(\xi_i)`$). Differentiating $`s_n`$ at any wire root $`\xi_i`$ gives $`\kappa_n = W'(\xi_i) Z_{\mathrm{short}}(\xi_i) Z_{\mathrm{punc}}(\xi_i)`$, so $`v_i = (g_i W'(\xi_i))^{-1} = Z_{\mathrm{punc}}(\xi_i) / \kappa_n`$. $`\blacksquare`$

#### Closed-Form LCH Generator Entries, Spillover Identities & Dyadic-Coset Products

With systematic message domain $`\mathcal{B} = \mathcal{I}_{\mathrm{data}} \cup \mathcal{I}_{\mathrm{short}}`$ and $`A_{\mathcal{B}}(x) = \prod_{c \in \mathcal{B}}(x - \omega_c)`$, Lagrange interpolation gives $`G_{r, d} = A_{\mathcal{B}}(\xi_{K+r}) / \big(A'_{\mathcal{B}}(\xi_d)(\xi_{K+r} \oplus \xi_d)\big)`$. On canonical unit-normalized bases ($`\kappa_t = \kappa_n = 1, \gamma = 0`$):

1. **Zero-Spillover (HighRate & LowRate):** Both layouts unify into

```math
G_{r, d} = \frac{s_t(\omega_{\mathrm{blk}\cdot T})}{\xi_{K+r} \oplus \xi_d}, \qquad \mathrm{blk} = \begin{cases} \lfloor \mathrm{coord}(d) / T \rfloor & \text{(HighRate)}, \\ \lfloor \mathrm{coord}(K + r) / T \rfloor & \text{(LowRate)}. \end{cases}
```

2. **Spillover Block-0 MiniLCH Identities:** In HighRate Spillover, $`\Lambda_{\mathrm{mini}}(x) Q_d(x) = s_t(x)`$ with $`Q_d(x) = \prod_{u=R}^{T-1}(x \oplus \omega_u)`$ and $`s_t' \equiv 1`$, giving $`Q_d(\omega_r) = 1/\Lambda'_{\mathrm{mini}}(\omega_r)`$ and $`1/Q'_d(\omega_{R+j}) = \Lambda_{\mathrm{mini}}(\omega_{R+j})`$ (and dually in LowRate Spillover over $`[K, T)`$).
3. **$`O(\log^2 N_{\mathrm{par}})`$ Dyadic-Coset Interval Products:** Any contiguous interval $`[L, U) \subseteq [0, 2^n)`$ partitions into at most $`\max(1, 2(n - 1))`$ aligned cosets $`[c_i, c_i + 2^{k_i})`$ ($`\le 46`$ cosets on $`[0, 2^{24})`$), evaluating $`Q_d(\xi)`$ or $`Z_{\mathrm{punc}}(\xi)`$ via $`\prod_i s_{k_i}(\xi \oplus \omega_{c_i})`$ with zero dense tables.

<a id="54-om-log-m-log-log-m-zero-multiply-cantor-to-monomial-syndrome-extraction"></a>
### 5.4 $`O(M \log M \log\log M)`$ Zero-Multiply Cantor-to-Monomial Syndrome Extraction

On unshifted unit-derivative LCH domains ($`\gamma = 0, \rho_j = \kappa_j = 1`$), letting $`M = 2^k`$ be $`T`$ (HighRate) or $`N_{\mathrm{par}}`$ (LowRate), Cheetah extracts all $`R`$ monomial syndromes $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t y_r`$ in three steps:

1. **Weighted Cantor LCH-IFFT of Length $`M`$:** Interpolate $`w_r := v_{K+r} y_r`$ at $`\mathrm{coord}(K + r)`$ ($`0`$ elsewhere) via one length-$`M`$ LCH-IFFT into $`U(X) = \sum_{j=0}^{M-1} \hat{u}_j \bar{X}_j`$ in $`O(M \log M)`$ field multiplies.
2. **Zero-Multiply Pure-XOR Cantor-to-Monomial Conversion:** Because every unit-normalized $`s_j(X)`$ is monic over $`\mathbb{F}_2`$, converting $`(\hat{u}_j) \leftrightarrow (u_j)`$ is unitriangular over $`\mathbb{F}_2`$ (**zero field multiplies**). Splitting $`k`$ at $`L = 2^{\lfloor \log_2(k - 1) \rfloor} \lt k`$ ($`D = 2^L`$) yields the per-element XOR recurrence $`a(k) = a(L) + a(k - L) + (k - L)/2`$ ($`a(1) = 0`$), solving to $`a(k) = (k \log_2 k)/4`$ at power-of-two $`k`$ ($`O(M \log M \log\log M)`$ XORs). At recursion width $`2h`$ with $`q = h / D`$ and $`\mathrm{shift} = h - q \ge q`$, the intervals $`[h, h+q) \cap [h+\mathrm{shift}, 2h) = \emptyset`$ and $`[q, h) \cap [h, h+\mathrm{shift}) = \emptyset`$ are disjoint, allowing in-place execution with zero temporary buffer.
3. **Reverse-Order $`s_k(X)`$ Laurent Division (0 Multiplies):** Since $`s'_k \equiv 1`$ on $`V_k`$, expanding $`U(X)/s_k(X) = \sum_{c=0}^{M-1} U(\omega_c)/(X - \omega_c) = \sum_{t=0}^\infty S_t X^{-1-t}`$ and multiplying by $`s_k(X) = X^M \oplus \bigoplus_{j \lt k,\, \theta_{k, j} = 1} X^{2^j}`$ yields:

```math
S_t = u_{M - 1 - t} \;\oplus\; \bigoplus_{\substack{0 \le j < k \\ \theta_{k, j} = 1 \\ t \ge M - 2^j}} S_{t - (M - 2^j)} \qquad (t = 0, \dots, R - 1),
```

costing **zero multiplies** — and **zero XORs** for all $`t \lt M - 1`$ whenever $`k \in \{1, 2, 4, 8, 16\}`$ (since $`s_k(X) = X^{2^k} + X`$).

*Linearity for Delta Parity Updates:* By characteristic-$`2`$ linearity, updating a subset of data shards by $`\Delta D = D_{\mathrm{new}} \oplus D_{\mathrm{old}}`$ updates all $`R`$ parity shards directly via $`P_{\mathrm{new}} = P_{\mathrm{old}} \oplus G_{\mathrm{sys}} \Delta D`$ without reading untouched data shards; on non-GFNI SIMD backends, both syndrome projection and $`\mathbb{F}_{2^8}`$ polynomial evaluation execute via bit-sliced / split-nibble lookup tables over `0x11D`.

---

> **Navigation:** [← Prev: Ch. 5b — PhiLCH32 Transposed Cauchy Proof](05b-philch32-transposed-cauchy-proof.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 7 — Solvers, Root Finders & Repair →](07-shard-ec-solvers-and-repair.md)
