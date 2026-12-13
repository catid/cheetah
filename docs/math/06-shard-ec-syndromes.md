> **Navigation:** [← Prev: Ch. 5 — 32-Bit Tower-LCH (PhiLCH32)](05-tower-lch-philch32.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 7 — Solvers, Root Finders & Repair →](07-shard-ec-solvers-and-repair.md)

# Chapter 6: Shard-Level Errors-and-Erasures — GRS Duals & Fast Syndrome Extraction

> [!NOTE]
> **What you'll learn in this chapter (§5.1–§5.4):** The bounded-distance MDS decoding contract (`2e + s <= R`, `d_min = R + 1`, Theorem 5.1), Syndrome-Only Equivalence (`H_P Syn = H E`, Theorem 5.2), closed-form Generalized Reed–Solomon (GRS) dual descriptors across all Direct and LCH wire families (`N = 2 … 2²⁴`), and `O(M log M log log M)` zero-multiply Cantor-to-Monomial basis conversion and Laurent division (following the initial `O(M log M)` weighted IFFT) in syndrome extraction.

---

## 5. Shard-Level Errors-and-Erasures: GRS Duals, Syndrome-Only Equivalence & Fast Syndrome Extraction

Sections 1–4 constructed systematic MDS **erasure** codes where lost shard indices are known. In storage scrubbing, silent bit-rot self-healing, and archival verification, corrupted shards arrive at **unknown** indices alongside known erasures—solved directly over the **exact same wire formats** with zero extra parity bytes.

### 5.1 Bounded-Distance MDS Decoding Contract (d_min = R + 1)

Because every Cheetah code is MDS of length <i>N</i> = <i>K</i> + <i>R</i> and dimension <i>K</i>, the Singleton bound holds with equality: every pair of distinct codewords differs in at least

```math
d_{\min} = N - K + 1 = R + 1
```

shard positions, where **shard-level Hamming distance** between two <i>S</i>-byte stripes counts the cardinality of the **union of differing shard indices across all symbol lanes**. Suppose a valid codeword $`\mathbf{c} = (D_0, \dots, D_{K-1}, P_0, \dots, P_{R-1})`$ is transmitted, <i>s</i> shards at known indices ℐ<sub>er</sub> are erased, and <i>e</i><sub>true</sub> unknown surviving shards at indices ℰ<sub>true</sub> ⊆ [0, <i>N</i>) ∖ ℐ<sub>er</sub> suffer arbitrary byte corruption $`\mathbf{\Delta}_{\text{true}}`$ (each <i>i</i> ∈ ℰ<sub>true</sub> nonzero on at least one symbol lane).

**Theorem 5.1 (Bounded-Distance Uniqueness & Outside-Radius Semantics).**
1. **Exactness Inside Radius (2 <i>e</i><sub>true</sub> + <i>s</i> ≤ <i>R</i>, <i>R</i> ≥ 1):** Puncturing the code to the <i>N</i> − <i>s</i> surviving coordinates yields an MDS code of minimum distance <i>d</i>′<sub>min</sub> = <i>d</i><sub>min</sub> − <i>s</i> = <i>R</i> − <i>s</i> + 1. Because the **closed** shard-level Hamming balls of radius <i>e</i><sub>max</sub> := ⌊(<i>R</i> − <i>s</i>)/2⌋ around distinct punctured codewords are pairwise disjoint (2 <i>e</i><sub>max</sub> ≤ <i>R</i> − <i>s</i> &lt; <i>d</i>′<sub>min</sub>, including <i>e</i><sub>max</sub> = 0), there is a **unique** codeword within radius <i>e</i><sub>max</sub> of the received surviving stripe—namely <b>c</b> itself. Bounded-distance decoding therefore recovers <b>c</b> bit-for-bit across all <i>S</i> bytes and identifies ℰ<sub>true</sub> deterministically.
2. **Outside-Radius Behavior (<i>s</i> &gt; <i>R</i>, <i>R</i> = 0, or 2 <i>e</i><sub>true</sub> + <i>s</i> &gt; <i>R</i>):**
   - If <i>s</i> &gt; <i>R</i>, insufficient surviving shards exist to determine a codeword (unrecoverable erasure count); at <i>R</i> = 0 with <i>s</i> = 0, no error-detection redundancy exists.
   - When <i>R</i> &gt; 0, <i>s</i> ≤ <i>R</i>, and 2 <i>e</i><sub>true</sub> + <i>s</i> &gt; <i>R</i>, the received surviving stripe either lies outside every closed radius-<i>e</i><sub>max</sub> codeword ball (detected as uncorrectable with zero mutation) or lies within distance ≤ <i>e</i><sub>max</sub> of a *different* valid codeword, to which any bounded-distance decoder converges.
   - *Concrete 1 + 2 Counterexample:* For the (3, 1) repetition code $`\mathcal{C} = \{(x, x, x)\}`$ (<i>K</i> = 1, <i>R</i> = 2, <i>d</i><sub>min</sub> = 3) starting from $`\mathbf{c} = (0, 0, 0)`$: receiving (1, 1, erased) (<i>e</i><sub>true</sub> = 2, <i>s</i> = 1, 2 <i>e</i><sub>true</sub> + <i>s</i> = 5 &gt; 2) sits at distance 0 from valid codeword (1, 1, 1) and decodes to (1, 1, 1) with 0 errors; receiving (1, 1, 0) (<i>e</i><sub>true</sub> = 2, <i>s</i> = 0) sits at distance 1 ≤ <i>e</i><sub>max</sub> = 1 from (1, 1, 1) and repairs shard 2 to `1`. ■

<a id="sec-5-2"></a>
### 5.2 Theorem 5.2 — Syndrome-Only Equivalence (H_P Syn = H E)

A linear (<i>N</i>, <i>K</i>) code over <b>F</b> is **Generalized Reed–Solomon** GRS<sub><i>K</i></sub>(<b><i>ξ</i></b>, <b>g</b>) if every codeword satisfies <i>c<sub>i</sub></i> = <i>g<sub>i</sub></i> <i>f</i>(<i>ξ<sub>i</sub></i>) for some deg <i>f</i> &lt; <i>K</i>, distinct evaluation points $`\xi_0, \dots, \xi_{N-1} \in \mathbb{F}`$, and nonzero column multipliers <i>g<sub>i</sub></i> ∈ <b>F</b><sup>×</sup>. Its **dual code** is the **row space** of the parity-check matrix $`H \in \mathbb{F}^{R \times N}`$, which is itself GRS<sub><i>R</i></sub>(<b><i>ξ</i></b>, <b>v</b>) with entries:

```math
H_{t, i} = v_i \, \xi_i^t \qquad (0 \le t \lt R, \; 0 \le i \lt N), \qquad v_i = \frac{1}{g_i \, W'(\xi_i)}, \qquad W(x) := \prod_{j=0}^{N-1} (x - \xi_j).
```

*Proof of GRS Duality:* For any deg <i>f</i> &lt; <i>K</i> and 0 ≤ <i>t</i> &lt; <i>R</i>, the polynomial <i>x<sup>t</sup></i> <i>f</i>(<i>x</i>) has degree ≤ <i>K</i> + <i>R</i> − 2 = <i>N</i> − 2 &lt; deg <i>W</i>. Expanding <i>x<sup>t</sup></i> <i>f</i>(<i>x</i>) by Lagrange interpolation on {<i>ξ</i><sub>0</sub>, …, <i>ξ</i><sub><i>N</i>−1</sub>} and reading the coefficient of <i>x</i><sup><i>N</i>−1</sup> (which vanishes since deg &lt; <i>N</i> − 1) yields the Lagrange residue identity $`\sum_{i=0}^{N-1} \xi_i^t f(\xi_i) / W'(\xi_i) = 0`$, i.e., $`\sum_{i=0}^{N-1} (v_i \xi_i^t)(g_i f(\xi_i)) = 0`$. Because the Vandermonde rows have rank <i>R</i> = <i>N</i> − <i>K</i>, they span the exact dual code. ■

Let the received stripe (with known-erased shards set to zero) be $`(\tilde{D}, \tilde{P}) = (D \oplus E_D, P \oplus E_P)`$, where <b>E</b><sub>comb</sub> = (<i>E<sub>D</sub></i>, <i>E<sub>P</sub></i>) is the combined error-plus-erasure vector (equal to <i>D<sub>j</sub></i> or <i>P<sub>r</sub></i> on ℐ<sub>er</sub>, $`\Delta_{\text{true}}[j]`$ on ℰ<sub>true</sub>, and 0 elsewhere). Define the raw systematic residual (**syndrome buffer**) by one systematic encode pass:

```math
\mathrm{Syn}[r] := \mathrm{encode}(\tilde{D})[r] \oplus \tilde{P}[r] = \left(\bigoplus_{j=0}^{K-1} G_{r, j} \, E_D[j]\right) \oplus E_P[r] \qquad (0 \le r \lt R).
```

**Theorem 5.2 (Syndrome-Only Equivalence).** *For every systematic linear code over a characteristic-2 field with parity-check matrix <i>H</i> = [<i>H<sub>D</sub></i> ∣ <i>H<sub>P</sub></i>] and systematic generator $`[I_K \mid G_{\text{sys}}^\top]^\top`$, the full-stripe algebraic syndrome $`H \cdot \mathbf{E}_{\text{comb}}`$ depends strictly on the <i>R</i> parity rows of Syn:*

```math
H_P \cdot \mathrm{Syn} = H \cdot \mathbf{E}_{\text{comb}}.
```

*In particular, whenever <i>H</i> is an affine GRS parity-check matrix <i>H</i><sub><i>t</i>, <i>i</i></sub> = <i>v<sub>i</sub></i> <i>ξ<sub>i</sub></i><sup><i>t</i></sup> (0 ≤ <i>t</i> &lt; <i>R</i>), evaluating the <i>t</i>-th row gives the moment expansion:*

```math
S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \, \xi_{K+r}^t \, \mathrm{Syn}[r] \qquad (0 \le t \lt R).
```

*(Note: Projective <i>R</i> = 2 RAID-6 uses an ∞ column with <i>H<sub>P</sub></i> = <i>I</i><sub>2</sub> rather than affine GRS moments; when <i>s</i> = 0 it is solved directly in <i>O</i>(1) via discrete-log ratio, and when <i>s</i> &gt; 0 we have <i>e</i><sub>max</sub> = ⌊(2 − <i>s</i>)/2⌋ = 0, bypassing error location.)*

*Proof.* Every systematic codeword (<i>D</i>, <i>G</i><sub>sys</sub> <i>D</i>) lies in ker <i>H</i>, so <i>H<sub>D</sub></i> <i>D</i> ⊕ <i>H<sub>P</sub></i> <i>G</i><sub>sys</sub> <i>D</i> = 0 for all $`D \in \mathbb{F}^K`$, giving <i>H<sub>D</sub></i> = <i>H<sub>P</sub></i> <i>G</i><sub>sys</sub> in characteristic 2. Left-multiplying Syn = <i>G</i><sub>sys</sub> <i>E<sub>D</sub></i> ⊕ <i>E<sub>P</sub></i> by <i>H<sub>P</sub></i> yields:

```math
H_P \cdot \mathrm{Syn} = H_P G_{\text{sys}} E_D \oplus H_P E_P = H_D E_D \oplus H_P E_P = H \cdot \mathbf{E}_{\text{comb}}.
```

Evaluating row <i>t</i> of <i>H<sub>P</sub></i> yields $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t \mathrm{Syn}[r]`$. ■

Computing all <i>R</i> GRS syndromes (<i>S</i><sub>0</sub>, …, <i>S</i><sub><i>R</i>−1</sub>) therefore never re-reads the <i>K</i> data shards after forming Syn, and Syn ≡ 0 on an intact stripe (<i>s</i> = 0) certifies validity in one pass.

<a id="sec-5-3"></a>
### 5.3 Exact GRS Descriptors Across All Algebraic Code Families (N = 2 … 2²⁴)

Every canonical Cheetah wire format is an exact affine GRS code (or projective <i>R</i> = 2 extension for RAID-6) over its native field:

| Algebraic Code Family | Evaluation Points <i>ξ<sub>i</sub></i> | Dual Weights <i>v<sub>i</sub></i> | Systematic Generator <i>G</i><sub><i>r</i>, <i>d</i></sub> |
| :--- | :--- | :--- | :--- |
| **RAID-5 (<i>R</i> = 1)** | Single parity check <i>H</i> = [1, …, 1] | <i>v<sub>i</sub></i> = 1 | <i>G</i><sub>0, <i>d</i></sub> = 1 |
| **Projective RAID-6 (GF(2⁸), <i>R</i> = 2)** | <i>ξ<sub>j</sub></i> = <i>g<sup>j</sup></i> (<i>g</i> = `0x03`), <i>ξ<sub>K</sub></i> = 0, <i>ξ</i><sub><i>K</i>+1</sub> = ∞ | Projective <i>H</i> with rows [1, …, 1, 1, 0] and [1, …, <i>g</i><sup><i>K</i>−1</sup>, 0, 1] | <i>G</i><sub>0, <i>d</i></sub> = 1, <i>G</i><sub>1, <i>d</i></sub> = `0x03`<sup><i>d</i></sup> |
| **Normalized Cauchy (GF(2⁸) <i>R</i> ≥ 3; GF(2¹⁶) <i>R</i> ≥ 2)** | <i>ξ<sub>j</sub></i> = <i>ι</i>(<i>j</i>) (<i>j</i> &lt; <i>K</i>), <i>ξ</i><sub><i>K</i>+<i>r</i></sub> = <i>ι</i>(<i>K</i> + <i>r</i>) | $`v_j = \dfrac{\xi_K \oplus \xi_j}{B(\xi_j)}`$, $`v_{K+r} = \dfrac{\xi_K}{\xi_{K+r}\, B'(\xi_{K+r})}`$ ($`B(z) = \prod_{u=0}^{R-1}(z \oplus \xi_{K+u})`$) | $`C'_{r, d} = \dfrac{\xi_{K+r}(\xi_K \oplus \xi_d)}{\xi_K(\xi_{K+r} \oplus \xi_d)}`$ |
| **LCH Families (GF(2⁸), `PhiLCH16`, `PhiLCH32`)** | <i>ξ<sub>i</sub></i> = <i>ω</i><sub>coord(<i>i</i>)</sub> (canonical <i>γ</i> = 0; `0` at parity `0` in HR, data `0` in LR) | $`v_i = Z_{\text{punc}}(\xi_i) / \kappa_n`$ (**<i>v<sub>i</sub></i> ≡ 1** when $`\mathcal{I}_{\text{punc}} = \emptyset`$ and <i>κ<sub>n</sub></i> = 1!) | Closed-form &amp; dyadic formulas below |

**Derivations of Dual Weights:**
- *Normalized Cauchy:* Let $`B(z) = \prod_{u=0}^{R-1}(z \oplus \xi_{K+u})`$. For any 0 ≤ <i>t</i> &lt; <i>R</i>, Lagrange-interpolating <i>z<sup>t</sup></i> on the <i>R</i> roots of <i>B</i>(<i>z</i>) gives $`z^t = \sum_{r=0}^{R-1} \xi_{K+r}^t \frac{B(z)}{(z \oplus \xi_{K+r}) B'(\xi_{K+r})}`$. Evaluating at <i>z</i> = <i>ξ<sub>d</sub></i> and multiplying both sides by (<i>ξ<sub>K</sub></i> ⊕ <i>ξ<sub>d</sub></i>) / <i>B</i>(<i>ξ<sub>d</sub></i>) immediately gives $`\sum_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t C'_{r, d} = v_d \xi_d^t`$, confirming <i>H<sub>P</sub></i> <i>C</i>′ = <i>H<sub>D</sub></i>.
- *LCH Families:* Factoring the parent vanishing polynomial across the disjoint partition of [0, <i>N</i><sub>par</sub>) into active wire points, shortened zeros, and punctured slots gives $`s_n(x) = W(x)\, Z_{\text{short}}(x)\, Z_{\text{punc}}(x)`$. Every codeword polynomial vanishes on $`\mathcal{I}_{\text{short}}`$, so it takes the form <i>P</i>(<i>x</i>) = <i>Z</i><sub>short</sub>(<i>x</i>) <i>f</i>(<i>x</i>) with deg <i>f</i> &lt; <i>K</i>—an exact GRS code with column multipliers <i>g<sub>i</sub></i> = <i>Z</i><sub>short</sub>(<i>ξ<sub>i</sub></i>). Differentiating <i>s<sub>n</sub></i>(<i>x</i>) at any wire root <i>ξ<sub>i</sub></i> (where <i>W</i>(<i>ξ<sub>i</sub></i>) = 0) yields <i>κ<sub>n</sub></i> = <i>W</i>′(<i>ξ<sub>i</sub></i>) <i>Z</i><sub>short</sub>(<i>ξ<sub>i</sub></i>) <i>Z</i><sub>punc</sub>(<i>ξ<sub>i</sub></i>), whence <i>v<sub>i</sub></i> = (<i>g<sub>i</sub></i> <i>W</i>′(<i>ξ<sub>i</sub></i>))<sup>−1</sup> = <i>Z</i><sub>punc</sub>(<i>ξ<sub>i</sub></i>) / <i>κ<sub>n</sub></i> (and <i>κ<sub>n</sub></i> = 1 on all canonical unit-normalized bases!). ■

#### Closed-Form LCH Generator Entries, Spillover Identities & Dyadic-Coset Products

Let $`\mathcal{B} := \mathcal{I}_{\text{data}} \cup \mathcal{I}_{\text{short}}`$ be the systematic message domain and $`A_{\mathcal{B}}(x) := \prod_{c \in \mathcal{B}}(x - \omega_c)`$. By Lagrange interpolation:

```math
G_{r, d} = \frac{A_{\mathcal{B}}(\xi_{K+r})}{A'_{\mathcal{B}}(\xi_d) \, (\xi_{K+r} \oplus \xi_d)}.
```

On canonical unit-normalized bases (<i>κ<sub>t</sub></i> = <i>κ<sub>n</sub></i> = 1, <i>γ</i> = 0):

**1. Zero-Spillover (HighRate & LowRate):** In HighRate, $`A_{\mathcal{B}}(x) = s_n(x)/s_t(x)`$, giving $`A_{\mathcal{B}}(\xi_{K+r}) = 1`$ and $`A'_{\mathcal{B}}(\xi_d) = 1/s_t(\omega_{\text{blk}\cdot T})`$; dually in LowRate, $`A_{\mathcal{B}}(x) = s_t(x)`$, giving $`A_{\mathcal{B}}(\xi_{K+r}) = s_t(\omega_{\text{blk}\cdot T})`$ and $`A'_{\mathcal{B}}(\xi_d) = 1`$. Both collapse to one formula:

```math
G_{r, d} = \frac{s_t(\omega_{\text{blk}\cdot T})}{\xi_{K+r} \oplus \xi_d}, \qquad \text{blk} = \begin{cases} \lfloor \text{coord}(d) / T \rfloor & \text{(HighRate)}, \\ \lfloor \text{coord}(K+r) / T \rfloor & \text{(LowRate)}. \end{cases}
```

**2. Spillover Block-0 MiniLCH Identities:** In HighRate Spillover, parity slots [0, <i>R</i>) and gap slots [<i>R</i>, <i>T</i>) partition <i>V<sub>t</sub></i>, so $`\Lambda_{\text{mini}}(x) \cdot Q_d(x) = s_t(x)`$ where $`Q_d(x) := \prod_{u=R}^{T-1}(x - \omega_u)`$. Differentiating with <i>s<sub>t</sub></i>′ ≡ 1 yields $`\Lambda'_{\text{mini}}(x) Q_d(x) \oplus \Lambda_{\text{mini}}(x) Q'_d(x) \equiv 1`$, immediately giving:

```math
Q_d(\omega_r) = \frac{1}{\Lambda'_{\text{mini}}(\omega_r)}, \qquad \frac{1}{Q'_d(\omega_{R+j})} = \Lambda_{\text{mini}}(\omega_{R+j}).
```

The dual identity holds identically in LowRate Spillover with <i>Q<sub>d</sub></i>(<i>x</i>) spanning [<i>K</i>, <i>T</i>).

**3. <i>O</i>(log<sup>2</sup> <i>N</i><sub>par</sub>) Dyadic-Coset Interval Products:** Any non-empty contiguous coordinate interval [<i>L</i>, <i>U</i>) ⊆ [0, 2<sup><i>n</i></sup>) greedily decomposes into disjoint aligned power-of-two cosets [<i>c<sub>i</sub></i>, <i>c<sub>i</sub></i> + 2<sup><i>k<sub>i</sub></i></sup>) (at most max(1, 2(<i>n</i> − 1)) cosets—at most **46** cosets and **506** squarings on [0, 2<sup>24</sup>), attained at [1, 2<sup>24</sup> − 1)). On each aligned coset, $`\prod_{u=c_i}^{c_i+2^{k_i}-1}(\xi \oplus \omega_u) = s_{k_i}(\xi \oplus \omega_{c_i})`$, so:

```math
\prod_{u=L}^{U-1}(\xi \oplus \omega_u) = \prod_{i} s_{k_i}(\xi \oplus \omega_{c_i})
```

evaluates <i>Q<sub>d</sub></i>(<i>ξ</i>) or <i>Z</i><sub>punc</sub>(<i>ξ</i>) in <i>O</i>(log<sup>2</sup> <i>N</i><sub>par</sub>) field operations with zero dense tables.

### 5.4 <i>O</i>(<i>M</i> log <i>M</i> log log <i>M</i>) Zero-Multiply Cantor-to-Monomial Syndrome Extraction

On LCH codes over an unshifted unit-derivative domain (<i>γ</i> = 0, <i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1), direct Horner evaluation of $`S_t = \bigoplus_{r=0}^{R-1} v_{K+r} \xi_{K+r}^t y_r`$ costs <i>O</i>(<i>R</i><sup>2</sup>) multiplications. Letting <i>M</i> = 2<sup><i>k</i></sup> be <i>T</i> (HighRate) or <i>N</i><sub>par</sub> (LowRate), Cheetah extracts all <i>R</i> monomial syndromes in **three steps**:

**Step 1 — Weighted Cantor LCH-IFFT of Length <i>M</i>:** Place <i>w<sub>r</sub></i> := <i>v</i><sub><i>K</i>+<i>r</i></sub> <i>y<sub>r</sub></i> at coordinate coord(<i>K</i> + <i>r</i>) (zeros elsewhere) and run an <i>M</i>-point LCH-IFFT to obtain the novel-basis polynomial $`U(X) = \sum_{j=0}^{M-1} \hat{u}_j \bar{X}_j`$ satisfying <i>U</i>(<i>ω<sub>c</sub></i>) = <i>w<sub>c</sub></i> on <i>V<sub>k</sub></i>. Given pre-available parity weights <i>v</i><sub><i>K</i>+<i>r</i></sub>, this costs **<i>O</i>(<i>M</i> log <i>M</i>) field multiplications** (if $`\mathcal{I}_{\text{punc}} \neq \emptyset`$, computing the <i>R</i> dyadic weights <i>v</i><sub><i>K</i>+<i>r</i></sub> on first use adds up to <i>O</i>(<i>R</i> log<sup>2</sup> <i>N</i><sub>par</sub>) scalar field operations).

**Step 2 — Zero-Multiply Pure-XOR Cantor-to-Monomial Basis Conversion:** Because every unit-normalized vanishing polynomial <i>s<sub>j</sub></i>(<i>X</i>) is monic with coefficients strictly in GF(2) (since <i>s<sub>j</sub></i>(<i>X</i>) = <i>s</i><sub><i>j</i>−1</sub>(<i>X</i>)<sup>2</sup> + <i>s</i><sub><i>j</i>−1</sub>(<i>X</i>) on all unit-normalized stages), the change-of-basis matrix from {<i>X̄<sub>j</sub></i>} to the monomial basis {<i>X<sup>j</sup></i>} is **unitriangular over GF(2)**. Converting $`(\hat{u}_j) \leftrightarrow (u_j)`$ therefore requires **zero field multiplications**—only XORs! Splitting <i>k</i> at the largest power of two <i>L</i> = 2<sup>⌊log<sub>2</sub>(<i>k</i> − 1)⌋</sup> &lt; <i>k</i> (with <i>D</i> = 2<sup><i>L</i></sup>) yields the exact per-element XOR recurrence:

```math
a(k) = a(L) + a(k - L) + \frac{k - L}{2}, \qquad a(1) = 0,
```

which solves to <i>a</i>(<i>k</i>) = (<i>k</i> log<sub>2</sub> <i>k</i>)/4 whenever <i>k</i> is a power of two (total **<i>O</i>(<i>M</i> log <i>M</i> log log <i>M</i>) field-element XORs**; e.g., at <i>M</i> = 2<sup>23</sup>, <i>a</i>(23) = 24 ⇒ 24 · 2<sup>23</sup> = 201,326,592 field-element XORs). Algebraically, at every recursion level of width 2 · `half` with <i>D</i> = 2<sup><i>L</i></sup> ≥ 2, setting <i>q</i> := `half` / <i>D</i> and `shift` := `half` − <i>q</i> ≥ <i>q</i> factors each Taylor-shift step into two sequential XOR maps between disjoint index intervals:

```math
[\text{half}, \; \text{half} + q) \cap [\text{half} + \text{shift}, \; 2\cdot\text{half}) = \emptyset, \qquad [q, \; \text{half}) \cap [\text{half}, \; \text{half} + \text{shift}) = \emptyset,
```

enabling in-place execution with zero temporary coefficient buffer (see [code_details.md §5.3](../../code_details.md#53-projection-deterministic-atomic-min-lane-sync--solver-thresholds) for its vectorized blocked in-place realization).

**Step 3 — Reverse-Order <i>s<sub>k</sub></i>(<i>X</i>) Laurent Division (0 Multiplies):** On the unshifted unit-derivative domain <i>V<sub>k</sub></i> (where <i>s<sub>k</sub></i>′(<i>ω<sub>c</sub></i>) ≡ 1), partial-fraction expansion of <i>U</i>(<i>X</i>) / <i>s<sub>k</sub></i>(<i>X</i>) yields the formal Laurent series:

```math
\frac{U(X)}{s_k(X)} = \sum_{c=0}^{M-1} \frac{U(\omega_c)}{X - \omega_c} = \sum_{t=0}^{\infty} \left(\bigoplus_{c=0}^{M-1} U(\omega_c) \, \omega_c^t\right) X^{-1 - t} = \sum_{t=0}^{\infty} S_t \, X^{-1 - t}.
```

Multiplying by the additive polynomial $`s_k(X) = X^M \oplus \bigoplus_{0 \le j \lt k,\, \theta_{k, j} = 1} X^{2^j}`$ (binary coefficients <i>θ</i><sub><i>k</i>, <i>j</i></sub> ∈ {0, 1}) and matching coefficients of <i>X</i><sup><i>M</i>−1−<i>t</i></sup> gives the exact zero-multiply recurrence:

```math
S_t = u_{M - 1 - t} \;\oplus\; \bigoplus_{\substack{0 \le j \lt k \\ \theta_{k, j} = 1 \\ t \ge M - 2^j}} S_{t - (M - 2^j)} \qquad (t = 0, \dots, R - 1),
```

requiring **zero multiplications**—and **zero XORs** for all <i>t</i> &lt; <i>M</i> − 1 whenever <i>k</i> ∈ {1, 2, 4, 8, 16} (since <i>s<sub>k</sub></i>(<i>X</i>) = <i>X</i><sup>2<sup><i>k</i></sup></sup> + <i>X</i> has no intermediate terms).

*Worked <i>M</i> = 4 (<i>k</i> = 2) Example:* Over <i>V</i><sub>2</sub> = GF(4), the novel basis is (1, <i>X</i>, <i>X</i><sup>2</sup> + <i>X</i>, <i>X</i><sup>3</sup> + <i>X</i><sup>2</sup>) and <i>s</i><sub>2</sub>(<i>X</i>) = <i>X</i><sup>4</sup> + <i>X</i>. Converting $`U(X) = \hat{u}_0 + \hat{u}_1 X + \hat{u}_2(X^2 + X) + \hat{u}_3(X^3 + X^2)`$ to monomials executes two XORs: $`u_1 = \hat{u}_1 \oplus \hat{u}_2`$ and $`u_2 = \hat{u}_2 \oplus \hat{u}_3`$ ($`u_0 = \hat{u}_0, u_3 = \hat{u}_3`$). Laurent division by <i>X</i><sup>4</sup> + <i>X</i> then reads out <i>S</i><sub>0</sub> = <i>u</i><sub>3</sub>, <i>S</i><sub>1</sub> = <i>u</i><sub>2</sub>, <i>S</i><sub>2</sub> = <i>u</i><sub>1</sub>, and <i>S</i><sub>3</sub> = <i>u</i><sub>0</sub> ⊕ <i>S</i><sub>0</sub>—zero multiplications!


---

> **Navigation:** [← Prev: Ch. 5 — 32-Bit Tower-LCH (PhiLCH32)](05-tower-lch-philch32.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 7 — Solvers, Root Finders & Repair →](07-shard-ec-solvers-and-repair.md)
