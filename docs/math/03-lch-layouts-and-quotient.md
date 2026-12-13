> **Navigation:** [← Prev: Ch. 2 — Additive FFTs & LCH Basis](02-additive-fft-lch-basis.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 4 — 16-Bit Tower-LCH (PhiLCH16) →](04-tower-lch-philch16.md)

# Chapter 3: Two-Profile LCH Layouts, Fast Interpolation & Deferred-Shear Quotient

> [!NOTE]
> **What you'll learn in this chapter (§3.5–§3.8):** How HighRate/LowRate Zero-Spillover and Spillover Block-0 layouts eliminate `MidRateFull` across every valid `(K, R)`, how Theorem 3.2 unifies zero-virtual-padding Algorithms 4 & 5, and how FWHT erasure locators, barycentric fastpaths, reduced quotient locators, and deferred-shear cropped bulk IFFTs cut few-loss high-rate repair to `O(K (1 + log q))` on unshifted Zero-Spillover profiles (disabled under Spillover and affine shifts).

---

## 3 (Part II). Block-Structured LCH Profiles & Fast Erasure Decoding

### 3.5 Two-Profile Zero-`MidRateFull` Layout, Spillover Block-0 Interpolation & Unified Alg 4 / Alg 5

Earlier LCH codecs fell back to an <i>O</i>(<i>N</i> log <i>N</i>) full-parent path (`MidRateFull`) whenever a non-power-of-two rate near field capacity <i>C</i> = 2<sup><i>D</i></sup> satisfied both nextpow2(<i>R</i>) + <i>K</i> &gt; <i>C</i> and nextpow2(<i>K</i>) + <i>R</i> &gt; <i>C</i> (e.g., 200 + 50 in GF(2⁸), 43,690 + 21,846 in GF(2¹⁶), or 11,184,810 + 5,592,406 in GF(2³²)).

Cheetah eliminates `MidRateFull` across all three LCH domains (<i>C</i> = 256, 65,536, and effective capacity 2<sup>22</sup> or 2<sup>24</sup>). For every nontrivial coding configuration (<i>K</i> ≥ 1, <i>R</i> ≥ 1, <i>K</i> + <i>R</i> ≤ <i>C</i>; the degenerate <i>R</i> = 0 case requires no parity transform), (<i>K</i>, <i>R</i>) maps to **one of four block-structured layouts**—`HighRate` (<i>R</i> ≤ <i>K</i>, <i>T</i> = nextpow2(<i>R</i>), <i>N</i><sub>par</sub> = min(<i>C</i>, nextpow2(<i>T</i> + <i>K</i>)), <i>d</i><sub>gap</sub> = <i>T</i> − <i>R</i>, bulk<sub><i>k</i></sub> = min(<i>K</i>, <i>N</i><sub>par</sub> − <i>T</i>), spill = <i>K</i> − bulk<sub><i>k</i></sub>) or `LowRate` (<i>K</i> &lt; <i>R</i>, <i>T</i> = nextpow2(<i>K</i>), <i>N</i><sub>par</sub> = min(<i>C</i>, nextpow2(<i>T</i> + <i>R</i>)), <i>d</i><sub>gap</sub> = <i>T</i> − <i>K</i>, bulk<sub><i>r</i></sub> = min(<i>R</i>, <i>N</i><sub>par</sub> − <i>T</i>), spill = <i>R</i> − bulk<sub><i>r</i></sub>):

| Layout Profile | Degree Bound on <i>P</i> | Data Coordinates | Parity Coordinates | Shortened (Zero) Coordinates | Punctured (Unused) Coordinates |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **HighRate Zero-Spillover** (spill = 0) | deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>T</i> | [<i>T</i>, <i>T</i> + <i>K</i>) | [0, <i>R</i>) | [<i>T</i> + <i>K</i>, <i>N</i><sub>par</sub>) | [<i>R</i>, <i>T</i>) |
| **HighRate Spillover** (spill &gt; 0, <i>N</i><sub>par</sub> = <i>C</i>) | deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>R</i> | [<i>T</i>, <i>N</i><sub>par</sub>) ∪ [<i>R</i>, <i>R</i> + spill) | [0, <i>R</i>) | [<i>R</i> + spill, <i>T</i>) | ∅ (**zero punctured!**) |
| **LowRate Zero-Spillover** (spill = 0) | deg <i>P</i> &lt; <i>T</i> | [0, <i>K</i>) | [<i>T</i>, <i>T</i> + <i>R</i>) | [<i>K</i>, <i>T</i>) | [<i>T</i> + <i>R</i>, <i>N</i><sub>par</sub>) |
| **LowRate Spillover** (spill &gt; 0, <i>N</i><sub>par</sub> = <i>C</i>) | deg <i>P</i> &lt; <i>K</i> | [0, <i>K</i>) | [<i>T</i>, <i>N</i><sub>par</sub>) ∪ [<i>K</i>, <i>K</i> + spill) | ∅ | [<i>K</i> + spill, <i>T</i>) |

**Feasibility Invariant:** Whenever spill &gt; 0, we necessarily have <i>N</i><sub>par</sub> = <i>C</i>. In HighRate, <i>K</i> + <i>R</i> ≤ <i>C</i> ⇒ spill = <i>K</i> − (<i>C</i> − <i>T</i>) = (<i>K</i> + <i>R</i> − <i>C</i>) + (<i>T</i> − <i>R</i>) ≤ <i>d</i><sub>gap</sub>; dually in LowRate, spill = <i>R</i> − (<i>C</i> − <i>T</i>) = (<i>K</i> + <i>R</i> − <i>C</i>) + (<i>T</i> − <i>K</i>) ≤ <i>d</i><sub>gap</sub>. Hence overflow shards always fit inside Block 0's <i>d</i><sub>gap</sub> spare slots (with the remaining [<i>R</i> + spill, <i>T</i>) shortened to zero in HighRate Spillover and [<i>K</i> + spill, <i>T</i>) punctured in LowRate Spillover).

#### Top-Block Sum & Spillover Degree Lemma

**Lemma 3.1 (Block-Sum Identity).** *Let <i>N</i><sub>par</sub> = 2<sup><i>n</i></sup> = <i>B</i> · <i>T</i> with <i>T</i> = 2<sup><i>t</i></sup>, and let $`P(x) = \sum_{q=0}^{B-1} Q_q(x)\, \bar{X}_{q T}(x)`$ (where deg <i>Q<sub>q</sub></i> &lt; <i>T</i>) be any polynomial of degree &lt; <i>N</i><sub>par</sub> written in the novel basis over <i>W</i> = <i>γ</i> ⊕ <i>V<sub>n</sub></i>. On each block `blk` ∈ {0, …, <i>B</i> − 1} (coset <i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>V<sub>t</sub></i>), let `IFFT`<sub>`blk`</sub> recover the degree-&lt; <i>T</i> novel-basis interpolant of <i>P</i> restricted to block `blk`. Then:*

```math
\bigoplus_{\text{blk}=0}^{B-1} \mathrm{IFFT}_{\text{blk}}\!\left(P|_{\text{blk}}\right) \;=\; Q_{B-1}(x) \qquad \text{(top } T \text{ novel-basis coefficients of } P\text{)}.
```

*Proof.* On block `blk`, the outer factor <i>X̄<sub>qT</sub></i>(<i>x</i>) is constant and equals $`\bar{X}_{q T}(\omega_{\text{blk}\cdot T})`$, so $`\mathrm{IFFT}_{\text{blk}}(P|_{\text{blk}}) = \sum_{q=0}^{B-1} Q_q(x) \, \bar{X}_{q T}(\omega_{\text{blk}\cdot T})`$. Summing over all `blk` ∈ [0, <i>B</i>) evaluates the top-stage inverse-transform sum $`\bigoplus_{\text{blk}=0}^{B-1} \bar{X}_{q T}(\omega_{\text{blk}\cdot T})`$, which equals `0` for every <i>q</i> &lt; <i>B</i> − 1 and equals `1` for <i>q</i> = <i>B</i> − 1 (the leading coefficient of an additive-coset polynomial is the XOR sum of its evaluations, normalized by $`\prod_{j=t}^{n-1} \bar{s}_j(v_j) = 1`$). ■

Three immediate consequences govern all of Cheetah's LCH encoding and 1-erasure recovery:

**1. Zero-Spillover HighRate (<i>O</i>(<i>N</i>(1 + log <i>R</i>)) payload transforms):** Because deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>T</i> = (<i>B</i> − 1)<i>T</i>, we have <i>Q</i><sub><i>B</i>−1</sub>(<i>x</i>) ≡ 0, giving the exact block-sum conservation identity:

```math
\mathrm{IFFT}_0(\text{parity}) = \bigoplus_{\text{blk}=1}^{B-1} \mathrm{IFFT}_{\text{blk}}(\text{data}_{\text{blk}}).
```

One output-pruned size-<i>T</i> FFT<sub>0</sub> emits all <i>R</i> parity shards.

**2. Spillover HighRate (<i>O</i>(<i>N</i>(1 + log <i>R</i>)) payload transforms + Block-0 Gap Interpolation):** Because deg <i>P</i> &lt; <i>N</i><sub>par</sub> − <i>R</i> = (<i>B</i> − 1)<i>T</i> + <i>d</i><sub>gap</sub>, we have **deg <i>Q</i><sub><i>B</i>−1</sub> &lt; <i>d</i><sub>gap</sub>**. Accumulating $`h_{\text{acc}} = \bigoplus_{\text{blk}=1}^{B-1} \mathrm{IFFT}_{\text{blk}}(\text{bulk\_data}_{\text{blk}})`$ and evaluating <i>h</i><sub>0</sub> = FFT<sub>0</sub>(<i>h</i><sub>acc</sub>) on Block 0 yields $`\Delta(x) := P|_{\gamma \oplus V_t}(x) \oplus h_0(x) = Q_{B-1}(x)`$ with **deg Δ &lt; <i>d</i><sub>gap</sub>**! Forming the <i>d</i><sub>gap</sub> discrepancies across the **entire gap** [<i>R</i>, <i>T</i>)—<i>δ<sub>j</sub></i> = <i>h</i><sub>0</sub>[<i>R</i> + <i>j</i>] ⊕ (spill data if <i>j</i> &lt; spill else 0)—uniquely determines Δ(<i>x</i>) on [0, <i>R</i>) either via its static <i>R</i> × <i>d</i><sub>gap</sub> Lagrange matrix:

```math
P(\omega_i) = h_0[i] \;\oplus\; \bigoplus_{j=0}^{d_{\text{gap}}-1} C_{i, j}\,\delta_j, \qquad C_{i, j} = \frac{\prod_{l=0}^{d_{\text{gap}}-1}(\omega_i \oplus \omega_{R+l})}{(\omega_i \oplus \omega_{R+j})\prod_{l \neq j}(\omega_{R+j} \oplus \omega_{R+l})},
```

or via a static size-<i>T</i> `MiniLCH` pass using the Block-0 parity locator $`\Lambda_{\text{mini}}(x) := \prod_{i=0}^{R-1}(x - \omega_i)`$ (weighting <i>W</i>[<i>R</i> + <i>j</i>] = <i>δ<sub>j</sub></i> · Λ<sub>mini</sub>(<i>ω</i><sub><i>R</i>+<i>j</i></sub>), <i>W</i>[0 … <i>R</i> − 1] = 0, running <i>w<sub>c</sub></i> = IFFT<sub>0</sub>(<i>W</i>), formal derivative <i>w<sub>c</sub></i>′, and <i>e<sub>v</sub></i> = FFT<sub>0</sub>(<i>w<sub>c</sub></i>′) to obtain <i>P</i>(<i>ω<sub>i</sub></i>) = <i>h</i><sub>0</sub>[<i>i</i>] ⊕ <i>e<sub>v</sub></i>[<i>i</i>] / Λ′<sub>mini</sub>(<i>ω<sub>i</sub></i>)).

**3. 1-Erasure Pure-XOR Identity (Zero-Punctured Profiles):** Whenever the parent domain has **zero punctured coordinates** (HighRate Spillover, HighRate Zero-Spillover with <i>R</i> = <i>T</i>, LowRate Zero-Spillover with <i>T</i> + <i>R</i> = <i>N</i><sub>par</sub>, or LowRate Spillover with <i>K</i> + <i>R</i> = <i>N</i><sub>par</sub>), every non-shard coordinate in <i>W</i> is shortened to zero and deg <i>P</i> &lt; <i>N</i><sub>par</sub> − 1. Applying Lemma 3.1 at <i>T</i> = 1 gives <i>a</i><sub><i>N</i><sub>par</sub>−1</sub> = 0, hence:

```math
\bigoplus_{j=0}^{K-1} D_j \;\oplus\; \bigoplus_{r=0}^{R-1} P_r = 0,
```

so any single erased shard (data or parity) is recovered by pure XOR with zero field multiplications.

**4. Dual LowRate Encode (<i>O</i>(<i>N</i>(1 + log <i>K</i>)) payload transforms):** In Zero-Spillover, pad Block 0 with shortened zeros on [<i>K</i>, <i>T</i>), run one input-pruned IFFT<sub>0</sub>, and evaluate FFT<sub>`blk`</sub> across bulk parity blocks `blk` ≥ 1. In Spillover, first interpolate the unique degree-&lt; <i>K</i> polynomial <i>P</i> from [0, <i>K</i>) onto the **entire gap** [<i>K</i>, <i>T</i>) via the static Lagrange matrix or static size-<i>T</i> `MiniLCH`, emit the spill spillover parities from [<i>K</i>, <i>K</i> + spill), then run `coeffs` = IFFT<sub>0</sub>(<i>b</i><sub>0</sub>) and evaluate FFT<sub>`blk`</sub>(`coeffs`) across bulk parity blocks `blk` ≥ 1.

<a id="thm-alg5"></a>
#### Theorem 3.2 — Unified Zero-Virtual-Padding Algorithm 5 (HighRate) & Dual Algorithm 4 (LowRate)

Earlier formulations of [Chen et al. (2026)](08-references.md#ref-it2026) Algorithm 5 padded the erasure set with virtual erasures up to exact cardinality <i>T</i> so deg Λ = <i>T</i>. Cheetah's unified formulation eliminates **all** virtual padding while handling Zero-Spillover, Spillover Block-0, and full data+parity recovery in one proof.

**Theorem 3.2 (Unified Zero-Virtual-Padding Alg 5 — HighRate).** *Let <i>W</i> := <i>γ</i> ⊕ <i>V<sub>n</sub></i> (|<i>V<sub>n</sub></i>| = 2<sup><i>n</i></sup> = <i>N</i><sub>par</sub>) and let $`\mathcal{E} \subset [0, N_{\text{par}})`$ index the exact erased-plus-punctured parent coordinates with **no virtual erasures**:*
- *Zero-Spillover:* $`\mathcal{E} = \mathcal{E}_{\text{par}} \cup [R, T) \cup \mathcal{E}_{\text{bulk}}`$, so $`\lvert\mathcal{E}\rvert = e_{\text{actual}} + (T - R) \le T`$.
- *Spillover:* $`\mathcal{E} = \mathcal{E}_{\text{par}} \cup \mathcal{E}_{\text{spill}} \cup \mathcal{E}_{\text{bulk}}`$, so $`\lvert\mathcal{E}\rvert = e_{\text{actual}} \le R \le T`$.

*Define the monic locator $`\Lambda(x) := \prod_{e \in \mathcal{E}}(x - \omega_e)`$ (deg Λ = |ℰ|). Let <i>f̃</i><sub>blk</sub> equal <i>P</i> on surviving points of block `blk` ≥ 1 and 0 on erased/shortened points; accumulate $`h_{\text{later}} = \bigoplus_{\text{blk}=1}^{B-1}\mathrm{IFFT}_{\text{blk}}(\tilde{f}_{\text{blk}})`$ and evaluate <i>h</i><sub>0</sub> = FFT<sub>0</sub>(<i>h</i><sub>later</sub>). Let <i>F</i>(<i>x</i>) be the unique polynomial of degree &lt; <i>N</i><sub>par</sub> − <i>T</i> matching <i>f̃</i><sub>blk</sub> on blocks 1 … <i>B</i> − 1 and <i>h</i><sub>0</sub> on Block 0 (by Lemma 3.1), and define the residual polynomial <i>D</i><sub>res</sub>(<i>x</i>) := <i>P</i>(<i>x</i>) ⊕ <i>F</i>(<i>x</i>). Then:*

**1. Exact Quotient Bound (Zero Virtual Padding):** By construction, <i>D</i><sub>res</sub>(<i>ω<sub>i</sub></i>) = 0 at every surviving point outside Block 0, while Λ(<i>ω<sub>i</sub></i>) = 0 at every erased point. Thus <i>Z</i>(<i>x</i>) := <i>D</i><sub>res</sub>(<i>x</i>) Λ(<i>x</i>) vanishes on all of <i>W</i> ∖ (<i>γ</i> ⊕ <i>V<sub>t</sub></i>), so <i>U</i>(<i>x</i>) := <i>s<sub>n</sub></i>(<i>x</i> ⊕ <i>γ</i>) / <i>s<sub>t</sub></i>(<i>x</i> ⊕ <i>γ</i>) (degree <i>N</i><sub>par</sub> − <i>T</i>) divides <i>Z</i>(<i>x</i>): write <i>Z</i>(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>). Counting degrees in both layouts:
- Zero-Spillover: deg <i>D</i><sub>res</sub> &lt; <i>N</i><sub>par</sub> − <i>T</i> and deg Λ ≤ <i>T</i> ⇒ deg <i>Q</i> &lt; <i>T</i>.
- Spillover: deg <i>D</i><sub>res</sub> &lt; <i>N</i><sub>par</sub> − <i>R</i> and deg Λ ≤ <i>R</i> ⇒ deg <i>Q</i> &lt; (<i>N</i><sub>par</sub> − <i>R</i>) + <i>R</i> − (<i>N</i><sub>par</sub> − <i>T</i>) = <i>T</i>.

Hence **deg <i>Q</i> &lt; <i>T</i> identically with zero virtual padding.**

**2. Block-0 Recovery of <i>Z</i><sub>0</sub>(<i>x</i>) := <i>U</i><sub>0</sub> · <i>Q</i>(<i>x</i>):** Since <i>s<sub>n</sub></i>(<i>x</i> ⊕ <i>γ</i>) = <i>U</i>(<i>x</i>) <i>s<sub>t</sub></i>(<i>x</i> ⊕ <i>γ</i>) with constant derivatives <i>s<sub>n</sub></i>′ = <i>κ<sub>n</sub></i> and <i>s<sub>t</sub></i>′ = <i>κ<sub>t</sub></i>, L'Hôpital's rule on Block 0 (<i>γ</i> ⊕ <i>V<sub>t</sub></i>, where <i>s<sub>t</sub></i>(<i>x</i> ⊕ <i>γ</i>) = 0) gives the nonzero constant <i>U</i><sub>0</sub> = <i>κ<sub>n</sub></i> / <i>κ<sub>t</sub></i>. Therefore <i>z</i><sub>eval0</sub>[<i>i</i>] := (<i>f</i><sub>0</sub>[<i>i</i>] ⊕ <i>h</i><sub>0</sub>[<i>i</i>]) Λ(<i>ω<sub>i</sub></i>) (set to 0 on ℰ and with <i>f</i><sub>0</sub>[<i>i</i>] = 0 on shortened zeros [<i>R</i> + spill, <i>T</i>)) equals <i>Z</i><sub>0</sub>(<i>ω<sub>i</sub></i>) at every <i>i</i> ∈ [0, <i>T</i>), and <i>z</i> = IFFT<sub>0</sub>(<i>z</i><sub>eval0</sub>) recovers <i>Z</i><sub>0</sub>(<i>x</i>) identically.

**3. Bulk Recovery (`blk` ≥ 1):** At any erased bulk index $`i \in \mathcal{E}_{\text{bulk}}`$ in block `blk` ≥ 1, <i>s<sub>t</sub></i>(<i>x</i> ⊕ <i>γ</i>) takes the nonzero constant value <i>s<sub>t</sub></i>(<i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>γ</i>) = <i>s<sub>t</sub></i>(<i>v</i>(`blk` · <i>T</i>)) (strictly using the unshifted subspace vector <i>v</i>(`blk` · <i>T</i>) so arbitrary affine shifts <i>γ</i> ≠ 0 work identically). Differentiating <i>U</i>(<i>x</i>) <i>s<sub>t</sub></i>(<i>x</i> ⊕ <i>γ</i>) = <i>s<sub>n</sub></i>(<i>x</i> ⊕ <i>γ</i>) at <i>ω<sub>i</sub></i> (where <i>U</i>(<i>ω<sub>i</sub></i>) = 0) yields <i>U</i>′(<i>ω<sub>i</sub></i>) = <i>κ<sub>n</sub></i> / <i>s<sub>t</sub></i>(<i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>γ</i>). Differentiating <i>D</i><sub>res</sub>(<i>x</i>) Λ(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>) at <i>ω<sub>i</sub></i> (where Λ(<i>ω<sub>i</sub></i>) = <i>U</i>(<i>ω<sub>i</sub></i>) = 0) gives <i>D</i><sub>res</sub>(<i>ω<sub>i</sub></i>) Λ′(<i>ω<sub>i</sub></i>) = <i>U</i>′(<i>ω<sub>i</sub></i>) <i>Q</i>(<i>ω<sub>i</sub></i>) = (<i>κ<sub>t</sub></i> / <i>s<sub>t</sub></i>(<i>ω</i><sub>`blk`·<i>T</i></sub> ⊕ <i>γ</i>)) <i>Z</i><sub>0</sub>(<i>ω<sub>i</sub></i>), whence (since <i>F</i>(<i>ω<sub>i</sub></i>) = 0):

```math
P(\omega_i) = \frac{\kappa_t}{s_t(\omega_{\text{blk}\cdot T} \oplus \gamma)} \cdot \frac{\mathrm{FFT}_{\text{blk}}(z)(\omega_i)}{\Lambda'(\omega_i)} \qquad (i \in \mathcal{E}_{\text{bulk}}).
```

**4. Block-0 Recovery (Erased Spillover Data & Erased Parities, Zero Re-Encode Pass):** At any erased Block-0 index $`i \in [0, T) \cap \mathcal{E}`$, we have Λ(<i>ω<sub>i</sub></i>) = 0 ⇒ <i>Q</i>(<i>ω<sub>i</sub></i>) = 0, annihilating the <i>U</i>′(<i>ω<sub>i</sub></i>) <i>Q</i>(<i>ω<sub>i</sub></i>) product-rule term. Differentiating <i>D</i><sub>res</sub>(<i>x</i>) Λ(<i>x</i>) = <i>U</i>(<i>x</i>) <i>Q</i>(<i>x</i>) at <i>ω<sub>i</sub></i> therefore yields <i>D</i><sub>res</sub>(<i>ω<sub>i</sub></i>) Λ′(<i>ω<sub>i</sub></i>) = <i>U</i><sub>0</sub> <i>Q</i>′(<i>ω<sub>i</sub></i>) = <i>Z</i><sub>0</sub>′(<i>ω<sub>i</sub></i>):

```math
P(\omega_i) = \frac{\mathrm{FFT}_0(z')(\omega_i)}{\Lambda'(\omega_i)} \oplus h_0(\omega_i) \qquad (i \in [0, T) \cap \mathcal{E}).
```

When all bulk data shards are erased, <i>h</i><sub>0</sub> ≡ 0, omitting the forward FFT<sub>0</sub>(<i>h</i><sub>later</sub>) pass completely. ■

**Unified Dual LowRate Algorithm 4 & Clean-Block Shortcut:**

**Clean-Block Shortcut:** If **any** full bulk parity block `blk*` ≥ 1 has zero erasures, <i>c</i> = IFFT<sub>`blk*`</sub>(<i>P</i>|<sub>`blk*`</sub>) recovers the entire degree-&lt; <i>T</i> polynomial <i>P</i> directly with zero locator evaluation: FFT<sub>0</sub>(<i>c</i>) restores all lost data and spillover parities, and FFT<sub>`blk`</sub>(<i>c</i>) restores lost bulk parities on dirty blocks.

**General Unified Alg 4:** Let ℰ collect all erased data indices in [0, <i>K</i>), erased bulk parities in [<i>T</i>, <i>T</i> + bulk<sub><i>r</i></sub>), and (under Spillover) erased spillover parities [<i>K</i>, <i>K</i> + spill) plus punctured [<i>K</i> + spill, <i>T</i>) (or under Zero-Spillover, punctured [<i>T</i> + <i>R</i>, <i>N</i><sub>par</sub>)). Define <i>y</i><sub>`blk`</sub>(<i>ω<sub>i</sub></i>) := <i>P</i>(<i>ω<sub>i</sub></i>) Λ(<i>ω<sub>i</sub></i>) on surviving coordinates of block `blk` and 0 on erased/punctured/shortened coordinates. Because deg(<i>P</i> Λ) &lt; <i>N</i><sub>par</sub> in both layouts (Zero-Spillover: deg <i>P</i> &lt; <i>T</i>, $`\lvert\mathcal{E}\rvert \le N_{\text{par}} - T`$; Spillover: deg <i>P</i> &lt; <i>K</i>, $`\lvert\mathcal{E}\rvert \le N_{\text{par}} - K`$) and every summand on the right below has degree (<i>N</i><sub>par</sub> − <i>T</i>) + deg <i>Y</i><sub>`blk`</sub> &lt; <i>N</i><sub>par</sub>, matching both sides at all <i>N</i><sub>par</sub> points of <i>W</i> gives an **exact polynomial equality** in <b>F</b>[<i>x</i>]:

```math
(P \Lambda)(x) = \sum_{\text{blk}=0}^{B-1} \frac{s_n(x \oplus \gamma)}{s_t(x \oplus \gamma \oplus v(\text{blk}\cdot T))} \cdot \frac{\kappa_t}{\kappa_n} \, Y_{\text{blk}}(x),
```

where <i>Y</i><sub>`blk`</sub>(<i>x</i>) := IFFT<sub>`blk`</sub>(<i>y</i><sub>`blk`</sub>) has degree &lt; <i>T</i>. Because this is an exact polynomial identity in <b>F</b>[<i>x</i>], differentiating both sides at an **erased Block-0 coordinate** <i>ω<sub>e</sub></i> ($`e \in [0, T) \cap \mathcal{E}`$, where <i>s<sub>t</sub></i>(<i>ω<sub>e</sub></i> ⊕ <i>γ</i>) = 0 and <i>Y</i><sub>0</sub>(<i>ω<sub>e</sub></i>) = <i>y</i><sub>0</sub>(<i>ω<sub>e</sub></i>) = 0 kills the <i>U</i>′(<i>ω<sub>e</sub></i>) <i>Y</i><sub>0</sub>(<i>ω<sub>e</sub></i>) term!) gives:

```math
g(x) := Y_0'(x) \;\oplus\; \bigoplus_{\text{blk}=1}^{B-1} \frac{\kappa_t}{s_t(\omega_{\text{blk}\cdot T} \oplus \gamma)} \, Y_{\text{blk}}(x), \qquad P(\omega_e) = \frac{\mathrm{FFT}_0(g)(\omega_e)}{\Lambda'(\omega_e)} \quad (e \in [0, T) \cap \mathcal{E}).
```

Evaluating FFT<sub>0</sub>(<i>g</i>) across all of Block 0 restores erased data, erased spillover parities, **and** punctured Block-0 slots simultaneously, so <i>c</i> = IFFT<sub>0</sub>(<i>b</i><sub>0</sub>) followed by FFT<sub>`blk`</sub>(<i>c</i>) restores any lost bulk parities with zero re-run of Block-0 interpolation.

<a id="sec-3-6"></a>
### 3.6 Fast <i>O</i>(<i>N</i><sub>par</sub> log <i>N</i><sub>par</sub>) FWHT Erasure Locator & Coset-Partitioned Bridges

Naively evaluating $`\Lambda(\omega_i) = \prod_{e \in \mathcal{E}}(\omega_i \oplus \omega_e)`$ and $`\Lambda'(\omega_e) = \prod_{e' \in \mathcal{E} \setminus \{e\}}(\omega_e \oplus \omega_{e'})`$ across all <i>i</i> ∈ [0, <i>N</i><sub>par</sub>) costs <i>O</i>(<i>N</i><sub>par</sub> · <i>E</i>) scalar field operations (where <i>E</i> := |ℰ|).

Using discrete logarithms in the cyclic multiplicative group GF(2<sup><i>b</i></sup>)<sup>×</sup> (order 2<sup><i>b</i></sup> − 1), products become modular sums. Recalling that <i>ω<sub>i</sub></i> ⊕ <i>ω<sub>e</sub></i> = <i>v</i>(<i>i</i> `xor` <i>e</i>), define the **subspace logarithm kernel** on <i>d</i> ∈ [0, <i>N</i><sub>par</sub>) with an explicit **sentinel value <i>L</i>[0] := 0**:

```math
L[0] := 0, \qquad L[d] := \log\!\big(v(d)\big) \in \mathbb{Z}/(2^b - 1)\mathbb{Z} \quad (d \neq 0).
```

Forming the XOR-convolution against the erasure indicator vector $`\mathbf{1}_{\mathcal{E}}[e] \in \{0, 1\}`$:

```math
C[i] \equiv \sum_{e \in \mathcal{E}} L[i \mathbin{\mathrm{xor}} e] \pmod{2^b - 1}
```

evaluates **both** desired quantities simultaneously in one transform:
- For any **surviving index** <i>i</i> ∉ ℰ, every term has <i>i</i> `xor` <i>e</i> ≠ 0, so <i>C</i>[<i>i</i>] ≡ log Λ(<i>ω<sub>i</sub></i>) (mod 2<sup><i>b</i></sup> − 1).
- For any **erased index** <i>i</i> ∈ ℰ (where log Λ(<i>ω<sub>i</sub></i>) = log(0) is undefined), the sentinel <i>L</i>[0] = 0 silently skips the self-term <i>e</i> = <i>i</i>, leaving $`C[i] \equiv \sum_{e \in \mathcal{E} \setminus \{i\}} \log(\omega_i \oplus \omega_e) = \log \Lambda'(\omega_i) \pmod{2^b - 1}`$!

A length-2<sup><i>n</i></sup> **Fast Walsh–Hadamard Transform (FWHT)** over $`\mathbb{Z}/(2^b - 1)\mathbb{Z}`$ diagonalizes XOR-convolution in <i>O</i>(<i>N</i><sub>par</sub> log <i>N</i><sub>par</sub>) integer additions/subtractions. Because <i>n</i> ≤ <i>b</i>, the exact modular inverse of 2<sup><i>n</i></sup> is a single bit-shift:

```math
2^n \cdot 2^{b - n} = 2^b \equiv 1 \pmod{2^b - 1} \implies (2^n)^{-1} \equiv 2^{b - n} \pmod{2^b - 1}.
```

**Algorithmic Accelerations for Structured or Sparse Erasures:**
1. **Dense-Coset Closed-Form + Signed Residual:** If a size-2<sup><i>k</i></sup> aligned coset <i>c</i> + <i>V<sub>k</sub></i> is mostly erased, its full-coset factor collapses to the single evaluation <i>s<sub>k</sub></i>(<i>ω<sub>i</sub></i> ⊕ <i>ω<sub>c</sub></i>) (with derivative <i>κ<sub>k</sub></i> inside the coset), leaving only a tiny signed multiset of positive/negative residual points to adjust in log space.
2. **Tang–Han–Chen Coset-Partitioned Polynomial Bridge ([Tang, Han & Chen, 2026](08-references.md#ref-thc2026)):** When <i>E</i> ≪ <i>N</i><sub>par</sub>, choose a coset size <i>B</i><sub>loc</sub> = 2<sup><i>τ</i></sup> ≥ <i>E</i>. Evaluate Λ on Coset 0 ([0, <i>B</i><sub>loc</sub>))—via a size-<i>B</i><sub>loc</sub> FWHT when all erasures lie inside Coset 0, or direct XOR-log summation in <i>O</i>(<i>B</i><sub>loc</sub> <i>E</i>) scalar additions in general—then interpolate the degree-&lt; <i>B</i><sub>loc</sub> polynomial $`\hat{\Lambda}(X) = \Lambda(X) \oplus \mathbf{1}_{E = B_{\text{loc}}}\, s_{\tau}(X \oplus \gamma)`$ via one size-<i>B</i><sub>loc</sub> LCH-IFFT and differentiate it in <i>O</i>(<i>B</i><sub>loc</sub> log <i>B</i><sub>loc</sub>) pure XORs (adding <i>κ<sub>τ</sub></i> to coefficient 0 when <i>E</i> = <i>B</i><sub>loc</sub>). Evaluating Λ̂ on each needed coset <i>ω</i><sub>base</sub> ⊕ <i>V<sub>τ</sub></i> via a size-<i>B</i><sub>loc</sub> LCH-FFT—and adding back that coset's constant <i>s<sub>τ</sub></i>(<i>ω</i><sub>base</sub> ⊕ <i>γ</i>) whenever <i>E</i> = <i>B</i><sub>loc</sub>—plus evaluating Λ′ strictly on dirty cosets reduces total locator work to <i>O</i>(<i>B</i><sub>loc</sub> <i>E</i> + <i>N</i><sub>par</sub> log <i>B</i><sub>loc</sub>) (or <i>O</i>(<i>N</i><sub>par</sub> log <i>B</i><sub>loc</sub>) when all erasures lie in Coset 0).

*(See [code_details.md §4](../../code_details.md#4-cache-hierarchy-blocking-nt-egress--algorithmic-fastpath-crossovers) for Cheetah's 4-branch dispatch thresholds and 512-bit/256-bit SIMD FWHT kernels.)*

### 3.7 Algebraic Fastpaths: Barycentric Weights, Single-Block Recovery & Sparse `w ⊕ 1` FFT

#### 1. Zero-FWHT Barycentric & Dual-Lagrange Weights

When <i>e<sub>D</sub></i> ≥ 1 data shards at parent coordinates $`\mathcal{C}_{\text{lost}} = \{c_0, \dots, c_{e_D - 1}\}`$ are erased and we select <i>e<sub>D</sub></i> surviving parity coordinates $`\mathcal{C}_{\text{psurv}} = \{p_0, \dots, p_{e_D - 1}\}`$, let ℬ be the static systematic message coordinate set ([<i>T</i>, <i>N</i><sub>par</sub>) for HighRate Zero-Spillover, [<i>R</i>, <i>N</i><sub>par</sub>) for HighRate Spillover, [0, <i>T</i>) for LowRate Zero-Spillover, [0, <i>K</i>) for LowRate Spillover), with monic vanishing polynomial $`A_{\mathcal{B}}(x) := \prod_{j \in \mathcal{B}}(x - \omega_j)`$. Swapping $`\mathcal{C}_{\text{lost}}`$ for $`\mathcal{C}_{\text{psurv}}`$ gives the surviving interpolation set $`\mathcal{B}' = (\mathcal{B} \setminus \mathcal{C}_{\text{lost}}) \cup \mathcal{C}_{\text{psurv}}`$, whose vanishing polynomial satisfies:

```math
A_{\mathcal{B}'}(x) = A_{\mathcal{B}}(x) \cdot \frac{\prod_{p \in \mathcal{C}_{\text{psurv}}}(x - \omega_p)}{\prod_{c \in \mathcal{C}_{\text{lost}}}(x - \omega_c)}.
```

Precomputing the static log-weights $`W[i] := \sum_{j \in \mathcal{B} \setminus \{i\}} \log(\omega_i \oplus \omega_j) \pmod{q - 1}`$ (for <i>q</i> = 2<sup><i>b</i></sup>) once at setup, taking limits at $`c_i \in \mathcal{C}_{\text{lost}}`$ and $`c_s \in \mathcal{B}'`$ yields the exact Lagrange weight <i>ℓ</i><sub><i>i</i>, <i>s</i></sub> from surviving shard <i>c<sub>s</sub></i> to lost data shard <i>c<sub>i</sub></i> in <i>O</i>(<i>e<sub>D</sub></i>) modular additions (zero runtime FWHT!):

```math
\log N_i \equiv W[c_i] + \sum_{u=0}^{e_D - 1} \log(\omega_{c_i} \oplus \omega_{p_u}) - \sum_{d \neq i} \log(\omega_{c_i} \oplus \omega_{c_d}) \pmod{q - 1},
```

```math
\log D_s \equiv W[c_s] + \sum_{u : p_u \neq c_s} \log(\omega_{c_s} \oplus \omega_{p_u}) - \sum_{d=0}^{e_D - 1} \log(\omega_{c_s} \oplus \omega_{c_d}) \pmod{q - 1},
```

```math
\ell_{i, s} = \exp\!\left(\log N_i - \log D_s - \log(\omega_{c_i} \oplus \omega_{c_s}) \bmod (q - 1)\right).
```

Over GF(2³²) (where discrete-log tables are infeasible), the exact same ratio evaluates directly via Montgomery batch inversion—and on HighRate zero-punctured/spillover layouts with tiny total erasure count, the dual constant-weight Lagrange form expresses each lost shard directly from all <i>N</i> − <i>E</i> surviving shards without constructing a subproduct tree.

#### 2. Single-Block Coset Parity Recovery

In HighRate Zero-Spillover mode with <i>R</i> = <i>T</i> ≥ 2 (zero punctured slots), zero parity erasures, and all lost data shards confined to a single bulk block `blk*` ≥ 1, Lemma 3.1 directly isolates that block:

```math
\mathrm{IFFT}_{\text{blk}^*}(\text{block}_{\text{blk}^*}) = \mathrm{IFFT}_0(\text{parity}) \;\oplus\; \bigoplus_{\substack{\text{blk} \ge 1 \\ \text{blk} \neq \text{blk}^*}} \mathrm{IFFT}_{\text{blk}}(\text{block}_{\text{blk}}).
```

One output-pruned FFT<sub>`blk*`</sub> restores every lost shard in block `blk*` with zero locator evaluation, zero formal derivative, and identical transform work to encoding.

#### 3. Sparse-Block `w ⊕ 1` Subtree-Skipping FFT

During Alg 5 bulk recovery (or Alg 4 sparse evaluation), a dirty size-<i>T</i> block often needs only a few target outputs (e.g., a single erasure at coordinate <i>T</i> − 1, where naive prefix pruning [0, max erased] still evaluates the whole block). From the forward LCH Radix-2 butterfly:

```math
x' = x \oplus w \cdot y, \qquad y' = x' \oplus y = x \oplus (w \oplus 1) \cdot y,
```

both halves have **identical** algebraic form: the right half simply replaces the raw field twiddle <i>w</i> by **<i>w</i> ⊕ 1** (applied to the field element before any constant pre-folding, so arbitrary affine shifts <i>γ</i> ≠ 0 are preserved identically). Recursing only into non-empty target subtrees executes, for a single target at **any** coordinate in [0, <i>T</i>), exactly:

```math
\sum_{r=0}^{t - 1} 2^r = T - 1 \text{ half-butterflies} \qquad \text{vs.} \qquad T \log_2 T \text{ full-FFT half-butterflies}
```

on that output path (reducing that block's forward-FFT butterfly count by 12× at <i>T</i> = 4,096 and 14× at <i>T</i> = 16,384; overall decode speedup also depends on the shared inverse-transform and locator phases).

<a id="algo-02-03"></a>
### 3.8 Unified Reduced Quotient Locator &amp; Cropped Bulk Inverse Transform

Theorem 3.2 eliminated virtual padding, yet in HighRate mode with <i>b</i> ≪ <i>R</i> ≤ <i>T</i> bulk erasures (for example, <i>b</i> = 8 erasures on a block with <i>R</i> = 1,000, <i>T</i> = 1,024), forming the full Block-0 locator over [0, <i>T</i>) still inflates deg <i>Z</i><sub>0</sub> by the <i>T</i> − <i>R</i> unused punctured slots [<i>R</i>, <i>T</i>) (e.g., $`\deg Z_0 \lt b + (T - R) = 32`$ instead of <i>b</i> = 8) while forcing the unreduced Block-0 transform IFFT<sub><i>T</i></sub> and every bulk block inverse transform IFFT<sub><i>T</i></sub> to run at full size <i>T</i>. Two coupled theorems collapse both costs to the actual erasure count.

**Theorem 3.3 (Unified Reduced Quotient Locator — HighRate Alg 5).** *In HighRate mode on <i>W</i> = <i>γ</i> ⊕ <i>V<sub>n</sub></i> ($`N_{\text{par}} = B \cdot T`$, <i>T</i> = 2<sup><i>t</i></sup>), let $`b := \lvert\mathcal{E}_{\text{bulk}}\rvert`$ be the bulk erasure count and let <i>g</i> denote the Block-0 degree overhead: <i>g</i> := 0 under Zero-Spillover ($`\deg P \lt N_{\text{par}} - T`$) and <i>g</i> := <i>T</i> − <i>R</i> under Spillover ($`\deg P \lt N_{\text{par}} - R`$). Choose any aligned Block-0 subcoset $`\Omega_v := \omega_v \oplus V_\ell \subseteq \gamma \oplus V_t`$ of size <i>q</i> = 2<sup><i>ℓ</i></sup> ≤ <i>T</i> ($`v = c \cdot q \in [0, T)`$), and let $`J := \mathcal{U}_0 \cap [v, v + q)`$ collect strictly the unavailable coordinates **inside** [<i>v</i>, <i>v</i> + <i>q</i>) (erased parities in [0, <i>R</i>), plus punctured slots in [<i>R</i>, <i>T</i>) under Zero-Spillover or erased spillover data in $`[R, R + \text{spill})`$ under Spillover) subject to*

```math
b + g + \lvert J \rvert \le q.
```

*(A valid subcoset always exists, since <i>q</i> = <i>T</i>, <i>v</i> = 0 recovers Theorem 3.2's bound <i>b</i> + <i>g</i> + |<i>J</i>| ≤ <i>T</i>.) Define the **reduced quotient locator** omitting all unused punctured parities and outside erasures:*

```math
\Lambda_{\text{red}}(x) := \Lambda_B(x) \, \Lambda_J(x) = \prod_{e \in \mathcal{E}_{\text{bulk}}} (x - \omega_e) \prod_{j \in J} (x - \omega_j), \qquad \deg \Lambda_{\text{red}} = b + \lvert J \rvert.
```

*Let $`D_{\text{res}}(x) := P(x) \oplus F(x)`$ be the residual polynomial from Theorem 3.2 (so $`\deg D_{\text{res}} \lt (N_{\text{par}} - T) + g`$). Then:*
1. **Reduced Degree Bound (deg <i>Z</i><sub>0</sub> &lt; <i>q</i>):** *Because $`D_{\text{res}} \Lambda_{\text{red}}`$ vanishes on all of $`W \setminus (\gamma \oplus V_t)`$, $`U(x) = s_n(x \oplus \gamma)/s_t(x \oplus \gamma)`$ divides $`D_{\text{res}} \Lambda_{\text{red}} = U(x) Q_B(x)`$ with*

```math
\deg Q_B \lt \big((N_{\text{par}} - T) + g\big) + (b + \lvert J \rvert) - (N_{\text{par}} - T) = b + g + \lvert J \rvert \le q.
```

   *Hence $`Z_0(x) := U_0 \, Q_B(x)`$ satisfies deg <i>Z</i><sub>0</sub> &lt; <i>q</i> (its top <i>T</i> − <i>q</i> novel-basis coefficients vanish identically) and is recovered from the <i>q</i> points of Ω<sub><i>v</i></sub> alone via one size-<i>q</i> transform $`z = \mathrm{IFFT}_q(z_{\text{eval}}|_{\Omega_v},\; \text{shift} = v)`$.*
2. **Sparse Degree-&lt; <i>q</i> Bulk Recovery:** *Every dirty bulk block evaluates <i>Z</i><sub>0</sub> strictly on dirty size-<i>q</i> subcosets $`\omega_{\text{blk}\cdot T + u} \oplus V_\ell`$ ($`u \in \{0, q, \dots, T - q\}`$) via $`\mathrm{FFT}_q(z,\; \text{shift} = \text{blk} \cdot T + u)`$ (avoiding a full size-<i>T</i> transform whenever <i>q</i> &lt; <i>T</i>), recovering $`P(\omega_i) = \frac{\kappa_t}{s_t(\omega_{\text{blk}\cdot T} \oplus \gamma)} \cdot \frac{Z_0(\omega_i)}{\Lambda'_{\text{red}}(\omega_i)}`$.*
3. **Block-0 Recovery (Inside and Outside Ω<sub><i>v</i></sub>):** *For erased targets inside Ω<sub><i>v</i></sub> (<i>i</i> ∈ <i>J</i>, where $`\Lambda_{\text{red}}(\omega_i) = 0`$), differentiating yields $`P(\omega_i) = h_0(\omega_i) \oplus Z'_0(\omega_i) / \Lambda'_{\text{red}}(\omega_i)`$ via a size-<i>q</i> derivative and $`\mathrm{FFT}_q(z',\; \text{shift} = v)`$. For any erased Block-0 target **outside** Ω<sub><i>v</i></sub> ($`i \in [0, T) \setminus [v, v + q)`$, where $`\Lambda_{\text{red}}(\omega_i) \neq 0`$), direct evaluation requires **no derivative**:*

```math
P(\omega_i) = h_0(\omega_i) \;\oplus\; \frac{Z_0(\omega_i)}{\Lambda_{\text{red}}(\omega_i)} \qquad \big(i \in [0, T) \setminus [v, v + q)\big). \quad \blacksquare
```

**Theorem 3.4 (Cropped Bulk Inverse Transform <i>I</i>(<i>T</i>, <i>q</i>) &amp; Displaced Subcoset Shift Theorem).** *Under HighRate Zero-Spillover (<i>Q</i><sub><i>B</i>−1</sub> ≡ 0, $`\deg P \lt N_{\text{par}} - T`$) and an unshifted domain (<i>γ</i> = 0), restricting <i>h</i><sub>0</sub> to the displaced subcoset Ω<sub><i>v</i></sub> = <i>ω<sub>v</sub></i> ⊕ <i>V<sub>ℓ</sub></i> (<i>q</i> = 2<sup><i>ℓ</i></sup> &lt; <i>T</i>, <i>v</i> = <i>c</i> · <i>q</i>) does not require computing full size-<i>T</i> bulk inverse transforms. Specifically, for each bulk block `blk` ≥ 1, define the top-down collapsed leaf weights <i>α<sub>m</sub></i> (<i>m</i> ∈ [0, <i>T</i>/<i>q</i>)) starting from $`\alpha_{\text{root}} = 1`$ by splitting every top stage $`\text{st} = t - 1, \dots, \ell`$ across node base `base` with the **displaced-subcoset twiddle** $`w = \bar{s}_{\text{st}}\!\big(\omega_{((\text{blk}\cdot T) + \text{base}) \oplus v}\big)`$:*

```math
\alpha_{\text{left}} = (1 \oplus w)\,\alpha_{\text{parent}}, \qquad \alpha_{\text{right}} = w\,\alpha_{\text{parent}}.
```

*Then accumulating the <i>T</i> / <i>q</i> size-<i>q</i> leaf inverse transforms at displaced shifts $`((\text{blk}\cdot T) + m q) \oplus v`$ across all bulk blocks and applying one unshifted size-<i>q</i> forward transform yields <i>h</i><sub>0</sub>|<sub>Ω<sub><i>v</i></sub></sub> identically:*

```math
h_0\big|_{\Omega_v} = \mathrm{FFT}_q\!\left(\bigoplus_{\text{blk}=1}^{B-1} \bigoplus_{m=0}^{T/q - 1} \alpha_m \, \mathrm{IFFT}_q\!\big(\tilde{f}_{\text{blk}}[m q \dots m q + q - 1],\; \text{shift} = ((\text{blk}\cdot T) + m q) \oplus v\big),\;\; \text{shift} = 0\right).
```

*Proof.* By Lemma 3.1, $`h_0(x) = \bigoplus_{\text{blk}=1}^{B-1} H_{\text{blk}}(x)`$, where <i>H</i><sub>blk</sub>(<i>x</i>) ($`\deg H_{\text{blk}} \lt T`$) interpolates <i>f̃</i><sub>blk</sub> on $`\omega_{\text{blk}\cdot T} \oplus V_t`$. Introduce the shifted variable <i>y</i> := <i>x</i> ⊕ <i>ω<sub>v</sub></i> and set $`\tilde{H}_{\text{blk}}(y) := H_{\text{blk}}(y \oplus \omega_v)`$ ($`\deg \tilde{H}_{\text{blk}} \lt T`$). Because <i>γ</i> = 0, the map <i>a</i> ↦ <i>ω<sub>a</sub></i> is GF(2)-linear, so for every index <i>u</i> ∈ [0, <i>T</i>):

```math
\tilde{H}_{\text{blk}}\!\big(\omega_{((\text{blk}\cdot T) \oplus v) \oplus u}\big) = H_{\text{blk}}\!\big(\omega_{((\text{blk}\cdot T) \oplus v) \oplus u} \oplus \omega_v\big) = H_{\text{blk}}\!\big(\omega_{(\text{blk}\cdot T) \oplus u}\big) = \tilde{f}_{\text{blk}}[u].
```

Thus the unshifted novel-basis expansion $`\tilde{H}_{\text{blk}}(y) = \sum_{j=0}^{T-1} \tilde{c}_j \bar{X}_j(y)`$ is obtained directly by running $`\mathrm{IFFT}_T(\tilde{f}_{\text{blk}},\, \text{shift} = (\text{blk}\cdot T) \oplus v)`$ on the **unpermuted** input array <i>f̃</i><sub>blk</sub>. Evaluating <i>H</i><sub>blk</sub> on Ω<sub><i>v</i></sub> = <i>ω<sub>v</sub></i> ⊕ <i>V<sub>ℓ</sub></i> equals evaluating $`\tilde{H}_{\text{blk}}(y)`$ on <i>V<sub>ℓ</sub></i>. Because every novel-basis element <i>X̄<sub>j</sub></i>(<i>y</i>) with <i>j</i> ≥ <i>q</i> = 2<sup><i>ℓ</i></sup> contains a factor <i>s<sub>k</sub></i>(<i>y</i>) (<i>k</i> ≥ <i>ℓ</i>) that vanishes identically on <i>V<sub>ℓ</sub></i>, only the low <i>q</i> coefficients $`\tilde{c}[0 \dots q - 1]`$ survive, giving $`H_{\text{blk}}|_{\Omega_v} = \mathrm{FFT}_q(\tilde{c}[0 \dots q - 1],\, \text{shift} = 0)`$. In the inverse LCH butterfly at any top stage $`\text{st} \in [\ell, t - 1]`$, the low half satisfies $`L_{\text{out}} = L \oplus w(L \oplus R) = (1 \oplus w) L \oplus w R`$ while $`R_{\text{out}} = L \oplus R`$ feeds strictly into indices ≥ <i>q</i> and is discarded. Unfolding stages $`t - 1, \dots, \ell`$ top-down collapses all upper butterflies into the scalar leaf weights <i>α<sub>m</sub></i>, and summing linearly over `blk` = 1 … <i>B</i> − 1 completes the proof. ■

- **Asymptotic Bulk Savings:** Cropped bulk inversion lowers bulk transform complexity from <i>O</i>(<i>K</i> log <i>T</i>) to **<i>O</i>(<i>K</i>(1 + log <i>q</i>))** (collapsing at <i>q</i> = 1 to pure linear scalar accumulation with zero leaf transforms).
- **Exact Domain Preconditions & Outside-Parity Recovery:** Cropping is disabled under **Spillover** (where $`\deg Q_{B-1} \lt T - R`$ is permitted—whether <i>Q</i><sub><i>B</i>−1</sub> vanishes or not—and the intact-data identity $`P|_{\gamma \oplus V_t} = h_0^{\text{intact}} \oplus Q_{B-1}|_{\gamma \oplus V_t}`$ couples erased spillover data in $`[R, R + \text{spill}) \setminus [v, v + q)`$ to values of <i>h</i><sub>0</sub> outside Ω<sub><i>v</i></sub>) and under **affine shifts <i>γ</i> ≠ 0** (since Theorem 3.4's shifted-variable proof requires GF(2)-linearity $`\omega_{a \oplus b} = \omega_a \oplus \omega_b`$ and unshifted twiddles, whereas <i>γ</i> ≠ 0 gives $`\omega_a \oplus \omega_b = v(a \oplus b) \neq \omega_{a \oplus b}`$). Under Zero-Spillover full data+parity recovery with erased parities outside Ω<sub><i>v</i></sub>, because $`P|_{V_t} = h_0^{\text{intact}}`$ once all <i>K</i> data shards are recovered, outside erased parities are restored cleanly via one of five exact options: widening (<i>v</i>, <i>q</i>) to a single aligned covering subcoset $`\text{cov}_q \lt T`$ (when $`b + \lvert J(\text{cov})\rvert \le \text{cov}_q`$, keeping one bulk pass), direct barycentric accumulation when few outside parities exist, one small deferred cropped bulk pass $`I(T, q_{\text{out}})`$ over their covering subcoset $`[v_{\text{out}}, v_{\text{out}} + q_{\text{out}})`$ when $`q_{\text{out}} \lt T / 2`$, inline full-<i>T</i> <i>h</i><sub>0</sub> recovery when $`q_{\text{out}} \ge T / 2`$ or the outside-parity budget is exceeded, or masked parity re-encoding. *(See [code_details.md §4.3](../../code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates) for the GF(2⁸), `PhiLCH16`, and `PhiLCH32` realizations.)*

<a id="prop-deferred-shear"></a>
**Proposition 3.1 (Pure-GF(2⁸) Deferred-Shear Factorization for Cropped Bulk IFFT &amp; High-Rate Encode).** *Consider an unshifted Cantor domain (<i>γ</i> = 0, unit derivatives <i>ρ<sub>j</sub></i> = <i>κ<sub>j</sub></i> = 1), choose integers $`0 \le \text{st}_0 \le \ell \le g`$, and split any displaced leaf or block shift index as $`\text{shift} = \text{hi} \oplus \text{lo}`$ with lo ∈ [0, 2<sup><i>g</i></sup>) and 2<sup><i>g</i></sup> ∣ hi. For each stage $`\text{st} \in [\text{st}_0, \ell - 1]`$, define the uniform upper-triangular shear operator $`\mathbf{U}_{\text{st}}(h) := I_{2^{\ell - 1 - \text{st}}} \otimes \begin{pmatrix} 1 & h \\ 0 & 1 \end{pmatrix} \otimes I_{2^{\text{st}}}`$ acting strictly on index bit st by $`(x, y) \mapsto (x \oplus h y,\; y)`$. Then the size-<i>q</i> = 2<sup><i>ℓ</i></sup> inverse LCH transform factors identically as:*

```math
I_\ell(\text{hi} \oplus \text{lo}) \;=\; \left(\prod_{\text{st}=\text{st}_0}^{\ell - 1} \mathbf{U}_{\text{st}}\!\big(\bar{s}_{\text{st}}(\omega_{\text{hi}})\big)\right) \circ I_\ell^{(\text{st}_0 \dots \ell - 1)}(\text{lo}) \circ I_\ell^{(0 \dots \text{st}_0 - 1)}(\text{hi} \oplus \text{lo}).
```

*Moreover, because every $`\mathbf{U}_{\text{st}}(\bar{s}_{\text{st}}(\omega_{\text{hi}}))`$ is linear and depends solely on hi, it commutes past scalar leaf weights <i>α<sub>m</sub></i> and factors outside the sum over every group of leaves (or blocks) sharing the same upper index hi:*

```math
\bigoplus_{\text{lo}} \alpha_{\text{lo}}\, I_\ell(\text{hi} \oplus \text{lo})\, \mathbf{y}_{\text{lo}} \;=\; \left(\prod_{\text{st}=\text{st}_0}^{\ell - 1} \mathbf{U}_{\text{st}}\!\big(\bar{s}_{\text{st}}(\omega_{\text{hi}})\big)\right)\!\left(\bigoplus_{\text{lo}} \alpha_{\text{lo}}\, I_\ell^{(\text{st}_0 \dots \ell - 1)}(\text{lo})\, I_\ell^{(0 \dots \text{st}_0 - 1)}(\text{hi} \oplus \text{lo})\, \mathbf{y}_{\text{lo}}\right).
```

*Proof.* By §3.3, the inverse Radix-2 butterfly with twiddle <i>w</i> acts on a pair (<i>x</i>′, <i>y</i>′)<sup>⊤</sup> via $`B_{\text{inv}}(w) = \begin{pmatrix} 1 \oplus w & w \\ 1 & 1 \end{pmatrix}`$. Direct matrix multiplication in characteristic 2 gives:

```math
\begin{pmatrix} 1 & h \\ 0 & 1 \end{pmatrix} \begin{pmatrix} 1 \oplus w & w \\ 1 & 1 \end{pmatrix} = \begin{pmatrix} 1 \oplus w \oplus h & w \oplus h \\ 1 & 1 \end{pmatrix} = B_{\text{inv}}(w \oplus h).
```

Because <i>γ</i> = 0 makes <i>a</i> ↦ <i>ω<sub>a</sub></i> and $`\bar{s}_{\text{st}}`$ both GF(2)-linear, every stage-st butterfly twiddle splits as $`\bar{s}_{\text{st}}(\omega_{\text{hi} \oplus \text{lo} \oplus i}) = \bar{s}_{\text{st}}(\omega_{\text{hi}}) \oplus \bar{s}_{\text{st}}(\omega_{\text{lo} \oplus i})`$, where $`h_{\text{st}} := \bar{s}_{\text{st}}(\omega_{\text{hi}})`$ is independent of <i>i</i> ∈ [0, <i>q</i>). Hence the full stage-st inverse operator factors as $`L_{\text{st}}(\text{hi} \oplus \text{lo}) = \mathbf{U}_{\text{st}}(h_{\text{st}})\, L_{\text{st}}(\text{lo})`$. For any higher stage st′ &gt; st, flipping bit st of <i>i</i> adds $`v_{\text{st}} \in V_{\text{st}'} = \ker \bar{s}_{\text{st}'}`$, leaving every stage-st′ twiddle $`\bar{s}_{\text{st}'}(\omega_{\text{lo} \oplus i})`$ invariant; thus $`L_{\text{st}'}(\text{lo})`$ acts identically across the two halves of bit st and commutes with $`\mathbf{U}_{\text{st}}(h_{\text{st}})`$. Distinct shears $`\mathbf{U}_{\text{st}}`$ and $`\mathbf{U}_{\text{st}'}`$ act on disjoint tensor factors and commute pairwise. Sliding all $`\mathbf{U}_{\text{st}}(h_{\text{st}})`$ ($`\text{st} = \text{st}_0, \dots, \ell - 1`$) left past all higher local stages and pulling the common linear operator outside the $`\alpha_{\text{lo}}`$-weighted group sum completes the proof. ■

- **Exact Pure-GF(2⁸) Group Regimes:** On canonical `PhiLCH16` and `PhiLCH32` bases, every $`\bar{s}_{\text{st}}(V_8) \subseteq \mathbb{F}_{2^8}`$ for st ∈ [0, 7] (`256`-shard groups, <i>g</i> = 8, st<sub>0</sub> = 0, 0 ≤ <i>ℓ</i> ≤ 8), so **all** local leaf stages 0 … <i>ℓ</i> − 1 execute purely in GF(2⁸). Moreover, because <i>V</i><sub>9</sub> = <i>V</i><sub>8</sub> ⊕ GF(2) <i>u</i> satisfies <i>s</i><sub>1</sub>(<i>u</i>) = <i>u</i><sup>2</sup> + <i>u</i> = <i>α</i> ∈ GF(2⁸) and every $`s_{\text{st}} \in \mathbb{F}_{2^8}[x]`$ (st ≥ 1) factors through <i>s</i><sub>1</sub>, we have $`\bar{s}_{\text{st}}(V_9) \subseteq \mathbb{F}_{2^8}`$ for every st ∈ [1, 8] (`512`-shard groups, <i>g</i> = 9, st<sub>0</sub> = 1, requiring 1 ≤ <i>ℓ</i> ≤ 9; note <i>q</i> = 1 / <i>ℓ</i> = 0 is excluded since stage `0` does not exist). In the 512-shard regime, stage `0` remains a full shifted stage (as <i>s</i><sub>0</sub>(<i>u</i>) = <i>u</i> ∉ GF(2⁸) at local shift `256`), while stages 1 … <i>ℓ</i> − 1 execute purely in GF(2⁸) and the higher-field GF(2¹⁶) / GF(2³²) shears amortize once per 256/<i>q</i> or 512/<i>q</i> leaves!
- **Unified High-Rate Systematic Encode Specialization:** Setting <i>q</i> = <i>T</i> (<i>ℓ</i> = <i>t</i>) and $`\alpha_{\text{lo}} \equiv 1`$ applies Proposition 3.1 directly to HighRate Zero-Spillover systematic encoding ($`h_0 = \mathrm{FFT}_T(\bigoplus_{\text{blk}=1}^{B-1} I_t(\text{blk}\cdot T)\, \mathbf{d}_{\text{blk}}, 0)`$): for <i>t</i> ∈ [2, 6], `256`-shard groups ($`g = 8, \text{st}_0 = 0`$) run all local stages 0 … <i>t</i> − 1 in pure GF(2⁸), while `512`-shard groups ($`g = 9, \text{st}_0 = 1`$) run a full shifted stage `0` followed by pure-GF(2⁸) stages 1 … <i>t</i> − 1, with one deferred upper shear applied per group. *(See [code_details.md §4.3](../../code_details.md#43-algorithmic-fastpath-crossovers--dispatch-predicates).)*


---

> **Navigation:** [← Prev: Ch. 2 — Additive FFTs & LCH Basis](02-additive-fft-lch-basis.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [7-ISA Implementation](../../code_details.md) · [Next: Ch. 4 — 16-Bit Tower-LCH (PhiLCH16) →](04-tower-lch-philch16.md)
