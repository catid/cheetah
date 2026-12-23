> **Navigation:** [← Prev: Ch. 6 — Shard-EC Duals & Syndromes](06-shard-ec-syndromes.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 7b — Solvers & Root-Finder Proofs →](07b-shard-ec-solvers-and-roots-proofs.md)

# Chapter 7: Native-Packet Projection, Adaptive Key-Equation Solvers & 2-Phase Repair

> [!NOTE]
> **What you'll learn in this chapter (§6.1–§6.4):** Why linear syndrome projection with full-stripe residual verification guarantees zero silent miscorrection inside $`2 e_{\mathrm{true}} + s \le R`$ (Theorem 6.1), the unified shifted Forney key equation with padded-reversal forward locator, Tiers 0–2 (`O(1)` Möbius ratio, Narrow-Prefix Stacked Hankel, Prefix-BM `64/256/1024`, Prefix-HGCD `4096+`, Half-GCD), deterministic root-finder dispatch, and the High-Rate Zero-Tail Degree Theorem (Theorem 6.2).

---

## 6. Native-Packet Projection, Adaptive Key-Equation Solvers & 2-Phase Syndrome-Domain Repair

### 6.1 Linear Projection Heuristic & Theorem 6.1 (Zero-Silent-Miscorrection & Adversarial Immunity)

Every symbol lane $`\ell`$ across an $`S`$-byte stripe has its unknown corrupted shard indices contained in the same stripe-wide union $`\mathcal{E}_{\mathrm{true}} \subseteq [0, N) \setminus \mathcal{I}_{\mathrm{er}}`$. Rather than solving $`S / (b/8)`$ scalar key equations, Cheetah linearly projects the $`R`$-row syndrome buffer into $`P_0`$ scalar columns:

```math
y^{(p)}_r = \bigoplus_{c} \mu(c, p) \bigoplus_{\ell=0}^{L_c - 1} \lambda(\ell, p)\, \mathrm{Syn}[r, c, \ell] \qquad (0 \le p < P_0,\; 0 \le r < R).
```

By linearity of $`H_P`$ and $`G_{\mathrm{sys}}`$, each projected column $`y^{(p)}`$ has unknown error support inside $`\mathcal{E}_{\mathrm{true}}`$. Projection is strictly an acceleration heuristic; **100% deterministic correctness** rests solely on Theorem 6.1. Because Theorem 6.1's first-nonzero-lane fallback resolves any nullspace collision deterministically, computing only the single primary column $`p = 0`$ upfront (and deferring auxiliary columns to fallback on rare nullspace hits) halves upfront projection memory traffic with zero loss of adversarial immunity.

**Theorem 6.1 (Zero-Silent-Miscorrection & Seed-Aware Adversarial Immunity).** *(Multi-lane zero silent miscorrection is formalized in `TowerLchShardEc.multiLane_zero_silent_miscorrection`; the fallback loop's projection heuristic is outside the Lean theorem.) Assume an exact scalar bounded-distance decoder (Theorem 5.1) solves any column with $`\le e_{\max} := \lfloor (R - s)/2 \rfloor`$ unknown errors, and repair verifies the full-stripe residual $`\mathrm{Res} := G_{\mathrm{sys}} \hat{\mathbf{E}}_D \oplus \hat{\mathbf{E}}_P \oplus \mathrm{Syn}`$ across all $`R`$ rows and $`S`$ bytes for any candidate $`\hat{\mathcal{E}}`$ ($`\lvert\hat{\mathcal{E}}\rvert \le e_{\max}`$). Then, for **every** choice of projection weights, whenever $`2 e_{\mathrm{true}} + s \le R`$:*

1. **Zero Silent Miscorrection:** *If $`\mathrm{Res} \equiv 0`$ across all $`R`$ rows and $`S`$ bytes, then $`\hat{\mathbf{E}} \equiv \mathbf{E}_{\mathrm{comb}}`$ bit-for-bit.*
2. **Guaranteed Deterministic Convergence & Monotonic Verified-Prefix Retention:** *If $`\mathrm{Res} \not\equiv 0`$ (even if a seed-aware adversary placed corruptions in the exact nullspace of all $`P_0`$ projections), solving the single-lane column $`\mathrm{Syn}[:, \ell^*]`$ at $`\ell^* = \min\{\ell : \exists r,\; \mathrm{Res}[r, \ell] \ne 0\}`$ recovers $`\mathcal{E}_{\mathrm{unk}}(\ell^*) \subseteq \mathcal{E}_{\mathrm{true}}`$ containing at least one new index $`i^* \in \mathcal{E}_{\mathrm{true}} \setminus \hat{\mathcal{E}}`$, converging to $`\mathrm{Res} \equiv 0`$ in at most $`e_{\mathrm{true}} - \lvert\hat{\mathcal{E}}_0\rvert`$ fallback iterations. Moreover, because support grows monotonically ($`\mathcal{U} \subseteq \mathcal{U}' \implies \mathrm{span}(H_{\mathcal{U}}) \subseteq \mathrm{span}(H_{\mathcal{U}'})`$), every byte prefix already verified zero-residual under $`\mathcal{U}`$ remains identically valid under $`\mathcal{U}'`$ and never needs to be re-verified; on retries, deflating the already-discovered set $`\mathcal{U}`$ (via live Path-B $`\lambda_{\mathrm{par}}(r) \leftarrow \lambda_{\mathrm{par}}(r)(y_r \oplus x_{\mathrm{new}})`$ extension with dual-weights applied once, or general known-support deflation $`\Gamma_{\mathcal{U}}`$) solves only for the remaining $`\le e_{\max} - \lvert\hat{\mathcal{E}}\rvert`$ unknown slots across $`R - \lvert\mathcal{U}\rvert`$ moments.*

*Proof:* (1) On every lane $`\ell`$, $`\mathrm{Res}[:, \ell] = 0`$ means $`\mathbf{E}_{\mathrm{comb}}[:, \ell] \oplus \hat{\mathbf{E}}[:, \ell] \in \ker H`$ has weight at most $`e_{\mathrm{true}} + e_{\max} + s \le R \lt d_{\min}`$, hence is zero. (2) Every column has support inside $`\mathcal{E}_{\mathrm{true}}`$ (size $`\le e_{\max}`$), so $`\hat{\mathcal{E}} \subseteq \mathcal{E}_{\mathrm{true}}`$ holds inductively; if $`\mathrm{Res}[:, \ell^*] \ne 0`$, then $`\mathcal{E}_{\mathrm{unk}}(\ell^*) \not\subseteq \hat{\mathcal{E}}`$, strictly enlarging $`\lvert\hat{\mathcal{E}}\rvert`$ up to $`e_{\mathrm{true}}`$. $`\blacksquare`$

### 6.2 Unified Shifted Forney Key Equation & Adaptive Multi-Tier Solver Cascade

Given a scalar syndrome polynomial $`S(z) = \sum_{t=0}^{R-1} S_t z^t`$ and known erasure set $`\mathcal{I}_{\mathrm{er}}`$ ($`\lvert\mathcal{I}_{\mathrm{er}}\rvert = s`$) on an affine GRS code, define the reciprocal erasure locator $`\Gamma(z) := \prod_{j \in \mathcal{I}_{\mathrm{er}},\, \xi_j \ne 0}(1 \oplus \xi_j z)`$ (built by a unit-constant $`(1 + z A)(1 + z B)`$ product tree in $`O(s \log^2 s)`$, with strided $`y = x^2`$ FFT multiplication [Chen et al., 2026](08-references.md#ref-chen2026) when $`C_{\mathrm{fft}} \lt L_{\mathrm{prod}} \le 2 C_{\mathrm{fft}}`$) and $`A_{\mathrm{er}}(X) := \prod_{j \in \mathcal{I}_{\mathrm{er}}}(X \oplus \xi_j) = X^s \Gamma(1/X)`$.

Form $`\Xi(z) := \Gamma(z) S(z) \bmod z^R`$ and drop **exactly the lowest $`s`$ coefficients** — even when a known erasure lies at $`\xi_{i_0} = 0`$ (`deg Gamma = s - 1`):

```math
\tilde{S}_t := [z^{s+t}]\big(\Gamma(z) S(z)\big) = \sum_{i \in E_{\mathrm{col}}} v_i \Delta_i A_{\mathrm{er}}(\xi_i)\, \xi_i^t \qquad (0 \le t < R' := R - s,\;\; 0^0 = 1).
```

*(Formalized in `TowerLchShardEc.shifted_forney_modified_syndrome_identity` and `shifted_forney_key_equation_and_forward_locator`.)* Letting $`\sigma(z) := \prod_{i \in E_{\mathrm{col}},\, \xi_i \ne 0}(1 \oplus \xi_i z)`$ ($`\sigma(0) = 1`$), any in-radius scalar error pattern ($`\lvert E_{\mathrm{col}} \rvert \le e_{\max} = \lfloor R'/2 \rfloor`$) yields a minimal LFSR $`(L, \sigma)`$ solving

```math
\sigma(z)\, \tilde{S}(z) \equiv \Omega(z) \pmod{z^{R'}}, \qquad L := \max(\deg \sigma,\; \deg \Omega + 1) \le e_{\max},
```

which maps directly to the **monic padded-reversal forward locator** $`\Lambda(X) := X^{\lvert E_{\mathrm{col}} \rvert} \sigma(1/X) = \prod_{i \in E_{\mathrm{col}}}(X \oplus \xi_i)`$. Whenever $`\xi_{i_0} = 0 \in E_{\mathrm{col}}`$, $`\deg \sigma = \lvert E_{\mathrm{col}} \rvert - 1`$ and the $`t = 0`$ impulse sets $`L = \deg \sigma + 1`$, giving $`X = 0`$ as a simple root automatically.

#### Multi-Tier Key-Equation Solver Cascade ($`e_{\max} \gt 0`$)

- **Tier 0 ($`R = 1, 2`$):** RAID-5 ($`R=1`$) has $`e_{\max} = 0`$. Projective RAID-6 ($`R=2, s=0`$) recovers a single data corruption via $`d = \log_{\mathtt{0x02}}(\mathrm{Syn}[1] / \mathrm{Syn}[0])`$ when both rows are nonzero (or identifies a lone nonzero parity row). Normalized Cauchy over $`\mathbb{F}_{2^{16}}`$ ($`R=2, s=0`$) uses Möbius inversion below.

<a id="algo-06"></a>
- **Tier 0.5 — Scaled-Cauchy Single-Error Ratio Inversion ($`e = 1, s = 0, R \ge 3`$):**
  **Proposition 6.1 (Unified Möbius Ratio Inversion; formalized in `TowerLchShardEc.scaled_cauchy_single_error_moebius_inversion`).** *Every non-RAID-6 Cheetah family admits $`G_{r, j} = R(r) C(j) / (y_r \oplus x_j)`$ (§5.3). On an unerased stripe ($`s = 0, R \ge 3`$) with one corrupted data shard $`j^*`$ at witness lane $`\ell^*`$ where $`S_0 = \mathrm{Syn}[0, \ell^*]`$ and $`S_1 = \mathrm{Syn}[1, \ell^*]`$ are both nonzero:*

```math
\rho := \frac{S_1 \, R(0)}{S_0 \, R(1)} = \frac{y_0 \oplus x_{j^*}}{y_1 \oplus x_{j^*}} \neq 1 \quad \Longrightarrow \quad x_{j^*} = \frac{y_0 \oplus \rho \, y_1}{1 \oplus \rho}.
```

  *A lone nonzero row identifies a parity-only error; full-$`R`$-row consistency ($`\mathrm{Syn}[r] \equiv (G_{r, j^*}/G_{0, j^*})\mathrm{Syn}[0]`$ across all $`R`$ rows) certifies the candidate deterministically before mutation.*

<a id="prop-narrow-prefix"></a>
- **Tier 0.75 — Narrow-Prefix Opportunistic Vandermonde & Stacked Hankel (Prefix-Active $`u_B \le 4, s_D \le 8`$):**
  **Proposition 6.2 (Narrow-Prefix Erase-Annihilated Moments & Stacked Hankel Recurrence).** *On a scaled-Cauchy code (excluding RAID-5/6 and explicit dense Direct matrices) with $`e_{\max} \ge 1`$, $`h := \min(4, e_{\max})`$, $`s_D \le 8`$, and $`R \ge 2h + s_D + 4`$, fix a surviving parity prefix $`B = \{B_0, \dots, B_{m-1}\}`$ of length $`m \in \{m_{\mathrm{fast}}, m_{\mathrm{full}}\}`$ ($`m_{\mathrm{fast}} := h + 1 + s_D`$ probed when the tile has $`\ge 64`$ symbol lanes, escalating to $`m_{\mathrm{full}} := 2h + s_D`$; $`s_D \lt m \le 16`$, $`m \lt R`$, $`R - s_P \ge m`$, $`m' := m - s_D`$) with points $`b_i = y_{B_i}`$, $`Q_B(X) = \prod_{i=0}^{m-1}(X \oplus b_i)`$, weights $`w_{B, i} = (R(B_i) Q_B'(b_i))^{-1}`$, degree-$`s_D`$ known-data annihilator $`A(X) = \prod_{d \in \mathcal{I}_{\mathrm{er}, D}}(X \oplus x_d)`$, and **prefix-active** unknown error support $`\mathcal{E}_{\mathrm{pref}}(B) := \mathcal{E}_D \cup \{K + r : r \in \mathcal{E}_P \cap B\}`$ of size $`u_B := \lvert\mathcal{E}_{\mathrm{pref}}(B)\rvert \le h`$. Parity errors outside $`B`$ contribute zero to $`B`$'s moments. While the raw $`m`$-row prefix RCEF basis has $`0 \le \rho_B^{\mathrm{raw}} \le u_B + s_D`$ columns $`\mathbf{z}^{(c)}`$ (e.g., $`\rho_B^{\mathrm{raw}} = 1`$ for $`1`$ nonzero erased data shard at $`u_B = 0`$; stripes with observed $`\rho_B^{\mathrm{raw}} \gt h + s_D`$ bail out immediately, whereas under bounded-distance $`2 e_{\mathrm{true}} + s \le R`$, any $`u_B \gt h`$ with zero-valued erased data shards keeping $`\rho_B^{\mathrm{raw}} \le h + s_D`$ is guaranteed to be rejected by Hankel or full-$`R`$ residual verification), convolving $`M_j^{(c)} = \bigoplus_{i=0}^{m-1} w_{B, i} z_i^{(c)} b_i^j`$ with $`A(X)`$ produces the $`m'`$ **erase-annihilated modified moments** $`T_j^{(c)} = \bigoplus_{a=0}^{s_D} A_a M_{j+a}^{(c)}`$ ($`0 \le j \lt m'`$, the narrow-prefix Cauchy analog of $`\tilde{S}_t = [z^{s+t}]\big(\Gamma(z) S(z)\big)`$ on the $`R - s`$ annihilated rows) whose $`\rho_B^{\mathrm{raw}} \times u_B`$ prefix-active amplitude matrix $`C_B`$ has post-annihilation rank $`0 \le \rho_B^{\mathrm{ann}} := \mathrm{rank}(T) = \mathrm{rank}(C_B) \le u_B`$ satisfying $`\rho_B^{\mathrm{ann}} = 0 \iff u_B = 0`$. For $`1 \le u_B \le h`$, $`\Lambda_B(X) = X^{u_B} \oplus \bigoplus_{j=0}^{u_B - 1} \Lambda_j X^j`$ on $`\mathcal{E}_{\mathrm{pref}}(B)`$ is the unique minimal-degree solution to the stacked Hankel system $`\bigoplus_{j=0}^{u_B - 1} \Lambda_j T_{t+j}^{(c)} = T_{t+u_B}^{(c)}`$ ($`0 \le t \lt m' - u_B`$) — unconditionally across tile lanes at $`m_{\mathrm{full}} = 2h + s_D`$, and already at $`m_{\mathrm{fast}} = h + 1 + s_D`$ whenever $`C_B`$ has full column rank $`\rho_B^{\mathrm{ann}} = u_B \le h`$ (injective $`C_B`$ with $`\rho_B^{\mathrm{raw}} \ge u_B`$, escalating to $`m_{\mathrm{full}}`$ if $`\rho_B^{\mathrm{ann}} \lt u_B`$ or unresolved). Closed-form degree-1..4 root extraction followed by full-$`R`$-row residual verification requires zero residual on every clean prefix row in $`B`$ and counts mismatching surviving exterior rows $`\mathcal{E}_{P, \mathrm{ext}} = \mathcal{E}_P \setminus B`$, accepting within Tier 0.75 strictly when $`u_B + \lvert\mathcal{E}_{P, \mathrm{ext}}\rvert \le e_{\max} = \lfloor(R - s)/2\rfloor`$ and $`\lvert\mathcal{E}_{P, \mathrm{ext}}\rvert \le 8`$ (falling back to the full-$`R`$ solver cascade if $`\lvert\mathcal{E}_{P, \mathrm{ext}}\rvert \gt 8`$).* (*Full proof in [Ch. 7b §1](07b-shard-ec-solvers-and-roots-proofs.md#1-proof-of-proposition-62-narrow-prefix-stacked-hankel).*)
- **Tier 1 (Closed-Form $`e \le 2`$):** Direct ratio for $`e = 1`$ ($`R' \ge 2`$); for $`e = 2`$ ($`R' \ge 4`$) on monic low-to-high $`\Lambda(X) = X^2 \oplus \Lambda_1 X \oplus \Lambda_0`$, unified Hankel determinant $`\Delta_2 = \tilde{S}_0 \tilde{S}_2 \oplus \tilde{S}_1^2 \ne 0`$ gives $`\Lambda_1 = (\tilde{S}_0 \tilde{S}_3 \oplus \tilde{S}_1 \tilde{S}_2)/\Delta_2`$ and constant term $`\Lambda_0 = (\tilde{S}_1 \tilde{S}_3 \oplus \tilde{S}_2^2)/\Delta_2`$, verified across $`[2, R')`$. *(When callers explicitly opt into `CHEETAH_CORRECT_COLLABORATIVE_IRS`, multi-sequence collaborative Berlekamp–Massey probes up to $`64`$ strided lane columns and retains at most $`m \le 15`$ nonzero syndrome sequences when $`R' \le 16`$ or $`m \le 8`$ when $`R' \gt 16`$ — further bounded by $`R' - 1`$, available lanes, and arena capacity. Generic unique recovery of $`e \gt \lfloor R'/2 \rfloor`$ errors requires $`m(R' - e) \ge e`$ [e.g., $`e \le 21`$ on $`40 + 24, s = 0`$ with $`m = 8`$, within search ceiling $`e \le R' - 1`$] **and** full column rank of the $`m(R' - L) \times L`$ simultaneous key-equation matrix — plus, across multi-tile stripes or incremental deflation retries whenever combined error degree $`e_{\mathrm{tot}} \gt \lfloor (R - s)/2 \rfloor`$, a **global full-column-rank uniqueness certificate at combined degree $`e_{\mathrm{tot}}`$** across retained/replayed tile syndrome evidence together with full-$`R`$-row, $`S`$-byte residual verification before commit. Beyond $`\lfloor R'/2 \rfloor`$, the Schmidt–Sidorenko–Bossert failure bound $`\mathcal{O}(q_{\mathbb{F}}^{-(m(R' - e) - e + 1)})`$ ($`q_{\mathbb{F}} = 2^b`$, $`R' = R - s`$, $`m(R' - e) \ge e`$; implying the weaker bound $`\le \mathcal{O}(q_{\mathbb{F}}^{-(R' - e)})`$ whenever $`(m - 1)(R' - e) \ge e - 1`$) strictly requires **independent uniform nonzero random error** entries across the corrupted shard/lane support; low-rank or correlated multi-lane corruptions can fail with `CHEETAH_UNCORRECTABLE`, and patterns beyond half-distance are not guaranteed immune to rare codeword collisions.)*
- **Tier 1.5 (Prefix Berlekamp–Massey):** Resumable BM (with SIMD vectorized discrepancy inner products and AXPY updates over $`\mathbb{F}_{2^{16}}`$ and $`\mathbb{F}_{2^{32}}`$, plus direct monic locator reuse) at checkpoints **$`p \in \{64, 256, 1024\}`$** ($`p \lt R'`$). Early acceptance requires $`0 \lt 2 L \lt p`$ ($`L \le e_{\max}`$) plus zero-padded overlap-save additive-FFT tail verification on $`[p, R')`$ (requiring strict segment length $`L_{\mathrm{seg}} = M - \deg \sigma`$ so Cantor modulo-$`s_k(X)`$ wraparound never corrupts $`[0, L_{\mathrm{seg}})`$).
- **Tier 1.75 (Prefix Half-GCD) & Tier 2 (Full Iterative Half-GCD):** Probes prefixes starting at **$`p = 4096`$** with **$`4\times`$ growth while $`p \le R'/3`$** (same $`2 L \lt p`$ and tail verification), escalating to full iterative Half-GCD ([von zur Gathen & Gerhard, 2013](08-references.md#ref-vzgg2013), Alg. 11.4) in $`O(R' \log^2 R')`$ field multiplies using 1-multiply characteristic-2 Frobenius Newton-reciprocal doubling $`g_{2k} = (\mathrm{rev}(b) \bmod x^{2k})\, g_k^2 \bmod x^{2k}`$.

### 6.3 Deterministic Root Finders

Given monic $`\Lambda(X)`$ of degree $`L \le e_{\max}`$, all $`L`$ roots are extracted deterministically (with strict validation that every root maps to a distinct surviving slot in $`[0, N) \setminus \mathcal{I}_{\mathrm{er}}`$):

| Degree $`L`$ / Domain | Exact Root-Finding Method |
| :--- | :--- |
| **$`L = 1`$** | $`O(1)`$ inverse coordinate map ($`\mathrm{cb}_8^{-1}`$). |
| **$`L = 2`$** | Reject $`b_1 = 0`$ (repeated root); if $`b_0 = 0`$ return $`\{0, b_1\}`$; else recursive Artin–Schreier half-width solve of $`t^2 + t = b_0 / b_1^2`$. |
| **$`L = 3`$** | Closed-form char-2 Cardano cubic using $`\mathbb{F}_4 = \{0, 1, \zeta, \zeta^2\}`$ ($`\zeta = \mathtt{0xD7}`$) and checked cube root $`e_3 = 3^{-1} \bmod (2^n - 1)/3`$ (**zero *casus irreducibilis***). |
| **$`L = 4`$** | Closed-form char-2 Ferrari quartic: zero-root reduction to $`L = 3`$ when $`d = 0`$ ($`c \ne 0`$), already-depressed $`Z = X`$ when $`a = 0`$ (`0` inversions in depression and the identity root back-map $`x_i = z_i`$), or affine reciprocal depression $`X = h \oplus Z^{-1}`$ ($`h = \sqrt{c/a}`$ via 1-mul tower square root plus $`1/f(h)`$ normalization) when $`a \ne 0`$, solving the depressed quartic via its cubic resolvent and two quadratics (followed by one 4-element Montgomery batch inversion $`x_i = h \oplus z_i^{-1}`$ when $`a \ne 0`$). |
| **$`L \ge 5`$, $`N \le 256`$** | Direct Horner Chien search across surviving points. |
| **$`L \ge 5`$, $`N \gt 256`$ (medium $`L`$)** | **Coordinate-Bit Subspace-GCD** ($`s_j(X) \bmod \tilde{\Lambda}(X)`$ bit bisection, stack depth $`\le \lfloor \log_2(L/5) \rfloor`$) and **$`\mathbb{F}_{2^{32}}/\mathbb{F}_{2^{16}}`$ Subfield-GCD** ($`G_{16} = \gcd_{\mathbb{F}_{2^{16}}}(P_0, P_1)`$ separating interior roots and $`\mathrm{Frob}_{16}`$-conjugate pairs), up to $`L \le 64`$ ($`N \le 65{,}536`$) or $`L \le 128`$ ($`\mathbb{F}_{2^{32}}`$ domains $`\gt 65{,}536`$). |
| **$`L \gt 64`$ or $`L \gt 128`$** | Parallel input-pruned coset LCH-FFT in $`O(N_{\mathrm{par}} \log L)`$ multiplies. |
| **Non-standard basis fallback** | Deterministic trace-splitting Cantor–Zassenhaus with provably terminating basis escape $`c = 2^0 \dots 2^{b-1}`$ ($`\le b`$ trials). |

*(Complete derivations for $`L = 2, 3, 4`$, Subspace-GCD, Subfield-GCD, and basis-escape Cantor–Zassenhaus live in [Ch. 7b §2](07b-shard-ec-solvers-and-roots-proofs.md#2-closed-form-l234--deterministic-gcd-root-finders).)*

### 6.4 Three 2-Phase Syndrome-Domain Repair Paths & High-Rate Zero-Tail Degree Theorem

With dirty support $`\mathcal{U} = \mathcal{U}_D \cup \{K + r : r \in \mathcal{U}_P\}`$ ($`u = u_D + u_P \le R`$) and clean parity rows $`\mathcal{V}_P = [0, R) \setminus \mathcal{U}_P`$, every path executes a mutation-free **Verify-Only** check across all $`S`$ bytes before Commit:

- **Path A (Direct Submatrix Inverse on $`\mathrm{Syn}`$):** Small $`u_D`$ and Direct codes; inverts $`u_D \times u_D`$ $`G_{\mathrm{sub}}`$ ($`O(u_D^2)`$ Cauchy on Normalized Cauchy) and checks the remaining $`R - u`$ clean rows.

<a id="thm-zero-tail"></a>
- **Path B (High-Rate Syndrome-Domain Alg 5 & Zero-Tail Degree Theorem, $`R \le K`$):** Let $`\Lambda_B(X) := \Lambda_{\mathcal{U}}(X) Q_d(X)`$ on Zero-Spillover ($`\deg = u + T - R`$) and $`\Lambda_B(X) := \Lambda_{\mathcal{U}}(X)`$ on Spillover ($`\deg = u`$), with $`\lambda_{\mathrm{par}}[r] = \Lambda_B(\omega_r)`$ (zero on $`\mathcal{U}_P`$).

**Theorem 6.2 (High-Rate Zero-Tail Degree Theorem).** *(Formalized in `TowerLchShardEc.degreeGradedBasis_top_coeffs_zero_iff` and `highRate_zero_tail_degree_iff`.) Form $`z := \mathrm{IFFT}_0(\mathrm{Syn}_{\mathrm{sub}} \cdot \lambda_{\mathrm{par}}) \in \mathbb{F}^T`$ (zero on $`[R, T)`$). Then $`\mathrm{Syn}_{\mathrm{sub}}`$ is consistent with an error vector supported on $`\mathcal{U}`$ if and only if the top $`R - u`$ novel-basis coefficients vanish:*

```math
\deg z < u + T - R \iff z\big[T - (R - u) \dots T - 1\big] \equiv 0 \iff \mathrm{Res}[r] \equiv 0 \quad \forall r \in \mathcal{V}_P.
```

Verify-Only thus executes **0 IFFTs** when $`u = R`$ and **1 size-$`T`$ $`\mathrm{IFFT}_0`$** per sub-tile when $`u \lt R`$; Commit evaluates $`z`$ on dirty bulk blocks (or via Theorem 4.3's transposed $`U^\top`$ product tree) and $`z'`$ on dirty Block-0 slots. Scheduling Verify-Only and Commit **strip-major** across L1d-resident slices (fusing scaled $`\mathrm{IFFT}_0`$ and forward emission for $`T = 64`$ inside L1d under a single thread barrier) keeps $`z`$ cache-resident end-to-end.
- **Path C (Low-Rate Clean-Block Shortcut & Syndrome-Domain Alg 4, $`K \lt R`$):** Interpolates $`c = \mathrm{IFFT}_{\mathrm{blk}^*}(\mathrm{Syn}_{\mathrm{blk}^*})`$ directly if any bulk parity block $`\mathrm{blk}^* \ge 1`$ is clean, else uses general Alg 4 ($`g = \mathrm{deriv}(\mathrm{IFFT}_0(y_0)) \oplus \bigoplus_{\mathrm{blk} \ge 1} s_t(\omega_{\mathrm{blk}\cdot T})^{-1} \mathrm{IFFT}_{\mathrm{blk}}(y_{\mathrm{blk}})`$). (*Full proof of Theorem 6.2 in [Ch. 7b §3](07b-shard-ec-solvers-and-roots-proofs.md#3-proof-of-theorem-62-high-rate-zero-tail-degree-theorem).*)

---

> **Navigation:** [← Prev: Ch. 6 — Shard-EC Duals & Syndromes](06-shard-ec-syndromes.md) · [Chapter Index & Notation](../../math_details.md) · [5-Min Overview](../../math.md) · [10-ISA Implementation](../../code_details.md) · [Next: Ch. 7b — Solvers & Root-Finder Proofs →](07b-shard-ec-solvers-and-roots-proofs.md)
