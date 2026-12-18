module

public import Mathlib.Algebra.CharP.Basic
public import Mathlib.Algebra.Polynomial.Derivative
public import Mathlib.Algebra.Polynomial.Eval.Defs
public import Mathlib.Data.Finset.Card
public import Mathlib.Data.Matrix.Basic
public import Mathlib.Data.ZMod.Basic
public import Mathlib.FieldTheory.Finite.GaloisField
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
public import Mathlib.SetTheory.Cardinal.Finite

@[expose] public section

/-!
# Subfield-Collapsed Artin–Schreier Tower LCH Transforms and Zero-Extra-Parity Shard-EC Foundations

This module specifies the trusted mathematical statement surface for the algebraic foundations of
**Cheetah-RS** (`catid/cheetah`):

1. **Characteristic-2 Subspace Vanishing Polynomials, Cantor Chains, LCH Novel Basis &
   Stage-Collapse Optimality (`subspacePoly_monic_additive_and_deriv`, `subspacePoly_ker_and_prod`,
   `cantorChain_unit_normalized_and_independent`, `novelBasisPoly_degree_and_monic`,
   `subspace_stage_collapse_finrank_bound`):**
   Formalizes the quadratic recurrence $s_{j+1}(X) = s_j(X)^2 + s_j(v_j)\,s_j(X)$ over
   characteristic-2 fields, proving $\mathbb{F}_2$-linearity, constant formal derivative
   $s_j'(X) = \prod_{k < j} \rho_k$ (unit derivative $s_j'(X) = 1$ on unit-normalized stages),
   exact kernel $\ker(s_j) = V_j$ and monic root-product factorization over any
   $\mathbb{F}_2$-independent basis, automatic linear independence and unit normalization of
   Artin–Schreier Cantor chains $e_0 = 1, e_k^2 + e_k = e_{k-1}$, exact degree grading
   $\deg \bar{X}_k = k$ (and unit-normalized monicity) of the LCH novel basis, and the rank–nullity
   upper bound ($n - j \le \dim_{\mathbb{F}_2} K_{\mathrm{sub}}$) together with the exact
   affine-shift collapse criterion ($s_j(\gamma + V_n) \subseteq K_{\mathrm{sub}} \iff
   s_j(\gamma) \in K_{\mathrm{sub}}$).

2. **Artin–Schreier Quadratic/Quartic Towers & Subfield-Collapsed LCH (`PhiLCH16` & `PhiLCH32`:
   `artinSchreier_irreducible_and_frobenius`, `phiLCH16_seam_and_subfield_collapse`,
   `phiLCH32_quartic_frobenius_and_W24_maps`, `phiLCH32_seam_and_double_subfield_collapse`,
   `canonical_0x11D_0x20_0x2000_tower_frobenius`):**
   Over $\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)$
   ($\operatorname{Tr}_{\mathbb{F}_{2^8}/\mathbb{F}_2}(\alpha) = 1$) and
   $\mathbb{F}_{2^{32}} = \mathbb{F}_{2^{16}}[v]/(v^2 + v + \beta)$
   ($\delta(\beta) = \sum_{r=0}^7 \beta^{2^r} \in \{u, u + 1\}$, with shipped $\beta = \mathtt{0x2000} = \alpha u$ satisfying $\delta(\beta) = u + 1$), proves Artin–Schreier irreducibility, sparse Frobenius shifts
   $u^{256} = u + 1$, $v^{256} = v + \delta(\beta)$, $v^{65536} = v + 1$, tower seam compositions
   $s_{8+r} = s_r \circ s_8$ and $s_{16+r} = s_r \circ s_{16}$ preserving $\rho_j = \kappa_j = 1$
   and universal adjacent $\mathbb{F}_4$ radix-4 twiddle pairing $s_j(b_{j+1})^2 + s_j(b_{j+1}) = 1$
   across all $16$ (`PhiLCH16`) and $24$ (`PhiLCH32`) stages (including seams $j = 7, 15$), exact
   necessary-and-sufficient stage collapse classifications ($s_j(V_n) \subseteq \mathbb{F}_{2^8}
   \iff n - j \le 8$ and $s_j(V_n) \subseteq \mathbb{F}_{2^{16}} \iff n - j \le 16$), and the exact
   $W_{24}$ domain characterization $s_{16}(x) \in \mathbb{F}_{2^8} \iff x \in W_{24}$ with explicit
   boundary witness $s_{16}(u v) = u \notin \mathbb{F}_{2^8}$.

3. **Zero-Extra-Parity Shard-EC Bounded-Distance Uniqueness, Syndrome-Only Equivalence & GRS
   Duality (`mdsParityCheck_minWeight_iff`, `bounded_distance_mds_unique`,
   `multiLane_zero_silent_miscorrection`, `syndrome_only_equivalence`,
   `grs_dual_orthogonality_and_mds`):**
   Establishes exact minimum Hamming weight $d_{\min} = R + 1$ (both the MDS lower-bound equivalence
   and minimum-weight attainment when $R < N$), unique bounded-distance recovery under
   $2e + s \le R$ unknown errors and known erasures, multi-lane zero-silent-miscorrection across
   $L$-lane stripes, the arbitrary-characteristic identity
   $H_P \cdot \mathrm{Syn} = H \cdot \mathbf{E}_{\mathrm{comb}}$ for $\mathrm{Syn} = P_{\mathrm{rx}}
   - G D_{\mathrm{rx}}$ under $H_D + H_P G = 0$, and exact Generalized Reed–Solomon dual
   orthogonality $H_{t,i} = (g_i W'(\xi_i))^{-1} \xi_i^t$.

4. **Scaled-Cauchy $e = 1$ Möbius Inversion, Shifted Forney Key Equation & High-Rate Zero-Tail
   Degree Theorem (`scaled_cauchy_single_error_moebius_inversion`,
   `shifted_forney_modified_syndrome_identity`, `shifted_forney_key_equation_and_forward_locator`,
   `degreeGradedBasis_top_coeffs_zero_iff`, `highRate_zero_tail_degree_iff`):**
   Proves $O(1)$ single-data-error localization $x_{j^*} = (y_0 + \rho y_1)/(1 + \rho)$ from two
   scaled-Cauchy parity residuals, zero-point-unified erasure annihilation in the shifted Forney
   modified syndrome $\Xi_{s+t} = \sum_{i \in E} v_i \Delta_i A_{\mathrm{er}}(\xi_i) \xi_i^t$, the
   resulting shifted key equation $\sigma \tilde{S} \equiv \Omega \pmod{X^{R - s}}$ and
   $|E|$-padded reversal identity $\sum_{k=0}^{|E|} \sigma_{|E|-k} X^k = \prod_{i \in E} (X - \xi_i)$,
   and the unified Zero-Spillover / Spillover High-Rate Zero-Tail Degree Theorem characterizing
   clean-parity error consistency by $\deg z < u + (|B_0| - R)$ (equivalently vanishing of the top
   $R - u$ coefficients in any degree-graded basis such as the normalized LCH novel basis).

5. **Symbolic Existence & Non-Vacuity Witnesses over `GaloisField 2 8` (`0` `native_decide`:
   `nonvacuous_tower_phiLCH16_and_phiLCH32`,
   `nonvacuous_shard_ec_moebius_and_zero_tail_gf256`):**
   Provides symbolic existence witnesses over `GaloisField 2 8` for the full
   $\mathbb{F}_{2^8} \subset \mathbb{F}_{2^{16}} \subset \mathbb{F}_{2^{32}}$ Artin–Schreier tower,
   $8$-step Cantor chain, `PhiLCH16`, `PhiLCH32`, and a single coupled `12 + 4` ($N = 16, K = 12,
   R = 4$) systematic affine GRS / LCH code on $V_4 \subset \mathrm{GF}(256)$ simultaneously
   exercising $2e + s = 4$ zero-point shifted Forney annihilation, single-error Möbius inversion,
   and the High-Rate Zero-Tail criterion.
-/

namespace TowerLchShardEc

/-! ## Core Definitions -/

/-- The $\mathbb{F}_2$-subspace $V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1})$ of a
`ZMod 2`-algebra `L`. -/
def subspaceSpan {L : Type*} [CommRing L] [Algebra (ZMod 2) L]
    (v : ℕ → L) (j : ℕ) : Submodule (ZMod 2) L :=
  Submodule.span (ZMod 2) (v '' Set.Iio j)

/-- Monic subspace vanishing polynomial ladder defined by $s_0(X) = X$ and
$s_{j+1}(X) = s_j(X)^2 + s_j(v_j)\,s_j(X)$. -/
noncomputable def subspacePoly {L : Type*} [CommRing L] (v : ℕ → L) : ℕ → Polynomial L
  | 0 => Polynomial.X
  | j + 1 =>
    let s := subspacePoly v j
    s ^ 2 + Polynomial.C (s.eval (v j)) * s

/-- Stage-$j$ subspace evaluation constant $\rho_j := s_j(v_j)$. -/
noncomputable def subspaceEvalConst {L : Type*} [CommRing L] (v : ℕ → L) (j : ℕ) : L :=
  (subspacePoly v j).eval (v j)

/-- Stage-$j$ constant formal-derivative product $\kappa_j := \prod_{k=0}^{j-1} \rho_k$. -/
noncomputable def subspaceDerivConst {L : Type*} [CommRing L] (v : ℕ → L) (j : ℕ) : L :=
  ∏ k ∈ Finset.range j, subspaceEvalConst v k

/-- Normalized Lin–Chung–Han novel basis polynomial
$\bar{X}_k(X) = \prod_{j : k_j = 1} \rho_j^{-1} s_j(X)$ of degree $k$. -/
noncomputable def novelBasisPoly {L : Type*} [Field L] (v : ℕ → L) (k : ℕ) : Polynomial L :=
  ∏ j ∈ (Finset.range (k + 1)).filter (fun j => k.testBit j),
    Polynomial.C (subspaceEvalConst v j)⁻¹ * subspacePoly v j

/-- An $m$-step Artin–Schreier Cantor chain $(e_0, \dots, e_{m-1})$ satisfies $e_0 = 1$ (when
$0 < m$) and $e_k^2 + e_k = e_{k-1}$ for all $1 \le k < m$. -/
def IsCantorChain {F : Type*} [CommRing F] (e : ℕ → F) (m : ℕ) : Prop :=
  (0 < m → e 0 = 1) ∧ ∀ k : ℕ, 1 ≤ k → k < m → (e k) ^ 2 + e k = e (k - 1)

/-- Concatenated 16-element `PhiLCH16` tower basis $(e_0, \dots, e_7, u e_0, \dots, u e_7)$ over
$\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)$. -/
def phiLCH16Basis {F₈ F₁₆ : Type*} [CommRing F₈] [CommRing F₁₆] [Algebra F₈ F₁₆]
    (e : ℕ → F₈) (u : F₁₆) (j : ℕ) : F₁₆ :=
  if j < 8 then algebraMap F₈ F₁₆ (e j)
  else if j < 16 then u * algebraMap F₈ F₁₆ (e (j - 8))
  else 0

/-- Concatenated 24-element `PhiLCH32` evaluation basis
$(e_0, \dots, e_7, u e_0, \dots, u e_7, v e_0, \dots, v e_7)$ spanning $W_{24} \subset
\mathbb{F}_{2^{32}}$. -/
def phiLCH32Basis {F₈ F₃₂ : Type*} [CommRing F₈] [CommRing F₃₂] [Algebra F₈ F₃₂]
    (e : ℕ → F₈) (u₃₂ v : F₃₂) (j : ℕ) : F₃₂ :=
  if j < 8 then algebraMap F₈ F₃₂ (e j)
  else if j < 16 then u₃₂ * algebraMap F₈ F₃₂ (e (j - 8))
  else if j < 24 then v * algebraMap F₈ F₃₂ (e (j - 16))
  else 0

/-- The 24-dimensional `PhiLCH32` evaluation domain
$W_{24} = \{a_0 + a_1 u + a_2 v : a_0, a_1, a_2 \in \mathbb{F}_{2^8}\} \subset
\mathbb{F}_{2^{32}}$. -/
def W24Set (F₈ : Type*) {F₃₂ : Type*} [CommRing F₈] [CommRing F₃₂] [Algebra F₈ F₃₂]
    (u₃₂ v : F₃₂) : Set F₃₂ :=
  {x | ∃ a₀ a₁ a₂ : F₈,
    x = algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ + algebraMap F₈ F₃₂ a₂ * v}

/-- An $R \times N$ parity-check matrix $H$ is MDS if $R \le N$ and every $R \times R$ column
submatrix selected by an injection $e : \mathrm{Fin}\,R \hookrightarrow \mathrm{Fin}\,N$ has
invertible determinant. -/
def IsMDSParityCheck {R N : ℕ} {F : Type*} [CommRing F]
    (H : Matrix (Fin R) (Fin N) F) : Prop :=
  R ≤ N ∧ ∀ e : Fin R ↪ Fin N, IsUnit (H.submatrix id e).det

/-- Horizontal block concatenation $H = [H_D \mid H_P] \in F^{R \times (K + R)}$ of data and parity
check blocks. -/
def systematicParityCheck {R K : ℕ} {F : Type*}
    (H_D : Matrix (Fin R) (Fin K) F) (H_P : Matrix (Fin R) (Fin R) F) :
    Matrix (Fin R) (Fin (K + R)) F :=
  fun r i => Fin.addCases (fun j => H_D r j) (fun p => H_P r p) i

/-- Concatenates a length-$K$ data vector and a length-$R$ parity vector into a length-$(K + R)$
stripe vector. -/
def combineVec {K R : ℕ} {α : Type*} (vD : Fin K → α) (vP : Fin R → α) : Fin (K + R) → α :=
  Fin.addCases vD vP

/-! ## Part I: Characteristic-2 Subspace Vanishing Polynomials, Cantor Chains & Rank–Nullity -/

/-- Over any characteristic-2 field `L`, the subspace polynomial $s_j(X)$ is monic of degree $2^j$,
evaluates to $0$ at $0$, is $\mathbb{F}_2$-additive on `L`, and has constant formal derivative
$s_j'(X) = \kappa_j = \prod_{k < j} \rho_k$ (specializing to $s_j'(X) = 1$ whenever all active
stages are unit-normalized $\rho_k = 1$). -/
theorem subspacePoly_monic_additive_and_deriv
    {L : Type*} [Field L] [CharP L 2] (v : ℕ → L) (j : ℕ) :
    (subspacePoly v j).Monic ∧
    (subspacePoly v j).natDegree = 2 ^ j ∧
    (subspacePoly v j).eval 0 = 0 ∧
    (∀ x y : L, (subspacePoly v j).eval (x + y) =
      (subspacePoly v j).eval x + (subspacePoly v j).eval y) ∧
    (subspacePoly v j).derivative = Polynomial.C (subspaceDerivConst v j) ∧
    ((∀ k < j, subspaceEvalConst v k = 1) → (subspacePoly v j).derivative = 1) := by
  sorry

/-- For any $\mathbb{F}_2$-linearly independent tuple $(v_0, \dots, v_{D-1})$ and $j \le D$,
every stage evaluation constant $\rho_k$ ($k < j$) is nonzero, $\dim_{\mathbb{F}_2} V_j = j$,
$s_j(x) = 0 \iff x \in V_j$, and $s_j(X)$ equals the monic product $\prod_{z \in V_j} (X - z)$ over
the $2^j$-element subspace $V_j$. -/
theorem subspacePoly_ker_and_prod
    {D j : ℕ} {L : Type*} [Field L] [Algebra (ZMod 2) L]
    (v : ℕ → L) (hv : LinearIndependent (ZMod 2) (fun i : Fin D => v i)) (hj : j ≤ D) :
    (∀ k < j, subspaceEvalConst v k ≠ 0) ∧
    Module.finrank (ZMod 2) (subspaceSpan v j) = j ∧
    (∀ x : L, (subspacePoly v j).eval x = 0 ↔ x ∈ subspaceSpan v j) ∧
    (∃ S : Finset L, (↑S : Set L) = (subspaceSpan v j : Set L) ∧
      S.card = 2 ^ j ∧
      subspacePoly v j = ∏ z ∈ S, (Polynomial.X - Polynomial.C z)) := by
  sorry

/-- Every $m$-step Cantor chain $e_0 = 1, e_k^2 + e_k = e_{k-1}$ ($1 \le k < m$) over a `ZMod 2`
field extension is automatically $\mathbb{F}_2$-linearly independent and unit-normalized
($\rho_j = \kappa_j = 1$ and $s_j'(X) = 1$) at every stage $j < m$. -/
theorem cantorChain_unit_normalized_and_independent
    {m : ℕ} {F : Type*} [Field F] [Algebra (ZMod 2) F]
    (e : ℕ → F) (he : IsCantorChain e m) :
    LinearIndependent (ZMod 2) (fun i : Fin m => e i) ∧
    (∀ j < m, subspaceEvalConst e j = 1 ∧
      subspaceDerivConst e j = 1 ∧
      (subspacePoly e j).derivative = 1) := by
  sorry

/-- **LCH Novel Basis Degree Grading & Unit-Normalized Monicity (§3.2):**
Over any characteristic-2 field `L`, if every active bit $j$ of $k$ has nonzero stage constant
$\rho_j \ne 0$, then the normalized LCH novel basis polynomial $\bar{X}_k$ has exact degree $k$
(hence forms a degree-graded basis for `degreeGradedBasis_top_coeffs_zero_iff`), and is monic
whenever every active bit satisfies $\rho_j = 1$. -/
theorem novelBasisPoly_degree_and_monic
    {L : Type*} [Field L] [CharP L 2] (v : ℕ → L) (k : ℕ)
    (hρ : ∀ j : ℕ, k.testBit j = true → subspaceEvalConst v j ≠ 0) :
    (novelBasisPoly v k).degree = ((k : ℕ) : WithBot ℕ) ∧
    (novelBasisPoly v k).natDegree = k ∧
    ((∀ j : ℕ, k.testBit j = true → subspaceEvalConst v j = 1) →
      (novelBasisPoly v k).Monic) := by
  sorry

/-- **Rank–Nullity Subfield-Collapse Upper Bound & Affine-Shift Criterion
(Theorem 4.1(1), Theorem 4.2 & §4.1):**
On any $n$-dimensional active parent subspace $V_n = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots,
v_{n-1})$ ($j \le n$), if every unshifted stage-$j$ evaluation $s_j(x)$ for $x \in V_n$ lands
inside a finite-dimensional $\mathbb{F}_2$-subspace $K_{\mathrm{sub}} \le L$, then
$n - j \le \dim_{\mathbb{F}_2} K_{\mathrm{sub}}$ (at most $k$ stages can collapse into a
$k$-dimensional subfield $\mathbb{F}_{2^k}$), and for any affine coset shift $\gamma \in L$, the
shifted stage $s_j(\gamma + V_n)$ also collapses into $K_{\mathrm{sub}}$ if and only if
$s_j(\gamma) \in K_{\mathrm{sub}}$. -/
theorem subspace_stage_collapse_finrank_bound
    {n j : ℕ} {L : Type*} [Field L] [Algebra (ZMod 2) L]
    (v : ℕ → L) (hv : LinearIndependent (ZMod 2) (fun i : Fin n => v i)) (hj : j ≤ n)
    (K_sub : Submodule (ZMod 2) L) [FiniteDimensional (ZMod 2) K_sub]
    (himg : ∀ x ∈ subspaceSpan v n, (subspacePoly v j).eval x ∈ K_sub) :
    n - j ≤ Module.finrank (ZMod 2) K_sub ∧
    ∀ γ : L,
      ((∀ x ∈ subspaceSpan v n, (subspacePoly v j).eval (γ + x) ∈ K_sub) ↔
        (subspacePoly v j).eval γ ∈ K_sub) := by
  sorry

/-! ## Part II: Artin–Schreier Towers & Subfield-Collapsed LCH (`PhiLCH16` & `PhiLCH32`) -/

/-- **Quadratic Artin–Schreier Irreducibility & 1-XOR Frobenius (§2.2):**
Over a finite field $F_8$ of cardinality $256$, if $\operatorname{Tr}_{F_8/\mathbb{F}_2}(\alpha) =
\sum_{r=0}^7 \alpha^{2^r} = 1$, then $X^2 + X + \alpha \in F_8[X]$ is irreducible, and any root $u$
in an extension field $F_{16}$ satisfies $u^{256} = u + 1$ and $(a_0 + a_1 u)^{256} + (a_0 + a_1 u)
= a_1$. -/
theorem artinSchreier_irreducible_and_frobenius
    {F₈ : Type*} [Field F₈] [Finite F₈] [Algebra (ZMod 2) F₈]
    (hcard : Nat.card F₈ = 256) (α : F₈)
    (hTr : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1) :
    Irreducible (Polynomial.X ^ 2 + Polynomial.X + Polynomial.C α) ∧
    ∀ {F₁₆ : Type*} [Field F₁₆] [Algebra F₈ F₁₆] (u : F₁₆),
      u ^ 2 + u + algebraMap F₈ F₁₆ α = 0 →
      u ^ 256 = u + 1 ∧
      ∀ a₀ a₁ : F₈,
        (algebraMap F₈ F₁₆ a₀ + algebraMap F₈ F₁₆ a₁ * u) ^ 256 +
          (algebraMap F₈ F₁₆ a₀ + algebraMap F₈ F₁₆ a₁ * u) =
        algebraMap F₈ F₁₆ a₁ := by
  sorry

/-- **`PhiLCH16` Subfield-Stage Maximization, Seam & Exact Classification Theorem
(Theorem 4.1, §4.1):**
For any $8$-step Cantor chain $e$ of $F_8$ ($|F_8| = 256$) and quadratic Artin–Schreier generator
$u \in F_{16}$ ($u^2 + u + \alpha = 0$, $\operatorname{Tr}(\alpha) = 1$,
$\dim_{F_8} F_{16} = 2$), the concatenated basis $b_{16} = (e_0..e_7, u e_0..u e_7)$ is
$\mathbb{F}_2$-linearly independent, satisfies $s_8(X) = X^{256} + X$ mapping $F_{16} \to F_8$,
obeys the seam composition $s_{8+r} = s_r \circ s_8$ ($r < 8$) preserving $\rho_j = \kappa_j = 1$,
$s_j'(X) = 1$, and universal adjacent $\mathbb{F}_4$ radix-4 pairing $s_j(b_{16}(j+1))^2 +
s_j(b_{16}(j+1)) = 1$ across all stages (including the seam $j = 7$), and satisfies the exact
stage-collapse equivalence $s_j(V_n) \subseteq F_8 \iff n - j \le 8$ for all $n \le 16$ and
$j \le n$. -/
theorem phiLCH16_seam_and_subfield_collapse
    {F₈ F₁₆ : Type*} [Field F₈] [Finite F₈] [Algebra (ZMod 2) F₈]
    [Field F₁₆] [Algebra (ZMod 2) F₁₆] [Algebra F₈ F₁₆] [IsScalarTower (ZMod 2) F₈ F₁₆]
    (hcard : Nat.card F₈ = 256) (hfin : Module.finrank F₈ F₁₆ = 2)
    (α : F₈) (hTr : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1)
    (u : F₁₆) (hu : u ^ 2 + u + algebraMap F₈ F₁₆ α = 0)
    (e : ℕ → F₈) (he : IsCantorChain e 8) :
    let b₁₆ := phiLCH16Basis e u
    LinearIndependent (ZMod 2) (fun i : Fin 16 => b₁₆ i) ∧
    subspacePoly b₁₆ 8 = Polynomial.X ^ 256 + Polynomial.X ∧
    (∀ x : F₁₆, (subspacePoly b₁₆ 8).eval x ∈ Set.range (algebraMap F₈ F₁₆)) ∧
    (∀ r < 8, subspacePoly b₁₆ (8 + r) = (subspacePoly b₁₆ r).comp (subspacePoly b₁₆ 8)) ∧
    (∀ j < 16, subspaceEvalConst b₁₆ j = 1 ∧
      subspaceDerivConst b₁₆ j = 1 ∧
      (subspacePoly b₁₆ j).derivative = 1) ∧
    (∀ j < 15,
      let a := (subspacePoly b₁₆ j).eval (b₁₆ (j + 1))
      a ^ 2 + a = 1) ∧
    (∀ n ≤ 16, ∀ j ≤ n,
      (∀ x ∈ subspaceSpan b₁₆ n,
        (subspacePoly b₁₆ j).eval x ∈ Set.range (algebraMap F₈ F₁₆)) ↔
      n - j ≤ 8) := by
  sorry

/-- **`PhiLCH32` Quartic Frobenius Action & Exact $W_{24}$ Domain Characterization (§2.3, §4.3):**
In the iterated Artin–Schreier tower $F_8 \subset F_{16} \subset F_{32}$ with $v^2 + v + \beta = 0$
and $\delta(\beta) = \sum_{r=0}^7 \beta^{2^r} \in \{u, u + 1\}$, the Frobenius powers satisfy
$v^{256} = v + \delta(\beta)$ and $v^{65536} = v + 1$; the 24-element basis $b_{32}$ is
$\mathbb{F}_2$-independent with $s_8(X) = X^{256} + X$ and $s_{16}(X) = X^{65536} + X$; on $W_{24}$,
$s_8(a_0 + a_1 u + a_2 v) = a_1 + a_2 \delta(\beta) \in F_{16}$ and
$s_{16}(a_0 + a_1 u + a_2 v) = a_2 \in F_8$; moreover $s_{16}(x) \in F_8 \iff x \in W_{24}$ for all
$x \in F_{32}$, with explicit non-membership witness $s_{16}(u v) = u \notin F_8$. -/
theorem phiLCH32_quartic_frobenius_and_W24_maps
    {F₈ F₁₆ F₃₂ : Type*} [Field F₈] [Finite F₈] [Algebra (ZMod 2) F₈]
    [Field F₁₆] [Algebra (ZMod 2) F₁₆] [Algebra F₈ F₁₆] [IsScalarTower (ZMod 2) F₈ F₁₆]
    [Field F₃₂] [Algebra (ZMod 2) F₃₂] [Algebra F₈ F₃₂] [Algebra F₁₆ F₃₂]
    [IsScalarTower (ZMod 2) F₈ F₃₂] [IsScalarTower F₈ F₁₆ F₃₂]
    [IsScalarTower (ZMod 2) F₁₆ F₃₂]
    (hcard : Nat.card F₈ = 256)
    (hfin₁₆ : Module.finrank F₈ F₁₆ = 2) (hfin₃₂ : Module.finrank F₁₆ F₃₂ = 2)
    (α : F₈) (hTr : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1)
    (u : F₁₆) (hu : u ^ 2 + u + algebraMap F₈ F₁₆ α = 0)
    (β : F₁₆) (hδ : (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u ∨
      (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u + 1)
    (v : F₃₂) (hv : v ^ 2 + v + algebraMap F₁₆ F₃₂ β = 0)
    (e : ℕ → F₈) (he : IsCantorChain e 8) :
    let δ := ∑ r ∈ Finset.range 8, β ^ (2 ^ r)
    let u₃₂ := algebraMap F₁₆ F₃₂ u
    let δ₃₂ := algebraMap F₁₆ F₃₂ δ
    let b₃₂ := phiLCH32Basis e u₃₂ v
    (v ^ 256 = v + δ₃₂ ∧ v ^ 65536 = v + 1) ∧
    LinearIndependent (ZMod 2) (fun i : Fin 24 => b₃₂ i) ∧
    (subspacePoly b₃₂ 8 = Polynomial.X ^ 256 + Polynomial.X ∧
      subspacePoly b₃₂ 16 = Polynomial.X ^ 65536 + Polynomial.X) ∧
    (∀ a₀ a₁ a₂ : F₈,
      let x := algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ + algebraMap F₈ F₃₂ a₂ * v
      (subspacePoly b₃₂ 8).eval x =
        algebraMap F₁₆ F₃₂ (algebraMap F₈ F₁₆ a₁ + algebraMap F₈ F₁₆ a₂ * δ) ∧
      (subspacePoly b₃₂ 16).eval x = algebraMap F₈ F₃₂ a₂) ∧
    (∀ x ∈ W24Set F₈ u₃₂ v,
      (subspacePoly b₃₂ 8).eval x ∈ Set.range (algebraMap F₁₆ F₃₂)) ∧
    (∀ x : F₃₂,
      (subspacePoly b₃₂ 16).eval x ∈ Set.range (algebraMap F₈ F₃₂) ↔
        x ∈ W24Set F₈ u₃₂ v) ∧
    ((subspacePoly b₃₂ 16).eval (u₃₂ * v) = u₃₂ ∧
      u₃₂ ∉ Set.range (algebraMap F₈ F₃₂)) := by
  sorry

/-- **`PhiLCH32` Seam Compositions, Adjacent $\mathbb{F}_4$ Pairing & Exact Double Subfield Collapse
(Theorem 4.2, §4.3):**
Across all $24$ stages on $W_{24}$, $s_{8+r} = s_r \circ s_8$ and $s_{16+r} = s_r \circ s_{16}$
($r < 8$) preserve $\rho_j = \kappa_j = 1$, $s_j'(X) = 1$, and universal adjacent $\mathbb{F}_4$
radix-4 pairing $s_j(b_{32}(j+1))^2 + s_j(b_{32}(j+1)) = 1$ ($j < 23$, including both seams
$j = 7, 15$), and for every $n \le 24$ and $j \le n$, $V_n \subseteq W_{24}$ satisfies the exact
subfield-collapse classifications $s_j(V_n) \subseteq F_8 \iff n - j \le 8$ and
$s_j(V_n) \subseteq F_{16} \iff n - j \le 16$. -/
theorem phiLCH32_seam_and_double_subfield_collapse
    {F₈ F₁₆ F₃₂ : Type*} [Field F₈] [Finite F₈] [Algebra (ZMod 2) F₈]
    [Field F₁₆] [Algebra (ZMod 2) F₁₆] [Algebra F₈ F₁₆] [IsScalarTower (ZMod 2) F₈ F₁₆]
    [Field F₃₂] [Algebra (ZMod 2) F₃₂] [Algebra F₈ F₃₂] [Algebra F₁₆ F₃₂]
    [IsScalarTower (ZMod 2) F₈ F₃₂] [IsScalarTower F₈ F₁₆ F₃₂]
    [IsScalarTower (ZMod 2) F₁₆ F₃₂]
    (hcard : Nat.card F₈ = 256)
    (hfin₁₆ : Module.finrank F₈ F₁₆ = 2) (hfin₃₂ : Module.finrank F₁₆ F₃₂ = 2)
    (α : F₈) (hTr : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1)
    (u : F₁₆) (hu : u ^ 2 + u + algebraMap F₈ F₁₆ α = 0)
    (β : F₁₆) (hδ : (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u ∨
      (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u + 1)
    (v : F₃₂) (hv : v ^ 2 + v + algebraMap F₁₆ F₃₂ β = 0)
    (e : ℕ → F₈) (he : IsCantorChain e 8) :
    let u₃₂ := algebraMap F₁₆ F₃₂ u
    let b₃₂ := phiLCH32Basis e u₃₂ v
    (∀ r < 8,
      subspacePoly b₃₂ (8 + r) = (subspacePoly b₃₂ r).comp (subspacePoly b₃₂ 8) ∧
      subspacePoly b₃₂ (16 + r) = (subspacePoly b₃₂ r).comp (subspacePoly b₃₂ 16)) ∧
    (∀ j < 24, subspaceEvalConst b₃₂ j = 1 ∧
      subspaceDerivConst b₃₂ j = 1 ∧
      (subspacePoly b₃₂ j).derivative = 1) ∧
    (∀ j < 23,
      let a := (subspacePoly b₃₂ j).eval (b₃₂ (j + 1))
      a ^ 2 + a = 1) ∧
    (∀ n ≤ 24,
      ((subspaceSpan b₃₂ n : Set F₃₂) ⊆ W24Set F₈ u₃₂ v) ∧
      ∀ j ≤ n,
        ((∀ x ∈ subspaceSpan b₃₂ n,
          (subspacePoly b₃₂ j).eval x ∈ Set.range (algebraMap F₈ F₃₂)) ↔
          n - j ≤ 8) ∧
        ((∀ x ∈ subspaceSpan b₃₂ n,
          (subspacePoly b₃₂ j).eval x ∈ Set.range (algebraMap F₁₆ F₃₂)) ↔
          n - j ≤ 16)) := by
  sorry

/-- **Canonical `0x11D` / `α = 0x20` / `β = 0x2000` Tower Frobenius & Trace Identities (§2.3):**
For any root $g \in F_8$ ($|F_8| = 256$) of the standard primitive Reed–Solomon polynomial
$g^8 + g^4 + g^3 + g^2 + 1 = 0$ (`0x11D`), setting $\alpha = g^5$ (`0x20`) and
$\beta = \alpha u$ (`0x2000`, where $u^2 + u + \alpha = 0$ in $F_{16}$ and $v^2 + v + \beta = 0$
in $F_{32}$) yields $\operatorname{Tr}_{F_8/\mathbb{F}_2}(\alpha) = 1$, quadratic elementary
symmetric sum $\sum_{r=0}^7 \sum_{k=0}^{r-1} \alpha^{2^k + 2^r} = 1$, half-trace
$\delta(\beta) = \sum_{r=0}^7 \beta^{2^r} = u + 1$, absolute trace
$\operatorname{Tr}_{F_{16}/\mathbb{F}_2}(\beta) = \sum_{r=0}^{15} \beta^{2^r} = 1$, Frobenius powers
$v^{256} = v + u + 1$ and $v^{65536} = v + 1$, and the exact 4-tuple coordinate Frobenius maps on
$z = a_0 + a_1 u + a_2 v + a_3 u v$ ($a_i \in F_8$). -/
theorem canonical_0x11D_0x20_0x2000_tower_frobenius
    {F₈ F₁₆ F₃₂ : Type*} [Field F₈] [Finite F₈] [Algebra (ZMod 2) F₈]
    [Field F₁₆] [Algebra (ZMod 2) F₁₆] [Algebra F₈ F₁₆] [IsScalarTower (ZMod 2) F₈ F₁₆]
    [Field F₃₂] [Algebra (ZMod 2) F₃₂] [Algebra F₈ F₃₂] [Algebra F₁₆ F₃₂]
    [IsScalarTower (ZMod 2) F₈ F₃₂] [IsScalarTower F₈ F₁₆ F₃₂]
    [IsScalarTower (ZMod 2) F₁₆ F₃₂]
    (hcard : Nat.card F₈ = 256)
    (g : F₈) (hg : g ^ 8 + g ^ 4 + g ^ 3 + g ^ 2 + 1 = 0)
    (u : F₁₆) (hu : u ^ 2 + u + algebraMap F₈ F₁₆ (g ^ 5) = 0)
    (v : F₃₂) (hv : v ^ 2 + v + algebraMap F₁₆ F₃₂ (algebraMap F₈ F₁₆ (g ^ 5) * u) = 0) :
    let α := g ^ 5
    let β := algebraMap F₈ F₁₆ α * u
    let u₃₂ := algebraMap F₁₆ F₃₂ u
    (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1 ∧
    (∑ r ∈ Finset.range 8, ∑ k ∈ Finset.range r, α ^ (2 ^ k) * α ^ (2 ^ r)) = 1 ∧
    (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u + 1 ∧
    (∑ r ∈ Finset.range 16, β ^ (2 ^ r)) = 1 ∧
    v ^ 256 = v + u₃₂ + 1 ∧
    v ^ 65536 = v + 1 ∧
    (∀ a₀ a₁ a₂ a₃ : F₈,
      let z := algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ +
        algebraMap F₈ F₃₂ a₂ * v + algebraMap F₈ F₃₂ a₃ * (u₃₂ * v)
      z ^ 256 =
        algebraMap F₈ F₃₂ (a₀ + a₁ + a₂ + (1 + α) * a₃) +
          algebraMap F₈ F₃₂ (a₁ + a₂ + a₃) * u₃₂ +
          algebraMap F₈ F₃₂ (a₂ + a₃) * v +
          algebraMap F₈ F₃₂ a₃ * (u₃₂ * v) ∧
      z ^ 65536 =
        algebraMap F₈ F₃₂ (a₀ + a₂) +
          algebraMap F₈ F₃₂ (a₁ + a₃) * u₃₂ +
          algebraMap F₈ F₃₂ a₂ * v +
          algebraMap F₈ F₃₂ a₃ * (u₃₂ * v)) := by
  sorry

/-! ## Part III: Shard-EC Bounded-Distance Uniqueness, Syndrome-Only Equivalence & GRS Duality -/

/-- **Singleton / MDS Minimum Distance Equivalence & Attainment (§5.1):**
An $R \times N$ parity-check matrix $H$ over a field $F$ is MDS ($R \le N$ and every $R$ columns are
linearly independent) if and only if $R \le N$ and every nonzero codeword $v \in \ker H$ has
Hamming weight at least $R + 1$; moreover, whenever $R < N$ ($\dim \ker H = N - R \ge 1$), an MDS
code attains minimum weight $R + 1$ exactly. -/
theorem mdsParityCheck_minWeight_iff
    {R N : ℕ} {F : Type*} [Field F] [DecidableEq F]
    (H : Matrix (Fin R) (Fin N) F) :
    (IsMDSParityCheck H ↔
      R ≤ N ∧
      ∀ v : Fin N → F, v ≠ 0 → H.mulVec v = 0 →
        R + 1 ≤ (Finset.univ.filter (fun i => v i ≠ 0)).card) ∧
    (R < N → IsMDSParityCheck H →
      ∃ c : Fin N → F, c ≠ 0 ∧ H.mulVec c = 0 ∧
        (Finset.univ.filter (fun i => c i ≠ 0)).card = R + 1) := by
  sorry

/-- **Bounded-Distance MDS Uniqueness Theorem (Theorem 5.1(1), §5.1):**
For any MDS code $\ker H$ ($d_{\min} = R + 1$), known erasure set $I_{\mathrm{er}}$, and received
stripe `rx`, at most one codeword can differ from `rx` outside $I_{\mathrm{er}}$ on an unknown
corruption support of cardinality $e$ satisfying $2e + |I_{\mathrm{er}}| \le R$. -/
theorem bounded_distance_mds_unique
    {R N : ℕ} {F : Type*} [Field F]
    (H : Matrix (Fin R) (Fin N) F) (hMDS : IsMDSParityCheck H)
    (I_er E₁ E₂ : Finset (Fin N))
    (hE₁ : 2 * E₁.card + I_er.card ≤ R) (hE₂ : 2 * E₂.card + I_er.card ≤ R)
    (rx c₁ c₂ : Fin N → F)
    (hc₁ : H.mulVec c₁ = 0) (hc₂ : H.mulVec c₂ = 0)
    (hagree₁ : ∀ i, i ∉ I_er → i ∉ E₁ → c₁ i = rx i)
    (hagree₂ : ∀ i, i ∉ I_er → i ∉ E₂ → c₂ i = rx i) :
    c₁ = c₂ := by
  sorry

/-- **Multi-Lane Zero-Silent-Miscorrection Theorem (Theorem 6.1(1), §6.1):**
Across an $L$-lane stripe over a systematic MDS code ($H_D + H_P G = 0$), if the true combined
error-plus-erasure matrix is supported on $I_{\mathrm{er}} \cup E_{\mathrm{true}}$ with
$2 |E_{\mathrm{true}}| + |I_{\mathrm{er}}| \le R$, and a candidate error-plus-erasure matrix
supported on $I_{\mathrm{er}} \cup \hat{E}$ ($2 |\hat{E}| + |I_{\mathrm{er}}| \le R$) matches the
observed systematic parity residual $E_P - G E_D$ on every lane $\ell$, then the candidate equals
the true error-plus-erasure matrix identically across all shards and all lanes. -/
theorem multiLane_zero_silent_miscorrection
    {R K L : ℕ} {F : Type*} [Field F]
    (H_D : Matrix (Fin R) (Fin K) F) (H_P : Matrix (Fin R) (Fin R) F)
    (G : Matrix (Fin R) (Fin K) F)
    (hsys : H_D + H_P * G = 0)
    (hMDS : IsMDSParityCheck (systematicParityCheck H_D H_P))
    (I_er E_true E_hat : Finset (Fin (K + R)))
    (h_true : 2 * E_true.card + I_er.card ≤ R)
    (h_hat : 2 * E_hat.card + I_er.card ≤ R)
    (E_comb_true E_comb_hat : Fin (K + R) → Fin L → F)
    (hsupp_true : ∀ i, i ∉ I_er → i ∉ E_true → ∀ ℓ, E_comb_true i ℓ = 0)
    (hsupp_hat : ∀ i, i ∉ I_er → i ∉ E_hat → ∀ ℓ, E_comb_hat i ℓ = 0)
    (hres : ∀ ℓ : Fin L,
      (fun r => E_comb_hat (Fin.natAdd K r) ℓ) -
        G.mulVec (fun j => E_comb_hat (Fin.castAdd R j) ℓ) =
      (fun r => E_comb_true (Fin.natAdd K r) ℓ) -
        G.mulVec (fun j => E_comb_true (Fin.castAdd R j) ℓ)) :
    E_comb_hat = E_comb_true := by
  sorry

/-- **Syndrome-Only Equivalence Theorem (Theorem 5.2, §5.2):**
For any systematic linear code over a commutative ring `F` with check blocks $H = [H_D \mid H_P]$
and generator $G$ satisfying $H_D + H_P G = 0$, the systematic parity residual
$\mathrm{Syn} := P_{\mathrm{rx}} - G D_{\mathrm{rx}}$ satisfies
$\mathrm{Syn} = E_P - G E_D$ and $H_P \cdot \mathrm{Syn} = H \cdot \mathbf{E}_{\mathrm{comb}}$
without re-reading the $K$ data shards. -/
theorem syndrome_only_equivalence
    {R K : ℕ} {F : Type*} [CommRing F]
    (H_D : Matrix (Fin R) (Fin K) F) (H_P : Matrix (Fin R) (Fin R) F)
    (G : Matrix (Fin R) (Fin K) F) (hsys : H_D + H_P * G = 0)
    (D E_D : Fin K → F) (P E_P : Fin R → F) (hP : P = G.mulVec D) :
    let D_rx := D + E_D
    let P_rx := P + E_P
    let Syn := P_rx - G.mulVec D_rx
    Syn = E_P - G.mulVec E_D ∧
    H_P.mulVec Syn = (systematicParityCheck H_D H_P).mulVec (combineVec E_D E_P) := by
  sorry

/-- **Generalized Reed–Solomon Dual Orthogonality & MDS Theorem (§5.2):**
For $N = K + R$ pairwise-distinct evaluation points $\xi_i \in F$ and nonzero multipliers
$g_i \ne 0$, setting $W(X) = \prod_j (X - \xi_j)$ and dual weights $v_i = (g_i W'(\xi_i))^{-1}$
yields an MDS parity-check matrix $H_{t,i} = v_i \xi_i^t$ ($0 \le t < R$) that annihilates every
GRS codeword $(g_i f(\xi_i))_{i=0}^{N-1}$ with $\deg f < K$. -/
theorem grs_dual_orthogonality_and_mds
    {K R : ℕ} {F : Type*} [Field F]
    (ξ : Fin (K + R) → F) (hξ : Function.Injective ξ)
    (g : Fin (K + R) → F) (hg : ∀ i, g i ≠ 0) :
    let W : Polynomial F := ∏ j : Fin (K + R), (Polynomial.X - Polynomial.C (ξ j))
    let v : Fin (K + R) → F := fun i => (g i * W.derivative.eval (ξ i))⁻¹
    let H : Matrix (Fin R) (Fin (K + R)) F := fun t i => v i * (ξ i) ^ (t : ℕ)
    (∀ i, W.derivative.eval (ξ i) ≠ 0 ∧ v i ≠ 0) ∧
    IsMDSParityCheck H ∧
    (∀ f : Polynomial F, f.degree < (K : WithBot ℕ) →
      H.mulVec (fun i => g i * f.eval (ξ i)) = 0) := by
  sorry

/-! ## Part IV: Scaled-Cauchy Möbius Inversion, Shifted Forney & High-Rate Zero-Tail Degree -/

/-- **Scaled-Cauchy Single-Error Möbius Ratio Inversion (Proposition 6.1(2), §6.2):**
Over a characteristic-2 field `F`, for a scaled-Cauchy generator $G_{r,j} = R_r C_j / (y_r + x_j)$
with distinct parity points $y_0 \ne y_1$ disjoint from data points $x_j$ and nonzero factors
$R_0, R_1, C_j$, a single data-shard error $\Delta \ne 0$ at $j^*$ produces nonzero witness
syndromes $\mathrm{Syn}_0, \mathrm{Syn}_1$ whose scaled ratio $\rho = (\mathrm{Syn}_1 R_0) /
(\mathrm{Syn}_0 R_1)$ satisfies $1 + \rho \ne 0$ and uniquely recovers
$x_{j^*} = (y_0 + \rho y_1) / (1 + \rho)$. -/
theorem scaled_cauchy_single_error_moebius_inversion
    {K : ℕ} {F : Type*} [Field F] [CharP F 2]
    (y₀ y₁ : F) (hy : y₀ ≠ y₁)
    (x : Fin K → F) (hxy : ∀ j, y₀ ≠ x j ∧ y₁ ≠ x j)
    (R₀ R₁ : F) (hR₀ : R₀ ≠ 0) (hR₁ : R₁ ≠ 0)
    (C : Fin K → F) (hC : ∀ j, C j ≠ 0)
    (j_star : Fin K) (Δ : F) (hΔ : Δ ≠ 0) :
    let Syn₀ := (R₀ * C j_star / (y₀ + x j_star)) * Δ
    let Syn₁ := (R₁ * C j_star / (y₁ + x j_star)) * Δ
    let ρ := (Syn₁ * R₀) / (Syn₀ * R₁)
    (Syn₀ ≠ 0 ∧ Syn₁ ≠ 0) ∧
    ρ = (y₀ + x j_star) / (y₁ + x j_star) ∧
    1 + ρ ≠ 0 ∧
    (y₀ + ρ * y₁) / (1 + ρ) = x j_star ∧
    (Function.Injective x → ∀ j : Fin K, x j = (y₀ + ρ * y₁) / (1 + ρ) ↔ j = j_star) := by
  sorry

/-- **Unified Shifted Forney Modified Syndrome Identity (§6.2, Shifted Modified Syndrome):**
Multiplying the truncated syndrome power series $S(z) = \sum_{k < R} S_k z^k$ by the reciprocal
nonzero-point erasure locator $\Gamma(z) = \prod_{j \in I_{\mathrm{er}}, \xi_j \ne 0} (1 - \xi_j z)$
and extracting coefficient $|I_{\mathrm{er}}| + t$ ($|I_{\mathrm{er}}| + t < R$) annihilates all
known erasures—uniformly including any zero-evaluation-point erasure $\xi_{i_0} = 0 \in
\xi(I_{\mathrm{er}})$—and evaluates to $\sum_{i \in E} v_i \Delta_i A_{\mathrm{er}}(\xi_i)
\xi_i^t$. -/
theorem shifted_forney_modified_syndrome_identity
    {ι F : Type*} [DecidableEq ι] [CommRing F] [DecidableEq F]
    (I_er E : Finset ι) (ξ v E_er Δ : ι → F) (R : ℕ) :
    let Γ : Polynomial F :=
      ∏ j ∈ I_er.filter (fun j => ξ j ≠ 0), (1 - Polynomial.C (ξ j) * Polynomial.X)
    let A_er : Polynomial F :=
      ∏ j ∈ I_er, (Polynomial.X - Polynomial.C (ξ j))
    let S_poly : Polynomial F :=
      ∑ k ∈ Finset.range R,
        Polynomial.C ((∑ j ∈ I_er, v j * E_er j * (ξ j) ^ k) +
          (∑ i ∈ E, v i * Δ i * (ξ i) ^ k)) * Polynomial.X ^ k
    ∀ t : ℕ, I_er.card + t < R →
      (Γ * S_poly).coeff (I_er.card + t) =
        ∑ i ∈ E, v i * Δ i * A_er.eval (ξ i) * (ξ i) ^ t := by
  sorry

/-- **Shifted Forney Key Equation & Padded-Reversal Forward Locator (§6.2–§6.3):**
Under the bounded-distance budget $2 |E| + |I_{\mathrm{er}}| \le R$, the reciprocal nonzero-point
error locator $\sigma(z) = \prod_{i \in E, \xi_i \ne 0} (1 - \xi_i z)$ and the shifted modified
syndrome polynomial $\tilde{S}(z) = \sum_{t < R - |I_{\mathrm{er}}|} \Xi_{|I_{\mathrm{er}}| + t}
z^t$ satisfy $\sigma(0) = 1$, $\deg \sigma \le |E|$, the key equation
$\sigma(z)\,\tilde{S}(z) \equiv \Omega(z) \pmod{z^{R - |I_{\mathrm{er}}|}}$ for an error evaluator
$\Omega$ with $\deg \Omega < |E|$, and the exact $|E|$-padded reversal identity
$\sum_{k=0}^{|E|} \sigma_{|E| - k} X^k = \prod_{i \in E} (X - \xi_i)$ uniformly capturing any
zero-evaluation-point error $\xi_i = 0$ ($\deg \sigma = |E| - 1$, effective LFSR length $L = |E|$). -/
theorem shifted_forney_key_equation_and_forward_locator
    {ι F : Type*} [DecidableEq ι] [CommRing F] [DecidableEq F]
    (I_er E : Finset ι) (ξ v E_er Δ : ι → F) (R : ℕ)
    (hbound : 2 * E.card + I_er.card ≤ R) :
    let Γ : Polynomial F :=
      ∏ j ∈ I_er.filter (fun j => ξ j ≠ 0), (1 - Polynomial.C (ξ j) * Polynomial.X)
    let S_poly : Polynomial F :=
      ∑ k ∈ Finset.range R,
        Polynomial.C ((∑ j ∈ I_er, v j * E_er j * (ξ j) ^ k) +
          (∑ i ∈ E, v i * Δ i * (ξ i) ^ k)) * Polynomial.X ^ k
    let S_tilde : Polynomial F :=
      ∑ t ∈ Finset.range (R - I_er.card),
        Polynomial.C ((Γ * S_poly).coeff (I_er.card + t)) * Polynomial.X ^ t
    let σ : Polynomial F :=
      ∏ i ∈ E.filter (fun i => ξ i ≠ 0), (1 - Polynomial.C (ξ i) * Polynomial.X)
    σ.eval 0 = 1 ∧
    σ.degree ≤ (E.card : WithBot ℕ) ∧
    (∃ Ω : Polynomial F,
      Ω.degree < (E.card : WithBot ℕ) ∧
      Polynomial.X ^ (R - I_er.card) ∣ σ * S_tilde - Ω) ∧
    ((∑ k ∈ Finset.range (E.card + 1),
      Polynomial.C (σ.coeff (E.card - k)) * Polynomial.X ^ k) =
      ∏ i ∈ E, (Polynomial.X - Polynomial.C (ξ i))) := by
  sorry

/-- **Degree-Graded Basis Zero-Tail Equivalence (§3.2, §6.4):**
For any family of $T$ polynomials $B_0, \dots, B_{T-1}$ with exact degree $\deg B_k = k$ (covering
both unit-normalized and general non-unit-normalized LCH novel basis polynomials
$\{\bar{X}_k\}_{k=0}^{T-1}$ via `novelBasisPoly_degree_and_monic`) and any threshold $m \le T$, a
linear combination $\sum_{k < T} c_k B_k$ has degree strictly less than $m$ if and only if its top
$T - m$ coefficients $c_m, \dots, c_{T-1}$ vanish identically. -/
theorem degreeGradedBasis_top_coeffs_zero_iff
    {T : ℕ} {F : Type*} [Field F]
    (B : Fin T → Polynomial F)
    (hB : ∀ k : Fin T, (B k).degree = ((k : ℕ) : WithBot ℕ))
    (c : Fin T → F) (m : ℕ) (hm : m ≤ T) :
    (∑ k : Fin T, Polynomial.C (c k) * B k).degree < (m : WithBot ℕ) ↔
      ∀ k : Fin T, m ≤ (k : ℕ) → c k = 0 := by
  sorry

/-- **Unified High-Rate Zero-Tail Degree Theorem (Theorem 6.2, §6.4 — Zero-Spillover & Spillover):**
On an additive LCH parent domain $W = V_n$ with Block-0 subspace $B_0 = V_t \subseteq W$ ($t \le n$),
disjoint parity and punctured Block-0 subsets $I_{\mathrm{par}}, I_{\mathrm{punc}} \subseteq B_0$
($R = |I_{\mathrm{par}}|$, covering both Zero-Spillover $I_{\mathrm{punc}} = B_0 \setminus
I_{\mathrm{par}}$ and Spillover $I_{\mathrm{punc}} = \emptyset$), active/shortened partition
$I_{\mathrm{data}} \sqcup I_{\mathrm{short}} = W \setminus (I_{\mathrm{par}} \cup
I_{\mathrm{punc}})$, and dirty supports $U_D \subseteq I_{\mathrm{data}}$, $U_P \subseteq
I_{\mathrm{par}}$ of combined size $u = |U_D| + |U_P| \le R$:
letting $\Lambda_B(X) = \prod_{x \in U_D \cup U_P} (X - x) \prod_{x \in I_{\mathrm{punc}}} (X - x)$
and letting $z(X)$ ($\deg z < |B_0|$) interpolate $\mathrm{Syn}(y)\,\Lambda_B(y)$ on
$y \in I_{\mathrm{par}}$ and $0$ on $B_0 \setminus I_{\mathrm{par}}$, we have
$\deg z < u + (|B_0| - R)$ if and only if $\mathrm{Syn}$ on the clean parities
$V_P = I_{\mathrm{par}} \setminus U_P$ agrees with some error codeword polynomial $P_{\mathrm{err}}$
($\deg P_{\mathrm{err}} < |W| - R - |I_{\mathrm{punc}}|$) whose systematic data support is
contained in $U_D$, with shortened coordinates $I_{\mathrm{short}}$ zero. -/
theorem highRate_zero_tail_degree_iff
    {t n : ℕ} {F : Type*} [Field F] [Algebra (ZMod 2) F] [DecidableEq F]
    (v : ℕ → F) (htn : t ≤ n)
    (hv : LinearIndependent (ZMod 2) (fun i : Fin n => v i))
    (W B₀ : Finset F)
    (hW : (↑W : Set F) = (subspaceSpan v n : Set F))
    (hB₀ : (↑B₀ : Set F) = (subspaceSpan v t : Set F))
    (I_par I_punc I_data I_short U_D U_P : Finset F)
    (hpar_sub : I_par ⊆ B₀) (hpunc_sub : I_punc ⊆ B₀)
    (hpar_punc : Disjoint I_par I_punc)
    (hdata_short : Disjoint I_data I_short)
    (hpart : I_data ∪ I_short = W \ (I_par ∪ I_punc))
    (hUD : U_D ⊆ I_data) (hUP : U_P ⊆ I_par)
    (hu : U_D.card + U_P.card ≤ I_par.card)
    (Syn : F → F) (z : Polynomial F)
    (hz_deg : z.degree < (B₀.card : WithBot ℕ))
    (hz_par : ∀ y ∈ I_par,
      z.eval y = Syn y *
        ((∏ x ∈ U_D ∪ U_P, (Polynomial.X - Polynomial.C x)) *
          (∏ x ∈ I_punc, (Polynomial.X - Polynomial.C x))).eval y)
    (hz_gap : ∀ y ∈ B₀ \ I_par, z.eval y = 0) :
    z.degree < ((U_D.card + U_P.card + (B₀.card - I_par.card) : ℕ) : WithBot ℕ) ↔
      ∃ P_err : Polynomial F,
        P_err.degree < ((W.card - I_par.card - I_punc.card : ℕ) : WithBot ℕ) ∧
        (∀ x ∈ (I_data \ U_D) ∪ I_short, P_err.eval x = 0) ∧
        (∀ y ∈ I_par \ U_P, P_err.eval y = Syn y) := by
  sorry

/-! ## Part V: Symbolic Existence & Non-Vacuity Witnesses over `GaloisField 2 8` -/

/-- **Symbolic Existence Witness for the Artin–Schreier Tower, `PhiLCH16` & `PhiLCH32`
(`GF(256)`):**
Symbolic existence witness over `F₈ = GaloisField 2 8` (`|F₈| = 256`, zero `native_decide`) for an
$8$-step Cantor chain $e$, quadratic/quartic Artin–Schreier field extensions $F_{16}$
($|F_{16}| = 65{,}536$, $\dim_{F_8} F_{16} = 2$) and $F_{32}$ ($|F_{32}| = 2^{32}$,
$\dim_{F_{16}} F_{32} = 2$), and generators $\alpha, u, \beta, v$ simultaneously satisfying all
hypotheses and subfield-collapse conclusions of `phiLCH16_seam_and_subfield_collapse` and
`phiLCH32_seam_and_double_subfield_collapse` (including $s_{16}(u v) = u \notin F_8$). -/
theorem nonvacuous_tower_phiLCH16_and_phiLCH32 :
    ∃ (e : ℕ → GaloisField 2 8) (α : GaloisField 2 8)
      (F₁₆ F₃₂ : Type) (_ : Field F₁₆) (_ : Finite F₁₆)
      (_ : Algebra (ZMod 2) F₁₆) (_ : Algebra (GaloisField 2 8) F₁₆)
      (_ : IsScalarTower (ZMod 2) (GaloisField 2 8) F₁₆)
      (_ : Field F₃₂) (_ : Finite F₃₂)
      (_ : Algebra (ZMod 2) F₃₂) (_ : Algebra (GaloisField 2 8) F₃₂) (_ : Algebra F₁₆ F₃₂)
      (_ : IsScalarTower (ZMod 2) (GaloisField 2 8) F₃₂)
      (_ : IsScalarTower (GaloisField 2 8) F₁₆ F₃₂)
      (_ : IsScalarTower (ZMod 2) F₁₆ F₃₂)
      (u : F₁₆) (β : F₁₆) (v : F₃₂),
      Nat.card (GaloisField 2 8) = 256 ∧
      Nat.card F₁₆ = 65536 ∧
      Nat.card F₃₂ = 2 ^ 32 ∧
      Module.finrank (GaloisField 2 8) F₁₆ = 2 ∧
      Module.finrank F₁₆ F₃₂ = 2 ∧
      IsCantorChain e 8 ∧
      (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1 ∧
      u ^ 2 + u + algebraMap (GaloisField 2 8) F₁₆ α = 0 ∧
      β = algebraMap (GaloisField 2 8) F₁₆ α * u ∧
      ((∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u ∨ (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u + 1) ∧
      v ^ 2 + v + algebraMap F₁₆ F₃₂ β = 0 ∧
      (∀ n, 9 ≤ n → n ≤ 16 → ∀ j, n - 8 ≤ j → j < n →
        ∀ x ∈ subspaceSpan (phiLCH16Basis e u) n,
          (subspacePoly (phiLCH16Basis e u) j).eval x ∈
            Set.range (algebraMap (GaloisField 2 8) F₁₆)) ∧
      (let u₃₂ := algebraMap F₁₆ F₃₂ u
       let b₃₂ := phiLCH32Basis e u₃₂ v
       (subspacePoly b₃₂ 16).eval (u₃₂ * v) = u₃₂ ∧
       u₃₂ ∉ Set.range (algebraMap (GaloisField 2 8) F₃₂) ∧
       ∀ n, 17 ≤ n → n ≤ 24 →
         (∀ j, n - 8 ≤ j → j < n →
           ∀ x ∈ subspaceSpan b₃₂ n,
             (subspacePoly b₃₂ j).eval x ∈
               Set.range (algebraMap (GaloisField 2 8) F₃₂)) ∧
         (∀ j, n - 16 ≤ j → j < n - 8 →
           ∀ x ∈ subspaceSpan b₃₂ n,
             (subspacePoly b₃₂ j).eval x ∈
               Set.range (algebraMap F₁₆ F₃₂))) := by
  sorry

/-- **Symbolic Existence Witness for a Coupled `12 + 4` (`N = 16, K = 12, R = 4`) Shard-EC, Möbius,
Shifted Forney & Zero-Tail Code over `GaloisField 2 8`:**
Symbolic existence witness over `GaloisField 2 8` for a single systematic `12 + 4` affine GRS / LCH
code on $W = V_4 \subset \mathrm{GF}(256)$ ($B_0 = V_2$, $|B_0| = 4 = R$, $I_{\mathrm{data}} =
W \setminus B_0$, $\xi = [x \mid y]$ with $y_0 = 0 \in B_0$) having GRS dual parity-check rows
$[H_D \mid H_P]_{t,i} = v_i \xi_i^t$, invertible $H_P$, $H_D + H_P G = 0$, and scaled-Cauchy
generator entries $G_{r,j} = R_r C_j / (y_r + x_j)$, such that one and the same single-data-error
perturbation $\Delta \ne 0$ at $j^*$ simultaneously:
1. combines with two nonzero known erasures $I_{\mathrm{er}}$ (including the zero point
   $y_0 = 0$) at the $2e + s = 4 = R$ boundary to yield a nonzero shifted Forney modified syndrome
   $\Xi_2 \ne 0$,
2. recovers $x_{j^*} = (y_0 + \rho y_1)/(1 + \rho)$ via $O(1)$ Möbius ratio inversion from
   $\mathrm{Syn}_0 = G_{0,j^*}\Delta$ and $\mathrm{Syn}_1 = G_{1,j^*}\Delta$, and
3. yields a nonzero High-Rate Zero-Tail polynomial $z \ne 0$ ($\deg z < 1 = u + (|B_0| - R)$) and
   degree-$< 12$ error codeword polynomial $P_{\mathrm{err}}$ with $P_{\mathrm{err}}(x_{j^*}) =
   \Delta$ and $P_{\mathrm{err}}(y_r) = \mathrm{Syn}(y_r) = G_{r,j^*}\Delta$. -/
theorem nonvacuous_shard_ec_moebius_and_zero_tail_gf256 :
    ∃ (_ : DecidableEq (GaloisField 2 8))
      (v : ℕ → GaloisField 2 8)
      (W B₀ I_data U_D : Finset (GaloisField 2 8))
      (H_D : Matrix (Fin 4) (Fin 12) (GaloisField 2 8))
      (H_P : Matrix (Fin 4) (Fin 4) (GaloisField 2 8))
      (G : Matrix (Fin 4) (Fin 12) (GaloisField 2 8))
      (y : Fin 4 → GaloisField 2 8) (x : Fin 12 → GaloisField 2 8)
      (ξ v_wt : Fin 16 → GaloisField 2 8)
      (R_wt : Fin 4 → GaloisField 2 8) (C_wt : Fin 12 → GaloisField 2 8)
      (j_star : Fin 12) (Δ : GaloisField 2 8),
      LinearIndependent (ZMod 2) (fun i : Fin 4 => v i) ∧
      (↑W : Set (GaloisField 2 8)) = (subspaceSpan v 4 : Set (GaloisField 2 8)) ∧
      (↑B₀ : Set (GaloisField 2 8)) = (subspaceSpan v 2 : Set (GaloisField 2 8)) ∧
      W.card = 16 ∧ B₀.card = 4 ∧ I_data = W \ B₀ ∧
      (↑B₀ : Set (GaloisField 2 8)) = Set.range y ∧
      (↑I_data : Set (GaloisField 2 8)) = Set.range x ∧
      Function.Injective y ∧
      Function.Injective x ∧
      y 0 = 0 ∧
      ξ = combineVec x y ∧
      Function.Injective ξ ∧
      (∀ i, v_wt i ≠ 0) ∧
      (∀ t : Fin 4, ∀ i : Fin 16,
        systematicParityCheck H_D H_P t i = v_wt i * (ξ i) ^ (t : ℕ)) ∧
      IsUnit H_P.det ∧
      H_D + H_P * G = 0 ∧
      IsMDSParityCheck (systematicParityCheck H_D H_P) ∧
      (∀ r j, y r ≠ x j ∧ R_wt r ≠ 0 ∧ C_wt j ≠ 0 ∧
        G r j = R_wt r * C_wt j / (y r + x j)) ∧
      Δ ≠ 0 ∧
      U_D = {x j_star} ∧
      U_D ⊆ I_data ∧ U_D.card = 1 ∧
      (∃ (I_er E_err : Finset (Fin 16)) (E_er Δ_vec : Fin 16 → GaloisField 2 8),
        I_er.card = 2 ∧ E_err = {Fin.castAdd 4 j_star} ∧ Disjoint I_er E_err ∧
        2 * E_err.card + I_er.card = 4 ∧
        Fin.natAdd 12 (0 : Fin 4) ∈ I_er ∧
        ξ (Fin.natAdd 12 (0 : Fin 4)) = 0 ∧
        Δ_vec (Fin.castAdd 4 j_star) = Δ ∧
        (∀ j ∈ I_er, E_er j ≠ 0) ∧
        (let Γ : Polynomial (GaloisField 2 8) :=
          ∏ j ∈ I_er.filter (fun j => ξ j ≠ 0),
            (1 - Polynomial.C (ξ j) * Polynomial.X)
         let S_poly : Polynomial (GaloisField 2 8) :=
          ∑ k ∈ Finset.range 4,
            Polynomial.C ((∑ j ∈ I_er, v_wt j * E_er j * (ξ j) ^ k) +
              (∑ i ∈ E_err, v_wt i * Δ_vec i * (ξ i) ^ k)) * Polynomial.X ^ k
         (Γ * S_poly).coeff 2 ≠ 0)) ∧
      (let Syn₀ := G 0 j_star * Δ
       let Syn₁ := G 1 j_star * Δ
       let ρ := (Syn₁ * R_wt 0) / (Syn₀ * R_wt 1)
       Syn₀ ≠ 0 ∧ Syn₁ ≠ 0 ∧ 1 + ρ ≠ 0 ∧
       (y 0 + ρ * y 1) / (1 + ρ) = x j_star) ∧
      (∃ (Syn : GaloisField 2 8 → GaloisField 2 8) (z P_err : Polynomial (GaloisField 2 8)),
        (∀ r : Fin 4, Syn (y r) = G r j_star * Δ) ∧
        z ≠ 0 ∧
        z.degree < ((U_D.card : ℕ) : WithBot ℕ) ∧
        (∀ p ∈ B₀,
          z.eval p = Syn p * (∏ q ∈ U_D, (Polynomial.X - Polynomial.C q)).eval p) ∧
        P_err.degree < (12 : WithBot ℕ) ∧
        P_err.eval (x j_star) = Δ ∧
        (∀ q ∈ I_data \ U_D, P_err.eval q = 0) ∧
        (∀ p ∈ B₀, P_err.eval p = Syn p)) := by
  sorry

end TowerLchShardEc
