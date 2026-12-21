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
# Subfield-Collapsed Artin–Schreier Tower LCH Transforms and Shard-EC Algebraic Foundations

Trusted mathematical statement surface (`12` definitions, `35` theorems) for the algebraic and
coding-theoretic foundations of **Cheetah-RS** (`https://github.com/catid/cheetah`, stable `main` commit
`e70bb5d5b989eddc2833a723b8f2aa3ac6fef21c`: `math.md`, `math_details.md`,
`docs/math/01-reed-solomon-and-towers.md`, `docs/math/01b-cauchy-and-tower-proofs.md`,
`docs/math/02-additive-fft-lch-basis.md`, `docs/math/03-lch-layouts-and-quotient.md`,
`docs/math/03b-lch-decoding-proofs.md`, `docs/math/04-tower-lch-philch16.md`,
`docs/math/05-tower-lch-philch32.md`, `docs/math/05b-philch32-transposed-cauchy-proof.md`,
`docs/math/06-shard-ec-syndromes.md`, `docs/math/07-shard-ec-solvers-and-repair.md`,
`docs/math/07b-shard-ec-solvers-and-roots-proofs.md`, `docs/math/08-references.md`):
1. **Subspace Vanishing Polynomials, Cantor Chains, LCH Novel Basis & Stage-Collapse Bounds** (Part I).
2. **Artin–Schreier Tower (`GF(2^8) → GF(2^16) → GF(2^32)`), `PhiLCH16` & `PhiLCH32`** (Part II).
3. **MDS Minimum Distance, Bounded-Distance & Multi-Lane Decoding, GRS Duals & Syndromes** (Part III).
4. **Scaled-Cauchy Möbius Ratio, Zero-Point Shifted Forney & High-Rate Zero-Tail Criteria** (Part IV).
5. **Symbolic Existence & Non-Vacuity Witnesses over `GaloisField 2 8` (`0` `native_decide`)** (Part V).
6. **Schechter Normalized-Cauchy Inversion, Shortened/Punctured MDS & Delta-RMW, LCH Radix-2/4 &
   Deferred-Shear Butterflies, Zero-Multiply Novel-Basis Derivative & Alg 5 Recovery, Pascal Shift
   `0x11D ↔ 0x11B` & 7-Point Toom-2.5, Transposed Cauchy `U^T` & Coupled Group-Loss Rank, and
   Narrow-Prefix Stacked Hankel, Multi-Lane Fallback & Subfield-GCD / Trace Splitting** (Part VI).
-/

namespace TowerLchShardEc

/-! ## Core Definitions -/
/-- The $\mathbb{F}_2$-subspace $V_j = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{j-1})$ of a `ZMod 2`-algebra `L`.
-/
def subspaceSpan {L : Type*} [CommRing L] [Algebra (ZMod 2) L]
    (v : ℕ → L) (j : ℕ) : Submodule (ZMod 2) L :=
  Submodule.span (ZMod 2) (v '' Set.Iio j)
/-- Monic subspace vanishing polynomial ladder defined by $s_0(X) = X$ and $s_{j+1}(X) = s_j(X)^2 +
s_j(v_j)\,s_j(X)$. -/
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
/-- Normalized Lin–Chung–Han novel basis polynomial $\bar{X}_k(X) = \prod_{j : k_j = 1} \rho_j^{-1} s_j(X)$.
Has degree $k$ when every active bit stage $j$ satisfies $\rho_j \ne 0$ (under Lean's $0^{-1} = 0$, any active
stage with $\rho_j = 0$ yields the zero polynomial). -/
noncomputable def novelBasisPoly {L : Type*} [Field L] (v : ℕ → L) (k : ℕ) : Polynomial L :=
  ∏ j ∈ (Finset.range (k + 1)).filter (fun j => k.testBit j),
    Polynomial.C (subspaceEvalConst v j)⁻¹ * subspacePoly v j
/-- An $m$-step Artin–Schreier Cantor chain $(e_0, \dots, e_{m-1})$ satisfies $e_0 = 1$ (when $0 < m$) and $e_k^2 +
e_k = e_{k-1}$ for all $1 \le k < m$. -/
def IsCantorChain {F : Type*} [CommRing F] (e : ℕ → F) (m : ℕ) : Prop :=
  (0 < m → e 0 = 1) ∧ ∀ k : ℕ, 1 ≤ k → k < m → (e k) ^ 2 + e k = e (k - 1)
/-- Concatenated 16-element `PhiLCH16` tower basis $(e_0, \dots, e_7, u e_0, \dots, u e_7)$ over
$\mathbb{F}_{2^{16}} = \mathbb{F}_{2^8}[u]/(u^2 + u + \alpha)$. -/
def phiLCH16Basis {F₈ F₁₆ : Type*} [CommRing F₈] [CommRing F₁₆] [Algebra F₈ F₁₆]
    (e : ℕ → F₈) (u : F₁₆) (j : ℕ) : F₁₆ :=
  if j < 8 then algebraMap F₈ F₁₆ (e j)
  else if j < 16 then u * algebraMap F₈ F₁₆ (e (j - 8))
  else 0
/-- Concatenated 24-element `PhiLCH32` evaluation basis $(e_0, \dots, e_7, u e_0, \dots, u e_7, v e_0, \dots, v
e_7)$ spanning $W_{24} \subset \mathbb{F}_{2^{32}}$. -/
def phiLCH32Basis {F₈ F₃₂ : Type*} [CommRing F₈] [CommRing F₃₂] [Algebra F₈ F₃₂]
    (e : ℕ → F₈) (u₃₂ v : F₃₂) (j : ℕ) : F₃₂ :=
  if j < 8 then algebraMap F₈ F₃₂ (e j)
  else if j < 16 then u₃₂ * algebraMap F₈ F₃₂ (e (j - 8))
  else if j < 24 then v * algebraMap F₈ F₃₂ (e (j - 16))
  else 0
/-- The 24-dimensional `PhiLCH32` evaluation domain $W_{24} = \{a_0 + a_1 u + a_2 v : a_0, a_1, a_2 \in
\mathbb{F}_{2^8}\} \subset \mathbb{F}_{2^{32}}$. -/
def W24Set (F₈ : Type*) {F₃₂ : Type*} [CommRing F₈] [CommRing F₃₂] [Algebra F₈ F₃₂]
    (u₃₂ v : F₃₂) : Set F₃₂ :=
  {x | ∃ a₀ a₁ a₂ : F₈,
    x = algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ + algebraMap F₈ F₃₂ a₂ * v}
/-- An $R \times N$ parity-check matrix $H$ is MDS if $R \le N$ and every $R \times R$ column submatrix selected by
an injection $e : \mathrm{Fin}\,R \hookrightarrow \mathrm{Fin}\,N$ has invertible determinant. -/
def IsMDSParityCheck {R N : ℕ} {F : Type*} [CommRing F]
    (H : Matrix (Fin R) (Fin N) F) : Prop :=
  R ≤ N ∧ ∀ e : Fin R ↪ Fin N, IsUnit (H.submatrix id e).det
/-- Horizontal block concatenation $H = [H_D \mid H_P] \in F^{R \times (K + R)}$ of data and parity check blocks. -/
def systematicParityCheck {R K : ℕ} {F : Type*}
    (H_D : Matrix (Fin R) (Fin K) F) (H_P : Matrix (Fin R) (Fin R) F) :
    Matrix (Fin R) (Fin (K + R)) F :=
  fun r i => Fin.addCases (fun j => H_D r j) (fun p => H_P r p) i
/-- Concatenates a length-$K$ data vector and a length-$R$ parity vector into a length-$(K + R)$ stripe vector. -/
def combineVec {K R : ℕ} {α : Type*} (vD : Fin K → α) (vP : Fin R → α) : Fin (K + R) → α :=
  Fin.addCases vD vP

/-! ## Part I: Characteristic-2 Subspace Vanishing Polynomials, Cantor Chains & Rank–Nullity -/
/-- Over any characteristic-2 field `L`, the subspace polynomial $s_j(X)$ is monic of degree $2^j$, evaluates to $0$
at $0$, is $\mathbb{F}_2$-additive on `L`, and has constant formal derivative $s_j'(X) = \kappa_j = \prod_{k < j}
\rho_k$ (specializing to $s_j'(X) = 1$ whenever all active stages are unit-normalized $\rho_k = 1$). -/
theorem subspacePoly_monic_additive_and_deriv
    {L : Type*} [Field L] [CharP L 2] (v : ℕ → L) (j : ℕ) :
    (subspacePoly v j).Monic ∧ (subspacePoly v j).natDegree = 2 ^ j ∧ (subspacePoly v j).eval 0 = 0 ∧
    (∀ x y : L, (subspacePoly v j).eval (x + y) = (subspacePoly v j).eval x + (subspacePoly v j).eval y) ∧
    (subspacePoly v j).derivative = Polynomial.C (subspaceDerivConst v j) ∧
    ((∀ k < j, subspaceEvalConst v k = 1) → (subspacePoly v j).derivative = 1) := by sorry
/-- For any $\mathbb{F}_2$-linearly independent tuple $(v_0, \dots, v_{D-1})$ and $j \le D$, every stage evaluation
constant $\rho_k$ ($k < j$) is nonzero, $\dim_{\mathbb{F}_2} V_j = j$, $s_j(x) = 0 \iff x \in V_j$, and $s_j(X)$
equals the monic product $\prod_{z \in V_j} (X - z)$ over the $2^j$-element subspace $V_j$. -/
theorem subspacePoly_ker_and_prod
    {D j : ℕ} {L : Type*} [Field L] [Algebra (ZMod 2) L]
    (v : ℕ → L) (hv : LinearIndependent (ZMod 2) (fun i : Fin D => v i)) (hj : j ≤ D) :
    (∀ k < j, subspaceEvalConst v k ≠ 0) ∧
    Module.finrank (ZMod 2) (subspaceSpan v j) = j ∧
    (∀ x : L, (subspacePoly v j).eval x = 0 ↔ x ∈ subspaceSpan v j) ∧
    (∃ S : Finset L, (↑S : Set L) = (subspaceSpan v j : Set L) ∧
      S.card = 2 ^ j ∧
      subspacePoly v j = ∏ z ∈ S, (Polynomial.X - Polynomial.C z)) := by sorry
/-- Every $m$-step Cantor chain $e_0 = 1, e_k^2 + e_k = e_{k-1}$ ($1 \le k < m$) over a `ZMod 2` field extension is
automatically $\mathbb{F}_2$-linearly independent and unit-normalized ($\rho_j = \kappa_j = 1$ and $s_j'(X) = 1$) at
every stage $j < m$. -/
theorem cantorChain_unit_normalized_and_independent
    {m : ℕ} {F : Type*} [Field F] [Algebra (ZMod 2) F] (e : ℕ → F) (he : IsCantorChain e m) :
    LinearIndependent (ZMod 2) (fun i : Fin m => e i) ∧
    (∀ j < m, subspaceEvalConst e j = 1 ∧
      subspaceDerivConst e j = 1 ∧
      (subspacePoly e j).derivative = 1) := by sorry
/-- **LCH Novel Basis Degree Grading & Unit-Normalized Monicity (§3.2):** Over any characteristic-2 field `L`, if
every active bit $j$ of $k$ has nonzero stage constant $\rho_j \ne 0$, then the normalized LCH novel basis
polynomial $\bar{X}_k$ has exact degree $k$ (hence forms a degree-graded basis for
`degreeGradedBasis_top_coeffs_zero_iff`), and is monic whenever every active bit satisfies $\rho_j = 1$. -/
theorem novelBasisPoly_degree_and_monic
    {L : Type*} [Field L] [CharP L 2] (v : ℕ → L) (k : ℕ)
    (hρ : ∀ j : ℕ, k.testBit j = true → subspaceEvalConst v j ≠ 0) :
    (novelBasisPoly v k).degree = ((k : ℕ) : WithBot ℕ) ∧ (novelBasisPoly v k).natDegree = k ∧
    ((∀ j : ℕ, k.testBit j = true → subspaceEvalConst v j = 1) →
      (novelBasisPoly v k).Monic) := by sorry
/-- **Rank–Nullity Subfield-Collapse Upper Bound & Affine-Shift Criterion (Theorem 4.1(1), Theorem 4.2 & §4.1):** On
any $n$-dimensional active parent subspace $V_n = \mathrm{span}_{\mathbb{F}_2}(v_0, \dots, v_{n-1})$ ($j \le n$), if
every unshifted stage-$j$ evaluation $s_j(x)$ for $x \in V_n$ lands inside a finite-dimensional
$\mathbb{F}_2$-subspace $K_{\mathrm{sub}} \le L$, then $n - j \le \dim_{\mathbb{F}_2} K_{\mathrm{sub}}$ (at most $k$
stages can collapse into a $k$-dimensional subfield $\mathbb{F}_{2^k}$), and for any affine coset shift $\gamma \in
L$, the shifted stage $s_j(\gamma + V_n)$ also collapses into $K_{\mathrm{sub}}$ if and only if $s_j(\gamma) \in
K_{\mathrm{sub}}$. -/
theorem subspace_stage_collapse_finrank_bound
    {n j : ℕ} {L : Type*} [Field L] [Algebra (ZMod 2) L]
    (v : ℕ → L) (hv : LinearIndependent (ZMod 2) (fun i : Fin n => v i)) (hj : j ≤ n)
    (K_sub : Submodule (ZMod 2) L) [FiniteDimensional (ZMod 2) K_sub]
    (himg : ∀ x ∈ subspaceSpan v n, (subspacePoly v j).eval x ∈ K_sub) :
    n - j ≤ Module.finrank (ZMod 2) K_sub ∧
    ∀ γ : L, ((∀ x ∈ subspaceSpan v n, (subspacePoly v j).eval (γ + x) ∈ K_sub) ↔
        (subspacePoly v j).eval γ ∈ K_sub) := by sorry

/-! ## Part II: Artin–Schreier Towers & Subfield-Collapsed LCH (`PhiLCH16` & `PhiLCH32`) -/
/-- **Quadratic Artin–Schreier Irreducibility & 1-XOR Frobenius (§2.2):** Over a finite field $F_8$ of cardinality
$256$, if $\operatorname{Tr}_{F_8/\mathbb{F}_2}(\alpha) = \sum_{r=0}^7 \alpha^{2^r} = 1$, then $X^2 + X + \alpha \in
F_8[X]$ is irreducible, and any root $u$ in an extension field $F_{16}$ satisfies $u^{256} = u + 1$ and $(a_0 + a_1
u)^{256} + (a_0 + a_1 u) = a_1$. -/
theorem artinSchreier_irreducible_and_frobenius
    {F₈ : Type*} [Field F₈] [Finite F₈] [Algebra (ZMod 2) F₈] (hcard : Nat.card F₈ = 256) (α : F₈)
    (hTr : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1) :
    Irreducible (Polynomial.X ^ 2 + Polynomial.X + Polynomial.C α) ∧
    ∀ {F₁₆ : Type*} [Field F₁₆] [Algebra F₈ F₁₆] (u : F₁₆),
      u ^ 2 + u + algebraMap F₈ F₁₆ α = 0 →
      u ^ 256 = u + 1 ∧
      ∀ a₀ a₁ : F₈, (algebraMap F₈ F₁₆ a₀ + algebraMap F₈ F₁₆ a₁ * u) ^ 256 +
          (algebraMap F₈ F₁₆ a₀ + algebraMap F₈ F₁₆ a₁ * u) =
        algebraMap F₈ F₁₆ a₁ := by sorry
/-- **`PhiLCH16` Subfield-Stage Maximization, Seam & Exact Classification Theorem (Theorem 4.1, §4.1):** For any
$8$-step Cantor chain $e$ of $F_8$ ($|F_8| = 256$) and quadratic Artin–Schreier generator $u \in F_{16}$ ($u^2 + u +
\alpha = 0$, $\operatorname{Tr}(\alpha) = 1$, $\dim_{F_8} F_{16} = 2$), the concatenated basis $b_{16} = (e_0..e_7,
u e_0..u e_7)$ is $\mathbb{F}_2$-linearly independent, satisfies $s_8(X) = X^{256} + X$ mapping $F_{16} \to F_8$,
obeys the seam composition $s_{8+r} = s_r \circ s_8$ ($r < 8$) preserving $\rho_j = \kappa_j = 1$, $s_j'(X) = 1$,
and universal adjacent $\mathbb{F}_4$ radix-4 pairing $s_j(b_{16}(j+1))^2 + s_j(b_{16}(j+1)) = 1$ across all stages
(including the seam $j = 7$), and satisfies the exact stage-collapse equivalence $s_j(V_n) \subseteq F_8 \iff n - j
\le 8$ for all $n \le 16$ and $j \le n$. -/
theorem phiLCH16_seam_and_subfield_collapse
    {F₈ F₁₆ : Type*} [Field F₈] [Finite F₈] [Algebra (ZMod 2) F₈]
    [Field F₁₆] [Algebra (ZMod 2) F₁₆] [Algebra F₈ F₁₆] [IsScalarTower (ZMod 2) F₈ F₁₆]
    (hcard : Nat.card F₈ = 256) (hfin : Module.finrank F₈ F₁₆ = 2)
    (α : F₈) (hTr : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1)
    (u : F₁₆) (hu : u ^ 2 + u + algebraMap F₈ F₁₆ α = 0) (e : ℕ → F₈) (he : IsCantorChain e 8) :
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
    (∀ n ≤ 16, ∀ j ≤ n, (∀ x ∈ subspaceSpan b₁₆ n,
        (subspacePoly b₁₆ j).eval x ∈ Set.range (algebraMap F₈ F₁₆)) ↔
      n - j ≤ 8) := by sorry
/-- **`PhiLCH32` Quartic Frobenius Action & Exact $W_{24}$ Domain Characterization (§2.3, §4.3):** In the iterated
Artin–Schreier tower $F_8 \subset F_{16} \subset F_{32}$ with $v^2 + v + \beta = 0$ and $\delta(\beta) =
\sum_{r=0}^7 \beta^{2^r} \in \{u, u + 1\}$, the Frobenius powers satisfy $v^{256} = v + \delta(\beta)$ and
$v^{65536} = v + 1$; the 24-element basis $b_{32}$ is $\mathbb{F}_2$-independent with $s_8(X) = X^{256} + X$ and
$s_{16}(X) = X^{65536} + X$; on $W_{24}$, $s_8(a_0 + a_1 u + a_2 v) = a_1 + a_2 \delta(\beta) \in F_{16}$ and
$s_{16}(a_0 + a_1 u + a_2 v) = a_2 \in F_8$; moreover $s_{16}(x) \in F_8 \iff x \in W_{24}$ for all $x \in F_{32}$,
with explicit non-membership witness $s_{16}(u v) = u \notin F_8$. -/
theorem phiLCH32_quartic_frobenius_and_W24_maps
    {F₈ F₁₆ F₃₂ : Type*} [Field F₈] [Finite F₈] [Algebra (ZMod 2) F₈]
    [Field F₁₆] [Algebra (ZMod 2) F₁₆] [Algebra F₈ F₁₆] [IsScalarTower (ZMod 2) F₈ F₁₆]
    [Field F₃₂] [Algebra (ZMod 2) F₃₂] [Algebra F₈ F₃₂] [Algebra F₁₆ F₃₂]
    [IsScalarTower (ZMod 2) F₈ F₃₂] [IsScalarTower F₈ F₁₆ F₃₂] [IsScalarTower (ZMod 2) F₁₆ F₃₂]
    (hcard : Nat.card F₈ = 256) (hfin₁₆ : Module.finrank F₈ F₁₆ = 2) (hfin₃₂ : Module.finrank F₁₆ F₃₂ = 2)
    (α : F₈) (hTr : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1)
    (u : F₁₆) (hu : u ^ 2 + u + algebraMap F₈ F₁₆ α = 0)
    (β : F₁₆) (hδ : (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u ∨
      (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u + 1)
    (v : F₃₂) (hv : v ^ 2 + v + algebraMap F₁₆ F₃₂ β = 0) (e : ℕ → F₈) (he : IsCantorChain e 8) :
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
      (subspacePoly b₃₂ 8).eval x = algebraMap F₁₆ F₃₂ (algebraMap F₈ F₁₆ a₁ + algebraMap F₈ F₁₆ a₂ * δ) ∧
      (subspacePoly b₃₂ 16).eval x = algebraMap F₈ F₃₂ a₂) ∧
    (∀ x ∈ W24Set F₈ u₃₂ v, (subspacePoly b₃₂ 8).eval x ∈ Set.range (algebraMap F₁₆ F₃₂)) ∧ (∀ x : F₃₂,
      (subspacePoly b₃₂ 16).eval x ∈ Set.range (algebraMap F₈ F₃₂) ↔
        x ∈ W24Set F₈ u₃₂ v) ∧
    ((subspacePoly b₃₂ 16).eval (u₃₂ * v) = u₃₂ ∧
      u₃₂ ∉ Set.range (algebraMap F₈ F₃₂)) := by sorry
/-- **`PhiLCH32` Seam Compositions, Adjacent $\mathbb{F}_4$ Pairing & Exact Double Subfield Collapse (Theorem 4.2,
§4.3):** Across all $24$ stages on $W_{24}$, $s_{8+r} = s_r \circ s_8$ and $s_{16+r} = s_r \circ s_{16}$ ($r < 8$)
preserve $\rho_j = \kappa_j = 1$, $s_j'(X) = 1$, and universal adjacent $\mathbb{F}_4$ radix-4 pairing
$s_j(b_{32}(j+1))^2 + s_j(b_{32}(j+1)) = 1$ ($j < 23$, including both seams $j = 7, 15$), and for every $n \le 24$
and $j \le n$, $V_n \subseteq W_{24}$ satisfies the exact subfield-collapse classifications $s_j(V_n) \subseteq F_8
\iff n - j \le 8$ and $s_j(V_n) \subseteq F_{16} \iff n - j \le 16$. -/
theorem phiLCH32_seam_and_double_subfield_collapse
    {F₈ F₁₆ F₃₂ : Type*} [Field F₈] [Finite F₈] [Algebra (ZMod 2) F₈]
    [Field F₁₆] [Algebra (ZMod 2) F₁₆] [Algebra F₈ F₁₆] [IsScalarTower (ZMod 2) F₈ F₁₆]
    [Field F₃₂] [Algebra (ZMod 2) F₃₂] [Algebra F₈ F₃₂] [Algebra F₁₆ F₃₂]
    [IsScalarTower (ZMod 2) F₈ F₃₂] [IsScalarTower F₈ F₁₆ F₃₂] [IsScalarTower (ZMod 2) F₁₆ F₃₂]
    (hcard : Nat.card F₈ = 256) (hfin₁₆ : Module.finrank F₈ F₁₆ = 2) (hfin₃₂ : Module.finrank F₁₆ F₃₂ = 2)
    (α : F₈) (hTr : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1)
    (u : F₁₆) (hu : u ^ 2 + u + algebraMap F₈ F₁₆ α = 0)
    (β : F₁₆) (hδ : (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u ∨
      (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u + 1)
    (v : F₃₂) (hv : v ^ 2 + v + algebraMap F₁₆ F₃₂ β = 0) (e : ℕ → F₈) (he : IsCantorChain e 8) :
    let u₃₂ := algebraMap F₁₆ F₃₂ u
    let b₃₂ := phiLCH32Basis e u₃₂ v
    (∀ r < 8, subspacePoly b₃₂ (8 + r) = (subspacePoly b₃₂ r).comp (subspacePoly b₃₂ 8) ∧
      subspacePoly b₃₂ (16 + r) = (subspacePoly b₃₂ r).comp (subspacePoly b₃₂ 16)) ∧
    (∀ j < 24, subspaceEvalConst b₃₂ j = 1 ∧
      subspaceDerivConst b₃₂ j = 1 ∧
      (subspacePoly b₃₂ j).derivative = 1) ∧
    (∀ j < 23,
      let a := (subspacePoly b₃₂ j).eval (b₃₂ (j + 1))
      a ^ 2 + a = 1) ∧
    (∀ n ≤ 24, ((subspaceSpan b₃₂ n : Set F₃₂) ⊆ W24Set F₈ u₃₂ v) ∧
      ∀ j ≤ n, ((∀ x ∈ subspaceSpan b₃₂ n, (subspacePoly b₃₂ j).eval x ∈ Set.range (algebraMap F₈ F₃₂)) ↔
          n - j ≤ 8) ∧
        ((∀ x ∈ subspaceSpan b₃₂ n, (subspacePoly b₃₂ j).eval x ∈ Set.range (algebraMap F₁₆ F₃₂)) ↔
          n - j ≤ 16)) := by sorry
/-- **Canonical `0x11D` / `α = 0x20` / `β = 0x2000` Tower Frobenius & Trace Identities (§2.3):** For any root $g \in
F_8$ ($|F_8| = 256$) of the standard primitive Reed–Solomon polynomial $g^8 + g^4 + g^3 + g^2 + 1 = 0$ (`0x11D`),
setting $\alpha = g^5$ (`0x20`) and $\beta = \alpha u$ (`0x2000`, where $u^2 + u + \alpha = 0$ in $F_{16}$ and $v^2
+ v + \beta = 0$ in $F_{32}$) yields $\operatorname{Tr}_{F_8/\mathbb{F}_2}(\alpha) = 1$, quadratic elementary
symmetric sum $\sum_{r=0}^7 \sum_{k=0}^{r-1} \alpha^{2^k + 2^r} = 1$, half-trace $\delta(\beta) = \sum_{r=0}^7
\beta^{2^r} = u + 1$, absolute trace $\operatorname{Tr}_{F_{16}/\mathbb{F}_2}(\beta) = \sum_{r=0}^{15} \beta^{2^r} =
1$, Frobenius powers $v^{256} = v + u + 1$ and $v^{65536} = v + 1$, and the exact 4-tuple coordinate Frobenius maps
on $z = a_0 + a_1 u + a_2 v + a_3 u v$ ($a_i \in F_8$). -/
theorem canonical_0x11D_0x20_0x2000_tower_frobenius
    {F₈ F₁₆ F₃₂ : Type*} [Field F₈] [Finite F₈] [Algebra (ZMod 2) F₈]
    [Field F₁₆] [Algebra (ZMod 2) F₁₆] [Algebra F₈ F₁₆] [IsScalarTower (ZMod 2) F₈ F₁₆]
    [Field F₃₂] [Algebra (ZMod 2) F₃₂] [Algebra F₈ F₃₂] [Algebra F₁₆ F₃₂]
    [IsScalarTower (ZMod 2) F₈ F₃₂] [IsScalarTower F₈ F₁₆ F₃₂] [IsScalarTower (ZMod 2) F₁₆ F₃₂]
    (hcard : Nat.card F₈ = 256) (g : F₈) (hg : g ^ 8 + g ^ 4 + g ^ 3 + g ^ 2 + 1 = 0)
    (u : F₁₆) (hu : u ^ 2 + u + algebraMap F₈ F₁₆ (g ^ 5) = 0)
    (v : F₃₂) (hv : v ^ 2 + v + algebraMap F₁₆ F₃₂ (algebraMap F₈ F₁₆ (g ^ 5) * u) = 0) :
    let α := g ^ 5
    let β := algebraMap F₈ F₁₆ α * u
    let u₃₂ := algebraMap F₁₆ F₃₂ u
    (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1 ∧
    (∑ r ∈ Finset.range 8, ∑ k ∈ Finset.range r, α ^ (2 ^ k) * α ^ (2 ^ r)) = 1 ∧
    (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u + 1 ∧ (∑ r ∈ Finset.range 16, β ^ (2 ^ r)) = 1 ∧
    v ^ 256 = v + u₃₂ + 1 ∧
    v ^ 65536 = v + 1 ∧
    (∀ a₀ a₁ a₂ a₃ : F₈,
      let z := algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ +
        algebraMap F₈ F₃₂ a₂ * v + algebraMap F₈ F₃₂ a₃ * (u₃₂ * v)
      z ^ 256 = algebraMap F₈ F₃₂ (a₀ + a₁ + a₂ + (1 + α) * a₃) + algebraMap F₈ F₃₂ (a₁ + a₂ + a₃) * u₃₂ +
          algebraMap F₈ F₃₂ (a₂ + a₃) * v +
          algebraMap F₈ F₃₂ a₃ * (u₃₂ * v) ∧
      z ^ 65536 = algebraMap F₈ F₃₂ (a₀ + a₂) + algebraMap F₈ F₃₂ (a₁ + a₃) * u₃₂ + algebraMap F₈ F₃₂ a₂ * v +
          algebraMap F₈ F₃₂ a₃ * (u₃₂ * v)) := by sorry

/-! ## Part III: Shard-EC Bounded-Distance Uniqueness, Syndrome-Only Equivalence & GRS Duality -/
/-- **Singleton / MDS Minimum Distance Equivalence & Attainment (§5.1):** An $R \times N$ parity-check matrix $H$
over a field $F$ is MDS ($R \le N$ and every $R$ columns are linearly independent) if and only if $R \le N$ and
every nonzero codeword $v \in \ker H$ has Hamming weight at least $R + 1$; moreover, whenever $R < N$ ($\dim \ker H
= N - R \ge 1$), an MDS code attains minimum weight $R + 1$ exactly. -/
theorem mdsParityCheck_minWeight_iff
    {R N : ℕ} {F : Type*} [Field F] [DecidableEq F] (H : Matrix (Fin R) (Fin N) F) :
    (IsMDSParityCheck H ↔
      R ≤ N ∧
      ∀ v : Fin N → F, v ≠ 0 → H.mulVec v = 0 →
        R + 1 ≤ (Finset.univ.filter (fun i => v i ≠ 0)).card) ∧
    (R < N → IsMDSParityCheck H →
      ∃ c : Fin N → F, c ≠ 0 ∧ H.mulVec c = 0 ∧
        (Finset.univ.filter (fun i => c i ≠ 0)).card = R + 1) := by sorry
/-- **Bounded-Distance MDS Uniqueness Theorem (Theorem 5.1(1), §5.1):** For any MDS code $\ker H$ ($d_{\min} = R +
1$), known erasure set $I_{\mathrm{er}}$, and received stripe `rx`, at most one codeword can differ from `rx`
outside $I_{\mathrm{er}}$ on an unknown corruption support of cardinality $e$ satisfying $2e + |I_{\mathrm{er}}| \le
R$. -/
theorem bounded_distance_mds_unique
    {R N : ℕ} {F : Type*} [Field F] (H : Matrix (Fin R) (Fin N) F) (hMDS : IsMDSParityCheck H)
    (I_er E₁ E₂ : Finset (Fin N)) (hE₁ : 2 * E₁.card + I_er.card ≤ R) (hE₂ : 2 * E₂.card + I_er.card ≤ R)
    (rx c₁ c₂ : Fin N → F) (hc₁ : H.mulVec c₁ = 0) (hc₂ : H.mulVec c₂ = 0)
    (hagree₁ : ∀ i, i ∉ I_er → i ∉ E₁ → c₁ i = rx i) (hagree₂ : ∀ i, i ∉ I_er → i ∉ E₂ → c₂ i = rx i) :
    c₁ = c₂ := by sorry
/-- **Multi-Lane Zero-Silent-Miscorrection Theorem (Theorem 6.1(1), §6.1):** Across an $L$-lane stripe over a
systematic MDS code ($H_D + H_P G = 0$), if the true combined error-plus-erasure matrix is supported on
$I_{\mathrm{er}} \cup E_{\mathrm{true}}$ with $2 |E_{\mathrm{true}}| + |I_{\mathrm{er}}| \le R$, and a candidate
error-plus-erasure matrix supported on $I_{\mathrm{er}} \cup \hat{E}$ ($2 |\hat{E}| + |I_{\mathrm{er}}| \le R$)
matches the observed systematic parity residual $E_P - G E_D$ on every lane $\ell$, then the candidate equals the
true error-plus-erasure matrix identically across all shards and all lanes. -/
theorem multiLane_zero_silent_miscorrection
    {R K L : ℕ} {F : Type*} [Field F] (H_D : Matrix (Fin R) (Fin K) F) (H_P : Matrix (Fin R) (Fin R) F)
    (G : Matrix (Fin R) (Fin K) F) (hsys : H_D + H_P * G = 0)
    (hMDS : IsMDSParityCheck (systematicParityCheck H_D H_P)) (I_er E_true E_hat : Finset (Fin (K + R)))
    (h_true : 2 * E_true.card + I_er.card ≤ R) (h_hat : 2 * E_hat.card + I_er.card ≤ R)
    (E_comb_true E_comb_hat : Fin (K + R) → Fin L → F)
    (hsupp_true : ∀ i, i ∉ I_er → i ∉ E_true → ∀ ℓ, E_comb_true i ℓ = 0)
    (hsupp_hat : ∀ i, i ∉ I_er → i ∉ E_hat → ∀ ℓ, E_comb_hat i ℓ = 0) (hres : ∀ ℓ : Fin L,
      (fun r => E_comb_hat (Fin.natAdd K r) ℓ) - G.mulVec (fun j => E_comb_hat (Fin.castAdd R j) ℓ) =
      (fun r => E_comb_true (Fin.natAdd K r) ℓ) - G.mulVec (fun j => E_comb_true (Fin.castAdd R j) ℓ)) :
    E_comb_hat = E_comb_true := by sorry
/-- **Syndrome-Only Equivalence Theorem (Theorem 5.2, §5.2):** For any systematic linear code over a commutative
ring `F` with check blocks $H = [H_D \mid H_P]$ and generator $G$ satisfying $H_D + H_P G = 0$, the systematic
parity residual $\mathrm{Syn} := P_{\mathrm{rx}} - G D_{\mathrm{rx}}$ satisfies $\mathrm{Syn} = E_P - G E_D$ and
$H_P \cdot \mathrm{Syn} = H \cdot \mathbf{E}_{\mathrm{comb}}$ without re-reading the $K$ data shards. -/
theorem syndrome_only_equivalence
    {R K : ℕ} {F : Type*} [CommRing F] (H_D : Matrix (Fin R) (Fin K) F) (H_P : Matrix (Fin R) (Fin R) F)
    (G : Matrix (Fin R) (Fin K) F) (hsys : H_D + H_P * G = 0)
    (D E_D : Fin K → F) (P E_P : Fin R → F) (hP : P = G.mulVec D) :
    let D_rx := D + E_D
    let P_rx := P + E_P
    let Syn := P_rx - G.mulVec D_rx
    Syn = E_P - G.mulVec E_D ∧
    H_P.mulVec Syn = (systematicParityCheck H_D H_P).mulVec (combineVec E_D E_P) := by sorry
/-- **Generalized Reed–Solomon Dual Orthogonality & MDS Theorem (§5.2):** For $N = K + R$ pairwise-distinct
evaluation points $\xi_i \in F$ and nonzero multipliers $g_i \ne 0$, setting $W(X) = \prod_j (X - \xi_j)$ and dual
weights $v_i = (g_i W'(\xi_i))^{-1}$ yields an MDS parity-check matrix $H_{t,i} = v_i \xi_i^t$ ($0 \le t < R$) that
annihilates every GRS codeword $(g_i f(\xi_i))_{i=0}^{N-1}$ with $\deg f < K$. -/
theorem grs_dual_orthogonality_and_mds
    {K R : ℕ} {F : Type*} [Field F] (ξ : Fin (K + R) → F) (hξ : Function.Injective ξ)
    (g : Fin (K + R) → F) (hg : ∀ i, g i ≠ 0) :
    let W : Polynomial F := ∏ j : Fin (K + R), (Polynomial.X - Polynomial.C (ξ j))
    let v : Fin (K + R) → F := fun i => (g i * W.derivative.eval (ξ i))⁻¹
    let H : Matrix (Fin R) (Fin (K + R)) F := fun t i => v i * (ξ i) ^ (t : ℕ)
    (∀ i, W.derivative.eval (ξ i) ≠ 0 ∧ v i ≠ 0) ∧
    IsMDSParityCheck H ∧
    (∀ f : Polynomial F, f.degree < (K : WithBot ℕ) →
      H.mulVec (fun i => g i * f.eval (ξ i)) = 0) := by sorry

/-! ## Part IV: Scaled-Cauchy Möbius Inversion, Shifted Forney & High-Rate Zero-Tail Degree -/
/-- **Scaled-Cauchy Single-Error Möbius Ratio Inversion (Proposition 6.1(2), §6.2):** Over a characteristic-2 field
`F`, for a scaled-Cauchy generator $G_{r,j} = R_r C_j / (y_r + x_j)$ with distinct parity points $y_0 \ne y_1$
disjoint from data points $x_j$ and nonzero factors $R_0, R_1, C_j$, a single data-shard error $\Delta \ne 0$ at
$j^*$ produces nonzero witness syndromes $\mathrm{Syn}_0, \mathrm{Syn}_1$ whose scaled ratio $\rho = (\mathrm{Syn}_1
R_0) / (\mathrm{Syn}_0 R_1)$ satisfies $1 + \rho \ne 0$ and uniquely recovers $x_{j^*} = (y_0 + \rho y_1) / (1 +
\rho)$. -/
theorem scaled_cauchy_single_error_moebius_inversion
    {K : ℕ} {F : Type*} [Field F] [CharP F 2] (y₀ y₁ : F) (hy : y₀ ≠ y₁)
    (x : Fin K → F) (hxy : ∀ j, y₀ ≠ x j ∧ y₁ ≠ x j) (R₀ R₁ : F) (hR₀ : R₀ ≠ 0) (hR₁ : R₁ ≠ 0)
    (C : Fin K → F) (hC : ∀ j, C j ≠ 0) (j_star : Fin K) (Δ : F) (hΔ : Δ ≠ 0) :
    let Syn₀ := (R₀ * C j_star / (y₀ + x j_star)) * Δ
    let Syn₁ := (R₁ * C j_star / (y₁ + x j_star)) * Δ
    let ρ := (Syn₁ * R₀) / (Syn₀ * R₁)
    (Syn₀ ≠ 0 ∧ Syn₁ ≠ 0) ∧
    ρ = (y₀ + x j_star) / (y₁ + x j_star) ∧
    1 + ρ ≠ 0 ∧
    (y₀ + ρ * y₁) / (1 + ρ) = x j_star ∧
    (Function.Injective x → ∀ j : Fin K, x j = (y₀ + ρ * y₁) / (1 + ρ) ↔ j = j_star) := by sorry
/-- **Unified Shifted Forney Modified Syndrome Identity (§6.2, Shifted Modified Syndrome):** Multiplying the
truncated syndrome power series $S(z) = \sum_{k < R} S_k z^k$ by the reciprocal nonzero-point erasure locator
$\Gamma(z) = \prod_{j \in I_{\mathrm{er}}, \xi_j \ne 0} (1 - \xi_j z)$ and extracting coefficient $|I_{\mathrm{er}}|
+ t$ ($|I_{\mathrm{er}}| + t < R$) annihilates all known erasures—uniformly including any zero-evaluation-point
erasure $\xi_{i_0} = 0 \in \xi(I_{\mathrm{er}})$—and evaluates to $\sum_{i \in E} v_i \Delta_i
A_{\mathrm{er}}(\xi_i) \xi_i^t$. -/
theorem shifted_forney_modified_syndrome_identity
    {ι F : Type*} [DecidableEq ι] [CommRing F] [DecidableEq F]
    (I_er E : Finset ι) (ξ v E_er Δ : ι → F) (R : ℕ) :
    let Γ : Polynomial F :=
      ∏ j ∈ I_er.filter (fun j => ξ j ≠ 0), (1 - Polynomial.C (ξ j) * Polynomial.X)
    let A_er : Polynomial F :=
      ∏ j ∈ I_er, (Polynomial.X - Polynomial.C (ξ j))
    let S_poly : Polynomial F :=
      ∑ k ∈ Finset.range R, Polynomial.C ((∑ j ∈ I_er, v j * E_er j * (ξ j) ^ k) +
          (∑ i ∈ E, v i * Δ i * (ξ i) ^ k)) * Polynomial.X ^ k
    ∀ t : ℕ, I_er.card + t < R →
      (Γ * S_poly).coeff (I_er.card + t) =
        ∑ i ∈ E, v i * Δ i * A_er.eval (ξ i) * (ξ i) ^ t := by sorry
/-- **Shifted Forney Key Equation & Padded-Reversal Forward Locator (§6.2–§6.3):** Under the bounded-distance budget
$2 |E| + |I_{\mathrm{er}}| \le R$, $\sigma(z) = \prod_{i \in E, \xi_i \ne 0} (1 - \xi_i z)$ and $\tilde{S}(z) =
\sum_{t < R - |I_{\mathrm{er}}|} \Xi_{|I_{\mathrm{er}}| + t} z^t$ satisfy $\sigma(0) = 1$, upper degree bounds
$\deg \sigma \le |E|$ and $\deg \Omega < |E|$ (i.e. $\le |E| - 1$ for $|E| > 0$), the key equation
$\sigma(z)\,\tilde{S}(z) \equiv \Omega(z) \pmod{z^{R - |I_{\mathrm{er}}|}}$, and the exact $|E|$-padded reversal
$\sum_{k=0}^{|E|} \sigma_{|E| - k} X^k = \prod_{i \in E} (X - \xi_i)$. Because the formal hypotheses permit multiple
zero evaluation points, zero weighted amplitudes, and error/erasure overlap, exact degree $|E| - 1$ and minimal
LFSR length $|E|$ are not claimed unconditionally. -/
theorem shifted_forney_key_equation_and_forward_locator
    {ι F : Type*} [DecidableEq ι] [CommRing F] [DecidableEq F]
    (I_er E : Finset ι) (ξ v E_er Δ : ι → F) (R : ℕ) (hbound : 2 * E.card + I_er.card ≤ R) :
    let Γ : Polynomial F :=
      ∏ j ∈ I_er.filter (fun j => ξ j ≠ 0), (1 - Polynomial.C (ξ j) * Polynomial.X)
    let S_poly : Polynomial F :=
      ∑ k ∈ Finset.range R, Polynomial.C ((∑ j ∈ I_er, v j * E_er j * (ξ j) ^ k) +
          (∑ i ∈ E, v i * Δ i * (ξ i) ^ k)) * Polynomial.X ^ k
    let S_tilde : Polynomial F :=
      ∑ t ∈ Finset.range (R - I_er.card), Polynomial.C ((Γ * S_poly).coeff (I_er.card + t)) * Polynomial.X ^ t
    let σ : Polynomial F :=
      ∏ i ∈ E.filter (fun i => ξ i ≠ 0), (1 - Polynomial.C (ξ i) * Polynomial.X)
    σ.eval 0 = 1 ∧
    σ.degree ≤ (E.card : WithBot ℕ) ∧
    (∃ Ω : Polynomial F, Ω.degree < (E.card : WithBot ℕ) ∧
      Polynomial.X ^ (R - I_er.card) ∣ σ * S_tilde - Ω) ∧
    ((∑ k ∈ Finset.range (E.card + 1), Polynomial.C (σ.coeff (E.card - k)) * Polynomial.X ^ k) =
      ∏ i ∈ E, (Polynomial.X - Polynomial.C (ξ i))) := by sorry
/-- **Degree-Graded Basis Zero-Tail Equivalence (§3.2, §6.4):** For any family of $T$ polynomials $B_0, \dots,
B_{T-1}$ with exact degree $\deg B_k = k$ (covering both unit-normalized and general non-unit-normalized LCH novel
basis polynomials $\{\bar{X}_k\}_{k=0}^{T-1}$ via `novelBasisPoly_degree_and_monic`) and any threshold $m \le T$, a
linear combination $\sum_{k < T} c_k B_k$ has degree strictly less than $m$ if and only if its top $T - m$
coefficients $c_m, \dots, c_{T-1}$ vanish identically. -/
theorem degreeGradedBasis_top_coeffs_zero_iff
    {T : ℕ} {F : Type*} [Field F] (B : Fin T → Polynomial F)
    (hB : ∀ k : Fin T, (B k).degree = ((k : ℕ) : WithBot ℕ)) (c : Fin T → F) (m : ℕ) (hm : m ≤ T) :
    (∑ k : Fin T, Polynomial.C (c k) * B k).degree < (m : WithBot ℕ) ↔
      ∀ k : Fin T, m ≤ (k : ℕ) → c k = 0 := by sorry
/-- **Unified High-Rate Zero-Tail Degree Theorem (Theorem 6.2, §6.4 — Zero-Spillover & Spillover):** On an additive
LCH parent domain $W = V_n$ with Block-0 subspace $B_0 = V_t \subseteq W$ ($t \le n$), disjoint parity and punctured
Block-0 subsets $I_{\mathrm{par}}, I_{\mathrm{punc}} \subseteq B_0$ ($R = |I_{\mathrm{par}}|$, covering both
Zero-Spillover $I_{\mathrm{punc}} = B_0 \setminus I_{\mathrm{par}}$ and Spillover $I_{\mathrm{punc}} = \emptyset$),
active/shortened partition $I_{\mathrm{data}} \sqcup I_{\mathrm{short}} = W \setminus (I_{\mathrm{par}} \cup
I_{\mathrm{punc}})$, and dirty supports $U_D \subseteq I_{\mathrm{data}}$, $U_P \subseteq I_{\mathrm{par}}$ of
combined size $u = |U_D| + |U_P| \le R$: letting $\Lambda_B(X) = \prod_{x \in U_D \cup U_P} (X - x) \prod_{x \in
I_{\mathrm{punc}}} (X - x)$ and letting $z(X)$ ($\deg z < |B_0|$) interpolate $\mathrm{Syn}(y)\,\Lambda_B(y)$ on $y
\in I_{\mathrm{par}}$ and $0$ on $B_0 \setminus I_{\mathrm{par}}$, we have $\deg z < u + (|B_0| - R)$ if and only if
$\mathrm{Syn}$ on the clean parities $V_P = I_{\mathrm{par}} \setminus U_P$ agrees with some error codeword
polynomial $P_{\mathrm{err}}$ ($\deg P_{\mathrm{err}} < |W| - R - |I_{\mathrm{punc}}|$) whose systematic data
support is contained in $U_D$, with shortened coordinates $I_{\mathrm{short}}$ zero. -/
theorem highRate_zero_tail_degree_iff
    {t n : ℕ} {F : Type*} [Field F] [Algebra (ZMod 2) F] [DecidableEq F] (v : ℕ → F) (htn : t ≤ n)
    (hv : LinearIndependent (ZMod 2) (fun i : Fin n => v i)) (W B₀ : Finset F)
    (hW : (↑W : Set F) = (subspaceSpan v n : Set F)) (hB₀ : (↑B₀ : Set F) = (subspaceSpan v t : Set F))
    (I_par I_punc I_data I_short U_D U_P : Finset F) (hpar_sub : I_par ⊆ B₀) (hpunc_sub : I_punc ⊆ B₀)
    (hpar_punc : Disjoint I_par I_punc) (hdata_short : Disjoint I_data I_short)
    (hpart : I_data ∪ I_short = W \ (I_par ∪ I_punc)) (hUD : U_D ⊆ I_data) (hUP : U_P ⊆ I_par)
    (hu : U_D.card + U_P.card ≤ I_par.card) (Syn : F → F) (z : Polynomial F)
    (hz_deg : z.degree < (B₀.card : WithBot ℕ)) (hz_par : ∀ y ∈ I_par, z.eval y = Syn y *
        ((∏ x ∈ U_D ∪ U_P, (Polynomial.X - Polynomial.C x)) *
          (∏ x ∈ I_punc, (Polynomial.X - Polynomial.C x))).eval y)
    (hz_gap : ∀ y ∈ B₀ \ I_par, z.eval y = 0) :
    z.degree < ((U_D.card + U_P.card + (B₀.card - I_par.card) : ℕ) : WithBot ℕ) ↔
      ∃ P_err : Polynomial F, P_err.degree < ((W.card - I_par.card - I_punc.card : ℕ) : WithBot ℕ) ∧
        (∀ x ∈ (I_data \ U_D) ∪ I_short, P_err.eval x = 0) ∧
        (∀ y ∈ I_par \ U_P, P_err.eval y = Syn y) := by sorry

/-! ## Part V: Symbolic Existence & Non-Vacuity Witnesses over `GaloisField 2 8` -/
/-- **Symbolic Existence Witness for the Artin–Schreier Tower, `PhiLCH16` & `PhiLCH32` (`GF(256)`):** Symbolic
existence witness over `F₈ = GaloisField 2 8` (`|F₈| = 256`, zero `native_decide`) for an $8$-step Cantor chain $e$,
quadratic/quartic Artin–Schreier field extensions $F_{16}$ ($|F_{16}| = 65{,}536$, $\dim_{F_8} F_{16} = 2$) and
$F_{32}$ ($|F_{32}| = 2^{32}$, $\dim_{F_{16}} F_{32} = 2$), and generators $\alpha, u, \beta, v$ simultaneously
satisfying all hypotheses and subfield-collapse conclusions of `phiLCH16_seam_and_subfield_collapse` and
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
        ∀ x ∈ subspaceSpan (phiLCH16Basis e u) n, (subspacePoly (phiLCH16Basis e u) j).eval x ∈
            Set.range (algebraMap (GaloisField 2 8) F₁₆)) ∧
      (let u₃₂ := algebraMap F₁₆ F₃₂ u
       let b₃₂ := phiLCH32Basis e u₃₂ v
       (subspacePoly b₃₂ 16).eval (u₃₂ * v) = u₃₂ ∧
       u₃₂ ∉ Set.range (algebraMap (GaloisField 2 8) F₃₂) ∧
       ∀ n, 17 ≤ n → n ≤ 24 →
         (∀ j, n - 8 ≤ j → j < n →
           ∀ x ∈ subspaceSpan b₃₂ n, (subspacePoly b₃₂ j).eval x ∈
               Set.range (algebraMap (GaloisField 2 8) F₃₂)) ∧
         (∀ j, n - 16 ≤ j → j < n - 8 →
           ∀ x ∈ subspaceSpan b₃₂ n, (subspacePoly b₃₂ j).eval x ∈
               Set.range (algebraMap F₁₆ F₃₂))) := by sorry
/-- **Symbolic Existence Witness for a Coupled `12 + 4` (`N = 16, K = 12, R = 4`) Shard-EC, Möbius, Shifted Forney &
Zero-Tail Code over `GaloisField 2 8`:** Symbolic existence witness over `GaloisField 2 8` for a single systematic
`12 + 4` affine GRS / LCH code on $W = V_4 \subset \mathrm{GF}(256)$ ($B_0 = V_2$, $|B_0| = 4 = R$,
$I_{\mathrm{data}} = W \setminus B_0$, $\xi = [x \mid y]$ with $y_0 = 0 \in B_0$) having GRS dual parity-check rows
$[H_D \mid H_P]_{t,i} = v_i \xi_i^t$, invertible $H_P$, $H_D + H_P G = 0$, and scaled-Cauchy generator entries
$G_{r,j} = R_r C_j / (y_r + x_j)$, such that one and the same single-data-error perturbation $\Delta \ne 0$ at $j^*$
simultaneously: 1. combines with two nonzero known erasures $I_{\mathrm{er}}$ (including the zero point $y_0 = 0$)
at the $2e + s = 4 = R$ boundary to yield a nonzero shifted Forney modified syndrome $\Xi_2 \ne 0$, 2. recovers
$x_{j^*} = (y_0 + \rho y_1)/(1 + \rho)$ via $O(1)$ Möbius ratio inversion from $\mathrm{Syn}_0 = G_{0,j^*}\Delta$
and $\mathrm{Syn}_1 = G_{1,j^*}\Delta$, and 3. yields a nonzero High-Rate Zero-Tail polynomial $z \ne 0$ ($\deg z <
1 = u + (|B_0| - R)$) and degree-$< 12$ error codeword polynomial $P_{\mathrm{err}}$ with $P_{\mathrm{err}}(x_{j^*})
= \Delta$ and $P_{\mathrm{err}}(y_r) = \mathrm{Syn}(y_r) = G_{r,j^*}\Delta$. -/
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
      (∀ t : Fin 4, ∀ i : Fin 16, systematicParityCheck H_D H_P t i = v_wt i * (ξ i) ^ (t : ℕ)) ∧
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
          ∏ j ∈ I_er.filter (fun j => ξ j ≠ 0), (1 - Polynomial.C (ξ j) * Polynomial.X)
         let S_poly : Polynomial (GaloisField 2 8) :=
          ∑ k ∈ Finset.range 4, Polynomial.C ((∑ j ∈ I_er, v_wt j * E_er j * (ξ j) ^ k) +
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
        (∀ p ∈ B₀, z.eval p = Syn p * (∏ q ∈ U_D, (Polynomial.X - Polynomial.C q)).eval p) ∧
        P_err.degree < (12 : WithBot ℕ) ∧
        P_err.eval (x j_star) = Δ ∧
        (∀ q ∈ I_data \ U_D, P_err.eval q = 0) ∧
        (∀ p ∈ B₀, P_err.eval p = Syn p)) := by sorry
/-! ## Part VI: Schechter–Cauchy Repair, LCH Butterflies & Alg 5, Toom-2.5, Transposed Cauchy & Solvers -/

section ExtendedFoundations
open Polynomial
/-- For $0 < R$ and the Row-0/Col-0 Normalized Cauchy matrix $C'_{r,j} = \frac{x_r(x_0 - y_j)} {x_0(x_r - y_j)}$
over any field $F$ with injective nonzero parity points $x$ disjoint from injective data points $y$, any $e$
surviving parity rows `r_surv` and $e$ erased data columns `j_lost` admit the closed-form two-sided inverse
$\mathrm{Inv}_{v,u} = \frac{\alpha_v \beta_u}{y_{j_v} - x_{r_u}}$, closed-form merged repair weights
$(\mathrm{Inv}\,C'_{r_{\mathrm{surv}},*})_{v,s} = \frac{\alpha_v \gamma_s}{y_s - y_{j_v}}$ on surviving data columns
$s$, and exact equality between two-stage `stack_syn` Schur recovery and single-pass merged repair. -/
theorem schechter_normalizedCauchy_inv_and_merged_repair
    {R K e : ℕ} {F : Type*} [Field F] (hR : 0 < R) (x : Fin R → F) (y : Fin K → F)
    (hx_inj : Function.Injective x) (hy_inj : Function.Injective y) (hxy : ∀ r j, x r ≠ y j)
    (hx_ne : ∀ r, x r ≠ 0) (r_surv : Fin e ↪ Fin R) (j_lost : Fin e ↪ Fin K) :
    let x₀ := x ⟨0, hR⟩
    let C' : Matrix (Fin R) (Fin K) F := fun r j => (x r * (x₀ - y j)) / (x₀ * (x r - y j))
    let A : Polynomial F := ∏ u : Fin e, (Polynomial.X - Polynomial.C (x (r_surv u)))
    let B : Polynomial F := ∏ v : Fin e, (Polynomial.X - Polynomial.C (y (j_lost v)))
    let α : Fin e → F := fun v =>
      A.eval (y (j_lost v)) / ((x₀ - y (j_lost v)) * B.derivative.eval (y (j_lost v)))
    let β : Fin e → F := fun u =>
      (x₀ * B.eval (x (r_surv u))) / (x (r_surv u) * A.derivative.eval (x (r_surv u)))
    let γ : Fin K → F := fun s => ((x₀ - y s) * B.eval (y s)) / A.eval (y s)
    let Inv : Matrix (Fin e) (Fin e) F := fun v u => (α v * β u) / (y (j_lost v) - x (r_surv u))
    (Inv * C'.submatrix r_surv j_lost = 1 ∧ C'.submatrix r_surv j_lost * Inv = 1) ∧
    (∀ (v : Fin e) (s : Fin K), (∀ w : Fin e, s ≠ j_lost w) →
      (∑ u : Fin e, Inv v u * C' (r_surv u) s) = (α v * γ s) / (y s - y (j_lost v))) ∧
    (∀ [DecidableEq (Fin K)] (D : Fin K → F),
      let P := C'.mulVec D; let S_surv := Finset.univ.filter (fun s : Fin K => ∀ w : Fin e, s ≠ j_lost w)
      let stack_syn : Fin e → F := fun u => P (r_surv u) - ∑ s ∈ S_surv, C' (r_surv u) s * D s
      ∀ v : Fin e, D (j_lost v) = (Inv.mulVec stack_syn) v ∧
        D (j_lost v) = (∑ u : Fin e, Inv v u * P (r_surv u)) -
          ∑ s ∈ S_surv, ((α v * γ s) / (y s - y (j_lost v))) * D s) := by sorry
/-- For $0 < R$, $0 < K$, injective nonzero parity points $x$ disjoint from injective data points $y$ with $y_0 = 0$
over a field $F$, $C'_{r,j} = \frac{x_r(x_0 - y_j)}{x_0(x_r - y_j)}$ has all-ones Row $0$ and Column $0$, invertible
$e \times e$ minors, MDS systematic check $[-C' \mid I_R]$, and nonzero GRS dual weights $v_D(j) = \frac{x_0 -
y_j}{B(y_j)}$, $v_P(r) = \frac{x_0}{x_r B'(x_r)}$ with invertible $H_P$, $H_D + H_P C' = 0$, and $[H_D \mid H_P]$
MDS. -/
theorem normalizedCauchy_row0_col0_mds_and_dual_weights
    {R K : ℕ} {F : Type*} [Field F] (hR : 0 < R) (hK : 0 < K) (x : Fin R → F) (y : Fin K → F)
    (hx_inj : Function.Injective x) (hy_inj : Function.Injective y) (hxy : ∀ r j, x r ≠ y j)
    (hx_ne : ∀ r, x r ≠ 0) (hy0 : y ⟨0, hK⟩ = 0) :
    let x₀ := x ⟨0, hR⟩
    let C' : Matrix (Fin R) (Fin K) F := fun r j => (x r * (x₀ - y j)) / (x₀ * (x r - y j))
    let B : Polynomial F := ∏ u : Fin R, (Polynomial.X - Polynomial.C (x u))
    let v_D : Fin K → F := fun j => (x₀ - y j) / B.eval (y j)
    let v_P : Fin R → F := fun r => x₀ / (x r * B.derivative.eval (x r))
    let H_D : Matrix (Fin R) (Fin K) F := fun t j => v_D j * (y j) ^ (t : ℕ)
    let H_P : Matrix (Fin R) (Fin R) F := fun t r => v_P r * (x r) ^ (t : ℕ)
    ((∀ j : Fin K, C' ⟨0, hR⟩ j = 1) ∧ (∀ r : Fin R, C' r ⟨0, hK⟩ = 1)) ∧
    (∀ (e : ℕ) (r_emb : Fin e ↪ Fin R) (j_emb : Fin e ↪ Fin K), IsUnit (C'.submatrix r_emb j_emb).det) ∧
    IsMDSParityCheck (systematicParityCheck (-C') (1 : Matrix (Fin R) (Fin R) F)) ∧
    ((∀ j, v_D j ≠ 0) ∧ (∀ r, v_P r ≠ 0) ∧ IsUnit H_P.det ∧
      H_D + H_P * C' = 0 ∧ IsMDSParityCheck (systematicParityCheck H_D H_P)) := by sorry
/-- Over any field $F$ with $H_D + H_P G = 0$, $[H_D \mid H_P]$ is MDS iff $H_P$ is invertible and every square
submatrix of $G$ is invertible; when MDS holds, shortening to `k_emb` and puncturing to `r_emb` preserves MDS and
any $e$ surviving parities together with the surviving data shards uniquely determine $e$ erased data shards; and sparse delta-RMW parity updates over $U$
equal full recomputation $P' = G D'$ and preserve $H [D' \mid P'] = 0$ (no runtime cost model is formalized). -/
theorem shortened_punctured_mds_and_schur_rmw
    {R K : ℕ} {F : Type*} [Field F] (H_D : Matrix (Fin R) (Fin K) F) (H_P : Matrix (Fin R) (Fin R) F)
    (G : Matrix (Fin R) (Fin K) F) (hsys : H_D + H_P * G = 0) :
    (IsMDSParityCheck (systematicParityCheck H_D H_P) ↔ IsUnit H_P.det ∧
      ∀ (e : ℕ) (r_emb : Fin e ↪ Fin R) (j_emb : Fin e ↪ Fin K), IsUnit (G.submatrix r_emb j_emb).det) ∧
    (IsMDSParityCheck (systematicParityCheck H_D H_P) →
      (∀ {R' K' : ℕ} (r_emb : Fin R' ↪ Fin R) (k_emb : Fin K' ↪ Fin K),
        IsMDSParityCheck (systematicParityCheck (-G.submatrix r_emb k_emb) (1 : Matrix (Fin R') (Fin R') F))) ∧
      (∀ {e : ℕ} (r_surv : Fin e ↪ Fin R) (j_lost : Fin e ↪ Fin K) (D₁ D₂ : Fin K → F),
        (∀ s : Fin K, (∀ w : Fin e, s ≠ j_lost w) → D₁ s = D₂ s) →
        (∀ u : Fin e, (G.mulVec D₁) (r_surv u) = (G.mulVec D₂) (r_surv u)) → D₁ = D₂)) ∧
    (∀ (U : Finset (Fin K)) (D D' : Fin K → F) (P : Fin R → F), P = G.mulVec D → (∀ j ∉ U, D' j = D j) →
      let P' : Fin R → F := fun r => P r + ∑ j ∈ U, G r j * (D' j - D j)
      P' = G.mulVec D' ∧ (systematicParityCheck H_D H_P).mulVec (combineVec D' P') = 0) := by sorry
/-- Over any characteristic-2 field `L`: (1) the LCH radix-2 forward/inverse butterflies form an inverse pair
$B^{-1}(w) B(w) = B(w) B^{-1}(w) = I_2$ ($\det B(w) = 1$; not an involution, e.g. $B(1)^2 \ne I_2$), while the upper
shear $U(h)$ is an involution ($U(h)^2 = I_2$, $U(h_1) U(h_2) = U(h_1 + h_2)$) satisfying
$B^{-1}(w + h) = U(h) B^{-1}(w)$; (2) hypercube stage-$j$ shears commute with stage-$j'$ shears ($j \ne j'$) and
with bit-$j$-invariant stage-$j'$ inverse butterflies; and (3) on unit-normalized stages $(m, m+1)$ with $\zeta =
s_m(v_{m+1})$ satisfying $\zeta^2 + \zeta = 1$, the Depth-1 $\mathbb{F}_4$ shear $S(\mu_0)$ is an involution
($S(\mu_0)^2 = I_4$, $S(0) = I_4$), $\det \mathrm{DFT}_{\mathbb{F}_4}(\zeta) = 1$, and $\mathrm{DFT}_{\mathbb{F}_4}(\zeta) S(\mu_0)$ evaluates $a_0 + a_1 s_m + a_2 s_{m+1} + a_3
s_m s_{m+1}$ across the 4-point quarter-coset at $\omega$. -/
theorem lch_butterflies_f4_radix4_and_deferred_shear {L : Type*} [Field L] [CharP L 2] :
    let B_fwd : L → Matrix (Fin 2) (Fin 2) L := fun w => Matrix.of fun i j =>
      if i = 0 then (if j = 0 then 1 else w) else (if j = 0 then 1 else w + 1)
    let B_inv : L → Matrix (Fin 2) (Fin 2) L := fun w => Matrix.of fun i j =>
      if i = 0 then (if j = 0 then 1 + w else w) else 1
    let U_sh : L → Matrix (Fin 2) (Fin 2) L := fun h => Matrix.of fun i j =>
      if i = 0 then (if j = 0 then 1 else h) else (if j = 0 then 0 else 1)
    (∀ w h h₁ h₂ : L, B_inv w * B_fwd w = 1 ∧ B_fwd w * B_inv w = 1 ∧ (B_fwd w).det = 1 ∧
      U_sh h₁ * U_sh h₂ = U_sh (h₁ + h₂) ∧ U_sh h * U_sh h = 1 ∧ B_inv (w + h) = U_sh h * B_inv w) ∧
    (∀ {ℓ : ℕ} (j j' : Fin ℓ) (h h' : L) (tw arr : (Fin ℓ → Bool) → L),
      let shearStage : Fin ℓ → L → ((Fin ℓ → Bool) → L) → ((Fin ℓ → Bool) → L) :=
        fun s hs f idx => if idx s then f idx else f idx + hs * f (Function.update idx s true)
      let invStage : Fin ℓ → ((Fin ℓ → Bool) → L) → ((Fin ℓ → Bool) → L) → ((Fin ℓ → Bool) → L) :=
        fun s tws f idx =>
          let lo := f (Function.update idx s false); let hi := f (Function.update idx s true)
          let w := tws (Function.update idx s false)
          if idx s then lo + hi else (1 + w) * lo + w * hi
      invStage j (fun idx => tw idx + h) arr = shearStage j h (invStage j tw arr) ∧
      (j ≠ j' → shearStage j h (shearStage j' h' arr) = shearStage j' h' (shearStage j h arr) ∧
        ((∀ idx, tw (Function.update idx j (!idx j)) = tw idx) →
          invStage j' tw (shearStage j h arr) = shearStage j h (invStage j' tw arr)))) ∧
    (∀ (v : ℕ → L) (m : ℕ) (ω a₀ a₁ a₂ a₃ : L),
      subspaceEvalConst v m = 1 → subspaceEvalConst v (m + 1) = 1 →
      ((subspacePoly v m).eval (v (m + 1))) ^ 2 + (subspacePoly v m).eval (v (m + 1)) = 1 →
      let s₀ := subspacePoly v m; let s₁ := subspacePoly v (m + 1)
      let ζ := s₀.eval (v (m + 1)); let μ₀ := s₀.eval ω; let k₂ := μ₀ ^ 2 + μ₀; let k₃ := μ₀ * k₂
      let S_mat : Matrix (Fin 4) (Fin 4) L := Matrix.of fun r c => match r.1, c.1 with
        | 0, 0 => 1 | 0, 1 => μ₀ | 0, 2 => k₂ | 0, 3 => k₃ | 1, 1 => 1 | 1, 3 => k₂
        | 2, 2 => 1 | 2, 3 => μ₀ | 3, 3 => 1 | _, _ => 0
      let DFT_F4 : Matrix (Fin 4) (Fin 4) L := Matrix.of fun r c => match r.1, c.1 with
        | 0, 0 => 1 | 1, 0 => 1 | 1, 1 => 1 | 2, 0 => 1 | 2, 1 => ζ | 2, 2 => 1 | 2, 3 => ζ
        | 3, 0 => 1 | 3, 1 => ζ ^ 2 | 3, 2 => 1 | 3, 3 => ζ ^ 2 | _, _ => 0
      let coeffVec : Fin 4 → L := fun c => match c.1 with | 0 => a₀ | 1 => a₁ | 2 => a₂ | _ => a₃
      let ptVec : Fin 4 → L := fun r => match r.1 with
        | 0 => ω | 1 => ω + v m | 2 => ω + v (m + 1) | _ => ω + v m + v (m + 1)
      let P : Polynomial L := C a₀ + C a₁ * s₀ + C a₂ * s₁ + C a₃ * (s₀ * s₁)
      S_mat * S_mat = 1 ∧ (μ₀ = 0 → S_mat = 1) ∧ DFT_F4.det = 1 ∧
      ∀ r : Fin 4, P.eval (ptVec r) = ((DFT_F4 * S_mat).mulVec coeffVec) r) := by sorry
/-- Over any characteristic-2 field `L` with $\rho_j \ne 0$ for all $j < n$ and $\delta_j := \kappa_j / \rho_j$,
$\bar{X}_k' = \sum_{j < n,\,k_j = 1} \delta_j \bar{X}_{k - 2^j}$ for all $k < 2^n$, re-indexing $(\sum_{k < 2^n} a_k
\bar{X}_k)'$ into $\sum_{k' < 2^n} (\sum_{j < n,\,k'_j = 0} \delta_j a_{k' + 2^j}) \bar{X}_{k'}$ (with $\delta_j =
1$ whenever $\rho_j = 1$ for $j < n$). -/
theorem novelBasis_zeroMul_formal_derivative
    {L : Type*} [Field L] [CharP L 2] (v : ℕ → L) (n : ℕ) (hρ : ∀ j < n, subspaceEvalConst v j ≠ 0) :
    let δ : ℕ → L := fun j => subspaceDerivConst v j / subspaceEvalConst v j
    (∀ k < 2 ^ n, (novelBasisPoly v k).derivative =
      ∑ j ∈ (Finset.range n).filter (fun j => k.testBit j), C (δ j) * novelBasisPoly v (k - 2 ^ j)) ∧
    (∀ a : ℕ → L, (∑ k ∈ Finset.range (2 ^ n), C (a k) * novelBasisPoly v k).derivative =
      ∑ k' ∈ Finset.range (2 ^ n),
        C (∑ j ∈ (Finset.range n).filter (fun j => !k'.testBit j), δ j * a (k' + 2 ^ j)) *
          novelBasisPoly v k') ∧
    ((∀ j < n, subspaceEvalConst v j = 1) → (∀ j < n, δ j = 1) ∧
      ∀ a : ℕ → L, (∑ k ∈ Finset.range (2 ^ n), C (a k) * novelBasisPoly v k).derivative =
        ∑ k' ∈ Finset.range (2 ^ n),
          C (∑ j ∈ (Finset.range n).filter (fun j => !k'.testBit j), a (k' + 2 ^ j)) *
            novelBasisPoly v k') := by sorry
/-- On $W = \gamma + V_n$ partitioned into $B = 2^{n - t}$ coset blocks ($B_0 = \gamma + V_t$, $t \le n$) over an
$\mathbb{F}_2$-independent basis $v$: (1) $\bar{X}_{q \cdot 2^t}(x + \gamma)$ is constant on each block $\gamma +
c_b + V_t$ for all $q : \mathbb{N}$ (also covering indices with an active stage $\rho_j = 0$, where $\bar{X}_{q \cdot 2^t} = 0$
under Lean's $0^{-1} = 0$) and summing $\sum_{q < B} \bar{X}_{q \cdot 2^t}(c_b) Q_q$ over $b < B$ isolates $Q_{B - 1}$; and (2) for
any $D_{\mathrm{res}}$ vanishing on $W \setminus (B_0 \cup \mathcal{E})$ ($\mathcal{E} \subseteq W$) with
$\deg(D_{\mathrm{res}} \Lambda) < |W|$, a unique degree-$< |B_0|$ polynomial $Z_0$ matches $(D_{\mathrm{res}}
\Lambda)|_{B_0}$ and recovers $D_{\mathrm{res}}$ on both $\mathcal{E} \setminus B_0$ and $\mathcal{E} \cap B_0$. -/
theorem lch_block_sum_and_zero_padding_alg5_recovery
    {t n : ℕ} {F : Type*} [Field F] [Algebra (ZMod 2) F] [DecidableEq F] (v : ℕ → F) (htn : t ≤ n)
    (hv : LinearIndependent (ZMod 2) (fun i : Fin n => v i)) (γ : F) (W B₀ : Finset F)
    (hW : ∀ x : F, x ∈ W ↔ x + γ ∈ subspaceSpan v n) (hB₀ : ∀ x : F, x ∈ B₀ ↔ x + γ ∈ subspaceSpan v t) :
    let B := 2 ^ (n - t)
    let c_off : Fin B → F := fun b => ∑ j ∈ Finset.range (n - t), if (b : ℕ).testBit j then v (t + j) else 0
    ((∀ (b : Fin B) (q : ℕ) (x : F), x + (γ + c_off b) ∈ subspaceSpan v t →
        (novelBasisPoly v (q * 2 ^ t)).eval (x + γ) = (novelBasisPoly v (q * 2 ^ t)).eval (c_off b)) ∧
      ∀ Q : Fin B → Polynomial F,
        (∑ b : Fin B, ∑ q : Fin B, C ((novelBasisPoly v ((q : ℕ) * 2 ^ t)).eval (c_off b)) * Q q) =
          Q ⟨B - 1, Nat.sub_lt (Nat.two_pow_pos (n - t)) Nat.one_pos⟩) ∧
    (∀ (D_res : Polynomial F) (E_set : Finset F), E_set ⊆ W →
      (∀ x ∈ W \ B₀, x ∉ E_set → D_res.eval x = 0) →
      let Λ : Polynomial F := ∏ e ∈ E_set, (X - C e)
      (D_res * Λ).degree < (W.card : WithBot ℕ) →
      ∃! Z₀ : Polynomial F, Z₀.degree < (B₀.card : WithBot ℕ) ∧
        (∀ y ∈ B₀, Z₀.eval y = D_res.eval y * Λ.eval y) ∧
        (∀ ω_i ∈ E_set \ B₀, (subspacePoly v t).eval (ω_i + γ) ≠ 0 ∧ Λ.derivative.eval ω_i ≠ 0 ∧
          D_res.eval ω_i = (subspaceDerivConst v t / (subspacePoly v t).eval (ω_i + γ)) *
            (Z₀.eval ω_i / Λ.derivative.eval ω_i)) ∧
        (∀ ω_i ∈ E_set ∩ B₀, Λ.derivative.eval ω_i ≠ 0 ∧
          D_res.eval ω_i = Z₀.derivative.eval ω_i / Λ.derivative.eval ω_i)) := by sorry
/-- (1) Over any characteristic-2 commutative ring `R`, $p(X) \mapsto p(X + 1)$ is an involutive ring endomorphism
swapping $X^8 + X^4 + X^3 + X^2 + 1$ (`0x11D`) and $X^8 + X^4 + X^3 + X + 1$ (`0x11B`) and preserving modular
products; and (2) over $F_8 \subset F_{32}$ with $\sum_{r=0}^7 \alpha^{2^r} = 1$, $\gamma^2 = \alpha$, $\zeta^2 +
\zeta = 1$, $u^2 + u + \alpha = 0$, and $v^2 + v + \alpha u = 0$, $U(t) = \alpha^{-1}(t^2 + t)$ satisfies $U(v) = u$
and $U(t + 1) = U(t)$, the 6 points $(0, 1, \zeta, \zeta + 1, \gamma, \gamma + 1)$ are distinct, $P_a(t) = a_0 + a_1
U(t) + (a_2 + a_3 U(t)) t$ matches the Toom-2.5 forward-evaluation formulas (5 constant multiplications for forward
evaluation of one operand), and 7 pointwise base-field products uniquely determine $P_a P_b$ of degree $\le 6$ and
its value at $v$ (total multiplication cost across evaluation, interpolation, and reconstruction is not formalized). -/
theorem pascal_shift_0x11D_0x11B_and_toom25_gf32 :
    (∀ {R : Type*} [CommRing R] [CharP R 2],
      let f_RS : Polynomial R := X ^ 8 + X ^ 4 + X ^ 3 + X ^ 2 + 1
      let f_AES : Polynomial R := X ^ 8 + X ^ 4 + X ^ 3 + X + 1
      let shift : Polynomial R → Polynomial R := fun p => p.comp (X + 1)
      (∀ p : Polynomial R, shift (shift p) = p) ∧
      (∀ p q : Polynomial R, shift (p + q) = shift p + shift q ∧ shift (p * q) = shift p * shift q) ∧
      shift f_RS = f_AES ∧ shift f_AES = f_RS ∧
      (∀ p₁ p₂ r : Polynomial R, f_RS ∣ (p₁ * p₂ - r) ↔ f_AES ∣ (shift p₁ * shift p₂ - shift r))) ∧
    (∀ {F₈ F₃₂ : Type*} [Field F₈] [CharP F₈ 2] [Field F₃₂] [Algebra F₈ F₃₂] (α γ ζ : F₈) (u₃₂ v : F₃₂),
      (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1 → γ ^ 2 = α → ζ ^ 2 + ζ = 1 →
      u₃₂ ^ 2 + u₃₂ + algebraMap F₈ F₃₂ α = 0 → v ^ 2 + v + algebraMap F₈ F₃₂ α * u₃₂ = 0 →
      let U_poly : Polynomial F₈ := C α⁻¹ * (X ^ 2 + X)
      let embedPoly : F₈ → F₈ → F₈ → F₈ → Polynomial F₈ :=
        fun a₀ a₁ a₂ a₃ => C a₀ + C a₁ * U_poly + (C a₂ + C a₃ * U_poly) * X
      let pts : Fin 6 → F₈ := fun i =>
        match i.1 with | 0 => 0 | 1 => 1 | 2 => ζ | 3 => ζ + 1 | 4 => γ | _ => γ + 1
      let toomEval : F₈ → F₈ → F₈ → F₈ → Fin 7 → F₈ := fun a₀ a₁ a₂ a₃ k =>
        let m₁ := α⁻¹ * a₁; let m₃ := α⁻¹ * a₃; let b_z := a₂ + m₃
        let e₃ := a₀ + m₁ + ζ * b_z; let e₅ := a₀ + a₁ + a₃ + γ * (m₁ + a₂ + a₃)
        match k.1 with
        | 0 => a₀ | 1 => a₀ + a₂ | 2 => a₃ | 3 => e₃ | 4 => e₃ + b_z | 5 => e₅ | _ => e₅ + a₂ + a₃ + γ * m₃
      U_poly.eval₂ (algebraMap F₈ F₃₂) v = u₃₂ ∧ U_poly.comp (X + 1) = U_poly ∧ Function.Injective pts ∧
      (∀ a₀ a₁ a₂ a₃ : F₈,
        let P_a := embedPoly a₀ a₁ a₂ a₃; let e := toomEval a₀ a₁ a₂ a₃
        P_a.degree ≤ 3 ∧ P_a.eval₂ (algebraMap F₈ F₃₂) v =
          algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ +
            (algebraMap F₈ F₃₂ a₂ + algebraMap F₈ F₃₂ a₃ * u₃₂) * v ∧
        P_a.comp (X + 1) + P_a = C a₂ + C a₃ * U_poly ∧ P_a.eval (pts 0) = e 0 ∧
        P_a.eval (pts 1) = e 1 ∧ P_a.eval (pts 2) = e 3 ∧ P_a.eval (pts 3) = e 4 ∧
        P_a.eval (pts 4) = e 5 ∧ P_a.eval (pts 5) = e 6 ∧ P_a.coeff 3 = α⁻¹ * e 2) ∧
      (∀ (a₀ a₁ a₂ a₃ b₀ b₁ b₂ b₃ : F₈) (Q : Polynomial F₈),
        let P_a := embedPoly a₀ a₁ a₂ a₃; let P_b := embedPoly b₀ b₁ b₂ b₃
        let p : Fin 7 → F₈ := fun k => toomEval a₀ a₁ a₂ a₃ k * toomEval b₀ b₁ b₂ b₃ k
        Q.degree ≤ 6 → Q.eval (pts 0) = p 0 → Q.eval (pts 1) = p 1 → Q.eval (pts 2) = p 3 →
        Q.eval (pts 3) = p 4 → Q.eval (pts 4) = p 5 → Q.eval (pts 5) = p 6 →
        Q.coeff 6 = (α⁻¹) ^ 2 * p 2 → Q = P_a * P_b ∧ Q.eval₂ (algebraMap F₈ F₃₂) v =
          P_a.eval₂ (algebraMap F₈ F₃₂) v * P_b.eval₂ (algebraMap F₈ F₃₂) v)) := by sorry
/-- Over any characteristic-2 field `F`, given $O \subseteq \Omega$ with $b \le |O|$, $(\prod_{w \in \Omega}(X -
w))' = 1$, and injective targets $x : \mathrm{Fin}\,b \to F$ disjoint from $O$: $D'(u) C_{\mathrm{comp}}(u) = 1$ on
$u \in O$, scaled-Cauchy residuals $R_u = \sum_j \frac{\mathrm{tf}_j E_j}{u + x_j}$ satisfy $P'(x_i) \ne 0$ and
$P'(x_i)\,\mathrm{tf}_i\,E_i = D(x_i) \sum_{u \in O} R_u C_{\mathrm{comp}}(u) \frac{P(u)}{u + x_i}$ without dividing
by $C_{\mathrm{comp}}(x_i)$ (determining the weighted target value $\mathrm{tf}_i E_i$; recovering $E_i$ requires
$\mathrm{tf}_i \ne 0$), and $(\eta^{(0)}_u)^2 = C_{\mathrm{comp}}(u) / P(u)$ on $O$ yields $(\sum_{u \in O}
\eta^{(0)}_u \frac{P(u)}{u + x_i})^2 = P'(x_i) / D(x_i)$. -/
theorem transposed_cauchy_recovery_and_char2_sq_norm
    {b : ℕ} {F : Type*} [Field F] [CharP F 2] [DecidableEq F] (Ω O : Finset F) (hO_sub : O ⊆ Ω)
    (hb_le : b ≤ O.card) (hΩ_unit : (∏ w ∈ Ω, (X - C w)).derivative = 1) (x : Fin b → F)
    (hx_inj : Function.Injective x) (hdisj : ∀ i : Fin b, x i ∉ O) :
    let P : Polynomial F := ∏ j : Fin b, (X - C (x j)); let D : Polynomial F := ∏ u ∈ O, (X - C u)
    let C_comp : Polynomial F := ∏ w ∈ Ω \ O, (X - C w)
    (D * C_comp = (∏ w ∈ Ω, (X - C w)) ∧ ∀ u ∈ O, D.derivative.eval u * C_comp.eval u = 1) ∧
    (∀ (tf E : Fin b → F) (R : F → F),
      (∀ u ∈ O, R u = ∑ j : Fin b, (tf j * E j) / (u + x j)) → ∀ i : Fin b,
        P.derivative.eval (x i) ≠ 0 ∧ P.derivative.eval (x i) * tf i * E i =
          D.eval (x i) * ∑ u ∈ O, R u * C_comp.eval u * (P.eval u / (u + x i))) ∧
    (∀ (η₀ : F → F), (∀ u ∈ O, (η₀ u) ^ 2 = C_comp.eval u / P.eval u) → ∀ i : Fin b,
      D.eval (x i) ≠ 0 ∧ (∑ u ∈ O, η₀ u * (P.eval u / (u + x i))) ^ 2 =
        P.derivative.eval (x i) / D.eval (x i)) := by sorry
/-- Over any field `F` and finite-dimensional $\mathbb{F}_2$-space `V`, the $S$-coset-invariant function spaces
$\mathcal{V}_S \le (V \to F)$ satisfy $\dim_F \mathcal{V}_S = 2^{\dim_{\mathbb{F}_2} V - \dim_{\mathbb{F}_2} S}$,
$\mathcal{V}_W \cap \mathcal{V}_U = \mathcal{V}_{W + U}$, $(\dim_F (\mathcal{V}_W \cap \mathcal{V}_U))\,2^{\dim W} =
(\dim_F \mathcal{V}_U)\,2^{\dim(W \cap U)}$, and $(\dim_F (\mathcal{V}_W + \mathcal{V}_U) - \dim_F
\mathcal{V}_W)\,2^{\dim W} = (\dim_F \mathcal{V}_U)\,(2^{\dim W} - 2^{\dim(W \cap U)})$. -/
theorem coupled_projection_check_overlap_ceiling
    {F V : Type*} [Field F] [AddCommGroup V] [Module (ZMod 2) V] [FiniteDimensional (ZMod 2) V]
    (W U : Submodule (ZMod 2) V) :
    let cosetInv : Submodule (ZMod 2) V → Submodule F (V → F) := fun S =>
      { carrier := {f | ∀ (x : V) (s : V), s ∈ S → f (x + s) = f x}
        add_mem' := fun hf hg x s hs => by simp [hf x s hs, hg x s hs]
        zero_mem' := fun _ _ _ => rfl
        smul_mem' := fun c f hf x s hs => by simp [hf x s hs] }
    (∀ S : Submodule (ZMod 2) V, Module.finrank F (cosetInv S) =
      2 ^ (Module.finrank (ZMod 2) V - Module.finrank (ZMod 2) S)) ∧
    cosetInv W ⊓ cosetInv U = cosetInv (W ⊔ U) ∧
    Module.finrank F ↥(cosetInv W ⊓ cosetInv U) * 2 ^ Module.finrank (ZMod 2) W =
      Module.finrank F (cosetInv U) * 2 ^ Module.finrank (ZMod 2) ↥(W ⊓ U) ∧
    (Module.finrank F ↥(cosetInv W ⊔ cosetInv U) - Module.finrank F (cosetInv W)) *
        2 ^ Module.finrank (ZMod 2) W =
      Module.finrank F (cosetInv U) *
        (2 ^ Module.finrank (ZMod 2) W - 2 ^ Module.finrank (ZMod 2) ↥(W ⊓ U)) := by sorry
/-- (1) Over any characteristic-2 field `F` and finite $\mathbb{F}_2$-module `T`, coset shifts $\tau_g$ satisfy
$\tau_g^2 = I$ and $(I + \tau_g)^2 = 0$, so any $\tau$-invariant subspace $K \le (\mathrm{Fin}\,m \times T \to F)$
has a nonzero element iff it has a nonzero $\tau$-fixed element; and (2) for any $\mathbb{F}_2$-linear $\phi : V \to
F$ on finite $T \le V$ (`T_set`), nontrivial $\ker(\phi|_T)$ annihilates all polynomial coset sums, whereas
injective $\phi|_T$ yields $L_B'(X) = \kappa_B \ne 0$ and collapses all $j < |T_{\mathrm{set}}|$ basis rows to the
single $j = |T_{\mathrm{set}}| - 1$ Vandermonde system on $L_B(\phi(c_i))$. -/
theorem binary_subspace_group_loss_rank_reduction :
    (∀ {m : ℕ} {F T : Type*} [Field F] [CharP F 2] [AddCommGroup T] [Module (ZMod 2) T] [Finite T]
        (K : Submodule F (Fin m × T → F)),
      let τ : T → (Fin m × T → F) → (Fin m × T → F) := fun g v p => v (p.1, p.2 + g)
      (∀ g : T, ∀ v ∈ K, τ g v ∈ K) →
      (∀ (g : T) (v : Fin m × T → F), τ g (τ g v) = v ∧ (v + τ g v) + τ g (v + τ g v) = 0) ∧
      ((∃ v ∈ K, v ≠ 0) ↔ (∃ v ∈ K, v ≠ 0 ∧ ∀ g : T, τ g v = v))) ∧
    (∀ {m : ℕ} {F V : Type*} [Field F] [Algebra (ZMod 2) F] [DecidableEq F]
        [AddCommGroup V] [Module (ZMod 2) V] [DecidableEq V]
        (φ : V →ₗ[ZMod 2] F) (T : Submodule (ZMod 2) V) (T_set : Finset V),
      (∀ x : V, x ∈ T_set ↔ x ∈ T) →
      ((∃ h₀ ∈ T, h₀ ≠ 0 ∧ φ h₀ = 0) →
        ∀ (c : V) (p : Polynomial F), (∑ h ∈ T_set, p.eval (φ (c + h))) = 0) ∧
      ((∀ h ∈ T, φ h = 0 → h = 0) →
        let B_set : Finset F := T_set.image φ; let L_B : Polynomial F := ∏ b ∈ B_set, (X - C b)
        let κ_B : F := L_B.derivative.eval 0
        B_set.card = T_set.card ∧ κ_B ≠ 0 ∧ L_B.derivative = C κ_B ∧
        (∀ (c : V), ∀ h ∈ T_set, L_B.eval (φ (c + h)) = L_B.eval (φ c)) ∧
        (∀ (c : V) (j : ℕ), j < T_set.card → ∀ k : ℕ,
          (∑ h ∈ T_set, (φ (c + h)) ^ j * (L_B.eval (φ (c + h))) ^ k) =
            if j = T_set.card - 1 then κ_B * (L_B.eval (φ c)) ^ k else 0) ∧
        (∀ (c : Fin m → V) (q_div : ℕ) (w : Fin m → F),
          (∀ j < T_set.card, ∀ k < q_div,
            (∑ i : Fin m, ∑ h ∈ T_set, (φ (c i + h)) ^ j * (L_B.eval (φ (c i + h))) ^ k * w i) = 0) ↔
          (∀ k < q_div, (∑ i : Fin m, (L_B.eval (φ (c i))) ^ k * w i) = 0)))) := by sorry
/-- Over any characteristic-2 field `F`: (1) weighting $m$ injective prefix parity rows $b_i$ disjoint from data
points $x_d$ (with $R_{\mathrm{wt}}(i) \ne 0$) by $(R_{\mathrm{wt}}(i) Q'(b_i))^{-1} b_i^j$ converts Cauchy
syndromes into exact power-sum moments $M_j$ ($j < m$), and for injective $x$ convolving with $A(X) = \prod_{d \in
I_{\mathrm{er}}}(X - x_d)$ annihilates $I_{\mathrm{er}}$ across $t + |I_{\mathrm{er}}| < m$; and (2) for $u \le h$
injective active roots $\xi$ with column-spanning amplitudes $c$, no degree-$L < u$ candidate solves all $t + L <
2h$ stacked Hankel equations and $\prod_s (X - \xi_s)$ is the unique monic degree-$u$ solution. -/
theorem narrow_prefix_annihilated_moments_and_hankel {F : Type*} [Field F] [CharP F 2] :
    (∀ {m K : ℕ} (b : Fin m → F) (x : Fin K → F)
        (R_wt : Fin m → F) (C_wt E_D : Fin K → F) (E_P : Fin m → F),
      Function.Injective b → (∀ (i : Fin m) (d : Fin K), b i ≠ x d) → (∀ i : Fin m, R_wt i ≠ 0) →
      let Q : Polynomial F := ∏ i : Fin m, (X - C (b i))
      let w : Fin m → F := fun i => (R_wt i * Q.derivative.eval (b i))⁻¹
      let z : Fin m → F := fun i => (∑ d : Fin K, (R_wt i * C_wt d / (b i + x d)) * E_D d) + E_P i
      let M : ℕ → F := fun j => ∑ i : Fin m, w i * (b i) ^ j * z i
      (∀ d : Fin K, Q.eval (x d) ≠ 0) ∧
      (∀ (d : Fin K) (j : ℕ), j < m →
        (∑ i : Fin m, (b i) ^ j / (Q.derivative.eval (b i) * (b i + x d))) = (x d) ^ j / Q.eval (x d)) ∧
      (∀ j : ℕ, j < m → M j = (∑ d : Fin K, (C_wt d * E_D d / Q.eval (x d)) * (x d) ^ j) +
        ∑ i : Fin m, (w i * E_P i) * (b i) ^ j) ∧
      (Function.Injective x → ∀ (I_er : Finset (Fin K)),
        let A : Polynomial F := ∏ d ∈ I_er, (X - C (x d))
        (∀ d : Fin K, d ∉ I_er → A.eval (x d) ≠ 0) ∧ (∀ i : Fin m, A.eval (b i) ≠ 0) ∧
        (∀ t : ℕ, t + I_er.card < m →
          (∑ a ∈ Finset.range (I_er.card + 1), A.coeff a * M (t + a)) =
            (∑ d ∈ Finset.univ \ I_er, (A.eval (x d) * (C_wt d * E_D d / Q.eval (x d))) * (x d) ^ t) +
            ∑ i : Fin m, (A.eval (b i) * (w i * E_P i)) * (b i) ^ t))) ∧
    (∀ {h u cols : ℕ} (ξ : Fin u → F) (c : Fin cols → Fin u → F),
      u ≤ h → Function.Injective ξ → (∀ s : Fin u, ∃ col : Fin cols, c col s ≠ 0) →
      let T_col : Fin cols → ℕ → F := fun col j => ∑ s : Fin u, c col s * (ξ s) ^ j
      let Λ_true : Polynomial F := ∏ s : Fin u, (X - C (ξ s))
      (∀ (L : ℕ), L < u → ∀ (lam : Fin L → F), ∃ (col : Fin cols) (t : ℕ),
        t + L < 2 * h ∧ T_col col (t + L) + (∑ j : Fin L, lam j * T_col col (t + j.1)) ≠ 0) ∧
      (∀ P : Polynomial F, P.Monic → P.natDegree = u →
        ((∀ (col : Fin cols) (t : ℕ), t + u < 2 * h →
          T_col col (t + u) + (∑ j : Fin u, P.coeff j.1 * T_col col (t + j.1)) = 0) ↔
          P = Λ_true))) := by sorry
/-- Under an MDS parity-check matrix $H$ with $2 |E_{\mathrm{true}}| + |I_{\mathrm{er}}| \le R$ and multi-lane error
$E_{\mathrm{comb}}$ supported on $I_{\mathrm{er}} \cup E_{\mathrm{true}}$: (1) enlarging $E_{\mathrm{hat}} \subseteq
E_{\mathrm{hat}}'$ with $|E_{\mathrm{true}}| + |E_{\mathrm{hat}}'| + |I_{\mathrm{er}}| \le R$ preserves every
already-verified lane solution $v = E_{\mathrm{comb}}(\ell)$ uniquely; and (2) on any lane $\ell^*$ where a
candidate procedure that matches $\mathrm{Syn}_{\ell^*}$ whenever a solution exists on $E_{\mathrm{hat}} \cup I_{\mathrm{er}}$
still fails verification ($H v_{\mathrm{cand}} \ne \mathrm{Syn}_{\ell^*}$, which implies no solution exists on $E_{\mathrm{hat}} \cup I_{\mathrm{er}}$),
the single-lane unknown support $E_{\mathrm{lane}}(\ell^*) \subseteq E_{\mathrm{true}}$ is
uniquely determined by $\mathrm{Syn}_{\ell^*}$ and containing at least one new index $i^* \in E_{\mathrm{true}}
\setminus E_{\mathrm{hat}}$, strictly increasing $|(E_{\mathrm{hat}} \cup E_{\mathrm{lane}}(\ell^*)) \cap
E_{\mathrm{true}}|$. -/
theorem multiLane_adversarial_fallback_step_and_prefix_retention
    {R N S : ℕ} {F : Type*} [Field F] [DecidableEq F] (H : Matrix (Fin R) (Fin N) F)
    (hMDS : IsMDSParityCheck H) (I_er E_true : Finset (Fin N))
    (hBudget : 2 * E_true.card + I_er.card ≤ R) (E_comb : Fin S → Fin N → F)
    (hSupp : ∀ (ℓ : Fin S) (i : Fin N), i ∉ I_er ∪ E_true → E_comb ℓ i = 0) :
    let Syn : Fin S → Fin R → F := fun ℓ => H.mulVec (E_comb ℓ)
    (∀ (E_hat E_hat' : Finset (Fin N)) (ℓ : Fin S) (v : Fin N → F),
      E_hat ⊆ E_hat' → E_true.card + E_hat'.card + I_er.card ≤ R →
      (∀ i : Fin N, i ∉ I_er ∪ E_hat → v i = 0) → H.mulVec v = Syn ℓ →
      (∀ i : Fin N, i ∉ I_er ∪ E_hat' → v i = 0) ∧ v = E_comb ℓ ∧
      (∀ w : Fin N → F, (∀ i : Fin N, i ∉ I_er ∪ E_hat' → w i = 0) → H.mulVec w = Syn ℓ → w = v)) ∧
    (∀ (E_hat : Finset (Fin N)) (ℓ_star : Fin S) (v_cand : Fin N → F),
      ((∃ w : Fin N → F, (∀ i : Fin N, i ∉ I_er ∪ E_hat → w i = 0) ∧ H.mulVec w = Syn ℓ_star) →
        H.mulVec v_cand = Syn ℓ_star) → H.mulVec v_cand ≠ Syn ℓ_star →
      let E_lane : Finset (Fin N) := Finset.univ.filter (fun i : Fin N => i ∉ I_er ∧ E_comb ℓ_star i ≠ 0)
      E_lane ⊆ E_true ∧ 2 * E_lane.card + I_er.card ≤ R ∧
      (∀ w : Fin N → F,
        (Finset.univ.filter (fun i : Fin N => i ∉ I_er ∧ w i ≠ 0)).card ≤ E_true.card →
        H.mulVec w = Syn ℓ_star → w = E_comb ℓ_star) ∧
      (∃ i_star ∈ E_lane, i_star ∈ E_true \ E_hat) ∧
      (E_hat ∩ E_true).card < ((E_hat ∪ E_lane) ∩ E_true).card ∧
      ((E_hat ∪ E_lane) ∩ E_true).card ≤ E_true.card) := by sorry
/-- (1) In characteristic 2, algebraic squaring coefficient identities $(g_k^2)_{2m} = (g_{k,m})^2$,
$(g_k^2)_{2m+1} = 0$, and reciprocal precision doubling $X^k \mid (h g_k - 1) \implies X^{2k} \mid (h(h g_k^2) - 1)$
(no runtime cost model is formalized); (2) over $F_{16} \subset F_{32}$ with $a^{2^m} = a$ on $F_{16}$ and $v^{2^m} = v +
1$, any $(P_0, P_1) \ne (0, 0)$ in $F_{16}[X]$ has a unique monic GCD $G$ whose roots in $F_{32}$ are the common
roots of $\Lambda_{\mathrm{ext}}(r) = P_0(r) + v P_1(r)$ and $\Lambda_{\mathrm{ext}}(r^{2^m})$ (isolating all
$F_{16}$-interior roots); and (3) over any finite field `F` of size $2^b$ ($b > 0$) with $\mathbb{F}_2$-spanning
family $c$, $\mathrm{Tr}(x) = \sum_{j < b} x^{2^j} \in \{0, 1\}$ is $\mathbb{F}_2$-linear, non-degenerate, and
separates any distinct $r_1 \ne r_2$ at some $c_k$. -/
theorem char2_frobenius_newton_and_subfield_gcd_split :
    (∀ {R : Type*} [CommRing R] [CharP R 2] (h g_k : Polynomial R) (k : ℕ),
      (∀ m : ℕ, (g_k ^ 2).coeff (2 * m) = (g_k.coeff m) ^ 2 ∧ (g_k ^ 2).coeff (2 * m + 1) = 0) ∧
      (X ^ k ∣ (h * g_k - 1) → X ^ (2 * k) ∣ (h * (h * g_k ^ 2) - 1))) ∧
    (∀ {m : ℕ} {F₁₆ F₃₂ : Type*} [Field F₁₆] [CharP F₁₆ 2] [Field F₃₂] [Algebra F₁₆ F₃₂]
        (v : F₃₂) (P₀ P₁ : Polynomial F₁₆),
      (∀ a : F₁₆, a ^ (2 ^ m) = a) → v ^ (2 ^ m) = v + 1 → (P₀ ≠ 0 ∨ P₁ ≠ 0) →
      let φ := algebraMap F₁₆ F₃₂; let Λ_ext : F₃₂ → F₃₂ := fun r => P₀.eval₂ φ r + v * P₁.eval₂ φ r
      ∃! G : Polynomial F₁₆, G.Monic ∧ G ∣ P₀ ∧ G ∣ P₁ ∧ (∀ D : Polynomial F₁₆, D ∣ P₀ → D ∣ P₁ → D ∣ G) ∧
        (∀ r : F₃₂, (G.eval₂ φ r = 0 ↔ (P₀.eval₂ φ r = 0 ∧ P₁.eval₂ φ r = 0)) ∧
          ((P₀.eval₂ φ r = 0 ∧ P₁.eval₂ φ r = 0) ↔ (Λ_ext r = 0 ∧ Λ_ext (r ^ (2 ^ m)) = 0))) ∧
        (∀ r₀ : F₁₆, Λ_ext (φ r₀) = 0 ↔ G.eval r₀ = 0)) ∧
    (∀ {b : ℕ} {F : Type*} [Field F] [Algebra (ZMod 2) F] [Fintype F] (c_basis : Fin b → F),
      0 < b → Fintype.card F = 2 ^ b → Submodule.span (ZMod 2) (Set.range c_basis) = ⊤ →
      let tr : F → F := fun x => ∑ j ∈ Finset.range b, x ^ (2 ^ j)
      (∀ x y : F, tr (x + y) = tr x + tr y ∧ (tr x = 0 ∨ tr x = 1)) ∧
      (∀ δ : F, δ ≠ 0 → ∃ z : F, tr (z * δ) = 1) ∧
      (∀ r₁ r₂ : F, r₁ ≠ r₂ → ∃ k : Fin b, tr (c_basis k * r₁) ≠ tr (c_basis k * r₂))) := by sorry

end ExtendedFoundations
end TowerLchShardEc
