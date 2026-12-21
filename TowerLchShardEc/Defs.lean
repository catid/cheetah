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

namespace TowerLchShardEc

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
$\bar{X}_k(X) = \prod_{j : k_j = 1} \rho_j^{-1} s_j(X)$. Has degree $k$ when every active bit stage $j$
satisfies $\rho_j \ne 0$ (under Lean's $0^{-1} = 0$, an active stage with $\rho_j = 0$ yields the zero
polynomial). -/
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

end TowerLchShardEc
