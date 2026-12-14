module

public import TowerLchShardEc.SubspaceCantor
import Mathlib.LinearAlgebra.Dimension.DivisionRing
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Matrix.ToLin
import Mathlib.LinearAlgebra.Vandermonde

@[expose] public section

namespace TowerLchShardEc

open Polynomial
open scoped Matrix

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
  have hiff :
      IsMDSParityCheck H ↔
        R ≤ N ∧
        ∀ v : Fin N → F, v ≠ 0 → H.mulVec v = 0 →
          R + 1 ≤ (Finset.univ.filter (fun i => v i ≠ 0)).card := by
    constructor
    · rintro ⟨hRN, hdet⟩
      refine ⟨hRN, ?_⟩
      intro v hv_ne hHv
      by_contra hlt
      have hle : (Finset.univ.filter (fun i => v i ≠ 0)).card ≤ R := by omega
      let S := Finset.univ.filter (fun i => v i ≠ 0)
      have hRN_card : R ≤ Fintype.card (Fin N) := by simpa using hRN
      rcases Finset.exists_superset_card_eq hle hRN_card with ⟨T, hST, hTcard⟩
      let eT : Fin R ≃ T := (T.equivFin.trans (finCongr hTcard)).symm
      let e : Fin R ↪ Fin N := eT.toEmbedding.trans (Function.Embedding.subtype _)
      let w : Fin R → F := fun r => v (e r)
      have hMw : (H.submatrix id e).mulVec w = 0 := by
        ext r
        rw [Pi.zero_apply]
        have hrow : (H.mulVec v) r = 0 := congrFun hHv r
        rw [← hrow]
        simp only [Matrix.mulVec, dotProduct, Matrix.submatrix_apply, id_eq, w]
        let f_term : Fin N → F := fun i => H r i * v i
        change ∑ s : Fin R, f_term (e s) = ∑ i : Fin N, f_term i
        rw [← Finset.sum_map Finset.univ e]
        refine Finset.sum_subset (Finset.subset_univ _) ?_
        intro i _ hi_not
        dsimp [f_term]
        have hi_not_T : i ∉ T := by
          intro hiT
          apply hi_not
          rw [Finset.mem_map]
          refine ⟨eT.symm ⟨i, hiT⟩, Finset.mem_univ _, ?_⟩
          simp [e]
        have hi_not_S : i ∉ S := fun hiS => hi_not_T (hST hiS)
        have hvi0 : v i = 0 := by
          by_contra hvi
          exact hi_not_S (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hvi⟩)
        rw [hvi0, mul_zero]
      have hu : IsUnit (H.submatrix id e).det := hdet e
      have hw0 : w = 0 := by
        by_contra hw_ne
        exact hu.ne_zero (Matrix.exists_mulVec_eq_zero_iff.mp ⟨w, hw_ne, hMw⟩)
      apply hv_ne
      ext i
      by_cases hiS : i ∈ S
      · have hiT : i ∈ T := hST hiS
        let r := eT.symm ⟨i, hiT⟩
        have her : e r = i := by simp [e, r]
        rw [← her]
        exact congrFun hw0 r
      · by_contra hvi
        exact hiS (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hvi⟩)
    · rintro ⟨hRN, hwt⟩
      refine ⟨hRN, ?_⟩
      intro e
      rw [isUnit_iff_ne_zero]
      intro hdet0
      have hex_w : ∃ w : Fin R → F, w ≠ 0 ∧ (H.submatrix id e).mulVec w = 0 :=
        Matrix.exists_mulVec_eq_zero_iff.mpr hdet0
      rcases hex_w with ⟨w, hw_ne, hMw⟩
      classical
      let v : Fin N → F := fun i =>
        if h : ∃ r : Fin R, e r = i then w (Classical.choose h) else 0
      have hv_e : ∀ r : Fin R, v (e r) = w r := by
        intro r
        have hex : ∃ s : Fin R, e s = e r := ⟨r, rfl⟩
        simp only [v, hex, ↓reduceDIte]
        rw [e.injective (Classical.choose_spec hex)]
      have hv_ne : v ≠ 0 := by
        intro hv0
        apply hw_ne
        ext r
        have h0r : v (e r) = 0 := congrFun hv0 (e r)
        rw [hv_e r] at h0r
        exact h0r
      have hsupp_sub : Finset.univ.filter (fun i => v i ≠ 0) ⊆ Finset.univ.map e := by
        intro i hi
        have hvi : v i ≠ 0 := (Finset.mem_filter.mp hi).2
        by_cases hex : ∃ r : Fin R, e r = i
        · rcases hex with ⟨r, rfl⟩
          exact Finset.mem_map.mpr ⟨r, Finset.mem_univ r, rfl⟩
        · simp [v, hex] at hvi
      have hHv : H.mulVec v = 0 := by
        ext r
        rw [Pi.zero_apply]
        have hrow : ((H.submatrix id e).mulVec w) r = 0 := congrFun hMw r
        rw [← hrow]
        simp only [Matrix.mulVec, dotProduct, Matrix.submatrix_apply, id_eq]
        let f_term : Fin N → F := fun i => H r i * v i
        have hrhs : (∑ s : Fin R, H r (e s) * w s) = ∑ s : Fin R, f_term (e s) := by
          refine Finset.sum_congr rfl ?_
          intro s _
          dsimp [f_term]
          rw [hv_e s]
        rw [hrhs, ← Finset.sum_map Finset.univ e]
        symm
        refine Finset.sum_subset (Finset.subset_univ _) ?_
        intro i _ hi_not
        dsimp [f_term]
        have hno : ¬ ∃ s : Fin R, e s = i := by
          rintro ⟨s, rfl⟩
          exact hi_not (Finset.mem_map.mpr ⟨s, Finset.mem_univ s, rfl⟩)
        simp [v, hno]
      have hcard_ge := hwt v hv_ne hHv
      have hcard_le : (Finset.univ.filter (fun i => v i ≠ 0)).card ≤ R := by
        calc
          (Finset.univ.filter (fun i => v i ≠ 0)).card ≤ (Finset.univ.map e).card :=
            Finset.card_le_card hsupp_sub
          _ = R := by simp
      omega
  refine ⟨hiff, ?_⟩
  intro hRN hMDS
  have hRN1 : R + 1 ≤ N := hRN
  let f : Fin (R + 1) ↪ Fin N := ⟨Fin.castLE hRN1, Fin.castLE_injective hRN1⟩
  let L : (Fin (R + 1) → F) →ₗ[F] (Fin R → F) := Matrix.mulVecLin (H.submatrix id f)
  have hnot_inj : ¬ Function.Injective L := by
    intro hinj
    have hle := LinearMap.finrank_le_finrank_of_injective hinj
    rw [Module.finrank_fin_fun, Module.finrank_fin_fun] at hle
    omega
  have hker_ne : LinearMap.ker L ≠ ⊥ := by
    intro hbot
    exact hnot_inj (LinearMap.ker_eq_bot.mp hbot)
  rcases Submodule.exists_mem_ne_zero_of_ne_bot hker_ne with ⟨w, hw_ker, hw_ne⟩
  have hLw : (H.submatrix id f).mulVec w = 0 := LinearMap.mem_ker.mp hw_ker
  classical
  let c : Fin N → F := fun i =>
    if h : ∃ r : Fin (R + 1), f r = i then w (Classical.choose h) else 0
  have hc_f : ∀ r : Fin (R + 1), c (f r) = w r := by
    intro r
    have hex : ∃ s : Fin (R + 1), f s = f r := ⟨r, rfl⟩
    simp only [c, hex, ↓reduceDIte]
    rw [f.injective (Classical.choose_spec hex)]
  have hc_ne : c ≠ 0 := by
    intro hc0
    apply hw_ne
    ext r
    have h0r : c (f r) = 0 := congrFun hc0 (f r)
    rw [hc_f r] at h0r
    exact h0r
  have hHc : H.mulVec c = 0 := by
    ext r
    rw [Pi.zero_apply]
    have hrow : ((H.submatrix id f).mulVec w) r = 0 := congrFun hLw r
    rw [← hrow]
    simp only [Matrix.mulVec, dotProduct, Matrix.submatrix_apply, id_eq]
    let f_term : Fin N → F := fun i => H r i * c i
    have hrhs : (∑ s : Fin (R + 1), H r (f s) * w s) = ∑ s : Fin (R + 1), f_term (f s) := by
      refine Finset.sum_congr rfl ?_
      intro s _
      dsimp [f_term]
      rw [hc_f s]
    rw [hrhs, ← Finset.sum_map Finset.univ f]
    symm
    refine Finset.sum_subset (Finset.subset_univ _) ?_
    intro i _ hi_not
    dsimp [f_term]
    have hno : ¬ ∃ s : Fin (R + 1), f s = i := by
      rintro ⟨s, rfl⟩
      exact hi_not (Finset.mem_map.mpr ⟨s, Finset.mem_univ s, rfl⟩)
    simp [c, hno]
  have hsupp_sub : Finset.univ.filter (fun i => c i ≠ 0) ⊆ Finset.univ.map f := by
    intro i hi
    have hci : c i ≠ 0 := (Finset.mem_filter.mp hi).2
    by_cases hex : ∃ r : Fin (R + 1), f r = i
    · rcases hex with ⟨r, rfl⟩
      exact Finset.mem_map.mpr ⟨r, Finset.mem_univ r, rfl⟩
    · simp [c, hex] at hci
  have hcard_le : (Finset.univ.filter (fun i => c i ≠ 0)).card ≤ R + 1 := by
    calc
      (Finset.univ.filter (fun i => c i ≠ 0)).card ≤ (Finset.univ.map f).card :=
        Finset.card_le_card hsupp_sub
      _ = R + 1 := by simp
  have hcard_ge : R + 1 ≤ (Finset.univ.filter (fun i => c i ≠ 0)).card :=
    (hiff.mp hMDS).2 c hc_ne hHc
  exact ⟨c, hc_ne, hHc, le_antisymm hcard_le hcard_ge⟩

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
  classical
  by_contra hne
  let d : Fin N → F := c₁ - c₂
  have hd_ne : d ≠ 0 := sub_ne_zero.mpr hne
  have hHd : H.mulVec d = 0 := by
    dsimp [d]
    rw [Matrix.mulVec_sub, hc₁, hc₂, sub_self]
  have hwt_ge : R + 1 ≤ (Finset.univ.filter (fun i => d i ≠ 0)).card :=
    ((mdsParityCheck_minWeight_iff H).1.mp hMDS).2 d hd_ne hHd
  have hsupp_sub : Finset.univ.filter (fun i => d i ≠ 0) ⊆ (I_er ∪ E₁) ∪ E₂ := by
    intro i hi
    have hdi : d i ≠ 0 := (Finset.mem_filter.mp hi).2
    by_contra hnot
    simp only [Finset.mem_union, not_or] at hnot
    rcases hnot with ⟨⟨h1, h2⟩, h3⟩
    apply hdi
    change c₁ i - c₂ i = 0
    rw [hagree₁ i h1 h2, hagree₂ i h1 h3, sub_self]
  have hcard_le : (Finset.univ.filter (fun i => d i ≠ 0)).card ≤
      I_er.card + E₁.card + E₂.card := by
    calc
      (Finset.univ.filter (fun i => d i ≠ 0)).card ≤ ((I_er ∪ E₁) ∪ E₂).card :=
        Finset.card_le_card hsupp_sub
      _ ≤ (I_er ∪ E₁).card + E₂.card := Finset.card_union_le _ _
      _ ≤ I_er.card + E₁.card + E₂.card :=
        Nat.add_le_add_right (Finset.card_union_le _ _) _
  omega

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
  dsimp
  have hSyn : P + E_P - G.mulVec (D + E_D) = E_P - G.mulVec E_D := by
    rw [hP, Matrix.mulVec_add]
    ext r
    simp only [Pi.add_apply, Pi.sub_apply]
    ring
  refine ⟨hSyn, ?_⟩
  rw [hSyn, Matrix.mulVec_sub, Matrix.mulVec_mulVec]
  have hHPG : H_P * G = -H_D := eq_neg_of_add_eq_zero_right hsys
  rw [hHPG, Matrix.neg_mulVec, sub_neg_eq_add]
  ext r
  simp only [Pi.add_apply, Matrix.mulVec, dotProduct, systematicParityCheck, combineVec]
  rw [Fin.sum_univ_add]
  simp only [Fin.addCases_left, Fin.addCases_right]
  ring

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
  funext i ℓ
  let e_hat : Fin (K + R) → F := fun idx => E_comb_hat idx ℓ
  let e_true : Fin (K + R) → F := fun idx => E_comb_true idx ℓ
  have hcomb_eq : ∀ v : Fin (K + R) → F,
      combineVec (fun j => v (Fin.castAdd R j)) (fun r => v (Fin.natAdd K r)) = v := by
    intro v
    ext idx
    refine Fin.addCases
      (motive := fun idx => combineVec (fun j => v (Fin.castAdd R j))
        (fun r => v (Fin.natAdd K r)) idx = v idx)
      (fun j => by simp [combineVec])
      (fun r => by simp [combineVec]) idx
  have hH_hat : (systematicParityCheck H_D H_P).mulVec e_hat =
      H_P.mulVec ((fun r => E_comb_hat (Fin.natAdd K r) ℓ) -
        G.mulVec (fun j => E_comb_hat (Fin.castAdd R j) ℓ)) := by
    have hsyn := (syndrome_only_equivalence H_D H_P G hsys 0
      (fun j => E_comb_hat (Fin.castAdd R j) ℓ) 0
      (fun r => E_comb_hat (Fin.natAdd K r) ℓ) (by simp)).2
    simp only [zero_add] at hsyn
    rw [hcomb_eq e_hat] at hsyn
    exact hsyn.symm
  have hH_true : (systematicParityCheck H_D H_P).mulVec e_true =
      H_P.mulVec ((fun r => E_comb_true (Fin.natAdd K r) ℓ) -
        G.mulVec (fun j => E_comb_true (Fin.castAdd R j) ℓ)) := by
    have hsyn := (syndrome_only_equivalence H_D H_P G hsys 0
      (fun j => E_comb_true (Fin.castAdd R j) ℓ) 0
      (fun r => E_comb_true (Fin.natAdd K r) ℓ) (by simp)).2
    simp only [zero_add] at hsyn
    rw [hcomb_eq e_true] at hsyn
    exact hsyn.symm
  let d : Fin (K + R) → F := e_hat - e_true
  have hHd : (systematicParityCheck H_D H_P).mulVec d = 0 := by
    dsimp [d]
    rw [Matrix.mulVec_sub, hH_hat, hH_true, hres ℓ, sub_self]
  have hd_zero : d = 0 :=
    bounded_distance_mds_unique (systematicParityCheck H_D H_P) hMDS
      I_er E_hat E_true h_hat h_true (-e_true) d 0 hHd (Matrix.mulVec_zero _)
      (fun idx h1 h2 => by
        simp [d, e_hat, e_true, hsupp_hat idx h1 h2 ℓ])
      (fun idx h1 h2 => by
        simp [e_true, hsupp_true idx h1 h2 ℓ])
  exact sub_eq_zero.mp (congrFun hd_zero i)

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
  classical
  dsimp
  set W : Polynomial F := ∏ j : Fin (K + R), (X - C (ξ j))
  set v : Fin (K + R) → F := fun i => (g i * W.derivative.eval (ξ i))⁻¹
  set H : Matrix (Fin R) (Fin (K + R)) F := fun t i => v i * (ξ i) ^ (t : ℕ)
  let W_erase : Fin (K + R) → Polynomial F :=
    fun i => ∏ j ∈ Finset.univ.erase i, (X - C (ξ j))
  have hW_split : ∀ i : Fin (K + R), W = (X - C (ξ i)) * W_erase i := by
    intro i
    dsimp [W, W_erase]
    exact (Finset.mul_prod_erase Finset.univ (fun j => X - C (ξ j)) (Finset.mem_univ i)).symm
  have hW_deriv_eval : ∀ i : Fin (K + R), W.derivative.eval (ξ i) = (W_erase i).eval (ξ i) := by
    intro i
    conv_lhs => rw [hW_split i]
    rw [derivative_mul, derivative_sub, derivative_X, derivative_C, sub_zero, one_mul]
    simp
  have hW_erase_ne : ∀ i : Fin (K + R), (W_erase i).eval (ξ i) ≠ 0 := by
    intro i
    dsimp [W_erase]
    rw [eval_prod]
    refine Finset.prod_ne_zero_iff.mpr ?_
    intro j hj
    have hji : j ≠ i := Finset.ne_of_mem_erase hj
    simp only [eval_sub, eval_X, eval_C]
    exact sub_ne_zero.mpr (fun heq => hji (hξ heq.symm))
  have hWv_ne : ∀ i : Fin (K + R), W.derivative.eval (ξ i) ≠ 0 ∧ v i ≠ 0 := by
    intro i
    have hd : W.derivative.eval (ξ i) ≠ 0 := by
      rw [hW_deriv_eval i]
      exact hW_erase_ne i
    exact ⟨hd, inv_ne_zero (mul_ne_zero (hg i) hd)⟩
  -- MDS property via scaled Vandermonde determinant
  have hMDS : IsMDSParityCheck H := by
    refine ⟨by omega, ?_⟩
    intro e
    rw [isUnit_iff_ne_zero, ← Matrix.det_transpose]
    have hmat_eq : (H.submatrix id e)ᵀ =
        Matrix.diagonal (v ∘ e) * Matrix.vandermonde (ξ ∘ e) := by
      ext r t
      simp only [Matrix.transpose_apply, Matrix.diagonal_mul, Matrix.vandermonde_apply]
      rfl
    rw [hmat_eq, Matrix.det_mul, Matrix.det_diagonal, Matrix.det_vandermonde]
    apply mul_ne_zero
    · exact Finset.prod_ne_zero_iff.mpr (fun r _ => (hWv_ne (e r)).2)
    · refine Finset.prod_ne_zero_iff.mpr ?_
      intro r _
      refine Finset.prod_ne_zero_iff.mpr ?_
      intro s hs
      have hrs : r < s := Finset.mem_Ioi.mp hs
      have hne : e s ≠ e r := fun h => ne_of_lt hrs (e.injective h.symm)
      exact sub_ne_zero.mpr (fun h => hne (hξ h))
  -- Dual orthogonality via Lagrange interpolation on K + R distinct points
  refine ⟨hWv_ne, hMDS, ?_⟩
  intro f hf_deg
  ext t
  simp only [Pi.zero_apply, Matrix.mulVec, dotProduct, H]
  by_cases hf0 : f = 0
  · subst hf0
    simp
  · have hK_pos : 0 < K := by
      by_contra hK0
      have hK_eq : K = 0 := by omega
      rw [hK_eq] at hf_deg
      have hdeg_ge : (0 : WithBot ℕ) ≤ f.degree := Polynomial.zero_le_degree_iff.mpr hf0
      exact not_lt_of_ge hdeg_ge hf_deg
    have hR_pos : 0 < R := Fin.pos t
    have hf_nat : f.natDegree < K := (natDegree_lt_iff_degree_lt hf0).mpr hf_deg
    let Q : Polynomial F := f * X ^ (t : ℕ)
    have hQ_nat : Q.natDegree < K + R - 1 := by
      have hle : Q.natDegree ≤ f.natDegree + (X ^ (t : ℕ) : Polynomial F).natDegree :=
        natDegree_mul_le
      rw [natDegree_X_pow] at hle
      have ht_lt : (t : ℕ) < R := t.isLt
      omega
    let L_Q : Polynomial F :=
      ∑ i : Fin (K + R), C (Q.eval (ξ i) * ((W_erase i).eval (ξ i))⁻¹) * W_erase i
    have hW_erase_mon : ∀ i : Fin (K + R), (W_erase i).Monic :=
      fun i => monic_prod_of_monic _ _ (fun j _ => monic_X_sub_C (ξ j))
    have hW_erase_deg : ∀ i : Fin (K + R), (W_erase i).natDegree = K + R - 1 := by
      intro i
      dsimp [W_erase]
      rw [natDegree_prod_of_monic _ _ (fun j _ => monic_X_sub_C (ξ j))]
      simp
    have hW_erase_zero : ∀ i j : Fin (K + R), j ≠ i → (W_erase i).eval (ξ j) = 0 := by
      intro i j hji
      dsimp [W_erase]
      rw [eval_prod]
      exact Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨hji, Finset.mem_univ j⟩) (by simp)
    have hLQ_eval : ∀ j : Fin (K + R), L_Q.eval (ξ j) = Q.eval (ξ j) := by
      intro j
      dsimp [L_Q]
      rw [eval_finsetSum]
      have hterm : ∀ i : Fin (K + R),
          (C (Q.eval (ξ i) * ((W_erase i).eval (ξ i))⁻¹) * W_erase i).eval (ξ j) =
            if i = j then Q.eval (ξ j) else 0 := by
        intro i
        rw [eval_mul, eval_C]
        by_cases hij : i = j
        · subst hij
          simp only [↓reduceIte]
          rw [mul_assoc, inv_mul_cancel₀ (hW_erase_ne i), mul_one]
        · simp only [hij, ↓reduceIte]
          rw [hW_erase_zero i j (Ne.symm hij), mul_zero]
      simp_rw [hterm]
      simp
    have hLQ_deg_lt : L_Q.degree < ((K + R : ℕ) : WithBot ℕ) := by
      have hsum_lt : ∀ (S : Finset (Fin (K + R))),
          (∑ i ∈ S, C (Q.eval (ξ i) * ((W_erase i).eval (ξ i))⁻¹) * W_erase i).degree <
            ((K + R : ℕ) : WithBot ℕ) := by
        intro S
        refine Finset.induction_on S (by simp) ?_
        intro i s his ihs
        rw [Finset.sum_insert his]
        refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ ihs)
        have hlt_kr : K + R - 1 < K + R := by omega
        calc
          (C (Q.eval (ξ i) * ((W_erase i).eval (ξ i))⁻¹) * W_erase i).degree
            ≤ (C (Q.eval (ξ i) * ((W_erase i).eval (ξ i))⁻¹)).degree + (W_erase i).degree :=
              degree_mul_le _ _
          _ ≤ 0 + ((K + R - 1 : ℕ) : WithBot ℕ) :=
              add_le_add degree_C_le
                (by rw [degree_eq_natDegree (hW_erase_mon i).ne_zero, hW_erase_deg i])
          _ = ((K + R - 1 : ℕ) : WithBot ℕ) := zero_add _
          _ < ((K + R : ℕ) : WithBot ℕ) := (WithBot.coe_lt_coe (α := ℕ)).mpr hlt_kr
      exact hsum_lt Finset.univ
    have hQ_deg_lt : Q.degree < ((K + R : ℕ) : WithBot ℕ) := by
      have hQ_lt : Q.natDegree < K + R := lt_of_lt_of_le hQ_nat (Nat.sub_le _ _)
      exact lt_of_le_of_lt degree_le_natDegree (WithBot.coe_lt_coe.mpr hQ_lt)
    have hdiff_zero : L_Q - Q = 0 := by
      by_contra hne
      let S_pts : Finset F := Finset.univ.map ⟨ξ, hξ⟩
      have hS_card : S_pts.card = K + R := by simp [S_pts]
      have hroots : ∀ z ∈ S_pts, (L_Q - Q).eval z = 0 := by
        intro z hz
        rcases Finset.mem_map.mp hz with ⟨j, _, rfl⟩
        simp only [Function.Embedding.coeFn_mk]
        rw [eval_sub, hLQ_eval j, sub_self]
      have hdvd := prod_X_sub_C_dvd_of_eval_zero S_pts (L_Q - Q) hroots
      have hmon_P : (∏ z ∈ S_pts, (X - C z)).Monic :=
        monic_prod_of_monic _ _ (fun z _ => monic_X_sub_C z)
      have hdeg_P : (∏ z ∈ S_pts, (X - C z)).natDegree = K + R := by
        rw [natDegree_prod_of_monic _ _ (fun z _ => monic_X_sub_C z)]
        simp [hS_card]
      have hle_deg : K + R ≤ (L_Q - Q).natDegree := by
        rw [← hdeg_P]
        exact Polynomial.natDegree_le_of_dvd hdvd hne
      have hlt_deg : (L_Q - Q).degree < ((K + R : ℕ) : WithBot ℕ) :=
        lt_of_le_of_lt (degree_sub_le L_Q Q) (max_lt hLQ_deg_lt hQ_deg_lt)
      have hlt_nat : (L_Q - Q).natDegree < K + R :=
        (natDegree_lt_iff_degree_lt hne).mpr hlt_deg
      omega
    have hLQ_eq_Q : L_Q = Q := sub_eq_zero.mp hdiff_zero
    have hQ_top : Q.coeff (K + R - 1) = 0 := coeff_eq_zero_of_natDegree_lt hQ_nat
    have hLQ_top : L_Q.coeff (K + R - 1) =
        ∑ i : Fin (K + R), Q.eval (ξ i) * ((W_erase i).eval (ξ i))⁻¹ := by
      dsimp [L_Q]
      rw [finsetSum_coeff]
      refine Finset.sum_congr rfl ?_
      intro i _
      rw [coeff_C_mul]
      have hlc : (W_erase i).coeff (K + R - 1) = 1 := by
        rw [← hW_erase_deg i]
        exact (hW_erase_mon i).leadingCoeff
      rw [hlc, mul_one]
    have hsum0 : (∑ i : Fin (K + R), Q.eval (ξ i) * ((W_erase i).eval (ξ i))⁻¹) = 0 := by
      rw [← hLQ_top, hLQ_eq_Q, hQ_top]
    rw [← hsum0]
    refine Finset.sum_congr rfl ?_
    intro i _
    dsimp [v, Q]
    rw [hW_deriv_eval i, eval_mul, eval_pow, eval_X]
    have hg_ne : g i ≠ 0 := hg i
    have hw_ne : (W_erase i).eval (ξ i) ≠ 0 := hW_erase_ne i
    field_simp [hg_ne, hw_ne]

end TowerLchShardEc
