module

public import TowerLchShardEc.SubspaceCantor
public import TowerLchShardEc.ShardEcMds
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.LinearAlgebra.Vandermonde

@[expose] public section

namespace TowerLchShardEc

open Polynomial
open scoped Matrix

/-! ## Shared Lagrange Partial-Fraction & Top-Coefficient Master Identities -/

/-- Nodal polynomial `Q(X) = ∏ (X - b_j)` and erased nodal basis `Q_i(X) = ∏_{j ≠ i} (X - b_j)`
satisfy `Q'(b_i) = Q_i(b_i) ≠ 0` for injective `b`. -/
lemma nodal_deriv_eq_prod_erase_and_ne_zero
    {m : ℕ} {F : Type*} [Field F]
    (b : Fin m → F) (hb : Function.Injective b) (i : Fin m) :
    (∏ j : Fin m, (X - C (b j))).derivative.eval (b i) =
      (∏ j ∈ Finset.univ.erase i, (X - C (b j))).eval (b i) ∧
    (∏ j ∈ Finset.univ.erase i, (X - C (b j))).eval (b i) ≠ 0 := by
  classical
  have hsplit : (∏ j : Fin m, (X - C (b j))) =
      (X - C (b i)) * ∏ j ∈ Finset.univ.erase i, (X - C (b j)) :=
    (Finset.mul_prod_erase Finset.univ (fun j => X - C (b j)) (Finset.mem_univ i)).symm
  have hderiv : (∏ j : Fin m, (X - C (b j))).derivative.eval (b i) =
      (∏ j ∈ Finset.univ.erase i, (X - C (b j))).eval (b i) := by
    rw [hsplit, derivative_mul, derivative_sub, derivative_X, derivative_C, sub_zero, one_mul]
    simp
  have hne : (∏ j ∈ Finset.univ.erase i, (X - C (b j))).eval (b i) ≠ 0 := by
    rw [eval_prod]
    refine Finset.prod_ne_zero_iff.mpr ?_
    intro j hj
    have hji : j ≠ i := Finset.ne_of_mem_erase hj
    simp only [eval_sub, eval_X, eval_C]
    exact sub_ne_zero.mpr (fun heq => hji (hb heq.symm))
  exact ⟨hderiv, hne⟩

/-- Exact Lagrange polynomial expansion on `m` distinct points `b : Fin m → F` for any `f` with
`f.degree < m`. -/
lemma lagrange_poly_eq_of_degree_lt
    {m : ℕ} {F : Type*} [Field F]
    (b : Fin m → F) (hb : Function.Injective b)
    (f : Polynomial F) (hf : f.degree < (m : WithBot ℕ)) :
    let Q : Polynomial F := ∏ j : Fin m, (X - C (b j))
    f = ∑ i : Fin m,
      C (f.eval (b i) / Q.derivative.eval (b i)) *
        ∏ j ∈ Finset.univ.erase i, (X - C (b j)) := by
  classical
  dsimp only
  set Q : Polynomial F := ∏ j : Fin m, (X - C (b j))
  let Q_erase : Fin m → Polynomial F := fun i => ∏ j ∈ Finset.univ.erase i, (X - C (b j))
  let L : Polynomial F :=
    ∑ i : Fin m, C (f.eval (b i) / Q.derivative.eval (b i)) * Q_erase i
  change f = L
  by_cases hm0 : m = 0
  · subst hm0
    have hf0 : f = 0 := by
      by_contra hne
      have hge : (0 : WithBot ℕ) ≤ f.degree := Polynomial.zero_le_degree_iff.mpr hne
      exact not_lt_of_ge hge hf
    subst hf0
    simp [L]
  · have hQ_mon : ∀ i : Fin m, (Q_erase i).Monic :=
      fun i => monic_prod_of_monic _ _ (fun j _ => monic_X_sub_C (b j))
    have hQ_deg : ∀ i : Fin m, (Q_erase i).natDegree = m - 1 := by
      intro i
      dsimp [Q_erase]
      rw [natDegree_prod_of_monic _ _ (fun j _ => monic_X_sub_C (b j))]
      simp
    have hL_eval : ∀ k : Fin m, L.eval (b k) = f.eval (b k) := by
      intro k
      dsimp [L]
      rw [eval_finsetSum]
      have hterm : ∀ i : Fin m,
          (C (f.eval (b i) / Q.derivative.eval (b i)) * Q_erase i).eval (b k) =
            if i = k then f.eval (b k) else 0 := by
        intro i
        rw [eval_mul, eval_C]
        rcases nodal_deriv_eq_prod_erase_and_ne_zero b hb i with ⟨hd, hne⟩
        by_cases hik : i = k
        · subst hik
          simp only [↓reduceIte]
          have hd' : Q.derivative.eval (b i) = (Q_erase i).eval (b i) := hd
          rw [hd', div_mul_cancel₀ _ hne]
        · simp only [hik, ↓reduceIte]
          have hz : (Q_erase i).eval (b k) = 0 := by
            dsimp [Q_erase]
            rw [eval_prod]
            exact Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨Ne.symm hik, Finset.mem_univ k⟩)
              (by simp)
          rw [hz, mul_zero]
      simp_rw [hterm]
      simp
    have hL_deg : L.degree < (m : WithBot ℕ) := by
      have hsum : ∀ S : Finset (Fin m),
          (∑ i ∈ S, C (f.eval (b i) / Q.derivative.eval (b i)) * Q_erase i).degree <
            (m : WithBot ℕ) := by
        intro S
        refine Finset.induction_on S (by simp) ?_
        intro i s his ihs
        rw [Finset.sum_insert his]
        refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ ihs)
        have hlt_m : m - 1 < m := Nat.sub_lt (Nat.pos_of_ne_zero hm0) Nat.one_pos
        calc
          (C (f.eval (b i) / Q.derivative.eval (b i)) * Q_erase i).degree
            ≤ (C (f.eval (b i) / Q.derivative.eval (b i))).degree + (Q_erase i).degree :=
              degree_mul_le _ _
          _ ≤ 0 + ((m - 1 : ℕ) : WithBot ℕ) :=
              add_le_add degree_C_le
                (by rw [degree_eq_natDegree (hQ_mon i).ne_zero, hQ_deg i])
          _ = ((m - 1 : ℕ) : WithBot ℕ) := zero_add _
          _ < (m : WithBot ℕ) := WithBot.coe_lt_coe.mpr hlt_m
      exact hsum Finset.univ
    by_contra hne_fl
    have hdiff_ne : f - L ≠ 0 := sub_ne_zero.mpr hne_fl
    let S_pts : Finset F := Finset.univ.map ⟨b, hb⟩
    have hroots : ∀ z ∈ S_pts, (f - L).eval z = 0 := by
      intro z hz
      rcases Finset.mem_map.mp hz with ⟨k, _, rfl⟩
      simp only [Function.Embedding.coeFn_mk, eval_sub, hL_eval k, sub_self]
    have hdvd := prod_X_sub_C_dvd_of_eval_zero S_pts (f - L) hroots
    have hdeg_P : (∏ z ∈ S_pts, (X - C z)).natDegree = m := by
      rw [natDegree_prod_of_monic _ _ (fun z _ => monic_X_sub_C z)]
      simp [S_pts]
    have hle : m ≤ (f - L).natDegree := by
      rw [← hdeg_P]
      exact Polynomial.natDegree_le_of_dvd hdvd hdiff_ne
    have hlt_deg : (f - L).degree < (m : WithBot ℕ) :=
      lt_of_le_of_lt (degree_sub_le f L) (max_lt hf hL_deg)
    have hlt_nat : (f - L).natDegree < m := (natDegree_lt_iff_degree_lt hdiff_ne).mpr hlt_deg
    omega

/-- Evaluating Lagrange's identity at any point `z` outside `b : Fin m → F`. -/
lemma lagrange_eval_outside
    {m : ℕ} {F : Type*} [Field F]
    (b : Fin m → F) (hb : Function.Injective b)
    (f : Polynomial F) (hf : f.degree < (m : WithBot ℕ))
    (z : F) (hz : ∀ i : Fin m, z ≠ b i) :
    let Q : Polynomial F := ∏ j : Fin m, (X - C (b j))
    f.eval z = Q.eval z * ∑ i : Fin m, f.eval (b i) / (Q.derivative.eval (b i) * (z - b i)) := by
  classical
  dsimp only
  set Q : Polynomial F := ∏ j : Fin m, (X - C (b j))
  have hfeq := lagrange_poly_eq_of_degree_lt b hb f hf
  conv_lhs => rw [hfeq]
  rw [eval_finsetSum, Finset.mul_sum]
  refine Finset.sum_congr rfl ?_
  intro i _
  rw [eval_mul, eval_C]
  have hsplit : Q.eval z = (z - b i) * (∏ j ∈ Finset.univ.erase i, (X - C (b j))).eval z := by
    have hp : Q = (X - C (b i)) * ∏ j ∈ Finset.univ.erase i, (X - C (b j)) :=
      (Finset.mul_prod_erase Finset.univ (fun j => X - C (b j)) (Finset.mem_univ i)).symm
    conv_lhs => rw [hp]
    simp
  have hne_z : z - b i ≠ 0 := sub_ne_zero.mpr (hz i)
  have hne_d : Q.derivative.eval (b i) ≠ 0 := by
    rcases nodal_deriv_eq_prod_erase_and_ne_zero b hb i with ⟨hd, hne⟩
    have hd' : Q.derivative.eval (b i) = (∏ j ∈ Finset.univ.erase i, (X - C (b j))).eval (b i) := hd
    rw [hd']; exact hne
  rw [hsplit]
  dsimp [Q] at hne_d ⊢
  field_simp [hne_z, hne_d]

/-- Reading coefficient `m - 1` of Lagrange's identity yields `∑ f(b_i) / Q'(b_i) = f.coeff (m - 1)`. -/
lemma lagrange_top_coeff_sum
    {m : ℕ} {F : Type*} [Field F]
    (b : Fin m → F) (hb : Function.Injective b)
    (f : Polynomial F) (hf : f.degree < (m : WithBot ℕ)) :
    let Q : Polynomial F := ∏ j : Fin m, (X - C (b j))
    (∑ i : Fin m, f.eval (b i) / Q.derivative.eval (b i)) = f.coeff (m - 1) := by
  classical
  dsimp only
  set Q : Polynomial F := ∏ j : Fin m, (X - C (b j))
  by_cases hm0 : m = 0
  · subst hm0
    have hf0 : f = 0 := by
      by_contra hne
      exact not_lt_of_ge (Polynomial.zero_le_degree_iff.mpr hne) hf
    subst hf0
    simp
  · have hfeq := lagrange_poly_eq_of_degree_lt b hb f hf
    conv_rhs => rw [hfeq]
    rw [finsetSum_coeff]
    refine Finset.sum_congr rfl ?_
    intro i _
    rw [coeff_C_mul]
    let Qi : Polynomial F := ∏ j ∈ Finset.univ.erase i, (X - C (b j))
    have hmon : Qi.Monic := monic_prod_of_monic _ _ (fun j _ => monic_X_sub_C (b j))
    have hdeg : Qi.natDegree = m - 1 := by
      dsimp [Qi]
      rw [natDegree_prod_of_monic _ _ (fun j _ => monic_X_sub_C (b j))]
      simp
    have hlc : Qi.coeff (m - 1) = 1 := by
      rw [← hdeg]; exact hmon.leadingCoeff
    have hQi_eq : (∏ j ∈ Finset.univ.erase i, (X - C (b j))).coeff (m - 1) = 1 := hlc
    rw [hQi_eq, mul_one]

/-! ## Systematic MDS Minor Equivalence -/

private lemma fin_castAdd_injective (K R : ℕ) :
    Function.Injective (Fin.castAdd R : Fin K → Fin (K + R)) := by
  intro a b h
  exact Fin.ext (by simpa using congrArg Fin.val h)

private lemma fin_natAdd_injective (K R : ℕ) :
    Function.Injective (Fin.natAdd K : Fin R → Fin (K + R)) := by
  intro a b h
  have hv := congrArg Fin.val h
  simp only [Fin.val_natAdd] at hv
  exact Fin.ext (by omega)

private lemma fin_castAdd_ne_natAdd {K R : ℕ} (j : Fin K) (p : Fin R) :
    Fin.castAdd R j ≠ Fin.natAdd K p := by
  intro h
  have hv := congrArg Fin.val h
  simp only [Fin.val_castAdd, Fin.val_natAdd] at hv
  have hj := j.isLt
  omega

private lemma isUnit_det_iff_mulVec_inj
    {n : ℕ} {F : Type*} [Field F] [DecidableEq (Fin n)] (M : Matrix (Fin n) (Fin n) F) :
    IsUnit M.det ↔ ∀ v : Fin n → F, M.mulVec v = 0 → v = 0 := by
  rw [isUnit_iff_ne_zero]
  constructor
  · intro hdet v hv
    by_contra hv_ne
    exact hdet (Matrix.exists_mulVec_eq_zero_iff.mp ⟨v, hv_ne, hv⟩)
  · intro hinj hdet0
    rcases Matrix.exists_mulVec_eq_zero_iff.mpr hdet0 with ⟨v, hv_ne, hv0⟩
    exact hv_ne (hinj v hv0)

/-- Core Schur equivalence: for `H_D + H_P * G = 0`, `[H_D | H_P]` is MDS iff `H_P` is invertible
and every square submatrix of `G` is invertible. -/
lemma systematic_mds_iff_all_square_minors
    {R K : ℕ} {F : Type*} [Field F]
    (H_D : Matrix (Fin R) (Fin K) F) (H_P : Matrix (Fin R) (Fin R) F)
    (G : Matrix (Fin R) (Fin K) F) (hsys : H_D + H_P * G = 0) :
    IsMDSParityCheck (systematicParityCheck H_D H_P) ↔
      IsUnit H_P.det ∧
      ∀ (e : ℕ) (r_emb : Fin e ↪ Fin R) (j_emb : Fin e ↪ Fin K),
        IsUnit (G.submatrix r_emb j_emb).det := by
  classical
  have hHD : H_D = -(H_P * G) := eq_neg_of_add_eq_zero_left hsys
  constructor
  · intro ⟨_, hminors⟩
    have hHP_unit : IsUnit H_P.det := by
      let embP : Fin R ↪ Fin (K + R) := ⟨Fin.natAdd K, fin_natAdd_injective K R⟩
      have hsub : (systematicParityCheck H_D H_P).submatrix id embP = H_P := by
        ext r p
        change Fin.addCases (fun j => H_D r j) (fun p' => H_P r p') (Fin.natAdd K p) = H_P r p
        simp
      rw [← hsub]
      exact hminors embP
    refine ⟨hHP_unit, ?_⟩
    intro e r_emb j_emb
    rw [isUnit_det_iff_mulVec_inj]
    intro u hu
    let S_er : Finset (Fin R) := Finset.univ.map r_emb
    have hSer_card : S_er.card = e := by simp [S_er]
    have he_le : e ≤ R := by
      rw [← hSer_card]
      exact le_trans (Finset.card_le_univ S_er) (by simp)
    let S_surv : Finset (Fin R) := Finset.univ \ S_er
    have hSsurv_card : S_surv.card = R - e := by
      dsimp [S_surv]
      rw [Finset.card_sdiff, Finset.inter_univ, Finset.card_univ, Fintype.card_fin, hSer_card]
    let eq_surv : Fin (R - e) ≃ S_surv :=
      (Fintype.equivFinOfCardEq (by rw [Fintype.card_coe, hSsurv_card])).symm
    have hsum_eq : e + (R - e) = R := Nat.add_sub_of_le he_le
    let col_fn : Fin (e + (R - e)) → Fin (K + R) :=
      Fin.addCases (fun a => Fin.castAdd R (j_emb a))
        (fun b => Fin.natAdd K (eq_surv b).1)
    have hcol_inj : Function.Injective col_fn := by
      intro i₁ i₂ h
      induction i₁ using Fin.addCases with
      | left a₁ =>
        induction i₂ using Fin.addCases with
        | left a₂ =>
          simp only [col_fn, Fin.addCases_left] at h
          exact congrArg (Fin.castAdd (R - e)) (j_emb.injective (fin_castAdd_injective K R h))
        | right b₂ =>
          simp only [col_fn, Fin.addCases_left, Fin.addCases_right] at h
          exact False.elim (fin_castAdd_ne_natAdd (j_emb a₁) (eq_surv b₂).1 h)
      | right b₁ =>
        induction i₂ using Fin.addCases with
        | left a₂ =>
          simp only [col_fn, Fin.addCases_left, Fin.addCases_right] at h
          exact False.elim (fin_castAdd_ne_natAdd (j_emb a₂) (eq_surv b₁).1 h.symm)
        | right b₂ =>
          simp only [col_fn, Fin.addCases_right] at h
          have h1 : (eq_surv b₁).1 = (eq_surv b₂).1 := fin_natAdd_injective K R h
          have h2 : b₁ = b₂ := eq_surv.injective (Subtype.ext h1)
          exact congrArg (Fin.natAdd e) h2
    let emb : Fin R ↪ Fin (K + R) :=
      ⟨fun r => col_fn (Fin.cast hsum_eq.symm r),
       fun _ _ h => Fin.cast_injective _ (hcol_inj h)⟩
    have hinj_emb := (isUnit_det_iff_mulVec_inj _).mp (hminors emb)
    let Gu : Fin R → F := fun r => ∑ a : Fin e, G r (j_emb a) * u a
    have hGu_zero_of_mem : ∀ r ∈ S_er, Gu r = 0 := by
      intro r hr
      rcases Finset.mem_map.mp hr with ⟨a, _, rfl⟩
      have := congrFun hu a
      simpa [Matrix.mulVec, dotProduct, Gu] using this
    let w_sum : Fin (e + (R - e)) → F :=
      Fin.addCases u (fun b => Gu (eq_surv b).1)
    let w : Fin R → F := fun r => w_sum (Fin.cast hsum_eq.symm r)
    have hw_ker : ((systematicParityCheck H_D H_P).submatrix id emb).mulVec w = 0 := by
      ext r
      simp only [Pi.zero_apply, Matrix.mulVec, dotProduct, Matrix.submatrix_apply, id_eq]
      have hreindex : (∑ k : Fin R, systematicParityCheck H_D H_P r (emb k) * w k) =
          ∑ k : Fin (e + (R - e)), systematicParityCheck H_D H_P r (col_fn k) * w_sum k :=
        Fintype.sum_equiv (finCongr hsum_eq.symm) _ _ (fun _ => rfl)
      rw [hreindex, Fin.sum_univ_add]
      simp only [col_fn, w_sum, Fin.addCases_left, Fin.addCases_right,
        systematicParityCheck, hHD, Matrix.neg_apply, neg_mul, Finset.sum_neg_distrib]
      have h1 : (∑ a : Fin e, (H_P * G) r (j_emb a) * u a) =
          ∑ p : Fin R, H_P r p * Gu p := by
        simp only [Matrix.mul_apply, Gu, Finset.sum_mul, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun a _ => by ring))
      have h2 : (∑ b : Fin (R - e), H_P r (eq_surv b).1 * Gu (eq_surv b).1) =
          ∑ p : Fin R, H_P r p * Gu p := by
        have hsub_sum : (∑ b : Fin (R - e), H_P r (eq_surv b).1 * Gu (eq_surv b).1) =
            ∑ p ∈ S_surv, H_P r p * Gu p := by
          rw [← Finset.sum_coe_sort S_surv]
          exact Fintype.sum_equiv eq_surv _ _ (fun _ => rfl)
        rw [hsub_sum]
        refine Finset.sum_subset (Finset.subset_univ S_surv) ?_
        intro p _ hp_not
        have hp_er : p ∈ S_er := by
          by_contra hnot
          exact hp_not (Finset.mem_sdiff.mpr ⟨Finset.mem_univ p, hnot⟩)
        rw [hGu_zero_of_mem p hp_er, mul_zero]
      rw [h1, h2, neg_add_cancel]
    have hw0 := hinj_emb w hw_ker
    ext a
    have ha := congrFun hw0 (Fin.cast hsum_eq (Fin.castAdd (R - e) a))
    simpa [w, w_sum] using ha
  · rintro ⟨hHP_unit, hG_minors⟩
    refine ⟨by omega, ?_⟩
    intro emb
    rw [isUnit_det_iff_mulVec_inj]
    intro v hv
    let S_all : Finset (Fin (K + R)) := Finset.univ.map emb
    let c : Fin (K + R) → F := fun i => ∑ k : Fin R, if emb k = i then v k else 0
    have hc_emb : ∀ k : Fin R, c (emb k) = v k := by
      intro k
      dsimp [c]
      have hite : ∀ k' : Fin R, (if emb k' = emb k then v k' else 0) =
          if k' = k then v k' else 0 := by
        intro k'
        by_cases h : k' = k
        · subst h; simp
        · have hne : emb k' ≠ emb k := fun heq => h (emb.injective heq)
          simp [h, hne]
      simp_rw [hite]
      simp
    have hc_not_mem : ∀ i ∉ S_all, c i = 0 := by
      intro i hi
      dsimp [c]
      refine Finset.sum_eq_zero ?_
      intro k _
      have hne : emb k ≠ i := fun heq => hi (Finset.mem_map.mpr ⟨k, Finset.mem_univ k, heq⟩)
      simp [hne]
    have hc_ker : (systematicParityCheck H_D H_P).mulVec c = 0 := by
      ext r
      simp only [Pi.zero_apply, Matrix.mulVec, dotProduct, c, Finset.mul_sum]
      rw [Finset.sum_comm]
      have hsum_k : (∑ k : Fin R, ∑ i : Fin (K + R),
          systematicParityCheck H_D H_P r i * (if emb k = i then v k else 0)) =
          ∑ k : Fin R, systematicParityCheck H_D H_P r (emb k) * v k := by
        refine Finset.sum_congr rfl ?_
        intro k _
        have hite : ∀ i : Fin (K + R),
            systematicParityCheck H_D H_P r i * (if emb k = i then v k else 0) =
              if i = emb k then systematicParityCheck H_D H_P r (emb k) * v k else 0 := by
          intro i
          by_cases h : emb k = i
          · subst h; simp
          · have h' : i ≠ emb k := Ne.symm h
            simp [h, h']
        simp_rw [hite]
        simp
      rw [hsum_k]
      have hv_r := congrFun hv r
      simpa [Matrix.mulVec, dotProduct] using hv_r
    let c_D : Fin K → F := fun j => c (Fin.castAdd R j)
    let c_P : Fin R → F := fun p => c (Fin.natAdd K p)
    have hc_split : H_P.mulVec (c_P - G.mulVec c_D) = 0 := by
      ext r
      have hr := congrFun hc_ker r
      simp only [Pi.zero_apply, Matrix.mulVec, dotProduct] at hr ⊢
      rw [Fin.sum_univ_add] at hr
      simp only [systematicParityCheck, Fin.addCases_left, Fin.addCases_right,
        hHD, Matrix.neg_apply, neg_mul, Finset.sum_neg_distrib] at hr
      have hPG : (∑ j : Fin K, (H_P * G) r j * c_D j) =
          ∑ p : Fin R, H_P r p * (G.mulVec c_D p) := by
        simp only [Matrix.mul_apply, Matrix.mulVec, dotProduct, Finset.sum_mul, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun j _ => by ring))
      change (∑ p : Fin R, H_P r p * (c_P p - G.mulVec c_D p)) = 0
      have hsub_dist : (∑ p : Fin R, H_P r p * (c_P p - G.mulVec c_D p)) =
          (∑ p : Fin R, H_P r p * c_P p) - (∑ p : Fin R, H_P r p * (G.mulVec c_D p)) := by
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl (fun p _ => by ring)
      rw [hsub_dist, ← hPG]
      have hr' : -(∑ j : Fin K, (H_P * G) r j * c_D j) + (∑ p : Fin R, H_P r p * c_P p) = 0 := hr
      rw [neg_add_eq_zero.mp hr', sub_self]
    have hcP_eq : c_P = G.mulVec c_D :=
      sub_eq_zero.mp ((isUnit_det_iff_mulVec_inj H_P).mp hHP_unit _ hc_split)
    let D_sel : Finset (Fin K) := Finset.univ.filter (fun j => Fin.castAdd R j ∈ S_all)
    let P_sel : Finset (Fin R) := Finset.univ.filter (fun p => Fin.natAdd K p ∈ S_all)
    let P_er : Finset (Fin R) := Finset.univ \ P_sel
    have hS_part : S_all.card = D_sel.card + P_sel.card := by
      let S_D : Finset (Fin (K + R)) := D_sel.map ⟨Fin.castAdd R, fin_castAdd_injective K R⟩
      let S_P : Finset (Fin (K + R)) := P_sel.map ⟨Fin.natAdd K, fin_natAdd_injective K R⟩
      have hdisj : Disjoint S_D S_P := by
        refine Finset.disjoint_left.mpr ?_
        intro i hiD hiP
        rcases Finset.mem_map.mp hiD with ⟨j, _, rfl⟩
        rcases Finset.mem_map.mp hiP with ⟨p, _, heq⟩
        exact fin_castAdd_ne_natAdd j p heq.symm
      have hunion : S_all = S_D ∪ S_P := by
        ext i
        simp only [Finset.mem_union, S_D, S_P, D_sel, P_sel, Finset.mem_map,
          Finset.mem_filter, Finset.mem_univ, true_and, Function.Embedding.coeFn_mk]
        constructor
        · intro hi
          induction i using Fin.addCases with
          | left j => left; exact ⟨j, hi, rfl⟩
          | right p => right; exact ⟨p, hi, rfl⟩
        · rintro (⟨j, hj, rfl⟩ | ⟨p, hp, rfl⟩) <;> assumption
      rw [hunion, Finset.card_union_of_disjoint hdisj, Finset.card_map, Finset.card_map]
    have hS_card : S_all.card = R := by simp [S_all]
    have hPsel_le : P_sel.card ≤ R := le_trans (Finset.card_le_univ P_sel) (by simp)
    have hPer_card : P_er.card = D_sel.card := by
      have h1 : P_er.card = R - P_sel.card := by
        dsimp [P_er]
        rw [Finset.card_sdiff, Finset.inter_univ, Finset.card_univ, Fintype.card_fin]
      omega
    let e := D_sel.card
    let eq_D : Fin e ≃ D_sel := (Fintype.equivFinOfCardEq (by rw [Fintype.card_coe])).symm
    let eq_P : Fin e ≃ P_er :=
      (Fintype.equivFinOfCardEq (by rw [Fintype.card_coe, hPer_card])).symm
    let j_emb : Fin e ↪ Fin K := ⟨fun a => (eq_D a).1, fun _ _ h => eq_D.injective (Subtype.ext h)⟩
    let r_emb : Fin e ↪ Fin R := ⟨fun a => (eq_P a).1, fun _ _ h => eq_P.injective (Subtype.ext h)⟩
    have hcD_out : ∀ j ∉ D_sel, c_D j = 0 := by
      intro j hj
      have hnot : Fin.castAdd R j ∉ S_all := fun hm => hj (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hm⟩)
      exact hc_not_mem _ hnot
    have hcP_er : ∀ p ∈ P_er, c_P p = 0 := by
      intro p hp
      have hp_not_sel : p ∉ P_sel := (Finset.mem_sdiff.mp hp).2
      have hnot : Fin.natAdd K p ∉ S_all := fun hm =>
        hp_not_sel (Finset.mem_filter.mpr ⟨Finset.mem_univ p, hm⟩)
      exact hc_not_mem _ hnot
    have hsub_zero : (G.submatrix r_emb j_emb).mulVec (fun a => c_D (j_emb a)) = 0 := by
      ext a
      have hp0 : c_P (r_emb a) = 0 := hcP_er (r_emb a) (eq_P a).2
      rw [hcP_eq] at hp0
      simp only [Matrix.mulVec, dotProduct] at hp0 ⊢
      simp only [Matrix.submatrix_apply, Pi.zero_apply]
      have hsum_eq_D : (∑ b : Fin e, G (r_emb a) (j_emb b) * c_D (j_emb b)) =
          ∑ j : Fin K, G (r_emb a) j * c_D j := by
        have hcoe : (∑ b : Fin e, G (r_emb a) (j_emb b) * c_D (j_emb b)) =
            ∑ j ∈ D_sel, G (r_emb a) j * c_D j := by
          rw [← Finset.sum_coe_sort D_sel]
          exact Fintype.sum_equiv eq_D _ _ (fun _ => rfl)
        rw [hcoe]
        refine Finset.sum_subset (Finset.subset_univ D_sel) ?_
        intro j _ hj_not
        rw [hcD_out j hj_not, mul_zero]
      rw [hsum_eq_D, hp0]
    have hcD_emb_zero :=
      (isUnit_det_iff_mulVec_inj _).mp (hG_minors e r_emb j_emb) _ hsub_zero
    have hcD_zero : c_D = 0 := by
      ext j
      by_cases hj : j ∈ D_sel
      · let a := eq_D.symm ⟨j, hj⟩
        have hja : j_emb a = j := by
          dsimp [j_emb, a]
          exact congrArg Subtype.val (eq_D.apply_symm_apply ⟨j, hj⟩)
        have ha0 := congrFun hcD_emb_zero a
        simpa [hja] using ha0
      · exact hcD_out j hj
    have hcP_zero : c_P = 0 := by rw [hcP_eq, hcD_zero, Matrix.mulVec_zero]
    have hc_zero : ∀ i : Fin (K + R), c i = 0 := by
      intro i
      induction i using Fin.addCases with
      | left j => exact congrFun hcD_zero j
      | right p => exact congrFun hcP_zero p
    ext k
    rw [← hc_emb k, hc_zero (emb k)]
    rfl

/-! ## Group A Advertised Theorems -/

/-- **Theorem 1.1 (`Ch. 1 §1.3, Ch. 1b §1`, `regime0_direct.cpp`): Schechter–Cauchy $O(e^2)$
Closed-Form Submatrix Inverse, $O(e K)$ Merged Repair & `stack_syn` Schur Recovery:**
For the Row-0/Col-0 Normalized Cauchy matrix $C'_{r,j} = \frac{x_r (x_0 - y_j)}{x_0 (x_r - y_j)}$
over any field $F$ (with pairwise-distinct nonzero parity points $x_r$ disjoint from
pairwise-distinct data points $y_j$), any $e$ surviving parity indices $r_{\mathrm{surv}}$ and $e$
erased data indices $j_{\mathrm{lost}}$ have exact closed-form two-sided $e \times e$ inverse
$\mathrm{Inv}_{v,u} = \frac{\alpha_v \beta_u}{y_{j_v} - x_{r_u}}$, exact $O(e K)$ merged repair
entries $(\mathrm{Inv} \cdot C'_{r_{\mathrm{surv}}, *})_{v, s} = \frac{\alpha_v \gamma_s}{y_s -
y_{j_v}}$ on every surviving data column $s \notin \mathrm{range}(j_{\mathrm{lost}})$, and bit-exact
equivalence between two-stage `stack_syn` Schur syndrome recovery and single-pass merged repair. -/
theorem schechter_normalizedCauchy_inv_and_merged_repair
    {R K e : ℕ} {F : Type*} [Field F] (hR : 0 < R)
    (x : Fin R → F) (y : Fin K → F)
    (hx_inj : Function.Injective x) (hy_inj : Function.Injective y)
    (hxy : ∀ r j, x r ≠ y j) (hx_ne : ∀ r, x r ≠ 0)
    (r_surv : Fin e ↪ Fin R) (j_lost : Fin e ↪ Fin K) :
    let x₀ := x ⟨0, hR⟩
    let C' : Matrix (Fin R) (Fin K) F := fun r j => (x r * (x₀ - y j)) / (x₀ * (x r - y j))
    let A : Polynomial F := ∏ u : Fin e, (Polynomial.X - Polynomial.C (x (r_surv u)))
    let B : Polynomial F := ∏ v : Fin e, (Polynomial.X - Polynomial.C (y (j_lost v)))
    let α : Fin e → F := fun v =>
      A.eval (y (j_lost v)) / ((x₀ - y (j_lost v)) * B.derivative.eval (y (j_lost v)))
    let β : Fin e → F := fun u =>
      (x₀ * B.eval (x (r_surv u))) / (x (r_surv u) * A.derivative.eval (x (r_surv u)))
    let γ : Fin K → F := fun s => ((x₀ - y s) * B.eval (y s)) / A.eval (y s)
    let Inv : Matrix (Fin e) (Fin e) F := fun v u =>
      (α v * β u) / (y (j_lost v) - x (r_surv u))
    (Inv * C'.submatrix r_surv j_lost = 1 ∧ C'.submatrix r_surv j_lost * Inv = 1) ∧
    (∀ (v : Fin e) (s : Fin K), (∀ w : Fin e, s ≠ j_lost w) →
      (∑ u : Fin e, Inv v u * C' (r_surv u) s) = (α v * γ s) / (y s - y (j_lost v))) ∧
    (∀ [DecidableEq (Fin K)] (D : Fin K → F),
      let P := C'.mulVec D
      let S_surv := Finset.univ.filter (fun s : Fin K => ∀ w : Fin e, s ≠ j_lost w)
      let stack_syn : Fin e → F := fun u =>
        P (r_surv u) - ∑ s ∈ S_surv, C' (r_surv u) s * D s
      ∀ v : Fin e,
        D (j_lost v) = (Inv.mulVec stack_syn) v ∧
        D (j_lost v) = (∑ u : Fin e, Inv v u * P (r_surv u)) -
          ∑ s ∈ S_surv, ((α v * γ s) / (y s - y (j_lost v))) * D s) := by
  classical
  dsimp only
  set x₀ := x ⟨0, hR⟩
  set C' : Matrix (Fin R) (Fin K) F := fun r j => (x r * (x₀ - y j)) / (x₀ * (x r - y j))
  let xr : Fin e → F := fun u => x (r_surv u)
  let yj : Fin e → F := fun v => y (j_lost v)
  have hxr_inj : Function.Injective xr := hx_inj.comp r_surv.injective
  have hyj_inj : Function.Injective yj := hy_inj.comp j_lost.injective
  set A : Polynomial F := ∏ u : Fin e, (X - C (xr u))
  set B : Polynomial F := ∏ v : Fin e, (X - C (yj v))
  set α : Fin e → F := fun v =>
    A.eval (yj v) / ((x₀ - yj v) * B.derivative.eval (yj v))
  set β : Fin e → F := fun u =>
    (x₀ * B.eval (xr u)) / (xr u * A.derivative.eval (xr u))
  set γ : Fin K → F := fun s => ((x₀ - y s) * B.eval (y s)) / A.eval (y s)
  set Inv : Matrix (Fin e) (Fin e) F := fun v u => (α v * β u) / (yj v - xr u)
  let B_erase : Fin e → Polynomial F := fun w => ∏ v ∈ Finset.univ.erase w, (X - C (yj v))
  have hB_split : ∀ w : Fin e, B = (X - C (yj w)) * B_erase w :=
    fun w => (Finset.mul_prod_erase Finset.univ (fun v => X - C (yj v)) (Finset.mem_univ w)).symm
  have hBer_deg : ∀ w : Fin e, (B_erase w).degree < (e : WithBot ℕ) := by
    intro w
    have hmon : (B_erase w).Monic := monic_prod_of_monic _ _ (fun v _ => monic_X_sub_C (yj v))
    have hdeg : (B_erase w).natDegree = e - 1 := by
      dsimp [B_erase]
      rw [natDegree_prod_of_monic _ _ (fun v _ => monic_X_sub_C (yj v))]
      simp
    have he_pos : 0 < e := Fin.pos w
    rw [degree_eq_natDegree hmon.ne_zero, hdeg]
    exact WithBot.coe_lt_coe.mpr (Nat.sub_lt he_pos Nat.one_pos)
  have hA_ne_y : ∀ j : Fin K, A.eval (y j) ≠ 0 := by
    intro j
    dsimp [A]
    rw [eval_prod]
    refine Finset.prod_ne_zero_iff.mpr ?_
    intro u _
    simp only [eval_sub, eval_X, eval_C]
    exact sub_ne_zero.mpr (Ne.symm (hxy (r_surv u) j))
  have hLeft : Inv * C'.submatrix r_surv j_lost = 1 := by
    ext v w
    simp only [Matrix.mul_apply, Matrix.submatrix_apply, Matrix.one_apply]
    have hlag := lagrange_eval_outside xr hxr_inj (B_erase w) (hBer_deg w) (yj v)
      (fun u => Ne.symm (hxy (r_surv u) (j_lost v)))
    dsimp only at hlag
    rcases nodal_deriv_eq_prod_erase_and_ne_zero yj hyj_inj v with ⟨hBdv, hBenv⟩
    have hBdv' : B.derivative.eval (yj v) = (B_erase v).eval (yj v) := hBdv
    have hBdv_ne : B.derivative.eval (yj v) ≠ 0 := by rw [hBdv']; exact hBenv
    have hx0_ne : x₀ ≠ 0 := hx_ne ⟨0, hR⟩
    have hx0_yv : x₀ - yj v ≠ 0 := sub_ne_zero.mpr (hxy ⟨0, hR⟩ (j_lost v))
    have hterm_eq : ∀ u : Fin e,
        Inv v u * C' (r_surv u) (j_lost w) =
          ((x₀ - yj w) / ((x₀ - yj v) * B.derivative.eval (yj v))) *
            (A.eval (yj v) * ((B_erase w).eval (xr u) /
              (A.derivative.eval (xr u) * (yj v - xr u)))) := by
      intro u
      have hB_u : B.eval (xr u) = (xr u - yj w) * (B_erase w).eval (xr u) := by
        conv_lhs => rw [hB_split w]
        simp
      have hxr_ne : xr u ≠ 0 := hx_ne (r_surv u)
      have hAd_ne : A.derivative.eval (xr u) ≠ 0 := by
        rcases nodal_deriv_eq_prod_erase_and_ne_zero xr hxr_inj u with ⟨hd, hne⟩
        have hd' : A.derivative.eval (xr u) =
            (∏ u' ∈ Finset.univ.erase u, (X - C (xr u'))).eval (xr u) := hd
        rw [hd']; exact hne
      have hdiff_vu : yj v - xr u ≠ 0 := sub_ne_zero.mpr (Ne.symm (hxy (r_surv u) (j_lost v)))
      have hdiff_uw : xr u - yj w ≠ 0 := sub_ne_zero.mpr (hxy (r_surv u) (j_lost w))
      have hC_val : C' (r_surv u) (j_lost w) = (xr u * (x₀ - yj w)) / (x₀ * (xr u - yj w)) := rfl
      rw [hC_val]
      dsimp [Inv, α, β]
      rw [hB_u]
      field_simp [hx0_ne, hx0_yv, hBdv_ne, hxr_ne, hAd_ne, hdiff_vu, hdiff_uw]
    simp_rw [hterm_eq, ← Finset.mul_sum]
    have hlag' : A.eval (yj v) * (∑ u : Fin e, (B_erase w).eval (xr u) /
        (A.derivative.eval (xr u) * (yj v - xr u))) = (B_erase w).eval (yj v) := hlag.symm
    rw [hlag']
    by_cases hvw : v = w
    · subst hvw
      simp only [↓reduceIte]
      rw [← hBdv']
      field_simp [hx0_yv, hBdv_ne]
    · simp only [hvw, ↓reduceIte]
      have hz : (B_erase w).eval (yj v) = 0 := by
        dsimp [B_erase]
        rw [eval_prod]
        exact Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨hvw, Finset.mem_univ v⟩) (by simp)
      rw [hz, mul_zero]
  have hRight : C'.submatrix r_surv j_lost * Inv = 1 :=
    mul_eq_one_comm.mp hLeft
  have hMerged : ∀ (v : Fin e) (s : Fin K), (∀ w : Fin e, s ≠ j_lost w) →
      (∑ u : Fin e, Inv v u * C' (r_surv u) s) = (α v * γ s) / (y s - yj v) := by
    intro v s hs_not
    have hlag := lagrange_eval_outside xr hxr_inj (B_erase v) (hBer_deg v) (y s)
      (fun u => Ne.symm (hxy (r_surv u) s))
    dsimp only at hlag
    have hx0_ne : x₀ ≠ 0 := hx_ne ⟨0, hR⟩
    have hterm : ∀ u : Fin e,
        Inv v u * C' (r_surv u) s =
          α v * (x₀ - y s) *
            ((B_erase v).eval (xr u) / (A.derivative.eval (xr u) * (y s - xr u))) := by
      intro u
      have hB_u : B.eval (xr u) = (xr u - yj v) * (B_erase v).eval (xr u) := by
        conv_lhs => rw [hB_split v]
        simp
      have hxr_ne : xr u ≠ 0 := hx_ne (r_surv u)
      have hAd_ne : A.derivative.eval (xr u) ≠ 0 := by
        rcases nodal_deriv_eq_prod_erase_and_ne_zero xr hxr_inj u with ⟨hd, hne⟩
        have hd' : A.derivative.eval (xr u) =
            (∏ u' ∈ Finset.univ.erase u, (X - C (xr u'))).eval (xr u) := hd
        rw [hd']; exact hne
      have hdiff_vu : yj v - xr u ≠ 0 := sub_ne_zero.mpr (Ne.symm (hxy (r_surv u) (j_lost v)))
      have hdiff_su : y s - xr u ≠ 0 := sub_ne_zero.mpr (Ne.symm (hxy (r_surv u) s))
      have hC_val : C' (r_surv u) s = (xr u * (x₀ - y s)) / (x₀ * (xr u - y s)) := rfl
      rw [hC_val]
      dsimp [Inv, β]
      rw [hB_u]
      have hneg : xr u - yj v = -(yj v - xr u) := by ring
      have hneg2 : xr u - y s = -(y s - xr u) := by ring
      rw [hneg, hneg2]
      field_simp [hx0_ne, hxr_ne, hAd_ne, hdiff_vu, hdiff_su]
    simp_rw [hterm, ← Finset.mul_sum]
    have hAs_ne : A.eval (y s) ≠ 0 := hA_ne_y s
    have hlag' : A.eval (y s) * (∑ u : Fin e, (B_erase v).eval (xr u) /
        (A.derivative.eval (xr u) * (y s - xr u))) = (B_erase v).eval (y s) := hlag.symm
    have hsum_eq : (∑ u : Fin e, (B_erase v).eval (xr u) /
        (A.derivative.eval (xr u) * (y s - xr u))) = (B_erase v).eval (y s) / A.eval (y s) := by
      rw [← hlag', mul_div_cancel_left₀ _ hAs_ne]
    rw [hsum_eq]
    have hB_s : B.eval (y s) = (y s - yj v) * (B_erase v).eval (y s) := by
      conv_lhs => rw [hB_split v]
      simp
    have hys_ne : y s - yj v ≠ 0 :=
      sub_ne_zero.mpr (fun heq => hs_not v (hy_inj heq))
    dsimp [γ]
    rw [hB_s]
    field_simp [hAs_ne, hys_ne]
  refine ⟨⟨hLeft, hRight⟩, hMerged, ?_⟩
  intro _ D
  set P := C'.mulVec D
  let S_lost : Finset (Fin K) := Finset.univ.map j_lost
  let S_surv : Finset (Fin K) := Finset.univ.filter (fun s : Fin K => ∀ w : Fin e, s ≠ j_lost w)
  have hpart : S_surv = Finset.univ \ S_lost := by
    ext s
    simp [S_surv, S_lost, eq_comm]
  let stack_syn : Fin e → F := fun u => P (r_surv u) - ∑ s ∈ S_surv, C' (r_surv u) s * D s
  have hsyn_eq : stack_syn = (C'.submatrix r_surv j_lost).mulVec (D ∘ j_lost) := by
    ext u
    dsimp [stack_syn, P, Matrix.mulVec, dotProduct]
    have hsplit_K : (∑ s ∈ S_surv, C' (r_surv u) s * D s) +
        (∑ j ∈ S_lost, C' (r_surv u) j * D j) =
        (∑ j : Fin K, C' (r_surv u) j * D j) := by
      rw [hpart]
      exact Finset.sum_sdiff (s₁ := S_lost) (s₂ := Finset.univ)
        (f := fun j => C' (r_surv u) j * D j) (Finset.subset_univ S_lost)
    have hmap_sum : (∑ j ∈ S_lost, C' (r_surv u) j * D j) =
        ∑ w : Fin e, C' (r_surv u) (j_lost w) * D (j_lost w) := by
      dsimp [S_lost]
      rw [Finset.sum_map]
    rw [← hsplit_K, hmap_sum]
    ring
  intro v
  have h1 : D (j_lost v) = (Inv.mulVec stack_syn) v := by
    have hvec : Inv.mulVec stack_syn = D ∘ j_lost := by
      rw [hsyn_eq, Matrix.mulVec_mulVec, hLeft, Matrix.one_mulVec]
    exact (congrFun hvec v).symm
  refine ⟨h1, ?_⟩
  rw [h1]
  dsimp [Matrix.mulVec, dotProduct, stack_syn]
  simp_rw [mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
  rw [Finset.sum_comm]
  congr 1
  refine Finset.sum_congr rfl ?_
  intro s hs
  have hs_not : ∀ w : Fin e, s ≠ j_lost w := (Finset.mem_filter.mp hs).2
  have hms : (∑ u : Fin e, Inv v u * (C' (r_surv u) s * D s)) =
      (∑ u : Fin e, Inv v u * C' (r_surv u) s) * D s := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun u _ => by ring)
  rw [hms, hMerged v s hs_not]

/-- **Row-0/Col-0 Normalized Cauchy Unit Borders, Exact MDS & Closed-Form GRS Dual Weights
(`Ch. 1 §1.3, Ch. 6 §5.3`, `regime0_direct.cpp`, `shard_ec.cpp`):**
For arbitrary $R \ge 1, K \ge 1$, pairwise-distinct nonzero parity points $x_r$ disjoint from
pairwise-distinct data points $y_j$ with $y_0 = 0$, the Row-0/Col-0 Normalized Cauchy matrix
$C'_{r,j} = \frac{x_r (x_0 - y_j)}{x_0 (x_r - y_j)}$ has all-ones Row $0$ and Column $0$, invertible
determinant on every $e \times e$ submatrix, an exact MDS systematic parity-check matrix
$[-C' \mid I_R]$, and closed-form nonzero GRS dual weights $v_D(j) = \frac{x_0 - y_j}{B(y_j)}$,
$v_P(r) = \frac{x_0}{x_r B'(x_r)}$ ($B(Z) = \prod_u (Z - x_u)$) satisfying $H_D + H_P C' = 0$ with
$H_P$ invertible and $[H_D \mid H_P]$ MDS. -/
theorem normalizedCauchy_row0_col0_mds_and_dual_weights
    {R K : ℕ} {F : Type*} [Field F] (hR : 0 < R) (hK : 0 < K)
    (x : Fin R → F) (y : Fin K → F)
    (hx_inj : Function.Injective x) (hy_inj : Function.Injective y)
    (hxy : ∀ r j, x r ≠ y j) (hx_ne : ∀ r, x r ≠ 0) (hy0 : y ⟨0, hK⟩ = 0) :
    let x₀ := x ⟨0, hR⟩
    let C' : Matrix (Fin R) (Fin K) F := fun r j => (x r * (x₀ - y j)) / (x₀ * (x r - y j))
    let B : Polynomial F := ∏ u : Fin R, (Polynomial.X - Polynomial.C (x u))
    let v_D : Fin K → F := fun j => (x₀ - y j) / B.eval (y j)
    let v_P : Fin R → F := fun r => x₀ / (x r * B.derivative.eval (x r))
    let H_D : Matrix (Fin R) (Fin K) F := fun t j => v_D j * (y j) ^ (t : ℕ)
    let H_P : Matrix (Fin R) (Fin R) F := fun t r => v_P r * (x r) ^ (t : ℕ)
    ((∀ j : Fin K, C' ⟨0, hR⟩ j = 1) ∧ (∀ r : Fin R, C' r ⟨0, hK⟩ = 1)) ∧
    (∀ (e : ℕ) (r_emb : Fin e ↪ Fin R) (j_emb : Fin e ↪ Fin K),
      IsUnit (C'.submatrix r_emb j_emb).det) ∧
    IsMDSParityCheck (systematicParityCheck (-C') (1 : Matrix (Fin R) (Fin R) F)) ∧
    ((∀ j, v_D j ≠ 0) ∧ (∀ r, v_P r ≠ 0) ∧ IsUnit H_P.det ∧
      H_D + H_P * C' = 0 ∧ IsMDSParityCheck (systematicParityCheck H_D H_P)) := by
  classical
  dsimp only
  set x₀ := x ⟨0, hR⟩
  set C' : Matrix (Fin R) (Fin K) F := fun r j => (x r * (x₀ - y j)) / (x₀ * (x r - y j))
  set B : Polynomial F := ∏ u : Fin R, (X - C (x u))
  set v_D : Fin K → F := fun j => (x₀ - y j) / B.eval (y j)
  set v_P : Fin R → F := fun r => x₀ / (x r * B.derivative.eval (x r))
  set H_D : Matrix (Fin R) (Fin K) F := fun t j => v_D j * (y j) ^ (t : ℕ)
  set H_P : Matrix (Fin R) (Fin R) F := fun t r => v_P r * (x r) ^ (t : ℕ)
  have hx0_ne : x₀ ≠ 0 := hx_ne ⟨0, hR⟩
  have hRow0 : ∀ j : Fin K, C' ⟨0, hR⟩ j = 1 := by
    intro j
    have hdiff : x₀ - y j ≠ 0 := sub_ne_zero.mpr (hxy ⟨0, hR⟩ j)
    dsimp [C']
    exact div_self (mul_ne_zero hx0_ne hdiff)
  have hCol0 : ∀ r : Fin R, C' r ⟨0, hK⟩ = 1 := by
    intro r
    have hxr : x r ≠ 0 := hx_ne r
    dsimp [C']
    rw [hy0, sub_zero, sub_zero, mul_comm x₀ (x r)]
    exact div_self (mul_ne_zero hxr hx0_ne)
  have hMinors : ∀ (e : ℕ) (r_emb : Fin e ↪ Fin R) (j_emb : Fin e ↪ Fin K),
      IsUnit (C'.submatrix r_emb j_emb).det := by
    intro e r_emb j_emb
    have hsch := (schechter_normalizedCauchy_inv_and_merged_repair hR x y hx_inj hy_inj hxy hx_ne
      r_emb j_emb).1.2
    let M : Matrix (Fin e) (Fin e) F := C'.submatrix r_emb j_emb
    let N : Matrix (Fin e) (Fin e) F := fun v u =>
      (((∏ u' : Fin e, (X - C (x (r_emb u')))).eval (y (j_emb v)) /
          ((x₀ - y (j_emb v)) *
            (∏ v' : Fin e, (X - C (y (j_emb v')))).derivative.eval (y (j_emb v)))) *
        ((x₀ * (∏ v' : Fin e, (X - C (y (j_emb v')))).eval (x (r_emb u))) /
          (x (r_emb u) *
            (∏ u' : Fin e, (X - C (x (r_emb u')))).derivative.eval (x (r_emb u))))) /
        (y (j_emb v) - x (r_emb u))
    have hMN : M * N = 1 := hsch
    have hdet : M.det * N.det = 1 := by rw [← Matrix.det_mul, hMN, Matrix.det_one]
    exact isUnit_iff_ne_zero.mpr (fun h0 => zero_ne_one (by rw [h0, zero_mul] at hdet; exact hdet))
  have hSys1 : (-C') + (1 : Matrix (Fin R) (Fin R) F) * C' = 0 := by
    rw [Matrix.one_mul, neg_add_cancel]
  have hMDS_std : IsMDSParityCheck (systematicParityCheck (-C') 1) :=
    (systematic_mds_iff_all_square_minors (-C') 1 C' hSys1).mpr ⟨by simp, hMinors⟩
  have hB_y_ne : ∀ j : Fin K, B.eval (y j) ≠ 0 := by
    intro j
    dsimp [B]
    rw [eval_prod]
    refine Finset.prod_ne_zero_iff.mpr (fun r _ => ?_)
    simp only [eval_sub, eval_X, eval_C]
    exact sub_ne_zero.mpr (Ne.symm (hxy r j))
  have hBd_x_ne : ∀ r : Fin R, B.derivative.eval (x r) ≠ 0 := by
    intro r
    rcases nodal_deriv_eq_prod_erase_and_ne_zero x hx_inj r with ⟨hd, hne⟩
    have hd' : B.derivative.eval (x r) =
        (∏ u ∈ Finset.univ.erase r, (X - C (x u))).eval (x r) := hd
    rw [hd']; exact hne
  have hvD_ne : ∀ j : Fin K, v_D j ≠ 0 := fun j =>
    div_ne_zero (sub_ne_zero.mpr (hxy ⟨0, hR⟩ j)) (hB_y_ne j)
  have hvP_ne : ∀ r : Fin R, v_P r ≠ 0 := fun r =>
    div_ne_zero hx0_ne (mul_ne_zero (hx_ne r) (hBd_x_ne r))
  have hHP_unit : IsUnit H_P.det := by
    rw [isUnit_iff_ne_zero, ← Matrix.det_transpose]
    have hmat_eq : H_Pᵀ = Matrix.diagonal v_P * Matrix.vandermonde x := by
      ext r t
      simp only [Matrix.transpose_apply, Matrix.diagonal_mul, Matrix.vandermonde_apply]
      rfl
    rw [hmat_eq, Matrix.det_mul, Matrix.det_diagonal, Matrix.det_vandermonde]
    apply mul_ne_zero
    · exact Finset.prod_ne_zero_iff.mpr (fun r _ => hvP_ne r)
    · refine Finset.prod_ne_zero_iff.mpr (fun r _ => Finset.prod_ne_zero_iff.mpr (fun s hs => ?_))
      have hrs : r < s := Finset.mem_Ioi.mp hs
      exact sub_ne_zero.mpr (fun heq => ne_of_lt hrs (hx_inj heq.symm))
  have hDual : H_D + H_P * C' = 0 := by
    ext t j
    change H_D t j + (∑ r : Fin R, H_P t r * C' r j) = 0
    dsimp [H_D, H_P]
    have hdeg_xt : (X ^ (t : ℕ) : Polynomial F).degree < (R : WithBot ℕ) := by
      rw [degree_X_pow]
      exact WithBot.coe_lt_coe.mpr t.isLt
    have hlag := lagrange_eval_outside x hx_inj (X ^ (t : ℕ)) hdeg_xt (y j)
      (fun r => Ne.symm (hxy r j))
    dsimp only at hlag
    simp only [eval_pow, eval_X] at hlag
    have hterm : ∀ r : Fin R,
        v_P r * (x r) ^ (t : ℕ) * C' r j =
          -(x₀ - y j) * ((x r) ^ (t : ℕ) / (B.derivative.eval (x r) * (y j - x r))) := by
      intro r
      have hxr : x r ≠ 0 := hx_ne r
      have hBd : B.derivative.eval (x r) ≠ 0 := hBd_x_ne r
      have hdiff2 : y j - x r ≠ 0 := sub_ne_zero.mpr (Ne.symm (hxy r j))
      dsimp [v_P, C']
      have hneg : x r - y j = -(y j - x r) := by ring
      rw [hneg]
      field_simp [hx0_ne, hxr, hBd, hdiff2]
    simp_rw [hterm, ← Finset.mul_sum]
    have hBy : B.eval (y j) ≠ 0 := hB_y_ne j
    have hlag' : B.eval (y j) * (∑ r : Fin R, (x r) ^ (t : ℕ) /
        (B.derivative.eval (x r) * (y j - x r))) = (y j) ^ (t : ℕ) := hlag.symm
    have hsum_eq : (∑ r : Fin R, (x r) ^ (t : ℕ) / (B.derivative.eval (x r) * (y j - x r))) =
        (y j) ^ (t : ℕ) / B.eval (y j) := by
      rw [← hlag', mul_div_cancel_left₀ _ hBy]
    rw [hsum_eq]
    dsimp [v_D]
    field_simp [hBy]
    ring
  have hMDS_dual : IsMDSParityCheck (systematicParityCheck H_D H_P) :=
    (systematic_mds_iff_all_square_minors H_D H_P C' hDual).mpr ⟨hHP_unit, hMinors⟩
  exact ⟨⟨hRow0, hCol0⟩, hMinors, hMDS_std, ⟨hvD_ne, hvP_ne, hHP_unit, hDual, hMDS_dual⟩⟩

/-- **Systematic MDS Minor Equivalence, Shortened/Punctured MDS Preservation & Sparse Delta-RMW
Exactness (`Ch. 1 §1.2, Ch. 3 §3.5, Ch. 6 §5.4`, `parity_update.cpp`, `regime2b`):**
For any systematic linear code over a field $F$ with check blocks $H = [H_D \mid H_P]$ and
generator $G$ satisfying $H_D + H_P G = 0$:
1. $[H_D \mid H_P]$ is MDS if and only if $H_P$ is invertible and every square submatrix of $G$ is
   invertible;
2. Shortening to any $K'$-element data subset `k_emb` and puncturing to any $R'$-element parity
   subset `r_emb` preserves exact MDS on the $(K' + R')$ active wire shards ($d_{\min} = R' + 1$);
3. Any $e \le R$ erased data shards are uniquely determined by any $e$ surviving parities and the
   surviving data shards, and sparse delta-RMW parity updates $P' = P + \sum_{j \in U} G_{*, j}
   (D'_j - D_j)$ equal full recomputation $G D'$ and preserve $H [D' \mid P'] = 0$ (any associated
   linear-time or partial-read cost analysis is informal; no cost model is formalized). -/
theorem shortened_punctured_mds_and_schur_rmw
    {R K : ℕ} {F : Type*} [Field F]
    (H_D : Matrix (Fin R) (Fin K) F) (H_P : Matrix (Fin R) (Fin R) F)
    (G : Matrix (Fin R) (Fin K) F) (hsys : H_D + H_P * G = 0) :
    (IsMDSParityCheck (systematicParityCheck H_D H_P) ↔
      IsUnit H_P.det ∧
      ∀ (e : ℕ) (r_emb : Fin e ↪ Fin R) (j_emb : Fin e ↪ Fin K),
        IsUnit (G.submatrix r_emb j_emb).det) ∧
    (IsMDSParityCheck (systematicParityCheck H_D H_P) →
      (∀ {R' K' : ℕ} (r_emb : Fin R' ↪ Fin R) (k_emb : Fin K' ↪ Fin K),
        IsMDSParityCheck
          (systematicParityCheck (-G.submatrix r_emb k_emb) (1 : Matrix (Fin R') (Fin R') F))) ∧
      (∀ {e : ℕ} (r_surv : Fin e ↪ Fin R) (j_lost : Fin e ↪ Fin K) (D₁ D₂ : Fin K → F),
        (∀ s : Fin K, (∀ w : Fin e, s ≠ j_lost w) → D₁ s = D₂ s) →
        (∀ u : Fin e, (G.mulVec D₁) (r_surv u) = (G.mulVec D₂) (r_surv u)) →
        D₁ = D₂)) ∧
    (∀ (U : Finset (Fin K)) (D D' : Fin K → F) (P : Fin R → F),
      P = G.mulVec D →
      (∀ j ∉ U, D' j = D j) →
      let P' : Fin R → F := fun r => P r + ∑ j ∈ U, G r j * (D' j - D j)
      P' = G.mulVec D' ∧
      (systematicParityCheck H_D H_P).mulVec (combineVec D' P') = 0) := by
  classical
  have hiff := systematic_mds_iff_all_square_minors H_D H_P G hsys
  refine ⟨hiff, ?_, ?_⟩
  · intro hMDS
    rcases hiff.mp hMDS with ⟨_, hG_minors⟩
    refine ⟨?_, ?_⟩
    · intro R' K' r_emb k_emb
      have hsub_sys : (-G.submatrix r_emb k_emb) +
          (1 : Matrix (Fin R') (Fin R') F) * G.submatrix r_emb k_emb = 0 := by
        rw [Matrix.one_mul, neg_add_cancel]
      refine (systematic_mds_iff_all_square_minors _ _ _ hsub_sys).mpr ⟨by simp, ?_⟩
      intro e r₂ k₂
      have hcomp : (G.submatrix r_emb k_emb).submatrix r₂ k₂ =
          G.submatrix (r₂.trans r_emb) (k₂.trans k_emb) := rfl
      rw [hcomp]
      exact hG_minors e (r₂.trans r_emb) (k₂.trans k_emb)
    · intro e r_surv j_lost D₁ D₂ hsurv hpar
      have hdiff_out : ∀ s : Fin K, (∀ w : Fin e, s ≠ j_lost w) → (D₁ - D₂) s = 0 := by
        intro s hs
        simp [hsurv s hs]
      have hsub_zero : (G.submatrix r_surv j_lost).mulVec (fun w => (D₁ - D₂) (j_lost w)) = 0 := by
        ext u
        have hpu : (G.mulVec D₁) (r_surv u) - (G.mulVec D₂) (r_surv u) = 0 :=
          sub_eq_zero.mpr (hpar u)
        have hmv : (G.mulVec D₁) (r_surv u) - (G.mulVec D₂) (r_surv u) =
            ∑ j : Fin K, G (r_surv u) j * (D₁ - D₂) j := by
          simp only [Matrix.mulVec, dotProduct, Pi.sub_apply]
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl (fun j _ => by ring)
        rw [hmv] at hpu
        let S_lost : Finset (Fin K) := Finset.univ.map j_lost
        have hsum_lost : (∑ j : Fin K, G (r_surv u) j * (D₁ - D₂) j) =
            ∑ j ∈ S_lost, G (r_surv u) j * (D₁ - D₂) j := by
          symm
          refine Finset.sum_subset (Finset.subset_univ S_lost) ?_
          intro s _ hs_not
          have hs' : ∀ w : Fin e, s ≠ j_lost w := by
            intro w hw
            exact hs_not (Finset.mem_map.mpr ⟨w, Finset.mem_univ w, hw.symm⟩)
          rw [hdiff_out s hs', mul_zero]
        rw [hsum_lost, Finset.sum_map] at hpu
        simpa [Matrix.mulVec, dotProduct] using hpu
      have hzero_lost :=
        (isUnit_det_iff_mulVec_inj _).mp (hG_minors e r_surv j_lost) _ hsub_zero
      ext j
      by_cases hex : ∃ w : Fin e, j = j_lost w
      · rcases hex with ⟨w, rfl⟩
        have hw := congrFun hzero_lost w
        exact sub_eq_zero.mp hw
      · exact hsurv j (fun w hw => hex ⟨w, hw⟩)
  · intro U D D' P hP hU
    dsimp only
    set P' : Fin R → F := fun r => P r + ∑ j ∈ U, G r j * (D' j - D j)
    have hP' : P' = G.mulVec D' := by
      ext r
      have hsum_all : (∑ j ∈ U, G r j * (D' j - D j)) =
          ∑ j : Fin K, G r j * (D' j - D j) := by
        refine Finset.sum_subset (Finset.subset_univ U) ?_
        intro j _ hj_not
        rw [hU j hj_not, sub_self, mul_zero]
      dsimp [P']
      rw [hP, hsum_all]
      simp only [Matrix.mulVec, dotProduct]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun j _ => by ring)
    refine ⟨hP', ?_⟩
    ext r
    simp only [Pi.zero_apply, Matrix.mulVec, dotProduct]
    rw [Fin.sum_univ_add]
    simp only [systematicParityCheck, combineVec, Fin.addCases_left, Fin.addCases_right]
    rw [hP']
    have hHD : H_D = -(H_P * G) := eq_neg_of_add_eq_zero_left hsys
    rw [hHD]
    simp only [Matrix.neg_apply, neg_mul, Finset.sum_neg_distrib,
      Matrix.mul_apply, Matrix.mulVec, dotProduct, Finset.sum_mul, Finset.mul_sum]
    have hcomm : (∑ j : Fin K, ∑ p : Fin R, H_P r p * G p j * D' j) =
        ∑ p : Fin R, ∑ j : Fin K, H_P r p * (G p j * D' j) := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun p _ => Finset.sum_congr rfl (fun j _ => by ring))
    rw [hcomm, neg_add_cancel]

end TowerLchShardEc
