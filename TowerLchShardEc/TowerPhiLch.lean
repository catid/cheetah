module

public import TowerLchShardEc.SubspaceCantor
import Mathlib.FieldTheory.Finite.Basic
import Mathlib.LinearAlgebra.Dimension.DivisionRing
import Mathlib.LinearAlgebra.Dimension.Finite

@[expose] public section

namespace TowerLchShardEc

open Polynomial

private theorem subspacePoly_zero_eq {L : Type*} [CommRing L] (v : ℕ → L) :
    subspacePoly v 0 = X :=
  subspacePoly.eq_1 v

private theorem subspacePoly_succ_eq {L : Type*} [CommRing L] (v : ℕ → L) (j : ℕ) :
    subspacePoly v (j + 1) =
      (subspacePoly v j) ^ 2 + C (subspaceEvalConst v j) * subspacePoly v j :=
  subspacePoly.eq_2 v j

lemma add_pow_two_pow_of_two_zero
    {R : Type*} [CommRing R] (h2 : (2 : R) = 0) :
    ∀ (k : ℕ) (a b : R), (a + b) ^ (2 ^ k) = a ^ (2 ^ k) + b ^ (2 ^ k) := by
  have hsq : ∀ a b : R, (a + b) ^ 2 = a ^ 2 + b ^ 2 := by
    intro a b
    calc
      (a + b) ^ 2 = a ^ 2 + 2 * a * b + b ^ 2 := by ring
      _ = a ^ 2 + b ^ 2 := by rw [h2]; ring
  intro k
  induction k with
  | zero =>
    intro a b
    simp
  | succ k ih =>
    intro a b
    rw [Nat.pow_succ, pow_mul, ih a b, hsq, ← pow_mul, ← pow_mul]

lemma add_self_of_two_zero {R : Type*} [CommRing R] (h2 : (2 : R) = 0) (a : R) :
    a + a = 0 := by
  calc
    a + a = (2 : R) * a := by ring
    _ = 0 := by rw [h2, zero_mul]

lemma frob_telescoping_char2
    {L : Type*} [Field L] [CharP L 2] (k : ℕ) (z : L) :
    z ^ (2 ^ k) + z = ∑ r ∈ Finset.range k, (z ^ 2 + z) ^ (2 ^ r) := by
  have h2 : (2 : L) = 0 := two_eq_zero_char2
  induction k with
  | zero =>
    simp [add_self_eq_zero_char2]
  | succ k ih =>
    rw [Finset.sum_range_succ, ← ih, add_pow_two_pow_of_two_zero h2 k (z ^ 2) z,
      ← pow_mul, mul_comm 2 (2 ^ k), ← Nat.pow_succ]
    symm
    calc
      (z ^ (2 ^ k) + z) + (z ^ (2 ^ (k + 1)) + z ^ (2 ^ k))
        = z ^ (2 ^ (k + 1)) + z + (z ^ (2 ^ k) + z ^ (2 ^ k)) := by ring
      _ = z ^ (2 ^ (k + 1)) + z := by rw [add_self_eq_zero_char2, add_zero]

lemma pow_256_eq_self_of_card_256
    {F₈ : Type*} [Field F₈] [Finite F₈] (hcard : Nat.card F₈ = 256) (a : F₈) :
    a ^ 256 = a := by
  let _ : Fintype F₈ := Fintype.ofFinite F₈
  have hfc : Fintype.card F₈ = 256 := by rwa [← Nat.card_eq_fintype_card]
  rw [← hfc]
  exact FiniteField.pow_card a

private lemma irreducible_quadratic_of_no_root
    {F : Type*} [Field F] (p : Polynomial F) (hmon : p.Monic) (hdeg : p.natDegree = 2)
    (hnoroot : ∀ x : F, p.eval x ≠ 0) :
    Irreducible p := by
  have hp_ne : p ≠ 0 := hmon.ne_zero
  have hnotunit : ¬ IsUnit p := by
    intro hu
    rw [Polynomial.isUnit_iff] at hu
    rcases hu with ⟨c, _, hpc⟩
    rw [← hpc, natDegree_C] at hdeg
    omega
  refine ⟨hnotunit, ?_⟩
  intro a b hab
  have ha_ne : a ≠ 0 := by
    intro h0; apply hp_ne; rw [hab, h0, zero_mul]
  have hb_ne : b ≠ 0 := by
    intro h0; apply hp_ne; rw [hab, h0, mul_zero]
  have hsum : a.natDegree + b.natDegree = 2 := by
    rw [← natDegree_mul ha_ne hb_ne, ← hab, hdeg]
  by_cases ha0 : a.natDegree = 0
  · left
    rw [eq_C_of_natDegree_eq_zero ha0]
    have hc0 : a.coeff 0 ≠ 0 := by
      intro h0; apply ha_ne; rw [eq_C_of_natDegree_eq_zero ha0, h0, C_0]
    exact isUnit_C.mpr (IsUnit.mk0 _ hc0)
  · by_cases hb0 : b.natDegree = 0
    · right
      rw [eq_C_of_natDegree_eq_zero hb0]
      have hc0 : b.coeff 0 ≠ 0 := by
        intro h0; apply hb_ne; rw [eq_C_of_natDegree_eq_zero hb0, h0, C_0]
      exact isUnit_C.mpr (IsUnit.mk0 _ hc0)
    · exfalso
      have ha1 : a.natDegree = 1 := by omega
      have ha_eq : a = C (a.coeff 1) * X + C (a.coeff 0) := by
        ext n
        rcases n with _ | _ | n
        · simp
        · simp
        · have hlt : a.natDegree < n + 2 := by omega
          rw [coeff_eq_zero_of_natDegree_lt hlt]
          simp
      have hc1 : a.coeff 1 ≠ 0 := by
        rw [← ha1]
        exact leadingCoeff_ne_zero.mpr ha_ne
      let r : F := -(a.coeff 0) / a.coeff 1
      have ha_root : a.eval r = 0 := by
        rw [ha_eq]
        simp only [eval_add, eval_mul, eval_C, eval_X, r]
        field_simp [hc1]
        ring
      have hp_root : p.eval r = 0 := by
        rw [hab, eval_mul, ha_root, zero_mul]
      exact hnoroot r hp_root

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
  have _ : CharP F₈ 2 := charP_two_of_algebra_zmod2
  let p : Polynomial F₈ := X ^ 2 + X + C α
  have hp_deg1_lt : (X + C α : Polynomial F₈).degree < ((X : Polynomial F₈) ^ 2).degree := by
    have h1 : (X + C α : Polynomial F₈).degree ≤ max X.degree (C α).degree := degree_add_le _ _
    have h2 : max (X : Polynomial F₈).degree (C α).degree ≤ 1 :=
      max_le (by simp) (le_trans degree_C_le (by decide))
    have h3 : ((X : Polynomial F₈) ^ 2).degree = 2 := by simp
    rw [h3]
    exact lt_of_le_of_lt (le_trans h1 h2) (by decide)
  have hp_mon : p.Monic := by
    have heq : p = X ^ 2 + (X + C α) := by simp [p, add_assoc]
    rw [heq]
    exact (monic_X.pow 2).add_of_left hp_deg1_lt
  have hp_deg : p.natDegree = 2 := by
    have heq : p = X ^ 2 + (X + C α) := by simp [p, add_assoc]
    rw [heq, natDegree_add_eq_left_of_degree_lt hp_deg1_lt]
    simp
  have hp_noroot : ∀ x : F₈, p.eval x ≠ 0 := by
    intro x hx
    simp only [p, eval_add, eval_pow, eval_X, eval_C] at hx
    have hx_eq : x ^ 2 + x = α := by
      calc
        x ^ 2 + x = (x ^ 2 + x + α) + α := by
          rw [add_assoc, add_self_eq_zero_char2, add_zero]
        _ = α := by rw [hx, zero_add]
    have h2_8_eq : (2 ^ 8 : ℕ) = 256 := by norm_num
    have htele := frob_telescoping_char2 8 x
    rw [h2_8_eq, pow_256_eq_self_of_card_256 hcard x, add_self_eq_zero_char2, hx_eq, hTr] at htele
    exact zero_ne_one htele
  refine ⟨irreducible_quadratic_of_no_root p hp_mon hp_deg hp_noroot, ?_⟩
  intro F₁₆ _ _ u hu
  have hchar16 : CharP F₁₆ 2 := by
    refine ⟨fun n => ?_⟩
    rw [← map_natCast (algebraMap F₈ F₁₆) n, ← map_zero (algebraMap F₈ F₁₆),
      (RingHom.injective (algebraMap F₈ F₁₆)).eq_iff, CharP.cast_eq_zero_iff F₈ 2 n]
  have hu_sq : u ^ 2 + u = algebraMap F₈ F₁₆ α := by
    calc
      u ^ 2 + u = (u ^ 2 + u + algebraMap F₈ F₁₆ α) + algebraMap F₈ F₁₆ α := by
        rw [add_assoc, add_self_eq_zero_char2, add_zero]
      _ = algebraMap F₈ F₁₆ α := by rw [hu, zero_add]
  have htele_u := frob_telescoping_char2 8 u
  rw [hu_sq] at htele_u
  have hmap_tr : (∑ r ∈ Finset.range 8, (algebraMap F₈ F₁₆ α) ^ (2 ^ r)) = 1 := by
    calc
      (∑ r ∈ Finset.range 8, (algebraMap F₈ F₁₆ α) ^ (2 ^ r))
        = algebraMap F₈ F₁₆ (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) := by
          simp [map_sum, map_pow]
      _ = 1 := by rw [hTr, map_one]
  have h2_8_eq : (2 ^ 8 : ℕ) = 256 := by norm_num
  have hu256_add : u ^ 256 + u = 1 := by
    rw [h2_8_eq, hmap_tr] at htele_u
    exact htele_u
  have hu256 : u ^ 256 = u + 1 := by
    calc
      u ^ 256 = (u ^ 256 + u) + u := by
        rw [add_assoc, add_self_eq_zero_char2, add_zero]
      _ = 1 + u := by rw [hu256_add]
      _ = u + 1 := add_comm 1 u
  refine ⟨hu256, ?_⟩
  intro a₀ a₁
  have h2_16 : (2 : F₁₆) = 0 := two_eq_zero_char2
  have ha₀ : (algebraMap F₈ F₁₆ a₀) ^ 256 = algebraMap F₈ F₁₆ a₀ := by
    rw [← map_pow, pow_256_eq_self_of_card_256 hcard a₀]
  have ha₁ : (algebraMap F₈ F₁₆ a₁) ^ 256 = algebraMap F₈ F₁₆ a₁ := by
    rw [← map_pow, pow_256_eq_self_of_card_256 hcard a₁]
  have hpow_sum := add_pow_two_pow_of_two_zero h2_16 8
    (algebraMap F₈ F₁₆ a₀) (algebraMap F₈ F₁₆ a₁ * u)
  rw [h2_8_eq] at hpow_sum
  rw [hpow_sum, mul_pow, ha₀, ha₁, hu256]
  calc
    algebraMap F₈ F₁₆ a₀ + algebraMap F₈ F₁₆ a₁ * (u + 1) +
        (algebraMap F₈ F₁₆ a₀ + algebraMap F₈ F₁₆ a₁ * u)
      = (algebraMap F₈ F₁₆ a₀ + algebraMap F₈ F₁₆ a₀) +
          (algebraMap F₈ F₁₆ a₁ * u + algebraMap F₈ F₁₆ a₁ * u) +
          algebraMap F₈ F₁₆ a₁ := by ring
    _ = algebraMap F₈ F₁₆ a₁ := by
        rw [add_self_eq_zero_char2, add_self_eq_zero_char2, zero_add, zero_add]

noncomputable def iterFrobAdd {L : Type*} [CommRing L] : ℕ → Polynomial L
  | 0 => X
  | r + 1 => (iterFrobAdd r) ^ 2 + iterFrobAdd r

lemma subspacePoly_eq_iterFrobAdd_of_unit
    {L : Type*} [CommRing L] (b : ℕ → L) :
    ∀ m : ℕ, (∀ k < m, subspaceEvalConst b k = 1) → subspacePoly b m = iterFrobAdd m := by
  intro m
  induction m with
  | zero =>
    intro _
    rfl
  | succ m ih =>
    intro hunit
    have hm : subspacePoly b m = iterFrobAdd m := ih (fun k hk => hunit k (Nat.lt_succ_of_lt hk))
    have hρ : (subspacePoly b m).eval (b m) = 1 := hunit m (Nat.lt_succ_self m)
    change (subspacePoly b m) ^ 2 + C ((subspacePoly b m).eval (b m)) * subspacePoly b m =
      (iterFrobAdd m) ^ 2 + iterFrobAdd m
    rw [hρ, C_1, one_mul, hm]

lemma iterFrobAdd_add_comp
    {L : Type*} [CommRing L] (a b : ℕ) :
    (iterFrobAdd (a + b) : Polynomial L) = (iterFrobAdd a).comp (iterFrobAdd b) := by
  induction a with
  | zero =>
    simp [iterFrobAdd]
  | succ a ih =>
    rw [Nat.succ_add]
    simp only [iterFrobAdd, ih, add_comp, pow_comp]

lemma iterFrobAdd_two_pow_char2
    {L : Type*} [Field L] [CharP L 2] :
    ∀ m : ℕ, (iterFrobAdd (2 ^ m) : Polynomial L) = X ^ (2 ^ (2 ^ m)) + X := by
  have h2p : (2 : Polynomial L) = 0 := by
    rw [← map_ofNat C 2, two_eq_zero_char2, C_0]
  intro m
  induction m with
  | zero =>
    simp [iterFrobAdd]
  | succ m ih =>
    have hsplit : 2 ^ (m + 1) = 2 ^ m + 2 ^ m := by ring
    rw [hsplit, iterFrobAdd_add_comp, ih, add_comp, pow_comp, X_comp,
      add_pow_two_pow_of_two_zero h2p (2 ^ m) (X ^ (2 ^ (2 ^ m))) X,
      ← pow_mul, ← Nat.pow_add, ← hsplit]
    calc
      (X ^ (2 ^ (2 ^ (m + 1))) + X ^ (2 ^ (2 ^ m))) + (X ^ (2 ^ (2 ^ m)) + X)
        = X ^ (2 ^ (2 ^ (m + 1))) + X + (X ^ (2 ^ (2 ^ m)) + X ^ (2 ^ (2 ^ m))) := by ring
      _ = X ^ (2 ^ (2 ^ (m + 1))) + X := by rw [add_self_of_two_zero h2p, add_zero]

lemma iterFrobAdd_eval_add_char2
    {L : Type*} [Field L] [CharP L 2] (r : ℕ) (x y : L) :
    (iterFrobAdd r).eval (x + y) = (iterFrobAdd r).eval x + (iterFrobAdd r).eval y := by
  induction r with
  | zero => simp [iterFrobAdd]
  | succ r ih =>
    simp only [iterFrobAdd, eval_add, eval_pow, ih, add_sq_char2]
    ring

lemma iterFrobAdd_eval_zero
    {L : Type*} [CommRing L] (r : ℕ) :
    (iterFrobAdd r : Polynomial L).eval 0 = 0 := by
  induction r with
  | zero => simp [iterFrobAdd]
  | succ r ih => simp [iterFrobAdd, ih]

lemma iterFrobAdd_eval_mem_range
    {K L : Type*} [CommRing K] [CommRing L] (φ : K →+* L) (r : ℕ)
    {z : L} (hz : z ∈ Set.range φ) :
    (iterFrobAdd r).eval z ∈ Set.range φ := by
  rcases hz with ⟨a, rfl⟩
  induction r with
  | zero =>
    exact ⟨a, by simp [iterFrobAdd]⟩
  | succ r ih =>
    rcases ih with ⟨b, hb⟩
    refine ⟨b ^ 2 + b, ?_⟩
    simp [iterFrobAdd, map_add, map_pow, hb]

lemma iterFrobAdd_mul_cantor_mem_range
    {F₈ K L : Type*} [Field F₈] [Field K] [Field L] [CharP L 2]
    (ψ : F₈ →+* L) (φ : K →+* L)
    (hψφ : ∀ a : F₈, ψ a ∈ Set.range φ)
    (e : ℕ → F₈) (he : IsCantorChain e 8)
    (w : L) (hw : w ^ 2 + w ∈ Set.range φ) :
    ∀ k < 8, ∀ j : ℕ, k + 1 ≤ j →
      (iterFrobAdd j).eval (w * ψ (e k)) ∈ Set.range φ := by
  have hbase : ∀ k < 8, (iterFrobAdd (k + 1)).eval (w * ψ (e k)) ∈ Set.range φ := by
    intro k
    induction k with
    | zero =>
      intro _
      rw [he.1 (by decide), map_one, mul_one]
      simpa [iterFrobAdd] using hw
    | succ k ih =>
      intro hk8
      have hek : (e (k + 1)) ^ 2 + e (k + 1) = e k := he.2 (k + 1) (by omega) hk8
      have hsplit : k + 2 = (k + 1) + 1 := rfl
      rw [hsplit, iterFrobAdd_add_comp, eval_comp]
      have h1 : (iterFrobAdd 1).eval (w * ψ (e (k + 1))) =
          w * ψ (e k) + (w ^ 2 + w) * ψ ((e (k + 1)) ^ 2) := by
        simp only [iterFrobAdd, eval_add, eval_pow, eval_X]
        have hw2 : w ^ 2 = (w ^ 2 + w) + w := by
          rw [add_assoc, add_self_eq_zero_char2, add_zero]
        rw [mul_pow, ← map_pow]
        conv_lhs => rw [hw2]
        rw [add_mul, add_assoc, ← mul_add, ← map_add, hek, add_comm]
      rw [h1, iterFrobAdd_eval_add_char2]
      rcases ih (by omega) with ⟨c₁, hc₁⟩
      rcases hw with ⟨c_w, hcw⟩
      rcases hψφ ((e (k + 1)) ^ 2) with ⟨c_e, hce⟩
      have h2_in : (w ^ 2 + w) * ψ ((e (k + 1)) ^ 2) ∈ Set.range φ :=
        ⟨c_w * c_e, by rw [map_mul, hcw, hce]⟩
      rcases iterFrobAdd_eval_mem_range φ (k + 1) h2_in with ⟨c₂, hc₂⟩
      exact ⟨c₁ + c₂, by rw [map_add, hc₁, hc₂]⟩
  intro k hk8 j hkj
  have hj_eq : j = (j - (k + 1)) + (k + 1) := by omega
  rw [hj_eq, iterFrobAdd_add_comp, eval_comp]
  exact iterFrobAdd_eval_mem_range φ (j - (k + 1)) (hbase k hk8)

lemma quadratic_ext_decomp
    {K L : Type*} [Field K] [Field L] [Algebra K L]
    (hfin : Module.finrank K L = 2) (w : L) (hw_not : w ∉ Set.range (algebraMap K L)) :
    ∀ x : L, ∃ a₀ a₁ : K, x = algebraMap K L a₀ + algebraMap K L a₁ * w := by
  let b : Fin 2 → L := ![1, w]
  have hli : LinearIndependent K b := by
    rw [Fintype.linearIndependent_iff]
    intro c hc
    rw [Fin.sum_univ_two] at hc
    simp only [b, Matrix.cons_val_zero, Matrix.cons_val_one,
      Algebra.smul_def, mul_one] at hc
    have hc1 : c 1 = 0 := by
      by_contra h1
      apply hw_not
      refine ⟨-(c 0) / c 1, ?_⟩
      have hmul : algebraMap K L (c 1) ≠ 0 := by
        intro h0
        exact h1 ((RingHom.injective (algebraMap K L)) (by simpa using h0))
      apply mul_left_cancel₀ hmul
      calc
        algebraMap K L (c 1) * algebraMap K L (-(c 0) / c 1)
          = algebraMap K L (c 1 * (-(c 0) / c 1)) := (map_mul _ _ _).symm
        _ = algebraMap K L (-(c 0)) := by
            congr 1
            field_simp [h1]
        _ = -(algebraMap K L (c 0)) := map_neg _ _
        _ = algebraMap K L (c 1) * w := by
            exact (eq_neg_of_add_eq_zero_right hc).symm
    have hc0 : c 0 = 0 := by
      rw [hc1, map_zero, zero_mul, add_zero] at hc
      exact (RingHom.injective (algebraMap K L)) (by simpa using hc)
    intro i
    fin_cases i
    · exact hc0
    · exact hc1
  have _ : FiniteDimensional K L := FiniteDimensional.of_finrank_eq_succ (by omega : Module.finrank K L = 1 + 1)
  have hspan_finrank : Module.finrank K (Submodule.span K (Set.range b)) = 2 := by
    rw [finrank_span_eq_card hli, Fintype.card_fin]
  have htop : Submodule.span K (Set.range b) = ⊤ :=
    Submodule.eq_top_of_finrank_eq (hspan_finrank.trans hfin.symm)
  intro x
  have hx : x ∈ Submodule.span K (Set.range b) := by rw [htop]; trivial
  rw [Submodule.mem_span_range_iff_exists_fun] at hx
  rcases hx with ⟨c, rfl⟩
  refine ⟨c 0, c 1, ?_⟩
  rw [Fin.sum_univ_two]
  simp [b, Algebra.smul_def]

lemma subspacePoly_map_prefix
    {K L : Type*} [CommRing K] [CommRing L] (φ : K →+* L)
    (e : ℕ → K) (b : ℕ → L) (M : ℕ) (hprefix : ∀ j < M, b j = φ (e j)) :
    ∀ r ≤ M, subspacePoly b r = (subspacePoly e r).map φ := by
  intro r
  induction r with
  | zero =>
    intro _
    simp [subspacePoly]
  | succ r ih =>
    intro hrM
    have hr : subspacePoly b r = (subspacePoly e r).map φ := ih (by omega)
    have hbr : b r = φ (e r) := hprefix r (by omega)
    change (subspacePoly b r) ^ 2 + C ((subspacePoly b r).eval (b r)) * subspacePoly b r =
      ((subspacePoly e r) ^ 2 + C ((subspacePoly e r).eval (e r)) * subspacePoly e r).map φ
    rw [hr, hbr, eval_map, eval₂_at_apply]
    simp [Polynomial.map_add, Polynomial.map_pow, Polynomial.map_mul]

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
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have _ : CharP F₈ 2 := charP_two_of_algebra_zmod2
  have _ : CharP F₁₆ 2 := charP_two_of_algebra_zmod2
  intro b₁₆
  rcases (artinSchreier_irreducible_and_frobenius hcard α hTr).2 u hu with ⟨hu256, hfrob16⟩
  rcases cantorChain_unit_normalized_and_independent e he with ⟨he_li, he_unit⟩
  have hprefix8 : ∀ j < 8, b₁₆ j = algebraMap F₈ F₁₆ (e j) := by
    intro j hj
    simp [b₁₆, phiLCH16Basis, hj]
  have hmap8 : ∀ r ≤ 8, subspacePoly b₁₆ r = (subspacePoly e r).map (algebraMap F₈ F₁₆) :=
    subspacePoly_map_prefix (algebraMap F₈ F₁₆) e b₁₆ 8 hprefix8
  have hρ_low : ∀ j < 8, subspaceEvalConst b₁₆ j = 1 := by
    intro j hj
    unfold subspaceEvalConst
    rw [hmap8 j (by omega), hprefix8 j hj, eval_map, eval₂_at_apply]
    change algebraMap F₈ F₁₆ (subspaceEvalConst e j) = 1
    rw [(he_unit j hj).1, map_one]
  have hs8_eq : subspacePoly b₁₆ 8 = X ^ 256 + X := by
    rw [subspacePoly_eq_iterFrobAdd_of_unit b₁₆ 8 hρ_low]
    have h3 := iterFrobAdd_two_pow_char2 (L := F₁₆) 3
    have h3a : (2 ^ 3 : ℕ) = 8 := by norm_num
    have h3b : (2 ^ 8 : ℕ) = 256 := by norm_num
    rw [h3a, h3b] at h3
    exact h3
  have hu_not_F8 : u ∉ Set.range (algebraMap F₈ F₁₆) := by
    rintro ⟨c, hc⟩
    have hc256 : (algebraMap F₈ F₁₆ c) ^ 256 = algebraMap F₈ F₁₆ c := by
      rw [← map_pow, pow_256_eq_self_of_card_256 hcard c]
    rw [hc, hu256] at hc256
    simp at hc256
  have hdecomp16 := quadratic_ext_decomp hfin u hu_not_F8
  have hs8_range : ∀ x : F₁₆, (subspacePoly b₁₆ 8).eval x ∈ Set.range (algebraMap F₈ F₁₆) := by
    intro x
    rcases hdecomp16 x with ⟨a₀, a₁, rfl⟩
    refine ⟨a₁, ?_⟩
    rw [hs8_eq, eval_add, eval_pow, eval_X, hfrob16 a₀ a₁]
  have hs8_upper_basis : ∀ r < 8, (subspacePoly b₁₆ 8).eval (b₁₆ (8 + r)) = b₁₆ r := by
    intro r hr
    have hb_hi : b₁₆ (8 + r) = algebraMap F₈ F₁₆ 0 + algebraMap F₈ F₁₆ (e r) * u := by
      have h1 : ¬ (8 + r < 8) := by omega
      have h2 : 8 + r < 16 := by omega
      simp [b₁₆, phiLCH16Basis, h1, h2, mul_comm]
    rw [hb_hi, hs8_eq, eval_add, eval_pow, eval_X, hfrob16 0 (e r), hprefix8 r hr]
  have hseam_and_ρ : ∀ r ≤ 8,
      subspacePoly b₁₆ (8 + r) = (subspacePoly b₁₆ r).comp (subspacePoly b₁₆ 8) ∧
      (r < 8 → subspaceEvalConst b₁₆ (8 + r) = 1) := by
    intro r
    induction r with
    | zero =>
      intro _
      have h0 : subspacePoly b₁₆ 0 = X := rfl
      refine ⟨by rw [Nat.add_zero, h0, X_comp], ?_⟩
      intro _
      unfold subspaceEvalConst
      rw [Nat.add_zero, hs8_upper_basis 0 (by decide), hprefix8 0 (by decide),
        he.1 (by decide), map_one]
    | succ r ih =>
      intro hr8
      rcases ih (by omega) with ⟨hcomp_r, hρ_r_fn⟩
      have hρ_8r : subspaceEvalConst b₁₆ (8 + r) = 1 := hρ_r_fn (by omega)
      have hcomp_next :
          subspacePoly b₁₆ (8 + (r + 1)) = (subspacePoly b₁₆ (r + 1)).comp (subspacePoly b₁₆ 8) := by
        have hidx : 8 + (r + 1) = (8 + r) + 1 := by omega
        rw [hidx, subspacePoly_succ_eq b₁₆ (8 + r), subspacePoly_succ_eq b₁₆ r,
          hρ_8r, hρ_low r (by omega), C_1, one_mul, one_mul, hcomp_r, add_comp, pow_comp]
      refine ⟨hcomp_next, ?_⟩
      intro hr_lt
      unfold subspaceEvalConst
      rw [hcomp_next, eval_comp, hs8_upper_basis (r + 1) hr_lt]
      exact hρ_low (r + 1) hr_lt
  have hseam : ∀ r < 8,
      subspacePoly b₁₆ (8 + r) = (subspacePoly b₁₆ r).comp (subspacePoly b₁₆ 8) :=
    fun r hr => (hseam_and_ρ r (by omega)).1
  have hρ_all : ∀ j < 16, subspaceEvalConst b₁₆ j = 1 := by
    intro j hj
    by_cases hj8 : j < 8
    · exact hρ_low j hj8
    · have heq : j = 8 + (j - 8) := by omega
      rw [heq]
      exact (hseam_and_ρ (j - 8) (by omega)).2 (by omega)
  have hunit_all : ∀ j < 16,
      subspaceEvalConst b₁₆ j = 1 ∧
      subspaceDerivConst b₁₆ j = 1 ∧
      (subspacePoly b₁₆ j).derivative = 1 := by
    intro j hj
    have hκ : subspaceDerivConst b₁₆ j = 1 := by
      unfold subspaceDerivConst
      exact Finset.prod_eq_one (fun k hk => hρ_all k (lt_trans (Finset.mem_range.mp hk) hj))
    have hder : (subspacePoly b₁₆ j).derivative = 1 :=
      (subspacePoly_monic_additive_and_deriv b₁₆ j).2.2.2.2.2
        (fun k hk => hρ_all k (lt_trans hk hj))
    exact ⟨hρ_all j hj, hκ, hder⟩
  have hli16 : LinearIndependent (ZMod 2) (fun i : Fin 16 => b₁₆ i) :=
    linearIndependent_of_subspaceEvalConst_ne_zero b₁₆
      (fun j hj => by rw [hρ_all j hj]; exact one_ne_zero)
  have hadj : ∀ j < 15,
      let a := (subspacePoly b₁₆ j).eval (b₁₆ (j + 1))
      a ^ 2 + a = 1 := by
    intro j hj
    dsimp
    have h1 := hρ_all (j + 1) (by omega)
    unfold subspaceEvalConst at h1
    rw [subspacePoly_succ_eq b₁₆ j, hρ_all j (by omega), C_1, one_mul, eval_add, eval_pow] at h1
    exact h1
  -- Exact Submodule (ZMod 2) F₁₆ corresponding to Set.range (algebraMap F₈ F₁₆)
  let φ8_lin : F₈ →ₗ[ZMod 2] F₁₆ :=
    { toFun := algebraMap F₈ F₁₆
      map_add' := map_add _
      map_smul' := fun c x => by
        rcases zmod2_eq_zero_or_one c with rfl | rfl <;> simp }
  let F8_sub : Submodule (ZMod 2) F₁₆ := LinearMap.range φ8_lin
  have hfin_F8 : Module.finrank (ZMod 2) F₈ = 8 := by
    have _ : FiniteDimensional (ZMod 2) F₈ := Module.Finite.of_finite
    have hcard_eq := Module.natCard_eq_pow_finrank (K := ZMod 2) (V := F₈)
    rw [hcard, Nat.card_eq_fintype_card, ZMod.card] at hcard_eq
    have h2_8_eq : (2 ^ 8 : ℕ) = 256 := by norm_num
    rw [← h2_8_eq] at hcard_eq
    exact Nat.pow_right_injective (by decide : 1 < 2) hcard_eq.symm
  have _ : FiniteDimensional (ZMod 2) F₈ := Module.Finite.of_finite
  have _ : FiniteDimensional (ZMod 2) F8_sub := Module.Finite.range φ8_lin
  have hfin_F8_sub : Module.finrank (ZMod 2) F8_sub = 8 := by
    change Module.finrank (ZMod 2) (LinearMap.range φ8_lin) = 8
    rw [LinearMap.finrank_range_of_inj (RingHom.injective (algebraMap F₈ F₁₆)), hfin_F8]
  have hu_sq_mem : u ^ 2 + u ∈ Set.range (algebraMap F₈ F₁₆) := by
    refine ⟨α, ?_⟩
    rw [← sub_eq_add_char2] at hu
    exact (sub_eq_zero.mp hu).symm
  have hiff : ∀ n ≤ 16, ∀ j ≤ n,
      (∀ x ∈ subspaceSpan b₁₆ n,
        (subspacePoly b₁₆ j).eval x ∈ Set.range (algebraMap F₈ F₁₆)) ↔
      n - j ≤ 8 := by
    intro n hn j hjn
    constructor
    · intro himg
      have hli_n : LinearIndependent (ZMod 2) (fun i : Fin n => b₁₆ i) :=
        hli16.comp (Fin.castLE hn) (Fin.castLE_injective hn)
      have himg' : ∀ x ∈ subspaceSpan b₁₆ n, (subspacePoly b₁₆ j).eval x ∈ F8_sub := himg
      have hbnd := (subspace_stage_collapse_finrank_bound b₁₆ hli_n hjn F8_sub himg').1
      rwa [hfin_F8_sub] at hbnd
    · intro hnj
      have hsj_iter : subspacePoly b₁₆ j = iterFrobAdd j :=
        subspacePoly_eq_iterFrobAdd_of_unit b₁₆ j (fun k hk => hρ_all k (by omega))
      have hbasis_in : ∀ m < n, (subspacePoly b₁₆ j).eval (b₁₆ m) ∈ F8_sub := by
        intro m hm
        change (subspacePoly b₁₆ j).eval (b₁₆ m) ∈ Set.range (algebraMap F₈ F₁₆)
        rw [hsj_iter]
        by_cases hm8 : m < 8
        · rw [hprefix8 m hm8]
          exact iterFrobAdd_eval_mem_range (algebraMap F₈ F₁₆) j ⟨e m, rfl⟩
        · have hm_hi : b₁₆ m = u * algebraMap F₈ F₁₆ (e (m - 8)) := by
            have hlt16 : m < 16 := by omega
            simp [b₁₆, phiLCH16Basis, hm8, hlt16]
          rw [hm_hi]
          exact iterFrobAdd_mul_cantor_mem_range
            (algebraMap F₈ F₁₆) (algebraMap F₈ F₁₆) (fun a => ⟨a, rfl⟩)
            e he u hu_sq_mem (m - 8) (by omega) j (by omega)
      intro x hx
      change (subspacePoly b₁₆ j).eval x ∈ F8_sub
      refine Submodule.span_induction ?_ ?_ ?_ ?_ hx
      · rintro y ⟨m, hm, rfl⟩
        exact hbasis_in m hm
      · rw [(subspacePoly_monic_additive_and_deriv b₁₆ j).2.2.1]
        exact F8_sub.zero_mem
      · intro x₁ x₂ _ _ hx₁ hx₂
        rw [(subspacePoly_monic_additive_and_deriv b₁₆ j).2.2.2.1]
        exact F8_sub.add_mem hx₁ hx₂
      · intro c x₁ _ hx₁
        rw [subspacePoly_eval_zmod2_smul]
        exact F8_sub.smul_mem c hx₁
  exact ⟨hli16, hs8_eq, hs8_range, hseam, hunit_all, hadj, hiff⟩

private theorem pow_sq_step_field {F : Type*} [Field F] {m n : ℕ} (h : m * m = n) (a : F) :
    a ^ n = (a ^ m) ^ m := by
  subst h
  exact pow_mul a m m

private theorem mul_pow_field {F : Type*} [Field F] (n : ℕ) (a b : F) :
    (a * b) ^ n = a ^ n * b ^ n :=
  mul_pow a b n

private theorem one_pow_field {F : Type*} [Field F] (n : ℕ) :
    (1 : F) ^ n = 1 :=
  one_pow n

private theorem add_pow_two_pow_field
    {F : Type*} [Field F] [CharP F 2] (k n : ℕ) (hn : 2 ^ k = n) (a b : F) :
    (a + b) ^ n = a ^ n + b ^ n := by
  subst hn
  exact add_pow_two_pow_of_two_zero two_eq_zero_char2 k a b

private theorem eval_subspacePoly_eq_X_pow_add_X_field
    {F : Type*} [Field F] (b : ℕ → F) (j n : ℕ)
    (hs : subspacePoly b j = Polynomial.X ^ n + Polynomial.X) (x : F) :
    (subspacePoly b j).eval x = x ^ n + x := by
  rw [hs, eval_add, eval_pow, eval_X]

private theorem subspacePoly_eq_X_pow_add_X_of_unit_field
    {F : Type*} [Field F] [CharP F 2] (b : ℕ → F) (m j n : ℕ)
    (hj : 2 ^ m = j) (hn : 2 ^ j = n)
    (hunit : ∀ k < j, subspaceEvalConst b k = 1) :
    subspacePoly b j = Polynomial.X ^ n + Polynomial.X := by
  subst hj
  subst hn
  rw [subspacePoly_eq_iterFrobAdd_of_unit b (2 ^ m) hunit]
  exact iterFrobAdd_two_pow_char2 m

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
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have _ : CharP F₈ 2 := charP_two_of_algebra_zmod2
  have _ : CharP F₁₆ 2 := charP_two_of_algebra_zmod2
  have _ : CharP F₃₂ 2 := charP_two_of_algebra_zmod2
  have h2_32 : (2 : F₃₂) = 0 := two_eq_zero_char2
  intro δ u₃₂ δ₃₂ b₃₂
  rcases (artinSchreier_irreducible_and_frobenius hcard α hTr).2 u hu with ⟨hu256_16, hfrob16⟩
  have hu32_256 : u₃₂ ^ 256 = u₃₂ + 1 := by
    dsimp [u₃₂]
    rw [← map_pow, hu256_16, map_add, map_one]
  -- Frobenius action on v
  have hv_sq : v ^ 2 + v = algebraMap F₁₆ F₃₂ β := by
    calc
      v ^ 2 + v = (v ^ 2 + v + algebraMap F₁₆ F₃₂ β) + algebraMap F₁₆ F₃₂ β := by
        rw [add_assoc, add_self_eq_zero_char2, add_zero]
      _ = algebraMap F₁₆ F₃₂ β := by rw [hv, zero_add]
  have htele_v := frob_telescoping_char2 8 v
  rw [hv_sq] at htele_v
  have hmap_δ : (∑ r ∈ Finset.range 8, (algebraMap F₁₆ F₃₂ β) ^ (2 ^ r)) = δ₃₂ := by
    dsimp [δ₃₂, δ]
    simp [map_sum, map_pow]
  have h2_8_eq : (2 ^ 8 : ℕ) = 256 := by norm_num
  have h2_16_eq : (2 ^ 16 : ℕ) = 65536 := by norm_num
  have h256_sq_eq : (256 * 256 : ℕ) = 65536 := by norm_num
  have hv256_add : v ^ 256 + v = δ₃₂ := by
    rw [h2_8_eq, hmap_δ] at htele_v
    exact htele_v
  have hv256 : v ^ 256 = v + δ₃₂ := by
    calc
      v ^ 256 = (v ^ 256 + v) + v := by
        rw [add_assoc, add_self_eq_zero_char2, add_zero]
      _ = δ₃₂ + v := by rw [hv256_add]
      _ = v + δ₃₂ := add_comm δ₃₂ v
  have hδ32_256 : δ₃₂ ^ 256 = δ₃₂ + 1 := by
    rcases hδ with hδ_u | hδ_u1
    · have h_eq : δ₃₂ = u₃₂ := by dsimp [δ₃₂, u₃₂, δ]; rw [hδ_u]
      rw [h_eq, hu32_256]
    · have h_eq : δ₃₂ = u₃₂ + 1 := by dsimp [δ₃₂, u₃₂, δ]; rw [hδ_u1, map_add, map_one]
      rw [h_eq, add_pow_two_pow_field 8 256 h2_8_eq u₃₂ 1, hu32_256, one_pow_field 256]
  have hv65536 : v ^ 65536 = v + 1 := by
    rw [pow_sq_step_field h256_sq_eq v, hv256,
      add_pow_two_pow_field 8 256 h2_8_eq v δ₃₂, hv256, hδ32_256]
    calc
      (v + δ₃₂) + (δ₃₂ + 1) = v + 1 + (δ₃₂ + δ₃₂) := by ring
      _ = v + 1 := by rw [add_self_eq_zero_char2, add_zero]
  -- First 16 elements of b₃₂ are algebraMap F₁₆ F₃₂ (b₁₆ j)
  let b₁₆ := phiLCH16Basis e u
  have h16 := phiLCH16_seam_and_subfield_collapse hcard hfin₁₆ α hTr u hu e he
  rcases h16 with ⟨_, hs8_16, _, _, hunit16, _, _⟩
  have hprefix16 : ∀ j < 16, b₃₂ j = algebraMap F₁₆ F₃₂ (b₁₆ j) := by
    intro j hj
    by_cases hj8 : j < 8
    · simp [b₃₂, b₁₆, phiLCH32Basis, phiLCH16Basis, hj8, IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂]
    · simp [b₃₂, b₁₆, phiLCH32Basis, phiLCH16Basis, hj8, hj, u₃₂, map_mul,
        IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂]
  have hmap16 : ∀ r ≤ 16, subspacePoly b₃₂ r = (subspacePoly b₁₆ r).map (algebraMap F₁₆ F₃₂) :=
    subspacePoly_map_prefix (algebraMap F₁₆ F₃₂) b₁₆ b₃₂ 16 hprefix16
  have hρ_16 : ∀ j < 16, subspaceEvalConst b₃₂ j = 1 := by
    intro j hj
    unfold subspaceEvalConst
    rw [hmap16 j (by omega), hprefix16 j hj, eval_map, eval₂_at_apply]
    change algebraMap F₁₆ F₃₂ (subspaceEvalConst b₁₆ j) = 1
    rw [(hunit16 j hj).1, map_one]
  have hs8_32 : subspacePoly b₃₂ 8 = X ^ 256 + X :=
    subspacePoly_eq_X_pow_add_X_of_unit_field b₃₂ 3 8 256 (by norm_num) h2_8_eq
      (fun k hk => hρ_16 k (by omega))
  have hs16_32 : subspacePoly b₃₂ 16 = X ^ 65536 + X :=
    subspacePoly_eq_X_pow_add_X_of_unit_field b₃₂ 4 16 65536 (by norm_num) h2_16_eq hρ_16
  -- Explicit evaluations on W24 elements
  have hfrob8_32 : ∀ a : F₈, (algebraMap F₈ F₃₂ a) ^ 256 = algebraMap F₈ F₃₂ a := by
    intro a
    rw [← map_pow, pow_256_eq_self_of_card_256 hcard a]
  have hfrob8_65536 : ∀ a : F₈, (algebraMap F₈ F₃₂ a) ^ 65536 = algebraMap F₈ F₃₂ a := by
    intro a
    rw [pow_sq_step_field h256_sq_eq (algebraMap F₈ F₃₂ a), hfrob8_32, hfrob8_32]
  have hu32_65536 : u₃₂ ^ 65536 = u₃₂ := by
    rw [pow_sq_step_field h256_sq_eq u₃₂, hu32_256,
      add_pow_two_pow_field 8 256 h2_8_eq u₃₂ 1, hu32_256,
      one_pow_field 256, add_assoc, add_self_eq_zero_char2, add_zero]
  have hW24_eval : ∀ a₀ a₁ a₂ : F₈,
      let x := algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ + algebraMap F₈ F₃₂ a₂ * v
      (subspacePoly b₃₂ 8).eval x =
        algebraMap F₁₆ F₃₂ (algebraMap F₈ F₁₆ a₁ + algebraMap F₈ F₁₆ a₂ * δ) ∧
      (subspacePoly b₃₂ 16).eval x = algebraMap F₈ F₃₂ a₂ := by
    intro a₀ a₁ a₂
    dsimp
    set x := algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ + algebraMap F₈ F₃₂ a₂ * v
    have hx256 : x ^ 256 =
        algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * (u₃₂ + 1) +
          algebraMap F₈ F₃₂ a₂ * (v + δ₃₂) := by
      dsimp [x]
      rw [add_pow_two_pow_field 8 256 h2_8_eq
        (algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂) (algebraMap F₈ F₃₂ a₂ * v),
        add_pow_two_pow_field 8 256 h2_8_eq
          (algebraMap F₈ F₃₂ a₀) (algebraMap F₈ F₃₂ a₁ * u₃₂),
        mul_pow_field 256, mul_pow_field 256,
        hfrob8_32, hfrob8_32, hfrob8_32, hu32_256, hv256]
    have hs8_x : (subspacePoly b₃₂ 8).eval x =
        algebraMap F₁₆ F₃₂ (algebraMap F₈ F₁₆ a₁ + algebraMap F₈ F₁₆ a₂ * δ) := by
      rw [eval_subspacePoly_eq_X_pow_add_X_field b₃₂ 8 256 hs8_32 x, hx256]
      dsimp [x]
      rw [map_add, map_mul, ← IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂,
        ← IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂]
      change _ = algebraMap F₈ F₃₂ a₁ + algebraMap F₈ F₃₂ a₂ * δ₃₂
      calc
        (algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * (u₃₂ + 1) +
            algebraMap F₈ F₃₂ a₂ * (v + δ₃₂)) +
          (algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ + algebraMap F₈ F₃₂ a₂ * v)
          = (algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₀) +
              (algebraMap F₈ F₃₂ a₁ * u₃₂ + algebraMap F₈ F₃₂ a₁ * u₃₂) +
              (algebraMap F₈ F₃₂ a₂ * v + algebraMap F₈ F₃₂ a₂ * v) +
              (algebraMap F₈ F₃₂ a₁ + algebraMap F₈ F₃₂ a₂ * δ₃₂) := by ring
        _ = algebraMap F₈ F₃₂ a₁ + algebraMap F₈ F₃₂ a₂ * δ₃₂ := by
            rw [add_self_eq_zero_char2, zero_add, add_self_eq_zero_char2, zero_add,
              add_self_eq_zero_char2, zero_add]
    have hx65536 : x ^ 65536 =
        algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ +
          algebraMap F₈ F₃₂ a₂ * (v + 1) := by
      dsimp [x]
      rw [add_pow_two_pow_field 16 65536 h2_16_eq
        (algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂) (algebraMap F₈ F₃₂ a₂ * v),
        add_pow_two_pow_field 16 65536 h2_16_eq
          (algebraMap F₈ F₃₂ a₀) (algebraMap F₈ F₃₂ a₁ * u₃₂),
        mul_pow_field 65536, mul_pow_field 65536,
        hfrob8_65536, hfrob8_65536, hfrob8_65536, hu32_65536, hv65536]
    have hs16_x : (subspacePoly b₃₂ 16).eval x = algebraMap F₈ F₃₂ a₂ := by
      rw [eval_subspacePoly_eq_X_pow_add_X_field b₃₂ 16 65536 hs16_32 x, hx65536]
      dsimp [x]
      calc
        (algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ +
            algebraMap F₈ F₃₂ a₂ * (v + 1)) +
          (algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ + algebraMap F₈ F₃₂ a₂ * v)
          = (algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₀) +
              (algebraMap F₈ F₃₂ a₁ * u₃₂ + algebraMap F₈ F₃₂ a₁ * u₃₂) +
              (algebraMap F₈ F₃₂ a₂ * v + algebraMap F₈ F₃₂ a₂ * v) +
              algebraMap F₈ F₃₂ a₂ := by ring
        _ = algebraMap F₈ F₃₂ a₂ := by
            rw [add_self_eq_zero_char2, zero_add, add_self_eq_zero_char2, zero_add,
              add_self_eq_zero_char2, zero_add]
    exact ⟨hs8_x, hs16_x⟩
  -- Top 8 basis elements b₃₂ (16 + r) = v * e_r give ρ_{16+r} = 1, proving ZMod 2 independence
  have hs16_top_basis : ∀ r < 8, (subspacePoly b₃₂ 16).eval (b₃₂ (16 + r)) = b₃₂ r := by
    intro r hr
    have hb_top : b₃₂ (16 + r) =
        algebraMap F₈ F₃₂ 0 + algebraMap F₈ F₃₂ 0 * u₃₂ + algebraMap F₈ F₃₂ (e r) * v := by
      have h1 : ¬ (16 + r < 8) := by omega
      have h2 : ¬ (16 + r < 16) := by omega
      have h3 : 16 + r < 24 := by omega
      simp [b₃₂, phiLCH32Basis, h1, h2, h3, mul_comm]
    have hb_low : b₃₂ r = algebraMap F₈ F₃₂ (e r) := by
      simp [b₃₂, phiLCH32Basis, hr]
    rw [hb_top, (hW24_eval 0 0 (e r)).2, hb_low]
  have hseam16_and_ρ : ∀ r ≤ 8,
      subspacePoly b₃₂ (16 + r) = (subspacePoly b₃₂ r).comp (subspacePoly b₃₂ 16) ∧
      (r < 8 → subspaceEvalConst b₃₂ (16 + r) = 1) := by
    intro r
    induction r with
    | zero =>
      intro _
      have h0 : subspacePoly b₃₂ 0 = X := rfl
      refine ⟨by rw [Nat.add_zero, h0, X_comp], ?_⟩
      intro _
      unfold subspaceEvalConst
      rw [Nat.add_zero, hs16_top_basis 0 (by decide)]
      simp [b₃₂, phiLCH32Basis, he.1 (by decide)]
    | succ r ih =>
      intro hr8
      rcases ih (by omega) with ⟨hcomp_r, hρ_r_fn⟩
      have hρ_16r : subspaceEvalConst b₃₂ (16 + r) = 1 := hρ_r_fn (by omega)
      have hcomp_next :
          subspacePoly b₃₂ (16 + (r + 1)) = (subspacePoly b₃₂ (r + 1)).comp (subspacePoly b₃₂ 16) := by
        have hidx : 16 + (r + 1) = (16 + r) + 1 := by omega
        rw [hidx, subspacePoly_succ_eq b₃₂ (16 + r), subspacePoly_succ_eq b₃₂ r,
          hρ_16r, hρ_16 r (by omega), C_1, one_mul, one_mul, hcomp_r, add_comp, pow_comp]
      refine ⟨hcomp_next, ?_⟩
      intro hr_lt
      unfold subspaceEvalConst
      rw [hcomp_next, eval_comp, hs16_top_basis (r + 1) hr_lt]
      exact hρ_16 (r + 1) (by omega)
  have hρ_24 : ∀ j < 24, subspaceEvalConst b₃₂ j = 1 := by
    intro j hj
    by_cases hj16 : j < 16
    · exact hρ_16 j hj16
    · have heq : j = 16 + (j - 16) := by omega
      rw [heq]
      exact (hseam16_and_ρ (j - 16) (by omega)).2 (by omega)
  have hli24 : LinearIndependent (ZMod 2) (fun i : Fin 24 => b₃₂ i) :=
    linearIndependent_of_subspaceEvalConst_ne_zero b₃₂
      (fun j hj => by rw [hρ_24 j hj]; exact one_ne_zero)
  -- Boundary witness s_16(u₃₂ * v) = u₃₂ ∉ F₈
  have hs16_uv : (subspacePoly b₃₂ 16).eval (u₃₂ * v) = u₃₂ := by
    rw [eval_subspacePoly_eq_X_pow_add_X_field b₃₂ 16 65536 hs16_32 (u₃₂ * v),
      mul_pow_field 65536, hu32_65536, hv65536]
    calc
      u₃₂ * (v + 1) + u₃₂ * v = (u₃₂ * v + u₃₂ * v) + u₃₂ := by ring
      _ = u₃₂ := by rw [add_self_eq_zero_char2, zero_add]
  have hu32_not_F8 : u₃₂ ∉ Set.range (algebraMap F₈ F₃₂) := by
    rintro ⟨c, hc⟩
    have hc256 := hfrob8_32 c
    rw [hc, hu32_256] at hc256
    simp at hc256
  -- Exact W24 characterization: s_16(x) ∈ F₈ ↔ x ∈ W24Set
  have hu_not_F8 : u ∉ Set.range (algebraMap F₈ F₁₆) := by
    rintro ⟨c, hc⟩
    apply hu32_not_F8
    refine ⟨c, ?_⟩
    rw [IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂, hc]
  have hdecomp16 := quadratic_ext_decomp hfin₁₆ u hu_not_F8
  have hfrob16_65536 : ∀ w : F₁₆, (algebraMap F₁₆ F₃₂ w) ^ 65536 = algebraMap F₁₆ F₃₂ w := by
    intro w
    rcases hdecomp16 w with ⟨a₀, a₁, rfl⟩
    rw [map_add, map_mul, ← IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂,
      ← IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂]
    rw [add_pow_two_pow_field 16 65536 h2_16_eq
      (algebraMap F₈ F₃₂ a₀) (algebraMap F₈ F₃₂ a₁ * u₃₂),
      mul_pow_field 65536, hfrob8_65536, hfrob8_65536, hu32_65536]
  have hv_not_F16 : v ∉ Set.range (algebraMap F₁₆ F₃₂) := by
    rintro ⟨w, hw⟩
    have hw65536 := hfrob16_65536 w
    rw [hw, hv65536] at hw65536
    simp at hw65536
  have hdecomp32 := quadratic_ext_decomp hfin₃₂ v hv_not_F16
  have hW24_s8 : ∀ x ∈ W24Set F₈ u₃₂ v,
      (subspacePoly b₃₂ 8).eval x ∈ Set.range (algebraMap F₁₆ F₃₂) := by
    rintro x ⟨a₀, a₁, a₂, rfl⟩
    exact ⟨_, (hW24_eval a₀ a₁ a₂).1.symm⟩
  have hW24_iff : ∀ x : F₃₂,
      (subspacePoly b₃₂ 16).eval x ∈ Set.range (algebraMap F₈ F₃₂) ↔
        x ∈ W24Set F₈ u₃₂ v := by
    intro x
    constructor
    · intro hmem
      rcases hdecomp32 x with ⟨w₀, w₁, rfl⟩
      rcases hdecomp16 w₀ with ⟨a₀, a₁, rfl⟩
      rcases hdecomp16 w₁ with ⟨a₂, a₃, rfl⟩
      have hx_eq :
          algebraMap F₁₆ F₃₂ (algebraMap F₈ F₁₆ a₀ + algebraMap F₈ F₁₆ a₁ * u) +
            algebraMap F₁₆ F₃₂ (algebraMap F₈ F₁₆ a₂ + algebraMap F₈ F₁₆ a₃ * u) * v =
          (algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ + algebraMap F₈ F₃₂ a₂ * v) +
            algebraMap F₈ F₃₂ a₃ * (u₃₂ * v) := by
        simp only [map_add, map_mul, ← IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂]
        dsimp [u₃₂]
        ring
      rw [hx_eq, (subspacePoly_monic_additive_and_deriv b₃₂ 16).2.2.2.1,
        (hW24_eval a₀ a₁ a₂).2] at hmem
      have hs16_a3uv :
          (subspacePoly b₃₂ 16).eval (algebraMap F₈ F₃₂ a₃ * (u₃₂ * v)) =
            algebraMap F₈ F₃₂ a₃ * u₃₂ := by
        have huv' : (u₃₂ * v) ^ 65536 + u₃₂ * v = u₃₂ := by
          rw [← eval_subspacePoly_eq_X_pow_add_X_field b₃₂ 16 65536 hs16_32 (u₃₂ * v), hs16_uv]
        rw [eval_subspacePoly_eq_X_pow_add_X_field b₃₂ 16 65536 hs16_32,
          mul_pow_field 65536, hfrob8_65536 a₃, ← mul_add, huv']
      rw [hs16_a3uv] at hmem
      rcases hmem with ⟨c, hc⟩
      have ha3_zero : a₃ = 0 := by
        by_contra ha3
        apply hu32_not_F8
        refine ⟨(c + a₂) / a₃, ?_⟩
        have hmul : algebraMap F₈ F₃₂ a₃ ≠ 0 := by
          intro h0
          exact ha3 ((RingHom.injective (algebraMap F₈ F₃₂)) (by simpa using h0))
        apply mul_left_cancel₀ hmul
        calc
          algebraMap F₈ F₃₂ a₃ * algebraMap F₈ F₃₂ ((c + a₂) / a₃)
            = algebraMap F₈ F₃₂ (a₃ * ((c + a₂) / a₃)) := (map_mul _ _ _).symm
          _ = algebraMap F₈ F₃₂ (c + a₂) := by
              congr 1
              field_simp [ha3]
          _ = algebraMap F₈ F₃₂ c + algebraMap F₈ F₃₂ a₂ := map_add _ _ _
          _ = (algebraMap F₈ F₃₂ a₂ + algebraMap F₈ F₃₂ a₃ * u₃₂) + algebraMap F₈ F₃₂ a₂ := by
              rw [hc]
          _ = algebraMap F₈ F₃₂ a₃ * u₃₂ := by
              calc
                (algebraMap F₈ F₃₂ a₂ + algebraMap F₈ F₃₂ a₃ * u₃₂) + algebraMap F₈ F₃₂ a₂
                  = (algebraMap F₈ F₃₂ a₂ + algebraMap F₈ F₃₂ a₂) + algebraMap F₈ F₃₂ a₃ * u₃₂ := by
                    ring
                _ = algebraMap F₈ F₃₂ a₃ * u₃₂ := by
                    rw [add_self_eq_zero_char2, zero_add]
      refine ⟨a₀, a₁, a₂, ?_⟩
      rw [hx_eq, ha3_zero, map_zero, zero_mul, add_zero]
    · rintro ⟨a₀, a₁, a₂, rfl⟩
      exact ⟨a₂, (hW24_eval a₀ a₁ a₂).2.symm⟩
  exact ⟨⟨hv256, hv65536⟩, hli24, ⟨hs8_32, hs16_32⟩, hW24_eval, hW24_s8, hW24_iff,
    ⟨hs16_uv, hu32_not_F8⟩⟩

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
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have _ : CharP F₈ 2 := charP_two_of_algebra_zmod2
  have _ : CharP F₁₆ 2 := charP_two_of_algebra_zmod2
  have _ : CharP F₃₂ 2 := charP_two_of_algebra_zmod2
  intro u₃₂ b₃₂
  have hq := phiLCH32_quartic_frobenius_and_W24_maps hcard hfin₁₆ hfin₃₂ α hTr u hu β hδ v hv e he
  rcases hq with ⟨⟨hv256, hv65536⟩, hli24, ⟨hs8_32, hs16_32⟩, hW24_eval, _, _, _⟩
  let b₁₆ := phiLCH16Basis e u
  have h16 := phiLCH16_seam_and_subfield_collapse hcard hfin₁₆ α hTr u hu e he
  rcases h16 with ⟨_, _, _, _, hunit16, _, _⟩
  rcases cantorChain_unit_normalized_and_independent e he with ⟨he_li, _⟩
  have hprefix16 : ∀ j < 16, b₃₂ j = algebraMap F₁₆ F₃₂ (b₁₆ j) := by
    intro j hj
    by_cases hj8 : j < 8
    · simp [b₃₂, b₁₆, phiLCH32Basis, phiLCH16Basis, hj8, IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂]
    · simp [b₃₂, b₁₆, phiLCH32Basis, phiLCH16Basis, hj8, hj, u₃₂, map_mul,
        IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂]
  have hmap16 : ∀ r ≤ 16, subspacePoly b₃₂ r = (subspacePoly b₁₆ r).map (algebraMap F₁₆ F₃₂) :=
    subspacePoly_map_prefix (algebraMap F₁₆ F₃₂) b₁₆ b₃₂ 16 hprefix16
  have hρ_16 : ∀ j < 16, subspaceEvalConst b₃₂ j = 1 := by
    intro j hj
    unfold subspaceEvalConst
    rw [hmap16 j (by omega), hprefix16 j hj, eval_map, eval₂_at_apply]
    change algebraMap F₁₆ F₃₂ (subspaceEvalConst b₁₆ j) = 1
    rw [(hunit16 j hj).1, map_one]
  have hs16_top_basis : ∀ r < 8, (subspacePoly b₃₂ 16).eval (b₃₂ (16 + r)) = b₃₂ r := by
    intro r hr
    have hb_top : b₃₂ (16 + r) =
        algebraMap F₈ F₃₂ 0 + algebraMap F₈ F₃₂ 0 * u₃₂ + algebraMap F₈ F₃₂ (e r) * v := by
      have h1 : ¬ (16 + r < 8) := by omega
      have h2 : ¬ (16 + r < 16) := by omega
      have h3 : 16 + r < 24 := by omega
      simp [b₃₂, phiLCH32Basis, h1, h2, h3, mul_comm]
    have hb_low : b₃₂ r = algebraMap F₈ F₃₂ (e r) := by
      simp [b₃₂, phiLCH32Basis, hr]
    rw [hb_top, (hW24_eval 0 0 (e r)).2, hb_low]
  have hseam16_and_ρ : ∀ r ≤ 8,
      subspacePoly b₃₂ (16 + r) = (subspacePoly b₃₂ r).comp (subspacePoly b₃₂ 16) ∧
      (r < 8 → subspaceEvalConst b₃₂ (16 + r) = 1) := by
    intro r
    induction r with
    | zero =>
      intro _
      have h0 : subspacePoly b₃₂ 0 = X := rfl
      refine ⟨by rw [Nat.add_zero, h0, X_comp], ?_⟩
      intro _
      unfold subspaceEvalConst
      rw [Nat.add_zero, hs16_top_basis 0 (by decide)]
      simp [b₃₂, phiLCH32Basis, he.1 (by decide)]
    | succ r ih =>
      intro hr8
      rcases ih (by omega) with ⟨hcomp_r, hρ_r_fn⟩
      have hρ_16r : subspaceEvalConst b₃₂ (16 + r) = 1 := hρ_r_fn (by omega)
      have hcomp_next :
          subspacePoly b₃₂ (16 + (r + 1)) = (subspacePoly b₃₂ (r + 1)).comp (subspacePoly b₃₂ 16) := by
        have hidx : 16 + (r + 1) = (16 + r) + 1 := by omega
        rw [hidx, subspacePoly_succ_eq b₃₂ (16 + r), subspacePoly_succ_eq b₃₂ r,
          hρ_16r, hρ_16 r (by omega), C_1, one_mul, one_mul, hcomp_r, add_comp, pow_comp]
      refine ⟨hcomp_next, ?_⟩
      intro hr_lt
      unfold subspaceEvalConst
      rw [hcomp_next, eval_comp, hs16_top_basis (r + 1) hr_lt]
      exact hρ_16 (r + 1) (by omega)
  have hρ_all : ∀ j < 24, subspaceEvalConst b₃₂ j = 1 := by
    intro j hj
    by_cases hj16 : j < 16
    · exact hρ_16 j hj16
    · have heq : j = 16 + (j - 16) := by omega
      rw [heq]
      exact (hseam16_and_ρ (j - 16) (by omega)).2 (by omega)
  have hs_iter : ∀ j ≤ 24, subspacePoly b₃₂ j = iterFrobAdd j :=
    fun j hj => subspacePoly_eq_iterFrobAdd_of_unit b₃₂ j (fun k hk => hρ_all k (by omega))
  have hseams : ∀ r < 8,
      subspacePoly b₃₂ (8 + r) = (subspacePoly b₃₂ r).comp (subspacePoly b₃₂ 8) ∧
      subspacePoly b₃₂ (16 + r) = (subspacePoly b₃₂ r).comp (subspacePoly b₃₂ 16) := by
    intro r hr
    constructor
    · rw [hs_iter (8 + r) (by omega), hs_iter r (by omega), hs_iter 8 (by decide),
        Nat.add_comm 8 r, iterFrobAdd_add_comp]
    · rw [hs_iter (16 + r) (by omega), hs_iter r (by omega), hs_iter 16 (by decide),
        Nat.add_comm 16 r, iterFrobAdd_add_comp]
  have hunit_all : ∀ j < 24,
      subspaceEvalConst b₃₂ j = 1 ∧
      subspaceDerivConst b₃₂ j = 1 ∧
      (subspacePoly b₃₂ j).derivative = 1 := by
    intro j hj
    have hκ : subspaceDerivConst b₃₂ j = 1 := by
      unfold subspaceDerivConst
      exact Finset.prod_eq_one (fun k hk => hρ_all k (lt_trans (Finset.mem_range.mp hk) hj))
    have hder : (subspacePoly b₃₂ j).derivative = 1 :=
      (subspacePoly_monic_additive_and_deriv b₃₂ j).2.2.2.2.2
        (fun k hk => hρ_all k (lt_trans hk hj))
    exact ⟨hρ_all j hj, hκ, hder⟩
  have hadj : ∀ j < 23,
      let a := (subspacePoly b₃₂ j).eval (b₃₂ (j + 1))
      a ^ 2 + a = 1 := by
    intro j hj
    dsimp
    have h1 := hρ_all (j + 1) (by omega)
    unfold subspaceEvalConst at h1
    rw [subspacePoly_succ_eq b₃₂ j, hρ_all j (by omega), C_1, one_mul, eval_add, eval_pow] at h1
    exact h1
  -- Submodules F8_sub and F16_sub of F₃₂ over ZMod 2
  let φ8_lin : F₈ →ₗ[ZMod 2] F₃₂ :=
    { toFun := algebraMap F₈ F₃₂
      map_add' := map_add _
      map_smul' := fun c x => by
        rcases zmod2_eq_zero_or_one c with rfl | rfl <;> simp }
  let φ16_lin : F₁₆ →ₗ[ZMod 2] F₃₂ :=
    { toFun := algebraMap F₁₆ F₃₂
      map_add' := map_add _
      map_smul' := fun c x => by
        rcases zmod2_eq_zero_or_one c with rfl | rfl <;> simp }
  let F8_sub : Submodule (ZMod 2) F₃₂ := LinearMap.range φ8_lin
  let F16_sub : Submodule (ZMod 2) F₃₂ := LinearMap.range φ16_lin
  have _ : FiniteDimensional (ZMod 2) F₈ := Module.Finite.of_finite
  have _ : FiniteDimensional F₈ F₁₆ :=
    FiniteDimensional.of_finrank_eq_succ (by omega : Module.finrank F₈ F₁₆ = 1 + 1)
  have _ : FiniteDimensional (ZMod 2) F₁₆ := Module.Finite.trans F₈ F₁₆
  have _ : FiniteDimensional (ZMod 2) F8_sub := Module.Finite.range φ8_lin
  have _ : FiniteDimensional (ZMod 2) F16_sub := Module.Finite.range φ16_lin
  have hfin_F8 : Module.finrank (ZMod 2) F₈ = 8 := by
    have hcard_eq := Module.natCard_eq_pow_finrank (K := ZMod 2) (V := F₈)
    rw [hcard, Nat.card_eq_fintype_card, ZMod.card] at hcard_eq
    have h2_8_eq : (2 ^ 8 : ℕ) = 256 := by norm_num
    rw [← h2_8_eq] at hcard_eq
    exact Nat.pow_right_injective (by decide : 1 < 2) hcard_eq.symm
  have hfin_F16 : Module.finrank (ZMod 2) F₁₆ = 16 := by
    rw [← Module.finrank_mul_finrank (ZMod 2) F₈ F₁₆, hfin_F8, hfin₁₆]
  have hfin_F8_sub : Module.finrank (ZMod 2) F8_sub = 8 := by
    change Module.finrank (ZMod 2) (LinearMap.range φ8_lin) = 8
    rw [LinearMap.finrank_range_of_inj (RingHom.injective (algebraMap F₈ F₃₂)), hfin_F8]
  have hfin_F16_sub : Module.finrank (ZMod 2) F16_sub = 16 := by
    change Module.finrank (ZMod 2) (LinearMap.range φ16_lin) = 16
    rw [LinearMap.finrank_range_of_inj (RingHom.injective (algebraMap F₁₆ F₃₂)), hfin_F16]
  let δ := ∑ r ∈ Finset.range 8, β ^ (2 ^ r)
  let δ₃₂ := algebraMap F₁₆ F₃₂ δ
  have hu32_sq_mem : u₃₂ ^ 2 + u₃₂ ∈ Set.range (algebraMap F₈ F₃₂) := by
    refine ⟨α, ?_⟩
    dsimp [u₃₂]
    rw [IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂, ← map_pow, ← map_add]
    congr 1
    have hu' := hu
    rw [← sub_eq_add_char2] at hu'
    exact (sub_eq_zero.mp hu').symm
  have hδ32_sq_mem : δ₃₂ ^ 2 + δ₃₂ ∈ Set.range (algebraMap F₈ F₃₂) := by
    rcases hδ with hδ_u | hδ_u1
    · have h_eq : δ₃₂ = u₃₂ := by dsimp [δ₃₂, u₃₂, δ]; rw [hδ_u]
      rwa [h_eq]
    · have h_eq : δ₃₂ = u₃₂ + 1 := by dsimp [δ₃₂, u₃₂, δ]; rw [hδ_u1, map_add, map_one]
      have hsq_eq : δ₃₂ ^ 2 + δ₃₂ = u₃₂ ^ 2 + u₃₂ := by
        rw [h_eq, add_sq_char2, one_pow]
        calc
          (u₃₂ ^ 2 + 1) + (u₃₂ + 1) = (u₃₂ ^ 2 + u₃₂) + (1 + 1) := by ring
          _ = u₃₂ ^ 2 + u₃₂ := by rw [add_self_eq_zero_char2, add_zero]
      rwa [hsq_eq]
  have hv_sq_mem : v ^ 2 + v ∈ Set.range (algebraMap F₁₆ F₃₂) := by
    refine ⟨β, ?_⟩
    have hv' := hv
    rw [← sub_eq_add_char2] at hv'
    exact (sub_eq_zero.mp hv').symm
  -- W24Set is closed under ZMod 2 submodule operations
  let W24_sub : Submodule (ZMod 2) F₃₂ :=
    { carrier := W24Set F₈ u₃₂ v
      zero_mem' := ⟨0, 0, 0, by simp⟩
      add_mem' := by
        rintro _ _ ⟨a₀, a₁, a₂, rfl⟩ ⟨b₀, b₁, b₂, rfl⟩
        refine ⟨a₀ + b₀, a₁ + b₁, a₂ + b₂, ?_⟩
        simp only [map_add]
        ring
      smul_mem' := by
        rintro c x ⟨a₀, a₁, a₂, rfl⟩
        rcases zmod2_eq_zero_or_one c with rfl | rfl
        · exact ⟨0, 0, 0, by simp⟩
        · exact ⟨a₀, a₁, a₂, by simp⟩ }
  refine ⟨hseams, hunit_all, hadj, ?_⟩
  intro n hn
  have hVn_W24 : (subspaceSpan b₃₂ n : Set F₃₂) ⊆ W24Set F₈ u₃₂ v := by
    change subspaceSpan b₃₂ n ≤ W24_sub
    unfold subspaceSpan
    rw [Submodule.span_le]
    rintro y ⟨m, hm, rfl⟩
    have hmn : m < n := Set.mem_Iio.mp hm
    by_cases hm8 : m < 8
    · exact ⟨e m, 0, 0, by simp [b₃₂, phiLCH32Basis, hm8]⟩
    · by_cases hm16 : m < 16
      · exact ⟨0, e (m - 8), 0, by simp [b₃₂, phiLCH32Basis, hm8, hm16, mul_comm]⟩
      · have hm24 : m < 24 := by omega
        exact ⟨0, 0, e (m - 16), by simp [b₃₂, phiLCH32Basis, hm8, hm16, hm24, mul_comm]⟩
  refine ⟨hVn_W24, ?_⟩
  intro j hjn
  have hli_n : LinearIndependent (ZMod 2) (fun i : Fin n => b₃₂ i) :=
    hli24.comp (Fin.castLE hn) (Fin.castLE_injective hn)
  have hsj_iter : subspacePoly b₃₂ j = iterFrobAdd j := hs_iter j (by omega)
  -- First iff: s_j(V_n) ⊆ F₈ ↔ n - j ≤ 8
  have hiff_F8 :
      (∀ x ∈ subspaceSpan b₃₂ n,
        (subspacePoly b₃₂ j).eval x ∈ Set.range (algebraMap F₈ F₃₂)) ↔
      n - j ≤ 8 := by
    constructor
    · intro himg
      have hbnd := (subspace_stage_collapse_finrank_bound b₃₂ hli_n hjn F8_sub himg).1
      rwa [hfin_F8_sub] at hbnd
    · intro hnj
      have hbasis_F8 : ∀ m < n, (subspacePoly b₃₂ j).eval (b₃₂ m) ∈ F8_sub := by
        intro m hm
        change (subspacePoly b₃₂ j).eval (b₃₂ m) ∈ Set.range (algebraMap F₈ F₃₂)
        rw [hsj_iter]
        by_cases hm8 : m < 8
        · have hb_m : b₃₂ m = algebraMap F₈ F₃₂ (e m) := by simp [b₃₂, phiLCH32Basis, hm8]
          rw [hb_m]
          exact iterFrobAdd_eval_mem_range (algebraMap F₈ F₃₂) j ⟨e m, rfl⟩
        · by_cases hm16 : m < 16
          · have hb_m : b₃₂ m = u₃₂ * algebraMap F₈ F₃₂ (e (m - 8)) := by
              simp [b₃₂, phiLCH32Basis, hm8, hm16]
            rw [hb_m]
            exact iterFrobAdd_mul_cantor_mem_range
              (algebraMap F₈ F₃₂) (algebraMap F₈ F₃₂) (fun a => ⟨a, rfl⟩)
              e he u₃₂ hu32_sq_mem (m - 8) (by omega) j (by omega)
          · have hm24 : m < 24 := by omega
            have hb_m : b₃₂ m =
                algebraMap F₈ F₃₂ 0 + algebraMap F₈ F₃₂ 0 * u₃₂ +
                  algebraMap F₈ F₃₂ (e (m - 16)) * v := by
              simp [b₃₂, phiLCH32Basis, hm8, hm16, hm24, mul_comm]
            have hj_ge8 : 8 ≤ j := by omega
            have hj_split : j = (j - 8) + 8 := by omega
            rw [hj_split, iterFrobAdd_add_comp, eval_comp, ← hs_iter 8 (by decide), hb_m,
              (hW24_eval 0 0 (e (m - 16))).1]
            simp only [map_zero, zero_add, map_mul, ← IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂]
            change (iterFrobAdd (j - 8)).eval (algebraMap F₈ F₃₂ (e (m - 16)) * δ₃₂) ∈ _
            rw [mul_comm]
            exact iterFrobAdd_mul_cantor_mem_range
              (algebraMap F₈ F₃₂) (algebraMap F₈ F₃₂) (fun a => ⟨a, rfl⟩)
              e he δ₃₂ hδ32_sq_mem (m - 16) (by omega) (j - 8) (by omega)
      intro x hx
      change (subspacePoly b₃₂ j).eval x ∈ F8_sub
      refine Submodule.span_induction ?_ ?_ ?_ ?_ hx
      · rintro y ⟨m, hm, rfl⟩; exact hbasis_F8 m hm
      · rw [(subspacePoly_monic_additive_and_deriv b₃₂ j).2.2.1]; exact F8_sub.zero_mem
      · intro x₁ x₂ _ _ hx₁ hx₂
        rw [(subspacePoly_monic_additive_and_deriv b₃₂ j).2.2.2.1]
        exact F8_sub.add_mem hx₁ hx₂
      · intro c x₁ _ hx₁
        rw [subspacePoly_eval_zmod2_smul]
        exact F8_sub.smul_mem c hx₁
  -- Second iff: s_j(V_n) ⊆ F₁₆ ↔ n - j ≤ 16
  have hiff_F16 :
      (∀ x ∈ subspaceSpan b₃₂ n,
        (subspacePoly b₃₂ j).eval x ∈ Set.range (algebraMap F₁₆ F₃₂)) ↔
      n - j ≤ 16 := by
    constructor
    · intro himg
      have hbnd := (subspace_stage_collapse_finrank_bound b₃₂ hli_n hjn F16_sub himg).1
      rwa [hfin_F16_sub] at hbnd
    · intro hnj
      have hbasis_F16 : ∀ m < n, (subspacePoly b₃₂ j).eval (b₃₂ m) ∈ F16_sub := by
        intro m hm
        change (subspacePoly b₃₂ j).eval (b₃₂ m) ∈ Set.range (algebraMap F₁₆ F₃₂)
        rw [hsj_iter]
        by_cases hm16 : m < 16
        · rw [hprefix16 m hm16]
          exact iterFrobAdd_eval_mem_range (algebraMap F₁₆ F₃₂) j ⟨b₁₆ m, rfl⟩
        · have hm8 : ¬ (m < 8) := by omega
          have hm24 : m < 24 := by omega
          have hb_m : b₃₂ m = v * algebraMap F₈ F₃₂ (e (m - 16)) := by
            simp [b₃₂, phiLCH32Basis, hm8, hm16, hm24]
          rw [hb_m]
          exact iterFrobAdd_mul_cantor_mem_range
            (algebraMap F₈ F₃₂) (algebraMap F₁₆ F₃₂)
            (fun a => ⟨algebraMap F₈ F₁₆ a, (IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂ a).symm⟩)
            e he v hv_sq_mem (m - 16) (by omega) j (by omega)
      intro x hx
      change (subspacePoly b₃₂ j).eval x ∈ F16_sub
      refine Submodule.span_induction ?_ ?_ ?_ ?_ hx
      · rintro y ⟨m, hm, rfl⟩; exact hbasis_F16 m hm
      · rw [(subspacePoly_monic_additive_and_deriv b₃₂ j).2.2.1]; exact F16_sub.zero_mem
      · intro x₁ x₂ _ _ hx₁ hx₂
        rw [(subspacePoly_monic_additive_and_deriv b₃₂ j).2.2.2.1]
        exact F16_sub.add_mem hx₁ hx₂
      · intro c x₁ _ hx₁
        rw [subspacePoly_eval_zmod2_smul]
        exact F16_sub.smul_mem c hx₁
  exact ⟨hiff_F8, hiff_F16⟩

private lemma reduce_0x11D_char2
    {R : Type*} [CommRing R] (h2 : (2 : R) = 0)
    (g : R) (hg : g ^ 8 + g ^ 4 + g ^ 3 + g ^ 2 + 1 = 0)
    {P Q M N : R}
    (hid : P = Q + M * (g ^ 8 + g ^ 4 + g ^ 3 + g ^ 2 + 1) + 2 * N) :
    P = Q := by
  rw [hid, hg, h2, mul_zero, zero_mul, add_zero, add_zero]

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
  have _ : CharP F₈ 2 := charP_two_of_algebra_zmod2
  have _ : CharP F₁₆ 2 := charP_two_of_algebra_zmod2
  have _ : CharP F₃₂ 2 := charP_two_of_algebra_zmod2
  have h2_8 : (2 : F₈) = 0 := two_eq_zero_char2
  have h2_16 : (2 : F₁₆) = 0 := two_eq_zero_char2
  have h2_32 : (2 : F₃₂) = 0 := two_eq_zero_char2
  intro α β u₃₂
  have hstep : ∀ r : ℕ, α ^ (2 ^ (r + 1)) = (α ^ (2 ^ r)) ^ 2 := by
    intro r
    rw [Nat.pow_succ, pow_mul]
  have ha0 : α ^ (2 ^ 0) = g ^ 5 := by simp [α]
  have ha1 : α ^ (2 ^ 1) = g ^ 6 + g ^ 5 + g ^ 4 + g ^ 2 := by
    rw [hstep 0, ha0]
    exact reduce_0x11D_char2 h2_8 g hg
      (M := g ^ 2) (N := -(g ^ 6) - g ^ 5 - g ^ 4 - g ^ 2) (by ring)
  have ha2 : α ^ (2 ^ 2) = g ^ 7 + g ^ 5 + g ^ 4 + g ^ 2 := by
    rw [hstep 1, ha1]
    exact reduce_0x11D_char2 h2_8 g hg
      (M := g ^ 4 + 2 * g ^ 3 + 3 * g ^ 2 + 2 * g + 2)
      (N := -(g ^ 7) - 2 * g ^ 6 - 4 * g ^ 5 - 4 * g ^ 4 - 3 * g ^ 3 - 3 * g ^ 2 - g - 1)
      (by ring)
  have ha3 : α ^ (2 ^ 3) = g ^ 6 + g ^ 5 + g ^ 3 + g := by
    rw [hstep 2, ha2]
    exact reduce_0x11D_char2 h2_8 g hg
      (M := g ^ 6 + 2 * g ^ 4 + 2 * g ^ 3 + 3 * g - 2)
      (N := -(g ^ 7) - 2 * g ^ 6 - 3 * g ^ 5 - g ^ 4 - 2 * g ^ 3 + g ^ 2 - 2 * g + 1)
      (by ring)
  have ha4 : α ^ (2 ^ 4) = g ^ 7 + g ^ 6 + g ^ 5 + g ^ 4 + g ^ 3 + g ^ 2 + 1 := by
    rw [hstep 3, ha3]
    exact reduce_0x11D_char2 h2_8 g hg
      (M := g ^ 4 + 2 * g ^ 3 + g ^ 2 + 2 * g + 1)
      (N := -(g ^ 7) - g ^ 6 - 3 * g ^ 5 - 2 * g ^ 4 - 3 * g ^ 3 - g ^ 2 - g - 1)
      (by ring)
  have ha5 : α ^ (2 ^ 5) = g ^ 7 + g ^ 6 + g ^ 5 + g ^ 2 + g := by
    rw [hstep 4, ha4]
    exact reduce_0x11D_char2 h2_8 g hg
      (M := g ^ 6 + 2 * g ^ 5 + 3 * g ^ 4 + 4 * g ^ 3 + 4 * g ^ 2 + 3 * g - 1)
      (N := -2 * g ^ 7 - 4 * g ^ 6 - 5 * g ^ 5 - 3 * g ^ 4 - 2 * g ^ 3 - g ^ 2 - 2 * g + 1)
      (by ring)
  have ha6 : α ^ (2 ^ 6) = g ^ 7 + g ^ 5 + g ^ 4 + g ^ 3 + g ^ 2 + g := by
    rw [hstep 5, ha5]
    exact reduce_0x11D_char2 h2_8 g hg
      (M := g ^ 6 + 2 * g ^ 5 + 3 * g ^ 4 + 2 * g ^ 3 - g - 2)
      (N := -2 * g ^ 7 - 2 * g ^ 6 - 2 * g ^ 5 + g ^ 3 + g ^ 2 + 1)
      (by ring)
  have ha7 : α ^ (2 ^ 7) = g ^ 5 + g ^ 3 + g ^ 2 + g := by
    rw [hstep 6, ha6]
    exact reduce_0x11D_char2 h2_8 g hg
      (M := g ^ 6 + 2 * g ^ 4 + 2 * g ^ 3 + 2 * g ^ 2 + 3 * g + 2)
      (N := -(g ^ 6) - 2 * g ^ 5 - 3 * g ^ 4 - 3 * g ^ 3 - 2 * g ^ 2 - 2 * g - 1)
      (by ring)
  have hTr : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1 := by
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add,
      ha0, ha1, ha2, ha3, ha4, ha5, ha6, ha7]
    exact reduce_0x11D_char2 h2_8 g hg (M := 0)
      (N := 2 * g ^ 7 + 2 * g ^ 6 + 4 * g ^ 5 + 2 * g ^ 4 + 2 * g ^ 3 + 3 * g ^ 2 + 2 * g)
      (by ring)
  have he2 : (∑ r ∈ Finset.range 8, ∑ k ∈ Finset.range r, α ^ (2 ^ k) * α ^ (2 ^ r)) = 1 := by
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add,
      ha0, ha1, ha2, ha3, ha4, ha5, ha6, ha7]
    exact reduce_0x11D_char2 h2_8 g hg
      (M := 6 * g ^ 6 + 14 * g ^ 5 + 34 * g ^ 4 + 41 * g ^ 3 + 50 * g ^ 2 + 42 * g + 15)
      (N := -8 * g ^ 7 - 37 * g ^ 6 - 52 * g ^ 5 - 55 * g ^ 4 - 37 * g ^ 3 - 27 * g ^ 2 -
        19 * g - 8)
      (by ring)
  have hu_sq16 : u ^ 2 + u = algebraMap F₈ F₁₆ α := by
    calc
      u ^ 2 + u = (u ^ 2 + u + algebraMap F₈ F₁₆ α) + algebraMap F₈ F₁₆ α := by
        rw [add_assoc, add_self_eq_zero_char2, add_zero]
      _ = algebraMap F₈ F₁₆ α := by rw [hu, zero_add]
  have hu_pow16 : ∀ r : ℕ,
      u ^ (2 ^ r) = u + ∑ k ∈ Finset.range r, algebraMap F₈ F₁₆ (α ^ (2 ^ k)) := by
    intro r
    have htel := frob_telescoping_char2 r u
    rw [hu_sq16] at htel
    calc
      u ^ (2 ^ r) = (u ^ (2 ^ r) + u) + u := by
        rw [add_assoc, add_self_eq_zero_char2, add_zero]
      _ = (∑ k ∈ Finset.range r, (algebraMap F₈ F₁₆ α) ^ (2 ^ k)) + u := by rw [htel]
      _ = u + ∑ k ∈ Finset.range r, algebraMap F₈ F₁₆ (α ^ (2 ^ k)) := by
        rw [add_comm]
        simp [map_pow]
  have hδ_β : (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u + 1 := by
    have hterm : ∀ r : ℕ,
        β ^ (2 ^ r) =
          algebraMap F₈ F₁₆ (α ^ (2 ^ r)) * u +
            algebraMap F₈ F₁₆ (∑ k ∈ Finset.range r, α ^ (2 ^ k) * α ^ (2 ^ r)) := by
      intro r
      dsimp [β]
      rw [mul_pow, ← map_pow, hu_pow16 r, mul_add, Finset.mul_sum, map_sum]
      congr 1
      apply Finset.sum_congr rfl
      intro k _
      rw [map_mul, mul_comm]
    simp_rw [hterm]
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← map_sum, ← map_sum, hTr, he2,
      map_one, one_mul]
  rcases (artinSchreier_irreducible_and_frobenius hcard α hTr).2 u hu with ⟨hu256_16, _⟩
  have h2_8_eq : (2 ^ 8 : ℕ) = 256 := by norm_num
  have h2_16_eq : (2 ^ 16 : ℕ) = 65536 := by norm_num
  have h256_sq_eq : (256 * 256 : ℕ) = 65536 := by norm_num
  have hsum_pow256 : ∀ s : Finset ℕ, ∀ f : ℕ → F₁₆,
      (∑ r ∈ s, f r) ^ 256 = ∑ r ∈ s, (f r) ^ 256 := by
    intro s f
    classical
    induction s using Finset.induction_on with
    | empty => simp
    | @insert a s ha ih =>
      rw [Finset.sum_insert ha, add_pow_two_pow_field 8 256 h2_8_eq, ih, Finset.sum_insert ha]
  have hTr16_β : (∑ r ∈ Finset.range 16, β ^ (2 ^ r)) = 1 := by
    have h16_split : (16 : ℕ) = 8 + 8 := rfl
    rw [h16_split, Finset.sum_range_add]
    have hupper : (∑ x ∈ Finset.range 8, β ^ (2 ^ (8 + x))) =
        (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) ^ 256 := by
      rw [hsum_pow256]
      apply Finset.sum_congr rfl
      intro r _
      rw [pow_add, h2_8_eq, mul_comm 256 (2 ^ r), pow_mul]
    rw [hupper, hδ_β, add_pow_two_pow_field 8 256 h2_8_eq u 1, hu256_16, one_pow_field 256]
    calc
      (u + 1) + ((u + 1) + 1) = (u + u) + (1 + 1) + 1 := by ring
      _ = 1 := by rw [add_self_eq_zero_char2, add_self_eq_zero_char2, zero_add, zero_add]
  have hu32_256 : u₃₂ ^ 256 = u₃₂ + 1 := by
    dsimp [u₃₂]
    rw [← map_pow, hu256_16, map_add, map_one]
  have hv_sq : v ^ 2 + v = algebraMap F₁₆ F₃₂ β := by
    calc
      v ^ 2 + v = (v ^ 2 + v + algebraMap F₁₆ F₃₂ β) + algebraMap F₁₆ F₃₂ β := by
        rw [add_assoc, add_self_eq_zero_char2, add_zero]
      _ = algebraMap F₁₆ F₃₂ β := by rw [hv, zero_add]
  have htele_v := frob_telescoping_char2 8 v
  rw [hv_sq, h2_8_eq] at htele_v
  have hmap_δ : (∑ r ∈ Finset.range 8, (algebraMap F₁₆ F₃₂ β) ^ (2 ^ r)) = u₃₂ + 1 := by
    dsimp [u₃₂]
    have h1 := congrArg (algebraMap F₁₆ F₃₂) hδ_β
    simpa [map_sum, map_pow, map_add, map_one] using h1
  have hv256 : v ^ 256 = v + u₃₂ + 1 := by
    rw [hmap_δ] at htele_v
    calc
      v ^ 256 = (v ^ 256 + v) + v := by
        rw [add_assoc, add_self_eq_zero_char2, add_zero]
      _ = (u₃₂ + 1) + v := by rw [htele_v]
      _ = v + u₃₂ + 1 := by ring
  have hv65536 : v ^ 65536 = v + 1 := by
    rw [pow_sq_step_field h256_sq_eq v, hv256,
      add_pow_two_pow_field 8 256 h2_8_eq (v + u₃₂) 1,
      add_pow_two_pow_field 8 256 h2_8_eq v u₃₂,
      hv256, hu32_256, one_pow_field 256]
    calc
      ((v + u₃₂ + 1) + (u₃₂ + 1)) + 1 = v + (u₃₂ + u₃₂) + (1 + 1) + 1 := by ring
      _ = v + 1 := by rw [add_self_eq_zero_char2, add_self_eq_zero_char2, add_zero, add_zero]
  have hfrob8_32 : ∀ a : F₈, (algebraMap F₈ F₃₂ a) ^ 256 = algebraMap F₈ F₃₂ a := by
    intro a
    rw [← map_pow, pow_256_eq_self_of_card_256 hcard a]
  have hfrob8_65536 : ∀ a : F₈, (algebraMap F₈ F₃₂ a) ^ 65536 = algebraMap F₈ F₃₂ a := by
    intro a
    rw [pow_sq_step_field h256_sq_eq (algebraMap F₈ F₃₂ a), hfrob8_32, hfrob8_32]
  have hu32_65536 : u₃₂ ^ 65536 = u₃₂ := by
    rw [pow_sq_step_field h256_sq_eq u₃₂, hu32_256,
      add_pow_two_pow_field 8 256 h2_8_eq u₃₂ 1, hu32_256,
      one_pow_field 256, add_assoc, add_self_eq_zero_char2, add_zero]
  have hu32_sq : u₃₂ ^ 2 + u₃₂ = algebraMap F₈ F₃₂ α := by
    dsimp [u₃₂]
    rw [IsScalarTower.algebraMap_apply F₈ F₁₆ F₃₂, ← map_pow, ← map_add, hu_sq16]
  have huv_256 : (u₃₂ * v) ^ 256 =
      (1 + algebraMap F₈ F₃₂ α) + u₃₂ + v + (u₃₂ * v) := by
    rw [mul_pow_field 256, hu32_256, hv256]
    calc
      (u₃₂ + 1) * (v + u₃₂ + 1)
        = (u₃₂ ^ 2 + u₃₂) + 1 + u₃₂ + v + u₃₂ * v := by ring
      _ = (1 + algebraMap F₈ F₃₂ α) + u₃₂ + v + (u₃₂ * v) := by
          rw [hu32_sq]
          ring
  have huv_65536 : (u₃₂ * v) ^ 65536 = u₃₂ + u₃₂ * v := by
    rw [mul_pow_field 65536, hu32_65536, hv65536]
    ring
  refine ⟨hTr, he2, hδ_β, hTr16_β, hv256, hv65536, ?_⟩
  intro a₀ a₁ a₂ a₃
  dsimp
  set z := algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ +
    algebraMap F₈ F₃₂ a₂ * v + algebraMap F₈ F₃₂ a₃ * (u₃₂ * v)
  constructor
  · dsimp [z]
    rw [add_pow_two_pow_field 8 256 h2_8_eq,
      add_pow_two_pow_field 8 256 h2_8_eq,
      add_pow_two_pow_field 8 256 h2_8_eq,
      mul_pow_field 256, mul_pow_field 256, mul_pow_field 256,
      hfrob8_32, hfrob8_32, hfrob8_32, hfrob8_32,
      hu32_256, hv256, huv_256]
    simp only [map_add, map_mul, map_one]
    ring
  · dsimp [z]
    rw [add_pow_two_pow_field 16 65536 h2_16_eq,
      add_pow_two_pow_field 16 65536 h2_16_eq,
      add_pow_two_pow_field 16 65536 h2_16_eq,
      mul_pow_field 65536, mul_pow_field 65536, mul_pow_field 65536,
      hfrob8_65536, hfrob8_65536, hfrob8_65536, hfrob8_65536,
      hu32_65536, hv65536, huv_65536]
    simp only [map_add]
    ring

end TowerLchShardEc
