module

public import TowerLchShardEc.Defs
import Mathlib.Algebra.Polynomial.Div
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.RankNullity
import Mathlib.LinearAlgebra.LinearIndependent.Basic
import Mathlib.RingTheory.Polynomial.Basic

@[expose] public section

namespace TowerLchShardEc

open Polynomial

lemma charP_two_of_algebra_zmod2 {L : Type*} [Field L] [Algebra (ZMod 2) L] :
    CharP L 2 := by
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  refine ⟨fun n => ?_⟩
  have h1 : (n : L) = algebraMap (ZMod 2) L (n : ZMod 2) :=
    (map_natCast (algebraMap (ZMod 2) L) n).symm
  have h0 : (0 : L) = algebraMap (ZMod 2) L 0 := (map_zero (algebraMap (ZMod 2) L)).symm
  rw [h1, h0, (RingHom.injective (algebraMap (ZMod 2) L)).eq_iff]
  exact CharP.cast_eq_zero_iff (ZMod 2) 2 n

lemma zmod2_eq_zero_or_one (c : ZMod 2) : c = 0 ∨ c = 1 := by
  fin_cases c
  · left; rfl
  · right; rfl

lemma two_eq_zero_char2 {L : Type*} [Field L] [CharP L 2] : (2 : L) = 0 := by
  simpa using (CharP.cast_eq_zero L 2)

lemma add_self_eq_zero_char2 {L : Type*} [Field L] [CharP L 2] (a : L) : a + a = 0 := by
  have h : (2 : L) * a = 0 := by rw [two_eq_zero_char2, zero_mul]
  simpa [two_mul] using h

lemma sub_eq_add_char2 {L : Type*} [Field L] [CharP L 2] (a b : L) : a - b = a + b := by
  have hneg : -b = b := by
    rw [neg_eq_iff_add_eq_zero]
    exact add_self_eq_zero_char2 b
  rw [sub_eq_add_neg, hneg]

lemma add_sq_char2 {L : Type*} [Field L] [CharP L 2] (a b : L) :
    (a + b) ^ 2 = a ^ 2 + b ^ 2 := by
  have h2 : (2 : L) = 0 := two_eq_zero_char2
  calc
    (a + b) ^ 2 = a ^ 2 + 2 * a * b + b ^ 2 := by ring
    _ = a ^ 2 + b ^ 2 := by rw [h2]; ring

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
  induction j with
  | zero =>
    refine ⟨monic_X, natDegree_X, eval_X, fun x y => ?_, ?_, ?_⟩
    · simp [subspacePoly]
    · simp [subspacePoly, subspaceDerivConst]
    · intro _
      simp [subspacePoly]
  | succ j ih =>
    rcases ih with ⟨hmon, hdeg, hev0, hadd, hder, _⟩
    set s := subspacePoly v j
    set ρ := subspaceEvalConst v j
    have hs2_mon : (s ^ 2).Monic := hmon.pow 2
    have hs2_deg : (s ^ 2).natDegree = 2 ^ (j + 1) := by
      rw [natDegree_pow, hdeg]
      ring
    have hCs_deg_lt : (C ρ * s).degree < (s ^ 2).degree := by
      have hs_ne : s ≠ 0 := hmon.ne_zero
      have hs2_ne : s ^ 2 ≠ 0 := hs2_mon.ne_zero
      rw [degree_eq_natDegree hs2_ne, hs2_deg]
      have h1 : (C ρ * s).degree ≤ (C ρ).degree + s.degree := degree_mul_le _ _
      have h2 : (C ρ).degree + s.degree ≤ 0 + ((2 ^ j : ℕ) : WithBot ℕ) :=
        add_le_add degree_C_le (by rw [degree_eq_natDegree hs_ne, hdeg])
      have h3 : (0 : WithBot ℕ) + ((2 ^ j : ℕ) : WithBot ℕ) = ((2 ^ j : ℕ) : WithBot ℕ) :=
        zero_add _
      have hle : (C ρ * s).degree ≤ ((2 ^ j : ℕ) : WithBot ℕ) :=
        le_trans h1 (h3 ▸ h2)
      exact lt_of_le_of_lt hle (WithBot.coe_lt_coe.mpr
        (Nat.pow_lt_pow_right (by decide) (Nat.lt_succ_self j)))
    have hmon_next : (subspacePoly v (j + 1)).Monic := by
      change (s ^ 2 + C ρ * s).Monic
      exact hs2_mon.add_of_left hCs_deg_lt
    have hdeg_next : (subspacePoly v (j + 1)).natDegree = 2 ^ (j + 1) := by
      change (s ^ 2 + C ρ * s).natDegree = 2 ^ (j + 1)
      rw [natDegree_add_eq_left_of_degree_lt hCs_deg_lt, hs2_deg]
    have hev0_next : (subspacePoly v (j + 1)).eval 0 = 0 := by
      change (s ^ 2 + C ρ * s).eval 0 = 0
      simp [hev0]
    have hadd_next : ∀ x y : L,
        (subspacePoly v (j + 1)).eval (x + y) =
          (subspacePoly v (j + 1)).eval x + (subspacePoly v (j + 1)).eval y := by
      intro x y
      change (s ^ 2 + C ρ * s).eval (x + y) =
        (s ^ 2 + C ρ * s).eval x + (s ^ 2 + C ρ * s).eval y
      simp only [eval_add, eval_pow, eval_mul, eval_C, hadd x y, add_sq_char2]
      ring
    have hder_next : (subspacePoly v (j + 1)).derivative = C (subspaceDerivConst v (j + 1)) := by
      change (s ^ 2 + C ρ * s).derivative = C (subspaceDerivConst v (j + 1))
      have hds2 : (s ^ 2).derivative = 0 := by
        rw [sq, derivative_mul, mul_comm s s.derivative]
        have h2p : (2 : Polynomial L) = 0 := by
          rw [← map_ofNat C 2, two_eq_zero_char2, C_0]
        calc
          s.derivative * s + s.derivative * s = (2 : Polynomial L) * (s.derivative * s) := by ring
          _ = 0 := by rw [h2p, zero_mul]
      rw [derivative_add, hds2, zero_add, derivative_C_mul, hder, ← C_mul]
      congr 1
      unfold subspaceDerivConst
      rw [Finset.prod_range_succ, mul_comm]
    refine ⟨hmon_next, hdeg_next, hev0_next, hadd_next, hder_next, ?_⟩
    intro hunit
    rw [hder_next]
    have hprod : subspaceDerivConst v (j + 1) = 1 := by
      unfold subspaceDerivConst
      exact Finset.prod_eq_one (fun k hk => hunit k (Finset.mem_range.mp hk))
    rw [hprod, C_1]

lemma subspacePoly_eval_zmod2_smul
    {L : Type*} [Field L] [Algebra (ZMod 2) L] (v : ℕ → L) (j : ℕ) (c : ZMod 2) (x : L) :
    (subspacePoly v j).eval (c • x) = c • (subspacePoly v j).eval x := by
  have _ : CharP L 2 := charP_two_of_algebra_zmod2
  have hev0 := (subspacePoly_monic_additive_and_deriv v j).2.2.1
  rcases zmod2_eq_zero_or_one c with rfl | rfl
  · simp [hev0]
  · simp

lemma subspacePoly_eval_zero_on_span
    {L : Type*} [Field L] [Algebra (ZMod 2) L] (v : ℕ → L) (j : ℕ) :
    ∀ x ∈ subspaceSpan v j, (subspacePoly v j).eval x = 0 := by
  have _ : CharP L 2 := charP_two_of_algebra_zmod2
  have hbasis : ∀ k < j, (subspacePoly v j).eval (v k) = 0 := by
    induction j with
    | zero =>
      intro k hk
      omega
    | succ j ih =>
      intro k hk
      change ((subspacePoly v j) ^ 2 +
        C ((subspacePoly v j).eval (v j)) * subspacePoly v j).eval (v k) = 0
      simp only [eval_add, eval_pow, eval_mul, eval_C]
      rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hlt | rfl
      · rw [ih k hlt]
        simp
      · rw [sq]
        exact add_self_eq_zero_char2 _
  intro x hx
  refine Submodule.span_induction ?_ ?_ ?_ ?_ hx
  · rintro y ⟨k, hk, rfl⟩
    exact hbasis k hk
  · exact (subspacePoly_monic_additive_and_deriv v j).2.2.1
  · intro a b _ _ ha hb
    rw [(subspacePoly_monic_additive_and_deriv v j).2.2.2.1 a b, ha, hb, add_zero]
  · intro c a _ ha
    rw [subspacePoly_eval_zmod2_smul, ha, smul_zero]

lemma subspaceSpan_eq_range_fin
    {L : Type*} [CommRing L] [Algebra (ZMod 2) L] (v : ℕ → L) (j : ℕ) :
    subspaceSpan v j = Submodule.span (ZMod 2) (Set.range (fun i : Fin j => v i)) := by
  unfold subspaceSpan
  congr 1
  ext x
  constructor
  · rintro ⟨k, hk, rfl⟩
    exact ⟨⟨k, hk⟩, rfl⟩
  · rintro ⟨⟨k, hk⟩, rfl⟩
    exact ⟨k, hk, rfl⟩

lemma prod_X_sub_C_dvd_of_eval_zero
    {L : Type*} [Field L] [DecidableEq L] (S : Finset L) :
    ∀ p : Polynomial L, (∀ z ∈ S, p.eval z = 0) → (∏ z ∈ S, (X - C z)) ∣ p := by
  refine Finset.induction_on S (fun _ _ => one_dvd _) ?_
  intro a s has ih p hp
  have ha : (X - C a) ∣ p := dvd_iff_isRoot.mpr (hp a (Finset.mem_insert_self a s))
  rcases ha with ⟨q, hq⟩
  rw [Finset.prod_insert has, hq]
  refine mul_dvd_mul_left (X - C a) (ih q ?_)
  intro z hzs
  have h0 : p.eval z = 0 := hp z (Finset.mem_insert_of_mem hzs)
  rw [hq, eval_mul, eval_sub, eval_X, eval_C] at h0
  have hza : z - a ≠ 0 := sub_ne_zero.mpr (fun h => has (h ▸ hzs))
  exact (mul_eq_zero.mp h0).resolve_left hza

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
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have _ : CharP L 2 := charP_two_of_algebra_zmod2
  classical
  have hv_sub : ∀ m (hm : m ≤ D), LinearIndependent (ZMod 2) (fun i : Fin m => v i) := by
    intro m hm
    exact hv.comp (Fin.castLE hm) (Fin.castLE_injective hm)
  have hprod_aux : ∀ m (hm : m ≤ D),
      Module.finrank (ZMod 2) (subspaceSpan v m) = m ∧
      (∀ x : L, (subspacePoly v m).eval x = 0 ↔ x ∈ subspaceSpan v m) ∧
      (∃ S : Finset L, (↑S : Set L) = (subspaceSpan v m : Set L) ∧
        S.card = 2 ^ m ∧
        subspacePoly v m = ∏ z ∈ S, (Polynomial.X - Polynomial.C z)) := by
    intro m hm
    have hli : LinearIndependent (ZMod 2) (fun i : Fin m => v i) := hv_sub m hm
    have hfinrank : Module.finrank (ZMod 2) (subspaceSpan v m) = m := by
      rw [subspaceSpan_eq_range_fin, finrank_span_eq_card hli, Fintype.card_fin]
    let combo : (Fin m → ZMod 2) → L := fun f => ∑ i : Fin m, f i • v i
    have hcombo_inj : Function.Injective combo := by
      intro f g hfg
      have hli' := Fintype.linearIndependent_iff.mp hli
      have hdiff : ∑ i : Fin m, (f i - g i) • v i = 0 := by
        have hfg' : (∑ i : Fin m, f i • v i) = ∑ i : Fin m, g i • v i := hfg
        simp_rw [sub_smul]
        rw [Finset.sum_sub_distrib, hfg', sub_self]
      ext i
      exact sub_eq_zero.mp (hli' (f - g) hdiff i)
    let S : Finset L := Finset.univ.map ⟨combo, hcombo_inj⟩
    have hS_card : S.card = 2 ^ m := by
      rw [Finset.card_map, Finset.card_univ, Fintype.card_pi_const, ZMod.card]
    have hS_set : (↑S : Set L) = (subspaceSpan v m : Set L) := by
      rw [subspaceSpan_eq_range_fin]
      ext x
      simp only [S, Finset.coe_map, Finset.coe_univ, Set.image_univ, Function.Embedding.coeFn_mk,
        Set.mem_range, SetLike.mem_coe, Submodule.mem_span_range_iff_exists_fun, combo]
    have hS_roots : ∀ z ∈ S, (subspacePoly v m).eval z = 0 := by
      intro z hz
      have hz_mem : z ∈ subspaceSpan v m := by
        have hmem : z ∈ (↑S : Set L) := hz
        rwa [hS_set] at hmem
      exact subspacePoly_eval_zero_on_span v m z hz_mem
    have hdvd : (∏ z ∈ S, (X - C z)) ∣ subspacePoly v m :=
      prod_X_sub_C_dvd_of_eval_zero S (subspacePoly v m) hS_roots
    have hmon_P : (∏ z ∈ S, (X - C z)).Monic :=
      monic_prod_of_monic _ _ (fun z _ => monic_X_sub_C z)
    have hdeg_P : (∏ z ∈ S, (X - C z)).natDegree = 2 ^ m := by
      rw [natDegree_prod_of_monic _ _ (fun z _ => monic_X_sub_C z)]
      simp [hS_card]
    rcases hdvd with ⟨q, hq⟩
    have hmon_s : (subspacePoly v m).Monic := (subspacePoly_monic_additive_and_deriv v m).1
    have hdeg_s : (subspacePoly v m).natDegree = 2 ^ m :=
      (subspacePoly_monic_additive_and_deriv v m).2.1
    have hq_ne : q ≠ 0 := by
      intro hq0
      apply hmon_s.ne_zero
      rw [hq, hq0, mul_zero]
    have hq_deg : q.natDegree = 0 := by
      have hsum : (subspacePoly v m).natDegree =
          (∏ z ∈ S, (X - C z)).natDegree + q.natDegree := by
        rw [hq, natDegree_mul hmon_P.ne_zero hq_ne]
      omega
    have hq_lc : q.leadingCoeff = 1 := by
      have hl : (subspacePoly v m).leadingCoeff =
          (∏ z ∈ S, (X - C z)).leadingCoeff * q.leadingCoeff := by
        rw [hq, leadingCoeff_mul]
      rw [hmon_s.leadingCoeff, hmon_P.leadingCoeff, one_mul] at hl
      exact hl.symm
    have hq_one : q = 1 := eq_one_of_monic_natDegree_zero hq_lc hq_deg
    have hs_eq : subspacePoly v m = ∏ z ∈ S, (X - C z) := by
      rw [hq, hq_one, mul_one]
    have hker : ∀ x : L, (subspacePoly v m).eval x = 0 ↔ x ∈ subspaceSpan v m := by
      intro x
      rw [hs_eq, eval_prod, Finset.prod_eq_zero_iff]
      simp only [eval_sub, eval_X, eval_C, sub_eq_zero]
      constructor
      · rintro ⟨_, hz, rfl⟩
        have hmem : x ∈ (↑S : Set L) := hz
        rwa [hS_set] at hmem
      · intro hx
        have hmem : x ∈ (↑S : Set L) := by rwa [hS_set]
        exact ⟨x, hmem, rfl⟩
    exact ⟨hfinrank, hker, S, hS_set, hS_card, hs_eq⟩
  rcases hprod_aux j hj with ⟨hfin_j, hker_j, hS_j⟩
  refine ⟨?_, hfin_j, hker_j, hS_j⟩
  intro k hk
  have hk1 : k + 1 ≤ D := by omega
  have hli_k1 := hv_sub (k + 1) hk1
  rcases hprod_aux k (by omega) with ⟨_, hker_k, _⟩
  intro hzero
  have hmem : v k ∈ subspaceSpan v k := (hker_k (v k)).mp hzero
  rw [subspaceSpan_eq_range_fin, Submodule.mem_span_range_iff_exists_fun] at hmem
  rcases hmem with ⟨c, hc⟩
  let g : Fin (k + 1) → ZMod 2 := Fin.lastCases (-1) c
  have hg0 : ∑ i : Fin (k + 1), g i • v i = 0 := by
    rw [Fin.sum_univ_castSucc]
    simp only [g, Fin.lastCases_castSucc, Fin.lastCases_last, Fin.val_castSucc, Fin.val_last]
    rw [hc, neg_one_smul, add_neg_cancel]
  have hlast : g (Fin.last k) = 0 :=
    Fintype.linearIndependent_iff.mp hli_k1 g hg0 (Fin.last k)
  simp [g] at hlast

lemma cantorChain_eval_sub
    {m : ℕ} {F : Type*} [Field F] [CharP F 2]
    (e : ℕ → F) (he : IsCantorChain e m) :
    ∀ j k : ℕ, j ≤ k → k < m → (subspacePoly e j).eval (e k) = e (k - j) := by
  intro j
  induction j with
  | zero =>
    intro k _ _
    simp [subspacePoly]
  | succ j ih =>
    intro k hjk hkm
    have hm_pos : 0 < m := by omega
    have hρ : (subspacePoly e j).eval (e j) = 1 := by
      rw [ih j (le_refl j) (by omega), Nat.sub_self, he.1 hm_pos]
    change ((subspacePoly e j) ^ 2 +
      C ((subspacePoly e j).eval (e j)) * subspacePoly e j).eval (e k) = e (k - (j + 1))
    simp only [eval_add, eval_pow, eval_mul, eval_C, hρ, one_mul, ih k (by omega) hkm]
    have hstep := he.2 (k - j) (by omega) (by omega)
    have hsub : k - j - 1 = k - (j + 1) := by omega
    rwa [hsub] at hstep

lemma linearIndependent_of_subspaceEvalConst_ne_zero
    {m : ℕ} {F : Type*} [Field F] [Algebra (ZMod 2) F]
    (b : ℕ → F) (hρ : ∀ j < m, subspaceEvalConst b j ≠ 0) :
    LinearIndependent (ZMod 2) (fun i : Fin m => b i) := by
  have _ : CharP F 2 := charP_two_of_algebra_zmod2
  rw [Fintype.linearIndependent_iff]
  intro c hc
  by_contra hnot
  have hex : ∃ i : Fin m, c i ≠ 0 := by
    by_contra hnone
    apply hnot
    intro i
    by_contra hci
    exact hnone ⟨i, hci⟩
  classical
  let supp : Finset (Fin m) := Finset.univ.filter (fun i => c i ≠ 0)
  have hsupp_ne : supp.Nonempty := by
    rcases hex with ⟨i, hi⟩
    exact ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩⟩
  let imax : Fin m := supp.max' hsupp_ne
  have himax_mem : imax ∈ supp := Finset.max'_mem supp hsupp_ne
  have hc_imax_ne : c imax ≠ 0 := (Finset.mem_filter.mp himax_mem).2
  have hc_imax_one : c imax = 1 := by
    rcases zmod2_eq_zero_or_one (c imax) with h0 | h1
    · exact False.elim (hc_imax_ne h0)
    · exact h1
  have heval_sum : (subspacePoly b (imax : ℕ)).eval (∑ i : Fin m, c i • b i) = 0 := by
    rw [hc, (subspacePoly_monic_additive_and_deriv b (imax : ℕ)).2.2.1]
  have hlin_sum : ∀ (S : Finset (Fin m)),
      (subspacePoly b (imax : ℕ)).eval (∑ i ∈ S, c i • b i) =
        ∑ i ∈ S, c i • (subspacePoly b (imax : ℕ)).eval (b i) := by
    intro S
    refine Finset.induction_on S ?_ ?_
    · simp [(subspacePoly_monic_additive_and_deriv b (imax : ℕ)).2.2.1]
    · intro a s has ihs
      rw [Finset.sum_insert has, Finset.sum_insert has,
        (subspacePoly_monic_additive_and_deriv b (imax : ℕ)).2.2.2.1,
        subspacePoly_eval_zmod2_smul, ihs]
  rw [hlin_sum Finset.univ] at heval_sum
  have hterm : ∀ i : Fin m,
      c i • (subspacePoly b (imax : ℕ)).eval (b i) =
        if i = imax then subspaceEvalConst b (imax : ℕ) else 0 := by
    intro i
    by_cases hi_eq : i = imax
    · rw [hi_eq]
      simp only [↓reduceIte, hc_imax_one, one_smul, subspaceEvalConst]
    · simp only [hi_eq, ↓reduceIte]
      rcases lt_trichotomy (i : ℕ) (imax : ℕ) with hlt | heq | hgt
      · have hmem : b i ∈ subspaceSpan b (imax : ℕ) :=
          Submodule.subset_span ⟨(i : ℕ), hlt, rfl⟩
        rw [subspacePoly_eval_zero_on_span b (imax : ℕ) (b i) hmem, smul_zero]
      · exact False.elim (hi_eq (Fin.ext heq))
      · have hc0 : c i = 0 := by
          by_contra hci
          have himem : i ∈ supp := Finset.mem_filter.mpr ⟨Finset.mem_univ i, hci⟩
          have hle : i ≤ imax := Finset.le_max' supp i himem
          exact not_lt_of_ge hle hgt
        rw [hc0, zero_smul]
  simp_rw [hterm] at heval_sum
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte] at heval_sum
  exact hρ (imax : ℕ) imax.isLt heval_sum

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
  have _ : CharP F 2 := charP_two_of_algebra_zmod2
  have hρ : ∀ j < m, subspaceEvalConst e j = 1 := by
    intro j hj
    unfold subspaceEvalConst
    rw [cantorChain_eval_sub e he j j (le_refl j) hj, Nat.sub_self, he.1 (by omega)]
  have hunit : ∀ j < m, subspaceEvalConst e j = 1 ∧
      subspaceDerivConst e j = 1 ∧
      (subspacePoly e j).derivative = 1 := by
    intro j hj
    have hκ : subspaceDerivConst e j = 1 := by
      unfold subspaceDerivConst
      exact Finset.prod_eq_one (fun k hk => hρ k (lt_trans (Finset.mem_range.mp hk) hj))
    have hder : (subspacePoly e j).derivative = 1 :=
      (subspacePoly_monic_additive_and_deriv e j).2.2.2.2.2
        (fun k hk => hρ k (lt_trans hk hj))
    exact ⟨hρ j hj, hκ, hder⟩
  exact ⟨linearIndependent_of_subspaceEvalConst_ne_zero e (fun j hj => by rw [hρ j hj]; exact one_ne_zero),
    hunit⟩

private lemma testBit_two_pow_add_of_lt {n m j : ℕ} (hjn : j < n) :
    (2 ^ n + m).testBit j = m.testBit j := by
  simp only [Nat.testBit_eq_decide_div_mod_eq]
  have hpow : 2 ^ n = (2 * 2 ^ (n - j - 1)) * 2 ^ j := by
    have hsplit : n = 1 + (n - j - 1) + j := by omega
    conv_lhs => rw [hsplit]
    rw [Nat.pow_add, Nat.pow_add, Nat.pow_one]
  rw [hpow, Nat.add_comm, Nat.add_mul_div_right _ _ (by positivity)]
  congr 2
  rw [Nat.add_mul_mod_self_left]

private lemma sum_two_pow_testBit_range :
    ∀ (n k : ℕ), k < 2 ^ n →
      (∑ j ∈ (Finset.range n).filter (fun j => k.testBit j), 2 ^ j) = k := by
  intro n
  induction n with
  | zero =>
    intro k hk
    have hk0 : k = 0 := by omega
    subst hk0
    simp
  | succ n ih =>
    intro k hk
    rw [Finset.sum_filter, Finset.sum_range_succ, ← Finset.sum_filter]
    by_cases hge : 2 ^ n ≤ k
    · have hbit_top : k.testBit n = true := by
        rw [Nat.testBit_eq_decide_div_mod_eq, decide_eq_true_iff]
        have hdiv : k / 2 ^ n = 1 := by
          have h1 : 1 ≤ k / 2 ^ n := (Nat.le_div_iff_mul_le (by positivity)).mpr (by omega)
          have h2 : k / 2 ^ n < 2 := (Nat.div_lt_iff_lt_mul (by positivity)).mpr (by
            simpa [Nat.pow_succ, mul_comm] using hk)
          omega
        rw [hdiv]
      let m := k - 2 ^ n
      have hm_lt : m < 2 ^ n := by
        dsimp [m]
        rw [Nat.pow_succ] at hk
        omega
      have hbits_low : ∀ j ∈ Finset.range n, k.testBit j = m.testBit j := by
        intro j hj
        have hjn : j < n := Finset.mem_range.mp hj
        have hk_eq : k = 2 ^ n + m := by dsimp [m]; omega
        rw [hk_eq, testBit_two_pow_add_of_lt hjn]
      have hfilter_eq :
          (Finset.range n).filter (fun j => k.testBit j) =
            (Finset.range n).filter (fun j => m.testBit j) := by
        refine Finset.filter_congr ?_
        intro j hj
        rw [hbits_low j hj]
      rw [hbit_top]
      simp only [↓reduceIte]
      rw [hfilter_eq, ih m hm_lt]
      dsimp [m]
      omega
    · have hlt : k < 2 ^ n := by omega
      have hbit_top : k.testBit n = false := Nat.testBit_lt_two_pow hlt
      rw [hbit_top]
      simp [ih k hlt]

private lemma withBot_coe_sum {ι : Type*} [DecidableEq ι] (S : Finset ι) (f : ι → ℕ) :
    (∑ i ∈ S, ((f i : ℕ) : WithBot ℕ)) = ((∑ i ∈ S, f i : ℕ) : WithBot ℕ) := by
  refine Finset.induction_on S rfl ?_
  intro a s has ih
  rw [Finset.sum_insert has, Finset.sum_insert has, ih]
  rfl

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
  classical
  let S := (Finset.range (k + 1)).filter (fun j => k.testBit j)
  have hfac_deg : ∀ j ∈ S,
      (C (subspaceEvalConst v j)⁻¹ * subspacePoly v j).degree = ((2 ^ j : ℕ) : WithBot ℕ) := by
    intro j hj
    have hbit : k.testBit j = true := (Finset.mem_filter.mp hj).2
    have hne : (subspaceEvalConst v j)⁻¹ ≠ 0 := inv_ne_zero (hρ j hbit)
    have hs_mon : (subspacePoly v j).Monic := (subspacePoly_monic_additive_and_deriv v j).1
    have hs_deg : (subspacePoly v j).natDegree = 2 ^ j :=
      (subspacePoly_monic_additive_and_deriv v j).2.1
    rw [degree_C_mul hne, degree_eq_natDegree hs_mon.ne_zero, hs_deg]
  have hdeg : (novelBasisPoly v k).degree = ((k : ℕ) : WithBot ℕ) := by
    unfold novelBasisPoly
    rw [degree_prod]
    calc
      (∑ j ∈ S, (C (subspaceEvalConst v j)⁻¹ * subspacePoly v j).degree)
        = ∑ j ∈ S, ((2 ^ j : ℕ) : WithBot ℕ) := Finset.sum_congr rfl hfac_deg
      _ = ((∑ j ∈ S, 2 ^ j : ℕ) : WithBot ℕ) := withBot_coe_sum S (fun j => 2 ^ j)
      _ = ((k : ℕ) : WithBot ℕ) := by
        congr 1
        exact sum_two_pow_testBit_range (k + 1) k (lt_trans Nat.lt_two_pow_self
          (Nat.pow_lt_pow_right (by decide) (Nat.lt_succ_self k)))
  have hnat : (novelBasisPoly v k).natDegree = k :=
    natDegree_eq_of_degree_eq_some hdeg
  refine ⟨hdeg, hnat, ?_⟩
  intro hunit
  unfold novelBasisPoly
  refine monic_prod_of_monic _ _ ?_
  intro j hj
  have hbit : k.testBit j = true := (Finset.mem_filter.mp hj).2
  rw [hunit j hbit, inv_one, C_1, one_mul]
  exact (subspacePoly_monic_additive_and_deriv v j).1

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
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have _ : CharP L 2 := charP_two_of_algebra_zmod2
  have hshift : ∀ γ : L,
      ((∀ x ∈ subspaceSpan v n, (subspacePoly v j).eval (γ + x) ∈ K_sub) ↔
        (subspacePoly v j).eval γ ∈ K_sub) := by
    intro γ
    constructor
    · intro h
      simpa using h 0 (Submodule.zero_mem _)
    · intro hγ x hx
      rw [(subspacePoly_monic_additive_and_deriv v j).2.2.2.1 γ x]
      exact K_sub.add_mem hγ (himg x hx)
  refine ⟨?_, hshift⟩
  let f : subspaceSpan v n →ₗ[ZMod 2] K_sub :=
    { toFun := fun x => ⟨(subspacePoly v j).eval x.1, himg x.1 x.2⟩
      map_add' := fun x y => by
        ext
        exact (subspacePoly_monic_additive_and_deriv v j).2.2.2.1 x.1 y.1
      map_smul' := fun c x => by
        ext
        exact subspacePoly_eval_zmod2_smul v j c x.1 }
  have hspan_le : subspaceSpan v j ≤ subspaceSpan v n :=
    Submodule.span_mono (Set.image_mono (Set.Iio_subset_Iio hj))
  have hfin_n : Module.finrank (ZMod 2) (subspaceSpan v n) = n :=
    (subspacePoly_ker_and_prod v hv (le_refl n)).2.1
  have hfin_j : Module.finrank (ZMod 2) (subspaceSpan v j) = j :=
    (subspacePoly_ker_and_prod v hv hj).2.1
  have _ : FiniteDimensional (ZMod 2) (subspaceSpan v n) := by
    rw [subspaceSpan_eq_range_fin]
    exact Module.Finite.span_of_finite (ZMod 2) (Set.finite_range _)
  have hker_mem : ∀ x : subspaceSpan v n, x ∈ LinearMap.ker f ↔ x.1 ∈ subspaceSpan v j := by
    intro x
    simp only [LinearMap.mem_ker, Submodule.mk_eq_zero, f, LinearMap.coe_mk, AddHom.coe_mk,
      (subspacePoly_ker_and_prod v hv hj).2.2.1]
  let g : subspaceSpan v j →ₗ[ZMod 2] LinearMap.ker f :=
    { toFun := fun x => ⟨⟨x.1, hspan_le x.2⟩, (hker_mem ⟨x.1, hspan_le x.2⟩).mpr x.2⟩
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  have hg_bij : Function.Bijective g := by
    refine ⟨?_, ?_⟩
    · intro x y hxy
      apply Subtype.ext
      exact congrArg (fun z : LinearMap.ker f => z.1.1) hxy
    · intro y
      have hy : y.1.1 ∈ subspaceSpan v j := (hker_mem y.1).mp y.2
      refine ⟨⟨y.1.1, hy⟩, ?_⟩
      ext
      rfl
  let kerEquiv : subspaceSpan v j ≃ₗ[ZMod 2] LinearMap.ker f :=
    LinearEquiv.ofBijective g hg_bij
  have hfin_ker : Module.finrank (ZMod 2) (LinearMap.ker f) = j := by
    rw [← kerEquiv.finrank_eq, hfin_j]
  have hrn : Module.finrank (ZMod 2) (LinearMap.range f) +
      Module.finrank (ZMod 2) (LinearMap.ker f) =
      Module.finrank (ZMod 2) (subspaceSpan v n) :=
    LinearMap.finrank_range_add_finrank_ker f
  rw [hfin_ker, hfin_n] at hrn
  have hle : Module.finrank (ZMod 2) (LinearMap.range f) ≤ Module.finrank (ZMod 2) K_sub :=
    Submodule.finrank_le (LinearMap.range f)
  omega

end TowerLchShardEc
