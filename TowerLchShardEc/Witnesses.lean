module

public import TowerLchShardEc.TowerPhiLch
public import TowerLchShardEc.ShardEcMds
public import TowerLchShardEc.SolversZeroTail
import Mathlib.RingTheory.AdjoinRoot
import Mathlib.Data.Fintype.Card
import Mathlib.LinearAlgebra.Dimension.Finite

@[expose] public section

namespace TowerLchShardEc

open Polynomial

private lemma iterFrobAdd_monic_and_natDegree
    {L : Type*} [Field L] (r : ℕ) :
    (iterFrobAdd r : Polynomial L).Monic ∧
    (iterFrobAdd r : Polynomial L).natDegree = 2 ^ r := by
  induction r with
  | zero =>
    exact ⟨monic_X, natDegree_X⟩
  | succ r ih =>
    rcases ih with ⟨hmon, hdeg⟩
    let s : Polynomial L := iterFrobAdd r
    have hs2_mon : (s ^ 2).Monic := hmon.pow 2
    have hs2_deg : (s ^ 2).natDegree = 2 ^ (r + 1) := by
      rw [hmon.natDegree_pow, hdeg, Nat.pow_succ, mul_comm]
    have hlt : s.natDegree < (s ^ 2).natDegree := by
      rw [hdeg, hs2_deg]
      exact Nat.pow_lt_pow_right (by decide : 1 < 2) (Nat.lt_succ_self r)
    have hdeg_lt : s.degree < (s ^ 2).degree :=
      (natDegree_lt_natDegree_iff hmon.ne_zero).mp hlt
    change (s ^ 2 + s).Monic ∧ (s ^ 2 + s).natDegree = 2 ^ (r + 1)
    exact ⟨hs2_mon.add_of_left hdeg_lt,
      (natDegree_add_eq_left_of_natDegree_lt hlt).trans hs2_deg⟩

private lemma iterFrobAdd_seven_eq_sum
    {L : Type*} [Field L] [CharP L 2] :
    (iterFrobAdd 7 : Polynomial L) = ∑ r ∈ Finset.range 8, X ^ (2 ^ r) := by
  have h2p : (2 : Polynomial L) = 0 := by
    rw [← map_ofNat C 2, two_eq_zero_char2, C_0]
  have h1 : (iterFrobAdd 1 : Polynomial L) = X ^ 2 + X := iterFrobAdd_two_pow_char2 0
  have h2 : (iterFrobAdd 2 : Polynomial L) = X ^ 4 + X := iterFrobAdd_two_pow_char2 1
  have h4 : (iterFrobAdd 4 : Polynomial L) = X ^ 16 + X := iterFrobAdd_two_pow_char2 2
  have h3 : (iterFrobAdd 3 : Polynomial L) = X ^ 8 + X ^ 4 + X ^ 2 + X := by
    have hsplit : (3 : ℕ) = 1 + 2 := rfl
    rw [hsplit, iterFrobAdd_add_comp, h1, h2, add_comp, pow_comp, X_comp]
    have hp2 : ((X ^ 4 + X : Polynomial L)) ^ 2 = (X ^ 4) ^ 2 + X ^ 2 :=
      add_pow_two_pow_of_two_zero h2p 1 (X ^ 4) X
    rw [hp2]
    ring
  have h7 : (iterFrobAdd 7 : Polynomial L) =
      X ^ 128 + X ^ 64 + X ^ 32 + X ^ 16 + X ^ 8 + X ^ 4 + X ^ 2 + X := by
    have hsplit : (7 : ℕ) = 3 + 4 := rfl
    rw [hsplit, iterFrobAdd_add_comp, h3, h4]
    simp only [add_comp, pow_comp, X_comp]
    have hp8 : ((X ^ 16 + X : Polynomial L)) ^ 8 = (X ^ 16) ^ 8 + X ^ 8 :=
      add_pow_two_pow_of_two_zero h2p 3 (X ^ 16) X
    have hp4 : ((X ^ 16 + X : Polynomial L)) ^ 4 = (X ^ 16) ^ 4 + X ^ 4 :=
      add_pow_two_pow_of_two_zero h2p 2 (X ^ 16) X
    have hp2 : ((X ^ 16 + X : Polynomial L)) ^ 2 = (X ^ 16) ^ 2 + X ^ 2 :=
      add_pow_two_pow_of_two_zero h2p 1 (X ^ 16) X
    rw [hp8, hp4, hp2]
    ring
  rw [h7]
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add]
  ring

private lemma monic_and_natDegree_X_sq_add_X_add_C
    {F : Type*} [Field F] (c : F) :
    (X ^ 2 + X + C c : Polynomial F).Monic ∧
    (X ^ 2 + X + C c : Polynomial F).natDegree = 2 := by
  have hmon2 : (X ^ 2 : Polynomial F).Monic := monic_X.pow 2
  have hdeg2 : (X ^ 2 : Polynomial F).natDegree = 2 := natDegree_X_pow 2
  have hlt1 : (X : Polynomial F).natDegree < (X ^ 2 : Polynomial F).natDegree := by
    rw [natDegree_X, hdeg2]
    decide
  have hmon21 : (X ^ 2 + X : Polynomial F).Monic :=
    hmon2.add_of_left ((natDegree_lt_natDegree_iff monic_X.ne_zero).mp hlt1)
  have hdeg21 : (X ^ 2 + X : Polynomial F).natDegree = 2 :=
    (natDegree_add_eq_left_of_natDegree_lt hlt1).trans hdeg2
  have hdegC : (C c : Polynomial F).degree < (X ^ 2 + X : Polynomial F).degree := by
    rw [degree_eq_natDegree hmon21.ne_zero, hdeg21]
    exact lt_of_le_of_lt degree_C_le (by decide : (0 : WithBot ℕ) < 2)
  have hltC : (C c : Polynomial F).natDegree < (X ^ 2 + X : Polynomial F).natDegree := by
    rw [natDegree_C, hdeg21]
    decide
  exact ⟨hmon21.add_of_left hdegC,
    (natDegree_add_eq_left_of_natDegree_lt hltC).trans hdeg21⟩

private lemma irreducible_quadratic_of_no_root'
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

private lemma exists_cantor_chain_and_trace_one_gf256
    [Fact (Nat.Prime 2)] :
    Nat.card (GaloisField 2 8) = 256 ∧
    ∃ (e : ℕ → GaloisField 2 8) (α : GaloisField 2 8),
      IsCantorChain e 8 ∧
      (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1 := by
  have _ : CharP (GaloisField 2 8) 2 := charP_two_of_algebra_zmod2
  classical
  have hcard8 : Nat.card (GaloisField 2 8) = 256 := by
    rw [GaloisField.card 2 8 (by decide)]
    norm_num
  refine ⟨hcard8, ?_⟩
  let T : Polynomial (GaloisField 2 8) := iterFrobAdd 7
  rcases iterFrobAdd_monic_and_natDegree (L := GaloisField 2 8) 7 with ⟨hT_mon, hT_deg⟩
  have hex_α : ∃ α : GaloisField 2 8, T.eval α ≠ 0 := by
    by_contra hall
    simp only [not_exists, not_not] at hall
    let _ : Fintype (GaloisField 2 8) := Fintype.ofFinite (GaloisField 2 8)
    have hdvd := prod_X_sub_C_dvd_of_eval_zero (Finset.univ : Finset (GaloisField 2 8)) T
      (fun z _ => hall z)
    have hdeg_univ : (∏ z ∈ (Finset.univ : Finset (GaloisField 2 8)), (X - C z)).natDegree = 256 := by
      rw [natDegree_prod_of_monic _ _ (fun z _ => monic_X_sub_C z)]
      simp only [natDegree_X_sub_C, Finset.sum_const, smul_eq_mul, mul_one, Finset.card_univ,
        ← Nat.card_eq_fintype_card, hcard8]
    have hle : 256 ≤ T.natDegree := by
      rw [← hdeg_univ]
      exact Polynomial.natDegree_le_of_dvd hdvd hT_mon.ne_zero
    rw [hT_deg] at hle
    norm_num at hle
  rcases hex_α with ⟨α, hα_ne⟩
  have hs8_zero : (iterFrobAdd 8).eval α = 0 := by
    have hs8 : (iterFrobAdd 8 : Polynomial (GaloisField 2 8)) = X ^ 256 + X := by
      have h3 := iterFrobAdd_two_pow_char2 (L := GaloisField 2 8) 3
      have h3a : (2 ^ 3 : ℕ) = 8 := by norm_num
      have h3b : (2 ^ 8 : ℕ) = 256 := by norm_num
      rw [h3a, h3b] at h3
      exact h3
    rw [hs8, eval_add, eval_pow, eval_X, pow_256_eq_self_of_card_256 hcard8 α,
      add_self_eq_zero_char2]
  have hT_one : T.eval α = 1 := by
    have hsq : (T.eval α) ^ 2 + T.eval α = 0 := by
      have h78 : (iterFrobAdd 8 : Polynomial (GaloisField 2 8)) = T ^ 2 + T := rfl
      rw [h78, eval_add, eval_pow] at hs8_zero
      exact hs8_zero
    have hmul : T.eval α * (T.eval α + 1) = 0 := by
      calc
        T.eval α * (T.eval α + 1) = (T.eval α) ^ 2 + T.eval α := by ring
        _ = 0 := hsq
    have hadd : T.eval α + 1 = 0 := (mul_eq_zero.mp hmul).resolve_left hα_ne
    calc
      T.eval α = (T.eval α + 1) + 1 := by
        rw [add_assoc, add_self_eq_zero_char2, add_zero]
      _ = 1 := by rw [hadd, zero_add]
  have hTr : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1 := by
    have heval : T.eval α = ∑ r ∈ Finset.range 8, α ^ (2 ^ r) := by
      dsimp [T]
      rw [iterFrobAdd_seven_eq_sum, eval_finsetSum]
      simp
    rwa [← heval]
  let e : ℕ → GaloisField 2 8 :=
    fun k => if k < 8 then (iterFrobAdd (7 - k)).eval α else 0
  have he : IsCantorChain e 8 := by
    refine ⟨fun _ => ?_, fun k hk1 hk8 => ?_⟩
    · simp [e, T] at hT_one ⊢
      exact hT_one
    · have hk1_lt : k - 1 < 8 := by omega
      simp only [e, hk8, hk1_lt, ↓reduceIte]
      have hidx : 7 - (k - 1) = (7 - k) + 1 := by omega
      rw [hidx]
      have hstep : (iterFrobAdd ((7 - k) + 1) : Polynomial (GaloisField 2 8)) =
          (iterFrobAdd (7 - k)) ^ 2 + iterFrobAdd (7 - k) := rfl
      rw [hstep, eval_add, eval_pow]
  exact ⟨e, α, he, hTr⟩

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
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have _ : CharP (GaloisField 2 8) 2 := charP_two_of_algebra_zmod2
  classical
  rcases exists_cantor_chain_and_trace_one_gf256 with ⟨hcard8, e, α, he, hTr⟩
  -- Quadratic Artin-Schreier extension F₁₆ = AdjoinRoot (X^2 + X + α)
  let P₁₆ : Polynomial (GaloisField 2 8) := X ^ 2 + X + C α
  have hAS16 := artinSchreier_irreducible_and_frobenius hcard8 α hTr
  let _ : Fact (Irreducible P₁₆) := ⟨hAS16.1⟩
  let F₁₆ : Type := AdjoinRoot P₁₆
  have _ : CharP F₁₆ 2 := charP_two_of_algebra_zmod2
  let u : F₁₆ := AdjoinRoot.root P₁₆
  have hu : u ^ 2 + u + algebraMap (GaloisField 2 8) F₁₆ α = 0 := by
    have hroot := AdjoinRoot.eval₂_root P₁₆
    simp only [P₁₆, eval₂_add, eval₂_pow, eval₂_X, eval₂_C] at hroot
    rwa [← AdjoinRoot.algebraMap_eq] at hroot
  rcases monic_and_natDegree_X_sq_add_X_add_C α with ⟨hP₁₆_mon, hP₁₆_deg⟩
  have hfin₁₆ : Module.finrank (GaloisField 2 8) F₁₆ = 2 := by
    change Module.finrank (GaloisField 2 8) (AdjoinRoot P₁₆) = 2
    rw [PowerBasis.finrank (AdjoinRoot.powerBasis hP₁₆_mon.ne_zero),
      AdjoinRoot.powerBasis_dim hP₁₆_mon.ne_zero, hP₁₆_deg]
  have _ : FiniteDimensional (GaloisField 2 8) F₁₆ :=
    FiniteDimensional.of_finrank_eq_succ (by omega : Module.finrank (GaloisField 2 8) F₁₆ = 1 + 1)
  have hcard16 : Nat.card F₁₆ = 65536 := by
    rw [Module.natCard_eq_pow_finrank (K := GaloisField 2 8) (V := F₁₆), hcard8, hfin₁₆]
    norm_num
  have hfin16_inst : Finite F₁₆ :=
    Nat.finite_of_card_ne_zero (by rw [hcard16]; norm_num)
  -- Construct β ∈ F₁₆ with ∑_{r < 8} β^(2^r) = u
  have hu256 : u ^ 256 = u + 1 := (hAS16.2 u hu).1
  let α₁₆ : F₁₆ := algebraMap (GaloisField 2 8) F₁₆ α
  have hα₁₆_256 : α₁₆ ^ 256 = α₁₆ := by
    dsimp [α₁₆]
    rw [← map_pow, pow_256_eq_self_of_card_256 hcard8 α]
  have hTr_α₁₆ : (iterFrobAdd 7 : Polynomial F₁₆).eval α₁₆ = 1 := by
    rw [iterFrobAdd_seven_eq_sum, eval_finsetSum]
    simp only [eval_pow, eval_X, α₁₆, ← map_pow]
    rw [← map_sum, hTr, map_one]
  let β₀ : F₁₆ := α₁₆ * u
  let w : F₁₆ := (iterFrobAdd 7 : Polynomial F₁₆).eval β₀
  have hw_sq : w ^ 2 + w = α₁₆ := by
    have hs8 : (iterFrobAdd 8 : Polynomial F₁₆) = X ^ 256 + X := by
      have h3 := iterFrobAdd_two_pow_char2 (L := F₁₆) 3
      have h3a : (2 ^ 3 : ℕ) = 8 := by norm_num
      have h3b : (2 ^ 8 : ℕ) = 256 := by norm_num
      rw [h3a, h3b] at h3
      exact h3
    have hw8 : w ^ 2 + w = (iterFrobAdd 8 : Polynomial F₁₆).eval β₀ := by
      have h78 : (iterFrobAdd 8 : Polynomial F₁₆) = (iterFrobAdd 7) ^ 2 + iterFrobAdd 7 := rfl
      rw [h78, eval_add, eval_pow]
    rw [hw8, hs8, eval_add, eval_pow, eval_X]
    dsimp [β₀]
    rw [mul_pow, hα₁₆_256, hu256, mul_add, mul_one]
    calc
      (α₁₆ * u + α₁₆) + α₁₆ * u = (α₁₆ * u + α₁₆ * u) + α₁₆ := by ring
      _ = α₁₆ := by rw [add_self_eq_zero_char2, zero_add]
  have hu_sq : u ^ 2 + u = α₁₆ := by
    calc
      u ^ 2 + u = (u ^ 2 + u + α₁₆) + α₁₆ := by
        rw [add_assoc, add_self_eq_zero_char2, add_zero]
      _ = α₁₆ := by rw [hu, zero_add]
  have hwu_cases : w = u ∨ w = u + 1 := by
    have h0 : (w + u) * ((w + u) + 1) = 0 := by
      calc
        (w + u) * ((w + u) + 1) = (w + u) ^ 2 + (w + u) := by ring
        _ = (w ^ 2 + w) + (u ^ 2 + u) := by rw [add_sq_char2]; ring
        _ = 0 := by rw [hw_sq, hu_sq, add_self_eq_zero_char2]
    rcases mul_eq_zero.mp h0 with h1 | h2
    · left
      calc
        w = (w + u) + u := by rw [add_assoc, add_self_eq_zero_char2, add_zero]
        _ = u := by rw [h1, zero_add]
    · right
      calc
        w = ((w + u) + 1) + (u + 1) := by
          have : ((w + u) + 1) + (u + 1) = w + (u + u) + (1 + 1) := by ring
          rw [this, add_self_eq_zero_char2, add_self_eq_zero_char2, add_zero, add_zero]
        _ = u + 1 := by rw [h2, zero_add]
  let β : F₁₆ := β₀
  have hβ_def : β = algebraMap (GaloisField 2 8) F₁₆ α * u := rfl
  have hw_eq_sum : w = ∑ r ∈ Finset.range 8, β ^ (2 ^ r) := by
    dsimp [w, β]
    rw [iterFrobAdd_seven_eq_sum, eval_finsetSum]
    simp
  have hδ : (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u ∨
      (∑ r ∈ Finset.range 8, β ^ (2 ^ r)) = u + 1 := by
    rwa [← hw_eq_sum]
  -- Quartic Artin-Schreier extension F₃₂ = AdjoinRoot (X^2 + X + β)
  let P₃₂ : Polynomial F₁₆ := X ^ 2 + X + C β
  rcases monic_and_natDegree_X_sq_add_X_add_C β with ⟨hP₃₂_mon, hP₃₂_deg⟩
  have hirr₃₂ : Irreducible P₃₂ := by
    refine irreducible_quadratic_of_no_root' P₃₂ hP₃₂_mon hP₃₂_deg ?_
    intro y hy
    have hy_sq : y ^ 2 + y = β := by
      have h0 : y ^ 2 + y + β = 0 := by simpa [P₃₂] using hy
      calc
        y ^ 2 + y = (y ^ 2 + y + β) + β := by
          rw [add_assoc, add_self_eq_zero_char2, add_zero]
        _ = β := by rw [h0, zero_add]
    have hy256 : y ^ 256 + y = w := by
      have htel := frob_telescoping_char2 8 y
      have h2_8_eq : (2 ^ 8 : ℕ) = 256 := by norm_num
      rw [h2_8_eq] at htel
      rw [htel]
      simp_rw [hy_sq]
      exact hw_eq_sum.symm
    have hu_not_F8 : u ∉ Set.range (algebraMap (GaloisField 2 8) F₁₆) := by
      rintro ⟨c, hc⟩
      have hc256 : (algebraMap (GaloisField 2 8) F₁₆ c) ^ 256 =
          algebraMap (GaloisField 2 8) F₁₆ c := by
        rw [← map_pow, pow_256_eq_self_of_card_256 hcard8 c]
      rw [hc, hu256] at hc256
      simp at hc256
    rcases quadratic_ext_decomp hfin₁₆ u hu_not_F8 y with ⟨a₀, a₁, rfl⟩
    have hfrob_y : (algebraMap (GaloisField 2 8) F₁₆ a₀ +
        algebraMap (GaloisField 2 8) F₁₆ a₁ * u) ^ 256 +
        (algebraMap (GaloisField 2 8) F₁₆ a₀ +
          algebraMap (GaloisField 2 8) F₁₆ a₁ * u) =
        algebraMap (GaloisField 2 8) F₁₆ a₁ :=
      (hAS16.2 u hu).2 a₀ a₁
    rw [hy256] at hfrob_y
    rcases hwu_cases with hwu | hwu1
    · rw [hwu] at hfrob_y
      exact hu_not_F8 ⟨a₁, hfrob_y.symm⟩
    · rw [hwu1] at hfrob_y
      apply hu_not_F8
      refine ⟨a₁ + 1, ?_⟩
      rw [map_add, map_one, ← hfrob_y, add_assoc, add_self_eq_zero_char2, add_zero]
  let _ : Fact (Irreducible P₃₂) := ⟨hirr₃₂⟩
  let F₃₂ : Type := AdjoinRoot P₃₂
  let v : F₃₂ := AdjoinRoot.root P₃₂
  have hv : v ^ 2 + v + algebraMap F₁₆ F₃₂ β = 0 := by
    have hroot := AdjoinRoot.eval₂_root P₃₂
    simp only [P₃₂, eval₂_add, eval₂_pow, eval₂_X, eval₂_C] at hroot
    rwa [← AdjoinRoot.algebraMap_eq] at hroot
  have hfin₃₂ : Module.finrank F₁₆ F₃₂ = 2 := by
    change Module.finrank F₁₆ (AdjoinRoot P₃₂) = 2
    rw [PowerBasis.finrank (AdjoinRoot.powerBasis hP₃₂_mon.ne_zero),
      AdjoinRoot.powerBasis_dim hP₃₂_mon.ne_zero, hP₃₂_deg]
  have _ : FiniteDimensional F₁₆ F₃₂ :=
    FiniteDimensional.of_finrank_eq_succ (by omega : Module.finrank F₁₆ F₃₂ = 1 + 1)
  have hcard32 : Nat.card F₃₂ = 2 ^ 32 := by
    rw [Module.natCard_eq_pow_finrank (K := F₁₆) (V := F₃₂), hcard16, hfin₃₂]
    norm_num
  have hfin32_inst : Finite F₃₂ :=
    Nat.finite_of_card_ne_zero (by rw [hcard32]; norm_num)
  -- Apply Part-II theorems to extract all PhiLCH16 & PhiLCH32 collapse conclusions
  have hphi16 := phiLCH16_seam_and_subfield_collapse hcard8 hfin₁₆ α hTr u hu e he
  have hphi32_q := phiLCH32_quartic_frobenius_and_W24_maps hcard8 hfin₁₆ hfin₃₂ α hTr u hu β hδ v hv e he
  have hphi32_s := phiLCH32_seam_and_double_subfield_collapse hcard8 hfin₁₆ hfin₃₂ α hTr u hu β hδ v hv e he
  refine ⟨e, α, F₁₆, F₃₂, inferInstance, hfin16_inst, inferInstance, inferInstance, inferInstance,
    inferInstance, hfin32_inst, inferInstance, inferInstance, inferInstance, inferInstance,
    inferInstance, inferInstance, u, β, v,
    hcard8, hcard16, hcard32, hfin₁₆, hfin₃₂, he, hTr, hu, hβ_def, hδ, hv, ?_, ?_⟩
  · intro n hn9 hn16 j hnj1 hjn
    exact (hphi16.2.2.2.2.2.2 n hn16 j (Nat.le_of_lt hjn)).mpr (by omega)
  · dsimp
    refine ⟨hphi32_q.2.2.2.2.2.2.1, hphi32_q.2.2.2.2.2.2.2, ?_⟩
    intro n hn17 hn24
    refine ⟨?_, ?_⟩
    · intro j hnj1 hjn
      exact ((hphi32_s.2.2.2 n hn24).2 j (Nat.le_of_lt hjn)).1.mpr (by omega)
    · intro j hnj1 hjn8
      exact ((hphi32_s.2.2.2 n hn24).2 j (by omega)).2.mpr (by omega)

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
  let _ : Fact (Nat.Prime 2) := ⟨Nat.prime_two⟩
  have _ : CharP (GaloisField 2 8) 2 := charP_two_of_algebra_zmod2
  classical
  let decF8 : DecidableEq (GaloisField 2 8) := Classical.decEq (GaloisField 2 8)
  rcases exists_cantor_chain_and_trace_one_gf256 with ⟨_, v, _, hv_cantor, _⟩
  rcases cantorChain_unit_normalized_and_independent v hv_cantor with ⟨hli8, hunit8⟩
  have hli4 : LinearIndependent (ZMod 2) (fun i : Fin 4 => v i) :=
    hli8.comp (Fin.castLE (by decide : 4 ≤ 8)) (Fin.castLE_injective _)
  -- Subspaces W = V_4 (|W| = 16) and B₀ = V_2 (|B₀| = 4)
  rcases subspacePoly_ker_and_prod v hli4 (by decide : 4 ≤ 4) with
    ⟨_, _, hs4_ker, ⟨W, hW_set, hW_card, hs4_prod⟩⟩
  rcases subspacePoly_ker_and_prod v hli4 (by decide : 2 ≤ 4) with
    ⟨_, _, hs2_ker, ⟨B₀, hB₀_set, hB₀_card, hs2_prod⟩⟩
  norm_num at hW_card hB₀_card
  have h0_B₀ : (0 : GaloisField 2 8) ∈ B₀ := by
    have h0_span : (0 : GaloisField 2 8) ∈ (subspaceSpan v 2 : Set (GaloisField 2 8)) :=
      Submodule.zero_mem _
    rwa [← hB₀_set] at h0_span
  have hB₀_sub_W : B₀ ⊆ W := by
    intro z hz
    have hz_span2 : z ∈ (subspaceSpan v 2 : Set (GaloisField 2 8)) := by rwa [← hB₀_set]
    have hmono : subspaceSpan v 2 ≤ subspaceSpan v 4 :=
      Submodule.span_mono (Set.image_mono (fun k hk => lt_trans hk (by decide : 2 < 4)))
    have hz_span4 : z ∈ (subspaceSpan v 4 : Set (GaloisField 2 8)) := hmono hz_span2
    rwa [← hW_set] at hz_span4
  let I_data : Finset (GaloisField 2 8) := W \ B₀
  have hI_card : I_data.card = 12 := by
    dsimp [I_data]
    rw [Finset.card_sdiff_of_subset hB₀_sub_W, hW_card, hB₀_card]
  -- Enumerate B₀ with y : Fin 4 → F₈ (y 0 = 0) and I_data with x : Fin 12 → F₈
  let B₀' : Finset (GaloisField 2 8) := B₀.erase 0
  have hB₀'_card : B₀'.card = 3 := by
    dsimp [B₀']
    rw [Finset.card_erase_of_mem h0_B₀, hB₀_card]
  let eB : Fin 3 ≃ B₀' := (B₀'.equivFinOfCardEq hB₀'_card).symm
  let y : Fin 4 → GaloisField 2 8 := Fin.cases 0 (fun r => (eB r).1)
  have hy0 : y 0 = 0 := Fin.cases_zero
  have hy_inj : Function.Injective y := by
    intro a b
    refine Fin.cases ?_ ?_ a
    · refine Fin.cases (fun _ => rfl) ?_ b
      intro r hr
      simp only [y, Fin.cases_zero, Fin.cases_succ] at hr
      exact False.elim ((Finset.ne_of_mem_erase (eB r).2) hr.symm)
    · intro r₁
      refine Fin.cases ?_ ?_ b
      · intro hr
        simp only [y, Fin.cases_zero, Fin.cases_succ] at hr
        exact False.elim ((Finset.ne_of_mem_erase (eB r₁).2) hr)
      · intro r₂ hr
        simp only [y, Fin.cases_succ] at hr
        exact congrArg Fin.succ (eB.injective (Subtype.ext hr))
  have hy_mem : ∀ r : Fin 4, y r ∈ B₀ := by
    refine Fin.cases h0_B₀ ?_
    intro r
    simp only [y, Fin.cases_succ]
    exact Finset.mem_of_mem_erase (eB r).2
  have hB₀_range : (↑B₀ : Set (GaloisField 2 8)) = Set.range y := by
    ext z
    constructor
    · intro hz
      by_cases hz0 : z = 0
      · exact ⟨0, by rw [hy0, hz0]⟩
      · have hz' : z ∈ B₀' := Finset.mem_erase.mpr ⟨hz0, hz⟩
        refine ⟨(eB.symm ⟨z, hz'⟩).succ, ?_⟩
        simp [y]
    · rintro ⟨r, rfl⟩
      exact hy_mem r
  let eX : Fin 12 ≃ I_data := (I_data.equivFinOfCardEq hI_card).symm
  let x : Fin 12 → GaloisField 2 8 := fun j => (eX j).1
  have hx_inj : Function.Injective x := by
    intro j₁ j₂ hj
    exact eX.injective (Subtype.ext hj)
  have hx_mem : ∀ j : Fin 12, x j ∈ I_data := fun j => (eX j).2
  have hI_range : (↑I_data : Set (GaloisField 2 8)) = Set.range x := by
    ext z
    constructor
    · intro hz
      exact ⟨eX.symm ⟨z, hz⟩, by simp [x]⟩
    · rintro ⟨j, rfl⟩
      exact hx_mem j
  have hxy_ne : ∀ r : Fin 4, ∀ j : Fin 12, y r ≠ x j := by
    intro r j heq
    have hx_not : x j ∉ B₀ := (Finset.mem_sdiff.mp (hx_mem j)).2
    exact hx_not (heq ▸ hy_mem r)
  -- Combined evaluation tuple ξ = [x | y] : Fin 16 → F₈
  let ξ : Fin 16 → GaloisField 2 8 := combineVec x y
  have hξ_left : ∀ j : Fin 12, ξ (Fin.castAdd 4 j) = x j := Fin.addCases_left
  have hξ_right : ∀ r : Fin 4, ξ (Fin.natAdd 12 r) = y r := Fin.addCases_right
  have hξ_inj : Function.Injective ξ := by
    intro i₁ i₂
    refine Fin.addCases (m := 12) (n := 4) ?_ ?_ i₁
    · intro j₁
      refine Fin.addCases (m := 12) (n := 4) ?_ ?_ i₂
      · intro j₂ h
        rw [hξ_left, hξ_left] at h
        exact congrArg (Fin.castAdd 4) (hx_inj h)
      · intro r₂ h
        rw [hξ_left, hξ_right] at h
        exact False.elim (hxy_ne r₂ j₁ h.symm)
    · intro r₁
      refine Fin.addCases (m := 12) (n := 4) ?_ ?_ i₂
      · intro j₂ h
        rw [hξ_right, hξ_left] at h
        exact False.elim (hxy_ne r₁ j₂ h)
      · intro r₂ h
        rw [hξ_right, hξ_right] at h
        exact congrArg (Fin.natAdd 12) (hy_inj h)
  -- Match Finset products with subspacePoly v 4 and subspacePoly v 2
  have hmap_x : Finset.univ.map ⟨x, hx_inj⟩ = I_data := by
    apply Finset.eq_of_subset_of_card_le
    · intro z hz
      rcases Finset.mem_map.mp hz with ⟨j, _, rfl⟩
      exact hx_mem j
    · simp [hI_card]
  have hmap_y : Finset.univ.map ⟨y, hy_inj⟩ = B₀ := by
    apply Finset.eq_of_subset_of_card_le
    · intro z hz
      rcases Finset.mem_map.mp hz with ⟨r, _, rfl⟩
      exact hy_mem r
    · simp [hB₀_card]
  have hmap_ξ : Finset.univ.map ⟨ξ, hξ_inj⟩ = W := by
    apply Finset.eq_of_subset_of_card_le
    · intro z hz
      rcases Finset.mem_map.mp hz with ⟨i, _, rfl⟩
      simp only [Function.Embedding.coeFn_mk]
      refine Fin.addCases (m := 12) (n := 4) ?_ ?_ i
      · intro j
        rw [hξ_left]
        exact (Finset.mem_sdiff.mp (hx_mem j)).1
      · intro r
        rw [hξ_right]
        exact hB₀_sub_W (hy_mem r)
    · simp [hW_card]
  have hW_grs_eq : (∏ i : Fin 16, (X - C (ξ i))) = subspacePoly v 4 := by
    rw [hs4_prod, ← hmap_ξ, Finset.prod_map]
    rfl
  have hs4_deriv : (subspacePoly v 4).derivative = 1 := (hunit8 4 (by decide)).2.2
  have hs2_deriv : (subspacePoly v 2).derivative = 1 := (hunit8 2 (by decide)).2.2
  have hW_grs_deriv : (∏ i : Fin 16, (X - C (ξ i))).derivative = 1 := by
    rw [hW_grs_eq, hs4_deriv]
  -- GRS parity-check matrix with unit weights v_wt = 1
  have hgrs := grs_dual_orthogonality_and_mds (K := 12) (R := 4) ξ hξ_inj
    (fun _ => (1 : GaloisField 2 8)) (fun _ => one_ne_zero)
  dsimp at hgrs
  rcases hgrs with ⟨_, hMDS_grs, horth_grs⟩
  let v_wt : Fin 16 → GaloisField 2 8 := fun _ => 1
  have hv_grs_eq : ∀ i : Fin 16,
      ((1 : GaloisField 2 8) * (∏ j : Fin 16, (X - C (ξ j))).derivative.eval (ξ i))⁻¹ = 1 := by
    intro i
    rw [hW_grs_deriv, eval_one, mul_one, inv_one]
  let H_D : Matrix (Fin 4) (Fin 12) (GaloisField 2 8) := fun t j => (x j) ^ (t : ℕ)
  let H_P : Matrix (Fin 4) (Fin 4) (GaloisField 2 8) := fun t r => (y r) ^ (t : ℕ)
  have hH_sys_entry : ∀ t : Fin 4, ∀ i : Fin 16,
      systematicParityCheck H_D H_P t i = v_wt i * (ξ i) ^ (t : ℕ) := by
    intro t i
    refine Fin.addCases (m := 12) (n := 4) ?_ ?_ i
    · intro j
      rw [hξ_left]
      change Fin.addCases (fun j => H_D t j) (fun p => H_P t p) (Fin.castAdd 4 j) =
        1 * (x j) ^ (t : ℕ)
      rw [Fin.addCases_left, one_mul]
    · intro r
      rw [hξ_right]
      change Fin.addCases (fun j => H_D t j) (fun p => H_P t p) (Fin.natAdd 12 r) =
        1 * (y r) ^ (t : ℕ)
      rw [Fin.addCases_right, one_mul]
  have hH_sys_eq : systematicParityCheck H_D H_P =
      (fun (t : Fin 4) (i : Fin 16) =>
        ((1 : GaloisField 2 8) * (∏ j : Fin 16, (X - C (ξ j))).derivative.eval (ξ i))⁻¹ *
          (ξ i) ^ (t : ℕ)) := by
    ext t i
    rw [hH_sys_entry t i, hv_grs_eq i]
  have hMDS : IsMDSParityCheck (systematicParityCheck H_D H_P) := by
    rwa [hH_sys_eq]
  have hHP_sub : H_P = (systematicParityCheck H_D H_P).submatrix id (Fin.natAddEmb 12) := by
    ext t r
    change H_P t r = Fin.addCases (fun j => H_D t j) (fun p => H_P t p) (Fin.natAdd 12 r)
    rw [Fin.addCases_right]
  have hHP_unit : IsUnit H_P.det := by
    rw [hHP_sub]
    exact hMDS.2 (Fin.natAddEmb 12)
  -- Scaled-Cauchy Lagrange polynomials L j and generator G
  let A_D : Polynomial (GaloisField 2 8) := ∏ j : Fin 12, (X - C (x j))
  let A_D_erase : Fin 12 → Polynomial (GaloisField 2 8) :=
    fun j => ∏ m ∈ Finset.univ.erase j, (X - C (x m))
  have hAD_split : ∀ j : Fin 12, A_D = (X - C (x j)) * A_D_erase j := by
    intro j
    dsimp [A_D, A_D_erase]
    exact (Finset.mul_prod_erase Finset.univ (fun m => X - C (x m)) (Finset.mem_univ j)).symm
  have hAD_deriv_eval : ∀ j : Fin 12, A_D.derivative.eval (x j) = (A_D_erase j).eval (x j) := by
    intro j
    conv_lhs => rw [hAD_split j]
    rw [derivative_mul, derivative_sub, derivative_X, derivative_C, sub_zero, one_mul]
    simp
  have hAD_mul_s2 : A_D * subspacePoly v 2 = subspacePoly v 4 := by
    have hAP : (∏ r : Fin 4, (X - C (y r))) = subspacePoly v 2 := by
      rw [hs2_prod, ← hmap_y, Finset.prod_map]
      rfl
    have hdisj_IB : Disjoint I_data B₀ := Finset.sdiff_disjoint
    have hunion : I_data ∪ B₀ = W := Finset.sdiff_union_of_subset hB₀_sub_W
    rw [← hAP, hs4_prod, ← hunion, Finset.prod_union hdisj_IB]
    congr 1
    · rw [← hmap_x, Finset.prod_map]; rfl
    · rw [← hmap_y, Finset.prod_map]; rfl
  have hAD_deriv_id : A_D.derivative * subspacePoly v 2 + A_D = 1 := by
    have hd := congrArg Polynomial.derivative hAD_mul_s2
    rw [derivative_mul, hs2_deriv, hs4_deriv, mul_one] at hd
    exact hd
  have hAD_eval_y : ∀ r : Fin 4, A_D.eval (y r) = 1 := by
    intro r
    have hs2_yr : (subspacePoly v 2).eval (y r) = 0 := by
      rw [hs2_ker]
      have hmem : y r ∈ (↑B₀ : Set (GaloisField 2 8)) := hy_mem r
      rwa [hB₀_set] at hmem
    have hev := congrArg (Polynomial.eval (y r)) hAD_deriv_id
    simpa [hs2_yr] using hev
  let R_wt : Fin 4 → GaloisField 2 8 := fun _ => 1
  let C_wt : Fin 12 → GaloisField 2 8 := fun j => (subspacePoly v 2).eval (x j)
  have hC_ne : ∀ j : Fin 12, C_wt j ≠ 0 := by
    intro j h0
    have hmem_span : x j ∈ subspaceSpan v 2 := (hs2_ker (x j)).mp h0
    have hmem_B : x j ∈ B₀ := by
      have : x j ∈ (↑B₀ : Set (GaloisField 2 8)) := by rwa [hB₀_set]
      exact this
    exact (Finset.mem_sdiff.mp (hx_mem j)).2 hmem_B
  have hAD_erase_eval_x : ∀ j : Fin 12, C_wt j * (A_D_erase j).eval (x j) = 1 := by
    intro j
    have hAD_xj : A_D.eval (x j) = 0 := by
      rw [hAD_split j, eval_mul, eval_sub, eval_X, eval_C, sub_self, zero_mul]
    have hev := congrArg (Polynomial.eval (x j)) hAD_deriv_id
    simp only [eval_add, eval_mul, eval_one, hAD_xj, add_zero, hAD_deriv_eval j] at hev
    rw [mul_comm]
    exact hev
  let L : Fin 12 → Polynomial (GaloisField 2 8) :=
    fun j => C (C_wt j) * A_D_erase j
  have hL_deg : ∀ j : Fin 12, (L j).degree < (12 : WithBot ℕ) := by
    intro j
    have hmon_er : (A_D_erase j).Monic :=
      monic_prod_of_monic _ _ (fun m _ => monic_X_sub_C (x m))
    have hdeg_er : (A_D_erase j).natDegree = 11 := by
      dsimp [A_D_erase]
      rw [natDegree_prod_of_monic _ _ (fun m _ => monic_X_sub_C (x m))]
      simp
    calc
      (L j).degree ≤ (C (C_wt j)).degree + (A_D_erase j).degree := degree_mul_le _ _
      _ ≤ 0 + (11 : WithBot ℕ) :=
          add_le_add degree_C_le (by rw [degree_eq_natDegree hmon_er.ne_zero, hdeg_er]; rfl)
      _ < (12 : WithBot ℕ) := by decide
  have hL_eval_x : ∀ j m : Fin 12, (L j).eval (x m) = if m = j then 1 else 0 := by
    intro j m
    dsimp [L]
    rw [eval_mul, eval_C]
    by_cases hmj : m = j
    · subst hmj
      simp only [↓reduceIte]
      exact hAD_erase_eval_x m
    · simp only [hmj, ↓reduceIte]
      have h0 : (A_D_erase j).eval (x m) = 0 := by
        dsimp [A_D_erase]
        rw [eval_prod]
        exact Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨hmj, Finset.mem_univ m⟩) (by simp)
      rw [h0, mul_zero]
  let G : Matrix (Fin 4) (Fin 12) (GaloisField 2 8) :=
    fun r j => R_wt r * C_wt j / (y r + x j)
  have hL_eval_y : ∀ r : Fin 4, ∀ j : Fin 12, (L j).eval (y r) = G r j := by
    intro r j
    have hsum_ne : y r + x j ≠ 0 := by
      rw [← sub_eq_add_char2]
      exact sub_ne_zero.mpr (hxy_ne r j)
    have hprod_yr : (y r + x j) * (A_D_erase j).eval (y r) = 1 := by
      rw [← sub_eq_add_char2]
      have hev := congrArg (Polynomial.eval (y r)) (hAD_split j)
      rw [hAD_eval_y r, eval_mul, eval_sub, eval_X, eval_C] at hev
      exact hev.symm
    dsimp [L, G, R_wt]
    rw [eval_mul, eval_C, one_mul, eq_div_iff hsum_ne]
    calc
      C_wt j * (A_D_erase j).eval (y r) * (y r + x j)
        = C_wt j * ((y r + x j) * (A_D_erase j).eval (y r)) := by ring
      _ = C_wt j := by rw [hprod_yr, mul_one]
  have hHG_zero : H_D + H_P * G = 0 := by
    ext t j
    rw [Matrix.add_apply, Matrix.zero_apply]
    have horth_j : ((systematicParityCheck H_D H_P).mulVec (fun i => (L j).eval (ξ i))) t = 0 := by
      rw [hH_sys_eq]
      simpa [one_mul] using congrFun (horth_grs (L j) (hL_deg j)) t
    rw [← horth_j]
    simp only [Matrix.mulVec, dotProduct, Fin.sum_univ_add]
    congr 1
    · have hterm : ∀ m : Fin 12,
          systematicParityCheck H_D H_P t (Fin.castAdd 4 m) *
            (L j).eval (ξ (Fin.castAdd 4 m)) =
          if m = j then H_D t j else 0 := by
        intro m
        simp only [systematicParityCheck, ξ, combineVec, Fin.addCases_left, hL_eval_x j m]
        by_cases hmj : m = j
        · subst hmj; simp
        · simp [hmj]
      simp_rw [hterm]
      simp
    · rw [Matrix.mul_apply]
      refine Finset.sum_congr rfl ?_
      intro r _
      simp only [systematicParityCheck, ξ, combineVec, Fin.addCases_right, hL_eval_y r j]
  -- Witness error/erasure parameters
  let j_star : Fin 12 := 0
  let Δ : GaloisField 2 8 := 1
  let U_D : Finset (GaloisField 2 8) := {x j_star}
  have hUD_sub : U_D ⊆ I_data := Finset.singleton_subset_iff.mpr (hx_mem j_star)
  have hUD_card : U_D.card = 1 := Finset.card_singleton _
  -- Assemble all conjuncts
  refine ⟨decF8, v, W, B₀, I_data, U_D, H_D, H_P, G, y, x, ξ, v_wt, R_wt, C_wt, j_star, Δ,
    hli4, hW_set, hB₀_set, hW_card, hB₀_card, rfl, hB₀_range, hI_range, hy_inj, hx_inj,
    hy0, rfl, hξ_inj, (fun _ => one_ne_zero), hH_sys_entry, hHP_unit, hHG_zero, hMDS,
    (fun r j => ⟨hxy_ne r j, one_ne_zero, hC_ne j, rfl⟩), one_ne_zero, rfl, hUD_sub, hUD_card,
    ?_, ?_, ?_⟩
  · -- 1. Shifted Forney at 2e + s = 4 = R boundary with y 0 = 0 ∈ ξ(I_er)
    let i₀ : Fin 16 := Fin.natAdd 12 (0 : Fin 4)
    let i₁ : Fin 16 := Fin.natAdd 12 (1 : Fin 4)
    let i_err : Fin 16 := Fin.castAdd 4 j_star
    have hi01 : i₀ ≠ i₁ := by decide
    let I_er : Finset (Fin 16) := {i₀, i₁}
    let E_err : Finset (Fin 16) := {i_err}
    let E_er : Fin 16 → GaloisField 2 8 := fun _ => 1
    let Δ_vec : Fin 16 → GaloisField 2 8 := fun _ => 1
    have hI_er_card : I_er.card = 2 := Finset.card_pair hi01
    have hE_err_card : E_err.card = 1 := Finset.card_singleton _
    have hdisj : Disjoint I_er E_err := by
      rw [Finset.disjoint_singleton_right]
      simp only [I_er, Finset.mem_insert, Finset.mem_singleton, not_or]
      decide
    have hξ_i0 : ξ i₀ = 0 := by
      rw [hξ_right (0 : Fin 4), hy0]
    have hi0_mem : i₀ ∈ I_er := Finset.mem_insert_self i₀ {i₁}
    refine ⟨I_er, E_err, E_er, Δ_vec, hI_er_card, rfl, hdisj,
      by rw [hE_err_card, hI_er_card], hi0_mem, hξ_i0, rfl,
      (fun _ _ => one_ne_zero), ?_⟩
    dsimp
    have hmod := shifted_forney_modified_syndrome_identity I_er E_err ξ v_wt E_er Δ_vec 4 0
      (by rw [hI_er_card]; decide)
    rw [hI_er_card, Nat.add_zero] at hmod
    rw [hmod]
    simp only [E_err, Finset.sum_singleton, v_wt, Δ_vec, pow_zero, one_mul, mul_one,
      I_er, Finset.prod_pair hi01, eval_mul, eval_sub, eval_X, eval_C]
    have hne0 : ξ i_err - ξ i₀ ≠ 0 := by
      rw [hξ_left j_star, hξ_right (0 : Fin 4)]
      exact sub_ne_zero.mpr (Ne.symm (hxy_ne 0 j_star))
    have hne1 : ξ i_err - ξ i₁ ≠ 0 := by
      rw [hξ_left j_star, hξ_right (1 : Fin 4)]
      exact sub_ne_zero.mpr (Ne.symm (hxy_ne 1 j_star))
    exact mul_ne_zero hne0 hne1
  · -- 2. O(1) Möbius single-error ratio inversion
    dsimp
    have hy01_ne : y 0 ≠ y 1 := fun h => (by decide : (0 : Fin 4) ≠ 1) (hy_inj h)
    have hmoeb := scaled_cauchy_single_error_moebius_inversion (y 0) (y 1) hy01_ne
      x (fun j => ⟨hxy_ne 0 j, hxy_ne 1 j⟩) (R_wt 0) (R_wt 1) one_ne_zero one_ne_zero
      C_wt hC_ne j_star Δ one_ne_zero
    dsimp at hmoeb
    exact ⟨hmoeb.1.1, hmoeb.1.2, hmoeb.2.2.1, hmoeb.2.2.2.1⟩
  · -- 3. High-Rate Zero-Tail polynomial z and error codeword P_err
    let P_err : Polynomial (GaloisField 2 8) := L j_star
    let Syn : GaloisField 2 8 → GaloisField 2 8 := fun p => P_err.eval p
    let z : Polynomial (GaloisField 2 8) := C (C_wt j_star)
    refine ⟨Syn, z, P_err, ?_, ?_, ?_, ?_, hL_deg j_star, ?_, ?_, (fun _ _ => rfl)⟩
    · intro r
      simp [Syn, P_err, hL_eval_y r j_star, Δ]
    · exact C_ne_zero.mpr (hC_ne j_star)
    · rw [hUD_card]
      exact lt_of_le_of_lt degree_C_le (by decide : (0 : WithBot ℕ) < ((1 : ℕ) : WithBot ℕ))
    · intro p hp
      have hp_mem : p ∈ (↑B₀ : Set (GaloisField 2 8)) := hp
      rw [hB₀_range] at hp_mem
      rcases hp_mem with ⟨r, rfl⟩
      have hsum_ne : y r + x j_star ≠ 0 := by
        rw [← sub_eq_add_char2]
        exact sub_ne_zero.mpr (hxy_ne r j_star)
      simp only [z, eval_C, Syn, P_err, hL_eval_y r j_star, U_D, Finset.prod_singleton,
        eval_sub, eval_X, sub_eq_add_char2, G, R_wt, one_mul]
      exact (div_mul_cancel₀ (C_wt j_star) hsum_ne).symm
    · simpa [P_err, Δ] using hL_eval_x j_star j_star
    · intro q hq
      rcases Finset.mem_sdiff.mp hq with ⟨hq_I, hq_not_U⟩
      have hq_mem : q ∈ (↑I_data : Set (GaloisField 2 8)) := hq_I
      rw [hI_range] at hq_mem
      rcases hq_mem with ⟨m, rfl⟩
      have hmj : m ≠ j_star := by
        intro h
        apply hq_not_U
        simp [U_D, h]
      simpa [P_err, hmj] using hL_eval_x j_star m

end TowerLchShardEc
