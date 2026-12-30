module

public import TowerLchShardEc.ShardEcMds
import Mathlib.Algebra.Polynomial.BigOperators
import Mathlib.Algebra.Polynomial.Degree.Domain
import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Prod
import Mathlib.FieldTheory.Finite.Basic
import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.Finite
import Mathlib.LinearAlgebra.Dual.Defs
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.IntervalCases

@[expose] public section

/-!
# Closed-Form `GF(16)` Multi-Erasure Trace-Repair Quotient & `Module.finrank` Redundant-Bit Bounds

Machine-checked zero-`sorry`, zero-`native_decide` formalization of distributed Reed–Solomon
trace-repair algebra for **Cheetah-RS** (`catid/cheetah`):
1. `gf16_closed_form_trace_repair_quotient`:
   Derivative-free `GF(16)` (`p = 4` bits/byte) multi-erasure trace-repair quotient
   `H_a(X) = (C a * ℓ_e(X))^16 + G(X)^15 * (C a * ℓ_e(X))` (`deg H_a < 16h`, `(G(x) H_a(x))^16 =
   G(x) H_a(x)` for all `x ∈ F` when `∀ x, x^256 = x`, `H_a(ξ_{e*}) = a^16 ≠ 0` for `a ≠ 0`,
   `H_a(ξ_e) = 0` on all other erasures `e ∈ E \ {e*}`, and exact dual-codeword recovery of the
   shortened/punctured stripe byte `c_{e*}` from `GF(16)`-weighted survivor evaluations whenever
   `R ≥ 16h`).
2. `trace_repair_redundant_bit_finrank_bound`:
   Exact `Module.finrank (ZMod 2)` dimension-reduction theorem proving that for any `d`-dimensional
   `𝔽₂`-subspace `𝓑` of degree-`< r + h` check numerators taking values in a `p`-dimensional
   `𝔽₂`-subspace `U ≤ F` (`b_field = finrank_{𝔽₂} F`, `h = |E| ≤ K`), the null-erasure kernel
   `𝓝 = {B ∈ 𝓑 | ∀ e ∈ E, B(ξ_e) = 0 ∧ B'(ξ_e) = 0}` has dimension `≥ d - (p + b_field)h`, injects
   into `({i // i ∉ E} × Fin p → ZMod 2)`, annihilates every valid degree-`< K` stripe helper
   transmission vector, and bounds the `𝔽₂`-rank of the helper transmission space by
   `p(K + r - h) - (d - (p + b_field)h)` — yielding the `960`-bit (`120`-shard) bound at
   `(192 + 64, h = 4, p = 4, d = 96)` and `472`-bit (`59`-shard) bound at
   `(160 + 83, h = 2, p = 2, d = 30)`.
3. `nonvacuous_gf256_trace_repair_192_64_h4_cut`:
   Concrete zero-`native_decide` full-scale `GaloisField 2 8` (`|F| = 256`, `K = 192, r = 64,
   h = 4`) instantiation constructing `U = GF(16)` (`finrank = 4`) and an explicit `96`-dimensional
   degree-`< 68` `GF(16)`-valued polynomial subspace `𝓑₉₆` simultaneously witnessing closed-form
   `R = 64 = 16 * 4` quotient recovery and the `≤ 960`-bit (`120`-shard < `126` uniform) helper
   transmission rank bound for every `4`-shard erasure set `E`.
-/

namespace TowerLchShardEc

open Polynomial
open scoped BigOperators Matrix

/-! ### Helper Lemmas: Characteristic-`2` Frobenius-`16` & Lagrange Dual Orthogonality -/

private lemma char2_add_pow_16 {R : Type*} [CommRing R] [CharP R 2] (a b : R) :
    (a + b) ^ 16 = a ^ 16 + b ^ 16 := by
  have h2 : ∀ x y : R, (x + y) ^ 2 = x ^ 2 + y ^ 2 := by
    intro x y
    have htwo : (2 : R) = 0 := CharP.cast_eq_zero R 2
    calc (x + y) ^ 2 = x ^ 2 + 2 * (x * y) + y ^ 2 := by ring
      _ = x ^ 2 + y ^ 2 := by rw [htwo, zero_mul, add_zero]
  have h4 : ∀ x y : R, (x + y) ^ 4 = x ^ 4 + y ^ 4 := by
    intro x y
    calc (x + y) ^ 4 = ((x + y) ^ 2) ^ 2 := by ring
      _ = (x ^ 2 + y ^ 2) ^ 2 := by rw [h2]
      _ = x ^ 4 + y ^ 4 := by rw [h2]; ring
  have h8 : ∀ x y : R, (x + y) ^ 8 = x ^ 8 + y ^ 8 := by
    intro x y
    calc (x + y) ^ 8 = ((x + y) ^ 4) ^ 2 := by ring
      _ = (x ^ 4 + y ^ 4) ^ 2 := by rw [h4]
      _ = x ^ 8 + y ^ 8 := by rw [h2]; ring
  calc (a + b) ^ 16 = ((a + b) ^ 8) ^ 2 := by ring
    _ = (a ^ 8 + b ^ 8) ^ 2 := by rw [h8]
    _ = a ^ 16 + b ^ 16 := by rw [h2]; ring

private lemma lagrange_dual_orthogonality_of_degree_lt
    {K R : ℕ} {F : Type*} [Field F]
    (ξ : Fin (K + R) → F) (hξ : Function.Injective ξ)
    (f Q : Polynomial F)
    (hf : f.degree < (K : WithBot ℕ)) (hQ : Q.degree < (R : WithBot ℕ)) :
    let P : Polynomial F := ∏ j : Fin (K + R), (X - C (ξ j))
    (∑ i : Fin (K + R), (P.derivative.eval (ξ i))⁻¹ * (f.eval (ξ i) * Q.eval (ξ i))) = 0 := by
  dsimp only
  set P : Polynomial F := ∏ j : Fin (K + R), (X - C (ξ j))
  by_cases hQ0 : Q = 0
  · simp only [hQ0, eval_zero, mul_zero, Finset.sum_const_zero]
  · have hR_pos : 0 < R := by
      by_contra hR0
      have hR_eq : R = 0 := by omega
      rw [hR_eq] at hQ
      exact not_lt_of_ge (Polynomial.zero_le_degree_iff.mpr hQ0) hQ
    have hQ_nat : Q.natDegree < R := (natDegree_lt_iff_degree_lt hQ0).mpr hQ
    have hgrs := (grs_dual_orthogonality_and_mds ξ hξ (fun _ => (1 : F))
      (fun _ => one_ne_zero)).2.2 f hf
    have hrow : ∀ t : Fin R,
        (∑ i : Fin (K + R), (P.derivative.eval (ξ i))⁻¹ * (ξ i) ^ (t : ℕ) * f.eval (ξ i)) = 0 := by
      intro t
      have ht := congrFun hgrs t
      simpa [Matrix.mulVec, dotProduct, P] using ht
    have hQ_expand : ∀ x : F, Q.eval x = ∑ t : Fin R, Q.coeff t.1 * x ^ t.1 := by
      intro x
      rw [Polynomial.eval_eq_sum_range' (lt_of_lt_of_le hQ_nat (le_refl R)), ← Fin.sum_univ_eq_sum_range]
    have hterm : ∀ i : Fin (K + R),
        (P.derivative.eval (ξ i))⁻¹ * (f.eval (ξ i) * Q.eval (ξ i)) =
          ∑ t : Fin R, Q.coeff t.1 *
            ((P.derivative.eval (ξ i))⁻¹ * (ξ i) ^ (t : ℕ) * f.eval (ξ i)) := by
      intro i
      rw [hQ_expand (ξ i), Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun t _ => ?_
      ring
    simp_rw [hterm]
    rw [Finset.sum_comm]
    refine Finset.sum_eq_zero fun t _ => ?_
    rw [← Finset.mul_sum, hrow t, mul_zero]

private lemma prod_X_sub_C_dvd_of_roots_on_finset
    {F : Type*} [Field F] {α : Type*} [DecidableEq α]
    (s : Finset α) (ξ : α → F) (hξ : Function.Injective ξ)
    (B : Polynomial F) (hroots : ∀ e ∈ s, B.eval (ξ e) = 0) :
    (∏ e ∈ s, (X - C (ξ e))) ∣ B := by
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.prod_insert ha]
    have hdvd_s : (∏ e ∈ s, (X - C (ξ e))) ∣ B :=
      ih (fun e he => hroots e (Finset.mem_insert_of_mem he))
    rcases hdvd_s with ⟨Q_s, hB_eq⟩
    have ha_zero : B.eval (ξ a) = 0 := hroots a (Finset.mem_insert_self a s)
    rw [hB_eq, eval_mul, eval_prod] at ha_zero
    have hGs_ne : (∏ e ∈ s, (ξ a - ξ e)) ≠ 0 := by
      rw [Finset.prod_ne_zero_iff]
      intro e he hsub
      have hae : a = e := hξ (sub_eq_zero.mp hsub)
      exact ha (hae ▸ he)
    have hQs_zero : Q_s.eval (ξ a) = 0 := by
      have : (∏ x ∈ s, (X - C (ξ x)).eval (ξ a)) = ∏ e ∈ s, (ξ a - ξ e) := by
        refine Finset.prod_congr rfl fun e _ => by simp
      rw [this] at ha_zero
      exact (mul_eq_zero.mp ha_zero).resolve_left hGs_ne
    rcases Polynomial.dvd_iff_isRoot.mpr hQs_zero with ⟨Q, hQs_eq⟩
    refine ⟨Q, ?_⟩
    rw [hB_eq, hQs_eq]
    ring

/-! ### 1. Closed-Form Derivative-Free `GF(16)` Multi-Erasure Trace-Repair Quotient -/

/-- **Derivative-Free `GF(16)` (`p = 4`) Multi-Erasure Trace-Repair Quotient & Dual Recovery:**
Over any characteristic-`2` field `F` satisfying `∀ x : F, x ^ 256 = x` (such as `GF(256)`), given
`K + R` injective evaluation points `ξ : Fin (K + R) → F`, nonzero shortening scales
`Z : Fin (K + R) → F`, an erasure set `E : Finset (Fin (K + R))` with target erasure `e_star ∈ E`
(`h = E.card ≥ 1`), participant locator `P(X) = ∏ i, (X - C (ξ i))`, erasure locator
`G(X) = ∏ e ∈ E, (X - C (ξ e))`, normalized degree-`(h - 1)` Lagrange factor `ℓ_e(X)` on `E` at
`e_star`, and any scalar `a : F`, the closed-form quotient polynomial
`H_a(X) = (C a * ℓ_e(X))^16 + G(X)^15 * (C a * ℓ_e(X))` satisfies:
1. `H_a.degree < ((16 * E.card : ℕ) : WithBot ℕ)` (`deg H_a ≤ 16h - 1`);
2. `∀ x : F, (G.eval x * H_a.eval x) ^ 16 = G.eval x * H_a.eval x` (every helper weight lands in
   the `4`-bit subfield `GF(16) = {z ∈ F | z^16 = z}`);
3. `H_a.eval (ξ e_star) = a ^ 16` (`≠ 0` whenever `a ≠ 0`) and `∀ e ∈ E, e ≠ e_star →
   H_a.eval (ξ e) = 0` (exact derivative-free target erasure isolation); and
4. Whenever `16 * E.card ≤ R` (`R ≥ 16h`), every message polynomial `f` with `f.degree < K` and
   shortened stripe `c i = Z i * f.eval (ξ i)` satisfies the closed-form survivor dual identity
   recovering `c e_star` exclusively from `GF(16)`-projected surviving helper shards `Finset.univ \ E`. -/
theorem gf16_closed_form_trace_repair_quotient
    {K R : ℕ} {F : Type*} [Field F] [CharP F 2]
    (hF256 : ∀ x : F, x ^ 256 = x)
    (ξ : Fin (K + R) → F) (hξ : Function.Injective ξ)
    (Z : Fin (K + R) → F) (hZ : ∀ i, Z i ≠ 0)
    (E : Finset (Fin (K + R))) (e_star : Fin (K + R)) (he_star : e_star ∈ E)
    (a : F) :
    let P : Polynomial F := ∏ i : Fin (K + R), (X - C (ξ i))
    let G : Polynomial F := ∏ e ∈ E, (X - C (ξ e))
    let ℓ_raw : Polynomial F := ∏ e ∈ E.erase e_star, (X - C (ξ e))
    let ℓ_e : Polynomial F := C (ℓ_raw.eval (ξ e_star))⁻¹ * ℓ_raw
    let H_a : Polynomial F := (C a * ℓ_e) ^ 16 + G ^ 15 * (C a * ℓ_e)
    ℓ_raw.eval (ξ e_star) ≠ 0 ∧
    ℓ_e.eval (ξ e_star) = 1 ∧
    H_a.degree < ((16 * E.card : ℕ) : WithBot ℕ) ∧
    (∀ x : F, (G.eval x * H_a.eval x) ^ 16 = G.eval x * H_a.eval x) ∧
    H_a.eval (ξ e_star) = a ^ 16 ∧
    (a ≠ 0 → H_a.eval (ξ e_star) ≠ 0) ∧
    (∀ e ∈ E, e ≠ e_star → H_a.eval (ξ e) = 0) ∧
    (16 * E.card ≤ R →
      ∀ f : Polynomial F, f.degree < (K : WithBot ℕ) →
        let c : Fin (K + R) → F := fun i => Z i * f.eval (ξ i)
        (Z e_star * P.derivative.eval (ξ e_star))⁻¹ * c e_star * a ^ 16 =
          ∑ i ∈ Finset.univ \ E,
            ((Z i * P.derivative.eval (ξ i) * G.eval (ξ i))⁻¹ * c i) *
              (G.eval (ξ i) * H_a.eval (ξ i))) := by
  classical
  dsimp only
  let P : Polynomial F := ∏ i : Fin (K + R), (X - C (ξ i))
  let G : Polynomial F := ∏ e ∈ E, (X - C (ξ e))
  let ℓ_raw : Polynomial F := ∏ e ∈ E.erase e_star, (X - C (ξ e))
  let ℓ_e : Polynomial F := C (ℓ_raw.eval (ξ e_star))⁻¹ * ℓ_raw
  let H_a : Polynomial F := (C a * ℓ_e) ^ 16 + G ^ 15 * (C a * ℓ_e)
  have hE_pos : 1 ≤ E.card := Finset.card_pos.mpr ⟨e_star, he_star⟩
  have hℓ_raw_ne : ℓ_raw.eval (ξ e_star) ≠ 0 := by
    dsimp only [ℓ_raw]
    rw [eval_prod, Finset.prod_ne_zero_iff]
    intro e he
    simp only [eval_sub, eval_X, eval_C]
    rcases Finset.mem_erase.mp he with ⟨hne, _⟩
    exact sub_ne_zero.mpr (fun h => hne (hξ h.symm))
  have hℓ_one : ℓ_e.eval (ξ e_star) = 1 := by
    dsimp only [ℓ_e]
    rw [eval_mul, eval_C, inv_mul_cancel₀ hℓ_raw_ne]
  have hℓ_zero : ∀ e ∈ E, e ≠ e_star → ℓ_e.eval (ξ e) = 0 := by
    intro e he hne
    have hraw0 : ℓ_raw.eval (ξ e) = 0 := by
      dsimp only [ℓ_raw]
      rw [eval_prod]
      exact Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨hne, he⟩) (by simp)
    dsimp only [ℓ_e]
    rw [eval_mul, hraw0, mul_zero]
  have hG_zero : ∀ e ∈ E, G.eval (ξ e) = 0 := by
    intro e he
    dsimp only [G]
    rw [eval_prod]
    exact Finset.prod_eq_zero he (by simp)
  have hG_ne : ∀ i : Fin (K + R), i ∉ E → G.eval (ξ i) ≠ 0 := by
    intro i hi
    dsimp only [G]
    rw [eval_prod, Finset.prod_ne_zero_iff]
    intro e he
    simp only [eval_sub, eval_X, eval_C]
    exact sub_ne_zero.mpr (fun h => hi (hξ h ▸ he))
  have hG_deg : G.natDegree = E.card := by
    dsimp only [G]
    rw [natDegree_prod_of_monic _ _ (fun e _ => monic_X_sub_C (ξ e))]
    simp
  have hℓ_raw_deg : ℓ_raw.natDegree = E.card - 1 := by
    dsimp only [ℓ_raw]
    rw [natDegree_prod_of_monic _ _ (fun e _ => monic_X_sub_C (ξ e))]
    simp [Finset.card_erase_of_mem he_star]
  have hCaℓ_deg : (C a * ℓ_e).natDegree ≤ E.card - 1 := by
    dsimp only [ℓ_e]
    rw [← mul_assoc, ← C_mul]
    exact (Polynomial.natDegree_C_mul_le _ _).trans (le_of_eq hℓ_raw_deg)
  have hHa_deg_lt : H_a.degree < ((16 * E.card : ℕ) : WithBot ℕ) := by
    refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ ?_)
    · have h16_lt : ((C a * ℓ_e) ^ 16).natDegree < 16 * E.card := by
        have h16 : ((C a * ℓ_e) ^ 16).natDegree ≤ 16 * (E.card - 1) :=
          (Polynomial.natDegree_pow_le).trans (Nat.mul_le_mul_left 16 hCaℓ_deg)
        omega
      exact lt_of_le_of_lt degree_le_natDegree
        (show (((C a * ℓ_e) ^ 16).natDegree : WithBot ℕ) < ((16 * E.card : ℕ) : WithBot ℕ) from
          WithBot.coe_lt_coe.mpr h16_lt)
    · have h15_lt : (G ^ 15 * (C a * ℓ_e)).natDegree < 16 * E.card := by
        have h15 : (G ^ 15).natDegree ≤ 15 * E.card := by
          have h := Polynomial.natDegree_pow_le (p := G) (n := 15)
          rw [hG_deg] at h
          exact h
        have hmul := Polynomial.natDegree_mul_le (p := G ^ 15) (q := C a * ℓ_e)
        omega
      exact lt_of_le_of_lt degree_le_natDegree
        (show ((G ^ 15 * (C a * ℓ_e)).natDegree : WithBot ℕ) < ((16 * E.card : ℕ) : WithBot ℕ) from
          WithBot.coe_lt_coe.mpr h15_lt)
  have hGF16 : ∀ x : F, (G.eval x * H_a.eval x) ^ 16 = G.eval x * H_a.eval x := by
    intro x
    set g : F := G.eval x
    set u : F := a * ℓ_e.eval x
    have hHa_x : H_a.eval x = u ^ 16 + g ^ 15 * u := by
      dsimp only [H_a, g, u]
      simp [eval_add, eval_mul, eval_pow, eval_C]
    have hprod_x : G.eval x * H_a.eval x = g * u ^ 16 + g ^ 16 * u := by
      change g * H_a.eval x = g * u ^ 16 + g ^ 16 * u
      rw [hHa_x]
      ring
    rw [hprod_x, char2_add_pow_16]
    have h1 : (g * u ^ 16) ^ 16 = g ^ 16 * u ^ 256 := by ring
    have h2 : (g ^ 16 * u) ^ 16 = g ^ 256 * u ^ 16 := by ring
    rw [h1, h2, hF256 u, hF256 g, add_comm]
  have hHa_estar : H_a.eval (ξ e_star) = a ^ 16 := by
    dsimp only [H_a]
    simp [eval_add, eval_mul, eval_pow, eval_C, hℓ_one, hG_zero e_star he_star]
  have hHa_estar_ne : a ≠ 0 → H_a.eval (ξ e_star) ≠ 0 := by
    intro ha
    rw [hHa_estar]
    exact pow_ne_zero 16 ha
  have hHa_other : ∀ e ∈ E, e ≠ e_star → H_a.eval (ξ e) = 0 := by
    intro e he hne
    dsimp only [H_a]
    simp [eval_add, eval_mul, eval_pow, eval_C, hℓ_zero e he hne, hG_zero e he]
  refine ⟨hℓ_raw_ne, hℓ_one, hHa_deg_lt, hGF16, hHa_estar, hHa_estar_ne, hHa_other, ?_⟩
  intro hR_ge f hf_deg
  have hHa_lt_R : H_a.degree < (R : WithBot ℕ) :=
    lt_of_lt_of_le hHa_deg_lt (WithBot.coe_le_coe.mpr hR_ge)
  have horth := lagrange_dual_orthogonality_of_degree_lt ξ hξ f H_a hf_deg hHa_lt_R
  dsimp only at horth
  have hsplit :
      (∑ i : Fin (K + R), (P.derivative.eval (ξ i))⁻¹ * (f.eval (ξ i) * H_a.eval (ξ i))) =
        (∑ i ∈ E, (P.derivative.eval (ξ i))⁻¹ * (f.eval (ξ i) * H_a.eval (ξ i))) +
        (∑ i ∈ Finset.univ \ E,
          (P.derivative.eval (ξ i))⁻¹ * (f.eval (ξ i) * H_a.eval (ξ i))) := by
    rw [← Finset.sum_union Finset.disjoint_sdiff]
    congr 1
    ext i
    simp
  rw [hsplit] at horth
  have hsumE :
      (∑ i ∈ E, (P.derivative.eval (ξ i))⁻¹ * (f.eval (ξ i) * H_a.eval (ξ i))) =
        (Z e_star * P.derivative.eval (ξ e_star))⁻¹ * (Z e_star * f.eval (ξ e_star)) * a ^ 16 := by
    rw [Finset.sum_eq_single e_star]
    · have hZe : Z e_star ≠ 0 := hZ e_star
      rw [hHa_estar, mul_inv_rev]
      calc (P.derivative.eval (ξ e_star))⁻¹ * (f.eval (ξ e_star) * a ^ 16)
          = (P.derivative.eval (ξ e_star))⁻¹ * ((Z e_star)⁻¹ * Z e_star) *
              f.eval (ξ e_star) * a ^ 16 := by
              rw [inv_mul_cancel₀ hZe, mul_one]; ring
        _ = (P.derivative.eval (ξ e_star))⁻¹ * (Z e_star)⁻¹ *
              (Z e_star * f.eval (ξ e_star)) * a ^ 16 := by ring
    · intro e he hne
      rw [hHa_other e he hne, mul_zero, mul_zero]
    · intro hnot
      exact False.elim (hnot he_star)
  have hsumSurv :
      (∑ i ∈ Finset.univ \ E, (P.derivative.eval (ξ i))⁻¹ * (f.eval (ξ i) * H_a.eval (ξ i))) =
        ∑ i ∈ Finset.univ \ E,
          ((Z i * P.derivative.eval (ξ i) * G.eval (ξ i))⁻¹ * (Z i * f.eval (ξ i))) *
            (G.eval (ξ i) * H_a.eval (ξ i)) := by
    refine Finset.sum_congr rfl fun i hi => ?_
    have hi_not : i ∉ E := (Finset.mem_sdiff.mp hi).2
    have hZi : Z i ≠ 0 := hZ i
    have hGi : G.eval (ξ i) ≠ 0 := hG_ne i hi_not
    rw [mul_inv_rev, mul_inv_rev]
    calc (P.derivative.eval (ξ i))⁻¹ * (f.eval (ξ i) * H_a.eval (ξ i))
        = (P.derivative.eval (ξ i))⁻¹ * ((Z i)⁻¹ * Z i) *
            ((G.eval (ξ i))⁻¹ * G.eval (ξ i)) * f.eval (ξ i) * H_a.eval (ξ i) := by
            rw [inv_mul_cancel₀ hZi, inv_mul_cancel₀ hGi]; ring
      _ = ((G.eval (ξ i))⁻¹ * ((P.derivative.eval (ξ i))⁻¹ * (Z i)⁻¹) *
            (Z i * f.eval (ξ i))) * (G.eval (ξ i) * H_a.eval (ξ i)) := by ring
  rw [hsumE, hsumSurv] at horth
  set lhs_val : F :=
    (Z e_star * P.derivative.eval (ξ e_star))⁻¹ * (Z e_star * f.eval (ξ e_star)) * a ^ 16
  set rhs_val : F :=
    ∑ i ∈ Finset.univ \ E,
      ((Z i * P.derivative.eval (ξ i) * G.eval (ξ i))⁻¹ * (Z i * f.eval (ξ i))) *
        (G.eval (ξ i) * H_a.eval (ξ i))
  change lhs_val = rhs_val
  have h0 : lhs_val + rhs_val = 0 := horth
  have hadd : lhs_val + rhs_val + rhs_val = 0 + rhs_val := congrArg (· + rhs_val) h0
  rw [add_assoc, CharTwo.add_self_eq_zero, add_zero, zero_add] at hadd
  exact hadd

/-! ### 2. Exact `Module.finrank` Redundant-Bit Dimension Reduction Bound -/

private lemma finrank_orth_complement_le
    {α : Type*} [Fintype α] [DecidableEq α]
    (W T : Submodule (ZMod 2) (α → ZMod 2))
    (horth : ∀ w ∈ W, ∀ t ∈ T, (∑ x : α, w x * t x) = 0) :
    Module.finrank (ZMod 2) T ≤ Fintype.card α - Module.finrank (ZMod 2) W := by
  have hfinV : Module.finrank (ZMod 2) (α → ZMod 2) = Fintype.card α :=
    Module.finrank_fintype_fun_eq_card (ZMod 2)
  let dotDual : (α → ZMod 2) →ₗ[ZMod 2] Module.Dual (ZMod 2) (α → ZMod 2) :=
    { toFun := fun t =>
        { toFun := fun v => ∑ x : α, v x * t x
          map_add' := fun v₁ v₂ => by
            simp only [Pi.add_apply, add_mul, Finset.sum_add_distrib]
          map_smul' := fun c v => by
            simp only [Pi.smul_apply, smul_eq_mul, mul_assoc, ← Finset.mul_sum, RingHom.id_apply] }
      map_add' := fun t₁ t₂ => LinearMap.ext fun v => by
        change (∑ x : α, v x * (t₁ x + t₂ x)) = (∑ x : α, v x * t₁ x) + (∑ x : α, v x * t₂ x)
        simp only [mul_add, Finset.sum_add_distrib]
      map_smul' := fun c t => LinearMap.ext fun v => by
        change (∑ x : α, v x * (c * t x)) = c * (∑ x : α, v x * t x)
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun x _ => by ring }
  have hdot_inj : Function.Injective dotDual := by
    intro t₁ t₂ hEq
    ext x₀
    have hx := LinearMap.congr_fun hEq (Pi.single x₀ (1 : ZMod 2))
    simpa [dotDual, Pi.single_apply] using hx
  have hdot_surj : Function.Surjective dotDual :=
    LinearMap.injective_iff_surjective_of_finrank_eq_finrank
      (Subspace.dual_finrank_eq.symm) |>.mp hdot_inj
  obtain ⟨W', hCompl⟩ := Submodule.exists_isCompl W
  let projW : (α → ZMod 2) →ₗ[ZMod 2] W := W.projectionOnto W' hCompl
  let φ : (α → ZMod 2) →ₗ[ZMod 2] Module.Dual (ZMod 2) W := W.dualRestrict.comp dotDual
  have hφ_surj : Function.Surjective φ := by
    intro g
    obtain ⟨t, ht⟩ := hdot_surj (g.comp projW)
    refine ⟨t, ?_⟩
    exact LinearMap.ext fun ⟨w, hw⟩ => by
      change dotDual t w = g ⟨w, hw⟩
      rw [ht]
      change g (projW w) = g ⟨w, hw⟩
      rw [Submodule.projectionOnto_apply_left hCompl ⟨w, hw⟩]
  have hrange_top : LinearMap.range φ = ⊤ := LinearMap.range_eq_top.mpr hφ_surj
  have hrn : Module.finrank (ZMod 2) W + Module.finrank (ZMod 2) (LinearMap.ker φ) =
      Fintype.card α := by
    have h := LinearMap.finrank_range_add_finrank_ker φ
    rw [hrange_top, finrank_top, Subspace.dual_finrank_eq, hfinV] at h
    exact h
  have hT_le : T ≤ LinearMap.ker φ := by
    intro t ht
    rw [LinearMap.mem_ker]
    exact LinearMap.ext fun ⟨w, hw⟩ => horth w hw t ht
  have hmono : Module.finrank (ZMod 2) T ≤ Module.finrank (ZMod 2) (LinearMap.ker φ) :=
    Submodule.finrank_mono hT_le
  omega

/-- **Distributed Trace-Repair Redundant-Bit `Module.finrank` Dimension Reduction Theorem:**
Over any characteristic-`2` field `F` (`b_field = Module.finrank (ZMod 2) F`), given `K + r`
injective participant points `ξ : Fin (K + r) → F`, nonzero shortening scales
`Z : Fin (K + r) → F`, an erasure set `E : Finset (Fin (K + r))` of size `h = E.card ≤ K`, a
`p`-dimensional `𝔽₂`-subspace `U : Submodule (ZMod 2) F` with `𝔽₂`-basis
`u_b : Module.Basis (Fin p) (ZMod 2) U`, an `𝔽₂`-linear trace map `tr : F →ₗ[ZMod 2] ZMod 2`, and
any `𝔽₂`-subspace `𝓑 : Submodule (ZMod 2) (Polynomial F)` (`d = Module.finrank (ZMod 2) 𝓑`) of
check numerators of degree `< r + h` evaluating into `U` on all `ξ i`:
1. The null-erasure subspace `𝓝 = {B ∈ 𝓑 | ∀ e ∈ E, B(ξ_e) = 0 ∧ B'(ξ_e) = 0}` has dimension
   `d - (p + b_field) * E.card ≤ Module.finrank (ZMod 2) 𝓝`;
2. The helper coefficient map `helperCoeffsFn : 𝓑 → ({i // i ∉ E} × Fin p → ZMod 2)` is
   **injective on `𝓝`** and annihilates every helper trace-bit vector `txBitsFn f` (`deg f < K`);
3. The `𝔽₂`-dimension of the helper transmission subspace `TxSpace = span_{𝔽₂}(range txBitsFn)`
   satisfies `Module.finrank (ZMod 2) TxSpace ≤ p * (K + r - E.card) - (d - (p + b_field) * E.card)`;
4. Specializing `b_field = 8` (`GF(256)`) yields `≤ 960` bits (`120` shards vs `126` uniform) at
   `(K = 192, r = 64, h = 4, p = 4, d = 96)` and `≤ 472` bits (`59` shards vs `63.5` uniform) at
   `(K = 160, r = 83, h = 2, p = 2, d = 30)`. -/
theorem trace_repair_redundant_bit_finrank_bound
    {K r p : ℕ} {F : Type*} [Field F] [CharP F 2] [Algebra (ZMod 2) F]
    [FiniteDimensional (ZMod 2) F]
    (ξ : Fin (K + r) → F) (hξ : Function.Injective ξ)
    (Z : Fin (K + r) → F) (hZ : ∀ i, Z i ≠ 0)
    (E : Finset (Fin (K + r))) (hE_le_K : E.card ≤ K)
    (U : Submodule (ZMod 2) F) (u_b : Module.Basis (Fin p) (ZMod 2) U)
    (tr : F →ₗ[ZMod 2] ZMod 2)
    (𝓑 : Submodule (ZMod 2) (Polynomial F))
    (h𝓑_deg : ∀ B ∈ 𝓑, B.degree < ((r + E.card : ℕ) : WithBot ℕ))
    (h𝓑_val : ∀ B ∈ 𝓑, ∀ i : Fin (K + r), B.eval (ξ i) ∈ U) :
    let P : Polynomial F := ∏ i : Fin (K + r), (X - C (ξ i))
    let G : Polynomial F := ∏ e ∈ E, (X - C (ξ e))
    let b_field : ℕ := Module.finrank (ZMod 2) F
    let d : ℕ := Module.finrank (ZMod 2) 𝓑
    let 𝓝_set : Set 𝓑 :=
      {B : 𝓑 | ∀ e ∈ E,
        (B : Polynomial F).eval (ξ e) = 0 ∧ (B : Polynomial F).derivative.eval (ξ e) = 0}
    let 𝓝 : Submodule (ZMod 2) 𝓑 := Submodule.span (ZMod 2) 𝓝_set
    let helperCoeffsFn (B : 𝓑) (x : {i : Fin (K + r) // i ∉ E} × Fin p) : ZMod 2 :=
      u_b.repr ⟨(B : Polynomial F).eval (ξ x.1.1), h𝓑_val B B.2 x.1.1⟩ x.2
    let txBitsFn (f : {f : Polynomial F // f.degree < (K : WithBot ℕ)})
        (x : {i : Fin (K + r) // i ∉ E} × Fin p) : ZMod 2 :=
      tr ((u_b x.2 : F) * (Z x.1.1 * f.1.eval (ξ x.1.1)) *
        (Z x.1.1 * P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹)
    let TxSpace : Submodule (ZMod 2) ({i : Fin (K + r) // i ∉ E} × Fin p → ZMod 2) :=
      Submodule.span (ZMod 2) (Set.range txBitsFn)
    d - (p + b_field) * E.card ≤ Module.finrank (ZMod 2) 𝓝 ∧
    Set.InjOn helperCoeffsFn 𝓝 ∧
    (∀ B ∈ 𝓝, ∀ f : {f : Polynomial F // f.degree < (K : WithBot ℕ)},
      (∑ x : {i : Fin (K + r) // i ∉ E} × Fin p, helperCoeffsFn B x * txBitsFn f x) = 0) ∧
    Module.finrank (ZMod 2) TxSpace ≤
      p * (K + r - E.card) - (d - (p + b_field) * E.card) ∧
    4 * (192 + 64 - 4) - (96 - (4 + 8) * 4) = 960 ∧
    960 / 8 = 120 ∧
    2 * (160 + 83 - 2) - (30 - (2 + 8) * 2) = 472 ∧
    472 / 8 = 59 := by
  classical
  dsimp only
  let P : Polynomial F := ∏ i : Fin (K + r), (X - C (ξ i))
  let G : Polynomial F := ∏ e ∈ E, (X - C (ξ e))
  let b_field : ℕ := Module.finrank (ZMod 2) F
  let d : ℕ := Module.finrank (ZMod 2) 𝓑
  let 𝓝 : Submodule (ZMod 2) 𝓑 :=
    { carrier := {B : 𝓑 | ∀ e ∈ E,
        (B : Polynomial F).eval (ξ e) = 0 ∧ (B : Polynomial F).derivative.eval (ξ e) = 0}
      add_mem' := by
        intro a b ha hb e he
        simp [Polynomial.derivative_add, (ha e he).1, (ha e he).2, (hb e he).1, (hb e he).2]
      zero_mem' := by intro e _; simp
      smul_mem' := by
        intro c a ha e he
        have hsmul_eq : ((c • a : 𝓑) : Polynomial F) = C (algebraMap (ZMod 2) F c) * (a : Polynomial F) := by
          ext n
          simp [Algebra.smul_def]
        rw [hsmul_eq, eval_mul, eval_C, (ha e he).1, mul_zero,
          Polynomial.derivative_C_mul, eval_mul, eval_C, (ha e he).2, mul_zero]
        exact ⟨rfl, rfl⟩ }
  let helperCoeffs : 𝓝 →ₗ[ZMod 2] ({i : Fin (K + r) // i ∉ E} × Fin p → ZMod 2) :=
    { toFun := fun B x => u_b.repr ⟨(B.1 : Polynomial F).eval (ξ x.1.1), h𝓑_val B.1 B.1.2 x.1.1⟩ x.2
      map_add' := fun B₁ B₂ => by
        ext x
        have hadd : (⟨((B₁ + B₂ : 𝓝).1 : Polynomial F).eval (ξ x.1.1),
            h𝓑_val (B₁ + B₂).1 (B₁ + B₂).1.2 x.1.1⟩ : U) =
          ⟨(B₁.1 : Polynomial F).eval (ξ x.1.1), h𝓑_val B₁.1 B₁.1.2 x.1.1⟩ +
          ⟨(B₂.1 : Polynomial F).eval (ξ x.1.1), h𝓑_val B₂.1 B₂.1.2 x.1.1⟩ := by
          ext; simp
        rw [hadd, map_add, Finsupp.coe_add, Pi.add_apply]
        rfl
      map_smul' := fun c B => by
        ext x
        have hsm : (⟨((c • B : 𝓝).1 : Polynomial F).eval (ξ x.1.1),
            h𝓑_val (c • B).1 (c • B).1.2 x.1.1⟩ : U) =
          c • ⟨(B.1 : Polynomial F).eval (ξ x.1.1), h𝓑_val B.1 B.1.2 x.1.1⟩ := by
          ext
          change ((c • B.1 : 𝓑) : Polynomial F).eval (ξ x.1.1) = c • (B.1 : Polynomial F).eval (ξ x.1.1)
          have hsmul_poly : ((c • B.1 : 𝓑) : Polynomial F) =
              C (algebraMap (ZMod 2) F c) * (B.1 : Polynomial F) := by
            ext n; simp [Algebra.smul_def]
          rw [hsmul_poly, eval_mul, eval_C, Algebra.smul_def]
        rw [hsm, map_smul, Finsupp.coe_smul, Pi.smul_apply, RingHom.id_apply]
        rfl }
  let MsgSpace : Submodule (ZMod 2) (Polynomial F) :=
    (Polynomial.degreeLT F K).restrictScalars (ZMod 2)
  let txBitsLin : MsgSpace →ₗ[ZMod 2] ({i : Fin (K + r) // i ∉ E} × Fin p → ZMod 2) :=
    { toFun := fun f x =>
        tr ((u_b x.2 : F) * (Z x.1.1 * (f : Polynomial F).eval (ξ x.1.1)) *
          (Z x.1.1 * P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹)
      map_add' := fun f₁ f₂ => by
        ext x
        have : (u_b x.2 : F) * (Z x.1.1 * ((f₁ + f₂ : MsgSpace) : Polynomial F).eval (ξ x.1.1)) *
            (Z x.1.1 * P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹ =
          (u_b x.2 : F) * (Z x.1.1 * (f₁ : Polynomial F).eval (ξ x.1.1)) *
            (Z x.1.1 * P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹ +
          (u_b x.2 : F) * (Z x.1.1 * (f₂ : Polynomial F).eval (ξ x.1.1)) *
            (Z x.1.1 * P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹ := by
          change (u_b x.2 : F) * (Z x.1.1 * ((f₁ : Polynomial F) + (f₂ : Polynomial F)).eval (ξ x.1.1)) * _ = _
          rw [eval_add]
          ring
        rw [this, map_add]
        rfl
      map_smul' := fun c f => by
        ext x
        have hsmul_poly : ((c • f : MsgSpace) : Polynomial F) =
            C (algebraMap (ZMod 2) F c) * (f : Polynomial F) := by
          ext n; simp [Algebra.smul_def]
        have : (u_b x.2 : F) * (Z x.1.1 * ((c • f : MsgSpace) : Polynomial F).eval (ξ x.1.1)) *
            (Z x.1.1 * P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹ =
          c • ((u_b x.2 : F) * (Z x.1.1 * (f : Polynomial F).eval (ξ x.1.1)) *
            (Z x.1.1 * P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹) := by
          rw [hsmul_poly, eval_mul, eval_C, Algebra.smul_def]
          ring
        rw [this, map_smul, RingHom.id_apply]
        rfl }
  have h𝓑_le_degLT : 𝓑 ≤ (Polynomial.degreeLT F (r + E.card)).restrictScalars (ZMod 2) := by
    intro B hB
    exact Polynomial.mem_degreeLT.mpr (h𝓑_deg B hB)
  let coeffBoundMap : (Polynomial.degreeLT F (r + E.card)).restrictScalars (ZMod 2) →ₗ[ZMod 2]
      (Fin (r + E.card) → F) :=
    { toFun := fun P_sub k => (P_sub : Polynomial F).coeff k.1
      map_add' := fun _ _ => by ext k; simp
      map_smul' := fun c P_sub => by
        ext k
        change ((c • P_sub : (Polynomial.degreeLT F (r + E.card)).restrictScalars (ZMod 2)) :
          Polynomial F).coeff k.1 = c • (P_sub : Polynomial F).coeff k.1
        simp [Algebra.smul_def] }
  have hcoeff_inj : Function.Injective coeffBoundMap := by
    intro P₁ P₂ heq
    ext n
    by_cases hn : n < r + E.card
    · exact congrFun heq ⟨n, hn⟩
    · have h1 : (P₁ : Polynomial F).coeff n = 0 := by
        have hlt := Polynomial.mem_degreeLT.mp P₁.2
        by_cases hp0 : (P₁ : Polynomial F) = 0
        · simp [hp0]
        · exact coeff_eq_zero_of_natDegree_lt
            (lt_of_lt_of_le ((natDegree_lt_iff_degree_lt hp0).mpr hlt) (by omega))
      have h2 : (P₂ : Polynomial F).coeff n = 0 := by
        have hlt := Polynomial.mem_degreeLT.mp P₂.2
        by_cases hp0 : (P₂ : Polynomial F) = 0
        · simp [hp0]
        · exact coeff_eq_zero_of_natDegree_lt
            (lt_of_lt_of_le ((natDegree_lt_iff_degree_lt hp0).mpr hlt) (by omega))
      rw [h1, h2]
  have hFD_degLT : FiniteDimensional (ZMod 2)
      ((Polynomial.degreeLT F (r + E.card)).restrictScalars (ZMod 2)) :=
    FiniteDimensional.of_injective coeffBoundMap hcoeff_inj
  have hFD_𝓑 : FiniteDimensional (ZMod 2) 𝓑 :=
    Submodule.finiteDimensional_of_le h𝓑_le_degLT
  let valDerivMap : 𝓑 →ₗ[ZMod 2] ({e : Fin (K + r) // e ∈ E} → U) × ({e : Fin (K + r) // e ∈ E} → F) :=
    { toFun := fun B =>
        (fun e => ⟨(B : Polynomial F).eval (ξ e.1), h𝓑_val B B.2 e.1⟩,
         fun e => (B : Polynomial F).derivative.eval (ξ e.1))
      map_add' := fun B₁ B₂ => by
        refine Prod.ext ?_ ?_
        · ext e; simp
        · ext e; simp [Polynomial.derivative_add]
      map_smul' := fun c B => by
        have hsmul_poly : ((c • B : 𝓑) : Polynomial F) =
            C (algebraMap (ZMod 2) F c) * (B : Polynomial F) := by
          ext n; simp [Algebra.smul_def]
        refine Prod.ext ?_ ?_
        · ext e
          change ((c • B : 𝓑) : Polynomial F).eval (ξ e.1) = c • (B : Polynomial F).eval (ξ e.1)
          rw [hsmul_poly, eval_mul, eval_C, Algebra.smul_def]
        · ext e
          change ((c • B : 𝓑) : Polynomial F).derivative.eval (ξ e.1) =
            c • (B : Polynomial F).derivative.eval (ξ e.1)
          rw [hsmul_poly, Polynomial.derivative_C_mul, eval_mul, eval_C, Algebra.smul_def] }
  have hker_eq : LinearMap.ker valDerivMap = 𝓝 := by
    ext B
    simp only [LinearMap.mem_ker, valDerivMap, LinearMap.coe_mk, AddHom.coe_mk, Prod.mk_eq_zero,
      funext_iff, Subtype.forall, Subtype.ext_iff, ZeroMemClass.coe_zero, Pi.zero_apply]
    exact ⟨fun ⟨h1, h2⟩ e he => ⟨h1 e he, h2 e he⟩,
      fun h => ⟨fun e he => (h e he).1, fun e he => (h e he).2⟩⟩
  have hrn_vd := LinearMap.finrank_range_add_finrank_ker valDerivMap
  have hfinU : Module.finrank (ZMod 2) U = p := by
    rw [Module.finrank_eq_card_basis u_b, Fintype.card_fin]
  have hcardE : Fintype.card {e : Fin (K + r) // e ∈ E} = E.card := Fintype.card_coe E
  have hcod_dim :
      Module.finrank (ZMod 2)
        (({e : Fin (K + r) // e ∈ E} → U) × ({e : Fin (K + r) // e ∈ E} → F)) =
        (p + b_field) * E.card := by
    rw [Module.finrank_prod, Module.finrank_pi_fintype, Module.finrank_pi_fintype]
    simp only [Finset.sum_const, Finset.card_univ, hcardE, hfinU, smul_eq_mul]
    dsimp only [b_field]
    ring
  have hrange_le : Module.finrank (ZMod 2) (LinearMap.range valDerivMap) ≤ (p + b_field) * E.card := by
    calc Module.finrank (ZMod 2) (LinearMap.range valDerivMap)
        ≤ Module.finrank (ZMod 2)
            (({e : Fin (K + r) // e ∈ E} → U) × ({e : Fin (K + r) // e ∈ E} → F)) :=
            Submodule.finrank_le _
      _ = (p + b_field) * E.card := hcod_dim
  rw [hker_eq] at hrn_vd
  have h𝓝_dim : d - (p + b_field) * E.card ≤ Module.finrank (ZMod 2) 𝓝 := by
    dsimp only [d]
    omega
  have hhc_ker0 : ∀ B : 𝓝, helperCoeffs B = 0 → B = 0 := by
    intro B hB_ker
    have hall_zero : ∀ i : Fin (K + r), (B.1 : Polynomial F).eval (ξ i) = 0 := by
      intro i
      by_cases hiE : i ∈ E
      · exact (B.2 i hiE).1
      · have hrepr0 : u_b.repr ⟨(B.1 : Polynomial F).eval (ξ i), h𝓑_val B.1 B.1.2 i⟩ = 0 := by
          ext k
          exact congrFun hB_ker (⟨i, hiE⟩, k)
        have hu0 : (⟨(B.1 : Polynomial F).eval (ξ i), h𝓑_val B.1 B.1.2 i⟩ : U) = 0 :=
          u_b.repr.injective (by simpa using hrepr0)
        exact congrArg Subtype.val hu0
    have hdvd_all : P ∣ (B.1 : Polynomial F) :=
      prod_X_sub_C_dvd_of_roots_on_finset Finset.univ ξ hξ (B.1 : Polynomial F)
        (fun i _ => hall_zero i)
    have hP_deg : P.natDegree = K + r := by
      dsimp only [P]
      rw [natDegree_prod_of_monic _ _ (fun i _ => monic_X_sub_C (ξ i))]
      simp
    have hB_poly_zero : (B.1 : Polynomial F) = 0 := by
      by_contra hne
      have hdeg_ge : K + r ≤ (B.1 : Polynomial F).natDegree := by
        rw [← hP_deg]
        exact Polynomial.natDegree_le_of_dvd hdvd_all hne
      have hdeg_lt : (B.1 : Polynomial F).natDegree < r + E.card :=
        (natDegree_lt_iff_degree_lt hne).mpr (h𝓑_deg B.1 B.1.2)
      omega
    exact Subtype.ext (Subtype.ext hB_poly_zero)
  have hhc_inj : Function.Injective helperCoeffs := by
    intro B₁ B₂ hEq
    have hsub0 : helperCoeffs (B₁ - B₂) = 0 := by
      rw [helperCoeffs.map_sub B₁ B₂, hEq, sub_self]
    exact sub_eq_zero.mp (hhc_ker0 (B₁ - B₂) hsub0)
  have hG_mon : G.Monic := monic_prod_of_monic _ _ (fun e _ => monic_X_sub_C (ξ e))
  have hG_deg : G.natDegree = E.card := by
    dsimp only [G]
    rw [natDegree_prod_of_monic _ _ (fun e _ => monic_X_sub_C (ξ e))]
    simp
  have hG_deriv_ne : ∀ e ∈ E, G.derivative.eval (ξ e) ≠ 0 := by
    intro e he
    have hsplitG : G = (X - C (ξ e)) * ∏ e' ∈ E.erase e, (X - C (ξ e')) := by
      dsimp only [G]
      rw [← Finset.mul_prod_erase E _ he]
    rw [hsplitG, Polynomial.derivative_mul, Polynomial.derivative_sub,
      Polynomial.derivative_X, Polynomial.derivative_C]
    simp only [sub_zero, one_mul, eval_add, eval_mul, eval_sub, eval_X, eval_C, sub_self,
      zero_mul, add_zero, eval_prod]
    rw [Finset.prod_ne_zero_iff]
    intro e' he'
    rcases Finset.mem_erase.mp he' with ⟨hne, _⟩
    exact sub_ne_zero.mpr (fun h => hne (hξ h.symm))
  have hG_surv_ne : ∀ i : Fin (K + r), i ∉ E → G.eval (ξ i) ≠ 0 := by
    intro i hi
    dsimp only [G]
    rw [eval_prod, Finset.prod_ne_zero_iff]
    intro e he
    simp only [eval_sub, eval_X, eval_C]
    exact sub_ne_zero.mpr (fun h => hi (hξ h ▸ he))
  have hannih : ∀ (B : 𝓝) (f : MsgSpace),
      (∑ x : {i : Fin (K + r) // i ∉ E} × Fin p, helperCoeffs B x * txBitsLin f x) = 0 := by
    intro B f
    have hdvdG : G ∣ (B.1 : Polynomial F) :=
      prod_X_sub_C_dvd_of_roots_on_finset E ξ hξ (B.1 : Polynomial F)
        (fun e he => (B.2 e he).1)
    rcases hdvdG with ⟨Q, hBQ⟩
    have hQ_deg_lt : Q.degree < (r : WithBot ℕ) := by
      by_cases hQ0 : Q = 0
      · subst hQ0
        rw [Polynomial.degree_zero]
        exact WithBot.bot_lt_coe r
      · have hB_ne : (B.1 : Polynomial F) ≠ 0 := by
          rw [hBQ]; exact mul_ne_zero hG_mon.ne_zero hQ0
        have hB_nat : (B.1 : Polynomial F).natDegree < r + E.card :=
          (natDegree_lt_iff_degree_lt hB_ne).mpr (h𝓑_deg B.1 B.1.2)
        have hmul_deg : (G * Q).natDegree = E.card + Q.natDegree := by
          rw [Polynomial.natDegree_mul hG_mon.ne_zero hQ0, hG_deg]
        rw [hBQ, hmul_deg] at hB_nat
        have hQ_lt_r : Q.natDegree < r := by omega
        exact lt_of_le_of_lt degree_le_natDegree (WithBot.coe_lt_coe.mpr hQ_lt_r)
    have hQ_zero_E : ∀ e ∈ E, Q.eval (ξ e) = 0 := by
      intro e he
      have hB_der0 : (B.1 : Polynomial F).derivative.eval (ξ e) = 0 := (B.2 e he).2
      have hGe0 : G.eval (ξ e) = 0 := by
        dsimp only [G]
        rw [eval_prod]
        exact Finset.prod_eq_zero he (by simp)
      rw [hBQ, Polynomial.derivative_mul, eval_add, eval_mul, eval_mul, hGe0, zero_mul,
        add_zero] at hB_der0
      exact (mul_eq_zero.mp hB_der0).resolve_left (hG_deriv_ne e he)
    have hf_deg : (f : Polynomial F).degree < (K : WithBot ℕ) :=
      Polynomial.mem_degreeLT.mp f.2
    have horth := lagrange_dual_orthogonality_of_degree_lt ξ hξ (f : Polynomial F) Q hf_deg hQ_deg_lt
    dsimp only at horth
    have hsplit :
        (∑ i : Fin (K + r),
          (P.derivative.eval (ξ i))⁻¹ * ((f : Polynomial F).eval (ξ i) * Q.eval (ξ i))) =
        (∑ i ∈ E,
          (P.derivative.eval (ξ i))⁻¹ * ((f : Polynomial F).eval (ξ i) * Q.eval (ξ i))) +
        (∑ i ∈ Finset.univ \ E,
          (P.derivative.eval (ξ i))⁻¹ * ((f : Polynomial F).eval (ξ i) * Q.eval (ξ i))) := by
      rw [← Finset.sum_union Finset.disjoint_sdiff]
      congr 1
      ext i; simp
    have hE_sum0 :
        (∑ i ∈ E,
          (P.derivative.eval (ξ i))⁻¹ * ((f : Polynomial F).eval (ξ i) * Q.eval (ξ i))) = 0 := by
      refine Finset.sum_eq_zero fun e he => ?_
      rw [hQ_zero_E e he, mul_zero, mul_zero]
    rw [hsplit, hE_sum0, zero_add] at horth
    have hsurv_B :
        (∑ i : {i : Fin (K + r) // i ∉ E},
          (B.1 : Polynomial F).eval (ξ i.1) *
            (Z i.1 * (f : Polynomial F).eval (ξ i.1)) *
            (Z i.1 * P.derivative.eval (ξ i.1) * G.eval (ξ i.1))⁻¹) = 0 := by
      have hcoe_eq :
          (∑ i : {i : Fin (K + r) // i ∉ E},
            (B.1 : Polynomial F).eval (ξ i.1) *
              (Z i.1 * (f : Polynomial F).eval (ξ i.1)) *
              (Z i.1 * P.derivative.eval (ξ i.1) * G.eval (ξ i.1))⁻¹) =
          ∑ i ∈ Finset.univ \ E,
            (P.derivative.eval (ξ i))⁻¹ * ((f : Polynomial F).eval (ξ i) * Q.eval (ξ i)) := by
        rw [← Finset.sum_coe_sort (Finset.univ \ E)]
        let eSub : {i : Fin (K + r) // i ∉ E} ≃ {i : Fin (K + r) // i ∈ Finset.univ \ E} :=
          Equiv.subtypeEquivRight (fun i => by simp)
        refine Fintype.sum_equiv eSub _ _ fun i => ?_
        dsimp only [eSub, Equiv.subtypeEquivRight_apply]
        have hZi : Z i.1 ≠ 0 := hZ i.1
        have hGi : G.eval (ξ i.1) ≠ 0 := hG_surv_ne i.1 i.2
        have hBi : (B.1 : Polynomial F).eval (ξ i.1) = G.eval (ξ i.1) * Q.eval (ξ i.1) := by
          rw [hBQ, eval_mul]
        rw [hBi, mul_inv_rev, mul_inv_rev]
        calc G.eval (ξ i.1) * Q.eval (ξ i.1) * (Z i.1 * (f : Polynomial F).eval (ξ i.1)) *
              ((G.eval (ξ i.1))⁻¹ * ((P.derivative.eval (ξ i.1))⁻¹ * (Z i.1)⁻¹))
            = (G.eval (ξ i.1) * (G.eval (ξ i.1))⁻¹) * (Z i.1 * (Z i.1)⁻¹) *
                ((P.derivative.eval (ξ i.1))⁻¹ *
                  ((f : Polynomial F).eval (ξ i.1) * Q.eval (ξ i.1))) := by ring
          _ = (P.derivative.eval (ξ i.1))⁻¹ *
                ((f : Polynomial F).eval (ξ i.1) * Q.eval (ξ i.1)) := by
                rw [mul_inv_cancel₀ hGi, mul_inv_cancel₀ hZi, one_mul, one_mul]
      rw [hcoe_eq, horth]
    rw [Fintype.sum_prod_type]
    have hinner : ∀ i : {i : Fin (K + r) // i ∉ E},
        (∑ k : Fin p, helperCoeffs B (i, k) * txBitsLin f (i, k)) =
          tr ((B.1 : Polynomial F).eval (ξ i.1) *
            (Z i.1 * (f : Polynomial F).eval (ξ i.1)) *
            (Z i.1 * P.derivative.eval (ξ i.1) * G.eval (ξ i.1))⁻¹) := by
      intro i
      have hexp :
          (⟨(B.1 : Polynomial F).eval (ξ i.1), h𝓑_val B.1 B.1.2 i.1⟩ : U) =
            ∑ k : Fin p, (helperCoeffs B (i, k)) • u_b k :=
        (u_b.sum_repr _).symm
      have hexpF :
          (B.1 : Polynomial F).eval (ξ i.1) =
            ∑ k : Fin p, (helperCoeffs B (i, k)) • (u_b k : F) := by
        have hv := congrArg Subtype.val hexp
        simpa [AddSubmonoidClass.coe_finsetSum] using hv
      rw [hexpF, Finset.sum_mul, Finset.sum_mul, map_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      change helperCoeffs B (i, k) * txBitsLin f (i, k) =
        tr (((helperCoeffs B (i, k)) • (u_b k : F)) *
          (Z i.1 * (f : Polynomial F).eval (ξ i.1)) *
          (Z i.1 * P.derivative.eval (ξ i.1) * G.eval (ξ i.1))⁻¹)
      have hsm_pull :
          ((helperCoeffs B (i, k)) • (u_b k : F)) *
            (Z i.1 * (f : Polynomial F).eval (ξ i.1)) *
            (Z i.1 * P.derivative.eval (ξ i.1) * G.eval (ξ i.1))⁻¹ =
          (helperCoeffs B (i, k)) •
            ((u_b k : F) * (Z i.1 * (f : Polynomial F).eval (ξ i.1)) *
              (Z i.1 * P.derivative.eval (ξ i.1) * G.eval (ξ i.1))⁻¹) := by
        simp [Algebra.smul_def, mul_assoc]
      rw [hsm_pull, map_smul, smul_eq_mul]
      rfl
    simp_rw [hinner]
    rw [← map_sum, hsurv_B, map_zero]
  let W_rel := LinearMap.range helperCoeffs
  let T_img := LinearMap.range txBitsLin
  have hW_dim : Module.finrank (ZMod 2) W_rel = Module.finrank (ZMod 2) 𝓝 :=
    LinearMap.finrank_range_of_inj hhc_inj
  have horth_WT : ∀ w ∈ W_rel, ∀ t ∈ T_img,
      (∑ x : {i : Fin (K + r) // i ∉ E} × Fin p, w x * t x) = 0 := by
    rintro w ⟨B, rfl⟩ t ⟨f, rfl⟩
    exact hannih B f
  have hT_bound := finrank_orth_complement_le W_rel T_img horth_WT
  have hcard_dom :
      Fintype.card ({i : Fin (K + r) // i ∉ E} × Fin p) = p * (K + r - E.card) := by
    rw [Fintype.card_prod, Fintype.card_fin]
    have hc_surv : Fintype.card {i : Fin (K + r) // i ∉ E} = K + r - E.card := by
      calc Fintype.card {i : Fin (K + r) // i ∉ E}
          = @Fintype.card {i : Fin (K + r) // i ∈ Finset.univ \ E} (Finset.Subtype.fintype _) :=
            @Fintype.card_congr _ _ _ (Finset.Subtype.fintype _)
              (Equiv.subtypeEquivRight (fun i => by simp))
        _ = (Finset.univ \ E).card := Fintype.card_coe (Finset.univ \ E)
        _ = K + r - E.card := by
            rw [Finset.card_sdiff_of_subset (Finset.subset_univ E), Finset.card_univ, Fintype.card_fin]
    rw [hc_surv, mul_comm]
  rw [hcard_dom, hW_dim] at hT_bound
  have hfinal_dim :
      Module.finrank (ZMod 2) T_img ≤ p * (K + r - E.card) - (d - (p + b_field) * E.card) := by
    omega
  let 𝓝_set : Set 𝓑 :=
    {B : 𝓑 | ∀ e ∈ E,
      (B : Polynomial F).eval (ξ e) = 0 ∧ (B : Polynomial F).derivative.eval (ξ e) = 0}
  have h𝓝_span : Submodule.span (ZMod 2) 𝓝_set = 𝓝 := Submodule.span_eq 𝓝
  let helperCoeffsFn (B : 𝓑) (x : {i : Fin (K + r) // i ∉ E} × Fin p) : ZMod 2 :=
    u_b.repr ⟨(B : Polynomial F).eval (ξ x.1.1), h𝓑_val B B.2 x.1.1⟩ x.2
  let txBitsFn (f : {f : Polynomial F // f.degree < (K : WithBot ℕ)})
      (x : {i : Fin (K + r) // i ∉ E} × Fin p) : ZMod 2 :=
    tr ((u_b x.2 : F) * (Z x.1.1 * f.1.eval (ξ x.1.1)) *
      (Z x.1.1 * P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹)
  have hrange_eq :
      Set.range txBitsFn = (T_img : Set ({i : Fin (K + r) // i ∉ E} × Fin p → ZMod 2)) := by
    ext v
    constructor
    · rintro ⟨⟨f, hf⟩, rfl⟩
      exact ⟨⟨f, Polynomial.mem_degreeLT.mpr hf⟩, rfl⟩
    · rintro ⟨⟨f, hf⟩, rfl⟩
      exact ⟨⟨f, Polynomial.mem_degreeLT.mp hf⟩, rfl⟩
  have hTx_span : Submodule.span (ZMod 2) (Set.range txBitsFn) = T_img := by
    rw [hrange_eq]
    exact Submodule.span_eq T_img
  have hinj_on : Set.InjOn helperCoeffsFn ↑𝓝 := by
    intro B₁ hB₁ B₂ hB₂ heq
    have hsub : (⟨B₁, hB₁⟩ : 𝓝) = ⟨B₂, hB₂⟩ := hhc_inj heq
    exact congrArg Subtype.val hsub
  have hannih_fn : ∀ B ∈ 𝓝,
      ∀ f : {f : Polynomial F // f.degree < (K : WithBot ℕ)},
      (∑ x : {i : Fin (K + r) // i ∉ E} × Fin p, helperCoeffsFn B x * txBitsFn f x) = 0 := by
    intro B hB f
    exact hannih ⟨B, hB⟩ ⟨f.1, Polynomial.mem_degreeLT.mpr f.2⟩
  rw [h𝓝_span, hTx_span]
  exact ⟨h𝓝_dim, hinj_on, hannih_fn, hfinal_dim, by norm_num, by norm_num, by norm_num, by norm_num⟩

/-! ### 3. Concrete Zero-`native_decide` Full-Scale `GaloisField 2 8` (`192 + 64, h = 4`) Witness -/

private lemma zmod2_pow_16 (r : ZMod 2) : r ^ 16 = r := by
  have h2 : ∀ x : ZMod 2, x ^ 2 = x := by
    intro x
    have h := FiniteField.pow_card x; rwa [ZMod.card 2] at h
  calc r ^ 16 = (((r ^ 2) ^ 2) ^ 2) ^ 2 := by ring
    _ = r := by rw [h2, h2, h2, h2]

private def gf16FixedExp : Fin 4 → ℕ
  | ⟨0, _⟩ => 0
  | ⟨1, _⟩ => 17
  | ⟨2, _⟩ => 34
  | ⟨3, _⟩ => 51

private def gf16PairExp : Fin 10 → ℕ × ℕ
  | ⟨0, _⟩ => (1, 16)
  | ⟨1, _⟩ => (2, 32)
  | ⟨2, _⟩ => (3, 48)
  | ⟨3, _⟩ => (4, 64)
  | ⟨4, _⟩ => (18, 33)
  | ⟨5, _⟩ => (19, 49)
  | ⟨6, _⟩ => (20, 65)
  | ⟨7, _⟩ => (35, 50)
  | ⟨8, _⟩ => (36, 66)
  | ⟨9, _⟩ => (52, 67)

-- Pure `ℕ` arithmetic properties proved at top level (zero `GaloisField` terms in context!)
private lemma gf16FixedExp_lt (j : Fin 4) : gf16FixedExp j < 68 := by
  fin_cases j <;> decide

private lemma gf16PairExp_lt (k : Fin 10) :
    (gf16PairExp k).1 < 68 ∧ (gf16PairExp k).2 < 68 := by
  fin_cases k <;> decide

private lemma gf16PairExp_ne_zero (k : Fin 10) :
    (gf16PairExp k).1 ≠ 0 ∧ (gf16PairExp k).2 ≠ 0 := by
  fin_cases k <;> decide

private lemma gf16FixedExp_inj {j j' : Fin 4} (hne : j ≠ j') :
    gf16FixedExp j ≠ gf16FixedExp j' := by
  fin_cases j <;> fin_cases j' <;> simp [gf16FixedExp] at hne ⊢

private lemma gf16Fixed_ne_pair (j : Fin 4) (k : Fin 10) :
    gf16FixedExp j ≠ (gf16PairExp k).1 ∧ gf16FixedExp j ≠ (gf16PairExp k).2 := by
  fin_cases j <;> fin_cases k <;> decide

private lemma gf16Pair_fst_ne_snd (k : Fin 10) :
    (gf16PairExp k).1 ≠ (gf16PairExp k).2 := by
  fin_cases k <;> decide

private lemma gf16Pair_disjoint {k k' : Fin 10} (hne : k ≠ k') :
    (gf16PairExp k).1 ≠ (gf16PairExp k').1 ∧ (gf16PairExp k).1 ≠ (gf16PairExp k').2 := by
  constructor
  · fin_cases k <;> fin_cases k' <;> simp [gf16PairExp] at hne ⊢
  · fin_cases k <;> fin_cases k' <;> decide

private lemma gf16FixedExp_mod255 (j : Fin 4) :
    (gf16FixedExp j * 16) % 255 = gf16FixedExp j % 255 := by
  fin_cases j <;> decide

private lemma gf16PairExp_mod255 (k : Fin 10) :
    ((gf16PairExp k).1 * 16) % 255 = (gf16PairExp k).2 % 255 ∧
    ((gf16PairExp k).2 * 16) % 255 = (gf16PairExp k).1 % 255 := by
  fin_cases k <;> decide

private lemma pow_mod_255_eq_of_pow_256_eq
    {F : Type*} [Field F] (hF256 : ∀ x : F, x ^ 256 = x)
    {x : F} (hx : x ≠ 0) {a b : ℕ} (hmod : a % 255 = b % 255) :
    x ^ a = x ^ b := by
  have hx255 : x ^ 255 = 1 := by
    have h := hF256 x
    have h2 : x ^ 255 * x = 1 * x := by
      calc x ^ 255 * x = x ^ 256 := by ring
        _ = 1 * x := by rw [h, one_mul]
    exact mul_right_cancel₀ hx h2
  have hdecomp : ∀ n : ℕ, x ^ n = x ^ (n % 255) := by
    intro n
    conv_lhs => rw [← Nat.div_add_mod n 255]
    rw [pow_add, pow_mul, hx255, one_pow, one_mul]
  rw [hdecomp a, hdecomp b, hmod]

/-- **Concrete Zero-`native_decide` `GaloisField 2 8` (`192 + 64, h = 4 -> 120` Shards) Witness:**
Constructs `F = GaloisField 2 8` (`|F| = 256`, `finrank_{𝔽₂} F = 8`, `∀ x, x^256 = x`), the
`4`-bit subfield `U = {z ∈ F | z^16 = z}` (`finrank_{𝔽₂} U = 4`) with an `𝔽₂`-basis `u_b`, and an
explicit **`96`-dimensional** `𝔽₂`-subspace `𝓑₉₆ ≤ F[X]` (`finrank_{𝔽₂} 𝓑₉₆ = 96`) of polynomials
of degree `< 68` (`= 64 + 4`) taking values in `U` on every element of `F`, such that for **any**
bijective `256`-point evaluation map `ξ : Fin (192 + 64) → F`, `𝔽₂`-linear trace `tr`, and
`4`-erasure set `E : Finset (Fin (192 + 64))` (`E.card = 4`), both the closed-form `GF(16)`
quotient hypotheses (`R = 64 = 16 * 4`) and the `≤ 960`-bit (`120`-shard < `126`-shard uniform)
helper trace-transmission dimension bound hold simultaneously. -/
theorem nonvacuous_gf256_trace_repair_192_64_h4_cut :
    ∃ (F : Type) (_ : Field F) (_ : Fintype F) (_ : CharP F 2) (_ : Algebra (ZMod 2) F)
      (_ : FiniteDimensional (ZMod 2) F)
      (U : Submodule (ZMod 2) F) (u_b : Module.Basis (Fin 4) (ZMod 2) U)
      (𝓑₉₆ : Submodule (ZMod 2) (Polynomial F))
      (ξ : Fin (192 + 64) → F),
      Fintype.card F = 256 ∧
      Module.finrank (ZMod 2) F = 8 ∧
      (∀ x : F, x ^ 256 = x) ∧
      (∀ z : F, z ∈ U ↔ z ^ 16 = z) ∧
      Module.finrank (ZMod 2) U = 4 ∧
      Module.finrank (ZMod 2) 𝓑₉₆ = 96 ∧
      Function.Injective ξ ∧
      (∀ B ∈ 𝓑₉₆, B.degree < ((64 + 4 : ℕ) : WithBot ℕ)) ∧
      (∀ B ∈ 𝓑₉₆, ∀ x : F, B.eval x ∈ U) ∧
      (∀ (E : Finset (Fin (192 + 64))) (tr : F →ₗ[ZMod 2] ZMod 2),
        E.card = 4 →
        let P : Polynomial F := ∏ i : Fin (192 + 64), (X - C (ξ i))
        let G : Polynomial F := ∏ e ∈ E, (X - C (ξ e))
        let txBitsFn (f : {f : Polynomial F // f.degree < ((192 : ℕ) : WithBot ℕ)})
            (x : {i : Fin (192 + 64) // i ∉ E} × Fin 4) : ZMod 2 :=
          tr ((u_b x.2 : F) * f.1.eval (ξ x.1.1) *
            (P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹)
        let TxSpace : Submodule (ZMod 2) ({i : Fin (192 + 64) // i ∉ E} × Fin 4 → ZMod 2) :=
          Submodule.span (ZMod 2) (Set.range txBitsFn)
        Module.finrank (ZMod 2) TxSpace ≤ 960) := by
  classical
  let F : Type := GaloisField 2 8
  let _ : Fintype F := Fintype.ofFinite F
  have hcardF : Fintype.card F = 256 := by
    rw [Fintype.card_eq_nat_card, GaloisField.card 2 8 (by norm_num)]
    norm_num
  have hfinF : Module.finrank (ZMod 2) F = 8 := GaloisField.finrank 2 (by norm_num)
  have hF256 : ∀ x : F, x ^ 256 = x := by
    intro x
    simpa [hcardF] using FiniteField.pow_card x
  let U : Submodule (ZMod 2) F :=
    { carrier := {z : F | z ^ 16 = z}
      add_mem' := fun {a b} ha hb => by
        change (a + b) ^ 16 = a + b
        rw [char2_add_pow_16, ha, hb]
      zero_mem' := by change (0 : F) ^ 16 = 0; simp
      smul_mem' := fun c a ha => by
        change (c • a) ^ 16 = c • a
        have ha16 : a ^ 16 = a := ha
        rw [Algebra.smul_def, mul_pow, ← map_pow, zmod2_pow_16, ha16] }
  let _ : Fintype U := Fintype.ofFinite U
  have hcardU_le : Fintype.card U ≤ 16 := by
    let P₁₆ : Polynomial F := X ^ 16 - X
    have hP16_mon : P₁₆.Monic := by
      refine Polynomial.monic_X_pow_sub ?_
      rw [Polynomial.degree_X]
      norm_num
    have hP16_ne : P₁₆ ≠ 0 := hP16_mon.ne_zero
    have hP16_deg : P₁₆.natDegree = 16 := by
      dsimp only [P₁₆]
      rw [Polynomial.natDegree_sub_eq_left_of_natDegree_lt]
      · exact Polynomial.natDegree_X_pow 16
      · simp
    let embRoots : U → {z : F // z ∈ P₁₆.roots.toFinset} := fun z =>
      ⟨z.1, Multiset.mem_toFinset.mpr ((Polynomial.mem_roots hP16_ne).mpr
        (by dsimp [Polynomial.IsRoot, P₁₆]; rw [eval_sub, eval_pow, eval_X, z.2, sub_self]))⟩
    have hemb_inj : Function.Injective embRoots := fun a b h =>
      Subtype.ext (show (embRoots a).1 = (embRoots b).1 from congrArg Subtype.val h)
    calc Fintype.card U ≤ Fintype.card {z : F // z ∈ P₁₆.roots.toFinset} :=
          Fintype.card_le_of_injective embRoots hemb_inj
      _ = P₁₆.roots.toFinset.card := Fintype.card_coe _
      _ ≤ Multiset.card P₁₆.roots := Multiset.toFinset_card_le _
      _ ≤ P₁₆.natDegree := Polynomial.card_roots' P₁₆
      _ = 16 := hP16_deg
  have hcardU_ge : 16 ≤ Fintype.card U := by
    obtain ⟨gu, hgu⟩ := IsCyclic.exists_generator (α := Fˣ)
    have hcardUnits : Fintype.card Fˣ = 255 := by
      rw [Fintype.card_units, hcardF]
    have hord_gu : orderOf gu = 255 := by
      rw [orderOf_eq_card_of_forall_mem_zpowers hgu, Nat.card_eq_fintype_card, hcardUnits]
    let mkU : Fin 16 → U := fun t =>
      if ht0 : t.1 = 0 then ⟨0, U.zero_mem⟩
      else
        let u_val : F := ((gu ^ (17 * (t.1 - 1)) : Fˣ) : F)
        ⟨u_val, by
          change u_val ^ 16 = u_val
          dsimp only [u_val]
          have hu15 : (gu ^ (17 * (t.1 - 1))) ^ 15 = 1 := by
            calc (gu ^ (17 * (t.1 - 1))) ^ 15
                = (gu ^ 255) ^ (t.1 - 1) := by rw [← pow_mul, ← pow_mul]; congr 1; omega
              _ = 1 := by rw [← hord_gu, pow_orderOf_eq_one, one_pow]
          have hu16 : (gu ^ (17 * (t.1 - 1))) ^ 16 = gu ^ (17 * (t.1 - 1)) := by
            calc (gu ^ (17 * (t.1 - 1))) ^ 16
                = (gu ^ (17 * (t.1 - 1))) ^ 15 * gu ^ (17 * (t.1 - 1)) := by rw [← pow_succ]
              _ = gu ^ (17 * (t.1 - 1)) := by rw [hu15, one_mul]
          rw [← Units.val_pow_eq_pow_val, hu16]⟩
    have hmkU_inj : Function.Injective mkU := by
      intro i j hij
      have hval := congrArg Subtype.val hij
      by_cases hi0 : i.1 = 0 <;> by_cases hj0 : j.1 = 0
      · exact Fin.ext (hi0.trans hj0.symm)
      · simp only [mkU, hi0, hj0, ↓reduceDIte] at hval
        exact False.elim ((Units.ne_zero _) hval.symm)
      · simp only [mkU, hi0, hj0, ↓reduceDIte] at hval
        exact False.elim ((Units.ne_zero _) hval)
      · simp only [mkU, hi0, hj0, ↓reduceDIte] at hval
        have hu_eq : gu ^ (17 * (i.1 - 1)) = gu ^ (17 * (j.1 - 1)) := Units.ext hval
        have hmod := (pow_eq_pow_iff_modEq.mp hu_eq)
        rw [hord_gu] at hmod
        have hi_lt : 17 * (i.1 - 1) < 255 := by omega
        have hj_lt : 17 * (j.1 - 1) < 255 := by omega
        rw [Nat.ModEq, Nat.mod_eq_of_lt hi_lt, Nat.mod_eq_of_lt hj_lt] at hmod
        exact Fin.ext (by omega)
    simpa using Fintype.card_le_of_injective mkU hmkU_inj
  have hcardU : Fintype.card U = 16 := le_antisymm hcardU_le hcardU_ge
  have hfinU : Module.finrank (ZMod 2) U = 4 := by
    have hpow : 2 ^ Module.finrank (ZMod 2) U = 16 := by
      calc 2 ^ Module.finrank (ZMod 2) U
          = (Nat.card (ZMod 2)) ^ Module.finrank (ZMod 2) U := by rw [Nat.card_zmod 2]
        _ = Nat.card U := (Module.natCard_eq_pow_finrank (K := ZMod 2) (V := U)).symm
        _ = Fintype.card U := Fintype.card_eq_nat_card.symm
        _ = 16 := hcardU
    have hpow4 : 2 ^ Module.finrank (ZMod 2) U = 2 ^ 4 := by simpa using hpow
    exact Nat.pow_right_injective (by norm_num) hpow4
  let u_b : Module.Basis (Fin 4) (ZMod 2) U :=
    (Module.Free.chooseBasis (ZMod 2) U).reindex
      (Fintype.equivOfCardEq (by
        have hcb := Module.finrank_eq_card_basis (Module.Free.chooseBasis (ZMod 2) U)
        rw [hfinU] at hcb
        simp [← hcb]))
  let frob16 : F →ₗ[ZMod 2] F :=
    { toFun := fun c => c ^ 16
      map_add' := char2_add_pow_16
      map_smul' := fun r c => by
        change (r • c) ^ 16 = r • (c ^ 16)
        rw [Algebra.smul_def, Algebra.smul_def, mul_pow, ← map_pow, zmod2_pow_16] }
  let buildPoly : ((Fin 4 → U) × (Fin 10 → F)) →ₗ[ZMod 2] Polynomial F :=
    { toFun := fun p =>
        (∑ j : Fin 4, C (p.1 j : F) * X ^ gf16FixedExp j) +
        (∑ k : Fin 10,
          (C (p.2 k) * X ^ (gf16PairExp k).1 + C (frob16 (p.2 k)) * X ^ (gf16PairExp k).2))
      map_add' := fun p₁ p₂ => by
        simp only [Prod.fst_add, Prod.snd_add, Pi.add_apply, Submodule.coe_add, map_add,
          add_mul, Finset.sum_add_distrib]
        abel
      map_smul' := fun r p => by
        have hsmF : ∀ x : F, C (r • x) = r • (C x : Polynomial F) := by
          intro x
          ext n
          simp [Algebra.smul_def]
        simp only [Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, SetLike.val_smul, map_smul,
          hsmF, smul_mul_assoc, smul_add, Finset.smul_sum, RingHom.id_apply] }
  have hbuild_coeff : ∀ (p : (Fin 4 → U) × (Fin 10 → F)) (n : ℕ),
      (buildPoly p).coeff n =
        (∑ j : Fin 4, if n = gf16FixedExp j then (p.1 j : F) else 0) +
        (∑ k : Fin 10,
          ((if n = (gf16PairExp k).1 then p.2 k else 0) +
           (if n = (gf16PairExp k).2 then frob16 (p.2 k) else 0))) := by
    intro p n
    dsimp only [buildPoly, LinearMap.coe_mk, AddHom.coe_mk]
    simp only [coeff_add, finsetSum_coeff, coeff_C_mul, coeff_X_pow, mul_ite, mul_one, mul_zero]
  have hbuild_inj : Function.Injective buildPoly := by
    intro p₁ p₂ hEq
    have hdiff : buildPoly (p₁ - p₂) = 0 := by rw [map_sub, hEq, sub_self]
    set p := p₁ - p₂
    have hcoeff0 : ∀ n : ℕ, (buildPoly p).coeff n = 0 := fun n => by rw [hdiff, coeff_zero]
    have hfix0 : p.1 = 0 := by
      ext j
      have hc := hcoeff0 (gf16FixedExp j)
      rw [hbuild_coeff] at hc
      have hs1 : (∑ j' : Fin 4, if gf16FixedExp j = gf16FixedExp j' then (p.1 j' : F) else 0) =
          (p.1 j : F) := by
        rw [Finset.sum_eq_single j]
        · simp
        · intro j' _ hne
          simp [gf16FixedExp_inj hne.symm]
        · intro hnot; exact False.elim (hnot (Finset.mem_univ j))
      have hs2 : (∑ k : Fin 10,
          ((if gf16FixedExp j = (gf16PairExp k).1 then p.2 k else 0) +
           (if gf16FixedExp j = (gf16PairExp k).2 then frob16 (p.2 k) else 0))) = 0 := by
        refine Finset.sum_eq_zero fun k _ => ?_
        rcases gf16Fixed_ne_pair j k with ⟨h1, h2⟩
        simp [h1, h2]
      rw [hs1, hs2, add_zero] at hc
      exact hc
    have hpair0 : p.2 = 0 := by
      ext k
      have hc := hcoeff0 (gf16PairExp k).1
      rw [hbuild_coeff] at hc
      have hs1 : (∑ j : Fin 4, if (gf16PairExp k).1 = gf16FixedExp j then (p.1 j : F) else 0) = 0 := by
        refine Finset.sum_eq_zero fun j _ => ?_
        simp [(gf16Fixed_ne_pair j k).1.symm]
      have hs2 : (∑ k' : Fin 10,
          ((if (gf16PairExp k).1 = (gf16PairExp k').1 then p.2 k' else 0) +
           (if (gf16PairExp k).1 = (gf16PairExp k').2 then frob16 (p.2 k') else 0))) = p.2 k := by
        rw [Finset.sum_eq_single k]
        · simp [gf16Pair_fst_ne_snd k]
        · intro k' _ hne
          rcases gf16Pair_disjoint hne.symm with ⟨h1, h2⟩
          simp [h1, h2]
        · intro hnot; exact False.elim (hnot (Finset.mem_univ k))
      rw [hs1, hs2, zero_add] at hc
      exact hc
    have hp0 : p = 0 := Prod.ext hfix0 hpair0
    exact sub_eq_zero.mp hp0
  let 𝓑₉₆ : Submodule (ZMod 2) (Polynomial F) := LinearMap.range buildPoly
  have hfin𝓑 : Module.finrank (ZMod 2) 𝓑₉₆ = 96 := by
    rw [LinearMap.finrank_range_of_inj hbuild_inj, Module.finrank_prod,
      Module.finrank_pi_fintype, Module.finrank_pi_fintype]
    simp [hfinU, hfinF]
  have h𝓑_deg : ∀ B ∈ 𝓑₉₆, B.degree < ((64 + 4 : ℕ) : WithBot ℕ) := by
    rintro B ⟨p, rfl⟩
    have hmon_lt : ∀ (c : F) (e : ℕ), e < 68 → (C c * X ^ e).degree < (68 : WithBot ℕ) := by
      intro c e he
      refine lt_of_le_of_lt degree_le_natDegree (WithBot.coe_lt_coe.mpr ?_)
      refine (Polynomial.natDegree_C_mul_le c (X ^ e)).trans_lt ?_
      rw [Polynomial.natDegree_X_pow]
      exact he
    refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ ?_)
    · refine lt_of_le_of_lt (Polynomial.degree_sum_le _ _) ?_
      rw [Finset.sup_lt_iff (WithBot.bot_lt_coe 68)]
      intro j _
      exact hmon_lt _ _ (gf16FixedExp_lt j)
    · refine lt_of_le_of_lt (Polynomial.degree_sum_le _ _) ?_
      rw [Finset.sup_lt_iff (WithBot.bot_lt_coe 68)]
      intro k _
      exact lt_of_le_of_lt (degree_add_le _ _)
        (max_lt (hmon_lt _ _ (gf16PairExp_lt k).1) (hmon_lt _ _ (gf16PairExp_lt k).2))
  have h𝓑_val : ∀ B ∈ 𝓑₉₆, ∀ x : F, B.eval x ∈ U := by
    rintro B ⟨p, rfl⟩ x
    dsimp only [buildPoly, LinearMap.coe_mk, AddHom.coe_mk]
    rw [eval_add]
    refine U.add_mem ?_ ?_
    · rw [eval_finsetSum]
      refine U.sum_mem fun j _ => ?_
      change ((C (p.1 j : F) * X ^ gf16FixedExp j).eval x) ^ 16 =
        (C (p.1 j : F) * X ^ gf16FixedExp j).eval x
      rw [eval_mul, eval_C, eval_pow, eval_X, mul_pow, (p.1 j).2]
      by_cases hx0 : x = 0
      · subst hx0
        rcases j with ⟨jv, hjv⟩
        interval_cases jv <;> simp [gf16FixedExp]
      · congr 1
        rw [← pow_mul]
        exact pow_mod_255_eq_of_pow_256_eq hF256 hx0 (gf16FixedExp_mod255 j)
    · rw [eval_finsetSum]
      refine U.sum_mem fun k _ => ?_
      change ((C (p.2 k) * X ^ (gf16PairExp k).1 +
        C (frob16 (p.2 k)) * X ^ (gf16PairExp k).2).eval x) ^ 16 =
        (C (p.2 k) * X ^ (gf16PairExp k).1 +
          C (frob16 (p.2 k)) * X ^ (gf16PairExp k).2).eval x
      simp only [frob16, LinearMap.coe_mk, AddHom.coe_mk, eval_add, eval_mul, eval_C, eval_pow,
        eval_X]
      rw [char2_add_pow_16, mul_pow, mul_pow]
      have hc256 : (p.2 k ^ 16) ^ 16 = p.2 k := by
        calc (p.2 k ^ 16) ^ 16 = p.2 k ^ 256 := by ring
          _ = p.2 k := hF256 (p.2 k)
      rw [hc256]
      by_cases hx0 : x = 0
      · subst hx0
        rcases gf16PairExp_ne_zero k with ⟨hpos1, hpos2⟩
        simp [zero_pow hpos1, zero_pow hpos2]
      · rw [← pow_mul, ← pow_mul]
        rcases gf16PairExp_mod255 k with ⟨hm1, hm2⟩
        rw [pow_mod_255_eq_of_pow_256_eq hF256 hx0 hm1,
          pow_mod_255_eq_of_pow_256_eq hF256 hx0 hm2, add_comm]
  let eF : Fin (Fintype.card F) ≃ F := (Fintype.equivFin F).symm
  let ξ : Fin (192 + 64) → F := fun i => eF ⟨i.1, by omega⟩
  have hξ_inj : Function.Injective ξ := by
    intro i j hij
    exact Fin.ext (Fin.mk.inj (eF.injective hij))
  refine ⟨F, inferInstance, inferInstance, inferInstance, inferInstance, inferInstance,
    U, u_b, 𝓑₉₆, ξ, hcardF, hfinF, hF256, fun _ => Iff.rfl, hfinU, hfin𝓑, hξ_inj,
    h𝓑_deg, h𝓑_val, ?_⟩
  intro E tr hE4
  dsimp only
  have hmain := trace_repair_redundant_bit_finrank_bound
    (K := 192) (r := 64) (p := 4) ξ hξ_inj (fun _ => (1 : F)) (fun _ => one_ne_zero)
    E (by omega) U u_b tr 𝓑₉₆
    (by simpa [hE4] using h𝓑_deg)
    (fun B hB i => h𝓑_val B hB (ξ i))
  have hdim_le := hmain.2.2.2.1
  let P : Polynomial F := ∏ i : Fin (192 + 64), (X - C (ξ i))
  let G : Polynomial F := ∏ e ∈ E, (X - C (ξ e))
  let fn1 (f : {f : Polynomial F // f.degree < ((192 : ℕ) : WithBot ℕ)})
      (x : {i : Fin (192 + 64) // i ∉ E} × Fin 4) : ZMod 2 :=
    tr ((u_b x.2 : F) * ((1 : F) * f.1.eval (ξ x.1.1)) *
      ((1 : F) * P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹)
  let fn2 (f : {f : Polynomial F // f.degree < ((192 : ℕ) : WithBot ℕ)})
      (x : {i : Fin (192 + 64) // i ∉ E} × Fin 4) : ZMod 2 :=
    tr ((u_b x.2 : F) * f.1.eval (ξ x.1.1) *
      (P.derivative.eval (ξ x.1.1) * G.eval (ξ x.1.1))⁻¹)
  have hfn_eq : fn2 = fn1 := by
    funext f x
    dsimp only [fn1, fn2]
    simp only [one_mul]
  have hfin_eq :
      Module.finrank (ZMod 2) (Submodule.span (ZMod 2) (Set.range fn2)) =
      Module.finrank (ZMod 2) (Submodule.span (ZMod 2) (Set.range fn1)) :=
    congrArg (fun g => Module.finrank (ZMod 2) (Submodule.span (ZMod 2) (Set.range g))) hfn_eq
  rw [hfin_eq]
  rw [hfin𝓑, hfinF, hE4] at hdim_le
  exact le_trans hdim_le (by omega)

end TowerLchShardEc
