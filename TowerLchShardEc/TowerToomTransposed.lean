module

public import TowerLchShardEc.CauchySchechter
public import TowerLchShardEc.TowerPhiLch
import Mathlib.LinearAlgebra.Basis.VectorSpace
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.DivisionRing

@[expose] public section

namespace TowerLchShardEc

open Polynomial
open scoped Matrix

/-! ## Theorem C1: Pascal Shift `0x11D <-> 0x11B` Conjugation & 7-Point Toom-2.5 over `GF(2^32)` -/

/-- **Pascal Shift `0x11D <-> 0x11B` Ring Conjugation & Tower-Native 7-Point Toom-2.5
(`Ch. 1 §2.1, Proposition 2.1 in Ch. 1 §2.3 & Ch. 1b §2.2`, `gf32_vec.hpp`):**
1. Over any characteristic-2 commutative ring `R`, the affine Pascal shift $p(X) \mapsto p(X + 1)$
   is an involutive ring endomorphism swapping Cheetah's canonical primitive RS polynomial
   $f_{\mathrm{RS}}(X) = X^8 + X^4 + X^3 + X^2 + 1$ (`0x11D`) and the AES/`GFNI` polynomial
   $f_{\mathrm{AES}}(X) = X^8 + X^4 + X^3 + X + 1$ (`0x11B`), preserving modular polynomial
   products $f_{\mathrm{RS}} \mid (p_1 p_2 - r) \iff f_{\mathrm{AES}} \mid (p_1(X+1)p_2(X+1) -
   r(X+1))$;
2. Over the Artin–Schreier tower $F_8 \subset F_{32}$ ($u^2 + u + \alpha = 0$, $v^2 + v + \alpha u
   = 0$, $\sum_{r=0}^7 \alpha^{2^r} = 1$, $\gamma^2 = \alpha$, $\zeta^2 + \zeta = 1$), the
   quadratic substitution $U(t) = \alpha^{-1}(t^2 + t)$ satisfies $U(v) = u$ and $U(t + 1) = U(t)$;
   the degree-$\le 3$ polynomial embedding $P_a(t) = a_0 + a_1 U(t) + (a_2 + a_3 U(t)) t$ evaluates
   at $t = v$ to $a_0 + a_1 u + (a_2 + a_3 u) v \in F_{32}$, satisfies $P_a(t + 1) + P_a(t) = a_2 +
   a_3 U(t)$, and matches Proposition 2.1's forward-evaluation formulas $(e_0, \dots, e_6)$ (5
   constant multiplications for forward evaluation of one operand) on the 6 pairwise-distinct
   base-field points $(0, 1, \zeta, \zeta + 1, \gamma, \gamma + 1)$ plus $\infty$; and 7 pointwise
   base-field products $p_k = e_k(a) e_k(b)$ uniquely determine $P_a P_b \in F_8[t]_{\le 6}$ and
   hence the exact $\mathbb{F}_{2^{32}}$ product at $t = v$ (total multiplication cost across
   evaluation, interpolation, and reconstruction is not formalized). -/
theorem pascal_shift_0x11D_0x11B_and_toom25_gf32 :
    (∀ {R : Type*} [CommRing R] [CharP R 2],
      let f_RS : Polynomial R := X ^ 8 + X ^ 4 + X ^ 3 + X ^ 2 + 1
      let f_AES : Polynomial R := X ^ 8 + X ^ 4 + X ^ 3 + X + 1
      let shift : Polynomial R → Polynomial R := fun p => p.comp (X + 1)
      (∀ p : Polynomial R, shift (shift p) = p) ∧
      (∀ p q : Polynomial R, shift (p + q) = shift p + shift q ∧ shift (p * q) = shift p * shift q) ∧
      shift f_RS = f_AES ∧
      shift f_AES = f_RS ∧
      (∀ p₁ p₂ r : Polynomial R,
        f_RS ∣ (p₁ * p₂ - r) ↔ f_AES ∣ (shift p₁ * shift p₂ - shift r))) ∧
    (∀ {F₈ F₃₂ : Type*} [Field F₈] [CharP F₈ 2] [Field F₃₂] [Algebra F₈ F₃₂]
        (α γ ζ : F₈) (u₃₂ v : F₃₂),
      (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 1 →
      γ ^ 2 = α →
      ζ ^ 2 + ζ = 1 →
      u₃₂ ^ 2 + u₃₂ + algebraMap F₈ F₃₂ α = 0 →
      v ^ 2 + v + algebraMap F₈ F₃₂ α * u₃₂ = 0 →
      let U_poly : Polynomial F₈ := C α⁻¹ * (X ^ 2 + X)
      let embedPoly : F₈ → F₈ → F₈ → F₈ → Polynomial F₈ :=
        fun a₀ a₁ a₂ a₃ => C a₀ + C a₁ * U_poly + (C a₂ + C a₃ * U_poly) * X
      let pts : Fin 6 → F₈ := fun i =>
        match i.1 with | 0 => 0 | 1 => 1 | 2 => ζ | 3 => ζ + 1 | 4 => γ | _ => γ + 1
      let toomEval : F₈ → F₈ → F₈ → F₈ → Fin 7 → F₈ :=
        fun a₀ a₁ a₂ a₃ k =>
          let m₁ := α⁻¹ * a₁
          let m₃ := α⁻¹ * a₃
          let b_z := a₂ + m₃
          let e₃ := a₀ + m₁ + ζ * b_z
          let e₅ := a₀ + a₁ + a₃ + γ * (m₁ + a₂ + a₃)
          match k.1 with
          | 0 => a₀
          | 1 => a₀ + a₂
          | 2 => a₃
          | 3 => e₃
          | 4 => e₃ + b_z
          | 5 => e₅
          | _ => e₅ + a₂ + a₃ + γ * m₃
      U_poly.eval₂ (algebraMap F₈ F₃₂) v = u₃₂ ∧
      U_poly.comp (X + 1) = U_poly ∧
      Function.Injective pts ∧
      (∀ a₀ a₁ a₂ a₃ : F₈,
        let P_a := embedPoly a₀ a₁ a₂ a₃
        let e := toomEval a₀ a₁ a₂ a₃
        P_a.degree ≤ 3 ∧
        P_a.eval₂ (algebraMap F₈ F₃₂) v =
          algebraMap F₈ F₃₂ a₀ + algebraMap F₈ F₃₂ a₁ * u₃₂ +
            (algebraMap F₈ F₃₂ a₂ + algebraMap F₈ F₃₂ a₃ * u₃₂) * v ∧
        P_a.comp (X + 1) + P_a = C a₂ + C a₃ * U_poly ∧
        P_a.eval (pts 0) = e 0 ∧ P_a.eval (pts 1) = e 1 ∧
        P_a.eval (pts 2) = e 3 ∧ P_a.eval (pts 3) = e 4 ∧
        P_a.eval (pts 4) = e 5 ∧ P_a.eval (pts 5) = e 6 ∧
        P_a.coeff 3 = α⁻¹ * e 2) ∧
      (∀ (a₀ a₁ a₂ a₃ b₀ b₁ b₂ b₃ : F₈) (Q : Polynomial F₈),
        let P_a := embedPoly a₀ a₁ a₂ a₃
        let P_b := embedPoly b₀ b₁ b₂ b₃
        let p : Fin 7 → F₈ := fun k => toomEval a₀ a₁ a₂ a₃ k * toomEval b₀ b₁ b₂ b₃ k
        Q.degree ≤ 6 →
        Q.eval (pts 0) = p 0 → Q.eval (pts 1) = p 1 →
        Q.eval (pts 2) = p 3 → Q.eval (pts 3) = p 4 →
        Q.eval (pts 4) = p 5 → Q.eval (pts 5) = p 6 →
        Q.coeff 6 = (α⁻¹) ^ 2 * p 2 →
        Q = P_a * P_b ∧
        Q.eval₂ (algebraMap F₈ F₃₂) v =
          P_a.eval₂ (algebraMap F₈ F₃₂) v * P_b.eval₂ (algebraMap F₈ F₃₂) v)) := by
  constructor
  · intro R _ _
    dsimp only
    let f_RS : Polynomial R := X ^ 8 + X ^ 4 + X ^ 3 + X ^ 2 + 1
    let f_AES : Polynomial R := X ^ 8 + X ^ 4 + X ^ 3 + X + 1
    let shift : Polynomial R → Polynomial R := fun p => p.comp (X + 1)
    have h2R : (2 : R) = 0 := CharP.cast_eq_zero R 2
    have h2P : (2 : Polynomial R) = 0 := by
      calc (2 : Polynomial R) = C (1 : R) + C (1 : R) := by norm_num
        _ = C (2 : R) := by rw [← C_add]; norm_num
        _ = 0 := by rw [h2R, C_0]
    have hX1_inv : (X + 1 : Polynomial R).comp (X + 1) = X := by
      rw [add_comp, X_comp, one_comp]
      calc (X + 1 : Polynomial R) + 1 = X + 2 := by ring
        _ = X := by rw [h2P, add_zero]
    have hshift_inv : ∀ p : Polynomial R, shift (shift p) = p := by
      intro p
      dsimp [shift]
      rw [Polynomial.comp_assoc, hX1_inv, Polynomial.comp_X]
    have hshift_hom : ∀ p q : Polynomial R,
        shift (p + q) = shift p + shift q ∧ shift (p * q) = shift p * shift q :=
      fun p q => by dsimp [shift]; exact ⟨add_comp, mul_comp p q (X + 1)⟩
    have hshift_RS : shift f_RS = f_AES := by
      dsimp [shift, f_RS, f_AES]
      simp only [add_comp, pow_comp, X_comp, one_comp]
      calc (X + 1 : Polynomial R) ^ 8 + (X + 1) ^ 4 + (X + 1) ^ 3 + (X + 1) ^ 2 + 1
          = (X ^ 8 + X ^ 4 + X ^ 3 + X + 1) +
              2 * (4 * X ^ 7 + 14 * X ^ 6 + 28 * X ^ 5 + 35 * X ^ 4 +
                30 * X ^ 3 + 19 * X ^ 2 + 8 * X + 2) := by ring
        _ = X ^ 8 + X ^ 4 + X ^ 3 + X + 1 := by rw [h2P, zero_mul, add_zero]
    have hshift_AES : shift f_AES = f_RS := by
      rw [← hshift_RS]
      exact hshift_inv f_RS
    refine ⟨hshift_inv, hshift_hom, hshift_RS, hshift_AES, ?_⟩
    intro p₁ p₂ r
    have hsub_shift : ∀ a b : Polynomial R, shift (a - b) = shift a - shift b :=
      fun a b => by dsimp [shift]; exact sub_comp
    constructor
    · rintro ⟨q, hq⟩
      refine ⟨shift q, ?_⟩
      have h1 := congrArg shift hq
      rw [hsub_shift, (hshift_hom p₁ p₂).2, (hshift_hom f_RS q).2, hshift_RS] at h1
      exact h1
    · rintro ⟨q, hq⟩
      refine ⟨shift q, ?_⟩
      have h1 : shift (p₁ * p₂ - r) = f_AES * q := by
        rw [hsub_shift, (hshift_hom p₁ p₂).2]
        exact hq
      have h2 := congrArg shift h1
      rw [hshift_inv, (hshift_hom f_AES q).2, hshift_AES] at h2
      exact h2
  · intro F₈ F₃₂ _ _ _ _ α γ ζ u₃₂ v htr hγ hζ _ hv
    have hadd8 : ∀ x : F₈, x + x = 0 := add_self_eq_zero_char2
    have hsub8 : ∀ x y : F₈, x - y = x + y := sub_eq_add_char2
    have h2_8 : (2 : F₈) = 0 := CharP.cast_eq_zero F₈ 2
    have h2P_8 : (2 : Polynomial F₈) = 0 := by
      calc (2 : Polynomial F₈) = C (1 : F₈) + C (1 : F₈) := by norm_num
        _ = C (2 : F₈) := by rw [← C_add]; norm_num
        _ = 0 := by rw [h2_8, C_0]
    have hadd32 : ∀ x : F₃₂, x + x = 0 := by
      intro x
      have h11 : (1 : F₃₂) + 1 = 0 := by
        rw [← map_one (algebraMap F₈ F₃₂), ← map_add, hadd8 1, map_zero]
      calc x + x = ((1 : F₃₂) + 1) * x := by ring
        _ = 0 := by rw [h11, zero_mul]
    have hα0 : α ≠ 0 := by
      intro h0
      subst h0
      simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty] at htr
      norm_num at htr
    have hα1 : α ≠ 1 := by
      intro h1
      subst h1
      simp only [one_pow, Finset.sum_const, Finset.card_range] at htr
      have h8 : (8 : ℕ) • (1 : F₈) = 0 := by
        calc (8 : ℕ) • (1 : F₈) = ((1 + 1) + (1 + 1)) + ((1 + 1) + (1 + 1)) := by norm_num
          _ = 0 := by simp [hadd8]
      rw [h8] at htr
      exact zero_ne_one htr
    have hα_not_f4 : α ^ 2 + α ≠ 1 := by
      intro hf4
      have hα2 : α ^ 2 = α + 1 := by
        have h := congrArg (· + α) hf4
        rw [add_assoc, hadd8, add_zero] at h
        rw [h, add_comm]
      have hα4 : α ^ 4 = α := by
        calc α ^ 4 = (α ^ 2) ^ 2 := by ring
          _ = (α + 1) ^ 2 := by rw [hα2]
          _ = α ^ 2 + 1 ^ 2 := add_sq_char2 α 1
          _ = (α + 1) + 1 := by rw [hα2, one_pow]
          _ = α := by rw [add_assoc, hadd8, add_zero]
      have hα8 : α ^ 8 = α ^ 2 := by
        calc α ^ 8 = (α ^ 4) ^ 2 := by ring
          _ = α ^ 2 := by rw [hα4]
      have hα16 : α ^ 16 = α := by
        calc α ^ 16 = (α ^ 8) ^ 2 := by ring
          _ = α ^ 4 := by rw [hα8]; ring
          _ = α := hα4
      have hα32 : α ^ 32 = α ^ 2 := by
        calc α ^ 32 = (α ^ 16) ^ 2 := by ring
          _ = α ^ 2 := by rw [hα16]
      have hα64 : α ^ 64 = α := by
        calc α ^ 64 = (α ^ 32) ^ 2 := by ring
          _ = α ^ 4 := by rw [hα32]; ring
          _ = α := hα4
      have hα128 : α ^ 128 = α ^ 2 := by
        calc α ^ 128 = (α ^ 64) ^ 2 := by ring
          _ = α ^ 2 := by rw [hα64]
      have hsum0 : (∑ r ∈ Finset.range 8, α ^ (2 ^ r)) = 0 := by
        simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add]
        norm_num only
        rw [pow_one, hα4, hα8, hα16, hα32, hα64, hα128]
        calc α + α ^ 2 + α + α ^ 2 + α + α ^ 2 + α + α ^ 2
            = ((α + α) + (α + α)) + ((α ^ 2 + α ^ 2) + (α ^ 2 + α ^ 2)) := by ring
          _ = 0 := by simp [hadd8]
      rw [hsum0] at htr
      exact zero_ne_one htr
    intro U_poly embedPoly pts toomEval
    let φ := algebraMap F₈ F₃₂
    have hU_eval_v : U_poly.eval₂ φ v = u₃₂ := by
      have hv_eq : v ^ 2 + v = φ α * u₃₂ := by
        have h := congrArg (· + φ α * u₃₂) hv
        rwa [add_assoc, hadd32, add_zero, zero_add] at h
      dsimp [U_poly]
      rw [eval₂_mul, eval₂_C, eval₂_add, eval₂_pow, eval₂_X, hv_eq, ← mul_assoc, ← map_mul,
          inv_mul_cancel₀ hα0, map_one, one_mul]
    have hU_shift : U_poly.comp (X + 1) = U_poly := by
      dsimp [U_poly]
      rw [mul_comp, C_comp, add_comp, pow_comp, X_comp]
      congr 1
      calc (X + 1 : Polynomial F₈) ^ 2 + (X + 1) = (X ^ 2 + X) + 2 * (X + 1) := by ring
        _ = X ^ 2 + X := by rw [h2P_8, zero_mul, add_zero]
    have hpts_inj : Function.Injective pts := by
      let qMap : F₈ → F₈ := fun x => x ^ 2 + x
      have hq0 : qMap 0 = 0 := by simp [qMap]
      have hq1 : qMap 1 = 0 := by dsimp [qMap]; rw [one_pow, hadd8]
      have hqζ : qMap ζ = 1 := hζ
      have hqζ1 : qMap (ζ + 1) = 1 := by
        dsimp [qMap]
        rw [add_sq_char2, one_pow]
        calc (ζ ^ 2 + 1) + (ζ + 1) = (ζ ^ 2 + ζ) + (1 + 1) := by ring
          _ = 1 := by rw [hζ, hadd8, add_zero]
      have hqγ_ne0 : qMap γ ≠ 0 := by
        intro h0
        have hsq := congrArg (fun z => z ^ 2) h0
        dsimp [qMap] at hsq
        rw [add_sq_char2, zero_pow (by omega), hγ] at hsq
        rcases mul_eq_zero.mp (show α * (α + 1) = 0 by calc α * (α + 1) = α ^ 2 + α := by ring
          _ = 0 := hsq) with h_z | h_o
        · exact hα0 h_z
        · have : α = 1 := by
            have h := congrArg (· + 1) h_o
            rwa [add_assoc, hadd8, add_zero, zero_add] at h
          exact hα1 this
      have hqγ_ne1 : qMap γ ≠ 1 := by
        intro h1
        have hsq := congrArg (fun z => z ^ 2) h1
        dsimp [qMap] at hsq
        rw [add_sq_char2, one_pow, hγ] at hsq
        exact hα_not_f4 hsq
      have hqγ1 : qMap (γ + 1) = qMap γ := by
        dsimp [qMap]
        rw [add_sq_char2, one_pow]
        calc (γ ^ 2 + 1) + (γ + 1) = (γ ^ 2 + γ) + (1 + 1) := by ring
          _ = γ ^ 2 + γ := by rw [hadd8, add_zero]
      have hne_succ : ∀ t : F₈, t ≠ t + 1 := by
        intro t ht
        have h := congrArg (· + t) ht
        have h01 : (0 : F₈) = 1 := by
          calc (0 : F₈) = t + t := (hadd8 t).symm
            _ = t + 1 + t := h
            _ = 1 + (t + t) := by ring
            _ = 1 := by rw [hadd8, add_zero]
        exact zero_ne_one h01
      have hqp : ∀ k : Fin 6,
          qMap (pts k) = if k.1 < 2 then 0 else if k.1 < 4 then 1 else qMap γ := by
        intro k
        fin_cases k
        · exact hq0
        · exact hq1
        · exact hqζ
        · exact hqζ1
        · rfl
        · exact hqγ1
      intro i j hij
      have hqi := hqp i
      have hqj := hqp j
      rw [hij] at hqi
      have htag : (if i.1 < 2 then (0 : F₈) else if i.1 < 4 then 1 else qMap γ) =
          (if j.1 < 2 then 0 else if j.1 < 4 then 1 else qMap γ) := hqi.symm.trans hqj
      fin_cases i <;> fin_cases j
      all_goals try rfl
      all_goals dsimp only [Fin.isValue, Fin.val_zero, Fin.val_one, Fin.val_two] at htag
      all_goals first
        | exact False.elim (zero_ne_one htag)
        | exact False.elim (one_ne_zero htag)
        | exact False.elim (hqγ_ne0 htag)
        | exact False.elim (hqγ_ne0 htag.symm)
        | exact False.elim (hqγ_ne1 htag)
        | exact False.elim (hqγ_ne1 htag.symm)
        | exact False.elim (zero_ne_one (hij : (0 : F₈) = 1))
        | exact False.elim (one_ne_zero (hij : (1 : F₈) = 0))
        | exact False.elim (hne_succ ζ (hij : ζ = ζ + 1))
        | exact False.elim (hne_succ ζ (hij.symm : ζ = ζ + 1))
        | exact False.elim (hne_succ γ (hij : γ = γ + 1))
        | exact False.elim (hne_succ γ (hij.symm : γ = γ + 1))
    have h1_le_2 : (1 : WithBot ℕ) ≤ 2 :=
      WithBot.coe_le_coe.mpr (by decide)
    have h0_le_2 : (0 : WithBot ℕ) ≤ 2 :=
      WithBot.coe_le_coe.mpr (by decide)
    have h0_le_3 : (0 : WithBot ℕ) ≤ 3 :=
      WithBot.coe_le_coe.mpr (by decide)
    have h2_le_3 : (2 : WithBot ℕ) ≤ 3 :=
      WithBot.coe_le_coe.mpr (by decide)
    have hU_deg : U_poly.degree ≤ 2 := by
      dsimp [U_poly]
      have hX2 : (X ^ 2 + X : Polynomial F₈).degree ≤ 2 :=
        le_trans (degree_add_le _ _)
          (max_le (degree_X_pow_le 2) (le_trans degree_X_le h1_le_2))
      calc (C α⁻¹ * (X ^ 2 + X)).degree
          ≤ (C α⁻¹).degree + (X ^ 2 + X : Polynomial F₈).degree := degree_mul_le _ _
        _ ≤ 0 + 2 := add_le_add degree_C_le hX2
        _ = 2 := zero_add 2
    have hPa_props : ∀ a₀ a₁ a₂ a₃ : F₈,
        let P_a := embedPoly a₀ a₁ a₂ a₃
        let e := toomEval a₀ a₁ a₂ a₃
        P_a.degree ≤ 3 ∧
        P_a.eval₂ φ v =
          φ a₀ + φ a₁ * u₃₂ + (φ a₂ + φ a₃ * u₃₂) * v ∧
        P_a.comp (X + 1) + P_a = C a₂ + C a₃ * U_poly ∧
        P_a.eval (pts 0) = e 0 ∧ P_a.eval (pts 1) = e 1 ∧
        P_a.eval (pts 2) = e 3 ∧ P_a.eval (pts 3) = e 4 ∧
        P_a.eval (pts 4) = e 5 ∧ P_a.eval (pts 5) = e 6 ∧
        P_a.coeff 3 = α⁻¹ * e 2 := by
      intro a₀ a₁ a₂ a₃
      dsimp only
      have hdeg : (embedPoly a₀ a₁ a₂ a₃).degree ≤ 3 := by
        dsimp [embedPoly]
        have h1 : (C a₁ * U_poly).degree ≤ 2 := by
          calc (C a₁ * U_poly).degree ≤ (C a₁).degree + U_poly.degree := degree_mul_le _ _
            _ ≤ 0 + 2 := add_le_add degree_C_le hU_deg
            _ = 2 := zero_add 2
        have h2 : (C a₀ + C a₁ * U_poly).degree ≤ 3 :=
          le_trans (degree_add_le _ _)
            (max_le (le_trans degree_C_le h0_le_3) (le_trans h1 h2_le_3))
        have h3 : (C a₃ * U_poly).degree ≤ 2 := by
          calc (C a₃ * U_poly).degree ≤ (C a₃).degree + U_poly.degree := degree_mul_le _ _
            _ ≤ 0 + 2 := add_le_add degree_C_le hU_deg
            _ = 2 := zero_add 2
        have h4 : ((C a₂ + C a₃ * U_poly) * X).degree ≤ 3 := by
          calc ((C a₂ + C a₃ * U_poly) * X).degree
              ≤ (C a₂ + C a₃ * U_poly).degree + (X : Polynomial F₈).degree := degree_mul_le _ _
            _ ≤ 2 + 1 := add_le_add
                (le_trans (degree_add_le _ _) (max_le (le_trans degree_C_le h0_le_2) h3))
                degree_X_le
            _ = 3 := rfl
        exact le_trans (degree_add_le _ _) (max_le h2 h4)
      have hev_v : (embedPoly a₀ a₁ a₂ a₃).eval₂ φ v =
          φ a₀ + φ a₁ * u₃₂ + (φ a₂ + φ a₃ * u₃₂) * v := by
        dsimp [embedPoly]
        simp only [eval₂_add, eval₂_mul, eval₂_C, eval₂_X, hU_eval_v]
      have hshift_Pa : (embedPoly a₀ a₁ a₂ a₃).comp (X + 1) + embedPoly a₀ a₁ a₂ a₃ =
          C a₂ + C a₃ * U_poly := by
        dsimp [embedPoly]
        simp only [add_comp, mul_comp, C_comp, X_comp, hU_shift]
        have hdbl : ∀ p : Polynomial F₈, p + p = 0 := fun p => by
          ext k; simp [hadd8]
        calc (C a₀ + C a₁ * U_poly + (C a₂ + C a₃ * U_poly) * (X + 1)) +
              (C a₀ + C a₁ * U_poly + (C a₂ + C a₃ * U_poly) * X)
            = ((C a₀ + C a₁ * U_poly + (C a₂ + C a₃ * U_poly) * X) +
                (C a₀ + C a₁ * U_poly + (C a₂ + C a₃ * U_poly) * X)) +
              (C a₂ + C a₃ * U_poly) := by ring
          _ = C a₂ + C a₃ * U_poly := by rw [hdbl, zero_add]
      have hU0 : U_poly.eval 0 = 0 := by simp [U_poly]
      have hU1 : U_poly.eval 1 = 0 := by dsimp [U_poly]; simp [hadd8]
      have hUζ : U_poly.eval ζ = α⁻¹ := by
        dsimp [U_poly]; rw [eval_mul, eval_C, eval_add, eval_pow, eval_X, hζ, mul_one]
      have hUγ : U_poly.eval γ = 1 + α⁻¹ * γ := by
        dsimp [U_poly]
        rw [eval_mul, eval_C, eval_add, eval_pow, eval_X, hγ, mul_add, inv_mul_cancel₀ hα0]
      have hγUγ : γ * U_poly.eval γ = γ + 1 := by
        rw [hUγ]
        calc γ * (1 + α⁻¹ * γ) = γ + α⁻¹ * γ ^ 2 := by ring
          _ = γ + 1 := by rw [hγ, inv_mul_cancel₀ hα0]
      have he0 : (embedPoly a₀ a₁ a₂ a₃).eval (pts 0) = toomEval a₀ a₁ a₂ a₃ 0 := by
        dsimp [embedPoly, pts, toomEval]
        simp [hU0]
      have he1 : (embedPoly a₀ a₁ a₂ a₃).eval (pts 1) = toomEval a₀ a₁ a₂ a₃ 1 := by
        dsimp [embedPoly, pts, toomEval]
        simp [hU1]
      have hte2 : toomEval a₀ a₁ a₂ a₃ 2 = a₃ := rfl
      have hte3 : toomEval a₀ a₁ a₂ a₃ 3 = a₀ + α⁻¹ * a₁ + ζ * (a₂ + α⁻¹ * a₃) := rfl
      have hte4 : toomEval a₀ a₁ a₂ a₃ 4 =
          (a₀ + α⁻¹ * a₁ + ζ * (a₂ + α⁻¹ * a₃)) + (a₂ + α⁻¹ * a₃) := rfl
      have hte5 : toomEval a₀ a₁ a₂ a₃ 5 =
          a₀ + a₁ + a₃ + γ * (α⁻¹ * a₁ + a₂ + a₃) := rfl
      have hte6 : toomEval a₀ a₁ a₂ a₃ 6 =
          (a₀ + a₁ + a₃ + γ * (α⁻¹ * a₁ + a₂ + a₃)) + a₂ + a₃ + γ * (α⁻¹ * a₃) := rfl
      have he3 : (embedPoly a₀ a₁ a₂ a₃).eval (pts 2) = toomEval a₀ a₁ a₂ a₃ 3 := by
        have h2eq : pts 2 = ζ := rfl
        rw [h2eq, hte3]
        dsimp [embedPoly]
        simp only [eval_add, eval_mul, eval_C, eval_X, hUζ]
        ring
      have he4 : (embedPoly a₀ a₁ a₂ a₃).eval (pts 3) = toomEval a₀ a₁ a₂ a₃ 4 := by
        have hstep := congrArg (Polynomial.eval ζ) hshift_Pa
        simp only [eval_add, eval_comp, eval_X, eval_one, eval_C, eval_mul, hUζ] at hstep
        have h3eq : pts 3 = ζ + 1 := rfl
        have he3' : (embedPoly a₀ a₁ a₂ a₃).eval ζ = a₀ + α⁻¹ * a₁ + ζ * (a₂ + α⁻¹ * a₃) :=
          he3.trans hte3
        rw [h3eq, hte4]
        have hsum : (embedPoly a₀ a₁ a₂ a₃).eval (ζ + 1) =
            (embedPoly a₀ a₁ a₂ a₃).eval ζ + (a₂ + a₃ * α⁻¹) := by
          calc (embedPoly a₀ a₁ a₂ a₃).eval (ζ + 1)
              = ((embedPoly a₀ a₁ a₂ a₃).eval (ζ + 1) + (embedPoly a₀ a₁ a₂ a₃).eval ζ) +
                  (embedPoly a₀ a₁ a₂ a₃).eval ζ := by rw [add_assoc, hadd8, add_zero]
            _ = (a₂ + a₃ * α⁻¹) + (embedPoly a₀ a₁ a₂ a₃).eval ζ := by rw [hstep]
            _ = (embedPoly a₀ a₁ a₂ a₃).eval ζ + (a₂ + a₃ * α⁻¹) := add_comm _ _
        rw [hsum, he3']
        ring
      have he5 : (embedPoly a₀ a₁ a₂ a₃).eval (pts 4) = toomEval a₀ a₁ a₂ a₃ 5 := by
        have h4eq : pts 4 = γ := rfl
        rw [h4eq, hte5]
        dsimp [embedPoly]
        simp only [eval_add, eval_mul, eval_C, eval_X]
        calc a₀ + a₁ * U_poly.eval γ + (a₂ + a₃ * U_poly.eval γ) * γ
            = a₀ + a₁ * U_poly.eval γ + a₂ * γ + a₃ * (γ * U_poly.eval γ) := by ring
          _ = a₀ + a₁ * (1 + α⁻¹ * γ) + a₂ * γ + a₃ * (γ + 1) := by rw [hγUγ, hUγ]
          _ = a₀ + a₁ + a₃ + γ * (α⁻¹ * a₁ + a₂ + a₃) := by ring
      have he6 : (embedPoly a₀ a₁ a₂ a₃).eval (pts 5) = toomEval a₀ a₁ a₂ a₃ 6 := by
        have hstep := congrArg (Polynomial.eval γ) hshift_Pa
        simp only [eval_add, eval_comp, eval_X, eval_one, eval_C, eval_mul, hUγ] at hstep
        have h5eq : pts 5 = γ + 1 := rfl
        have he5' : (embedPoly a₀ a₁ a₂ a₃).eval γ =
            a₀ + a₁ + a₃ + γ * (α⁻¹ * a₁ + a₂ + a₃) := he5.trans hte5
        rw [h5eq, hte6]
        have hsum : (embedPoly a₀ a₁ a₂ a₃).eval (γ + 1) =
            (embedPoly a₀ a₁ a₂ a₃).eval γ + (a₂ + a₃ * (1 + α⁻¹ * γ)) := by
          calc (embedPoly a₀ a₁ a₂ a₃).eval (γ + 1)
              = ((embedPoly a₀ a₁ a₂ a₃).eval (γ + 1) + (embedPoly a₀ a₁ a₂ a₃).eval γ) +
                  (embedPoly a₀ a₁ a₂ a₃).eval γ := by rw [add_assoc, hadd8, add_zero]
            _ = (a₂ + a₃ * (1 + α⁻¹ * γ)) + (embedPoly a₀ a₁ a₂ a₃).eval γ := by rw [hstep]
            _ = (embedPoly a₀ a₁ a₂ a₃).eval γ + (a₂ + a₃ * (1 + α⁻¹ * γ)) := add_comm _ _
        rw [hsum, he5']
        ring
      have hcoeff3 : (embedPoly a₀ a₁ a₂ a₃).coeff 3 = α⁻¹ * toomEval a₀ a₁ a₂ a₃ 2 := by
        have hexpand : embedPoly a₀ a₁ a₂ a₃ =
            C a₀ * X ^ 0 + C (α⁻¹ * a₁ + a₂) * X ^ 1 + C (α⁻¹ * a₁ + α⁻¹ * a₃) * X ^ 2 +
              C (α⁻¹ * a₃) * X ^ 3 := by
          dsimp [embedPoly, U_poly]
          simp only [C_add, C_mul]
          ring
        rw [hexpand, hte2]
        simp only [coeff_add, coeff_C_mul_X_pow]
        simp
      exact ⟨hdeg, hev_v, hshift_Pa, he0, he1, he3, he4, he5, he6, hcoeff3⟩
    refine ⟨hU_eval_v, hU_shift, hpts_inj, hPa_props, ?_⟩
    intro a₀ a₁ a₂ a₃ b₀ b₁ b₂ b₃ Q P_a P_b p_vec hQ_deg hQ0 hQ1 hQ2 hQ3 hQ4 hQ5 hQ_c6
    rcases hPa_props a₀ a₁ a₂ a₃ with
      ⟨hPa_deg, _, _, hPa0, hPa1, hPa2, hPa3, hPa4, hPa5, hPa_c3⟩
    rcases hPa_props b₀ b₁ b₂ b₃ with
      ⟨hPb_deg, _, _, hPb0, hPb1, hPb2, hPb3, hPb4, hPb5, hPb_c3⟩
    have hPab_deg : (P_a * P_b).degree ≤ 6 := by
      calc (P_a * P_b).degree ≤ P_a.degree + P_b.degree := degree_mul_le _ _
        _ ≤ 3 + 3 := add_le_add hPa_deg hPb_deg
        _ = 6 := rfl
    have hPab_c6 : (P_a * P_b).coeff 6 =
        (α⁻¹) ^ 2 * (toomEval a₀ a₁ a₂ a₃ 2 * toomEval b₀ b₁ b₂ b₃ 2) := by
      rw [Polynomial.coeff_mul]
      have hterm : ∀ ij ∈ Finset.antidiagonal 6,
          P_a.coeff ij.1 * P_b.coeff ij.2 =
            if ij = (3, 3) then P_a.coeff 3 * P_b.coeff 3 else 0 := by
        rintro ⟨i, j⟩ hij
        have hij_sum : i + j = 6 := Finset.mem_antidiagonal.mp hij
        by_cases h3 : i = 3 ∧ j = 3
        · rcases h3 with ⟨rfl, rfl⟩
          simp
        · have hne : ((i, j) : ℕ × ℕ) ≠ (3, 3) := fun h =>
            h3 ⟨congrArg Prod.fst h, congrArg Prod.snd h⟩
          simp only [hne, ↓reduceIte]
          by_cases hi3 : 3 < i
          · have hc0 : P_a.coeff i = 0 :=
              coeff_eq_zero_of_degree_lt (lt_of_le_of_lt hPa_deg (WithBot.coe_lt_coe.mpr hi3))
            rw [hc0, zero_mul]
          · have hj3 : 3 < j := by omega
            have hc0 : P_b.coeff j = 0 :=
              coeff_eq_zero_of_degree_lt (lt_of_le_of_lt hPb_deg (WithBot.coe_lt_coe.mpr hj3))
            rw [hc0, mul_zero]
      rw [Finset.sum_congr rfl hterm]
      have hmem33 : ((3, 3) : ℕ × ℕ) ∈ Finset.antidiagonal 6 := by simp
      rw [Finset.sum_ite_eq' (Finset.antidiagonal 6) (3, 3)]
      simp only [hmem33, ↓reduceIte]
      dsimp [P_a, P_b]
      rw [hPa_c3, hPb_c3]
      ring
    let diff := Q - P_a * P_b
    have hdiff_deg_le : diff.degree ≤ 6 :=
      le_trans (degree_sub_le Q (P_a * P_b)) (max_le hQ_deg hPab_deg)
    have hdiff_c6 : diff.coeff 6 = 0 := by
      dsimp [diff]
      rw [coeff_sub, hQ_c6]
      dsimp [p_vec]
      rw [hPab_c6, sub_self]
    have hdiff_lt6 : diff.degree < (6 : WithBot ℕ) := by
      by_cases hd0 : diff = 0
      · rw [hd0, degree_zero]
        exact WithBot.bot_lt_coe 6
      · rw [degree_eq_natDegree hd0] at hdiff_deg_le ⊢
        have hle6 : diff.natDegree ≤ 6 := WithBot.coe_le_coe.mp hdiff_deg_le
        have hne6 : diff.natDegree ≠ 6 := by
          intro heq
          have hlc : diff.leadingCoeff = 0 := by
            rw [Polynomial.leadingCoeff, heq]
            exact hdiff_c6
          exact (Polynomial.leadingCoeff_ne_zero.mpr hd0) hlc
        have hlt6_nat : diff.natDegree < 6 := by omega
        exact WithBot.coe_lt_coe.mpr hlt6_nat
    have hdiff_ev : ∀ i : Fin 6, diff.eval (pts i) = 0 := by
      intro i
      dsimp [diff]
      rw [eval_sub, eval_mul]
      have hfin6 : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 := by
        fin_cases i <;> simp
      rcases hfin6 with rfl | rfl | rfl | rfl | rfl | rfl
      · rw [hQ0]; dsimp [p_vec, P_a, P_b]; rw [hPa0, hPb0, sub_self]
      · rw [hQ1]; dsimp [p_vec, P_a, P_b]; rw [hPa1, hPb1, sub_self]
      · rw [hQ2]; dsimp [p_vec, P_a, P_b]; rw [hPa2, hPb2, sub_self]
      · rw [hQ3]; dsimp [p_vec, P_a, P_b]; rw [hPa3, hPb3, sub_self]
      · rw [hQ4]; dsimp [p_vec, P_a, P_b]; rw [hPa4, hPb4, sub_self]
      · rw [hQ5]; dsimp [p_vec, P_a, P_b]; rw [hPa5, hPb5, sub_self]
    have hdiff_zero : diff = 0 := by
      have hlag := lagrange_poly_eq_of_degree_lt pts hpts_inj diff hdiff_lt6
      dsimp only at hlag
      rw [hlag]
      refine Finset.sum_eq_zero (fun i _ => ?_)
      rw [hdiff_ev i, zero_div, C_0, zero_mul]
    have hQ_eq : Q = P_a * P_b := sub_eq_zero.mp hdiff_zero
    exact ⟨hQ_eq, by rw [hQ_eq, eval₂_mul]⟩

/-! ## Theorem C2: Transposed Spectral Cauchy `U^T` Recovery & 1-Column Char-2 Squaring Normalization -/

private lemma finset_sum_sq_char2
    {ι F : Type*} [Field F] [CharP F 2] (S : Finset ι) (f : ι → F) :
    (∑ i ∈ S, f i) ^ 2 = ∑ i ∈ S, (f i) ^ 2 := by
  classical
  refine Finset.induction_on S (by simp) ?_
  intro a s has ih
  rw [Finset.sum_insert has, add_sq_char2, ih, Finset.sum_insert has]

/-- **Transposed Spectral Cauchy $U^\top$ Uniform Weighted Target Recovery & 1-Column Squaring Normalization
(`Theorem 4.3(1)-(2) in Ch. 5 §4.7 & Ch. 5b §1`, `regime2b`):**
Over any characteristic-2 field `F`, given a unit-derivative subcoset $\Omega \subset F$
($(\prod_{w \in \Omega}(X - w))' = 1$), an observed clean parity subset $O \subseteq \Omega$ with
$b \le |O|$, and $b$ pairwise-distinct target coordinates $x : \mathrm{Fin}\,b \to F$ disjoint from
$O$, let $P(X) = \prod_j (X - x_j)$, $D(X) = \prod_{u \in O}(X - u)$, and $C_{\mathrm{comp}}(X) =
\prod_{w \in \Omega \setminus O}(X - w)$:
1. $D \cdot C_{\mathrm{comp}} = \prod_{w \in \Omega}(X - w)$ and $D'(u) C_{\mathrm{comp}}(u) = 1$
   on every $u \in O$;
2. **Uniform Weighted Target Recovery:** whenever $R_u = \sum_j \frac{\mathrm{tf}_j E_j}{u + x_j}$
   on $u \in O$, every target $x_i$ satisfies $P'(x_i) \ne 0$ and
   $P'(x_i)\,\mathrm{tf}_i\,E_i = D(x_i) \sum_{u \in O} R_u C_{\mathrm{comp}}(u) \frac{P(u)}{u +
   x_i}$ without dividing by $C_{\mathrm{comp}}(x_i)$, determining the weighted target value
   $\mathrm{tf}_i E_i$ (recovering the underlying target $E_i$ requires $\mathrm{tf}_i \ne 0$);
3. **1-Column Characteristic-2 Squaring Normalization:** whenever $(\eta^{(0)}_u)^2 =
   \frac{C_{\mathrm{comp}}(u)}{P(u)}$ on $u \in O$, every target $x_i$ satisfies $D(x_i) \ne 0$ and
   $\big(\sum_{u \in O} \eta^{(0)}_u \frac{P(u)}{u + x_i}\big)^2 = \frac{P'(x_i)}{D(x_i)}$. -/
theorem transposed_cauchy_recovery_and_char2_sq_norm
    {b : ℕ} {F : Type*} [Field F] [CharP F 2] [DecidableEq F]
    (Ω O : Finset F) (hO_sub : O ⊆ Ω) (hb_le : b ≤ O.card)
    (hΩ_unit : (∏ w ∈ Ω, (X - C w)).derivative = 1)
    (x : Fin b → F) (hx_inj : Function.Injective x)
    (hdisj : ∀ i : Fin b, x i ∉ O) :
    let P : Polynomial F := ∏ j : Fin b, (X - C (x j))
    let D : Polynomial F := ∏ u ∈ O, (X - C u)
    let C_comp : Polynomial F := ∏ w ∈ Ω \ O, (X - C w)
    (D * C_comp = (∏ w ∈ Ω, (X - C w)) ∧
      ∀ u ∈ O, D.derivative.eval u * C_comp.eval u = 1) ∧
    (∀ (tf E : Fin b → F) (R : F → F),
      (∀ u ∈ O, R u = ∑ j : Fin b, (tf j * E j) / (u + x j)) →
      ∀ i : Fin b,
        P.derivative.eval (x i) ≠ 0 ∧
        P.derivative.eval (x i) * tf i * E i =
          D.eval (x i) * ∑ u ∈ O, R u * C_comp.eval u * (P.eval u / (u + x i))) ∧
    (∀ (η₀ : F → F),
      (∀ u ∈ O, (η₀ u) ^ 2 = C_comp.eval u / P.eval u) →
      ∀ i : Fin b,
        D.eval (x i) ≠ 0 ∧
        (∑ u ∈ O, η₀ u * (P.eval u / (u + x i))) ^ 2 =
          P.derivative.eval (x i) / D.eval (x i)) := by
  classical
  have hadd_self : ∀ z : F, z + z = 0 := add_self_eq_zero_char2
  have hsub_add : ∀ z w : F, z - w = z + w := sub_eq_add_char2
  dsimp only
  set P : Polynomial F := ∏ j : Fin b, (X - C (x j))
  set D : Polynomial F := ∏ u ∈ O, (X - C u)
  set C_comp : Polynomial F := ∏ w ∈ Ω \ O, (X - C w)
  have hDC : D * C_comp = ∏ w ∈ Ω, (X - C w) := by
    dsimp [D, C_comp]
    rw [mul_comm]
    exact Finset.prod_sdiff hO_sub
  have hDC_unit : ∀ u ∈ O, D.derivative.eval u * C_comp.eval u = 1 := by
    intro u hu
    have hd := congrArg Polynomial.derivative hDC
    rw [hΩ_unit, derivative_mul] at hd
    have hev := congrArg (Polynomial.eval u) hd
    simp only [eval_add, eval_mul, eval_one] at hev
    have hDu0 : D.eval u = 0 := by
      dsimp [D]
      rw [eval_prod]
      exact Finset.prod_eq_zero hu (by simp)
    rw [hDu0, zero_mul, add_zero] at hev
    exact hev
  have hD_ne_xi : ∀ i : Fin b, D.eval (x i) ≠ 0 := by
    intro i
    dsimp [D]
    rw [eval_prod]
    refine Finset.prod_ne_zero_iff.mpr (fun u hu => ?_)
    simp only [eval_sub, eval_X, eval_C]
    exact sub_ne_zero.mpr (fun heq => hdisj i (heq ▸ hu))
  have hP_ne_O : ∀ u ∈ O, P.eval u ≠ 0 := by
    intro u hu
    dsimp [P]
    rw [eval_prod]
    refine Finset.prod_ne_zero_iff.mpr (fun j _ => ?_)
    simp only [eval_sub, eval_X, eval_C]
    exact sub_ne_zero.mpr (fun heq => hdisj j (heq.symm ▸ hu))
  -- Enumerate O via eO : Fin O.card ≃ O for Lagrange helpers
  let eO : Fin O.card ≃ {u // u ∈ O} := O.equivFin.symm
  let bO : Fin O.card → F := fun k => (eO k).1
  have hbO_inj : Function.Injective bO := fun k₁ k₂ h => eO.injective (Subtype.ext h)
  have hD_eq_bO : (∏ k : Fin O.card, (X - C (bO k))) = D := by
    dsimp [D, bO]
    calc (∏ k : Fin O.card, (X - C (eO k).1))
        = ∏ u : {u // u ∈ O}, (X - C u.1) := Equiv.prod_comp eO (fun u => X - C u.1)
      _ = ∏ u ∈ O, (X - C u) := Finset.prod_coe_sort O (fun u => X - C u)
  have hsum_bO : ∀ g : F → F, (∑ k : Fin O.card, g (bO k)) = ∑ u ∈ O, g u := by
    intro g
    dsimp [bO]
    calc (∑ k : Fin O.card, g (eO k).1)
        = ∑ u : {u // u ∈ O}, g u.1 := Equiv.sum_comp eO (fun u => g u.1)
      _ = ∑ u ∈ O, g u := Finset.sum_coe_sort O g
  refine ⟨⟨hDC, hDC_unit⟩, ?_, ?_⟩
  · intro tf E R hR i
    have hb_pos : 0 < b := Nat.pos_of_ne_zero (fun hb0 => by subst hb0; exact Fin.elim0 i)
    rcases nodal_deriv_eq_prod_erase_and_ne_zero x hx_inj i with ⟨hP_di, hQi_ne⟩
    have hPd_ne : P.derivative.eval (x i) ≠ 0 := by
      dsimp [P]; rw [hP_di]; exact hQi_ne
    refine ⟨hPd_ne, ?_⟩
    let Q_er : Fin b → Polynomial F := fun j => ∏ k ∈ Finset.univ.erase j, (X - C (x k))
    let H : Polynomial F := ∑ j : Fin b, C (tf j * E j) * Q_er j
    have hH_deg : H.degree < (O.card : WithBot ℕ) := by
      have hsum_lt : ∀ S : Finset (Fin b),
          (∑ j ∈ S, C (tf j * E j) * Q_er j).degree < (O.card : WithBot ℕ) := by
        intro S
        refine Finset.induction_on S (by simp) ?_
        intro j s hjs ih
        rw [Finset.sum_insert hjs]
        refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ ih)
        have hQ_mon : (Q_er j).Monic :=
          monic_prod_of_monic _ _ (fun k _ => monic_X_sub_C (x k))
        have hQ_nat : (Q_er j).natDegree = b - 1 := by
          dsimp [Q_er]
          rw [natDegree_prod_of_monic _ _ (fun k _ => monic_X_sub_C (x k))]
          simp
        calc (C (tf j * E j) * Q_er j).degree
            ≤ (C (tf j * E j)).degree + (Q_er j).degree := degree_mul_le _ _
          _ ≤ 0 + ((b - 1 : ℕ) : WithBot ℕ) := add_le_add degree_C_le
              (by rw [degree_eq_natDegree hQ_mon.ne_zero, hQ_nat])
          _ = ((b - 1 : ℕ) : WithBot ℕ) := zero_add _
          _ < (O.card : WithBot ℕ) := by
            have hlt_O : b - 1 < O.card := by omega
            exact WithBot.coe_lt_coe.mpr hlt_O
      exact hsum_lt Finset.univ
    have hH_xi : H.eval (x i) = P.derivative.eval (x i) * tf i * E i := by
      dsimp [H]
      rw [eval_finsetSum]
      have hterm : ∀ j : Fin b,
          (C (tf j * E j) * Q_er j).eval (x i) =
            if j = i then P.derivative.eval (x i) * tf i * E i else 0 := by
        intro j
        rw [eval_mul, eval_C]
        by_cases hji : j = i
        · subst hji
          simp only [↓reduceIte]
          dsimp [P, Q_er]
          rw [hP_di]
          ring
        · simp only [hji, ↓reduceIte]
          have hz : (Q_er j).eval (x i) = 0 := by
            dsimp [Q_er]
            rw [eval_prod]
            exact Finset.prod_eq_zero
              (Finset.mem_erase.mpr ⟨Ne.symm hji, Finset.mem_univ i⟩) (by simp)
          rw [hz, mul_zero]
      simp_rw [hterm]
      simp
    have hH_O : ∀ u ∈ O, H.eval u = R u * P.eval u := by
      intro u hu
      dsimp [H]
      rw [eval_finsetSum, hR u hu, Finset.sum_mul]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [eval_mul, eval_C]
      have hP_split : P.eval u = (u + x j) * (Q_er j).eval u := by
        have hp : P = (X - C (x j)) * Q_er j :=
          (Finset.mul_prod_erase Finset.univ (fun k => X - C (x k)) (Finset.mem_univ j)).symm
        conv_lhs => rw [hp]
        rw [eval_mul, eval_sub, eval_X, eval_C, hsub_add]
      have hne_ux : u + x j ≠ 0 := by
        rw [← hsub_add]
        exact sub_ne_zero.mpr (fun heq => hdisj j (heq ▸ hu))
      rw [hP_split]
      field_simp [hne_ux]
    have hxi_ne_bO : ∀ k : Fin O.card, x i ≠ bO k :=
      fun k heq => hdisj i (heq ▸ (eO k).2)
    have hlag := lagrange_eval_outside bO hbO_inj H hH_deg (x i) hxi_ne_bO
    dsimp only at hlag
    rw [hD_eq_bO] at hlag
    rw [← hH_xi, hlag]
    congr 1
    have hrew : ∀ k : Fin O.card,
        H.eval (bO k) / (D.derivative.eval (bO k) * (x i - bO k)) =
          R (bO k) * C_comp.eval (bO k) * (P.eval (bO k) / (bO k + x i)) := by
      intro k
      have hu : bO k ∈ O := (eO k).2
      have hunit := hDC_unit (bO k) hu
      have hDd_ne : D.derivative.eval (bO k) ≠ 0 :=
        fun h0 => zero_ne_one (by rw [h0, zero_mul] at hunit; exact hunit)
      have hux_ne : bO k + x i ≠ 0 := by
        rw [← hsub_add]
        exact sub_ne_zero.mpr (fun heq => hdisj i (heq ▸ hu))
      have hdiff_sym : x i - bO k = bO k + x i := by
        rw [hsub_add, add_comm]
      rw [hH_O (bO k) hu, hdiff_sym]
      have hinv : (D.derivative.eval (bO k))⁻¹ = C_comp.eval (bO k) := by
        apply mul_left_cancel₀ hDd_ne
        rw [mul_inv_cancel₀ hDd_ne, hunit]
      calc (R (bO k) * P.eval (bO k)) / (D.derivative.eval (bO k) * (bO k + x i))
          = R (bO k) * (D.derivative.eval (bO k))⁻¹ * (P.eval (bO k) / (bO k + x i)) := by
              field_simp [hDd_ne, hux_ne]
        _ = R (bO k) * C_comp.eval (bO k) * (P.eval (bO k) / (bO k + x i)) := by rw [hinv]
    simp_rw [hrew]
    exact hsum_bO (fun u => R u * C_comp.eval u * (P.eval u / (u + x i)))
  · intro η₀ hη i
    have hb_pos : 0 < b := Nat.pos_of_ne_zero (fun hb0 => by subst hb0; exact Fin.elim0 i)
    have hD_xi_ne : D.eval (x i) ≠ 0 := hD_ne_xi i
    refine ⟨hD_xi_ne, ?_⟩
    rw [finset_sum_sq_char2]
    have hsq_term : ∀ u ∈ O,
        (η₀ u * (P.eval u / (u + x i))) ^ 2 =
          C_comp.eval u * P.eval u / (u + x i) ^ 2 := by
      intro u hu
      have hPu_ne : P.eval u ≠ 0 := hP_ne_O u hu
      have hux_ne : u + x i ≠ 0 := by
        rw [← hsub_add]
        exact sub_ne_zero.mpr (fun heq => hdisj i (heq ▸ hu))
      rw [mul_pow, hη u hu, div_pow]
      field_simp [hPu_ne, hux_ne]
    rw [Finset.sum_congr rfl hsq_term]
    -- Apply lagrange_top_coeff_sum on O' = insert (x i) O to Q_i = ∏_{k ≠ i} (X - C (x k))
    let Q_i : Polynomial F := ∏ k ∈ Finset.univ.erase i, (X - C (x k))
    rcases nodal_deriv_eq_prod_erase_and_ne_zero x hx_inj i with ⟨hP_di, _⟩
    have hQi_xi : Q_i.eval (x i) = P.derivative.eval (x i) := hP_di.symm
    have hQi_mon : Q_i.Monic := monic_prod_of_monic _ _ (fun k _ => monic_X_sub_C (x k))
    have hQi_nat : Q_i.natDegree = b - 1 := by
      dsimp [Q_i]
      rw [natDegree_prod_of_monic _ _ (fun k _ => monic_X_sub_C (x k))]
      simp
    let O' : Finset F := insert (x i) O
    have hO'_card : O'.card = O.card + 1 := Finset.card_insert_of_notMem (hdisj i)
    let eO' : Fin O'.card ≃ {z // z ∈ O'} := O'.equivFin.symm
    let bO' : Fin O'.card → F := fun k => (eO' k).1
    have hbO'_inj : Function.Injective bO' := fun k₁ k₂ h => eO'.injective (Subtype.ext h)
    let D' : Polynomial F := ∏ z ∈ O', (X - C z)
    have hD'_eq_bO' : (∏ k : Fin O'.card, (X - C (bO' k))) = D' := by
      dsimp [D', bO']
      calc (∏ k : Fin O'.card, (X - C (eO' k).1))
          = ∏ z : {z // z ∈ O'}, (X - C z.1) := Equiv.prod_comp eO' (fun z => X - C z.1)
        _ = ∏ z ∈ O', (X - C z) := Finset.prod_coe_sort O' (fun z => X - C z)
    have hD'_split : D' = (X - C (x i)) * D := Finset.prod_insert (hdisj i)
    have hD'_deriv : D'.derivative = D + (X - C (x i)) * D.derivative := by
      rw [hD'_split, derivative_mul, derivative_sub, derivative_X, derivative_C, sub_zero, one_mul]
    have hQi_deg_lt : Q_i.degree < (O'.card : WithBot ℕ) := by
      rw [degree_eq_natDegree hQi_mon.ne_zero, hQi_nat, hO'_card]
      have hlt_O' : b - 1 < O.card + 1 := by omega
      exact WithBot.coe_lt_coe.mpr hlt_O'
    have hQi_top0 : Q_i.coeff (O'.card - 1) = 0 :=
      coeff_eq_zero_of_natDegree_lt (by rw [hQi_nat, hO'_card]; omega)
    have htop := lagrange_top_coeff_sum bO' hbO'_inj Q_i hQi_deg_lt
    dsimp only at htop
    rw [hD'_eq_bO', hQi_top0] at htop
    have hsum_O' : (∑ z ∈ O', Q_i.eval z / D'.derivative.eval z) = 0 := by
      have hconv : (∑ k : Fin O'.card, Q_i.eval (bO' k) / D'.derivative.eval (bO' k)) =
          ∑ z ∈ O', Q_i.eval z / D'.derivative.eval z := by
        dsimp [bO']
        calc (∑ k : Fin O'.card, Q_i.eval (eO' k).1 / D'.derivative.eval (eO' k).1)
            = ∑ z : {z // z ∈ O'}, Q_i.eval z.1 / D'.derivative.eval z.1 :=
                Equiv.sum_comp eO' (fun z => Q_i.eval z.1 / D'.derivative.eval z.1)
          _ = ∑ z ∈ O', Q_i.eval z / D'.derivative.eval z :=
                Finset.sum_coe_sort O' (fun z => Q_i.eval z / D'.derivative.eval z)
      rw [← hconv]
      exact htop
    dsimp [O'] at hsum_O'
    rw [Finset.sum_insert (hdisj i)] at hsum_O'
    have hterm_xi : Q_i.eval (x i) / D'.derivative.eval (x i) =
        P.derivative.eval (x i) / D.eval (x i) := by
      rw [hQi_xi, hD'_deriv]
      simp
    have hterm_O : ∀ u ∈ O,
        Q_i.eval u / D'.derivative.eval u =
          C_comp.eval u * P.eval u / (u + x i) ^ 2 := by
      intro u hu
      have hDu0 : D.eval u = 0 := by
        dsimp [D]
        rw [eval_prod]
        exact Finset.prod_eq_zero hu (by simp)
      have hD'u : D'.derivative.eval u = (u + x i) * D.derivative.eval u := by
        rw [hD'_deriv, eval_add, hDu0, zero_add, eval_mul, eval_sub, eval_X, eval_C, hsub_add]
      have hPu : P.eval u = (u + x i) * Q_i.eval u := by
        have hp : P = (X - C (x i)) * Q_i :=
          (Finset.mul_prod_erase Finset.univ (fun k => X - C (x k)) (Finset.mem_univ i)).symm
        conv_lhs => rw [hp]
        rw [eval_mul, eval_sub, eval_X, eval_C, hsub_add]
      have hunit := hDC_unit u hu
      have hDd_ne : D.derivative.eval u ≠ 0 :=
        fun h0 => zero_ne_one (by rw [h0, zero_mul] at hunit; exact hunit)
      have hux_ne : u + x i ≠ 0 := by
        rw [← hsub_add]
        exact sub_ne_zero.mpr (fun heq => hdisj i (heq ▸ hu))
      have hinv : (D.derivative.eval u)⁻¹ = C_comp.eval u := by
        apply mul_left_cancel₀ hDd_ne
        rw [mul_inv_cancel₀ hDd_ne, hunit]
      rw [hD'u, hPu]
      calc Q_i.eval u / ((u + x i) * D.derivative.eval u)
          = (D.derivative.eval u)⁻¹ * ((u + x i) * Q_i.eval u) / (u + x i) ^ 2 := by
              field_simp [hDd_ne, hux_ne]
        _ = C_comp.eval u * ((u + x i) * Q_i.eval u) / (u + x i) ^ 2 := by rw [hinv]
    rw [hterm_xi, Finset.sum_congr rfl hterm_O] at hsum_O'
    have hres := congrArg (· + P.derivative.eval (x i) / D.eval (x i)) hsum_O'
    rw [zero_add] at hres
    calc (∑ u ∈ O, C_comp.eval u * P.eval u / (u + x i) ^ 2)
        = (P.derivative.eval (x i) / D.eval (x i) +
            ∑ u ∈ O, C_comp.eval u * P.eval u / (u + x i) ^ 2) +
            P.derivative.eval (x i) / D.eval (x i) := by
              have ha := hadd_self (P.derivative.eval (x i) / D.eval (x i))
              calc (∑ u ∈ O, C_comp.eval u * P.eval u / (u + x i) ^ 2)
                  = (∑ u ∈ O, C_comp.eval u * P.eval u / (u + x i) ^ 2) +
                      (P.derivative.eval (x i) / D.eval (x i) +
                        P.derivative.eval (x i) / D.eval (x i)) := by rw [ha, add_zero]
                _ = _ := by ring
      _ = P.derivative.eval (x i) / D.eval (x i) := hres

/-! ## Theorem C3: Coupled-Projection Check-Overlap Information Ceiling (Theorem 4.4) -/

/-- **Coupled-Projection Check-Overlap Information Ceiling (`Theorem 4.4 in Ch. 5b §2.1`,
`regime2b`):**
Over any field `F` and finite-dimensional $\mathbb{F}_2$-vector space `V`, let
$\mathcal{V}_S \le (V \to F)$ denote the $F$-subspace of functions constant on every $S$-coset
($f(x + s) = f(x)$ for all $s \in S$). For any two $\mathbb{F}_2$-subspaces $W, U \le V$:
1. $\mathcal{V}_W \cap \mathcal{V}_U = \mathcal{V}_{W + U}$ and $\dim_F \mathcal{V}_S =
   2^{\dim_{\mathbb{F}_2} V - \dim_{\mathbb{F}_2} S}$ for every subspace $S \le V$;
2. **Exact Overlap Dimension:** $(\dim_F (\mathcal{V}_W \cap \mathcal{V}_U)) \cdot
   2^{\dim_{\mathbb{F}_2} W} = (\dim_F \mathcal{V}_U) \cdot 2^{\dim_{\mathbb{F}_2}(W \cap U)}$;
3. **Exact Incremental Rank Ceiling:** $(\dim_F (\mathcal{V}_W + \mathcal{V}_U) - \dim_F
   \mathcal{V}_W) \cdot 2^{\dim_{\mathbb{F}_2} W} = (\dim_F \mathcal{V}_U) \cdot
   (2^{\dim_{\mathbb{F}_2} W} - 2^{\dim_{\mathbb{F}_2}(W \cap U)})$. -/
theorem coupled_projection_check_overlap_ceiling
    {F V : Type*} [Field F] [AddCommGroup V] [Module (ZMod 2) V] [FiniteDimensional (ZMod 2) V]
    (W U : Submodule (ZMod 2) V) :
    let cosetInv : Submodule (ZMod 2) V → Submodule F (V → F) := fun S =>
      { carrier := {f | ∀ (x : V) (s : V), s ∈ S → f (x + s) = f x}
        add_mem' := fun hf hg x s hs => by simp [hf x s hs, hg x s hs]
        zero_mem' := fun _ _ _ => rfl
        smul_mem' := fun c f hf x s hs => by simp [hf x s hs] }
    (∀ S : Submodule (ZMod 2) V,
      Module.finrank F (cosetInv S) =
        2 ^ (Module.finrank (ZMod 2) V - Module.finrank (ZMod 2) S)) ∧
    cosetInv W ⊓ cosetInv U = cosetInv (W ⊔ U) ∧
    Module.finrank F ↥(cosetInv W ⊓ cosetInv U) * 2 ^ Module.finrank (ZMod 2) W =
      Module.finrank F (cosetInv U) * 2 ^ Module.finrank (ZMod 2) ↥(W ⊓ U) ∧
    (Module.finrank F ↥(cosetInv W ⊔ cosetInv U) - Module.finrank F (cosetInv W)) *
        2 ^ Module.finrank (ZMod 2) W =
      Module.finrank F (cosetInv U) *
        (2 ^ Module.finrank (ZMod 2) W - 2 ^ Module.finrank (ZMod 2) ↥(W ⊓ U)) := by
  classical
  dsimp only
  let cosetInv : Submodule (ZMod 2) V → Submodule F (V → F) := fun S =>
    { carrier := {f | ∀ (x : V) (s : V), s ∈ S → f (x + s) = f x}
      add_mem' := fun hf hg x s hs => by simp [hf x s hs, hg x s hs]
      zero_mem' := fun _ _ _ => rfl
      smul_mem' := fun c f hf x s hs => by simp [hf x s hs] }
  have hdim_coset : ∀ S : Submodule (ZMod 2) V,
      Module.finrank F (cosetInv S) =
        2 ^ (Module.finrank (ZMod 2) V - Module.finrank (ZMod 2) S) := by
    intro S
    -- Build F-linear equivalence ((V ⧸ S) → F) ≃ₗ[F] cosetInv S
    let toF : ((V ⧸ S) → F) →ₗ[F] cosetInv S :=
      { toFun := fun g => ⟨fun x => g (Submodule.Quotient.mk x), fun x s hs => by
          have hmk : (Submodule.Quotient.mk (x + s) : V ⧸ S) = Submodule.Quotient.mk x := by
            rw [Submodule.Quotient.eq]
            simpa using hs
          exact congrArg g hmk⟩
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
    let invF : cosetInv S → ((V ⧸ S) → F) := fun f q => f.1 (Quotient.out q)
    have hleft : Function.LeftInverse invF toF := by
      intro g
      funext q
      dsimp [invF, toF]
      have hout : (Submodule.Quotient.mk (Quotient.out q) : V ⧸ S) = q := Quotient.out_eq q
      rw [hout]
    have hright : Function.RightInverse invF toF := by
      intro f
      apply Subtype.ext
      funext x
      dsimp [invF, toF]
      let y := Quotient.out (Submodule.Quotient.mk x : V ⧸ S)
      have hmk : (Submodule.Quotient.mk y : V ⧸ S) = Submodule.Quotient.mk x :=
        Quotient.out_eq (Submodule.Quotient.mk x : V ⧸ S)
      have hmem : y - x ∈ S := (Submodule.Quotient.eq S).mp hmk
      have hy : y = x + (y - x) := by abel
      change f.1 y = f.1 x
      rw [hy]
      exact f.2 x (y - x) hmem
    let e1 : ((V ⧸ S) → F) ≃ₗ[F] cosetInv S :=
      LinearEquiv.ofBijective toF ⟨hleft.injective, hright.surjective⟩
    let d := Module.finrank (ZMod 2) (V ⧸ S)
    let bQ := Module.finBasis (ZMod 2) (V ⧸ S)
    let e2 : ((Fin d → ZMod 2) → F) ≃ₗ[F] ((V ⧸ S) → F) :=
      LinearEquiv.funCongrLeft F F bQ.equivFun.toEquiv
    have hfr_eq : Module.finrank F (cosetInv S) = Module.finrank F ((Fin d → ZMod 2) → F) :=
      (e2.trans e1).finrank_eq.symm
    rw [hfr_eq, Module.finrank_eq_card_basis (Pi.basisFun F (Fin d → ZMod 2))]
    rw [Fintype.card_fun, ZMod.card 2, Fintype.card_fin]
    have hquot := Submodule.finrank_quotient_add_finrank S
    have hd_eq : d = Module.finrank (ZMod 2) V - Module.finrank (ZMod 2) S := by
      dsimp [d]; omega
    rw [hd_eq]
  have hinf_eq : cosetInv W ⊓ cosetInv U = cosetInv (W ⊔ U) := by
    apply le_antisymm
    · intro f hf
      rcases Submodule.mem_inf.mp hf with ⟨hfW, hfU⟩
      let stab : Submodule (ZMod 2) V :=
        { carrier := {z : V | ∀ x : V, f (x + z) = f x}
          add_mem' := fun {z₁ z₂} hz₁ hz₂ x => by
            rw [← add_assoc, hz₂ (x + z₁), hz₁ x]
          zero_mem' := fun x => by simp
          smul_mem' := fun c z hz x => by
            have hc01 : ∀ x : ZMod 2, x = 0 ∨ x = 1 := by decide
            rcases hc01 c with rfl | rfl
            · rw [zero_smul, add_zero]
            · rw [one_smul]; exact hz x }
      have hW_le : W ≤ stab := fun w hw x => hfW x w hw
      have hU_le : U ≤ stab := fun u hu x => hfU x u hu
      have hsup_le : W ⊔ U ≤ stab := sup_le hW_le hU_le
      exact fun x s hs => hsup_le hs x
    · refine le_inf ?_ ?_
      · exact fun f hf x w hw => hf x w (Submodule.mem_sup_left hw)
      · exact fun f hf x u hu => hf x u (Submodule.mem_sup_right hu)
  have hr := Module.finrank (ZMod 2) V
  have hWU_le : Module.finrank (ZMod 2) ↥(W ⊔ U) ≤ Module.finrank (ZMod 2) V :=
    Submodule.finrank_le (W ⊔ U)
  have hW_le : Module.finrank (ZMod 2) W ≤ Module.finrank (ZMod 2) V :=
    Submodule.finrank_le W
  have hU_le : Module.finrank (ZMod 2) U ≤ Module.finrank (ZMod 2) V :=
    Submodule.finrank_le U
  have hI_le_W : Module.finrank (ZMod 2) ↥(W ⊓ U) ≤ Module.finrank (ZMod 2) W :=
    Submodule.finrank_mono inf_le_left
  have hgrass_V := Submodule.finrank_sup_add_finrank_inf_eq W U
  have hexp_eq :
      (Module.finrank (ZMod 2) V - Module.finrank (ZMod 2) ↥(W ⊔ U)) + Module.finrank (ZMod 2) W =
        (Module.finrank (ZMod 2) V - Module.finrank (ZMod 2) U) +
          Module.finrank (ZMod 2) ↥(W ⊓ U) := by
    omega
  have hoverlap :
      Module.finrank F ↥(cosetInv W ⊓ cosetInv U) * 2 ^ Module.finrank (ZMod 2) W =
        Module.finrank F (cosetInv U) * 2 ^ Module.finrank (ZMod 2) ↥(W ⊓ U) := by
    rw [hinf_eq, hdim_coset (W ⊔ U), hdim_coset U, ← pow_add, ← pow_add, hexp_eq]
  have hfin_V_F : FiniteDimensional F (V → F) := by
    let bV := Module.finBasis (ZMod 2) V
    let _ : Fintype V := Fintype.ofEquiv (Fin (Module.finrank (ZMod 2) V) → ZMod 2)
      bV.equivFun.toEquiv.symm
    exact Module.Finite.pi
  have hgrass_F := Submodule.finrank_sup_add_finrank_inf_eq (cosetInv W) (cosetInv U)
  have hsup_ge_W : Module.finrank F (cosetInv W) ≤ Module.finrank F ↥(cosetInv W ⊔ cosetInv U) :=
    Submodule.finrank_mono le_sup_left
  have hinf_le_U : Module.finrank F ↥(cosetInv W ⊓ cosetInv U) ≤ Module.finrank F (cosetInv U) :=
    Submodule.finrank_mono inf_le_right
  have hpow_le : 2 ^ Module.finrank (ZMod 2) ↥(W ⊓ U) ≤ 2 ^ Module.finrank (ZMod 2) W :=
    Nat.pow_le_pow_right (by omega) hI_le_W
  have hdelta :
      (Module.finrank F ↥(cosetInv W ⊔ cosetInv U) - Module.finrank F (cosetInv W)) *
          2 ^ Module.finrank (ZMod 2) W =
        Module.finrank F (cosetInv U) *
          (2 ^ Module.finrank (ZMod 2) W - 2 ^ Module.finrank (ZMod 2) ↥(W ⊓ U)) := by
    have hdiff_F :
        Module.finrank F ↥(cosetInv W ⊔ cosetInv U) - Module.finrank F (cosetInv W) =
          Module.finrank F (cosetInv U) - Module.finrank F ↥(cosetInv W ⊓ cosetInv U) := by
      omega
    rw [hdiff_F, Nat.sub_mul, hoverlap, Nat.mul_sub_left_distrib]
  exact ⟨hdim_coset, hinf_eq, hoverlap, hdelta⟩

/-! ## Theorem C4: Binary Additive-Subspace Group-Loss Rank Reduction (Theorem 4.5) -/

private lemma finset_sum_involution_char2
    {α F : Type*} [DecidableEq α] [Field F] [CharP F 2]
    (S : Finset α) (σ : α → α) (f : α → F)
    (hclosed : ∀ x ∈ S, σ x ∈ S)
    (hinv : ∀ x ∈ S, σ (σ x) = x)
    (hne : ∀ x ∈ S, σ x ≠ x)
    (hf : ∀ x ∈ S, f (σ x) = f x) :
    (∑ x ∈ S, f x) = 0 := by
  revert hclosed hinv hne hf
  refine Finset.strongInductionOn S ?_
  intro s ih hclosed hinv hne hf
  by_cases hsemp : s = ∅
  · subst hsemp; simp
  · rcases Finset.nonempty_iff_ne_empty.mpr hsemp with ⟨a, ha⟩
    let b := σ a
    have hb : b ∈ s := hclosed a ha
    have hba : b ≠ a := hne a ha
    let s' := (s.erase b).erase a
    have ha_not_s' : a ∉ s' := by simp [s']
    have hb_not_s' : b ∉ s' := by simp [s']
    have ha_not_ins : a ∉ insert b s' := by
      rw [Finset.mem_insert]
      rintro (hab | has')
      · exact hba hab.symm
      · exact ha_not_s' has'
    have hs_decomp : s = insert a (insert b s') := by
      ext x
      simp only [s', Finset.mem_insert, Finset.mem_erase]
      constructor
      · intro hx
        by_cases hxa : x = a
        · exact Or.inl hxa
        · by_cases hxb : x = b
          · exact Or.inr (Or.inl hxb)
          · exact Or.inr (Or.inr ⟨hxa, hxb, hx⟩)
      · rintro (rfl | rfl | ⟨_, _, hx⟩)
        · exact ha
        · exact hb
        · exact hx
    have hs'_ssub : s' ⊂ s := by
      rw [Finset.ssubset_iff_subset_ne]
      refine ⟨fun x hx => Finset.mem_of_mem_erase (Finset.mem_of_mem_erase hx), ?_⟩
      intro heq
      exact ha_not_s' (heq ▸ ha)
    have hs'_closed : ∀ x ∈ s', σ x ∈ s' := by
      intro x hx
      dsimp [s'] at hx ⊢
      rw [Finset.mem_erase, Finset.mem_erase] at hx ⊢
      rcases hx with ⟨hxa, hxb, hxs⟩
      refine ⟨?_, ?_, hclosed x hxs⟩
      · intro hσa
        have : x = b := by
          calc x = σ (σ x) := (hinv x hxs).symm
            _ = σ a := by rw [hσa]
            _ = b := rfl
        exact hxb this
      · intro hσb
        have : x = a := by
          calc x = σ (σ x) := (hinv x hxs).symm
            _ = σ b := by rw [hσb]
            _ = a := hinv a ha
        exact hxa this
    have hs'_sub : s' ⊆ s := hs'_ssub.subset
    have hsum_s' : (∑ x ∈ s', f x) = 0 :=
      ih s' hs'_ssub hs'_closed
        (fun x hx => hinv x (hs'_sub hx))
        (fun x hx => hne x (hs'_sub hx))
        (fun x hx => hf x (hs'_sub hx))
    rw [hs_decomp, Finset.sum_insert ha_not_ins, Finset.sum_insert hb_not_s', hsum_s', add_zero]
    dsimp [b]
    rw [hf a ha]
    exact add_self_eq_zero_char2 (f a)

/-- **Binary Additive-Subspace Group-Loss Rank Reduction via $(I + \tau_g)^2 = 0$
(`Theorem 4.5 in Ch. 5b §2.2`, `regime2b`):**
1. **Unipotent Characteristic-2 Fixed-Point Equivalence:** Over any characteristic-2 field `F` and
   finite $\mathbb{F}_2$-module `T`, let $(\tau_g v)_{i, h} = v_{i, h + g}$ on $\mathrm{Fin}\,m
   \times T \to F$. Every $\tau_g$ satisfies $\tau_g^2 = I$ and $(I + \tau_g)^2 = 0$, and every
   $\tau$-invariant subspace $K \le (\mathrm{Fin}\,m \times T \to F)$ satisfies
   $(\exists v \in K,\; v \ne 0) \iff (\exists v \in K,\; v \ne 0 \land \forall g : T,\; \tau_g v =
   v)$;
2. **Projection Kernel Dichotomy & Power-Sum Collapse:** For any $\mathbb{F}_2$-linear projection
   $\phi : V \to_{\mathbb{F}_2} F$ and finite subspace $T \le V$ represented by `T_set : Finset V`
   ($x \in T_{\mathrm{set}} \iff x \in T$):
   - If $\exists h_0 \in T,\; h_0 \ne 0 \land \phi(h_0) = 0$, then $\sum_{h \in T_{\mathrm{set}}}
     p(\phi(c + h)) = 0$ for every coset representative $c \in V$ and polynomial $p \in F[X]$;
   - If $\forall h \in T,\; \phi(h) = 0 \to h = 0$, let $B := \phi(T_{\mathrm{set}})$ ($|B| =
     |T_{\mathrm{set}}|$) and $L_B(X) := \prod_{b \in B}(X - b)$. Then $L_B$ has constant nonzero
     formal derivative $L_B'(X) = \kappa_B \ne 0$, takes the constant value $L_B(\phi(c))$ across
     $h \in T_{\mathrm{set}}$, and collapses every degree-$< q_{\mathrm{div}} |T_{\mathrm{set}}|$
     polynomial basis row via $\sum_{h \in T_{\mathrm{set}}} \phi(c + h)^j L_B(\phi(c + h))^k =
     \delta_{j, |T_{\mathrm{set}}| - 1}\,\kappa_B\,L_B(\phi(c))^k$ ($j < |T_{\mathrm{set}}|$), so a
     group-constant vector $w : \mathrm{Fin}\,m \to F$ annihilates all $q_{\mathrm{div}}
     |T_{\mathrm{set}}|$ rows iff it annihilates the $q_{\mathrm{div}}$-row Vandermonde system on
     $y_i = L_B(\phi(c_i))$. -/
theorem binary_subspace_group_loss_rank_reduction :
    (∀ {m : ℕ} {F T : Type*} [Field F] [CharP F 2]
        [AddCommGroup T] [Module (ZMod 2) T] [Finite T]
        (K : Submodule F (Fin m × T → F)),
      let τ : T → (Fin m × T → F) → (Fin m × T → F) := fun g v p => v (p.1, p.2 + g)
      (∀ g : T, ∀ v ∈ K, τ g v ∈ K) →
      (∀ (g : T) (v : Fin m × T → F),
        τ g (τ g v) = v ∧ (v + τ g v) + τ g (v + τ g v) = 0) ∧
      ((∃ v ∈ K, v ≠ 0) ↔ (∃ v ∈ K, v ≠ 0 ∧ ∀ g : T, τ g v = v))) ∧
    (∀ {m : ℕ} {F V : Type*} [Field F] [Algebra (ZMod 2) F] [DecidableEq F]
        [AddCommGroup V] [Module (ZMod 2) V] [DecidableEq V]
        (φ : V →ₗ[ZMod 2] F) (T : Submodule (ZMod 2) V) (T_set : Finset V),
      (∀ x : V, x ∈ T_set ↔ x ∈ T) →
      ((∃ h₀ ∈ T, h₀ ≠ 0 ∧ φ h₀ = 0) →
        ∀ (c : V) (p : Polynomial F), (∑ h ∈ T_set, p.eval (φ (c + h))) = 0) ∧
      ((∀ h ∈ T, φ h = 0 → h = 0) →
        let B_set : Finset F := T_set.image φ
        let L_B : Polynomial F := ∏ b ∈ B_set, (X - C b)
        let κ_B : F := L_B.derivative.eval 0
        B_set.card = T_set.card ∧
        κ_B ≠ 0 ∧
        L_B.derivative = C κ_B ∧
        (∀ (c : V), ∀ h ∈ T_set, L_B.eval (φ (c + h)) = L_B.eval (φ c)) ∧
        (∀ (c : V) (j : ℕ), j < T_set.card → ∀ k : ℕ,
          (∑ h ∈ T_set, (φ (c + h)) ^ j * (L_B.eval (φ (c + h))) ^ k) =
            if j = T_set.card - 1 then κ_B * (L_B.eval (φ c)) ^ k else 0) ∧
        (∀ (c : Fin m → V) (q_div : ℕ) (w : Fin m → F),
          (∀ j < T_set.card, ∀ k < q_div,
            (∑ i : Fin m, ∑ h ∈ T_set,
              (φ (c i + h)) ^ j * (L_B.eval (φ (c i + h))) ^ k * w i) = 0) ↔
          (∀ k < q_div, (∑ i : Fin m, (L_B.eval (φ (c i))) ^ k * w i) = 0)))) := by
  constructor
  · intro m F T _ _ _ _ _ K τ hK_inv
    classical
    let _ : Fintype T := Fintype.ofFinite T
    have hadd_T : ∀ g : T, g + g = 0 := by
      intro g
      have h11 : (1 : ZMod 2) + 1 = 0 := by decide
      calc g + g = (1 : ZMod 2) • g + (1 : ZMod 2) • g := by simp
        _ = ((1 : ZMod 2) + 1) • g := (add_smul 1 1 g).symm
        _ = 0 := by rw [h11, zero_smul]
    have hadd_F : ∀ x : F, x + x = 0 := add_self_eq_zero_char2
    have hτ_sq : ∀ (g : T) (v : Fin m × T → F), τ g (τ g v) = v := by
      intro g v
      funext ⟨i, h⟩
      dsimp [τ]
      rw [add_assoc, hadd_T, add_zero]
    have hτ_add : ∀ (g : T) (u w : Fin m × T → F), τ g (u + w) = τ g u + τ g w :=
      fun _ _ _ => rfl
    have hτ_comm : ∀ (g₁ g₂ : T) (v : Fin m × T → F), τ g₁ (τ g₂ v) = τ g₂ (τ g₁ v) := by
      intro g₁ g₂ v
      funext ⟨i, h⟩
      dsimp [τ]
      have hab : (h + g₁) + g₂ = (h + g₂) + g₁ := by abel
      rw [hab]
    have hτ_nilp : ∀ (g : T) (v : Fin m × T → F),
        (v + τ g v) + τ g (v + τ g v) = 0 := by
      intro g v
      rw [hτ_add, hτ_sq]
      funext p
      simp only [Pi.add_apply, Pi.zero_apply]
      calc (v p + τ g v p) + (τ g v p + v p)
          = (v p + v p) + (τ g v p + τ g v p) := by ring
        _ = 0 := by rw [hadd_F, hadd_F, add_zero]
    refine ⟨fun g v => ⟨hτ_sq g v, hτ_nilp g v⟩, ?_⟩
    constructor
    · rintro ⟨v₀, hv₀K, hv₀_ne⟩
      let fixSet : (Fin m × T → F) → Finset T :=
        fun v => Finset.univ.filter (fun g : T => τ g v = v)
      have hdescent : ∀ (n : ℕ) (v : Fin m × T → F),
          v ∈ K → v ≠ 0 → Fintype.card T - (fixSet v).card ≤ n →
          ∃ w ∈ K, w ≠ 0 ∧ ∀ g : T, τ g w = w := by
        intro n
        induction n with
        | zero =>
          intro v hvK hv_ne hle
          have hcard_eq : (fixSet v).card = Fintype.card T := by
            have hle_T : (fixSet v).card ≤ Fintype.card T := Finset.card_le_univ _
            omega
          have hall : fixSet v = Finset.univ := Finset.eq_univ_of_card (fixSet v) hcard_eq
          refine ⟨v, hvK, hv_ne, fun g => ?_⟩
          have hg : g ∈ fixSet v := by rw [hall]; exact Finset.mem_univ g
          exact (Finset.mem_filter.mp hg).2
        | succ n ih =>
          intro v hvK hv_ne hle
          by_cases hall : ∀ g : T, τ g v = v
          · exact ⟨v, hvK, hv_ne, hall⟩
          · have hex : ∃ g₀ : T, τ g₀ v ≠ v := by
              by_contra hno
              exact hall (fun g => by by_contra hne; exact hno ⟨g, hne⟩)
            rcases hex with ⟨g₀, hg₀_ne⟩
            let v' := v + τ g₀ v
            have hv'K : v' ∈ K := K.add_mem hvK (hK_inv g₀ v hvK)
            have hv'_ne : v' ≠ 0 := by
              intro hz
              apply hg₀_ne
              funext p
              have hp := congrFun hz p
              simp only [v', Pi.add_apply, Pi.zero_apply] at hp
              have h := congrArg (· + v p) hp
              rw [zero_add] at h
              calc τ g₀ v p = (v p + τ g₀ v p) + v p := by
                    calc τ g₀ v p = τ g₀ v p + (v p + v p) := by rw [hadd_F, add_zero]
                      _ = (v p + τ g₀ v p) + v p := by ring
                _ = v p := h
            have hsub : fixSet v ⊆ fixSet v' := by
              intro g hg
              have hgv : τ g v = v := (Finset.mem_filter.mp hg).2
              refine Finset.mem_filter.mpr ⟨Finset.mem_univ g, ?_⟩
              dsimp [v']
              rw [hτ_add, hτ_comm g g₀ v, hgv]
            have hg₀_in : g₀ ∈ fixSet v' := by
              refine Finset.mem_filter.mpr ⟨Finset.mem_univ g₀, ?_⟩
              dsimp [v']
              rw [hτ_add, hτ_sq, add_comm]
            have hg₀_not : g₀ ∉ fixSet v :=
              fun h => hg₀_ne (Finset.mem_filter.mp h).2
            have hssub : fixSet v ⊂ fixSet v' :=
              Finset.ssubset_iff_subset_ne.mpr ⟨hsub, fun heq => hg₀_not (heq ▸ hg₀_in)⟩
            have hlt_card : (fixSet v).card < (fixSet v').card := Finset.card_lt_card hssub
            have hle_T : (fixSet v').card ≤ Fintype.card T := Finset.card_le_univ _
            exact ih v' hv'K hv'_ne (by omega)
      exact hdescent (Fintype.card T - (fixSet v₀).card) v₀ hv₀K hv₀_ne (le_refl _)
    · rintro ⟨v, hvK, hv_ne, _⟩
      exact ⟨v, hvK, hv_ne⟩
  · intro m F V _ _ _ _ _ _ φ T T_set hT_set
    classical
    let _ : CharP F 2 := charP_two_of_algebra_zmod2
    have hadd_F : ∀ x : F, x + x = 0 := add_self_eq_zero_char2
    have hsub_F : ∀ x y : F, x - y = x + y := sub_eq_add_char2
    have hadd_V : ∀ x : V, x + x = 0 := by
      intro x
      have h11 : (1 : ZMod 2) + 1 = 0 := by decide
      calc x + x = (1 : ZMod 2) • x + (1 : ZMod 2) • x := by simp
        _ = ((1 : ZMod 2) + 1) • x := (add_smul 1 1 x).symm
        _ = 0 := by rw [h11, zero_smul]
    dsimp only
    constructor
    · rintro ⟨h₀, hh₀T, hh₀_ne, hφ₀⟩ c p
      refine finset_sum_involution_char2 T_set (fun h => h + h₀)
        (fun h => p.eval (φ (c + h))) ?_ ?_ ?_ ?_
      · intro h hh
        exact (hT_set _).mpr (T.add_mem ((hT_set h).mp hh) hh₀T)
      · intro h _
        rw [add_assoc, hadd_V, add_zero]
      · intro h _ heq
        have hz : h₀ = 0 := by
          have := congrArg (fun z => -h + z) heq
          simpa using this
        exact hh₀_ne hz
      · intro h _
        have hrew : φ (c + (h + h₀)) = φ (c + h) := by
          rw [← add_assoc, map_add, hφ₀, add_zero]
        rw [hrew]
    · intro hφ_inj
      let B_set : Finset F := T_set.image φ
      let L_B : Polynomial F := ∏ b ∈ B_set, (X - C b)
      let κ_B : F := L_B.derivative.eval 0
      have hφ_injOn : Set.InjOn (fun h : V => φ h) (T_set : Set V) := by
        intro h₁ hh₁ h₂ hh₂ heq
        dsimp only at heq
        have hdiff_mem : h₁ - h₂ ∈ T :=
          T.sub_mem ((hT_set h₁).mp hh₁) ((hT_set h₂).mp hh₂)
        have hdiff0 : φ (h₁ - h₂) = 0 := by rw [map_sub, heq, sub_self]
        exact sub_eq_zero.mp (hφ_inj (h₁ - h₂) hdiff_mem hdiff0)
      have hB_card : B_set.card = T_set.card := Finset.card_image_of_injOn hφ_injOn
      have h0_T : (0 : V) ∈ T_set := (hT_set 0).mpr T.zero_mem
      have h0_B : (0 : F) ∈ B_set := by
        dsimp [B_set]
        exact Finset.mem_image.mpr ⟨0, h0_T, map_zero φ⟩
      have hT_pos : 0 < T_set.card := Finset.card_pos.mpr ⟨0, h0_T⟩
      have hB_add : ∀ a ∈ B_set, ∀ b ∈ B_set, a + b ∈ B_set := by
        intro a ha b hb
        rcases Finset.mem_image.mp ha with ⟨h₁, hh₁, rfl⟩
        rcases Finset.mem_image.mp hb with ⟨h₂, hh₂, rfl⟩
        exact Finset.mem_image.mpr
          ⟨h₁ + h₂, (hT_set _).mpr (T.add_mem ((hT_set h₁).mp hh₁) ((hT_set h₂).mp hh₂)),
            map_add φ h₁ h₂⟩
      -- Enumerate B_set via eB : Fin B_set.card ≃ B_set
      let eB : Fin B_set.card ≃ {b // b ∈ B_set} := B_set.equivFin.symm
      let bB : Fin B_set.card → F := fun k => (eB k).1
      have hbB_inj : Function.Injective bB := fun k₁ k₂ h => eB.injective (Subtype.ext h)
      have hLB_eq_bB : (∏ k : Fin B_set.card, (X - C (bB k))) = L_B := by
        dsimp [L_B, bB]
        calc (∏ k : Fin B_set.card, (X - C (eB k).1))
            = ∏ b : {b // b ∈ B_set}, (X - C b.1) :=
                Equiv.prod_comp eB (fun b => X - C b.1)
          _ = ∏ b ∈ B_set, (X - C b) := Finset.prod_coe_sort B_set (fun b => X - C b)
      -- Translation invariance L_B.comp (X + C a) = L_B for all a ∈ B_set
      have hpoly_sub_add : ∀ p q : Polynomial F, p - q = p + q := fun p q => by
        ext k; simp [hsub_F]
      have hLB_shift : ∀ a ∈ B_set, L_B.comp (X + C a) = L_B := by
        intro a ha
        dsimp [L_B]
        have hcomp_prod : ∀ S : Finset F,
            (∏ b ∈ S, (X - C b)).comp (X + C a) = ∏ b ∈ S, ((X + C a) - C b) := by
          intro S
          refine Finset.induction_on S (by simp) ?_
          intro z s hzs ih
          rw [Finset.prod_insert hzs, mul_comp, ih, Finset.prod_insert hzs,
              sub_comp, X_comp, C_comp]
        rw [hcomp_prod B_set]
        refine Finset.prod_bij (fun b _ => b + a) ?_ ?_ ?_ ?_
        · intro b hb; exact hB_add b hb a ha
        · intro b₁ _ b₂ _ heq; exact add_right_cancel heq
        · intro b hb
          refine ⟨b + a, hB_add b hb a ha, ?_⟩
          rw [add_assoc, hadd_F, add_zero]
        · intro b _
          rw [C_add, hpoly_sub_add, hpoly_sub_add]
          ring
      have hLB_const : ∀ (c : V), ∀ h ∈ T_set, L_B.eval (φ (c + h)) = L_B.eval (φ c) := by
        intro c h hh
        have hφh_B : φ h ∈ B_set := Finset.mem_image_of_mem φ hh
        have hsh := congrArg (Polynomial.eval (φ c)) (hLB_shift (φ h) hφh_B)
        rw [eval_comp, eval_add, eval_X, eval_C] at hsh
        rw [map_add]
        exact hsh
      -- Show κ_B ≠ 0 and L_B.derivative = C κ_B
      let k0 : Fin B_set.card := eB.symm ⟨0, h0_B⟩
      have hk0_val : bB k0 = 0 := by
        dsimp [bB, k0]; rw [Equiv.apply_symm_apply]
      rcases nodal_deriv_eq_prod_erase_and_ne_zero bB hbB_inj k0 with ⟨hd0, hne0⟩
      have hκ_ne : κ_B ≠ 0 := by
        have hκ_eq : κ_B = (∏ j ∈ Finset.univ.erase k0, (X - C (bB j))).eval (bB k0) := by
          dsimp [κ_B]
          rw [← hLB_eq_bB, ← hk0_val, hd0]
        rw [hκ_eq]
        exact hne0
      have hLB_deriv_at : ∀ a ∈ B_set, L_B.derivative.eval a = κ_B := by
        intro a ha
        have hd := congrArg Polynomial.derivative (hLB_shift a ha)
        rw [derivative_comp, derivative_add, derivative_X, derivative_C, add_zero, one_mul] at hd
        have hev := congrArg (Polynomial.eval 0) hd
        rw [eval_comp, eval_add, eval_X, eval_C, zero_add] at hev
        exact hev
      have hLB_mon : L_B.Monic := monic_prod_of_monic _ _ (fun b _ => monic_X_sub_C b)
      have hLB_nat : L_B.natDegree = B_set.card := by
        dsimp [L_B]
        rw [natDegree_prod_of_monic _ _ (fun b _ => monic_X_sub_C b)]
        simp
      have hLB_deriv_eq : L_B.derivative = C κ_B := by
        let g := L_B.derivative - C κ_B
        have hg_lt : g.degree < (B_set.card : WithBot ℕ) := by
          refine lt_of_le_of_lt (degree_sub_le _ _) (max_lt ?_ ?_)
          · by_cases hd_z : L_B.derivative = 0
            · rw [hd_z, degree_zero]
              exact WithBot.bot_lt_coe _
            · rw [degree_eq_natDegree hd_z]
              have hB_pos : 0 < B_set.card := by rw [hB_card]; exact hT_pos
              have hlt_d : L_B.derivative.natDegree < B_set.card := by
                rw [← hLB_nat]
                exact Polynomial.natDegree_derivative_lt (by rw [hLB_nat]; omega)
              exact WithBot.coe_lt_coe.mpr hlt_d
          · exact lt_of_le_of_lt degree_C_le
              (WithBot.coe_lt_coe.mpr (by rw [hB_card]; exact hT_pos))
        have hlag := lagrange_poly_eq_of_degree_lt bB hbB_inj g hg_lt
        dsimp only at hlag
        have hg0 : g = 0 := by
          rw [hlag]
          refine Finset.sum_eq_zero (fun k _ => ?_)
          have hgev : g.eval (bB k) = 0 := by
            dsimp [g]
            rw [eval_sub, eval_C, hLB_deriv_at (bB k) (eB k).2, sub_self]
          rw [hgev, zero_div, C_0, zero_mul]
        exact sub_eq_zero.mp hg0
      have hpow_sum : ∀ (c : V) (j : ℕ), j < T_set.card →
          (∑ h ∈ T_set, (φ (c + h)) ^ j) = if j = T_set.card - 1 then κ_B else 0 := by
        intro c j hj_lt
        have himg_sum : (∑ h ∈ T_set, (φ (c + h)) ^ j) = ∑ b ∈ B_set, (b + φ c) ^ j := by
          dsimp [B_set]
          rw [Finset.sum_image (fun x hx y hy hxy => hφ_injOn hx hy hxy)]
          refine Finset.sum_congr rfl (fun h _ => ?_)
          rw [map_add, add_comm]
        rw [himg_sum]
        let f_j : Polynomial F := (X + C (φ c)) ^ j
        have hfj_mon : f_j.Monic := (monic_X_add_C (φ c)).pow j
        have hfj_nat : f_j.natDegree = j := by
          dsimp [f_j]
          rw [natDegree_pow, natDegree_X_add_C, mul_one]
        have hfj_lt : f_j.degree < (B_set.card : WithBot ℕ) := by
          rw [degree_eq_natDegree hfj_mon.ne_zero, hfj_nat, hB_card]
          exact WithBot.coe_lt_coe.mpr hj_lt
        have htop := lagrange_top_coeff_sum bB hbB_inj f_j hfj_lt
        dsimp only at htop
        rw [hLB_eq_bB, hLB_deriv_eq] at htop
        have hconv : (∑ k : Fin B_set.card, f_j.eval (bB k) / (C κ_B).eval (bB k)) =
            (∑ b ∈ B_set, (b + φ c) ^ j) * κ_B⁻¹ := by
          have hs : (∑ k : Fin B_set.card, f_j.eval (bB k) / (C κ_B).eval (bB k)) =
              ∑ b ∈ B_set, f_j.eval b / κ_B := by
            dsimp [bB]
            simp only [eval_C]
            calc (∑ k : Fin B_set.card, f_j.eval (eB k).1 / κ_B)
                = ∑ b : {b // b ∈ B_set}, f_j.eval b.1 / κ_B :=
                    Equiv.sum_comp eB (fun b => f_j.eval b.1 / κ_B)
              _ = ∑ b ∈ B_set, f_j.eval b / κ_B :=
                    Finset.sum_coe_sort B_set (fun b => f_j.eval b / κ_B)
          rw [hs, Finset.sum_mul]
          refine Finset.sum_congr rfl (fun b _ => ?_)
          dsimp [f_j]
          simp [div_eq_mul_inv]
        rw [hconv, hB_card] at htop
        have hmul := congrArg (· * κ_B) htop
        rw [mul_assoc, inv_mul_cancel₀ hκ_ne, mul_one] at hmul
        rw [hmul]
        by_cases hj_top : j = T_set.card - 1
        · simp only [hj_top, ↓reduceIte]
          have hlc : f_j.coeff (T_set.card - 1) = 1 := by
            have : T_set.card - 1 = f_j.natDegree := by rw [hfj_nat, hj_top]
            rw [this]
            exact hfj_mon.leadingCoeff
          rw [hlc, one_mul]
        · simp only [hj_top, ↓reduceIte]
          have hc0 : f_j.coeff (T_set.card - 1) = 0 :=
            coeff_eq_zero_of_natDegree_lt (by rw [hfj_nat]; omega)
          rw [hc0, zero_mul]
      have hbasis_sum : ∀ (c : V) (j : ℕ), j < T_set.card → ∀ k : ℕ,
          (∑ h ∈ T_set, (φ (c + h)) ^ j * (L_B.eval (φ (c + h))) ^ k) =
            if j = T_set.card - 1 then κ_B * (L_B.eval (φ c)) ^ k else 0 := by
        intro c j hj_lt k
        have hterm : ∀ h ∈ T_set,
            (φ (c + h)) ^ j * (L_B.eval (φ (c + h))) ^ k =
              (φ (c + h)) ^ j * (L_B.eval (φ c)) ^ k := by
          intro h hh
          rw [hLB_const c h hh]
        rw [Finset.sum_congr rfl hterm, ← Finset.sum_mul, hpow_sum c j hj_lt]
        by_cases hj_top : j = T_set.card - 1 <;> simp [hj_top]
      refine ⟨hB_card, hκ_ne, hLB_deriv_eq, hLB_const, hbasis_sum, ?_⟩
      intro c q_div w
      constructor
      · intro hall k hk
        have htop_row : (∑ i : Fin m, ∑ h ∈ T_set,
            (φ (c i + h)) ^ (T_set.card - 1) * (L_B.eval (φ (c i + h))) ^ k * w i) = 0 :=
          hall (T_set.card - 1) (Nat.sub_lt hT_pos Nat.one_pos) k hk
        have hcongr : (∑ i : Fin m, ∑ h ∈ T_set,
            (φ (c i + h)) ^ (T_set.card - 1) * (L_B.eval (φ (c i + h))) ^ k * w i) =
            ∑ i : Fin m, κ_B * ((L_B.eval (φ (c i))) ^ k * w i) := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [← Finset.sum_mul,
              hbasis_sum (c i) (T_set.card - 1) (Nat.sub_lt hT_pos Nat.one_pos) k]
          simp only [↓reduceIte, mul_assoc]
        rw [hcongr, ← Finset.mul_sum] at htop_row
        rcases mul_eq_zero.mp htop_row with hκ0 | hsum0
        · exact False.elim (hκ_ne hκ0)
        · exact hsum0
      · intro hvand j hj_lt k hk
        have hvand_k : (∑ i : Fin m, (L_B.eval (φ (c i))) ^ k * w i) = 0 := hvand k hk
        change (∑ i : Fin m, ∑ h ∈ T_set,
          (φ (c i + h)) ^ j * (L_B.eval (φ (c i + h))) ^ k * w i) = 0
        have hcongr : (∑ i : Fin m, ∑ h ∈ T_set,
            (φ (c i + h)) ^ j * (L_B.eval (φ (c i + h))) ^ k * w i) =
            ∑ i : Fin m,
              (if j = T_set.card - 1 then κ_B * (L_B.eval (φ (c i))) ^ k else 0) * w i := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          rw [← Finset.sum_mul, hbasis_sum (c i) j hj_lt k]
        rw [hcongr]
        by_cases hj_top : j = T_set.card - 1
        · simp only [hj_top, ↓reduceIte, mul_assoc, ← Finset.mul_sum, hvand_k, mul_zero]
        · simp only [hj_top, ↓reduceIte, zero_mul, Finset.sum_const_zero]

end TowerLchShardEc
