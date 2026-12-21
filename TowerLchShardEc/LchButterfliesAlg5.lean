module

public import TowerLchShardEc.CauchySchechter
import Mathlib.Algebra.Polynomial.Div

@[expose] public section

namespace TowerLchShardEc

open Polynomial
open scoped Matrix

/-! ## Theorem B1: LCH Butterfly Inverse Pair, Involutive Shears & Deferred-Shear Commutation -/

/-- **LCH Radix-2 Butterfly Inverse Pair, Involutive Shears & Deferred-Shear Tensor Commutation
(`Ch. 2 §3.3, Proposition 3.1 in Ch. 3 §3.8 & Ch. 3b §3`, `regime1`, `regime2b`, `portable`):**
Over any characteristic-2 field `L`:
1. The forward LCH Radix-2 butterfly $B(w) = \begin{pmatrix} 1 & w \\ 1 & w + 1 \end{pmatrix}$ and
   inverse butterfly $B^{-1}(w) = \begin{pmatrix} 1 + w & w \\ 1 & 1 \end{pmatrix}$ form an inverse
   pair ($B^{-1}(w) B(w) = B(w) B^{-1}(w) = I_2$, $\det B(w) = 1$; not an involution, since e.g.
   $B(1)^2 \ne I_2$), while the upper shear $U(h) = \begin{pmatrix} 1 & h \\ 0 & 1 \end{pmatrix}$ is
   an involution ($U(h)^2 = I_2$, $U(h_1) U(h_2) = U(h_1 + h_2)$) satisfying Proposition 3.1's
   exact factorization $B^{-1}(w + h) = U(h) B^{-1}(w)$;
2. On an $\ell$-stage radix-2 hypercube $(\mathrm{Fin}\,\ell \to \mathrm{Bool}) \to L$, every
   stage-$j$ constant shear commutes with distinct stage-$j'$ shears and with every stage-$j'$
   ($j' \ne j$) inverse butterfly whose twiddles are invariant under flipping bit $j$;
3. On any unit-normalized adjacent stage pair $(m, m + 1)$ ($\rho_m = \rho_{m+1} = 1$) with
   $\zeta = s_m(v_{m+1})$ satisfying $\zeta^2 + \zeta = 1$, the stage-decoupled Depth-1
   $\mathbb{F}_4$ shear $S(\mu_0)$ is an involution ($S(\mu_0)^2 = I_4$, $S(0) = I_4$),
   $\det \mathrm{DFT}_{\mathbb{F}_4}(\zeta) = 1$, and $\mathrm{DFT}_{\mathbb{F}_4}(\zeta) S(\mu_0)$
   evaluates $a_0 + a_1 s_m + a_2 s_{m+1} + a_3 s_m s_{m+1}$ across all four quarter-coset points
   $(\omega, \omega + v_m, \omega + v_{m+1}, \omega + v_m + v_{m+1})$. -/
theorem lch_butterflies_f4_radix4_and_deferred_shear
    {L : Type*} [Field L] [CharP L 2] :
    let B_fwd : L → Matrix (Fin 2) (Fin 2) L := fun w => Matrix.of fun i j =>
      if i = 0 then (if j = 0 then 1 else w) else (if j = 0 then 1 else w + 1)
    let B_inv : L → Matrix (Fin 2) (Fin 2) L := fun w => Matrix.of fun i j =>
      if i = 0 then (if j = 0 then 1 + w else w) else 1
    let U_sh : L → Matrix (Fin 2) (Fin 2) L := fun h => Matrix.of fun i j =>
      if i = 0 then (if j = 0 then 1 else h) else (if j = 0 then 0 else 1)
    (∀ w h h₁ h₂ : L,
      B_inv w * B_fwd w = 1 ∧ B_fwd w * B_inv w = 1 ∧ (B_fwd w).det = 1 ∧
      U_sh h₁ * U_sh h₂ = U_sh (h₁ + h₂) ∧ U_sh h * U_sh h = 1 ∧
      B_inv (w + h) = U_sh h * B_inv w) ∧
    (∀ {ℓ : ℕ} (j j' : Fin ℓ) (h h' : L)
        (tw : (Fin ℓ → Bool) → L) (arr : (Fin ℓ → Bool) → L),
      let shearStage : Fin ℓ → L → ((Fin ℓ → Bool) → L) → ((Fin ℓ → Bool) → L) :=
        fun s hs f idx => if idx s then f idx else f idx + hs * f (Function.update idx s true)
      let invStage : Fin ℓ → ((Fin ℓ → Bool) → L) → ((Fin ℓ → Bool) → L) → ((Fin ℓ → Bool) → L) :=
        fun s tws f idx =>
          let lo := f (Function.update idx s false)
          let hi := f (Function.update idx s true)
          let w := tws (Function.update idx s false)
          if idx s then lo + hi else (1 + w) * lo + w * hi
      invStage j (fun idx => tw idx + h) arr = shearStage j h (invStage j tw arr) ∧
      (j ≠ j' →
        shearStage j h (shearStage j' h' arr) = shearStage j' h' (shearStage j h arr) ∧
        ((∀ idx, tw (Function.update idx j (!idx j)) = tw idx) →
          invStage j' tw (shearStage j h arr) = shearStage j h (invStage j' tw arr)))) ∧
    (∀ (v : ℕ → L) (m : ℕ) (ω a₀ a₁ a₂ a₃ : L),
      subspaceEvalConst v m = 1 →
      subspaceEvalConst v (m + 1) = 1 →
      ((subspacePoly v m).eval (v (m + 1))) ^ 2 + (subspacePoly v m).eval (v (m + 1)) = 1 →
      let s₀ := subspacePoly v m
      let s₁ := subspacePoly v (m + 1)
      let ζ := s₀.eval (v (m + 1))
      let μ₀ := s₀.eval ω
      let k₂ := μ₀ ^ 2 + μ₀
      let k₃ := μ₀ * k₂
      let S_mat : Matrix (Fin 4) (Fin 4) L := Matrix.of fun r c =>
        match r.1, c.1 with
        | 0, 0 => 1 | 0, 1 => μ₀ | 0, 2 => k₂ | 0, 3 => k₃
        | 1, 1 => 1 | 1, 3 => k₂
        | 2, 2 => 1 | 2, 3 => μ₀
        | 3, 3 => 1
        | _, _ => 0
      let DFT_F4 : Matrix (Fin 4) (Fin 4) L := Matrix.of fun r c =>
        match r.1, c.1 with
        | 0, 0 => 1
        | 1, 0 => 1 | 1, 1 => 1
        | 2, 0 => 1 | 2, 1 => ζ | 2, 2 => 1 | 2, 3 => ζ
        | 3, 0 => 1 | 3, 1 => ζ ^ 2 | 3, 2 => 1 | 3, 3 => ζ ^ 2
        | _, _ => 0
      let coeffVec : Fin 4 → L := fun c =>
        match c.1 with | 0 => a₀ | 1 => a₁ | 2 => a₂ | _ => a₃
      let ptVec : Fin 4 → L := fun r =>
        match r.1 with
        | 0 => ω | 1 => ω + v m | 2 => ω + v (m + 1) | _ => ω + v m + v (m + 1)
      let P : Polynomial L := C a₀ + C a₁ * s₀ + C a₂ * s₁ + C a₃ * (s₀ * s₁)
      S_mat * S_mat = 1 ∧
      (μ₀ = 0 → S_mat = 1) ∧
      DFT_F4.det = 1 ∧
      ∀ r : Fin 4, P.eval (ptVec r) = ((DFT_F4 * S_mat).mulVec coeffVec) r) := by
  have hadd_self : ∀ x : L, x + x = 0 := add_self_eq_zero_char2
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · intro w h h₁ h₂
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · ext i j
      fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
      · calc 1 + w + w = 1 + (w + w) := by ring
          _ = 1 := by rw [hadd_self, add_zero]
      · calc (1 + w) * w + w * (w + 1) = (1 + w) * w + (1 + w) * w := by ring
          _ = 0 := hadd_self _
      · exact two_eq_zero_char2
      · calc w + (w + 1) = 1 + (w + w) := by ring
          _ = 1 := by rw [hadd_self, add_zero]
    · ext i j
      fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
      · calc 1 + w + w = 1 + (w + w) := by ring
          _ = 1 := by rw [hadd_self, add_zero]
      · exact hadd_self w
      · calc 1 + w + (w + 1) = (1 + 1) + (w + w) := by ring
          _ = 0 := by rw [hadd_self, hadd_self, add_zero]
      · calc w + (w + 1) = 1 + (w + w) := by ring
          _ = 1 := by rw [hadd_self, add_zero]
    · simp [Matrix.det_fin_two]
    · ext i j
      fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
      exact add_comm h₂ h₁
    · ext i j
      fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
      exact hadd_self h
    · ext i j
      fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
      ring
  · intro ℓ j j' h h' tw arr
    refine ⟨?_, ?_⟩
    · ext idx
      cases hbit : idx j
      · simp only [Bool.false_eq_true, ↓reduceIte, Function.update_self]
        have hup_f : Function.update (Function.update idx j true) j false =
            Function.update idx j false := by simp
        have hup_t : Function.update (Function.update idx j true) j true =
            Function.update idx j true := by simp
        have hidx_f : Function.update idx j false = idx := by
          ext s; by_cases hs : s = j
          · subst hs; simp [hbit]
          · simp [hs]
        rw [hup_f, hup_t, hidx_f]
        ring
      · simp
    · intro hne
      have hne' : j' ≠ j := Ne.symm hne
      refine ⟨?_, ?_⟩
      · ext idx
        have hcomm_up : ∀ b₁ b₂ : Bool,
            Function.update (Function.update idx j b₁) j' b₂ =
              Function.update (Function.update idx j' b₂) j b₁ :=
          fun b₁ b₂ => Function.update_comm hne b₁ b₂ idx
        cases hbj : idx j <;> cases hbj' : idx j' <;>
          (simp [hbj, hbj', hne, hne', hcomm_up]; try ring)
      · intro htw_inv
        ext idx
        have hcomm_up : ∀ b₁ b₂ : Bool,
            Function.update (Function.update idx j b₁) j' b₂ =
              Function.update (Function.update idx j' b₂) j b₁ :=
          fun b₁ b₂ => Function.update_comm hne b₁ b₂ idx
        have htw_true :
            tw (Function.update (Function.update idx j' false) j true) =
              tw (Function.update idx j' false) := by
          by_cases hbj : idx j = true
          · have heq : Function.update (Function.update idx j' false) j true =
                Function.update idx j' false := by
              ext s; by_cases hs : s = j
              · subst hs; simp [hne, hbj]
              · simp [hs]
            rw [heq]
          · have hbf : (Function.update idx j' false) j = false := by
              simp [hne, Bool.eq_false_iff.mpr hbj]
            have hinv := htw_inv (Function.update idx j' false)
            rwa [hbf, Bool.not_false] at hinv
        cases hbj : idx j <;> cases hbj' : idx j'
        · simp [hbj, hbj', hne, hne', hcomm_up, htw_true]; ring
        · simp [hbj, hbj', hne, hne', hcomm_up]; ring
        · simp [hbj, hne]
        · simp [hbj, hne]
  · intro v m ω a₀ a₁ a₂ a₃ hρ₀ _ hζ
    set s₀ := subspacePoly v m
    set s₁ := subspacePoly v (m + 1)
    set ζ := s₀.eval (v (m + 1))
    set μ₀ := s₀.eval ω
    set k₂ := μ₀ ^ 2 + μ₀
    set k₃ := μ₀ * k₂
    have hs₀_add := (subspacePoly_monic_additive_and_deriv v m).2.2.2.1
    have hs₁_add := (subspacePoly_monic_additive_and_deriv v (m + 1)).2.2.2.1
    have hs₀_vm : s₀.eval (v m) = 1 := hρ₀
    have hs₁_eq : ∀ x : L, s₁.eval x = (s₀.eval x) ^ 2 + s₀.eval x := by
      intro x
      have hrec : s₁ = s₀ ^ 2 + C (s₀.eval (v m)) * s₀ := subspacePoly.eq_2 v m
      rw [hrec, hs₀_vm]
      simp
    have hs₁_ω : s₁.eval ω = k₂ := hs₁_eq ω
    have hs₁_vm : s₁.eval (v m) = 0 := by
      rw [hs₁_eq (v m), hs₀_vm, one_pow, hadd_self]
    have hs₁_vm1 : s₁.eval (v (m + 1)) = 1 := by
      rw [hs₁_eq (v (m + 1))]
      exact hζ
    let S_mat : Matrix (Fin 4) (Fin 4) L := Matrix.of fun r c =>
      match r.1, c.1 with
      | 0, 0 => 1 | 0, 1 => μ₀ | 0, 2 => k₂ | 0, 3 => k₃
      | 1, 1 => 1 | 1, 3 => k₂
      | 2, 2 => 1 | 2, 3 => μ₀
      | 3, 3 => 1
      | _, _ => 0
    let DFT_F4 : Matrix (Fin 4) (Fin 4) L := Matrix.of fun r c =>
      match r.1, c.1 with
      | 0, 0 => 1
      | 1, 0 => 1 | 1, 1 => 1
      | 2, 0 => 1 | 2, 1 => ζ | 2, 2 => 1 | 2, 3 => ζ
      | 3, 0 => 1 | 3, 1 => ζ ^ 2 | 3, 2 => 1 | 3, 3 => ζ ^ 2
      | _, _ => 0
    have hval3_fin4 : ((3 : Fin 4) : ℕ) = 3 := rfl
    have hS_inv : S_mat * S_mat = 1 := by
      ext r c
      fin_cases r <;> fin_cases c <;>
        simp [S_mat, Matrix.mul_apply, Fin.sum_univ_four] <;>
        try (exact hadd_self _)
      dsimp [k₃]
      calc μ₀ * k₂ + μ₀ * k₂ + k₂ * μ₀ + μ₀ * k₂
          = (μ₀ * k₂ + μ₀ * k₂) + (μ₀ * k₂ + μ₀ * k₂) := by ring
        _ = 0 := by rw [hadd_self (μ₀ * k₂), add_zero]
    have hS_zero : μ₀ = 0 → S_mat = 1 := by
      intro hμ
      have hk₂0 : k₂ = 0 := by dsimp [k₂]; rw [hμ]; simp
      have hk₃0 : k₃ = 0 := by dsimp [k₃]; rw [hμ]; simp
      ext r c
      fin_cases r <;> fin_cases c <;> simp [S_mat, hμ, hk₂0, hk₃0]
    have hDFT_det : DFT_F4.det = 1 := by
      rw [Matrix.det_succ_row_zero]
      have hsa0 : (Fin.succAbove (0 : Fin 4) 0).1 = 1 := rfl
      have hsa1 : (Fin.succAbove (0 : Fin 4) 1).1 = 2 := rfl
      have hsa2 : (Fin.succAbove (0 : Fin 4) 2).1 = 3 := rfl
      have hval3 : ((2 : Fin 3).succ : Fin 4).1 = 3 := rfl
      simp only [DFT_F4, Fin.sum_univ_four, Fin.isValue, Matrix.of_apply, Fin.val_zero,
        Fin.val_one, Fin.val_two, Matrix.det_fin_three, Matrix.submatrix_apply,
        Fin.succ_zero_eq_one, Fin.succ_one_eq_two, hsa0, hsa1, hsa2, hval3, hval3_fin4,
        zero_mul, mul_zero, add_zero, sub_zero]
      calc (-1 : L) ^ 0 * 1 * (1 * 1 * ζ ^ 2 - 1 * ζ * 1)
          = ζ ^ 2 - ζ := by ring
        _ = ζ ^ 2 + ζ := sub_eq_add_char2 (ζ ^ 2) ζ
        _ = 1 := hζ
    refine ⟨hS_inv, hS_zero, hDFT_det, ?_⟩
    intro r
    have hζ2 : ζ ^ 2 = ζ + 1 := by
      have : ζ ^ 2 + ζ + ζ = 1 + ζ := congrArg (· + ζ) hζ
      rw [add_assoc, hadd_self, add_zero] at this
      rw [this, add_comm]
    have hs₀_vm' : (subspacePoly v m).eval (v m) = 1 := hs₀_vm
    have hs₁_ω' : (subspacePoly v (m + 1)).eval ω =
        ((subspacePoly v m).eval ω) ^ 2 + (subspacePoly v m).eval ω := hs₁_eq ω
    have hs₁_vm' : (subspacePoly v (m + 1)).eval (v m) = 0 := hs₁_vm
    have hs₁_vm1' : (subspacePoly v (m + 1)).eval (v (m + 1)) = 1 := hs₁_vm1
    have hζ2' : ((subspacePoly v m).eval (v (m + 1))) ^ 2 =
        (subspacePoly v m).eval (v (m + 1)) + 1 := hζ2
    fin_cases r <;>
      dsimp only [S_mat, DFT_F4, s₀, s₁, ζ, μ₀, k₂, k₃] <;>
      simp only [Matrix.of_apply, Fin.isValue, Fin.zero_eta, Fin.val_zero,
        Fin.mk_one, Fin.val_one, Fin.reduceFinMk, Fin.val_two, hval3_fin4,
        eval_add, eval_mul, eval_C, Matrix.mulVec, dotProduct, Matrix.mul_apply,
        Fin.sum_univ_four]
    · rw [hs₁_ω']; ring
    · rw [hs₀_add ω (v m), hs₀_vm', hs₁_add ω (v m), hs₁_vm', hs₁_ω']; ring
    · rw [hs₀_add ω (v (m + 1)), hs₁_add ω (v (m + 1)), hs₁_vm1', hs₁_ω']; ring
    · rw [hζ2', hs₀_add (ω + v m) (v (m + 1)), hs₀_add ω (v m), hs₀_vm',
          hs₁_add (ω + v m) (v (m + 1)), hs₁_add ω (v m), hs₁_vm', hs₁_vm1', hs₁_ω']; ring

/-! ## Theorem B2: Zero-Multiply Formal Derivative in the LCH Novel Basis -/

private lemma finset_derivative_prod
    {ι L : Type*} [DecidableEq ι] [CommRing L] (S : Finset ι) (f : ι → Polynomial L) :
    (∏ i ∈ S, f i).derivative = ∑ i ∈ S, (∏ j ∈ S.erase i, f j) * (f i).derivative := by
  refine Finset.induction_on S (by simp) ?_
  intro a s has ih
  rw [Finset.prod_insert has, derivative_mul, ih, Finset.sum_insert has,
      Finset.erase_insert has, mul_comm (f a).derivative _, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl (fun i hi => ?_)
  have hia : i ≠ a := fun h => has (h ▸ hi)
  have her : (insert a s).erase i = insert a (s.erase i) := by
    ext x
    simp only [Finset.mem_erase, Finset.mem_insert]
    constructor
    · rintro ⟨hxi, rfl | hxs⟩
      · exact Or.inl rfl
      · exact Or.inr ⟨hxi, hxs⟩
    · rintro (rfl | ⟨hxi, hxs⟩)
      · exact ⟨hia.symm, Or.inl rfl⟩
      · exact ⟨hxi, Or.inr hxs⟩
  have hni : a ∉ s.erase i := fun h => has (Finset.mem_of_mem_erase h)
  rw [her, Finset.prod_insert hni, mul_assoc]

private lemma poly_finset_prod_comp
    {ι L : Type*} [DecidableEq ι] [CommRing L]
    (S : Finset ι) (f : ι → Polynomial L) (p : Polynomial L) :
    (∏ i ∈ S, f i).comp p = ∏ i ∈ S, (f i).comp p := by
  refine Finset.induction_on S (by simp) ?_
  intro a s has ih
  rw [Finset.prod_insert has, mul_comp, ih, Finset.prod_insert has]

private lemma testBit_eq_div_mod (x r : ℕ) :
    x.testBit r = decide ((x / 2 ^ r) % 2 = 1) := by
  rw [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.and_comm, Nat.and_one_is_mod]
  cases h : (x / 2 ^ r) % 2 with
  | zero => rfl
  | succ m =>
    have hlt : m + 1 < 2 := h ▸ Nat.mod_lt _ (by omega)
    have hm0 : m = 0 := by omega
    subst hm0
    rfl

private lemma testBit_sub_two_pow_of_true
    {k j : ℕ} (hbit : k.testBit j = true) (r : ℕ) :
    (k - 2 ^ j).testBit r = (if r = j then false else k.testBit r) := by
  have hmod2 : (k / 2 ^ j) % 2 = 1 := by
    rw [testBit_eq_div_mod] at hbit
    exact of_decide_eq_true hbit
  let lo := k % 2 ^ j
  let hi := (k / 2 ^ j) / 2
  have hdiv_eq : k / 2 ^ j = 1 + 2 * hi := by
    have := Nat.mod_add_div (k / 2 ^ j) 2
    dsimp [hi]; omega
  have hk_eq : k = lo + 2 ^ j + 2 ^ (j + 1) * hi := by
    have := Nat.mod_add_div k (2 ^ j)
    dsimp [lo]
    rw [hdiv_eq] at this
    calc k = lo + 2 ^ j * (1 + 2 * hi) := this.symm
      _ = lo + 2 ^ j + 2 ^ (j + 1) * hi := by rw [Nat.pow_succ]; ring
  have hsub_eq : k - 2 ^ j = lo + 2 ^ (j + 1) * hi := by omega
  have hlo_lt : lo < 2 ^ j := Nat.mod_lt k (Nat.two_pow_pos j)
  by_cases hr_lt : r < j
  · have hne : r ≠ j := ne_of_lt hr_lt
    simp only [hne, ↓reduceIte]
    have hdj : j = r + 1 + (j - (r + 1)) := by omega
    have hpow_j : 2 ^ j = 2 ^ r * (2 * 2 ^ (j - (r + 1))) := by
      conv_lhs => rw [hdj, Nat.pow_add, Nat.pow_succ]
      ring
    have hpow_j1 : 2 ^ (j + 1) * hi = 2 ^ r * (2 * (2 ^ (j - (r + 1)) * (2 * hi))) := by
      rw [Nat.pow_succ, hpow_j]
      ring
    have hdiv_sub : (k - 2 ^ j) / 2 ^ r =
        lo / 2 ^ r + 2 * (2 ^ (j - (r + 1)) * (2 * hi)) := by
      rw [hsub_eq, hpow_j1, mul_comm (2 ^ r) _,
          Nat.add_mul_div_right _ _ (Nat.two_pow_pos r)]
    have hdiv_k : k / 2 ^ r =
        lo / 2 ^ r + 2 * (2 ^ (j - (r + 1)) + 2 ^ (j - (r + 1)) * (2 * hi)) := by
      have hk_rew : k = lo + (2 * (2 ^ (j - (r + 1)) + 2 ^ (j - (r + 1)) * (2 * hi))) * 2 ^ r := by
        rw [hk_eq, hpow_j, hpow_j1]; ring
      rw [hk_rew, Nat.add_mul_div_right _ _ (Nat.two_pow_pos r)]
    rw [testBit_eq_div_mod (k - 2 ^ j) r, testBit_eq_div_mod k r, hdiv_sub, hdiv_k]
    set a0 := lo / 2 ^ r
    set m1 := 2 ^ (j - (r + 1)) * (2 * hi)
    set m2 := 2 ^ (j - (r + 1)) + 2 ^ (j - (r + 1)) * (2 * hi)
    have hmod_eq : (a0 + 2 * m1) % 2 = (a0 + 2 * m2) % 2 := by omega
    rw [hmod_eq]
  · by_cases hr_eq : r = j
    · subst hr_eq
      simp only [↓reduceIte]
      have hdiv_sub : (k - 2 ^ r) / 2 ^ r = 2 * hi := by
        have hrew : k - 2 ^ r = lo + (2 * hi) * 2 ^ r := by
          rw [hsub_eq, Nat.pow_succ]; ring
        rw [hrew, Nat.add_mul_div_right _ _ (Nat.two_pow_pos r),
            Nat.div_eq_of_lt hlo_lt, zero_add]
      rw [testBit_eq_div_mod, hdiv_sub]
      simp
    · simp only [hr_eq, ↓reduceIte]
      have hj_lt : j + 1 ≤ r := by omega
      rcases Nat.exists_eq_add_of_le hj_lt with ⟨d, rfl⟩
      have hlo1_lt : lo < 2 ^ (j + 1) := lt_trans hlo_lt (by rw [Nat.pow_succ]; omega)
      have hlo2_lt : lo + 2 ^ j < 2 ^ (j + 1) := by rw [Nat.pow_succ]; omega
      have hdiv1 : (k - 2 ^ j) / 2 ^ (j + 1 + d) = hi / 2 ^ d := by
        rw [Nat.pow_add 2 (j + 1) d, ← Nat.div_div_eq_div_mul, hsub_eq,
            mul_comm (2 ^ (j + 1)) hi,
            Nat.add_mul_div_right _ _ (Nat.two_pow_pos (j + 1)),
            Nat.div_eq_of_lt hlo1_lt, zero_add]
      have hdiv2 : k / 2 ^ (j + 1 + d) = hi / 2 ^ d := by
        have hk_rew : k = (lo + 2 ^ j) + hi * 2 ^ (j + 1) := by rw [hk_eq]; ring
        rw [Nat.pow_add 2 (j + 1) d, ← Nat.div_div_eq_div_mul, hk_rew,
            Nat.add_mul_div_right _ _ (Nat.two_pow_pos (j + 1)),
            Nat.div_eq_of_lt hlo2_lt, zero_add]
      rw [testBit_eq_div_mod, testBit_eq_div_mod, hdiv1, hdiv2]

private lemma lt_two_pow_add_of_testBit_false
    {n k' j : ℕ} (hk' : k' < 2 ^ n) (hj : j < n) (hbit : k'.testBit j = false) :
    k' + 2 ^ j < 2 ^ n ∧ (k' + 2 ^ j).testBit j = true := by
  have hmod2 : (k' / 2 ^ j) % 2 = 0 := by
    rw [testBit_eq_div_mod] at hbit
    have hnot : ¬ ((k' / 2 ^ j) % 2 = 1) := of_decide_eq_false hbit
    omega
  let lo := k' % 2 ^ j
  let hi := (k' / 2 ^ j) / 2
  have hdiv_eq : k' / 2 ^ j = 2 * hi := by
    have := Nat.mod_add_div (k' / 2 ^ j) 2
    dsimp [hi]; omega
  have hk'_eq : k' = lo + 2 ^ (j + 1) * hi := by
    have := (Nat.mod_add_div k' (2 ^ j)).symm
    dsimp [lo]
    rw [hdiv_eq] at this
    calc k' = lo + 2 ^ j * (2 * hi) := this
      _ = lo + 2 ^ (j + 1) * hi := by rw [Nat.pow_succ]; ring
  have hlo_lt : lo < 2 ^ j := Nat.mod_lt k' (Nat.two_pow_pos j)
  have hhi_lt : hi < 2 ^ (n - (j + 1)) := by
    have hpow_n : 2 ^ n = 2 ^ (j + 1) * 2 ^ (n - (j + 1)) := by
      rw [← Nat.pow_add]; congr 1; omega
    rw [hk'_eq, hpow_n] at hk'
    by_contra hge
    have hle : 2 ^ (n - (j + 1)) ≤ hi := Nat.le_of_not_lt hge
    have : 2 ^ (j + 1) * 2 ^ (n - (j + 1)) ≤ lo + 2 ^ (j + 1) * hi :=
      le_trans (Nat.mul_le_mul_left _ hle) (Nat.le_add_left _ _)
    omega
  have hsum_lt : k' + 2 ^ j < 2 ^ n := by
    have hpow_n : 2 ^ n = 2 ^ (j + 1) * 2 ^ (n - (j + 1)) := by
      rw [← Nat.pow_add]; congr 1; omega
    rw [hk'_eq, hpow_n]
    have hhi1 : hi + 1 ≤ 2 ^ (n - (j + 1)) := hhi_lt
    have hmul : 2 ^ (j + 1) * (hi + 1) ≤ 2 ^ (j + 1) * 2 ^ (n - (j + 1)) :=
      Nat.mul_le_mul_left _ hhi1
    have hlt1 : lo + 2 ^ (j + 1) * hi + 2 ^ j < 2 ^ (j + 1) * (hi + 1) := by
      rw [Nat.pow_succ]; linarith
    exact lt_of_lt_of_le hlt1 hmul
  have hdiv_add : (k' + 2 ^ j) / 2 ^ j = 1 + 2 * hi := by
    have hrew : k' + 2 ^ j = lo + (1 + 2 * hi) * 2 ^ j := by
      rw [hk'_eq, Nat.pow_succ]; ring
    rw [hrew, Nat.add_mul_div_right _ _ (Nat.two_pow_pos j), Nat.div_eq_of_lt hlo_lt, zero_add]
  have hbit_true : (k' + 2 ^ j).testBit j = true := by
    rw [testBit_eq_div_mod, hdiv_add]
    exact decide_eq_true (by omega)
  exact ⟨hsum_lt, hbit_true⟩

/-- **Zero-Multiply Formal Derivative in the LCH Novel Basis (`Ch. 2 §3.4`):**
Over any characteristic-2 field `L` with nonzero stage evaluation constants $\rho_j \ne 0$ ($j < n$)
and stage derivative ratios $\delta_j := \kappa_j / \rho_j$, every novel basis polynomial
$\bar{X}_k$ ($k < 2^n$) differentiates to $\sum_{j < n, k_j = 1} \delta_j \bar{X}_{k - 2^j}$,
re-indexing any expansion $P = \sum_{k < 2^n} a_k \bar{X}_k$ into
$P' = \sum_{k' < 2^n} (\sum_{j < n, k'_j = 0} \delta_j a_{k' + 2^j}) \bar{X}_{k'}$, which requires
zero multiplications ($\delta_j = 1$) whenever $\rho_j = 1$ across active stages. -/
theorem novelBasis_zeroMul_formal_derivative
    {L : Type*} [Field L] [CharP L 2] (v : ℕ → L) (n : ℕ)
    (hρ : ∀ j < n, subspaceEvalConst v j ≠ 0) :
    let δ : ℕ → L := fun j => subspaceDerivConst v j / subspaceEvalConst v j
    (∀ k < 2 ^ n,
      (novelBasisPoly v k).derivative =
        ∑ j ∈ (Finset.range n).filter (fun j => k.testBit j),
          C (δ j) * novelBasisPoly v (k - 2 ^ j)) ∧
    (∀ a : ℕ → L,
      (∑ k ∈ Finset.range (2 ^ n), C (a k) * novelBasisPoly v k).derivative =
        ∑ k' ∈ Finset.range (2 ^ n),
          C (∑ j ∈ (Finset.range n).filter (fun j => !k'.testBit j),
              δ j * a (k' + 2 ^ j)) * novelBasisPoly v k') ∧
    ((∀ j < n, subspaceEvalConst v j = 1) →
      (∀ j < n, δ j = 1) ∧
      ∀ a : ℕ → L,
        (∑ k ∈ Finset.range (2 ^ n), C (a k) * novelBasisPoly v k).derivative =
          ∑ k' ∈ Finset.range (2 ^ n),
            C (∑ j ∈ (Finset.range n).filter (fun j => !k'.testBit j),
                a (k' + 2 ^ j)) * novelBasisPoly v k') := by
  classical
  have _ := hρ
  dsimp only
  set δ : ℕ → L := fun j => subspaceDerivConst v j / subspaceEvalConst v j
  have hfilter_eq : ∀ k < 2 ^ n,
      (Finset.range (k + 1)).filter (fun j => k.testBit j) =
        (Finset.range n).filter (fun j => k.testBit j) := by
    intro k hk
    ext j
    simp only [Finset.mem_filter, Finset.mem_range]
    constructor
    · rintro ⟨_, hbit⟩
      refine ⟨?_, hbit⟩
      by_contra hge
      have hfalse : k.testBit j = false :=
        Nat.testBit_lt_two_pow (lt_of_lt_of_le hk (Nat.pow_le_pow_right (by omega) (by omega)))
      rw [hfalse] at hbit
      exact Bool.false_ne_true hbit
    · rintro ⟨hjn, hbit⟩
      refine ⟨?_, hbit⟩
      by_contra hge
      have hlt : k < 2 ^ j := by
        have hle : k + 1 ≤ j := Nat.le_of_not_lt hge
        exact lt_of_lt_of_le (Nat.lt_two_pow_self (n := k))
          (Nat.pow_le_pow_right (by omega) (by omega))
      rw [Nat.testBit_lt_two_pow hlt] at hbit
      exact Bool.false_ne_true hbit
  have hderiv_single : ∀ k < 2 ^ n,
      (novelBasisPoly v k).derivative =
        ∑ j ∈ (Finset.range n).filter (fun j => k.testBit j),
          C (δ j) * novelBasisPoly v (k - 2 ^ j) := by
    intro k hk
    let S := (Finset.range n).filter (fun j => k.testBit j)
    have hnb : novelBasisPoly v k =
        ∏ j ∈ S, (C (subspaceEvalConst v j)⁻¹ * subspacePoly v j) := by
      dsimp [novelBasisPoly, S]
      rw [hfilter_eq k hk]
    rw [hnb, finset_derivative_prod]
    refine Finset.sum_congr rfl ?_
    intro j hj
    rcases Finset.mem_filter.mp hj with ⟨_, hbit_j⟩
    have hdf : (C (subspaceEvalConst v j)⁻¹ * subspacePoly v j).derivative = C (δ j) := by
      rw [derivative_mul, derivative_C, zero_mul, zero_add,
          (subspacePoly_monic_additive_and_deriv v j).2.2.2.2.1, ← C_mul]
      dsimp [δ]
      rw [div_eq_inv_mul]
    rw [hdf, mul_comm _ (C (δ j))]
    congr 1
    have hsub_lt : k - 2 ^ j < 2 ^ n := lt_of_le_of_lt (Nat.sub_le _ _) hk
    have hnb_sub : novelBasisPoly v (k - 2 ^ j) =
        ∏ r ∈ (Finset.range n).filter (fun r => (k - 2 ^ j).testBit r),
          (C (subspaceEvalConst v r)⁻¹ * subspacePoly v r) := by
      dsimp [novelBasisPoly]
      rw [hfilter_eq (k - 2 ^ j) hsub_lt]
    rw [hnb_sub]
    have hset_eq : S.erase j = (Finset.range n).filter (fun r => (k - 2 ^ j).testBit r) := by
      ext r
      simp only [S, Finset.mem_erase, Finset.mem_filter, Finset.mem_range,
        testBit_sub_two_pow_of_true hbit_j r]
      by_cases hrj : r = j <;> simp [hrj]
    rw [hset_eq]
  have hderiv_sum : ∀ a : ℕ → L,
      (∑ k ∈ Finset.range (2 ^ n), C (a k) * novelBasisPoly v k).derivative =
        ∑ k' ∈ Finset.range (2 ^ n),
          C (∑ j ∈ (Finset.range n).filter (fun j => !k'.testBit j),
              δ j * a (k' + 2 ^ j)) * novelBasisPoly v k' := by
    intro a
    rw [derivative_sum]
    have hterm : ∀ k ∈ Finset.range (2 ^ n),
        (C (a k) * novelBasisPoly v k).derivative =
          ∑ j ∈ (Finset.range n).filter (fun j => k.testBit j),
            C (δ j * a k) * novelBasisPoly v (k - 2 ^ j) := by
      intro k hk
      rw [derivative_mul, derivative_C, zero_mul, zero_add,
          hderiv_single k (Finset.mem_range.mp hk), Finset.mul_sum]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      rw [← mul_assoc, ← C_mul, mul_comm (a k) (δ j)]
    rw [Finset.sum_congr rfl hterm]
    have hlhs : (∑ x ∈ Finset.range (2 ^ n),
        ∑ j ∈ (Finset.range n).filter (fun j => x.testBit j),
          C (δ j * a x) * novelBasisPoly v (x - 2 ^ j)) =
        ∑ p ∈ (Finset.range (2 ^ n)).sigma
          (fun x => (Finset.range n).filter (fun j => x.testBit j)),
          C (δ p.2 * a p.1) * novelBasisPoly v (p.1 - 2 ^ p.2) :=
      Finset.sum_sigma' (Finset.range (2 ^ n))
        (fun x => (Finset.range n).filter (fun j => x.testBit j))
        (fun x j => C (δ j * a x) * novelBasisPoly v (x - 2 ^ j))
    have hrhs : (∑ k' ∈ Finset.range (2 ^ n),
        C (∑ j ∈ (Finset.range n).filter (fun j => !k'.testBit j),
            δ j * a (k' + 2 ^ j)) * novelBasisPoly v k') =
        ∑ p ∈ (Finset.range (2 ^ n)).sigma
          (fun k' => (Finset.range n).filter (fun j => !k'.testBit j)),
          C (δ p.2 * a (p.1 + 2 ^ p.2)) * novelBasisPoly v p.1 := by
      have h1 : ∀ k' ∈ Finset.range (2 ^ n),
          C (∑ j ∈ (Finset.range n).filter (fun j => !k'.testBit j),
              δ j * a (k' + 2 ^ j)) * novelBasisPoly v k' =
            ∑ j ∈ (Finset.range n).filter (fun j => !k'.testBit j),
              C (δ j * a (k' + 2 ^ j)) * novelBasisPoly v k' := by
        intro k' _
        rw [map_sum, Finset.sum_mul]
      rw [Finset.sum_congr rfl h1]
      exact Finset.sum_sigma' (Finset.range (2 ^ n))
        (fun k' => (Finset.range n).filter (fun j => !k'.testBit j))
        (fun k' j => C (δ j * a (k' + 2 ^ j)) * novelBasisPoly v k')
    rw [hlhs, hrhs]
    symm
    refine Finset.sum_bij (fun p _ => ⟨p.1 + 2 ^ p.2, p.2⟩) ?_ ?_ ?_ ?_
    · rintro ⟨k', j⟩ hp
      simp only [Finset.mem_sigma, Finset.mem_range, Finset.mem_filter,
        Bool.not_eq_true'] at hp ⊢
      rcases hp with ⟨hk', hjn, hbit_f⟩
      rcases lt_two_pow_add_of_testBit_false hk' hjn hbit_f with ⟨hsum_lt, hbit_t⟩
      exact ⟨hsum_lt, hjn, hbit_t⟩
    · rintro ⟨k₁', j₁⟩ _ ⟨k₂', j₂⟩ _ heq
      simp only [Sigma.mk.inj_iff] at heq
      rcases heq with ⟨hk_eq, hj_eq⟩
      have hj_val : j₁ = j₂ := eq_of_heq hj_eq
      subst hj_val
      exact Sigma.ext (Nat.add_right_cancel hk_eq) HEq.rfl
    · rintro ⟨k, j⟩ hp
      simp only [Finset.mem_sigma, Finset.mem_range, Finset.mem_filter] at hp
      rcases hp with ⟨hk, hjn, hbit_t⟩
      have hle_pow : 2 ^ j ≤ k := by
        by_contra hlt
        rw [Nat.testBit_lt_two_pow (Nat.lt_of_not_le hlt)] at hbit_t
        exact Bool.false_ne_true hbit_t
      refine ⟨⟨k - 2 ^ j, j⟩, ?_, ?_⟩
      · simp only [Finset.mem_sigma, Finset.mem_range, Finset.mem_filter, Bool.not_eq_true']
        refine ⟨lt_of_le_of_lt (Nat.sub_le _ _) hk, hjn, ?_⟩
        simpa using testBit_sub_two_pow_of_true hbit_t j
      · simp [Nat.sub_add_cancel hle_pow]
    · rintro ⟨k', j⟩ _
      simp
  refine ⟨hderiv_single, hderiv_sum, ?_⟩
  intro hunit
  have hδ1 : ∀ j < n, δ j = 1 := by
    intro j hjn
    have hκ1 : subspaceDerivConst v j = 1 := by
      dsimp [subspaceDerivConst]
      exact Finset.prod_eq_one (fun r hr => hunit r (lt_trans (Finset.mem_range.mp hr) hjn))
    dsimp [δ]
    rw [hκ1, hunit j hjn, div_one]
  refine ⟨hδ1, ?_⟩
  intro a
  rw [hderiv_sum a]
  refine Finset.sum_congr rfl (fun k' _ => ?_)
  congr 2
  refine Finset.sum_congr rfl (fun j hj => ?_)
  have hjn : j < n := Finset.mem_range.mp (Finset.mem_filter.mp hj).1
  rw [hδ1 j hjn, one_mul]

/-! ## Theorem B3: Block-Sum Identity (Lemma 3.1) & Unified Zero-Virtual-Padding Alg 5 (Theorem 3.2) -/

/-- General seam composition identity: `s_{t + r} = s_r^{(s_t(v_{t+•}))} ∘ s_t` for ANY basis `v`
over any commutative ring. -/
lemma subspacePoly_shift_comp
    {L : Type*} [CommRing L] (v : ℕ → L) (t r : ℕ) :
    let w_up : ℕ → L := fun j => (subspacePoly v t).eval (v (t + j))
    subspacePoly v (t + r) = (subspacePoly w_up r).comp (subspacePoly v t) := by
  dsimp only
  induction r with
  | zero =>
    have h0 : subspacePoly (fun j => (subspacePoly v t).eval (v (t + j))) 0 = X :=
      subspacePoly.eq_1 _
    rw [Nat.add_zero, h0, X_comp]
  | succ r ih =>
    rw [Nat.add_succ, subspacePoly.eq_2 v (t + r), ih,
        subspacePoly.eq_2 (fun j => (subspacePoly v t).eval (v (t + j))) r]
    have hev : ((subspacePoly (fun j => (subspacePoly v t).eval (v (t + j))) r).comp
        (subspacePoly v t)).eval (v (t + r)) =
        subspaceEvalConst (fun j => (subspacePoly v t).eval (v (t + j))) r := by
      rw [eval_comp]
      rfl
    rw [hev]
    simp only [add_comp, mul_comp, pow_comp, C_comp]
    rfl

private lemma novelBasisPoly_mul_two_pow_comp
    {L : Type*} [Field L] (v : ℕ → L) (t q : ℕ) :
    let w_up : ℕ → L := fun j => (subspacePoly v t).eval (v (t + j))
    novelBasisPoly v (q * 2 ^ t) = (novelBasisPoly w_up q).comp (subspacePoly v t) := by
  classical
  dsimp only
  set w_up : ℕ → L := fun j => (subspacePoly v t).eval (v (t + j))
  dsimp [novelBasisPoly]
  rw [poly_finset_prod_comp]
  symm
  refine Finset.prod_bij (fun r _ => t + r) ?_ ?_ ?_ ?_
  · intro r hr
    rcases Finset.mem_filter.mp hr with ⟨_, hbit⟩
    refine Finset.mem_filter.mpr ⟨Finset.mem_range.mpr ?_, ?_⟩
    · have h2r_le : 2 ^ r ≤ q := by
        by_contra hlt
        rw [Nat.testBit_lt_two_pow (Nat.lt_of_not_le hlt)] at hbit
        exact Bool.false_ne_true hbit
      have hmul_le : 2 ^ r * 2 ^ t ≤ q * 2 ^ t := Nat.mul_le_mul_right _ h2r_le
      have htr_lt : t + r < 2 ^ (r + t) := by
        rw [add_comm t r]
        exact Nat.lt_two_pow_self
      rw [Nat.pow_add] at htr_lt
      omega
    · rw [mul_comm q (2 ^ t), Nat.testBit_two_pow_mul]
      simp [hbit]
  · intro r₁ _ r₂ _ h
    omega
  · intro k hk
    rcases Finset.mem_filter.mp hk with ⟨_, hbit_k⟩
    rw [mul_comm q (2 ^ t), Nat.testBit_two_pow_mul] at hbit_k
    have htk : t ≤ k := by
      by_contra hlt
      have hnot : ¬ (t ≤ k) := hlt
      simp [hnot] at hbit_k
    refine ⟨k - t, ?_, Nat.add_sub_of_le htk⟩
    have hbit_r : q.testBit (k - t) = true := by simpa [htk] using hbit_k
    have hlt_q : k - t < q + 1 := by
      by_contra hge
      have h1 : q < 2 ^ (k - t) :=
        lt_of_lt_of_le Nat.lt_two_pow_self (Nat.pow_le_pow_right (by omega) (by omega))
      rw [Nat.testBit_lt_two_pow h1] at hbit_r
      exact Bool.false_ne_true hbit_r
    exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hlt_q, hbit_r⟩
  · intro r _
    have hcomp := subspacePoly_shift_comp v t r
    dsimp only at hcomp
    have hev : subspaceEvalConst v (t + r) = subspaceEvalConst w_up r := by
      dsimp [subspaceEvalConst]
      rw [hcomp, eval_comp]
    rw [hcomp, hev, mul_comp, C_comp]

/-- **Lemma 3.1 & Theorem 3.2 (`Ch. 3 §3.5 & Ch. 3b §1`, `regime1`, `regime2b`):
Block-Sum Top-Coefficient Identity & Unified Zero-Virtual-Padding HighRate Alg 5 Erasure Recovery:**
On an additive LCH parent domain $W = \gamma + V_n$ partitioned into $B = 2^{n - t}$ coset blocks
$\Omega_b = \gamma + c_b + V_t$ ($B_0 = \gamma + V_t$, $t \le n$) over an $\mathbb{F}_2$-independent
basis $v$:
1. **Block-Sum Identity (Lemma 3.1):** For every $q : \mathbb{N}$, $\bar{X}_{q \cdot 2^t}(x + \gamma)$ is
   constant on every coset $\Omega_b$ (including unrestricted indices $q$ where an active stage has
   $\rho_j = 0$ and $\bar{X}_{q \cdot 2^t} = 0$ under Lean's $0^{-1} = 0$, so both sides vanish),
   and summing the block interpolants $P_b(X) = \sum_{q < B} \bar{X}_{q \cdot 2^t}(c_b) Q_q(X)$
   across all $B$ blocks cancels every lower block $q < B - 1$ and equals $Q_{B - 1}(X)$ identically;
2. **Unified Zero-Virtual-Padding Alg 5 (Theorem 3.2 — Zero-Spillover & Spillover):** For any
   residual polynomial $D_{\mathrm{res}}$ vanishing on surviving bulk points $W \setminus (B_0 \cup
   \mathcal{E})$ and exact monic locator $\Lambda(X) = \prod_{e \in \mathcal{E}} (X - e)$
   ($\mathcal{E} \subseteq W$) with $\deg(D_{\mathrm{res}} \Lambda) < |W|$, there is a unique
   degree-$< |B_0|$ Block-0 interpolant $Z_0$ matching $(D_{\mathrm{res}} \Lambda)|_{B_0}$, and $Z_0$
   uniquely recovers every bulk erasure $\omega_i \in \mathcal{E} \setminus B_0$ via
   $D_{\mathrm{res}}(\omega_i) = \frac{\kappa_t}{s_t(\omega_i + \gamma)} \frac{Z_0(\omega_i)}
   {\Lambda'(\omega_i)}$ and every Block-0 erasure $\omega_i \in \mathcal{E} \cap B_0$ via
   $D_{\mathrm{res}}(\omega_i) = \frac{Z_0'(\omega_i)}{\Lambda'(\omega_i)}$. -/
theorem lch_block_sum_and_zero_padding_alg5_recovery
    {t n : ℕ} {F : Type*} [Field F] [Algebra (ZMod 2) F] [DecidableEq F]
    (v : ℕ → F) (htn : t ≤ n)
    (hv : LinearIndependent (ZMod 2) (fun i : Fin n => v i))
    (γ : F) (W B₀ : Finset F)
    (hW : ∀ x : F, x ∈ W ↔ x + γ ∈ subspaceSpan v n)
    (hB₀ : ∀ x : F, x ∈ B₀ ↔ x + γ ∈ subspaceSpan v t) :
    let B := 2 ^ (n - t)
    let c_off : Fin B → F := fun b =>
      ∑ j ∈ Finset.range (n - t), if (b : ℕ).testBit j then v (t + j) else 0
    ((∀ (b : Fin B) (q : ℕ) (x : F),
        x + (γ + c_off b) ∈ subspaceSpan v t →
        (novelBasisPoly v (q * 2 ^ t)).eval (x + γ) =
          (novelBasisPoly v (q * 2 ^ t)).eval (c_off b)) ∧
      ∀ Q : Fin B → Polynomial F,
        (∑ b : Fin B, ∑ q : Fin B,
          C ((novelBasisPoly v ((q : ℕ) * 2 ^ t)).eval (c_off b)) * Q q) =
          Q ⟨B - 1, Nat.sub_lt (Nat.two_pow_pos (n - t)) Nat.one_pos⟩) ∧
    (∀ (D_res : Polynomial F) (E_set : Finset F),
      E_set ⊆ W →
      (∀ x ∈ W \ B₀, x ∉ E_set → D_res.eval x = 0) →
      let Λ : Polynomial F := ∏ e ∈ E_set, (X - C e)
      (D_res * Λ).degree < (W.card : WithBot ℕ) →
      ∃! Z₀ : Polynomial F,
        Z₀.degree < (B₀.card : WithBot ℕ) ∧
        (∀ y ∈ B₀, Z₀.eval y = D_res.eval y * Λ.eval y) ∧
        (∀ ω_i ∈ E_set \ B₀,
          (subspacePoly v t).eval (ω_i + γ) ≠ 0 ∧
          Λ.derivative.eval ω_i ≠ 0 ∧
          D_res.eval ω_i =
            (subspaceDerivConst v t / (subspacePoly v t).eval (ω_i + γ)) *
              (Z₀.eval ω_i / Λ.derivative.eval ω_i)) ∧
        (∀ ω_i ∈ E_set ∩ B₀,
          Λ.derivative.eval ω_i ≠ 0 ∧
          D_res.eval ω_i = Z₀.derivative.eval ω_i / Λ.derivative.eval ω_i)) := by
  classical
  let _ : CharP F 2 := charP_two_of_algebra_zmod2
  have hadd_self : ∀ x : F, x + x = 0 := add_self_eq_zero_char2
  have hsub_eq_add : ∀ x y : F, x - y = x + y := sub_eq_add_char2
  dsimp only
  set B := 2 ^ (n - t)
  set c_off : Fin B → F := fun b =>
    ∑ j ∈ Finset.range (n - t), if (b : ℕ).testBit j then v (t + j) else 0
  let w_up : ℕ → F := fun j => (subspacePoly v t).eval (v (t + j))
  have hst_add := (subspacePoly_monic_additive_and_deriv v t).2.2.2.1
  rcases subspacePoly_ker_and_prod v hv (le_refl n) with ⟨hρ_n, _, _, ⟨S_n, hSn_set, _, hsn_prod⟩⟩
  rcases subspacePoly_ker_and_prod v hv htn with ⟨hρ_t, _, hker_t, ⟨S_t, hSt_set, hSt_card, hst_prod⟩⟩
  have hκn_ne : subspaceDerivConst v n ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr (fun k hk => hρ_n k (Finset.mem_range.mp hk))
  have hκt_ne : subspaceDerivConst v t ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr (fun k hk => hρ_t k (Finset.mem_range.mp hk))
  have hw_up_ind : LinearIndependent (ZMod 2) (fun j : Fin (n - t) => w_up j) := by
    refine linearIndependent_of_subspaceEvalConst_ne_zero w_up ?_
    intro r hr
    have hcomp := subspacePoly_shift_comp v t r
    dsimp only at hcomp
    have hev : subspaceEvalConst w_up r = subspaceEvalConst v (t + r) := by
      dsimp [subspaceEvalConst]
      rw [hcomp, eval_comp]
    rw [hev]
    exact hρ_n (t + r) (by omega)
  have hPart1_const : ∀ (b : Fin B) (q : ℕ) (x : F),
      x + (γ + c_off b) ∈ subspaceSpan v t →
      (novelBasisPoly v (q * 2 ^ t)).eval (x + γ) =
        (novelBasisPoly v (q * 2 ^ t)).eval (c_off b) := by
    intro b q x hx
    have hst_zero : (subspacePoly v t).eval (x + (γ + c_off b)) = 0 := (hker_t _).mpr hx
    have hrew : x + (γ + c_off b) = (x + γ) + c_off b := by ring
    rw [hrew, hst_add, ← hsub_eq_add] at hst_zero
    have hst_eq : (subspacePoly v t).eval (x + γ) = (subspacePoly v t).eval (c_off b) :=
      sub_eq_zero.mp hst_zero
    rw [novelBasisPoly_mul_two_pow_comp v t q, eval_comp, eval_comp, hst_eq]
  let y_up : Fin B → F := fun b => (subspacePoly v t).eval (c_off b)
  have hy_up_eq : ∀ b : Fin B,
      y_up b = ∑ j ∈ Finset.range (n - t), if (b : ℕ).testBit j then w_up j else 0 := by
    intro b
    dsimp [y_up, c_off]
    have hsum_eval : ∀ m : ℕ,
        (subspacePoly v t).eval (∑ j ∈ Finset.range m, if (b : ℕ).testBit j then v (t + j) else 0) =
          ∑ j ∈ Finset.range m, if (b : ℕ).testBit j then w_up j else 0 := by
      intro m
      induction m with
      | zero => simp [(subspacePoly_monic_additive_and_deriv v t).2.2.1]
      | succ m ih =>
        rw [Finset.sum_range_succ, Finset.sum_range_succ, hst_add, ih]
        by_cases hb_m : (b : ℕ).testBit m
        · simp [hb_m, w_up]
        · simp [hb_m, (subspacePoly_monic_additive_and_deriv v t).2.2.1]
    exact hsum_eval (n - t)
  have hy_up_mem : ∀ b : Fin B, y_up b ∈ subspaceSpan w_up (n - t) := by
    intro b
    rw [hy_up_eq b]
    refine Submodule.sum_mem _ (fun j hj => ?_)
    by_cases hbj : (b : ℕ).testBit j
    · simp only [hbj, ↓reduceIte]
      exact Submodule.subset_span ⟨j, Finset.mem_range.mp hj, rfl⟩
    · simp [hbj]
  have hy_up_inj : Function.Injective y_up := by
    intro b₁ b₂ h
    let cf : Fin B → Fin (n - t) → ZMod 2 :=
      fun b j => if (b : ℕ).testBit j.1 then 1 else 0
    have hlin : ∀ b : Fin B, y_up b = ∑ j : Fin (n - t), cf b j • w_up j := by
      intro b
      rw [hy_up_eq b, ← Fin.sum_univ_eq_sum_range]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      dsimp [cf]
      by_cases hbj : (b : ℕ).testBit j.1 <;> simp [hbj]
    rw [hlin b₁, hlin b₂] at h
    have hcf := Fintype.linearIndependent_iff.mp hw_up_ind (cf b₁ - cf b₂) (by
      simp only [Pi.sub_apply, sub_smul, Finset.sum_sub_distrib, h, sub_self])
    apply Fin.ext
    apply Nat.eq_of_testBit_eq
    intro j
    by_cases hj : j < n - t
    · have hj' : cf b₁ ⟨j, hj⟩ = cf b₂ ⟨j, hj⟩ := sub_eq_zero.mp (hcf ⟨j, hj⟩)
      have hc1 : cf b₁ ⟨j, hj⟩ = if (b₁ : ℕ).testBit j then 1 else 0 := rfl
      have hc2 : cf b₂ ⟨j, hj⟩ = if (b₂ : ℕ).testBit j then 1 else 0 := rfl
      rw [hc1, hc2] at hj'
      cases hb1 : (b₁ : ℕ).testBit j <;> cases hb2 : (b₂ : ℕ).testBit j
      · rfl
      · rw [hb1, hb2] at hj'; simp at hj'
      · rw [hb1, hb2] at hj'; simp at hj'
      · rfl
    · have h1 : (b₁ : ℕ).testBit j = false :=
        Nat.testBit_lt_two_pow (lt_of_lt_of_le b₁.isLt (Nat.pow_le_pow_right (by omega) (by omega)))
      have h2 : (b₂ : ℕ).testBit j = false :=
        Nat.testBit_lt_two_pow (lt_of_lt_of_le b₂.isLt (Nat.pow_le_pow_right (by omega) (by omega)))
      rw [h1, h2]
  have hnodal_up : (∏ b : Fin B, (X - C (y_up b))) = subspacePoly w_up (n - t) := by
    rcases subspacePoly_ker_and_prod w_up hw_up_ind (le_refl (n - t)) with
      ⟨_, _, _, ⟨S_up, hSup_set, hSup_card, hsup_prod⟩⟩
    let img_up : Finset F := Finset.univ.map ⟨y_up, hy_up_inj⟩
    have himg_sub : img_up ⊆ S_up := by
      intro z hz
      rcases Finset.mem_map.mp hz with ⟨b, _, rfl⟩
      have hmem : y_up b ∈ (S_up : Set F) := by rw [hSup_set]; exact hy_up_mem b
      exact hmem
    have himg_eq : img_up = S_up :=
      Finset.eq_of_subset_of_card_le himg_sub (by simp [img_up, hSup_card, B])
    rw [hsup_prod, ← himg_eq, Finset.prod_map]
    rfl
  have hPart1_sum : ∀ Q : Fin B → Polynomial F,
      (∑ b : Fin B, ∑ q : Fin B,
        C ((novelBasisPoly v ((q : ℕ) * 2 ^ t)).eval (c_off b)) * Q q) =
        Q ⟨B - 1, Nat.sub_lt (Nat.two_pow_pos (n - t)) Nat.one_pos⟩ := by
    intro Q
    rw [Finset.sum_comm]
    have hcoeff_sum : ∀ q : Fin B,
        (∑ b : Fin B, (novelBasisPoly v ((q : ℕ) * 2 ^ t)).eval (c_off b)) =
          if (q : ℕ) = B - 1 then 1 else 0 := by
      intro q
      have hrew_b : ∀ b : Fin B,
          (novelBasisPoly v ((q : ℕ) * 2 ^ t)).eval (c_off b) =
            (novelBasisPoly w_up (q : ℕ)).eval (y_up b) := by
        intro b
        rw [novelBasisPoly_mul_two_pow_comp v t (q : ℕ), eval_comp]
      simp_rw [hrew_b]
      rcases subspacePoly_ker_and_prod w_up hw_up_ind (le_refl (n - t)) with ⟨hρ_up, _, _, _⟩
      have hρ_q : ∀ j : ℕ, (q : ℕ).testBit j = true → subspaceEvalConst w_up j ≠ 0 := by
        intro j hbit
        have hjn : j < n - t := by
          by_contra hge
          have hfalse : (q : ℕ).testBit j = false :=
            Nat.testBit_lt_two_pow (lt_of_lt_of_le q.isLt
              (Nat.pow_le_pow_right (by omega) (by omega)))
          rw [hfalse] at hbit
          exact Bool.false_ne_true hbit
        exact hρ_up j hjn
      rcases novelBasisPoly_degree_and_monic w_up (q : ℕ) hρ_q with ⟨hdeg_q, hnat_q, _⟩
      have hdeg_lt : (novelBasisPoly w_up (q : ℕ)).degree < (B : WithBot ℕ) := by
        rw [hdeg_q]
        exact WithBot.coe_lt_coe.mpr q.isLt
      have hlag_top := lagrange_top_coeff_sum y_up hy_up_inj (novelBasisPoly w_up (q : ℕ)) hdeg_lt
      dsimp only at hlag_top
      rw [hnodal_up] at hlag_top
      have hderiv_up : ∀ b : Fin B,
          (subspacePoly w_up (n - t)).derivative.eval (y_up b) =
            subspaceDerivConst w_up (n - t) := by
        intro b
        rw [(subspacePoly_monic_additive_and_deriv w_up (n - t)).2.2.2.2.1, eval_C]
      simp_rw [hderiv_up, div_eq_mul_inv, ← Finset.sum_mul] at hlag_top
      have hκ_up_ne : subspaceDerivConst w_up (n - t) ≠ 0 :=
        Finset.prod_ne_zero_iff.mpr (fun j hj => hρ_up j (Finset.mem_range.mp hj))
      have hsum_val : (∑ b : Fin B, (novelBasisPoly w_up (q : ℕ)).eval (y_up b)) =
          (novelBasisPoly w_up (q : ℕ)).coeff (B - 1) * subspaceDerivConst w_up (n - t) := by
        have := congrArg (· * subspaceDerivConst w_up (n - t)) hlag_top
        rwa [mul_assoc, inv_mul_cancel₀ hκ_up_ne, mul_one] at this
      rw [hsum_val]
      by_cases hq_top : (q : ℕ) = B - 1
      · simp only [hq_top, ↓reduceIte]
        have hbits_top : ((Finset.range ((B - 1) + 1)).filter (fun j => (B - 1).testBit j)) =
            Finset.range (n - t) := by
          have hB1 : (B - 1) + 1 = B := Nat.sub_add_cancel (Nat.two_pow_pos (n - t))
          rw [hB1]
          ext j
          simp only [Finset.mem_filter, Finset.mem_range]
          constructor
          · rintro ⟨_, hbit⟩
            by_contra hge
            have hlt : B - 1 < 2 ^ j :=
              lt_of_lt_of_le (Nat.sub_lt (Nat.two_pow_pos (n - t)) Nat.one_pos)
                (Nat.pow_le_pow_right (by omega) (by omega))
            rw [Nat.testBit_lt_two_pow hlt] at hbit
            exact Bool.false_ne_true hbit
          · intro hjn
            refine ⟨lt_of_lt_of_le hjn (le_of_lt Nat.lt_two_pow_self), ?_⟩
            dsimp [B]
            rw [Nat.testBit_two_pow_sub_one]
            exact decide_eq_true hjn
        have hlc_top : (novelBasisPoly w_up (B - 1)).coeff (B - 1) =
            (subspaceDerivConst w_up (n - t))⁻¹ := by
          have hnat_top : (novelBasisPoly w_up (B - 1)).natDegree = B - 1 := by
            rw [← hq_top]; exact hnat_q
          have hlc_def : (novelBasisPoly w_up (B - 1)).coeff (B - 1) =
              (novelBasisPoly w_up (B - 1)).leadingCoeff := by
            rw [Polynomial.leadingCoeff, hnat_top]
          rw [hlc_def]
          dsimp [novelBasisPoly]
          rw [hbits_top, Polynomial.leadingCoeff_prod]
          have hinv_prod : (subspaceDerivConst w_up (n - t))⁻¹ =
              ∏ j ∈ Finset.range (n - t), (subspaceEvalConst w_up j)⁻¹ := by
            dsimp [subspaceDerivConst]
            rw [Finset.prod_inv_distrib]
          rw [hinv_prod]
          refine Finset.prod_congr rfl (fun j _ => ?_)
          rw [Polynomial.leadingCoeff_mul, Polynomial.leadingCoeff_C,
              (subspacePoly_monic_additive_and_deriv w_up j).1.leadingCoeff, mul_one]
        rw [hlc_top, inv_mul_cancel₀ hκ_up_ne]
      · simp only [hq_top, ↓reduceIte]
        have hq_lt : (q : ℕ) < B - 1 := by have := q.isLt; omega
        have hc0 : (novelBasisPoly w_up (q : ℕ)).coeff (B - 1) = 0 :=
          coeff_eq_zero_of_natDegree_lt (by rw [hnat_q]; exact hq_lt)
        rw [hc0, zero_mul]
    have hpull : ∀ q : Fin B,
        (∑ b : Fin B, C ((novelBasisPoly v ((q : ℕ) * 2 ^ t)).eval (c_off b)) * Q q) =
          C (∑ b : Fin B, (novelBasisPoly v ((q : ℕ) * 2 ^ t)).eval (c_off b)) * Q q := by
      intro q
      rw [map_sum, Finset.sum_mul]
    simp_rw [hpull, hcoeff_sum]
    let q_top : Fin B := ⟨B - 1, Nat.sub_lt (Nat.two_pow_pos (n - t)) Nat.one_pos⟩
    have hite_q : ∀ q : Fin B,
        C (if (q : ℕ) = B - 1 then (1 : F) else 0) * Q q =
          if q = q_top then Q q_top else 0 := by
      intro q
      by_cases hq : q = q_top
      · subst hq; simp [q_top]
      · have hval : (q : ℕ) ≠ B - 1 := fun hv => hq (Fin.ext hv)
        simp [hq, hval]
    simp_rw [hite_q]
    simp [q_top]
  refine ⟨⟨hPart1_const, hPart1_sum⟩, ?_⟩
  intro D_res E_set hE_sub hD_surv hdeg_DL
  let Λ : Polynomial F := ∏ e ∈ E_set, (X - C e)
  have hshift_inj : Function.Injective (fun z : F => z + γ) :=
    fun _ _ h => add_right_cancel h
  have hW_eq_map : W = S_n.map ⟨fun z => z + γ, hshift_inj⟩ := by
    ext x
    simp only [hW, Finset.mem_map, Function.Embedding.coeFn_mk]
    constructor
    · intro hx
      have hmem : x + γ ∈ (S_n : Set F) := by rw [hSn_set]; exact hx
      exact ⟨x + γ, hmem, by rw [add_assoc, hadd_self, add_zero]⟩
    · rintro ⟨z, hz, rfl⟩
      have hz' : z ∈ subspaceSpan v n := by
        have : z ∈ (S_n : Set F) := hz
        rwa [hSn_set] at this
      rwa [add_assoc, hadd_self, add_zero]
  have hB₀_eq_map : B₀ = S_t.map ⟨fun z => z + γ, hshift_inj⟩ := by
    ext x
    simp only [hB₀, Finset.mem_map, Function.Embedding.coeFn_mk]
    constructor
    · intro hx
      have hmem : x + γ ∈ (S_t : Set F) := by rw [hSt_set]; exact hx
      exact ⟨x + γ, hmem, by rw [add_assoc, hadd_self, add_zero]⟩
    · rintro ⟨z, hz, rfl⟩
      have hz' : z ∈ subspaceSpan v t := by
        have : z ∈ (S_t : Set F) := hz
        rwa [hSt_set] at this
      rwa [add_assoc, hadd_self, add_zero]
  have hB₀_sub_W : B₀ ⊆ W := fun x hx =>
    (hW x).mpr (Submodule.span_mono (Set.image_mono (Set.Iio_subset_Iio htn)) ((hB₀ x).mp hx))
  have hpoly_sub_add : ∀ p q : Polynomial F, p - q = p + q := fun p q => by
    ext k; simp [hsub_eq_add]
  have hshift_factor : ∀ z : F, X - C (z + γ) = (X + C γ) - C z := by
    intro z
    rw [C_add, hpoly_sub_add, hpoly_sub_add]
    ring
  have hW_prod : (∏ w ∈ W, (X - C w)) = (subspacePoly v n).comp (X + C γ) := by
    rw [hsn_prod, hW_eq_map, Finset.prod_map, poly_finset_prod_comp]
    refine Finset.prod_congr rfl (fun z _ => ?_)
    simp only [Function.Embedding.coeFn_mk, sub_comp, X_comp, C_comp]
    exact hshift_factor z
  have hB₀_prod : (∏ b ∈ B₀, (X - C b)) = (subspacePoly v t).comp (X + C γ) := by
    rw [hst_prod, hB₀_eq_map, Finset.prod_map, poly_finset_prod_comp]
    refine Finset.prod_congr rfl (fun z _ => ?_)
    simp only [Function.Embedding.coeFn_mk, sub_comp, X_comp, C_comp]
    exact hshift_factor z
  let U_poly : Polynomial F := ∏ w ∈ W \ B₀, (X - C w)
  have hU_mon : U_poly.Monic := monic_prod_of_monic _ _ (fun w _ => monic_X_sub_C w)
  have hU_mul_st : U_poly * (subspacePoly v t).comp (X + C γ) =
      (subspacePoly v n).comp (X + C γ) := by
    rw [← hB₀_prod, ← hW_prod]
    exact Finset.prod_sdiff hB₀_sub_W
  have hDL_vanish : ∀ w ∈ W \ B₀, (D_res * Λ).eval w = 0 := by
    intro w hw
    rw [eval_mul]
    by_cases hwE : w ∈ E_set
    · have hΛ0 : Λ.eval w = 0 := by
        dsimp [Λ]
        rw [eval_prod]
        exact Finset.prod_eq_zero hwE (by simp)
      rw [hΛ0, mul_zero]
    · rw [hD_surv w hw hwE, zero_mul]
  rcases prod_X_sub_C_dvd_of_eval_zero (W \ B₀) (D_res * Λ) hDL_vanish with ⟨Q, hDL_eq⟩
  have hQ_deg : Q.degree < (B₀.card : WithBot ℕ) := by
    by_cases hQ0 : Q = 0
    · subst hQ0
      rw [degree_zero]
      exact WithBot.bot_lt_coe _
    · have hU_deg : U_poly.degree = ((W.card - B₀.card : ℕ) : WithBot ℕ) := by
        rw [degree_eq_natDegree hU_mon.ne_zero]
        dsimp [U_poly]
        rw [natDegree_prod_of_monic _ _ (fun w _ => monic_X_sub_C w)]
        simp [Finset.card_sdiff, Finset.inter_eq_left.mpr hB₀_sub_W]
      have hB_le_W : B₀.card ≤ W.card := Finset.card_le_card hB₀_sub_W
      have hdeg_DL' : (D_res * Λ).degree < (W.card : WithBot ℕ) := hdeg_DL
      rw [hDL_eq, degree_mul, hU_deg, degree_eq_natDegree hQ0] at hdeg_DL'
      rw [degree_eq_natDegree hQ0]
      have hcast : (((W.card - B₀.card + Q.natDegree : ℕ) : WithBot ℕ)) < (W.card : WithBot ℕ) := by
        simpa only [Nat.cast_add] using hdeg_DL'
      have hnat : (W.card - B₀.card) + Q.natDegree < W.card := WithBot.coe_lt_coe.mp hcast
      have hQ_lt : Q.natDegree < B₀.card :=
        Nat.lt_of_add_lt_add_left (n := W.card - B₀.card)
          (by rwa [Nat.sub_add_cancel hB_le_W])
      exact WithBot.coe_lt_coe.mpr hQ_lt
  have hU_st_deriv :
      U_poly.derivative * (subspacePoly v t).comp (X + C γ) +
        U_poly * C (subspaceDerivConst v t) =
      C (subspaceDerivConst v n) := by
    have hd := congrArg Polynomial.derivative hU_mul_st
    have hcomp_d : ∀ m : ℕ, ((subspacePoly v m).comp (X + C γ)).derivative =
        C (subspaceDerivConst v m) := by
      intro m
      rw [derivative_comp, (subspacePoly_monic_additive_and_deriv v m).2.2.2.2.1,
          C_comp, derivative_add, derivative_X, derivative_C, add_zero]
      simp
    rw [derivative_mul, hcomp_d t, hcomp_d n] at hd
    exact hd
  have hU_eval_B₀ : ∀ y ∈ B₀, U_poly.eval y =
      subspaceDerivConst v n / subspaceDerivConst v t := by
    intro y hy
    have hst_y : ((subspacePoly v t).comp (X + C γ)).eval y = 0 := by
      rw [eval_comp, eval_add, eval_X, eval_C]
      exact (hker_t _).mpr ((hB₀ y).mp hy)
    have hdy := congrArg (Polynomial.eval y) hU_st_deriv
    simp only [eval_add, eval_mul, eval_C, hst_y, mul_zero, zero_add] at hdy
    exact eq_div_of_mul_eq hκt_ne hdy
  let Z₀ : Polynomial F := C (subspaceDerivConst v n / subspaceDerivConst v t) * Q
  have hZ₀_deg : Z₀.degree < (B₀.card : WithBot ℕ) :=
    lt_of_le_of_lt (degree_mul_le _ _) (by
      calc (C (subspaceDerivConst v n / subspaceDerivConst v t)).degree + Q.degree
          ≤ 0 + Q.degree := add_le_add degree_C_le (le_refl _)
        _ = Q.degree := zero_add _
        _ < (B₀.card : WithBot ℕ) := hQ_deg)
  have hZ₀_eval : ∀ y ∈ B₀, Z₀.eval y = D_res.eval y * Λ.eval y := by
    intro y hy
    have hev := congrArg (Polynomial.eval y) hDL_eq
    rw [eval_mul, eval_mul, hU_eval_B₀ y hy] at hev
    dsimp [Z₀]
    rw [eval_mul, eval_C, ← hev]
  have hΛ_deriv_ne : ∀ ω_i ∈ E_set, Λ.derivative.eval ω_i ≠ 0 := by
    intro ω_i hω
    have hsplit : Λ = (X - C ω_i) * ∏ e ∈ E_set.erase ω_i, (X - C e) :=
      (Finset.mul_prod_erase E_set (fun e => X - C e) hω).symm
    rw [hsplit, derivative_mul, derivative_sub, derivative_X, derivative_C, sub_zero, one_mul,
        eval_add, eval_mul, eval_sub, eval_X, eval_C, sub_self, zero_mul, add_zero, eval_prod]
    refine Finset.prod_ne_zero_iff.mpr (fun e he => ?_)
    simp only [eval_sub, eval_X, eval_C]
    exact sub_ne_zero.mpr (Ne.symm (Finset.ne_of_mem_erase he))
  have hΛ_eval_zero : ∀ ω_i ∈ E_set, Λ.eval ω_i = 0 := by
    intro ω_i hω
    dsimp [Λ]
    rw [eval_prod]
    exact Finset.prod_eq_zero hω (by simp)
  have hMaster : C (subspaceDerivConst v n) * (D_res * Λ) =
      C (subspaceDerivConst v t) * (U_poly * Z₀) := by
    dsimp [Z₀]
    rw [hDL_eq]
    have hC_eq : C (subspaceDerivConst v t) *
        C (subspaceDerivConst v n / subspaceDerivConst v t) =
        C (subspaceDerivConst v n) := by
      rw [← C_mul, mul_div_cancel₀ _ hκt_ne]
    calc C (subspaceDerivConst v n) * (U_poly * Q)
        = (C (subspaceDerivConst v t) *
            C (subspaceDerivConst v n / subspaceDerivConst v t)) * (U_poly * Q) := by rw [hC_eq]
      _ = C (subspaceDerivConst v t) *
            (U_poly * (C (subspaceDerivConst v n / subspaceDerivConst v t) * Q)) := by ring
  have hBulk : ∀ ω_i ∈ E_set \ B₀,
      (subspacePoly v t).eval (ω_i + γ) ≠ 0 ∧
      Λ.derivative.eval ω_i ≠ 0 ∧
      D_res.eval ω_i =
        (subspaceDerivConst v t / (subspacePoly v t).eval (ω_i + γ)) *
          (Z₀.eval ω_i / Λ.derivative.eval ω_i) := by
    intro ω_i hω
    rcases Finset.mem_sdiff.mp hω with ⟨hωE, hω_not_B₀⟩
    have hωW : ω_i ∈ W := hE_sub hωE
    have hst_ne : (subspacePoly v t).eval (ω_i + γ) ≠ 0 := by
      intro h0
      exact hω_not_B₀ ((hB₀ ω_i).mpr ((hker_t _).mp h0))
    have hΛd_ne : Λ.derivative.eval ω_i ≠ 0 := hΛ_deriv_ne ω_i hωE
    have hU_zero : U_poly.eval ω_i = 0 := by
      dsimp [U_poly]
      rw [eval_prod]
      exact Finset.prod_eq_zero (Finset.mem_sdiff.mpr ⟨hωW, hω_not_B₀⟩) (by simp)
    have hUd_val : U_poly.derivative.eval ω_i * (subspacePoly v t).eval (ω_i + γ) =
        subspaceDerivConst v n := by
      have hdy := congrArg (Polynomial.eval ω_i) hU_st_deriv
      simp only [eval_add, eval_mul, eval_comp, eval_X, eval_C, hU_zero, zero_mul, add_zero] at hdy
      exact hdy
    have hm_d := congrArg (fun p => p.derivative.eval ω_i) hMaster
    simp only [derivative_mul, derivative_C, zero_mul, zero_add, eval_mul, eval_add, eval_C,
      hΛ_eval_zero ω_i hωE, hU_zero, mul_zero, add_zero] at hm_d
    refine ⟨hst_ne, hΛd_ne, ?_⟩
    have hUd_eq : U_poly.derivative.eval ω_i =
        subspaceDerivConst v n / (subspacePoly v t).eval (ω_i + γ) :=
      eq_div_of_mul_eq hst_ne hUd_val
    rw [hUd_eq] at hm_d
    field_simp [hκn_ne, hst_ne, hΛd_ne] at hm_d ⊢
    linear_combination hm_d
  have hBlock0 : ∀ ω_i ∈ E_set ∩ B₀,
      Λ.derivative.eval ω_i ≠ 0 ∧
      D_res.eval ω_i = Z₀.derivative.eval ω_i / Λ.derivative.eval ω_i := by
    intro ω_i hω
    rcases Finset.mem_inter.mp hω with ⟨hωE, hωB₀⟩
    have hΛd_ne : Λ.derivative.eval ω_i ≠ 0 := hΛ_deriv_ne ω_i hωE
    have hZ₀_zero : Z₀.eval ω_i = 0 := by
      rw [hZ₀_eval ω_i hωB₀, hΛ_eval_zero ω_i hωE, mul_zero]
    have hm_d := congrArg (fun p => p.derivative.eval ω_i) hMaster
    simp only [derivative_mul, derivative_C, zero_mul, zero_add, eval_mul, eval_add, eval_C,
      hΛ_eval_zero ω_i hωE, hZ₀_zero, mul_zero,
      hU_eval_B₀ ω_i hωB₀] at hm_d
    refine ⟨hΛd_ne, ?_⟩
    field_simp [hκn_ne, hκt_ne, hΛd_ne] at hm_d ⊢
    linear_combination hm_d
  refine ⟨Z₀, ⟨hZ₀_deg, hZ₀_eval, hBulk, hBlock0⟩, ?_⟩
  rintro Z₁ ⟨hZ₁_deg, hZ₁_eval, _, _⟩
  by_contra hne
  have hdiff_ne : Z₁ - Z₀ ≠ 0 := sub_ne_zero.mpr hne
  have hroots : ∀ y ∈ B₀, (Z₁ - Z₀).eval y = 0 := by
    intro y hy
    rw [eval_sub, hZ₁_eval y hy, hZ₀_eval y hy, sub_self]
  have hdvd := prod_X_sub_C_dvd_of_eval_zero B₀ (Z₁ - Z₀) hroots
  have hdeg_P : (∏ y ∈ B₀, (X - C y)).natDegree = B₀.card := by
    rw [natDegree_prod_of_monic _ _ (fun y _ => monic_X_sub_C y)]
    simp
  have hle : B₀.card ≤ (Z₁ - Z₀).natDegree := by
    rw [← hdeg_P]
    exact Polynomial.natDegree_le_of_dvd hdvd hdiff_ne
  have hlt_deg : (Z₁ - Z₀).degree < (B₀.card : WithBot ℕ) :=
    lt_of_le_of_lt (degree_sub_le Z₁ Z₀) (max_lt hZ₁_deg hZ₀_deg)
  have hlt_nat : (Z₁ - Z₀).natDegree < B₀.card :=
    (natDegree_lt_iff_degree_lt hdiff_ne).mpr hlt_deg
  omega

end TowerLchShardEc
