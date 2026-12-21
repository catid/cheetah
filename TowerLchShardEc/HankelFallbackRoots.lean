module

public import TowerLchShardEc.CauchySchechter
public import TowerLchShardEc.TowerPhiLch
import Mathlib.Algebra.Polynomial.FieldDivision

@[expose] public section

namespace TowerLchShardEc

open Polynomial
open scoped Matrix

/-! ## Theorem D1: Narrow-Prefix Annihilated Power-Sum Moments & Multi-Column Stacked Hankel -/

/-- **Narrow-Prefix Annihilated Power-Sum Moments & Multi-Column Stacked Vandermonde–Hankel
Uniqueness (`Proposition 6.2 in Ch. 7 §6.2 & Ch. 7b §1`, `shard_ec_solvers.cpp`):**
Over any characteristic-2 field `F`:
1. **Cauchy-to-Vandermonde Prefix Moment Extraction:** Given $m$ pairwise-distinct prefix parity
   points $b : \mathrm{Fin}\,m \to F$ disjoint from data points $x : \mathrm{Fin}\,K \to F$,
   nonzero row weights $R_{\mathrm{wt}} : \mathrm{Fin}\,m \to F$, $Q(X) = \prod_i (X - b_i)$,
   $w_i = (R_{\mathrm{wt}}(i)\,Q'(b_i))^{-1}$, and prefix syndrome rows
   $z_i = \sum_d \frac{R_{\mathrm{wt}}(i) C_{\mathrm{wt}}(d)}{b_i + x_d} E_D(d) + E_P(i)$, every
   $d$ and $j < m$ satisfy $Q(x_d) \ne 0$, $\sum_i \frac{b_i^j}{Q'(b_i)(b_i + x_d)} =
   \frac{x_d^j}{Q(x_d)}$, and $M_j := \sum_i w_i b_i^j z_i = \sum_d \frac{C_{\mathrm{wt}}(d)
   E_D(d)}{Q(x_d)} x_d^j + \sum_i w_i E_P(i) b_i^j$;
2. **Known-Data-Erasure Convolution Annihilation:** For injective $x$ and any known data erasure
   set $I_{\mathrm{er}} \subseteq \mathrm{Fin}\,K$ with $A(X) = \prod_{d \in I_{\mathrm{er}}}(X -
   x_d)$, every $t$ with $t + |I_{\mathrm{er}}| < m$ satisfies $\sum_{a=0}^{|I_{\mathrm{er}}|} A_a
   M_{t + a} = \sum_{d \notin I_{\mathrm{er}}} A(x_d) \frac{C_{\mathrm{wt}}(d) E_D(d)}{Q(x_d)}
   x_d^t + \sum_i A(b_i) w_i E_P(i) b_i^t$, with $A(x_d) \ne 0$ for all $d \notin I_{\mathrm{er}}$
   and $A(b_i) \ne 0$ for all $i$;
3. **Stacked Multi-Column Hankel Degree-Minimality & Uniqueness:** For $u \le h$ pairwise-distinct
   active roots $\xi : \mathrm{Fin}\,u \to F$ and column amplitudes $c : \mathrm{Fin}\,\mathrm{cols}
   \to \mathrm{Fin}\,u \to F$ spanning every active slot ($\forall s,\; \exists \mathrm{col},\;
   c_{\mathrm{col}, s} \ne 0$) with moments $T_{\mathrm{col}}(j) = \sum_s c_{\mathrm{col}, s}
   \xi_s^j$, no degree-$L < u$ candidate satisfies all $t + L < 2h$ stacked Hankel equations, and
   $\Lambda_{\mathrm{true}}(X) = \prod_s (X - \xi_s)$ is the unique monic degree-$u$ polynomial
   solving all $t + u < 2h$ stacked Hankel equations. -/
theorem narrow_prefix_annihilated_moments_and_hankel
    {F : Type*} [Field F] [CharP F 2] :
    (∀ {m K : ℕ} (b : Fin m → F) (x : Fin K → F)
        (R_wt : Fin m → F) (C_wt E_D : Fin K → F) (E_P : Fin m → F),
      Function.Injective b →
      (∀ (i : Fin m) (d : Fin K), b i ≠ x d) →
      (∀ i : Fin m, R_wt i ≠ 0) →
      let Q : Polynomial F := ∏ i : Fin m, (X - C (b i))
      let w : Fin m → F := fun i => (R_wt i * Q.derivative.eval (b i))⁻¹
      let z : Fin m → F :=
        fun i => (∑ d : Fin K, (R_wt i * C_wt d / (b i + x d)) * E_D d) + E_P i
      let M : ℕ → F := fun j => ∑ i : Fin m, w i * (b i) ^ j * z i
      (∀ d : Fin K, Q.eval (x d) ≠ 0) ∧
      (∀ (d : Fin K) (j : ℕ), j < m →
        (∑ i : Fin m, (b i) ^ j / (Q.derivative.eval (b i) * (b i + x d))) =
          (x d) ^ j / Q.eval (x d)) ∧
      (∀ j : ℕ, j < m →
        M j = (∑ d : Fin K, (C_wt d * E_D d / Q.eval (x d)) * (x d) ^ j) +
          ∑ i : Fin m, (w i * E_P i) * (b i) ^ j) ∧
      (Function.Injective x →
        ∀ (I_er : Finset (Fin K)),
          let A : Polynomial F := ∏ d ∈ I_er, (X - C (x d))
          (∀ d : Fin K, d ∉ I_er → A.eval (x d) ≠ 0) ∧
          (∀ i : Fin m, A.eval (b i) ≠ 0) ∧
          (∀ t : ℕ, t + I_er.card < m →
            (∑ a ∈ Finset.range (I_er.card + 1), A.coeff a * M (t + a)) =
              (∑ d ∈ Finset.univ \ I_er,
                (A.eval (x d) * (C_wt d * E_D d / Q.eval (x d))) * (x d) ^ t) +
              ∑ i : Fin m, (A.eval (b i) * (w i * E_P i)) * (b i) ^ t))) ∧
    (∀ {h u cols : ℕ} (ξ : Fin u → F) (c : Fin cols → Fin u → F),
      u ≤ h →
      Function.Injective ξ →
      (∀ s : Fin u, ∃ col : Fin cols, c col s ≠ 0) →
      let T_col : Fin cols → ℕ → F := fun col j => ∑ s : Fin u, c col s * (ξ s) ^ j
      let Λ_true : Polynomial F := ∏ s : Fin u, (X - C (ξ s))
      (∀ (L : ℕ), L < u → ∀ (lam : Fin L → F),
        ∃ (col : Fin cols) (t : ℕ),
          t + L < 2 * h ∧
          T_col col (t + L) + (∑ j : Fin L, lam j * T_col col (t + j.1)) ≠ 0) ∧
      (∀ P : Polynomial F, P.Monic → P.natDegree = u →
        ((∀ (col : Fin cols) (t : ℕ), t + u < 2 * h →
          T_col col (t + u) + (∑ j : Fin u, P.coeff j.1 * T_col col (t + j.1)) = 0) ↔
          P = Λ_true))) := by
  have hadd_F : ∀ z : F, z + z = 0 := add_self_eq_zero_char2
  have hsub_F : ∀ z w : F, z - w = z + w := sub_eq_add_char2
  constructor
  · intro m K b x R_wt C_wt E_D E_P hb_inj hbx_disj hR_ne Q w z M
    have hQ_ne : ∀ d : Fin K, Q.eval (x d) ≠ 0 := by
      intro d
      dsimp [Q]
      rw [eval_prod]
      refine Finset.prod_ne_zero_iff.mpr (fun i _ => ?_)
      simp only [eval_sub, eval_X, eval_C]
      exact sub_ne_zero.mpr (fun heq => hbx_disj i d heq.symm)
    have hQd_ne : ∀ i : Fin m, Q.derivative.eval (b i) ≠ 0 := by
      intro i
      rcases nodal_deriv_eq_prod_erase_and_ne_zero b hb_inj i with ⟨hd, hne⟩
      dsimp [Q]
      rw [hd]
      exact hne
    have hpf : ∀ (d : Fin K) (j : ℕ), j < m →
        (∑ i : Fin m, (b i) ^ j / (Q.derivative.eval (b i) * (b i + x d))) =
          (x d) ^ j / Q.eval (x d) := by
      intro d j hj_lt
      have hdeg_Xj : (X ^ j : Polynomial F).degree < (m : WithBot ℕ) :=
        lt_of_le_of_lt (degree_X_pow_le j) (WithBot.coe_lt_coe.mpr hj_lt)
      have hxd_ne : ∀ i : Fin m, x d ≠ b i := fun i h => hbx_disj i d h.symm
      have hlag := lagrange_eval_outside b hb_inj (X ^ j) hdeg_Xj (x d) hxd_ne
      dsimp only at hlag
      change (X ^ j : Polynomial F).eval (x d) =
        Q.eval (x d) * ∑ i : Fin m, (X ^ j : Polynomial F).eval (b i) /
          (Q.derivative.eval (b i) * (x d - b i)) at hlag
      simp only [eval_pow, eval_X] at hlag
      have hrew : ∀ i : Fin m, x d - b i = b i + x d := fun i => by
        rw [hsub_F, add_comm]
      simp_rw [hrew] at hlag
      have hQd0 := hQ_ne d
      rw [hlag, mul_div_cancel_left₀ _ hQd0]
    have hMj : ∀ j : ℕ, j < m →
        M j = (∑ d : Fin K, (C_wt d * E_D d / Q.eval (x d)) * (x d) ^ j) +
          ∑ i : Fin m, (w i * E_P i) * (b i) ^ j := by
      intro j hj_lt
      dsimp [M, z]
      have hsplit : ∀ i : Fin m,
          w i * (b i) ^ j * ((∑ d : Fin K, (R_wt i * C_wt d / (b i + x d)) * E_D d) + E_P i) =
            (∑ d : Fin K, (C_wt d * E_D d) *
              ((b i) ^ j / (Q.derivative.eval (b i) * (b i + x d)))) +
            (w i * E_P i) * (b i) ^ j := by
        intro i
        rw [mul_add, Finset.mul_sum]
        congr 1
        · refine Finset.sum_congr rfl (fun d _ => ?_)
          dsimp [w]
          have hRi := hR_ne i
          have hQdi := hQd_ne i
          have hbxd : b i + x d ≠ 0 := by
            rw [← hsub_F]
            exact sub_ne_zero.mpr (hbx_disj i d)
          field_simp [hRi, hQdi, hbxd]
        · ring
      simp_rw [hsplit]
      rw [Finset.sum_add_distrib, Finset.sum_comm]
      congr 1
      refine Finset.sum_congr rfl (fun d _ => ?_)
      rw [← Finset.mul_sum, hpf d j hj_lt]
      ring
    refine ⟨hQ_ne, hpf, hMj, ?_⟩
    intro hx_inj I_er A
    classical
    have hA_mon : A.Monic := monic_prod_of_monic _ _ (fun d _ => monic_X_sub_C (x d))
    have hA_nat : A.natDegree = I_er.card := by
      dsimp [A]
      rw [natDegree_prod_of_monic _ _ (fun d _ => monic_X_sub_C (x d))]
      simp
    have hA_xd_ne : ∀ d : Fin K, d ∉ I_er → A.eval (x d) ≠ 0 := by
      intro d hd_not
      dsimp [A]
      rw [eval_prod]
      refine Finset.prod_ne_zero_iff.mpr (fun s hs => ?_)
      simp only [eval_sub, eval_X, eval_C]
      exact sub_ne_zero.mpr (fun heq => hd_not ((hx_inj heq) ▸ hs))
    have hA_xd_zero : ∀ d ∈ I_er, A.eval (x d) = 0 := by
      intro d hd_in
      dsimp [A]
      rw [eval_prod]
      exact Finset.prod_eq_zero hd_in (by simp)
    have hA_bi_ne : ∀ i : Fin m, A.eval (b i) ≠ 0 := by
      intro i
      dsimp [A]
      rw [eval_prod]
      refine Finset.prod_ne_zero_iff.mpr (fun d _ => ?_)
      simp only [eval_sub, eval_X, eval_C]
      exact sub_ne_zero.mpr (hbx_disj i d)
    have hconv_pow : ∀ (ξ : F) (t : ℕ),
        (∑ a ∈ Finset.range (I_er.card + 1), A.coeff a * ξ ^ (t + a)) = A.eval ξ * ξ ^ t := by
      intro ξ t
      have hpow : ∀ a ∈ Finset.range (I_er.card + 1),
          A.coeff a * ξ ^ (t + a) = (A.coeff a * ξ ^ a) * ξ ^ t := by
        intro a _
        rw [pow_add]
        ring
      rw [Finset.sum_congr rfl hpow, ← Finset.sum_mul, ← hA_nat,
          ← Polynomial.eval_eq_sum_range]
    refine ⟨hA_xd_ne, hA_bi_ne, ?_⟩
    intro t ht_lt
    have hM_sub : ∀ a ∈ Finset.range (I_er.card + 1),
        A.coeff a * M (t + a) =
          (∑ d : Fin K, (C_wt d * E_D d / Q.eval (x d)) * (A.coeff a * (x d) ^ (t + a))) +
          ∑ i : Fin m, (w i * E_P i) * (A.coeff a * (b i) ^ (t + a)) := by
      intro a ha
      have ha_lt : a < I_er.card + 1 := Finset.mem_range.mp ha
      have hta_lt : t + a < m := by omega
      rw [hMj (t + a) hta_lt, mul_add, Finset.mul_sum, Finset.mul_sum]
      congr 1
      · refine Finset.sum_congr rfl (fun d _ => by ring)
      · refine Finset.sum_congr rfl (fun i _ => by ring)
    rw [Finset.sum_congr rfl hM_sub, Finset.sum_add_distrib]
    congr 1
    · rw [Finset.sum_comm]
      have hd_term : ∀ d : Fin K,
          (∑ a ∈ Finset.range (I_er.card + 1),
            (C_wt d * E_D d / Q.eval (x d)) * (A.coeff a * (x d) ^ (t + a))) =
            (A.eval (x d) * (C_wt d * E_D d / Q.eval (x d))) * (x d) ^ t := by
        intro d
        rw [← Finset.mul_sum, hconv_pow (x d) t]
        ring
      simp_rw [hd_term]
      have hsub_u : I_er ⊆ Finset.univ := Finset.subset_univ I_er
      rw [← Finset.sum_sdiff hsub_u]
      have hzero_er : (∑ d ∈ I_er,
          (A.eval (x d) * (C_wt d * E_D d / Q.eval (x d))) * (x d) ^ t) = 0 := by
        refine Finset.sum_eq_zero (fun d hd => ?_)
        rw [hA_xd_zero d hd, zero_mul, zero_mul]
      rw [hzero_er, add_zero]
    · rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [← Finset.mul_sum, hconv_pow (b i) t]
      ring
  · intro h u cols ξ c hu_le hξ_inj hspan T_col Λ_true
    classical
    -- Shared core lemma: if monic P of natDegree L ≤ u satisfies all t + L < 2h equations,
    -- then P.eval (ξ r) = 0 for every r : Fin u.
    have hvanish_of_hankel : ∀ (L : ℕ) (hLu : L ≤ u) (P : Polynomial F),
        P.Monic → P.natDegree = L →
        (∀ (col : Fin cols) (t : ℕ), t + L < 2 * h →
          T_col col (t + L) + (∑ j : Fin L, P.coeff j.1 * T_col col (t + j.1)) = 0) →
        ∀ r : Fin u, P.eval (ξ r) = 0 := by
      intro L hLu P hP_mon hP_nat hsol r
      have hP_eval_split : ∀ z : F,
          P.eval z = z ^ L + ∑ j : Fin L, P.coeff j.1 * z ^ j.1 := by
        intro z
        rw [Polynomial.eval_eq_sum_range, hP_nat, Finset.sum_range_succ, add_comm]
        congr 1
        · have hlc : P.coeff L = 1 := by
            rw [← hP_nat]
            exact hP_mon.leadingCoeff
          rw [hlc, one_mul]
        · rw [← Fin.sum_univ_eq_sum_range (fun k => P.coeff k * z ^ k) L]
      have hmom_zero : ∀ (col : Fin cols) (t : ℕ), t < u →
          (∑ s : Fin u, (c col s * P.eval (ξ s)) * (ξ s) ^ t) = 0 := by
        intro col t ht_u
        have htL : t + L < 2 * h := by omega
        have hs0 := hsol col t htL
        have hident : T_col col (t + L) + (∑ j : Fin L, P.coeff j.1 * T_col col (t + j.1)) =
            ∑ s : Fin u, (c col s * P.eval (ξ s)) * (ξ s) ^ t := by
          dsimp [T_col]
          have h1 : (∑ j : Fin L, P.coeff j.1 * ∑ s : Fin u, c col s * (ξ s) ^ (t + j.1)) =
              ∑ s : Fin u, ∑ j : Fin L, P.coeff j.1 * (c col s * (ξ s) ^ (t + j.1)) := by
            simp_rw [Finset.mul_sum]
            exact Finset.sum_comm
          rw [h1, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl (fun s _ => ?_)
          rw [hP_eval_split (ξ s)]
          have h2 : (∑ j : Fin L, P.coeff j.1 * (c col s * (ξ s) ^ (t + j.1))) =
              c col s * (∑ j : Fin L, P.coeff j.1 * (ξ s) ^ j.1) * (ξ s) ^ t := by
            rw [Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl (fun j _ => ?_)
            rw [pow_add]
            ring
          rw [h2, pow_add]
          ring
        rw [← hident]
        exact hs0
      have hpoly_zero : ∀ (col : Fin cols) (q : Polynomial F), q.natDegree < u →
          (∑ s : Fin u, (c col s * P.eval (ξ s)) * q.eval (ξ s)) = 0 := by
        intro col q hq_lt
        have hq_exp : ∀ s : Fin u,
            q.eval (ξ s) = ∑ t ∈ Finset.range (q.natDegree + 1), q.coeff t * (ξ s) ^ t :=
          fun s => Polynomial.eval_eq_sum_range (p := q) (ξ s)
        simp_rw [hq_exp, Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_eq_zero (fun t ht => ?_)
        have ht_u : t < u := by
          have := Finset.mem_range.mp ht
          omega
        have hpull : (∑ s : Fin u, (c col s * P.eval (ξ s)) * (q.coeff t * (ξ s) ^ t)) =
            q.coeff t * ∑ s : Fin u, (c col s * P.eval (ξ s)) * (ξ s) ^ t := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl (fun s _ => by ring)
        rw [hpull, hmom_zero col t ht_u, mul_zero]
      have hu_pos : 0 < u := Nat.pos_of_ne_zero (fun h0 => by subst h0; exact Fin.elim0 r)
      let Q_r : Polynomial F := ∏ s ∈ Finset.univ.erase r, (X - C (ξ s))
      have hQr_nat : Q_r.natDegree < u := by
        have hQr_eq : Q_r.natDegree = u - 1 := by
          dsimp [Q_r]
          rw [natDegree_prod_of_monic _ _ (fun s _ => monic_X_sub_C (ξ s))]
          simp
        rw [hQr_eq]
        omega
      rcases nodal_deriv_eq_prod_erase_and_ne_zero ξ hξ_inj r with ⟨_, hQr_ne⟩
      rcases hspan r with ⟨col₀, hcol₀_ne⟩
      have hz := hpoly_zero col₀ Q_r hQr_nat
      have hterm : ∀ s : Fin u,
          (c col₀ s * P.eval (ξ s)) * Q_r.eval (ξ s) =
            if s = r then (c col₀ r * P.eval (ξ r)) * Q_r.eval (ξ r) else 0 := by
        intro s
        by_cases hsr : s = r
        · subst hsr; simp
        · simp only [hsr, ↓reduceIte]
          have h0 : Q_r.eval (ξ s) = 0 := by
            dsimp [Q_r]
            rw [eval_prod]
            exact Finset.prod_eq_zero
              (Finset.mem_erase.mpr ⟨hsr, Finset.mem_univ s⟩) (by simp)
          rw [h0, mul_zero]
      rw [Finset.sum_congr rfl (fun s _ => hterm s)] at hz
      simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte] at hz
      rcases mul_eq_zero.mp hz with hcp0 | hq0
      · rcases mul_eq_zero.mp hcp0 with hc0 | hp0
        · exact False.elim (hcol₀_ne hc0)
        · exact hp0
      · exact False.elim (hQr_ne hq0)
    have hΛ_mon : Λ_true.Monic := monic_prod_of_monic _ _ (fun s _ => monic_X_sub_C (ξ s))
    have hΛ_nat : Λ_true.natDegree = u := by
      dsimp [Λ_true]
      rw [natDegree_prod_of_monic _ _ (fun s _ => monic_X_sub_C (ξ s))]
      simp
    constructor
    · intro L hLu lam
      by_contra hno
      have hall : ∀ (col : Fin cols) (t : ℕ), t + L < 2 * h →
          T_col col (t + L) + (∑ j : Fin L, lam j * T_col col (t + j.1)) = 0 := by
        intro col t ht
        by_contra hne
        exact hno ⟨col, t, ht, hne⟩
      let R_low : Polynomial F := ∑ j : Fin L, C (lam j) * X ^ j.1
      let P_cand : Polynomial F := X ^ L + R_low
      have hR_deg : R_low.degree < (L : WithBot ℕ) := by
        have hsum_lt : ∀ S : Finset (Fin L),
            (∑ j ∈ S, C (lam j) * X ^ j.1).degree < (L : WithBot ℕ) := by
          intro S
          refine Finset.induction_on S (by simp) ?_
          intro j s hjs ih
          rw [Finset.sum_insert hjs]
          refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ ih)
          calc (C (lam j) * X ^ j.1).degree
              ≤ (C (lam j)).degree + (X ^ j.1 : Polynomial F).degree := degree_mul_le _ _
            _ ≤ 0 + (j.1 : WithBot ℕ) := add_le_add degree_C_le (degree_X_pow_le j.1)
            _ = (j.1 : WithBot ℕ) := zero_add _
            _ < (L : WithBot ℕ) := WithBot.coe_lt_coe.mpr j.isLt
        exact hsum_lt Finset.univ
      have hP_mon : P_cand.Monic := monic_X_pow_add hR_deg
      have hP_nat : P_cand.natDegree = L := by
        have hdeg_eq : P_cand.degree = (L : WithBot ℕ) := by
          dsimp [P_cand]
          rw [degree_add_eq_left_of_degree_lt (by rw [degree_X_pow]; exact hR_deg), degree_X_pow]
        rw [degree_eq_natDegree hP_mon.ne_zero] at hdeg_eq
        exact WithBot.coe_inj.mp hdeg_eq
      have hP_coeff : ∀ j : Fin L, P_cand.coeff j.1 = lam j := by
        intro j
        dsimp [P_cand, R_low]
        rw [coeff_add, coeff_X_pow]
        simp only [ne_of_lt j.isLt, ↓reduceIte, zero_add, finsetSum_coeff]
        simp_rw [coeff_C_mul_X_pow]
        have hite : ∀ k : Fin L,
            (if j.1 = k.1 then lam k else 0) = if k = j then lam k else 0 := by
          intro k
          by_cases hkj : k = j
          · subst hkj; simp
          · have hne_v : j.1 ≠ k.1 := fun hv => hkj (Fin.ext hv.symm)
            simp [hkj, hne_v]
        simp_rw [hite]
        simp
      have hall' : ∀ (col : Fin cols) (t : ℕ), t + L < 2 * h →
          T_col col (t + L) + (∑ j : Fin L, P_cand.coeff j.1 * T_col col (t + j.1)) = 0 := by
        intro col t ht
        simp_rw [hP_coeff]
        exact hall col t ht
      have hroots := hvanish_of_hankel L (le_of_lt hLu) P_cand hP_mon hP_nat hall'
      let S_pts : Finset F := Finset.univ.map ⟨ξ, hξ_inj⟩
      have hS_roots : ∀ z ∈ S_pts, P_cand.eval z = 0 := by
        intro z hz
        rcases Finset.mem_map.mp hz with ⟨r, _, rfl⟩
        exact hroots r
      have hdvd := prod_X_sub_C_dvd_of_eval_zero S_pts P_cand hS_roots
      have hS_deg : (∏ z ∈ S_pts, (X - C z)).natDegree = u := by
        rw [natDegree_prod_of_monic _ _ (fun z _ => monic_X_sub_C z)]
        simp [S_pts]
      have hle : u ≤ L := by
        rw [← hS_deg, ← hP_nat]
        exact Polynomial.natDegree_le_of_dvd hdvd hP_mon.ne_zero
      omega
    · intro P hP_mon hP_nat
      constructor
      · intro hsol
        have hroots := hvanish_of_hankel u (le_refl u) P hP_mon hP_nat hsol
        let diff := P - Λ_true
        have hdiff_lt : diff.degree < (u : WithBot ℕ) := by
          by_cases hd0 : diff = 0
          · rw [hd0, degree_zero]
            exact WithBot.bot_lt_coe u
          · rw [degree_eq_natDegree hd0]
            have hdeg_le : diff.degree ≤ (u : WithBot ℕ) := by
              refine le_trans (degree_sub_le P Λ_true) (max_le ?_ ?_)
              · rw [degree_eq_natDegree hP_mon.ne_zero, hP_nat]
              · rw [degree_eq_natDegree hΛ_mon.ne_zero, hΛ_nat]
            rw [degree_eq_natDegree hd0] at hdeg_le
            have hnat_le : diff.natDegree ≤ u := WithBot.coe_le_coe.mp hdeg_le
            have hcu0 : diff.coeff u = 0 := by
              dsimp [diff]
              rw [coeff_sub]
              have hc1 : P.coeff u = 1 := by rw [← hP_nat]; exact hP_mon.leadingCoeff
              have hc2 : Λ_true.coeff u = 1 := by rw [← hΛ_nat]; exact hΛ_mon.leadingCoeff
              rw [hc1, hc2, sub_self]
            have hne_u : diff.natDegree ≠ u := by
              intro heq
              have hlc0 : diff.leadingCoeff = 0 := by
                rw [Polynomial.leadingCoeff, heq]
                exact hcu0
              exact (Polynomial.leadingCoeff_ne_zero.mpr hd0) hlc0
            have hlt_u : diff.natDegree < u := by omega
            exact WithBot.coe_lt_coe.mpr hlt_u
        have hlag := lagrange_poly_eq_of_degree_lt ξ hξ_inj diff hdiff_lt
        dsimp only at hlag
        have hdiff0 : diff = 0 := by
          rw [hlag]
          refine Finset.sum_eq_zero (fun r _ => ?_)
          have hev0 : diff.eval (ξ r) = 0 := by
            dsimp [diff]
            rw [eval_sub, hroots r]
            have hΛ0 : Λ_true.eval (ξ r) = 0 := by
              dsimp [Λ_true]
              rw [eval_prod]
              exact Finset.prod_eq_zero (Finset.mem_univ r) (by simp)
            rw [hΛ0, sub_self]
          rw [hev0, zero_div, C_0, zero_mul]
        exact sub_eq_zero.mp hdiff0
      · rintro rfl col t _
        have hΛ_eval_split : ∀ z : F,
            Λ_true.eval z = z ^ u + ∑ j : Fin u, Λ_true.coeff j.1 * z ^ j.1 := by
          intro z
          rw [Polynomial.eval_eq_sum_range, hΛ_nat, Finset.sum_range_succ, add_comm]
          congr 1
          · have hlc : Λ_true.coeff u = 1 := by
              rw [← hΛ_nat]; exact hΛ_mon.leadingCoeff
            rw [hlc, one_mul]
          · rw [← Fin.sum_univ_eq_sum_range (fun k => Λ_true.coeff k * z ^ k) u]
        dsimp [T_col]
        have h1 : (∑ j : Fin u, Λ_true.coeff j.1 * ∑ s : Fin u, c col s * (ξ s) ^ (t + j.1)) =
            ∑ s : Fin u, ∑ j : Fin u, Λ_true.coeff j.1 * (c col s * (ξ s) ^ (t + j.1)) := by
          simp_rw [Finset.mul_sum]
          exact Finset.sum_comm
        rw [h1, ← Finset.sum_add_distrib]
        refine Finset.sum_eq_zero (fun s _ => ?_)
        have h2 : c col s * (ξ s) ^ (t + u) +
            (∑ j : Fin u, Λ_true.coeff j.1 * (c col s * (ξ s) ^ (t + j.1))) =
            c col s * Λ_true.eval (ξ s) * (ξ s) ^ t := by
          rw [hΛ_eval_split (ξ s)]
          have h3 : (∑ j : Fin u, Λ_true.coeff j.1 * (c col s * (ξ s) ^ (t + j.1))) =
              c col s * (∑ j : Fin u, Λ_true.coeff j.1 * (ξ s) ^ j.1) * (ξ s) ^ t := by
            rw [Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl (fun j _ => by rw [pow_add]; ring)
          rw [h3, pow_add]
          ring
        rw [h2]
        have hΛ0 : Λ_true.eval (ξ s) = 0 := by
          dsimp [Λ_true]
          rw [eval_prod]
          exact Finset.prod_eq_zero (Finset.mem_univ s) (by simp)
        rw [hΛ0, mul_zero, zero_mul]

/-! ## Theorem D2: Multi-Lane Adversarial Fallback Convergence & Monotonic Prefix Retention -/

/-- **Multi-Lane Seed-Aware Adversarial Fallback Step & Monotonic Verified-Prefix Retention
(`Theorem 6.1(2) in Ch. 7 §6.1`, `shard_ec.cpp`):**
For any MDS parity-check matrix $H \in F^{R \times N}$, known erasure set $I_{\mathrm{er}}$, and
stripe-wide unknown error support $E_{\mathrm{true}}$ disjoint from $I_{\mathrm{er}}$ with
$2 |E_{\mathrm{true}}| + |I_{\mathrm{er}}| \le R$, let $E_{\mathrm{comb}} : \mathrm{Fin}\,S \to
\mathrm{Fin}\,N \to F$ be supported on $I_{\mathrm{er}} \cup E_{\mathrm{true}}$ with syndromes
$\mathrm{Syn}_\ell = H E_{\mathrm{comb}}(\ell)$:
1. **Monotonic Verified-Prefix Retention ($E_{\mathrm{hat}} \subseteq E_{\mathrm{hat}}'$):** If
   $|E_{\mathrm{true}}| + |E_{\mathrm{hat}}'| + |I_{\mathrm{er}}| \le R$, any lane repair vector
   $v$ supported on $I_{\mathrm{er}} \cup E_{\mathrm{hat}}$ that already passed zero-residual
   verification $H v = \mathrm{Syn}_\ell$ remains supported on $I_{\mathrm{er}} \cup
   E_{\mathrm{hat}}'$, equals $E_{\mathrm{comb}}(\ell)$ identically, and is the unique solution on
   the enlarged support $I_{\mathrm{er}} \cup E_{\mathrm{hat}}'$;
2. **Guaranteed Single-Lane Fallback Support Discovery:** On any lane $\ell^*$ where a candidate
   procedure that matches $\mathrm{Syn}_{\ell^*}$ whenever a solution exists on
   $E_{\mathrm{hat}} \cup I_{\mathrm{er}}$ still fails residual verification
   ($H v_{\mathrm{cand}} \ne \mathrm{Syn}_{\ell^*}$, which implies that the restricted syndrome system
   on $E_{\mathrm{hat}} \cup I_{\mathrm{er}}$ admits no solution), the true single-lane unknown support
   $E_{\mathrm{lane}}(\ell^*) := \{i \notin I_{\mathrm{er}} : E_{\mathrm{comb}}(\ell^*, i) \ne 0\}$
   satisfies $E_{\mathrm{lane}}(\ell^*) \subseteq E_{\mathrm{true}}$, $2 |E_{\mathrm{lane}}(\ell^*)|
   + |I_{\mathrm{er}}| \le R$ (uniquely recoverable from $\mathrm{Syn}_{\ell^*}$), and contains at
   least one newly discovered corrupted index $i^* \in E_{\mathrm{lane}}(\ell^*) \setminus
   E_{\mathrm{hat}} \subseteq E_{\mathrm{true}} \setminus E_{\mathrm{hat}}$, strictly increasing
   $|(E_{\mathrm{hat}} \cup E_{\mathrm{lane}}(\ell^*)) \cap E_{\mathrm{true}}| > |E_{\mathrm{hat}}
   \cap E_{\mathrm{true}}|$ (bounding convergence to $\le |E_{\mathrm{true}}| - |E_{\mathrm{hat}}
   \cap E_{\mathrm{true}}|$ fallback iterations). -/
theorem multiLane_adversarial_fallback_step_and_prefix_retention
    {R N S : ℕ} {F : Type*} [Field F] [DecidableEq F]
    (H : Matrix (Fin R) (Fin N) F) (hMDS : IsMDSParityCheck H)
    (I_er E_true : Finset (Fin N))
    (hBudget : 2 * E_true.card + I_er.card ≤ R)
    (E_comb : Fin S → Fin N → F)
    (hSupp : ∀ (ℓ : Fin S) (i : Fin N), i ∉ I_er ∪ E_true → E_comb ℓ i = 0) :
    let Syn : Fin S → Fin R → F := fun ℓ => H.mulVec (E_comb ℓ)
    (∀ (E_hat E_hat' : Finset (Fin N)) (ℓ : Fin S) (v : Fin N → F),
      E_hat ⊆ E_hat' →
      E_true.card + E_hat'.card + I_er.card ≤ R →
      (∀ i : Fin N, i ∉ I_er ∪ E_hat → v i = 0) →
      H.mulVec v = Syn ℓ →
      (∀ i : Fin N, i ∉ I_er ∪ E_hat' → v i = 0) ∧
      v = E_comb ℓ ∧
      (∀ w : Fin N → F,
        (∀ i : Fin N, i ∉ I_er ∪ E_hat' → w i = 0) → H.mulVec w = Syn ℓ → w = v)) ∧
    (∀ (E_hat : Finset (Fin N)) (ℓ_star : Fin S) (v_cand : Fin N → F),
      ((∃ w : Fin N → F,
          (∀ i : Fin N, i ∉ I_er ∪ E_hat → w i = 0) ∧ H.mulVec w = Syn ℓ_star) →
        H.mulVec v_cand = Syn ℓ_star) →
      H.mulVec v_cand ≠ Syn ℓ_star →
      let E_lane : Finset (Fin N) :=
        Finset.univ.filter (fun i : Fin N => i ∉ I_er ∧ E_comb ℓ_star i ≠ 0)
      E_lane ⊆ E_true ∧
      2 * E_lane.card + I_er.card ≤ R ∧
      (∀ w : Fin N → F,
        (Finset.univ.filter (fun i : Fin N => i ∉ I_er ∧ w i ≠ 0)).card ≤ E_true.card →
        H.mulVec w = Syn ℓ_star → w = E_comb ℓ_star) ∧
      (∃ i_star ∈ E_lane, i_star ∈ E_true \ E_hat) ∧
      (E_hat ∩ E_true).card < ((E_hat ∪ E_lane) ∩ E_true).card ∧
      ((E_hat ∪ E_lane) ∩ E_true).card ≤ E_true.card) := by
  intro Syn
  have hmin_wt := ((mdsParityCheck_minWeight_iff H).1.mp hMDS).2
  have hvec_eq_of_supp : ∀ (U₁ U₂ : Finset (Fin N)) (u₁ u₂ : Fin N → F),
      U₁.card + U₂.card + I_er.card ≤ R →
      (∀ i : Fin N, i ∉ I_er ∪ U₁ → u₁ i = 0) →
      (∀ i : Fin N, i ∉ I_er ∪ U₂ → u₂ i = 0) →
      H.mulVec u₁ = H.mulVec u₂ →
      u₁ = u₂ := by
    intro U₁ U₂ u₁ u₂ hcard hu₁ hu₂ hmul
    by_contra hne
    let d := u₁ - u₂
    have hd_ne : d ≠ 0 := sub_ne_zero.mpr hne
    have hHd : H.mulVec d = 0 := by
      dsimp [d]
      rw [Matrix.mulVec_sub, hmul, sub_self]
    have hwt_ge : R + 1 ≤ (Finset.univ.filter (fun i => d i ≠ 0)).card :=
      hmin_wt d hd_ne hHd
    have hsub : Finset.univ.filter (fun i => d i ≠ 0) ⊆ (I_er ∪ U₁) ∪ U₂ := by
      intro i hi
      have hdi : d i ≠ 0 := (Finset.mem_filter.mp hi).2
      by_contra hnot
      have hni₁ : i ∉ I_er ∪ U₁ := fun h => hnot (Finset.mem_union_left U₂ h)
      have hni₂ : i ∉ I_er ∪ U₂ := by
        intro h
        rcases Finset.mem_union.mp h with hi_er | hi_u2
        · exact hni₁ (Finset.mem_union_left U₁ hi_er)
        · exact hnot (Finset.mem_union_right (I_er ∪ U₁) hi_u2)
      apply hdi
      dsimp [d]
      rw [hu₁ i hni₁, hu₂ i hni₂, sub_self]
    have hcard_le : (Finset.univ.filter (fun i => d i ≠ 0)).card ≤
        I_er.card + U₁.card + U₂.card := by
      calc (Finset.univ.filter (fun i => d i ≠ 0)).card
          ≤ ((I_er ∪ U₁) ∪ U₂).card := Finset.card_le_card hsub
        _ ≤ (I_er ∪ U₁).card + U₂.card := Finset.card_union_le _ _
        _ ≤ (I_er.card + U₁.card) + U₂.card :=
            Nat.add_le_add_right (Finset.card_union_le _ _) _
        _ = I_er.card + U₁.card + U₂.card := by omega
    omega
  constructor
  · intro E_hat E_hat' ℓ v hsub_hat hcard_sum hv_supp hv_syn
    have hv_supp' : ∀ i : Fin N, i ∉ I_er ∪ E_hat' → v i = 0 := by
      intro i hi'
      apply hv_supp i
      intro hi
      apply hi'
      rcases Finset.mem_union.mp hi with h1 | h2
      · exact Finset.mem_union_left E_hat' h1
      · exact Finset.mem_union_right I_er (hsub_hat h2)
    have hv_eq : v = E_comb ℓ :=
      hvec_eq_of_supp E_hat' E_true v (E_comb ℓ)
        (by omega) hv_supp' (hSupp ℓ) hv_syn
    refine ⟨hv_supp', hv_eq, ?_⟩
    intro w hw_supp hw_syn
    have hw_eq : w = E_comb ℓ :=
      hvec_eq_of_supp E_hat' E_true w (E_comb ℓ)
        (by omega) hw_supp (hSupp ℓ) hw_syn
    exact hw_eq.trans hv_eq.symm
  · intro E_hat ℓ_star v_cand hsolve hres_ne E_lane
    have hlane_sub : E_lane ⊆ E_true := by
      intro i hi
      rcases (Finset.mem_filter.mp hi).2 with ⟨hnot_er, hne0⟩
      by_contra hnot_true
      apply hne0
      apply hSupp ℓ_star i
      intro hunion
      rcases Finset.mem_union.mp hunion with h1 | h2
      · exact hnot_er h1
      · exact hnot_true h2
    have hlane_bud : 2 * E_lane.card + I_er.card ≤ R := by
      have hle : E_lane.card ≤ E_true.card := Finset.card_le_card hlane_sub
      omega
    have hunique_lane : ∀ w : Fin N → F,
        (Finset.univ.filter (fun i : Fin N => i ∉ I_er ∧ w i ≠ 0)).card ≤ E_true.card →
        H.mulVec w = Syn ℓ_star → w = E_comb ℓ_star := by
      intro w hw_card hw_syn
      let W_unk := Finset.univ.filter (fun i : Fin N => i ∉ I_er ∧ w i ≠ 0)
      have hw_supp : ∀ i : Fin N, i ∉ I_er ∪ W_unk → w i = 0 := by
        intro i hi
        by_contra hne0
        apply hi
        by_cases hier : i ∈ I_er
        · exact Finset.mem_union_left W_unk hier
        · exact Finset.mem_union_right I_er
            (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hier, hne0⟩)
      have hW_card : W_unk.card ≤ E_true.card := hw_card
      exact hvec_eq_of_supp W_unk E_true w (E_comb ℓ_star)
        (by omega) hw_supp (hSupp ℓ_star) hw_syn
    have hex_new : ∃ i_star ∈ E_lane, i_star ∈ E_true \ E_hat := by
      by_contra hno
      have hsub_hat : E_lane ⊆ E_hat := by
        intro i hi
        by_contra hnot_hat
        exact hno ⟨i, hi, Finset.mem_sdiff.mpr ⟨hlane_sub hi, hnot_hat⟩⟩
      have hex_w : ∃ w : Fin N → F,
          (∀ i : Fin N, i ∉ I_er ∪ E_hat → w i = 0) ∧ H.mulVec w = Syn ℓ_star := by
        refine ⟨E_comb ℓ_star, ?_, rfl⟩
        intro i hi_not
        by_contra hne0
        have hnot_er : i ∉ I_er := fun h => hi_not (Finset.mem_union_left E_hat h)
        have hin_lane : i ∈ E_lane :=
          Finset.mem_filter.mpr ⟨Finset.mem_univ i, hnot_er, hne0⟩
        exact hi_not (Finset.mem_union_right I_er (hsub_hat hin_lane))
      exact hres_ne (hsolve hex_w)
    rcases hex_new with ⟨i_star, hi_lane, hi_sdiff⟩
    rcases Finset.mem_sdiff.mp hi_sdiff with ⟨hi_true, hi_not_hat⟩
    have hssub : (E_hat ∩ E_true) ⊂ ((E_hat ∪ E_lane) ∩ E_true) := by
      refine Finset.ssubset_iff_subset_ne.mpr ⟨?_, ?_⟩
      · intro i hi
        rcases Finset.mem_inter.mp hi with ⟨h1, h2⟩
        exact Finset.mem_inter.mpr ⟨Finset.mem_union_left E_lane h1, h2⟩
      · intro heq
        have hin_r : i_star ∈ (E_hat ∪ E_lane) ∩ E_true :=
          Finset.mem_inter.mpr ⟨Finset.mem_union_right E_hat hi_lane, hi_true⟩
        rw [← heq] at hin_r
        exact hi_not_hat (Finset.mem_inter.mp hin_r).1
    have hcard_lt : (E_hat ∩ E_true).card < ((E_hat ∪ E_lane) ∩ E_true).card :=
      Finset.card_lt_card hssub
    have hcard_le_true : ((E_hat ∪ E_lane) ∩ E_true).card ≤ E_true.card :=
      Finset.card_le_card Finset.inter_subset_right
    exact ⟨hlane_sub, hlane_bud, hunique_lane, ⟨i_star, hi_lane, hi_sdiff⟩,
      hcard_lt, hcard_le_true⟩

/-! ## Theorem D3: Char-2 Frobenius Newton Doubling, Subfield-GCD & Basis-Escape Trace Split -/

/-- **Characteristic-2 Frobenius Squaring Identities & Newton-Reciprocal Doubling, $\mathbb{F}_{2^{32}} /
\mathbb{F}_{2^{16}}$ Subfield-GCD & Basis-Escape Cantor–Zassenhaus Trace Splitting
(`Ch. 7 §6.2–§6.3 & Ch. 7b §1, §2.4`, `shard_ec_solvers.cpp`, `shard_ec_roots.cpp`):**
1. **Frobenius Squaring Identities & Newton Reciprocal Precision Doubling:** Over any
   characteristic-2 commutative ring `R`, $(g_k^2)_{2m} = (g_{k, m})^2$ and $(g_k^2)_{2m + 1} = 0$
   for all $m$, and $X^k \mid (h g_k - 1) \implies X^{2k} \mid (h (h g_k^2) - 1)$ (any associated
   $O(k)$ squaring or 1-multiply runtime analysis is informal; no cost model is formalized);
2. **$\mathbb{F}_{2^{32}}/\mathbb{F}_{2^{16}}$ Subfield-GCD Root & Conjugate-Pair Isolation:** Over
   $F_{16} \subset F_{32}$ with $a^{2^m} = a$ for all $a \in F_{16}$ and $v^{2^m} = v + 1$, every
   pair $(P_0, P_1) \ne (0, 0)$ in $F_{16}[X]$ admits a unique monic subfield GCD $G \in F_{16}[X]$
   such that for $\Lambda_{\mathrm{ext}}(r) := P_0(r) + v P_1(r)$, every $r \in F_{32}$ satisfies
   $G(r) = 0 \iff (P_0(r) = 0 \land P_1(r) = 0) \iff (\Lambda_{\mathrm{ext}}(r) = 0 \land
   \Lambda_{\mathrm{ext}}(r^{2^m}) = 0)$, and every interior element $r_0 \in F_{16}$ satisfies
   $\Lambda_{\mathrm{ext}}(r_0) = 0 \iff G(r_0) = 0$;
3. **Basis-Escape Cantor–Zassenhaus Trace Splitting:** Over any finite field `F` of size $2^b$
   ($b > 0$) with any $\mathbb{F}_2$-spanning family $c : \mathrm{Fin}\,b \to F$, the binary trace
   $\mathrm{Tr}(x) = \sum_{j=0}^{b-1} x^{2^j}$ takes values in $\{0, 1\}$, is $\mathbb{F}_2$-linear
   and non-degenerate ($\forall \delta \ne 0,\; \exists z,\; \mathrm{Tr}(z \delta) = 1$), and for
   every pair of distinct roots $r_1 \ne r_2$ in `F`, at least one trial $k : \mathrm{Fin}\,b$
   satisfies $\mathrm{Tr}(c_k r_1) \ne \mathrm{Tr}(c_k r_2)$. -/
theorem char2_frobenius_newton_and_subfield_gcd_split :
    (∀ {R : Type*} [CommRing R] [CharP R 2] (h g_k : Polynomial R) (k : ℕ),
      (∀ m : ℕ, (g_k ^ 2).coeff (2 * m) = (g_k.coeff m) ^ 2 ∧
        (g_k ^ 2).coeff (2 * m + 1) = 0) ∧
      (X ^ k ∣ (h * g_k - 1) → X ^ (2 * k) ∣ (h * (h * g_k ^ 2) - 1))) ∧
    (∀ {m : ℕ} {F₁₆ F₃₂ : Type*} [Field F₁₆] [CharP F₁₆ 2] [Field F₃₂] [Algebra F₁₆ F₃₂]
        (v : F₃₂) (P₀ P₁ : Polynomial F₁₆),
      (∀ a : F₁₆, a ^ (2 ^ m) = a) →
      v ^ (2 ^ m) = v + 1 →
      (P₀ ≠ 0 ∨ P₁ ≠ 0) →
      let φ := algebraMap F₁₆ F₃₂
      let Λ_ext : F₃₂ → F₃₂ := fun r => P₀.eval₂ φ r + v * P₁.eval₂ φ r
      ∃! G : Polynomial F₁₆,
        G.Monic ∧ G ∣ P₀ ∧ G ∣ P₁ ∧
        (∀ D : Polynomial F₁₆, D ∣ P₀ → D ∣ P₁ → D ∣ G) ∧
        (∀ r : F₃₂,
          (G.eval₂ φ r = 0 ↔ (P₀.eval₂ φ r = 0 ∧ P₁.eval₂ φ r = 0)) ∧
          ((P₀.eval₂ φ r = 0 ∧ P₁.eval₂ φ r = 0) ↔ (Λ_ext r = 0 ∧ Λ_ext (r ^ (2 ^ m)) = 0))) ∧
        (∀ r₀ : F₁₆, Λ_ext (φ r₀) = 0 ↔ G.eval r₀ = 0)) ∧
    (∀ {b : ℕ} {F : Type*} [Field F] [Algebra (ZMod 2) F] [Fintype F]
        (c_basis : Fin b → F),
      0 < b →
      Fintype.card F = 2 ^ b →
      Submodule.span (ZMod 2) (Set.range c_basis) = ⊤ →
      let tr : F → F := fun x => ∑ j ∈ Finset.range b, x ^ (2 ^ j)
      (∀ x y : F, tr (x + y) = tr x + tr y ∧ (tr x = 0 ∨ tr x = 1)) ∧
      (∀ δ : F, δ ≠ 0 → ∃ z : F, tr (z * δ) = 1) ∧
      (∀ r₁ r₂ : F, r₁ ≠ r₂ → ∃ k : Fin b, tr (c_basis k * r₁) ≠ tr (c_basis k * r₂))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro R _ _ h g_k k
    have h2R : (2 : R) = 0 := CharP.cast_eq_zero R 2
    have h2P : (2 : Polynomial R) = 0 := by
      calc (2 : Polynomial R) = C (1 : R) + C (1 : R) := by norm_num
        _ = C (2 : R) := by rw [← C_add]; norm_num
        _ = 0 := by rw [h2R, C_0]
    have hsq_coeff : ∀ (p : Polynomial R) (m : ℕ),
        (p ^ 2).coeff (2 * m) = (p.coeff m) ^ 2 ∧ (p ^ 2).coeff (2 * m + 1) = 0 := by
      intro p
      refine Polynomial.induction_on' p ?_ ?_
      · intro p₁ p₂ ih₁ ih₂ m
        have hadd_sq_P : (p₁ + p₂) ^ 2 = p₁ ^ 2 + p₂ ^ 2 := by
          calc (p₁ + p₂) ^ 2 = p₁ ^ 2 + p₂ ^ 2 + 2 * (p₁ * p₂) := by ring
            _ = p₁ ^ 2 + p₂ ^ 2 := by rw [h2P, zero_mul, add_zero]
        have hadd_sq_R : (p₁.coeff m + p₂.coeff m) ^ 2 = (p₁.coeff m) ^ 2 + (p₂.coeff m) ^ 2 := by
          calc (p₁.coeff m + p₂.coeff m) ^ 2
              = (p₁.coeff m) ^ 2 + (p₂.coeff m) ^ 2 + 2 * (p₁.coeff m * p₂.coeff m) := by ring
            _ = (p₁.coeff m) ^ 2 + (p₂.coeff m) ^ 2 := by rw [h2R, zero_mul, add_zero]
        constructor
        · rw [hadd_sq_P, coeff_add, coeff_add, (ih₁ m).1, (ih₂ m).1, hadd_sq_R]
        · rw [hadd_sq_P, coeff_add, (ih₁ m).2, (ih₂ m).2, add_zero]
      · intro n a m
        have hmon_sq : (Polynomial.monomial n a) ^ 2 = Polynomial.monomial (2 * n) (a ^ 2) := by
          rw [sq, Polynomial.monomial_mul_monomial, ← two_mul, ← sq]
        rw [hmon_sq, Polynomial.coeff_monomial, Polynomial.coeff_monomial,
            Polynomial.coeff_monomial]
        have hodd : 2 * n ≠ 2 * m + 1 := by omega
        simp only [hodd, ↓reduceIte, and_true]
        by_cases hnm : n = m
        · subst hnm; simp
        · have h2nm : 2 * n ≠ 2 * m := by omega
          simp [hnm, h2nm]
    refine ⟨hsq_coeff g_k, ?_⟩
    rintro ⟨q, hq⟩
    have hnewton : h * (h * g_k ^ 2) - 1 = (h * g_k - 1) ^ 2 := by
      calc h * (h * g_k ^ 2) - 1
          = (h * g_k - 1) ^ 2 + 2 * (h * g_k - 1) := by ring
        _ = (h * g_k - 1) ^ 2 := by rw [h2P, zero_mul, add_zero]
    refine ⟨q ^ 2, ?_⟩
    rw [hnewton, hq]
    ring
  · intro m F₁₆ F₃₂ _ _ _ _ v P₀ P₁ hFrob16 hv_frob hP_nz φ Λ_ext
    classical
    have h2_16 : (2 : F₁₆) = 0 := CharP.cast_eq_zero F₁₆ 2
    have h2_32 : (2 : F₃₂) = 0 := by
      have h11 : (1 : F₁₆) + 1 = 0 := by
        calc (1 : F₁₆) + 1 = 2 := by norm_num
          _ = 0 := h2_16
      calc (2 : F₃₂) = 1 + 1 := by norm_num
        _ = φ 1 + φ 1 := by rw [map_one]
        _ = φ (1 + 1) := (map_add φ 1 1).symm
        _ = 0 := by rw [h11, map_zero]
    -- Construct monic GCD G = C (g.leadingCoeff)⁻¹ * EuclideanDomain.gcd P₀ P₁
    let g_raw : Polynomial F₁₆ := EuclideanDomain.gcd P₀ P₁
    have hg_ne : g_raw ≠ 0 := by
      intro hz
      rcases hP_nz with hP₀ | hP₁
      · have hd := EuclideanDomain.gcd_dvd_left P₀ P₁
        change g_raw ∣ P₀ at hd
        rw [hz, zero_dvd_iff] at hd
        exact hP₀ hd
      · have hd := EuclideanDomain.gcd_dvd_right P₀ P₁
        change g_raw ∣ P₁ at hd
        rw [hz, zero_dvd_iff] at hd
        exact hP₁ hd
    let c_inv : F₁₆ := (g_raw.leadingCoeff)⁻¹
    have hc_ne : g_raw.leadingCoeff ≠ 0 := Polynomial.leadingCoeff_ne_zero.mpr hg_ne
    let G : Polynomial F₁₆ := C c_inv * g_raw
    have hG_mon : G.Monic := by
      dsimp [G, Polynomial.Monic]
      rw [Polynomial.leadingCoeff_mul, Polynomial.leadingCoeff_C]
      exact inv_mul_cancel₀ hc_ne
    let c₀ : F₁₆ := g_raw.leadingCoeff
    have hg_eq_G : g_raw = C c₀ * G := by
      dsimp [G, c_inv, c₀]
      rw [← mul_assoc, ← C_mul, mul_inv_cancel₀ hc_ne, C_1, one_mul]
    have hG_dvd₀ : G ∣ P₀ := by
      rcases EuclideanDomain.gcd_dvd_left P₀ P₁ with ⟨q, hq⟩
      have hq' : P₀ = g_raw * q := hq
      exact ⟨C c₀ * q, by rw [hq', hg_eq_G]; ring⟩
    have hG_dvd₁ : G ∣ P₁ := by
      rcases EuclideanDomain.gcd_dvd_right P₀ P₁ with ⟨q, hq⟩
      have hq' : P₁ = g_raw * q := hq
      exact ⟨C c₀ * q, by rw [hq', hg_eq_G]; ring⟩
    have hdvd_G : ∀ D : Polynomial F₁₆, D ∣ P₀ → D ∣ P₁ → D ∣ G := by
      intro D hd₀ hd₁
      rcases EuclideanDomain.dvd_gcd hd₀ hd₁ with ⟨q, hq⟩
      have hq' : g_raw = D * q := hq
      exact ⟨C c_inv * q, by dsimp [G]; rw [hq']; ring⟩
    -- Frobenius compatibility: (P.eval₂ φ r)^(2^m) = P.eval₂ φ (r^(2^m))
    have heval₂_frob : ∀ (P : Polynomial F₁₆) (r : F₃₂),
        (P.eval₂ φ r) ^ (2 ^ m) = P.eval₂ φ (r ^ (2 ^ m)) := by
      intro P r
      refine Polynomial.induction_on' P ?_ ?_
      · intro p q ihp ihq
        rw [eval₂_add, add_pow_two_pow_of_two_zero h2_32, ihp, ihq, ← eval₂_add]
      · intro n a
        rw [Polynomial.eval₂_monomial, Polynomial.eval₂_monomial, mul_pow,
            ← map_pow, hFrob16 a, ← pow_mul, mul_comm n (2 ^ m), pow_mul]
    have hbezout : G = C c_inv * (P₀ * EuclideanDomain.gcdA P₀ P₁ +
        P₁ * EuclideanDomain.gcdB P₀ P₁) := by
      dsimp [G, g_raw]
      rw [EuclideanDomain.gcd_eq_gcd_ab P₀ P₁]
    have hroots_char : ∀ r : F₃₂,
        (G.eval₂ φ r = 0 ↔ (P₀.eval₂ φ r = 0 ∧ P₁.eval₂ φ r = 0)) ∧
        ((P₀.eval₂ φ r = 0 ∧ P₁.eval₂ φ r = 0) ↔
          (Λ_ext r = 0 ∧ Λ_ext (r ^ (2 ^ m)) = 0)) := by
      intro r
      have hG_iff : G.eval₂ φ r = 0 ↔ (P₀.eval₂ φ r = 0 ∧ P₁.eval₂ φ r = 0) := by
        constructor
        · intro hG0
          rcases hG_dvd₀ with ⟨q₀, hq₀⟩
          rcases hG_dvd₁ with ⟨q₁, hq₁⟩
          have he₀ : P₀.eval₂ φ r = 0 := by
            rw [hq₀, eval₂_mul]
            rw [hG0, zero_mul]
          have he₁ : P₁.eval₂ φ r = 0 := by
            rw [hq₁, eval₂_mul]
            rw [hG0, zero_mul]
          exact ⟨he₀, he₁⟩
        · rintro ⟨hp₀, hp₁⟩
          have hb : G.eval₂ φ r =
              (C c_inv * (P₀ * EuclideanDomain.gcdA P₀ P₁ +
                P₁ * EuclideanDomain.gcdB P₀ P₁)).eval₂ φ r := congrArg (eval₂ φ r) hbezout
          rw [hb, eval₂_mul, eval₂_add, eval₂_mul, eval₂_mul, hp₀, hp₁,
              zero_mul, zero_mul, add_zero, mul_zero]
      refine ⟨hG_iff, ?_⟩
      have hΛ_frob : (Λ_ext r) ^ (2 ^ m) = Λ_ext (r ^ (2 ^ m)) + (P₁.eval₂ φ r) ^ (2 ^ m) := by
        dsimp [Λ_ext]
        rw [add_pow_two_pow_of_two_zero h2_32, mul_pow, hv_frob,
            heval₂_frob P₀ r, heval₂_frob P₁ r]
        ring
      constructor
      · rintro ⟨hp₀, hp₁⟩
        have hΛ0 : Λ_ext r = 0 := by dsimp [Λ_ext]; rw [hp₀, hp₁, mul_zero, add_zero]
        have hΛq0 : Λ_ext (r ^ (2 ^ m)) = 0 := by
          have hf := hΛ_frob
          rw [hΛ0, hp₁, zero_pow (Nat.pos_iff_ne_zero.mp (Nat.two_pow_pos m)), add_zero] at hf
          exact hf.symm
        exact ⟨hΛ0, hΛq0⟩
      · rintro ⟨hΛ0, hΛq0⟩
        have hp₁_pow : (P₁.eval₂ φ r) ^ (2 ^ m) = 0 := by
          have hf := hΛ_frob
          rw [hΛ0, hΛq0, zero_pow (Nat.pos_iff_ne_zero.mp (Nat.two_pow_pos m)), zero_add] at hf
          exact hf.symm
        have hpow_zero : ∀ {z : F₃₂} {n : ℕ}, z ^ n = 0 → z = 0 := by
          intro z n
          induction n with
          | zero => intro h; simp at h
          | succ k ih =>
            rw [pow_succ]
            intro h
            rcases mul_eq_zero.mp h with hzk | hz
            · exact ih hzk
            · exact hz
        have hp₁0 : P₁.eval₂ φ r = 0 := hpow_zero hp₁_pow
        have hp₀0 : P₀.eval₂ φ r = 0 := by
          have h0 : P₀.eval₂ φ r + v * P₁.eval₂ φ r = 0 := hΛ0
          rwa [hp₁0, mul_zero, add_zero] at h0
        exact ⟨hp₀0, hp₁0⟩
    have hint_char : ∀ r₀ : F₁₆, Λ_ext (φ r₀) = 0 ↔ G.eval r₀ = 0 := by
      intro r₀
      have hr_fix : (φ r₀) ^ (2 ^ m) = φ r₀ := by
        rw [← map_pow, hFrob16 r₀]
      have hG_map : ∀ P : Polynomial F₁₆, P.eval₂ φ (φ r₀) = φ (P.eval r₀) := by
        intro P
        refine Polynomial.induction_on' P ?_ ?_
        · intro p q ihp ihq
          rw [eval₂_add, eval_add, map_add, ihp, ihq]
        · intro n a
          rw [Polynomial.eval₂_monomial, Polynomial.eval_monomial, map_mul, map_pow]
      constructor
      · intro hΛ0
        have hboth : Λ_ext (φ r₀) = 0 ∧ Λ_ext ((φ r₀) ^ (2 ^ m)) = 0 := by
          rw [hr_fix]; exact ⟨hΛ0, hΛ0⟩
        have hG0 : G.eval₂ φ (φ r₀) = 0 :=
          (hroots_char (φ r₀)).1.mpr ((hroots_char (φ r₀)).2.mpr hboth)
        rw [hG_map G] at hG0
        exact φ.injective (hG0.trans (map_zero φ).symm)
      · intro hGr0
        have hG0 : G.eval₂ φ (φ r₀) = 0 := by rw [hG_map G, hGr0, map_zero]
        exact (((hroots_char (φ r₀)).2.mp ((hroots_char (φ r₀)).1.mp hG0))).1
    refine ⟨G, ⟨hG_mon, hG_dvd₀, hG_dvd₁, hdvd_G, hroots_char, hint_char⟩, ?_⟩
    rintro G' ⟨hG'_mon, hG'_d0, hG'_d1, hdvd_G', _, _⟩
    have h12 : G' ∣ G := hdvd_G G' hG'_d0 hG'_d1
    have h21 : G ∣ G' := hdvd_G' G hG_dvd₀ hG_dvd₁
    have hdeg_eq : G'.natDegree = G.natDegree :=
      le_antisymm
        (Polynomial.natDegree_le_of_dvd h12 hG_mon.ne_zero)
        (Polynomial.natDegree_le_of_dvd h21 hG'_mon.ne_zero)
    rcases h12 with ⟨Q, hQ⟩
    have hQ_ne : Q ≠ 0 := fun hz => hG_mon.ne_zero (by rw [hQ, hz, mul_zero])
    have hQ_deg0 : Q.natDegree = 0 := by
      have hm := Polynomial.natDegree_mul hG'_mon.ne_zero hQ_ne
      rw [← hQ, hdeg_eq] at hm
      omega
    have hQ_C : Q = C (Q.coeff 0) := Polynomial.eq_C_of_natDegree_eq_zero hQ_deg0
    have hlc : Q.coeff 0 = 1 := by
      have hl : (1 : F₁₆) = (G' * Q).leadingCoeff :=
        hG_mon.leadingCoeff.symm.trans (congrArg Polynomial.leadingCoeff hQ)
      rw [hQ_C, Polynomial.leadingCoeff_mul, Polynomial.leadingCoeff_C,
          hG'_mon.leadingCoeff, one_mul] at hl
      exact hl.symm
    rw [hQ, hQ_C, hlc, C_1, mul_one]
  · intro b F _ _ _ c_basis hb_pos hcard hspan tr
    classical
    let _ : CharP F 2 := charP_two_of_algebra_zmod2
    have h2F : (2 : F) = 0 := CharP.cast_eq_zero F 2
    have hadd_F : ∀ x : F, x + x = 0 := add_self_eq_zero_char2
    have hpow_card : ∀ x : F, x ^ (2 ^ b) = x := by
      intro x
      rw [← hcard]
      exact FiniteField.pow_card x
    have htr_add : ∀ x y : F, tr (x + y) = tr x + tr y := by
      intro x y
      dsimp [tr]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun j _ => add_pow_two_pow_of_two_zero h2F j x y)
    have htr_f2 : ∀ x : F, tr x = 0 ∨ tr x = 1 := by
      intro x
      have hsq : (tr x) ^ 2 + tr x = 0 := by
        have hsq_sum : (tr x) ^ 2 = ∑ j ∈ Finset.range b, x ^ (2 ^ (j + 1)) := by
          dsimp [tr]
          have h1 : (∑ j ∈ Finset.range b, x ^ (2 ^ j)) ^ 2 =
              ∑ j ∈ Finset.range b, (x ^ (2 ^ j)) ^ 2 := by
            refine Finset.induction_on (Finset.range b) (by simp) ?_
            intro a s has ih
            rw [Finset.sum_insert has, add_sq_char2, ih, Finset.sum_insert has]
          rw [h1]
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [← pow_mul, Nat.pow_succ]
        have htel_all : ∀ n : ℕ,
            (∑ j ∈ Finset.range n, (x ^ (2 ^ (j + 1)) + x ^ (2 ^ j))) =
              x ^ (2 ^ n) + x := by
          intro n
          induction n with
          | zero => simp [hadd_F]
          | succ m ih =>
            rw [Finset.sum_range_succ, ih]
            calc (x ^ (2 ^ m) + x) + (x ^ (2 ^ (m + 1)) + x ^ (2 ^ m))
                = x ^ (2 ^ (m + 1)) + x + (x ^ (2 ^ m) + x ^ (2 ^ m)) := by ring
              _ = x ^ (2 ^ (m + 1)) + x := by rw [hadd_F, add_zero]
        have htel := htel_all b
        calc (tr x) ^ 2 + tr x
            = ∑ j ∈ Finset.range b, (x ^ (2 ^ (j + 1)) + x ^ (2 ^ j)) := by
                rw [hsq_sum]; dsimp [tr]; rw [← Finset.sum_add_distrib]
          _ = x ^ (2 ^ b) + x := htel
          _ = 0 := by rw [hpow_card x, hadd_F]
      have hfac : tr x * (tr x + 1) = 0 := by
        calc tr x * (tr x + 1) = (tr x) ^ 2 + tr x := by ring
          _ = 0 := hsq
      rcases mul_eq_zero.mp hfac with hz | ho
      · exact Or.inl hz
      · refine Or.inr ?_
        have h1 := congrArg (· + 1) ho
        rwa [add_assoc, hadd_F, add_zero, zero_add] at h1
    -- Non-degeneracy of binary trace via degree bound deg T_poly = 2^(b-1) < 2^b = |F|
    have htr_nondeg : ∀ δ : F, δ ≠ 0 → ∃ z : F, tr (z * δ) = 1 := by
      let T_poly : Polynomial F := ∑ j ∈ Finset.range b, X ^ (2 ^ j)
      have hT_eval : ∀ x : F, T_poly.eval x = tr x := by
        intro x; dsimp [T_poly, tr]; simp [eval_finsetSum]
      have hT_top : T_poly.coeff (2 ^ (b - 1)) = 1 := by
        dsimp [T_poly]
        rw [finsetSum_coeff]
        simp_rw [coeff_X_pow]
        have hite : ∀ j ∈ Finset.range b,
            (if 2 ^ (b - 1) = 2 ^ j then (1 : F) else 0) =
              if j = b - 1 then 1 else 0 := by
          intro j _
          by_cases hjb : j = b - 1
          · subst hjb; simp
          · have hpow_ne : 2 ^ (b - 1) ≠ 2 ^ j :=
              fun heq => hjb (Nat.pow_right_injective (by omega) heq).symm
            simp [hjb, hpow_ne]
        rw [Finset.sum_congr rfl hite, Finset.sum_ite_eq' (Finset.range b) (b - 1)]
        have hmem : b - 1 ∈ Finset.range b := Finset.mem_range.mpr (by omega)
        simp [hmem]
      have hT_ne : T_poly ≠ 0 := fun hz =>
        one_ne_zero (by rw [← hT_top, hz, coeff_zero])
      have hT_deg_lt : T_poly.degree < ((2 ^ b : ℕ) : WithBot ℕ) := by
        have hsum_le : ∀ m : ℕ, m ≤ b →
            (∑ j ∈ Finset.range m, (X ^ (2 ^ j) : Polynomial F)).degree <
              ((2 ^ b : ℕ) : WithBot ℕ) := by
          intro m
          induction m with
          | zero =>
            intro _
            rw [Finset.range_zero, Finset.sum_empty, degree_zero]
            exact WithBot.bot_lt_coe _
          | succ k ih =>
            intro hkb
            rw [Finset.sum_range_succ]
            refine lt_of_le_of_lt (degree_add_le _ _) (max_lt (ih (by omega)) ?_)
            have hpow_lt : 2 ^ k < 2 ^ b := Nat.pow_lt_pow_right (by omega) hkb
            exact lt_of_le_of_lt (degree_X_pow_le (2 ^ k)) (WithBot.coe_lt_coe.mpr hpow_lt)
        exact hsum_le b (le_refl b)
      have hex_w : ∃ w₀ : F, tr w₀ = 1 := by
        by_contra hno
        have hall0 : ∀ w ∈ (Finset.univ : Finset F), T_poly.eval w = 0 := by
          intro w _
          rw [hT_eval w]
          rcases htr_f2 w with h0 | h1
          · exact h0
          · exact False.elim (hno ⟨w, h1⟩)
        have hdvd := prod_X_sub_C_dvd_of_eval_zero (Finset.univ : Finset F) T_poly hall0
        have hU_nat : (∏ w ∈ (Finset.univ : Finset F), (X - C w)).natDegree = 2 ^ b := by
          rw [natDegree_prod_of_monic _ _ (fun w _ => monic_X_sub_C w)]
          simp [hcard]
        have hle : 2 ^ b ≤ T_poly.natDegree := by
          rw [← hU_nat]
          exact Polynomial.natDegree_le_of_dvd hdvd hT_ne
        rw [degree_eq_natDegree hT_ne] at hT_deg_lt
        have hlt : T_poly.natDegree < 2 ^ b := WithBot.coe_lt_coe.mp hT_deg_lt
        omega
      intro δ hδ_ne
      rcases hex_w with ⟨w₀, hw₀⟩
      refine ⟨w₀ * δ⁻¹, ?_⟩
      rwa [mul_assoc, inv_mul_cancel₀ hδ_ne, mul_one]
    refine ⟨fun x y => ⟨htr_add x y, htr_f2 x⟩, htr_nondeg, ?_⟩
    intro r₁ r₂ hr_ne
    by_contra hno
    have hall_eq : ∀ k : Fin b, tr (c_basis k * r₁) = tr (c_basis k * r₂) := by
      intro k
      by_contra hne
      exact hno ⟨k, hne⟩
    let δ := r₁ + r₂
    have hδ_ne : δ ≠ 0 := by
      intro hz
      apply hr_ne
      have h := congrArg (· + r₂) hz
      dsimp [δ] at h
      rwa [add_assoc, hadd_F, add_zero, zero_add] at h
    let kerSub : Submodule (ZMod 2) F :=
      { carrier := {u : F | tr (u * δ) = 0}
        add_mem' := fun {u₁ u₂} hu₁ hu₂ => by
          change tr ((u₁ + u₂) * δ) = 0
          rw [add_mul, htr_add, hu₁, hu₂, add_zero]
        zero_mem' := by
          change tr (0 * δ) = 0
          rw [zero_mul]
          dsimp [tr]
          refine Finset.sum_eq_zero (fun j _ => zero_pow (Nat.pos_iff_ne_zero.mp (Nat.two_pow_pos j)))
        smul_mem' := fun c u hu => by
          have hc01 : ∀ x : ZMod 2, x = 0 ∨ x = 1 := by decide
          rcases hc01 c with rfl | rfl
          · change tr ((0 : ZMod 2) • u * δ) = 0
            rw [zero_smul, zero_mul]
            dsimp [tr]
            refine Finset.sum_eq_zero (fun j _ => zero_pow (Nat.pos_iff_ne_zero.mp (Nat.two_pow_pos j)))
          · change tr ((1 : ZMod 2) • u * δ) = 0
            rw [one_smul]
            exact hu }
    have hrange_le : Set.range c_basis ⊆ (kerSub : Set F) := by
      rintro _ ⟨k, rfl⟩
      change tr (c_basis k * (r₁ + r₂)) = 0
      rw [mul_add, htr_add, hall_eq k, hadd_F]
    have htop_le : (⊤ : Submodule (ZMod 2) F) ≤ kerSub := by
      rw [← hspan]
      exact Submodule.span_le.mpr hrange_le
    rcases htr_nondeg δ hδ_ne with ⟨z, hz1⟩
    have hz0 : tr (z * δ) = 0 := htop_le Submodule.mem_top
    rw [hz0] at hz1
    exact zero_ne_one hz1

end TowerLchShardEc
