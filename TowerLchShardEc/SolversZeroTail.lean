module

public import TowerLchShardEc.SubspaceCantor

@[expose] public section

namespace TowerLchShardEc

open Polynomial

/-- **Scaled-Cauchy Single-Error Möbius Ratio Inversion (Proposition 6.1(2), §6.2):**
Over a characteristic-2 field `F`, for a scaled-Cauchy generator $G_{r,j} = R_r C_j / (y_r + x_j)$
with distinct parity points $y_0 \ne y_1$ disjoint from data points $x_j$ and nonzero factors
$R_0, R_1, C_j$, a single data-shard error $\Delta \ne 0$ at $j^*$ produces nonzero witness
syndromes $\mathrm{Syn}_0, \mathrm{Syn}_1$ whose scaled ratio $\rho = (\mathrm{Syn}_1 R_0) /
(\mathrm{Syn}_0 R_1)$ satisfies $1 + \rho \ne 0$ and uniquely recovers
$x_{j^*} = (y_0 + \rho y_1) / (1 + \rho)$. -/
theorem scaled_cauchy_single_error_moebius_inversion
    {K : ℕ} {F : Type*} [Field F] [CharP F 2]
    (y₀ y₁ : F) (hy : y₀ ≠ y₁)
    (x : Fin K → F) (hxy : ∀ j, y₀ ≠ x j ∧ y₁ ≠ x j)
    (R₀ R₁ : F) (hR₀ : R₀ ≠ 0) (hR₁ : R₁ ≠ 0)
    (C : Fin K → F) (hC : ∀ j, C j ≠ 0)
    (j_star : Fin K) (Δ : F) (hΔ : Δ ≠ 0) :
    let Syn₀ := (R₀ * C j_star / (y₀ + x j_star)) * Δ
    let Syn₁ := (R₁ * C j_star / (y₁ + x j_star)) * Δ
    let ρ := (Syn₁ * R₀) / (Syn₀ * R₁)
    (Syn₀ ≠ 0 ∧ Syn₁ ≠ 0) ∧
    ρ = (y₀ + x j_star) / (y₁ + x j_star) ∧
    1 + ρ ≠ 0 ∧
    (y₀ + ρ * y₁) / (1 + ρ) = x j_star ∧
    (Function.Injective x → ∀ j : Fin K, x j = (y₀ + ρ * y₁) / (1 + ρ) ↔ j = j_star) := by
  dsimp
  have hd0 : y₀ + x j_star ≠ 0 := by
    rw [← sub_eq_add_char2]
    exact sub_ne_zero.mpr (hxy j_star).1
  have hd1 : y₁ + x j_star ≠ 0 := by
    rw [← sub_eq_add_char2]
    exact sub_ne_zero.mpr (hxy j_star).2
  have hy01 : y₀ + y₁ ≠ 0 := by
    rw [← sub_eq_add_char2]
    exact sub_ne_zero.mpr hy
  have hCj : C j_star ≠ 0 := hC j_star
  set Syn₀ := (R₀ * C j_star / (y₀ + x j_star)) * Δ
  set Syn₁ := (R₁ * C j_star / (y₁ + x j_star)) * Δ
  set ρ := (Syn₁ * R₀) / (Syn₀ * R₁)
  have hSyn0 : Syn₀ ≠ 0 := mul_ne_zero (div_ne_zero (mul_ne_zero hR₀ hCj) hd0) hΔ
  have hSyn1 : Syn₁ ≠ 0 := mul_ne_zero (div_ne_zero (mul_ne_zero hR₁ hCj) hd1) hΔ
  have hρ_eq : ρ = (y₀ + x j_star) / (y₁ + x j_star) := by
    dsimp [ρ, Syn₀, Syn₁]
    field_simp [hd0, hd1, hR₀, hR₁, hCj, hΔ]
  have h1ρ_eq : 1 + ρ = (y₀ + y₁) / (y₁ + x j_star) := by
    rw [hρ_eq]
    field_simp [hd1]
    calc
      (y₁ + x j_star) + (y₀ + x j_star) = (y₀ + y₁) + (x j_star + x j_star) := by ring
      _ = y₀ + y₁ := by rw [add_self_eq_zero_char2, add_zero]
  have h1ρ_ne : 1 + ρ ≠ 0 := by
    rw [h1ρ_eq]
    exact div_ne_zero hy01 hd1
  have hrec : (y₀ + ρ * y₁) / (1 + ρ) = x j_star := by
    rw [div_eq_iff h1ρ_ne, h1ρ_eq, hρ_eq]
    field_simp [hd1]
    have h2 : (2 : F) = 0 := two_eq_zero_char2
    calc
      y₀ * (y₁ + x j_star) + (y₀ + x j_star) * y₁
        = x j_star * (y₀ + y₁) + (2 : F) * (y₀ * y₁) := by ring
      _ = x j_star * (y₀ + y₁) := by rw [h2, zero_mul, add_zero]
  refine ⟨⟨hSyn0, hSyn1⟩, hρ_eq, h1ρ_ne, hrec, ?_⟩
  intro hx j
  rw [hrec]
  exact hx.eq_iff

private lemma one_sub_CX_mul_coeff_succ
    {F : Type*} [CommRing F] (c : F) (p : Polynomial F) (n : ℕ) :
    ((1 - C c * X) * p).coeff (n + 1) = p.coeff (n + 1) - c * p.coeff n := by
  have heq : (1 - C c * X) * p = p - C c * (p * X) := by ring
  rw [heq, coeff_sub, coeff_C_mul, coeff_mul_X]

private lemma coeff_sum_range_C_mul_X_pow
    {F : Type*} [CommRing F] (N : ℕ) (f : ℕ → F) (m : ℕ) :
    (∑ k ∈ Finset.range N, C (f k) * X ^ k).coeff m = if m < N then f m else 0 := by
  rw [finsetSum_coeff]
  have hterm : ∀ k : ℕ, (C (f k) * X ^ k).coeff m = if m = k then f k else 0 := by
    intro k
    rw [coeff_C_mul, coeff_X_pow, mul_ite, mul_one, mul_zero]
  simp_rw [hterm]
  rw [Finset.sum_ite_eq]
  simp [Finset.mem_range]

private lemma recip_locator_geom_coeff
    {ι F : Type*} [DecidableEq ι] [CommRing F] [DecidableEq F]
    (ξ : ι → F) (M : ℕ) (S : Finset ι) :
    ∀ (a : F) (m : ℕ), S.card ≤ m → m < M →
      ((∏ j ∈ S.filter (fun j => ξ j ≠ 0), (1 - C (ξ j) * X)) *
        (∑ k ∈ Finset.range M, C (a ^ k) * X ^ k)).coeff m =
      (∏ j ∈ S, (a - ξ j)) * a ^ (m - S.card) := by
  refine Finset.induction_on S ?_ ?_
  · intro a m _ hmM
    simp only [Finset.filter_empty, Finset.prod_empty, one_mul, Finset.card_empty, Nat.sub_zero]
    rw [coeff_sum_range_C_mul_X_pow]
    simp [hmM]
  · intro j₀ s hj₀ ih a m hcard hmM
    rw [Finset.card_insert_of_notMem hj₀] at hcard ⊢
    rw [Finset.prod_insert hj₀]
    by_cases hξ0 : ξ j₀ = 0
    · rw [Finset.filter_insert]
      simp only [hξ0, ne_eq, not_true_eq_false, ↓reduceIte, sub_zero]
      rw [ih a m (by omega) hmM]
      have hpow : a ^ (m - s.card) = a * a ^ (m - (s.card + 1)) := by
        have hsub : m - s.card = (m - (s.card + 1)) + 1 := by omega
        rw [hsub, pow_succ']
      rw [hpow]
      ring
    · rw [Finset.filter_insert]
      simp only [hξ0, ne_eq, not_false_eq_true, ↓reduceIte]
      rw [Finset.prod_insert (by simp [hj₀]), mul_assoc]
      have hm_pos : 1 ≤ m := by omega
      have hm_eq : m = (m - 1) + 1 := by omega
      conv_lhs => rw [hm_eq]
      rw [one_sub_CX_mul_coeff_succ, ← hm_eq]
      rw [ih a m (by omega) hmM, ih a (m - 1) (by omega) (by omega)]
      have hsub1 : m - s.card = (m - (s.card + 1)) + 1 := by omega
      have hsub2 : m - 1 - s.card = m - (s.card + 1) := by omega
      rw [hsub1, hsub2, pow_succ']
      ring

/-- **Unified Shifted Forney Modified Syndrome Identity (§6.2, Shifted Modified Syndrome):**
Multiplying the truncated syndrome power series $S(z) = \sum_{k < R} S_k z^k$ by the reciprocal
nonzero-point erasure locator $\Gamma(z) = \prod_{j \in I_{\mathrm{er}}, \xi_j \ne 0} (1 - \xi_j z)$
and extracting coefficient $|I_{\mathrm{er}}| + t$ ($|I_{\mathrm{er}}| + t < R$) annihilates all
known erasures—uniformly including any zero-evaluation-point erasure $\xi_{i_0} = 0 \in
\xi(I_{\mathrm{er}})$—and evaluates to $\sum_{i \in E} v_i \Delta_i A_{\mathrm{er}}(\xi_i)
\xi_i^t$. -/
theorem shifted_forney_modified_syndrome_identity
    {ι F : Type*} [DecidableEq ι] [CommRing F] [DecidableEq F]
    (I_er E : Finset ι) (ξ v E_er Δ : ι → F) (R : ℕ) :
    let Γ : Polynomial F :=
      ∏ j ∈ I_er.filter (fun j => ξ j ≠ 0), (1 - Polynomial.C (ξ j) * Polynomial.X)
    let A_er : Polynomial F :=
      ∏ j ∈ I_er, (Polynomial.X - Polynomial.C (ξ j))
    let S_poly : Polynomial F :=
      ∑ k ∈ Finset.range R,
        Polynomial.C ((∑ j ∈ I_er, v j * E_er j * (ξ j) ^ k) +
          (∑ i ∈ E, v i * Δ i * (ξ i) ^ k)) * Polynomial.X ^ k
    ∀ t : ℕ, I_er.card + t < R →
      (Γ * S_poly).coeff (I_er.card + t) =
        ∑ i ∈ E, v i * Δ i * A_er.eval (ξ i) * (ξ i) ^ t := by
  dsimp
  set Γ : Polynomial F := ∏ j ∈ I_er.filter (fun j => ξ j ≠ 0), (1 - C (ξ j) * X)
  set A_er : Polynomial F := ∏ j ∈ I_er, (X - C (ξ j))
  set S_poly : Polynomial F :=
    ∑ k ∈ Finset.range R,
      C ((∑ j ∈ I_er, v j * E_er j * (ξ j) ^ k) + (∑ i ∈ E, v i * Δ i * (ξ i) ^ k)) * X ^ k
  let geom : F → Polynomial F := fun a => ∑ k ∈ Finset.range R, C (a ^ k) * X ^ k
  have hS_decomp : S_poly =
      (∑ j ∈ I_er, C (v j * E_er j) * geom (ξ j)) +
        (∑ i ∈ E, C (v i * Δ i) * geom (ξ i)) := by
    dsimp [S_poly, geom]
    have h1 : (∑ j ∈ I_er, C (v j * E_er j) * ∑ k ∈ Finset.range R, C ((ξ j) ^ k) * X ^ k) =
        ∑ k ∈ Finset.range R, ∑ j ∈ I_er, C (v j * E_er j * (ξ j) ^ k) * X ^ k := by
      simp_rw [Finset.mul_sum, ← mul_assoc, ← C_mul]
      exact Finset.sum_comm
    have h2 : (∑ i ∈ E, C (v i * Δ i) * ∑ k ∈ Finset.range R, C ((ξ i) ^ k) * X ^ k) =
        ∑ k ∈ Finset.range R, ∑ i ∈ E, C (v i * Δ i * (ξ i) ^ k) * X ^ k := by
      simp_rw [Finset.mul_sum, ← mul_assoc, ← C_mul]
      exact Finset.sum_comm
    rw [h1, h2, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl ?_
    intro k _
    simp [map_add, map_sum, Finset.sum_mul, add_mul]
  intro t ht
  rw [hS_decomp, mul_add, coeff_add]
  have her_zero : (Γ * ∑ j ∈ I_er, C (v j * E_er j) * geom (ξ j)).coeff (I_er.card + t) = 0 := by
    rw [Finset.mul_sum, finsetSum_coeff]
    refine Finset.sum_eq_zero ?_
    intro j hj
    have hcomm : Γ * (C (v j * E_er j) * geom (ξ j)) = C (v j * E_er j) * (Γ * geom (ξ j)) := by
      ring
    rw [hcomm, coeff_C_mul]
    have hg := recip_locator_geom_coeff ξ R I_er (ξ j) (I_er.card + t) (by omega) ht
    dsimp [Γ, geom]
    rw [hg]
    have hprod0 : (∏ q ∈ I_er, (ξ j - ξ q)) = 0 :=
      Finset.prod_eq_zero hj (sub_self (ξ j))
    rw [hprod0, zero_mul, mul_zero]
  rw [her_zero, zero_add, Finset.mul_sum, finsetSum_coeff]
  refine Finset.sum_congr rfl ?_
  intro i _
  have hcomm : Γ * (C (v i * Δ i) * geom (ξ i)) = C (v i * Δ i) * (Γ * geom (ξ i)) := by ring
  rw [hcomm, coeff_C_mul]
  have hg := recip_locator_geom_coeff ξ R I_er (ξ i) (I_er.card + t) (by omega) ht
  dsimp [Γ, geom]
  rw [hg, Nat.add_sub_cancel_left]
  have hA_eval : A_er.eval (ξ i) = ∏ q ∈ I_er, (ξ i - ξ q) := by
    dsimp [A_er]
    rw [eval_prod]
    refine Finset.prod_congr rfl ?_
    intro q _
    simp
  rw [hA_eval]
  ring

private lemma one_sub_CX_mul_geom
    {F : Type*} [CommRing F] (a : F) (M : ℕ) :
    (1 - C a * X) * (∑ t ∈ Finset.range M, C (a ^ t) * X ^ t) = 1 - C (a ^ M) * X ^ M := by
  induction M with
  | zero =>
    simp
  | succ M ih =>
    rw [Finset.sum_range_succ, mul_add, ih]
    have hpow : (1 - C a * X) * (C (a ^ M) * X ^ M) =
        C (a ^ M) * X ^ M - C (a ^ (M + 1)) * X ^ (M + 1) := by
      rw [pow_succ, pow_succ, C_mul]
      ring
    rw [hpow]
    ring

private lemma prod_one_sub_CX_degree_le
    {ι F : Type*} [DecidableEq ι] [CommRing F] (S : Finset ι) (ξ : ι → F) :
    (∏ i ∈ S, (1 - C (ξ i) * X)).degree ≤ ((S.card : ℕ) : WithBot ℕ) := by
  refine Finset.induction_on S ?_ ?_
  · simp only [Finset.prod_empty, Finset.card_empty]
    exact degree_one_le
  · intro a s has ih
    rw [Finset.prod_insert has, Finset.card_insert_of_notMem has]
    have hlin : (1 - C (ξ a) * X).degree ≤ (1 : WithBot ℕ) := by
      refine le_trans (degree_sub_le _ _) (max_le (le_trans degree_one_le (by decide)) ?_)
      calc
        (C (ξ a) * X).degree ≤ (C (ξ a)).degree + X.degree := degree_mul_le _ _
        _ ≤ 0 + 1 := add_le_add degree_C_le degree_X_le
        _ = 1 := zero_add 1
    calc
      ((1 - C (ξ a) * X) * ∏ i ∈ s, (1 - C (ξ i) * X)).degree
        ≤ (1 - C (ξ a) * X).degree + (∏ i ∈ s, (1 - C (ξ i) * X)).degree := degree_mul_le _ _
      _ ≤ (1 : WithBot ℕ) + ((s.card : ℕ) : WithBot ℕ) := add_le_add hlin ih
      _ = ((s.card + 1 : ℕ) : WithBot ℕ) := by
        change ((1 + s.card : ℕ) : WithBot ℕ) = ((s.card + 1 : ℕ) : WithBot ℕ)
        congr 1
        omega

private lemma prod_one_sub_CX_coeff_eq_zero_of_gt
    {ι F : Type*} [DecidableEq ι] [CommRing F] (S : Finset ι) (ξ : ι → F)
    {m : ℕ} (hm : S.card < m) :
    (∏ i ∈ S, (1 - C (ξ i) * X)).coeff m = 0 := by
  apply coeff_eq_zero_of_degree_lt
  exact lt_of_le_of_lt (prod_one_sub_CX_degree_le S ξ) (WithBot.coe_lt_coe.mpr hm)

private lemma padded_rev_prod_forward_locator
    {ι F : Type*} [DecidableEq ι] [CommRing F] [DecidableEq F]
    (E : Finset ι) (ξ : ι → F) :
    let σ : Polynomial F := ∏ i ∈ E.filter (fun i => ξ i ≠ 0), (1 - C (ξ i) * X)
    (∑ k ∈ Finset.range (E.card + 1), C (σ.coeff (E.card - k)) * X ^ k) =
      ∏ i ∈ E, (X - C (ξ i)) := by
  dsimp
  refine Finset.induction_on E ?_ ?_
  · simp
  · intro i₀ s hi₀ ih
    rw [Finset.card_insert_of_notMem hi₀, Finset.prod_insert hi₀]
    set σ_s : Polynomial F := ∏ i ∈ s.filter (fun i => ξ i ≠ 0), (1 - C (ξ i) * X)
    have hσ_gt : ∀ m : ℕ, s.card < m → σ_s.coeff m = 0 := by
      intro m hm
      have hle : (s.filter (fun i => ξ i ≠ 0)).card ≤ s.card := Finset.card_filter_le _ _
      exact prod_one_sub_CX_coeff_eq_zero_of_gt _ ξ (lt_of_le_of_lt hle hm)
    by_cases hξ0 : ξ i₀ = 0
    · rw [Finset.filter_insert]
      simp only [hξ0, not_true_eq_false, ↓reduceIte, C_0, sub_zero]
      rw [← ih]
      change (∑ k ∈ Finset.range ((s.card + 1) + 1), C (σ_s.coeff (s.card + 1 - k)) * X ^ k) =
        X * ∑ k ∈ Finset.range (s.card + 1), C (σ_s.coeff (s.card - k)) * X ^ k
      rw [Finset.sum_range_succ']
      simp only [Nat.sub_zero, hσ_gt (s.card + 1) (Nat.lt_succ_self _), C_0, pow_zero, mul_one,
        add_zero, Finset.mul_sum]
      refine Finset.sum_congr rfl ?_
      intro k _
      rw [Nat.succ_sub_succ_eq_sub, pow_succ]
      ring
    · rw [Finset.filter_insert]
      simp only [hξ0, not_false_eq_true, ↓reduceIte]
      rw [Finset.prod_insert (by simp [hi₀]), ← ih]
      set R_s : Polynomial F := ∑ k ∈ Finset.range (s.card + 1), C (σ_s.coeff (s.card - k)) * X ^ k
      change (∑ k ∈ Finset.range ((s.card + 1) + 1),
          C (((1 - C (ξ i₀) * X) * σ_s).coeff (s.card + 1 - k)) * X ^ k) =
        (X - C (ξ i₀)) * R_s
      ext m
      rw [coeff_sum_range_C_mul_X_pow]
      have hRs_coeff : ∀ k : ℕ, R_s.coeff k = if k < s.card + 1 then σ_s.coeff (s.card - k) else 0 :=
        fun k => coeff_sum_range_C_mul_X_pow (s.card + 1) (fun k => σ_s.coeff (s.card - k)) k
      have hrhs : ((X - C (ξ i₀)) * R_s).coeff m =
          (if 0 < m then R_s.coeff (m - 1) else 0) - ξ i₀ * R_s.coeff m := by
        have heq : (X - C (ξ i₀)) * R_s = R_s * X - C (ξ i₀) * R_s := by ring
        rw [heq, coeff_sub, coeff_C_mul]
        rcases m with _ | m'
        · simp
        · simp [coeff_mul_X]
      rw [hrhs]
      by_cases hm_lt : m < s.card + 2
      · simp only [hm_lt, ↓reduceIte]
        rcases eq_or_lt_of_le (Nat.le_of_lt_succ hm_lt) with rfl | hm_le
        · -- m = s.card + 1
          simp only [Nat.sub_self, Nat.add_pos_right _ (by decide : 0 < 1), ↓reduceIte,
            Nat.add_sub_cancel, hRs_coeff s.card, Nat.lt_succ_self,
            hRs_coeff (s.card + 1), lt_self_iff_false, mul_zero, sub_zero]
          have h0 : ((1 - C (ξ i₀) * X) * σ_s).coeff 0 = σ_s.coeff 0 := by
            have heq : (1 - C (ξ i₀) * X) * σ_s = σ_s - C (ξ i₀) * (σ_s * X) := by ring
            rw [heq, coeff_sub, coeff_C_mul, coeff_mul_X_zero, mul_zero, sub_zero]
          exact h0
        · -- m ≤ s.card
          have hpos_sub : s.card + 1 - m = (s.card - m) + 1 := by omega
          rw [hpos_sub, one_sub_CX_mul_coeff_succ]
          rcases m with _ | m'
          · -- m = 0
            simp [hRs_coeff 0, hσ_gt (s.card + 1) (Nat.lt_succ_self _)]
          · -- m = m' + 1 ≤ s.card
            have hm'_lt : m' < s.card + 1 := by omega
            have hm_lt1 : m' + 1 < s.card + 1 := by omega
            simp only [Nat.succ_pos, ↓reduceIte, Nat.add_sub_cancel,
              hRs_coeff m', hm'_lt, hRs_coeff (m' + 1), hm_lt1]
            have hidx : s.card - (m' + 1) + 1 = s.card - m' := by omega
            rw [hidx]
      · simp only [hm_lt, ↓reduceIte]
        have hm_pos : 0 < m := by omega
        have hm1_not : ¬ (m - 1 < s.card + 1) := by omega
        have hm_not : ¬ (m < s.card + 1) := by omega
        simp [hm_pos, hRs_coeff, hm1_not, hm_not]

/-- **Shifted Forney Key Equation & Padded-Reversal Forward Locator (§6.2–§6.3):**
Under the bounded-distance budget $2 |E| + |I_{\mathrm{er}}| \le R$, the reciprocal nonzero-point
error locator $\sigma(z) = \prod_{i \in E, \xi_i \ne 0} (1 - \xi_i z)$ and the shifted modified
syndrome polynomial $\tilde{S}(z) = \sum_{t < R - |I_{\mathrm{er}}|} \Xi_{|I_{\mathrm{er}}| + t}
z^t$ satisfy $\sigma(0) = 1$, the upper degree bounds $\deg \sigma \le |E|$ and $\deg \Omega < |E|$
(equivalently $\le |E| - 1$ when $|E| > 0$), the key equation
$\sigma(z)\,\tilde{S}(z) \equiv \Omega(z) \pmod{z^{R - |I_{\mathrm{er}}|}}$, and the exact
$|E|$-padded reversal identity $\sum_{k=0}^{|E|} \sigma_{|E| - k} X^k = \prod_{i \in E} (X - \xi_i)$.
Because the formal hypotheses permit multiple zero evaluation points, zero weighted amplitudes, and
error/erasure overlap, exact degree $|E| - 1$ and minimal LFSR length $|E|$ are not claimed
unconditionally. -/
theorem shifted_forney_key_equation_and_forward_locator
    {ι F : Type*} [DecidableEq ι] [CommRing F] [DecidableEq F]
    (I_er E : Finset ι) (ξ v E_er Δ : ι → F) (R : ℕ)
    (hbound : 2 * E.card + I_er.card ≤ R) :
    let Γ : Polynomial F :=
      ∏ j ∈ I_er.filter (fun j => ξ j ≠ 0), (1 - Polynomial.C (ξ j) * Polynomial.X)
    let S_poly : Polynomial F :=
      ∑ k ∈ Finset.range R,
        Polynomial.C ((∑ j ∈ I_er, v j * E_er j * (ξ j) ^ k) +
          (∑ i ∈ E, v i * Δ i * (ξ i) ^ k)) * Polynomial.X ^ k
    let S_tilde : Polynomial F :=
      ∑ t ∈ Finset.range (R - I_er.card),
        Polynomial.C ((Γ * S_poly).coeff (I_er.card + t)) * Polynomial.X ^ t
    let σ : Polynomial F :=
      ∏ i ∈ E.filter (fun i => ξ i ≠ 0), (1 - Polynomial.C (ξ i) * Polynomial.X)
    σ.eval 0 = 1 ∧
    σ.degree ≤ (E.card : WithBot ℕ) ∧
    (∃ Ω : Polynomial F,
      Ω.degree < (E.card : WithBot ℕ) ∧
      Polynomial.X ^ (R - I_er.card) ∣ σ * S_tilde - Ω) ∧
    ((∑ k ∈ Finset.range (E.card + 1),
      Polynomial.C (σ.coeff (E.card - k)) * Polynomial.X ^ k) =
      ∏ i ∈ E, (Polynomial.X - Polynomial.C (ξ i))) := by
  dsimp
  set Γ : Polynomial F := ∏ j ∈ I_er.filter (fun j => ξ j ≠ 0), (1 - C (ξ j) * X)
  set A_er : Polynomial F := ∏ j ∈ I_er, (X - C (ξ j))
  set S_poly : Polynomial F :=
    ∑ k ∈ Finset.range R,
      C ((∑ j ∈ I_er, v j * E_er j * (ξ j) ^ k) + (∑ i ∈ E, v i * Δ i * (ξ i) ^ k)) * X ^ k
  set S_tilde : Polynomial F :=
    ∑ t ∈ Finset.range (R - I_er.card), C ((Γ * S_poly).coeff (I_er.card + t)) * X ^ t
  set σ : Polynomial F := ∏ i ∈ E.filter (fun i => ξ i ≠ 0), (1 - C (ξ i) * X)
  have hσ0 : σ.eval 0 = 1 := by
    dsimp [σ]
    rw [eval_prod]
    exact Finset.prod_eq_one (fun i _ => by simp)
  have hσ_deg : σ.degree ≤ (E.card : WithBot ℕ) := by
    refine le_trans (prod_one_sub_CX_degree_le _ ξ) ?_
    exact WithBot.coe_le_coe.mpr (Finset.card_filter_le _ _)
  have hrev := padded_rev_prod_forward_locator E ξ
  refine ⟨hσ0, hσ_deg, ?_, hrev⟩
  have hmod := shifted_forney_modified_syndrome_identity I_er E ξ v E_er Δ R
  let M := R - I_er.card
  let w : ι → F := fun i => v i * Δ i * A_er.eval (ξ i)
  have hSt_eq : S_tilde = ∑ i ∈ E, C (w i) * ∑ t ∈ Finset.range M, C ((ξ i) ^ t) * X ^ t := by
    dsimp [S_tilde, M]
    have hcoeff : ∀ t ∈ Finset.range (R - I_er.card),
        C ((Γ * S_poly).coeff (I_er.card + t)) * X ^ t =
          ∑ i ∈ E, C (w i * (ξ i) ^ t) * X ^ t := by
      intro t ht
      have hlt : I_er.card + t < R := by
        have ht' := Finset.mem_range.mp ht
        omega
      have hm_eq : (Γ * S_poly).coeff (I_er.card + t) = ∑ i ∈ E, w i * (ξ i) ^ t := hmod t hlt
      rw [hm_eq]
      simp [map_sum, Finset.sum_mul]
    rw [Finset.sum_congr rfl hcoeff, Finset.sum_comm]
    refine Finset.sum_congr rfl ?_
    intro i _
    simp_rw [Finset.mul_sum, ← mul_assoc, ← C_mul]
  by_cases hE_empty : E = ∅
  · subst hE_empty
    refine ⟨0, by simp, ?_⟩
    simp at hSt_eq
    rw [hSt_eq, mul_zero, sub_zero]
    exact dvd_zero _
  · have hE_pos : 1 ≤ E.card := Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr hE_empty)
    let σ_erase : ι → Polynomial F :=
      fun i => ∏ j ∈ (E.erase i).filter (fun j => ξ j ≠ 0), (1 - C (ξ j) * X)
    have hσ_factor : ∀ i ∈ E, σ = (1 - C (ξ i) * X) * σ_erase i := by
      intro i hi
      dsimp [σ, σ_erase]
      by_cases hξi : ξ i = 0
      · rw [hξi, C_0, zero_mul, sub_zero, one_mul]
        congr 1
        ext j
        simp only [Finset.mem_filter, Finset.mem_erase]
        constructor
        · rintro ⟨hjE, hj_ne⟩
          refine ⟨⟨?_, hjE⟩, hj_ne⟩
          intro hji
          rw [hji, hξi] at hj_ne
          exact hj_ne rfl
        · rintro ⟨⟨_, hjE⟩, hj_ne⟩
          exact ⟨hjE, hj_ne⟩
      · have hi_filt : i ∈ E.filter (fun j => ξ j ≠ 0) := Finset.mem_filter.mpr ⟨hi, hξi⟩
        rw [← Finset.mul_prod_erase (E.filter (fun j => ξ j ≠ 0)) _ hi_filt]
        congr 1
        congr 1
        ext j
        simp only [Finset.mem_erase, Finset.mem_filter]
        tauto
    let Ω : Polynomial F := ∑ i ∈ E, C (w i) * σ_erase i
    have hΩ_deg : Ω.degree < (E.card : WithBot ℕ) := by
      have hsum_lt : ∀ (S : Finset ι), S ⊆ E →
          (∑ i ∈ S, C (w i) * σ_erase i).degree < (E.card : WithBot ℕ) := by
        intro S
        refine Finset.induction_on S (fun _ => by simp) ?_
        intro i s his ihs hsub
        have hiE : i ∈ E := hsub (Finset.mem_insert_self i s)
        have hsE : s ⊆ E := Finset.Subset.trans (Finset.subset_insert i s) hsub
        rw [Finset.sum_insert his]
        refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ (ihs hsE))
        have hcard_le : ((E.erase i).filter (fun j => ξ j ≠ 0)).card ≤ E.card - 1 := by
          calc
            ((E.erase i).filter (fun j => ξ j ≠ 0)).card ≤ (E.erase i).card :=
              Finset.card_filter_le _ _
            _ = E.card - 1 := Finset.card_erase_of_mem hiE
        have hlt_E : E.card - 1 < E.card := by omega
        calc
          (C (w i) * σ_erase i).degree ≤ (C (w i)).degree + (σ_erase i).degree :=
            degree_mul_le _ _
          _ ≤ 0 + ((E.card - 1 : ℕ) : WithBot ℕ) :=
            add_le_add degree_C_le
              (le_trans (prod_one_sub_CX_degree_le _ ξ) ((WithBot.coe_le_coe (α := ℕ)).mpr hcard_le))
          _ = ((E.card - 1 : ℕ) : WithBot ℕ) := zero_add _
          _ < (E.card : WithBot ℕ) := (WithBot.coe_lt_coe (α := ℕ)).mpr hlt_E
      exact hsum_lt E (Finset.Subset.refl E)
    refine ⟨Ω, hΩ_deg, ?_⟩
    change X ^ M ∣ σ * S_tilde - Ω
    rw [hSt_eq, Finset.mul_sum]
    dsimp [Ω]
    rw [← Finset.sum_sub_distrib]
    refine ⟨-(∑ i ∈ E, C (w i * (ξ i) ^ M) * σ_erase i), ?_⟩
    rw [mul_neg, Finset.mul_sum, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl ?_
    intro i hi
    rw [hσ_factor i hi]
    have hgeom := one_sub_CX_mul_geom (ξ i) M
    calc
      ((1 - C (ξ i) * X) * σ_erase i) * (C (w i) * ∑ t ∈ Finset.range M, C ((ξ i) ^ t) * X ^ t) -
          C (w i) * σ_erase i
        = C (w i) * σ_erase i * ((1 - C (ξ i) * X) * ∑ t ∈ Finset.range M, C ((ξ i) ^ t) * X ^ t) -
            C (w i) * σ_erase i := by ring
      _ = C (w i) * σ_erase i * (1 - C ((ξ i) ^ M) * X ^ M) - C (w i) * σ_erase i := by
          rw [hgeom]
      _ = -(X ^ M * (C (w i * (ξ i) ^ M) * σ_erase i)) := by
          dsimp [w]
          simp only [C_mul]
          ring

/-- **Degree-Graded Basis Zero-Tail Equivalence (§3.2, §6.4):**
For any family of $T$ polynomials $B_0, \dots, B_{T-1}$ with exact degree $\deg B_k = k$ (covering
both unit-normalized and general non-unit-normalized LCH novel basis polynomials
$\{\bar{X}_k\}_{k=0}^{T-1}$ via `novelBasisPoly_degree_and_monic`) and any threshold $m \le T$, a
linear combination $\sum_{k < T} c_k B_k$ has degree strictly less than $m$ if and only if its top
$T - m$ coefficients $c_m, \dots, c_{T-1}$ vanish identically. -/
theorem degreeGradedBasis_top_coeffs_zero_iff
    {T : ℕ} {F : Type*} [Field F]
    (B : Fin T → Polynomial F)
    (hB : ∀ k : Fin T, (B k).degree = ((k : ℕ) : WithBot ℕ))
    (c : Fin T → F) (m : ℕ) (_hm : m ≤ T) :
    (∑ k : Fin T, Polynomial.C (c k) * B k).degree < (m : WithBot ℕ) ↔
      ∀ k : Fin T, m ≤ (k : ℕ) → c k = 0 := by
  classical
  constructor
  · intro hdeg
    by_contra hnot
    have hex : ∃ k : Fin T, m ≤ (k : ℕ) ∧ c k ≠ 0 := by
      by_contra hnone
      apply hnot
      intro k hk
      by_contra hck
      exact hnone ⟨k, hk, hck⟩
    let S_nz : Finset (Fin T) := Finset.univ.filter (fun k => c k ≠ 0)
    have hS_ne : S_nz.Nonempty := by
      rcases hex with ⟨k₀, _, hk₀⟩
      exact ⟨k₀, Finset.mem_filter.mpr ⟨Finset.mem_univ k₀, hk₀⟩⟩
    let kmax : Fin T := S_nz.max' hS_ne
    have hkmax_mem : kmax ∈ S_nz := Finset.max'_mem S_nz hS_ne
    have hckmax : c kmax ≠ 0 := (Finset.mem_filter.mp hkmax_mem).2
    have hmkmax : m ≤ (kmax : ℕ) := by
      rcases hex with ⟨k₀, hmk₀, hk₀⟩
      have hk₀_mem : k₀ ∈ S_nz := Finset.mem_filter.mpr ⟨Finset.mem_univ k₀, hk₀⟩
      have hle : k₀ ≤ kmax := Finset.le_max' S_nz k₀ hk₀_mem
      exact le_trans hmk₀ hle
    have hsum_eq : (∑ k : Fin T, C (c k) * B k) =
        (∑ k ∈ S_nz.erase kmax, C (c k) * B k) + C (c kmax) * B kmax := by
      have h1 : (∑ k : Fin T, C (c k) * B k) = ∑ k ∈ S_nz, C (c k) * B k := by
        symm
        refine Finset.sum_subset (Finset.subset_univ _) ?_
        intro k _ hk_not
        have hck0 : c k = 0 := by
          by_contra hck
          exact hk_not (Finset.mem_filter.mpr ⟨Finset.mem_univ k, hck⟩)
        rw [hck0, C_0, zero_mul]
      rw [h1, ← Finset.add_sum_erase S_nz _ hkmax_mem, add_comm]
    have htop_deg : (C (c kmax) * B kmax).degree = ((kmax : ℕ) : WithBot ℕ) := by
      rw [degree_C_mul hckmax, hB kmax]
    have hlow_deg : (∑ k ∈ S_nz.erase kmax, C (c k) * B k).degree <
        (C (c kmax) * B kmax).degree := by
      rw [htop_deg]
      have haux : ∀ (S : Finset (Fin T)), S ⊆ S_nz.erase kmax →
          (∑ k ∈ S, C (c k) * B k).degree < ((kmax : ℕ) : WithBot ℕ) := by
        intro S
        refine Finset.induction_on S (fun _ => WithBot.bot_lt_coe _) ?_
        intro k s hks ihs hsub
        have hk_er : k ∈ S_nz.erase kmax := hsub (Finset.mem_insert_self k s)
        have hs_er : s ⊆ S_nz.erase kmax := Finset.Subset.trans (Finset.subset_insert k s) hsub
        rw [Finset.sum_insert hks]
        refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ (ihs hs_er))
        have hk_ne : k ≠ kmax := Finset.ne_of_mem_erase hk_er
        have hk_le : k ≤ kmax := Finset.le_max' S_nz k (Finset.mem_of_mem_erase hk_er)
        have hk_lt : (k : ℕ) < (kmax : ℕ) := lt_of_le_of_ne hk_le (fun h => hk_ne (Fin.ext h))
        calc
          (C (c k) * B k).degree ≤ (C (c k)).degree + (B k).degree := degree_mul_le _ _
          _ ≤ 0 + ((k : ℕ) : WithBot ℕ) := add_le_add degree_C_le (le_of_eq (hB k))
          _ = ((k : ℕ) : WithBot ℕ) := zero_add _
          _ < ((kmax : ℕ) : WithBot ℕ) := WithBot.coe_lt_coe.mpr hk_lt
      exact haux (S_nz.erase kmax) (Finset.Subset.refl _)
    rw [hsum_eq, Polynomial.degree_add_eq_right_of_degree_lt hlow_deg, htop_deg] at hdeg
    exact not_le_of_gt hdeg (WithBot.coe_le_coe.mpr hmkmax)
  · intro hzero
    have haux : ∀ (S : Finset (Fin T)),
        (∑ k ∈ S, C (c k) * B k).degree < (m : WithBot ℕ) := by
      intro S
      refine Finset.induction_on S (WithBot.bot_lt_coe m) ?_
      intro k s hks ihs
      rw [Finset.sum_insert hks]
      refine lt_of_le_of_lt (degree_add_le _ _) (max_lt ?_ ihs)
      by_cases hmk : m ≤ (k : ℕ)
      · rw [hzero k hmk, C_0, zero_mul, degree_zero]
        exact WithBot.bot_lt_coe m
      · have hk_lt : (k : ℕ) < m := by omega
        calc
          (C (c k) * B k).degree ≤ (C (c k)).degree + (B k).degree := degree_mul_le _ _
          _ ≤ 0 + ((k : ℕ) : WithBot ℕ) := add_le_add degree_C_le (le_of_eq (hB k))
          _ = ((k : ℕ) : WithBot ℕ) := zero_add _
          _ < (m : WithBot ℕ) := WithBot.coe_lt_coe.mpr hk_lt
    exact haux Finset.univ

/-- **Unified High-Rate Zero-Tail Degree Theorem (Theorem 6.2, §6.4 — Zero-Spillover & Spillover):**
On an additive LCH parent domain $W = V_n$ with Block-0 subspace $B_0 = V_t \subseteq W$ ($t \le n$),
disjoint parity and punctured Block-0 subsets $I_{\mathrm{par}}, I_{\mathrm{punc}} \subseteq B_0$
($R = |I_{\mathrm{par}}|$, covering both Zero-Spillover $I_{\mathrm{punc}} = B_0 \setminus
I_{\mathrm{par}}$ and Spillover $I_{\mathrm{punc}} = \emptyset$), active/shortened partition
$I_{\mathrm{data}} \sqcup I_{\mathrm{short}} = W \setminus (I_{\mathrm{par}} \cup
I_{\mathrm{punc}})$, and dirty supports $U_D \subseteq I_{\mathrm{data}}$, $U_P \subseteq
I_{\mathrm{par}}$ of combined size $u = |U_D| + |U_P| \le R$:
letting $\Lambda_B(X) = \prod_{x \in U_D \cup U_P} (X - x) \prod_{x \in I_{\mathrm{punc}}} (X - x)$
and letting $z(X)$ ($\deg z < |B_0|$) interpolate $\mathrm{Syn}(y)\,\Lambda_B(y)$ on
$y \in I_{\mathrm{par}}$ and $0$ on $B_0 \setminus I_{\mathrm{par}}$, we have
$\deg z < u + (|B_0| - R)$ if and only if $\mathrm{Syn}$ on the clean parities
$V_P = I_{\mathrm{par}} \setminus U_P$ agrees with some error codeword polynomial $P_{\mathrm{err}}$
($\deg P_{\mathrm{err}} < |W| - R - |I_{\mathrm{punc}}|$) whose systematic data support is
contained in $U_D$, with shortened coordinates $I_{\mathrm{short}}$ zero. -/
theorem highRate_zero_tail_degree_iff
    {t n : ℕ} {F : Type*} [Field F] [Algebra (ZMod 2) F] [DecidableEq F]
    (v : ℕ → F) (htn : t ≤ n)
    (hv : LinearIndependent (ZMod 2) (fun i : Fin n => v i))
    (W B₀ : Finset F)
    (hW : (↑W : Set F) = (subspaceSpan v n : Set F))
    (hB₀ : (↑B₀ : Set F) = (subspaceSpan v t : Set F))
    (I_par I_punc I_data I_short U_D U_P : Finset F)
    (hpar_sub : I_par ⊆ B₀) (hpunc_sub : I_punc ⊆ B₀)
    (hpar_punc : Disjoint I_par I_punc)
    (hdata_short : Disjoint I_data I_short)
    (hpart : I_data ∪ I_short = W \ (I_par ∪ I_punc))
    (hUD : U_D ⊆ I_data) (hUP : U_P ⊆ I_par)
    (hu : U_D.card + U_P.card ≤ I_par.card)
    (Syn : F → F) (z : Polynomial F)
    (hz_deg : z.degree < (B₀.card : WithBot ℕ))
    (hz_par : ∀ y ∈ I_par,
      z.eval y = Syn y *
        ((∏ x ∈ U_D ∪ U_P, (Polynomial.X - Polynomial.C x)) *
          (∏ x ∈ I_punc, (Polynomial.X - Polynomial.C x))).eval y)
    (hz_gap : ∀ y ∈ B₀ \ I_par, z.eval y = 0) :
    z.degree < ((U_D.card + U_P.card + (B₀.card - I_par.card) : ℕ) : WithBot ℕ) ↔
      ∃ P_err : Polynomial F,
        P_err.degree < ((W.card - I_par.card - I_punc.card : ℕ) : WithBot ℕ) ∧
        (∀ x ∈ (I_data \ U_D) ∪ I_short, P_err.eval x = 0) ∧
        (∀ y ∈ I_par \ U_P, P_err.eval y = Syn y) := by
  have _ : CharP F 2 := charP_two_of_algebra_zmod2
  -- Subspace inclusion B₀ ⊆ W and exact polynomial factorizations s_n = ∏_W, s_t = ∏_B₀
  have hB₀_sub_W : B₀ ⊆ W := by
    intro y hy
    have hy_set : y ∈ (↑B₀ : Set F) := hy
    rw [hB₀] at hy_set
    have hspan_le : subspaceSpan v t ≤ subspaceSpan v n :=
      Submodule.span_mono (Set.image_mono (Set.Iio_subset_Iio htn))
    have hy_W : y ∈ (↑W : Set F) := by rw [hW]; exact hspan_le hy_set
    exact hy_W
  rcases subspacePoly_ker_and_prod v hv (le_refl n) with ⟨hρ_n, _, _, ⟨S_W, hSW_set, _, hs_n_prod⟩⟩
  rcases subspacePoly_ker_and_prod v hv htn with ⟨hρ_t, _, _, ⟨S_B, hSB_set, _, hs_t_prod⟩⟩
  have hSW_eq : S_W = W := Finset.coe_inj.mp (hSW_set.trans hW.symm)
  have hSB_eq : S_B = B₀ := Finset.coe_inj.mp (hSB_set.trans hB₀.symm)
  rw [hSW_eq] at hs_n_prod
  rw [hSB_eq] at hs_t_prod
  let s_n := subspacePoly v n
  let s_t := subspacePoly v t
  let U_quot : Polynomial F := ∏ x ∈ W \ B₀, (X - C x)
  have hs_n_fac : s_n = s_t * U_quot := by
    dsimp [s_n, s_t, U_quot]
    rw [hs_n_prod, hs_t_prod, ← Finset.prod_union (Finset.disjoint_sdiff)]
    congr 1
    exact (Finset.union_sdiff_of_subset hB₀_sub_W).symm
  have hκ_n_ne : subspaceDerivConst v n ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr (fun k hk => hρ_n k (Finset.mem_range.mp hk))
  have hκ_t_ne : subspaceDerivConst v t ≠ 0 :=
    Finset.prod_ne_zero_iff.mpr (fun k hk => hρ_t k (Finset.mem_range.mp hk))
  let U₀ : F := subspaceDerivConst v n / subspaceDerivConst v t
  have hU₀_ne : U₀ ≠ 0 := div_ne_zero hκ_n_ne hκ_t_ne
  have hU_quot_on_B₀ : ∀ y ∈ B₀, U_quot.eval y = U₀ := by
    intro y hy
    have hst_y : s_t.eval y = 0 := by
      dsimp [s_t]
      rw [hs_t_prod, eval_prod]
      exact Finset.prod_eq_zero hy (by simp)
    have hder_eq : s_n.derivative = s_t.derivative * U_quot + s_t * U_quot.derivative := by
      rw [hs_n_fac, derivative_mul]
    have hdn : s_n.derivative = C (subspaceDerivConst v n) :=
      (subspacePoly_monic_additive_and_deriv v n).2.2.2.2.1
    have hdt : s_t.derivative = C (subspaceDerivConst v t) :=
      (subspacePoly_monic_additive_and_deriv v t).2.2.2.2.1
    rw [hdn, hdt] at hder_eq
    have hev := congrArg (Polynomial.eval y) hder_eq
    simp only [eval_C, eval_add, eval_mul, hst_y, zero_mul, add_zero] at hev
    dsimp [U₀]
    rw [hev, mul_div_cancel_left₀ _ hκ_t_ne]
  have hU_quot_on_diff : ∀ x ∈ W \ B₀, U_quot.eval x = 0 := by
    intro x hx
    dsimp [U_quot]
    rw [eval_prod]
    exact Finset.prod_eq_zero hx (by simp)
  have hU_quot_mon : U_quot.Monic := monic_prod_of_monic _ _ (fun x _ => monic_X_sub_C x)
  have hU_quot_deg : U_quot.natDegree = W.card - B₀.card := by
    dsimp [U_quot]
    rw [natDegree_prod_of_monic _ _ (fun x _ => monic_X_sub_C x)]
    simp only [natDegree_X_sub_C, Finset.sum_const, smul_eq_mul, mul_one]
    have hcard_union : W.card = B₀.card + (W \ B₀).card := by
      conv_lhs => rw [← Finset.union_sdiff_of_subset hB₀_sub_W]
      exact Finset.card_union_of_disjoint Finset.disjoint_sdiff
    omega
  -- Properties of the combined locator Λ_B
  let S_loc : Finset F := (U_D ∪ U_P) ∪ I_punc
  let Λ_B : Polynomial F := (∏ x ∈ U_D ∪ U_P, (X - C x)) * (∏ x ∈ I_punc, (X - C x))
  have hdisj_data_pp : Disjoint I_data (I_par ∪ I_punc) := by
    refine Finset.disjoint_left.mpr (fun x hx_d hx_pp => ?_)
    have hx_in : x ∈ I_data ∪ I_short := Finset.mem_union_left _ hx_d
    rw [hpart] at hx_in
    exact (Finset.mem_sdiff.mp hx_in).2 hx_pp
  have hdisj_UD_UP : Disjoint U_D U_P :=
    Finset.disjoint_left.mpr (fun x hxD hxP =>
      Finset.disjoint_left.mp hdisj_data_pp (hUD hxD) (Finset.mem_union_left _ (hUP hxP)))
  have hdisj_UDUP_punc : Disjoint (U_D ∪ U_P) I_punc := by
    refine Finset.disjoint_left.mpr (fun x hxu hxp => ?_)
    rcases Finset.mem_union.mp hxu with hxD | hxP
    · exact Finset.disjoint_left.mp hdisj_data_pp (hUD hxD) (Finset.mem_union_right _ hxp)
    · exact Finset.disjoint_left.mp hpar_punc (hUP hxP) hxp
  have hΛ_eq_prod : Λ_B = ∏ x ∈ S_loc, (X - C x) := by
    dsimp [Λ_B, S_loc]
    exact (Finset.prod_union hdisj_UDUP_punc).symm
  have hΛ_mon : Λ_B.Monic := by
    rw [hΛ_eq_prod]
    exact monic_prod_of_monic _ _ (fun x _ => monic_X_sub_C x)
  have hS_loc_card : S_loc.card = U_D.card + U_P.card + I_punc.card := by
    dsimp [S_loc]
    rw [Finset.card_union_of_disjoint hdisj_UDUP_punc, Finset.card_union_of_disjoint hdisj_UD_UP]
  have hΛ_deg : Λ_B.natDegree = U_D.card + U_P.card + I_punc.card := by
    rw [hΛ_eq_prod, natDegree_prod_of_monic _ _ (fun x _ => monic_X_sub_C x)]
    simp [hS_loc_card]
  have hΛ_eval_zero_iff : ∀ x : F, Λ_B.eval x = 0 ↔ x ∈ S_loc := by
    intro x
    rw [hΛ_eq_prod, eval_prod, Finset.prod_eq_zero_iff]
    simp [sub_eq_zero]
  have hpar_punc_card : I_par.card + I_punc.card ≤ B₀.card := by
    rw [← Finset.card_union_of_disjoint hpar_punc]
    exact Finset.card_le_card (Finset.union_subset hpar_sub hpunc_sub)
  have hB₀_le_W : B₀.card ≤ W.card := Finset.card_le_card hB₀_sub_W
  -- Two directions of the Zero-Tail equivalence
  constructor
  · intro hz_lt
    -- Construct P_err := C U₀⁻¹ * ((U_quot * z) / Λ_B)
    have hUz_roots : ∀ x ∈ S_loc, (U_quot * z).eval x = 0 := by
      intro x hx
      rw [eval_mul]
      dsimp [S_loc] at hx
      rcases Finset.mem_union.mp hx with hx_u | hx_punc
      · rcases Finset.mem_union.mp hx_u with hx_UD | hx_UP
        · by_cases hxB : x ∈ B₀
          · have hx_not_par : x ∉ I_par := fun hpar =>
              Finset.disjoint_left.mp hdisj_data_pp (hUD hx_UD) (Finset.mem_union_left _ hpar)
            rw [hz_gap x (Finset.mem_sdiff.mpr ⟨hxB, hx_not_par⟩), mul_zero]
          · rw [hU_quot_on_diff x (Finset.mem_sdiff.mpr ⟨by
              have hx_in : x ∈ I_data ∪ I_short := Finset.mem_union_left _ (hUD hx_UD)
              rw [hpart] at hx_in
              exact (Finset.mem_sdiff.mp hx_in).1, hxB⟩), zero_mul]
        · have hx_par : x ∈ I_par := hUP hx_UP
          have hΛ0 : Λ_B.eval x = 0 := (hΛ_eval_zero_iff x).mpr hx
          have hzx : z.eval x = Syn x * Λ_B.eval x := hz_par x hx_par
          rw [hzx, hΛ0, mul_zero, mul_zero]
      · have hx_not_par : x ∉ I_par := Finset.disjoint_right.mp hpar_punc hx_punc
        rw [hz_gap x (Finset.mem_sdiff.mpr ⟨hpunc_sub hx_punc, hx_not_par⟩), mul_zero]
    have hdvd : Λ_B ∣ U_quot * z := by
      rw [hΛ_eq_prod]
      exact prod_X_sub_C_dvd_of_eval_zero S_loc (U_quot * z) hUz_roots
    rcases hdvd with ⟨Q_err, hQ_err⟩
    let P_err : Polynomial F := C U₀⁻¹ * Q_err
    have hP_deg : P_err.degree < ((W.card - I_par.card - I_punc.card : ℕ) : WithBot ℕ) := by
      dsimp [P_err]
      by_cases hQ0 : Q_err = 0
      · rw [hQ0, mul_zero, degree_zero]
        exact WithBot.bot_lt_coe _
      · rw [degree_C_mul (inv_ne_zero hU₀_ne)]
        have hz_ne : z ≠ 0 := by
          intro hz0
          rw [hz0, mul_zero] at hQ_err
          exact hQ0 ((mul_eq_zero.mp hQ_err.symm).resolve_left hΛ_mon.ne_zero)
        have hz_nat : z.natDegree < U_D.card + U_P.card + (B₀.card - I_par.card) :=
          (natDegree_lt_iff_degree_lt hz_ne).mpr hz_lt
        have hUz_ne : U_quot * z ≠ 0 := mul_ne_zero hU_quot_mon.ne_zero hz_ne
        have hdeg_eq : (U_quot * z).natDegree = (U_D.card + U_P.card + I_punc.card) + Q_err.natDegree := by
          rw [hQ_err, natDegree_mul hΛ_mon.ne_zero hQ0, hΛ_deg]
        have hUz_deg : (U_quot * z).natDegree = (W.card - B₀.card) + z.natDegree := by
          rw [natDegree_mul hU_quot_mon.ne_zero hz_ne, hU_quot_deg]
        have hQ_nat : Q_err.natDegree < W.card - I_par.card - I_punc.card := by omega
        exact (natDegree_lt_iff_degree_lt hQ0).mp hQ_nat
    have hP_clean_data : ∀ x ∈ (I_data \ U_D) ∪ I_short, P_err.eval x = 0 := by
      intro x hx
      have hx_Wpp : x ∈ W \ (I_par ∪ I_punc) := by
        rw [← hpart]
        rcases Finset.mem_union.mp hx with h1 | h2
        · exact Finset.mem_union_left _ (Finset.mem_sdiff.mp h1).1
        · exact Finset.mem_union_right _ h2
      have hx_W : x ∈ W := (Finset.mem_sdiff.mp hx_Wpp).1
      have hx_not_pp : x ∉ I_par ∪ I_punc := (Finset.mem_sdiff.mp hx_Wpp).2
      have hx_not_par : x ∉ I_par := fun h => hx_not_pp (Finset.mem_union_left _ h)
      have hx_not_punc : x ∉ I_punc := fun h => hx_not_pp (Finset.mem_union_right _ h)
      have hx_not_UP : x ∉ U_P := fun h => hx_not_par (hUP h)
      have hx_not_UD : x ∉ U_D := by
        rcases Finset.mem_union.mp hx with h1 | h2
        · exact (Finset.mem_sdiff.mp h1).2
        · exact fun h => Finset.disjoint_left.mp hdata_short (hUD h) h2
      have hx_not_loc : x ∉ S_loc := by
        dsimp [S_loc]
        simp [hx_not_UD, hx_not_UP, hx_not_punc]
      have hΛ_ne : Λ_B.eval x ≠ 0 := fun h0 => hx_not_loc ((hΛ_eval_zero_iff x).mp h0)
      have hUz0 : (U_quot * z).eval x = 0 := by
        rw [eval_mul]
        by_cases hxB : x ∈ B₀
        · rw [hz_gap x (Finset.mem_sdiff.mpr ⟨hxB, hx_not_par⟩), mul_zero]
        · rw [hU_quot_on_diff x (Finset.mem_sdiff.mpr ⟨hx_W, hxB⟩), zero_mul]
      rw [hQ_err, eval_mul] at hUz0
      have hQ0 : Q_err.eval x = 0 := (mul_eq_zero.mp hUz0).resolve_left hΛ_ne
      dsimp [P_err]
      rw [eval_mul, eval_C, hQ0, mul_zero]
    have hP_clean_par : ∀ y ∈ I_par \ U_P, P_err.eval y = Syn y := by
      intro y hy
      have hy_par : y ∈ I_par := (Finset.mem_sdiff.mp hy).1
      have hy_not_UP : y ∉ U_P := (Finset.mem_sdiff.mp hy).2
      have hy_not_UD : y ∉ U_D := fun h =>
        Finset.disjoint_left.mp hdisj_data_pp (hUD h) (Finset.mem_union_left _ hy_par)
      have hy_not_punc : y ∉ I_punc := Finset.disjoint_left.mp hpar_punc hy_par
      have hy_not_loc : y ∉ S_loc := by
        dsimp [S_loc]
        simp [hy_not_UD, hy_not_UP, hy_not_punc]
      have hΛ_ne : Λ_B.eval y ≠ 0 := fun h0 => hy_not_loc ((hΛ_eval_zero_iff y).mp h0)
      have hz_y : z.eval y = Syn y * Λ_B.eval y := hz_par y hy_par
      have hev := congrArg (Polynomial.eval y) hQ_err
      rw [eval_mul, eval_mul, hU_quot_on_B₀ y (hpar_sub hy_par), hz_y] at hev
      have hQ_y : Q_err.eval y = U₀ * Syn y :=
        mul_left_cancel₀ hΛ_ne (by linear_combination hev.symm)
      dsimp [P_err]
      rw [eval_mul, eval_C, hQ_y, inv_mul_cancel_left₀ hU₀_ne]
    exact ⟨P_err, hP_deg, hP_clean_data, hP_clean_par⟩
  · rintro ⟨P_err, hP_deg, hP_clean_data, hP_clean_par⟩
    -- P_err * Λ_B vanishes on W \ B₀ and agrees with z on B₀
    have hPΛ_diff : ∀ x ∈ W \ B₀, (P_err * Λ_B).eval x = 0 := by
      intro x hx
      rw [eval_mul]
      have hx_W : x ∈ W := (Finset.mem_sdiff.mp hx).1
      have hx_not_B : x ∉ B₀ := (Finset.mem_sdiff.mp hx).2
      have hx_not_pp : x ∉ I_par ∪ I_punc := by
        intro hpp
        rcases Finset.mem_union.mp hpp with h1 | h2
        · exact hx_not_B (hpar_sub h1)
        · exact hx_not_B (hpunc_sub h2)
      have hx_ds : x ∈ I_data ∪ I_short := by
        rw [hpart]
        exact Finset.mem_sdiff.mpr ⟨hx_W, hx_not_pp⟩
      by_cases hx_UD : x ∈ U_D
      · have h0 : Λ_B.eval x = 0 :=
          (hΛ_eval_zero_iff x).mpr (Finset.mem_union_left _ (Finset.mem_union_left _ hx_UD))
        rw [h0, mul_zero]
      · have hx_clean : x ∈ (I_data \ U_D) ∪ I_short := by
          rcases Finset.mem_union.mp hx_ds with hd | hs
          · exact Finset.mem_union_left _ (Finset.mem_sdiff.mpr ⟨hd, hx_UD⟩)
          · exact Finset.mem_union_right _ hs
        rw [hP_clean_data x hx_clean, zero_mul]
    have hdvd_U : U_quot ∣ P_err * Λ_B :=
      prod_X_sub_C_dvd_of_eval_zero (W \ B₀) (P_err * Λ_B) hPΛ_diff
    rcases hdvd_U with ⟨R_poly, hR_poly⟩
    have hPΛ_on_B₀ : ∀ y ∈ B₀, (P_err * Λ_B).eval y = z.eval y := by
      intro y hy
      rw [eval_mul]
      by_cases hy_par : y ∈ I_par
      · rw [hz_par y hy_par]
        change P_err.eval y * Λ_B.eval y = Syn y * Λ_B.eval y
        by_cases hy_UP : y ∈ U_P
        · have h0 : Λ_B.eval y = 0 :=
            (hΛ_eval_zero_iff y).mpr (Finset.mem_union_left _ (Finset.mem_union_right _ hy_UP))
          rw [h0, mul_zero, mul_zero]
        · rw [hP_clean_par y (Finset.mem_sdiff.mpr ⟨hy_par, hy_UP⟩)]
      · rw [hz_gap y (Finset.mem_sdiff.mpr ⟨hy, hy_par⟩)]
        by_cases hy_punc : y ∈ I_punc
        · have h0 : Λ_B.eval y = 0 :=
            (hΛ_eval_zero_iff y).mpr (Finset.mem_union_right _ hy_punc)
          rw [h0, mul_zero]
        · have hy_ds : y ∈ I_data ∪ I_short := by
            rw [hpart]
            exact Finset.mem_sdiff.mpr ⟨hB₀_sub_W hy, by simp [hy_par, hy_punc]⟩
          by_cases hy_UD : y ∈ U_D
          · have h0 : Λ_B.eval y = 0 :=
              (hΛ_eval_zero_iff y).mpr (Finset.mem_union_left _ (Finset.mem_union_left _ hy_UD))
            rw [h0, mul_zero]
          · have hy_clean : y ∈ (I_data \ U_D) ∪ I_short := by
              rcases Finset.mem_union.mp hy_ds with hd | hs
              · exact Finset.mem_union_left _ (Finset.mem_sdiff.mpr ⟨hd, hy_UD⟩)
              · exact Finset.mem_union_right _ hs
            rw [hP_clean_data y hy_clean, zero_mul]
    have hR_deg_lt :
        R_poly.degree < ((U_D.card + U_P.card + (B₀.card - I_par.card) : ℕ) : WithBot ℕ) := by
      by_cases hR0 : R_poly = 0
      · rw [hR0, degree_zero]
        exact WithBot.bot_lt_coe _
      · have hP_ne : P_err ≠ 0 := by
          intro hP0
          rw [hP0, zero_mul] at hR_poly
          exact hR0 ((mul_eq_zero.mp hR_poly.symm).resolve_left hU_quot_mon.ne_zero)
        have hP_nat : P_err.natDegree < W.card - I_par.card - I_punc.card :=
          (natDegree_lt_iff_degree_lt hP_ne).mpr hP_deg
        have hdeg_eq : (P_err * Λ_B).natDegree = (W.card - B₀.card) + R_poly.natDegree := by
          rw [hR_poly, natDegree_mul hU_quot_mon.ne_zero hR0, hU_quot_deg]
        have hPΛ_deg : (P_err * Λ_B).natDegree =
            P_err.natDegree + (U_D.card + U_P.card + I_punc.card) := by
          rw [natDegree_mul hP_ne hΛ_mon.ne_zero, hΛ_deg]
        have hR_nat : R_poly.natDegree < U_D.card + U_P.card + (B₀.card - I_par.card) := by omega
        exact (natDegree_lt_iff_degree_lt hR0).mp hR_nat
    let z_cand : Polynomial F := C U₀ * R_poly
    have hz_cand_deg :
        z_cand.degree < ((U_D.card + U_P.card + (B₀.card - I_par.card) : ℕ) : WithBot ℕ) := by
      dsimp [z_cand]
      calc
        (C U₀ * R_poly).degree ≤ (C U₀).degree + R_poly.degree := degree_mul_le _ _
        _ ≤ 0 + R_poly.degree := add_le_add degree_C_le (le_refl _)
        _ = R_poly.degree := zero_add _
        _ < ((U_D.card + U_P.card + (B₀.card - I_par.card) : ℕ) : WithBot ℕ) := hR_deg_lt
    have hle_B₀ : U_D.card + U_P.card + (B₀.card - I_par.card) ≤ B₀.card := by omega
    have hz_cand_lt_B₀ : z_cand.degree < (B₀.card : WithBot ℕ) :=
      lt_of_lt_of_le hz_cand_deg ((WithBot.coe_le_coe (α := ℕ)).mpr hle_B₀)
    have hz_eq : z = z_cand := by
      by_contra hne
      have hroots : ∀ y ∈ B₀, (z - z_cand).eval y = 0 := by
        intro y hy
        rw [eval_sub, ← hPΛ_on_B₀ y hy, hR_poly, eval_mul, hU_quot_on_B₀ y hy]
        dsimp [z_cand]
        rw [eval_mul, eval_C, sub_self]
      have hdvd_B₀ : s_t ∣ z - z_cand := by
        dsimp [s_t]
        rw [hs_t_prod]
        exact prod_X_sub_C_dvd_of_eval_zero B₀ (z - z_cand) hroots
      have hst_mon : s_t.Monic := (subspacePoly_monic_additive_and_deriv v t).1
      have hst_card : s_t.natDegree = B₀.card := by
        dsimp [s_t]
        rw [hs_t_prod, natDegree_prod_of_monic _ _ (fun y _ => monic_X_sub_C y)]
        simp
      have hle_deg : B₀.card ≤ (z - z_cand).natDegree := by
        rw [← hst_card]
        exact Polynomial.natDegree_le_of_dvd hdvd_B₀ (sub_ne_zero.mpr hne)
      have hlt_deg : (z - z_cand).degree < (B₀.card : WithBot ℕ) :=
        lt_of_le_of_lt (degree_sub_le z z_cand) (max_lt hz_deg hz_cand_lt_B₀)
      have hlt_nat : (z - z_cand).natDegree < B₀.card :=
        (natDegree_lt_iff_degree_lt (sub_ne_zero.mpr hne)).mpr hlt_deg
      omega
    rwa [hz_eq]

end TowerLchShardEc
