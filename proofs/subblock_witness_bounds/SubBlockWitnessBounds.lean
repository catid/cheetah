module

@[expose] public section

/-!
# Sub-Block Witness Beyond-`⌊R/2⌋` Silent Bit-Rot Healing & Singleton Bounds

Complete Zero-Mathlib (`Init`-only), `0`-`sorry`, `0`-axiom, `0`-`native_decide` proofs of all
6 theorems advertised in `Challenge.lean` for **`Cheetah-RS v3.1` (`CHEETAH_2.1`) Sub-Block
Witness Scrubbing** (`include/cheetah/scrub.h`).
-/

namespace SubBlockWitnessBounds

/-- Count of coordinates `i : Fin N` where `P i = true` (Zero-Mathlib `Init`-only definition). -/
def countTrue : (N : Nat) → (Fin N → Bool) → Nat
  | 0, _ => 0
  | n + 1, P =>
    (if P ⟨0, Nat.zero_lt_succ n⟩ then 1 else 0) +
    countTrue n (fun i => P ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩)

/-- Universal Maximum Distance Separable (`MDS`) code contract of dimension `K` and redundancy `R`
(`N = K + R`, minimum Hamming distance `d_min = R + 1`). -/
def IsMDSCode {α : Type u} [DecidableEq α] (K R : Nat)
    (Code : (Fin (K + R) → α) → Prop) : Prop :=
  (∀ c1 c2 : Fin (K + R) → α,
    Code c1 → Code c2 →
    countTrue (K + R) (fun i => decide (c1 i ≠ c2 i)) ≤ R →
    ∀ i : Fin (K + R), c1 i = c2 i) ∧
  (∀ (Erased : Fin (K + R) → Bool) (target : Fin (K + R) → α),
    countTrue (K + R) Erased = R →
    ∃ c : Fin (K + R) → α, Code c ∧ ∀ i : Fin (K + R), Erased i = false → c i = target i)

/-- Witness soundness on observed `(obsData, obsTag)` relative to true codeword `c`. -/
def WitnessSoundOn {α : Type u} {τ : Type v}
    (N : Nat) (c obsData : Fin N → α) (obsTag : Fin N → τ) (W : Fin N → α → τ) : Prop :=
  ∀ i : Fin N, obsData i ≠ c i → obsTag i ≠ W i (obsData i)

/-! ## Structural Lemmas on `countTrue` -/

private theorem countTrue_congr :
    ∀ {N : Nat} {P Q : Fin N → Bool},
      (∀ i : Fin N, P i = Q i) → countTrue N P = countTrue N Q
  | 0, _, _, _ => rfl
  | n + 1, P, Q, h => by
    dsimp only [countTrue]
    rw [h ⟨0, Nat.zero_lt_succ n⟩]
    rw [countTrue_congr (fun i => h ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩)]

private theorem countTrue_mono :
    ∀ {N : Nat} {P Q : Fin N → Bool},
      (∀ i : Fin N, P i = true → Q i = true) → countTrue N P ≤ countTrue N Q
  | 0, _, _, _ => Nat.le_refl 0
  | n + 1, P, Q, h => by
    dsimp only [countTrue]
    have hHead :
        (if P ⟨0, Nat.zero_lt_succ n⟩ then 1 else 0) ≤
        (if Q ⟨0, Nat.zero_lt_succ n⟩ then 1 else 0) := by
      cases hP0 : P ⟨0, Nat.zero_lt_succ n⟩ with
      | false => exact Nat.zero_le _
      | true =>
        rw [h ⟨0, Nat.zero_lt_succ n⟩ hP0]
        exact Nat.le_refl 1
    have hTail :
        countTrue n (fun i => P ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) ≤
        countTrue n (fun i => Q ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) :=
      countTrue_mono (fun i hPi => h ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩ hPi)
    exact Nat.add_le_add hHead hTail

private theorem countTrue_le_add :
    ∀ {N : Nat} {R P Q : Fin N → Bool},
      (∀ i : Fin N, R i = true → (P i = true ∨ Q i = true)) →
      countTrue N R ≤ countTrue N P + countTrue N Q
  | 0, _, _, _, _ => Nat.le_refl 0
  | n + 1, R, P, Q, h => by
    dsimp only [countTrue]
    have hHead :
        (if R ⟨0, Nat.zero_lt_succ n⟩ then 1 else 0) ≤
        (if P ⟨0, Nat.zero_lt_succ n⟩ then 1 else 0) +
        (if Q ⟨0, Nat.zero_lt_succ n⟩ then 1 else 0) := by
      cases hR0 : R ⟨0, Nat.zero_lt_succ n⟩ with
      | false => exact Nat.zero_le _
      | true =>
        cases h ⟨0, Nat.zero_lt_succ n⟩ hR0 with
        | inl hP0 =>
          rw [hP0]
          change 1 ≤ 1 + (if Q ⟨0, Nat.zero_lt_succ n⟩ = true then 1 else 0)
          omega
        | inr hQ0 =>
          rw [hQ0]
          change 1 ≤ (if P ⟨0, Nat.zero_lt_succ n⟩ = true then 1 else 0) + 1
          omega
    have hTail :
        countTrue n (fun i => R ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) ≤
        countTrue n (fun i => P ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) +
        countTrue n (fun i => Q ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) :=
      countTrue_le_add (fun i hRi => h ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩ hRi)
    omega

private theorem countTrue_eq_zero_of_all_false :
    ∀ {N : Nat} {P : Fin N → Bool},
      (∀ i : Fin N, P i = false) → countTrue N P = 0
  | 0, _, _ => rfl
  | n + 1, P, h => by
    dsimp only [countTrue]
    rw [h ⟨0, Nat.zero_lt_succ n⟩]
    rw [countTrue_eq_zero_of_all_false (N := n)
      (P := fun i => P ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩)
      (fun i => h ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩)]
    rfl

private theorem all_false_of_countTrue_eq_zero :
    ∀ {N : Nat} {P : Fin N → Bool},
      countTrue N P = 0 → ∀ i : Fin N, P i = false
  | 0, _, _, i => Fin.elim0 i
  | n + 1, P, hZero, i => by
    dsimp only [countTrue] at hZero
    cases h0 : P ⟨0, Nat.zero_lt_succ n⟩ with
    | true =>
      rw [h0] at hZero
      change 1 + countTrue n (fun j => P ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩) = 0 at hZero
      omega
    | false =>
      rw [h0] at hZero
      change 0 + countTrue n (fun j => P ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩) = 0 at hZero
      rw [Nat.zero_add] at hZero
      match i with
      | ⟨0, _⟩ => exact h0
      | ⟨k + 1, hk⟩ =>
        exact all_false_of_countTrue_eq_zero hZero ⟨k, Nat.lt_of_succ_lt_succ hk⟩

private theorem exists_drop_one_true :
    ∀ {N m : Nat} (Flagged : Fin N → Bool),
      countTrue N Flagged = m + 1 →
      ∃ (idx : Fin N) (Erased : Fin N → Bool),
        Flagged idx = true ∧
        Erased idx = false ∧
        (∀ i : Fin N, Flagged i = false → Erased i = false) ∧
        countTrue N Erased = m
  | 0, _, _, hCount => nomatch hCount
  | n + 1, m, Flagged, hCount => by
    dsimp only [countTrue] at hCount
    cases h0 : Flagged ⟨0, Nat.zero_lt_succ n⟩ with
    | true =>
      rw [h0] at hCount
      change 1 + countTrue n (fun i => Flagged ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) = m + 1 at hCount
      have hTailCount : countTrue n (fun i => Flagged ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) = m := by
        omega
      let Erased : Fin (n + 1) → Bool := fun i =>
        match i with
        | ⟨0, _⟩ => false
        | ⟨k + 1, hk⟩ => Flagged ⟨k + 1, hk⟩
      refine ⟨⟨0, Nat.zero_lt_succ n⟩, Erased, h0, rfl, ?_, ?_⟩
      · intro i hFi
        match i with
        | ⟨0, _⟩ => rfl
        | ⟨k + 1, _⟩ => exact hFi
      · dsimp only [countTrue, Erased]
        change 0 + countTrue n (fun i => Flagged ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) = m
        rw [Nat.zero_add, hTailCount]
    | false =>
      rw [h0] at hCount
      change 0 + countTrue n (fun i => Flagged ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) = m + 1 at hCount
      rw [Nat.zero_add] at hCount
      obtain ⟨idx', Erased', hFIdx', hEIdx', hSub', hCount'⟩ :=
        exists_drop_one_true (m := m)
          (fun i : Fin n => Flagged ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) hCount
      let Erased : Fin (n + 1) → Bool := fun i =>
        match i with
        | ⟨0, _⟩ => false
        | ⟨k + 1, hk⟩ => Erased' ⟨k, Nat.lt_of_succ_lt_succ hk⟩
      refine ⟨⟨idx'.1 + 1, Nat.succ_lt_succ idx'.2⟩, Erased, hFIdx', ?_, ?_, ?_⟩
      · exact hEIdx'
      · intro i hFi
        match i with
        | ⟨0, _⟩ => rfl
        | ⟨k + 1, hk⟩ => exact hSub' ⟨k, Nat.lt_of_succ_lt_succ hk⟩ hFi
      · dsimp only [countTrue, Erased]
        change 0 + countTrue n (fun j : Fin n => Erased' ⟨j.1, Nat.lt_of_succ_lt_succ (Nat.succ_lt_succ j.2)⟩) = m
        rw [Nat.zero_add]
        have hCongr :
            countTrue n (fun j : Fin n => Erased' ⟨j.1, Nat.lt_of_succ_lt_succ (Nat.succ_lt_succ j.2)⟩) =
            countTrue n Erased' :=
          countTrue_congr (fun _ => rfl)
        rw [hCongr, hCount']

/-! ## Advertised Theorems 1–5 -/

theorem mds_subblock_witness_unique_recovery
    {α : Type u} {τ : Type v} [DecidableEq α] [DecidableEq τ]
    {K R : Nat} {Code : (Fin (K + R) → α) → Prop}
    (hMDS : IsMDSCode K R Code)
    (c obsData cRec : Fin (K + R) → α)
    (obsTag : Fin (K + R) → τ)
    (W : Fin (K + R) → α → τ)
    (hc : Code c)
    (hcRec : Code cRec)
    (hSound : WitnessSoundOn (K + R) c obsData obsTag W)
    (hBudget :
      countTrue (K + R) (fun i => decide (obsData i ≠ c i)) +
      countTrue (K + R) (fun i => decide (obsTag i ≠ W i (c i))) ≤ R)
    (hAgree : ∀ i : Fin (K + R),
      decide (obsTag i ≠ W i (obsData i)) = false → cRec i = obsData i) :
    countTrue (K + R) (fun i => decide (obsTag i ≠ W i (obsData i))) ≤ R ∧
    ∀ i : Fin (K + R), cRec i = c i := by
  have hFlagSub :
      ∀ i : Fin (K + R),
        decide (obsTag i ≠ W i (obsData i)) = true →
        (decide (obsData i ≠ c i) = true ∨ decide (obsTag i ≠ W i (c i)) = true) := by
    intro i hF
    have hTagNe : obsTag i ≠ W i (obsData i) := of_decide_eq_true hF
    by_cases hEq : obsData i = c i
    · right
      apply decide_eq_true
      rw [← hEq]
      exact hTagNe
    · left
      exact decide_eq_true hEq
  have hFlagLeR :
      countTrue (K + R) (fun i => decide (obsTag i ≠ W i (obsData i))) ≤ R :=
    Nat.le_trans (countTrue_le_add hFlagSub) hBudget
  have hDiffSub :
      ∀ i : Fin (K + R),
        decide (cRec i ≠ c i) = true →
        decide (obsTag i ≠ W i (obsData i)) = true := by
    intro i hDiff
    have hRecNe : cRec i ≠ c i := of_decide_eq_true hDiff
    cases hF : decide (obsTag i ≠ W i (obsData i)) with
    | true => rfl
    | false =>
      have hRecObs : cRec i = obsData i := hAgree i hF
      have hObsC : obsData i = c i := by
        by_cases hEq : obsData i = c i
        · exact hEq
        · have hTagNe := hSound i hEq
          have hFTrue : decide (obsTag i ≠ W i (obsData i)) = true := decide_eq_true hTagNe
          rw [hF] at hFTrue
          nomatch hFTrue
      exact False.elim (hRecNe (hRecObs.trans hObsC))
  have hDiffLeR :
      countTrue (K + R) (fun i => decide (cRec i ≠ c i)) ≤ R :=
    Nat.le_trans (countTrue_mono hDiffSub) hFlagLeR
  exact ⟨hFlagLeR, hMDS.1 cRec c hcRec hc hDiffLeR⟩

theorem mds_tag_only_rot_zero_data_rewrite
    {α : Type u} {τ : Type v} [DecidableEq α] [DecidableEq τ]
    {K R : Nat} {Code : (Fin (K + R) → α) → Prop}
    (hMDS : IsMDSCode K R Code)
    (c obsData : Fin (K + R) → α)
    (obsTag : Fin (K + R) → τ)
    (W : Fin (K + R) → α → τ)
    (hc : Code c)
    (hVerify : Code obsData)
    (hSound : WitnessSoundOn (K + R) c obsData obsTag W)
    (hFlagged : countTrue (K + R) (fun i => decide (obsTag i ≠ W i (obsData i))) ≤ R) :
    (∀ i : Fin (K + R), obsData i = c i) ∧
    countTrue (K + R) (fun i => decide (obsData i ≠ c i)) = 0 := by
  have hDataSub :
      ∀ i : Fin (K + R),
        decide (obsData i ≠ c i) = true →
        decide (obsTag i ≠ W i (obsData i)) = true := by
    intro i hNeDec
    exact decide_eq_true (hSound i (of_decide_eq_true hNeDec))
  have hDataLeR :
      countTrue (K + R) (fun i => decide (obsData i ≠ c i)) ≤ R :=
    Nat.le_trans (countTrue_mono hDataSub) hFlagged
  have hEq : ∀ i : Fin (K + R), obsData i = c i :=
    hMDS.1 obsData c hVerify hc hDataLeR
  have hZero : countTrue (K + R) (fun i => decide (obsData i ≠ c i)) = 0 := by
    apply countTrue_eq_zero_of_all_false
    intro i
    simp [hEq i]
  exact ⟨hEq, hZero⟩

theorem mds_singleton_over_radius_ambiguity
    {α : Type u} [DecidableEq α]
    {K R : Nat} {Code : (Fin ((K + 1) + R) → α) → Prop}
    (hMDS : IsMDSCode (K + 1) R Code)
    (s0 s1 : α) (hne : s0 ≠ s1)
    (Flagged : Fin ((K + 1) + R) → Bool)
    (hOver : countTrue ((K + 1) + R) Flagged = R + 1) :
    ∃ c0 c1 : Fin ((K + 1) + R) → α,
      Code c0 ∧ Code c1 ∧
      (∃ i : Fin ((K + 1) + R), c0 i ≠ c1 i) ∧
      (∀ i : Fin ((K + 1) + R), Flagged i = false → c0 i = c1 i) := by
  obtain ⟨idx, Erased, hFIdx, hEIdx, hSub, hCountR⟩ :=
    exists_drop_one_true Flagged hOver
  let t0 : Fin ((K + 1) + R) → α := fun _ => s0
  let t1 : Fin ((K + 1) + R) → α := fun i => if i = idx then s1 else s0
  obtain ⟨c0, hc0, hAgree0⟩ := hMDS.2 Erased t0 hCountR
  obtain ⟨c1, hc1, hAgree1⟩ := hMDS.2 Erased t1 hCountR
  refine ⟨c0, c1, hc0, hc1, ⟨idx, ?_⟩, ?_⟩
  · have h0Idx : c0 idx = s0 := hAgree0 idx hEIdx
    have h1Idx : c1 idx = s1 := by
      have h1 := hAgree1 idx hEIdx
      simp [t1] at h1
      exact h1
    rw [h0Idx, h1Idx]
    exact hne
  · intro i hFi
    have hEi : Erased i = false := hSub i hFi
    have hNeIdx : i ≠ idx := by
      intro hEq
      rw [hEq, hFIdx] at hFi
      nomatch hFi
    have h0i : c0 i = s0 := hAgree0 i hEi
    have h1i : c1 i = s0 := by
      have h1 := hAgree1 i hEi
      simp [t1, hNeIdx] at h1
      exact h1
    exact h0i.trans h1i.symm

theorem cross_lba_promotion_soundness
    {α : Type u} [DecidableEq α]
    {K R : Nat} {Code : (Fin (K + R) → α) → Prop}
    (hMDS : IsMDSCode K R Code)
    (c obsData cRec : Fin (K + R) → α)
    (Suspect : Fin (K + R) → Bool)
    (hc : Code c)
    (hcRec : Code cRec)
    (hSuspectCard : countTrue (K + R) Suspect ≤ R)
    (hCovers : ∀ i : Fin (K + R), obsData i ≠ c i → Suspect i = true)
    (hAgree : ∀ i : Fin (K + R), Suspect i = false → cRec i = obsData i) :
    ∀ i : Fin (K + R), cRec i = c i := by
  have hDiffSub :
      ∀ i : Fin (K + R), decide (cRec i ≠ c i) = true → Suspect i = true := by
    intro i hDiff
    have hRecNe : cRec i ≠ c i := of_decide_eq_true hDiff
    cases hS : Suspect i with
    | true => rfl
    | false =>
      have hRecObs : cRec i = obsData i := hAgree i hS
      have hObsC : obsData i = c i := by
        by_cases hEq : obsData i = c i
        · exact hEq
        · have hSTrue := hCovers i hEq
          rw [hS] at hSTrue
          nomatch hSTrue
      exact False.elim (hRecNe (hRecObs.trans hObsC))
  have hDiffLeR :
      countTrue (K + R) (fun i => decide (cRec i ≠ c i)) ≤ R :=
    Nat.le_trans (countTrue_mono hDiffSub) hSuspectCard
  exact hMDS.1 cRec c hcRec hc hDiffLeR

theorem witness_radius_doubles_bdd_and_wear_bounds :
    (∀ R : Nat, 2 * (R / 2) ≤ R) ∧
    (∀ m : Nat, 2 * ((2 * m) / 2) = 2 * m) ∧
    (∀ m : Nat, 2 * ((2 * m + 1) / 2) < 2 * m + 1) ∧
    (16 * 256 = 4096 ∧ 16 * 200 < 4096) ∧
    ((16 * 1048576) / (4096 + 16) = 4080 ∧ (64 * 1048576) / (4096 + 16) = 16320) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro R; omega
  · intro m; omega
  · intro m; omega
  · omega
  · omega

/-! ## Theorem 6: Constructive `(K + 1, K)` Single-Parity XOR MDS Instantiation -/

private def boolXorFold : (N : Nat) → (Fin N → Bool) → Bool
  | 0, _ => false
  | n + 1, v => bne (v ⟨0, Nat.zero_lt_succ n⟩)
      (boolXorFold n (fun i => v ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩))

private theorem bne_assoc_bool (a b c : Bool) : bne (bne a b) c = bne a (bne b c) := by
  cases a <;> cases b <;> cases c <;> rfl

private theorem bne_self_bool (a : Bool) : bne a a = false := by
  cases a <;> rfl

private theorem bne_false_bool (a : Bool) : bne a false = a := by
  cases a <;> rfl

private theorem false_bne_bool (a : Bool) : bne false a = a := by
  cases a <;> rfl

private theorem eq_of_bne_eq_false (a b : Bool) (h : bne a b = false) : a = b := by
  cases a <;> cases b <;> simp at h ⊢

private theorem boolXorFold_congr :
    ∀ {N : Nat} {u v : Fin N → Bool},
      (∀ i : Fin N, u i = v i) → boolXorFold N u = boolXorFold N v
  | 0, _, _, _ => rfl
  | n + 1, u, v, h => by
    dsimp only [boolXorFold]
    rw [h ⟨0, Nat.zero_lt_succ n⟩]
    rw [boolXorFold_congr (fun i => h ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩)]

private theorem boolXorFold_bne :
    ∀ {N : Nat} (u v : Fin N → Bool),
      boolXorFold N (fun i => bne (u i) (v i)) =
      bne (boolXorFold N u) (boolXorFold N v)
  | 0, _, _ => rfl
  | n + 1, u, v => by
    dsimp only [boolXorFold]
    rw [boolXorFold_bne
      (fun i => u ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩)
      (fun i => v ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩)]
    cases u ⟨0, Nat.zero_lt_succ n⟩ <;>
      cases v ⟨0, Nat.zero_lt_succ n⟩ <;>
      cases boolXorFold n (fun i => u ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) <;>
      cases boolXorFold n (fun i => v ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩) <;>
      rfl

private theorem boolXorFold_eq_false_of_all_false :
    ∀ {N : Nat} (d : Fin N → Bool),
      (∀ i : Fin N, d i = false) → boolXorFold N d = false
  | 0, _, _ => rfl
  | n + 1, d, h => by
    dsimp only [boolXorFold]
    rw [h ⟨0, Nat.zero_lt_succ n⟩]
    rw [boolXorFold_eq_false_of_all_false
      (fun i => d ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩)
      (fun i => h ⟨i.1 + 1, Nat.succ_lt_succ i.2⟩)]
    rfl

private theorem all_false_of_xorFold_zero_and_le_one :
    ∀ {N : Nat} (d : Fin N → Bool),
      boolXorFold N d = false →
      countTrue N d ≤ 1 →
      ∀ i : Fin N, d i = false
  | 0, _, _, _, i => Fin.elim0 i
  | n + 1, d, hSum, hLe, i => by
    dsimp only [boolXorFold] at hSum
    dsimp only [countTrue] at hLe
    cases hd0 : d ⟨0, Nat.zero_lt_succ n⟩ with
    | true =>
      rw [hd0] at hSum hLe
      change 1 + countTrue n (fun j => d ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩) ≤ 1 at hLe
      have hTailZero : countTrue n (fun j => d ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩) = 0 := by
        omega
      have hTailFalse := all_false_of_countTrue_eq_zero hTailZero
      have hFoldTail := boolXorFold_eq_false_of_all_false
        (fun j => d ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩) hTailFalse
      rw [hFoldTail] at hSum
      nomatch hSum
    | false =>
      rw [hd0] at hSum hLe
      rw [false_bne_bool] at hSum
      change 0 + countTrue n (fun j => d ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩) ≤ 1 at hLe
      rw [Nat.zero_add] at hLe
      match i with
      | ⟨0, _⟩ => exact hd0
      | ⟨k + 1, hk⟩ =>
        exact all_false_of_xorFold_zero_and_le_one
          (fun j => d ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩) hSum hLe
          ⟨k, Nat.lt_of_succ_lt_succ hk⟩

private theorem exists_xorFold_eq_goal :
    ∀ {N : Nat} (Erased : Fin N → Bool) (target : Fin N → Bool) (goal : Bool),
      countTrue N Erased = 1 →
      ∃ c : Fin N → Bool,
        boolXorFold N c = goal ∧
        ∀ i : Fin N, Erased i = false → c i = target i
  | 0, _, _, _, hCount => nomatch hCount
  | n + 1, Erased, target, goal, hCount => by
    dsimp only [countTrue] at hCount
    cases h0 : Erased ⟨0, Nat.zero_lt_succ n⟩ with
    | true =>
      let tailTarget : Fin n → Bool := fun j => target ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩
      let c : Fin (n + 1) → Bool := fun i =>
        match i with
        | ⟨0, _⟩ => bne goal (boolXorFold n tailTarget)
        | ⟨k + 1, hk⟩ => target ⟨k + 1, hk⟩
      refine ⟨c, ?_, ?_⟩
      · dsimp only [boolXorFold, c]
        have hCongr :
            boolXorFold n (fun j : Fin n => target ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩) =
            boolXorFold n tailTarget := rfl
        rw [hCongr, bne_assoc_bool, bne_self_bool, bne_false_bool]
      · intro i hEi
        match i with
        | ⟨0, _⟩ =>
          rw [h0] at hEi
          nomatch hEi
        | ⟨k + 1, _⟩ => rfl
    | false =>
      rw [h0] at hCount
      change 0 + countTrue n (fun j => Erased ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩) = 1 at hCount
      rw [Nat.zero_add] at hCount
      obtain ⟨c', hSum', hAgree'⟩ := exists_xorFold_eq_goal
        (fun j : Fin n => Erased ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩)
        (fun j : Fin n => target ⟨j.1 + 1, Nat.succ_lt_succ j.2⟩)
        (bne (target ⟨0, Nat.zero_lt_succ n⟩) goal)
        hCount
      let c : Fin (n + 1) → Bool := fun i =>
        match i with
        | ⟨0, _⟩ => target ⟨0, Nat.zero_lt_succ n⟩
        | ⟨k + 1, hk⟩ => c' ⟨k, Nat.lt_of_succ_lt_succ hk⟩
      refine ⟨c, ?_, ?_⟩
      · dsimp only [boolXorFold, c]
        have hCongr :
            boolXorFold n (fun j : Fin n => c' ⟨j.1, Nat.lt_of_succ_lt_succ (Nat.succ_lt_succ j.2)⟩) =
            boolXorFold n c' :=
          boolXorFold_congr (fun _ => rfl)
        rw [hCongr, hSum', ← bne_assoc_bool, bne_self_bool, false_bne_bool]
      · intro i hEi
        match i with
        | ⟨0, _⟩ => rfl
        | ⟨k + 1, hk⟩ => exact hAgree' ⟨k, Nat.lt_of_succ_lt_succ hk⟩ hEi

theorem nonvacuous_parity_mds_witness_instantiation (K : Nat) :
    ∃ Code : (Fin (K + 1) → Bool) → Prop,
      IsMDSCode K 1 Code ∧ (1 / 2 = 0) := by
  refine ⟨fun c => boolXorFold (K + 1) c = false, ⟨?_, ?_⟩, rfl⟩
  · intro c1 c2 hc1 hc2 hDiff i
    let d : Fin (K + 1) → Bool := fun j => bne (c1 j) (c2 j)
    have hdFold : boolXorFold (K + 1) d = false := by
      dsimp [d]
      rw [boolXorFold_bne, hc1, hc2]
      rfl
    have hCongrCount :
        countTrue (K + 1) d = countTrue (K + 1) (fun j => decide (c1 j ≠ c2 j)) := by
      apply countTrue_congr
      intro j
      dsimp [d]
      cases c1 j <;> cases c2 j <;> rfl
    have hdLe : countTrue (K + 1) d ≤ 1 := by
      rw [hCongrCount]
      exact hDiff
    have hdZero : d i = false :=
      all_false_of_xorFold_zero_and_le_one d hdFold hdLe i
    exact eq_of_bne_eq_false (c1 i) (c2 i) hdZero
  · intro Erased target hCount
    exact exists_xorFold_eq_goal Erased target false hCount

end SubBlockWitnessBounds
