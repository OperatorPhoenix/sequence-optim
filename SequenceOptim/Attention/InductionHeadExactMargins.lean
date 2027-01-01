import SequenceOptim.Attention.InContextInductionHeadCircuit

/-! # Exact margins and the full attention row of the induction-head circuit

For the specified two-layer circuit with one earlier match, compute the target's
layer-two logit gap over every competing position and its complete softmax row.
The exact improvement over the effective-margin lower bound is quantified below. -/

set_option autoImplicit false

open scoped BigOperators

namespace SequenceOptim.Attention.InductionHeadExactMargins

open SequenceOptim.Attention.InContextInductionHeadCircuit
open AlgebraicInference.Foundations

/-- Inner-product count: reading a one-hot token direction out of a weighted sum of one-hot
embeddings returns the total weight of the positions that carry that token. -/
theorem tokEmbed_inner_weighted_sum {V : Type*} [Fintype V] [DecidableEq V] {T : ℕ}
    (w : Fin T → ℝ) (tok : Fin T → V) (a : V) :
    inner ℝ (tokEmbed a) (∑ j : Fin T, w j • tokEmbed (tok j)) =
      ∑ j : Fin T, w j * (if a = tok j then 1 else 0) := by
  simp only [inner_sum, real_inner_smul_right, tokEmbed_inner]

/-- Exact layer-1 previous-token attention row at any position t > 0: one raised key among T. -/
theorem prevAttn_closed_form {T : ℕ} (β₁ Δ_pos : ℝ) (t : Fin T) (ht : 0 < t.val) (j : Fin T) :
    prevAttn β₁ Δ_pos t j =
      (if j.val + 1 = t.val then Real.exp (β₁ * Δ_pos) else 1) /
        (((T : ℝ) - 1) + Real.exp (β₁ * Δ_pos)) := by
  have htlt := t.isLt
  unfold prevAttn AlgebraicInference.Foundations.LogSumExpAndMass.softmax
  have hnum : ∀ k : Fin T, Real.exp (β₁ * prevPosScore Δ_pos t k) =
      1 + (if k = (⟨t.val - 1, by omega⟩ : Fin T) then Real.exp (β₁ * Δ_pos) - 1 else 0) := by
    intro k
    unfold prevPosScore
    by_cases hk : k.val + 1 = t.val
    · have hk' : k = (⟨t.val - 1, by omega⟩ : Fin T) := by
        apply Fin.ext; simp only []; omega
      rw [if_pos hk, if_pos hk']; ring
    · have hk' : k ≠ (⟨t.val - 1, by omega⟩ : Fin T) := by
        intro h; apply hk; rw [h]; simp only []; omega
      rw [if_neg hk, if_neg hk', mul_zero, Real.exp_zero, add_zero]
  have hden : ∑ k : Fin T, Real.exp (β₁ * prevPosScore Δ_pos t k) =
      ((T : ℝ) - 1) + Real.exp (β₁ * Δ_pos) := by
    simp_rw [hnum]
    rw [Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ, if_pos (Finset.mem_univ _),
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    ring
  rw [hden]
  congr 1
  unfold prevPosScore
  by_cases hj : j.val + 1 = t.val
  · rw [if_pos hj, if_pos hj]
  · rw [if_neg hj, if_neg hj, mul_zero, Real.exp_zero]

/-- C1: exact closed form of the finite-temperature two-layer K-composition logits and of the
target attention mass (prompt-independent under the unique-occurrence hypotheses). -/
theorem two_layer_induction_exact_kcomp_closed_form {V : Type*} [Fintype V] [DecidableEq V]
    {T : ℕ} (hT : 3 ≤ T) (β₁ β₂ Δ_pos Δ_tok : ℝ)
    (tok : Fin T → V) (p : Fin T) (hp : p.val + 1 < T - 1)
    (hmatch : tok p = tok ⟨T - 1, by omega⟩)
    (huniq : ∀ j : Fin T, j.val < T - 1 → j ≠ p → tok j ≠ tok ⟨T - 1, by omega⟩) :
    let s : Fin T := ⟨p.val + 1, by omega⟩
    let E : ℝ := Real.exp (β₁ * Δ_pos)
    let Z : ℝ := ((T : ℝ) - 1) + E
    SequenceOptim.Attention.InContextInductionHeadCircuit.kCompLogit (by omega) β₁ Δ_pos Δ_tok tok s =
        Δ_tok * (E + 1) / Z ∧
      (∀ j : Fin T, j ≠ s → 0 < j.val →
        SequenceOptim.Attention.InContextInductionHeadCircuit.kCompLogit (by omega) β₁ Δ_pos Δ_tok tok j =
          2 * Δ_tok / Z) ∧
      SequenceOptim.Attention.InContextInductionHeadCircuit.kCompLogit (by omega) β₁ Δ_pos Δ_tok tok
          ⟨0, by omega⟩ = 0 ∧
      SequenceOptim.Attention.InContextInductionHeadCircuit.inductionAttn (by omega) β₁ β₂ Δ_pos Δ_tok tok s =
        1 / (1 + ((T : ℝ) - 2) * Real.exp (-(β₂ * (Δ_tok * (E - 1) / Z))) +
          Real.exp (-(β₂ * (Δ_tok * (E + 1) / Z)))) := by
  intro s E Z
  have hsval : s.val = p.val + 1 := rfl
  have hlogit_eq : ∀ t : Fin T,
      kCompLogit (by omega) β₁ Δ_pos Δ_tok tok t =
        Δ_tok * inner ℝ (tokEmbed (tok ⟨T - 1, by omega⟩)) (layer1State β₁ Δ_pos tok t).2 := fun t => by
    unfold kCompLogit; rw [real_inner_smul_left]; rfl
  -- the query token is carried by exactly the two positions p and T - 1
  have hpos : ∀ t : Fin T, 0 < t.val →
      kCompLogit (by omega) β₁ Δ_pos Δ_tok tok t =
        Δ_tok * (prevAttn β₁ Δ_pos t p + prevAttn β₁ Δ_pos t ⟨T - 1, by omega⟩) := by
    intro t ht
    rw [hlogit_eq t]
    simp only [layer1State, ht, ↓reduceIte]
    rw [tokEmbed_inner_weighted_sum]
    congr 1
    have hne : p ≠ (⟨T - 1, by omega⟩ : Fin T) := by
      intro h; have := congrArg Fin.val h; simp only [] at this; omega
    rw [Fintype.sum_eq_add p ⟨T - 1, by omega⟩ hne]
    · rw [if_pos hmatch.symm, if_pos rfl, mul_one, mul_one]
    · rintro x ⟨hxp, hxl⟩
      have hxlt : x.val < T - 1 := by
        have h1 := x.isLt
        have h2 : x.val ≠ T - 1 := fun h => hxl (Fin.ext h)
        omega
      rw [if_neg (fun h => huniq x hxlt hxp h.symm), mul_zero]
  have hs : kCompLogit (by omega) β₁ Δ_pos Δ_tok tok s = Δ_tok * (E + 1) / Z := by
    rw [hpos s (by omega), prevAttn_closed_form β₁ Δ_pos s (by omega),
      prevAttn_closed_form β₁ Δ_pos s (by omega), if_pos hsval.symm,
      if_neg (by simp only []; omega)]
    ring
  have hoth : ∀ j : Fin T, j ≠ s → 0 < j.val →
      kCompLogit (by omega) β₁ Δ_pos Δ_tok tok j = 2 * Δ_tok / Z := by
    intro j hjs hj0
    have hjlt := j.isLt
    have h1 : ¬ (p.val + 1 = j.val) := fun h => hjs (Fin.ext (by rw [hsval]; exact h.symm))
    rw [hpos j hj0, prevAttn_closed_form β₁ Δ_pos j hj0, prevAttn_closed_form β₁ Δ_pos j hj0,
      if_neg h1, if_neg (by simp only []; omega)]
    ring
  have hzero : kCompLogit (by omega) β₁ Δ_pos Δ_tok tok ⟨0, by omega⟩ = 0 := by
    rw [hlogit_eq]
    simp [layer1State]
  refine ⟨hs, hoth, hzero, ?_⟩
  -- the layer-2 softmax: one target key, one zero key, T - 2 equal distractors
  unfold inductionAttn AlgebraicInference.Foundations.LogSumExpAndMass.softmax
  set a : ℝ := Real.exp (β₂ * (Δ_tok * (E + 1) / Z)) with ha
  set c : ℝ := Real.exp (β₂ * (2 * Δ_tok / Z)) with hc
  have ha_pos : 0 < a := Real.exp_pos _
  have hs0 : s ≠ (⟨0, by omega⟩ : Fin T) := by
    intro h; have := congrArg Fin.val h; simp only [] at this; omega
  have hterm : ∀ j : Fin T, Real.exp (β₂ * kCompLogit (by omega) β₁ Δ_pos Δ_tok tok j) =
      c + (if j = s then a - c else 0) + (if j = (⟨0, by omega⟩ : Fin T) then 1 - c else 0) := by
    intro j
    by_cases hjs : j = s
    · rw [hjs, if_pos rfl, if_neg hs0, hs]; ring
    · by_cases hj0 : j = (⟨0, by omega⟩ : Fin T)
      · rw [if_neg hjs, if_pos hj0, hj0, hzero, mul_zero, Real.exp_zero]; ring
      · have hjpos : 0 < j.val := by
          rcases Nat.eq_zero_or_pos j.val with h | h
          · exact absurd (Fin.ext h) hj0
          · exact h
        rw [if_neg hjs, if_neg hj0, hoth j hjs hjpos]; ring
  have hden : ∑ j : Fin T, Real.exp (β₂ * kCompLogit (by omega) β₁ Δ_pos Δ_tok tok j) =
      a + 1 + ((T : ℝ) - 2) * c := by
    simp_rw [hterm]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ,
      Finset.sum_ite_eq' Finset.univ, if_pos (Finset.mem_univ _), if_pos (Finset.mem_univ _),
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  have hinv : Real.exp (-(β₂ * (Δ_tok * (E + 1) / Z))) = a⁻¹ := by
    rw [ha, Real.exp_neg]
  have hgap : Real.exp (-(β₂ * (Δ_tok * (E - 1) / Z))) = c * a⁻¹ := by
    rw [← hinv, hc, ← Real.exp_add]
    congr 1; ring
  have hrw : 1 + ((T : ℝ) - 2) * (c * a⁻¹) + a⁻¹ = (a + 1 + ((T : ℝ) - 2) * c) / a := by
    field_simp
    ring
  rw [hden, hs, ← ha, hinv, hgap, hrw, one_div, inv_div]

/-- Any two entries of a softmax row differ by the exponential of their scaled logit gap. -/
theorem softmax_entry_ratio {ι : Type*} [Fintype ι] (β : ℝ) (z : ι → ℝ) (i j : ι) :
    AlgebraicInference.Foundations.LogSumExpAndMass.softmax β z j =
      AlgebraicInference.Foundations.LogSumExpAndMass.softmax β z i * Real.exp (β * (z j - z i)) := by
  unfold AlgebraicInference.Foundations.LogSumExpAndMass.softmax
  have h : β * z i + β * (z j - z i) = β * z j := by ring
  rw [div_mul_eq_mul_div, ← Real.exp_add, h]

/-- Exact margins, the full layer-2 attention row, and the exact shortfall of the owned
effective margin. -/
theorem two_layer_induction_exact_margins_and_full_row {V : Type*} [Fintype V] [DecidableEq V]
    {T : ℕ} (hT : 3 ≤ T) (β₁ β₂ Δ_pos Δ_tok : ℝ)
    (tok : Fin T → V) (p : Fin T) (hp : p.val + 1 < T - 1)
    (hmatch : tok p = tok ⟨T - 1, by omega⟩)
    (huniq : ∀ j : Fin T, j.val < T - 1 → j ≠ p → tok j ≠ tok ⟨T - 1, by omega⟩) :
    let s : Fin T := ⟨p.val + 1, by omega⟩
    let E : ℝ := Real.exp (β₁ * Δ_pos)
    let Z : ℝ := ((T : ℝ) - 1) + E
    let g : ℝ := Δ_tok * (E - 1) / Z
    let l : ℝ := Δ_tok * (E + 1) / Z
    let D : ℝ := 1 + ((T : ℝ) - 2) * Real.exp (-(β₂ * g)) + Real.exp (-(β₂ * l))
    (∀ j : Fin T, j ≠ s → 0 < j.val →
      kCompLogit (by omega) β₁ Δ_pos Δ_tok tok s - kCompLogit (by omega) β₁ Δ_pos Δ_tok tok j = g) ∧
    kCompLogit (by omega) β₁ Δ_pos Δ_tok tok s -
        kCompLogit (by omega) β₁ Δ_pos Δ_tok tok ⟨0, by omega⟩ = l ∧
    inductionAttn (by omega) β₁ β₂ Δ_pos Δ_tok tok s = 1 / D ∧
    (∀ j : Fin T, j ≠ s → 0 < j.val →
      inductionAttn (by omega) β₁ β₂ Δ_pos Δ_tok tok j = Real.exp (-(β₂ * g)) / D) ∧
    inductionAttn (by omega) β₁ β₂ Δ_pos Δ_tok tok ⟨0, by omega⟩ = Real.exp (-(β₂ * l)) / D ∧
    Δ_tok * (1 - 2 * prevLeakage T β₁ Δ_pos) = g - Δ_tok * ((T : ℝ) - 2) / Z ∧
    (0 < Δ_tok → Δ_tok * (1 - 2 * prevLeakage T β₁ Δ_pos) < g) := by
  intro s E Z g l D
  have hT3 : (3 : ℝ) ≤ (T : ℝ) := Nat.ofNat_le_cast.mpr hT
  have hZpos : 0 < Z := by
    have : 0 < E := Real.exp_pos _
    show 0 < ((T : ℝ) - 1) + E
    linarith
  have h := two_layer_induction_exact_kcomp_closed_form hT β₁ β₂ Δ_pos Δ_tok tok p hp hmatch huniq
  have hs : kCompLogit (by omega) β₁ Δ_pos Δ_tok tok s = l := h.1
  have hoth : ∀ j : Fin T, j ≠ s → 0 < j.val →
      kCompLogit (by omega) β₁ Δ_pos Δ_tok tok j = 2 * Δ_tok / Z := h.2.1
  have hzero : kCompLogit (by omega) β₁ Δ_pos Δ_tok tok ⟨0, by omega⟩ = 0 := h.2.2.1
  have hattn : inductionAttn (by omega) β₁ β₂ Δ_pos Δ_tok tok s = 1 / D := h.2.2.2
  have hratio : ∀ j : Fin T, inductionAttn (by omega) β₁ β₂ Δ_pos Δ_tok tok j =
      inductionAttn (by omega) β₁ β₂ Δ_pos Δ_tok tok s *
        Real.exp (β₂ * (kCompLogit (by omega) β₁ Δ_pos Δ_tok tok j -
          kCompLogit (by omega) β₁ Δ_pos Δ_tok tok s)) :=
    fun j => softmax_entry_ratio β₂ _ s j
  have hgl : 2 * Δ_tok / Z - l = -g := by
    show 2 * Δ_tok / Z - Δ_tok * (E + 1) / Z = -(Δ_tok * (E - 1) / Z)
    ring
  have hshort : Δ_tok * (1 - 2 * prevLeakage T β₁ Δ_pos) = g - Δ_tok * ((T : ℝ) - 2) / Z := by
    rw [prevLeakage_eq_exp_form (by omega)]
    show Δ_tok * (1 - 2 * (((T : ℝ) - 1) / Z)) = Δ_tok * (E - 1) / Z - Δ_tok * ((T : ℝ) - 2) / Z
    have hZdef : Z = ((T : ℝ) - 1) + E := rfl
    field_simp
    rw [hZdef]
    ring
  refine ⟨fun j hjs hj0 => ?_, ?_, hattn, fun j hjs hj0 => ?_, ?_, hshort, fun hΔt => ?_⟩
  · rw [hs, hoth j hjs hj0]; linarith
  · rw [hs, hzero, sub_zero]
  · rw [hratio j, hattn, hs, hoth j hjs hj0, hgl]
    have h1 : β₂ * -g = -(β₂ * g) := by ring
    rw [h1]; ring
  · rw [hratio, hattn, hs, hzero]
    have h1 : β₂ * (0 - l) = -(β₂ * l) := by ring
    rw [h1]; ring
  · rw [hshort]
    have h1 : 0 < Δ_tok * ((T : ℝ) - 2) / Z := div_pos (mul_pos hΔt (by linarith)) hZpos
    linarith

#print axioms two_layer_induction_exact_margins_and_full_row

end SequenceOptim.Attention.InductionHeadExactMargins
