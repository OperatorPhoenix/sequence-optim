import SequenceOptim.Training.ChinchillaScalingComputeOptimality.AMGMAndScaling

/-!
# Exact Chinchilla Over-Training Excess Symmetry

General asymmetric excess ratio under compute-preserving allocation shift `(N*, D*) ↦ (r N*, D*/r)`,
exact symmetric-exponent excess `(r^{α/2} - r^{-α/2})² / 2` (structural AM-GM twin of
`RectangularLoRANoisePenalty`), strict positivity iff `r ≠ 1`, and exact `r ↔ r⁻¹` symmetry.
-/

namespace SequenceOptim.Training.ChinchillaScalingComputeOptimality

set_option autoImplicit false

noncomputable section

section OverTrainingExcess

/-- Shifting compute allocation `(N*, D*) ↦ (r N*, D* / r)` (`r > 0`) preserves `κ N D = C`. -/
theorem chinchilla_overtraining_budget_preserved {A B α β κ C r : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C) (hr : 0 < r) :
    κ * (r * chinchillaOptN A B α β κ C) * (chinchillaOptD A B α β κ C / r) = C := by
  have hbud := chinchillaOpt_budget hA hB hα hβ hκ hC
  field_simp [hr.ne']; linarith

/-- **General Asymmetric Over-Training Excess Ratio:**
For ANY exponents `α, β > 0` and allocation ratio `r > 0` (`N = r N*, D = D* / r`),
`L_red(r N*, D* / r) / L_red* = (β / (α + β)) r^{-α} + (α / (α + β)) r^{β} ≥ 1`, with equality
**if and only if** `r = 1`. -/
theorem chinchilla_general_asymmetric_excess_ratio {A B α β κ C r : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C) (hr : 0 < r) :
    let Nopt := chinchillaOptN A B α β κ C
    let Dopt := chinchillaOptD A B α β κ C
    let Lopt := chinchillaMinReducible A B α β κ C
    chinchillaReducibleLoss A B α β (r * Nopt) (Dopt / r) / Lopt =
        (β / (α + β)) * r ^ (-α) + (α / (α + β)) * r ^ β ∧
      1 ≤ chinchillaReducibleLoss A B α β (r * Nopt) (Dopt / r) / Lopt ∧
      (chinchillaReducibleLoss A B α β (r * Nopt) (Dopt / r) / Lopt = 1 ↔ r = 1) := by
  intro Nopt Dopt Lopt
  have hN := chinchillaOptN_pos hA hB hα hβ hκ hC
  have hD := chinchillaOptD_pos hA hB hα hβ hκ hC
  have hL := chinchillaMinReducible_pos hA hB hα hβ hκ hC
  have hαβ : 0 < α + β := by linarith
  have hbal := chinchillaOpt_balance hA hB hα hβ hκ hC
  have hatt : A * Nopt ^ (-α) + B * Dopt ^ (-β) = Lopt :=
    chinchillaOpt_attains_min hA hB hα hβ hκ hC
  have htermA : A * Nopt ^ (-α) = (β / (α + β)) * Lopt := by
    field_simp [hαβ.ne']; nlinarith
  have htermB : B * Dopt ^ (-β) = (α / (α + β)) * Lopt := by
    field_simp [hαβ.ne']; nlinarith
  have hratio :
      chinchillaReducibleLoss A B α β (r * Nopt) (Dopt / r) / Lopt =
        (β / (α + β)) * r ^ (-α) + (α / (α + β)) * r ^ β := by
    rw [div_eq_iff hL.ne']
    unfold chinchillaReducibleLoss
    rw [Real.mul_rpow hr.le hN.le, Real.div_rpow hD.le hr.le, Real.rpow_neg hr.le,
      Real.rpow_neg hr.le, div_inv_eq_mul]
    calc A * ((r ^ α)⁻¹ * Nopt ^ (-α)) + B * (Dopt ^ (-β) * r ^ β)
        = (A * Nopt ^ (-α)) * (r ^ α)⁻¹ + (B * Dopt ^ (-β)) * r ^ β := by ring
      _ = ((β / (α + β)) * (r ^ α)⁻¹ + (α / (α + β)) * r ^ β) * Lopt := by
          rw [htermA, htermB]; ring
  have hbud := chinchilla_overtraining_budget_preserved hA hB hα hβ hκ hC hr
  have hge := chinchilla_reducible_ge_min hA hB hα hβ hκ hC (mul_pos hr hN) (div_pos hD hr) hbud
  refine ⟨hratio, (one_le_div hL).mpr hge, ?_⟩
  rw [div_eq_one_iff_eq hL.ne',
    chinchilla_optimality_iff_unique_opt hA hB hα hβ hκ hC (mul_pos hr hN) (div_pos hD hr) hbud]
  exact ⟨fun ⟨h1, _⟩ => mul_right_cancel₀ hN.ne' (by simpa using h1), fun h => by subst h; simp⟩

/-- **Exact Symmetric Over-Training Excess Formula:**
For symmetric exponents `α = β > 0` and allocation ratio `r = N / N* > 0` (`D = D* / r`),
`(L_red(r N*, D* / r) - L_red*) / L_red* = (r^{α / 2} - r^{-α / 2})² / 2`. -/
theorem chinchilla_symmetric_overtraining_excess_exact {A B α κ C r : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hκ : 0 < κ) (hC : 0 < C) (hr : 0 < r) :
    let Nopt := chinchillaOptN A B α α κ C
    let Dopt := chinchillaOptD A B α α κ C
    let Lopt := chinchillaMinReducible A B α α κ C
    (chinchillaReducibleLoss A B α α (r * Nopt) (Dopt / r) - Lopt) / Lopt =
      (r ^ (α / 2) - r ^ (-(α / 2))) ^ 2 / 2 := by
  intro Nopt Dopt Lopt
  have hL := chinchillaMinReducible_pos hA hB hα hα hκ hC
  have hgen := (chinchilla_general_asymmetric_excess_ratio hA hB hα hα hκ hC hr).1
  have hhalf : α / (α + α) = (1 : ℝ) / 2 := by field_simp [hα.ne']; ring
  rw [sub_div, div_self hL.ne', hgen, hhalf]
  have hp1 : (r ^ (α / 2)) ^ 2 = r ^ α := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hr.le]; congr 1; norm_num
  have hp2 : (r ^ (-(α / 2))) ^ 2 = r ^ (-α) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hr.le]; congr 1; norm_num
  have hmul : r ^ (α / 2) * r ^ (-(α / 2)) = 1 := by
    rw [← Real.rpow_add hr, add_neg_cancel, Real.rpow_zero]
  linarith [show (r ^ (α / 2) - r ^ (-(α / 2))) ^ 2 =
    (r ^ (α / 2)) ^ 2 - 2 * (r ^ (α / 2) * r ^ (-(α / 2))) + (r ^ (-(α / 2))) ^ 2 by ring]

/-- The symmetric over-training excess is strictly positive **if and only if** `r ≠ 1`. -/
theorem chinchilla_overtraining_excess_pos_iff {A B α κ C r : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hκ : 0 < κ) (hC : 0 < C) (hr : 0 < r) :
    let Nopt := chinchillaOptN A B α α κ C
    let Dopt := chinchillaOptD A B α α κ C
    let Lopt := chinchillaMinReducible A B α α κ C
    0 < (chinchillaReducibleLoss A B α α (r * Nopt) (Dopt / r) - Lopt) / Lopt ↔ r ≠ 1 := by
  intro Nopt Dopt Lopt
  have hgen := chinchilla_general_asymmetric_excess_ratio hA hB hα hα hκ hC hr
  have hL := chinchillaMinReducible_pos hA hB hα hα hκ hC
  rw [sub_div, div_self hL.ne']
  exact ⟨fun hpos heq => by linarith [hgen.2.2.mpr heq],
    fun hne => by linarith [lt_of_le_of_ne hgen.2.1 (fun h => hne (hgen.2.2.mp h.symm))]⟩

/-- **Exact Reciprocal Symmetry (`r ↔ r⁻¹`):** Over-training and under-training by the same
factor `r` incur identical symmetric reducible-loss excess. -/
theorem chinchilla_overtraining_excess_reciprocal_symmetry {A B α κ C r : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hκ : 0 < κ) (hC : 0 < C) (hr : 0 < r) :
    let Nopt := chinchillaOptN A B α α κ C
    let Dopt := chinchillaOptD A B α α κ C
    let Lopt := chinchillaMinReducible A B α α κ C
    (chinchillaReducibleLoss A B α α (r⁻¹ * Nopt) (Dopt / r⁻¹) - Lopt) / Lopt =
      (chinchillaReducibleLoss A B α α (r * Nopt) (Dopt / r) - Lopt) / Lopt := by
  intro Nopt Dopt Lopt
  rw [chinchilla_symmetric_overtraining_excess_exact hA hB hα hκ hC (inv_pos.mpr hr),
    chinchilla_symmetric_overtraining_excess_exact hA hB hα hκ hC hr,
    Real.inv_rpow hr.le, Real.inv_rpow hr.le, Real.rpow_neg hr.le, inv_inv]
  ring

end OverTrainingExcess

end

end SequenceOptim.Training.ChinchillaScalingComputeOptimality
