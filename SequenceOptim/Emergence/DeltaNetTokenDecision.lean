import SequenceOptim.Foundations.UnitDirAndRmsNormCore
import VerificationKernel.Kernel.Decisions.EditGauge

/-! # One-value-coordinate DeltaNet head through the output projection

The scalar pre-gate read is RMS-normalized, multiplied by a learned scale and
the SiLU output gate, then projected. Positive effective gain preserves its
order for all values; a zero output gate removes every difference.
-/

namespace SequenceOptim.Emergence.DeltaNetTokenDecision

open SequenceOptim.Foundations.UnitDirAndRmsNormCore
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open VerificationKernel.Mechanics.Recovered.EditGauge (silu)

noncomputable def headRead (eps gamma gate gain x : ℝ) : ℝ :=
  gain * ((x / Real.sqrt (x^2 + eps)) * gamma) * silu gate

/-- The source uses one scalar value channel per head. Positive epsilon and positive
effective gain preserve the complete ordering, including equalities and ties. -/
theorem headRead_strictMono {eps gamma gate gain : ℝ} (heps : 0 < eps)
    (hg : 0 < gain * gamma * silu gate) : StrictMono (headRead eps gamma gate gain) := by
  have h := rmsNorm_steered_projection_strictMono (D := 1) (eps := eps)
    zero_lt_one heps.le (0 : ℝ) (s := 1) one_ne_zero (by simpa [perpComponent] using heps)
  have he (x : ℝ) : inner ℝ (unitDir (1:ℝ)) (normVec 1 eps ((0:ℝ) + x • (1:ℝ))) =
      x / Real.sqrt (x^2 + eps) := by
    simp [unitDir, normVec, normScale, Real.norm_eq_abs, sq_abs,
      div_eq_mul_inv, add_comm, mul_comm]
  intro x y hxy
  have h' := h hxy
  change inner ℝ _ (normVec 1 eps ((0:ℝ) + x • (1:ℝ))) <
    inner ℝ _ (normVec 1 eps ((0:ℝ) + y • (1:ℝ))) at h'
  rw [he, he] at h'
  simpa [headRead, mul_assoc, mul_left_comm, mul_comm] using mul_lt_mul_of_pos_right h' hg

/-- Opposed output rows choose the positive color exactly when the native scalar is positive. -/
theorem opposed_rows_iff {eps gamma gate gain : ℝ} (heps : 0 < eps)
    (hg : 0 < gain * gamma * silu gate) (x : ℝ) :
    -(headRead eps gamma gate gain x) < headRead eps gamma gate gain x ↔ 0 < x := by
  have h := (headRead_strictMono heps hg).lt_iff_lt (a := 0) (b := x)
  rw [show headRead eps gamma gate gain 0 = 0 by simp [headRead]] at h
  rw [← h]
  constructor <;> intro h' <;> linarith

theorem zero_gate (eps gamma gain x : ℝ) : headRead eps gamma 0 gain x = 0 := by
  simp [headRead, silu]

end SequenceOptim.Emergence.DeltaNetTokenDecision
