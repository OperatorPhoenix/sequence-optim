import Mathlib
import EconomicNetworks.Hodge.DiscreteHodge
import SequenceOptim.Foundations.AttentionIntrinsicGauge
import SequenceOptim.Training.KLSoftmaxDuality.GibbsAndRLHF

/-!
# Exact DPO Implicit-Reward Partition Cancellation and 4-Corner `DiscreteHodge` Invariance

Formalizes prompt-conditioned DPO log-probability ratios (`dpoLogRatio`, `rowTiltedSoftmax`,
`logisticSigmoid`), exact partition-function cancellation (`dpo_log_ratio_eq`,
`dpo_partition_cancellation`, `dpo_bradley_terry_logit_eq`), prompt-baseline shift invariance
(`rowTiltedSoftmax_prompt_shift_invariant`), 4-corner `AttentionIntrinsicGauge` and
`DiscreteHodge.squareCycle` cancellation (`dpo_fourCorner_eq`, `dpo_squareCycle_eq`), and the
exact Hodge-flatness vs. additive-reward dichotomy (`dpo_hodge_flat_iff_additive_reward`).
-/

namespace SequenceOptim.Training.KLSoftmaxDuality
open SequenceOptim.Foundations

open scoped BigOperators
open Finset
open EconomicNetworks.Hodge.DiscreteHodge
open SequenceOptim.Foundations.AttentionIntrinsicGauge

noncomputable section

section DPOHodge

variable {Q K : Type*} [Fintype K] [Nonempty K]

/-- Pointwise DPO log-probability ratio `log (π(x, y) / q(x, y))`. -/
def dpoLogRatio (π q : Q → K → ℝ) (x : Q) (y : K) : ℝ :=
  Real.log (π x y / q x y)

/-- Prompt-conditioned KL-regularized optimal policy `π*(x, y) = tiltedSoftmax (q x) β (r x) y`. -/
def rowTiltedSoftmax (q : Q → K → ℝ) (β : ℝ) (r : Q → K → ℝ) (x : Q) (y : K) : ℝ :=
  tiltedSoftmax (q x) β (r x) y

/-- Standard logistic sigmoid `σ(t) = (1 + exp(-t))⁻¹`. -/
def logisticSigmoid (t : ℝ) : ℝ :=
  (1 + Real.exp (-t))⁻¹

/-- Exact implicit-reward log-ratio identity:
`log (π*(x, y) / q(x, y)) = β * r(x, y) - log Z(x)`. -/
theorem dpo_log_ratio_eq (q r : Q → K → ℝ) (β : ℝ)
    (hq : ∀ x y, 0 < q x y) (x : Q) (y : K) :
    dpoLogRatio (rowTiltedSoftmax q β r) q x y =
      β * r x y - Real.log (tiltedPartition (q x) β (r x)) := by
  unfold dpoLogRatio rowTiltedSoftmax tiltedSoftmax
  have hZ := tiltedPartition_pos (hq x) β (r x)
  rw [show (q x y * Real.exp (β * r x y) / tiltedPartition (q x) β (r x)) / q x y =
      Real.exp (β * r x y) / tiltedPartition (q x) β (r x) by field_simp [(hq x y).ne', hZ.ne'],
    Real.log_div (Real.exp_pos _).ne' hZ.ne', Real.log_exp]

/-- **Exact DPO Implicit-Reward Partition Cancellation (`Rafailov et al., NeurIPS 2023` — Theorem 3a):**
`β⁻¹ (log(π*(x, y₁) / q(x, y₁)) - log(π*(x, y₂) / q(x, y₂))) = r(x, y₁) - r(x, y₂)`. -/
theorem dpo_partition_cancellation (q r : Q → K → ℝ) {β : ℝ} (hβ : β ≠ 0)
    (hq : ∀ x y, 0 < q x y) (x : Q) (y₁ y₂ : K) :
    β⁻¹ * (dpoLogRatio (rowTiltedSoftmax q β r) q x y₁ -
        dpoLogRatio (rowTiltedSoftmax q β r) q x y₂) =
      r x y₁ - r x y₂ := by
  rw [dpo_log_ratio_eq q r β hq x y₁, dpo_log_ratio_eq q r β hq x y₂]; field_simp [hβ]; ring

/-- Exact Bradley–Terry preference probability identity under the DPO reparameterization. -/
theorem dpo_bradley_terry_logit_eq (q r : Q → K → ℝ) (β : ℝ)
    (hq : ∀ x y, 0 < q x y) (x : Q) (y₁ y₂ : K) :
    logisticSigmoid (dpoLogRatio (rowTiltedSoftmax q β r) q x y₁ -
        dpoLogRatio (rowTiltedSoftmax q β r) q x y₂) =
      logisticSigmoid (β * (r x y₁ - r x y₂)) := by
  rw [dpo_log_ratio_eq q r β hq x y₁, dpo_log_ratio_eq q r β hq x y₂]; congr 1; ring

omit [Nonempty K] in
/-- **Prompt-Baseline Reward-Shaping Gauge Invariance:**
Adding any prompt-dependent baseline `c(x)` to `r(x, y)` leaves `rowTiltedSoftmax q β r` unchanged. -/
theorem rowTiltedSoftmax_prompt_shift_invariant (q r : Q → K → ℝ) (c : Q → ℝ) (β : ℝ)
    (x : Q) (y : K) :
    rowTiltedSoftmax q β (fun x' y' => r x' y' + c x') x y = rowTiltedSoftmax q β r x y := by
  unfold rowTiltedSoftmax tiltedSoftmax tiltedPartition
  have hterm : ∀ j : K, q x j * Real.exp (β * (r x j + c x)) =
      (q x j * Real.exp (β * r x j)) * Real.exp (β * c x) := fun j => by rw [mul_add, Real.exp_add]; ring
  simp_rw [hterm, ← Finset.sum_mul]
  exact mul_div_mul_right _ _ (Real.exp_pos (β * c x)).ne'

/-- **4-Corner DPO Preference Cross-Ratio (`AttentionIntrinsicGauge.fourCorner` Bridge — Theorem 3b):**
`fourCorner (log (π* / q)) x₁ x₂ y₁ y₂ = β * fourCorner r x₁ x₂ y₁ y₂`. -/
theorem dpo_fourCorner_eq (q r : Q → K → ℝ) (β : ℝ) (hq : ∀ x y, 0 < q x y)
    (x₁ x₂ : Q) (y₁ y₂ : K) :
    AttentionIntrinsicGauge.fourCorner (dpoLogRatio (rowTiltedSoftmax q β r) q) x₁ x₂ y₁ y₂ =
      β * AttentionIntrinsicGauge.fourCorner r x₁ x₂ y₁ y₂ := by
  unfold AttentionIntrinsicGauge.fourCorner
  rw [dpo_log_ratio_eq q r β hq x₁ y₁, dpo_log_ratio_eq q r β hq x₁ y₂,
    dpo_log_ratio_eq q r β hq x₂ y₁, dpo_log_ratio_eq q r β hq x₂ y₂]; ring

/-- **Direct `DiscreteHodge.squareCycle` Bridge:**
The 2×2 `DiscreteHodge` 4-cycle residue of `log (π* / q)` equals `β` times that of `r`. -/
theorem dpo_squareCycle_eq (q r : Q → K → ℝ) (β : ℝ) (hq : ∀ x y, 0 < q x y)
    (x₁ x₂ : Q) (y₁ y₂ : K) :
    walkSum (squareCochain (subSquare (dpoLogRatio (rowTiltedSoftmax q β r) q) x₁ x₂ y₁ y₂))
        squareCycle =
      β * walkSum (squareCochain (subSquare r x₁ x₂ y₁ y₂)) squareCycle := by
  rw [subSquare_residue_eq_fourCorner, subSquare_residue_eq_fourCorner]
  exact dpo_fourCorner_eq q r β hq x₁ x₂ y₁ y₂

/-- **Exact Hodge-Flatness ↔ Prompt+Response Additive Reward Dichotomy:**
For any `β ≠ 0` and nonempty `Q`, the DPO log-ratio field has zero 4-cycle Hodge residue
everywhere if and only if `r(x, y) = u(x) + w(y)`. -/
theorem dpo_hodge_flat_iff_additive_reward [Nonempty Q] (q r : Q → K → ℝ) {β : ℝ} (hβ : β ≠ 0)
    (hq : ∀ x y, 0 < q x y) :
    (∀ x₁ x₂ : Q, ∀ y₁ y₂ : K,
      walkSum (squareCochain (subSquare (dpoLogRatio (rowTiltedSoftmax q β r) q) x₁ x₂ y₁ y₂))
        squareCycle = 0) ↔
      ∃ (u : Q → ℝ) (w : K → ℝ), ∀ x y, r x y = u x + w y := by
  refine ⟨fun hflat => ?_, fun ⟨u, w, hr⟩ x₁ x₂ y₁ y₂ => by
    rw [dpo_squareCycle_eq q r β hq x₁ x₂ y₁ y₂, subSquare_residue_eq_fourCorner]
    unfold AttentionIntrinsicGauge.fourCorner
    rw [hr x₁ y₁, hr x₁ y₂, hr x₂ y₁, hr x₂ y₂]; ring⟩
  obtain ⟨x₀⟩ := ‹Nonempty Q›; obtain ⟨y₀⟩ := ‹Nonempty K›
  refine ⟨fun x => r x y₀, fun y => r x₀ y - r x₀ y₀, fun x y => ?_⟩
  have h0 := hflat x₀ x y₀ y
  rw [dpo_squareCycle_eq q r β hq x₀ x y₀ y, subSquare_residue_eq_fourCorner] at h0
  have hfc := (mul_eq_zero.mp h0).resolve_left hβ
  unfold AttentionIntrinsicGauge.fourCorner at hfc; linarith

end DPOHodge

end

end SequenceOptim.Training.KLSoftmaxDuality
