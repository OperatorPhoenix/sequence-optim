import Mathlib
import AlgebraicInference.Geometry.QuantizationLatticeGeometry
import SequenceOptim.Training.PACBayesRademacherBounds.DonskerVaradhanAndPACBayes

/-!
# `b`-Bit Quantized Hypothesis Ceiling and `QuantizationLatticeGeometry` Bridge

Defines `uniformPrior`, proves exact uniform-prior KL–entropy duality
(`klDiv_uniformPrior_eq_log_card_sub_entropy`), the `b log 2` KL bit-budget cap and sharpness
(`klDiv_le_bit_budget`, `klDiv_pointMass_uniformPrior_sharp`), Catoni and McAllester `b`-bit
PAC-Bayes ceilings (`pac_bayes_bit_budget_catoni`, `pac_bayes_bit_budget_mcallester`,
`pac_bayes_bit_budget_single_hypothesis`), and the joint lattice quantization approximation vs.
generalization tradeoff (`uniform_grid_bit_budget_card`, `quantized_lattice_pac_bayes_tradeoff`).
-/

namespace SequenceOptim.Training.PACBayesRademacherBounds

set_option autoImplicit false

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open SequenceOptim.Training.KLSoftmaxDuality
open AlgebraicInference.Geometry.QuantizationLatticeGeometry

noncomputable section

section QuantizedPACBayes

variable {ι : Type*} [Fintype ι]

/-- Uniform prior `P(h) = 1 / |ι|` over a finite hypothesis space `ι`. -/
def uniformPrior (ι : Type*) [Fintype ι] : ι → ℝ :=
  fun _ => ((Fintype.card ι : ℝ))⁻¹

theorem uniformPrior_isStrictProbVec [Nonempty ι] : IsStrictProbVec (uniformPrior ι) := by
  have hN_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  exact ⟨fun _ => inv_pos.mpr hN_pos, by simp [uniformPrior, hN_pos.ne']⟩

/-- **Exact Uniform-Prior KL–Entropy Identity:**
`D_KL(Q ‖ uniformPrior ι) = log |ι| - H(Q)`. -/
theorem klDiv_uniformPrior_eq_log_card_sub_entropy [Nonempty ι] {Q : ι → ℝ} (hQ : IsProbVec Q) :
    klDiv Q (uniformPrior ι) = Real.log (Fintype.card ι : ℝ) - shannonEntropy Q := by
  have hN_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  unfold klDiv shannonEntropy uniformPrior
  have hterm : ∀ i : ι, Q i * Real.log (Q i / ((Fintype.card ι : ℝ))⁻¹) =
      Q i * Real.log (Q i) + Q i * Real.log (Fintype.card ι : ℝ) := fun i => by
    rcases eq_or_lt_of_le (hQ.1 i) with h0 | hpos
    · rw [← h0]; simp
    · rw [div_inv_eq_mul, Real.log_mul hpos.ne' hN_pos.ne']; ring
  rw [Finset.sum_congr rfl fun i _ => hterm i, Finset.sum_add_distrib, ← Finset.sum_mul, hQ.2, one_mul]; ring

/-- **`b`-Bit Hypothesis KL Budget Cap (`D_KL(Q ‖ P_unif) ≤ b log 2`).** -/
theorem klDiv_le_bit_budget [Nonempty ι] {b : ℕ} (hcard : Fintype.card ι ≤ 2 ^ b)
    {Q : ι → ℝ} (hQ : IsProbVec Q) :
    klDiv Q (uniformPrior ι) ≤ (b : ℝ) * Real.log 2 := by
  have hN_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hlog : Real.log (Fintype.card ι : ℝ) ≤ (b : ℝ) * Real.log 2 :=
    (Real.log_le_log hN_pos (by exact_mod_cast hcard)).trans_eq (Real.log_pow 2 b)
  rw [klDiv_uniformPrior_eq_log_card_sub_entropy hQ]; linarith [shannonEntropy_nonneg hQ]

/-- **Sharpness of the `b log 2` KL Cap at a Single Deterministic Hypothesis.** -/
theorem klDiv_pointMass_uniformPrior_sharp [Nonempty ι] [DecidableEq ι] (h₀ : ι) :
    let Q : ι → ℝ := fun i => if i = h₀ then 1 else 0
    IsProbVec Q ∧ klDiv Q (uniformPrior ι) = Real.log (Fintype.card ι : ℝ) := by
  intro Q
  have hQ : IsProbVec Q := ⟨fun i => by dsimp only [Q]; split_ifs <;> norm_num, by simp [Q]⟩
  have hH0 : shannonEntropy Q = 0 := by
    unfold shannonEntropy
    have hsum : ∑ i : ι, Q i * Real.log (Q i) = 0 :=
      Finset.sum_eq_zero fun i _ => by dsimp only [Q]; split_ifs <;> simp
    linarith
  exact ⟨hQ, by rw [klDiv_uniformPrior_eq_log_card_sub_entropy hQ, hH0, sub_zero]⟩

/-- **Catoni `b`-Bit Quantized PAC-Bayes Ceiling (`Lotfi et al. ICML 2024`).** -/
theorem pac_bayes_bit_budget_catoni [Nonempty ι] {b : ℕ} (hcard : Fintype.card ι ≤ 2 ^ b)
    {Q : ι → ℝ} (hQ : IsProbVec Q) (Δ : ι → ℝ) {n δ lam : ℝ} (hlam : 0 < lam)
    (hmgf : Real.log (tiltedPartition (uniformPrior ι) lam Δ) ≤
      lam ^ 2 / (8 * n) + Real.log (1 / δ)) :
    expectedVal Q Δ ≤ ((b : ℝ) * Real.log 2 + Real.log (1 / δ)) / lam + lam / (8 * n) := by
  have hcat := pac_bayes_catoni_hoeffding hQ (uniformPrior_isStrictProbVec (ι := ι)).1 Δ hlam hmgf
  have hdiv := div_le_div_of_nonneg_right (show klDiv Q (uniformPrior ι) + Real.log (1 / δ) ≤
    (b : ℝ) * Real.log 2 + Real.log (1 / δ) by linarith [klDiv_le_bit_budget hcard hQ]) hlam.le
  linarith

/-- **McAllester `b`-Bit Quantized PAC-Bayes Generalization Ceiling (`Lotfi et al. ICML 2024`).** -/
theorem pac_bayes_bit_budget_mcallester [Nonempty ι] {b : ℕ} (hcard : Fintype.card ι ≤ 2 ^ b)
    {Q : ι → ℝ} (hQ : IsProbVec Q) (Δ : ι → ℝ) {n δ : ℝ} (hn : 0 < n) (hδ0 : 0 < δ)
    (hδ1 : δ ≤ 1)
    (hmgf : ∀ lam : ℝ, 0 < lam →
      Real.log (tiltedPartition (uniformPrior ι) lam Δ) ≤
        lam ^ 2 / (8 * n) + Real.log (1 / δ)) :
    expectedVal Q Δ ≤ Real.sqrt (((b : ℝ) * Real.log 2 + Real.log (1 / δ)) / (2 * n)) :=
  (pac_bayes_mcallester_optimal_lambda hQ (uniformPrior_isStrictProbVec (ι := ι)) Δ hn hδ0 hδ1 hmgf).trans
    (Real.sqrt_le_sqrt (div_le_div_of_nonneg_right (by linarith [klDiv_le_bit_budget hcard hQ]) (by linarith)))

/-- **Deterministic Single Quantized Hypothesis Corollary.** -/
theorem pac_bayes_bit_budget_single_hypothesis [Nonempty ι] [DecidableEq ι] {b : ℕ}
    (hcard : Fintype.card ι ≤ 2 ^ b) (h₀ : ι) (Δ : ι → ℝ) {n δ : ℝ} (hn : 0 < n) (hδ0 : 0 < δ)
    (hδ1 : δ ≤ 1)
    (hmgf : ∀ lam : ℝ, 0 < lam →
      Real.log (tiltedPartition (uniformPrior ι) lam Δ) ≤
        lam ^ 2 / (8 * n) + Real.log (1 / δ)) :
    Δ h₀ ≤ Real.sqrt (((b : ℝ) * Real.log 2 + Real.log (1 / δ)) / (2 * n)) := by
  let Q : ι → ℝ := fun i => if i = h₀ then 1 else 0
  have hbound := pac_bayes_bit_budget_mcallester hcard (klDiv_pointMass_uniformPrior_sharp h₀).1 Δ hn hδ0 hδ1 hmgf
  rwa [show expectedVal Q Δ = Δ h₀ by unfold expectedVal; simp [Q]] at hbound

/-- **Per-Parameter `b_coord`-Bit Uniform Grid Encoding Cardinality:**
A `d`-parameter model quantized to `2^{b_coord}` uniform levels per coordinate has cardinality
`2^{d * b_coord}`. -/
theorem uniform_grid_bit_budget_card (d b_coord : ℕ) :
    Fintype.card (Fin d → Fin (2 ^ b_coord)) = 2 ^ (d * b_coord) := by
  simp [← pow_mul, mul_comm]

/-- **Joint Approximation-vs-Generalization Tradeoff for `b_coord`-Bit Uniform Lattice Quantization.** -/
theorem quantized_lattice_pac_bayes_tradeoff {d b_coord : ℕ} {R : ℝ} (hR : 0 ≤ R)
    (w qw : EuclideanSpace ℝ (Fin d)) (x : Fin d → ℝ)
    (hquant : UniformQuantError Finset.univ (2 * R / (2 : ℝ) ^ b_coord)
      (fun j => w j) (fun j => qw j))
    {Q : (Fin d → Fin (2 ^ b_coord)) → ℝ} (hQ : IsProbVec Q)
    (Δ_loss : (Fin d → Fin (2 ^ b_coord)) → ℝ) {n δ : ℝ} (hn : 0 < n) (hδ0 : 0 < δ)
    (hδ1 : δ ≤ 1)
    (hmgf : ∀ lam : ℝ, 0 < lam →
      Real.log (tiltedPartition (uniformPrior (Fin d → Fin (2 ^ b_coord))) lam Δ_loss) ≤
        lam ^ 2 / (8 * n) + Real.log (1 / δ)) :
    (|dotOn Finset.univ x (fun j => qw j) - dotOn Finset.univ x (fun j => w j)| ≤
        (R / (2 : ℝ) ^ b_coord) * l1Norm Finset.univ x) ∧
      (‖qw - w‖ ≤ R * Real.sqrt (d : ℝ) / (2 : ℝ) ^ b_coord) ∧
      (expectedVal Q Δ_loss ≤
        Real.sqrt ((((d * b_coord : ℕ) : ℝ) * Real.log 2 + Real.log (1 / δ)) / (2 * n))) := by
  have h2b_pos : (0 : ℝ) < (2 : ℝ) ^ b_coord := by positivity
  have hdot := quant_dot_error_bound Finset.univ x (fun j => w j) (fun j => qw j)
    (2 * R / (2 : ℝ) ^ b_coord) hquant
  rw [show (2 * R / (2 : ℝ) ^ b_coord) / 2 = R / (2 : ℝ) ^ b_coord by field_simp [h2b_pos.ne']] at hdot
  have hnorm := euclidean_norm_le_sqrt_dim_mul_half_step w qw (by positivity : 0 ≤ 2 * R / (2 : ℝ) ^ b_coord)
    (fun j => hquant j (mem_univ j))
  rw [show (2 * R / (2 : ℝ) ^ b_coord) * Real.sqrt (d : ℝ) / 2 = R * Real.sqrt (d : ℝ) / (2 : ℝ) ^ b_coord by
    field_simp [h2b_pos.ne']] at hnorm
  haveI : Nonempty (Fin d → Fin (2 ^ b_coord)) := ⟨fun _ => ⟨0, by positivity⟩⟩
  exact ⟨hdot, hnorm, pac_bayes_bit_budget_mcallester (ι := Fin d → Fin (2 ^ b_coord))
    (uniform_grid_bit_budget_card d b_coord).le hQ Δ_loss hn hδ0 hδ1 hmgf⟩

end QuantizedPACBayes

end

end SequenceOptim.Training.PACBayesRademacherBounds
