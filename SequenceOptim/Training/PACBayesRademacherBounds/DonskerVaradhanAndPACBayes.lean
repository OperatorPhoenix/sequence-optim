import Mathlib
import SequenceOptim.Training.KLSoftmaxDuality

/-!
# Finite Donsker–Varadhan, Catoni and Optimal-`λ*` McAllester PAC-Bayes Ceilings

Establishes finite Donsker–Varadhan variational identities (`donsker_varadhan_exact_identity`,
`donsker_varadhan_inequality`, `donsker_varadhan_scaled`, `donsker_varadhan_variational_kl`),
Catoni temperature-parameterized PAC-Bayes bounds (`pac_bayes_catoni_general`,
`pac_bayes_catoni_hoeffding`, `pac_bayes_catoni_markov_form`), exact AM-GM temperature optimality
(`am_gm_inv_linear_min`, `pac_bayes_catoni_optimal_lambda_attained`), and optimal-`λ*` McAllester
PAC-Bayes ceilings (`pac_bayes_mcallester_general`, `pac_bayes_mcallester_optimal_lambda`,
`pac_bayes_mcallester_monotone`).
-/

namespace SequenceOptim.Training.PACBayesRademacherBounds

set_option autoImplicit false

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open SequenceOptim.Training.KLSoftmaxDuality

noncomputable section

section DonskerVaradhan

variable {ι : Type*} [Fintype ι]

/-- Finite expectation `𝔼_p[f] = ∑_i p_i f_i`. -/
def expectedVal (p f : ι → ℝ) : ℝ :=
  ∑ i : ι, p i * f i

/-- **Finite Donsker–Varadhan Exact Variational Identity (`KLSoftmaxDuality` Bridge):**
`𝔼_Q[f] - D_KL(Q ‖ P) = log(∑_i P_i exp(f_i)) - D_KL(Q ‖ tiltedSoftmax P 1 f)`. -/
theorem donsker_varadhan_exact_identity [Nonempty ι] {Q P : ι → ℝ} (hQ : IsProbVec Q)
    (hP : ∀ i, 0 < P i) (f : ι → ℝ) :
    expectedVal Q f - klDiv Q P =
      Real.log (tiltedPartition P 1 f) - klDiv Q (tiltedSoftmax P 1 f) := by
  simpa [expectedVal, tiltedFreeEnergy] using rlhf_kl_variational_identity hQ hP f (by norm_num : (0 : ℝ) < 1)

/-- **Finite Donsker–Varadhan Variational Inequality and Unique Gibbs Posterior Attainment:**
`𝔼_Q[f] - D_KL(Q ‖ P) ≤ log(∑_i P_i exp(f_i))`, with equality iff `Q = tiltedSoftmax P 1 f`. -/
theorem donsker_varadhan_inequality [Nonempty ι] {Q P : ι → ℝ} (hQ : IsProbVec Q)
    (hP : ∀ i, 0 < P i) (f : ι → ℝ) :
    expectedVal Q f - klDiv Q P ≤ Real.log (tiltedPartition P 1 f) ∧
      (expectedVal Q f - klDiv Q P = Real.log (tiltedPartition P 1 f) ↔
        Q = tiltedSoftmax P 1 f) := by
  simpa [expectedVal, tiltedFreeEnergy] using rlhf_kl_optimal_policy hQ hP f (by norm_num : (0 : ℝ) < 1)

/-- **Temperature-Scaled Donsker–Varadhan Identity and Change-of-Measure Inequality (`λ > 0`).** -/
theorem donsker_varadhan_scaled [Nonempty ι] {Q P : ι → ℝ} (hQ : IsProbVec Q)
    (hP : ∀ i, 0 < P i) (f : ι → ℝ) {lam : ℝ} (hlam : 0 < lam) :
    (lam * expectedVal Q f - klDiv Q P =
        Real.log (tiltedPartition P lam f) - klDiv Q (tiltedSoftmax P lam f)) ∧
      (expectedVal Q f ≤ (klDiv Q P + Real.log (tiltedPartition P lam f)) / lam) ∧
      (expectedVal Q f = (klDiv Q P + Real.log (tiltedPartition P lam f)) / lam ↔
        Q = tiltedSoftmax P lam f) := by
  have hid := rlhf_kl_variational_identity hQ hP f hlam
  have hopt := rlhf_kl_optimal_policy hQ hP f hlam
  have hdiv : (klDiv Q P + Real.log (tiltedPartition P lam f)) / lam =
      lam⁻¹ * klDiv Q P + lam⁻¹ * Real.log (tiltedPartition P lam f) := by field_simp [hlam.ne']
  refine ⟨?_, ?_, (show expectedVal Q f = (klDiv Q P + Real.log (tiltedPartition P lam f)) / lam ↔
      (∑ i : ι, Q i * f i) - lam⁻¹ * klDiv Q P = tiltedFreeEnergy P lam f from by
      dsimp only [expectedVal, tiltedFreeEnergy]; rw [hdiv]; exact ⟨fun h => by linarith, fun h => by linarith⟩).trans hopt.2⟩
  · have hmul := congrArg (fun x => lam * x) hid
    dsimp only [expectedVal, tiltedFreeEnergy] at hmul ⊢
    calc lam * (∑ i : ι, Q i * f i) - klDiv Q P
        = lam * ((∑ i : ι, Q i * f i) - lam⁻¹ * klDiv Q P) := by field_simp [hlam.ne']
      _ = lam * (lam⁻¹ * Real.log (tiltedPartition P lam f) - lam⁻¹ * klDiv Q (tiltedSoftmax P lam f)) := hmul
      _ = Real.log (tiltedPartition P lam f) - klDiv Q (tiltedSoftmax P lam f) := by field_simp [hlam.ne']
  · have h1 := hopt.1; dsimp only [expectedVal, tiltedFreeEnergy] at h1 ⊢; linarith

/-- **Exact Donsker–Varadhan Dual Representation of KL Divergence:**
`D_KL(Q ‖ P) = sup_f (𝔼_Q[f] - log 𝔼_P[exp(f)])`, attained at `f*(i) = log(Q_i / P_i)`. -/
theorem donsker_varadhan_variational_kl [Nonempty ι] {Q P : ι → ℝ} (hQ : IsStrictProbVec Q)
    (hP : IsStrictProbVec P) :
    (∀ f : ι → ℝ, expectedVal Q f - Real.log (tiltedPartition P 1 f) ≤ klDiv Q P) ∧
      ∃ f : ι → ℝ, expectedVal Q f - Real.log (tiltedPartition P 1 f) = klDiv Q P := by
  refine ⟨fun f => by linarith [(donsker_varadhan_inequality hQ.toProbVec hP.1 f).1],
    ⟨fun i => Real.log (Q i / P i), ?_⟩⟩
  have hZ : tiltedPartition P 1 (fun i => Real.log (Q i / P i)) = 1 := by
    unfold tiltedPartition
    have hterm : ∀ i : ι, P i * Real.exp (1 * Real.log (Q i / P i)) = Q i := fun i => by
      rw [one_mul, Real.exp_log (div_pos (hQ.1 i) (hP.1 i))]; field_simp [(hP.1 i).ne']
    rw [Finset.sum_congr rfl fun i _ => hterm i, hQ.2]
  rw [hZ, Real.log_one, sub_zero]; rfl

end DonskerVaradhan

section CatoniMcAllester

variable {ι : Type*} [Fintype ι]

/-- **General Temperature-Parameterized Catoni PAC-Bayes Bound (`Catoni 2007`).** -/
theorem pac_bayes_catoni_general [Nonempty ι] {Q P : ι → ℝ} (hQ : IsProbVec Q)
    (hP : ∀ i, 0 < P i) (Δ : ι → ℝ) {c s lam : ℝ} (hlam : 0 < lam)
    (hmgf : Real.log (tiltedPartition P lam Δ) ≤ c * lam ^ 2 + s) :
    expectedVal Q Δ ≤ (klDiv Q P + s) / lam + c * lam := by
  have hdv := (donsker_varadhan_scaled hQ hP Δ hlam).2.1
  have hstep := div_le_div_of_nonneg_right (show klDiv Q P + Real.log (tiltedPartition P lam Δ) ≤
    klDiv Q P + (c * lam ^ 2 + s) by linarith) hlam.le
  have hrew : (klDiv Q P + (c * lam ^ 2 + s)) / lam = (klDiv Q P + s) / lam + c * lam := by
    field_simp [hlam.ne']; ring
  linarith

/-- **Hoeffding-Sub-Gaussian Catoni PAC-Bayes Bound (`v = 1 / (4 n)`).** -/
theorem pac_bayes_catoni_hoeffding [Nonempty ι] {Q P : ι → ℝ} (hQ : IsProbVec Q)
    (hP : ∀ i, 0 < P i) (Δ : ι → ℝ) {n δ lam : ℝ} (hlam : 0 < lam)
    (hmgf : Real.log (tiltedPartition P lam Δ) ≤ lam ^ 2 / (8 * n) + Real.log (1 / δ)) :
    expectedVal Q Δ ≤ (klDiv Q P + Real.log (1 / δ)) / lam + lam / (8 * n) := by
  have h := pac_bayes_catoni_general hQ hP Δ (c := 1 / (8 * n)) (s := Real.log (1 / δ)) hlam
    (by linarith [show (1 / (8 * n)) * lam ^ 2 = lam ^ 2 / (8 * n) by ring])
  linarith [show (1 / (8 * n)) * lam = lam / (8 * n) by ring]

/-- **Markov High-Probability Event Form of Catoni's PAC-Bayes Bound.** -/
theorem pac_bayes_catoni_markov_form [Nonempty ι] {Q P : ι → ℝ} (hQ : IsProbVec Q)
    (hP : ∀ i, 0 < P i) (Δ : ι → ℝ) {n δ lam : ℝ} (hδ : 0 < δ) (hlam : 0 < lam)
    (hmarkov : tiltedPartition P lam Δ ≤ Real.exp (lam ^ 2 / (8 * n)) / δ) :
    expectedVal Q Δ ≤ (klDiv Q P + Real.log (1 / δ)) / lam + lam / (8 * n) := by
  have hlog := Real.log_le_log (tiltedPartition_pos hP lam Δ) hmarkov
  rw [Real.log_div (Real.exp_pos _).ne' hδ.ne', Real.log_exp] at hlog
  have hlogδ : Real.log (1 / δ) = -Real.log δ := by rw [Real.log_div one_ne_zero hδ.ne', Real.log_one, zero_sub]
  exact pac_bayes_catoni_hoeffding hQ hP Δ hlam (by linarith)

/-- **Exact AM-GM Optimization Identity (`A / λ + B λ ≥ 2 √(A B)` with Exact `↔`).** -/
theorem am_gm_inv_linear_min {A B lam : ℝ} (hA : 0 ≤ A) (hB : 0 < B) (hlam : 0 < lam) :
    (A / lam + B * lam - 2 * Real.sqrt (A * B) =
        (Real.sqrt A / Real.sqrt lam - Real.sqrt B * Real.sqrt lam) ^ 2) ∧
      (2 * Real.sqrt (A * B) ≤ A / lam + B * lam) ∧
      (A / lam + B * lam = 2 * Real.sqrt (A * B) ↔ lam = Real.sqrt (A / B)) := by
  have hsqrt_lam_pos : 0 < Real.sqrt lam := Real.sqrt_pos.mpr hlam
  have hsqrt_B_pos : 0 < Real.sqrt B := Real.sqrt_pos.mpr hB
  have hsq_id : A / lam + B * lam - 2 * Real.sqrt (A * B) =
      (Real.sqrt A / Real.sqrt lam - Real.sqrt B * Real.sqrt lam) ^ 2 := by
    rw [Real.sqrt_mul hA B, sub_sq, div_pow, mul_pow, Real.sq_sqrt hA, Real.sq_sqrt hB.le,
      Real.sq_sqrt hlam.le]; field_simp [hsqrt_lam_pos.ne']; ring
  refine ⟨hsq_id, by linarith [sq_nonneg (Real.sqrt A / Real.sqrt lam - Real.sqrt B * Real.sqrt lam)], ?_⟩
  refine ⟨fun heq => ?_, fun hlam_eq => ?_⟩
  · have h1 : Real.sqrt A / Real.sqrt lam = Real.sqrt B * Real.sqrt lam :=
      sub_eq_zero.mp (sq_eq_zero_iff.mp (by linarith))
    have h2 := congrArg (· * Real.sqrt lam) h1
    rw [div_mul_cancel₀ _ hsqrt_lam_pos.ne', mul_assoc, Real.mul_self_sqrt hlam.le] at h2
    rw [Real.sqrt_div hA B]; exact (eq_div_iff hsqrt_B_pos.ne').mpr (by linarith)
  · rw [Real.sqrt_div hA B] at hlam_eq
    have h1 : Real.sqrt B * (Real.sqrt lam * Real.sqrt lam) = Real.sqrt A := by
      rw [Real.mul_self_sqrt hlam.le, hlam_eq]; field_simp [hsqrt_B_pos.ne']
    have hdiff0 : Real.sqrt A / Real.sqrt lam - Real.sqrt B * Real.sqrt lam = 0 := by
      rw [sub_eq_zero, div_eq_iff hsqrt_lam_pos.ne']; linarith
    rw [hdiff0, zero_pow two_ne_zero] at hsq_id; linarith

/-- **Exact Attainment of McAllester's Ceiling as the Unique Optimal Catoni Temperature `λ*`.** -/
theorem pac_bayes_catoni_optimal_lambda_attained {A n lam : ℝ} (hA : 0 ≤ A) (hn : 0 < n)
    (hlam : 0 < lam) :
    Real.sqrt (A / (2 * n)) ≤ A / lam + lam / (8 * n) ∧
      (A / lam + lam / (8 * n) = Real.sqrt (A / (2 * n)) ↔
        lam = Real.sqrt (8 * n * A)) := by
  have h := am_gm_inv_linear_min hA (by positivity : (0 : ℝ) < 1 / (8 * n)) hlam
  have hval : 2 * Real.sqrt (A * (1 / (8 * n))) = Real.sqrt (A / (2 * n)) := by
    rw [show (2 : ℝ) = Real.sqrt 4 by norm_num, ← Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4)]
    congr 1; field_simp [hn.ne']; ring
  rw [hval, show A / (1 / (8 * n)) = 8 * n * A by field_simp [hn.ne'],
    show (1 / (8 * n)) * lam = lam / (8 * n) by ring] at h
  exact ⟨h.2.1, h.2.2⟩

/-- **General Optimal-`λ*` McAllester PAC-Bayes Ceiling (`c > 0`, `s ≥ 0`).** -/
theorem pac_bayes_mcallester_general [Nonempty ι] {Q P : ι → ℝ} (hQ : IsProbVec Q)
    (hP : IsStrictProbVec P) (Δ : ι → ℝ) {c s : ℝ} (hc : 0 < c) (hs : 0 ≤ s)
    (hmgf : ∀ lam : ℝ, 0 < lam → Real.log (tiltedPartition P lam Δ) ≤ c * lam ^ 2 + s) :
    expectedVal Q Δ ≤ 2 * Real.sqrt (c * (klDiv Q P + s)) := by
  set A : ℝ := klDiv Q P + s
  have hA_nn : 0 ≤ A := add_nonneg (klDiv_nonneg hQ hP) hs
  rcases eq_or_lt_of_le hA_nn with hA0 | hA_pos
  · have hA_eq : A = 0 := hA0.symm
    rw [hA_eq, mul_zero, Real.sqrt_zero, mul_zero]
    by_contra hgt; push Not at hgt
    have hlam : 0 < expectedVal Q Δ / (2 * c) := div_pos hgt (by linarith)
    have hcat := pac_bayes_catoni_general hQ hP.1 Δ hlam (hmgf _ hlam)
    rw [show klDiv Q P + s = 0 from hA_eq, zero_div, zero_add,
      show c * (expectedVal Q Δ / (2 * c)) = expectedVal Q Δ / 2 by field_simp [hc.ne']] at hcat
    linarith
  · set lamStar : ℝ := Real.sqrt (A / c)
    have hlam_pos : 0 < lamStar := Real.sqrt_pos.mpr (div_pos hA_pos hc)
    have hcat : expectedVal Q Δ ≤ A / lamStar + c * lamStar :=
      pac_bayes_catoni_general hQ hP.1 Δ hlam_pos (hmgf lamStar hlam_pos)
    have hopt := (am_gm_inv_linear_min hA_nn hc hlam_pos).2.2.mpr rfl
    rw [mul_comm A c] at hopt; linarith

/-- **McAllester's Optimal-`λ*` Square-Root PAC-Bayes Ceiling (`McAllester 1999`).** -/
theorem pac_bayes_mcallester_optimal_lambda [Nonempty ι] {Q P : ι → ℝ} (hQ : IsProbVec Q)
    (hP : IsStrictProbVec P) (Δ : ι → ℝ) {n δ : ℝ} (hn : 0 < n) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1)
    (hmgf : ∀ lam : ℝ, 0 < lam →
      Real.log (tiltedPartition P lam Δ) ≤ lam ^ 2 / (8 * n) + Real.log (1 / δ)) :
    expectedVal Q Δ ≤ Real.sqrt ((klDiv Q P + Real.log (1 / δ)) / (2 * n)) := by
  have hgen := pac_bayes_mcallester_general hQ hP Δ (by positivity : (0 : ℝ) < 1 / (8 * n))
    (Real.log_nonneg ((one_le_div hδ0).mpr hδ1)) fun lam hlam => by
      linarith [hmgf lam hlam, show (1 / (8 * n)) * lam ^ 2 = lam ^ 2 / (8 * n) by ring]
  have hrew : 2 * Real.sqrt ((1 / (8 * n)) * (klDiv Q P + Real.log (1 / δ))) =
      Real.sqrt ((klDiv Q P + Real.log (1 / δ)) / (2 * n)) := by
    rw [show (2 : ℝ) = Real.sqrt 4 by norm_num, ← Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4)]
    congr 1; field_simp [hn.ne']; ring
  linarith

/-- **Monotonicity of McAllester's PAC-Bayes Ceiling.** -/
theorem pac_bayes_mcallester_monotone {K₁ K₂ n₁ n₂ δ₁ δ₂ : ℝ}
    (hK : K₁ ≤ K₂) (hK1 : 0 ≤ K₁) (hn2 : 0 < n₂) (hn : n₂ ≤ n₁)
    (hδ2 : 0 < δ₂) (hδ : δ₂ ≤ δ₁) (hδ1 : δ₁ ≤ 1) :
    Real.sqrt ((K₁ + Real.log (1 / δ₁)) / (2 * n₁)) ≤
      Real.sqrt ((K₂ + Real.log (1 / δ₂)) / (2 * n₂)) := by
  have hδ1_pos := lt_of_lt_of_le hδ2 hδ
  have hlog_le := Real.log_le_log (one_div_pos.mpr hδ1_pos) (one_div_le_one_div_of_le hδ2 hδ)
  have hnum_nn := add_nonneg hK1 (Real.log_nonneg ((one_le_div hδ1_pos).mpr hδ1))
  exact Real.sqrt_le_sqrt (le_trans (div_le_div_of_nonneg_left hnum_nn (by linarith) (by linarith))
    (div_le_div_of_nonneg_right (by linarith) (by linarith)))

end CatoniMcAllester

end

end SequenceOptim.Training.PACBayesRademacherBounds
