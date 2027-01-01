import Mathlib
import SequenceOptim.Training.MuonSpectralNormGauge.SpectralPolarSteepestDescent
import SequenceOptim.Training.NeuralNoetherConservation
import SequenceOptim.Training.StochasticGradientNoiseEscape.StochasticNoetherDrift
import SequenceOptim.Editing.RectangularLoRANoisePenalty
import SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
import SequenceOptim.Foundations.LoRANuclearNormAndOrbit
import SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap

/-!
# Muon Polar Steepest Descent vs. Euclidean Noether Drift on Rectangular LoRA

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` general-law extent) bridge uniting `SpectralPolarSteepestDescent`,
`NeuralNoetherConservation`, `StochasticNoetherDrift`, `RectangularLoRANoisePenalty`, and
`LoRAGaugeOptimality`:

1. **Exact $O(\eta^2)$ Cancellation Across All Rectangular Aspect Ratios (`Section 1`):**
   - `muon_gramImbalance_general_exact`: exact identity for any step `(B - η P_B, A - η P_A)`.
   - `tall_polarFactor_gram` / `wide_polarFactor_gram`: full-rank tall/wide polar factors satisfy
     `P_Bᵀ P_B = I_r` and `P_A P_Aᵀ = I_r` independently of `m` and `n`.
   - `muon_gramImbalance_second_order_cancel`, `muon_polarFactor_gramImbalance_second_order_cancel`,
     and `muon_weightDecay_gramImbalance_second_order_cancel`: the $O(\eta^2)$ Gram defect vanishes
     identically on every step for all rectangular dimensions `m, n`.
   - `muon_minibatch_expected_gramImbalance_exact`,
     `muon_minibatch_zero_mean_preserves_gramImbalance`, and
     `muon_minibatch_zero_mean_preserves_balanced`: finite mini-batch expectation has **zero**
     `rightNoiseCov`/`leftNoiseCov` aspect-ratio drift — contrasting sharply with
     `StochasticNoetherDrift.sgd_rectangular_aspect_ratio_breaking`.
   - `rank_deficient_polar_second_order_entry` & `rank_deficient_polar_breaks_second_order_cancel`:
     honest boundary witness showing that unmatched rank-deficient polar projections
     (`P_Bᵀ P_B ≠ P_A P_Aᵀ`) leave a nonzero `-η²` second-order defect.

2. **Exact All-Orders Aligned SVD Evolution & Zero-Weight-Decay Self-Balancing (`Sections 2–3`):**
   - `aligned_factorGradB_eq_svd`, `aligned_factorGradA_eq_svd`,
     `aligned_factorGradB_unique_polar_maximizer`, and
     `aligned_factorGradA_polar_attains_steepest_descent`: aligned factor gradients `G Aᵀ` and
     `Bᵀ G` select `polarFactor U_B R` and `polarFactor R V_A` under Muon's spectral-norm LMO.
   - `aligned_svd_muon_gramImbalance_exact`: exact all-orders closed form
     `I(B₁, A₁) = R diag((σ_B - σ_A)(σ_B + σ_A - 2 η)) Rᵀ`.
   - `aligned_svd_muon_balanced_invariant` & `aligned_svd_muon_balanced_stays_lora_optimal`:
     balanced initialization (`σ_B = σ_A`) remains strictly balanced and globally `LoRAGaugeOptimality`
     optimal across `GL(r)` at every step size `η ∈ ℝ`.
   - `aligned_svd_muon_frobSq_dissipation_exact`:
     `‖I(B, A)‖_F² - ‖I(B₁, A₁)‖_F² = ∑_k 4 η (σ_{B,k} + σ_{A,k} - η) (σ_{B,k} - σ_{A,k})²`.
   - `aligned_svd_muon_frobSq_nonincreasing`, `aligned_svd_muon_frobSq_strict_contraction`, and
     `aligned_svd_muon_frobSq_overshoot_strict_increase`: strict zero-weight-decay contraction
     across `0 < η < min_k (σ_{B,k} + σ_{A,k})` and sharp overshoot boundary for
     `η > max_k (σ_{B,k} + σ_{A,k})`.
   - `aligned_svd_muon_one_step_exact_balance` & `aligned_svd_muon_one_step_attains_lora_optimal`:
     1-step exact balance and `LoRAGaugeOptimality` attainment at `2 η = σ_B + σ_A`.

3. **Concrete `4 : 1` FFN Witness Contrasting Muon vs. Euclidean SGD (`Section 4`):**
   - Explicit `m = 4, r = 1, n = 1` balanced adapter and 8-sample isotropic zero-mean mini-batch
     (`Cov_R = 4 I₁`, `Cov_L = I₄`): Euclidean SGD breaks balance by exact `3 η² ≠ 0` and pays
     `RectangularLoRANoisePenalty.aspectOverhead 4 = 1 / 4` (`+25%`) at equilibrium, whereas Muon
     has identically `0` expected defect for every `η ∈ ℝ` and rescues the `4 : 1` SGD equilibrium
     to exact balance in 1 step at `η = 3 / 2`.

## Honest Scope & Limits
- Exact $O(\eta^2)$ cancellation requires full-rank polar factors (or matching support projections
  `P_Bᵀ P_B = P_A P_Aᵀ`); rank-deficient mini-batches can break cancellation
  (`rank_deficient_polar_breaks_second_order_cancel`).
- Exact all-orders self-balancing is proved on the aligned SVD regime (`B = U_B Σ_B Rᵀ`,
  `A = R Σ_A V_Aᵀ`, aligned polar factors `U_B Rᵀ, R V_Aᵀ`) and requires
  `0 < η < min_k (σ_{B,k} + σ_{A,k})`; exceeding `σ_B + σ_A` strictly increases imbalance
  (`aligned_svd_muon_frobSq_overshoot_strict_increase`).
- At the 1-step exact-balance step size `η = (σ_B + σ_A) / 2` with `σ_B ≠ σ_A`, the smaller factor
  singular value crosses zero (`min(σ_B, σ_A) - η < 0`) while achieving exact Gram balance
  `B₁ᵀ B₁ = A₁ A₁ᵀ`; strictly positive singular values on both factors are preserved whenever
  `0 < η < min_k min(σ_{B,k}, σ_{A,k})`.
-/

namespace SequenceOptim.Training.MuonSpectralNormGauge

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset
open SequenceOptim.Training.NeuralNoetherConservation
open SequenceOptim.Training.StochasticGradientNoiseEscape
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
open SequenceOptim.Editing.RectangularLoRANoisePenalty

noncomputable section

/-! ## Section 1: Exact $O(\eta^2)$ Cancellation (Deterministic, Weight-Decayed, and Mini-Batch) -/

section SecondOrderCancellation

/-- One-step Muon polar update on the tall LoRA factor `B`. -/
def muonLoRAStepB {m r : ℕ} (η : ℝ) (P_B B : Matrix (Fin m) (Fin r) ℝ) :
    Matrix (Fin m) (Fin r) ℝ :=
  B - η • P_B

/-- One-step Muon polar update on the wide LoRA factor `A`. -/
def muonLoRAStepA {r n : ℕ} (η : ℝ) (P_A A : Matrix (Fin r) (Fin n) ℝ) :
    Matrix (Fin r) (Fin n) ℝ :=
  A - η • P_A

/-- One-step weight-decayed Muon polar update on `B`. -/
def muonLoRAWeightDecayStepB {m r : ℕ} (η lam : ℝ) (P_B B : Matrix (Fin m) (Fin r) ℝ) :
    Matrix (Fin m) (Fin r) ℝ :=
  (1 - η * lam) • B - η • P_B

/-- One-step weight-decayed Muon polar update on `A`. -/
def muonLoRAWeightDecayStepA {r n : ℕ} (η lam : ℝ) (P_A A : Matrix (Fin r) (Fin n) ℝ) :
    Matrix (Fin r) (Fin n) ℝ :=
  (1 - η * lam) • A - η • P_A

/-- Full-rank tall polar factor `P_B = U_B V_Bᵀ` (`U_B : m × r`, `V_B : r × r`) satisfies
`P_Bᵀ P_B = I_r` for every row dimension `m`. -/
theorem tall_polarFactor_gram {m r : ℕ}
    (U_B : Matrix (Fin m) (Fin r) ℝ) (V_B : Matrix (Fin r) (Fin r) ℝ)
    (hU : U_Bᵀ * U_B = 1) (hV : V_Bᵀ * V_B = 1) :
    (polarFactor U_B V_B)ᵀ * polarFactor U_B V_B = 1 := by
  have hV' : V_B * V_Bᵀ = 1 := mul_eq_one_comm.mp hV
  unfold polarFactor
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  calc
    V_B * U_Bᵀ * (U_B * V_Bᵀ) = V_B * (U_Bᵀ * U_B) * V_Bᵀ := by simp only [Matrix.mul_assoc]
    _ = 1 := by rw [hU, Matrix.mul_one, hV']

/-- Full-rank wide polar factor `P_A = U_A V_Aᵀ` (`U_A : r × r`, `V_A : n × r`) satisfies
`P_A P_Aᵀ = I_r` for every column dimension `n`. -/
theorem wide_polarFactor_gram {r n : ℕ}
    (U_A : Matrix (Fin r) (Fin r) ℝ) (V_A : Matrix (Fin n) (Fin r) ℝ)
    (hU : U_Aᵀ * U_A = 1) (hV : V_Aᵀ * V_A = 1) :
    polarFactor U_A V_A * (polarFactor U_A V_A)ᵀ = 1 := by
  have hU' : U_A * U_Aᵀ = 1 := mul_eq_one_comm.mp hU
  unfold polarFactor
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  calc
    U_A * V_Aᵀ * (V_A * U_Aᵀ) = U_A * (V_Aᵀ * V_A) * U_Aᵀ := by simp only [Matrix.mul_assoc]
    _ = 1 := by rw [hV, Matrix.mul_one, hU']

/-- Exact general one-step Gram-imbalance expansion for arbitrary matrix steps `B - η P_B`,
`A - η P_A`. -/
theorem muon_gramImbalance_general_exact {m r n : ℕ} (η : ℝ)
    (B P_B : Matrix (Fin m) (Fin r) ℝ) (A P_A : Matrix (Fin r) (Fin n) ℝ) :
    gramImbalance (muonLoRAStepB η P_B B) (muonLoRAStepA η P_A A) =
      gramImbalance B A -
        η • (Bᵀ * P_B + P_Bᵀ * B - A * P_Aᵀ - P_A * Aᵀ) +
        (η ^ 2) • (P_Bᵀ * P_B - P_A * P_Aᵀ) := by
  unfold gramImbalance muonLoRAStepB muonLoRAStepA
  ext i j
  simp only [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.sub_mul, Matrix.mul_sub,
    Matrix.smul_mul, Matrix.mul_smul, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply,
    smul_eq_mul]
  ring

/-- **Exact Deterministic $O(\eta^2)$ Cancellation Across All Aspect Ratios (`m ≠ n`):**
for any full-rank tall polar factor `P_Bᵀ P_B = I_r` and wide polar factor `P_A P_Aᵀ = I_r`, the
`η² (P_Bᵀ P_B - P_A P_Aᵀ)` term vanishes identically on every step for all `m, n`. -/
theorem muon_gramImbalance_second_order_cancel {m r n : ℕ} (η : ℝ)
    (B P_B : Matrix (Fin m) (Fin r) ℝ) (A P_A : Matrix (Fin r) (Fin n) ℝ)
    (hPB : P_Bᵀ * P_B = 1) (hPA : P_A * P_Aᵀ = 1) :
    gramImbalance (B - η • P_B) (A - η • P_A) =
      gramImbalance B A - η • (Bᵀ * P_B + P_Bᵀ * B - A * P_Aᵀ - P_A * Aᵀ) := by
  change gramImbalance (muonLoRAStepB η P_B B) (muonLoRAStepA η P_A A) = _
  rw [muon_gramImbalance_general_exact, hPB, hPA, sub_self, smul_zero, add_zero]

/-- Direct `polarFactor` specialization of exact $O(\eta^2)$ cancellation for arbitrary
semi-orthogonal SVD frames `U_B, V_B, U_A, V_A`. -/
theorem muon_polarFactor_gramImbalance_second_order_cancel {m r n : ℕ} (η : ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (V_B : Matrix (Fin r) (Fin r) ℝ)
    (U_A : Matrix (Fin r) (Fin r) ℝ) (V_A : Matrix (Fin n) (Fin r) ℝ)
    (hUB : U_Bᵀ * U_B = 1) (hVB : V_Bᵀ * V_B = 1)
    (hUA : U_Aᵀ * U_A = 1) (hVA : V_Aᵀ * V_A = 1) :
    let P_B := polarFactor U_B V_B
    let P_A := polarFactor U_A V_A
    gramImbalance (B - η • P_B) (A - η • P_A) =
      gramImbalance B A - η • (Bᵀ * P_B + P_Bᵀ * B - A * P_Aᵀ - P_A * Aᵀ) :=
  muon_gramImbalance_second_order_cancel η B (polarFactor U_B V_B) A (polarFactor U_A V_A)
    (tall_polarFactor_gram U_B V_B hUB hVB) (wide_polarFactor_gram U_A V_A hUA hVA)

/-- Exact $O(\eta^2)$ cancellation with weight decay `lam`: contrasts directly with
`NeuralNoetherConservation.discrete_gd_weightDecay_noether_defect_exact`. -/
theorem muon_weightDecay_gramImbalance_second_order_cancel {m r n : ℕ} (η lam : ℝ)
    (B P_B : Matrix (Fin m) (Fin r) ℝ) (A P_A : Matrix (Fin r) (Fin n) ℝ)
    (hPB : P_Bᵀ * P_B = 1) (hPA : P_A * P_Aᵀ = 1) :
    gramImbalance (muonLoRAWeightDecayStepB η lam P_B B) (muonLoRAWeightDecayStepA η lam P_A A) =
      ((1 - η * lam) ^ 2) • gramImbalance B A -
        (η * (1 - η * lam)) • (Bᵀ * P_B + P_Bᵀ * B - A * P_Aᵀ - P_A * Aᵀ) := by
  have hdiff : P_Bᵀ * P_B - P_A * P_Aᵀ = 0 := by rw [hPB, hPA, sub_self]
  unfold gramImbalance muonLoRAWeightDecayStepB muonLoRAWeightDecayStepA
  ext i j
  have h0ij : (P_Bᵀ * P_B) i j - (P_A * P_Aᵀ) i j = 0 := by
    simpa [Matrix.sub_apply] using congrFun (congrFun hdiff i) j
  simp only [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.sub_mul, Matrix.mul_sub,
    Matrix.smul_mul, Matrix.mul_smul, Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply,
    smul_eq_mul]
  linear_combination (η ^ 2) * h0ij

private theorem sum_smul_mul_left_mat {ι : Type*} {a b c : ℕ} (s : Finset ι) (p : ι → ℝ)
    (X : Matrix (Fin a) (Fin b) ℝ) (Y : ι → Matrix (Fin b) (Fin c) ℝ) :
    ∑ i ∈ s, p i • (X * Y i) = X * (∑ i ∈ s, p i • Y i) := by
  rw [Matrix.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => (Matrix.mul_smul _ _ _).symm

private theorem sum_smul_mul_right_mat {ι : Type*} {a b c : ℕ} (s : Finset ι) (p : ι → ℝ)
    (X : ι → Matrix (Fin a) (Fin b) ℝ) (Y : Matrix (Fin b) (Fin c) ℝ) :
    ∑ i ∈ s, p i • (X i * Y) = (∑ i ∈ s, p i • X i) * Y := by
  rw [Matrix.sum_mul]
  exact Finset.sum_congr rfl fun _ _ => (Matrix.smul_mul _ _ _).symm

private theorem transpose_weightedMean {ι : Type*} {a b : ℕ} (s : Finset ι) (p : ι → ℝ)
    (X : ι → Matrix (Fin a) (Fin b) ℝ) :
    (weightedMean s p X)ᵀ = ∑ i ∈ s, p i • (X i)ᵀ := by
  ext r c
  simp only [weightedMean, Matrix.transpose_apply, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]

/-- **Exact Finite Mini-Batch Expected Gram Imbalance (Zero Noise-Covariance Aspect Drift):**
for ANY finite mini-batch distribution `(s, p)` (`∑_{i ∈ s} p_i = 1`) of full-rank polar factors
(`(P_B i)ᵀ (P_B i) = I_r`, `(P_A i) (P_A i)ᵀ = I_r`), the expected Gram imbalance depends ONLY on
the mean polar factors `(P̄_B, P̄_A)` with **zero** `rightNoiseCov`/`leftNoiseCov` terms and
**zero** rectangular aspect-ratio `(m - n)` penalty. -/
theorem muon_minibatch_expected_gramImbalance_exact {ι : Type*} {m r n : ℕ}
    (s : Finset ι) (p : ι → ℝ) (hp : ∑ i ∈ s, p i = 1) (η : ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (P_B : ι → Matrix (Fin m) (Fin r) ℝ) (P_A : ι → Matrix (Fin r) (Fin n) ℝ)
    (hPB : ∀ i ∈ s, (P_B i)ᵀ * P_B i = 1) (hPA : ∀ i ∈ s, P_A i * (P_A i)ᵀ = 1) :
    ∑ i ∈ s, p i • gramImbalance (B - η • P_B i) (A - η • P_A i) =
      gramImbalance B A -
        η • (Bᵀ * weightedMean s p P_B + (weightedMean s p P_B)ᵀ * B -
          A * (weightedMean s p P_A)ᵀ - weightedMean s p P_A * Aᵀ) := by
  have hstep : ∀ i ∈ s,
      p i • gramImbalance (B - η • P_B i) (A - η • P_A i) =
        p i • gramImbalance B A -
          η • (p i • (Bᵀ * P_B i) + p i • ((P_B i)ᵀ * B) -
            p i • (A * (P_A i)ᵀ) - p i • (P_A i * Aᵀ)) := fun i hi => by
    rw [muon_gramImbalance_second_order_cancel η B (P_B i) A (P_A i) (hPB i hi) (hPA i hi),
      smul_sub, smul_comm (p i) η]
    congr 2
    rw [smul_sub, smul_sub, smul_add]
  rw [Finset.sum_congr rfl hstep, Finset.sum_sub_distrib, ← Finset.sum_smul, hp, one_smul,
    ← Finset.smul_sum, Finset.sum_sub_distrib, Finset.sum_sub_distrib, Finset.sum_add_distrib,
    sum_smul_mul_left_mat, sum_smul_mul_right_mat, sum_smul_mul_left_mat, sum_smul_mul_right_mat,
    ← transpose_weightedMean, ← transpose_weightedMean]
  rfl

/-- **Zero-Mean Mini-Batch Exact Invariance Across All Rectangular Aspect Ratios (`m ≠ n`):**
whenever the mini-batch polar factors have zero mean (`P̄_B = 0`, `P̄_A = 0`), expected Gram
imbalance is identically preserved at EVERY step size `η ∈ ℝ` and EVERY rectangular `(m, n)`. -/
theorem muon_minibatch_zero_mean_preserves_gramImbalance {ι : Type*} {m r n : ℕ}
    (s : Finset ι) (p : ι → ℝ) (hp : ∑ i ∈ s, p i = 1) (η : ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (P_B : ι → Matrix (Fin m) (Fin r) ℝ) (P_A : ι → Matrix (Fin r) (Fin n) ℝ)
    (hPB : ∀ i ∈ s, (P_B i)ᵀ * P_B i = 1) (hPA : ∀ i ∈ s, P_A i * (P_A i)ᵀ = 1)
    (hmB : weightedMean s p P_B = 0) (hmA : weightedMean s p P_A = 0) :
    ∑ i ∈ s, p i • gramImbalance (B - η • P_B i) (A - η • P_A i) = gramImbalance B A := by
  rw [muon_minibatch_expected_gramImbalance_exact s p hp η B A P_B P_A hPB hPA, hmB, hmA]
  simp

/-- Starting balanced (`gramImbalance B A = 0`), zero-mean full-rank mini-batch polar noise keeps
expected Gram imbalance identically `0` for every `η ∈ ℝ` and every rectangular `(m, n)`. -/
theorem muon_minibatch_zero_mean_preserves_balanced {ι : Type*} {m r n : ℕ}
    (s : Finset ι) (p : ι → ℝ) (hp : ∑ i ∈ s, p i = 1) (η : ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (P_B : ι → Matrix (Fin m) (Fin r) ℝ) (P_A : ι → Matrix (Fin r) (Fin n) ℝ)
    (hbal : gramImbalance B A = 0)
    (hPB : ∀ i ∈ s, (P_B i)ᵀ * P_B i = 1) (hPA : ∀ i ∈ s, P_A i * (P_A i)ᵀ = 1)
    (hmB : weightedMean s p P_B = 0) (hmA : weightedMean s p P_A = 0) :
    ∑ i ∈ s, p i • gramImbalance (B - η • P_B i) (A - η • P_A i) = 0 := by
  rw [muon_minibatch_zero_mean_preserves_gramImbalance s p hp η B A P_B P_A hPB hPA hmB hmA, hbal]

/-- **Honest Rank-Deficiency Boundary (Entry Value):**
if `P_B = diag(1, 0)` (rank 1 on `r = 2`) while `P_A = I₂` (rank 2), starting from balanced
`B = A = 0` leaves exact second-order defect `-(η²)` in entry `(1, 1)`. -/
theorem rank_deficient_polar_second_order_entry (η : ℝ) :
    let P_B : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![1, 0]
    let P_A : Matrix (Fin 2) (Fin 2) ℝ := 1
    gramImbalance ((0 : Matrix (Fin 2) (Fin 2) ℝ) - η • P_B)
      ((0 : Matrix (Fin 2) (Fin 2) ℝ) - η • P_A) 1 1 = -(η ^ 2) := by
  intro P_B P_A
  have hexp := muon_gramImbalance_general_exact η (0 : Matrix (Fin 2) (Fin 2) ℝ) P_B 0 P_A
  unfold muonLoRAStepB muonLoRAStepA at hexp
  rw [hexp]
  simp only [gramImbalance, P_B, P_A, Matrix.transpose_zero, Matrix.zero_mul, Matrix.mul_zero,
    sub_self, add_zero, smul_zero, zero_add, Matrix.diagonal_transpose,
    Matrix.diagonal_mul_diagonal, Matrix.transpose_one, Matrix.mul_one, Matrix.smul_apply,
    Matrix.sub_apply, Matrix.diagonal_apply_eq, Matrix.one_apply_eq, smul_eq_mul,
    Matrix.cons_val_one, Matrix.cons_val_zero]
  ring

/-- **Honest Rank-Deficiency Boundary (Nonzero Defect):**
for every `η ≠ 0`, the unmatched rank-deficient polar pair `(diag(1, 0), I₂)` leaves a strictly
nonzero Gram imbalance — proving matching polar projections (`P_Bᵀ P_B = P_A P_Aᵀ`) is necessary. -/
theorem rank_deficient_polar_breaks_second_order_cancel {η : ℝ} (hη : η ≠ 0) :
    let P_B : Matrix (Fin 2) (Fin 2) ℝ := Matrix.diagonal ![1, 0]
    let P_A : Matrix (Fin 2) (Fin 2) ℝ := 1
    gramImbalance ((0 : Matrix (Fin 2) (Fin 2) ℝ) - η • P_B)
      ((0 : Matrix (Fin 2) (Fin 2) ℝ) - η • P_A) ≠ 0 := by
  intro P_B P_A h0
  have hval := rank_deficient_polar_second_order_entry η
  have h11 := congrFun (congrFun h0 1) 1
  rw [hval, Matrix.zero_apply] at h11
  exact hη (sq_eq_zero_iff.mp (neg_eq_zero.mp h11))

end SecondOrderCancellation

/-! ## Section 2: Aligned SVD Factor-Gradient Polar Optimality & All-Orders Evolution -/

section AlignedSVDEvolution

/-- On an aligned SVD triple `B = U_B Σ_B Rᵀ`, `A = R Σ_A V_Aᵀ`, `G = U_B Σ_G V_Aᵀ` (`V_Aᵀ V_A = 1`),
the factor gradient `G Aᵀ` is itself SVD-factored as `U_B diag(σ_G * σ_A) Rᵀ`. -/
theorem aligned_factorGradB_eq_svd {m r n : ℕ}
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_A σ_G : Fin r → ℝ)
    (hV : V_Aᵀ * V_A = 1) :
    svdMatrix U_B σ_G V_A * (svdMatrix R σ_A V_A)ᵀ =
      svdMatrix U_B (fun k => σ_G k * σ_A k) R := by
  unfold svdMatrix
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
    Matrix.diagonal_transpose]
  calc
    U_B * Matrix.diagonal σ_G * V_Aᵀ * (V_A * (Matrix.diagonal σ_A * Rᵀ))
        = U_B * Matrix.diagonal σ_G * (V_Aᵀ * V_A) * Matrix.diagonal σ_A * Rᵀ := by
          simp only [Matrix.mul_assoc]
    _ = U_B * (Matrix.diagonal σ_G * Matrix.diagonal σ_A) * Rᵀ := by
          rw [hV, Matrix.mul_one]; simp only [Matrix.mul_assoc]
    _ = U_B * Matrix.diagonal (fun k => σ_G k * σ_A k) * Rᵀ := by
          rw [Matrix.diagonal_mul_diagonal]

/-- On an aligned SVD triple `B = U_B Σ_B Rᵀ`, `A = R Σ_A V_Aᵀ`, `G = U_B Σ_G V_Aᵀ` (`U_Bᵀ U_B = 1`),
the factor gradient `Bᵀ G` is itself SVD-factored as `R diag(σ_B * σ_G) V_Aᵀ`. -/
theorem aligned_factorGradA_eq_svd {m r n : ℕ}
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_G : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) :
    (svdMatrix U_B σ_B R)ᵀ * svdMatrix U_B σ_G V_A =
      svdMatrix R (fun k => σ_B k * σ_G k) V_A := by
  unfold svdMatrix
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
    Matrix.diagonal_transpose]
  calc
    R * (Matrix.diagonal σ_B * U_Bᵀ) * (U_B * Matrix.diagonal σ_G * V_Aᵀ)
        = R * Matrix.diagonal σ_B * (U_Bᵀ * U_B) * Matrix.diagonal σ_G * V_Aᵀ := by
          simp only [Matrix.mul_assoc]
    _ = R * (Matrix.diagonal σ_B * Matrix.diagonal σ_G) * V_Aᵀ := by
          rw [hU, Matrix.mul_one]; simp only [Matrix.mul_assoc]
    _ = R * Matrix.diagonal (fun k => σ_B k * σ_G k) * V_Aᵀ := by
          rw [Matrix.diagonal_mul_diagonal]

/-- **Bridge to `SpectralPolarSteepestDescent.muon_polar_steepest_descent_unique`:**
for strictly positive aligned spectra (`σ_G > 0`, `σ_A > 0`), `polarFactor U_B R = U_B Rᵀ` is the
**unique** unit-spectral-norm Muon steepest-descent maximizer of the factor gradient `G Aᵀ`. -/
theorem aligned_factorGradB_unique_polar_maximizer {m r n : ℕ}
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_A σ_G : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hR : Rᵀ * R = 1) (hV : V_Aᵀ * V_A = 1)
    (hσA : ∀ k, 0 < σ_A k) (hσG : ∀ k, 0 < σ_G k)
    {Δ : Matrix (Fin m) (Fin r) ℝ} (hΔ : ‖matToCLM Δ‖ ≤ 1)
    (hmax : ((svdMatrix U_B σ_G V_A * (svdMatrix R σ_A V_A)ᵀ)ᵀ * Δ).trace =
      ∑ k : Fin r, σ_G k * σ_A k) :
    Δ = polarFactor U_B R := by
  rw [aligned_factorGradB_eq_svd U_B R V_A σ_A σ_G hV] at hmax
  exact muon_polar_steepest_descent_unique U_B R (fun k => σ_G k * σ_A k)
    hU hR (mul_eq_one_comm.mp hR) (fun k => mul_pos (hσG k) (hσA k)) hΔ hmax

/-- **Bridge to `SpectralPolarSteepestDescent.muon_polar_steepest_descent`:**
for nonnegative aligned spectra (`σ_B ≥ 0`, `σ_G ≥ 0`), `polarFactor R V_A = R V_Aᵀ` attains the
exact spectral–nuclear steepest-descent inner product `∑_k σ_{B,k} σ_{G,k}` against `Bᵀ G`. -/
theorem aligned_factorGradA_polar_attains_steepest_descent {m r n : ℕ}
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_G : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hR : Rᵀ * R = 1) (hV : V_Aᵀ * V_A = 1)
    (hσB : ∀ k, 0 ≤ σ_B k) (hσG : ∀ k, 0 ≤ σ_G k) :
    (((svdMatrix U_B σ_B R)ᵀ * svdMatrix U_B σ_G V_A)ᵀ * polarFactor R V_A).trace =
      ∑ k : Fin r, σ_B k * σ_G k := by
  rw [aligned_factorGradA_eq_svd U_B R V_A σ_B σ_G hU]
  exact (muon_polar_steepest_descent R V_A (fun k => σ_B k * σ_G k) hR hV
    (fun k => mul_nonneg (hσB k) (hσG k))).2.1

/-- One aligned Muon step shifts the singular values of `B = U_B diag(σ_B) Rᵀ` uniformly by `-η`. -/
theorem aligned_muonStepB_eq_svd {m r : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ) (σ_B : Fin r → ℝ) :
    svdMatrix U_B σ_B R - η • polarFactor U_B R =
      svdMatrix U_B (fun k => σ_B k - η) R := by
  unfold svdMatrix polarFactor
  have hdiag : Matrix.diagonal (fun k : Fin r => σ_B k - η) =
      Matrix.diagonal σ_B - η • (1 : Matrix (Fin r) (Fin r) ℝ) := by
    ext i j
    by_cases hij : i = j
    · subst hij; simp
    · simp [hij]
  rw [hdiag, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]

/-- One aligned Muon step shifts the singular values of `A = R diag(σ_A) V_Aᵀ` uniformly by `-η`. -/
theorem aligned_muonStepA_eq_svd {r n : ℕ} (η : ℝ)
    (R : Matrix (Fin r) (Fin r) ℝ) (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_A : Fin r → ℝ) :
    svdMatrix R σ_A V_A - η • polarFactor R V_A =
      svdMatrix R (fun k => σ_A k - η) V_A := by
  unfold svdMatrix polarFactor
  have hdiag : Matrix.diagonal (fun k : Fin r => σ_A k - η) =
      Matrix.diagonal σ_A - η • (1 : Matrix (Fin r) (Fin r) ℝ) := by
    ext i j
    by_cases hij : i = j
    · subst hij; simp
    · simp [hij]
  rw [hdiag, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]

/-- Exact Gram imbalance of any aligned SVD pair `(B, A)`:
`gramImbalance (U_B Σ_B Rᵀ) (R Σ_A V_Aᵀ) = R diag(σ_B² - σ_A²) Rᵀ`. -/
theorem aligned_svd_gramImbalance_initial {m r n : ℕ}
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_A : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hV : V_Aᵀ * V_A = 1) :
    gramImbalance (svdMatrix U_B σ_B R) (svdMatrix R σ_A V_A) =
      svdMatrix R (fun k => σ_B k ^ 2 - σ_A k ^ 2) R := by
  have hB : (svdMatrix U_B σ_B R)ᵀ * svdMatrix U_B σ_B R =
      svdMatrix R (fun k => σ_B k * σ_B k) R :=
    aligned_factorGradA_eq_svd U_B R R σ_B σ_B hU
  have hA : svdMatrix R σ_A V_A * (svdMatrix R σ_A V_A)ᵀ =
      svdMatrix R (fun k => σ_A k * σ_A k) R :=
    aligned_factorGradB_eq_svd R R V_A σ_A σ_A hV
  unfold gramImbalance
  rw [hB, hA]
  unfold svdMatrix
  rw [← Matrix.sub_mul, ← Matrix.mul_sub]
  congr 2
  ext i j
  by_cases hij : i = j
  · subst hij; simp [sq]
  · simp [hij]

/-- **Exact All-Orders Aligned SVD Evolution Identity:**
under one Muon polar step of arbitrary step size `η ∈ ℝ`,
`I(B₁, A₁) = R diag((σ_{B,k} - σ_{A,k})(σ_{B,k} + σ_{A,k} - 2 η)) Rᵀ`. -/
theorem aligned_svd_muon_gramImbalance_exact {m r n : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_A : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hV : V_Aᵀ * V_A = 1) :
    gramImbalance (svdMatrix U_B σ_B R - η • polarFactor U_B R)
      (svdMatrix R σ_A V_A - η • polarFactor R V_A) =
      svdMatrix R (fun k => (σ_B k - σ_A k) * (σ_B k + σ_A k - 2 * η)) R := by
  rw [aligned_muonStepB_eq_svd, aligned_muonStepA_eq_svd,
    aligned_svd_gramImbalance_initial U_B R V_A _ _ hU hV]
  congr 1
  funext k
  ring

/-- **All-Step-Size Balanced Invariance:**
starting from balanced aligned singular values (`σ_B = σ_A`), Muon preserves exact Gram balance
`I(B₁, A₁) = 0` at **every** step size `η ∈ ℝ` (no small-step assumption required). -/
theorem aligned_svd_muon_balanced_invariant {m r n : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hV : V_Aᵀ * V_A = 1) :
    gramImbalance (svdMatrix U_B σ R - η • polarFactor U_B R)
      (svdMatrix R σ V_A - η • polarFactor R V_A) = 0 := by
  rw [aligned_svd_muon_gramImbalance_exact η U_B R V_A σ σ hU hV]
  unfold svdMatrix
  have h0 : (fun k : Fin r => (σ k - σ k) * (σ k + σ k - 2 * η)) = fun _ => 0 := by
    funext k; ring
  rw [h0, Matrix.diagonal_zero, Matrix.mul_zero, Matrix.zero_mul]

/-- **Bridge to `LoRAGaugeOptimality.balanced_gram_global_min`:**
balanced aligned SVD initialization remains at the global minimum of `loraCost` across the entire
`GL(r)` gauge orbit at every Muon step size `η ∈ ℝ`. -/
theorem aligned_svd_muon_balanced_stays_lora_optimal {m r n : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hV : V_Aᵀ * V_A = 1)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ) :
    loraCost (svdMatrix U_B σ R - η • polarFactor U_B R)
      (svdMatrix R σ V_A - η • polarFactor R V_A) ≤
      loraCost ((svdMatrix U_B σ R - η • polarFactor U_B R) * G.val)
        (G.inv * (svdMatrix R σ V_A - η • polarFactor R V_A)) := by
  have hbal :
      (svdMatrix U_B σ R - η • polarFactor U_B R)ᵀ * (svdMatrix U_B σ R - η • polarFactor U_B R) =
        (svdMatrix R σ V_A - η • polarFactor R V_A) *
          (svdMatrix R σ V_A - η • polarFactor R V_A)ᵀ :=
    (gramImbalance_eq_zero_iff _ _).mp (aligned_svd_muon_balanced_invariant η U_B R V_A σ hU hV)
  exact balanced_gram_global_min _ _ hbal G

end AlignedSVDEvolution

/-! ## Section 3: Zero-Weight-Decay Frobenius Contraction, Overshoot Boundary & 1-Step Balance -/

section SelfBalancingContraction

/-- Exact squared Frobenius norm of the post-step Gram imbalance on an aligned SVD pair. -/
theorem aligned_svd_muon_frobSq_exact {m r n : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_A : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hR : Rᵀ * R = 1) (hV : V_Aᵀ * V_A = 1) :
    frobSq (gramImbalance (svdMatrix U_B σ_B R - η • polarFactor U_B R)
      (svdMatrix R σ_A V_A - η • polarFactor R V_A)) =
      ∑ k : Fin r, ((σ_B k - σ_A k) * (σ_B k + σ_A k - 2 * η)) ^ 2 := by
  rw [aligned_svd_muon_gramImbalance_exact η U_B R V_A σ_B σ_A hU hV]
  exact svdMatrix_frobSq R R _ hR hR

/-- **Exact All-Orders Frobenius Dissipation Identity (Zero Weight Decay `λ = 0`):**
`‖I(B, A)‖_F² - ‖I(B₁, A₁)‖_F² = ∑_k 4 η (σ_{B,k} + σ_{A,k} - η) (σ_{B,k} - σ_{A,k})²`. -/
theorem aligned_svd_muon_frobSq_dissipation_exact {m r n : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_A : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hR : Rᵀ * R = 1) (hV : V_Aᵀ * V_A = 1) :
    frobSq (gramImbalance (svdMatrix U_B σ_B R) (svdMatrix R σ_A V_A)) -
      frobSq (gramImbalance (svdMatrix U_B σ_B R - η • polarFactor U_B R)
        (svdMatrix R σ_A V_A - η • polarFactor R V_A)) =
      ∑ k : Fin r, 4 * η * (σ_B k + σ_A k - η) * (σ_B k - σ_A k) ^ 2 := by
  rw [aligned_svd_gramImbalance_initial U_B R V_A σ_B σ_A hU hV, svdMatrix_frobSq R R _ hR hR,
    aligned_svd_muon_frobSq_exact η U_B R V_A σ_B σ_A hU hR hV, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun k _ => by ring

/-- Non-increasing Gram-imbalance Frobenius norm across `0 ≤ η ≤ min_k (σ_{B,k} + σ_{A,k})`. -/
theorem aligned_svd_muon_frobSq_nonincreasing {m r n : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_A : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hR : Rᵀ * R = 1) (hV : V_Aᵀ * V_A = 1)
    (hη0 : 0 ≤ η) (hη_le : ∀ k : Fin r, η ≤ σ_B k + σ_A k) :
    frobSq (gramImbalance (svdMatrix U_B σ_B R - η • polarFactor U_B R)
      (svdMatrix R σ_A V_A - η • polarFactor R V_A)) ≤
      frobSq (gramImbalance (svdMatrix U_B σ_B R) (svdMatrix R σ_A V_A)) := by
  have hdiss := aligned_svd_muon_frobSq_dissipation_exact η U_B R V_A σ_B σ_A hU hR hV
  have hnn : 0 ≤ ∑ k : Fin r, 4 * η * (σ_B k + σ_A k - η) * (σ_B k - σ_A k) ^ 2 :=
    Finset.sum_nonneg fun k _ => by
      have h1 : 0 ≤ σ_B k + σ_A k - η := sub_nonneg.mpr (hη_le k)
      positivity
  linarith

/-- **Strict Zero-Weight-Decay Self-Balancing Contraction:**
any unbalanced aligned SVD pair (`∃ k, σ_B k ≠ σ_A k`) strictly contracts
`‖I(B₁, A₁)‖_F² < ‖I(B, A)‖_F²` toward `LoRAGaugeOptimality`'s balanced manifold for every step
size `0 < η < min_k (σ_{B,k} + σ_{A,k})` with zero weight decay (`λ = 0`). -/
theorem aligned_svd_muon_frobSq_strict_contraction {m r n : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_A : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hR : Rᵀ * R = 1) (hV : V_Aᵀ * V_A = 1)
    (hη0 : 0 < η) (hη_lt : ∀ k : Fin r, η < σ_B k + σ_A k)
    (hunbal : ∃ k : Fin r, σ_B k ≠ σ_A k) :
    frobSq (gramImbalance (svdMatrix U_B σ_B R - η • polarFactor U_B R)
      (svdMatrix R σ_A V_A - η • polarFactor R V_A)) <
      frobSq (gramImbalance (svdMatrix U_B σ_B R) (svdMatrix R σ_A V_A)) := by
  have hdiss := aligned_svd_muon_frobSq_dissipation_exact η U_B R V_A σ_B σ_A hU hR hV
  obtain ⟨k0, hk0⟩ := hunbal
  have hpos : 0 < ∑ k : Fin r, 4 * η * (σ_B k + σ_A k - η) * (σ_B k - σ_A k) ^ 2 := by
    refine Finset.sum_pos' (fun k _ => ?_) ⟨k0, Finset.mem_univ k0, ?_⟩
    · have h1 : 0 ≤ σ_B k + σ_A k - η := sub_nonneg.mpr (hη_lt k).le
      positivity
    · have h1 : 0 < σ_B k0 + σ_A k0 - η := sub_pos.mpr (hη_lt k0)
      have h2 : 0 < (σ_B k0 - σ_A k0) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hk0)
      positivity
  linarith

/-- **Sharp Step-Size Overshoot Boundary:**
if `η` exceeds every singular-value sum (`∀ k, σ_B k + σ_A k < η`, `0 < η`) on an unbalanced pair,
imbalance strictly **increases** (`‖I(B, A)‖_F² < ‖I(B₁, A₁)‖_F²`), proving the stability upper
bound `η < min_k (σ_{B,k} + σ_{A,k})` is sharp. -/
theorem aligned_svd_muon_frobSq_overshoot_strict_increase {m r n : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_A : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hR : Rᵀ * R = 1) (hV : V_Aᵀ * V_A = 1)
    (hη0 : 0 < η) (hη_gt : ∀ k : Fin r, σ_B k + σ_A k < η)
    (hunbal : ∃ k : Fin r, σ_B k ≠ σ_A k) :
    frobSq (gramImbalance (svdMatrix U_B σ_B R) (svdMatrix R σ_A V_A)) <
      frobSq (gramImbalance (svdMatrix U_B σ_B R - η • polarFactor U_B R)
        (svdMatrix R σ_A V_A - η • polarFactor R V_A)) := by
  have hdiss := aligned_svd_muon_frobSq_dissipation_exact η U_B R V_A σ_B σ_A hU hR hV
  obtain ⟨k0, hk0⟩ := hunbal
  have hneg : ∑ k : Fin r, 4 * η * (σ_B k + σ_A k - η) * (σ_B k - σ_A k) ^ 2 < 0 := by
    have hpos : 0 < ∑ k : Fin r, 4 * η * (η - (σ_B k + σ_A k)) * (σ_B k - σ_A k) ^ 2 := by
      refine Finset.sum_pos' (fun k _ => ?_) ⟨k0, Finset.mem_univ k0, ?_⟩
      · have h1 : 0 ≤ η - (σ_B k + σ_A k) := sub_nonneg.mpr (hη_gt k).le
        positivity
      · have h1 : 0 < η - (σ_B k0 + σ_A k0) := sub_pos.mpr (hη_gt k0)
        have h2 : 0 < (σ_B k0 - σ_A k0) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hk0)
        positivity
    have hneg_eq :
        ∑ k : Fin r, 4 * η * (σ_B k + σ_A k - η) * (σ_B k - σ_A k) ^ 2 =
          -(∑ k : Fin r, 4 * η * (η - (σ_B k + σ_A k)) * (σ_B k - σ_A k) ^ 2) := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun k _ => by ring
    linarith
  linarith

/-- **One-Step Exact Balance Attainment:**
whenever every aligned mode satisfies `σ_B k + σ_A k = 2 * η`, a single Muon step hits exact
Gram balance `I(B₁, A₁) = 0`. -/
theorem aligned_svd_muon_one_step_exact_balance {m r n : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_A : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hV : V_Aᵀ * V_A = 1)
    (hstep : ∀ k : Fin r, σ_B k + σ_A k = 2 * η) :
    gramImbalance (svdMatrix U_B σ_B R - η • polarFactor U_B R)
      (svdMatrix R σ_A V_A - η • polarFactor R V_A) = 0 := by
  rw [aligned_svd_muon_gramImbalance_exact η U_B R V_A σ_B σ_A hU hV]
  unfold svdMatrix
  have h0 : (fun k : Fin r => (σ_B k - σ_A k) * (σ_B k + σ_A k - 2 * η)) = fun _ => 0 := by
    funext k
    rw [hstep k]
    ring
  rw [h0, Matrix.diagonal_zero, Matrix.mul_zero, Matrix.zero_mul]

/-- One-step exact balance lands directly on `LoRAGaugeOptimality`'s global minimum across `GL(r)`. -/
theorem aligned_svd_muon_one_step_attains_lora_optimal {m r n : ℕ} (η : ℝ)
    (U_B : Matrix (Fin m) (Fin r) ℝ) (R : Matrix (Fin r) (Fin r) ℝ)
    (V_A : Matrix (Fin n) (Fin r) ℝ) (σ_B σ_A : Fin r → ℝ)
    (hU : U_Bᵀ * U_B = 1) (hV : V_Aᵀ * V_A = 1)
    (hstep : ∀ k : Fin r, σ_B k + σ_A k = 2 * η)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ) :
    loraCost (svdMatrix U_B σ_B R - η • polarFactor U_B R)
      (svdMatrix R σ_A V_A - η • polarFactor R V_A) ≤
      loraCost ((svdMatrix U_B σ_B R - η • polarFactor U_B R) * G.val)
        (G.inv * (svdMatrix R σ_A V_A - η • polarFactor R V_A)) := by
  have hbal :=
    (gramImbalance_eq_zero_iff _ _).mp
      (aligned_svd_muon_one_step_exact_balance η U_B R V_A σ_B σ_A hU hV hstep)
  exact balanced_gram_global_min _ _ hbal G

end SelfBalancingContraction

/-! ## Section 4: Concrete `4 : 1` FFN Witness Contrasting Muon vs. Euclidean SGD -/

section Concrete4to1FFNWitness

/-- Balanced `4 × 1` FFN up-projection LoRA factor `B = (1/2) [1, 1, 1, 1]ᵀ`. -/
def ffn4to1BalancedB : Matrix (Fin 4) (Fin 1) ℝ :=
  Matrix.of fun _ _ => (1 / 2 : ℝ)

/-- Balanced `1 × 1` FFN LoRA factor `A = [1]`. -/
def ffn4to1BalancedA : Matrix (Fin 1) (Fin 1) ℝ :=
  1

/-- Uniform 8-sample probability distribution on `Fin 4 × Bool`. -/
def ffn4to1BatchProb : (Fin 4 × Bool) → ℝ :=
  fun _ => (1 / 8 : ℝ)

/-- 8-sample isotropic zero-mean mini-batch gradients `G(j, b) = ±2 e_j` (`Cov_R = 4 I₁`,
`Cov_L = I₄`, unit entrywise variance `v = 1`). -/
def ffn4to1NoiseBatch : (Fin 4 × Bool) → Matrix (Fin 4) (Fin 1) ℝ :=
  fun kb => Matrix.of fun i _ => if i = kb.1 then (if kb.2 then 2 else -2) else 0

/-- Exact per-sample Muon polar factor of `G_B(j, b) = G(j, b) Aᵀ = ±2 e_j`: `P_B(j, b) = ±e_j`. -/
def ffn4to1PolarB : (Fin 4 × Bool) → Matrix (Fin 4) (Fin 1) ℝ :=
  fun kb => Matrix.of fun i _ => if i = kb.1 then (if kb.2 then 1 else -1) else 0

/-- Exact per-sample Muon polar factor of `G_A(j, b) = Bᵀ G(j, b) = [±1]`: `P_A(j, b) = [±1]`. -/
def ffn4to1PolarA : (Fin 4 × Bool) → Matrix (Fin 1) (Fin 1) ℝ :=
  fun kb => Matrix.of fun _ _ => if kb.2 then 1 else -1

private theorem ffn4to1_prob_sum : ∑ k : Fin 4 × Bool, ffn4to1BatchProb k = 1 := by
  simp [ffn4to1BatchProb]

theorem ffn4to1_initial_balanced :
    gramImbalance ffn4to1BalancedB ffn4to1BalancedA = 0 := by
  ext i j
  fin_cases i; fin_cases j
  simp [gramImbalance, ffn4to1BalancedB, ffn4to1BalancedA, Matrix.mul_apply]
  norm_num

theorem ffn4to1_noiseBatch_mean_zero :
    weightedMean Finset.univ ffn4to1BatchProb ffn4to1NoiseBatch = 0 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [weightedMean, ffn4to1BatchProb, ffn4to1NoiseBatch, Fintype.sum_prod_type,
      Matrix.sum_apply]

theorem ffn4to1_noiseBatch_rightCov :
    rightNoiseCov Finset.univ ffn4to1BatchProb ffn4to1NoiseBatch =
      ((4 : ℝ) * 1) • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
  ext i j
  fin_cases i; fin_cases j
  rw [rightNoiseCov, ffn4to1_noiseBatch_mean_zero]
  simp [ffn4to1BatchProb, ffn4to1NoiseBatch, Fintype.sum_prod_type, Matrix.sum_apply,
    Matrix.mul_apply]
  norm_num

theorem ffn4to1_noiseBatch_leftCov :
    leftNoiseCov Finset.univ ffn4to1BatchProb ffn4to1NoiseBatch =
      ((1 : ℝ) * 1) • (1 : Matrix (Fin 4) (Fin 4) ℝ) := by
  ext i j
  rw [leftNoiseCov, ffn4to1_noiseBatch_mean_zero]
  fin_cases i <;> fin_cases j <;>
    (simp [ffn4to1BatchProb, ffn4to1NoiseBatch, Fintype.sum_prod_type, Matrix.sum_apply,
      Matrix.mul_apply]; try norm_num)

/-- Every sample factor gradient `G_B(j, b) = G(j, b) Aᵀ` equals `2 • P_B(j, b)`, certifying
`ffn4to1PolarB` is its exact polar factor. -/
theorem ffn4to1_polarB_matches_factorGrad (kb : Fin 4 × Bool) :
    ffn4to1NoiseBatch kb * ffn4to1BalancedAᵀ = (2 : ℝ) • ffn4to1PolarB kb := by
  ext i j
  fin_cases j
  rcases kb with ⟨k, b⟩
  cases b <;> by_cases hik : i = k <;>
    simp [ffn4to1NoiseBatch, ffn4to1BalancedA, ffn4to1PolarB, hik]

/-- Every sample factor gradient `G_A(j, b) = Bᵀ G(j, b)` equals `P_A(j, b)`, certifying
`ffn4to1PolarA` is its exact polar factor. -/
theorem ffn4to1_polarA_matches_factorGrad (kb : Fin 4 × Bool) :
    ffn4to1BalancedBᵀ * ffn4to1NoiseBatch kb = ffn4to1PolarA kb := by
  ext i j
  fin_cases i; fin_cases j
  rcases kb with ⟨k, b⟩
  fin_cases k <;> cases b <;>
    simp [ffn4to1BalancedB, ffn4to1NoiseBatch, ffn4to1PolarA, Matrix.mul_apply]

/-- **Euclidean SGD Breaks Balance on the `4 : 1` FFN Mini-Batch by Exact `+3 η²`:**
wired directly to `StochasticNoetherDrift.sgd_rectangular_aspect_ratio_breaking`. -/
theorem ffn4to1_sgd_expected_imbalance (η lam : ℝ) :
    ∑ k : Fin 4 × Bool,
      ffn4to1BatchProb k •
        gramImbalance (gdWeightDecayStepB η lam (ffn4to1NoiseBatch k) ffn4to1BalancedB ffn4to1BalancedA)
          (gdWeightDecayStepA η lam (ffn4to1NoiseBatch k) ffn4to1BalancedB ffn4to1BalancedA) =
      (3 * η ^ 2) • (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
  have hsgd := (sgd_rectangular_aspect_ratio_breaking Finset.univ ffn4to1BatchProb
    ffn4to1_prob_sum ffn4to1NoiseBatch η lam 1 ffn4to1BalancedB ffn4to1BalancedA
    ffn4to1_noiseBatch_mean_zero ffn4to1_initial_balanced
    (by simpa using ffn4to1_noiseBatch_rightCov)
    (by simpa using ffn4to1_noiseBatch_leftCov)).2.1
  have hBtB : ffn4to1BalancedBᵀ * ffn4to1BalancedB = (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
    ext i j; fin_cases i; fin_cases j
    simp [ffn4to1BalancedB, Matrix.mul_apply]; norm_num
  rw [hsgd, hBtB]
  congr 1
  ring

/-- Euclidean SGD breaks balance on the `4 : 1` FFN witness for every `η ≠ 0`. -/
theorem ffn4to1_sgd_breaks_balance {η lam : ℝ} (hη : η ≠ 0) :
    ∑ k : Fin 4 × Bool,
      ffn4to1BatchProb k •
        gramImbalance (gdWeightDecayStepB η lam (ffn4to1NoiseBatch k) ffn4to1BalancedB ffn4to1BalancedA)
          (gdWeightDecayStepA η lam (ffn4to1NoiseBatch k) ffn4to1BalancedB ffn4to1BalancedA) ≠ 0 := by
  rw [ffn4to1_sgd_expected_imbalance η lam]
  intro h0
  have h00 := congrFun (congrFun h0 0) 0
  simp only [Matrix.smul_apply, Matrix.one_apply_eq, Matrix.zero_apply, smul_eq_mul, mul_one] at h00
  have hsq : η ^ 2 = 0 := by linarith
  exact hη (sq_eq_zero_iff.mp hsq)

/-- **Muon Preserves Exact `0` Expected Gram Imbalance on the Identical `4 : 1` FFN Mini-Batch:**
for **every** `η ∈ ℝ`, contrasting directly with `ffn4to1_sgd_expected_imbalance` (`3 η² ≠ 0`) and
`RectangularLoRANoisePenalty.aspectOverhead_four` (`+25%`). -/
theorem ffn4to1_muon_expected_imbalance_zero (η : ℝ) :
    ∑ k : Fin 4 × Bool,
      ffn4to1BatchProb k •
        gramImbalance (ffn4to1BalancedB - η • ffn4to1PolarB k)
          (ffn4to1BalancedA - η • ffn4to1PolarA k) = 0 := by
  have hPB : ∀ k ∈ (Finset.univ : Finset (Fin 4 × Bool)),
      (ffn4to1PolarB k)ᵀ * ffn4to1PolarB k = 1 := by
    intro kb _
    rcases kb with ⟨k, b⟩
    ext i j; fin_cases i; fin_cases j
    fin_cases k <;> cases b <;>
      simp [ffn4to1PolarB, Matrix.mul_apply]
  have hPA : ∀ k ∈ (Finset.univ : Finset (Fin 4 × Bool)),
      ffn4to1PolarA k * (ffn4to1PolarA k)ᵀ = 1 := by
    intro kb _
    rcases kb with ⟨k, b⟩
    ext i j; fin_cases i; fin_cases j
    cases b <;> simp [ffn4to1PolarA, Matrix.mul_apply]
  have hmB : weightedMean Finset.univ ffn4to1BatchProb ffn4to1PolarB = 0 := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [weightedMean, ffn4to1BatchProb, ffn4to1PolarB, Fintype.sum_prod_type, Matrix.sum_apply]
  have hmA : weightedMean Finset.univ ffn4to1BatchProb ffn4to1PolarA = 0 := by
    ext i j
    fin_cases i; fin_cases j
    simp [weightedMean, ffn4to1BatchProb, ffn4to1PolarA, Fintype.sum_prod_type]
  exact muon_minibatch_zero_mean_preserves_balanced Finset.univ ffn4to1BatchProb
    ffn4to1_prob_sum η ffn4to1BalancedB ffn4to1BalancedA ffn4to1PolarB ffn4to1PolarA
    ffn4to1_initial_balanced hPB hPA hmB hmA

/-- Concrete `4 : 1` FFN SGD rectangular equilibrium factor `B_eq = [2, 0, 0, 0]ᵀ` (`B_eqᵀ B_eq = 4`). -/
def ffn4to1EqB : Matrix (Fin 4) (Fin 1) ℝ :=
  Matrix.of fun i _ => if i = 0 then 2 else 0

/-- Unit left singular frame `U_eq = [1, 0, 0, 0]ᵀ` aligned with `ffn4to1EqB`. -/
def ffn4to1EqU : Matrix (Fin 4) (Fin 1) ℝ :=
  Matrix.of fun i _ => if i = 0 then 1 else 0

/-- `(ffn4to1EqB, 1)` sits exactly on Euclidean SGD's `4 : 1` rectangular noise equilibrium
`1 • (Bᵀ B) = 4 • (A Aᵀ)`. -/
theorem ffn4to1Eq_is_sgd_equilibrium :
    (1 : ℝ) • (ffn4to1EqBᵀ * ffn4to1EqB) =
      (4 : ℝ) • ((1 : Matrix (Fin 1) (Fin 1) ℝ) * (1 : Matrix (Fin 1) (Fin 1) ℝ)ᵀ) := by
  ext i j
  fin_cases i; fin_cases j
  simp [ffn4to1EqB, Matrix.mul_apply]
  norm_num

/-- At `(ffn4to1EqB, 1)`, Euclidean SGD's equilibrium pays exact `aspectOverhead 4 = 1 / 4` (`+25%`)
over the optimal balanced Frobenius cost (wired directly to
`RectangularLoRANoisePenalty.ffn_4to1_exact_quarter_overhead` and `aspectOverhead_four`). -/
theorem ffn4to1Eq_sgd_pays_quarter_overhead :
    let s := (Real.sqrt 2)⁻¹
    loraCost ffn4to1EqB (1 : Matrix (Fin 1) (Fin 1) ℝ) -
        loraCost (s • ffn4to1EqB) (s⁻¹ • (1 : Matrix (Fin 1) (Fin 1) ℝ)) =
      aspectOverhead 4 * loraCost (s • ffn4to1EqB) (s⁻¹ • (1 : Matrix (Fin 1) (Fin 1) ℝ)) := by
  intro s
  have hq := (ffn_4to1_exact_quarter_overhead (m := 4) (r := 1) (n := 1) (by norm_num) (by norm_num)
    ffn4to1EqB (1 : Matrix (Fin 1) (Fin 1) ℝ) (by simpa using ffn4to1Eq_is_sgd_equilibrium)).2.2.2
  rw [aspectOverhead_four]
  exact hq

private theorem ffn4to1EqU_semiOrth : ffn4to1EqUᵀ * ffn4to1EqU = 1 := by
  ext i j; fin_cases i; fin_cases j
  simp [ffn4to1EqU, Matrix.mul_apply]

private theorem ffn4to1EqB_eq_svd :
    ffn4to1EqB = svdMatrix ffn4to1EqU (fun _ => (2 : ℝ)) (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
  ext i j; fin_cases i <;> fin_cases j <;>
    simp [ffn4to1EqB, ffn4to1EqU, svdMatrix, Matrix.mul_apply]

private theorem ffn4to1EqA_eq_svd :
    (1 : Matrix (Fin 1) (Fin 1) ℝ) =
      svdMatrix (1 : Matrix (Fin 1) (Fin 1) ℝ) (fun _ => (1 : ℝ)) (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
  ext i j; fin_cases i; fin_cases j
  simp [svdMatrix, Matrix.mul_apply]

/-- Starting from Euclidean SGD's `4 : 1` equilibrium `(ffn4to1EqB, 1)`, a single aligned Muon step
at `η = 3 / 2 = (2 + 1) / 2` lands on exact Gram balance `I(B₁, A₁) = 0`. -/
theorem ffn4to1Eq_muon_one_step_balances :
    gramImbalance (ffn4to1EqB - (3 / 2 : ℝ) • ffn4to1EqU)
      ((1 : Matrix (Fin 1) (Fin 1) ℝ) - (3 / 2 : ℝ) • (1 : Matrix (Fin 1) (Fin 1) ℝ)) = 0 := by
  have h1 : (1 : Matrix (Fin 1) (Fin 1) ℝ)ᵀ * 1 = 1 := by
    rw [Matrix.transpose_one, Matrix.one_mul]
  have h := aligned_svd_muon_one_step_exact_balance (3 / 2 : ℝ) ffn4to1EqU 1 1
    (fun _ => 2) (fun _ => 1) ffn4to1EqU_semiOrth h1 (fun _ => by norm_num)
  rwa [← ffn4to1EqB_eq_svd, ← ffn4to1EqA_eq_svd, polarFactor, polarFactor, Matrix.transpose_one,
    Matrix.mul_one, Matrix.one_mul] at h

/-- Across the entire open interval `0 < η < 3`, a single aligned Muon step strictly contracts the
`4 : 1` SGD equilibrium's Gram imbalance (`‖I₁‖_F² < ‖I‖_F²`) with zero weight decay. -/
theorem ffn4to1Eq_muon_strict_contraction_open {η : ℝ} (hη0 : 0 < η) (hη3 : η < 3) :
    frobSq (gramImbalance (ffn4to1EqB - η • ffn4to1EqU)
      ((1 : Matrix (Fin 1) (Fin 1) ℝ) - η • (1 : Matrix (Fin 1) (Fin 1) ℝ))) <
      frobSq (gramImbalance ffn4to1EqB (1 : Matrix (Fin 1) (Fin 1) ℝ)) := by
  have h1 : (1 : Matrix (Fin 1) (Fin 1) ℝ)ᵀ * 1 = 1 := by
    rw [Matrix.transpose_one, Matrix.one_mul]
  have h := aligned_svd_muon_frobSq_strict_contraction η ffn4to1EqU 1 1
    (fun _ => 2) (fun _ => 1) ffn4to1EqU_semiOrth h1 h1 hη0
    (fun _ => by linarith) ⟨0, by norm_num⟩
  rwa [← ffn4to1EqB_eq_svd, ← ffn4to1EqA_eq_svd, polarFactor, polarFactor, Matrix.transpose_one,
    Matrix.mul_one, Matrix.one_mul] at h

end Concrete4to1FFNWitness

end

end SequenceOptim.Training.MuonSpectralNormGauge
