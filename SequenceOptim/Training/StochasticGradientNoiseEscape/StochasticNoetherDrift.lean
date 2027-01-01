import Mathlib
import SequenceOptim.Training.NeuralNoetherConservation
import SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
import SequenceOptim.Foundations.LoRANuclearNormAndOrbit
import SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap

/-!
# Exact Finite-Batch Stochastic-Noise `O(η²)` Noether Imbalance Drift

Matrix bias–variance decompositions (`Cov_R`, `Cov_L`), exact expected Gram-imbalance drift for
weight-decayed SGD, isotropic self-balancing contraction, rectangular aspect-ratio symmetry
breaking (`𝔼[I(B₁, A₁)] = η² (m - n) v • (Bᵀ B)`), and an explicit 2-sample breaking witness.
-/

namespace SequenceOptim.Training.StochasticGradientNoiseEscape

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset
open SequenceOptim.Training.NeuralNoetherConservation
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap

section StochasticNoetherDrift

/-- Weighted mean matrix `Ḡ = ∑_{i ∈ s} p_i G_i` of a finite mini-batch gradient distribution. -/
def weightedMean {ι : Type*} {m n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (G : ι → Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  ∑ i ∈ s, p i • G i

/-- Right gradient-noise covariance `Cov_R = ∑_{i ∈ s} p_i (G_i - Ḡ)ᵀ (G_i - Ḡ)`. -/
def rightNoiseCov {ι : Type*} {m n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (G : ι → Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  let Gbar := weightedMean s p G
  ∑ i ∈ s, p i • ((G i - Gbar)ᵀ * (G i - Gbar))

/-- Left gradient-noise covariance `Cov_L = ∑_{i ∈ s} p_i (G_i - Ḡ) (G_i - Ḡ)ᵀ`. -/
def leftNoiseCov {ι : Type*} {m n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (G : ι → Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  let Gbar := weightedMean s p G
  ∑ i ∈ s, p i • ((G i - Gbar) * (G i - Gbar)ᵀ)

private theorem sum_smul_mul_right {ι : Type*} {a b c : ℕ} (s : Finset ι) (p : ι → ℝ)
    (X : ι → Matrix (Fin a) (Fin b) ℝ) (Y : Matrix (Fin b) (Fin c) ℝ) :
    ∑ i ∈ s, p i • (X i * Y) = (∑ i ∈ s, p i • X i) * Y := by
  rw [Matrix.sum_mul]; exact Finset.sum_congr rfl fun _ _ => (Matrix.smul_mul _ _ _).symm

private theorem sum_smul_mul_left {ι : Type*} {a b c : ℕ} (s : Finset ι) (p : ι → ℝ)
    (X : Matrix (Fin a) (Fin b) ℝ) (Y : ι → Matrix (Fin b) (Fin c) ℝ) :
    ∑ i ∈ s, p i • (X * Y i) = X * (∑ i ∈ s, p i • Y i) := by
  rw [Matrix.mul_sum]; exact Finset.sum_congr rfl fun _ _ => (Matrix.mul_smul _ _ _).symm

private theorem transpose_sum_smul {ι : Type*} {a b : ℕ} (s : Finset ι) (p : ι → ℝ)
    (X : ι → Matrix (Fin a) (Fin b) ℝ) :
    (∑ i ∈ s, p i • X i)ᵀ = ∑ i ∈ s, p i • (X i)ᵀ := by
  ext r c; simp only [Matrix.transpose_apply, Matrix.sum_apply, Matrix.smul_apply, smul_eq_mul]

/-- Zero-mean centered mini-batch perturbations: `∑_{i ∈ s} p_i (G_i - Ḡ) = 0`. -/
theorem weighted_perturbation_mean_zero {ι : Type*} {m n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (hp : ∑ i ∈ s, p i = 1) (G : ι → Matrix (Fin m) (Fin n) ℝ) :
    ∑ i ∈ s, p i • (G i - weightedMean s p G) = 0 := by
  simp_rw [smul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_smul, hp, one_smul]
  exact sub_self (weightedMean s p G)

/-- **Exact Right Matrix Bias–Variance Identity:**
`∑ p_i (G_iᵀ G_i) = Ḡᵀ Ḡ + Cov_R`. -/
theorem second_moment_right_bias_variance {ι : Type*} {m n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (hp : ∑ i ∈ s, p i = 1) (G : ι → Matrix (Fin m) (Fin n) ℝ) :
    ∑ i ∈ s, p i • ((G i)ᵀ * G i) =
      (weightedMean s p G)ᵀ * (weightedMean s p G) + rightNoiseCov s p G := by
  let Gbar := weightedMean s p G
  let ξ : ι → Matrix (Fin m) (Fin n) ℝ := fun i => G i - Gbar
  have hξ0 : ∑ i ∈ s, p i • ξ i = 0 := weighted_perturbation_mean_zero s p hp G
  have hexpand : ∀ i : ι, p i • ((G i)ᵀ * G i) =
      p i • (Gbarᵀ * Gbar) + p i • ((ξ i)ᵀ * Gbar) + p i • (Gbarᵀ * ξ i) + p i • ((ξ i)ᵀ * ξ i) := fun i => by
    rw [show G i = ξ i + Gbar by simp [ξ], Matrix.transpose_add, Matrix.add_mul, Matrix.mul_add,
      Matrix.mul_add]
    simp only [smul_add]; abel
  calc ∑ i ∈ s, p i • ((G i)ᵀ * G i)
      = ∑ i ∈ s, (p i • (Gbarᵀ * Gbar) + p i • ((ξ i)ᵀ * Gbar) + p i • (Gbarᵀ * ξ i) + p i • ((ξ i)ᵀ * ξ i)) :=
        Finset.sum_congr rfl fun i _ => hexpand i
    _ = ((∑ i ∈ s, p i) • (Gbarᵀ * Gbar)) + ((∑ i ∈ s, p i • ξ i)ᵀ * Gbar) +
          (Gbarᵀ * (∑ i ∈ s, p i • ξ i)) + rightNoiseCov s p G := by
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.sum_smul,
          sum_smul_mul_right, ← transpose_sum_smul, sum_smul_mul_left]; rfl
    _ = Gbarᵀ * Gbar + rightNoiseCov s p G := by
        rw [hp, one_smul, hξ0, Matrix.transpose_zero, Matrix.zero_mul, Matrix.mul_zero, add_zero, add_zero]

/-- **Exact Left Matrix Bias–Variance Identity:**
`∑ p_i (G_i G_iᵀ) = Ḡ Ḡᵀ + Cov_L`. -/
theorem second_moment_left_bias_variance {ι : Type*} {m n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (hp : ∑ i ∈ s, p i = 1) (G : ι → Matrix (Fin m) (Fin n) ℝ) :
    ∑ i ∈ s, p i • (G i * (G i)ᵀ) =
      (weightedMean s p G) * (weightedMean s p G)ᵀ + leftNoiseCov s p G := by
  have h := second_moment_right_bias_variance s p hp (fun i => (G i)ᵀ)
  have hmean : weightedMean s p (fun i => (G i)ᵀ) = (weightedMean s p G)ᵀ :=
    (transpose_sum_smul s p G).symm
  have hcov : rightNoiseCov s p (fun i => (G i)ᵀ) = leftNoiseCov s p G := by
    unfold rightNoiseCov leftNoiseCov
    dsimp only; rw [hmean]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Matrix.transpose_sub, Matrix.transpose_transpose]
  simpa only [Matrix.transpose_transpose, hmean, hcov] using h

/-- **Cyclic Trace Identity for Gradient-Noise Covariances:**
`tr(Cov_R) = tr(Cov_L)` for EVERY finite mini-batch distribution `(s, p, G)`. -/
theorem trace_rightNoiseCov_eq_trace_leftNoiseCov {ι : Type*} {m n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (G : ι → Matrix (Fin m) (Fin n) ℝ) :
    Matrix.trace (rightNoiseCov s p G) = Matrix.trace (leftNoiseCov s p G) := by
  unfold rightNoiseCov leftNoiseCov; dsimp only
  rw [Matrix.trace_sum, Matrix.trace_sum]
  exact Finset.sum_congr rfl fun _ _ => by rw [Matrix.trace_smul, Matrix.trace_smul, Matrix.trace_mul_comm]

/-- **Exact Finite-Batch Stochastic-Noise $O(\eta^2)$ Noether Imbalance Law
(`NeuralNoetherConservation` Bridge):**
For ANY finite mini-batch distribution `(s, p, G)` (`∑_{i ∈ s} p_i = 1`), step size `η`, weight
decay `lam`, and factors `(B, A)`:
`𝔼[I(B₁, A₁)] = (1 - η λ)² • I(B, A) + η² • (A (Ḡᵀ Ḡ + Cov_R) Aᵀ - Bᵀ (Ḡ Ḡᵀ + Cov_L) B)`. -/
theorem sgd_expected_gramImbalance_exact {ι : Type*} {m r n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (hp : ∑ i ∈ s, p i = 1) (G : ι → Matrix (Fin m) (Fin n) ℝ) (η lam : ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    let Gbar := weightedMean s p G
    ∑ i ∈ s, p i • gramImbalance (gdWeightDecayStepB η lam (G i) B A)
        (gdWeightDecayStepA η lam (G i) B A) =
      ((1 - η * lam) ^ 2) • gramImbalance B A +
        (η ^ 2) • (A * (Gbarᵀ * Gbar + rightNoiseCov s p G) * Aᵀ -
          Bᵀ * (Gbar * Gbarᵀ + leftNoiseCov s p G) * B) := by
  intro Gbar
  have hstep : ∀ i : ι,
      p i • gramImbalance (gdWeightDecayStepB η lam (G i) B A) (gdWeightDecayStepA η lam (G i) B A) =
        p i • (((1 - η * lam) ^ 2) • gramImbalance B A) +
          (η ^ 2) • (p i • (A * ((G i)ᵀ * G i) * Aᵀ) - p i • (Bᵀ * (G i * (G i)ᵀ) * B)) := fun i => by
    rw [discrete_gd_weightDecay_noether_defect_exact η lam (G i) B A, smul_add]
    congr 1; rw [smul_comm, smul_sub]; simp only [Matrix.mul_assoc]
  rw [Finset.sum_congr rfl fun i _ => hstep i, Finset.sum_add_distrib, ← Finset.sum_smul, hp, one_smul,
    ← Finset.smul_sum, Finset.sum_sub_distrib, sum_smul_mul_right, sum_smul_mul_left,
    second_moment_right_bias_variance s p hp G, sum_smul_mul_right, sum_smul_mul_left,
    second_moment_left_bias_variance s p hp G]

/-- **Global-Minimum Pure-Noise Noether Drift (`Ḡ = 0`, Balanced Init):**
Even at an EXACT global minimum where the full-batch gradient vanishes (`Ḡ = 0`) AND initial
factors are strictly balanced (`Bᵀ B = A Aᵀ`), finite-batch SGD noise drives an exact pure
$O(\eta^2)$ drift `η² (A Cov_R Aᵀ - Bᵀ Cov_L B)` which vanishes (for `η ≠ 0`) **if and only if**
`A Cov_R Aᵀ = Bᵀ Cov_L B` (the noise-equilibrium condition)! -/
theorem sgd_global_minimum_noise_noether_drift {ι : Type*} {m r n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (hp : ∑ i ∈ s, p i = 1) (G : ι → Matrix (Fin m) (Fin n) ℝ) (η lam : ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hmean : weightedMean s p G = 0) (hbal : gramImbalance B A = 0) :
    (∑ i ∈ s, p i • gramImbalance (gdWeightDecayStepB η lam (G i) B A)
        (gdWeightDecayStepA η lam (G i) B A) =
      (η ^ 2) • (A * rightNoiseCov s p G * Aᵀ - Bᵀ * leftNoiseCov s p G * B)) ∧
    (∑ i ∈ s, p i • gramImbalance (gdWeightDecayStepB η lam (G i) B A)
        (gdWeightDecayStepA η lam (G i) B A) = 0 ↔
      η = 0 ∨ A * rightNoiseCov s p G * Aᵀ = Bᵀ * leftNoiseCov s p G * B) := by
  have hexact := sgd_expected_gramImbalance_exact s p hp G η lam B A
  dsimp only at hexact
  simp only [hmean, hbal, smul_zero, zero_add, Matrix.transpose_zero, Matrix.zero_mul] at hexact
  exact ⟨hexact, by rw [hexact, smul_eq_zero, sq_eq_zero_iff, sub_eq_zero]⟩

/-- **Equal-Isotropic Noise Self-Balancing Contraction:**
When `Ḡ = 0` and left/right noise covariances are equal isotropic (`Cov_R = σ² I_n`,
`Cov_L = σ² I_m`), SGD noise **contracts** Gram imbalance at exact scalar rate
`(1 - η λ)² - η² σ²` — preserving exact balance (and `LoRAGaugeOptimality`'s global Frobenius
minimum) in expectation even at `lam = 0`! -/
theorem sgd_isotropic_noise_self_balancing_contraction {ι : Type*} {m r n : ℕ} (s : Finset ι)
    (p : ι → ℝ) (hp : ∑ i ∈ s, p i = 1) (G : ι → Matrix (Fin m) (Fin n) ℝ) (η lam σsq : ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hmean : weightedMean s p G = 0)
    (hCovR : rightNoiseCov s p G = σsq • (1 : Matrix (Fin n) (Fin n) ℝ))
    (hCovL : leftNoiseCov s p G = σsq • (1 : Matrix (Fin m) (Fin m) ℝ)) :
    ∑ i ∈ s, p i • gramImbalance (gdWeightDecayStepB η lam (G i) B A)
        (gdWeightDecayStepA η lam (G i) B A) =
      ((1 - η * lam) ^ 2 - η ^ 2 * σsq) • gramImbalance B A := by
  have hexact := sgd_expected_gramImbalance_exact s p hp G η lam B A
  dsimp only at hexact
  simp only [hmean, Matrix.transpose_zero, Matrix.zero_mul, zero_add, hCovR, hCovL] at hexact
  have hterm : A * (σsq • (1 : Matrix (Fin n) (Fin n) ℝ)) * Aᵀ -
      Bᵀ * (σsq • (1 : Matrix (Fin m) (Fin m) ℝ)) * B = (-σsq) • gramImbalance B A := by
    unfold gramImbalance; ext i j
    simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.sub_apply,
      Matrix.smul_apply, smul_eq_mul]; ring
  rw [hexact, hterm, smul_smul, ← add_smul]; congr 1; ring

/-- **Rectangular Aspect-Ratio Symmetry Breaking of Entrywise i.i.d. SGD Noise
(`LoRAGaugeOptimality` Bridge):**
For entrywise i.i.d. zero-mean gradient noise of variance `v` on an `m × n` matrix
(`Cov_R = (m v) I_n`, `Cov_L = (n v) I_m`) at a **balanced global minimum** (`Ḡ = 0`,
`Bᵀ B = A Aᵀ`, which attains `LoRAGaugeOptimality.balanced_gram_global_min` over `GL(r)`!):
1. `𝔼[I(B₁, A₁)] = (η² (m - n) v) • (Bᵀ B)`;
2. for ANY nonzero adapter (`Bᵀ B ≠ 0`), `η ≠ 0`, and `v ≠ 0`, expected balance survives
   **if and only if** the weight matrix is square (`m = n`); every rectangular LoRA adapter
   (`m ≠ n`) experiences exact $O(\eta^2 (m - n) v)$ drift off the Frobenius-minimal balanced
   manifold! -/
theorem sgd_rectangular_aspect_ratio_breaking {ι : Type*} {m r n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (hp : ∑ i ∈ s, p i = 1) (G : ι → Matrix (Fin m) (Fin n) ℝ) (η lam v : ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hmean : weightedMean s p G = 0)
    (hbal : gramImbalance B A = 0)
    (hCovR : rightNoiseCov s p G = ((m : ℝ) * v) • (1 : Matrix (Fin n) (Fin n) ℝ))
    (hCovL : leftNoiseCov s p G = ((n : ℝ) * v) • (1 : Matrix (Fin m) (Fin m) ℝ)) :
    (∀ U : (Matrix (Fin r) (Fin r) ℝ)ˣ, loraCost B A ≤ loraCost (B * U.val) (U.inv * A)) ∧
    (∑ i ∈ s, p i • gramImbalance (gdWeightDecayStepB η lam (G i) B A)
        (gdWeightDecayStepA η lam (G i) B A) =
      (η ^ 2 * ((m : ℝ) - (n : ℝ)) * v) • (Bᵀ * B)) ∧
    (η ≠ 0 → v ≠ 0 → Bᵀ * B ≠ 0 →
      (∑ i ∈ s, p i • gramImbalance (gdWeightDecayStepB η lam (G i) B A)
          (gdWeightDecayStepA η lam (G i) B A) = 0 ↔ m = n)) := by
  have hgram_eq : Bᵀ * B = A * Aᵀ := sub_eq_zero.mp hbal
  have hdrift := (sgd_global_minimum_noise_noether_drift s p hp G η lam B A hmean hbal).1
  rw [hCovR, hCovL] at hdrift
  have hsimp : (η ^ 2) • (A * (((m : ℝ) * v) • (1 : Matrix (Fin n) (Fin n) ℝ)) * Aᵀ -
        Bᵀ * (((n : ℝ) * v) • (1 : Matrix (Fin m) (Fin m) ℝ)) * B) =
      (η ^ 2 * ((m : ℝ) - (n : ℝ)) * v) • (Bᵀ * B) := by
    simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, ← hgram_eq, ← sub_smul, smul_smul]
    congr 1; ring
  rw [hsimp] at hdrift
  refine ⟨balanced_gram_global_min B A hgram_eq, hdrift, fun hη hv hBne => ?_⟩
  rw [hdrift, smul_eq_zero]
  refine ⟨fun h => ?_, fun hmn => Or.inl (by rw [hmn]; ring)⟩
  have hcoef : η ^ 2 * ((m : ℝ) - (n : ℝ)) * v = 0 := h.resolve_right hBne
  have h2 : (m : ℝ) - (n : ℝ) = 0 :=
    (mul_eq_zero.mp ((mul_eq_zero.mp hcoef).resolve_right hv)).resolve_left (pow_ne_zero 2 hη)
  exact Nat.cast_injective (sub_eq_zero.mp h2)

/-- **Exact Aspect-Ratio-Skewed Noise Equilibrium (`n Bᵀ B = m A Aᵀ`):**
Under entrywise i.i.d. noise (`Cov_R = (m v) I_n`, `Cov_L = (n v) I_m`) at a global minimum
(`Ḡ = 0`) with `lam = 0`, `η ≠ 0`, `v ≠ 0`, expected Gram imbalance is stationary
(`𝔼[I(B₁, A₁)] = I(B, A)`) **if and only if** the factors satisfy the aspect-ratio-skewed Gram
balance `(n : ℝ) • (Bᵀ * B) = (m : ℝ) • (A * Aᵀ)`! -/
theorem sgd_rectangular_noise_equilibrium_iff {ι : Type*} {m r n : ℕ} (s : Finset ι) (p : ι → ℝ)
    (hp : ∑ i ∈ s, p i = 1) (G : ι → Matrix (Fin m) (Fin n) ℝ) {η v : ℝ}
    (hη : η ≠ 0) (hv : v ≠ 0)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hmean : weightedMean s p G = 0)
    (hCovR : rightNoiseCov s p G = ((m : ℝ) * v) • (1 : Matrix (Fin n) (Fin n) ℝ))
    (hCovL : leftNoiseCov s p G = ((n : ℝ) * v) • (1 : Matrix (Fin m) (Fin m) ℝ)) :
    ∑ i ∈ s, p i • gramImbalance (gdWeightDecayStepB η 0 (G i) B A)
        (gdWeightDecayStepA η 0 (G i) B A) = gramImbalance B A ↔
      (n : ℝ) • (Bᵀ * B) = (m : ℝ) • (A * Aᵀ) := by
  have hexact := sgd_expected_gramImbalance_exact s p hp G η 0 B A
  dsimp only at hexact
  simp only [mul_zero, sub_zero, one_pow, one_smul, hmean, Matrix.transpose_zero, Matrix.zero_mul,
    zero_add, hCovR, hCovL] at hexact
  have hfactor : A * (((m : ℝ) * v) • (1 : Matrix (Fin n) (Fin n) ℝ)) * Aᵀ -
      Bᵀ * (((n : ℝ) * v) • (1 : Matrix (Fin m) (Fin m) ℝ)) * B =
      v • ((m : ℝ) • (A * Aᵀ) - (n : ℝ) • (Bᵀ * B)) := by
    simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, smul_sub, smul_smul]
    congr 1 <;> congr 1 <;> ring
  rw [hexact, add_eq_left, smul_eq_zero, or_iff_right (pow_ne_zero 2 hη), hfactor, smul_eq_zero,
    or_iff_right hv, sub_eq_zero, eq_comm]

/-- **Explicit 2-Sample Zero-Mean Mini-Batch Symmetry-Breaking Witness:**
On a strictly balanced factor pair (`Bᵀ B = A Aᵀ`) at an EXACT global minimum (`Ḡ = 0`, uniform
2-sample mini-batch `G₀ = E₀₁`, `G₁ = -E₀₁`), SGD with ANY `η ≠ 0` drives exact nonzero expected
Gram imbalance `-η² ≠ 0`! -/
theorem sgd_noise_breaks_balanced_global_min_witness {η lam : ℝ} (hη : η ≠ 0) :
    let B : Matrix (Fin 2) (Fin 1) ℝ := Matrix.of fun i _ => if i = 0 then 1 else 0
    let A : Matrix (Fin 1) (Fin 2) ℝ := Matrix.of fun _ j => if j = 0 then 1 else 0
    let E01 : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun i j => if i = 0 ∧ j = 1 then 1 else 0
    let G : Fin 2 → Matrix (Fin 2) (Fin 2) ℝ := fun k => if k = 0 then E01 else -E01
    let p : Fin 2 → ℝ := fun _ => (1 / 2 : ℝ)
    weightedMean Finset.univ p G = 0 ∧
    gramImbalance B A = 0 ∧
    (∑ k : Fin 2, p k • gramImbalance (gdWeightDecayStepB η lam (G k) B A)
        (gdWeightDecayStepA η lam (G k) B A)) 0 0 = -(η ^ 2) ∧
    (∑ k : Fin 2, p k • gramImbalance (gdWeightDecayStepB η lam (G k) B A)
        (gdWeightDecayStepA η lam (G k) B A)) ≠ 0 := by
  intro B A E01 G p
  have hp : ∑ k : Fin 2, p k = 1 := by simp [p]
  have hmean : weightedMean Finset.univ p G = 0 := by ext i j; simp [weightedMean, p, G, Fin.sum_univ_two]
  have hbal : gramImbalance B A = 0 := by ext i j; fin_cases i; fin_cases j; simp [gramImbalance, B, A, Matrix.mul_apply]
  have hdrift := (sgd_global_minimum_noise_noether_drift Finset.univ p hp G η lam B A hmean hbal).1
  have hval : (∑ k : Fin 2, p k • gramImbalance (gdWeightDecayStepB η lam (G k) B A)
      (gdWeightDecayStepA η lam (G k) B A)) 0 0 = -(η ^ 2) := by
    rw [hdrift]
    simp only [rightNoiseCov, leftNoiseCov, hmean, sub_zero, p, G, E01, B, A,
      Fin.sum_univ_two, Fin.isValue, ↓reduceIte, Fin.one_eq_zero_iff, OfNat.ofNat_ne_one,
      Matrix.transpose_neg, Matrix.neg_mul, Matrix.mul_neg, neg_neg, Matrix.smul_apply,
      Matrix.sub_apply, Matrix.add_apply, Matrix.mul_apply, Matrix.transpose_apply,
      Matrix.of_apply, smul_eq_mul]
    norm_num
  refine ⟨hmean, hbal, hval, fun h0 => ?_⟩
  have h00 := congrFun (congrFun h0 0) 0
  rw [hval, Matrix.zero_apply] at h00
  exact hη (sq_eq_zero_iff.mp (neg_eq_zero.mp h00))

end StochasticNoetherDrift

end SequenceOptim.Training.StochasticGradientNoiseEscape
