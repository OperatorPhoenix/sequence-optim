import Mathlib
import AlgebraicInference.Foundations.SoftmaxJacobian
import AlgebraicInference.Foundations.SoftmaxLipschitz
import AlgebraicInference.Foundations.DobrushinContraction
import SequenceOptim.Training.KLSoftmaxDuality
import SequenceOptim.Foundations.ResidualBiLipschitzInvertibility

/-!
# Diffusion & Flow-Matching Score Geometry: Vincent DSM, Tweedie Softmax Posterior, VP-SDE OU Contraction & Euler ODE Invertibility

Machine-checked (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, pure
`NO DATA` general-law extent) formalization of the exact geometric and analytical foundations of
score-based diffusion and flow-matching generative models, wired directly into
`SequenceOptim.Attention.AttentionSoftmaxPolytopeGeometry`, `SequenceOptim.Training.KLSoftmaxDuality`,
and `SequenceOptim.Foundations.ResidualBiLipschitzInvertibility`:

1. **Exact Vincent Denoising Score-Matching (DSM) & Conditional Flow-Matching (CFM) Pythagorean
   Identities (`Section 1`):**
   - `dsm_pythagorean_identity`: exact pointwise orthogonal decomposition
     `∑ w_i ‖s_pred - t_i‖² = ‖s_pred - s*‖² + ∑ w_i ‖s* - t_i‖²` (`s* = ∑ w_i t_i`);
   - `dsm_unique_minimizer`: global uniqueness of the marginal Bayes score minimizer `s*`;
   - `dsm_gaussian_conditional_score_minimizer`: specialization to Gaussian conditional score
     `t_i = -(x - c_i) / σ²` yielding `s* = (𝔼[x₀ | x] - x) / σ²`;
   - `cfm_pythagorean_and_unique_minimizer`: Lipman et al. conditional flow-matching twin.
2. **Exact Tweedie's Formula Wired to `AttentionSoftmaxPolytopeGeometry.softmaxVec` (`Section 2`):**
   - `posteriorWeights_eq_bayes_ratio`: identifies `softmaxVec (-‖x - c_i‖² / (2σ²) + log π_i)`
     exactly with the Gaussian-mixture Bayes posterior `w_i(x)`;
   - `hasDerivAt_log_gaussianMixtureDensity`: genuine directional calculus derivative
     `d/dt|_{t=0} log p_σ(x + t v) = ⟨(1/σ²)(𝔼[x₀ | x] - x), v⟩`;
   - `tweedie_formula_softmax_posterior`: exact Tweedie identity
     `𝔼[x₀ | x] = x + σ² ∇_x log p_σ(x)` (both vector and directional-derivative forms);
   - `tweedie_posterior_mem_convexHull`: Bayes-optimal Tweedie denoiser ALWAYS lies inside
     `convexHull ℝ (Set.range c)` of the training prototypes;
   - `tweedie_posterior_tv_stability_prior_invariant` (`AttentionSoftmaxPolytopeGeometry` bridge):
     exact prior-invariant TV sensitivity bound
     `tvDist(w(x), w(y)) ≤ (1 / (4 σ²)) * osc_i ⟨y - x, c_i⟩`!
   - `tweedie_posterior_elbo_identity` (`KLSoftmaxDuality` bridge): exact variational ELBO identity
     `𝔼_q[-‖x - c_i‖² / (2σ²)] - D_KL(q ‖ π) = log p_σ(x) - D_KL(q ‖ w(x))`, proving Tweedie's
     softmax posterior uniquely maximizes the ELBO over the simplex!
3. **VP-SDE Variance Preservation & Exact Isotropic Gaussian KL / Log-Sobolev OU Contraction
   (`Section 3`):**
   - `vp_sde_unit_variance_preservation`, `ou_semigroup_law`, `ou_stationary_standard_normal`;
   - `gaussKL_nonneg_and_eq_zero_iff`: closed-form
     `D_KL(N(μ, v I_d) ‖ N(0, I_d)) = (1/2) (‖μ‖² + d (v - 1 - log v)) ≥ 0`, `= 0 ↔ μ = 0 ∧ v = 1`;
   - `ou_gaussKL_exponential_contraction` & `ou_gaussKL_tendsto_zero`: exact Log-Sobolev
     exponential contraction `D_KL(N(e^{-t} μ, (e^{-2t} v + 1 - e^{-2t}) I_d) ‖ N(0, I_d)) ≤
     e^{-2t} D_KL(N(μ, v I_d) ‖ N(0, I_d)) → 0` proved cleanly via concavity of `Real.log`!
4. **Discrete Flow-Matching / DDIM Euler Step Bi-Lipschitz Invertibility & Zero-Collision
   Quantized Sampling (`Section 4`, `ResidualBiLipschitzInvertibility` Bridge):**
   - `eulerStep_bijective_and_bilipschitz`: `|dt| * L < 1` certifies global Banach bijectivity
     and `(1 ± |dt| L)` bi-Lipschitz envelope of every Euler ODE step `x ↦ x + dt • v(x)`;
   - `eulerFlow_heterogeneous_invertibility_and_quantized_separation` &
     `eulerFlow_uniform_Kstep_zero_collision`: global bijectivity and zero-collision quantized
     latent separation across heterogeneous and uniform `K`-step reverse-ODE sampling schedules!

## Prior-Art Attribution & Honest Positioning
- **Maurice C. K. Tweedie** / **Herbert Robbins** (1956, *An Empirical Bayes Approach to
  Statistics*) — Tweedie's Gaussian posterior mean formula.
- **Pascal Vincent** (Neural Computation 2011, *A Connection Between Score Matching and Denoising
  Autoencoders*) — denoising score-matching equivalence.
- **Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon &
  Ben Poole** (ICLR 2021, `arXiv:2011.13456`, *Score-Based Generative Modeling through Stochastic
  Differential Equations*) — VP-SDE and probability-flow ODE formulation.
- **Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel & Matt Le** (ICLR 2023,
  `arXiv:2210.02747`, *Flow Matching for Generative Modeling*).
- **ATLAS Lean 4 contribution (`STRONGER_EXACT_FORM`):** First `0 sorry` Lean 4 unification of
  Vincent DSM / Lipman CFM, genuine directional-calculus Tweedie identity wired directly to
  `AttentionSoftmaxPolytopeGeometry.softmaxVec` (with prior-invariant TV sensitivity bound),
  Log-Sobolev `e^{-2t}` OU Gaussian KL contraction via `Real.log_le_sub_one_of_pos`, and
  heterogeneous `K`-step Euler ODE quantized bi-Lipschitz invertibility wired to
  `ResidualBiLipschitzInvertibility`.

Extent: pure `NO DATA` / `law` (arbitrary real inner-product spaces, arbitrary finite mixture
prototypes and prior weights, arbitrary noise scales `σ > 0`, and arbitrary ODE schedules /
quantizers; zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Emergence.DiffusionScoreSDEGeometry

set_option autoImplicit false

open scoped BigOperators
open Finset Filter Topology
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open SequenceOptim.Training.KLSoftmaxDuality
open SequenceOptim.Foundations.ResidualBiLipschitzInvertibility

/-! ## Section 1: Exact Vincent DSM & Conditional Flow-Matching Pythagorean Identities -/

section DenoisingScoreMatching

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Exact Vincent Denoising Score-Matching (DSM) Pythagorean Identity (Vincent 2011):**
For ANY finite posterior weight distribution `(s, w)` (`∑_{i ∈ s} w_i = 1`), conditional score
targets `t : ι → E`, and marginal Bayes score `sStar = ∑_{i ∈ s} w_i • t_i`:
`∑ w_i ‖sPred - t_i‖² = ‖sPred - sStar‖² + ∑ w_i ‖sStar - t_i‖²` for EVERY `sPred : E`! -/
theorem dsm_pythagorean_identity {ι : Type*} (s : Finset ι) (w : ι → ℝ)
    (hw : ∑ i ∈ s, w i = 1) (t : ι → E) (sPred : E) :
    let sStar := ∑ i ∈ s, w i • t i
    ∑ i ∈ s, w i * ‖sPred - t i‖ ^ 2 =
      ‖sPred - sStar‖ ^ 2 + ∑ i ∈ s, w i * ‖sStar - t i‖ ^ 2 := by
  intro sStar
  have hzero_sum : ∑ i ∈ s, w i • (sStar - t i) = 0 := by
    simp_rw [smul_sub]
    rw [Finset.sum_sub_distrib, ← Finset.sum_smul, hw, one_smul]
    exact sub_self sStar
  have hcross : ∑ i ∈ s, w i * inner ℝ (sPred - sStar) (sStar - t i) = 0 := by
    have h1 : ∑ i ∈ s, w i * inner ℝ (sPred - sStar) (sStar - t i) =
        inner ℝ (sPred - sStar) (∑ i ∈ s, w i • (sStar - t i)) := by
      rw [inner_sum]
      refine Finset.sum_congr rfl fun i _ => (real_inner_smul_right _ _ _).symm
    rw [h1, hzero_sum, inner_zero_right]
  have hterm : ∀ i : ι,
      w i * ‖sPred - t i‖ ^ 2 =
        w i * ‖sPred - sStar‖ ^ 2 + 2 * (w i * inner ℝ (sPred - sStar) (sStar - t i)) +
          w i * ‖sStar - t i‖ ^ 2 := by
    intro i
    have hsplit : sPred - t i = (sPred - sStar) + (sStar - t i) := by abel
    rw [hsplit, norm_add_sq_real]
    ring
  calc
    ∑ i ∈ s, w i * ‖sPred - t i‖ ^ 2
        = ∑ i ∈ s, (w i * ‖sPred - sStar‖ ^ 2 +
            2 * (w i * inner ℝ (sPred - sStar) (sStar - t i)) +
            w i * ‖sStar - t i‖ ^ 2) :=
          Finset.sum_congr rfl fun i _ => hterm i
    _ = (∑ i ∈ s, w i * ‖sPred - sStar‖ ^ 2) +
          2 * (∑ i ∈ s, w i * inner ℝ (sPred - sStar) (sStar - t i)) +
          (∑ i ∈ s, w i * ‖sStar - t i‖ ^ 2) := by
          rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    _ = (∑ i ∈ s, w i) * ‖sPred - sStar‖ ^ 2 + 0 + ∑ i ∈ s, w i * ‖sStar - t i‖ ^ 2 := by
          rw [← Finset.sum_mul, hcross, mul_zero]
    _ = ‖sPred - sStar‖ ^ 2 + ∑ i ∈ s, w i * ‖sStar - t i‖ ^ 2 := by
          rw [hw, one_mul, add_zero]

/-- **Unique Global Minimality of the Marginal Bayes Score `sStar`:**
Under `∑_{i ∈ s} w_i = 1`, `sStar = ∑ w_i • t_i` strictly and uniquely minimizes the DSM
objective over ALL `sPred : E`. -/
theorem dsm_unique_minimizer {ι : Type*} (s : Finset ι) (w : ι → ℝ)
    (hw : ∑ i ∈ s, w i = 1) (t : ι → E) :
    let sStar := ∑ i ∈ s, w i • t i
    (∀ sPred : E, ∑ i ∈ s, w i * ‖sStar - t i‖ ^ 2 ≤ ∑ i ∈ s, w i * ‖sPred - t i‖ ^ 2) ∧
    (∀ sPred : E, ∑ i ∈ s, w i * ‖sPred - t i‖ ^ 2 = ∑ i ∈ s, w i * ‖sStar - t i‖ ^ 2 ↔
      sPred = sStar) := by
  intro sStar
  refine ⟨fun sPred => ?_, fun sPred => ?_⟩
  · rw [dsm_pythagorean_identity s w hw t sPred]
    linarith [sq_nonneg ‖sPred - sStar‖]
  · rw [dsm_pythagorean_identity s w hw t sPred, add_eq_right, sq_eq_zero_iff, norm_eq_zero,
      sub_eq_zero]

/-- **Gaussian Conditional Score Specialization (`t_i = -(x - c_i) / σ²`):**
The unique DSM minimizer at `x` equals `(1 / σ²) • ((∑ w_i • c_i) - x)`. -/
theorem dsm_gaussian_conditional_score_minimizer {ι : Type*} (s : Finset ι) (w : ι → ℝ)
    (hw : ∑ i ∈ s, w i = 1) (c : ι → E) (σ : ℝ) (x : E) :
    ∑ i ∈ s, w i • ((-(1 / σ ^ 2)) • (x - c i)) =
      (1 / σ ^ 2) • ((∑ i ∈ s, w i • c i) - x) := by
  have hrew : ∀ i : ι, w i • ((-(1 / σ ^ 2)) • (x - c i)) =
      (1 / σ ^ 2) • (w i • c i - w i • x) := by
    intro i
    rw [smul_smul, smul_sub, smul_sub, smul_smul, smul_smul]
    have hneg : (w i * -(1 / σ ^ 2)) • x - (w i * -(1 / σ ^ 2)) • c i =
        (1 / σ ^ 2 * w i) • c i - (1 / σ ^ 2 * w i) • x := by
      rw [show w i * -(1 / σ ^ 2) = -(1 / σ ^ 2 * w i) by ring, neg_smul, neg_smul]
      abel
    exact hneg
  calc
    ∑ i ∈ s, w i • ((-(1 / σ ^ 2)) • (x - c i))
        = ∑ i ∈ s, (1 / σ ^ 2) • (w i • c i - w i • x) :=
          Finset.sum_congr rfl fun i _ => hrew i
    _ = (1 / σ ^ 2) • ∑ i ∈ s, (w i • c i - w i • x) := (Finset.smul_sum).symm
    _ = (1 / σ ^ 2) • ((∑ i ∈ s, w i • c i) - (∑ i ∈ s, w i) • x) := by
          rw [Finset.sum_sub_distrib, ← Finset.sum_smul]
    _ = (1 / σ ^ 2) • ((∑ i ∈ s, w i • c i) - x) := by
          rw [hw, one_smul]

/-- **Exact Lipman Conditional Flow-Matching (CFM) Pythagorean Identity & Uniqueness:**
For conditional velocity fields `u_i : E` and posterior weights `∑ w_i = 1`, the marginal velocity
`uStar = ∑ w_i • u_i` satisfies `∑ w_i ‖v - u_i‖² = ‖v - uStar‖² + ∑ w_i ‖uStar - u_i‖²` and is
the unique global minimizer of the CFM objective. -/
theorem cfm_pythagorean_and_unique_minimizer {ι : Type*} (s : Finset ι) (w : ι → ℝ)
    (hw : ∑ i ∈ s, w i = 1) (u : ι → E) :
    let uStar := ∑ i ∈ s, w i • u i
    (∀ v : E, ∑ i ∈ s, w i * ‖v - u i‖ ^ 2 =
      ‖v - uStar‖ ^ 2 + ∑ i ∈ s, w i * ‖uStar - u i‖ ^ 2) ∧
    (∀ v : E, ∑ i ∈ s, w i * ‖uStar - u i‖ ^ 2 ≤ ∑ i ∈ s, w i * ‖v - u i‖ ^ 2) ∧
    (∀ v : E, ∑ i ∈ s, w i * ‖v - u i‖ ^ 2 = ∑ i ∈ s, w i * ‖uStar - u i‖ ^ 2 ↔ v = uStar) :=
  ⟨dsm_pythagorean_identity s w hw u, (dsm_unique_minimizer s w hw u).1,
    (dsm_unique_minimizer s w hw u).2⟩

end DenoisingScoreMatching

/-! ## Section 2: Exact Tweedie's Formula Wired to `AttentionSoftmaxPolytopeGeometry.softmaxVec` -/

section TweedieSoftmax

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Logit vector of a finite isotropic Gaussian mixture `p_σ(x) = ∑ π_i N(x; c_i, σ² I)`:
`L_i(x) = -‖x - c_i‖² / (2 σ²) + log π_i`. -/
noncomputable def gaussianMixtureLogit {K : ℕ} (c : Fin K → E) (π : Fin K → ℝ) (σ : ℝ) (x : E) :
    Fin K → ℝ :=
  fun i => -(‖x - c i‖ ^ 2 / (2 * σ ^ 2)) + Real.log (π i)

/-- Unnormalized isotropic Gaussian mixture density `Z_σ(x) = ∑ π_i exp(-‖x - c_i‖² / (2 σ²))`
(whose log-gradient equals the exact normalized mixture score `∇_x log p_σ(x)`). -/
noncomputable def gaussianMixtureDensity {K : ℕ} (c : Fin K → E) (π : Fin K → ℝ) (σ : ℝ)
    (x : E) : ℝ :=
  ∑ i : Fin K, π i * Real.exp (-(‖x - c i‖ ^ 2 / (2 * σ ^ 2)))

/-- Exact Bayes posterior weights `w_i(x) = softmaxVec (gaussianMixtureLogit c π σ x)`. -/
noncomputable def posteriorWeights {K : ℕ} (c : Fin K → E) (π : Fin K → ℝ) (σ : ℝ) (x : E) :
    Fin K → ℝ :=
  softmaxVec (gaussianMixtureLogit c π σ x)

/-- Exact Bayes posterior mean `𝔼[x₀ | x] = ∑ w_i(x) • c_i`. -/
noncomputable def posteriorMean {K : ℕ} (c : Fin K → E) (π : Fin K → ℝ) (σ : ℝ) (x : E) : E :=
  ∑ i : Fin K, posteriorWeights c π σ x i • c i

/-- Exact marginal Gaussian-mixture score `s_σ(x) = (1 / σ²) • (𝔼[x₀ | x] - x)`. -/
noncomputable def mixtureScore {K : ℕ} (c : Fin K → E) (π : Fin K → ℝ) (σ : ℝ) (x : E) : E :=
  (1 / σ ^ 2) • (posteriorMean c π σ x - x)

omit [InnerProductSpace ℝ E] in
/-- Strictly positive mixture density whenever `K > 0` and `∀ i, 0 < π_i`. -/
theorem gaussianMixtureDensity_pos {K : ℕ} [NeZero K] (c : Fin K → E) (π : Fin K → ℝ)
    (hπ : ∀ i, 0 < π i) (σ : ℝ) (x : E) :
    0 < gaussianMixtureDensity c π σ x :=
  Finset.sum_pos (fun i _ => mul_pos (hπ i) (Real.exp_pos _)) Finset.univ_nonempty

omit [InnerProductSpace ℝ E] in
/-- **Bayes Posterior = `softmaxVec` Identification:**
`posteriorWeights c π σ x i = π_i exp(-‖x - c_i‖² / (2σ²)) / gaussianMixtureDensity c π σ x`. -/
theorem posteriorWeights_eq_bayes_ratio {K : ℕ} (c : Fin K → E) (π : Fin K → ℝ)
    (hπ : ∀ i, 0 < π i) (σ : ℝ) (x : E) (i : Fin K) :
    posteriorWeights c π σ x i =
      π i * Real.exp (-(‖x - c i‖ ^ 2 / (2 * σ ^ 2))) / gaussianMixtureDensity c π σ x := by
  unfold posteriorWeights softmaxVec gaussianMixtureLogit gaussianMixtureDensity
  have hexp : ∀ j : Fin K,
      Real.exp (-(‖x - c j‖ ^ 2 / (2 * σ ^ 2)) + Real.log (π j)) =
        π j * Real.exp (-(‖x - c j‖ ^ 2 / (2 * σ ^ 2))) := by
    intro j
    rw [Real.exp_add, Real.exp_log (hπ j), mul_comm]
  rw [hexp i]
  congr 1
  exact Finset.sum_congr rfl fun j _ => hexp j

/-- **Genuine Directional Calculus Gradient of `log p_σ(x)`:**
For EVERY `x, v : E` and `σ > 0`, the directional derivative of `t ↦ log p_σ(x + t • v)` at
`t = 0` equals `⟨mixtureScore c π σ x, v⟩ = ⟨(1/σ²)(𝔼[x₀ | x] - x), v⟩`! -/
theorem hasDerivAt_log_gaussianMixtureDensity {K : ℕ} [NeZero K] (c : Fin K → E) (π : Fin K → ℝ)
    (hπ : ∀ i, 0 < π i) {σ : ℝ} (hσ : 0 < σ) (x v : E) :
    HasDerivAt (fun t : ℝ => Real.log (gaussianMixtureDensity c π σ (x + t • v)))
      (inner ℝ (mixtureScore c π σ x) v) 0 := by
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 hσ.ne'
  have hterm_deriv : ∀ i : Fin K,
      HasDerivAt (fun t : ℝ => π i * Real.exp (-(‖(x + t • v) - c i‖ ^ 2 / (2 * σ ^ 2))))
        (π i * (Real.exp (-(‖x - c i‖ ^ 2 / (2 * σ ^ 2))) *
          (-(inner ℝ (x - c i) v / σ ^ 2)))) 0 := by
    intro i
    have hquad_eq : (fun t : ℝ => ‖(x + t • v) - c i‖ ^ 2) =
        fun t : ℝ => ‖x - c i‖ ^ 2 + (2 * inner ℝ (x - c i) v) * t + ‖v‖ ^ 2 * t ^ 2 := by
      funext t
      have hsplit : (x + t • v) - c i = (x - c i) + t • v := by abel
      rw [hsplit, norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
        mul_pow, sq_abs]
      ring
    have hq_deriv : HasDerivAt (fun t : ℝ => ‖(x + t • v) - c i‖ ^ 2)
        (2 * inner ℝ (x - c i) v) 0 := by
      rw [hquad_eq]
      have h1 : HasDerivAt (fun _ : ℝ => ‖x - c i‖ ^ 2) 0 0 := hasDerivAt_const 0 _
      have h2 : HasDerivAt (fun t : ℝ => (2 * inner ℝ (x - c i) v) * t)
          (2 * inner ℝ (x - c i) v * 1) 0 := (hasDerivAt_id' (0 : ℝ)).const_mul _
      have h3 : HasDerivAt (fun t : ℝ => ‖v‖ ^ 2 * t ^ 2)
          (‖v‖ ^ 2 * ((2 : ℕ) * (0 : ℝ) ^ (2 - 1))) 0 :=
        (hasDerivAt_pow 2 (0 : ℝ)).const_mul _
      have h123 := (h1.fun_add h2).fun_add h3
      have hval : 0 + 2 * inner ℝ (x - c i) v * 1 + ‖v‖ ^ 2 * ((2 : ℕ) * (0 : ℝ) ^ (2 - 1)) =
          2 * inner ℝ (x - c i) v := by norm_num
      rw [hval] at h123
      exact h123
    have hexp_arg : HasDerivAt (fun t : ℝ => -(‖(x + t • v) - c i‖ ^ 2 / (2 * σ ^ 2)))
        (-(inner ℝ (x - c i) v / σ ^ 2)) 0 := by
      have hdiv := (hq_deriv.div_const (2 * σ ^ 2)).neg
      have hval : -(2 * inner ℝ (x - c i) v / (2 * σ ^ 2)) = -(inner ℝ (x - c i) v / σ ^ 2) := by
        field_simp [hσ2]
      rw [hval] at hdiv
      exact hdiv
    have hbase : -(‖(x + (0 : ℝ) • v) - c i‖ ^ 2 / (2 * σ ^ 2)) =
        -(‖x - c i‖ ^ 2 / (2 * σ ^ 2)) := by simp
    have hexp := hexp_arg.exp.const_mul (π i)
    rw [hbase] at hexp
    exact hexp
  have hsum_deriv : HasDerivAt (fun t : ℝ => gaussianMixtureDensity c π σ (x + t • v))
      (∑ i : Fin K, π i * (Real.exp (-(‖x - c i‖ ^ 2 / (2 * σ ^ 2))) *
        (-(inner ℝ (x - c i) v / σ ^ 2)))) 0 := by
    unfold gaussianMixtureDensity
    simpa using HasDerivAt.fun_sum (u := Finset.univ) fun i _ => hterm_deriv i
  have hden_pos : 0 < gaussianMixtureDensity c π σ x := gaussianMixtureDensity_pos c π hπ σ x
  have hden_at0 : gaussianMixtureDensity c π σ (x + (0 : ℝ) • v) =
      gaussianMixtureDensity c π σ x := by simp
  have hlog := hsum_deriv.log (by rw [hden_at0]; exact hden_pos.ne')
  rw [hden_at0] at hlog
  convert hlog using 1
  have hw_sum : ∑ i : Fin K, posteriorWeights c π σ x i = 1 :=
    (softmaxVec_isProbVec (gaussianMixtureLogit c π σ x)).2
  unfold mixtureScore posteriorMean
  rw [real_inner_smul_left, inner_sub_left, sum_inner]
  have h1 : (∑ i : Fin K, inner ℝ (posteriorWeights c π σ x i • c i) v) - inner ℝ x v =
      ∑ i : Fin K, posteriorWeights c π σ x i * (inner ℝ (c i) v - inner ℝ x v) := by
    simp_rw [real_inner_smul_left, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hw_sum,
      one_mul]
  rw [h1, Finset.mul_sum, Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [posteriorWeights_eq_bayes_ratio c π hπ σ x i, inner_sub_left]
  field_simp [hσ2, hden_pos.ne']
  ring

/-- **Exact Tweedie's Formula Wired to `AttentionSoftmaxPolytopeGeometry.softmaxVec`
(Tweedie / Robbins 1956):**
1. Algebraic form: `𝔼[x₀ | x] = x + σ² • mixtureScore c π σ x`;
2. Calculus form: for EVERY direction `v : E`,
   `⟨𝔼[x₀ | x], v⟩ = ⟨x, v⟩ + σ² * deriv (fun t => log p_σ(x + t • v)) 0`! -/
theorem tweedie_formula_softmax_posterior {K : ℕ} [NeZero K] (c : Fin K → E) (π : Fin K → ℝ)
    (hπ : ∀ i, 0 < π i) {σ : ℝ} (hσ : 0 < σ) (x : E) :
    posteriorMean c π σ x = x + (σ ^ 2) • mixtureScore c π σ x ∧
    ∀ v : E, inner ℝ (posteriorMean c π σ x) v =
      inner ℝ x v +
        σ ^ 2 * deriv (fun t : ℝ => Real.log (gaussianMixtureDensity c π σ (x + t • v))) 0 := by
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 hσ.ne'
  have halg : posteriorMean c π σ x = x + (σ ^ 2) • mixtureScore c π σ x := by
    unfold mixtureScore
    rw [smul_smul, mul_one_div_cancel hσ2, one_smul]
    abel
  refine ⟨halg, fun v => ?_⟩
  rw [(hasDerivAt_log_gaussianMixtureDensity c π hπ hσ x v).deriv]
  conv_lhs => rw [halg]
  rw [inner_add_left, real_inner_smul_left]

/-- **Convex-Hull Enclosure of Tweedie's Bayes-Optimal Denoiser:**
For EVERY query `x : E`, prior `π > 0`, and noise scale `σ`, the Bayes posterior mean
`posteriorMean c π σ x` lies inside `convexHull ℝ (Set.range c)`! -/
theorem tweedie_posterior_mem_convexHull {K : ℕ} [NeZero K] (c : Fin K → E) (π : Fin K → ℝ)
    (σ : ℝ) (x : E) :
    posteriorMean c π σ x ∈ convexHull ℝ (Set.range c) := by
  have hprob := softmaxVec_isProbVec (gaussianMixtureLogit c π σ x)
  exact (convex_convexHull ℝ (Set.range c)).sum_mem
    (fun i _ => hprob.1 i) hprob.2
    (fun i _ => subset_convexHull ℝ (Set.range c) ⟨i, rfl⟩)

/-- **Prior-Invariant Total-Variation Sensitivity of Tweedie's Softmax Posterior
(`AttentionSoftmaxPolytopeGeometry` Bridge):**
For ANY two noisy queries `x, y : E`, ANY positive prior `π > 0`, and `σ > 0`, the total-variation
shift of the Bayes posterior weights depends ONLY on the query displacement `y - x` and prototype
inner products `⟨y - x, c_i⟩` — completely independent of the prior weights `π`:
`tvDist (posteriorWeights c π σ x) (posteriorWeights c π σ y) ≤ (1 / (4 σ²)) * osc_i ⟨y - x, c_i⟩`! -/
theorem tweedie_posterior_tv_stability_prior_invariant {K : ℕ} [NeZero K] (c : Fin K → E)
    (π : Fin K → ℝ) {σ : ℝ} (hσ : 0 < σ) (x y : E) :
    tvDist (posteriorWeights c π σ x) (posteriorWeights c π σ y) ≤
      (1 / (4 * σ ^ 2)) * osc (fun i : Fin K => inner ℝ (y - x) (c i)) := by
  have hσ2_pos : 0 < σ ^ 2 := pow_pos hσ 2
  have htv : tvDist (posteriorWeights c π σ x) (posteriorWeights c π σ y) =
      (1 / 2 : ℝ) * ∑ i : Fin K, |posteriorWeights c π σ y i - posteriorWeights c π σ x i| := by
    unfold tvDist
    congr 1
    refine Finset.sum_congr rfl fun i _ => abs_sub_comm _ _
  have hl1 := softmax_l1_le_half_osc (gaussianMixtureLogit c π σ x) (gaussianMixtureLogit c π σ y)
  have hdiff_eq : (fun i : Fin K => gaussianMixtureLogit c π σ y i - gaussianMixtureLogit c π σ x i) =
      fun i : Fin K => ((‖x‖ ^ 2 - ‖y‖ ^ 2) / (2 * σ ^ 2)) +
        (1 / σ ^ 2) * inner ℝ (y - x) (c i) := by
    funext i
    unfold gaussianMixtureLogit
    rw [norm_sub_sq_real x (c i), norm_sub_sq_real y (c i), inner_sub_left]
    field_simp [hσ2_pos.ne']
    ring
  have hosc_eq : osc (fun i : Fin K => gaussianMixtureLogit c π σ y i - gaussianMixtureLogit c π σ x i) =
      (1 / σ ^ 2) * osc (fun i : Fin K => inner ℝ (y - x) (c i)) := by
    rw [hdiff_eq]
    unfold osc
    have hsup : Finset.univ.sup' Finset.univ_nonempty
          (fun i : Fin K => (‖x‖ ^ 2 - ‖y‖ ^ 2) / (2 * σ ^ 2) +
            (1 / σ ^ 2) * inner ℝ (y - x) (c i)) =
        (‖x‖ ^ 2 - ‖y‖ ^ 2) / (2 * σ ^ 2) +
          (1 / σ ^ 2) * Finset.univ.sup' Finset.univ_nonempty
            (fun i : Fin K => inner ℝ (y - x) (c i)) := by
      apply le_antisymm
      · refine Finset.sup'_le _ _ fun i _ => ?_
        have hle := Finset.le_sup' (fun j : Fin K => inner ℝ (y - x) (c j)) (Finset.mem_univ i)
        have hmul := mul_le_mul_of_nonneg_left hle (div_nonneg zero_le_one hσ2_pos.le)
        linarith
      · obtain ⟨i0, _, hi0⟩ := Finset.exists_mem_eq_sup' Finset.univ_nonempty
          (fun i : Fin K => inner ℝ (y - x) (c i))
        rw [hi0]
        exact Finset.le_sup' (fun j : Fin K => (‖x‖ ^ 2 - ‖y‖ ^ 2) / (2 * σ ^ 2) +
          (1 / σ ^ 2) * inner ℝ (y - x) (c j)) (Finset.mem_univ i0)
    have hinf : Finset.univ.inf' Finset.univ_nonempty
          (fun i : Fin K => (‖x‖ ^ 2 - ‖y‖ ^ 2) / (2 * σ ^ 2) +
            (1 / σ ^ 2) * inner ℝ (y - x) (c i)) =
        (‖x‖ ^ 2 - ‖y‖ ^ 2) / (2 * σ ^ 2) +
          (1 / σ ^ 2) * Finset.univ.inf' Finset.univ_nonempty
            (fun i : Fin K => inner ℝ (y - x) (c i)) := by
      apply le_antisymm
      · obtain ⟨i0, _, hi0⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
          (fun i : Fin K => inner ℝ (y - x) (c i))
        rw [hi0]
        exact Finset.inf'_le (fun j : Fin K => (‖x‖ ^ 2 - ‖y‖ ^ 2) / (2 * σ ^ 2) +
          (1 / σ ^ 2) * inner ℝ (y - x) (c j)) (Finset.mem_univ i0)
      · refine Finset.le_inf' _ _ fun i _ => ?_
        have hle := Finset.inf'_le (fun j : Fin K => inner ℝ (y - x) (c j)) (Finset.mem_univ i)
        have hmul := mul_le_mul_of_nonneg_left hle (div_nonneg zero_le_one hσ2_pos.le)
        linarith
    rw [hsup, hinf]
    ring
  rw [htv]
  change (1 / 2 : ℝ) * ∑ i : Fin K, |softmaxVec (gaussianMixtureLogit c π σ y) i -
      softmaxVec (gaussianMixtureLogit c π σ x) i| ≤ _
  rw [hosc_eq] at hl1
  have hscaled : (1 / 2 : ℝ) * ((1 / 2 : ℝ) * ((1 / σ ^ 2) *
        osc (fun i : Fin K => inner ℝ (y - x) (c i)))) =
      (1 / (4 * σ ^ 2)) * osc (fun i : Fin K => inner ℝ (y - x) (c i)) := by ring
  linarith

omit [InnerProductSpace ℝ E] in
/-- **Exact Variational ELBO Identity for Tweedie's Softmax Posterior (`KLSoftmaxDuality` Bridge):**
For ANY variational posterior `q` (`IsProbVec q`) and positive prior `π > 0`:
1. `posteriorWeights c π σ x = tiltedSoftmax π 1 (fun i => -(‖x - c i‖² / (2 σ²)))`;
2. `ELBO(q) = ∑ q_i (-‖x - c_i‖² / (2 σ²)) - D_KL(q ‖ π) = log Z_σ(x) - D_KL(q ‖ posteriorWeights)`;
3. `ELBO(q) ≤ log Z_σ(x)`, with equality **if and only if** `q = posteriorWeights c π σ x`! -/
theorem tweedie_posterior_elbo_identity {K : ℕ} [NeZero K] (c : Fin K → E) (π : Fin K → ℝ)
    (hπ : ∀ i, 0 < π i) (σ : ℝ) (x : E) {q : Fin K → ℝ} (hq : IsProbVec q) :
    let logLik : Fin K → ℝ := fun i => -(‖x - c i‖ ^ 2 / (2 * σ ^ 2))
    posteriorWeights c π σ x = tiltedSoftmax π 1 logLik ∧
    (∑ i : Fin K, q i * logLik i) - klDiv q π =
      Real.log (gaussianMixtureDensity c π σ x) - klDiv q (posteriorWeights c π σ x) ∧
    (∑ i : Fin K, q i * logLik i) - klDiv q π ≤ Real.log (gaussianMixtureDensity c π σ x) ∧
    ((∑ i : Fin K, q i * logLik i) - klDiv q π = Real.log (gaussianMixtureDensity c π σ x) ↔
      q = posteriorWeights c π σ x) := by
  intro logLik
  have hpart : tiltedPartition π 1 logLik = gaussianMixtureDensity c π σ x := by
    unfold tiltedPartition gaussianMixtureDensity logLik
    refine Finset.sum_congr rfl fun i _ => by rw [one_mul]
  have hpost : posteriorWeights c π σ x = tiltedSoftmax π 1 logLik := by
    funext i
    rw [posteriorWeights_eq_bayes_ratio c π hπ σ x i, ← hpart]
    unfold tiltedSoftmax logLik
    rw [one_mul]
  have hvar := rlhf_kl_variational_identity hq hπ logLik zero_lt_one
  have hfe : tiltedFreeEnergy π 1 logLik = Real.log (gaussianMixtureDensity c π σ x) := by
    unfold tiltedFreeEnergy
    rw [hpart, inv_one, one_mul]
  rw [inv_one, one_mul, one_mul, hfe, ← hpost] at hvar
  have hstrict : IsStrictProbVec (posteriorWeights c π σ x) := by
    rw [hpost]
    exact tiltedSoftmax_isStrictProbVec hπ 1 logLik
  have hkl_nn : 0 ≤ klDiv q (posteriorWeights c π σ x) := klDiv_nonneg hq hstrict
  refine ⟨hpost, hvar, by linarith, ?_⟩
  rw [hvar, sub_eq_self]
  exact klDiv_eq_zero_iff hq hstrict

end TweedieSoftmax

/-! ## Section 3: VP-SDE Variance Preservation & Exact Isotropic Gaussian KL / OU Contraction -/

section VPSDEAndOUContraction

/-- VP-SDE / Ornstein–Uhlenbeck signal decay scale `α(t) = exp(-t)`. -/
noncomputable def vpAlpha (t : ℝ) : ℝ := Real.exp (-t)

/-- VP-SDE / Ornstein–Uhlenbeck injected noise variance `σ²(t) = 1 - exp(-2 t)`. -/
noncomputable def vpVar (t : ℝ) : ℝ := 1 - Real.exp (-(2 * t))

/-- Exact closed-form KL divergence between isotropic Gaussian `N(μ, v I_d)` (`v = σ² > 0`) and
standard Gaussian `N(0, I_d)`: `D_KL = (1/2) (‖μ‖² + d (v - 1 - log v))`. -/
noncomputable def gaussKL (d : ℕ) (μ : EuclideanSpace ℝ (Fin d)) (v : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (‖μ‖ ^ 2 + (d : ℝ) * (v - 1 - Real.log v))

/-- Ornstein–Uhlenbeck mean flow `μ_t = exp(-t) • μ`. -/
noncomputable def ouMean {d : ℕ} (t : ℝ) (μ : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  Real.exp (-t) • μ

/-- Ornstein–Uhlenbeck variance flow `v_t = exp(-2 t) v + (1 - exp(-2 t))`. -/
noncomputable def ouVar (t v : ℝ) : ℝ :=
  Real.exp (-(2 * t)) * v + (1 - Real.exp (-(2 * t)))

/-- **VP-SDE Exact Unit-Variance Preservation (`Song et al. 2011.13456`):**
`α(t)² + σ²(t) = 1` for all `t : ℝ`, and `0 ≤ σ²(t) < 1` for all `t ≥ 0`. -/
theorem vp_sde_unit_variance_preservation (t : ℝ) :
    (vpAlpha t) ^ 2 + vpVar t = 1 ∧ (0 ≤ t → 0 ≤ vpVar t ∧ vpVar t < 1) := by
  unfold vpAlpha vpVar
  have hsq : Real.exp (-t) ^ 2 = Real.exp (-(2 * t)) := by
    rw [sq, ← Real.exp_add]
    congr 1
    ring
  refine ⟨by linarith, fun ht => ?_⟩
  have hpos : 0 < Real.exp (-(2 * t)) := Real.exp_pos _
  have hle1 : Real.exp (-(2 * t)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  exact ⟨by linarith, by linarith⟩

/-- **Ornstein–Uhlenbeck Semigroup & Stationary `N(0, I)` Fixed Point:**
`(ouMean, ouVar)` satisfies the exact Markov semigroup law `(s + t) = s ∘ t`, preserves positivity
`v > 0` for `t ≥ 0`, and fixes standard normal `(0, 1)` identically. -/
theorem ou_semigroup_and_stationary {d : ℕ} (s t : ℝ) (μ : EuclideanSpace ℝ (Fin d)) (v : ℝ) :
    ouMean (s + t) μ = ouMean s (ouMean t μ) ∧
    ouVar (s + t) v = ouVar s (ouVar t v) ∧
    ouMean t (0 : EuclideanSpace ℝ (Fin d)) = 0 ∧
    ouVar t 1 = 1 ∧
    (0 ≤ t → 0 < v → 0 < ouVar t v) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · unfold ouMean
    rw [smul_smul, ← Real.exp_add]
    congr 2
    ring
  · unfold ouVar
    have hexp : Real.exp (-(2 * (s + t))) = Real.exp (-(2 * s)) * Real.exp (-(2 * t)) := by
      rw [← Real.exp_add]
      congr 1
      ring
    rw [hexp]
    ring
  · simp [ouMean]
  · unfold ouVar
    ring
  · intro ht hv
    unfold ouVar
    have hpos : 0 < Real.exp (-(2 * t)) := Real.exp_pos _
    have hle1 : Real.exp (-(2 * t)) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    nlinarith

/-- **Exact Nonnegativity & Zero-Characterization of Isotropic Gaussian KL:**
For EVERY `d > 0`, `μ ∈ ℝᵈ`, and `v > 0`:
`0 ≤ gaussKL d μ v`, and `gaussKL d μ v = 0 ↔ μ = 0 ∧ v = 1`! -/
theorem gaussKL_nonneg_and_eq_zero_iff {d : ℕ} (hd : 0 < d) (μ : EuclideanSpace ℝ (Fin d))
    {v : ℝ} (hv : 0 < v) :
    0 ≤ gaussKL d μ v ∧ (gaussKL d μ v = 0 ↔ μ = 0 ∧ v = 1) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hlog : Real.log v ≤ v - 1 := Real.log_le_sub_one_of_pos hv
  have hv_nn : 0 ≤ v - 1 - Real.log v := by linarith
  have hnn : 0 ≤ gaussKL d μ v := by
    unfold gaussKL
    nlinarith [sq_nonneg ‖μ‖]
  refine ⟨hnn, ?_⟩
  constructor
  · intro h0
    unfold gaussKL at h0
    have hμ0 : ‖μ‖ ^ 2 = 0 := by nlinarith [sq_nonneg ‖μ‖]
    have hμ : μ = 0 := norm_eq_zero.mp (sq_eq_zero_iff.mp hμ0)
    have hv0 : v - 1 - Real.log v = 0 := by nlinarith [sq_nonneg ‖μ‖]
    have hv1 : v = 1 := by
      by_contra hne
      have hsub_ne : v - 1 ≠ 0 := sub_ne_zero.mpr hne
      have hlt : Real.log v < v - 1 := by
        have hstrict := Real.add_one_lt_exp hsub_ne
        have hexp_eq : Real.exp (Real.log v) = v := Real.exp_log hv
        have hlt_exp : Real.log v + 1 < Real.exp (Real.log v) := by
          by_contra hge
          push Not at hge
          have hlog_eq : Real.log v = 0 := by
            have h1 := Real.add_one_le_exp (Real.log v)
            by_contra hne0
            exact not_lt_of_ge hge (Real.add_one_lt_exp hne0)
          have hv_eq : v = 1 := by
            rw [← Real.exp_log hv, hlog_eq, Real.exp_zero]
          exact hne hv_eq
        linarith
      linarith
    exact ⟨hμ, hv1⟩
  · rintro ⟨rfl, rfl⟩
    simp [gaussKL]

/-- **Exact Log-Sobolev Exponential Contraction of Isotropic Gaussian KL Along the OU / VP-SDE
Flow:**
For EVERY `d : ℕ`, `μ ∈ ℝᵈ`, `v > 0`, and `t ≥ 0`:
1. `gaussKL d (ouMean t μ) (ouVar t v) ≤ Real.exp (-(2 * t)) * gaussKL d μ v`;
2. `Filter.Tendsto (fun t => gaussKL d (ouMean t μ) (ouVar t v)) atTop (nhds 0)`! -/
theorem ou_gaussKL_exponential_contraction {d : ℕ} (μ : EuclideanSpace ℝ (Fin d)) {v : ℝ}
    (hv : 0 < v) :
    (∀ t : ℝ, 0 ≤ t →
      gaussKL d (ouMean t μ) (ouVar t v) ≤ Real.exp (-(2 * t)) * gaussKL d μ v) ∧
    Tendsto (fun t : ℝ => gaussKL d (ouMean t μ) (ouVar t v)) atTop (nhds 0) := by
  have hcontract : ∀ t : ℝ, 0 ≤ t →
      gaussKL d (ouMean t μ) (ouVar t v) ≤ Real.exp (-(2 * t)) * gaussKL d μ v := by
    intro t ht
    set α : ℝ := Real.exp (-(2 * t))
    have hα_pos : 0 < α := Real.exp_pos _
    have hα_le1 : α ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    set u : ℝ := α * v + (1 - α)
    have hu_pos : 0 < u := by nlinarith
    have hlog1 : Real.log (v / u) ≤ v / u - 1 := Real.log_le_sub_one_of_pos (div_pos hv hu_pos)
    have hlog2 : Real.log (1 / u) ≤ 1 / u - 1 := Real.log_le_sub_one_of_pos (div_pos one_pos hu_pos)
    rw [Real.log_div hv.ne' hu_pos.ne'] at hlog1
    rw [Real.log_div one_ne_zero hu_pos.ne', Real.log_one, zero_sub] at hlog2
    have hm1 := mul_le_mul_of_nonneg_left hlog1 hα_pos.le
    have hm2 := mul_le_mul_of_nonneg_left hlog2 (by linarith : 0 ≤ 1 - α)
    have hsum_rhs : α * (v / u - 1) + (1 - α) * (1 / u - 1) = 0 := by
      field_simp [hu_pos.ne']
      dsimp only [u]
      ring
    have hconc : α * Real.log v ≤ Real.log u := by linarith
    have hvar_le : ouVar t v - 1 - Real.log (ouVar t v) ≤ α * (v - 1 - Real.log v) := by
      unfold ouVar
      change u - 1 - Real.log u ≤ α * (v - 1 - Real.log v)
      have hu_sub : u - 1 = α * (v - 1) := by dsimp only [u]; ring
      linarith
    have hmean_sq : ‖ouMean t μ‖ ^ 2 = α * ‖μ‖ ^ 2 := by
      unfold ouMean
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), mul_pow, sq, ← Real.exp_add]
      have hexp : -t + -t = -(2 * t) := by ring
      rw [hexp]
    unfold gaussKL
    rw [hmean_sq]
    have hd_nn : (0 : ℝ) ≤ (d : ℝ) := Nat.cast_nonneg d
    nlinarith
  refine ⟨hcontract, ?_⟩
  have hexp0 : Tendsto (fun t : ℝ => Real.exp (-(2 * t)) * gaussKL d μ v) atTop (nhds 0) := by
    have h1 : Tendsto (fun t : ℝ => Real.exp (-(2 * t))) atTop (nhds 0) :=
      Real.tendsto_exp_atBot.comp
        (tendsto_neg_atTop_atBot.comp (Tendsto.const_mul_atTop (by norm_num : (0 : ℝ) < 2) tendsto_id))
    simpa only [zero_mul] using h1.mul_const (gaussKL d μ v)
  have hge0 : ∀ᶠ t : ℝ in atTop, 0 ≤ gaussKL d (ouMean t μ) (ouVar t v) := by
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    have hv_t : 0 < ouVar t v := (ou_semigroup_and_stationary 0 t μ v).2.2.2.2 ht hv
    have hlog := Real.log_le_sub_one_of_pos hv_t
    unfold gaussKL
    have hd_nn : (0 : ℝ) ≤ (d : ℝ) := Nat.cast_nonneg d
    nlinarith [sq_nonneg ‖ouMean t μ‖]
  have hle : ∀ᶠ t : ℝ in atTop,
      gaussKL d (ouMean t μ) (ouVar t v) ≤ Real.exp (-(2 * t)) * gaussKL d μ v := by
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    exact hcontract t ht
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hexp0 hge0 hle

end VPSDEAndOUContraction

/-! ## Section 4: Discrete Flow-Matching / DDIM Euler Step Bi-Lipschitz Invertibility -/

section EulerODEInvertibility

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- One discrete Flow-Matching / DDIM probability-flow ODE Euler step: `x ↦ x + dt • v(x)`. -/
def eulerStep (v : E → E) (dt : ℝ) (x : E) : E :=
  x + dt • v x

/-- **Global Bi-Lipschitz Invertibility of a Single Flow-Matching / DDIM Euler Step
(`ResidualBiLipschitzInvertibility` Bridge):**
Whenever `v` is `L`-Lipschitz (`0 ≤ L`) on a complete space `E` and `|dt| * L < 1`, the Euler
step `x ↦ x + dt • v(x)` is **globally bijective** with exact bi-Lipschitz envelope
`(1 - |dt| L) ‖x - y‖ ≤ ‖eulerStep v dt x - eulerStep v dt y‖ ≤ (1 + |dt| L) ‖x - y‖`! -/
theorem eulerStep_bijective_and_bilipschitz [CompleteSpace E] {v : E → E} {dt L : ℝ}
    (hL0 : 0 ≤ L) (hstep : |dt| * L < 1)
    (hLip : ∀ x y : E, ‖v x - v y‖ ≤ L * ‖x - y‖) :
    Function.Bijective (eulerStep v dt) ∧
    ∀ x y : E, (1 - |dt| * L) * ‖x - y‖ ≤ ‖eulerStep v dt x - eulerStep v dt y‖ ∧
      ‖eulerStep v dt x - eulerStep v dt y‖ ≤ (1 + |dt| * L) * ‖x - y‖ := by
  have hLip_f : ∀ x y : E, ‖dt • v x - dt • v y‖ ≤ (|dt| * L) * ‖x - y‖ := by
    intro x y
    rw [← smul_sub, norm_smul, Real.norm_eq_abs, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hLip x y) (abs_nonneg dt)
  have hM0 : 0 ≤ |dt| * L := mul_nonneg (abs_nonneg dt) hL0
  have heq : eulerStep v dt = resBlock (fun x => dt • v x) := rfl
  rw [heq]
  exact ⟨resBlock_bijective_of_complete hM0 hstep hLip_f,
    fun x y => resBlock_bilipschitz hLip_f x y⟩

/-- **Heterogeneous `K`-Step Flow-Matching / DDIM Sampling Bijectivity & Zero-Collision Quantized
Latent Separation (`ResidualBiLipschitzInvertibility` Bridge):**
For ANY heterogeneous `K`-step ODE schedule `sched : List ((E_d → E_d) × ℝ × ℝ)` of `(v_k, dt_k, L_k)`
satisfying `0 ≤ L_k` and `|dt_k| * L_k < 1`:
1. the full `K`-step sampling map is **globally bijective** with exact product bi-Lipschitz
   envelope `∏ (1 - |dt_k| L_k)` to `∏ (1 + |dt_k| L_k)`;
2. under ANY coordinatewise `Δ`-quantizer `q` (`IsCoordQuantizer Δ q`), distinct latent codes
   separated by `Δ √d / ∏ (1 - |dt_k| L_k) < ‖z₁ - z₂‖` NEVER collide after quantized ODE sampling! -/
theorem eulerFlow_heterogeneous_invertibility_and_quantized_separation {d : ℕ} {Δ : ℝ}
    (hΔ : 0 ≤ Δ)
    (sched : List ((EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)) × ℝ × ℝ))
    (hsched : ∀ s ∈ sched, 0 ≤ s.2.2 ∧ |s.2.1| * s.2.2 < 1 ∧
      ∀ x y, ‖s.1 x - s.1 y‖ ≤ s.2.2 * ‖x - y‖)
    {q : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} (hq : IsCoordQuantizer Δ q) :
    let blocks := sched.map fun s => ((fun x => s.2.1 • s.1 x), |s.2.1| * s.2.2)
    let flow := evalResStack (blocks.map Prod.fst)
    Function.Bijective flow ∧
    (∀ x y, prodLower (blocks.map Prod.snd) * ‖x - y‖ ≤ ‖flow x - flow y‖ ∧
      ‖flow x - flow y‖ ≤ prodUpper (blocks.map Prod.snd) * ‖x - y‖) ∧
    (∀ x y, Δ * Real.sqrt (d : ℝ) / prodLower (blocks.map Prod.snd) < ‖x - y‖ →
      q (flow x) ≠ q (flow y)) := by
  intro blocks flow
  have hblocks : ∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 < 1 ∧
      ∀ a b : EuclideanSpace ℝ (Fin d), ‖p.1 a - p.1 b‖ ≤ p.2 * ‖a - b‖ := by
    intro p hp
    rcases List.mem_map.mp hp with ⟨s, hs, rfl⟩
    obtain ⟨hL0, hlt, hLip⟩ := hsched s hs
    refine ⟨mul_nonneg (abs_nonneg _) hL0, hlt, fun a b => ?_⟩
    rw [← smul_sub, norm_smul, Real.norm_eq_abs, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hLip a b) (abs_nonneg _)
  have hblocks_le : ∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 ≤ 1 ∧
      ∀ a b : EuclideanSpace ℝ (Fin d), ‖p.1 a - p.1 b‖ ≤ p.2 * ‖a - b‖ :=
    fun p hp => ⟨(hblocks p hp).1, (hblocks p hp).2.1.le, (hblocks p hp).2.2⟩
  exact ⟨evalResStack_heterogeneous_bijective blocks hblocks,
    fun x y => evalResStack_heterogeneous_bilipschitz blocks hblocks_le x y,
    fun _ _ hsep => quantized_resStack_zero_collision hΔ blocks hblocks hq hsep⟩

/-- **Uniform `K`-Step Euler Flow Bijectivity & Zero-Collision Quantized Separation:**
Specialization to `K` autonomous ODE steps `x ↦ x + dt • v(x)` with `|dt| * L < 1`:
`Δ √d / (1 - |dt| L)^K < ‖z₁ - z₂‖ → q ((eulerStep v dt)^[K] z₁) ≠ q ((eulerStep v dt)^[K] z₂)`. -/
theorem eulerFlow_uniform_Kstep_zero_collision {d : ℕ}
    {v : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {dt L Δ : ℝ}
    (hΔ : 0 ≤ Δ) (hL0 : 0 ≤ L) (hstep : |dt| * L < 1)
    (hLip : ∀ x y, ‖v x - v y‖ ≤ L * ‖x - y‖)
    {q : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} (hq : IsCoordQuantizer Δ q)
    (K : ℕ) :
    Function.Bijective (eulerStep v dt) ∧
    ∀ x y, Δ * Real.sqrt (d : ℝ) / (1 - |dt| * L) ^ K < ‖x - y‖ →
      q ((eulerStep v dt)^[K] x) ≠ q ((eulerStep v dt)^[K] y) := by
  have hLip_f : ∀ x y, ‖dt • v x - dt • v y‖ ≤ (|dt| * L) * ‖x - y‖ := by
    intro x y
    rw [← smul_sub, norm_smul, Real.norm_eq_abs, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hLip x y) (abs_nonneg dt)
  have hM0 : 0 ≤ |dt| * L := mul_nonneg (abs_nonneg dt) hL0
  have heq : eulerStep v dt = resBlock (fun x => dt • v x) := rfl
  rw [heq]
  exact ⟨resBlock_bijective_of_complete hM0 hstep hLip_f,
    fun _ _ hsep => quantized_resBlock_iterate_zero_collision K hΔ hM0 hstep hLip_f hq hsep⟩

end EulerODEInvertibility

end SequenceOptim.Emergence.DiffusionScoreSDEGeometry
