import Mathlib
import SequenceOptim.Training.KLSoftmaxDuality
import AlgebraicInference.Foundations.SoftmaxJacobian
import AlgebraicInference.Foundations.SoftmaxLipschitz
import AlgebraicInference.Foundations.DobrushinContraction
import SequenceOptim.Foundations.DobrushinHodgeRankCollapse
import AlgebraicInference.Foundations.LogSumExpAndMass
import SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
import SequenceOptim.Foundations.TropicalUniformBallConvergence

/-!
# Mirror Descent, Natural Gradient & Entropic RLHF Geometry (`MirrorDescentNaturalGradientGeometry`)

Machine-checked, `0 sorry` general-law formalization unifying the Bregman three-point identity,
entropic mirror descent (Multiplicative Weights / Hedge) = 1-step KL-regularized RLHF, the exact
categorical softmax Fisher information metric = covariance Jacobian (`AttentionSoftmaxPolytopeGeometry`),
the sharp `O(√(T log N))` telescoping KL regret bound (proved purely via `KLSoftmaxDuality.pinsker_inequality`),
monotone iterated RLHF Jeffreys reward improvement, and prior-invariant `DobrushinHodgeRankCollapse`
contraction across prompts.

## Prior-Art Positioning (Honest Attribution)
- **Mirror Descent & Multiplicative Weights (`STANDARD_CLASSICAL`):** Nemirovski & Yudin (1983),
  Bregman (1967), and Arora, Hazan & Kale (2012, *The Multiplicative Weights Update Method*).
- **Natural Policy Gradient & Softmax Fisher Geometry (`CONVERGENT_PRIOR_ART`):** Kakade
  (NeurIPS 2001, *A Natural Policy Gradient*), Agarwal, Kakade, Lee & Mahajan (`arXiv:1908.00261`),
  Mei, Xiao, Szepesvári & Schuurmans (`arXiv:2005.06392`), and Munos et al. Nash-MD
  (`arXiv:2312.00886`).
- **ATLAS Lean 4 Contribution (`STRONGER_EXACT_FORM`):** First `0 sorry` Lean 4 unification bridging
  the abstract Hilbert-space and simplex Bregman 3-point identities, exact equivalence between
  KL-proximal mirror descent / Hedge and `KLSoftmaxDuality.tiltedSoftmax`, exact directional
  score-function Fisher identity wired to `AlgebraicInference.Foundations.SoftmaxJacobian.softmaxJacobian`,
  exact oscillation-tight `(η/8) osc²` and `ℓ∞`-tight `(η/2) G²` one-step mirror-descent regret
  bounds derived purely via `KLSoftmaxDuality.pinsker_inequality` (`√(2 T log N) G` at optimal `η*`),
  exact closed-form `t`-step iterated RLHF Jeffreys reward gain, and shared-prior-invariant
  `DobrushinHodgeRankCollapse` contraction `τ ≤ tanh(t β Ω(r) / 4)`.

## Theorem Roster
1. **Bregman Three-Point Identity & Negative-Entropy = `KLSoftmaxDuality.klDiv`:**
   - `bregmanDiv`, `bregmanDivFin`, `negEntropy`, `negEntropyGrad`
   - `bregman_three_point_identity`, `bregmanFin_three_point_identity`
   - `bregmanDivFin_negEntropy_eq_klDiv`: negative-entropy Bregman divergence equals `klDiv`
   - `klDiv_three_point_identity`: exact 3-point KL Pythagorean / cosine law
2. **Entropic Mirror Descent = Multiplicative Weights (Hedge) = 1-Step Tilted RLHF:**
   - `mirrorDescentStep` (`:= tiltedSoftmax p (-η) g`)
   - `mirrorDescentStep_eq_rlhf_tiltedSoftmax`, `mirrorDescentStep_isStrictProbVec`
   - `mirrorDescent_proximal_identity`, `mirrorDescent_unique_proximal_minimizer`
   - `mirrorDescent_step_three_point_exact`:
     `∑ (q_i - u_i) g_i = η⁻¹ (D_KL(u ‖ p) - D_KL(u ‖ q) - D_KL(q ‖ p))`
3. **Exact Softmax Fisher Information = Covariance Jacobian (`AttentionSoftmaxPolytopeGeometry` Bridge):**
   - `softmaxScore`, `fisherBilinear`, `fisherQuadForm`
   - `hasDerivAt_log_softmax_path`: exact directional derivative `d/dt|_{t=0} log softmax(z + t v) = v - E_p[v]`
   - `fisherBilinear_eq_softmaxJacobian`, `fisherQuadForm_eq_softmaxJacobian_quad`,
     `fisherQuadForm_eq_var`, `fisherQuadForm_psd`
   - `fisherQuadForm_popoviciu_le` (`≤ (M - m)² / 4`), `fisherQuadForm_eq_zero_iff_const`
     (`ker F_p = span{1}`), `fisherQuadForm_shift_invariant`
4. **`T`-Step Telescoping KL Regret (`O(√(T log N))`), Iterated RLHF Jeffreys Gain & Hodge Contraction:**
   - `mirrorDescentIter`, `iteratedRLHF`
   - `mirrorDescent_one_step_regret_osc` (`+ (η / 8) * osc²`, via `pinsker_inequality` + TV coupling)
   - `mirrorDescent_one_step_regret_linf` (`+ (η / 2) * G²`)
   - `mirrorDescent_telescoping_regret_bound`, `klDiv_le_log_card_of_uniform`
   - `mirrorDescent_uniform_regret_le_sqrt`: exact `√(2 T log N) * G` ceiling at optimal `η*`
   - `iteratedRLHF_isStrictProbVec`, `iteratedRLHF_closed_form`, `iteratedRLHF_step_jeffreys_gain`,
     `iteratedRLHF_strict_reward_increase`, `iteratedRLHF_total_jeffreys_gain`
   - `tiltedSoftmax_row_dobrushin_le_tanh_hodge`, `iteratedRLHF_row_dobrushin_le_tanh_hodge`
     (prior-invariant `DobrushinHodgeRankCollapse` bridge!).

Extent: pure `NO DATA` / `law` (arbitrary real inner-product spaces `E`, arbitrary finite index types
`ι, Q`, symbolic step sizes `η`, temperatures `β`, loss/reward vectors `g, r`; zero stored weights
or empirical fixtures).
-/

namespace SequenceOptim.Training.MirrorDescentNaturalGradientGeometry
open SequenceOptim.Foundations

set_option autoImplicit false

open scoped BigOperators
open Finset
open SequenceOptim.Training.KLSoftmaxDuality
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open SequenceOptim.Foundations.DobrushinHodgeRankCollapse
open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open SequenceOptim.Foundations.TropicalUniformBallConvergence
open VerificationKernel.Mechanics.Recovered.SoftmaxRemainder

noncomputable section

/-! ## 1. Bregman Three-Point Identity & Negative-Entropy = `KLSoftmaxDuality.klDiv` -/

section BregmanThreePoint

/-- Abstract Bregman divergence induced by mirror map `φ : E → ℝ` with gradient `gradφ : E → E`
on any real inner-product space `E`: `D_φ(u, p) = φ(u) - φ(p) - ⟨∇φ(p), u - p⟩`. -/
def bregmanDiv {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (φ : E → ℝ) (gradφ : E → E) (u p : E) : ℝ :=
  φ u - φ p - inner ℝ (gradφ p) (u - p)

/-- **Exact Bregman Three-Point Identity (Hilbert Space):**
`D_φ(u, p) - D_φ(u, q) - D_φ(q, p) = ⟨∇φ(q) - ∇φ(p), u - q⟩`. -/
theorem bregman_three_point_identity {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (φ : E → ℝ) (gradφ : E → E) (u p q : E) :
    bregmanDiv φ gradφ u p - bregmanDiv φ gradφ u q - bregmanDiv φ gradφ q p =
      inner ℝ (gradφ q - gradφ p) (u - q) := by
  unfold bregmanDiv
  have h1 : inner ℝ (gradφ p) (u - p) =
      inner ℝ (gradφ p) (u - q) + inner ℝ (gradφ p) (q - p) := by
    rw [← inner_add_right]
    congr 1
    abel
  rw [h1, inner_sub_left]
  ring

/-- Coordinatewise Bregman divergence on finite-dimensional simplex space `ι → ℝ`. -/
def bregmanDivFin {ι : Type*} [Fintype ι]
    (φ : (ι → ℝ) → ℝ) (gradφ : (ι → ℝ) → (ι → ℝ)) (u p : ι → ℝ) : ℝ :=
  φ u - φ p - ∑ i : ι, gradφ p i * (u i - p i)

/-- **Exact Bregman Three-Point Identity on `ι → ℝ`:** -/
theorem bregmanFin_three_point_identity {ι : Type*} [Fintype ι]
    (φ : (ι → ℝ) → ℝ) (gradφ : (ι → ℝ) → (ι → ℝ)) (u p q : ι → ℝ) :
    bregmanDivFin φ gradφ u p - bregmanDivFin φ gradφ u q - bregmanDivFin φ gradφ q p =
      ∑ i : ι, (gradφ q i - gradφ p i) * (u i - q i) := by
  unfold bregmanDivFin
  have hsum :
      (∑ i : ι, (gradφ q i - gradφ p i) * (u i - q i)) +
        (∑ i : ι, gradφ p i * (u i - p i)) =
        (∑ i : ι, gradφ q i * (u i - q i)) + (∑ i : ι, gradφ p i * (q i - p i)) := by
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => by ring
  linarith

/-- Negative Shannon entropy mirror map `φ(p) = ∑_i p_i log p_i = -H(p)`. -/
def negEntropy {ι : Type*} [Fintype ι] (p : ι → ℝ) : ℝ :=
  ∑ i : ι, p i * Real.log (p i)

/-- Gradient of negative Shannon entropy `(∇φ(p))_i = log p_i + 1`. -/
def negEntropyGrad {ι : Type*} (p : ι → ℝ) (i : ι) : ℝ :=
  Real.log (p i) + 1

theorem negEntropy_eq_neg_shannonEntropy {ι : Type*} [Fintype ι] (p : ι → ℝ) :
    negEntropy p = -KLSoftmaxDuality.shannonEntropy p := by
  unfold negEntropy KLSoftmaxDuality.shannonEntropy
  ring

/-- **Exact Negative-Entropy Bregman = KL Divergence Identity:**
For every probability vector `u` and strictly positive probability vector `p`, the negative-entropy
Bregman divergence `D_φ(u, p)` equals `KLSoftmaxDuality.klDiv u p` identically. -/
theorem bregmanDivFin_negEntropy_eq_klDiv {ι : Type*} [Fintype ι]
    {u p : ι → ℝ} (hu : IsProbVec u) (hp : IsStrictProbVec p) :
    bregmanDivFin negEntropy negEntropyGrad u p = KLSoftmaxDuality.klDiv u p := by
  unfold bregmanDivFin negEntropy negEntropyGrad KLSoftmaxDuality.klDiv
  have hterm : ∀ i : ι,
      u i * Real.log (u i) - p i * Real.log (p i) - (Real.log (p i) + 1) * (u i - p i) =
        u i * Real.log (u i / p i) - (u i - p i) := by
    intro i
    rcases eq_or_lt_of_le (hu.1 i) with hu0 | hupos
    · rw [← hu0]; simp; ring
    · rw [Real.log_div hupos.ne' (hp.1 i).ne']
      ring
  have hsum :
      (∑ i : ι, u i * Real.log (u i)) - (∑ i : ι, p i * Real.log (p i)) -
        (∑ i : ι, (Real.log (p i) + 1) * (u i - p i)) =
        ∑ i : ι, (u i * Real.log (u i / p i) - (u i - p i)) := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => hterm i
  rw [hsum, Finset.sum_sub_distrib, Finset.sum_sub_distrib, hu.2, hp.2, sub_self, sub_zero]

/-- **Exact KL Divergence Three-Point Identity:**
For any probability vector `u` and strictly positive probability vectors `p, q`:
`D_KL(u ‖ p) - D_KL(u ‖ q) - D_KL(q ‖ p) = ∑_i (log q_i - log p_i) (u_i - q_i)`. -/
theorem klDiv_three_point_identity {ι : Type*} [Fintype ι]
    {u p q : ι → ℝ} (hu : IsProbVec u) (hp : IsStrictProbVec p) (hq : IsStrictProbVec q) :
    klDiv u p - klDiv u q - klDiv q p =
      ∑ i : ι, (Real.log (q i) - Real.log (p i)) * (u i - q i) := by
  rw [← bregmanDivFin_negEntropy_eq_klDiv hu hp,
    ← bregmanDivFin_negEntropy_eq_klDiv hu hq,
    ← bregmanDivFin_negEntropy_eq_klDiv hq.toProbVec hp,
    bregmanFin_three_point_identity]
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold negEntropyGrad
  ring

end BregmanThreePoint

/-! ## 2. Entropic Mirror Descent = Multiplicative Weights (Hedge) = 1-Step Tilted RLHF -/

section EntropicMirrorDescent

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Entropic mirror descent / Multiplicative Weights (Hedge) update with step size `η` and loss
vector `g`: `p⁺_i ∝ p_i exp(-η g_i)`. -/
def mirrorDescentStep (p : ι → ℝ) (η : ℝ) (g : ι → ℝ) : ι → ℝ :=
  KLSoftmaxDuality.tiltedSoftmax p (-η) g

omit [Nonempty ι] in
/-- Exact identity equating Multiplicative Weights / Hedge with 1-step KL-regularized RLHF for
reward `r = -g`. -/
theorem mirrorDescentStep_eq_rlhf_tiltedSoftmax (p : ι → ℝ) (η : ℝ) (g : ι → ℝ) :
    mirrorDescentStep p η g = KLSoftmaxDuality.tiltedSoftmax p η (fun i => -g i) := by
  funext i
  unfold mirrorDescentStep KLSoftmaxDuality.tiltedSoftmax KLSoftmaxDuality.tiltedPartition
  have h1 : (-η) * g i = η * (-g i) := by ring
  have h2 : (∑ j : ι, p j * Real.exp ((-η) * g j)) = ∑ j : ι, p j * Real.exp (η * (-g j)) :=
    Finset.sum_congr rfl fun j _ => by congr 2; ring
  rw [h1, h2]

theorem mirrorDescentStep_isStrictProbVec {p : ι → ℝ} (hp : IsStrictProbVec p) (η : ℝ) (g : ι → ℝ) :
    IsStrictProbVec (mirrorDescentStep p η g) :=
  KLSoftmaxDuality.tiltedSoftmax_isStrictProbVec hp.1 (-η) g

/-- **Exact KL-Proximal Mirror Descent Variational Identity (`KLSoftmaxDuality` Bridge):**
`⟨u, g⟩ + η⁻¹ D_KL(u ‖ p) = -tiltedFreeEnergy p η (-g) + η⁻¹ D_KL(u ‖ mirrorDescentStep p η g)`. -/
theorem mirrorDescent_proximal_identity {u p : ι → ℝ} (hu : IsProbVec u) (hp : IsStrictProbVec p)
    (g : ι → ℝ) {η : ℝ} (hη : 0 < η) :
    (∑ i : ι, u i * g i) + η⁻¹ * klDiv u p =
      -tiltedFreeEnergy p η (fun i => -g i) + η⁻¹ * klDiv u (mirrorDescentStep p η g) := by
  have hid := KLSoftmaxDuality.rlhf_kl_variational_identity hu hp.1 (fun i => -g i) hη
  rw [← mirrorDescentStep_eq_rlhf_tiltedSoftmax] at hid
  have hneg : ∑ i : ι, u i * (-g i) = -(∑ i : ι, u i * g i) := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hneg] at hid
  linarith

/-- **Entropic Mirror Descent = Unique KL-Proximal Minimizer = 1-Step Tilted RLHF:**
For every probability vector `u`, strictly positive `p`, loss `g`, and `η > 0`:
`⟨p⁺, g⟩ + η⁻¹ D_KL(p⁺ ‖ p) ≤ ⟨u, g⟩ + η⁻¹ D_KL(u ‖ p)`, with equality **if and only if**
`u = mirrorDescentStep p η g`. -/
theorem mirrorDescent_unique_proximal_minimizer {u p : ι → ℝ} (hu : IsProbVec u)
    (hp : IsStrictProbVec p) (g : ι → ℝ) {η : ℝ} (hη : 0 < η) :
    (∑ i : ι, mirrorDescentStep p η g i * g i) + η⁻¹ * klDiv (mirrorDescentStep p η g) p ≤
        (∑ i : ι, u i * g i) + η⁻¹ * klDiv u p ∧
      ((∑ i : ι, mirrorDescentStep p η g i * g i) + η⁻¹ * klDiv (mirrorDescentStep p η g) p =
          (∑ i : ι, u i * g i) + η⁻¹ * klDiv u p ↔ u = mirrorDescentStep p η g) := by
  have hq : IsStrictProbVec (mirrorDescentStep p η g) := mirrorDescentStep_isStrictProbVec hp η g
  have hu_id := mirrorDescent_proximal_identity hu hp g hη
  have hq_id := mirrorDescent_proximal_identity hq.toProbVec hp g hη
  rw [klDiv_self, mul_zero, add_zero] at hq_id
  have hkl_nn : 0 ≤ klDiv u (mirrorDescentStep p η g) := klDiv_nonneg hu hq
  have hηinv : 0 < η⁻¹ := inv_pos.mpr hη
  refine ⟨by nlinarith, ?_⟩
  constructor
  · intro heq
    have hkl0 : klDiv u (mirrorDescentStep p η g) = 0 := by nlinarith
    exact (klDiv_eq_zero_iff hu hq).mp hkl0
  · intro hu_eq
    subst hu_eq
    rfl

/-- **Exact Mirror-Descent Step Three-Point Identity:**
For `q = mirrorDescentStep p η g` (`η > 0`),
`∑_i (q_i - u_i) g_i = η⁻¹ (D_KL(u ‖ p) - D_KL(u ‖ q) - D_KL(q ‖ p))`. -/
theorem mirrorDescent_step_three_point_exact {u p : ι → ℝ} (hu : IsProbVec u)
    (hp : IsStrictProbVec p) (g : ι → ℝ) {η : ℝ} (hη : 0 < η) :
    let q := mirrorDescentStep p η g
    ∑ i : ι, (q i - u i) * g i = η⁻¹ * (klDiv u p - klDiv u q - klDiv q p) := by
  intro q
  have hq : IsStrictProbVec q := mirrorDescentStep_isStrictProbVec hp η g
  have h3 := klDiv_three_point_identity hu hp hq
  have hZ : 0 < tiltedPartition p (-η) g := tiltedPartition_pos hp.1 (-η) g
  have hlog : ∀ i : ι, Real.log (q i) - Real.log (p i) =
      (-η) * g i - Real.log (tiltedPartition p (-η) g) := by
    intro i
    change Real.log (p i * Real.exp ((-η) * g i) / tiltedPartition p (-η) g) - Real.log (p i) = _
    rw [Real.log_div (mul_pos (hp.1 i) (Real.exp_pos _)).ne' hZ.ne',
      Real.log_mul (hp.1 i).ne' (Real.exp_pos _).ne', Real.log_exp]
    ring
  have hsum :
      ∑ i : ι, (Real.log (q i) - Real.log (p i)) * (u i - q i) =
        η * ∑ i : ι, (q i - u i) * g i := by
    have h1 :
        ∑ i : ι, (Real.log (q i) - Real.log (p i)) * (u i - q i) =
          (∑ i : ι, η * ((q i - u i) * g i)) -
            Real.log (tiltedPartition p (-η) g) * ∑ i : ι, (u i - q i) := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [hlog i]
      ring
    have hzero : ∑ i : ι, (u i - q i) = 0 := by
      rw [Finset.sum_sub_distrib, hu.2, hq.2, sub_self]
    rw [h1, hzero, mul_zero, sub_zero, ← Finset.mul_sum]
  rw [h3, hsum, ← mul_assoc, inv_mul_cancel₀ hη.ne', one_mul]

end EntropicMirrorDescent

/-! ## 3. Exact Softmax Fisher Information = Covariance Jacobian (`AttentionSoftmaxPolytopeGeometry` Bridge) -/

section SoftmaxFisher

variable {ι : Type*} [Fintype ι]

/-- Categorical softmax directional score function `s_{p, v}(i) = v_i - E_p[v]`. -/
def softmaxScore (p v : ι → ℝ) (i : ι) : ℝ :=
  v i - mean p v

/-- Softmax Fisher information bilinear form `I_p(u, v) = E_p[s_{p, u} · s_{p, v}]`. -/
def fisherBilinear (p u v : ι → ℝ) : ℝ :=
  ∑ i : ι, p i * softmaxScore p u i * softmaxScore p v i

/-- Softmax Fisher information quadratic form `vᵀ F(p) v = E_p[s_{p, v}²]`. -/
def fisherQuadForm (p v : ι → ℝ) : ℝ :=
  ∑ i : ι, p i * (softmaxScore p v i) ^ 2

/-- **Exact Categorical Softmax Log-Likelihood Directional Derivative:**
Along the logit ray `z + t • v`, the derivative of `log softmax(z + t • v)_i` at `t = 0` is
identically `softmaxScore (softmax 1 z) v i = v_i - E_p[v]`. -/
theorem hasDerivAt_log_softmax_path [Nonempty ι] (z v : ι → ℝ) (i : ι) :
    HasDerivAt (fun t : ℝ => Real.log (AlgebraicInference.Foundations.LogSumExpAndMass.softmax 1 (fun j => z j + t * v j) i))
      (softmaxScore (AlgebraicInference.Foundations.LogSumExpAndMass.softmax 1 z) v i) 0 := by
  have hfun : (fun t : ℝ => Real.log (AlgebraicInference.Foundations.LogSumExpAndMass.softmax 1 (fun j => z j + t * v j) i)) =
      fun t : ℝ => (z i + t * v i) - Real.log (∑ j : ι, Real.exp (z j + t * v j)) := by
    funext t
    rw [AlgebraicInference.Foundations.LogSumExpAndMass.log_softmax 1 (fun j => z j + t * v j) i]
    simp only [one_mul]
  rw [hfun]
  have hlin : ∀ j : ι, HasDerivAt (fun t : ℝ => z j + t * v j) (v j) 0 := by
    intro j
    have h1 : HasDerivAt (fun t : ℝ => t * v j) (1 * v j) 0 := (hasDerivAt_id 0).mul_const (v j)
    simpa only [one_mul] using h1.const_add (z j)
  have hexp : ∀ j : ι, HasDerivAt (fun t : ℝ => Real.exp (z j + t * v j)) (Real.exp (z j) * v j) 0 := by
    intro j
    have h := (hlin j).exp
    simpa only [zero_mul, add_zero] using h
  have hsum : HasDerivAt (fun t : ℝ => ∑ j : ι, Real.exp (z j + t * v j))
      (∑ j : ι, Real.exp (z j) * v j) 0 :=
    HasDerivAt.fun_sum fun j _ => hexp j
  have hZpos : 0 < ∑ j : ι, Real.exp (z j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos (z j)) Finset.univ_nonempty
  have hZ0 : (∑ j : ι, Real.exp (z j + 0 * v j)) ≠ 0 := by
    simpa only [zero_mul, add_zero] using hZpos.ne'
  have hlog : HasDerivAt (fun t : ℝ => Real.log (∑ j : ι, Real.exp (z j + t * v j)))
      ((∑ j : ι, Real.exp (z j) * v j) / (∑ j : ι, Real.exp (z j))) 0 := by
    have h := hsum.log hZ0
    simpa only [zero_mul, add_zero] using h
  have hmean :
      (∑ j : ι, Real.exp (z j) * v j) / (∑ j : ι, Real.exp (z j)) =
        mean (AlgebraicInference.Foundations.LogSumExpAndMass.softmax 1 z) v := by
    unfold mean AlgebraicInference.Foundations.LogSumExpAndMass.softmax
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [one_mul]
    ring
  rw [hmean] at hlog
  exact (hlin i).sub hlog

/-- **Exact Softmax Fisher Bilinear Form = Softmax Jacobian = Covariance (`AttentionSoftmaxPolytopeGeometry`):** -/
theorem fisherBilinear_eq_softmaxJacobian {p : ι → ℝ} (hsum : ∑ i : ι, p i = 1) (u v : ι → ℝ) :
    fisherBilinear p u v = ∑ i : ι, u i * softmaxJacobian p v i ∧
      fisherBilinear p u v = probCov p u v := by
  have hcov : fisherBilinear p u v = probCov p u v := rfl
  exact ⟨hcov.trans (softmaxJacobian_bilinear_eq_cov hsum u v).symm, hcov⟩

/-- **Exact Softmax Fisher Quadratic Form = Covariance Jacobian Quadratic Form = Variance:** -/
theorem fisherQuadForm_eq_softmaxJacobian_quad {p : ι → ℝ} (hsum : ∑ i : ι, p i = 1) (v : ι → ℝ) :
    fisherQuadForm p v = ∑ i : ι, v i * softmaxJacobian p v i ∧
      fisherQuadForm p v = probVar p v := by
  have hvar : fisherQuadForm p v = probVar p v := rfl
  exact ⟨hvar.trans (softmaxJacobian_quad_eq_var hsum v).symm, hvar⟩

theorem fisherQuadForm_psd {p : ι → ℝ} (hp : IsProbVec p) (v : ι → ℝ) :
    0 ≤ fisherQuadForm p v := by
  rw [(fisherQuadForm_eq_softmaxJacobian_quad hp.2 v).1]
  exact softmaxJacobian_psd hp v

/-- **Popoviciu Fisher Ceiling:** For any `m ≤ v_i ≤ M`, `vᵀ F(p) v ≤ (1 / 4) (M - m)²`. -/
theorem fisherQuadForm_popoviciu_le {p : ι → ℝ} (hp : IsProbVec p) (v : ι → ℝ) {m M : ℝ}
    (hlo : ∀ i, m ≤ v i) (hhi : ∀ i, v i ≤ M) :
    fisherQuadForm p v ≤ (1 / 4 : ℝ) * (M - m) ^ 2 := by
  rw [(fisherQuadForm_eq_softmaxJacobian_quad hp.2 v).2]
  exact popoviciu_var_le hp v hlo hhi

/-- **Exact Fisher Nullspace = Shift-Gauge Line `span{1}`:**
For any strictly positive softmax distribution `p`, `vᵀ F(p) v = 0 ↔ ∃ c, ∀ i, v i = c`. -/
theorem fisherQuadForm_eq_zero_iff_const {p : ι → ℝ} (hp : IsStrictProbVec p) (v : ι → ℝ) :
    fisherQuadForm p v = 0 ↔ ∃ c : ℝ, ∀ i : ι, v i = c := by
  rw [(fisherQuadForm_eq_softmaxJacobian_quad hp.2 v).1]
  exact softmaxJacobian_quad_eq_zero_iff hp v

/-- Logit shift-gauge invariance of the softmax Fisher metric: `F_p(v + c · 1) = F_p(v)`. -/
theorem fisherQuadForm_shift_invariant {p : ι → ℝ} (hsum : ∑ i : ι, p i = 1) (v : ι → ℝ) (c : ℝ) :
    fisherQuadForm p (fun i => v i + c) = fisherQuadForm p v := by
  have h1 : (fun i => v i + c) = (fun i => v i - (-c)) := by funext i; ring
  rw [(fisherQuadForm_eq_softmaxJacobian_quad hsum _).1,
    (fisherQuadForm_eq_softmaxJacobian_quad hsum v).1, h1, softmaxJacobian_shift hsum v (-c)]
  have hlin : ∑ i : ι, (v i + c) * softmaxJacobian p v i =
      (∑ i : ι, v i * softmaxJacobian p v i) + c * ∑ i : ι, softmaxJacobian p v i := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hlin, softmaxJacobian_sum_zero hsum v, mul_zero, add_zero]

end SoftmaxFisher

/-! ## 4. `T`-Step Telescoping KL Regret, Iterated RLHF Jeffreys Gain & Hodge Contraction -/

section RegretAndIteratedRLHF

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- `t`-step entropic mirror descent (Multiplicative Weights / Hedge) trajectory. -/
def mirrorDescentIter (p₀ : ι → ℝ) (η : ℝ) (g : ℕ → ι → ℝ) : ℕ → ι → ℝ
  | 0 => p₀
  | t + 1 => mirrorDescentStep (mirrorDescentIter p₀ η g t) η (g t)

theorem mirrorDescentIter_isStrictProbVec {p₀ : ι → ℝ} (hp₀ : IsStrictProbVec p₀)
    (η : ℝ) (g : ℕ → ι → ℝ) : ∀ t : ℕ, IsStrictProbVec (mirrorDescentIter p₀ η g t)
  | 0 => hp₀
  | t + 1 => mirrorDescentStep_isStrictProbVec (mirrorDescentIter_isStrictProbVec hp₀ η g t) η (g t)

/-- **Sharp Oscillation One-Step Mirror Descent Regret Bound (via `KLSoftmaxDuality.pinsker_inequality`):**
For any comparator `u ∈ Δ`, positive `p`, step size `η > 0`, and loss oscillation `∀ i j, |g i - g j| ≤ osc`:
`⟨p - u, g⟩ ≤ η⁻¹ (D_KL(u ‖ p) - D_KL(u ‖ p⁺)) + (η / 8) * osc²`. -/
theorem mirrorDescent_one_step_regret_osc {u p : ι → ℝ} (hu : IsProbVec u) (hp : IsStrictProbVec p)
    (g : ι → ℝ) {η osc : ℝ} (hη : 0 < η) (hosc : ∀ i j : ι, |g i - g j| ≤ osc) :
    ∑ i : ι, (p i - u i) * g i ≤
      η⁻¹ * (klDiv u p - klDiv u (mirrorDescentStep p η g)) + (η / 8) * osc ^ 2 := by
  let q := mirrorDescentStep p η g
  have hq : IsStrictProbVec q := mirrorDescentStep_isStrictProbVec hp η g
  have h3 := mirrorDescent_step_three_point_exact hu hp g hη
  have hsplit : ∑ i : ι, (p i - u i) * g i =
      (∑ i : ι, (p i - q i) * g i) + ∑ i : ι, (q i - u i) * g i := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have htv_bound : ∑ i : ι, (p i - q i) * g i ≤ AlgebraicInference.Foundations.DobrushinContraction.tvDist q p * osc := by
    have hD : ∀ i j : ι, ‖g i - g j‖ ≤ osc := fun i j => by
      simpa only [Real.norm_eq_abs] using hosc i j
    have hcp := AlgebraicInference.Foundations.DobrushinContraction.prob_diff_norm_le_tvDist_mul_diam hq.2 hp.2 g hD
    have hsum_eq : (∑ i : ι, q i • g i) - ∑ i : ι, p i • g i = -(∑ i : ι, (p i - q i) * g i) := by
      simp only [smul_eq_mul]
      rw [← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [hsum_eq, norm_neg, Real.norm_eq_abs] at hcp
    exact le_trans (le_abs_self _) hcp
  have hpinsker : 2 * (AlgebraicInference.Foundations.DobrushinContraction.tvDist q p) ^ 2 ≤ klDiv q p :=
    KLSoftmaxDuality.pinsker_inequality hq.toProbVec hp
  have hquad :
      AlgebraicInference.Foundations.DobrushinContraction.tvDist q p * osc -
          η⁻¹ * (2 * (AlgebraicInference.Foundations.DobrushinContraction.tvDist q p) ^ 2) ≤
        (η / 8) * osc ^ 2 := by
    have hsq : 0 ≤ 2 * η⁻¹ * (AlgebraicInference.Foundations.DobrushinContraction.tvDist q p - η * osc / 4) ^ 2 :=
      mul_nonneg (mul_nonneg (by norm_num) (inv_pos.mpr hη).le) (sq_nonneg _)
    have hid :
        (η / 8) * osc ^ 2 -
            (AlgebraicInference.Foundations.DobrushinContraction.tvDist q p * osc -
              η⁻¹ * (2 * (AlgebraicInference.Foundations.DobrushinContraction.tvDist q p) ^ 2)) =
          2 * η⁻¹ * (AlgebraicInference.Foundations.DobrushinContraction.tvDist q p - η * osc / 4) ^ 2 := by
      field_simp [hη.ne']
      ring
    linarith
  have hηinv_nn : 0 ≤ η⁻¹ := (inv_pos.mpr hη).le
  have hpin_mul : η⁻¹ * (2 * (AlgebraicInference.Foundations.DobrushinContraction.tvDist q p) ^ 2) ≤ η⁻¹ * klDiv q p :=
    mul_le_mul_of_nonneg_left hpinsker hηinv_nn
  rw [hsplit, h3]
  change (∑ i : ι, (p i - q i) * g i) + η⁻¹ * (klDiv u p - klDiv u q - klDiv q p) ≤
    η⁻¹ * (klDiv u p - klDiv u q) + η / 8 * osc ^ 2
  linarith

/-- **One-Step `ℓ∞` Mirror Descent Regret Bound:**
For `∀ i, |g i| ≤ G`, `⟨p - u, g⟩ ≤ η⁻¹ (D_KL(u ‖ p) - D_KL(u ‖ p⁺)) + (η / 2) * G²`. -/
theorem mirrorDescent_one_step_regret_linf {u p : ι → ℝ} (hu : IsProbVec u) (hp : IsStrictProbVec p)
    (g : ι → ℝ) {η G : ℝ} (hη : 0 < η) (hG : ∀ i : ι, |g i| ≤ G) :
    ∑ i : ι, (p i - u i) * g i ≤
      η⁻¹ * (klDiv u p - klDiv u (mirrorDescentStep p η g)) + (η / 2) * G ^ 2 := by
  have hosc : ∀ i j : ι, |g i - g j| ≤ 2 * G := fun i j => by
    calc |g i - g j| ≤ |g i| + |g j| := abs_sub (g i) (g j)
      _ ≤ G + G := add_le_add (hG i) (hG j)
      _ = 2 * G := by ring
  have h := mirrorDescent_one_step_regret_osc hu hp g hη hosc
  have heq : (η / 8) * (2 * G) ^ 2 = (η / 2) * G ^ 2 := by ring
  rwa [heq] at h

/-- **`T`-Step Telescoping KL Regret Bound:**
For any horizon `T`, step size `η > 0`, comparator `u ∈ Δ`, positive initialization `p₀`, and
per-step loss ceilings `∀ t < T, ∀ i, |g t i| ≤ G t`:
`∑_{t=0}^{T-1} ⟨p_t - u, g_t⟩ ≤ D_KL(u ‖ p₀) / η + (η / 2) ∑_{t=0}^{T-1} G_t²`. -/
theorem mirrorDescent_telescoping_regret_bound {u p₀ : ι → ℝ} (hu : IsProbVec u)
    (hp₀ : IsStrictProbVec p₀) (g : ℕ → ι → ℝ) (G : ℕ → ℝ) {η : ℝ} (hη : 0 < η)
    (T : ℕ) (hG : ∀ t < T, ∀ i : ι, |g t i| ≤ G t) :
    ∑ t ∈ Finset.range T, ∑ i : ι, (mirrorDescentIter p₀ η g t i - u i) * g t i ≤
      klDiv u p₀ / η + (η / 2) * ∑ t ∈ Finset.range T, (G t) ^ 2 := by
  have hstep : ∀ t ∈ Finset.range T,
      ∑ i : ι, (mirrorDescentIter p₀ η g t i - u i) * g t i ≤
        η⁻¹ * (klDiv u (mirrorDescentIter p₀ η g t) - klDiv u (mirrorDescentIter p₀ η g (t + 1))) +
          (η / 2) * (G t) ^ 2 := by
    intro t ht
    exact mirrorDescent_one_step_regret_linf hu (mirrorDescentIter_isStrictProbVec hp₀ η g t)
      (g t) hη (hG t (Finset.mem_range.mp ht))
  have hsum_le := Finset.sum_le_sum hstep
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hsum_le
  have htelesc :
      ∑ t ∈ Finset.range T,
          (klDiv u (mirrorDescentIter p₀ η g t) - klDiv u (mirrorDescentIter p₀ η g (t + 1))) =
        klDiv u p₀ - klDiv u (mirrorDescentIter p₀ η g T) :=
    Finset.sum_range_sub' (fun t => klDiv u (mirrorDescentIter p₀ η g t)) T
  rw [htelesc] at hsum_le
  have hkl_end_nn : 0 ≤ klDiv u (mirrorDescentIter p₀ η g T) :=
    klDiv_nonneg hu (mirrorDescentIter_isStrictProbVec hp₀ η g T)
  have hηinv_nn : 0 ≤ η⁻¹ := (inv_pos.mpr hη).le
  have hdiv : η⁻¹ * klDiv u p₀ = klDiv u p₀ / η := by rw [div_eq_inv_mul]
  nlinarith

/-- KL divergence from any distribution `u` to the uniform distribution `u_0 = 1 / |ι|` is bounded
above by `log |ι|` (since `D_KL(u ‖ u_0) = log |ι| - H(u)` and `H(u) ≥ 0`). -/
theorem klDiv_le_log_card_of_uniform {u : ι → ℝ} (hu : IsProbVec u) :
    klDiv u (fun _ => (Fintype.card ι : ℝ)⁻¹) ≤ Real.log (Fintype.card ι : ℝ) := by
  have hN_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hrew : klDiv u (fun _ => (Fintype.card ι : ℝ)⁻¹) =
      Real.log (Fintype.card ι : ℝ) - shannonEntropy u := by
    unfold klDiv shannonEntropy
    have hterm : ∀ i : ι,
        u i * Real.log (u i / (Fintype.card ι : ℝ)⁻¹) =
          u i * Real.log (u i) + u i * Real.log (Fintype.card ι : ℝ) := by
      intro i
      rcases eq_or_lt_of_le (hu.1 i) with h0 | hpos
      · rw [← h0]; simp
      · rw [div_inv_eq_mul, Real.log_mul hpos.ne' hN_pos.ne']
        ring
    rw [Finset.sum_congr rfl fun i _ => hterm i, Finset.sum_add_distrib, ← Finset.sum_mul, hu.2,
      one_mul]
    ring
  linarith [shannonEntropy_nonneg hu]

/-- **Optimal `O(√(T log N))` Entropic Mirror Descent / Hedge Regret Theorem:**
Starting from the uniform distribution `p₀ = 1 / |ι|` (`|ι| ≥ 2`, `T ≥ 1`, `G > 0`), the optimal
step size `η* = √(2 log |ι| / T) / G` achieves the exact worst-case regret ceiling
`∑_{t=0}^{T-1} ⟨p_t - u, g_t⟩ ≤ √(2 T log |ι|) * G`. -/
theorem mirrorDescent_uniform_regret_le_sqrt (hcard : 2 ≤ Fintype.card ι)
    {T : ℕ} (hT : 1 ≤ T) {G : ℝ} (hGpos : 0 < G)
    {u : ι → ℝ} (hu : IsProbVec u) (g : ℕ → ι → ℝ)
    (hG : ∀ t < T, ∀ i : ι, |g t i| ≤ G) :
    let p₀ : ι → ℝ := fun _ => (Fintype.card ι : ℝ)⁻¹
    let η : ℝ := Real.sqrt (2 * Real.log (Fintype.card ι : ℝ) / (T : ℝ)) / G
    ∑ t ∈ Finset.range T, ∑ i : ι, (mirrorDescentIter p₀ η g t i - u i) * g t i ≤
      Real.sqrt (2 * (T : ℝ) * Real.log (Fintype.card ι : ℝ)) * G := by
  intro p₀ η
  have hN_gt1 : (1 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast (show 1 < Fintype.card ι by omega)
  have hN_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := by linarith
  have hT_pos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr (by omega)
  have hlog_pos : 0 < Real.log (Fintype.card ι : ℝ) := Real.log_pos hN_gt1
  have hη_pos : 0 < η := div_pos (Real.sqrt_pos.mpr (div_pos (mul_pos two_pos hlog_pos) hT_pos)) hGpos
  have hp₀ : IsStrictProbVec p₀ := by
    refine ⟨fun _ => inv_pos.mpr hN_pos, ?_⟩
    simp [p₀, hN_pos.ne']
  have htel := mirrorDescent_telescoping_regret_bound hu hp₀ g (fun _ => G) hη_pos T hG
  have hkl_le : klDiv u p₀ ≤ Real.log (Fintype.card ι : ℝ) := klDiv_le_log_card_of_uniform hu
  have hsumG : ∑ _t ∈ Finset.range T, G ^ 2 = (T : ℝ) * G ^ 2 := by
    simp [Finset.sum_const, nsmul_eq_mul]
  rw [hsumG] at htel
  have h1 : klDiv u p₀ / η ≤ Real.log (Fintype.card ι : ℝ) / η :=
    div_le_div_of_nonneg_right hkl_le hη_pos.le
  have hopt_eq :
      Real.log (Fintype.card ι : ℝ) / η + (η / 2) * ((T : ℝ) * G ^ 2) =
        Real.sqrt (2 * (T : ℝ) * Real.log (Fintype.card ι : ℝ)) * G := by
    let S := Real.sqrt (2 * Real.log (Fintype.card ι : ℝ) / (T : ℝ))
    have hS_pos : 0 < S := Real.sqrt_pos.mpr (div_pos (mul_pos two_pos hlog_pos) hT_pos)
    have hS_sq : S ^ 2 = 2 * Real.log (Fintype.card ι : ℝ) / (T : ℝ) :=
      Real.sq_sqrt (div_nonneg (mul_pos two_pos hlog_pos).le hT_pos.le)
    have hST : S * (T : ℝ) = Real.sqrt (2 * (T : ℝ) * Real.log (Fintype.card ι : ℝ)) := by
      have hlhs_nn : 0 ≤ S * (T : ℝ) := mul_nonneg hS_pos.le hT_pos.le
      have hrhs_nn : 0 ≤ Real.sqrt (2 * (T : ℝ) * Real.log (Fintype.card ι : ℝ)) := Real.sqrt_nonneg _
      have hsq : (S * (T : ℝ)) ^ 2 =
          (Real.sqrt (2 * (T : ℝ) * Real.log (Fintype.card ι : ℝ))) ^ 2 := by
        rw [mul_pow, hS_sq, Real.sq_sqrt (by positivity)]
        field_simp [hT_pos.ne']
      nlinarith
    have hη_eq : η = S / G := rfl
    rw [hη_eq, ← hST]
    have hlog_eq : Real.log (Fintype.card ι : ℝ) = S ^ 2 * (T : ℝ) / 2 := by
      rw [hS_sq]
      field_simp [hT_pos.ne']
    rw [hlog_eq]
    field_simp [hS_pos.ne', hGpos.ne']
    ring
  linarith

/-- Iterated KL-regularized RLHF policy update `π_{t+1} = tiltedSoftmax π_t β r`. -/
def iteratedRLHF (q₀ : ι → ℝ) (β : ℝ) (r : ι → ℝ) : ℕ → ι → ℝ
  | 0 => q₀
  | t + 1 => KLSoftmaxDuality.tiltedSoftmax (iteratedRLHF q₀ β r t) β r

theorem iteratedRLHF_isStrictProbVec {q₀ : ι → ℝ} (hq₀ : IsStrictProbVec q₀) (β : ℝ) (r : ι → ℝ) :
    ∀ t : ℕ, IsStrictProbVec (iteratedRLHF q₀ β r t)
  | 0 => hq₀
  | t + 1 => KLSoftmaxDuality.tiltedSoftmax_isStrictProbVec (iteratedRLHF_isStrictProbVec hq₀ β r t).1 β r

/-- **Exact Closed-Form `t`-Step Iterated RLHF Policy Composition:**
Iterating KL-regularized RLHF `t` times with inverse KL penalty `β` equals a single Boltzmann tilt
with effective inverse temperature `t * β`: `π_t = tiltedSoftmax q₀ (t * β) r`. -/
theorem iteratedRLHF_closed_form {q₀ : ι → ℝ} (hq₀ : IsStrictProbVec q₀) (β : ℝ) (r : ι → ℝ) :
    ∀ t : ℕ, iteratedRLHF q₀ β r t = KLSoftmaxDuality.tiltedSoftmax q₀ ((t : ℝ) * β) r
  | 0 => by
    funext i
    unfold iteratedRLHF KLSoftmaxDuality.tiltedSoftmax KLSoftmaxDuality.tiltedPartition
    simp [hq₀.2]
  | t + 1 => by
    rw [iteratedRLHF, iteratedRLHF_closed_form hq₀ β r t]
    funext i
    unfold KLSoftmaxDuality.tiltedSoftmax KLSoftmaxDuality.tiltedPartition
    set Zt := ∑ j : ι, q₀ j * Real.exp (((t : ℝ) * β) * r j)
    have hZt : 0 < Zt := tiltedPartition_pos hq₀.1 ((t : ℝ) * β) r
    have hnum : ∀ j : ι,
        q₀ j * Real.exp (((t : ℝ) * β) * r j) / Zt * Real.exp (β * r j) =
          (q₀ j * Real.exp ((((t + 1 : ℕ) : ℝ) * β) * r j)) / Zt := by
      intro j
      rw [div_mul_eq_mul_div, mul_assoc, ← Real.exp_add]
      have hexp : ((t : ℝ) * β) * r j + β * r j = (((t + 1 : ℕ) : ℝ) * β) * r j := by
        push_cast
        ring
      rw [hexp]
    simp_rw [hnum, ← Finset.sum_div, div_div_div_cancel_right₀ hZt.ne']

/-- **Per-Step Monotone Jeffreys Reward Gain (`KLSoftmaxDuality` Bridge):**
Every step of iterated KL-regularized RLHF (`β > 0`) increases expected reward by `β⁻¹` times the
symmetrized Jeffreys divergence `D_KL(π_{t+1} ‖ π_t) + D_KL(π_t ‖ π_{t+1}) ≥ 0`, with strict
increase whenever `π_{t+1} ≠ π_t`. -/
theorem iteratedRLHF_step_jeffreys_gain {q₀ : ι → ℝ} (hq₀ : IsStrictProbVec q₀)
    {β : ℝ} (hβ : 0 < β) (r : ι → ℝ) (t : ℕ) :
    let πt := iteratedRLHF q₀ β r t
    let πnext := iteratedRLHF q₀ β r (t + 1)
    (∑ i : ι, πnext i * r i) - (∑ i : ι, πt i * r i) =
        β⁻¹ * (klDiv πnext πt + klDiv πt πnext) ∧
      (∑ i : ι, πt i * r i ≤ ∑ i : ι, πnext i * r i) ∧
      (πnext ≠ πt → ∑ i : ι, πt i * r i < ∑ i : ι, πnext i * r i) := by
  intro πt πnext
  have hπt : IsStrictProbVec πt := iteratedRLHF_isStrictProbVec hq₀ β r t
  have hπn : IsStrictProbVec πnext := iteratedRLHF_isStrictProbVec hq₀ β r (t + 1)
  have hgain := KLSoftmaxDuality.rlhf_kl_jeffreys_reward_gain hπt r hβ
  refine ⟨hgain.1, hgain.2, fun hne => ?_⟩
  have hkl1_pos : 0 < klDiv πnext πt := by
    have hnn := klDiv_nonneg hπn.toProbVec hπt
    exact lt_of_le_of_ne hnn (fun h0 => hne ((klDiv_eq_zero_iff hπn.toProbVec hπt).mp h0.symm))
  have hkl2_nn : 0 ≤ klDiv πt πnext := klDiv_nonneg hπt.toProbVec hπn
  have hβinv : 0 < β⁻¹ := inv_pos.mpr hβ
  have hpos : 0 < β⁻¹ * (klDiv πnext πt + klDiv πt πnext) := mul_pos hβinv (by linarith)
  have hEq : (∑ i : ι, πnext i * r i) - (∑ i : ι, πt i * r i) =
      β⁻¹ * (klDiv πnext πt + klDiv πt πnext) := hgain.1
  linarith

/-- **Total `T`-Step Telescoping Jeffreys Reward Gain:**
Total expected reward improvement over `T` steps equals `β⁻¹` times the sum of all per-step
Jeffreys divergences. -/
theorem iteratedRLHF_total_jeffreys_gain {q₀ : ι → ℝ} (hq₀ : IsStrictProbVec q₀)
    {β : ℝ} (hβ : 0 < β) (r : ι → ℝ) (T : ℕ) :
    (∑ i : ι, iteratedRLHF q₀ β r T i * r i) - (∑ i : ι, q₀ i * r i) =
      β⁻¹ * ∑ t ∈ Finset.range T,
        (klDiv (iteratedRLHF q₀ β r (t + 1)) (iteratedRLHF q₀ β r t) +
          klDiv (iteratedRLHF q₀ β r t) (iteratedRLHF q₀ β r (t + 1))) := by
  induction T with
  | zero => simp [iteratedRLHF]
  | succ k ih =>
    rw [Finset.sum_range_succ, mul_add, ← ih]
    have hstep := (iteratedRLHF_step_jeffreys_gain hq₀ hβ r k).1
    linarith

/-- **Prior-Invariant Birkhoff–Dobrushin–Hodge Contraction for Prompt-Conditioned Tilted RLHF
(`DobrushinHodgeRankCollapse` Bridge):**
For ANY strictly positive shared reference policy `q₀ : ι → ℝ` and ANY prompt-response reward table
`r : Q → ι → ℝ` (`β ≥ 0`), the log-prior `log q₀` is a pure column shift that cancels identically in
`hodgeOscillation`, yielding `τ(x ↦ tiltedSoftmax q₀ β (r x)) ≤ tanh(β Ω(r) / 4)`. -/
theorem tiltedSoftmax_row_dobrushin_le_tanh_hodge {Q : Type*} [Fintype Q] [Nonempty Q]
    {q₀ : ι → ℝ} (hq₀ : ∀ j : ι, 0 < q₀ j) {β : ℝ} (hβ : 0 ≤ β) (r : Q → ι → ℝ) :
    dobrushinCoeff (fun x : Q => KLSoftmaxDuality.tiltedSoftmax q₀ β (r x)) ≤
      Real.tanh (β * hodgeOscillation r / 4) := by
  let L : Q → ι → ℝ := fun x j => β * r x j + Real.log (q₀ j)
  have hmat : (fun x : Q => KLSoftmaxDuality.tiltedSoftmax q₀ β (r x)) =
      SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling.rowSoftmaxTemp 1 L := by
    funext x j
    unfold KLSoftmaxDuality.tiltedSoftmax KLSoftmaxDuality.tiltedPartition
      SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling.rowSoftmaxTemp AlgebraicInference.Foundations.LogSumExpAndMass.softmax
    have hexp : ∀ k : ι, Real.exp (1 * L x k) = q₀ k * Real.exp (β * r x k) := by
      intro k
      simp only [L, one_mul, Real.exp_add, Real.exp_log (hq₀ k)]
      ring
    simp_rw [hexp]
  have hosc_eq : hodgeOscillation L = β * hodgeOscillation r := by
    have hshift : hodgeOscillation L = hodgeOscillation (fun x j => β * r x j) := by
      have hL : L = fun x j => (β * r x j) + 0 + Real.log (q₀ j) := by
        funext x j; simp [L]
      rw [hL]
      exact hodgeOscillation_shift_invariant (fun x j => β * r x j) (fun _ => 0)
        (fun j => Real.log (q₀ j))
    rw [hshift]
    apply le_antisymm
    · unfold hodgeOscillation
      rw [Finset.sup'_le_iff]
      intro t _
      have hfc : AttentionIntrinsicGauge.fourCorner (fun x j => β * r x j) t.1.1 t.1.2 t.2.1 t.2.2 =
          β * AttentionIntrinsicGauge.fourCorner r t.1.1 t.1.2 t.2.1 t.2.2 := by
        unfold AttentionIntrinsicGauge.fourCorner; ring
      rw [hfc]
      exact mul_le_mul_of_nonneg_left
        (fourCorner_le_hodgeOscillation r t.1.1 t.1.2 t.2.1 t.2.2) hβ
    · obtain ⟨t, ht, hteq⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty :
        (Finset.univ : Finset ((Q × Q) × (ι × ι))).Nonempty)
        (fun t : (Q × Q) × (ι × ι) =>
          AttentionIntrinsicGauge.fourCorner r t.1.1 t.1.2 t.2.1 t.2.2)
      have hfc : AttentionIntrinsicGauge.fourCorner (fun x j => β * r x j) t.1.1 t.1.2 t.2.1 t.2.2 =
          β * AttentionIntrinsicGauge.fourCorner r t.1.1 t.1.2 t.2.1 t.2.2 := by
        unfold AttentionIntrinsicGauge.fourCorner; ring
      calc β * hodgeOscillation r
          = β * AttentionIntrinsicGauge.fourCorner r t.1.1 t.1.2 t.2.1 t.2.2 := by rw [← hteq]; rfl
        _ = AttentionIntrinsicGauge.fourCorner (fun x j => β * r x j) t.1.1 t.1.2 t.2.1 t.2.2 :=
            hfc.symm
        _ ≤ hodgeOscillation (fun x j => β * r x j) :=
            fourCorner_le_hodgeOscillation _ t.1.1 t.1.2 t.2.1 t.2.2
  rw [hmat]
  have hbd := (dobrushin_rowSoftmaxTemp_le_tanh_hodge 1 zero_le_one L).1
  rwa [one_mul, hosc_eq] at hbd

/-- `t`-step iterated RLHF inherits the exact Hodge contraction ceiling
`τ(x ↦ π_t(x)) ≤ tanh(t β Ω(r) / 4)`. -/
theorem iteratedRLHF_row_dobrushin_le_tanh_hodge {Q : Type*} [Fintype Q] [Nonempty Q]
    {q₀ : ι → ℝ} (hq₀ : IsStrictProbVec q₀) {β : ℝ} (hβ : 0 ≤ β) (r : Q → ι → ℝ) (t : ℕ) :
    dobrushinCoeff (fun x : Q => iteratedRLHF q₀ β (r x) t) ≤
      Real.tanh (((t : ℝ) * β) * hodgeOscillation r / 4) := by
  have hfun : (fun x : Q => iteratedRLHF q₀ β (r x) t) =
      fun x : Q => KLSoftmaxDuality.tiltedSoftmax q₀ ((t : ℝ) * β) (r x) := by
    funext x
    exact iteratedRLHF_closed_form hq₀ β (r x) t
  rw [hfun]
  exact tiltedSoftmax_row_dobrushin_le_tanh_hodge hq₀.1
    (mul_nonneg (Nat.cast_nonneg t) hβ) r

end RegretAndIteratedRLHF

end

end SequenceOptim.Training.MirrorDescentNaturalGradientGeometry
