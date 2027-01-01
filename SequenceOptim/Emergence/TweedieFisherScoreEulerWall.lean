import Mathlib
import SequenceOptim.Emergence.DiffusionScoreSDEGeometry
import SequenceOptim.Training.MirrorDescentNaturalGradientGeometry
import EconomicNetworks.Hodge.SinkhornOptimalTransportGeometry

/-!
# Tweedie–Fisher Covariance, Sinkhorn Quadratic Barycenter & Score-Euler Fold Wall

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) cross-pillar synthesis bridging:
- `SequenceOptim.Emergence.DiffusionScoreSDEGeometry` (`posteriorWeights`, `posteriorMean`,
  `mixtureScore`, `eulerStep`),
- `SequenceOptim.Training.MirrorDescentNaturalGradientGeometry` (`fisherBilinear`, `fisherQuadForm`),
- `SequenceOptim.Attention.AttentionSoftmaxPolytopeGeometry` (`softmaxVec`, `softmaxJacobian`,
  `hasDerivAt_softmaxVec_path`), and
- `EconomicNetworks.Hodge.SinkhornOptimalTransportGeometry` (`gibbsPlan`, `rowNormalize`).

## Main Results (Zero Bundled Conjunctions)

1. **Sinkhorn Quadratic Barycenter = Tweedie Softmax Posterior (`Section 1`):**
   - `sinkhorn_quadratic_rowNormalize_eq_posteriorWeights`: for ANY positive row scaling `u > 0`,
     positive prior `π > 0`, and `σ ≠ 0`, row-normalizing the quadratic-cost entropic OT Gibbs plan
     `C_{ij} = ‖x_i - c_j‖² / 2` at temperature `ε = σ²` yields `posteriorWeights c π σ (x i)`
     identically (independent of `u`);
   - `sinkhorn_quadratic_barycenter_eq_posteriorMean`: its barycenter equals `posteriorMean`.
2. **Tweedie–Fisher Directional Derivative, Comonotonicity & Lipschitz Laws (`Section 2`):**
   - `posteriorWeights_add_smul_eq_softmax_linear`: shift-gauge cancellation linearizes the
     posterior softmax logits along every ray `x + t • v`;
   - `tweedie_posteriorMean_hasDerivAt_fisher`: genuine directional derivative
     `d/dt|_{t=0} ⟨u, posteriorMean c π σ (x + t • v)⟩ = (1/σ²) * fisherBilinear w ⟨u, c⟩ ⟨v, c⟩`;
   - `tweedie_posteriorMean_monotone`: global monotonicity `0 ≤ ⟨x - y, μ(x) - μ(y)⟩`;
   - `tweedie_posteriorMean_comonotone_upper`: Popoviciu upper bound
     `⟨x - y, μ(x) - μ(y)⟩ ≤ (Δ_c² / (4 σ²)) ‖x - y‖²`;
   - `tweedie_posteriorMean_lipschitz`: denoiser Lipschitz ceiling
     `‖μ(x) - μ(y)‖ ≤ (Δ_c² / (4 σ²)) ‖x - y‖`;
   - `tweedie_mixtureScore_lipschitz`: discharges the unverified score Lipschitz premise in
     `DiffusionScoreSDEGeometry` with sharp polarization constant
     `max 1 (Δ_c² / (4 σ²) - 1) / σ²`.
3. **Two-Sided Score-Euler Bijectivity via Richardson Contraction (`Section 3`):**
   - `stronglyMonotone_lipschitz_lower_bound` & `stronglyMonotone_lipschitz_bijective`:
     Zarantonello / Richardson contraction `T_γ(x) = x - (m / M²) • (F(x) - y)` yields global
     bijectivity on arbitrary Hilbert spaces `[CompleteSpace E]` for any `m`-strongly monotone,
     `M`-Lipschitz operator (`0 < m ≤ M`);
   - `tweedie_forward_euler_lower_bilipschitz` & `tweedie_forward_euler_bijective`:
     forward Score-Euler `eulerStep (mixtureScore c π σ) η` is globally bijective with lower
     expansion `(1 - η / σ²) ‖x - y‖` for ALL `0 ≤ η < σ²` (regardless of how large `Δ_c` is);
   - `tweedie_reverse_euler_lower_bilipschitz`, `tweedie_reverse_euler_bijective_unconditional`,
     and `tweedie_reverse_euler_bijective_bounded`: reverse Score-Euler `eulerStep s (-τ)` is
     **unconditionally bijective** for all `τ ≥ 0` whenever `Δ_c ≤ 2 σ`, and **globally bijective**
     for `0 ≤ τ < 4 σ⁴ / (Δ_c² - 4 σ²)` whenever `2 σ < Δ_c`.
4. **Sharp 2-Mode Symmetric Fold Wall at `σ_crit = Δ_c / 2` (`Section 4`):**
   - `symmetricTwoMode_posteriorMean_eq_tanh`, `symmetricTwoMode_posteriorMean_hasDerivAt_zero`,
     `symmetricTwoMode_reverse_euler_zero_fixed`,
     `symmetricTwoMode_reverse_euler_fold_wall_witness`, and
     `symmetricTwoMode_reverse_euler_not_injective`: for `c₂ = ![-(a • e), a • e]`, `π₂ = ![1/2, 1/2]`
     (`‖e‖ = 1`, `σ < a`), the denoiser slope at `0` attains the Popoviciu ceiling `(a / σ)²`, and
     for EVERY `τ > 4 σ⁴ / ((2a)² - 4σ²)` there exists `t_pos > 0` such that `t_pos • e`,
     `-(t_pos • e)`, and `0` all map to `0` under `eulerStep (mixtureScore c₂ π₂ σ) (-τ)`.

## Prior-Art Attribution & Honest Positioning
- **Tweedie's Formula & Posterior Covariance Hessian:** Robbins (1956), Efron (2011), and score
  Jacobian identities in Gaussian mixture diffusion (`∇² log p_σ(x) = σ⁻⁴ Cov(x₀ | x) - σ⁻² I`).
- **Strongly Monotone Operator Surjectivity:** Zarantonello (1960) / Browder–Minty theorem via
  explicit Hilbert-space Richardson contraction.
- **Entropic OT Barycenters & Sinkhorn Scaling:** Cuturi (2013), Peyré & Cuturi (2019).
- **ATLAS Lean 4 Contribution:** First `0 sorry` Lean 4 cross-pillar bridge uniting Sinkhorn
  quadratic row-normalization, softmax Fisher directional calculus, Popoviciu comonotonicity,
  sharp two-sided Score-Euler bijectivity across the `σ_crit = Δ_c / 2` phase boundary, and an
  explicit 3-to-1 reverse-Euler fold witness on arbitrary Hilbert spaces.

Extent: pure `NO DATA` / `law` (arbitrary real inner-product / Hilbert spaces `E`, arbitrary finite
mixtures `Fin K`, arbitrary noise scales `σ > 0`, and symbolic step sizes `η, τ`; zero stored
weights or empirical fixtures).
-/

namespace SequenceOptim.Emergence.TweedieFisherScoreEulerWall

set_option autoImplicit false

open scoped BigOperators
open Finset Filter Topology
open SequenceOptim.Emergence.DiffusionScoreSDEGeometry
open SequenceOptim.Training.MirrorDescentNaturalGradientGeometry
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open EconomicNetworks.Hodge.SinkhornOptimalTransportGeometry
open VerificationKernel.Mechanics.Recovered.SoftmaxRemainder

noncomputable section

/-! ## Section 1: Sinkhorn Quadratic Barycenter = Tweedie Softmax Posterior -/

section SinkhornTweedieBridge

/-- **Sinkhorn Quadratic Row-Normalization = Tweedie Bayes Posterior Weights:**
For ANY positive row scaling `u > 0`, positive prior `π > 0`, and `σ ≠ 0`, row-normalizing the
quadratic-cost entropic OT Gibbs plan `C_{ij} = ‖x_i - c_j‖² / 2` at temperature `ε = σ²` yields
`posteriorWeights c π σ (x i)` identically — completely independent of the row potential `u`. -/
theorem sinkhorn_quadratic_rowNormalize_eq_posteriorWeights
    {I E : Type*} [NormedAddCommGroup E] {K : ℕ} [NeZero K]
    (x : I → E) (c : Fin K → E) (u : I → ℝ) (π : Fin K → ℝ) {σ : ℝ}
    (hu : ∀ i, 0 < u i) (hπ : ∀ j, 0 < π j) (hσ : σ ≠ 0) (i : I) :
    rowNormalize (gibbsPlan (fun i' j => ‖x i' - c j‖ ^ 2 / 2) (σ ^ 2) u π) (fun _ => 1) i =
      posteriorWeights c π σ (x i) := by
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 hσ
  funext j
  unfold rowNormalize rowSum gibbsPlan posteriorWeights softmaxVec gaussianMixtureLogit
  have hexp_eq : ∀ k : Fin K,
      Real.exp (-(‖x i - c k‖ ^ 2 / 2) / σ ^ 2) * π k =
        Real.exp (-(‖x i - c k‖ ^ 2 / (2 * σ ^ 2)) + Real.log (π k)) := by
    intro k
    rw [Real.exp_add, Real.exp_log (hπ k)]
    congr 2
    field_simp [hσ2]
  have hsum_eq :
      (∑ k : Fin K, u i * Real.exp (-(‖x i - c k‖ ^ 2 / 2) / σ ^ 2) * π k) =
        u i * ∑ k : Fin K, Real.exp (-(‖x i - c k‖ ^ 2 / (2 * σ ^ 2)) + Real.log (π k)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [mul_assoc, hexp_eq k]
  have hZ_pos :
      0 < ∑ k : Fin K, Real.exp (-(‖x i - c k‖ ^ 2 / (2 * σ ^ 2)) + Real.log (π k)) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) Finset.univ_nonempty
  have hnum : u i * Real.exp (-(‖x i - c j‖ ^ 2 / 2) / σ ^ 2) * π j =
      u i * Real.exp (-(‖x i - c j‖ ^ 2 / (2 * σ ^ 2)) + Real.log (π j)) := by
    rw [mul_assoc, hexp_eq j]
  dsimp only
  rw [hsum_eq, hnum]
  field_simp [(hu i).ne', hZ_pos.ne']

/-- **Sinkhorn Quadratic Entropic Barycenter = Tweedie Posterior Mean:**
Averaging the support prototypes `c_j` against the row-normalized quadratic Gibbs plan equals
`posteriorMean c π σ (x i)` identically. -/
theorem sinkhorn_quadratic_barycenter_eq_posteriorMean
    {I E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {K : ℕ} [NeZero K]
    (x : I → E) (c : Fin K → E) (u : I → ℝ) (π : Fin K → ℝ) {σ : ℝ}
    (hu : ∀ i, 0 < u i) (hπ : ∀ j, 0 < π j) (hσ : σ ≠ 0) (i : I) :
    ∑ j : Fin K,
      rowNormalize (gibbsPlan (fun i' j => ‖x i' - c j‖ ^ 2 / 2) (σ ^ 2) u π) (fun _ => 1) i j •
        c j =
      posteriorMean c π σ (x i) := by
  rw [sinkhorn_quadratic_rowNormalize_eq_posteriorWeights x c u π hu hπ hσ i]
  rfl

end SinkhornTweedieBridge

/-! ## Section 2: Tweedie–Fisher Directional Derivative, Comonotonicity & Lipschitz Laws -/

section TweedieFisherCalculus

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Ray-Linearization of Tweedie Softmax Posterior Weights:**
Along any ray `x + t • v`, the quadratic `‖x + t v‖²` term in `gaussianMixtureLogit` is
prototype-independent and cancels via `softmaxVec_shift`, leaving an exact linear logit path
with slope `(1 / σ²) * ⟨v, c_i⟩`. Holds for ANY `π : Fin K → ℝ` (no positivity needed). -/
theorem posteriorWeights_add_smul_eq_softmax_linear {K : ℕ} (c : Fin K → E) (π : Fin K → ℝ)
    {σ : ℝ} (hσ : σ ≠ 0) (x v : E) (t : ℝ) :
    posteriorWeights c π σ (x + t • v) =
      softmaxVec (fun i : Fin K =>
        gaussianMixtureLogit c π σ x i + t * ((1 / σ ^ 2) * inner ℝ v (c i))) := by
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 hσ
  unfold posteriorWeights
  let shift : ℝ := (2 * t * inner ℝ x v + t ^ 2 * ‖v‖ ^ 2) / (2 * σ ^ 2)
  have hlogit :
      (fun i : Fin K => gaussianMixtureLogit c π σ x i + t * ((1 / σ ^ 2) * inner ℝ v (c i))) =
        (fun i : Fin K => gaussianMixtureLogit c π σ (x + t • v) i + shift) := by
    funext i
    unfold gaussianMixtureLogit
    have hsplit : (x + t • v) - c i = (x - c i) + t • v := by abel
    rw [hsplit, norm_add_sq_real, real_inner_smul_right, inner_sub_left, norm_smul,
      Real.norm_eq_abs, mul_pow, sq_abs, real_inner_comm (c i) v]
    dsimp only [shift]
    field_simp [hσ2]
    ring
  rw [hlogit, softmaxVec_shift]

private lemma softmaxJacobian_const_mul {ι : Type*} [Fintype ι] (p v : ι → ℝ) (α : ℝ) (i : ι) :
    softmaxJacobian p (fun j => α * v j) i = α * softmaxJacobian p v i := by
  have h : (fun j => α * v j) = α • v := rfl
  rw [h, map_smul, Pi.smul_apply, smul_eq_mul]

/-- Directional derivative of `t ↦ ⟨u, posteriorMean c π σ (x + t • v)⟩` at ANY point `t₀ : ℝ`. -/
theorem tweedie_posteriorMean_hasDerivAt_fisher_at {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ : ℝ} (hσ : 0 < σ) (x u v : E) (t₀ : ℝ) :
    HasDerivAt (fun t : ℝ => inner ℝ u (posteriorMean c π σ (x + t • v)))
      ((1 / σ ^ 2) * fisherBilinear (posteriorWeights c π σ (x + t₀ • v))
        (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i))) t₀ := by
  let z : Fin K → ℝ := gaussianMixtureLogit c π σ x
  let d : Fin K → ℝ := fun i => (1 / σ ^ 2) * inner ℝ v (c i)
  have hfun : (fun t : ℝ => inner ℝ u (posteriorMean c π σ (x + t • v))) =
      fun t : ℝ => ∑ i : Fin K, inner ℝ u (c i) * softmaxVec (fun j => z j + t * d j) i := by
    funext t
    unfold posteriorMean
    rw [inner_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [real_inner_smul_right, posteriorWeights_add_smul_eq_softmax_linear c π hσ.ne' x v t,
      mul_comm]
  rw [hfun]
  have hderiv :
      HasDerivAt (fun t : ℝ => ∑ i : Fin K, inner ℝ u (c i) * softmaxVec (fun j => z j + t * d j) i)
        (∑ i : Fin K, inner ℝ u (c i) *
          softmaxJacobian (softmaxVec (fun j => z j + t₀ * d j)) d i) t₀ :=
    HasDerivAt.fun_sum fun i _ =>
      (hasDerivAt_softmaxVec_path z d i t₀).const_mul (inner ℝ u (c i))
  refine hderiv.congr_deriv ?_
  have hw_eq : softmaxVec (fun j => z j + t₀ * d j) = posteriorWeights c π σ (x + t₀ • v) :=
    (posteriorWeights_add_smul_eq_softmax_linear c π hσ.ne' x v t₀).symm
  rw [hw_eq]
  have hsum1 : ∑ i : Fin K, posteriorWeights c π σ (x + t₀ • v) i = 1 :=
    (softmaxVec_isProbVec _).2
  calc
    ∑ i : Fin K, inner ℝ u (c i) *
        softmaxJacobian (posteriorWeights c π σ (x + t₀ • v)) d i
        = ∑ i : Fin K, inner ℝ u (c i) *
            ((1 / σ ^ 2) * softmaxJacobian (posteriorWeights c π σ (x + t₀ • v))
              (fun j => inner ℝ v (c j)) i) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [softmaxJacobian_const_mul]
    _ = (1 / σ ^ 2) * ∑ i : Fin K, inner ℝ u (c i) *
          softmaxJacobian (posteriorWeights c π σ (x + t₀ • v))
            (fun j => inner ℝ v (c j)) i := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => by ring
    _ = (1 / σ ^ 2) * fisherBilinear (posteriorWeights c π σ (x + t₀ • v))
          (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i)) := by
          rw [(fisherBilinear_eq_softmaxJacobian hsum1
            (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i))).1]

/-- **Exact Tweedie–Fisher Directional Derivative Identity (`MirrorDescentNaturalGradientGeometry`
Bridge):**
For ANY mixture prototypes `c : Fin K → E`, arbitrary weights `π : Fin K → ℝ`, `σ > 0`, and
`x, u, v : E`:
`d/dt|_{t=0} ⟨u, posteriorMean c π σ (x + t • v)⟩ = (1/σ²) * fisherBilinear w(x) ⟨u, c⟩ ⟨v, c⟩`. -/
theorem tweedie_posteriorMean_hasDerivAt_fisher {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ : ℝ} (hσ : 0 < σ) (x u v : E) :
    HasDerivAt (fun t : ℝ => inner ℝ u (posteriorMean c π σ (x + t • v)))
      ((1 / σ ^ 2) * fisherBilinear (posteriorWeights c π σ x)
        (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i))) 0 := by
  simpa only [zero_smul, add_zero] using tweedie_posteriorMean_hasDerivAt_fisher_at c π hσ x u v 0

private lemma fisherQuadForm_inner_le_popoviciu {K : ℕ} [NeZero K]
    {p : Fin K → ℝ} (hp : IsProbVec p) (c : Fin K → E) {Δ_c : ℝ}
    (hdiam : ∀ i j : Fin K, ‖c i - c j‖ ≤ Δ_c) (v : E) :
    fisherQuadForm p (fun i => inner ℝ v (c i)) ≤ (Δ_c ^ 2 / 4) * ‖v‖ ^ 2 := by
  obtain ⟨i_min, _, hi_min⟩ :=
    Finset.exists_min_image Finset.univ (fun i : Fin K => inner ℝ v (c i)) Finset.univ_nonempty
  obtain ⟨i_max, _, hi_max⟩ :=
    Finset.exists_max_image Finset.univ (fun i : Fin K => inner ℝ v (c i)) Finset.univ_nonempty
  have hpop := fisherQuadForm_popoviciu_le hp (fun i => inner ℝ v (c i))
    (m := inner ℝ v (c i_min)) (M := inner ℝ v (c i_max))
    (fun i => hi_min i (Finset.mem_univ i))
    (fun i => hi_max i (Finset.mem_univ i))
  have hspan_nn : 0 ≤ inner ℝ v (c i_max) - inner ℝ v (c i_min) :=
    sub_nonneg.mpr (hi_min i_max (Finset.mem_univ i_max))
  have hspan_le : inner ℝ v (c i_max) - inner ℝ v (c i_min) ≤ Δ_c * ‖v‖ := by
    rw [← inner_sub_right]
    calc
      inner ℝ v (c i_max - c i_min) ≤ ‖v‖ * ‖c i_max - c i_min‖ := real_inner_le_norm _ _
      _ ≤ ‖v‖ * Δ_c := mul_le_mul_of_nonneg_left (hdiam i_max i_min) (norm_nonneg v)
      _ = Δ_c * ‖v‖ := mul_comm _ _
  have hsq_le : (inner ℝ v (c i_max) - inner ℝ v (c i_min)) ^ 2 ≤ (Δ_c * ‖v‖) ^ 2 :=
    pow_le_pow_left₀ hspan_nn hspan_le 2
  calc
    fisherQuadForm p (fun i => inner ℝ v (c i))
        ≤ (1 / 4 : ℝ) * (inner ℝ v (c i_max) - inner ℝ v (c i_min)) ^ 2 := hpop
    _ ≤ (1 / 4 : ℝ) * (Δ_c * ‖v‖) ^ 2 := by linarith
    _ = (Δ_c ^ 2 / 4) * ‖v‖ ^ 2 := by ring

private lemma fisherBilinear_sq_le_quad {ι : Type*} [Fintype ι]
    {p : ι → ℝ} (hp : IsProbVec p) (a b : ι → ℝ) :
    (fisherBilinear p a b) ^ 2 ≤ fisherQuadForm p a * fisherQuadForm p b := by
  have hrew : fisherBilinear p a b =
      ∑ i : ι, (Real.sqrt (p i) * softmaxScore p a i) *
        (Real.sqrt (p i) * softmaxScore p b i) := by
    unfold fisherBilinear
    refine Finset.sum_congr rfl fun i _ => ?_
    have hsq : Real.sqrt (p i) * Real.sqrt (p i) = p i := Real.mul_self_sqrt (hp.1 i)
    calc
      p i * softmaxScore p a i * softmaxScore p b i
          = (Real.sqrt (p i) * Real.sqrt (p i)) * softmaxScore p a i * softmaxScore p b i := by
            rw [hsq]
      _ = (Real.sqrt (p i) * softmaxScore p a i) * (Real.sqrt (p i) * softmaxScore p b i) := by
            ring
  have hqa : ∑ i : ι, (Real.sqrt (p i) * softmaxScore p a i) ^ 2 = fisherQuadForm p a := by
    unfold fisherQuadForm
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [mul_pow, Real.sq_sqrt (hp.1 i)]
  have hqb : ∑ i : ι, (Real.sqrt (p i) * softmaxScore p b i) ^ 2 = fisherQuadForm p b := by
    unfold fisherQuadForm
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [mul_pow, Real.sq_sqrt (hp.1 i)]
  rw [hrew, ← hqa, ← hqb]
  exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ _ _

private lemma fisherBilinear_inner_le_popoviciu {K : ℕ} [NeZero K]
    {p : Fin K → ℝ} (hp : IsProbVec p) (c : Fin K → E) {Δ_c : ℝ}
    (hdiam : ∀ i j : Fin K, ‖c i - c j‖ ≤ Δ_c) (u v : E) :
    fisherBilinear p (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i)) ≤
      (Δ_c ^ 2 / 4) * ‖u‖ * ‖v‖ := by
  have hcs := fisherBilinear_sq_le_quad hp (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i))
  have hqu := fisherQuadForm_inner_le_popoviciu hp c hdiam u
  have hqv := fisherQuadForm_inner_le_popoviciu hp c hdiam v
  have hqu_nn : 0 ≤ fisherQuadForm p (fun i => inner ℝ u (c i)) := fisherQuadForm_psd hp _
  have hqv_nn : 0 ≤ fisherQuadForm p (fun i => inner ℝ v (c i)) := fisherQuadForm_psd hp _
  have hrhs_nn : 0 ≤ (Δ_c ^ 2 / 4) * ‖u‖ * ‖v‖ := by positivity
  have hprod : fisherQuadForm p (fun i => inner ℝ u (c i)) *
      fisherQuadForm p (fun i => inner ℝ v (c i)) ≤
      ((Δ_c ^ 2 / 4) * ‖u‖ * ‖v‖) ^ 2 := by
    calc
      fisherQuadForm p (fun i => inner ℝ u (c i)) *
          fisherQuadForm p (fun i => inner ℝ v (c i))
          ≤ ((Δ_c ^ 2 / 4) * ‖u‖ ^ 2) * ((Δ_c ^ 2 / 4) * ‖v‖ ^ 2) :=
            mul_le_mul hqu hqv hqv_nn (by positivity)
      _ = ((Δ_c ^ 2 / 4) * ‖u‖ * ‖v‖) ^ 2 := by ring
  have hsq : (fisherBilinear p (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i))) ^ 2 ≤
      ((Δ_c ^ 2 / 4) * ‖u‖ * ‖v‖) ^ 2 := hcs.trans hprod
  nlinarith [sq_nonneg ((Δ_c ^ 2 / 4) * ‖u‖ * ‖v‖ -
    fisherBilinear p (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i)))]

/-- **Global Monotonicity of Tweedie's Posterior Mean Denoiser:**
For EVERY `x, y : E` and `σ > 0`, `0 ≤ ⟨x - y, posteriorMean c π σ x - posteriorMean c π σ y⟩`. -/
theorem tweedie_posteriorMean_monotone {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ : ℝ} (hσ : 0 < σ) (x y : E) :
    0 ≤ inner ℝ (x - y) (posteriorMean c π σ x - posteriorMean c π σ y) := by
  let v : E := x - y
  let f : ℝ → ℝ := fun t => inner ℝ v (posteriorMean c π σ (y + t • v))
  let f' : ℝ → ℝ := fun t =>
    (1 / σ ^ 2) * fisherBilinear (posteriorWeights c π σ (y + t • v))
      (fun i => inner ℝ v (c i)) (fun i => inner ℝ v (c i))
  have hderiv : ∀ t : ℝ, HasDerivAt f (f' t) t := fun t =>
    tweedie_posteriorMean_hasDerivAt_fisher_at c π hσ y v v t
  obtain ⟨ξ, _, hξ⟩ := exists_hasDerivAt_eq_slope f f' zero_lt_one
    (fun t _ => (hderiv t).continuousAt.continuousWithinAt)
    (fun t _ => hderiv t)
  have hgap : f 1 - f 0 = inner ℝ (x - y) (posteriorMean c π σ x - posteriorMean c π σ y) := by
    dsimp only [f, v]
    rw [one_smul, zero_smul, add_zero, add_sub_cancel, ← inner_sub_right]
  have hslope : inner ℝ (x - y) (posteriorMean c π σ x - posteriorMean c π σ y) = f' ξ := by
    simpa [hgap] using hξ.symm
  rw [hslope]
  have hquad : fisherBilinear (posteriorWeights c π σ (y + ξ • v))
      (fun i => inner ℝ v (c i)) (fun i => inner ℝ v (c i)) =
      fisherQuadForm (posteriorWeights c π σ (y + ξ • v)) (fun i => inner ℝ v (c i)) := by
    unfold fisherBilinear fisherQuadForm
    refine Finset.sum_congr rfl fun i _ => by ring
  dsimp only [f']
  rw [hquad]
  exact mul_nonneg (div_nonneg zero_le_one (sq_nonneg σ))
    (fisherQuadForm_psd (softmaxVec_isProbVec _) _)

/-- **Popoviciu Comonotonicity Upper Bound for Tweedie's Posterior Mean Denoiser:**
Whenever all mixture prototypes lie within diameter `Δ_c` (`‖c_i - c_j‖ ≤ Δ_c`),
`⟨x - y, posteriorMean c π σ x - posteriorMean c π σ y⟩ ≤ (Δ_c² / (4 σ²)) * ‖x - y‖²`. -/
theorem tweedie_posteriorMean_comonotone_upper {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ Δ_c : ℝ} (hσ : 0 < σ) (_hΔ0 : 0 ≤ Δ_c)
    (hdiam : ∀ i j : Fin K, ‖c i - c j‖ ≤ Δ_c) (x y : E) :
    inner ℝ (x - y) (posteriorMean c π σ x - posteriorMean c π σ y) ≤
      (Δ_c ^ 2 / (4 * σ ^ 2)) * ‖x - y‖ ^ 2 := by
  let v : E := x - y
  let f : ℝ → ℝ := fun t => inner ℝ v (posteriorMean c π σ (y + t • v))
  let f' : ℝ → ℝ := fun t =>
    (1 / σ ^ 2) * fisherBilinear (posteriorWeights c π σ (y + t • v))
      (fun i => inner ℝ v (c i)) (fun i => inner ℝ v (c i))
  have hderiv : ∀ t : ℝ, HasDerivAt f (f' t) t := fun t =>
    tweedie_posteriorMean_hasDerivAt_fisher_at c π hσ y v v t
  obtain ⟨ξ, _, hξ⟩ := exists_hasDerivAt_eq_slope f f' zero_lt_one
    (fun t _ => (hderiv t).continuousAt.continuousWithinAt)
    (fun t _ => hderiv t)
  have hgap : f 1 - f 0 = inner ℝ (x - y) (posteriorMean c π σ x - posteriorMean c π σ y) := by
    dsimp only [f, v]
    rw [one_smul, zero_smul, add_zero, add_sub_cancel, ← inner_sub_right]
  have hslope : inner ℝ (x - y) (posteriorMean c π σ x - posteriorMean c π σ y) = f' ξ := by
    simpa [hgap] using hξ.symm
  rw [hslope]
  have hquad : fisherBilinear (posteriorWeights c π σ (y + ξ • v))
      (fun i => inner ℝ v (c i)) (fun i => inner ℝ v (c i)) =
      fisherQuadForm (posteriorWeights c π σ (y + ξ • v)) (fun i => inner ℝ v (c i)) := by
    unfold fisherBilinear fisherQuadForm
    refine Finset.sum_congr rfl fun i _ => by ring
  dsimp only [f']
  rw [hquad]
  have hpop := fisherQuadForm_inner_le_popoviciu
    (softmaxVec_isProbVec (gaussianMixtureLogit c π σ (y + ξ • v))) c hdiam v
  have hmul := mul_le_mul_of_nonneg_left hpop (div_nonneg zero_le_one (sq_nonneg σ))
  calc
    (1 / σ ^ 2) * fisherQuadForm (posteriorWeights c π σ (y + ξ • v)) (fun i => inner ℝ v (c i))
        ≤ (1 / σ ^ 2) * ((Δ_c ^ 2 / 4) * ‖v‖ ^ 2) := hmul
    _ = (Δ_c ^ 2 / (4 * σ ^ 2)) * ‖x - y‖ ^ 2 := by dsimp only [v]; ring

/-- **Global Lipschitz Ceiling for Tweedie's Posterior Mean Denoiser:**
`‖posteriorMean c π σ x - posteriorMean c π σ y‖ ≤ (Δ_c² / (4 σ²)) * ‖x - y‖` on arbitrary real
inner-product spaces `E`. -/
theorem tweedie_posteriorMean_lipschitz {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ Δ_c : ℝ} (hσ : 0 < σ) (hΔ0 : 0 ≤ Δ_c)
    (hdiam : ∀ i j : Fin K, ‖c i - c j‖ ≤ Δ_c) (x y : E) :
    ‖posteriorMean c π σ x - posteriorMean c π σ y‖ ≤ (Δ_c ^ 2 / (4 * σ ^ 2)) * ‖x - y‖ := by
  let u : E := posteriorMean c π σ x - posteriorMean c π σ y
  let v : E := x - y
  by_cases hu : u = 0
  · change ‖u‖ ≤ (Δ_c ^ 2 / (4 * σ ^ 2)) * ‖v‖
    rw [hu, norm_zero]
    positivity
  · have hu_pos : 0 < ‖u‖ := norm_pos_iff.mpr hu
    let f : ℝ → ℝ := fun t => inner ℝ u (posteriorMean c π σ (y + t • v))
    let f' : ℝ → ℝ := fun t =>
      (1 / σ ^ 2) * fisherBilinear (posteriorWeights c π σ (y + t • v))
        (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i))
    have hderiv : ∀ t : ℝ, HasDerivAt f (f' t) t := fun t =>
      tweedie_posteriorMean_hasDerivAt_fisher_at c π hσ y u v t
    obtain ⟨ξ, _, hξ⟩ := exists_hasDerivAt_eq_slope f f' zero_lt_one
      (fun t _ => (hderiv t).continuousAt.continuousWithinAt)
      (fun t _ => hderiv t)
    have hgap : f 1 - f 0 = ‖u‖ ^ 2 := by
      dsimp only [f, v]
      rw [one_smul, zero_smul, add_zero, add_sub_cancel, ← inner_sub_right]
      exact real_inner_self_eq_norm_sq u
    have hslope : ‖u‖ ^ 2 = f' ξ := by simpa [hgap] using hξ.symm
    have _ := hΔ0
    have hfb := fisherBilinear_inner_le_popoviciu
      (softmaxVec_isProbVec (gaussianMixtureLogit c π σ (y + ξ • v))) c hdiam u v
    have hle_sq : ‖u‖ ^ 2 ≤ ((Δ_c ^ 2 / (4 * σ ^ 2)) * ‖v‖) * ‖u‖ := by
      rw [hslope]
      dsimp only [f']
      have hmul := mul_le_mul_of_nonneg_left hfb (div_nonneg zero_le_one (sq_nonneg σ))
      calc
        (1 / σ ^ 2) * fisherBilinear (posteriorWeights c π σ (y + ξ • v))
            (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i))
            ≤ (1 / σ ^ 2) * ((Δ_c ^ 2 / 4) * ‖u‖ * ‖v‖) := hmul
        _ = ((Δ_c ^ 2 / (4 * σ ^ 2)) * ‖v‖) * ‖u‖ := by ring
    change ‖u‖ ≤ (Δ_c ^ 2 / (4 * σ ^ 2)) * ‖v‖
    nlinarith

/-- **Exact Sharp Lipschitz Law for the Marginal Gaussian-Mixture Score (Discharging
`DiffusionScoreSDEGeometry.eulerStep_bijective_and_bilipschitz`):**
Because `∇_x s_σ(x) = σ⁻² (σ⁻² Cov_{w(x)}(c) - I)` is symmetric with spectrum in
`[-1/σ², (Δ_c² / (4 σ²) - 1) / σ²]`, polarization yields the exact Lipschitz bound
`‖mixtureScore c π σ x - mixtureScore c π σ y‖ ≤ (max 1 (Δ_c² / (4 σ²) - 1) / σ²) * ‖x - y‖`. -/
theorem tweedie_mixtureScore_lipschitz {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ Δ_c : ℝ} (hσ : 0 < σ) (_hΔ0 : 0 ≤ Δ_c)
    (hdiam : ∀ i j : Fin K, ‖c i - c j‖ ≤ Δ_c) (x y : E) :
    ‖mixtureScore c π σ x - mixtureScore c π σ y‖ ≤
      (max 1 (Δ_c ^ 2 / (4 * σ ^ 2) - 1) / σ ^ 2) * ‖x - y‖ := by
  let u : E := mixtureScore c π σ x - mixtureScore c π σ y
  let v : E := x - y
  let C : ℝ := max 1 (Δ_c ^ 2 / (4 * σ ^ 2) - 1)
  have hC1 : 1 ≤ C := le_max_left _ _
  have hC_hi : Δ_c ^ 2 / (4 * σ ^ 2) - 1 ≤ C := le_max_right _ _
  have hC0 : 0 ≤ C := by linarith
  by_cases hu : u = 0
  · change ‖u‖ ≤ (C / σ ^ 2) * ‖v‖
    rw [hu, norm_zero]
    positivity
  · by_cases hv : v = 0
    · have hxy : x = y := sub_eq_zero.mp hv
      subst hxy
      simp [u] at hu
    · have hu_pos : 0 < ‖u‖ := norm_pos_iff.mpr hu
      have hv_pos : 0 < ‖v‖ := norm_pos_iff.mpr hv
      let g : ℝ → ℝ := fun t => inner ℝ u (mixtureScore c π σ (y + t • v))
      let g' : ℝ → ℝ := fun t =>
        (1 / σ ^ 2) *
          ((1 / σ ^ 2) * fisherBilinear (posteriorWeights c π σ (y + t • v))
            (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i)) - inner ℝ u v)
      have hderiv : ∀ t : ℝ, HasDerivAt g (g' t) t := by
        intro t
        have hfun : g = fun s : ℝ =>
            (1 / σ ^ 2) *
              (inner ℝ u (posteriorMean c π σ (y + s • v)) - (inner ℝ u y + s * inner ℝ u v)) := by
          funext s
          dsimp only [g]
          unfold mixtureScore
          rw [real_inner_smul_right, inner_sub_right, inner_add_right, real_inner_smul_right]
        rw [hfun]
        have hd1 := tweedie_posteriorMean_hasDerivAt_fisher_at c π hσ y u v t
        have hd2 : HasDerivAt (fun s : ℝ => inner ℝ u y + s * inner ℝ u v) (inner ℝ u v) t := by
          simpa only [one_mul] using ((hasDerivAt_id' t).mul_const (inner ℝ u v)).const_add (inner ℝ u y)
        exact (hd1.sub hd2).const_mul (1 / σ ^ 2)
      obtain ⟨ξ, _, hξ⟩ := exists_hasDerivAt_eq_slope g g' zero_lt_one
        (fun t _ => (hderiv t).continuousAt.continuousWithinAt)
        (fun t _ => hderiv t)
      have hgap : g 1 - g 0 = ‖u‖ ^ 2 := by
        dsimp only [g, v]
        rw [one_smul, zero_smul, add_zero, add_sub_cancel, ← inner_sub_right]
        exact real_inner_self_eq_norm_sq u
      have hslope : ‖u‖ ^ 2 = g' ξ := by simpa [hgap] using hξ.symm
      set p := posteriorWeights c π σ (y + ξ • v)
      have hp : IsProbVec p := softmaxVec_isProbVec _
      let B : E → E → ℝ := fun a b =>
        (1 / σ ^ 2) * fisherBilinear p (fun i => inner ℝ a (c i)) (fun i => inner ℝ b (c i)) -
          inner ℝ a b
      have hB_diag : ∀ z : E, |B z z| ≤ C * ‖z‖ ^ 2 := by
        intro z
        have hquad : fisherBilinear p (fun i => inner ℝ z (c i)) (fun i => inner ℝ z (c i)) =
            fisherQuadForm p (fun i => inner ℝ z (c i)) := by
          unfold fisherBilinear fisherQuadForm
          refine Finset.sum_congr rfl fun i _ => by ring
        have hq_nn : 0 ≤ fisherQuadForm p (fun i => inner ℝ z (c i)) := fisherQuadForm_psd hp _
        have hq_hi := fisherQuadForm_inner_le_popoviciu hp c hdiam z
        have hscaled_nn : 0 ≤ (1 / σ ^ 2) * fisherQuadForm p (fun i => inner ℝ z (c i)) :=
          mul_nonneg (div_nonneg zero_le_one (sq_nonneg σ)) hq_nn
        have hscaled_hi : (1 / σ ^ 2) * fisherQuadForm p (fun i => inner ℝ z (c i)) ≤
            (Δ_c ^ 2 / (4 * σ ^ 2)) * ‖z‖ ^ 2 := by
          calc
            (1 / σ ^ 2) * fisherQuadForm p (fun i => inner ℝ z (c i))
                ≤ (1 / σ ^ 2) * ((Δ_c ^ 2 / 4) * ‖z‖ ^ 2) :=
                  mul_le_mul_of_nonneg_left hq_hi (div_nonneg zero_le_one (sq_nonneg σ))
            _ = (Δ_c ^ 2 / (4 * σ ^ 2)) * ‖z‖ ^ 2 := by ring
        have hBz : B z z = (1 / σ ^ 2) * fisherQuadForm p (fun i => inner ℝ z (c i)) - ‖z‖ ^ 2 := by
          dsimp only [B]
          rw [hquad, real_inner_self_eq_norm_sq]
        rw [hBz, abs_le]
        constructor
        · nlinarith [sq_nonneg ‖z‖]
        · nlinarith [sq_nonneg ‖z‖]
      let u' : E := ‖u‖⁻¹ • u
      let v' : E := ‖v‖⁻¹ • v
      have hu'_norm : ‖u'‖ = 1 := by
        dsimp only [u']
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hu_pos), inv_mul_cancel₀ hu_pos.ne']
      have hv'_norm : ‖v'‖ = 1 := by
        dsimp only [v']
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hv_pos), inv_mul_cancel₀ hv_pos.ne']
      have hpol : B u' v' = (B (u' + v') (u' + v') - B (u' - v') (u' - v')) / 4 := by
        have hfb_pol :
            fisherBilinear p (fun i => inner ℝ (u' + v') (c i)) (fun i => inner ℝ (u' + v') (c i)) -
              fisherBilinear p (fun i => inner ℝ (u' - v') (c i)) (fun i => inner ℝ (u' - v') (c i)) =
            4 * fisherBilinear p (fun i => inner ℝ u' (c i)) (fun i => inner ℝ v' (c i)) := by
          unfold fisherBilinear softmaxScore mean
          rw [← Finset.sum_sub_distrib, Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          have hadd : ∀ j : Fin K, inner ℝ (u' + v') (c j) = inner ℝ u' (c j) + inner ℝ v' (c j) :=
            fun j => inner_add_left _ _ _
          have hsub : ∀ j : Fin K, inner ℝ (u' - v') (c j) = inner ℝ u' (c j) - inner ℝ v' (c j) :=
            fun j => inner_sub_left _ _ _
          simp_rw [hadd, hsub, mul_add, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib]
          ring
        have hinner_pol : inner ℝ (u' + v') (u' + v') - inner ℝ (u' - v') (u' - v') =
            4 * inner ℝ u' v' := by
          rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq,
            norm_add_sq_real, norm_sub_sq_real]
          ring
        dsimp only [B]
        linear_combination (-(1 / (4 * σ ^ 2))) * hfb_pol + (1 / 4 : ℝ) * hinner_pol
      have hBu'v' : B u' v' ≤ C := by
        have h1 := (abs_le.mp (hB_diag (u' + v'))).2
        have h2 := (abs_le.mp (hB_diag (u' - v'))).1
        have hpar : ‖u' + v'‖ ^ 2 + ‖u' - v'‖ ^ 2 = 4 := by
          rw [norm_add_sq_real, norm_sub_sq_real, hu'_norm, hv'_norm]
          ring
        rw [hpol]
        nlinarith [h1, h2, hpar]
      have hBuv_scale : B u v = (‖u‖ * ‖v‖) * B u' v' := by
        have hfb_scale :
            fisherBilinear p (fun i => inner ℝ u' (c i)) (fun i => inner ℝ v' (c i)) =
              (‖u‖⁻¹ * ‖v‖⁻¹) *
                fisherBilinear p (fun i => inner ℝ u (c i)) (fun i => inner ℝ v (c i)) := by
          unfold fisherBilinear softmaxScore mean
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          have hsu : ∀ j : Fin K, inner ℝ u' (c j) = ‖u‖⁻¹ * inner ℝ u (c j) :=
            fun j => real_inner_smul_left _ _ _
          have hsv : ∀ j : Fin K, inner ℝ v' (c j) = ‖v‖⁻¹ * inner ℝ v (c j) :=
            fun j => real_inner_smul_left _ _ _
          simp_rw [hsu, hsv]
          have hm1 : ∑ j : Fin K, p j * (‖u‖⁻¹ * inner ℝ u (c j)) =
              ‖u‖⁻¹ * ∑ j : Fin K, p j * inner ℝ u (c j) := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by ring
          have hm2 : ∑ j : Fin K, p j * (‖v‖⁻¹ * inner ℝ v (c j)) =
              ‖v‖⁻¹ * ∑ j : Fin K, p j * inner ℝ v (c j) := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by ring
          rw [hm1, hm2]
          ring
        have hinner_scale : inner ℝ u' v' = (‖u‖⁻¹ * ‖v‖⁻¹) * inner ℝ u v := by
          dsimp only [u', v']
          rw [real_inner_smul_left, real_inner_smul_right]
          ring
        dsimp only [B]
        rw [hfb_scale, hinner_scale]
        field_simp [hu_pos.ne', hv_pos.ne']
      have hBuv_le : B u v ≤ C * ‖u‖ * ‖v‖ := by
        rw [hBuv_scale]
        have hmul := mul_le_mul_of_nonneg_left hBu'v' (mul_nonneg hu_pos.le hv_pos.le)
        linarith
      have hle_sq : ‖u‖ ^ 2 ≤ ((C / σ ^ 2) * ‖v‖) * ‖u‖ := by
        rw [hslope]
        change (1 / σ ^ 2) * B u v ≤ ((C / σ ^ 2) * ‖v‖) * ‖u‖
        have hmul := mul_le_mul_of_nonneg_left hBuv_le (div_nonneg zero_le_one (sq_nonneg σ))
        calc
          (1 / σ ^ 2) * B u v ≤ (1 / σ ^ 2) * (C * ‖u‖ * ‖v‖) := hmul
          _ = ((C / σ ^ 2) * ‖v‖) * ‖u‖ := by ring
      change ‖u‖ ≤ (C / σ ^ 2) * ‖v‖
      nlinarith

end TweedieFisherCalculus

/-! ## Section 3: Strongly Monotone Richardson Contraction & Score-Euler Bijectivity Laws -/

section ScoreEulerBijectivity

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Lower Bi-Lipschitz Expansion of Strongly Monotone Maps:**
Any `m`-strongly monotone map `F : E → E` (`m * ‖x - y‖² ≤ ⟨x - y, F x - F y⟩`) satisfies
`m * ‖x - y‖ ≤ ‖F x - F y‖` globally. -/
theorem stronglyMonotone_lipschitz_lower_bound {F : E → E} {m : ℝ}
    (hmono : ∀ x y : E, m * ‖x - y‖ ^ 2 ≤ inner ℝ (x - y) (F x - F y)) (x y : E) :
    m * ‖x - y‖ ≤ ‖F x - F y‖ := by
  by_cases hxy : x = y
  · subst hxy
    simp
  · have hpos : 0 < ‖x - y‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hxy)
    have h1 := hmono x y
    have h2 : inner ℝ (x - y) (F x - F y) ≤ ‖x - y‖ * ‖F x - F y‖ := real_inner_le_norm _ _
    nlinarith

/-- **Zarantonello / Richardson Contraction Bijectivity on Arbitrary Hilbert Spaces:**
Every `m`-strongly monotone, `M`-Lipschitz operator `F : E → E` (`0 < m ≤ M`) on a complete real
inner-product space `[CompleteSpace E]` is **globally bijective**: for each target `y`, the damped
Richardson operator `T_γ(x) = x - (m / M²) • (F x - y)` is a Banach contraction with modulus
`√(1 - m² / M²) < 1`. -/
theorem stronglyMonotone_lipschitz_bijective [CompleteSpace E] {F : E → E} {m M : ℝ}
    (hm : 0 < m) (hmM : m ≤ M)
    (hmono : ∀ x y : E, m * ‖x - y‖ ^ 2 ≤ inner ℝ (x - y) (F x - F y))
    (hLip : ∀ x y : E, ‖F x - F y‖ ≤ M * ‖x - y‖) :
    Function.Bijective F := by
  have hM : 0 < M := lt_of_lt_of_le hm hmM
  constructor
  · intro x y hxy
    have hlo := stronglyMonotone_lipschitz_lower_bound hmono x y
    rw [hxy, sub_self, norm_zero] at hlo
    have hnorm0 : ‖x - y‖ ≤ 0 := nonpos_of_mul_nonpos_right hlo hm
    exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm hnorm0 (norm_nonneg _)))
  · intro y
    let γ : ℝ := m / M ^ 2
    have hγ_pos : 0 < γ := div_pos hm (pow_pos hM 2)
    let q : ℝ := 1 - m ^ 2 / M ^ 2
    have hq_nn : 0 ≤ q := by
      dsimp only [q]
      have hle : m ^ 2 ≤ M ^ 2 := pow_le_pow_left₀ hm.le hmM 2
      have hdiv : m ^ 2 / M ^ 2 ≤ 1 := (div_le_one (pow_pos hM 2)).mpr hle
      linarith
    have hq_lt1 : q < 1 := by
      dsimp only [q]
      have hpos : 0 < m ^ 2 / M ^ 2 := div_pos (pow_pos hm 2) (pow_pos hM 2)
      linarith
    let r : ℝ := Real.sqrt q
    have hr_nn : 0 ≤ r := Real.sqrt_nonneg q
    have hr_lt1 : r < 1 := by
      have hsq : r ^ 2 < 1 ^ 2 := by rw [Real.sq_sqrt hq_nn, one_pow]; exact hq_lt1
      nlinarith
    let T : E → E := fun x => x - γ • (F x - y)
    have hLip_T : LipschitzWith ⟨r, hr_nn⟩ T := by
      refine LipschitzWith.of_dist_le_mul fun a b => ?_
      rw [dist_eq_norm, dist_eq_norm]
      show ‖T a - T b‖ ≤ r * ‖a - b‖
      have hdiff : T a - T b = (a - b) - γ • (F a - F b) := by
        dsimp only [T]
        rw [smul_sub, smul_sub, smul_sub]
        abel
      have hsq_le : ‖T a - T b‖ ^ 2 ≤ (r * ‖a - b‖) ^ 2 := by
        rw [hdiff, norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
          abs_of_pos hγ_pos, mul_pow, mul_pow, Real.sq_sqrt hq_nn]
        have hm1 := hmono a b
        have hL1 := hLip a b
        have hL2 : ‖F a - F b‖ ^ 2 ≤ (M * ‖a - b‖) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) hL1 2
        have hquad : 1 - 2 * γ * m + γ ^ 2 * M ^ 2 = q := by
          dsimp only [γ, q]
          field_simp [hM.ne']
          ring
        have h1 : 2 * (γ * inner ℝ (a - b) (F a - F b)) ≥ 2 * γ * m * ‖a - b‖ ^ 2 := by
          nlinarith
        have h2 : γ ^ 2 * ‖F a - F b‖ ^ 2 ≤ γ ^ 2 * M ^ 2 * ‖a - b‖ ^ 2 := by
          have := mul_le_mul_of_nonneg_left hL2 (sq_nonneg γ)
          linarith [show γ ^ 2 * (M * ‖a - b‖) ^ 2 = γ ^ 2 * M ^ 2 * ‖a - b‖ ^ 2 by ring]
        nlinarith [hquad]
      have hrhs_nn : 0 ≤ r * ‖a - b‖ := mul_nonneg hr_nn (norm_nonneg _)
      nlinarith [norm_nonneg (T a - T b), sq_nonneg (r * ‖a - b‖ - ‖T a - T b‖)]
    have hContr : ContractingWith ⟨r, hr_nn⟩ T := ⟨hr_lt1, hLip_T⟩
    obtain ⟨x, hx_fix, _, _⟩ := hContr.exists_fixedPoint y (edist_ne_top y (T y))
    refine ⟨x, ?_⟩
    have hTx : x - γ • (F x - y) = x := hx_fix
    have hsmul0 : γ • (F x - y) = 0 := sub_eq_zero.mp (by
      have := congrArg (fun z => x - z) hTx
      simpa using this)
    exact sub_eq_zero.mp ((smul_eq_zero.mp hsmul0).resolve_left hγ_pos.ne')

private lemma eulerStep_mixtureScore_eq_convex {K : ℕ} (c : Fin K → E) (π : Fin K → ℝ)
    (σ dt : ℝ) (x : E) :
    eulerStep (mixtureScore c π σ) dt x =
      (1 - dt / σ ^ 2) • x + (dt / σ ^ 2) • posteriorMean c π σ x := by
  unfold eulerStep mixtureScore
  rw [smul_smul, smul_sub, sub_smul, one_smul]
  have hdt : dt * (1 / σ ^ 2) = dt / σ ^ 2 := by ring
  rw [hdt]
  abel

/-- **Forward Score-Euler Lower Bi-Lipschitz Expansion (`0 ≤ η < σ²`):**
For ANY finite Gaussian mixture (regardless of prototype diameter `Δ_c`), forward Score-Euler
`x ↦ x + η • s_σ(x)` expands distances by at least `(1 - η / σ²) ‖x - y‖`. -/
theorem tweedie_forward_euler_lower_bilipschitz {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ η : ℝ} (hσ : 0 < σ) (hη0 : 0 ≤ η) (hη1 : η < σ ^ 2)
    (x y : E) :
    (1 - η / σ ^ 2) * ‖x - y‖ ≤
      ‖eulerStep (mixtureScore c π σ) η x - eulerStep (mixtureScore c π σ) η y‖ := by
  have hmono : ∀ a b : E, (1 - η / σ ^ 2) * ‖a - b‖ ^ 2 ≤
      inner ℝ (a - b) (eulerStep (mixtureScore c π σ) η a - eulerStep (mixtureScore c π σ) η b) := by
    intro a b
    have hdiff : eulerStep (mixtureScore c π σ) η a - eulerStep (mixtureScore c π σ) η b =
        (1 - η / σ ^ 2) • (a - b) + (η / σ ^ 2) • (posteriorMean c π σ a - posteriorMean c π σ b) := by
      rw [eulerStep_mixtureScore_eq_convex, eulerStep_mixtureScore_eq_convex, smul_sub, smul_sub]
      abel
    rw [hdiff, inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq]
    have hpm := tweedie_posteriorMean_monotone c π hσ a b
    have hα : 0 ≤ η / σ ^ 2 := div_nonneg hη0 (sq_nonneg σ)
    nlinarith
  have _ := hη1
  exact stronglyMonotone_lipschitz_lower_bound hmono x y

/-- **Global Bijectivity of Forward Score-Euler (`0 ≤ η < σ²`, Independent of `Δ_c`):**
Even when `Δ_c ≫ 2 σ` (so `Lip(μ) = Δ_c² / (4 σ²) ≫ 1` and naive Banach contraction fails),
monotonicity of `posteriorMean` guarantees `eulerStep (mixtureScore c π σ) η` is globally
bijective on every Hilbert space `[CompleteSpace E]` for all `0 ≤ η < σ²`. -/
theorem tweedie_forward_euler_bijective [CompleteSpace E] {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ Δ_c η : ℝ} (hσ : 0 < σ) (hΔ0 : 0 ≤ Δ_c)
    (hdiam : ∀ i j : Fin K, ‖c i - c j‖ ≤ Δ_c) (hη0 : 0 ≤ η) (hη1 : η < σ ^ 2) :
    Function.Bijective (eulerStep (mixtureScore c π σ) η) := by
  have hσ2_pos : 0 < σ ^ 2 := pow_pos hσ 2
  set α : ℝ := η / σ ^ 2
  have hα0 : 0 ≤ α := div_nonneg hη0 hσ2_pos.le
  have hα1 : α < 1 := (div_lt_one hσ2_pos).mpr hη1
  set L_D : ℝ := Δ_c ^ 2 / (4 * σ ^ 2)
  have hLD0 : 0 ≤ L_D := by positivity
  let m : ℝ := 1 - α
  let M : ℝ := (1 - α) + α * L_D
  have hm : 0 < m := sub_pos.mpr hα1
  have hmM : m ≤ M := by dsimp only [m, M]; nlinarith
  have hmono : ∀ a b : E, m * ‖a - b‖ ^ 2 ≤
      inner ℝ (a - b) (eulerStep (mixtureScore c π σ) η a - eulerStep (mixtureScore c π σ) η b) := by
    intro a b
    have hdiff : eulerStep (mixtureScore c π σ) η a - eulerStep (mixtureScore c π σ) η b =
        (1 - α) • (a - b) + α • (posteriorMean c π σ a - posteriorMean c π σ b) := by
      rw [eulerStep_mixtureScore_eq_convex, eulerStep_mixtureScore_eq_convex, smul_sub, smul_sub]
      abel
    rw [hdiff, inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq]
    have hpm := tweedie_posteriorMean_monotone c π hσ a b
    dsimp only [m]
    nlinarith
  have hLip : ∀ a b : E,
      ‖eulerStep (mixtureScore c π σ) η a - eulerStep (mixtureScore c π σ) η b‖ ≤ M * ‖a - b‖ := by
    intro a b
    have hdiff : eulerStep (mixtureScore c π σ) η a - eulerStep (mixtureScore c π σ) η b =
        (1 - α) • (a - b) + α • (posteriorMean c π σ a - posteriorMean c π σ b) := by
      rw [eulerStep_mixtureScore_eq_convex, eulerStep_mixtureScore_eq_convex, smul_sub, smul_sub]
      abel
    rw [hdiff]
    have hpm := tweedie_posteriorMean_lipschitz c π hσ hΔ0 hdiam a b
    calc
      ‖(1 - α) • (a - b) + α • (posteriorMean c π σ a - posteriorMean c π σ b)‖
          ≤ ‖(1 - α) • (a - b)‖ + ‖α • (posteriorMean c π σ a - posteriorMean c π σ b)‖ :=
            norm_add_le _ _
      _ = (1 - α) * ‖a - b‖ + α * ‖posteriorMean c π σ a - posteriorMean c π σ b‖ := by
            rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
              abs_of_pos hm, abs_of_nonneg hα0]
      _ ≤ (1 - α) * ‖a - b‖ + α * (L_D * ‖a - b‖) := by
            linarith [mul_le_mul_of_nonneg_left hpm hα0]
      _ = M * ‖a - b‖ := by dsimp only [M]; ring
  exact stronglyMonotone_lipschitz_bijective hm hmM hmono hLip

/-- **Reverse Score-Euler Lower Bi-Lipschitz Bound (`τ ≥ 0`):**
For ANY `τ ≥ 0`, `eulerStep (mixtureScore c π σ) (-τ)` satisfies
`(1 + (τ / σ²) * (1 - Δ_c² / (4 σ²))) * ‖x - y‖ ≤ ‖F_{-τ}(x) - F_{-τ}(y)‖`. -/
theorem tweedie_reverse_euler_lower_bilipschitz {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ Δ_c τ : ℝ} (hσ : 0 < σ) (hΔ0 : 0 ≤ Δ_c)
    (hdiam : ∀ i j : Fin K, ‖c i - c j‖ ≤ Δ_c) (hτ0 : 0 ≤ τ) (x y : E) :
    (1 + (τ / σ ^ 2) * (1 - Δ_c ^ 2 / (4 * σ ^ 2))) * ‖x - y‖ ≤
      ‖eulerStep (mixtureScore c π σ) (-τ) x - eulerStep (mixtureScore c π σ) (-τ) y‖ := by
  have hmono : ∀ a b : E,
      (1 + (τ / σ ^ 2) * (1 - Δ_c ^ 2 / (4 * σ ^ 2))) * ‖a - b‖ ^ 2 ≤
        inner ℝ (a - b)
          (eulerStep (mixtureScore c π σ) (-τ) a - eulerStep (mixtureScore c π σ) (-τ) b) := by
    intro a b
    have hdiff : eulerStep (mixtureScore c π σ) (-τ) a - eulerStep (mixtureScore c π σ) (-τ) b =
        (1 + τ / σ ^ 2) • (a - b) -
          (τ / σ ^ 2) • (posteriorMean c π σ a - posteriorMean c π σ b) := by
      rw [eulerStep_mixtureScore_eq_convex, eulerStep_mixtureScore_eq_convex,
        neg_div, sub_neg_eq_add, neg_smul, neg_smul, smul_sub, smul_sub]
      abel
    rw [hdiff, inner_sub_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq]
    have hup := tweedie_posteriorMean_comonotone_upper c π hσ hΔ0 hdiam a b
    have hβ : 0 ≤ τ / σ ^ 2 := div_nonneg hτ0 (sq_nonneg σ)
    have hmul := mul_le_mul_of_nonneg_left hup hβ
    linarith
  exact stronglyMonotone_lipschitz_lower_bound hmono x y

private lemma tweedie_reverse_euler_bijective_of_margin [CompleteSpace E] {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ Δ_c τ : ℝ} (hσ : 0 < σ) (hΔ0 : 0 ≤ Δ_c)
    (hdiam : ∀ i j : Fin K, ‖c i - c j‖ ≤ Δ_c) (hτ0 : 0 ≤ τ)
    (hmargin : 0 < 1 + (τ / σ ^ 2) * (1 - Δ_c ^ 2 / (4 * σ ^ 2))) :
    Function.Bijective (eulerStep (mixtureScore c π σ) (-τ)) := by
  set β : ℝ := τ / σ ^ 2
  set L_D : ℝ := Δ_c ^ 2 / (4 * σ ^ 2)
  have hβ0 : 0 ≤ β := div_nonneg hτ0 (sq_nonneg σ)
  have hLD0 : 0 ≤ L_D := by positivity
  let m : ℝ := 1 + β * (1 - L_D)
  let M : ℝ := (1 + β) + β * L_D
  have hm : 0 < m := hmargin
  have hmM : m ≤ M := by dsimp only [m, M]; nlinarith
  have hmono : ∀ a b : E, m * ‖a - b‖ ^ 2 ≤
      inner ℝ (a - b)
        (eulerStep (mixtureScore c π σ) (-τ) a - eulerStep (mixtureScore c π σ) (-τ) b) := by
    intro a b
    have hdiff : eulerStep (mixtureScore c π σ) (-τ) a - eulerStep (mixtureScore c π σ) (-τ) b =
        (1 + β) • (a - b) - β • (posteriorMean c π σ a - posteriorMean c π σ b) := by
      rw [eulerStep_mixtureScore_eq_convex, eulerStep_mixtureScore_eq_convex,
        neg_div, sub_neg_eq_add, neg_smul, neg_smul, smul_sub, smul_sub]
      abel
    rw [hdiff, inner_sub_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq]
    have hup := tweedie_posteriorMean_comonotone_upper c π hσ hΔ0 hdiam a b
    have hmul := mul_le_mul_of_nonneg_left hup hβ0
    dsimp only [m]
    linarith
  have hLip : ∀ a b : E,
      ‖eulerStep (mixtureScore c π σ) (-τ) a - eulerStep (mixtureScore c π σ) (-τ) b‖ ≤
        M * ‖a - b‖ := by
    intro a b
    have hdiff : eulerStep (mixtureScore c π σ) (-τ) a - eulerStep (mixtureScore c π σ) (-τ) b =
        (1 + β) • (a - b) - β • (posteriorMean c π σ a - posteriorMean c π σ b) := by
      rw [eulerStep_mixtureScore_eq_convex, eulerStep_mixtureScore_eq_convex,
        neg_div, sub_neg_eq_add, neg_smul, neg_smul, smul_sub, smul_sub]
      abel
    rw [hdiff]
    have hpm := tweedie_posteriorMean_lipschitz c π hσ hΔ0 hdiam a b
    calc
      ‖(1 + β) • (a - b) - β • (posteriorMean c π σ a - posteriorMean c π σ b)‖
          ≤ ‖(1 + β) • (a - b)‖ + ‖β • (posteriorMean c π σ a - posteriorMean c π σ b)‖ :=
            norm_sub_le _ _
      _ = (1 + β) * ‖a - b‖ + β * ‖posteriorMean c π σ a - posteriorMean c π σ b‖ := by
            rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
              abs_of_pos (by linarith), abs_of_nonneg hβ0]
      _ ≤ (1 + β) * ‖a - b‖ + β * (L_D * ‖a - b‖) := by
            linarith [mul_le_mul_of_nonneg_left hpm hβ0]
      _ = M * ‖a - b‖ := by dsimp only [M]; ring
  exact stronglyMonotone_lipschitz_bijective hm hmM hmono hLip

/-- **Unconditional Reverse Score-Euler Bijectivity Below the Critical Phase Boundary (`Δ_c ≤ 2 σ`):**
Whenever `Δ_c ≤ 2 σ` (`σ ≥ σ_crit = Δ_c / 2`), the reverse Score-Euler step
`eulerStep (mixtureScore c π σ) (-τ)` is **globally bijective for EVERY step size `τ ≥ 0`**! -/
theorem tweedie_reverse_euler_bijective_unconditional [CompleteSpace E] {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ Δ_c τ : ℝ} (hσ : 0 < σ) (hΔ0 : 0 ≤ Δ_c)
    (hdiam : ∀ i j : Fin K, ‖c i - c j‖ ≤ Δ_c) (hcrit : Δ_c ≤ 2 * σ) (hτ0 : 0 ≤ τ) :
    Function.Bijective (eulerStep (mixtureScore c π σ) (-τ)) := by
  have hsq : Δ_c ^ 2 ≤ 4 * σ ^ 2 := by nlinarith
  have hLD_le1 : Δ_c ^ 2 / (4 * σ ^ 2) ≤ 1 := (div_le_one (by positivity)).mpr hsq
  have hmargin : 0 < 1 + (τ / σ ^ 2) * (1 - Δ_c ^ 2 / (4 * σ ^ 2)) := by
    have hβ : 0 ≤ τ / σ ^ 2 := div_nonneg hτ0 (sq_nonneg σ)
    nlinarith
  exact tweedie_reverse_euler_bijective_of_margin c π hσ hΔ0 hdiam hτ0 hmargin

/-- **Bounded Reverse Score-Euler Bijectivity Above the Critical Phase Boundary (`2 σ < Δ_c`):**
Whenever `2 σ < Δ_c`, the reverse Score-Euler step `eulerStep (mixtureScore c π σ) (-τ)` remains
**globally bijective** for all `0 ≤ τ < 4 σ⁴ / (Δ_c² - 4 σ²)`. -/
theorem tweedie_reverse_euler_bijective_bounded [CompleteSpace E] {K : ℕ} [NeZero K]
    (c : Fin K → E) (π : Fin K → ℝ) {σ Δ_c τ : ℝ} (hσ : 0 < σ) (hΔ0 : 0 ≤ Δ_c)
    (hdiam : ∀ i j : Fin K, ‖c i - c j‖ ≤ Δ_c) (hcrit : 2 * σ < Δ_c) (hτ0 : 0 ≤ τ)
    (hτ_lt : τ < 4 * σ ^ 4 / (Δ_c ^ 2 - 4 * σ ^ 2)) :
    Function.Bijective (eulerStep (mixtureScore c π σ) (-τ)) := by
  have hden_pos : 0 < Δ_c ^ 2 - 4 * σ ^ 2 := by nlinarith
  have hmul : τ * (Δ_c ^ 2 - 4 * σ ^ 2) < 4 * σ ^ 4 := (lt_div_iff₀ hden_pos).mp hτ_lt
  have hσ4_pos : 0 < 4 * σ ^ 4 := by positivity
  have hmargin : 0 < 1 + (τ / σ ^ 2) * (1 - Δ_c ^ 2 / (4 * σ ^ 2)) := by
    have hid : 1 + (τ / σ ^ 2) * (1 - Δ_c ^ 2 / (4 * σ ^ 2)) =
        (4 * σ ^ 4 - τ * (Δ_c ^ 2 - 4 * σ ^ 2)) / (4 * σ ^ 4) := by
      field_simp [hσ.ne']
      ring
    rw [hid]
    exact div_pos (sub_pos.mpr hmul) hσ4_pos
  exact tweedie_reverse_euler_bijective_of_margin c π hσ hΔ0 hdiam hτ0 hmargin

end ScoreEulerBijectivity

/-! ## Section 4: Sharp 2-Mode Symmetric Fold Wall at `σ_crit = Δ_c / 2` -/

section SymmetricTwoModeFoldWall

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Exact Closed Form for the Symmetric 2-Mode Tweedie Posterior Mean:**
For prototypes `c₂ = ![-(a • e), a • e]` (`‖e‖ = 1`) and uniform prior `π₂ = ![1/2, 1/2]`,
`posteriorMean c₂ π₂ σ (t • e) = (a * Real.tanh (a * t / σ²)) • e`. -/
theorem symmetricTwoMode_posteriorMean_eq_tanh {σ a : ℝ} {e : E} (hσ : 0 < σ) (he : ‖e‖ = 1)
    (t : ℝ) :
    posteriorMean (![-(a • e), a • e] : Fin 2 → E) ![(1 / 2 : ℝ), (1 / 2 : ℝ)] σ (t • e) =
      (a * Real.tanh (a * t / σ ^ 2)) • e := by
  have hσ2 : σ ^ 2 ≠ 0 := pow_ne_zero 2 hσ.ne'
  let c2 : Fin 2 → E := ![-(a • e), a • e]
  let π2 : Fin 2 → ℝ := ![(1 / 2 : ℝ), (1 / 2 : ℝ)]
  have hshift :
      posteriorWeights c2 π2 σ (t • e) = softmaxVec ![-(a * t / σ ^ 2), a * t / σ ^ 2] := by
    unfold posteriorWeights
    let sh : ℝ := (t ^ 2 + a ^ 2) / (2 * σ ^ 2) - Real.log (1 / 2 : ℝ)
    have harg : (fun i : Fin 2 => gaussianMixtureLogit c2 π2 σ (t • e) i + sh) =
        ![-(a * t / σ ^ 2), a * t / σ ^ 2] := by
      funext i
      fin_cases i
      · simp only [Fin.zero_eta, Fin.isValue, Matrix.cons_val_zero, gaussianMixtureLogit, c2, π2]
        have hvec : t • e - -(a • e) = (t + a) • e := by rw [sub_neg_eq_add, add_smul]
        rw [hvec, norm_smul, Real.norm_eq_abs, he, mul_one, sq_abs]
        dsimp only [sh]
        field_simp [hσ2]
        ring
      · simp only [Fin.mk_one, Fin.isValue, Matrix.cons_val_one, Matrix.cons_val_fin_one,
          gaussianMixtureLogit, c2, π2]
        have hvec : t • e - a • e = (t - a) • e := by rw [sub_smul]
        rw [hvec, norm_smul, Real.norm_eq_abs, he, mul_one, sq_abs]
        dsimp only [sh]
        field_simp [hσ2]
        ring
    rw [← harg, softmaxVec_shift]
  change ∑ i : Fin 2, posteriorWeights c2 π2 σ (t • e) i • c2 i = _
  rw [hshift, Fin.sum_univ_two]
  simp only [c2, Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one,
    smul_neg, smul_smul]
  have hcomb :
      -((softmaxVec ![-(a * t / σ ^ 2), a * t / σ ^ 2] 0 * a) • e) +
          (softmaxVec ![-(a * t / σ ^ 2), a * t / σ ^ 2] 1 * a) • e =
        (a * (softmaxVec ![-(a * t / σ ^ 2), a * t / σ ^ 2] 1 -
          softmaxVec ![-(a * t / σ ^ 2), a * t / σ ^ 2] 0)) • e := by
    rw [← neg_smul, ← add_smul]
    congr 1
    ring
  rw [hcomb]
  congr 2
  unfold softmaxVec
  simp only [Fin.sum_univ_two, Fin.isValue, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_fin_one]
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq,
    div_div_div_cancel_right₀ two_ne_zero]
  have hden : Real.exp (-(a * t / σ ^ 2)) + Real.exp (a * t / σ ^ 2) ≠ 0 := by positivity
  have hden' : Real.exp (a * t / σ ^ 2) + Real.exp (-(a * t / σ ^ 2)) ≠ 0 := by positivity
  field_simp [hden, hden']
  ring

private lemma hasDerivAt_tanh_zero : HasDerivAt Real.tanh 1 0 := by
  have h : HasDerivAt (fun x : ℝ => Real.sinh x / Real.cosh x)
      ((Real.cosh 0 * Real.cosh 0 - Real.sinh 0 * Real.sinh 0) / Real.cosh 0 ^ 2) 0 :=
    (Real.hasDerivAt_sinh 0).div (Real.hasDerivAt_cosh 0) (by simp)
  have h1 : HasDerivAt (fun x : ℝ => Real.sinh x / Real.cosh x) 1 0 := by simpa using h
  exact h1.congr_of_eventuallyEq (Filter.Eventually.of_forall Real.tanh_eq_sinh_div_cosh)

/-- **Popoviciu Ceiling Attainment at the Origin (`(a / σ)²`):**
The symmetric 2-mode mixture attains the exact Popoviciu denoiser slope ceiling
`Δ_c² / (4 σ²) = (2a)² / (4 σ²) = (a / σ)²` along `e` at `x = 0`. -/
theorem symmetricTwoMode_posteriorMean_hasDerivAt_zero {σ a : ℝ} {e : E}
    (hσ : 0 < σ) (he : ‖e‖ = 1) :
    HasDerivAt
      (fun t : ℝ => inner ℝ e
        (posteriorMean (![-(a • e), a • e] : Fin 2 → E) ![(1 / 2 : ℝ), (1 / 2 : ℝ)] σ (t • e)))
      ((a / σ) ^ 2) 0 := by
  have hfun : (fun t : ℝ => inner ℝ e
        (posteriorMean (![-(a • e), a • e] : Fin 2 → E) ![(1 / 2 : ℝ), (1 / 2 : ℝ)] σ (t • e))) =
      fun t : ℝ => a * Real.tanh (a * t / σ ^ 2) := by
    funext t
    rw [symmetricTwoMode_posteriorMean_eq_tanh hσ he t, real_inner_smul_right,
      real_inner_self_eq_norm_sq, he, one_pow, mul_one]
  rw [hfun]
  have hlin : HasDerivAt (fun t : ℝ => a * t / σ ^ 2) (a / σ ^ 2) 0 := by
    have h1 := ((hasDerivAt_id' (0 : ℝ)).const_mul a).div_const (σ ^ 2)
    simpa [mul_one] using h1
  have ht0 : HasDerivAt Real.tanh 1 (a * 0 / σ ^ 2) := by
    simpa [mul_zero, zero_div] using hasDerivAt_tanh_zero
  have hcomp := (ht0.comp (0 : ℝ) hlin).const_mul a
  refine hcomp.congr_deriv ?_
  field_simp [hσ.ne']

/-- **Origin Fixed Point of the Symmetric 2-Mode Reverse Score-Euler Step:**
`eulerStep (mixtureScore c₂ π₂ σ) (-τ) 0 = 0` for all `σ > 0`, `a`, `τ`. -/
theorem symmetricTwoMode_reverse_euler_zero_fixed {σ a τ : ℝ} {e : E}
    (hσ : 0 < σ) (he : ‖e‖ = 1) :
    eulerStep (mixtureScore (![-(a • e), a • e] : Fin 2 → E) ![(1 / 2 : ℝ), (1 / 2 : ℝ)] σ) (-τ) 0 =
      0 := by
  have h0 := symmetricTwoMode_posteriorMean_eq_tanh (a := a) hσ he 0
  simp only [zero_smul, mul_zero, zero_div, Real.tanh_zero] at h0
  rw [eulerStep_mixtureScore_eq_convex, h0, smul_zero, smul_zero, add_zero]

/-- **Exact 3-to-1 Reverse Score-Euler Fold-Wall Witness Beyond `τ_crit = 4 σ⁴ / ((2a)² - 4σ²)`:**
Whenever `σ < a` (`Δ_c = 2a > 2σ`) and `τ > 4 σ⁴ / ((2a)² - 4σ²)`, there exists `t_pos > 0` such
that THREE distinct points `t_pos • e`, `-(t_pos • e)`, and `0` all collapse to `0` under the
reverse Score-Euler map `eulerStep (mixtureScore c₂ π₂ σ) (-τ)`. -/
theorem symmetricTwoMode_reverse_euler_fold_wall_witness {σ a τ : ℝ} {e : E}
    (hσ : 0 < σ) (he : ‖e‖ = 1) (ha : σ < a)
    (hτ : 4 * σ ^ 4 / ((2 * a) ^ 2 - 4 * σ ^ 2) < τ) :
    ∃ t_pos : ℝ, 0 < t_pos ∧
      eulerStep (mixtureScore (![-(a • e), a • e] : Fin 2 → E) ![(1 / 2 : ℝ), (1 / 2 : ℝ)] σ)
        (-τ) (t_pos • e) = 0 ∧
      eulerStep (mixtureScore (![-(a • e), a • e] : Fin 2 → E) ![(1 / 2 : ℝ), (1 / 2 : ℝ)] σ)
        (-τ) (-(t_pos • e)) = 0 ∧
      eulerStep (mixtureScore (![-(a • e), a • e] : Fin 2 → E) ![(1 / 2 : ℝ), (1 / 2 : ℝ)] σ)
        (-τ) 0 = 0 := by
  have ha_pos : 0 < a := lt_trans hσ ha
  have hden_pos : 0 < (2 * a) ^ 2 - 4 * σ ^ 2 := by nlinarith
  have hτ_pos : 0 < τ := lt_trans (div_pos (by positivity) hden_pos) hτ
  let φ : ℝ → ℝ := fun t => (1 + τ / σ ^ 2) * t - (τ * a / σ ^ 2) * Real.tanh (a * t / σ ^ 2)
  have heuler_ray : ∀ t : ℝ,
      eulerStep (mixtureScore (![-(a • e), a • e] : Fin 2 → E) ![(1 / 2 : ℝ), (1 / 2 : ℝ)] σ)
        (-τ) (t • e) = φ t • e := by
    intro t
    rw [eulerStep_mixtureScore_eq_convex, symmetricTwoMode_posteriorMean_eq_tanh hσ he t,
      neg_div, sub_neg_eq_add, smul_smul, smul_smul, ← add_smul]
    congr 1
    dsimp only [φ]
    ring
  have hφ_zero : φ 0 = 0 := by simp [φ]
  have hφ_neg : ∀ t : ℝ, φ (-t) = -φ t := by
    intro t
    dsimp only [φ]
    have htanh_neg : Real.tanh (a * (-t) / σ ^ 2) = -Real.tanh (a * t / σ ^ 2) := by
      have harg : a * (-t) / σ ^ 2 = -(a * t / σ ^ 2) := by ring
      rw [harg, Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh,
        Real.sinh_neg, Real.cosh_neg, neg_div]
    rw [htanh_neg]
    ring
  have hφ_deriv0 : HasDerivAt φ (1 + τ / σ ^ 2 - τ * a ^ 2 / σ ^ 4) 0 := by
    have hd1 : HasDerivAt (fun t : ℝ => (1 + τ / σ ^ 2) * t) (1 + τ / σ ^ 2) 0 := by
      simpa [mul_one] using (hasDerivAt_id' (0 : ℝ)).const_mul (1 + τ / σ ^ 2)
    have hlin : HasDerivAt (fun t : ℝ => a * t / σ ^ 2) (a / σ ^ 2) 0 := by
      simpa [mul_one] using ((hasDerivAt_id' (0 : ℝ)).const_mul a).div_const (σ ^ 2)
    have ht0 : HasDerivAt Real.tanh 1 (a * 0 / σ ^ 2) := by
      simpa [mul_zero, zero_div] using hasDerivAt_tanh_zero
    have hd2 := (ht0.comp (0 : ℝ) hlin).const_mul (τ * a / σ ^ 2)
    refine (hd1.sub hd2).congr_deriv ?_
    field_simp [hσ.ne']
  have hφ'_neg : 1 + τ / σ ^ 2 - τ * a ^ 2 / σ ^ 4 < 0 := by
    have hmul : 4 * σ ^ 4 < τ * ((2 * a) ^ 2 - 4 * σ ^ 2) := (div_lt_iff₀ hden_pos).mp hτ
    have hσ4 : 0 < σ ^ 4 := by positivity
    have hid : 1 + τ / σ ^ 2 - τ * a ^ 2 / σ ^ 4 =
        (4 * σ ^ 4 - τ * ((2 * a) ^ 2 - 4 * σ ^ 2)) / (4 * σ ^ 4) := by
      field_simp [hσ.ne']
      ring
    rw [hid]
    exact div_neg_of_neg_of_pos (by linarith) (by positivity)
  have hev : ∀ᶠ t : ℝ in nhdsWithin 0 (Set.Ioi 0),
      t⁻¹ • (φ (0 + t) - φ 0) < 0 :=
    hφ_deriv0.tendsto_slope_zero_right.eventually (Iio_mem_nhds hφ'_neg)
  haveI : (nhdsWithin (0 : ℝ) (Set.Ioi 0)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨t₁, ht₁_neg, ht₁_pos⟩ := (hev.and self_mem_nhdsWithin).exists
  have hφ_t₁ : φ t₁ < 0 := by
    simp only [zero_add, hφ_zero, sub_zero, smul_eq_mul] at ht₁_neg
    have hmul := mul_lt_mul_of_pos_left ht₁_neg ht₁_pos
    rwa [mul_zero, ← mul_assoc, mul_inv_cancel₀ ht₁_pos.ne', one_mul] at hmul
  let t₂ : ℝ := max (t₁ + 1) (τ * a / σ ^ 2 + 1)
  have ht₁_le_t₂ : t₁ ≤ t₂ := le_trans (by linarith) (le_max_left _ _)
  have ht₂_gt : τ * a / σ ^ 2 < t₂ := lt_of_lt_of_le (by linarith) (le_max_right _ _)
  have htanh_le1 : ∀ z : ℝ, Real.tanh z ≤ 1 := fun z => by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq,
      div_div_div_cancel_right₀ two_ne_zero, div_le_one (by positivity)]
    linarith [Real.exp_pos (-z)]
  have hφ_t₂ : 0 < φ t₂ := by
    dsimp only [φ]
    have hc_pos : 0 < τ * a / σ ^ 2 := div_pos (mul_pos hτ_pos ha_pos) (pow_pos hσ 2)
    have h1 : (τ * a / σ ^ 2) * Real.tanh (a * t₂ / σ ^ 2) ≤ τ * a / σ ^ 2 := by
      nlinarith [htanh_le1 (a * t₂ / σ ^ 2)]
    have h2 : t₂ ≤ (1 + τ / σ ^ 2) * t₂ := by
      have ht₂_pos : 0 < t₂ := lt_trans hc_pos ht₂_gt
      have hβ : 0 ≤ τ / σ ^ 2 := div_nonneg hτ_pos.le (sq_nonneg σ)
      nlinarith
    linarith
  have hcont_tanh : Continuous Real.tanh := by
    have heq : Real.tanh = fun z : ℝ => Real.sinh z / Real.cosh z :=
      funext Real.tanh_eq_sinh_div_cosh
    rw [heq]
    exact Real.continuous_sinh.div Real.continuous_cosh (fun z => (Real.cosh_pos z).ne')
  have hcont_φ : Continuous φ :=
    (continuous_const.mul continuous_id).sub
      (continuous_const.mul (hcont_tanh.comp ((continuous_const.mul continuous_id).div_const _)))
  have hmem : (0 : ℝ) ∈ Set.Icc (φ t₁) (φ t₂) := ⟨hφ_t₁.le, hφ_t₂.le⟩
  obtain ⟨t_pos, ht_mem, hφ_root⟩ :=
    intermediate_value_Icc ht₁_le_t₂ hcont_φ.continuousOn hmem
  have ht_pos_gt : 0 < t_pos := lt_of_lt_of_le ht₁_pos ht_mem.1
  refine ⟨t_pos, ht_pos_gt, ?_, ?_, symmetricTwoMode_reverse_euler_zero_fixed hσ he⟩
  · rw [heuler_ray t_pos, hφ_root, zero_smul]
  · rw [show -(t_pos • e) = (-t_pos) • e by rw [neg_smul],
      heuler_ray (-t_pos), hφ_neg, hφ_root, neg_zero, zero_smul]

/-- **Sharp Failure of Injectivity Beyond the Reverse Score-Euler Fold Wall:**
For `σ < a` and `τ > 4 σ⁴ / ((2a)² - 4σ²)`, the reverse Score-Euler map is NOT injective. -/
theorem symmetricTwoMode_reverse_euler_not_injective {σ a τ : ℝ} {e : E}
    (hσ : 0 < σ) (he : ‖e‖ = 1) (ha : σ < a)
    (hτ : 4 * σ ^ 4 / ((2 * a) ^ 2 - 4 * σ ^ 2) < τ) :
    ¬ Function.Injective
      (eulerStep (mixtureScore (![-(a • e), a • e] : Fin 2 → E) ![(1 / 2 : ℝ), (1 / 2 : ℝ)] σ) (-τ)) := by
  intro hinj
  obtain ⟨t_pos, ht_pos, h1, _, h0⟩ :=
    symmetricTwoMode_reverse_euler_fold_wall_witness hσ he ha hτ
  have heq : t_pos • e = 0 := hinj (h1.trans h0.symm)
  have hnorm : ‖t_pos • e‖ = 0 := by rw [heq, norm_zero]
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos ht_pos, he, mul_one] at hnorm
  exact ht_pos.ne' hnorm

end SymmetricTwoModeFoldWall

end

end SequenceOptim.Emergence.TweedieFisherScoreEulerWall
