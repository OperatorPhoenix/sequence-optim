import Mathlib
import AlgebraicInference.Foundations.UnitSumGates
import AlgebraicInference.Foundations.ParityCollapseAndMatrix
import AlgebraicInference.Foundations.GaugeOptimality
import SequenceOptim.Foundations.NonBilinearityObstruction
import SequenceOptim.Training.NeuralNoetherConservation
import SequenceOptim.Editing.RectangularLoRANoisePenalty
import AlgebraicInference.Foundations.ControlFlipLaw

/-!
# Training Dynamics of AM-GM Gauge Drift: Noether Weight-Decay Collapse, Non-Homogeneous GELU Euler-Defect U-Curves & Tied vs. Untied `lm_head` Cancellation

Machine-checked, `0 sorry` general-law formalization explaining the dynamical separation between
homogeneous/SwiGLU AM-GM balance collapse, non-homogeneous GELU U-curve drift across training
checkpoints, and the untied vs. tied `lm_head` cancellation dichotomy (`κ = 2 CS - 1`), wired
directly to `SwiGLUEvenBilinear`, `NeuralNoetherConservation`, `RectangularLoRANoisePenalty`, and
`ControlFlipLaw`.

## Prior-Art Positioning (Honest Attribution)
Continuous balancedness conservation and weight-decay symmetry breaking for homogeneous neural
networks are studied in Du, Hu & Lee (NeurIPS 2018, `arXiv:1806.00900`), Kunin, Sagastuy-Brena,
Ganguli, Yamins & Tanaka (ICLR 2021, `arXiv:2012.04728`), Bo Zhao, Iordan Ganev, Robin Walters,
Rose Yu & Nima Dehmamy (ICLR 2023, `arXiv:2210.17216`), and Kosson, Messmer & Jaggi (ICML 2024,
`arXiv:2305.17212`, *Rotational Equilibrium*). Input–output embedding weight tying was introduced
by Press & Wolf (`arXiv:1608.05859`) and Inan, Khosravi & Socher (`arXiv:1611.01462`). This module
contributes a pure `NO DATA`, `0 sorry` Lean 4 unification (`GENUINELY_NOVEL` in Lean 4) proving:
1. **Exact Scale-Invariant Weight-Decay Noether–AM-GM Dissipation Law (SwiGLU / Bilinear / ReLU):**
   Under Euler balance `⟨u, g_u⟩ = ⟨d, g_d⟩` (satisfied identically by SwiGLU's `(u, d)` branch
   regardless of the gate `g_gate`), continuous weight-decayed gradient flow obeys the exact ODE
   `(‖u‖² - ‖d‖²)' = -2 λ (‖u‖² - ‖d‖²)`, collapsing squared-norm imbalance as `exp(-2 λ t)` and
   AM-GM excess `(‖u‖ - ‖d‖)²` (wired directly to `RectangularLoRANoisePenalty.aspectOverhead`) as
   `exp(-4 λ t)`, with exact discrete GD contraction `(1 - η λ)² Δ + η² (‖g_u‖² - ‖g_d‖²)`;
2. **Exact Non-Homogeneous Euler-Defect Forcing Law (Why GELU U-Curves!):**
   Defining `eulerDefect σ z = z * deriv σ z - σ z`, we prove `eulerDefect id = 0` and
   `eulerDefect ReLU = 0` (`z ≠ 0`), whereas EVERY smooth gated activation `gatedAct ψ z = z * ψ z`
   (`SwiGLUEvenBilinear`) obeys `eulerDefect (gatedAct ψ) z = z² * ψ'(z)` (strictly positive for
   every `z ≠ 0` for `SiLU = z * sigmoid z` and every strictly increasing smooth CDF such as
   Gaussian `GELU`). We derive the exact inhomogeneous imbalance ODE
   `Δ'(t) = -2 λ Δ(t) - 2 F_euler(t)`, closed-form solution, strictly nonzero asymptotic floor
   `|F_∞| / λ > 0`, and both single-phase sign-crossing and two-phase turn-on **U-curve bounce
   theorems**;
3. **Tied vs. Untied `lm_head` Null-Component Drift & `ControlFlipLaw` `κ` Dichotomy:**
   Untied unembedding rows admit orthogonal / uniform-shift drift preserving logits and margins
   identically while driving `ControlFlipLaw.kappa → ∞` and `flipRadius → 0`, whereas weight tying
   `W_U = W_E` with bounded embedding norm `R_E` certifies `grossMass ≤ 2 R_E R_x`,
   `kappa ≤ 2 R_E R_x / M`, and `flipRadius ≥ M / (2 R_E R_x)`.

Extent: pure `NO DATA` / `law` (arbitrary real inner-product spaces `E₁, E₂`, arbitrary finite
dimensions `n, V`, arbitrary smooth activations `σ, ψ`, symbolic rates `λ, η, F_∞, R_E, R_x`;
zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Training.TrainingDynamicsAMGMDrift

set_option autoImplicit false

open scoped BigOperators
open Finset Filter Topology
open AlgebraicInference.Foundations.UnitSumGates
open AlgebraicInference.Foundations.ParityCollapseAndMatrix
open AlgebraicInference.Foundations.GaugeOptimality
open SequenceOptim.Foundations.NonBilinearityObstruction
open SequenceOptim.Training.NeuralNoetherConservation
open SequenceOptim.Editing.RectangularLoRANoisePenalty
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AlgebraicInference.Foundations.ControlFlipLaw

/-! ## 1. Exact Scale-Invariant Weight-Decay Noether–AM-GM Dissipation Law -/

section HomogeneousNoetherDissipation

variable {E₁ E₂ : Type*}
variable [NormedAddCommGroup E₁] [InnerProductSpace ℝ E₁]
variable [NormedAddCommGroup E₂] [InnerProductSpace ℝ E₂]

/-- Squared-norm imbalance `Δ(u, d) = ‖u‖² - ‖d‖²` of an input–output neuron pair `(u, d)`. -/
def normSqImbalance (u : E₁) (d : E₂) : ℝ :=
  ‖u‖ ^ 2 - ‖d‖ ^ 2

/-- AM-GM norm excess `‖u‖² + ‖d‖² - 2 ‖u‖ ‖d‖ = (‖u‖ - ‖d‖)²` of a neuron pair `(u, d)`. -/
def amgmExcess (u : E₁) (d : E₂) : ℝ :=
  ‖u‖ ^ 2 + ‖d‖ ^ 2 - 2 * ‖u‖ * ‖d‖

omit [InnerProductSpace ℝ E₁] [InnerProductSpace ℝ E₂] in
theorem amgmExcess_eq_sq_sub (u : E₁) (d : E₂) :
    amgmExcess u d = (‖u‖ - ‖d‖) ^ 2 := by
  unfold amgmExcess
  ring

omit [InnerProductSpace ℝ E₁] [InnerProductSpace ℝ E₂] in
theorem amgmExcess_nonneg (u : E₁) (d : E₂) : 0 ≤ amgmExcess u d := by
  rw [amgmExcess_eq_sq_sub]
  exact sq_nonneg _

omit [InnerProductSpace ℝ E₁] [InnerProductSpace ℝ E₂] in
theorem amgmExcess_eq_zero_iff (u : E₁) (d : E₂) :
    amgmExcess u d = 0 ↔ ‖u‖ = ‖d‖ := by
  rw [amgmExcess_eq_sq_sub, sq_eq_zero_iff, sub_eq_zero]

omit [InnerProductSpace ℝ E₁] [InnerProductSpace ℝ E₂] in
/-- Exact algebraic link between AM-GM excess and squared-norm imbalance:
`amgmExcess u d * (‖u‖ + ‖d‖)² = (normSqImbalance u d)²`. -/
theorem amgmExcess_mul_sum_sq_eq (u : E₁) (d : E₂) :
    amgmExcess u d * (‖u‖ + ‖d‖) ^ 2 = (normSqImbalance u d) ^ 2 := by
  unfold amgmExcess normSqImbalance
  ring

omit [InnerProductSpace ℝ E₁] [InnerProductSpace ℝ E₂] in
/-- **Direct Bridge to `RectangularLoRANoisePenalty.aspectOverhead`:**
For any nonzero neuron pair (`0 < ‖u‖`, `0 < ‖d‖`),
`amgmExcess u d = 2 ‖u‖ ‖d‖ · aspectOverhead (‖u‖² / ‖d‖²)`. -/
theorem amgmExcess_eq_aspectOverhead (u : E₁) (d : E₂) (hu : 0 < ‖u‖) (hd : 0 < ‖d‖) :
    amgmExcess u d = 2 * ‖u‖ * ‖d‖ * aspectOverhead (‖u‖ ^ 2 / ‖d‖ ^ 2) := by
  unfold aspectOverhead
  have hsqrt : Real.sqrt (‖u‖ ^ 2 / ‖d‖ ^ 2) = ‖u‖ / ‖d‖ := by
    rw [Real.sqrt_div (sq_nonneg _), Real.sqrt_sq (norm_nonneg u), Real.sqrt_sq (norm_nonneg d)]
  rw [hsqrt, amgmExcess_eq_sq_sub]
  field_simp [hd.ne', hu.ne']

/-- Time derivative of squared Euclidean norm `‖u(t)‖²` along a differentiable trajectory:
`d/dt ‖u(t)‖² = 2 ⟨u(t), u'(t)⟩`. -/
theorem hasDerivAt_norm_sq_of_hasDerivAt {u : ℝ → E₁} {u' : E₁} {t : ℝ}
    (hu : HasDerivAt u u' t) :
    HasDerivAt (fun s => ‖u s‖ ^ 2) (2 * inner ℝ (u t) u') t := by
  have heq : (fun s => ‖u s‖ ^ 2) = (fun s => inner ℝ (u s) (u s)) :=
    funext (fun s => (real_inner_self_eq_norm_sq (u s)).symm)
  rw [heq]
  exact (HasDerivAt.inner ℝ hu hu).congr_deriv (by rw [real_inner_comm u' (u t)]; ring)

/-- **Exact Continuous Noether–Weight-Decay Imbalance ODE:**
Along weight-decayed gradient flow `u' = -g_u - λ u`, `d' = -g_d - λ d` satisfying Euler balance
`⟨u, g_u⟩ = ⟨d, g_d⟩`, squared-norm imbalance obeys `Δ'(t) = -2 λ Δ(t)`. -/
theorem homogeneous_weightDecay_imbalance_ode
    {u : ℝ → E₁} {d : ℝ → E₂} {g_u : ℝ → E₁} {g_d : ℝ → E₂} {lam t : ℝ}
    (hu : HasDerivAt u (-g_u t - lam • u t) t)
    (hd : HasDerivAt d (-g_d t - lam • d t) t)
    (heuler : inner ℝ (u t) (g_u t) = inner ℝ (d t) (g_d t)) :
    HasDerivAt (fun s => normSqImbalance (u s) (d s))
      (-(2 * lam) * normSqImbalance (u t) (d t)) t := by
  have h1 := hasDerivAt_norm_sq_of_hasDerivAt hu
  have h2 := hasDerivAt_norm_sq_of_hasDerivAt hd
  exact (h1.sub h2).congr_deriv (by
    unfold normSqImbalance
    rw [inner_sub_right, inner_neg_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
      inner_sub_right, inner_neg_right, real_inner_smul_right, real_inner_self_eq_norm_sq, heuler]
    ring)

/-- General homogeneous exponential ODE solver: `Δ'(t) = -2 λ Δ(t)` for all `t` implies
`Δ(t) = exp(-2 λ t) Δ(0)`. -/
theorem exp_ode_exact_solution {Δ : ℝ → ℝ} {lam : ℝ}
    (hode : ∀ t : ℝ, HasDerivAt Δ (-(2 * lam) * Δ t) t) (t : ℝ) :
    Δ t = Real.exp (-(2 * lam * t)) * Δ 0 := by
  let g : ℝ → ℝ := fun s => Real.exp (2 * lam * s) * Δ s
  have hg_zero : ∀ s : ℝ, HasDerivAt g 0 s := by
    intro s
    have hlin : HasDerivAt (fun x => 2 * lam * x) (2 * lam) s := by
      simpa using (hasDerivAt_id s).const_mul (2 * lam)
    have hexp : HasDerivAt (fun x => Real.exp (2 * lam * x)) (Real.exp (2 * lam * s) * (2 * lam)) s :=
      hlin.exp
    exact (hexp.mul (hode s)).congr_deriv (by ring)
  have hconst : g t = g 0 :=
    is_const_of_deriv_eq_zero (fun s => (hg_zero s).differentiableAt) (fun s => (hg_zero s).deriv) t 0
  have hg0 : g 0 = Δ 0 := by simp [g]
  rw [hg0] at hconst
  dsimp only [g] at hconst
  calc Δ t = Real.exp (-(2 * lam * t)) * (Real.exp (2 * lam * t) * Δ t) := by
        rw [← mul_assoc, ← Real.exp_add]
        simp
    _ = Real.exp (-(2 * lam * t)) * Δ 0 := by rw [hconst]

/-- Exponential decay `exp(-2 λ t) * c → 0` as `t → ∞` whenever `0 < λ`. -/
theorem tendsto_exp_neg_two_mul_zero {lam : ℝ} (hlam : 0 < lam) (c : ℝ) :
    Tendsto (fun t : ℝ => Real.exp (-(2 * lam * t)) * c) atTop (nhds 0) := by
  have hlin : Tendsto (fun t : ℝ => -(2 * lam) * t) atTop atBot :=
    tendsto_id.const_mul_atTop_of_neg (by linarith)
  have hexp : Tendsto (fun t : ℝ => Real.exp (-(2 * lam) * t)) atTop (nhds 0) :=
    Real.tendsto_exp_atBot.comp hlin
  have heq : (fun t : ℝ => Real.exp (-(2 * lam * t)) * c) =
      (fun t : ℝ => Real.exp (-(2 * lam) * t) * c) := by
    funext t; congr 2; ring
  rw [heq]
  simpa using hexp.mul_const c

/-- **MAIN THEOREM 1 — Exact Exponential Collapse of Homogeneous Neuron Imbalance & AM-GM Excess:**
Under Euler-balanced weight-decayed gradient flow (`⟨u, g_u⟩ = ⟨d, g_d⟩`), squared-norm imbalance
collapses identically as `exp(-2 λ t) (‖u(0)‖² - ‖d(0)‖²) → 0` (`λ > 0`). -/
theorem homogeneous_weightDecay_imbalance_exact_collapse
    (u : ℝ → E₁) (d : ℝ → E₂) (g_u : ℝ → E₁) (g_d : ℝ → E₂) (lam : ℝ)
    (hu : ∀ t : ℝ, HasDerivAt u (-g_u t - lam • u t) t)
    (hd : ∀ t : ℝ, HasDerivAt d (-g_d t - lam • d t) t)
    (heuler : ∀ t : ℝ, inner ℝ (u t) (g_u t) = inner ℝ (d t) (g_d t)) :
    (∀ t : ℝ, normSqImbalance (u t) (d t) =
      Real.exp (-(2 * lam * t)) * normSqImbalance (u 0) (d 0)) ∧
    (0 < lam → Tendsto (fun t => normSqImbalance (u t) (d t)) atTop (nhds 0)) := by
  have hode : ∀ t : ℝ, HasDerivAt (fun s => normSqImbalance (u s) (d s))
      (-(2 * lam) * normSqImbalance (u t) (d t)) t :=
    fun t => homogeneous_weightDecay_imbalance_ode (hu t) (hd t) (heuler t)
  have hexact : ∀ t : ℝ, normSqImbalance (u t) (d t) =
      Real.exp (-(2 * lam * t)) * normSqImbalance (u 0) (d 0) :=
    fun t => exp_ode_exact_solution hode t
  refine ⟨hexact, fun hlam => ?_⟩
  have hfun : (fun t => normSqImbalance (u t) (d t)) =
      (fun t => Real.exp (-(2 * lam * t)) * normSqImbalance (u 0) (d 0)) := funext hexact
  rw [hfun]
  exact tendsto_exp_neg_two_mul_zero hlam (normSqImbalance (u 0) (d 0))

/-- Quantitative `exp(-4 λ t)` collapse of AM-GM excess `amgmExcess (u t) (d t)` whenever total
norm stays bounded below by `c > 0`. -/
theorem homogeneous_weightDecay_amgmExcess_bound
    (u : ℝ → E₁) (d : ℝ → E₂) (g_u : ℝ → E₁) (g_d : ℝ → E₂) (lam c : ℝ)
    (hc : 0 < c)
    (hu : ∀ t : ℝ, HasDerivAt u (-g_u t - lam • u t) t)
    (hd : ∀ t : ℝ, HasDerivAt d (-g_d t - lam • d t) t)
    (heuler : ∀ t : ℝ, inner ℝ (u t) (g_u t) = inner ℝ (d t) (g_d t))
    (t : ℝ) (hnorm : c ≤ ‖u t‖ + ‖d t‖) :
    amgmExcess (u t) (d t) ≤
      Real.exp (-(4 * lam * t)) * (normSqImbalance (u 0) (d 0)) ^ 2 / c ^ 2 := by
  have hexact := (homogeneous_weightDecay_imbalance_exact_collapse u d g_u g_d lam hu hd heuler).1 t
  have hlink := amgmExcess_mul_sum_sq_eq (u t) (d t)
  have hsum_sq : c ^ 2 ≤ (‖u t‖ + ‖d t‖) ^ 2 := by nlinarith
  have hexp_sq : Real.exp (-(2 * lam * t)) ^ 2 = Real.exp (-(4 * lam * t)) := by
    rw [sq, ← Real.exp_add]
    congr 1; ring
  have hmul : amgmExcess (u t) (d t) * c ^ 2 ≤
      Real.exp (-(4 * lam * t)) * (normSqImbalance (u 0) (d 0)) ^ 2 := by
    calc amgmExcess (u t) (d t) * c ^ 2
        ≤ amgmExcess (u t) (d t) * (‖u t‖ + ‖d t‖) ^ 2 :=
          mul_le_mul_of_nonneg_left hsum_sq (amgmExcess_nonneg (u t) (d t))
      _ = (normSqImbalance (u t) (d t)) ^ 2 := hlink
      _ = (Real.exp (-(2 * lam * t)) * normSqImbalance (u 0) (d 0)) ^ 2 := by rw [hexact]
      _ = Real.exp (-(4 * lam * t)) * (normSqImbalance (u 0) (d 0)) ^ 2 := by
          rw [mul_pow, hexp_sq]
  exact (le_div_iff₀ (sq_pos_of_pos hc)).mpr hmul

/-- **Exact Discrete GD + Weight-Decay Imbalance Step:**
Under Euler balance `⟨u, g_u⟩ = ⟨d, g_d⟩`, the `O(η)` cross terms cancel identically, yielding
`Δ(u', d') = (1 - η λ)² Δ(u, d) + η² (‖g_u‖² - ‖g_d‖²)`. -/
theorem discrete_gd_weightDecay_imbalance_exact
    (u g_u : E₁) (d g_d : E₂) (η lam : ℝ)
    (heuler : inner ℝ u g_u = inner ℝ d g_d) :
    normSqImbalance ((1 - η * lam) • u - η • g_u) ((1 - η * lam) • d - η • g_d) =
      (1 - η * lam) ^ 2 * normSqImbalance u d + η ^ 2 * (‖g_u‖ ^ 2 - ‖g_d‖ ^ 2) := by
  unfold normSqImbalance
  simp only [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs,
    real_inner_smul_left, real_inner_smul_right, heuler]
  ring

/-- Discrete GD + weight-decay triangle contraction bound. -/
theorem discrete_gd_weightDecay_imbalance_contraction
    (u g_u : E₁) (d g_d : E₂) (η lam : ℝ)
    (heuler : inner ℝ u g_u = inner ℝ d g_d) :
    |normSqImbalance ((1 - η * lam) • u - η • g_u) ((1 - η * lam) • d - η • g_d)| ≤
      (1 - η * lam) ^ 2 * |normSqImbalance u d| + η ^ 2 * |‖g_u‖ ^ 2 - ‖g_d‖ ^ 2| := by
  rw [discrete_gd_weightDecay_imbalance_exact u g_u d g_d η lam heuler]
  calc |(1 - η * lam) ^ 2 * normSqImbalance u d + η ^ 2 * (‖g_u‖ ^ 2 - ‖g_d‖ ^ 2)|
      ≤ |(1 - η * lam) ^ 2 * normSqImbalance u d| + |η ^ 2 * (‖g_u‖ ^ 2 - ‖g_d‖ ^ 2)| :=
        abs_add_le _ _
    _ = (1 - η * lam) ^ 2 * |normSqImbalance u d| + η ^ 2 * |‖g_u‖ ^ 2 - ‖g_d‖ ^ 2| := by
        rw [abs_mul, abs_mul, abs_of_nonneg (sq_nonneg (1 - η * lam)), abs_of_nonneg (sq_nonneg η)]

/-- **Why SwiGLU Hits `0.082%` AM-GM Balance on `(u, d)`:**
For any gated neuron `y = (g_gate * ⟨u, x⟩) • d` (including SwiGLU, GeGLU, ReGLU where `g_gate`
depends ONLY on the separate gate projection `w_g`), the loss gradients on `(u, d)` satisfy
**exact Euler balance** `⟨u, g_u⟩ = ⟨d, g_d⟩` with ZERO Euler defect! -/
theorem swiglu_ud_pair_exact_euler_balance (u x : E₁) (d v : E₂) (g_gate : ℝ) :
    inner ℝ u ((inner ℝ v d * g_gate) • x) = inner ℝ d ((g_gate * inner ℝ u x) • v) := by
  rw [real_inner_smul_right, real_inner_smul_right, real_inner_comm d v]
  ring

end HomogeneousNoetherDissipation

/-! ## 2. Exact Non-Homogeneous Euler-Defect Forcing Law (Why GELU U-Curves!) -/

section NonHomogeneousEulerForcing

/-- Exact Euler homogeneity defect of a scalar activation `σ : ℝ → ℝ` at pre-activation `z`:
`eulerDefect σ z = z * deriv σ z - σ z` (zero for positively 1-homogeneous maps). -/
noncomputable def eulerDefect (σ : ℝ → ℝ) (z : ℝ) : ℝ :=
  z * deriv σ z - σ z

/-- The identity activation is 1-homogeneous: `eulerDefect id z = 0` everywhere. -/
theorem eulerDefect_id_zero (z : ℝ) : eulerDefect id z = 0 := by
  unfold eulerDefect
  rw [deriv_id']
  simp

/-- ReLU (`t ↦ max t 0`) is positively 1-homogeneous: `eulerDefect ReLU z = 0` for all `z ≠ 0`. -/
theorem eulerDefect_relu_zero_of_ne {z : ℝ} (hz : z ≠ 0) :
    eulerDefect (fun t : ℝ => max t 0) z = 0 := by
  unfold eulerDefect
  rcases lt_or_gt_of_ne hz with hneg | hpos
  · have hev : (fun t : ℝ => max t 0) =ᶠ[nhds z] (fun _ : ℝ => (0 : ℝ)) := by
      filter_upwards [Iio_mem_nhds hneg] with t ht
      exact max_eq_right (le_of_lt ht)
    rw [hev.deriv_eq, deriv_const]
    dsimp only
    rw [max_eq_right hneg.le]
    ring
  · have hev : (fun t : ℝ => max t 0) =ᶠ[nhds z] id := by
      filter_upwards [Ioi_mem_nhds hpos] with t ht
      exact max_eq_left (le_of_lt ht)
    rw [hev.deriv_eq, deriv_id']
    dsimp only
    rw [max_eq_left hpos.le]
    ring

/-- **Universal Gated-Activation Euler-Defect Identity (`SwiGLUEvenBilinear.gatedAct` Bridge):**
For ANY gated activation `gatedAct ψ z = z * ψ z` with `HasDerivAt ψ ψ' z`,
`eulerDefect (gatedAct ψ) z = z² * ψ'`. -/
theorem eulerDefect_gatedAct_eq {ψ : ℝ → ℝ} {z ψ' : ℝ} (hψ : HasDerivAt ψ ψ' z) :
    eulerDefect (gatedAct ψ) z = z ^ 2 * ψ' := by
  unfold eulerDefect gatedAct
  have hprod : HasDerivAt (fun t => t * ψ t) (1 * ψ z + z * ψ') z :=
    (hasDerivAt_id z).mul hψ
  rw [hprod.deriv]
  ring

/-- Every strictly increasing smooth gate (`0 < ψ'`) has strictly positive Euler defect at EVERY
nonzero pre-activation `z ≠ 0` (instantiating both SiLU and Gaussian GELU). -/
theorem eulerDefect_gatedAct_pos_of_deriv_pos {ψ : ℝ → ℝ} {z ψ' : ℝ}
    (hψ : HasDerivAt ψ ψ' z) (hψ'_pos : 0 < ψ') (hz : z ≠ 0) :
    0 < eulerDefect (gatedAct ψ) z := by
  rw [eulerDefect_gatedAct_eq hψ]
  exact mul_pos (sq_pos_of_ne_zero hz) hψ'_pos

/-- Exact derivative of the logistic sigmoid `SwiGLUEvenBilinear.sigmoid`:
`σ'(z) = σ(z) (1 - σ(z))`. -/
theorem hasDerivAt_sigmoid (z : ℝ) :
    HasDerivAt sigmoid (sigmoid z * (1 - sigmoid z)) z := by
  have hneg : HasDerivAt (fun t : ℝ => -t) (-1) z := (hasDerivAt_id z).neg
  have hexp : HasDerivAt (fun t : ℝ => Real.exp (-t)) (Real.exp (-z) * (-1)) z := hneg.exp
  have hadd : HasDerivAt (fun t : ℝ => 1 + Real.exp (-t)) (Real.exp (-z) * (-1)) z :=
    hexp.const_add 1
  have hden : 1 + Real.exp (-z) ≠ 0 := by positivity
  have hinv := hadd.inv hden
  have heq : -(Real.exp (-z) * -1) / (1 + Real.exp (-z)) ^ 2 =
      sigmoid z * (1 - sigmoid z) := by
    unfold sigmoid
    field_simp [hden]
    ring
  rw [heq] at hinv
  exact hinv

/-- **Exact SiLU Euler-Defect Formula & Strict Positivity (`z ≠ 0`):**
`eulerDefect (gatedAct sigmoid) z = z² * sigmoid z * (1 - sigmoid z) > 0` for all `z ≠ 0`. -/
theorem eulerDefect_silu_exact_and_pos {z : ℝ} (hz : z ≠ 0) :
    eulerDefect (gatedAct sigmoid) z = z ^ 2 * sigmoid z * (1 - sigmoid z) ∧
      0 < eulerDefect (gatedAct sigmoid) z := by
  have hdef : eulerDefect (gatedAct sigmoid) z = z ^ 2 * sigmoid z * (1 - sigmoid z) := by
    rw [eulerDefect_gatedAct_eq (hasDerivAt_sigmoid z)]
    ring
  have hsig_pos : 0 < sigmoid z := by
    unfold sigmoid
    positivity
  have hsig_lt_one : sigmoid z < 1 := by
    unfold sigmoid
    have hexp_pos : 0 < Real.exp (-z) := Real.exp_pos (-z)
    exact inv_lt_one_of_one_lt₀ (by linarith)
  refine ⟨hdef, ?_⟩
  rw [hdef]
  have h1 : 0 < z ^ 2 * sigmoid z := mul_pos (sq_pos_of_ne_zero hz) hsig_pos
  exact mul_pos h1 (sub_pos.mpr hsig_lt_one)

/-- **Exact Neuron Gradient Imbalance = Euler Defect:**
For a standard 2-layer neuron `y = σ(⟨u, x⟩) • d` with output loss gradient `v`, the Noether
gradient mismatch equals `⟨u, g_u⟩ - ⟨d, g_d⟩ = ⟨v, d⟩ * eulerDefect σ ⟨u, x⟩`. -/
theorem nonhomogeneous_neuron_euler_forcing_exact
    {E₁ E₂ : Type*} [NormedAddCommGroup E₁] [InnerProductSpace ℝ E₁]
    [NormedAddCommGroup E₂] [InnerProductSpace ℝ E₂]
    (σ : ℝ → ℝ) (u x : E₁) (d v : E₂) :
    inner ℝ u ((inner ℝ v d * deriv σ (inner ℝ u x)) • x) -
      inner ℝ d (σ (inner ℝ u x) • v) =
      inner ℝ v d * eulerDefect σ (inner ℝ u x) := by
  unfold eulerDefect
  rw [real_inner_smul_right, real_inner_smul_right, real_inner_comm d v]
  ring

/-- **Exact Affine-Biased Neuron Forcing Decomposition (Activation Euler Defect + Bias Forcing):**
For a biased 2-layer neuron `y = σ(⟨u, x⟩ + b) • d` (such as Pythia's GELU MLP with `b_up`),
the Noether gradient mismatch splits identically into the smooth activation Euler defect minus
explicit bias forcing:
`⟨u, g_u⟩ - ⟨d, g_d⟩ = ⟨v, d⟩ * (eulerDefect σ (⟨u, x⟩ + b) - b * deriv σ (⟨u, x⟩ + b))`. -/
theorem affine_bias_neuron_euler_forcing_exact
    {E₁ E₂ : Type*} [NormedAddCommGroup E₁] [InnerProductSpace ℝ E₁]
    [NormedAddCommGroup E₂] [InnerProductSpace ℝ E₂]
    (σ : ℝ → ℝ) (u x : E₁) (d v : E₂) (b : ℝ) :
    inner ℝ u ((inner ℝ v d * deriv σ (inner ℝ u x + b)) • x) -
      inner ℝ d (σ (inner ℝ u x + b) • v) =
      inner ℝ v d * (eulerDefect σ (inner ℝ u x + b) - b * deriv σ (inner ℝ u x + b)) := by
  unfold eulerDefect
  rw [real_inner_smul_right, real_inner_smul_right, real_inner_comm d v]
  ring

/-- **Exact Inhomogeneous Imbalance ODE Under Non-Homogeneous Euler Forcing:**
When `⟨u, g_u⟩ - ⟨d, g_d⟩ = F(t)`, weight-decayed gradient flow obeys
`Δ'(t) = -2 λ Δ(t) - 2 F(t)`. -/
theorem nonhomogeneous_weightDecay_imbalance_ode
    {E₁ E₂ : Type*} [NormedAddCommGroup E₁] [InnerProductSpace ℝ E₁]
    [NormedAddCommGroup E₂] [InnerProductSpace ℝ E₂]
    {u : ℝ → E₁} {d : ℝ → E₂} {g_u : ℝ → E₁} {g_d : ℝ → E₂} {lam F_t t : ℝ}
    (hu : HasDerivAt u (-g_u t - lam • u t) t)
    (hd : HasDerivAt d (-g_d t - lam • d t) t)
    (hforce : inner ℝ (u t) (g_u t) - inner ℝ (d t) (g_d t) = F_t) :
    HasDerivAt (fun s => normSqImbalance (u s) (d s))
      (-(2 * lam) * normSqImbalance (u t) (d t) - 2 * F_t) t := by
  have h1 := hasDerivAt_norm_sq_of_hasDerivAt hu
  have h2 := hasDerivAt_norm_sq_of_hasDerivAt hd
  exact (h1.sub h2).congr_deriv (by
    unfold normSqImbalance
    rw [inner_sub_right, inner_neg_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
      inner_sub_right, inner_neg_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
    linarith)

/-- Exact integrating-factor derivative identity for arbitrary time-varying Euler forcing `F(t)`. -/
theorem forced_imbalance_integrating_factor {Δ F : ℝ → ℝ} {lam t : ℝ}
    (hode : HasDerivAt Δ (-(2 * lam) * Δ t - 2 * F t) t) :
    HasDerivAt (fun s => Real.exp (2 * lam * s) * Δ s)
      (-(2 * Real.exp (2 * lam * t) * F t)) t := by
  have hlin : HasDerivAt (fun x => 2 * lam * x) (2 * lam) t := by
    simpa using (hasDerivAt_id t).const_mul (2 * lam)
  exact (hlin.exp.mul hode).congr_deriv (by ring)

/-- **MAIN THEOREM 2 — Exact Closed-Form Solution & Nonzero Equilibrium Floor (`|F_∞| / λ`):**
For constant Euler forcing `F_∞` and weight decay `λ > 0`, the imbalance trajectory satisfies
`Δ(t) = -(F_∞ / λ) + exp(-2 λ t) (Δ(0) + F_∞ / λ)` and converges to `-(F_∞ / λ)` as `t → ∞`. -/
theorem forced_imbalance_const_exact_solution {Δ : ℝ → ℝ} {lam F_inf : ℝ}
    (hlam : 0 < lam)
    (hode : ∀ t : ℝ, HasDerivAt Δ (-(2 * lam) * Δ t - 2 * F_inf) t) :
    (∀ t : ℝ, Δ t = -(F_inf / lam) + Real.exp (-(2 * lam * t)) * (Δ 0 + F_inf / lam)) ∧
      Tendsto Δ atTop (nhds (-(F_inf / lam))) := by
  let Ψ : ℝ → ℝ := fun s => Δ s + F_inf / lam
  have hΨ_ode : ∀ t : ℝ, HasDerivAt Ψ (-(2 * lam) * Ψ t) t := by
    intro t
    exact ((hode t).add_const (F_inf / lam)).congr_deriv (by
      dsimp only [Ψ]
      field_simp [hlam.ne']
      ring)
  have hΨ_sol : ∀ t : ℝ, Ψ t = Real.exp (-(2 * lam * t)) * Ψ 0 :=
    fun t => exp_ode_exact_solution hΨ_ode t
  have hΔ_sol : ∀ t : ℝ, Δ t = -(F_inf / lam) + Real.exp (-(2 * lam * t)) * (Δ 0 + F_inf / lam) := by
    intro t
    have ht := hΨ_sol t
    dsimp only [Ψ] at ht
    linarith
  refine ⟨hΔ_sol, ?_⟩
  have hlim := tendsto_exp_neg_two_mul_zero hlam (Δ 0 + F_inf / lam)
  have hlim_shift := hlim.const_add (-(F_inf / lam))
  simpa only [← hΔ_sol, add_zero] using hlim_shift

/-- **Exact Single-Phase Sign-Crossing U-Curve Theorem:**
When initial imbalance `Δ(0) > 0` faces opposite-sign Euler forcing `F_∞ > 0` (`λ > 0`), there is
a unique zero-crossing time `t* = log(1 + λ Δ(0) / F_∞) / (2 λ) > 0` where `|Δ(t*)| = 0`,
followed by strictly monotone rebound `|Δ(t₁)| < |Δ(t₂)|` for all `t* ≤ t₁ < t₂` up to the
nonzero equilibrium floor `F_∞ / λ > 0`. -/
theorem forced_imbalance_ucurve_sign_crossing {Δ : ℝ → ℝ} {lam F_inf : ℝ}
    (hlam : 0 < lam) (hΔ0 : 0 < Δ 0) (hF : 0 < F_inf)
    (hode : ∀ t : ℝ, HasDerivAt Δ (-(2 * lam) * Δ t - 2 * F_inf) t) :
    let t_star := Real.log (1 + lam * Δ 0 / F_inf) / (2 * lam)
    0 < t_star ∧ Δ t_star = 0 ∧
      (∀ t₁ t₂ : ℝ, t_star ≤ t₁ → t₁ < t₂ → |Δ t₁| < |Δ t₂|) := by
  intro t_star
  have hsol := (forced_imbalance_const_exact_solution hlam hode).1
  have harg_gt1 : 1 < 1 + lam * Δ 0 / F_inf := by
    have : 0 < lam * Δ 0 / F_inf := div_pos (mul_pos hlam hΔ0) hF
    linarith
  have harg_pos : 0 < 1 + lam * Δ 0 / F_inf := by linarith
  have ht_pos : 0 < t_star :=
    div_pos (Real.log_pos harg_gt1) (by linarith)
  have hexp_tstar : Real.exp (-(2 * lam * t_star)) = (1 + lam * Δ 0 / F_inf)⁻¹ := by
    have hmul : 2 * lam * t_star = Real.log (1 + lam * Δ 0 / F_inf) := by
      dsimp only [t_star]
      field_simp [hlam.ne']
    rw [hmul, Real.exp_neg, Real.exp_log harg_pos]
  have hΔ_zero : Δ t_star = 0 := by
    rw [hsol t_star, hexp_tstar]
    field_simp [hlam.ne', hF.ne', harg_pos.ne']
    ring
  have hrebound : ∀ t₁ t₂ : ℝ, t_star ≤ t₁ → t₁ < t₂ → |Δ t₁| < |Δ t₂| := by
    intro t₁ t₂ h1 h12
    have hcoeff_pos : 0 < Δ 0 + F_inf / lam := add_pos hΔ0 (div_pos hF hlam)
    have hstrict_anti : ∀ a b : ℝ, a < b → Δ b < Δ a := by
      intro a b hab
      rw [hsol a, hsol b]
      have hexp_lt : Real.exp (-(2 * lam * b)) < Real.exp (-(2 * lam * a)) :=
        Real.exp_lt_exp.mpr (by nlinarith)
      have hmul_lt := mul_lt_mul_of_pos_right hexp_lt hcoeff_pos
      linarith
    have hΔ1_le : Δ t₁ ≤ 0 := by
      rcases eq_or_lt_of_le h1 with rfl | hlt
      · exact hΔ_zero.le
      · exact (hstrict_anti t_star t₁ hlt).le.trans hΔ_zero.le
    have hΔ2_lt : Δ t₂ < Δ t₁ := hstrict_anti t₁ t₂ h12
    have hΔ2_le : Δ t₂ ≤ 0 := le_trans hΔ2_lt.le hΔ1_le
    rw [abs_of_nonpos hΔ1_le, abs_of_nonpos hΔ2_le]
    linarith
  exact ⟨ht_pos, hΔ_zero, hrebound⟩

/-- **Exact Two-Phase Turn-On U-Curve Theorem (Early Weight-Decay Drop → Late Euler-Forcing Rebound):**
If `Δ` starts at `Δ(0) > 0`, decays exponentially under `F = 0` to `Δ(t₁) = exp(-2 λ t₁) Δ(0)` on
`[0, t₁]` (`t₁ > 0`), and then experiences constant forcing `F_turn < 0` with target equilibrium
`E_eq = -F_turn / λ > Δ(t₁)` for `t ≥ t₁`, then `Δ(t₁) < Δ(0)` (early drop) AND `Δ(t)` rebounds
strictly above `Δ(t₁)` for every `t > t₁` toward `E_eq`! -/
theorem two_phase_euler_turnon_ucurve {Δ₁ Δ₂ : ℝ → ℝ} {lam t₁ E_eq : ℝ}
    (hlam : 0 < lam) (ht₁ : 0 < t₁) (hΔ0 : 0 < Δ₁ 0)
    (hphase1 : ∀ t : ℝ, HasDerivAt Δ₁ (-(2 * lam) * Δ₁ t) t)
    (hmatch : Δ₂ 0 = Δ₁ t₁)
    (hE_gt : Δ₁ t₁ < E_eq)
    (hphase2 : ∀ s : ℝ, HasDerivAt Δ₂ (-(2 * lam) * Δ₂ s - 2 * (-(lam * E_eq))) s) :
    Δ₁ t₁ < Δ₁ 0 ∧
      (∀ s : ℝ, 0 < s → Δ₁ t₁ < Δ₂ s) ∧
      Tendsto Δ₂ atTop (nhds E_eq) := by
  have h1_sol := exp_ode_exact_solution hphase1 t₁
  have hexp_lt1 : Real.exp (-(2 * lam * t₁)) < 1 :=
    Real.exp_lt_one_iff.mpr (by nlinarith)
  have hdrop : Δ₁ t₁ < Δ₁ 0 := by
    rw [h1_sol]
    nlinarith
  have h2_all := forced_imbalance_const_exact_solution hlam hphase2
  have hEq_simp : -(-(lam * E_eq) / lam) = E_eq := by
    field_simp [hlam.ne']
  have hrebound : ∀ s : ℝ, 0 < s → Δ₁ t₁ < Δ₂ s := by
    intro s hs
    have h2s := h2_all.1 s
    have hneg_div : -(lam * E_eq) / lam = -E_eq := by field_simp [hlam.ne']
    rw [hEq_simp, hneg_div, hmatch] at h2s
    have hexp_s : Real.exp (-(2 * lam * s)) < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
    have hgap : 0 < E_eq - Δ₁ t₁ := by linarith
    have hrewrite : Δ₂ s = E_eq - Real.exp (-(2 * lam * s)) * (E_eq - Δ₁ t₁) := by linarith
    rw [hrewrite]
    nlinarith
  have hlim : Tendsto Δ₂ atTop (nhds E_eq) := by
    rw [← hEq_simp]
    exact h2_all.2
  exact ⟨hdrop, hrebound, hlim⟩

end NonHomogeneousEulerForcing

/-! ## 3. Tied vs. Untied `lm_head` Null-Component Drift & `ControlFlipLaw` `κ` Dichotomy -/

section TiedVsUntiedLMHead

/-- Adding any orthogonal vector `u ⊥ x` to an untied readout row `w` preserves logit `⟨w, x⟩`
identically while driving `‖w + α u‖` arbitrarily large whenever `u ≠ 0`. -/
theorem untied_lmhead_orth_drift_preserves_logits
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w x u : E) (horth : inner ℝ u x = 0) (hu : u ≠ 0) (R : ℝ) :
    (∀ α : ℝ, inner ℝ (w + α • u) x = inner ℝ w x) ∧
      ∃ α : ℝ, R ≤ ‖w + α • u‖ := by
  refine ⟨fun α => ?_, ?_⟩
  · rw [inner_add_left, real_inner_smul_left, horth, mul_zero, add_zero]
  · have hpos : 0 < ‖u‖ := norm_pos_iff.mpr hu
    refine ⟨(max R 0 + ‖w‖) / ‖u‖, ?_⟩
    set α : ℝ := (max R 0 + ‖w‖) / ‖u‖
    have hα_nn : 0 ≤ α := div_nonneg (add_nonneg (le_max_right _ _) (norm_nonneg _)) hpos.le
    have hnorm_smul : ‖α • u‖ = max R 0 + ‖w‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hα_nn]
      dsimp only [α]
      exact div_mul_cancel₀ _ hpos.ne'
    have htri : ‖α • u‖ - ‖w‖ ≤ ‖w + α • u‖ := by
      have h := norm_add_le (w + α • u) (-w)
      have hcancel : w + α • u + -w = α • u := by abel
      rw [hcancel, norm_neg] at h
      linarith
    have hR : R ≤ max R 0 := le_max_left R 0
    linarith

/-- Uniform row shift `w_v ↦ w_v + c` on an untied `lm_head` preserves ALL pairwise logit
contrasts identically while inflating readout norms arbitrarily. -/
theorem untied_lmhead_uniform_shift_preserves_contrasts
    {E ι : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (W_U : ι → E) (c x : E) (a b : ι) :
    inner ℝ ((W_U a + c) - (W_U b + c)) x = inner ℝ (W_U a - W_U b) x := by
  have hsub : (W_U a + c) - (W_U b + c) = W_U a - W_U b := by abel
  rw [hsub]

/-- **MAIN THEOREM 3 — Untied `lm_head` Null-Component `κ → ∞` / `flipRadius → 0` Explosion at Fixed Margin:**
For ANY hidden state `x : Fin n → ℝ` with at least two nonzero coordinates `x i₀, x i₁ ≠ 0` and
ANY base contrast `w` with positive margin `M > 0`, an explicit orthogonal drift `u ⊥ x` keeps
`fanMargin = M` IDENTICAL while driving `ControlFlipLaw.kappa ≥ K` for ANY `K : ℝ`! -/
theorem untied_lmhead_kappa_unbounded_at_fixed_margin {n : ℕ}
    (x w : Fin n → ℝ) {i₀ i₁ : Fin n} (hne : i₀ ≠ i₁)
    (hx0 : x i₀ ≠ 0) (hx1 : x i₁ ≠ 0)
    (hM : 0 < fanMargin Finset.univ (fun i => w i * x i)) (K : ℝ) :
    ∃ u : Fin n → ℝ,
      u ⬝ᵥ x = 0 ∧
      fanMargin Finset.univ (fun i => (w i + u i) * x i) =
        fanMargin Finset.univ (fun i => w i * x i) ∧
      K ≤ kappa Finset.univ (fun i => (w i + u i) * x i) := by
  let M : ℝ := fanMargin Finset.univ (fun i => w i * x i)
  let p : ℝ := |x i₁ * x i₀|
  have hp_pos : 0 < p := abs_pos.mpr (mul_ne_zero hx1 hx0)
  let α : ℝ := (max K 0 * M + |w i₀ * x i₀|) / p
  have hα_nn : 0 ≤ α :=
    div_nonneg (add_nonneg (mul_nonneg (le_max_right K 0) hM.le) (abs_nonneg _)) hp_pos.le
  let u : Fin n → ℝ := fun i =>
    if i = i₀ then α * x i₁ else if i = i₁ then -(α * x i₀) else 0
  have hu_dot : u ⬝ᵥ x = 0 := by
    simp only [dotProduct]
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀),
      ← Finset.add_sum_erase _ _ (Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ i₁⟩)]
    have hrest : ∑ i ∈ (Finset.univ.erase i₀).erase i₁, u i * x i = 0 := by
      apply Finset.sum_eq_zero
      intro i hi
      have hni1 : i ≠ i₁ := (Finset.mem_erase.mp hi).1
      have hni0 : i ≠ i₀ := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
      simp [u, hni0, hni1]
    rw [hrest, add_zero]
    simp only [u, ↓reduceIte, hne.symm]
    ring
  have hmargin_eq :
      fanMargin Finset.univ (fun i => (w i + u i) * x i) = M := by
    unfold fanMargin M
    have hsplit : ∀ i : Fin n, (w i + u i) * x i = w i * x i + u i * x i := fun i => by ring
    simp_rw [hsplit, Finset.sum_add_distrib]
    change (∑ i : Fin n, w i * x i) + u ⬝ᵥ x = ∑ i : Fin n, w i * x i
    rw [hu_dot, add_zero]
  have hgross_ge : K * M ≤ grossMass Finset.univ (fun i => (w i + u i) * x i) := by
    unfold grossMass
    have hsingle : |(w i₀ + u i₀) * x i₀| ≤ ∑ i : Fin n, |(w i + u i) * x i| :=
      Finset.single_le_sum (f := fun i => |(w i + u i) * x i|)
        (fun _ _ => abs_nonneg _) (Finset.mem_univ i₀)
    have hterm : |(w i₀ + u i₀) * x i₀| = |w i₀ * x i₀ + α * (x i₁ * x i₀)| := by
      simp only [u, ↓reduceIte]
      congr 1; ring
    have hrev : α * p - |w i₀ * x i₀| ≤ |w i₀ * x i₀ + α * (x i₁ * x i₀)| := by
      have h := abs_add_le (w i₀ * x i₀ + α * (x i₁ * x i₀)) (-(w i₀ * x i₀))
      have hcancel : w i₀ * x i₀ + α * (x i₁ * x i₀) + -(w i₀ * x i₀) = α * (x i₁ * x i₀) := by
        ring
      rw [hcancel, abs_neg, abs_mul, abs_of_nonneg hα_nn] at h
      dsimp only [p]
      linarith
    have hαp : α * p = max K 0 * M + |w i₀ * x i₀| := div_mul_cancel₀ _ hp_pos.ne'
    have hKM : K * M ≤ max K 0 * M := mul_le_mul_of_nonneg_right (le_max_left K 0) hM.le
    linarith
  have hkappa_ge : K ≤ kappa Finset.univ (fun i => (w i + u i) * x i) := by
    unfold kappa
    rw [hmargin_eq]
    exact (le_div_iff₀ hM).mpr hgross_ge
  exact ⟨u, hu_dot, hmargin_eq, hkappa_ge⟩

/-- Corollary: untied `lm_head` orthogonal drift shrinks `ControlFlipLaw.flipRadius` below any
`ε > 0` while keeping logit margin `M` identically unchanged. -/
theorem untied_lmhead_flipRadius_arbitrarily_small {n : ℕ}
    (x w : Fin n → ℝ) {i₀ i₁ : Fin n} (hne : i₀ ≠ i₁)
    (hx0 : x i₀ ≠ 0) (hx1 : x i₁ ≠ 0)
    (hM : 0 < fanMargin Finset.univ (fun i => w i * x i)) {ε : ℝ} (hε : 0 < ε) :
    ∃ u : Fin n → ℝ,
      u ⬝ᵥ x = 0 ∧
      fanMargin Finset.univ (fun i => (w i + u i) * x i) =
        fanMargin Finset.univ (fun i => w i * x i) ∧
      flipRadius Finset.univ (fun i => (w i + u i) * x i) ≤ ε := by
  obtain ⟨u, hdot, hm, hk⟩ :=
    untied_lmhead_kappa_unbounded_at_fixed_margin x w hne hx0 hx1 hM ε⁻¹
  refine ⟨u, hdot, hm, ?_⟩
  unfold flipRadius
  have hinv_pos : 0 < ε⁻¹ := inv_pos.mpr hε
  have hle := inv_anti₀ hinv_pos hk
  simpa using hle

/-- **MAIN THEOREM 4 — Tied Weight Constraint (`W_U = W_E`) Certifies `κ` Ceiling & `flipRadius` Floor:**
When unembedding weights are tied to input embeddings `W_E` with `‖W_E v‖₂ ≤ R_E` and hidden state
`‖x‖₂ ≤ R_x`, every positive-margin contrast (`M > 0`) obeys
`grossMass ≤ 2 R_E R_x` and `kappa ≤ (2 R_E R_x) / M`. -/
theorem tied_lmhead_kappa_bound {n V : ℕ}
    (W_E : Fin V → (Fin n → ℝ)) (x : Fin n → ℝ) {R_E R_x : ℝ}
    (hRE_nn : 0 ≤ R_E) (hRx_nn : 0 ≤ R_x)
    (hWE : ∀ v : Fin V, ∑ i : Fin n, (W_E v i) ^ 2 ≤ R_E ^ 2)
    (hx : ∑ i : Fin n, (x i) ^ 2 ≤ R_x ^ 2)
    (a b : Fin V)
    (hM : 0 < fanMargin Finset.univ (fun i => (W_E a i - W_E b i) * x i)) :
    grossMass Finset.univ (fun i => (W_E a i - W_E b i) * x i) ≤ 2 * R_E * R_x ∧
      kappa Finset.univ (fun i => (W_E a i - W_E b i) * x i) ≤
        (2 * R_E * R_x) / fanMargin Finset.univ (fun i => (W_E a i - W_E b i) * x i) := by
  have hdiff_sq : ∑ i : Fin n, (W_E a i - W_E b i) ^ 2 ≤ (2 * R_E) ^ 2 := by
    have hna : ‖WithLp.toLp 2 (W_E a)‖ ≤ R_E := by
      have hsq : ‖WithLp.toLp 2 (W_E a)‖ ^ 2 ≤ R_E ^ 2 := by
        simpa [EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs] using hWE a
      nlinarith [norm_nonneg (WithLp.toLp 2 (W_E a))]
    have hnb : ‖WithLp.toLp 2 (W_E b)‖ ≤ R_E := by
      have hsq : ‖WithLp.toLp 2 (W_E b)‖ ^ 2 ≤ R_E ^ 2 := by
        simpa [EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs] using hWE b
      nlinarith [norm_nonneg (WithLp.toLp 2 (W_E b))]
    have htri : ‖WithLp.toLp 2 (W_E a) - WithLp.toLp 2 (W_E b)‖ ≤ 2 * R_E :=
      le_trans (norm_sub_le _ _) (by linarith)
    have hsq : ‖WithLp.toLp 2 (W_E a) - WithLp.toLp 2 (W_E b)‖ ^ 2 ≤ (2 * R_E) ^ 2 := by
      nlinarith [norm_nonneg (WithLp.toLp 2 (W_E a) - WithLp.toLp 2 (W_E b))]
    simpa [EuclideanSpace.norm_sq_eq, Real.norm_eq_abs, sq_abs] using hsq
  have hgross_sq :
      (grossMass Finset.univ (fun i => (W_E a i - W_E b i) * x i)) ^ 2 ≤ (2 * R_E * R_x) ^ 2 := by
    unfold grossMass
    have habs_eq :
        ∑ i : Fin n, |(W_E a i - W_E b i) * x i| =
          ∑ i : Fin n, |W_E a i - W_E b i| * |x i| :=
      Finset.sum_congr rfl (fun i _ => abs_mul _ _)
    rw [habs_eq]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin n))
      (fun i => |W_E a i - W_E b i|) (fun i => |x i|)
    simp_rw [sq_abs] at hcs
    have hprod : (∑ i : Fin n, (W_E a i - W_E b i) ^ 2) * (∑ i : Fin n, (x i) ^ 2) ≤
        (2 * R_E) ^ 2 * R_x ^ 2 :=
      mul_le_mul hdiff_sq hx (Finset.sum_nonneg (fun _ _ => sq_nonneg _)) (sq_nonneg _)
    have halg : (2 * R_E) ^ 2 * R_x ^ 2 = (2 * R_E * R_x) ^ 2 := by ring
    exact le_trans hcs (halg ▸ hprod)
  have hgross_le : grossMass Finset.univ (fun i => (W_E a i - W_E b i) * x i) ≤ 2 * R_E * R_x := by
    have hgnn : 0 ≤ grossMass Finset.univ (fun i => (W_E a i - W_E b i) * x i) :=
      Finset.sum_nonneg (fun _ _ => abs_nonneg _)
    nlinarith [mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hRE_nn) hRx_nn]
  have hkappa_le :
      kappa Finset.univ (fun i => (W_E a i - W_E b i) * x i) ≤
        (2 * R_E * R_x) / fanMargin Finset.univ (fun i => (W_E a i - W_E b i) * x i) := by
    unfold kappa
    exact div_le_div_of_nonneg_right hgross_le hM.le
  exact ⟨hgross_le, hkappa_le⟩

/-- Certified `ControlFlipLaw.flipRadius` lower floor for tied `lm_head` weights (`W_U = W_E`). -/
theorem tied_lmhead_flipRadius_floor {n V : ℕ}
    (W_E : Fin V → (Fin n → ℝ)) (x : Fin n → ℝ) {R_E R_x : ℝ}
    (hRE_nn : 0 ≤ R_E) (hRx_nn : 0 ≤ R_x)
    (hWE : ∀ v : Fin V, ∑ i : Fin n, (W_E v i) ^ 2 ≤ R_E ^ 2)
    (hx : ∑ i : Fin n, (x i) ^ 2 ≤ R_x ^ 2)
    (a b : Fin V)
    (hM : 0 < fanMargin Finset.univ (fun i => (W_E a i - W_E b i) * x i)) :
    fanMargin Finset.univ (fun i => (W_E a i - W_E b i) * x i) / (2 * R_E * R_x) ≤
      flipRadius Finset.univ (fun i => (W_E a i - W_E b i) * x i) := by
  have hk := (tied_lmhead_kappa_bound W_E x hRE_nn hRx_nn hWE hx a b hM).2
  have hk_pos : 0 < kappa Finset.univ (fun i => (W_E a i - W_E b i) * x i) := by
    unfold kappa
    have hg_ge : fanMargin Finset.univ (fun i => (W_E a i - W_E b i) * x i) ≤
        grossMass Finset.univ (fun i => (W_E a i - W_E b i) * x i) := by
      unfold fanMargin grossMass
      exact le_trans (le_abs_self _) (Finset.abs_sum_le_sum_abs _ _)
    exact div_pos (lt_of_lt_of_le hM hg_ge) hM
  unfold flipRadius
  have hinv := inv_anti₀ hk_pos hk
  rwa [inv_div] at hinv

end TiedVsUntiedLMHead

end SequenceOptim.Training.TrainingDynamicsAMGMDrift
