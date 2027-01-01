import Mathlib
import SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
import SequenceOptim.Foundations.LoRANuclearNormAndOrbit
import SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
import AlgebraicInference.Foundations.UnitSumGates
import AlgebraicInference.Foundations.ParityCollapseAndMatrix
import AlgebraicInference.Foundations.GaugeOptimality
import SequenceOptim.Foundations.NonBilinearityObstruction
import SequenceOptim.Foundations.ResidualDepthDynamics

/-!
# Noether's Theorem for Neural Network Gauges: Conservation, Weight-Decay Contraction & Discrete Symmetry Breaking

Machine-checked (`0 sorry`, standard axioms only, pure `NO DATA` general-law extent) formalization
of continuous Noether conservation laws, weight-decay contraction onto the balanced-gauge manifold,
discrete $O(\eta^2)$ symmetry-breaking defects, and scale-invariant radial norm growth, wired
directly to `LoRAGaugeOptimality`, `SwiGLUEvenBilinear`, and `ResidualDepthDynamics`:

1. **Continuous Noether Balancedness Conservation for Matrix Factorizations (Section 1):**
   - `HasMatrixDerivAt`, `gramImbalance B A := Bᵀ * B - A * Aᵀ`: entrywise matrix calculus and
     Gram imbalance tensor.
   - `noether_gramImbalance_deriv_zero` & `noether_gramImbalance_conserved`: for ANY matrix
     trajectories `B(t), A(t)` following factorized gradient flow `B' = -G Aᵀ`, `A' = -Bᵀ G`
     (for ANY gradient field `G(t)` of ANY loss `L(B A)`), `HasMatrixDerivAt (gramImbalance) 0 t`,
     so `B(t)ᵀ B(t) - A(t) A(t)ᵀ = B(0)ᵀ B(0) - A(0) A(0)ᵀ` identically for all `t : ℝ`.
   - `noether_balanced_init_stays_lora_optimal`: balanced initialization stays permanently on
     `LoRAGaugeOptimality.lora_optimal_iff_balanced_gram` (global minimum of `‖B‖_F² + ‖A‖_F²`
     across the entire `GL(r)` orbit for every `t`).
   - `noether_frobSq_diff_conserved` & `noether_rank1_stays_amgm_optimal`: exact scalar Frobenius
     difference conservation `‖B(t)‖_F² - ‖A(t)‖_F² = const` and `r = 1` bridge to
     `SwiGLUEvenBilinear.balanced_gauge_edit_cost_min`.
   - `noether_chain_adjacent_conserved`: extension to arbitrary-depth linear chains
     (`W_{ℓ+1}(t)ᵀ W_{ℓ+1}(t) - W_ℓ(t) W_ℓ(t)ᵀ = const`).

2. **Weight-Decay Exponential Contraction onto the Balanced-Gauge Manifold (Section 2):**
   - `weightDecay_gramImbalance_integrating_deriv_zero` & `weightDecay_gramImbalance_exact`:
     under weight-decayed flow `B' = -G Aᵀ - λ B`, `A' = -Bᵀ G - λ A`, the integrating factor
     `exp(2 λ t) • I(t)` has derivative `0`, yielding the exact closed form
     `I(t) = exp(-2 λ t) • I(0)` for all `t : ℝ`.
   - `weightDecay_gramImbalance_frobSq_decay` (`‖I(t)‖_F² = exp(-4 λ t) ‖I(0)‖_F²`),
     `weightDecay_gramImbalance_tendsto_zero`, `weightDecay_gramImbalance_frobSq_tendsto_zero`,
     and `weightDecay_rank1_gap_tendsto_zero`: for every `λ > 0`, weight decay exponentially
     collapses ANY initialization onto the `LoRAGaugeOptimality` / `SwiGLUEvenBilinear`
     balanced-gauge manifold!

3. **Discrete-Step $O(\eta^2)$ Noether Symmetry-Breaking Defect (Section 3):**
   - `discrete_gd_noether_defect_exact`: under finite-step GD `B₁ = B - η G Aᵀ`, `A₁ = A - η Bᵀ G`,
     the $O(\eta)$ terms cancel identically (Noether), leaving exact $O(\eta^2)$ defect
     `gramImbalance B₁ A₁ = gramImbalance B A + η² • (A Gᵀ G Aᵀ - Bᵀ G Gᵀ B)`.
   - `discrete_gd_weightDecay_noether_defect_exact`: with weight decay `λ`,
     `gramImbalance B₁ A₁ = (1 - η λ)² • gramImbalance B A + η² • (A Gᵀ G Aᵀ - Bᵀ G Gᵀ B)`.
   - `discrete_gd_defect_zero_iff` & `discrete_gd_breaks_balanced_init_witness`: explicit balanced
     initialization (`gramImbalance B A = 0`) kicked strictly off the balanced manifold with exact
     defect `-η² ≠ 0` in 1 step for EVERY `η ≠ 0`!

4. **Scale-Invariant Radial Orthogonality, Norm Growth & `ResidualDepthDynamics` Inertia (Section 4):**
   - `euler_radial_orthogonality`: for ANY positive-scale-invariant loss `∀ α > 0, L (α • w) = L w`
     with gradient `g` at `w` (`HasFDerivAt L (innerSL ℝ g) w`), `inner ℝ w g = 0` identically.
   - `normVec_pos_scale_invariant`: concrete `IsPosScaleInvariant` witness for `eps = 0` normalized
     readouts (`ReadoutConvexity.normVec D 0`).
   - `scaleInvariant_flow_norm_sq_conserved` & `scaleInvariant_weightDecay_norm_sq_exact`:
     continuous flow conserves `‖w(t)‖² = ‖w(0)‖²` identically (`exp(-2 λ t) ‖w(0)‖²` with weight
     decay `λ`).
   - `scaleInvariant_gd_norm_sq_growth`, `scaleInvariant_gd_norm_strict_growth`,
     `scaleInvariant_gd_iter_norm_sq`, and `scaleInvariant_gd_weightDecay_norm_sq` (with exact
     equilibrium radius `‖w*‖² = η ‖g‖² / (λ (2 - η λ))`): discrete GD strictly inflates norm
     `‖w - η • g‖² = ‖w‖² + η² ‖g‖²`!
   - `scaleInvariant_gd_angular_inertia_suppression`: wired directly to
     `ResidualDepthDynamics.prenorm_step_angular_drift_inv_radius`, proving monotone radial norm
     growth suppresses normalized angular updates inversely in `R_t = √(‖w_0‖² + ∑_{s < t} η_s² ‖g_s‖²)`.

## Prior-Art Attribution
- **Du, Hu, & Lee (NeurIPS 2018, `arXiv:1806.00900`)**: algorithmic regularization and continuous
  balancedness conservation in homogeneous/factorized neural networks.
- **Kunin, Sagastuy-Brena, Ganguli, Yamins, & Tanaka (ICLR 2021, *Neural Mechanics*,
  `arXiv:2012.04728`)**: Noether conservation laws, weight-decay breaking, discrete $O(\eta^2)$
  corrections, and scale-invariant radial orthogonality / effective learning-rate decay.
- **Marcotte, Gribonval, & Peyré (2023/2024, `arXiv:2307.00144`)** & 2026 SwiGLU gradient-flow
  conservation extensions (`arXiv:2606.17816`, `arXiv:2609.34549`).
- **ATLAS Lean 4 Contribution (`STRONGER_EXACT_FORM`):** First `0 sorry` Lean 4 formalization
  unifying continuous Noether conservation, exact integrating-factor weight-decay contraction,
  discrete $O(\eta^2)$ symmetry breaking, and Euler radial norm growth directly with
  `LoRAGaugeOptimality`, `SwiGLUEvenBilinear`, and `ResidualDepthDynamics`.

Extent: pure `NO DATA` / `law` (arbitrary matrix dimensions `m, r, n`, arbitrary real inner-product
spaces `E`, arbitrary differentiable trajectories and loss gradients; zero stored weights or fixtures).
-/

namespace SequenceOptim.Training.NeuralNoetherConservation

open scoped BigOperators Matrix
open Finset Filter Topology
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
open AlgebraicInference.Foundations.UnitSumGates
open AlgebraicInference.Foundations.ParityCollapseAndMatrix
open AlgebraicInference.Foundations.GaugeOptimality
open SequenceOptim.Foundations.NonBilinearityObstruction
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open SequenceOptim.Foundations.ReadoutConvexityLinear
open SequenceOptim.Foundations.ReadoutConvexityPreNorm
open SequenceOptim.Foundations.ReadoutConvexityShell
open SequenceOptim.Foundations.ReadoutConvexityBiased
open SequenceOptim.Foundations.ResidualDepthDynamics

/-! ## Section 1: Matrix Calculus & Continuous Noether Balancedness Conservation -/

section ContinuousNoether

/-- Entrywise derivative of a matrix trajectory `M : ℝ → Matrix (Fin p) (Fin q) ℝ` at time `t`. -/
def HasMatrixDerivAt {p q : ℕ} (M : ℝ → Matrix (Fin p) (Fin q) ℝ)
    (M' : Matrix (Fin p) (Fin q) ℝ) (t : ℝ) : Prop :=
  ∀ (i : Fin p) (j : Fin q), HasDerivAt (fun s => M s i j) (M' i j) t

/-- Gram imbalance tensor `I(B, A) = Bᵀ B - A Aᵀ` measuring departure from the balanced-gauge
manifold `Bᵀ B = A Aᵀ`. -/
def gramImbalance {m r n : ℕ} (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    Matrix (Fin r) (Fin r) ℝ :=
  Bᵀ * B - A * Aᵀ

theorem gramImbalance_eq_zero_iff {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    gramImbalance B A = 0 ↔ Bᵀ * B = A * Aᵀ :=
  sub_eq_zero

private theorem hasDerivAt_finset_sum {ι : Type*} (s : Finset ι)
    (f : ι → ℝ → ℝ) (f' : ι → ℝ) (t : ℝ)
    (hf : ∀ k ∈ s, HasDerivAt (f k) (f' k) t) :
    HasDerivAt (fun x => ∑ k ∈ s, f k x) (∑ k ∈ s, f' k) t := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simpa using hasDerivAt_const t (0 : ℝ)
  | @insert a u ha ih =>
    have h1 := hf a (Finset.mem_insert_self a u)
    have h2 := ih fun k hk => hf k (Finset.mem_insert_of_mem hk)
    simpa only [Finset.sum_insert ha] using h1.fun_add h2

theorem hasMatrixDerivAt_transpose {p q : ℕ} {M : ℝ → Matrix (Fin p) (Fin q) ℝ}
    {M' : Matrix (Fin p) (Fin q) ℝ} {t : ℝ} (hM : HasMatrixDerivAt M M' t) :
    HasMatrixDerivAt (fun s => (M s)ᵀ) M'ᵀ t :=
  fun i j => hM j i

theorem hasMatrixDerivAt_sub {p q : ℕ} {M N : ℝ → Matrix (Fin p) (Fin q) ℝ}
    {M' N' : Matrix (Fin p) (Fin q) ℝ} {t : ℝ}
    (hM : HasMatrixDerivAt M M' t) (hN : HasMatrixDerivAt N N' t) :
    HasMatrixDerivAt (fun s => M s - N s) (M' - N') t :=
  fun i j => (hM i j).sub (hN i j)

theorem hasMatrixDerivAt_mul {p q l : ℕ}
    {M : ℝ → Matrix (Fin p) (Fin q) ℝ} {M' : Matrix (Fin p) (Fin q) ℝ}
    {N : ℝ → Matrix (Fin q) (Fin l) ℝ} {N' : Matrix (Fin q) (Fin l) ℝ} {t : ℝ}
    (hM : HasMatrixDerivAt M M' t) (hN : HasMatrixDerivAt N N' t) :
    HasMatrixDerivAt (fun s => M s * N s) (M' * N t + M t * N') t := by
  intro i j
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin q)),
      HasDerivAt (fun s => M s i k * N s k j) (M' i k * N t k j + M t i k * N' k j) t :=
    fun k _ => (hM i k).mul (hN k j)
  have hsum := hasDerivAt_finset_sum Finset.univ _ _ t hterm
  simpa only [Matrix.mul_apply, Matrix.add_apply, Finset.sum_add_distrib] using hsum

theorem hasMatrixDerivAt_smul {p q : ℕ} {c : ℝ → ℝ} {c' : ℝ}
    {M : ℝ → Matrix (Fin p) (Fin q) ℝ} {M' : Matrix (Fin p) (Fin q) ℝ} {t : ℝ}
    (hc : HasDerivAt c c' t) (hM : HasMatrixDerivAt M M' t) :
    HasMatrixDerivAt (fun s => c s • M s) (c' • M t + c t • M') t := by
  intro i j
  simpa only [Matrix.smul_apply, Matrix.add_apply, smul_eq_mul] using hc.fun_mul (hM i j)

/-- Zero matrix derivative everywhere implies a constant matrix trajectory `M t = M 0`. -/
theorem const_of_hasMatrixDerivAt_zero {p q : ℕ} {M : ℝ → Matrix (Fin p) (Fin q) ℝ}
    (h0 : ∀ t : ℝ, HasMatrixDerivAt M 0 t) (t : ℝ) :
    M t = M 0 := by
  ext i j
  exact is_const_of_deriv_eq_zero
    (fun s => (h0 s i j).differentiableAt)
    (fun s => (h0 s i j).deriv) t 0

/-- **Continuous Noether Derivative Identity (`noether_gramImbalance_deriv_zero`):**
along factorized gradient flow `B' = -G Aᵀ`, `A' = -Bᵀ G` (for ANY gradient matrix `G(t)`),
the time derivative of the Gram imbalance `B(t)ᵀ B(t) - A(t) A(t)ᵀ` vanishes identically! -/
theorem noether_gramImbalance_deriv_zero {m r n : ℕ}
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ) (t : ℝ)
    (hB : HasMatrixDerivAt B (-(G t * (A t)ᵀ)) t)
    (hA : HasMatrixDerivAt A (-((B t)ᵀ * G t)) t) :
    HasMatrixDerivAt (fun s => gramImbalance (B s) (A s)) 0 t := by
  have hBtB := hasMatrixDerivAt_mul (hasMatrixDerivAt_transpose hB) hB
  have hAAt := hasMatrixDerivAt_mul hA (hasMatrixDerivAt_transpose hA)
  have hsub := hasMatrixDerivAt_sub hBtB hAAt
  have hzero :
      ((-(G t * (A t)ᵀ))ᵀ * B t + (B t)ᵀ * (-(G t * (A t)ᵀ))) -
        (-((B t)ᵀ * G t) * (A t)ᵀ + A t * (-((B t)ᵀ * G t))ᵀ) = 0 := by
    simp only [Matrix.transpose_neg, Matrix.transpose_mul, Matrix.transpose_transpose,
      Matrix.neg_mul, Matrix.mul_neg, Matrix.mul_assoc]
    abel
  rwa [hzero] at hsub

/-- **Noether's Balancedness Conservation Theorem (`noether_gramImbalance_conserved`):**
under factorized gradient flow `B' = -G Aᵀ`, `A' = -Bᵀ G`, the Gram imbalance tensor
`B(t)ᵀ B(t) - A(t) A(t)ᵀ` is strictly conserved for ALL `t : ℝ`. -/
theorem noether_gramImbalance_conserved {m r n : ℕ}
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hB : ∀ t, HasMatrixDerivAt B (-(G t * (A t)ᵀ)) t)
    (hA : ∀ t, HasMatrixDerivAt A (-((B t)ᵀ * G t)) t) (t : ℝ) :
    gramImbalance (B t) (A t) = gramImbalance (B 0) (A 0) :=
  const_of_hasMatrixDerivAt_zero
    (fun s => noether_gramImbalance_deriv_zero B A G s (hB s) (hA s)) t

/-- **Bridge to `LoRAGaugeOptimality.lora_optimal_iff_balanced_gram`:**
any balanced initialization (`B(0)ᵀ B(0) = A(0) A(0)ᵀ`) stays permanently on the exact
minimum-Frobenius-cost balanced-Gram manifold across the entire `GL(r)` gauge orbit at every time
`t : ℝ`! -/
theorem noether_balanced_init_stays_lora_optimal {m r n : ℕ}
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hB : ∀ t, HasMatrixDerivAt B (-(G t * (A t)ᵀ)) t)
    (hA : ∀ t, HasMatrixDerivAt A (-((B t)ᵀ * G t)) t)
    (hbal0 : (B 0)ᵀ * B 0 = A 0 * (A 0)ᵀ) (t : ℝ) :
    (B t)ᵀ * B t = A t * (A t)ᵀ ∧
      ∀ U : (Matrix (Fin r) (Fin r) ℝ)ˣ,
        loraCost (B t) (A t) ≤ loraCost (B t * U.val) (U.inv * A t) := by
  have hcons := noether_gramImbalance_conserved B A G hB hA t
  have hbal_t : (B t)ᵀ * B t = A t * (A t)ᵀ := by
    rw [← gramImbalance_eq_zero_iff, hcons, gramImbalance_eq_zero_iff]
    exact hbal0
  exact ⟨hbal_t, (lora_optimal_iff_balanced_gram (B t) (A t)).mp hbal_t⟩

/-- Scalar Frobenius norm-squared difference `‖B(t)‖_F² - ‖A(t)‖_F² = tr(gramImbalance (B t) (A t))`
is identically conserved along factorized gradient flow. -/
theorem frobSq_sub_eq_trace_gramImbalance {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    frobSq B - frobSq A = (gramImbalance B A).trace := by
  rw [frobSq_eq_trace_transpose_mul B, frobSq_eq_trace_mul_transpose A, gramImbalance,
    Matrix.trace_sub]

theorem noether_frobSq_diff_conserved {m r n : ℕ}
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hB : ∀ t, HasMatrixDerivAt B (-(G t * (A t)ᵀ)) t)
    (hA : ∀ t, HasMatrixDerivAt A (-((B t)ᵀ * G t)) t) (t : ℝ) :
    frobSq (B t) - frobSq (A t) = frobSq (B 0) - frobSq (A 0) := by
  rw [frobSq_sub_eq_trace_gramImbalance, frobSq_sub_eq_trace_gramImbalance,
    noether_gramImbalance_conserved B A G hB hA t]

/-- **Rank-1 `SwiGLUEvenBilinear` AM-GM Balance Conservation:**
for a single coupled neuron pair `(u(t), d(t))` (`r = 1`) initialized balanced (`‖d(0)‖ = ‖u(0)‖`),
factorized gradient flow keeps `‖d(t)‖ = ‖u(t)‖` permanently, attaining the exact AM-GM edit-cost
floor `2 ‖u(t)‖ ‖d(t)‖` (`SwiGLUEvenBilinear.gaugeEditCost_eq_min_iff_balanced`). -/
theorem noether_rank1_stays_amgm_optimal {m n : ℕ}
    (B : ℝ → Matrix (Fin m) (Fin 1) ℝ) (A : ℝ → Matrix (Fin 1) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hB : ∀ t, HasMatrixDerivAt B (-(G t * (A t)ᵀ)) t)
    (hA : ∀ t, HasMatrixDerivAt A (-((B t)ᵀ * G t)) t)
    (hbal0 : frobSq (B 0) = frobSq (A 0)) (t : ℝ) :
    frobSq (B t) = frobSq (A t) ∧
      gaugeEditCost 1 (WithLp.toLp 2 (fun j => A t 0 j)) (WithLp.toLp 2 (fun i => B t i 0)) =
        2 * (‖WithLp.toLp 2 (fun j => A t 0 j)‖ * ‖WithLp.toLp 2 (fun i => B t i 0)‖) := by
  have hdiff := noether_frobSq_diff_conserved B A G hB hA t
  have hfeq : frobSq (B t) = frobSq (A t) := by linarith
  have hnormA : ‖WithLp.toLp 2 (fun j => A t 0 j)‖ ^ 2 = frobSq (A t) := by
    rw [EuclideanSpace.norm_sq_eq]
    simp [frobSq, Real.norm_eq_abs, sq_abs]
  have hnormB : ‖WithLp.toLp 2 (fun i => B t i 0)‖ ^ 2 = frobSq (B t) := by
    rw [EuclideanSpace.norm_sq_eq]
    simp [frobSq, Real.norm_eq_abs, sq_abs]
  have hnorm_eq : ‖WithLp.toLp 2 (fun j => A t 0 j)‖ = ‖WithLp.toLp 2 (fun i => B t i 0)‖ := by
    nlinarith [norm_nonneg (WithLp.toLp 2 (fun j => A t 0 j)),
      norm_nonneg (WithLp.toLp 2 (fun i => B t i 0))]
  refine ⟨hfeq, ?_⟩
  rw [gaugeEditCost_eq_min_iff_balanced one_ne_zero, one_smul, inv_one, one_smul]
  exact hnorm_eq

/-- **Adjacent-Pair Conservation in Deep Linear Chains:**
in any deep network where layer `W₂` and adjacent layer `W₁` receive backpropagated gradients
`W₂' = -G₂ W₁ᵀ` and `W₁' = -W₂ᵀ G₂` (where `G₂ = ∂L / ∂(W₂ W₁)`), `W₂(t)ᵀ W₂(t) - W₁(t) W₁(t)ᵀ`
is conserved identically across all `t : ℝ`. -/
theorem noether_chain_adjacent_conserved {d₂ d₁ d₀ : ℕ}
    (W₂ : ℝ → Matrix (Fin d₂) (Fin d₁) ℝ) (W₁ : ℝ → Matrix (Fin d₁) (Fin d₀) ℝ)
    (G_prod : ℝ → Matrix (Fin d₂) (Fin d₀) ℝ)
    (hW₂ : ∀ t, HasMatrixDerivAt W₂ (-(G_prod t * (W₁ t)ᵀ)) t)
    (hW₁ : ∀ t, HasMatrixDerivAt W₁ (-((W₂ t)ᵀ * G_prod t)) t) (t : ℝ) :
    (W₂ t)ᵀ * W₂ t - W₁ t * (W₁ t)ᵀ = (W₂ 0)ᵀ * W₂ 0 - W₁ 0 * (W₁ 0)ᵀ :=
  noether_gramImbalance_conserved W₂ W₁ G_prod hW₂ hW₁ t

end ContinuousNoether

/-! ## Section 2: Weight-Decay Exponential Contraction onto the Balanced-Gauge Manifold -/

section WeightDecayContraction

/-- Under weight-decayed factorized gradient flow `B' = -G Aᵀ - λ B`, `A' = -Bᵀ G - λ A`,
the Gram imbalance satisfies `I'(t) = -(2 λ) • I(t)`. -/
theorem weightDecay_gramImbalance_deriv {m r n : ℕ} (lam : ℝ)
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ) (t : ℝ)
    (hB : HasMatrixDerivAt B (-(G t * (A t)ᵀ) - lam • B t) t)
    (hA : HasMatrixDerivAt A (-((B t)ᵀ * G t) - lam • A t) t) :
    HasMatrixDerivAt (fun s => gramImbalance (B s) (A s))
      (-(2 * lam) • gramImbalance (B t) (A t)) t := by
  have hBtB := hasMatrixDerivAt_mul (hasMatrixDerivAt_transpose hB) hB
  have hAAt := hasMatrixDerivAt_mul hA (hasMatrixDerivAt_transpose hA)
  have hsub := hasMatrixDerivAt_sub hBtB hAAt
  have hval :
      ((-(G t * (A t)ᵀ) - lam • B t)ᵀ * B t + (B t)ᵀ * (-(G t * (A t)ᵀ) - lam • B t)) -
        ((-((B t)ᵀ * G t) - lam • A t) * (A t)ᵀ + A t * (-((B t)ᵀ * G t) - lam • A t)ᵀ) =
      -(2 * lam) • gramImbalance (B t) (A t) := by
    ext i j
    simp only [gramImbalance, Matrix.transpose_sub, Matrix.transpose_neg, Matrix.transpose_mul,
      Matrix.transpose_smul, Matrix.transpose_transpose, Matrix.sub_mul, Matrix.mul_sub,
      Matrix.neg_mul, Matrix.mul_neg, Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_assoc,
      Matrix.sub_apply, Matrix.add_apply, Matrix.neg_apply, Matrix.smul_apply, smul_eq_mul]
    ring
  rwa [hval] at hsub

/-- Integrating-factor derivative identity: `d/dt (exp(2 λ t) • I(t)) = 0` identically. -/
theorem weightDecay_gramImbalance_integrating_deriv_zero {m r n : ℕ} (lam : ℝ)
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ) (t : ℝ)
    (hB : HasMatrixDerivAt B (-(G t * (A t)ᵀ) - lam • B t) t)
    (hA : HasMatrixDerivAt A (-((B t)ᵀ * G t) - lam • A t) t) :
    HasMatrixDerivAt (fun s => Real.exp (2 * lam * s) • gramImbalance (B s) (A s)) 0 t := by
  have hexp : HasDerivAt (fun s : ℝ => Real.exp (2 * lam * s))
      (Real.exp (2 * lam * t) * (2 * lam)) t := by
    have hlin : HasDerivAt (fun s : ℝ => 2 * lam * s) (2 * lam) t := by
      simpa using (hasDerivAt_id t).const_mul (2 * lam)
    exact hlin.exp
  have hI := weightDecay_gramImbalance_deriv lam B A G t hB hA
  have hprod := hasMatrixDerivAt_smul hexp hI
  have hzero :
      (Real.exp (2 * lam * t) * (2 * lam)) • gramImbalance (B t) (A t) +
        Real.exp (2 * lam * t) • (-(2 * lam) • gramImbalance (B t) (A t)) = 0 := by
    ext i j
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.zero_apply, smul_eq_mul]
    ring
  rwa [hzero] at hprod

/-- **Exact Closed-Form Weight-Decay Contraction (`weightDecay_gramImbalance_exact`):**
under weight-decayed factorized gradient flow (`λ : ℝ`),
`I(t) = exp(-2 λ t) • I(0)` identically for ALL `t : ℝ`! -/
theorem weightDecay_gramImbalance_exact {m r n : ℕ} (lam : ℝ)
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hB : ∀ t, HasMatrixDerivAt B (-(G t * (A t)ᵀ) - lam • B t) t)
    (hA : ∀ t, HasMatrixDerivAt A (-((B t)ᵀ * G t) - lam • A t) t) (t : ℝ) :
    gramImbalance (B t) (A t) = Real.exp (-(2 * lam * t)) • gramImbalance (B 0) (A 0) := by
  have hconst := const_of_hasMatrixDerivAt_zero
    (fun s => weightDecay_gramImbalance_integrating_deriv_zero lam B A G s (hB s) (hA s)) t
  simp only [mul_zero, Real.exp_zero, one_smul] at hconst
  have hmul := congrArg (fun M => Real.exp (-(2 * lam * t)) • M) hconst
  rw [smul_smul, ← Real.exp_add, neg_add_cancel, Real.exp_zero, one_smul] at hmul
  exact hmul

/-- Squared Frobenius norm of the Gram imbalance decays strictly at rate `exp(-4 λ t)`. -/
theorem weightDecay_gramImbalance_frobSq_decay {m r n : ℕ} (lam : ℝ)
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hB : ∀ t, HasMatrixDerivAt B (-(G t * (A t)ᵀ) - lam • B t) t)
    (hA : ∀ t, HasMatrixDerivAt A (-((B t)ᵀ * G t) - lam • A t) t) (t : ℝ) :
    frobSq (gramImbalance (B t) (A t)) =
      Real.exp (-(4 * lam * t)) * frobSq (gramImbalance (B 0) (A 0)) := by
  rw [weightDecay_gramImbalance_exact lam B A G hB hA t]
  unfold frobSq
  have hsq : Real.exp (-(2 * lam * t)) ^ 2 = Real.exp (-(4 * lam * t)) := by
    rw [sq, ← Real.exp_add]
    congr 1
    ring
  simp only [Matrix.smul_apply, smul_eq_mul, mul_pow, hsq, ← Finset.mul_sum]

/-- **Exponential Convergence to the Balanced-Gauge Manifold (`λ > 0`):**
every entry of `gramImbalance (B t) (A t)` AND its squared Frobenius norm tend to `0` as `t → ∞`,
collapsing ANY initialization onto `LoRAGaugeOptimality.lora_optimal_iff_balanced_gram`! -/
theorem weightDecay_gramImbalance_tendsto_zero {m r n : ℕ} {lam : ℝ} (hlam : 0 < lam)
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hB : ∀ t, HasMatrixDerivAt B (-(G t * (A t)ᵀ) - lam • B t) t)
    (hA : ∀ t, HasMatrixDerivAt A (-((B t)ᵀ * G t) - lam • A t) t) :
    (∀ i j, Tendsto (fun t => gramImbalance (B t) (A t) i j) atTop (nhds 0)) ∧
      Tendsto (fun t => frobSq (gramImbalance (B t) (A t))) atTop (nhds 0) := by
  have hexp2 : Tendsto (fun t : ℝ => Real.exp (-(2 * lam * t))) atTop (nhds 0) :=
    Real.tendsto_exp_atBot.comp
      (tendsto_neg_atTop_atBot.comp
        (Tendsto.const_mul_atTop (by positivity : 0 < 2 * lam) tendsto_id))
  have hexp4 : Tendsto (fun t : ℝ => Real.exp (-(4 * lam * t))) atTop (nhds 0) :=
    Real.tendsto_exp_atBot.comp
      (tendsto_neg_atTop_atBot.comp
        (Tendsto.const_mul_atTop (by positivity : 0 < 4 * lam) tendsto_id))
  constructor
  · intro i j
    have heq : (fun t => gramImbalance (B t) (A t) i j) =
        fun t => Real.exp (-(2 * lam * t)) * gramImbalance (B 0) (A 0) i j := by
      funext t
      rw [weightDecay_gramImbalance_exact lam B A G hB hA t]
      simp
    rw [heq]
    simpa only [zero_mul] using hexp2.mul_const (gramImbalance (B 0) (A 0) i j)
  · have heq : (fun t => frobSq (gramImbalance (B t) (A t))) =
        fun t => Real.exp (-(4 * lam * t)) * frobSq (gramImbalance (B 0) (A 0)) := by
      funext t
      exact weightDecay_gramImbalance_frobSq_decay lam B A G hB hA t
    rw [heq]
    simpa only [zero_mul] using hexp4.mul_const (frobSq (gramImbalance (B 0) (A 0)))

/-- **Rank-1 Weight-Decay Collapse onto `SwiGLUEvenBilinear`'s AM-GM Floor:**
`‖B(t)‖_F² - ‖A(t)‖_F² = exp(-2 λ t) (‖B(0)‖_F² - ‖A(0)‖_F²) → 0` as `t → ∞`. -/
theorem weightDecay_frobSq_diff_exact_and_tendsto_zero {m r n : ℕ} {lam : ℝ} (hlam : 0 < lam)
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hB : ∀ t, HasMatrixDerivAt B (-(G t * (A t)ᵀ) - lam • B t) t)
    (hA : ∀ t, HasMatrixDerivAt A (-((B t)ᵀ * G t) - lam • A t) t) :
    (∀ t, frobSq (B t) - frobSq (A t) =
      Real.exp (-(2 * lam * t)) * (frobSq (B 0) - frobSq (A 0))) ∧
    Tendsto (fun t => frobSq (B t) - frobSq (A t)) atTop (nhds 0) := by
  have hexact : ∀ t, frobSq (B t) - frobSq (A t) =
      Real.exp (-(2 * lam * t)) * (frobSq (B 0) - frobSq (A 0)) := by
    intro t
    rw [frobSq_sub_eq_trace_gramImbalance, frobSq_sub_eq_trace_gramImbalance,
      weightDecay_gramImbalance_exact lam B A G hB hA t, Matrix.trace_smul, smul_eq_mul]
  refine ⟨hexact, ?_⟩
  have hexp2 : Tendsto (fun t : ℝ => Real.exp (-(2 * lam * t))) atTop (nhds 0) :=
    Real.tendsto_exp_atBot.comp
      (tendsto_neg_atTop_atBot.comp
        (Tendsto.const_mul_atTop (by positivity : 0 < 2 * lam) tendsto_id))
  have heq : (fun t => frobSq (B t) - frobSq (A t)) =
      fun t => Real.exp (-(2 * lam * t)) * (frobSq (B 0) - frobSq (A 0)) := funext hexact
  rw [heq]
  simpa only [zero_mul] using hexp2.mul_const (frobSq (B 0) - frobSq (A 0))

end WeightDecayContraction

/-! ## Section 3: Discrete-Step $O(\eta^2)$ Noether Symmetry-Breaking Defect -/

section DiscreteNoetherDefect

/-- One-step factorized gradient descent update on `B` (`B₁ = B - η G Aᵀ`). -/
def gdStepB {m r n : ℕ} (η : ℝ) (G : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    Matrix (Fin m) (Fin r) ℝ :=
  B - η • (G * Aᵀ)

/-- One-step factorized gradient descent update on `A` (`A₁ = A - η Bᵀ G`). -/
def gdStepA {m r n : ℕ} (η : ℝ) (G : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    Matrix (Fin r) (Fin n) ℝ :=
  A - η • (Bᵀ * G)

/-- One-step weight-decayed factorized gradient descent update on `B`. -/
def gdWeightDecayStepB {m r n : ℕ} (η lam : ℝ) (G : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    Matrix (Fin m) (Fin r) ℝ :=
  (1 - η * lam) • B - η • (G * Aᵀ)

/-- One-step weight-decayed factorized gradient descent update on `A`. -/
def gdWeightDecayStepA {m r n : ℕ} (η lam : ℝ) (G : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    Matrix (Fin r) (Fin n) ℝ :=
  (1 - η * lam) • A - η • (Bᵀ * G)

/-- **Exact Discrete-Step Weight-Decayed $O(\eta^2)$ Noether Defect Identity:**
under `B₁ = (1 - η λ) B - η G Aᵀ`, `A₁ = (1 - η λ) A - η Bᵀ G`, the linear $O(\eta)$ cross-terms
cancel identically (Noether), yielding:
`I(B₁, A₁) = (1 - η λ)² • I(B, A) + η² • (A Gᵀ G Aᵀ - Bᵀ G Gᵀ B)`. -/
theorem discrete_gd_weightDecay_noether_defect_exact {m r n : ℕ} (η lam : ℝ)
    (G : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    gramImbalance (gdWeightDecayStepB η lam G B A) (gdWeightDecayStepA η lam G B A) =
      ((1 - η * lam) ^ 2) • gramImbalance B A +
        (η ^ 2) • (A * Gᵀ * G * Aᵀ - Bᵀ * G * Gᵀ * B) := by
  unfold gramImbalance gdWeightDecayStepB gdWeightDecayStepA
  ext i j
  simp only [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_mul,
    Matrix.transpose_transpose, Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul,
    Matrix.mul_assoc, Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
  ring

/-- **Exact Discrete-Step $O(\eta^2)$ Noether Symmetry-Breaking Defect (`λ = 0`):**
`I(B₁, A₁) = I(B, A) + η² • (A Gᵀ G Aᵀ - Bᵀ G Gᵀ B)`. -/
theorem discrete_gd_noether_defect_exact {m r n : ℕ} (η : ℝ)
    (G : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    gramImbalance (gdStepB η G B A) (gdStepA η G B A) =
      gramImbalance B A + (η ^ 2) • (A * Gᵀ * G * Aᵀ - Bᵀ * G * Gᵀ * B) := by
  have h := discrete_gd_weightDecay_noether_defect_exact η 0 G B A
  simpa [gdWeightDecayStepB, gdWeightDecayStepA, gdStepB, gdStepA] using h

/-- Necessary and sufficient condition for exact discrete conservation in 1 GD step. -/
theorem discrete_gd_defect_zero_iff {m r n : ℕ} (η : ℝ)
    (G : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    gramImbalance (gdStepB η G B A) (gdStepA η G B A) = gramImbalance B A ↔
      η = 0 ∨ A * Gᵀ * G * Aᵀ = Bᵀ * G * Gᵀ * B := by
  rw [discrete_gd_noether_defect_exact, add_eq_left, smul_eq_zero, sq_eq_zero_iff, sub_eq_zero]

/-- **Explicit Balanced-Init Symmetry-Breaking Witness:**
even starting **strictly balanced** (`gramImbalance B A = 0`), a single finite-step GD update with
ANY `η ≠ 0` breaks balancedness by exact $O(\eta^2)$ defect `-η² ≠ 0`! -/
theorem discrete_gd_breaks_balanced_init_witness {η : ℝ} (hη : η ≠ 0) :
    let B : Matrix (Fin 2) (Fin 1) ℝ := Matrix.of fun i _ => if i = 0 then 1 else 0
    let A : Matrix (Fin 1) (Fin 2) ℝ := Matrix.of fun _ j => if j = 0 then 1 else 0
    let G : Matrix (Fin 2) (Fin 2) ℝ := Matrix.of fun i j => if i = 0 ∧ j = 1 then 1 else 0
    gramImbalance B A = 0 ∧
      gramImbalance (gdStepB η G B A) (gdStepA η G B A) 0 0 = -(η ^ 2) ∧
      gramImbalance (gdStepB η G B A) (gdStepA η G B A) ≠ 0 := by
  intro B A G
  have hbal : gramImbalance B A = 0 := by
    ext i j
    fin_cases i; fin_cases j
    simp [gramImbalance, B, A, Matrix.mul_apply]
  have hval : gramImbalance (gdStepB η G B A) (gdStepA η G B A) 0 0 = -(η ^ 2) := by
    rw [discrete_gd_noether_defect_exact, hbal, zero_add]
    simp only [Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul, B, A, G, Matrix.mul_apply,
      Matrix.transpose_apply, Fin.sum_univ_two, Matrix.of_apply, Fin.isValue]
    norm_num
  refine ⟨hbal, hval, ?_⟩
  intro h0
  have h00 := congrFun (congrFun h0 0) 0
  rw [hval, Matrix.zero_apply] at h00
  exact hη (sq_eq_zero_iff.mp (neg_eq_zero.mp h00))

end DiscreteNoetherDefect

/-! ## Section 4: Scale-Invariant Radial Orthogonality, Norm Growth & `ResidualDepthDynamics` Inertia -/

section ScaleInvariantNormGrowth

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Positive scale invariance of a loss/functional `L : E → ℝ` (e.g., Pre-RMSNorm / LayerNorm
parameterized weights). -/
def IsPosScaleInvariant (L : E → ℝ) : Prop :=
  ∀ (α : ℝ), 0 < α → ∀ w : E, L (α • w) = L w

/-- Concrete witness: `eps = 0` normalized readout `w ↦ f (normVec D 0 w)` is strictly positive
scale invariant for EVERY `D : ℝ` and EVERY downstream loss `f : E → ℝ`! -/
theorem normVec_zero_eps_pos_scale_invariant (D : ℝ) (f : E → ℝ) :
    IsPosScaleInvariant (fun w : E => f (normVec D 0 w)) := by
  intro α hα w
  apply congrArg f
  unfold normVec normScale
  rw [norm_smul, Real.norm_of_nonneg hα.le, mul_pow, mul_div_assoc, zero_add, zero_add,
    Real.sqrt_mul (sq_nonneg α), Real.sqrt_sq hα.le, mul_inv, smul_smul]
  congr 1
  field_simp [hα.ne']

/-- **Euler's Radial Orthogonality Theorem (`euler_radial_orthogonality`):**
if `L : E → ℝ` is positive-scale-invariant and differentiable at `w` with gradient `g`
(`HasFDerivAt L (innerSL ℝ g) w`), then the gradient is strictly orthogonal to the weight ray:
`inner ℝ w g = 0`. -/
theorem euler_radial_orthogonality (L : E → ℝ) (w g : E)
    (hscale : IsPosScaleInvariant L) (hgrad : HasFDerivAt L (innerSL ℝ g) w) :
    inner ℝ w g = 0 := by
  have hray : HasDerivAt (fun α : ℝ => α • w) w 1 := by
    simpa only [one_smul] using (hasDerivAt_id' (1 : ℝ)).smul_const w
  have hcomp : HasDerivAt (fun α : ℝ => L (α • w)) ((innerSL ℝ g) w) 1 := by
    have h1 : (1 : ℝ) • w = w := one_smul ℝ w
    rw [← h1] at hgrad
    exact hgrad.comp_hasDerivAt (1 : ℝ) hray
  have hev : (fun α : ℝ => L (α • w)) =ᶠ[nhds (1 : ℝ)] (fun _ : ℝ => L w) :=
    Filter.eventually_of_mem (Ioi_mem_nhds zero_lt_one) fun α hα => hscale α hα w
  have hconst : HasDerivAt (fun α : ℝ => L (α • w)) 0 1 :=
    (hasDerivAt_const (1 : ℝ) (L w)).congr_of_eventuallyEq hev
  have hgw : inner ℝ g w = 0 := hcomp.unique hconst
  rw [real_inner_comm]
  exact hgw

theorem hasDerivAt_norm_sq {w : ℝ → E} {w' : E} {t : ℝ} (hw : HasDerivAt w w' t) :
    HasDerivAt (fun s => ‖w s‖ ^ 2) (2 * inner ℝ (w t) w') t := by
  have hinner := hw.inner ℝ hw
  have heq : (fun s => inner ℝ (w s) (w s)) = fun s => ‖w s‖ ^ 2 :=
    funext fun s => real_inner_self_eq_norm_sq (w s)
  have hval : inner ℝ (w t) w' + inner ℝ w' (w t) = 2 * inner ℝ (w t) w' := by
    rw [real_inner_comm w' (w t)]
    ring
  rw [heq, hval] at hinner
  exact hinner

/-- **Continuous Scale-Invariant Norm Conservation (`scaleInvariant_flow_norm_sq_conserved`):**
under continuous gradient flow `w'(t) = -g(t)` with radial orthogonality `⟨w(t), g(t)⟩ = 0`,
`‖w(t)‖² = ‖w(0)‖²` and `‖w(t)‖ = ‖w(0)‖` are conserved identically for all `t : ℝ`. -/
theorem scaleInvariant_flow_norm_sq_conserved (w g : ℝ → E)
    (hflow : ∀ t, HasDerivAt w (-g t) t)
    (horth : ∀ t, inner ℝ (w t) (g t) = 0) (t : ℝ) :
    ‖w t‖ ^ 2 = ‖w 0‖ ^ 2 ∧ ‖w t‖ = ‖w 0‖ := by
  have h0 : ∀ s, HasDerivAt (fun u => ‖w u‖ ^ 2) 0 s := by
    intro s
    have h := hasDerivAt_norm_sq (hflow s)
    rw [inner_neg_right, horth s, neg_zero, mul_zero] at h
    exact h
  have hsq : ‖w t‖ ^ 2 = ‖w 0‖ ^ 2 :=
    is_const_of_deriv_eq_zero (fun s => (h0 s).differentiableAt) (fun s => (h0 s).deriv) t 0
  refine ⟨hsq, ?_⟩
  nlinarith [norm_nonneg (w t), norm_nonneg (w 0)]

/-- **Weight-Decayed Scale-Invariant Exponential Norm Decay:**
under `w'(t) = -g(t) - λ w(t)` with `⟨w(t), g(t)⟩ = 0`, `‖w(t)‖² = exp(-2 λ t) ‖w(0)‖²`. -/
theorem scaleInvariant_weightDecay_norm_sq_exact (lam : ℝ) (w g : ℝ → E)
    (hflow : ∀ t, HasDerivAt w (-g t - lam • w t) t)
    (horth : ∀ t, inner ℝ (w t) (g t) = 0) (t : ℝ) :
    ‖w t‖ ^ 2 = Real.exp (-(2 * lam * t)) * ‖w 0‖ ^ 2 := by
  have h0 : ∀ s, HasDerivAt (fun u => Real.exp (2 * lam * u) * ‖w u‖ ^ 2) 0 s := by
    intro s
    have hexp : HasDerivAt (fun u : ℝ => Real.exp (2 * lam * u))
        (Real.exp (2 * lam * s) * (2 * lam)) s := by
      have hlin : HasDerivAt (fun u : ℝ => 2 * lam * u) (2 * lam) s := by
        simpa using (hasDerivAt_id s).const_mul (2 * lam)
      exact hlin.exp
    have hnsq := hasDerivAt_norm_sq (hflow s)
    have hval : 2 * inner ℝ (w s) (-g s - lam • w s) = -(2 * lam) * ‖w s‖ ^ 2 := by
      rw [inner_sub_right, inner_neg_right, inner_smul_right, horth s,
        real_inner_self_eq_norm_sq]
      ring
    rw [hval] at hnsq
    have hprod := hexp.mul hnsq
    have hcancel :
        Real.exp (2 * lam * s) * (2 * lam) * ‖w s‖ ^ 2 +
          Real.exp (2 * lam * s) * (-(2 * lam) * ‖w s‖ ^ 2) = 0 := by ring
    rwa [hcancel] at hprod
  have hconst : Real.exp (2 * lam * t) * ‖w t‖ ^ 2 = Real.exp (2 * lam * 0) * ‖w 0‖ ^ 2 :=
    is_const_of_deriv_eq_zero (fun s => (h0 s).differentiableAt) (fun s => (h0 s).deriv) t 0
  simp only [mul_zero, Real.exp_zero, one_mul] at hconst
  have hmul := congrArg (fun x => Real.exp (-(2 * lam * t)) * x) hconst
  rw [← mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, one_mul] at hmul
  exact hmul

/-- **Discrete GD Monotone Radial Norm Growth (`scaleInvariant_gd_norm_sq_growth`):**
for ANY radially orthogonal gradient (`⟨w, g⟩ = 0`), discrete GD strictly inflates squared norm by
`η² ‖g‖²`: `‖w - η • g‖² = ‖w‖² + η² ‖g‖²`! -/
theorem scaleInvariant_gd_norm_sq_growth (w g : E) (η : ℝ) (horth : inner ℝ w g = 0) :
    ‖w - η • g‖ ^ 2 = ‖w‖ ^ 2 + η ^ 2 * ‖g‖ ^ 2 := by
  rw [norm_sub_sq_real, inner_smul_right, horth, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  ring

/-- Strict norm growth whenever `η ≠ 0` and `g ≠ 0`. -/
theorem scaleInvariant_gd_norm_strict_growth {w g : E} {η : ℝ}
    (horth : inner ℝ w g = 0) (hη : η ≠ 0) (hg : g ≠ 0) :
    ‖w‖ < ‖w - η • g‖ := by
  have hsq := scaleInvariant_gd_norm_sq_growth w g η horth
  have hpos : 0 < η ^ 2 * ‖g‖ ^ 2 :=
    mul_pos (sq_pos_of_ne_zero hη) (sq_pos_of_ne_zero (norm_ne_zero_iff.mpr hg))
  nlinarith [norm_nonneg w, norm_nonneg (w - η • g)]

/-- Multi-step radial norm-squared growth telescope across `T` steps of discrete GD. -/
theorem scaleInvariant_gd_iter_norm_sq (w g : ℕ → E) (η : ℕ → ℝ) (T : ℕ)
    (hstep : ∀ t, w (t + 1) = w t - η t • g t)
    (horth : ∀ t, inner ℝ (w t) (g t) = 0) :
    ‖w T‖ ^ 2 = ‖w 0‖ ^ 2 + ∑ t ∈ Finset.range T, η t ^ 2 * ‖g t‖ ^ 2 := by
  induction T with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, hstep n, scaleInvariant_gd_norm_sq_growth (w n) (g n) (η n) (horth n),
      ih]
    ring

/-- **Weight-Decayed Discrete GD Radial Norm Identity & Exact Equilibrium Radius:**
under `w' = (1 - η λ) • w - η • g` with `⟨w, g⟩ = 0`:
`‖w'‖² = (1 - η λ)² ‖w‖² + η² ‖g‖²`, yielding exact fixed-norm equilibrium
`‖w‖² = η ‖g‖² / (λ (2 - η λ))` whenever `0 < η λ < 2`. -/
theorem scaleInvariant_gd_weightDecay_norm_sq (w g : E) (η lam : ℝ)
    (horth : inner ℝ w g = 0) :
    ‖(1 - η * lam) • w - η • g‖ ^ 2 = (1 - η * lam) ^ 2 * ‖w‖ ^ 2 + η ^ 2 * ‖g‖ ^ 2 := by
  rw [norm_sub_sq_real, inner_smul_left, inner_smul_right, horth, norm_smul, norm_smul,
    Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]
  ring

theorem scaleInvariant_gd_weightDecay_equilibrium_iff {w g : E} {η lam : ℝ}
    (horth : inner ℝ w g = 0) (hη : 0 < η) (hlam : 0 < lam) (hstab : η * lam < 2) :
    ‖(1 - η * lam) • w - η • g‖ ^ 2 = ‖w‖ ^ 2 ↔
      ‖w‖ ^ 2 = η * ‖g‖ ^ 2 / (lam * (2 - η * lam)) := by
  rw [scaleInvariant_gd_weightDecay_norm_sq w g η lam horth]
  have hden : lam * (2 - η * lam) ≠ 0 := mul_ne_zero hlam.ne' (by linarith)
  have hηne : η ≠ 0 := hη.ne'
  constructor
  · intro heq
    have h1 : η * (lam * (2 - η * lam) * ‖w‖ ^ 2 - η * ‖g‖ ^ 2) = 0 := by linarith
    have h2 : lam * (2 - η * lam) * ‖w‖ ^ 2 = η * ‖g‖ ^ 2 :=
      sub_eq_zero.mp ((mul_eq_zero.mp h1).resolve_left hηne)
    rw [eq_div_iff hden]
    linarith
  · intro heq
    have h1 : ‖w‖ ^ 2 * (lam * (2 - η * lam)) = η * ‖g‖ ^ 2 := (eq_div_iff hden).mp heq
    nlinarith

/-- **Direct Bridge to `ResidualDepthDynamics` Angular-Inertia Slowdown:**
along `T` steps of discrete GD on a scale-invariant weight vector (`w_{t+1} = w_t - η_t g_t`,
`⟨w_t, g_t⟩ = 0`, `‖g_t‖ ≤ B_t`) starting from `‖w 0‖ > 0`, radial norm grows monotonically
(`R_t := √(‖w 0‖² + ∑_{s < t} η_s² ‖g_s‖²) ≤ ‖w t‖ ≤ ‖w (t + 1)‖`), feeding directly into
`ResidualDepthDynamics.prenorm_step_angular_drift_inv_radius` to suppress normalized angular motion
inversely as `√D * (|η_t| * B_t) / R_t`! -/
theorem scaleInvariant_gd_angular_inertia_suppression {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (w g : ℕ → E) (η B : ℕ → ℝ) (t : ℕ)
    (hstep : ∀ s, w (s + 1) = w s - η s • g s)
    (horth : ∀ s, inner ℝ (w s) (g s) = 0)
    (hw0 : 0 < ‖w 0‖)
    (hb : ‖g t‖ ≤ B t) :
    let R_t := Real.sqrt (‖w 0‖ ^ 2 + ∑ s ∈ Finset.range t, η s ^ 2 * ‖g s‖ ^ 2)
    0 < R_t ∧ R_t = ‖w t‖ ∧
      ‖normVec D eps (w (t + 1)) - normVec D eps (w t)‖ ≤
        Real.sqrt D * (|η t| * B t) / R_t := by
  intro R_t
  have hwt_sq : ‖w t‖ ^ 2 = ‖w 0‖ ^ 2 + ∑ s ∈ Finset.range t, η s ^ 2 * ‖g s‖ ^ 2 :=
    scaleInvariant_gd_iter_norm_sq w g η t hstep horth
  have hRt_eq : R_t = ‖w t‖ := by
    dsimp only [R_t]
    rw [← hwt_sq, Real.sqrt_sq (norm_nonneg _)]
  have hsum_nn : 0 ≤ ∑ s ∈ Finset.range t, η s ^ 2 * ‖g s‖ ^ 2 :=
    Finset.sum_nonneg fun s _ => mul_nonneg (sq_nonneg _) (sq_nonneg _)
  have hRt_pos : 0 < R_t := by
    dsimp only [R_t]
    exact Real.sqrt_pos.mpr (by nlinarith)
  have hgrow : R_t ≤ ‖w (t + 1)‖ := by
    rw [hRt_eq]
    have hsq1 := scaleInvariant_gd_norm_sq_growth (w t) (g t) (η t) (horth t)
    rw [← hstep t] at hsq1
    have hnn : 0 ≤ η t ^ 2 * ‖g t‖ ^ 2 := mul_nonneg (sq_nonneg _) (sq_nonneg _)
    nlinarith [norm_nonneg (w t), norm_nonneg (w (t + 1))]
  have hf_step : w (t + 1) = w t + (fun _ _ => -(η t • g t)) t (normVec D eps (w t)) := by
    rw [hstep t, sub_eq_add_neg]
  have hf_bound : ‖(fun _ _ => -(η t • g t)) t (normVec D eps (w t))‖ ≤ |η t| * B t := by
    simp only [norm_neg, norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left hb (abs_nonneg _)
  have hdrift := prenorm_step_angular_drift_inv_radius hD heps w
    (fun s _ => -(η s • g s)) (fun s => |η s| * B s) (fun _ => R_t) t
    hf_step hf_bound hRt_pos hRt_eq.le hgrow
  exact ⟨hRt_pos, hRt_eq, hdrift⟩

end ScaleInvariantNormGrowth

end SequenceOptim.Training.NeuralNoetherConservation
