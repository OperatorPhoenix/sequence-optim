import Mathlib
import VerificationKernel.Kernel.Decisions.NormalizedFlipRadius
import AlgebraicInference.Foundations.UnitSumGates
import AlgebraicInference.Foundations.ParityCollapseAndMatrix
import AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning
import AlgebraicInference.Foundations.PostTrainingSwiGLUDiffDecomposition

/-!
# Unit Direction, Pre-RMSNorm Saturation, Pearce Matrix, Scalar RMSNorm & Antipodal SwiGLU Core

Pure Mathlib + VerificationKernel + AlgebraicInference foundation leaf extracted for `SequenceOptim`.
-/

namespace SequenceOptim.Foundations.UnitDirAndRmsNormCore

open scoped BigOperators Matrix
open Finset Filter Topology Metric
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AlgebraicInference.Foundations.UnitSumGates
open AlgebraicInference.Foundations.ParityCollapseAndMatrix
open AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning
open AlgebraicInference.Foundations.PostTrainingSwiGLUDiffDecomposition

noncomputable section

section PreRMSNormSaturation

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Unit steering direction `ŝ = ‖s‖⁻¹ • s`. -/
def unitDir (s : E) : E :=
  ‖s‖⁻¹ • s

/-- Orthogonal component `x_⊥ = x - ⟨ŝ, x⟩ • ŝ` of `x` perpendicular to steering vector `s`. -/
def perpComponent (x s : E) : E :=
  x - inner ℝ (unitDir s) x • unitDir s

theorem norm_unitDir {s : E} (hs : s ≠ 0) : ‖unitDir s‖ = 1 := by
  have hpos : 0 < ‖s‖ := norm_pos_iff.mpr hs
  unfold unitDir
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos), inv_mul_cancel₀ hpos.ne']

theorem inner_unitDir_perpComponent (x : E) {s : E} (hs : s ≠ 0) :
    inner ℝ (unitDir s) (perpComponent x s) = 0 := by
  unfold perpComponent
  rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq, norm_unitDir hs]
  ring

theorem steered_orth_decomp (x : E) {s : E} (hs : s ≠ 0) (α : ℝ) :
    x + α • s = (inner ℝ (unitDir s) x + α * ‖s‖) • unitDir s + perpComponent x s := by
  have hpos : 0 < ‖s‖ := norm_pos_iff.mpr hs
  have hs_eq : s = ‖s‖ • unitDir s := by
    unfold unitDir
    rw [smul_smul, mul_inv_cancel₀ hpos.ne', one_smul]
  unfold perpComponent
  rw [add_smul, mul_smul, ← hs_eq]
  abel

theorem steered_norm_sq_split (x : E) {s : E} (hs : s ≠ 0) (α : ℝ) :
    ‖x + α • s‖ ^ 2 = (inner ℝ (unitDir s) x + α * ‖s‖) ^ 2 + ‖perpComponent x s‖ ^ 2 := by
  rw [steered_orth_decomp x hs α]
  have horth : inner ℝ ((inner ℝ (unitDir s) x + α * ‖s‖) • unitDir s) (perpComponent x s) = 0 := by
    rw [real_inner_smul_left, inner_unitDir_perpComponent x hs, mul_zero]
  have horth' : inner ℝ (perpComponent x s) ((inner ℝ (unitDir s) x + α * ‖s‖) • unitDir s) = 0 := by
    rw [real_inner_comm]; exact horth
  rw [← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_add_right,
    horth, horth', add_zero, zero_add,
    real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, norm_smul, Real.norm_eq_abs,
    norm_unitDir hs, mul_one, sq_abs]

/-- **Exact Pre-RMSNorm Norm Clamping (`eps = 0`):**
For every `D > 0` and every nonzero vector `z ≠ 0`, `‖normVec D 0 z‖ = √D` identically
(in particular `‖normVec D 0 (x + α • s)‖ = √D` whenever `x + α • s ≠ 0`). -/
theorem rmsNorm_exact_norm_clamp {D : ℝ} (hD : 0 < D) {z : E} (hz : z ≠ 0) :
    ‖normVec D 0 z‖ = Real.sqrt D := by
  have hzn : 0 < ‖z‖ := norm_pos_iff.mpr hz
  unfold normVec normScale
  rw [zero_add, Real.sqrt_div (sq_nonneg ‖z‖) D, Real.sqrt_sq hzn.le, norm_smul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr (div_pos hzn (Real.sqrt_pos.mpr hD)))]
  field_simp [hzn.ne', (Real.sqrt_pos.mpr hD).ne']

/-- **Strict Pre-RMSNorm Sphere Cap (`eps > 0`):**
For `D > 0` and `eps > 0`, `‖normVec D eps z‖ < √D` for EVERY `z : E`. -/
theorem rmsNorm_eps_norm_lt_sqrt_dim {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (z : E) :
    ‖normVec D eps z‖ < Real.sqrt D := by
  have hsc : 0 < normScale D eps z := by
    unfold normScale
    exact Real.sqrt_pos.mpr (by positivity)
  have hnorm_eq : ‖normVec D eps z‖ = ‖z‖ / normScale D eps z := by
    unfold normVec
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hsc), inv_mul_eq_div]
  rw [hnorm_eq, div_lt_iff₀ hsc]
  have hsq : ‖z‖ ^ 2 < (Real.sqrt D * normScale D eps z) ^ 2 := by
    rw [mul_pow, Real.sq_sqrt hD.le]
    unfold normScale
    rw [Real.sq_sqrt (by positivity)]
    have hmul : D * (eps + ‖z‖ ^ 2 / D) = D * eps + ‖z‖ ^ 2 := by
      field_simp [hD.ne']
    rw [hmul]
    nlinarith
  have hrhs_nn : 0 ≤ Real.sqrt D * normScale D eps z := by positivity
  nlinarith [norm_nonneg z, sq_nonneg (Real.sqrt D * normScale D eps z - ‖z‖)]

/-- Non-strict Pre-RMSNorm sphere cap `‖normVec D eps z‖ ≤ √D` for ALL `D > 0, eps ≥ 0, z : E`. -/
theorem rmsNorm_eps_norm_le_sqrt_dim {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps) (z : E) :
    ‖normVec D eps z‖ ≤ Real.sqrt D := by
  rcases eq_or_lt_of_le heps with rfl | hpos
  · by_cases hz : z = 0
    · subst hz
      unfold normVec
      rw [smul_zero, norm_zero]
      exact Real.sqrt_nonneg D
    · rw [rmsNorm_exact_norm_clamp hD hz]
  · exact (rmsNorm_eps_norm_lt_sqrt_dim hD hpos z).le

/-- **Exact Closed-Form Steered Projection Formula:**
Along steering direction `s ≠ 0` (`ŝ = ‖s‖⁻¹ • s`), writing `u = ⟨ŝ, x⟩ + α ‖s‖` and
`R_⊥² = D ε + ‖x_⊥‖²`:
`⟨ŝ, normVec D eps (x + α • s)⟩ = √D * u / √(u² + R_⊥²)`. -/
theorem rmsNorm_steered_projection_exact {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (x : E) {s : E} (hs : s ≠ 0) (α : ℝ) :
    inner ℝ (unitDir s) (normVec D eps (x + α • s)) =
      Real.sqrt D * (inner ℝ (unitDir s) x + α * ‖s‖) /
        Real.sqrt ((inner ℝ (unitDir s) x + α * ‖s‖) ^ 2 +
          (D * eps + ‖perpComponent x s‖ ^ 2)) := by
  set u : ℝ := inner ℝ (unitDir s) x + α * ‖s‖
  set Rsq : ℝ := D * eps + ‖perpComponent x s‖ ^ 2
  have hRsq_nn : 0 ≤ Rsq := add_nonneg (mul_nonneg hD.le heps) (sq_nonneg _)
  have hscale : normScale D eps (x + α • s) = Real.sqrt (u ^ 2 + Rsq) / Real.sqrt D := by
    unfold normScale
    rw [steered_norm_sq_split x hs α]
    have harg : eps + (u ^ 2 + ‖perpComponent x s‖ ^ 2) / D = (u ^ 2 + Rsq) / D := by
      dsimp only [Rsq]
      field_simp [hD.ne']
      ring
    rw [harg, Real.sqrt_div (add_nonneg (sq_nonneg u) hRsq_nn) D]
  have hinner : inner ℝ (unitDir s) (x + α • s) = u := by
    rw [steered_orth_decomp x hs α, inner_add_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq, norm_unitDir hs, inner_unitDir_perpComponent x hs]
    ring
  unfold normVec
  rw [real_inner_smul_right, hinner, hscale]
  rcases eq_or_lt_of_le (add_nonneg (sq_nonneg u) hRsq_nn) with hzero | hpos
  · have hu0 : u = 0 := by nlinarith
    simp [hu0]
  · have hr_pos : 0 < Real.sqrt (u ^ 2 + Rsq) := Real.sqrt_pos.mpr hpos
    have hd_pos : 0 < Real.sqrt D := Real.sqrt_pos.mpr hD
    field_simp [hr_pos.ne', hd_pos.ne']

/-- Helper: `t ↦ t / √(t² + c)` is strictly increasing on all of `ℝ` whenever `c > 0`
(pure algebra, zero calculus!). -/
private theorem div_sqrt_sq_add_strictMono {c : ℝ} (hc : 0 < c) :
    StrictMono (fun t : ℝ => t / Real.sqrt (t ^ 2 + c)) := by
  have hpos_pair : ∀ a b : ℝ, 0 ≤ a → a < b →
      a / Real.sqrt (a ^ 2 + c) < b / Real.sqrt (b ^ 2 + c) := by
    intro a b ha hab
    have hra : 0 < Real.sqrt (a ^ 2 + c) := Real.sqrt_pos.mpr (by positivity)
    have hrb : 0 < Real.sqrt (b ^ 2 + c) := Real.sqrt_pos.mpr (by positivity)
    have hfa_nn : 0 ≤ a / Real.sqrt (a ^ 2 + c) := div_nonneg ha hra.le
    have hfb_nn : 0 ≤ b / Real.sqrt (b ^ 2 + c) := div_nonneg (by linarith) hrb.le
    have hsq : (a / Real.sqrt (a ^ 2 + c)) ^ 2 < (b / Real.sqrt (b ^ 2 + c)) ^ 2 := by
      rw [div_pow, div_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity),
        div_lt_div_iff₀ (by positivity) (by positivity)]
      have hsq_lt : a ^ 2 < b ^ 2 := by nlinarith
      nlinarith
    nlinarith [sq_nonneg (b / Real.sqrt (b ^ 2 + c) - a / Real.sqrt (a ^ 2 + c))]
  intro t₁ t₂ h12
  by_cases h1 : 0 ≤ t₁
  · exact hpos_pair t₁ t₂ h1 h12
  · by_cases h2 : 0 < t₂
    · have hra : 0 < Real.sqrt (t₁ ^ 2 + c) := Real.sqrt_pos.mpr (by positivity)
      have hrb : 0 < Real.sqrt (t₂ ^ 2 + c) := Real.sqrt_pos.mpr (by positivity)
      have hneg : t₁ / Real.sqrt (t₁ ^ 2 + c) < 0 := div_neg_of_neg_of_pos (not_le.mp h1) hra
      have hpos : 0 < t₂ / Real.sqrt (t₂ ^ 2 + c) := div_pos h2 hrb
      linarith
    · have hlt := hpos_pair (-t₂) (-t₁) (by linarith) (by linarith)
      have heq1 : (-t₁) ^ 2 = t₁ ^ 2 := by ring
      have heq2 : (-t₂) ^ 2 = t₂ ^ 2 := by ring
      rw [heq1, heq2, neg_div, neg_div] at hlt
      linarith

/-- **Strict Monotonicity of Steered Pre-RMSNorm Alignment (`StrictMono` on ALL of `ℝ`):**
Whenever `D * eps + ‖x_⊥‖² > 0` (i.e., `eps > 0` OR `x, s` are non-collinear),
`α ↦ ⟨ŝ, normVec D eps (x + α • s)⟩` is strictly increasing on all of `ℝ`! -/
theorem rmsNorm_steered_projection_strictMono {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (x : E) {s : E} (hs : s ≠ 0)
    (hnondeg : 0 < D * eps + ‖perpComponent x s‖ ^ 2) :
    StrictMono (fun α : ℝ => inner ℝ (unitDir s) (normVec D eps (x + α • s))) := by
  intro α₁ α₂ h12
  dsimp only
  rw [rmsNorm_steered_projection_exact hD heps x hs α₁,
    rmsNorm_steered_projection_exact hD heps x hs α₂]
  have hs_pos : 0 < ‖s‖ := norm_pos_iff.mpr hs
  have hu_lt : inner ℝ (unitDir s) x + α₁ * ‖s‖ < inner ℝ (unitDir s) x + α₂ * ‖s‖ := by
    nlinarith
  have hmono := div_sqrt_sq_add_strictMono hnondeg hu_lt
  have hmul := mul_lt_mul_of_pos_left hmono (Real.sqrt_pos.mpr hD)
  simpa only [mul_div_assoc] using hmul

/-- **Exact `O(1 / α²)` Radial Saturation Identity & Two-Sided Floor/Ceiling:**
For `u = ⟨ŝ, x⟩ + α ‖s‖ > 0` and `R_⊥² = D ε + ‖x_⊥‖² ≥ 0`, writing `r = √(u² + R_⊥²)`:
1. Exact saturation gap: `√D - ⟨ŝ, normVec D eps (x + α • s)⟩ = √D * R_⊥² / (r * (r + u))`;
2. `O(1 / α²)` upper bound: `≤ √D * R_⊥² / (2 * u²)`;
3. `O(1 / α²)` lower floor: `≥ √D * R_⊥² / (2 * (u² + R_⊥²))`! -/
theorem rmsNorm_steered_saturation_exact_and_inv_sq_bounds {D eps : ℝ} (hD : 0 < D)
    (heps : 0 ≤ eps) (x : E) {s : E} (hs : s ≠ 0) {α : ℝ}
    (hu : 0 < inner ℝ (unitDir s) x + α * ‖s‖) :
    let u := inner ℝ (unitDir s) x + α * ‖s‖
    let Rsq := D * eps + ‖perpComponent x s‖ ^ 2
    let r := Real.sqrt (u ^ 2 + Rsq)
    (Real.sqrt D - inner ℝ (unitDir s) (normVec D eps (x + α • s)) =
        Real.sqrt D * Rsq / (r * (r + u))) ∧
      (Real.sqrt D * Rsq / (2 * (u ^ 2 + Rsq)) ≤
        Real.sqrt D - inner ℝ (unitDir s) (normVec D eps (x + α • s))) ∧
      (Real.sqrt D - inner ℝ (unitDir s) (normVec D eps (x + α • s)) ≤
        Real.sqrt D * Rsq / (2 * u ^ 2)) := by
  intro u Rsq r
  have hRsq_nn : 0 ≤ Rsq := add_nonneg (mul_nonneg hD.le heps) (sq_nonneg _)
  have hu2R_pos : 0 < u ^ 2 + Rsq := by positivity
  have hr_pos : 0 < r := Real.sqrt_pos.mpr hu2R_pos
  have hr_sq : r ^ 2 = u ^ 2 + Rsq := Real.sq_sqrt hu2R_pos.le
  have hu_le_r : u ≤ r := by
    have h : u ^ 2 ≤ r ^ 2 := by linarith
    nlinarith [sq_nonneg (r - u)]
  have hexact : Real.sqrt D - inner ℝ (unitDir s) (normVec D eps (x + α • s)) =
      Real.sqrt D * Rsq / (r * (r + u)) := by
    rw [rmsNorm_steered_projection_exact hD heps x hs α]
    have hru_pos : 0 < r + u := by linarith
    have hdiff : r - u = Rsq / (r + u) := by
      rw [eq_div_iff hru_pos.ne']
      nlinarith
    calc
      Real.sqrt D - Real.sqrt D * u / r = Real.sqrt D * (r - u) / r := by
        field_simp [hr_pos.ne']
      _ = Real.sqrt D * (Rsq / (r + u)) / r := by rw [hdiff]
      _ = Real.sqrt D * Rsq / (r * (r + u)) := by field_simp [hr_pos.ne', hru_pos.ne']
  have hnum_nn : 0 ≤ Real.sqrt D * Rsq := mul_nonneg (Real.sqrt_nonneg D) hRsq_nn
  have hlo : Real.sqrt D * Rsq / (2 * (u ^ 2 + Rsq)) ≤ Real.sqrt D * Rsq / (r * (r + u)) := by
    apply div_le_div_of_nonneg_left hnum_nn (by positivity)
    nlinarith
  have hhi : Real.sqrt D * Rsq / (r * (r + u)) ≤ Real.sqrt D * Rsq / (2 * u ^ 2) := by
    apply div_le_div_of_nonneg_left hnum_nn (by positivity)
    nlinarith
  exact ⟨hexact, by linarith, by linarith⟩

/-- **Exact Asymptotic Vector Limit (`RMSNorm(x + α s) → √D · ŝ` as `α → +∞`):**
For EVERY `D > 0, eps ≥ 0, x : E, s ≠ 0`, `normVec D eps (x + α • s)` converges in norm to
`√D • unitDir s` as `α → +∞`! -/
theorem rmsNorm_steered_tendsto_ray_limit {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (x : E) {s : E} (hs : s ≠ 0) :
    Tendsto (fun α : ℝ => normVec D eps (x + α • s)) atTop (nhds (Real.sqrt D • unitDir s)) := by
  have hs_pos : 0 < ‖s‖ := norm_pos_iff.mpr hs
  set Rsq : ℝ := D * eps + ‖perpComponent x s‖ ^ 2
  have hRsq_nn : 0 ≤ Rsq := add_nonneg (mul_nonneg hD.le heps) (sq_nonneg _)
  let u : ℝ → ℝ := fun α => inner ℝ (unitDir s) x + α * ‖s‖
  have hu_atTop : Tendsto u atTop atTop :=
    tendsto_atTop_add_const_left atTop (inner ℝ (unitDir s) x)
      (tendsto_id.atTop_mul_const hs_pos)
  let bound : ℝ → ℝ := fun α =>
    Real.sqrt D * Rsq / (2 * (u α) ^ 2) + Real.sqrt D * ‖perpComponent x s‖ / u α
  have hbound_zero : Tendsto bound atTop (nhds 0) := by
    have h1 : Tendsto (fun α => Real.sqrt D * Rsq / (2 * (u α) ^ 2)) atTop (nhds 0) := by
      have hden : Tendsto (fun α => 2 * (u α) ^ 2) atTop atTop := by
        have hsq : Tendsto (fun α => (u α) ^ 2) atTop atTop :=
          (tendsto_pow_atTop (by norm_num : (2 : ℕ) ≠ 0)).comp hu_atTop
        exact Tendsto.const_mul_atTop (by norm_num : (0 : ℝ) < 2) hsq
      exact tendsto_const_nhds.div_atTop hden
    have h2 : Tendsto (fun α => Real.sqrt D * ‖perpComponent x s‖ / u α) atTop (nhds 0) :=
      tendsto_const_nhds.div_atTop hu_atTop
    simpa only [add_zero] using h1.add h2
  have hev : ∀ᶠ α in atTop, ‖normVec D eps (x + α • s) - Real.sqrt D • unitDir s‖ ≤ bound α := by
    filter_upwards [hu_atTop.eventually_gt_atTop (0 : ℝ)] with α hu_pos
    set r : ℝ := Real.sqrt ((u α) ^ 2 + Rsq)
    have hr_pos : 0 < r := Real.sqrt_pos.mpr (by positivity)
    have hu_le_r : u α ≤ r := by
      have h : (u α) ^ 2 ≤ r ^ 2 := by
        rw [Real.sq_sqrt (by positivity)]
        linarith
      nlinarith [sq_nonneg (r - u α)]
    have hscale : (normScale D eps (x + α • s))⁻¹ = Real.sqrt D / r := by
      unfold normScale
      rw [steered_norm_sq_split x hs α]
      have harg : eps + ((u α) ^ 2 + ‖perpComponent x s‖ ^ 2) / D = ((u α) ^ 2 + Rsq) / D := by
        dsimp only [Rsq]
        field_simp [hD.ne']
        ring
      rw [harg, Real.sqrt_div (by positivity) D, inv_div]
    have hdiff : normVec D eps (x + α • s) - Real.sqrt D • unitDir s =
        (Real.sqrt D * u α / r - Real.sqrt D) • unitDir s +
          (Real.sqrt D / r) • perpComponent x s := by
      unfold normVec
      rw [hscale, steered_orth_decomp x hs α, smul_add, smul_smul, sub_smul]
      have hmul : (Real.sqrt D / r) * u α = Real.sqrt D * u α / r := by ring
      rw [hmul]
      abel
    have hterm1 : ‖(Real.sqrt D * u α / r - Real.sqrt D) • unitDir s‖ ≤
        Real.sqrt D * Rsq / (2 * (u α) ^ 2) := by
      rw [norm_smul, Real.norm_eq_abs, norm_unitDir hs, mul_one, abs_sub_comm]
      have hsat := rmsNorm_steered_saturation_exact_and_inv_sq_bounds hD heps x hs hu_pos
      have hproj := rmsNorm_steered_projection_exact hD heps x hs α
      have hnn : 0 ≤ Real.sqrt D - Real.sqrt D * u α / r := by
        have h1 : Real.sqrt D * u α / r ≤ Real.sqrt D * r / r :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hu_le_r (Real.sqrt_nonneg D))
            hr_pos.le
        rw [mul_div_cancel_right₀ _ hr_pos.ne'] at h1
        linarith
      rw [abs_of_nonneg hnn]
      have hhi := hsat.2.2
      rw [hproj] at hhi
      exact hhi
    have hterm2 : ‖(Real.sqrt D / r) • perpComponent x s‖ ≤
        Real.sqrt D * ‖perpComponent x s‖ / u α := by
      rw [norm_smul, Real.norm_eq_abs,
        abs_of_nonneg (div_nonneg (Real.sqrt_nonneg D) hr_pos.le), div_mul_eq_mul_div]
      exact div_le_div_of_nonneg_left (mul_nonneg (Real.sqrt_nonneg D) (norm_nonneg _))
        hu_pos hu_le_r
    rw [hdiff]
    exact le_trans (norm_add_le _ _) (add_le_add hterm1 hterm2)
  have hnorm_zero : Tendsto (fun α => ‖normVec D eps (x + α • s) - Real.sqrt D • unitDir s‖)
      atTop (nhds 0) :=
    squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) hev hbound_zero
  exact tendsto_iff_norm_sub_tendsto_zero.mpr hnorm_zero

/-- Exact norm convergence `‖normVec D eps (x + α • s)‖ → √D` as `α → +∞`. -/
theorem rmsNorm_steered_norm_tendsto_sqrt_dim {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps)
    (x : E) {s : E} (hs : s ≠ 0) :
    Tendsto (fun α : ℝ => ‖normVec D eps (x + α • s)‖) atTop (nhds (Real.sqrt D)) := by
  have hlim := (rmsNorm_steered_tendsto_ray_limit hD heps x hs).norm
  have hnorm : ‖Real.sqrt D • unitDir s‖ = Real.sqrt D := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg D), norm_unitDir hs, mul_one]
  rwa [hnorm] at hlim

end PreRMSNormSaturation

section SimpleSpectrumRayleigh
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Quantitative Spectral-Gap Rayleigh Identifiability (`λ₁ - λ₂ = δ > 0`):**
for any finite-dimensional symmetric operator `H` with eigenbasis `e` and eigenvalues `ev`,
if mode `i₀` is separated from all other eigenvalues by a strict spectral gap `δ > 0`
(`∀ i ≠ i₀, ev i ≤ ev i₀ - δ`), then EVERY unit vector `x` satisfies:
1. `δ * (1 - ⟨e i₀, x⟩²) ≤ ev i₀ - ⟨x, H x⟩`;
2. `⟨x, H x⟩ = ev i₀ ↔ x = e i₀ ∨ x = -(e i₀)`! -/
theorem simple_top_eigenvalue_rayleigh_gap [FiniteDimensional ℝ E]
    {H : E →ₗ[ℝ] E} (hH : H.IsSymmetric) {n : ℕ} (hn : Module.finrank ℝ E = n)
    (i₀ : Fin n) {δ : ℝ} (hδ : 0 < δ)
    (hgap : ∀ i : Fin n, i ≠ i₀ → hH.eigenvalues hn i ≤ hH.eigenvalues hn i₀ - δ)
    {x : E} (hx : ‖x‖ = 1) :
    let e := hH.eigenvectorBasis hn
    δ * (1 - (inner ℝ (e i₀) x) ^ 2) ≤ hH.eigenvalues hn i₀ - inner ℝ x (H x) ∧
      (inner ℝ x (H x) = hH.eigenvalues hn i₀ ↔ x = e i₀ ∨ x = -(e i₀)) := by
  intro e
  have hnorm_sq : ∑ i : Fin n, (inner ℝ (e i) x) ^ 2 = 1 := by
    have h1 : ‖x‖ ^ 2 = ∑ i : Fin n, ‖inner ℝ (e i) x‖ ^ 2 := by simpa using (e.sum_sq_norm_inner_right x).symm
    rw [hx, one_pow] at h1; simpa [Real.norm_eq_abs, sq_abs] using h1.symm
  have hHx : H x = ∑ i : Fin n, (hH.eigenvalues hn i * inner ℝ (e i) x) • e i := by
    conv_lhs => rw [← e.sum_repr' x]
    rw [map_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_smul, hH.apply_eigenvectorBasis hn i, smul_smul, mul_comm]; simp [e]
  have hquad : inner ℝ x (H x) = ∑ i : Fin n, hH.eigenvalues hn i * (inner ℝ (e i) x) ^ 2 := by
    rw [hHx, inner_sum]
    refine Finset.sum_congr rfl fun i _ => by rw [real_inner_smul_right, real_inner_comm x (e i)]; ring
  have hdiff_eq : hH.eigenvalues hn i₀ - inner ℝ x (H x) =
      ∑ i : Fin n, (hH.eigenvalues hn i₀ - hH.eigenvalues hn i) * (inner ℝ (e i) x) ^ 2 := by
    rw [hquad]
    conv_lhs => rw [show hH.eigenvalues hn i₀ = ∑ i : Fin n, hH.eigenvalues hn i₀ * (inner ℝ (e i) x) ^ 2 by
      rw [← Finset.mul_sum, hnorm_sq, mul_one]]
    rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun _ _ => by ring
  have hrem_eq : 1 - (inner ℝ (e i₀) x) ^ 2 = ∑ i ∈ Finset.univ.erase i₀, (inner ℝ (e i) x) ^ 2 := by
    linarith [Finset.add_sum_erase Finset.univ (fun i : Fin n => (inner ℝ (e i) x) ^ 2) (Finset.mem_univ i₀)]
  have hbound : δ * (1 - (inner ℝ (e i₀) x) ^ 2) ≤ hH.eigenvalues hn i₀ - inner ℝ x (H x) := by
    rw [hdiff_eq, hrem_eq, Finset.mul_sum, ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i₀),
      sub_self, zero_mul, zero_add]
    exact Finset.sum_le_sum fun i hi =>
      mul_le_mul_of_nonneg_right (by linarith [hgap i (Finset.ne_of_mem_erase hi)]) (sq_nonneg _)
  refine ⟨hbound, ⟨fun heq => ?_, ?_⟩⟩
  · have hterm_nn : 0 ≤ ∑ i ∈ Finset.univ.erase i₀, (inner ℝ (e i) x) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hsq1 : (inner ℝ (e i₀) x) ^ 2 = 1 := le_antisymm (by linarith) (by nlinarith)
    have hproj0 : ‖x - inner ℝ (e i₀) x • e i₀‖ ^ 2 = 0 := by
      rw [norm_sub_sq_real, hx, norm_smul, Real.norm_eq_abs, e.orthonormal.1 i₀, mul_one, sq_abs,
        real_inner_smul_right, real_inner_comm (e i₀) x]; nlinarith [hsq1]
    have hx_eq : x = inner ℝ (e i₀) x • e i₀ := sub_eq_zero.mp (norm_eq_zero.mp (sq_eq_zero_iff.mp hproj0))
    rcases sq_eq_one_iff.mp hsq1 with h1 | hm1
    · exact Or.inl (by rw [hx_eq, h1, one_smul])
    · exact Or.inr (by rw [hx_eq, hm1, neg_one_smul])
  · rintro (rfl | rfl)
    · rw [hH.apply_eigenvectorBasis hn i₀, real_inner_smul_right, real_inner_self_eq_norm_sq,
        e.orthonormal.1 i₀]; simp
    · rw [map_neg, inner_neg_left, inner_neg_right, neg_neg, hH.apply_eigenvectorBasis hn i₀,
        real_inner_smul_right, real_inner_self_eq_norm_sq, e.orthonormal.1 i₀]; simp

end SimpleSpectrumRayleigh

section PearceAndRmsNorm
variable {d : ℕ}

/-- Explicit coordinate symmetric Pearce matrix `H_v ∈ ℝ^{n × n}` for weight matrices
`W_g, W_u ∈ ℝ^{m × n}`, `W_d ∈ ℝ^{p × m}`, and readout vector `v ∈ ℝ^p`:
`(H_v)_{ab} = (1/2) ∑_i (vᵀ W_d)_i ((W_g)_{ia} (W_u)_{ib} + (W_u)_{ia} (W_g)_{ib})`. -/
def pearceMatrix {m n p : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun a b =>
    (1 / 2 : ℝ) * ∑ i : Fin m,
      (∑ r : Fin p, v r * Wd r i) * (Wg i a * Wu i b + Wu i a * Wg i b)

/-- **Exact Coordinate Quadratic Identity:**
`v ⬝ᵥ bilinearMatrix Wg Wu Wd x = x ⬝ᵥ (pearceMatrix Wg Wu Wd v) *ᵥ x`. -/
theorem dotProduct_bilinearMatrix_eq_pearceMatrix {m n p : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (v : Fin p → ℝ) (x : Fin n → ℝ) :
    dotProduct v (bilinearMatrix Wg Wu Wd x) =
      dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec x) := by
  simp only [bilinearMatrix, pearceMatrix, dotProduct, Matrix.mulVec, Pi.mul_apply, Matrix.of_apply]
  have hlhs :
      ∑ r : Fin p, v r * ∑ i : Fin m, Wd r i *
          ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) =
        ∑ i : Fin m, (∑ r : Fin p, v r * Wd r i) *
          ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) := by
    have hpush : ∀ r : Fin p,
        v r * ∑ i : Fin m, Wd r i * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) =
          ∑ i : Fin m, v r * (Wd r i * ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b))) :=
      fun _ => Finset.mul_sum ..
    rw [Finset.sum_congr rfl fun r _ => hpush r, Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_congr rfl fun r _ => (mul_assoc (v r) (Wd r i) _).symm, ← Finset.sum_mul]
  have hrhs :
      ∑ a : Fin n, x a * ∑ b : Fin n,
          ((1 / 2 : ℝ) * ∑ i : Fin m,
            (∑ r : Fin p, v r * Wd r i) * (Wg i a * Wu i b + Wu i a * Wg i b)) * x b =
        ∑ i : Fin m, (∑ r : Fin p, v r * Wd r i) *
          ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b)) := by
    have hpull :
        ∑ a : Fin n, x a * ∑ b : Fin n,
            ((1 / 2 : ℝ) * ∑ i : Fin m,
              (∑ r : Fin p, v r * Wd r i) * (Wg i a * Wu i b + Wu i a * Wg i b)) * x b =
          ∑ a : Fin n, ∑ b : Fin n, ∑ i : Fin m,
            (1 / 2 : ℝ) * (∑ r : Fin p, v r * Wd r i) *
              ((Wg i a * x a) * (Wu i b * x b) + (Wu i a * x a) * (Wg i b * x b)) := by
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => ?_
      rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
    rw [hpull]
    rw [Finset.sum_congr rfl fun _ _ => Finset.sum_comm, Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    set c := ∑ r : Fin p, v r * Wd r i
    have hprod : ∀ (f g : Fin n → ℝ),
        (∑ a : Fin n, f a) * (∑ b : Fin n, g b) = ∑ a : Fin n, ∑ b : Fin n, f a * g b :=
      fun f g => by rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => Finset.mul_sum _ _ _
    have hfac :
        ∑ a : Fin n, ∑ b : Fin n, (1 / 2 : ℝ) * c *
            ((Wg i a * x a) * (Wu i b * x b) + (Wu i a * x a) * (Wg i b * x b)) =
          (1 / 2 : ℝ) * c *
            ((∑ a : Fin n, Wg i a * x a) * (∑ b : Fin n, Wu i b * x b) +
              (∑ a : Fin n, Wu i a * x a) * (∑ b : Fin n, Wg i b * x b)) := by
      rw [hprod, hprod, ← Finset.sum_add_distrib]
      simp_rw [← Finset.sum_add_distrib, Finset.mul_sum]
    rw [hfac]; ring
  rw [hlhs, hrhs]

/-- **Matrix-Form Antipodal GLU Readout = Exact Pearce Matrix Quadratic Form.** -/
theorem dotProduct_gluMatrix_even_eq_pearceMatrix {m n p : ℕ} {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (v : Fin p → ℝ) (x : Fin n → ℝ) :
    dotProduct v (gluMatrix ψ Wg Wu Wd x + gluMatrix ψ Wg Wu Wd (-x)) =
      dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec x) := by
  rw [gluMatrix_even_eq_bilinear hψ, dotProduct_bilinearMatrix_eq_pearceMatrix]

/-- Squared Euclidean norm `⟨x, x⟩` on `Fin d → ℝ`. -/
def sqNorm (x : Fin d → ℝ) : ℝ :=
  dotProduct x x

/-- RMSNorm denominator `√(‖x‖² / d + eps)`. -/
noncomputable def rmsDenom (eps : ℝ) (x : Fin d → ℝ) : ℝ :=
  Real.sqrt (sqNorm x / (d : ℝ) + eps)

/-- Per-channel RMSNorm `x ↦ (rmsDenom eps x)⁻¹ • (diag(γ) *ᵥ x)`. -/
noncomputable def rmsNorm (eps : ℝ) (γ : Fin d → ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  (rmsDenom eps x)⁻¹ • (Matrix.diagonal γ *ᵥ x)

/-- Scalar-gain RMSNorm (`γ_i = c` for all `i`). -/
noncomputable def rmsNormScalar (eps c : ℝ) (x : Fin d → ℝ) : Fin d → ℝ :=
  rmsNorm eps (fun _ => c) x

private theorem dotProduct_left_mulVec_gen {α β : Type*} [Fintype α] [Fintype β]
    (A B : Matrix β α ℝ) (x y : α → ℝ) :
    dotProduct (A *ᵥ x) (B *ᵥ y) = dotProduct x ((Aᵀ * B) *ᵥ y) := by
  rw [← Matrix.vecMul_transpose, Matrix.dotProduct_mulVec, Matrix.vecMul_vecMul,
    ← Matrix.dotProduct_mulVec]

theorem dotProduct_orthogonal (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1)
    (x y : Fin d → ℝ) :
    dotProduct (Q *ᵥ x) (Q *ᵥ y) = dotProduct x y := by
  rw [dotProduct_left_mulVec_gen, hQ, Matrix.one_mulVec]

theorem sqNorm_orthogonal (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    sqNorm (Q *ᵥ x) = sqNorm x :=
  dotProduct_orthogonal Q hQ x x

theorem rmsDenom_orthogonal (eps : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Qᵀ * Q = 1)
    (x : Fin d → ℝ) :
    rmsDenom eps (Q *ᵥ x) = rmsDenom eps x := by
  unfold rmsDenom; rw [sqNorm_orthogonal Q hQ x]

theorem rmsNormScalar_eq_smul (eps c : ℝ) (x : Fin d → ℝ) :
    rmsNormScalar eps c x = (rmsDenom eps x)⁻¹ • (c • x) := by
  ext i; simp [rmsNormScalar, rmsNorm]

/-- **Ladder Level (a) — Full `O(d)` Equivariance of Scalar Pre-RMSNorm:**
for EVERY orthogonal matrix `Q` (`Qᵀ Q = 1`) and scalar gain `c`,
`RMSNorm_c(Q x) = Q RMSNorm_c(x)`. -/
theorem rmsNormScalar_orthogonal_equivariant (eps c : ℝ) (Q : Matrix (Fin d) (Fin d) ℝ)
    (hQ : Qᵀ * Q = 1) (x : Fin d → ℝ) :
    rmsNormScalar eps c (Q *ᵥ x) = Q *ᵥ rmsNormScalar eps c x := by
  rw [rmsNormScalar_eq_smul, rmsNormScalar_eq_smul, rmsDenom_orthogonal eps Q hQ x,
    Matrix.mulVec_smul, Matrix.mulVec_smul]

/-- **Antipodal `SwiGLU` Pair Evaluates Pure Quadratic `z²` Identically:**
`siluReal z * z + siluReal (-z) * (-z) = z²` for EVERY `z ∈ ℝ` (not an approximation!). -/
theorem antipodal_swiglu_pair_pure_quadratic (z : ℝ) :
    siluReal z * z + siluReal (-z) * (-z) = z ^ 2 := by
  have hanti := siluReal_antipodal_sub z
  linear_combination z * hanti

end PearceAndRmsNorm

end

end SequenceOptim.Foundations.UnitDirAndRmsNormCore
