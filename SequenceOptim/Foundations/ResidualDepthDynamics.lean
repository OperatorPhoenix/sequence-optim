import Mathlib
import AlgebraicInference.Foundations.ControlFlipLaw
import SequenceOptim.Foundations.ReadoutConvexityLinear
import SequenceOptim.Foundations.ReadoutConvexityPreNorm
import SequenceOptim.Foundations.ReadoutConvexityShell
import SequenceOptim.Foundations.ReadoutConvexityBiased

/-!
# Residual Depth Dynamics: Angular Inertia, Edit-Leverage Lock-In & Multi-Layer Cancellation

Machine-checked, `0 sorry` formalization unifying `SequenceOptim.DecisionContracts.ReadoutConvexity`
(`normVec_two_point_lipschitz`, `sigmaMin`, `StrictGreedyCell`) and
`AlgebraicInference.Foundations.ControlFlipLaw` (`fanMargin`, `grossMass`, `classShare`, `kappa`,
`flipRadius`) across depth `L` of a pre-norm residual transformer stack:

1. **Exact Pre-Norm Residual Depth Envelope & Angular-Inertia Law:**
   - `residual_drift_le_sum`, `residual_norm_envelope`: exact cumulative norm envelope
     `‖x 0‖ - ∑ B_ℓ ≤ ‖x L‖ ≤ ‖x 0‖ + ∑ B_ℓ`.
   - `prenorm_step_angular_drift_le`, `prenorm_step_angular_drift_sigmaMin`,
     `prenorm_step_angular_drift_inv_radius`: step-by-step angular-drift ceiling
     `‖n(x_{ℓ+1}) - n(x_ℓ)‖ ≤ B_ℓ / min (σ(x_ℓ)) (σ(x_{ℓ+1})) ≤ √D * B_ℓ / R_ℓ` via
     `ReadoutConvexity.normVec_two_point_lipschitz` (`1 / R_ℓ` angular inertia).
   - `prenorm_cumulative_angular_drift_le`, `prenorm_cumulative_angular_drift_inv_radius`,
     `prenorm_cumulative_margin_preservation`: telescoping depth drift ceiling and multi-rival
     winner preservation across `L` pre-norm layers.
2. **Depth-Weighted Edit Leverage Lock-In Dichotomy:**
   - `late_edit_readout_shift_le`, `late_edit_margin_shift_le`: a late-layer edit `Δ` (`‖Δ‖ ≤ δ`)
     at residual norm `‖x‖ ≥ R` shifts any normalized linear readout by at most
     `‖w‖ * δ / σ_min(R, δ)`.
   - `edit_leverage_lock_in`, `edit_leverage_winner_lock_in`: once `R > δ + √D * ‖w‖ * δ / m`,
     NO edit of norm `≤ δ` can flip the readout sign (or strict multi-rival winner).
   - **Exact Sharp Converse (`orthogonal_edit_exact_margin`, `orthogonal_edit_flip_dichotomy`,
     `critical_edit_norm_trichotomy`):** for `x = R • v`, `w = A • e` (`e ⊥ v`, `0 < b < A √D`),
     an orthogonal edit `Δ = (-δ) • e` flips the sign **if and only if**
     `b² (ε + R² / D) < (A² - b² / D) δ²`, hitting exact zero at the critical radius
     `δ_crit(R) = b √((ε + R² / D) / (A² - b² / D))`, which scales linearly with `|R|`.
3. **Multi-Layer Cancellation Composition (`ControlFlipLaw` × Depth):**
   - `depth_margin_eq_sum_layers`, `fine_grossMass_eq_sum_layers`, `grossMass_subadditive_depth`:
     margin conservation across grains and exact gross-mass subadditivity
     `G(∑_ℓ F_ℓ) ≤ ∑_ℓ G(F_ℓ) = G_fine`.
   - `fine_kappa_ge_agg_kappa`, `fine_flipRadius_le_agg_flipRadius`: depth collapse hides
     inter-layer cancellation fragility (`κ_agg ≤ κ_fine`, `r*_fine ≤ r*_agg`).
   - `layer_budgeted_no_flip_iff`, `layer_budgeted_boundary_zero`, `layer_budgeted_flips_above`:
     sharp per-layer relative perturbation threshold `∑_ℓ ε_ℓ G_ℓ < M`.
   - `zero_sum_layer_posMass_eq_half_gross`, `zero_sum_early_layer_penalty`: adding any
     zero-sum layer (`M_early = 0`, `G_early > 0`) leaves total margin `M` unchanged while
     shifting `CS ↦ CS + (G_early / 2) / M`, `κ ↦ κ + G_early / M`, and strictly shrinking `r*`.

Extent: pure `NO DATA` / `law` (arbitrary real inner-product spaces `E`, arbitrary finite layer
and unit index sets, symbolic budgets `B_ℓ, R, δ, ε_ℓ`; zero stored weights or fixtures).
-/

namespace SequenceOptim.Foundations.ResidualDepthDynamics

open scoped BigOperators
open Finset
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open AlgebraicInference.Foundations.ControlFlipLaw
open SequenceOptim.Foundations.ReadoutConvexityLinear
open SequenceOptim.Foundations.ReadoutConvexityPreNorm
open SequenceOptim.Foundations.ReadoutConvexityShell
open SequenceOptim.Foundations.ReadoutConvexityBiased

/-! ## 1. Pre-Norm Residual Depth Envelope & Angular-Inertia Law -/

section DepthEnvelopeAndInertia

variable {E : Type*} [NormedAddCommGroup E]

/-- Exact telescoping cumulative drift of an `L`-step residual stream `x_{ℓ+1} = x_ℓ + u_ℓ`
with per-step norm bounds `‖u_ℓ‖ ≤ B_ℓ`. -/
theorem residual_drift_le_sum (x u : ℕ → E) (B : ℕ → ℝ) (L : ℕ)
    (hstep : ∀ ℓ, x (ℓ + 1) = x ℓ + u ℓ) (hb : ∀ ℓ, ‖u ℓ‖ ≤ B ℓ) :
    ‖x L - x 0‖ ≤ ∑ ℓ ∈ range L, B ℓ := by
  induction L with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, hstep n]
    calc ‖x n + u n - x 0‖ = ‖(x n - x 0) + u n‖ := by congr 1; abel
      _ ≤ ‖x n - x 0‖ + ‖u n‖ := norm_add_le _ _
      _ ≤ (∑ ℓ ∈ range n, B ℓ) + B n := add_le_add ih (hb n)

/-- **Exact Cumulative Residual Norm Envelope:**
`‖x 0‖ - ∑_{ℓ < L} B_ℓ ≤ ‖x L‖ ≤ ‖x 0‖ + ∑_{ℓ < L} B_ℓ`. -/
theorem residual_norm_envelope (x u : ℕ → E) (B : ℕ → ℝ) (L : ℕ)
    (hstep : ∀ ℓ, x (ℓ + 1) = x ℓ + u ℓ) (hb : ∀ ℓ, ‖u ℓ‖ ≤ B ℓ) :
    ‖x L‖ ≤ ‖x 0‖ + ∑ ℓ ∈ range L, B ℓ ∧ ‖x 0‖ - ∑ ℓ ∈ range L, B ℓ ≤ ‖x L‖ := by
  have hdrift := residual_drift_le_sum x u B L hstep hb
  have hup : ‖x L‖ - ‖x 0‖ ≤ ‖x L - x 0‖ := norm_sub_norm_le (x L) (x 0)
  have hlo : ‖x 0‖ - ‖x L‖ ≤ ‖x L - x 0‖ := by
    simpa only [norm_sub_rev (x L) (x 0)] using norm_sub_norm_le (x 0) (x L)
  exact ⟨by linarith, by linarith⟩

end DepthEnvelopeAndInertia

section AngularInertia

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Step-by-Step Angular-Drift Ceiling (via `ReadoutConvexity.normVec_two_point_lipschitz`):**
a pre-norm layer update `x_{ℓ+1} = x_ℓ + f_ℓ(n(x_ℓ))` with `‖f_ℓ(n(x_ℓ))‖ ≤ B_ℓ` moves the
normalized state by at most `B_ℓ / min (σ(x_ℓ)) (σ(x_{ℓ+1}))`. -/
theorem prenorm_step_angular_drift_le {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (x : ℕ → E) (f : ℕ → E → E) (B : ℕ → ℝ) (ℓ : ℕ)
    (hstep : x (ℓ + 1) = x ℓ + f ℓ (normVec D eps (x ℓ)))
    (hb : ‖f ℓ (normVec D eps (x ℓ))‖ ≤ B ℓ) :
    ‖normVec D eps (x (ℓ + 1)) - normVec D eps (x ℓ)‖ ≤
      B ℓ / min (normScale D eps (x ℓ)) (normScale D eps (x (ℓ + 1))) := by
  have hlip := normVec_two_point_lipschitz hD heps (x (ℓ + 1)) (x ℓ)
  have hdiff : x (ℓ + 1) - x ℓ = f ℓ (normVec D eps (x ℓ)) := by rw [hstep]; abel
  have hmin_pos : 0 < min (normScale D eps (x ℓ)) (normScale D eps (x (ℓ + 1))) :=
    lt_min (normScale_pos hD heps _) (normScale_pos hD heps _)
  rw [min_comm (normScale D eps (x (ℓ + 1))) (normScale D eps (x ℓ)), hdiff] at hlip
  exact le_trans hlip (div_le_div_of_nonneg_right hb hmin_pos.le)

/-- Pre-norm step drift bounded purely from the entering norm `‖x_ℓ‖` and budget `B_ℓ` via
`sigmaMin D eps ‖x_ℓ‖ (B_ℓ)`. -/
theorem prenorm_step_angular_drift_sigmaMin {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (x : ℕ → E) (f : ℕ → E → E) (B : ℕ → ℝ) (ℓ : ℕ)
    (hstep : x (ℓ + 1) = x ℓ + f ℓ (normVec D eps (x ℓ)))
    (hb : ‖f ℓ (normVec D eps (x ℓ))‖ ≤ B ℓ) :
    ‖normVec D eps (x (ℓ + 1)) - normVec D eps (x ℓ)‖ ≤
      B ℓ / sigmaMin D eps ‖x ℓ‖ (B ℓ) := by
  have h1 := prenorm_step_angular_drift_le hD heps x f B ℓ hstep hb
  have hdiff : ‖x (ℓ + 1) - x ℓ‖ ≤ B ℓ := by
    have : x (ℓ + 1) - x ℓ = f ℓ (normVec D eps (x ℓ)) := by rw [hstep]; abel
    rwa [this]
  have hsig := sigmaMin_le_min_normScale eps hD hdiff
  rw [min_comm] at hsig
  have hB0 : 0 ≤ B ℓ := le_trans (norm_nonneg _) hb
  exact le_trans h1 (div_le_div_of_nonneg_left hB0 (sigmaMin_pos hD heps _ _) hsig)

/-- **`1 / R_ℓ` Angular-Inertia Suppression:** whenever both `‖x_ℓ‖ ≥ R_ℓ` and `‖x_{ℓ+1}‖ ≥ R_ℓ`
with `R_ℓ > 0`, the normalized angular step is suppressed inversely in `R_ℓ`:
`‖n(x_{ℓ+1}) - n(x_ℓ)‖ ≤ √D * B_ℓ / R_ℓ`. -/
theorem prenorm_step_angular_drift_inv_radius {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (x : ℕ → E) (f : ℕ → E → E) (B R : ℕ → ℝ) (ℓ : ℕ)
    (hstep : x (ℓ + 1) = x ℓ + f ℓ (normVec D eps (x ℓ)))
    (hb : ‖f ℓ (normVec D eps (x ℓ))‖ ≤ B ℓ)
    (hRpos : 0 < R ℓ) (hR0 : R ℓ ≤ ‖x ℓ‖) (hR1 : R ℓ ≤ ‖x (ℓ + 1)‖) :
    ‖normVec D eps (x (ℓ + 1)) - normVec D eps (x ℓ)‖ ≤ Real.sqrt D * B ℓ / R ℓ := by
  have h1 := prenorm_step_angular_drift_le hD heps x f B ℓ hstep hb
  have hB0 : 0 ≤ B ℓ := le_trans (norm_nonneg _) hb
  have hscale_ge : ∀ z : E, R ℓ ≤ ‖z‖ → R ℓ / Real.sqrt D ≤ normScale D eps z := by
    intro z hz
    unfold normScale
    rw [Real.le_sqrt (by positivity) (by positivity)]
    have hsq : (R ℓ) ^ 2 ≤ ‖z‖ ^ 2 := pow_le_pow_left₀ hRpos.le hz 2
    rw [div_pow, Real.sq_sqrt hD.le]
    have hdiv : (R ℓ) ^ 2 / D ≤ ‖z‖ ^ 2 / D := div_le_div_of_nonneg_right hsq hD.le
    linarith
  have hmin_ge : R ℓ / Real.sqrt D ≤ min (normScale D eps (x ℓ)) (normScale D eps (x (ℓ + 1))) :=
    le_min (hscale_ge _ hR0) (hscale_ge _ hR1)
  have hpos : 0 < R ℓ / Real.sqrt D := div_pos hRpos (Real.sqrt_pos.mpr hD)
  calc ‖normVec D eps (x (ℓ + 1)) - normVec D eps (x ℓ)‖
      ≤ B ℓ / min (normScale D eps (x ℓ)) (normScale D eps (x (ℓ + 1))) := h1
    _ ≤ B ℓ / (R ℓ / Real.sqrt D) := div_le_div_of_nonneg_left hB0 hpos hmin_ge
    _ = Real.sqrt D * B ℓ / R ℓ := by
        field_simp [(Real.sqrt_pos.mpr hD).ne', hRpos.ne']

/-- **Telescoping Cumulative Angular-Drift Ceiling across `L` Pre-Norm Layers:**
`‖n(x_L) - n(x_0)‖ ≤ ∑_{ℓ < L} B_ℓ / min (σ(x_ℓ)) (σ(x_{ℓ+1}))`. -/
theorem prenorm_cumulative_angular_drift_le {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (x : ℕ → E) (f : ℕ → E → E) (B : ℕ → ℝ) (L : ℕ)
    (hstep : ∀ ℓ, x (ℓ + 1) = x ℓ + f ℓ (normVec D eps (x ℓ)))
    (hb : ∀ ℓ, ‖f ℓ (normVec D eps (x ℓ))‖ ≤ B ℓ) :
    ‖normVec D eps (x L) - normVec D eps (x 0)‖ ≤
      ∑ ℓ ∈ range L, B ℓ / min (normScale D eps (x ℓ)) (normScale D eps (x (ℓ + 1))) := by
  induction L with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ]
    have hstep_n := prenorm_step_angular_drift_le hD heps x f B n (hstep n) (hb n)
    calc ‖normVec D eps (x (n + 1)) - normVec D eps (x 0)‖
        = ‖(normVec D eps (x n) - normVec D eps (x 0)) +
            (normVec D eps (x (n + 1)) - normVec D eps (x n))‖ := by congr 1; abel
      _ ≤ ‖normVec D eps (x n) - normVec D eps (x 0)‖ +
          ‖normVec D eps (x (n + 1)) - normVec D eps (x n)‖ := norm_add_le _ _
      _ ≤ (∑ ℓ ∈ range n, B ℓ / min (normScale D eps (x ℓ)) (normScale D eps (x (ℓ + 1)))) +
          B n / min (normScale D eps (x n)) (normScale D eps (x (n + 1))) :=
          add_le_add ih hstep_n

/-- Cumulative `1 / R_ℓ`-weighted angular-inertia drift ceiling across `L` pre-norm layers. -/
theorem prenorm_cumulative_angular_drift_inv_radius {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (x : ℕ → E) (f : ℕ → E → E) (B R : ℕ → ℝ) (L : ℕ)
    (hstep : ∀ ℓ, x (ℓ + 1) = x ℓ + f ℓ (normVec D eps (x ℓ)))
    (hb : ∀ ℓ, ‖f ℓ (normVec D eps (x ℓ))‖ ≤ B ℓ)
    (hRpos : ∀ ℓ < L, 0 < R ℓ) (hR0 : ∀ ℓ < L, R ℓ ≤ ‖x ℓ‖)
    (hR1 : ∀ ℓ < L, R ℓ ≤ ‖x (ℓ + 1)‖) :
    ‖normVec D eps (x L) - normVec D eps (x 0)‖ ≤
      ∑ ℓ ∈ range L, Real.sqrt D * B ℓ / R ℓ := by
  have hsum : ∀ n ≤ L,
      ‖normVec D eps (x n) - normVec D eps (x 0)‖ ≤
        ∑ ℓ ∈ range n, Real.sqrt D * B ℓ / R ℓ := by
    intro n hn
    induction n with
    | zero => simp
    | succ m ih =>
      rw [sum_range_succ]
      have hmL : m < L := Nat.lt_of_succ_le hn
      have hstep_m := prenorm_step_angular_drift_inv_radius hD heps x f B R m
        (hstep m) (hb m) (hRpos m hmL) (hR0 m hmL) (hR1 m hmL)
      calc ‖normVec D eps (x (m + 1)) - normVec D eps (x 0)‖
          = ‖(normVec D eps (x m) - normVec D eps (x 0)) +
              (normVec D eps (x (m + 1)) - normVec D eps (x m))‖ := by congr 1; abel
        _ ≤ ‖normVec D eps (x m) - normVec D eps (x 0)‖ +
            ‖normVec D eps (x (m + 1)) - normVec D eps (x m)‖ := norm_add_le _ _
        _ ≤ (∑ ℓ ∈ range m, Real.sqrt D * B ℓ / R ℓ) + Real.sqrt D * B m / R m :=
            add_le_add (ih (Nat.le_of_lt hmL)) hstep_m
  exact hsum L le_rfl

/-- **Multi-Layer Angular-Inertia Winner Preservation:**
whenever every rival's initial normalized margin exceeds its contrast norm times the cumulative
step-by-step angular drift budget, token `s` remains the strict readout winner after `L` layers. -/
theorem prenorm_cumulative_margin_preservation {K : Type*} {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (a : K → E) (c : K → ℝ) (s : K)
    (x : ℕ → E) (f : ℕ → E → E) (B : ℕ → ℝ) (L : ℕ)
    (hstep : ∀ ℓ, x (ℓ + 1) = x ℓ + f ℓ (normVec D eps (x ℓ)))
    (hb : ∀ ℓ, ‖f ℓ (normVec D eps (x ℓ))‖ ≤ B ℓ)
    (hmargin : ∀ j : K, j ≠ s →
      ‖a s - a j‖ *
          (∑ ℓ ∈ range L, B ℓ / min (normScale D eps (x ℓ)) (normScale D eps (x (ℓ + 1)))) <
        margin a c s j (normVec D eps (x 0))) :
    normVec D eps (x L) ∈ StrictGreedyCell a c s := by
  intro j hjs
  have hdrift := prenorm_cumulative_angular_drift_le hD heps x f B L hstep hb
  have hcs : |margin a c s j (normVec D eps (x L)) - margin a c s j (normVec D eps (x 0))| ≤
      ‖a s - a j‖ * ‖normVec D eps (x L) - normVec D eps (x 0)‖ := by
    rw [margin_sub_eq_inner]
    exact abs_real_inner_le_norm _ _
  have hmul : ‖a s - a j‖ * ‖normVec D eps (x L) - normVec D eps (x 0)‖ ≤
      ‖a s - a j‖ *
        (∑ ℓ ∈ range L, B ℓ / min (normScale D eps (x ℓ)) (normScale D eps (x (ℓ + 1)))) :=
    mul_le_mul_of_nonneg_left hdrift (norm_nonneg _)
  have hpos : 0 < margin a c s j (normVec D eps (x L)) := by
    linarith [neg_abs_le (margin a c s j (normVec D eps (x L)) - margin a c s j (normVec D eps (x 0))),
      hmargin j hjs]
  unfold margin at hpos
  linarith

end AngularInertia

/-! ## 2. Depth-Weighted Edit Leverage Lock-In Dichotomy -/

section EditLeverageLockIn

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Monotonicity of `sigmaMin D eps R δ`: larger residual floor `R` and smaller edit bound `δ`
strictly tighten (increase) the minimum normalization scale. -/
theorem sigmaMin_mono {D eps R R' δ δ' : ℝ} (hD : 0 < D) (hR : R ≤ R') (hδ : δ' ≤ δ) :
    sigmaMin D eps R δ ≤ sigmaMin D eps R' δ' := by
  unfold sigmaMin
  have hmax : max (R - δ) 0 ≤ max (R' - δ') 0 :=
    max_le (le_trans (by linarith) (le_max_left _ _)) (le_max_right _ _)
  have hsq : (max (R - δ) 0) ^ 2 ≤ (max (R' - δ') 0) ^ 2 :=
    pow_le_pow_left₀ (le_max_right _ _) hmax 2
  exact Real.sqrt_le_sqrt (add_le_add_right (div_le_div_of_nonneg_right hsq hD.le) eps)

/-- **Late-Layer Edit Readout-Shift Ceiling:**
a perturbation `Δ` (`‖Δ‖ ≤ δ`) applied at residual norm `‖x‖ ≥ R` shifts any linear readout
`w` on `normVec D eps` by at most `‖w‖ * ‖Δ‖ / σ_min(R, ‖Δ‖) ≤ ‖w‖ * δ / σ_min(R, δ)`. -/
theorem late_edit_readout_shift_le {D eps R δ : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (w x Δ : E) (hR : R ≤ ‖x‖) (hδ : ‖Δ‖ ≤ δ) :
    |inner ℝ w (normVec D eps (x + Δ)) - inner ℝ w (normVec D eps x)| ≤
      ‖w‖ * δ / sigmaMin D eps R δ := by
  have hdiff : (x + Δ) - x = Δ := by abel
  have hlip := normVec_two_point_lipschitz hD heps (x + Δ) x
  have hsig1 : sigmaMin D eps ‖x‖ ‖Δ‖ ≤ min (normScale D eps (x + Δ)) (normScale D eps x) :=
    sigmaMin_le_min_normScale eps hD (by rw [hdiff])
  have hsig2 : sigmaMin D eps R δ ≤ sigmaMin D eps ‖x‖ ‖Δ‖ :=
    sigmaMin_mono hD hR hδ
  have hsig : sigmaMin D eps R δ ≤ min (normScale D eps (x + Δ)) (normScale D eps x) :=
    le_trans hsig2 hsig1
  have hsig_pos : 0 < sigmaMin D eps R δ := sigmaMin_pos hD heps R δ
  have hdrift : ‖normVec D eps (x + Δ) - normVec D eps x‖ ≤ δ / sigmaMin D eps R δ := by
    calc ‖normVec D eps (x + Δ) - normVec D eps x‖
        ≤ ‖(x + Δ) - x‖ / min (normScale D eps (x + Δ)) (normScale D eps x) := hlip
      _ ≤ ‖Δ‖ / sigmaMin D eps R δ := by
          rw [hdiff]
          exact div_le_div_of_nonneg_left (norm_nonneg Δ) hsig_pos hsig
      _ ≤ δ / sigmaMin D eps R δ := div_le_div_of_nonneg_right hδ hsig_pos.le
  have hcs : |inner ℝ w (normVec D eps (x + Δ)) - inner ℝ w (normVec D eps x)| ≤
      ‖w‖ * ‖normVec D eps (x + Δ) - normVec D eps x‖ := by
    rw [← inner_sub_right]
    exact abs_real_inner_le_norm _ _
  calc |inner ℝ w (normVec D eps (x + Δ)) - inner ℝ w (normVec D eps x)|
      ≤ ‖w‖ * ‖normVec D eps (x + Δ) - normVec D eps x‖ := hcs
    _ ≤ ‖w‖ * (δ / sigmaMin D eps R δ) := mul_le_mul_of_nonneg_left hdrift (norm_nonneg w)
    _ = ‖w‖ * δ / sigmaMin D eps R δ := by rw [mul_div_assoc]

/-- **Late-Layer Edit Margin-Shift Ceiling:** for any linear readout `(a, c)` and rival `(s, j)`. -/
theorem late_edit_margin_shift_le {K : Type*} {D eps R δ : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (a : K → E) (c : K → ℝ) (s j : K) (x Δ : E) (hR : R ≤ ‖x‖) (hδ : ‖Δ‖ ≤ δ) :
    margin a c s j (normVec D eps x) - ‖a s - a j‖ * δ / sigmaMin D eps R δ ≤
      margin a c s j (normVec D eps (x + Δ)) := by
  have h1 := late_edit_readout_shift_le hD heps (a s - a j) x Δ hR hδ
  have hrew : inner ℝ (a s - a j) (normVec D eps (x + Δ)) -
      inner ℝ (a s - a j) (normVec D eps x) =
      margin a c s j (normVec D eps (x + Δ)) - margin a c s j (normVec D eps x) := by
    rw [← inner_sub_right, ← margin_sub_eq_inner]
  rw [hrew] at h1
  linarith [neg_abs_le (margin a c s j (normVec D eps (x + Δ)) - margin a c s j (normVec D eps x))]

/-- **Depth-Weighted Edit Leverage Lock-In (`R`-Amplified Angular Inertia):**
if `‖x‖ ≥ R` exceeds the explicit lock-in threshold `δ + √D * ‖w‖ * δ / m`, then NO edit `Δ`
with `‖Δ‖ ≤ δ` can flip the sign of `⟨w, normVec D eps (x + Δ)⟩` (or with bias `b`). -/
theorem edit_leverage_lock_in_bias {D eps R δ b m : ℝ} (hD : 0 < D) (heps : 0 < eps) (hm : 0 < m)
    (w x Δ : E) (hR : R ≤ ‖x‖) (hδ : ‖Δ‖ ≤ δ)
    (hlock : δ + Real.sqrt D * ‖w‖ * δ / m < R)
    (hinit : m ≤ b + inner ℝ w (normVec D eps x)) :
    0 < b + inner ℝ w (normVec D eps (x + Δ)) := by
  have hδ0 : 0 ≤ δ := le_trans (norm_nonneg Δ) hδ
  have hRδ_pos : 0 < R - δ := by
    have : 0 ≤ Real.sqrt D * ‖w‖ * δ / m := by positivity
    linarith
  have hsig_gt : (R - δ) / Real.sqrt D < sigmaMin D eps R δ := by
    unfold sigmaMin
    rw [max_eq_left hRδ_pos.le]
    have hsq : ((R - δ) / Real.sqrt D) ^ 2 < eps + (R - δ) ^ 2 / D := by
      rw [div_pow, Real.sq_sqrt hD.le]
      linarith
    have hnn : 0 ≤ (R - δ) / Real.sqrt D := by positivity
    have hsig_pos : 0 < Real.sqrt (eps + (R - δ) ^ 2 / D) := Real.sqrt_pos.mpr (by positivity)
    have hsq2 : ((R - δ) / Real.sqrt D) ^ 2 < (Real.sqrt (eps + (R - δ) ^ 2 / D)) ^ 2 := by
      rwa [Real.sq_sqrt (by positivity)]
    nlinarith
  have hshift := late_edit_readout_shift_le hD heps w x Δ hR hδ
  have hshift_lt_m : ‖w‖ * δ / sigmaMin D eps R δ < m := by
    have hdiv1 : ‖w‖ * δ / sigmaMin D eps R δ ≤ ‖w‖ * δ / ((R - δ) / Real.sqrt D) :=
      div_le_div_of_nonneg_left (mul_nonneg (norm_nonneg w) hδ0)
        (div_pos hRδ_pos (Real.sqrt_pos.mpr hD)) hsig_gt.le
    have hdiv2 : ‖w‖ * δ / ((R - δ) / Real.sqrt D) < m := by
      rw [div_div_eq_mul_div, div_lt_iff₀ hRδ_pos]
      have h1 : Real.sqrt D * ‖w‖ * δ / m < R - δ := by linarith
      have h2 := (div_lt_iff₀ hm).mp h1
      linarith
    exact lt_of_le_of_lt hdiv1 hdiv2
  linarith [neg_abs_le (inner ℝ w (normVec D eps (x + Δ)) - inner ℝ w (normVec D eps x))]

/-- Unbiased specialization of `edit_leverage_lock_in_bias` (`b = 0`). -/
theorem edit_leverage_lock_in {D eps R δ m : ℝ} (hD : 0 < D) (heps : 0 < eps) (hm : 0 < m)
    (w x Δ : E) (hR : R ≤ ‖x‖) (hδ : ‖Δ‖ ≤ δ)
    (hlock : δ + Real.sqrt D * ‖w‖ * δ / m < R)
    (hinit : m ≤ inner ℝ w (normVec D eps x)) :
    0 < inner ℝ w (normVec D eps (x + Δ)) := by
  simpa using edit_leverage_lock_in_bias (b := 0) hD heps hm w x Δ hR hδ hlock (by simpa using hinit)

/-- Multi-rival winner lock-in: once `‖x‖ ≥ R` exceeds every rival's lock-in threshold, NO edit
of norm `≤ δ` can flip the strict winner `s`. -/
theorem edit_leverage_winner_lock_in {K : Type*} {D eps R δ : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (a : K → E) (c : K → ℝ) (s : K) (x Δ : E) (hR : R ≤ ‖x‖) (hδ : ‖Δ‖ ≤ δ)
    (hpos : ∀ j : K, j ≠ s → 0 < margin a c s j (normVec D eps x))
    (hlock : ∀ j : K, j ≠ s →
      δ + Real.sqrt D * ‖a s - a j‖ * δ / margin a c s j (normVec D eps x) < R) :
    normVec D eps (x + Δ) ∈ StrictGreedyCell a c s := by
  intro j hjs
  have hres := edit_leverage_lock_in_bias hD heps (hpos j hjs) (a s - a j) x Δ hR hδ
    (hlock j hjs) (b := c s - c j) (by
      unfold margin logit
      rw [inner_sub_left]
      linarith)
  have hrew : (c s - c j) + inner ℝ (a s - a j) (normVec D eps (x + Δ)) =
      margin a c s j (normVec D eps (x + Δ)) := by
    unfold margin logit
    rw [inner_sub_left]
    ring
  rw [hrew] at hres
  unfold margin at hres
  linarith

/-- Exact closed-form margin of an orthogonal edit `Δ = (-δ) • e` applied to a residual
`x = R • v` (`‖e‖ = ‖v‖ = 1`, `e ⊥ v`) under contrast `w = A • e` and bias `b`. -/
theorem orthogonal_edit_exact_margin {D eps A b R δ : ℝ} {e v : E}
    (he : ‖e‖ = 1) (hv : ‖v‖ = 1) (hev : inner ℝ e v = 0) :
    b + inner ℝ (A • e) (normVec D eps (R • v + (-δ) • e)) =
      b - A * δ / Real.sqrt (eps + (R ^ 2 + δ ^ 2) / D) := by
  have hnorm_sq : ‖R • v + (-δ) • e‖ ^ 2 = R ^ 2 + δ ^ 2 := by
    rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      hv, he, mul_one, mul_one, sq_abs, sq_abs, real_inner_smul_left, real_inner_smul_right,
      real_inner_comm e v, hev]
    ring
  have hinner : inner ℝ (A • e) (R • v + (-δ) • e) = -(A * δ) := by
    rw [inner_add_right, real_inner_smul_left, real_inner_smul_left, real_inner_smul_right,
      real_inner_smul_right, hev, real_inner_self_eq_norm_sq, he]
    ring
  unfold normVec normScale
  rw [real_inner_smul_right, hinner, hnorm_sq]
  ring

/-- **Sharp Edit-Leverage Lock-In Dichotomy (`↔`):**
for `x = R • v`, contrast `A • e` (`e ⊥ v`), positive initial margin `b > 0`, and orthogonal
edit `Δ = (-δ) • e` (`δ ≥ 0`), the edit strictly flips the sign iff
`b² (ε + R² / D) < (A² - b² / D) δ²` (and strictly preserves the sign iff the reverse strict
inequality holds). -/
theorem orthogonal_edit_flip_dichotomy {D eps A b R δ : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (hb : 0 < b) (hδ : 0 ≤ δ)
    {e v : E} (he : ‖e‖ = 1) (hv : ‖v‖ = 1) (hev : inner ℝ e v = 0) :
    ((b + inner ℝ (A • e) (normVec D eps (R • v + (-δ) • e)) < 0) ↔
        b ^ 2 * (eps + R ^ 2 / D) < (A ^ 2 - b ^ 2 / D) * δ ^ 2) ∧
    ((0 < b + inner ℝ (A • e) (normVec D eps (R • v + (-δ) • e))) ↔
        (A ^ 2 - b ^ 2 / D) * δ ^ 2 < b ^ 2 * (eps + R ^ 2 / D)) := by
  rw [orthogonal_edit_exact_margin he hv hev]
  set rad := eps + (R ^ 2 + δ ^ 2) / D
  have hrad : 0 < rad := by dsimp [rad]; positivity
  have hden : 0 < Real.sqrt rad := Real.sqrt_pos.mpr hrad
  have hident : (A * δ) ^ 2 - (b * Real.sqrt rad) ^ 2 =
      (A ^ 2 - b ^ 2 / D) * δ ^ 2 - b ^ 2 * (eps + R ^ 2 / D) := by
    rw [mul_pow b, Real.sq_sqrt hrad.le]
    dsimp [rad]
    ring
  have hAδ_nn : 0 ≤ A * δ := mul_nonneg hA.le hδ
  have hbden_pos : 0 < b * Real.sqrt rad := mul_pos hb hden
  constructor
  · have h1 : b - A * δ / Real.sqrt rad < 0 ↔ b * Real.sqrt rad < A * δ := by
      rw [sub_lt_zero, lt_div_iff₀ hden]
    rw [h1]
    constructor
    · intro hlt
      have hsq : (b * Real.sqrt rad) ^ 2 < (A * δ) ^ 2 := by nlinarith
      linarith
    · intro hsq_gt
      have hsq : (b * Real.sqrt rad) ^ 2 < (A * δ) ^ 2 := by linarith
      nlinarith
  · have h1 : 0 < b - A * δ / Real.sqrt rad ↔ A * δ < b * Real.sqrt rad := by
      rw [sub_pos, div_lt_iff₀ hden]
    rw [h1]
    constructor
    · intro hlt
      have hsq : (A * δ) ^ 2 < (b * Real.sqrt rad) ^ 2 := by nlinarith
      linarith
    · intro hsq_lt
      have hsq : (A * δ) ^ 2 < (b * Real.sqrt rad) ^ 2 := by linarith
      nlinarith

/-- **Exact Linear Scaling of the Critical Flip Edit Norm:**
when `0 < b < A * √D`, the critical orthogonal edit norm `δ_crit(R) = b √((ε + R²/D)/(A² - b²/D))`
hits exact zero margin at `δ = δ_crit(R)` and grows strictly linearly in `|R|`
(`b / √(D * A² - b²) * |R| < δ_crit(R)`). -/
theorem critical_edit_norm_trichotomy {D eps A b R : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (hb0 : 0 < b) (hb : b < A * Real.sqrt D)
    {e v : E} (he : ‖e‖ = 1) (hv : ‖v‖ = 1) (hev : inner ℝ e v = 0) :
    let δ_crit := b * Real.sqrt ((eps + R ^ 2 / D) / (A ^ 2 - b ^ 2 / D))
    0 < δ_crit ∧
    b / Real.sqrt (D * A ^ 2 - b ^ 2) * |R| < δ_crit ∧
    b + inner ℝ (A • e) (normVec D eps (R • v + (-δ_crit) • e)) = 0 := by
  intro δ_crit
  have hgap : 0 < A ^ 2 - b ^ 2 / D := by
    have hsq : b ^ 2 < (A * Real.sqrt D) ^ 2 := by nlinarith
    rw [mul_pow, Real.sq_sqrt hD.le] at hsq
    rw [sub_pos, div_lt_iff₀ hD]
    exact hsq
  have hDgap : 0 < D * A ^ 2 - b ^ 2 := by
    have : D * (A ^ 2 - b ^ 2 / D) = D * A ^ 2 - b ^ 2 := by field_simp [hD.ne']
    nlinarith
  have hδ_pos : 0 < δ_crit := by
    dsimp [δ_crit]
    exact mul_pos hb0 (Real.sqrt_pos.mpr (by positivity))
  have hδ_sq : δ_crit ^ 2 = b ^ 2 * ((eps + R ^ 2 / D) / (A ^ 2 - b ^ 2 / D)) := by
    dsimp [δ_crit]
    rw [mul_pow, Real.sq_sqrt (by positivity)]
  have hlin_lt : b / Real.sqrt (D * A ^ 2 - b ^ 2) * |R| < δ_crit := by
    have hsq_lt : (b / Real.sqrt (D * A ^ 2 - b ^ 2) * |R|) ^ 2 < δ_crit ^ 2 := by
      rw [mul_pow, div_pow, Real.sq_sqrt hDgap.le, sq_abs, hδ_sq]
      have hlhs : b ^ 2 / (D * A ^ 2 - b ^ 2) * R ^ 2 =
          b ^ 2 * ((R ^ 2 / D) / (A ^ 2 - b ^ 2 / D)) := by
        field_simp [hD.ne', hgap.ne', hDgap.ne']
      rw [hlhs]
      have hdiv_lt : (R ^ 2 / D) / (A ^ 2 - b ^ 2 / D) < (eps + R ^ 2 / D) / (A ^ 2 - b ^ 2 / D) :=
        div_lt_div_of_pos_right (by linarith) hgap
      exact mul_lt_mul_of_pos_left hdiv_lt (sq_pos_of_pos hb0)
    have hnn : 0 ≤ b / Real.sqrt (D * A ^ 2 - b ^ 2) * |R| := by positivity
    nlinarith
  have hzero : b + inner ℝ (A • e) (normVec D eps (R • v + (-δ_crit) • e)) = 0 := by
    have hdic := orthogonal_edit_flip_dichotomy hD heps hA hb0 hδ_pos.le he hv hev (R := R)
    have heq : (A ^ 2 - b ^ 2 / D) * δ_crit ^ 2 = b ^ 2 * (eps + R ^ 2 / D) := by
      rw [hδ_sq, mul_left_comm, mul_div_cancel₀ _ hgap.ne']
    have hnot_lt : ¬ b + inner ℝ (A • e) (normVec D eps (R • v + (-δ_crit) • e)) < 0 := by
      rw [hdic.1]; linarith
    have hnot_gt : ¬ 0 < b + inner ℝ (A • e) (normVec D eps (R • v + (-δ_crit) • e)) := by
      rw [hdic.2]; linarith
    linarith
  exact ⟨hδ_pos, hlin_lt, hzero⟩

end EditLeverageLockIn

/-! ## 3. Multi-Layer Cancellation Composition (`ControlFlipLaw` × Depth) -/

section MultiLayerCancellation

variable {LIdx UIdx : Type*}

/-- Margin conservation across depth grains: the collapsed-depth fan margin equals the sum of
per-layer margins and equals the fine-grain product fan margin on `Ls ×ˢ Us`. -/
theorem depth_margin_eq_sum_layers (Ls : Finset LIdx) (Us : Finset UIdx) (F : LIdx → UIdx → ℝ) :
    fanMargin Us (fun i => ∑ ℓ ∈ Ls, F ℓ i) = ∑ ℓ ∈ Ls, fanMargin Us (F ℓ) ∧
      fanMargin (Ls ×ˢ Us) (fun p => F p.1 p.2) = ∑ ℓ ∈ Ls, fanMargin Us (F ℓ) := by
  unfold fanMargin
  exact ⟨Finset.sum_comm, Finset.sum_product Ls Us (fun p => F p.1 p.2)⟩

/-- Fine-grain gross mass on `Ls ×ˢ Us` equals the sum of per-layer gross masses. -/
theorem fine_grossMass_eq_sum_layers (Ls : Finset LIdx) (Us : Finset UIdx) (F : LIdx → UIdx → ℝ) :
    grossMass (Ls ×ˢ Us) (fun p => F p.1 p.2) = ∑ ℓ ∈ Ls, grossMass Us (F ℓ) := by
  unfold grossMass
  exact Finset.sum_product Ls Us (fun p => |F p.1 p.2|)

/-- **Gross-Mass Subadditivity Across Depth:**
collapsing layers into `agg_i = ∑_ℓ F_{ℓ,i}` can only hide opposing contributions:
`G(∑_ℓ F_ℓ) ≤ ∑_ℓ G(F_ℓ) = G_fine`. -/
theorem grossMass_subadditive_depth (Ls : Finset LIdx) (Us : Finset UIdx) (F : LIdx → UIdx → ℝ) :
    grossMass Us (fun i => ∑ ℓ ∈ Ls, F ℓ i) ≤ ∑ ℓ ∈ Ls, grossMass Us (F ℓ) := by
  unfold grossMass
  rw [Finset.sum_comm]
  exact Finset.sum_le_sum fun i _ => Finset.abs_sum_le_sum_abs (fun ℓ => F ℓ i) Ls

/-- **Depth-Collapse Condition-Number & Flip-Radius Hierarchy:**
for any positively oriented depth-decomposed fan (`M > 0`), the fine-grain `(layer, unit)` fan
has condition number at least as large (`κ_agg ≤ κ_fine`) and sharp no-flip radius at most as
large (`r*_fine ≤ r*_agg`) as the depth-collapsed fan. -/
theorem fine_kappa_ge_agg_kappa (Ls : Finset LIdx) (Us : Finset UIdx) (F : LIdx → UIdx → ℝ)
    (hM : 0 < ∑ ℓ ∈ Ls, fanMargin Us (F ℓ)) :
    kappa Us (fun i => ∑ ℓ ∈ Ls, F ℓ i) ≤ kappa (Ls ×ˢ Us) (fun p => F p.1 p.2) ∧
      flipRadius (Ls ×ˢ Us) (fun p => F p.1 p.2) ≤ flipRadius Us (fun i => ∑ ℓ ∈ Ls, F ℓ i) := by
  obtain ⟨hm_agg, hm_fine⟩ := depth_margin_eq_sum_layers Ls Us F
  have hG_sub := grossMass_subadditive_depth Ls Us F
  rw [← fine_grossMass_eq_sum_layers] at hG_sub
  have hkap : kappa Us (fun i => ∑ ℓ ∈ Ls, F ℓ i) ≤ kappa (Ls ×ˢ Us) (fun p => F p.1 p.2) := by
    unfold kappa
    rw [hm_agg, hm_fine]
    exact div_le_div_of_nonneg_right hG_sub hM.le
  have hkap_pos : 0 < kappa Us (fun i => ∑ ℓ ∈ Ls, F ℓ i) := by
    have hM_agg : 0 < fanMargin Us (fun i => ∑ ℓ ∈ Ls, F ℓ i) := by linarith
    exact lt_of_lt_of_le zero_lt_one (one_le_kappa hM_agg)
  refine ⟨hkap, ?_⟩
  unfold flipRadius
  exact inv_anti₀ hkap_pos hkap

/-- **Sharp Layer-Budgeted No-Flip Equivalence (`↔`):**
when each layer `ℓ ∈ Ls` undergoes coordinatewise-relative perturbation `|δ_{ℓ,i}| ≤ ε_ℓ |F_{ℓ,i}|`
(`ε_ℓ ≥ 0`), EVERY admissible perturbation preserves `0 < M'` **if and only if** the
gross-mass-weighted layer budget satisfies `∑_ℓ ε_ℓ * G_ℓ < M`. -/
theorem layer_budgeted_no_flip_iff (Ls : Finset LIdx) (Us : Finset UIdx)
    (F : LIdx → UIdx → ℝ) (ε : LIdx → ℝ)
    (hε : ∀ ℓ ∈ Ls, 0 ≤ ε ℓ) :
    (∀ δ : LIdx → UIdx → ℝ,
        (∀ ℓ ∈ Ls, AdmissibleRel Us (F ℓ) (ε ℓ) (δ ℓ)) →
        0 < ∑ ℓ ∈ Ls, fanMargin Us (fun i => F ℓ i + δ ℓ i)) ↔
      (∑ ℓ ∈ Ls, ε ℓ * grossMass Us (F ℓ)) < ∑ ℓ ∈ Ls, fanMargin Us (F ℓ) := by
  constructor
  · intro hall
    let δ : LIdx → UIdx → ℝ := fun ℓ => adversarialPert (F ℓ) (ε ℓ)
    have hadm : ∀ ℓ ∈ Ls, AdmissibleRel Us (F ℓ) (ε ℓ) (δ ℓ) :=
      fun ℓ hℓ => adversarialPert_admissible Us (F ℓ) (hε ℓ hℓ)
    have hpos := hall δ hadm
    have heq : ∑ ℓ ∈ Ls, fanMargin Us (fun i => F ℓ i + δ ℓ i) =
        (∑ ℓ ∈ Ls, fanMargin Us (F ℓ)) - ∑ ℓ ∈ Ls, ε ℓ * grossMass Us (F ℓ) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun ℓ _ => adversarialPert_margin_eq Us (F ℓ) (ε ℓ)
    linarith
  · intro hlt δ hadm
    have hlow : (∑ ℓ ∈ Ls, fanMargin Us (F ℓ)) - ∑ ℓ ∈ Ls, ε ℓ * grossMass Us (F ℓ) ≤
        ∑ ℓ ∈ Ls, fanMargin Us (fun i => F ℓ i + δ ℓ i) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_le_sum fun ℓ hℓ => perturbed_margin_lower_bound (hadm ℓ hℓ)
    linarith

/-- Exact boundary zero attainment for the layer-budgeted perturbation class at
`∑_ℓ ε_ℓ G_ℓ = M`. -/
theorem layer_budgeted_boundary_zero (Ls : Finset LIdx) (Us : Finset UIdx)
    (F : LIdx → UIdx → ℝ) (ε : LIdx → ℝ) (hε : ∀ ℓ ∈ Ls, 0 ≤ ε ℓ)
    (heq : ∑ ℓ ∈ Ls, ε ℓ * grossMass Us (F ℓ) = ∑ ℓ ∈ Ls, fanMargin Us (F ℓ)) :
    let δ : LIdx → UIdx → ℝ := fun ℓ => adversarialPert (F ℓ) (ε ℓ)
    (∀ ℓ ∈ Ls, AdmissibleRel Us (F ℓ) (ε ℓ) (δ ℓ)) ∧
      ∑ ℓ ∈ Ls, fanMargin Us (fun i => F ℓ i + δ ℓ i) = 0 := by
  intro δ
  refine ⟨fun ℓ hℓ => adversarialPert_admissible Us (F ℓ) (hε ℓ hℓ), ?_⟩
  have hsum : ∑ ℓ ∈ Ls, fanMargin Us (fun i => F ℓ i + δ ℓ i) =
      (∑ ℓ ∈ Ls, fanMargin Us (F ℓ)) - ∑ ℓ ∈ Ls, ε ℓ * grossMass Us (F ℓ) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun ℓ _ => adversarialPert_margin_eq Us (F ℓ) (ε ℓ)
  linarith

/-- Strict flip above the layer-budgeted threshold `∑_ℓ ε_ℓ G_ℓ > M`. -/
theorem layer_budgeted_flips_above (Ls : Finset LIdx) (Us : Finset UIdx)
    (F : LIdx → UIdx → ℝ) (ε : LIdx → ℝ) (hε : ∀ ℓ ∈ Ls, 0 ≤ ε ℓ)
    (hgt : ∑ ℓ ∈ Ls, fanMargin Us (F ℓ) < ∑ ℓ ∈ Ls, ε ℓ * grossMass Us (F ℓ)) :
    let δ : LIdx → UIdx → ℝ := fun ℓ => adversarialPert (F ℓ) (ε ℓ)
    (∀ ℓ ∈ Ls, AdmissibleRel Us (F ℓ) (ε ℓ) (δ ℓ)) ∧
      ∑ ℓ ∈ Ls, fanMargin Us (fun i => F ℓ i + δ ℓ i) < 0 := by
  intro δ
  refine ⟨fun ℓ hℓ => adversarialPert_admissible Us (F ℓ) (hε ℓ hℓ), ?_⟩
  have hsum : ∑ ℓ ∈ Ls, fanMargin Us (fun i => F ℓ i + δ ℓ i) =
      (∑ ℓ ∈ Ls, fanMargin Us (F ℓ)) - ∑ ℓ ∈ Ls, ε ℓ * grossMass Us (F ℓ) := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun ℓ _ => adversarialPert_margin_eq Us (F ℓ) (ε ℓ)
  linarith

end MultiLayerCancellation

section ZeroSumEarlyLayerPenalty

variable {ι : Type*}

/-- Any zero-sum layer (`M_early = 0`) splits its gross mass equally between positive and opposing
contributions: `P_early = N_early = G_early / 2`. -/
theorem zero_sum_layer_posMass_eq_half_gross (s_early : Finset ι) (f : ι → ℝ)
    (hzero : fanMargin s_early f = 0) :
    posMass s_early f = grossMass s_early f / 2 ∧ negMass s_early f = grossMass s_early f / 2 := by
  have hsub := posMass_sub_negMass s_early f
  have hadd := posMass_add_negMass s_early f
  exact ⟨by linarith, by linarith⟩

/-- **Zero-Sum Early-Layer Penalty (`ControlFlipLaw` × Depth):**
attaching ANY disjoint zero-sum layer `s_early` (`fanMargin s_early f = 0`, `0 < grossMass s_early f`)
to a positively oriented fan `s_rest` (`0 < fanMargin s_rest f`) preserves total margin `M`
identically while strictly inflating `CS` by `(G_early / 2) / M`, strictly inflating `κ` by
`G_early / M`, and strictly shrinking the sharp flip radius `r*`.
(Generalizes `ControlFlipLaw.cancellation_injection_exact` from a 2-neuron `(+c, -c)` pair to an
arbitrary zero-sum layer of any width.) -/
theorem zero_sum_early_layer_penalty [DecidableEq ι]
    (s_early s_rest : Finset ι) (f : ι → ℝ)
    (hdisj : Disjoint s_early s_rest)
    (hzero : fanMargin s_early f = 0)
    (hposG : 0 < grossMass s_early f)
    (hM : 0 < fanMargin s_rest f) :
    fanMargin (s_early ∪ s_rest) f = fanMargin s_rest f ∧
    posMass (s_early ∪ s_rest) f = posMass s_rest f + grossMass s_early f / 2 ∧
    grossMass (s_early ∪ s_rest) f = grossMass s_rest f + grossMass s_early f ∧
    classShare (s_early ∪ s_rest) f = classShare s_rest f + (grossMass s_early f / 2) / fanMargin s_rest f ∧
    kappa (s_early ∪ s_rest) f = kappa s_rest f + grossMass s_early f / fanMargin s_rest f ∧
    classShare s_rest f < classShare (s_early ∪ s_rest) f ∧
    kappa s_rest f < kappa (s_early ∪ s_rest) f ∧
    flipRadius (s_early ∪ s_rest) f < flipRadius s_rest f := by
  have hmargin : fanMargin (s_early ∪ s_rest) f = fanMargin s_rest f := by
    unfold fanMargin
    rw [Finset.sum_union hdisj]
    change fanMargin s_early f + fanMargin s_rest f = fanMargin s_rest f
    linarith
  have hpos_early := (zero_sum_layer_posMass_eq_half_gross s_early f hzero).1
  have hpos : posMass (s_early ∪ s_rest) f = posMass s_rest f + grossMass s_early f / 2 := by
    unfold posMass
    rw [Finset.sum_union hdisj]
    change posMass s_early f + posMass s_rest f = posMass s_rest f + grossMass s_early f / 2
    linarith
  have hgross : grossMass (s_early ∪ s_rest) f = grossMass s_rest f + grossMass s_early f := by
    unfold grossMass
    rw [Finset.sum_union hdisj]
    change grossMass s_early f + grossMass s_rest f = grossMass s_rest f + grossMass s_early f
    ring
  have hcs_eq : classShare (s_early ∪ s_rest) f =
      classShare s_rest f + (grossMass s_early f / 2) / fanMargin s_rest f := by
    unfold classShare
    rw [hmargin, hpos, add_div]
  have hkap_eq : kappa (s_early ∪ s_rest) f =
      kappa s_rest f + grossMass s_early f / fanMargin s_rest f := by
    unfold kappa
    rw [hmargin, hgross, add_div]
  have hcs_lt : classShare s_rest f < classShare (s_early ∪ s_rest) f := by
    rw [hcs_eq]
    linarith [div_pos (half_pos hposG) hM]
  have hkap_lt : kappa s_rest f < kappa (s_early ∪ s_rest) f := by
    rw [hkap_eq]
    linarith [div_pos hposG hM]
  have hrad_lt : flipRadius (s_early ∪ s_rest) f < flipRadius s_rest f := by
    rw [flipRadius_eq_margin_div_grossMass, flipRadius_eq_margin_div_grossMass, hmargin, hgross]
    have hG : 0 < grossMass s_rest f := grossMass_pos_of_margin_pos hM
    exact div_lt_div_of_pos_left hM hG (by linarith)
  exact ⟨hmargin, hpos, hgross, hcs_eq, hkap_eq, hcs_lt, hkap_lt, hrad_lt⟩

end ZeroSumEarlyLayerPenalty

end SequenceOptim.Foundations.ResidualDepthDynamics
