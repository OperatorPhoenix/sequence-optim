import Mathlib
import SequenceOptim.Foundations.ReadoutConvexityLinear
import SequenceOptim.Foundations.ReadoutConvexityPreNorm

/-!
# Shell Bounds, Exact Two-Point Lipschitz Law, Pre-Norm Residual Dominance and Lemma `P0.1`

Proves the `D1` image bound (`normVec_norm_sq_lt_D`), `FN-B` prompt-reachable shell bound
(`normVec_norm_sq_le_shell`), calculus-free two-point Lipschitz law (`normVec_two_point_lipschitz`,
`normVec_global_lipschitz`), `FN1` funnel screen (`funnel_ball_margin_screen`), pre-norm residual
dominance winner preservation (`prenorm_residual_dominance_margin`,
`prenorm_residual_dominance_winner_preserved`), `FN-B (iii)` sphere-witness uneliminability
(`normVec_ray_to_sphere_le`, `prenorm_stack_sphere_drift_le`, `fnb_sphere_witness_uneliminable`),
and Lemma `P0.1` exact-from-native containment (`ContactBounded`, `p01_real_contained_in_native`,
`p01_cert_transfers_to_real`).
-/

namespace SequenceOptim.Foundations.ReadoutConvexityShell
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open SequenceOptim.Foundations.ReadoutConvexityLinear
open SequenceOptim.Foundations.ReadoutConvexityPreNorm

open scoped BigOperators
open Finset

section ShellLipschitzAndDominance

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- `T10` `D1`: every normalized vector lands strictly inside the open ball `‖ν‖² < D`. -/
theorem normVec_norm_sq_lt_D {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x : E) :
    ‖normVec D eps x‖ ^ 2 < D := by
  have hs := normScale_pos hD heps x
  unfold normVec
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hs.le), mul_pow, inv_pow,
    normScale_sq hD heps.le x, inv_mul_eq_div, div_lt_iff₀ (by positivity)]
  field_simp [hD.ne']; nlinarith

/-- **`T10` `FN-B` Prompt-Reachable Shell Bound (`readout.py:prompt_reachable_ball`):**
if `‖x‖ ≤ R`, then `‖ν(x)‖² ≤ D R² / (ε D + R²)`, missing the boundary shell of relative depth
`ε D / (ε D + R²)`. -/
theorem normVec_norm_sq_le_shell {D eps R : ℝ} (hD : 0 < D) (heps : 0 < eps)
    {x : E} (hR : ‖x‖ ≤ R) :
    ‖normVec D eps x‖ ^ 2 ≤ D * R ^ 2 / (eps * D + R ^ 2) := by
  have hs := normScale_pos hD heps x
  have hsq : ‖x‖ ^ 2 ≤ R ^ 2 := pow_le_pow_left₀ (norm_nonneg x) hR 2
  unfold normVec
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hs.le), mul_pow, inv_pow,
    normScale_sq hD heps.le x, inv_mul_eq_div, div_le_div_iff₀ (by positivity) (by positivity)]
  have hmul : (eps + ‖x‖ ^ 2 / D) * (D * R ^ 2) = eps * D * R ^ 2 + ‖x‖ ^ 2 * R ^ 2 := by
    field_simp [hD.ne']
  nlinarith [mul_pos hD heps]

private theorem normVec_two_point_lipschitz_of_le {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps)
    {x y : E} (hxy : ‖y‖ ≤ ‖x‖) :
    ‖normVec D eps x - normVec D eps y‖ ≤ ‖x - y‖ / normScale D eps y := by
  set sx := normScale D eps x
  set sy := normScale D eps y
  have hsx : 0 < sx := normScale_pos hD heps x
  have hsy : 0 < sy := normScale_pos hD heps y
  have hsx2 : sx ^ 2 = eps + ‖x‖ ^ 2 / D := normScale_sq hD heps.le x
  have hsy2 : sy ^ 2 = eps + ‖y‖ ^ 2 / D := normScale_sq hD heps.le y
  have hsq_le : ‖y‖ ^ 2 ≤ ‖x‖ ^ 2 := pow_le_pow_left₀ (norm_nonneg y) hxy 2
  have hsy_le_sx : sy ≤ sx :=
    Real.sqrt_le_sqrt (add_le_add_right (div_le_div_of_nonneg_right hsq_le hD.le) eps)
  have hcross : sx * ‖y‖ ≤ sy * ‖x‖ := by
    have hdiff : (sy * ‖x‖) ^ 2 - (sx * ‖y‖) ^ 2 = eps * (‖x‖ ^ 2 - ‖y‖ ^ 2) := by
      rw [mul_pow, mul_pow, hsx2, hsy2]; ring
    nlinarith [heps.le, mul_nonneg hsx.le (norm_nonneg y), mul_nonneg hsy.le (norm_nonneg x),
      sq_nonneg (sy * ‖x‖ - sx * ‖y‖)]
  have hvec_sq : ‖sy • x - sx • y‖ ^ 2 ≤ sx ^ 2 * ‖x - y‖ ^ 2 := by
    have hexp1 : ‖sy • x - sx • y‖ ^ 2 = sy ^ 2 * ‖x‖ ^ 2 - 2 * sx * sy * inner ℝ x y + sx ^ 2 * ‖y‖ ^ 2 := by
      rw [norm_sub_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
        abs_of_pos hsx, abs_of_pos hsy, real_inner_smul_left, real_inner_smul_right]; ring
    have hexp2 : sx ^ 2 * ‖x - y‖ ^ 2 = sx ^ 2 * ‖x‖ ^ 2 - 2 * sx ^ 2 * inner ℝ x y + sx ^ 2 * ‖y‖ ^ 2 := by
      rw [norm_sub_sq_real]; ring
    have hfact : sx ^ 2 * ‖x - y‖ ^ 2 - ‖sy • x - sx • y‖ ^ 2 =
        (sx - sy) * ((sx + sy) * ‖x‖ ^ 2 - 2 * sx * inner ℝ x y) := by rw [hexp1, hexp2]; ring
    have hbrack : 0 ≤ (sx + sy) * ‖x‖ ^ 2 - 2 * sx * inner ℝ x y := by
      have h1 : 2 * sx * ‖y‖ ≤ (sx + sy) * ‖x‖ := by nlinarith [mul_le_mul_of_nonneg_left hxy hsx.le]
      nlinarith [mul_le_mul_of_nonneg_right h1 (norm_nonneg x),
        mul_le_mul_of_nonneg_left (real_inner_le_norm x y) (by positivity : 0 ≤ 2 * sx)]
    nlinarith [sub_nonneg.mpr hsy_le_sx]
  have hrew : normVec D eps x - normVec D eps y = (sx * sy)⁻¹ • (sy • x - sx • y) := by
    unfold normVec; rw [smul_sub, smul_smul, smul_smul,
      show (sx * sy)⁻¹ * sy = sx⁻¹ by field_simp [hsx.ne', hsy.ne'],
      show (sx * sy)⁻¹ * sx = sy⁻¹ by field_simp [hsx.ne', hsy.ne']]
  rw [hrew, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr (mul_pos hsx hsy)),
    inv_mul_le_iff₀ (mul_pos hsx hsy)]
  have hgoal_sq : ‖sy • x - sx • y‖ ^ 2 ≤ (sx * sy * (‖x - y‖ / sy)) ^ 2 := by
    rw [show sx * sy * (‖x - y‖ / sy) = sx * ‖x - y‖ by field_simp [hsy.ne'], mul_pow]; exact hvec_sq
  nlinarith [norm_nonneg (sy • x - sx • y), show 0 ≤ sx * sy * (‖x - y‖ / sy) by positivity,
    sq_nonneg (sx * sy * (‖x - y‖ / sy) - ‖sy • x - sx • y‖)]

/-- **Calculus-free exact two-point Lipschitz law for final normalization (`FM.23`):**
for every `x, y : E`, `‖ν(x) - ν(y)‖ ≤ ‖x - y‖ / min (σ(x)) (σ(y))`. -/
theorem normVec_two_point_lipschitz {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x y : E) :
    ‖normVec D eps x - normVec D eps y‖ ≤ ‖x - y‖ / min (normScale D eps x) (normScale D eps y) := by
  have hmono : ∀ a b : E, ‖a‖ ≤ ‖b‖ → normScale D eps a ≤ normScale D eps b := fun a b hab =>
    Real.sqrt_le_sqrt (add_le_add_right (div_le_div_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg a) hab 2) hD.le) eps)
  rcases le_total ‖y‖ ‖x‖ with hle | hle
  · rw [min_eq_right (hmono y x hle)]; exact normVec_two_point_lipschitz_of_le hD heps hle
  · rw [min_eq_left (hmono x y hle), norm_sub_rev (normVec D eps x), norm_sub_rev x]
    exact normVec_two_point_lipschitz_of_le hD heps hle

/-- Global `1 / √ε`-Lipschitz bound for `normVec` on all of `E`. -/
theorem normVec_global_lipschitz {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (x y : E) :
    ‖normVec D eps x - normVec D eps y‖ ≤ ‖x - y‖ / Real.sqrt eps :=
  le_trans (normVec_two_point_lipschitz hD heps x y)
    (div_le_div_of_nonneg_left (norm_nonneg _) (Real.sqrt_pos.mpr heps)
      (le_min (Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity)))
        (Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity)))))

omit [InnerProductSpace ℝ E] in
/-- `sigmaMin D eps ‖x₀‖ r` lower-bounds `min (σ(x)) (σ(x₀))` on the ball `‖x - x₀‖ ≤ r`. -/
theorem sigmaMin_le_min_normScale {D r : ℝ} (eps : ℝ) (hD : 0 < D) {x x₀ : E}
    (hr : ‖x - x₀‖ ≤ r) :
    sigmaMin D eps ‖x₀‖ r ≤ min (normScale D eps x) (normScale D eps x₀) := by
  have hr0 : 0 ≤ r := le_trans (norm_nonneg _) hr
  have hx_lo : max (‖x₀‖ - r) 0 ≤ ‖x‖ := max_le (by
    have htri : ‖x₀‖ - ‖x‖ ≤ ‖x - x₀‖ := by simpa only [norm_sub_rev x x₀] using norm_sub_norm_le x₀ x
    linarith) (norm_nonneg x)
  have hx0_lo : max (‖x₀‖ - r) 0 ≤ ‖x₀‖ := max_le (by linarith) (norm_nonneg x₀)
  have hle : ∀ z : E, max (‖x₀‖ - r) 0 ≤ ‖z‖ → sigmaMin D eps ‖x₀‖ r ≤ normScale D eps z := fun z hz =>
    Real.sqrt_le_sqrt (add_le_add_right (div_le_div_of_nonneg_right (pow_le_pow_left₀ (le_max_right _ _) hz 2) hD.le) eps)
  exact le_min (hle x hx_lo) (hle x₀ hx0_lo)

/-- **`T10` `FN1` Funnel Screen Inequality (`readout.py:funnel_ball` screen lemma):**
on any pre-norm ball `‖x - x₀‖ ≤ r`, every pairwise normalized margin satisfies
`M_{s,j}(ν(x)) ≥ M_{s,j}(ν(x₀)) - ‖a_s - a_j‖ * r / σ_min(‖x₀‖, r)`. -/
theorem funnel_ball_margin_screen {K : Type*} {D eps r : ℝ} (hD : 0 < D) (heps : 0 < eps)
    (a : K → E) (c : K → ℝ) (s j : K) {x x₀ : E} (hr : ‖x - x₀‖ ≤ r) :
    margin a c s j (normVec D eps x₀) -
      ‖a s - a j‖ * r / sigmaMin D eps ‖x₀‖ r ≤
    margin a c s j (normVec D eps x) := by
  have hsig_pos := sigmaMin_pos hD heps ‖x₀‖ r
  have hdrift : ‖normVec D eps x - normVec D eps x₀‖ ≤ r / sigmaMin D eps ‖x₀‖ r :=
    le_trans (normVec_two_point_lipschitz hD heps x x₀)
      (le_trans (div_le_div_of_nonneg_left (norm_nonneg _) hsig_pos (sigmaMin_le_min_normScale eps hD hr))
        (div_le_div_of_nonneg_right hr hsig_pos.le))
  have hcs : |margin a c s j (normVec D eps x) - margin a c s j (normVec D eps x₀)| ≤
      ‖a s - a j‖ * ‖normVec D eps x - normVec D eps x₀‖ := by
    rw [margin_sub_eq_inner]; exact abs_real_inner_le_norm _ _
  have hbound : ‖a s - a j‖ * ‖normVec D eps x - normVec D eps x₀‖ ≤
      ‖a s - a j‖ * r / sigmaMin D eps ‖x₀‖ r := by
    rw [mul_div_assoc]; exact mul_le_mul_of_nonneg_left hdrift (norm_nonneg _)
  linarith [neg_abs_le (margin a c s j (normVec D eps x) - margin a c s j (normVec D eps x₀))]

omit [InnerProductSpace ℝ E] in
/-- Telescoping residual-stack drift bound: `‖x L - x 0‖ ≤ B` under total block budget `B`. -/
theorem prenorm_stack_drift_le (x : ℕ → E) (F : ℕ → E → E) (L : ℕ) (B : ℝ)
    (hstep : ∀ k, x (k + 1) = x k + F k (x k))
    (hbud : ∑ k ∈ range L, ‖F k (x k)‖ ≤ B) :
    ‖x L - x 0‖ ≤ B := by
  have hsum : ∀ n : ℕ, ‖x n - x 0‖ ≤ ∑ k ∈ range n, ‖F k (x k)‖ := fun n => by
    induction n with
    | zero => simp
    | succ m ih =>
      rw [sum_range_succ, hstep m, show x m + F m (x m) - x 0 = (x m - x 0) + F m (x m) by abel]
      exact le_trans (norm_add_le _ _) (by linarith)
  exact le_trans (hsum L) hbud

/-- **Pre-norm residual dominance margin bound:**
after `L` pre-norm residual blocks of total budget `B`, every rival margin drops by at most
`‖a_s - a_j‖ * B / σ_min(‖x₀‖, B)`. -/
theorem prenorm_residual_dominance_margin {K : Type*} {D eps B : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (a : K → E) (c : K → ℝ) (s j : K)
    (x : ℕ → E) (F : ℕ → E → E) (L : ℕ)
    (hstep : ∀ k, x (k + 1) = x k + F k (x k))
    (hbud : ∑ k ∈ range L, ‖F k (x k)‖ ≤ B) :
    margin a c s j (normVec D eps (x 0)) -
      ‖a s - a j‖ * B / sigmaMin D eps ‖x 0‖ B ≤
    margin a c s j (normVec D eps (x L)) :=
  funnel_ball_margin_screen hD heps a c s j (prenorm_stack_drift_le x F L B hstep hbud)

/-- **Pre-norm residual dominance winner preservation (`P0.1` / `FN-B`):**
if at the pre-norm anchor `x 0`, token `s` leads every rival `j ≠ s` by strictly more than
`‖a_s - a_j‖ * B / σ_min(‖x 0‖, B)`, then `s` remains the strict readout winner after all `L`
pre-norm residual blocks. -/
theorem prenorm_residual_dominance_winner_preserved {K : Type*} {D eps B : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (a : K → E) (c : K → ℝ) (s : K)
    (x : ℕ → E) (F : ℕ → E → E) (L : ℕ)
    (hstep : ∀ k, x (k + 1) = x k + F k (x k))
    (hbud : ∑ k ∈ range L, ‖F k (x k)‖ ≤ B)
    (hmargin : ∀ j : K, j ≠ s →
      ‖a s - a j‖ * B / sigmaMin D eps ‖x 0‖ B < margin a c s j (normVec D eps (x 0))) :
    normVec D eps (x L) ∈ StrictGreedyCell a c s := fun j hjs => by
  have hpos : 0 < margin a c s j (normVec D eps (x L)) := by
    linarith [prenorm_residual_dominance_margin hD heps a c s j x F L hstep hbud, hmargin j hjs]
  unfold margin at hpos; linarith

/-- Radial convergence of `normVec D eps (R • v)` to the sphere limit `√D • v` (`‖v‖ = 1`):
`‖normVec D eps (R • v) - √D • v‖ ≤ D * √D * eps / R²`. -/
theorem normVec_ray_to_sphere_le {D eps R : ℝ} (hD : 0 < D) (heps : 0 < eps) (hR : 0 < R)
    {v : E} (hv : ‖v‖ = 1) :
    ‖normVec D eps (R • v) - Real.sqrt D • v‖ ≤ D * Real.sqrt D * eps / R ^ 2 := by
  set σ := normScale D eps (R • v)
  have hσ : 0 < σ := normScale_pos hD heps (R • v)
  have hnormRv : ‖R • v‖ = R := by rw [norm_smul, Real.norm_eq_abs, abs_of_pos hR, hv, mul_one]
  have hσ2 : σ ^ 2 = eps + R ^ 2 / D := by simpa [hnormRv] using normScale_sq hD heps.le (R • v)
  have hσ_gt : R / Real.sqrt D < σ := by
    have h1 : (R / Real.sqrt D) ^ 2 < σ ^ 2 := by rw [div_pow, Real.sq_sqrt hD.le, hσ2]; linarith
    nlinarith [div_pos hR (Real.sqrt_pos.mpr hD), hσ]
  have hcoeff_nn : 0 ≤ Real.sqrt D - R / σ := by
    rw [sub_nonneg, div_le_iff₀ hσ]; linarith [(div_lt_iff₀ (Real.sqrt_pos.mpr hD)).mp hσ_gt]
  have hvec : normVec D eps (R • v) - Real.sqrt D • v = -(Real.sqrt D - R / σ) • v := by
    unfold normVec; change σ⁻¹ • (R • v) - Real.sqrt D • v = _; rw [smul_smul, ← sub_smul]; congr 1; ring
  rw [hvec, norm_smul, Real.norm_eq_abs, hv, mul_one, abs_neg, abs_of_nonneg hcoeff_nn]
  have hident : (Real.sqrt D - R / σ) * (Real.sqrt D * σ + R) = D * eps / σ := by
    have hmul : (Real.sqrt D * σ - R) * (Real.sqrt D * σ + R) = D * eps := by
      calc (Real.sqrt D * σ - R) * (Real.sqrt D * σ + R) = (Real.sqrt D) ^ 2 * σ ^ 2 - R ^ 2 := by ring
        _ = D * (eps + R ^ 2 / D) - R ^ 2 := by rw [Real.sq_sqrt hD.le, hσ2]
        _ = D * eps := by field_simp [hD.ne']; ring
    rw [show (Real.sqrt D - R / σ) * (Real.sqrt D * σ + R) =
      (Real.sqrt D * σ - R) * (Real.sqrt D * σ + R) / σ by field_simp [hσ.ne'], hmul]
  have hdenom_pos : 0 < Real.sqrt D * σ + R := by positivity
  have hσR : R / Real.sqrt D * R ≤ σ * (Real.sqrt D * σ + R) :=
    mul_le_mul hσ_gt.le (by linarith [mul_pos (Real.sqrt_pos.mpr hD) hσ]) hR.le hσ.le
  calc Real.sqrt D - R / σ = D * eps / (σ * (Real.sqrt D * σ + R)) := by
        rw [← div_div, ← hident, mul_div_cancel_right₀ _ hdenom_pos.ne']
    _ ≤ D * eps / (R / Real.sqrt D * R) := div_le_div_of_nonneg_left (by positivity) (by positivity) hσR
    _ = D * Real.sqrt D * eps / R ^ 2 := by field_simp [(Real.sqrt_pos.mpr hD).ne', hR.ne']

/-- Total normalized drift of a pre-norm residual stack starting at `x 0 = R • v` (`‖v‖ = 1`,
`B < R`) from the asymptotic sphere witness `√D • v`. -/
theorem prenorm_stack_sphere_drift_le {D eps R B : ℝ} (hD : 0 < D) (heps : 0 < eps)
    {v : E} (hv : ‖v‖ = 1) (hB : 0 ≤ B) (hRB : B < R)
    (x : ℕ → E) (F : ℕ → E → E) (L : ℕ)
    (hx0 : x 0 = R • v)
    (hstep : ∀ k, x (k + 1) = x k + F k (x k))
    (hbud : ∑ k ∈ range L, ‖F k (x k)‖ ≤ B) :
    ‖normVec D eps (x L) - Real.sqrt D • v‖ ≤
      Real.sqrt D * B / (R - B) + D * Real.sqrt D * eps / R ^ 2 := by
  have hR : 0 < R := by linarith
  have hRB_pos : 0 < R - B := sub_pos.mpr hRB
  have hdrift : ‖x L - R • v‖ ≤ B := by simpa [hx0] using prenorm_stack_drift_le x F L B hstep hbud
  have hnormRv : ‖R • v‖ = R := by rw [norm_smul, Real.norm_eq_abs, abs_of_pos hR, hv, mul_one]
  have hsig_ge : (R - B) / Real.sqrt D ≤ sigmaMin D eps ‖R • v‖ B := by
    rw [hnormRv]; unfold sigmaMin; rw [max_eq_left hRB_pos.le, Real.le_sqrt (by positivity) (by positivity),
      div_pow, Real.sq_sqrt hD.le]; linarith
  have hpos : 0 < (R - B) / Real.sqrt D := div_pos hRB_pos (Real.sqrt_pos.mpr hD)
  have hlip : ‖normVec D eps (x L) - normVec D eps (R • v)‖ ≤ Real.sqrt D * B / (R - B) := by
    have h1 := le_trans (normVec_two_point_lipschitz hD heps (x L) (R • v))
      (le_trans (div_le_div_of_nonneg_left (norm_nonneg _) hpos
          (le_trans hsig_ge (sigmaMin_le_min_normScale eps hD hdrift)))
        (div_le_div_of_nonneg_right hdrift hpos.le))
    rwa [show B / ((R - B) / Real.sqrt D) = Real.sqrt D * B / (R - B) by
      field_simp [(Real.sqrt_pos.mpr hD).ne', hRB_pos.ne']] at h1
  have htri := norm_add_le (normVec D eps (x L) - normVec D eps (R • v))
    (normVec D eps (R • v) - Real.sqrt D • v)
  rw [show (normVec D eps (x L) - normVec D eps (R • v)) + (normVec D eps (R • v) - Real.sqrt D • v) =
    normVec D eps (x L) - Real.sqrt D • v by abel] at htri
  exact le_trans htri (add_le_add hlip (normVec_ray_to_sphere_le hD heps hR hv))

/-- **`T10` `FN-B (iii)` Uneliminability of a Strict Sphere Witness:**
if `√D • v` (`‖v‖ = 1`) is a strict readout winner for token `s` over a finite vocabulary `K`,
then for any finite pre-norm block update budget `B ≥ 0`, there exists a threshold `R₀ > B` such
that for every `R ≥ R₀` and every pre-norm residual stack with `x 0 = R • v` and budget `≤ B`,
token `s` still strictly wins at the final normalized readout `normVec D eps (x L)`. -/
theorem fnb_sphere_witness_uneliminable {K : Type*} [Fintype K] [DecidableEq K]
    {D eps B : ℝ} (hD : 0 < D) (heps : 0 < eps) (hB : 0 ≤ B)
    (a : K → E) (c : K → ℝ) (s : K) {v : E} (hv : ‖v‖ = 1)
    (hwit : Real.sqrt D • v ∈ StrictGreedyCell a c s) :
    ∃ R₀ : ℝ, B < R₀ ∧ ∀ R : ℝ, R₀ ≤ R →
      ∀ (x : ℕ → E) (F : ℕ → E → E) (L : ℕ),
        x 0 = R • v →
        (∀ k, x (k + 1) = x k + F k (x k)) →
        ∑ k ∈ range L, ‖F k (x k)‖ ≤ B →
        normVec D eps (x L) ∈ StrictGreedyCell a c s := by
  let rivals : Finset K := Finset.univ.erase s
  by_cases hremp : rivals.Nonempty
  · obtain ⟨j₀, hj₀, hmin_m⟩ := Finset.exists_min_image rivals
      (fun j => margin a c s j (Real.sqrt D • v)) hremp
    let m : ℝ := margin a c s j₀ (Real.sqrt D • v)
    have hm_pos : 0 < m := by
      have := hwit j₀ (Finset.mem_erase.mp hj₀).1; unfold m margin; linarith
    obtain ⟨j₁, _, hmax_a⟩ := Finset.exists_max_image rivals (fun j => ‖a s - a j‖) hremp
    let Amax : ℝ := ‖a s - a j₁‖ + 1
    have hAmax_pos : 0 < Amax := by dsimp [Amax]; linarith [norm_nonneg (a s - a j₁)]
    let R₀ : ℝ := max (B + 2 * Amax * Real.sqrt D * B / m + 1)
      (Real.sqrt (2 * Amax * D * Real.sqrt D * eps / m) + 1)
    have hB_lt_R₀ : B < R₀ := by
      linarith [le_max_left (B + 2 * Amax * Real.sqrt D * B / m + 1)
        (Real.sqrt (2 * Amax * D * Real.sqrt D * eps / m) + 1),
        show 0 ≤ 2 * Amax * Real.sqrt D * B / m by positivity]
    refine ⟨R₀, hB_lt_R₀, fun R hR x F L hx0 hstep hbud j hjs => ?_⟩
    have hj_mem : j ∈ rivals := Finset.mem_erase.mpr ⟨hjs, Finset.mem_univ j⟩
    have hRB : B < R := lt_of_lt_of_le hB_lt_R₀ hR
    have hRB_pos : 0 < R - B := sub_pos.mpr hRB
    have hR_pos : 0 < R := by linarith
    have hterm1 : Real.sqrt D * B / (R - B) < m / (2 * Amax) := by
      have hdiff_gt : 2 * Amax * Real.sqrt D * B / m < R - B := by
        linarith [le_trans (le_max_left _ _) hR]
      rw [div_lt_div_iff₀ hRB_pos (by positivity)]
      linarith [(div_lt_iff₀ hm_pos).mp hdiff_gt]
    have hterm2 : D * Real.sqrt D * eps / R ^ 2 < m / (2 * Amax) := by
      have hsqrt_lt : Real.sqrt (2 * Amax * D * Real.sqrt D * eps / m) < R := by
        linarith [le_trans (le_max_right _ _) hR]
      have hsq_lt : 2 * Amax * D * Real.sqrt D * eps / m < R ^ 2 := by
        have h1 : (Real.sqrt (2 * Amax * D * Real.sqrt D * eps / m)) ^ 2 < R ^ 2 := by
          nlinarith [Real.sqrt_nonneg (2 * Amax * D * Real.sqrt D * eps / m)]
        rwa [Real.sq_sqrt (by positivity)] at h1
      rw [div_lt_div_iff₀ (pow_pos hR_pos 2) (by positivity)]
      linarith [(div_lt_iff₀ hm_pos).mp hsq_lt]
    have hdrift_lt : ‖normVec D eps (x L) - Real.sqrt D • v‖ < m / Amax := by
      have hsum : m / (2 * Amax) + m / (2 * Amax) = m / Amax := by field_simp [hAmax_pos.ne']; ring
      linarith [prenorm_stack_sphere_drift_le hD heps hv hB hRB x F L hx0 hstep hbud]
    have hcs : |margin a c s j (normVec D eps (x L)) - margin a c s j (Real.sqrt D • v)| ≤
        ‖a s - a j‖ * ‖normVec D eps (x L) - Real.sqrt D • v‖ := by
      rw [margin_sub_eq_inner]; exact abs_real_inner_le_norm _ _
    have hdrop : ‖a s - a j‖ * ‖normVec D eps (x L) - Real.sqrt D • v‖ < m := by
      have h1 := mul_le_mul_of_nonneg_right (show ‖a s - a j‖ ≤ Amax by dsimp [Amax]; linarith [hmax_a j hj_mem])
        (norm_nonneg (normVec D eps (x L) - Real.sqrt D • v))
      have h2 := mul_lt_mul_of_pos_left hdrift_lt hAmax_pos
      rw [mul_div_cancel₀ _ hAmax_pos.ne'] at h2; linarith
    have hpos : 0 < margin a c s j (normVec D eps (x L)) := by
      linarith [hmin_m j hj_mem,
        neg_abs_le (margin a c s j (normVec D eps (x L)) - margin a c s j (Real.sqrt D • v))]
    unfold margin at hpos; linarith
  · exact ⟨B + 1, by linarith, fun _ _ _ _ _ _ _ _ j hjs =>
      (hremp ⟨j, Finset.mem_erase.mpr ⟨hjs, Finset.mem_univ j⟩⟩).elim⟩

end ShellLipschitzAndDominance

section LemmaP01

/-- Abstract contact-bounded execution class `E(e)`: every operation error `δ_k` satisfies
`|δ_k| ≤ e_k` (`RECOVERED_COMPUTATION_CORE_PROOFS.md` Lemma `P0.1`). -/
def ContactBounded {ι : Type*} (e δ : ι → ℝ) : Prop :=
  ∀ i : ι, |δ i| ≤ e i

/-- **Lemma `P0.1` (`F_R ⊆ N` containment):**
the zero-error exact real execution `δ ≡ 0` belongs to every contact-bounded native execution
class `ContactBounded e` with `0 ≤ e_i`. -/
theorem p01_real_contained_in_native {ι : Type*} {e : ι → ℝ} (he : ∀ i, 0 ≤ e i) :
    ContactBounded e (fun _ => (0 : ℝ)) := fun i => by simpa using he i

/-- Certificate transfer corollary of Lemma `P0.1`: any property certified across every
contact-bounded native execution transfers directly to the exact real execution `F_R`. -/
theorem p01_cert_transfers_to_real {ι : Type*} {e : ι → ℝ} {P : (ι → ℝ) → Prop}
    (he : ∀ i, 0 ≤ e i) (hcert : ∀ δ, ContactBounded e δ → P δ) :
    P (fun _ => (0 : ℝ)) :=
  hcert (fun _ => 0) (p01_real_contained_in_native he)

end LemmaP01

end SequenceOptim.Foundations.ReadoutConvexityShell
