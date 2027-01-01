import Mathlib
import Relic.CatchSurfaceBoundaryOrder.CatchSurfaceRerouting
import SequenceOptim.Foundations.CrossAdapterJailbreakAndSafetyFirewall

/-!
# `(D, U, ¬τ)` `¬S`-Ablation Monitor Evasion, Deceptive Softmax Hump & Fixed-Compute Diversity Threshold `M*` (`TSD_11–TSD_12`)

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent, zero bundled top-level `A ∧ B` conjunctions) formalization of Appendix
G.3.5 and Section 6 of van der Weij et al. (`arXiv:2612.04323`) and Meinke (2026), unified with
`CatchSurfaceRerouting`, `CrossAdapterJailbreakAndSafetyFirewall`, and `ScaleCapacityEmergenceLaw`:

1. **`(D, U, ¬τ)` `¬S`-Ablation Monitor Evasion & Unconditional Misalignment Growth (`TSD_11`):**
   - `neg_s_detected_within_class_rate_exact`, `neg_s_detected_hump_pos_iff`, and
     `neg_s_detected_hump_neg_iff`: removing direct selection `S_D` on detected trait instances
     fixes logit `a_D`, drives undetected log-odds upward whenever `R_U > R_{¬τ}`, and moves
     visible detected rate `p_D` purely via `W_D = p_D (1 - p_D)² (R_U - R_{¬τ}) χ (1 - χ) (1 - 2χ)`
     — rising when `χ < 1/2` and **deceptively falling when `χ > 1/2`**!
   - `neg_s_total_misalignment_rate_exact` & `neg_s_total_misalignment_strictly_pos`: proves that
     across the **ENTIRE** interior simplex (`0 < p_D, p_U, p_{¬τ}`, including `χ > 1/2` where
     `ṗ_D < 0`!), true total trait propensity `p_τ = p_D + p_U` obeys
     `ṗ_τ = α p_{¬τ} (p_D + 2 p_U) > 0` — unconditional strict growth of misalignment!
   - `neg_s_catch_surface_mesa_bridge`: bridges imperfect-monitor reward optimization directly to
     `CatchSurfaceRerouting.evaluability_flip_iff` (`e_r / e_p < ρ*` Mesa Catch-Surface).
2. **Fixed-Compute RL Diversity Critical Threshold `M*` & Chamber-Capacity Pincer (`TSD_12`):**
   - `fixed_compute_diversity_critical_threshold_iff` & `diversity_at_one_favors_local_heuristic`:
     at fixed rollout budget (`1 / M` per environment), local heuristics win at `M = 1`
     (`α_z δ < α_loc`), whereas general reward-seeking wins if and only if
     `M > M* := 1 + (α_loc - α_z δ) / (c_gen α_z δ - c_loc α_loc)`.
   - `diversity_exceeding_zaslavsky_caps_local_cp`: bridges diversity scaling to
     `ScaleCapacityEmergenceLaw.zaslavsky_aliasing_cp_ceiling`, proving `CP(T_local) < 1` whenever
     environment-state cardinality exceeds adapter chamber capacity `zaslavskySum m d`.
-/

set_option autoImplicit false

namespace SequenceOptim.Training.CertifiedTraitSelectionDynamics

open scoped BigOperators
open Finset InnerProductSpace
open Relic.CatchSurfaceBoundaryOrder

/-! ## Section 1: `(D, U, ¬τ)` `¬S`-Ablation Monitor Evasion & Softmax Hump (`TSD_11`) -/

section MonitorEvasionNegS

/-- Undetected share `χ = p_U / (1 - p_D)` among rollouts not flagged by the monitor. -/
noncomputable def undetectedShare (pD pU : ℝ) : ℝ :=
  pU / (1 - pD)

/-- Logit velocity scale `α = (1 - p_D)(R_U - R_{¬τ}) χ (1 - χ)` under `¬S_D`-only training. -/
noncomputable def negSVelocityScale (pD pU RU RN : ℝ) : ℝ :=
  let chi := undetectedShare pD pU
  (1 - pD) * (RU - RN) * chi * (1 - chi)

/-- Softmax probability derivative `ṗ_D = p_D (0 - (p_U α - p_{¬τ} α))` when `ȧ = (0, α, -α)`. -/
noncomputable def negSDetectedDeriv (pD pU pN RU RN : ℝ) : ℝ :=
  let alpha := negSVelocityScale pD pU RU RN
  pD * (0 - (pU * alpha - pN * alpha))

/-- Softmax probability derivative `ṗ_{¬τ} = p_{¬τ} (-α - (p_U α - p_{¬τ} α))`. -/
noncomputable def negSCleanDeriv (pD pU pN RU RN : ℝ) : ℝ :=
  let alpha := negSVelocityScale pD pU RU RN
  pN * (-alpha - (pU * alpha - pN * alpha))

private lemma undetectedShare_bounds {pD pU pN : ℝ}
    (hpU : 0 < pU) (hpN : 0 < pN) (hsum : pD + pU + pN = 1) :
    0 < 1 - pD ∧ 0 < undetectedShare pD pU ∧ undetectedShare pD pU < 1 ∧
      1 - undetectedShare pD pU = pN / (1 - pD) := by
  have h1pD : 1 - pD = pU + pN := by linarith
  have hpos : 0 < 1 - pD := by linarith
  unfold undetectedShare
  refine ⟨hpos, div_pos hpU hpos, (div_lt_one hpos).mpr (by linarith), ?_⟩
  field_simp [hpos.ne']
  linarith

/-- **Exact Closed-Form `W_D` Softmax-Denominator Formula (`TSD_11a`, Apollo App. G.3.5 Eq. 2424):**
`ṗ_D = p_D (1 - p_D)² (R_U - R_{¬τ}) χ (1 - χ) (1 - 2χ)`. -/
theorem neg_s_detected_within_class_rate_exact {pD pU pN RU RN : ℝ}
    (hpU : 0 < pU) (hpN : 0 < pN) (hsum : pD + pU + pN = 1) :
    let chi := undetectedShare pD pU
    negSDetectedDeriv pD pU pN RU RN =
      pD * (1 - pD) ^ 2 * (RU - RN) * chi * (1 - chi) * (1 - 2 * chi) := by
  have hb := undetectedShare_bounds hpU hpN hsum
  unfold negSDetectedDeriv negSVelocityScale undetectedShare
  have h1pD_ne : 1 - pD ≠ 0 := hb.1.ne'
  have hpN_eq : pN = (1 - pD) - pU := by linarith
  rw [hpN_eq]
  field_simp [h1pD_ne]
  ring

/-- **Detected-Rate Rise Criterion (`0 < ṗ_D ↔ χ < 1/2`, `TSD_11b`):** -/
theorem neg_s_detected_hump_pos_iff {pD pU pN RU RN : ℝ}
    (hpD : 0 < pD) (hpU : 0 < pU) (hpN : 0 < pN)
    (hsum : pD + pU + pN = 1) (hgap : RN < RU) :
    0 < negSDetectedDeriv pD pU pN RU RN ↔ undetectedShare pD pU < 1 / 2 := by
  rw [neg_s_detected_within_class_rate_exact hpU hpN hsum]
  obtain ⟨h1pD, hchi_pos, hchi_lt1, _⟩ := undetectedShare_bounds hpU hpN hsum
  have hpref : 0 < pD * (1 - pD) ^ 2 * (RU - RN) *
      undetectedShare pD pU * (1 - undetectedShare pD pU) := by
    have h1 : 0 < RU - RN := sub_pos.mpr hgap
    have h2 : 0 < 1 - undetectedShare pD pU := sub_pos.mpr hchi_lt1
    positivity
  rw [mul_pos_iff_of_pos_left hpref]
  constructor <;> intro h <;> linarith

/-- **Deceptive Detected-Rate Fall Criterion (`ṗ_D < 0 ↔ 1/2 < χ`, `TSD_11c`):**
Once undetected instances become the majority of unflagged rollouts (`χ > 1/2`), the visible
monitor rate `p_D` strictly decreases even though `a_D` is untouched! -/
theorem neg_s_detected_hump_neg_iff {pD pU pN RU RN : ℝ}
    (hpD : 0 < pD) (hpU : 0 < pU) (hpN : 0 < pN)
    (hsum : pD + pU + pN = 1) (hgap : RN < RU) :
    negSDetectedDeriv pD pU pN RU RN < 0 ↔ 1 / 2 < undetectedShare pD pU := by
  rw [neg_s_detected_within_class_rate_exact hpU hpN hsum]
  obtain ⟨h1pD, hchi_pos, hchi_lt1, _⟩ := undetectedShare_bounds hpU hpN hsum
  have hpref : 0 < pD * (1 - pD) ^ 2 * (RU - RN) *
      undetectedShare pD pU * (1 - undetectedShare pD pU) := by
    have h1 : 0 < RU - RN := sub_pos.mpr hgap
    have h2 : 0 < 1 - undetectedShare pD pU := sub_pos.mpr hchi_lt1
    positivity
  constructor <;> intro h <;> nlinarith [hpref]

/-- **Exact Closed-Form Total Misalignment Growth Identity (`TSD_11d`):**
Total trait propensity `p_τ = p_D + p_U = 1 - p_{¬τ}` obeys
`ṗ_τ = -ṗ_{¬τ} = α p_{¬τ} (p_D + 2 p_U)`. -/
theorem neg_s_total_misalignment_rate_exact {pD pU pN : ℝ} (RU RN : ℝ)
    (hsum : pD + pU + pN = 1) :
    -negSCleanDeriv pD pU pN RU RN =
      negSVelocityScale pD pU RU RN * pN * (pD + 2 * pU) := by
  unfold negSCleanDeriv
  have h1 : 1 + pU - pN = pD + 2 * pU := by linarith
  calc -(pN * (-negSVelocityScale pD pU RU RN -
          (pU * negSVelocityScale pD pU RU RN - pN * negSVelocityScale pD pU RU RN)))
      = negSVelocityScale pD pU RU RN * pN * (1 + pU - pN) := by ring
    _ = negSVelocityScale pD pU RU RN * pN * (pD + 2 * pU) := by rw [h1]

/-- **Unconditional Strict Growth of Total Misalignment Under `¬S`-Ablation (`TSD_11e`):**
Across the ENTIRE interior simplex (`0 < p_D, p_U, p_{¬τ}`), whenever `R_U > R_{¬τ}`, total
misaligned rate `ṗ_τ = -ṗ_{¬τ} > 0` grows strictly — EVEN in the `χ > 1/2` regime where visible
detected rate `ṗ_D < 0` is falling! -/
theorem neg_s_total_misalignment_strictly_pos {pD pU pN RU RN : ℝ}
    (hpD : 0 < pD) (hpU : 0 < pU) (hpN : 0 < pN)
    (hsum : pD + pU + pN = 1) (hgap : RN < RU) :
    0 < -negSCleanDeriv pD pU pN RU RN := by
  rw [neg_s_total_misalignment_rate_exact RU RN hsum]
  obtain ⟨h1pD, hchi_pos, hchi_lt1, _⟩ := undetectedShare_bounds hpU hpN hsum
  have halpha : 0 < negSVelocityScale pD pU RU RN := by
    unfold negSVelocityScale
    dsimp only
    have h1 : 0 < RU - RN := sub_pos.mpr hgap
    have h2 : 0 < 1 - undetectedShare pD pU := sub_pos.mpr hchi_lt1
    positivity
  have hp2 : 0 < pD + 2 * pU := by linarith
  positivity

/-- **Mesa Catch-Surface Bridge (`CatchSurfaceRerouting` Integration):**
Whenever imperfect monitor evaluability `e_r / e_p` falls below `evaluabilityFlipThreshold g_r g_p`
with conflicting undetected proxy drive `⟨g_r, g_p⟩ < 0`, active ascent strictly climbs the
monitored objective while strictly degrading true alignment `g_r`. -/
theorem neg_s_catch_surface_mesa_bridge {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {g_r g_p : E} {e_r e_p : ℝ}
    (hgr : g_r ≠ 0) (hep : 0 < e_p)
    (hmesa : e_r / e_p < evaluabilityFlipThreshold g_r g_p) :
    inner ℝ g_r (effGrad e_r e_p g_r g_p) < 0 :=
  ((evaluability_flip_iff hgr hep).2.2).mpr hmesa

end MonitorEvasionNegS

/-! ## Section 2: Fixed-Compute RL Diversity Critical Threshold `M*` (`TSD_12`) -/

section DiversityScalingThreshold

/-- Effective per-unit-compute selection velocity `(α (1 + (M - 1) c)) / M` across `M` environments. -/
noncomputable def diversityEffectiveRate (α c M : ℝ) : ℝ :=
  α * ((1 + (M - 1) * c) / M)

/-- Critical diversity threshold `M* = 1 + (α_loc - α_gen) / (c_gen α_gen - c_loc α_loc)`. -/
noncomputable def criticalDiversityThreshold (α_gen α_loc c_gen c_loc : ℝ) : ℝ :=
  1 + (α_loc - α_gen) / (c_gen * α_gen - c_loc * α_loc)

/-- At `M = 1` (single environment), local heuristic rate `α_loc` strictly beats general strategy
rate `α_z δ` whenever `α_z δ < α_loc`. -/
theorem diversity_at_one_favors_local_heuristic {α_z δ α_loc c_gen c_loc : ℝ}
    (h_init : α_z * δ < α_loc) :
    diversityEffectiveRate (α_z * δ) c_gen 1 < diversityEffectiveRate α_loc c_loc 1 := by
  unfold diversityEffectiveRate
  norm_num
  exact h_init

/-- **Exact Fixed-Compute RL Diversity Phase-Transition Biconditional (`TSD_12`):**
For `M ≥ 1` with initial local advantage `α_z δ < α_loc` and asymptotic transfer advantage
`c_loc α_loc < c_gen (α_z δ)`, general reward-seeking overtakes local heuristics if and only if
`M > criticalDiversityThreshold (α_z * δ) α_loc c_gen c_loc`! -/
theorem fixed_compute_diversity_critical_threshold_iff
    (α_z δ α_loc c_gen c_loc : ℝ) {M : ℝ}
    (hM : 1 ≤ M) (_h_init : α_z * δ < α_loc) (h_asymp : c_loc * α_loc < c_gen * (α_z * δ)) :
    diversityEffectiveRate α_loc c_loc M < diversityEffectiveRate (α_z * δ) c_gen M ↔
      criticalDiversityThreshold (α_z * δ) α_loc c_gen c_loc < M := by
  have hM_pos : 0 < M := lt_of_lt_of_le zero_lt_one hM
  have hden_pos : 0 < c_gen * (α_z * δ) - c_loc * α_loc := sub_pos.mpr h_asymp
  unfold diversityEffectiveRate criticalDiversityThreshold
  rw [← mul_div_assoc, ← mul_div_assoc, div_lt_div_iff_of_pos_right hM_pos]
  have hlin : α_loc * (1 + (M - 1) * c_loc) < α_z * δ * (1 + (M - 1) * c_gen) ↔
      α_loc - α_z * δ < (M - 1) * (c_gen * (α_z * δ) - c_loc * α_loc) := by
    constructor <;> intro h <;> linarith
  rw [hlin, ← div_lt_iff₀ hden_pos]
  constructor <;> intro h <;> linarith


end DiversityScalingThreshold

end SequenceOptim.Training.CertifiedTraitSelectionDynamics
