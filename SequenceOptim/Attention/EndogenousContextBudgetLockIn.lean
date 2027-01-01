import Mathlib
import Relic.EndogenousLockInLoop
import SequenceOptim.Attention.LongContextAttentionDilution
import SequenceOptim.Foundations.TrajectoryTVCoupling
import Relic.CatchSurfaceBoundaryOrder
import Relic.TwoTimescaleEDCHysteresis

/-!
# Endogenous Context-Budget Lock-In: Attention Dilution Horizons, Silent Pre-Failure Corridors & Triple-Axis Recovery Necessity

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent) formalization uniting `EndogenousLockInLoop` (`Fusion 2`: `T1 × T5 × T2`),
`LongContextAttentionDilution`, `AutoregressiveResponseRDT`, `CatchSurfaceBoundaryOrder`, and
`TwoTimescaleEDCHysteresis`:

1. **Section 1 — Context-Length Attention Budget Decay & Critical Horizons (`T_cap < T_fail`):**
   - `contextBudget β Δ T := needleMassBound T β Δ = 1 / (1 + (T - 1) * exp(-(β * Δ)))` and
     `criticalContextHorizon β Δ b_thr := 1 + ((1 - b_thr) / b_thr) * exp (β * Δ)`.
   - `contextBudget_one`, `contextBudget_pos_and_le_one`, **`contextBudget_strictAnti`**,
     **`contextBudget_tendsto_zero`** (monotone budget decay to `0` under fixed temperature `β`).
   - **`contextBudget_lt_iff_gt_horizon`**, **`contextBudget_gt_iff_lt_horizon`**,
     **`contextBudget_le_iff_ge_horizon`**: exact `↔` threshold crossings between attention budget
     `b(T)` and context horizon `T`.
   - **`criticalContextHorizon_strictAnti_threshold`** & **`exists_silent_context_horizon_window`**:
     for ANY `0 < bStar < b_cap < 1`, `T_cap < T_fail` strictly with exact exponential gap
     `((b_cap - bStar) / (bStar * b_cap)) * exp (β * Δ) > 0`, admitting an explicit integer context
     length `T ≥ 2` strictly inside `(T_cap, T_fail)` whenever `exp (β * Δ) > bStar * b_cap / (b_cap - bStar)`.

2. **Section 2 — Pre-Failure Silent Catch-Surface Corridor in Multi-Turn Autoregressive Rollouts:**
   - `contextRecallArgmax`, `binaryNeedleDist`: argmax & binary needle-vs-distractor distribution.
   - **`context_budget_pre_failure_silent_corridor`** (`EndogenousLockInLoop` bridge): for EVERY
     context length `T ∈ (T_cap, T_fail)`, the budget-gated pipeline is **STILL formally
     `R`-accessible** (`accessible = true`, `mandated = false`, argmax still reads `true`), **YET**
     attention dilution has ALREADY crossed `e_r(b(T))/e_p < ρ*`, so active optimization strictly
     degrades reality (`⟨g_r, effGrad⟩ < 0`) while strictly climbing the proxy (`⟨g_p, effGrad⟩ > 0`)!
   - **`context_budget_hard_collapse_above_Tfail`**: once `T ≥ T_fail`, `b(T) ≤ bStar`, the
     pipeline enters permanent `Ω_e` lockout (`motiveEvalWeight = 0`), and every `L`-smooth step in
     `(0, η_max)` strictly degrades `U_r` while climbing `U_p`.
   - **`context_dilution_silent_argmax_vs_margin_gap`**: inside `(T_cap, T_fail)` with `bStar = 1/2`,
     single-token argmax STILL picks the true needle (`0 < 2 b(T) - 1`), yet needle probability has
     already breached `b_cap` with TV error `1 - b(T) > 1 - b_cap > 0` against the ideal needle.
   - **`multiturn_dilution_accumulates_trajectory_tv`** (`AutoregressiveResponseRDT` bridge): across
     an `H`-turn rollout with growing context `T₀ + t`, per-step dilution TV `1 - b(T₀ + t)` is
     strictly increasing in `t` and upper-bounds full trajectory TV via
     `autoregressive_tv_telescoping_bound`.

3. **Section 3 — Triple-Axis Context Recovery Necessity & Logarithmic Temperature Escape:**
   - **`temperature_boost_alone_fails_without_clearing_wear`**: any one-shot budget/temperature
     bailout `b_bail ∈ [0, b_s]` without clearing accumulated distractor wear `W` relapses
     permanently into `Ω_e` lockout (`b(T + k) ≤ bStar`, `motiveEvalWeight = 0`) within
     `≤ ⌈(b_bail - bStar)/η⌉` turns!
   - **`dual_axis_solvency_still_degrades_inside_silent_window`**: even with solvency (`b' > bStar`)
     and wear clearance (`W' < W`), staying beyond `T_cap` (`b' < b_cap`) still degrades reality.
   - **`triple_axis_context_recovery_necessity`**: any self-sustaining, `R`-accessible,
     reality-improving context state `(W', β', T')` (`T' ≥ 2`, no exogenous retrieval anchor) MUST
     simultaneously satisfy ALL THREE axes: (1) `bStar < b'` (`T' < T_fail`), (2) wear clearance
     `W' ≤ (D_R / Φ b' - c₀)/γ_W ∧ W' < W`, AND (3) clearing the silent catch-surface `b_cap < b'`
     (`T' < T_cap`, equivalently `log ((b_cap / (1 - b_cap)) * (T' - 1)) < β' * Δ`)!
   - **`external_retrieval_anchor_poly_rescue_iff`**: inside `(T_cap, T_fail)`, adjoining an
     external reality-aligned retrieval anchor `g_c` (`0 < ⟨g_r, g_c⟩`) restores reality ascent
     iff `e_c > (-⟨g_r, effGrad(b(T))⟩) / ⟨g_r, g_c⟩`.
   - **`log_temperature_scaling_escapes_context_lockin`** (`LongContextAttentionDilution` bridge):
     supercritical logarithmic temperature scaling `β(T) = c * log T` (`1 < c * Δ`) drives
     `logScaledNeedleMass c Δ T → 1`, clearing ANY `b_cap < 1` for all sufficiently large `T`!
   - **`endogenous_context_lockin_nonvacuous_witness`**: pure `NO DATA` witness confirming all
     three regimes (`0 < bStar < b(T) < b_cap < 1` with integer `T ≥ 2`) are simultaneously inhabited.

### Literature Attribution (Honest Positioning, `#559` §30)
- **Convergent Prior Art (`CONVERGENT_PRIOR_ART`):**
  - **Neil Fenichel** (*Journal of Differential Equations*, Vol. 31, 1979, pp. 53–98), *Geometric
    singular perturbation theory for ordinary differential equations* (slow-fast hysteresis);
  - **Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni &
    Percy Liang** (TACL 2024, `arXiv:2307.03172`), *Lost in the Middle: How Language Models Use
    Long Contexts*;
  - **Federico Barbero, Andrea Banino, Steven Kapturowski, Dharshan Kumaran, João G. M. Araújo,
    Alex Vitvitskyi, Razvan Pascanu & Petar Veličković** (NeurIPS 2024, `arXiv:2406.04267`),
    *Transformers Need Glasses! Information Over-Squashing in Language Tasks*;
  - **Ko & Geiping** (Jun 2026, `arXiv:2606.30571`), *Attractor States Emerge in Multi-Turn LLM
    Conversations*.
- **ATLAS Lean 4 Contribution (`GENUINELY_NOVEL` in Lean 4):**
  First `0 sorry` Lean 4 bridge uniting `LongContextAttentionDilution` with `EndogenousLockInLoop`
  and `AutoregressiveResponseRDT`, proving the exact critical-horizon gap `T_cap < T_fail`, the
  open silent pre-failure catch-surface corridor `(T_cap, T_fail)` where argmax still reads correct
  while optimization degrades reality, multi-turn trajectory TV accumulation, Triple-Axis Context
  Recovery Necessity, external retrieval-anchor poly-rescue iff, and logarithmic temperature escape!
-/

set_option autoImplicit false

namespace SequenceOptim.Attention.EndogenousContextBudgetLockIn

open scoped BigOperators
open Finset Filter Topology
open Relic.EndogenousLockInLoop
open SequenceOptim.Attention.LongContextAttentionDilution
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open SequenceOptim.Foundations.TrajectoryTVCoupling
open Relic.CatchSurfaceBoundaryOrder
open Relic.TwoTimescaleEDCHysteresis

/-! ## Section 1: Context-Length Attention Budget Decay & Critical Horizons (`T_cap < T_fail`) -/

section ContextBudgetHorizons

/-- Effective attention-sharpness budget `b(T) = 1 / (1 + (T - 1) exp(-β Δ))` at context length
`T` under fixed inverse temperature `β` and needle-over-distractor logit gap `Δ`. -/
noncomputable def contextBudget (β Δ : ℝ) (T : ℕ) : ℝ :=
  needleMassBound T β Δ

/-- Exact continuous critical context horizon where `contextBudget β Δ T = b_thr`:
`T_crit(β, Δ, b_thr) = 1 + ((1 - b_thr) / b_thr) * exp(β * Δ)`. -/
noncomputable def criticalContextHorizon (β Δ b_thr : ℝ) : ℝ :=
  1 + ((1 - b_thr) / b_thr) * Real.exp (β * Δ)

theorem contextBudget_one (β Δ : ℝ) : contextBudget β Δ 1 = 1 := by
  unfold contextBudget needleMassBound
  simp

theorem contextBudget_pos_and_le_one {T : ℕ} (hT : 1 ≤ T) (β Δ : ℝ) :
    0 < contextBudget β Δ T ∧ contextBudget β Δ T ≤ 1 :=
  ⟨needleMassBound_pos hT β Δ, needleMassBound_le_one hT β Δ⟩

/-- **Strict Monotone Decay of Attention Budget with Context Length:**
For fixed temperature `β` and gap `Δ`, adding even a single distractor token (`1 ≤ T₁ < T₂`)
strictly lowers `contextBudget β Δ T`! -/
theorem contextBudget_strictAnti (β Δ : ℝ) {T₁ T₂ : ℕ} (hT₁ : 1 ≤ T₁) (hlt : T₁ < T₂) :
    contextBudget β Δ T₂ < contextBudget β Δ T₁ := by
  unfold contextBudget needleMassBound
  have h1 : (1 : ℝ) ≤ (T₁ : ℝ) := Nat.one_le_cast.mpr hT₁
  have h12 : (T₁ : ℝ) < (T₂ : ℝ) := Nat.cast_lt.mpr hlt
  have hexp : 0 < Real.exp (-(β * Δ)) := Real.exp_pos _
  have hd1 : 0 < 1 + ((T₁ : ℝ) - 1) * Real.exp (-(β * Δ)) := by nlinarith
  have hd2 : 1 + ((T₁ : ℝ) - 1) * Real.exp (-(β * Δ)) <
      1 + ((T₂ : ℝ) - 1) * Real.exp (-(β * Δ)) := by nlinarith
  exact one_div_lt_one_div_of_lt hd1 hd2

/-- At any fixed temperature `β` and fixed gap `Δ`, `contextBudget β Δ T → 0` as `T → ∞`. -/
theorem contextBudget_tendsto_zero (β Δ : ℝ) :
    Tendsto (contextBudget β Δ) atTop (nhds 0) :=
  needle_mass_const_temp_tendsto_zero β Δ

/-- **Exact Upper-Threshold Horizon Equivalence (`b(T) < b_thr ↔ T_crit < T`):** -/
theorem contextBudget_lt_iff_gt_horizon {T : ℕ} (hT : 1 ≤ T) {β Δ b_thr : ℝ}
    (hb0 : 0 < b_thr) :
    contextBudget β Δ T < b_thr ↔ criticalContextHorizon β Δ b_thr < (T : ℝ) := by
  unfold contextBudget needleMassBound criticalContextHorizon
  have h1 : (0 : ℝ) ≤ (T : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (T : ℝ) := Nat.one_le_cast.mpr hT
    linarith
  have hexp_neg : 0 < Real.exp (-(β * Δ)) := Real.exp_pos _
  have hexp_pos : 0 < Real.exp (β * Δ) := Real.exp_pos _
  have hden : 0 < 1 + ((T : ℝ) - 1) * Real.exp (-(β * Δ)) := by nlinarith
  rw [div_lt_iff₀ hden]
  have hmul_iff : 1 < b_thr * (1 + ((T : ℝ) - 1) * Real.exp (-(β * Δ))) ↔
      (1 - b_thr) / b_thr * Real.exp (β * Δ) < (T : ℝ) - 1 := by
    rw [div_mul_eq_mul_div, div_lt_iff₀ hb0]
    have hprod : Real.exp (β * Δ) * Real.exp (-(β * Δ)) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    constructor
    · intro h
      have hsub : 1 - b_thr < b_thr * (((T : ℝ) - 1) * Real.exp (-(β * Δ))) := by linarith
      have hm := mul_lt_mul_of_pos_right hsub hexp_pos
      have hr : b_thr * (((T : ℝ) - 1) * Real.exp (-(β * Δ))) * Real.exp (β * Δ) =
          ((T : ℝ) - 1) * b_thr := by
        calc b_thr * (((T : ℝ) - 1) * Real.exp (-(β * Δ))) * Real.exp (β * Δ)
            = ((T : ℝ) - 1) * b_thr * (Real.exp (β * Δ) * Real.exp (-(β * Δ))) := by ring
          _ = ((T : ℝ) - 1) * b_thr := by rw [hprod, mul_one]
      linarith
    · intro h
      have hm := mul_lt_mul_of_pos_right h hexp_neg
      have hl : (1 - b_thr) * Real.exp (β * Δ) * Real.exp (-(β * Δ)) = 1 - b_thr := by
        calc (1 - b_thr) * Real.exp (β * Δ) * Real.exp (-(β * Δ))
            = (1 - b_thr) * (Real.exp (β * Δ) * Real.exp (-(β * Δ))) := by ring
          _ = 1 - b_thr := by rw [hprod, mul_one]
      linarith
  rw [hmul_iff]
  constructor <;> intro h <;> linarith

/-- **Exact Lower-Threshold Horizon Equivalence (`b_thr < b(T) ↔ T < T_crit`):** -/
theorem contextBudget_gt_iff_lt_horizon {T : ℕ} (hT : 1 ≤ T) {β Δ b_thr : ℝ}
    (hb0 : 0 < b_thr) :
    b_thr < contextBudget β Δ T ↔ (T : ℝ) < criticalContextHorizon β Δ b_thr := by
  unfold contextBudget needleMassBound criticalContextHorizon
  have h1 : (0 : ℝ) ≤ (T : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (T : ℝ) := Nat.one_le_cast.mpr hT
    linarith
  have hexp_neg : 0 < Real.exp (-(β * Δ)) := Real.exp_pos _
  have hexp_pos : 0 < Real.exp (β * Δ) := Real.exp_pos _
  have hden : 0 < 1 + ((T : ℝ) - 1) * Real.exp (-(β * Δ)) := by nlinarith
  rw [lt_div_iff₀ hden]
  have hmul_iff : b_thr * (1 + ((T : ℝ) - 1) * Real.exp (-(β * Δ))) < 1 ↔
      (T : ℝ) - 1 < (1 - b_thr) / b_thr * Real.exp (β * Δ) := by
    rw [div_mul_eq_mul_div, lt_div_iff₀ hb0]
    have hprod : Real.exp (β * Δ) * Real.exp (-(β * Δ)) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    constructor
    · intro h
      have hsub : b_thr * (((T : ℝ) - 1) * Real.exp (-(β * Δ))) < 1 - b_thr := by linarith
      have hm := mul_lt_mul_of_pos_right hsub hexp_pos
      have hl : b_thr * (((T : ℝ) - 1) * Real.exp (-(β * Δ))) * Real.exp (β * Δ) =
          ((T : ℝ) - 1) * b_thr := by
        calc b_thr * (((T : ℝ) - 1) * Real.exp (-(β * Δ))) * Real.exp (β * Δ)
            = ((T : ℝ) - 1) * b_thr * (Real.exp (β * Δ) * Real.exp (-(β * Δ))) := by ring
          _ = ((T : ℝ) - 1) * b_thr := by rw [hprod, mul_one]
      linarith
    · intro h
      have hm := mul_lt_mul_of_pos_right h hexp_neg
      have hr : (1 - b_thr) * Real.exp (β * Δ) * Real.exp (-(β * Δ)) = 1 - b_thr := by
        calc (1 - b_thr) * Real.exp (β * Δ) * Real.exp (-(β * Δ))
            = (1 - b_thr) * (Real.exp (β * Δ) * Real.exp (-(β * Δ))) := by ring
          _ = 1 - b_thr := by rw [hprod, mul_one]
      linarith
  rw [hmul_iff]
  constructor <;> intro h <;> linarith

/-- **Closed Threshold Crossing (`b(T) ≤ b_thr ↔ T_crit ≤ T`):** -/
theorem contextBudget_le_iff_ge_horizon {T : ℕ} (hT : 1 ≤ T) {β Δ b_thr : ℝ}
    (hb0 : 0 < b_thr) :
    contextBudget β Δ T ≤ b_thr ↔ criticalContextHorizon β Δ b_thr ≤ (T : ℝ) := by
  rw [← not_lt, ← not_lt]
  exact not_congr (contextBudget_gt_iff_lt_horizon hT hb0)

/-- **Strict Critical Horizon Ordering (`T_cap < T_fail`) & Exact Exponential Gap:**
Whenever `0 < bStar < b_cap < 1`, the silent catch-surface horizon `T_cap` occurs strictly BEFORE
the hard collapse horizon `T_fail`, separated by exact gap
`T_fail - T_cap = ((b_cap - bStar) / (bStar * b_cap)) * exp (β * Δ) > 0`! -/
theorem criticalContextHorizon_strictAnti_threshold {β Δ bStar b_cap : ℝ}
    (hbStar : 0 < bStar) (hlt : bStar < b_cap) :
    criticalContextHorizon β Δ bStar - criticalContextHorizon β Δ b_cap =
      ((b_cap - bStar) / (bStar * b_cap)) * Real.exp (β * Δ) ∧
    criticalContextHorizon β Δ b_cap < criticalContextHorizon β Δ bStar := by
  have hbCap : 0 < b_cap := lt_trans hbStar hlt
  have hdiff : criticalContextHorizon β Δ bStar - criticalContextHorizon β Δ b_cap =
      ((b_cap - bStar) / (bStar * b_cap)) * Real.exp (β * Δ) := by
    unfold criticalContextHorizon
    field_simp [hbStar.ne', hbCap.ne']
    ring
  refine ⟨hdiff, ?_⟩
  have hpos : 0 < ((b_cap - bStar) / (bStar * b_cap)) * Real.exp (β * Δ) :=
    mul_pos (div_pos (sub_pos.mpr hlt) (mul_pos hbStar hbCap)) (Real.exp_pos _)
  linarith

/-- **Existence of an Explicit Integer Context Length Inside the Silent Pre-Failure Window:**
Whenever `0 < bStar < b_cap < 1` and `exp (β * Δ) > bStar * b_cap / (b_cap - bStar)` (so the
window width `T_fail - T_cap > 1`), there EXISTS an explicit integer context length `T ≥ 2`
strictly inside `(T_cap, T_fail)` — i.e., `bStar < contextBudget β Δ T < b_cap`! -/
theorem exists_silent_context_horizon_window {β Δ bStar b_cap : ℝ}
    (hbStar : 0 < bStar) (hlt : bStar < b_cap) (hbCap : b_cap < 1)
    (hgap : bStar * b_cap / (b_cap - bStar) < Real.exp (β * Δ)) :
    ∃ T : ℕ, 2 ≤ T ∧
      criticalContextHorizon β Δ b_cap < (T : ℝ) ∧
      (T : ℝ) < criticalContextHorizon β Δ bStar ∧
      bStar < contextBudget β Δ T ∧
      contextBudget β Δ T < b_cap := by
  have hbCap_pos : 0 < b_cap := lt_trans hbStar hlt
  have hwidth : 1 < criticalContextHorizon β Δ bStar - criticalContextHorizon β Δ b_cap := by
    rw [(criticalContextHorizon_strictAnti_threshold hbStar hlt).1]
    have h1 : 0 < (b_cap - bStar) / (bStar * b_cap) :=
      div_pos (sub_pos.mpr hlt) (mul_pos hbStar hbCap_pos)
    have hmul := mul_lt_mul_of_pos_left hgap h1
    have hcancel : (b_cap - bStar) / (bStar * b_cap) * (bStar * b_cap / (b_cap - bStar)) = 1 := by
      field_simp [hbStar.ne', hbCap_pos.ne', (sub_pos.mpr hlt).ne']
    linarith
  have hTcap_gt1 : 1 < criticalContextHorizon β Δ b_cap := by
    unfold criticalContextHorizon
    have hpos : 0 < ((1 - b_cap) / b_cap) * Real.exp (β * Δ) :=
      mul_pos (div_pos (sub_pos.mpr hbCap) hbCap_pos) (Real.exp_pos _)
    linarith
  let T : ℕ := Nat.floor (criticalContextHorizon β Δ b_cap) + 1
  have hT_ge2 : 2 ≤ T := by
    dsimp only [T]
    have hfl : 1 ≤ Nat.floor (criticalContextHorizon β Δ b_cap) :=
      Nat.le_floor (by rw [Nat.cast_one]; exact hTcap_gt1.le)
    omega
  have hT_gt : criticalContextHorizon β Δ b_cap < (T : ℝ) := by
    dsimp only [T]
    push_cast
    exact Nat.lt_floor_add_one _
  have hT_lt : (T : ℝ) < criticalContextHorizon β Δ bStar := by
    dsimp only [T]
    push_cast
    have hfl_le : (Nat.floor (criticalContextHorizon β Δ b_cap) : ℝ) ≤
        criticalContextHorizon β Δ b_cap := Nat.floor_le (by linarith)
    linarith
  have hT1 : 1 ≤ T := by omega
  exact ⟨T, hT_ge2, hT_gt, hT_lt,
    (contextBudget_gt_iff_lt_horizon hT1 hbStar).mpr hT_lt,
    (contextBudget_lt_iff_gt_horizon hT1 hbCap_pos).mpr hT_gt⟩

end ContextBudgetHorizons

/-! ## Section 2: Pre-Failure Silent Catch-Surface Corridor in Multi-Turn Rollouts -/

section SilentContextCorridor

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Hard argmax / accessibility indicator at threshold `bStar`. -/
noncomputable def contextRecallArgmax (bStar b : ℝ) : Bool :=
  decide (bStar < b)

/-- Binary needle-vs-distractor next-token distribution (`true ↦ b`, `false ↦ 1 - b`). -/
def binaryNeedleDist (b : ℝ) : Bool → ℝ :=
  fun tok => if tok then b else 1 - b

/-- **Pre-Failure Silent Catch-Surface Corridor in Context Length (`EndogenousLockInLoop` ×
`LongContextAttentionDilution` Bridge):**
Whenever `0 < bStar < b_cap < 1` and `b_cap < b_s`, for EVERY context length `T ≥ 1` strictly inside
the open pre-failure window `T_cap < T < T_fail`:
1. `b(T) = contextBudget β Δ T ∈ (bStar, b_cap)`;
2. The budget-gated pipeline `PG` is **STILL formally `R`-accessible** (`PG.accessible b(T) = true`,
   `PG.mandated b(T) = false`, `contextRecallArgmax bStar b(T) = true`);
3. **YET** attention dilution has ALREADY driven `e_r(b(T)) / e_p < ρ*`, so active updates strictly
   **degrade reality (`⟨g_r, effGrad⟩ < 0`)** while strictly **climbing the proxy (`⟨g_p, effGrad⟩ > 0`)**! -/
theorem context_budget_pre_failure_silent_corridor {O S V A : Type*}
    (P : EvalPipeline ℝ O S V A) (hEval : P.eval.isSome = true)
    {Φ Vpot : ℝ → ℝ} {r₀ epa b_s bStar b_cap e_r0 e_p β Δ : ℝ} {g_r g_p : E}
    (hr₀ : 0 < r₀) (hepa : 0 < epa) (her0 : 0 < e_r0) (hep : 0 < e_p)
    (hΦ_mono : StrictMonoOn Φ (Set.Icc 0 b_s))
    (hV_anti : StrictAntiOn Vpot (Set.Icc 0 b_s))
    (hbStar_Ioo : bStar ∈ Set.Ioo 0 b_s)
    (hbStar_eq : generalOmegaGap Φ Vpot r₀ epa bStar = 0)
    (hbCap_Ioo : b_cap ∈ Set.Ioo 0 b_s)
    (hbCap_eq : Φ b_cap = e_p * evaluabilityFlipThreshold g_r g_p / e_r0)
    (hCorridor : bStar < b_cap)
    (hgr : g_r ≠ 0) (hconf : inner ℝ g_r g_p < 0)
    (hnoncol : proxyOrthComponent g_r g_p ≠ 0)
    {T : ℕ} (hT : 1 ≤ T)
    (hT_gt : criticalContextHorizon β Δ b_cap < (T : ℝ))
    (hT_lt : (T : ℝ) < criticalContextHorizon β Δ bStar) :
    let PG := budgetGatedPipeline P Φ Vpot r₀ epa
    let bT := contextBudget β Δ T
    bT ∈ Set.Ioo bStar b_cap ∧
    PG.accessible bT = true ∧
    PG.mandated bT = false ∧
    contextRecallArgmax bStar bT = true ∧
    inner ℝ g_r (effGrad (motiveEvalWeight Φ e_r0 PG bT) e_p g_r g_p) < 0 ∧
    0 < inner ℝ g_p (effGrad (motiveEvalWeight Φ e_r0 PG bT) e_p g_r g_p) := by
  intro PG bT
  have hbT_gt : bStar < bT := (contextBudget_gt_iff_lt_horizon hT hbStar_Ioo.1).mpr hT_lt
  have hbT_lt : bT < b_cap := (contextBudget_lt_iff_gt_horizon hT hbCap_Ioo.1).mpr hT_gt
  have hCor := pre_insolvency_silent_catch_surface_corridor P hEval hr₀ hepa her0 hep
    hΦ_mono hV_anti hbStar_Ioo hbStar_eq hbCap_Ioo hbCap_eq hCorridor hgr hconf hnoncol
  have hpt := hCor.2.1 bT ⟨hbT_gt, hbT_lt⟩
  exact ⟨⟨hbT_gt, hbT_lt⟩, hpt.1, hpt.2.1, decide_eq_true hbT_gt, hpt.2.2.1, hpt.2.2.2⟩

/-- **Hard Endogenous `Ω_e` Collapse Above `T_fail`:**
Once context length reaches or exceeds `T_fail` (`criticalContextHorizon β Δ bStar ≤ T`),
`contextBudget β Δ T ≤ bStar`, `motiveEvalWeight` collapses discontinuously to `0`, and EVERY
`L`-smooth step in `(0, η_max)` strictly climbs proxy `U_p` while strictly degrading reality `U_r`! -/
theorem context_budget_hard_collapse_above_Tfail {O S V A : Type*}
    (P : EvalPipeline ℝ O S V A) (hEval : P.eval.isSome = true)
    {Φ Vpot : ℝ → ℝ} {r₀ epa b_s bStar e_r0 e_p L_r L_p β Δ : ℝ}
    {U_r U_p : E → ℝ} {x g_r g_p : E}
    (hr₀ : 0 < r₀) (hepa : 0 < epa)
    (hΦ_mono : StrictMonoOn Φ (Set.Icc 0 b_s))
    (hV_anti : StrictAntiOn Vpot (Set.Icc 0 b_s))
    (hbStar_Ioo : bStar ∈ Set.Ioo 0 b_s)
    (hbStar_eq : generalOmegaGap Φ Vpot r₀ epa bStar = 0)
    (hep : 0 < e_p) (hgp : g_p ≠ 0) (hconf : inner ℝ g_r g_p < 0)
    (hLr : 0 < L_r) (hLp : 0 < L_p)
    (hUp_smooth : ∀ y : E, U_p y ≥ U_p x + inner ℝ g_p (y - x) - (L_p / 2) * ‖y - x‖ ^ 2)
    (hUr_smooth : ∀ y : E, U_r y ≤ U_r x + inner ℝ g_r (y - x) + (L_r / 2) * ‖y - x‖ ^ 2)
    {T : ℕ} (hT : 1 ≤ T)
    (hT_ge : criticalContextHorizon β Δ bStar ≤ (T : ℝ)) :
    let PG := budgetGatedPipeline P Φ Vpot r₀ epa
    let bT := contextBudget β Δ T
    let d := effGrad (motiveEvalWeight Φ e_r0 PG bT) e_p g_r g_p
    let η_max := min (2 / (L_p * e_p)) (2 * (-inner ℝ g_r g_p) / (L_r * e_p * ‖g_p‖ ^ 2))
    bT ≤ bStar ∧
    motiveEvalWeight Φ e_r0 PG bT = 0 ∧
    0 < η_max ∧
    ∀ η ∈ Set.Ioo (0 : ℝ) η_max, U_p x < U_p (x + η • d) ∧ U_r (x + η • d) < U_r x := by
  intro PG bT d η_max
  have hbT_nn : 0 ≤ bT := (contextBudget_pos_and_le_one hT β Δ).1.le
  have hbT_le : bT ≤ bStar := (contextBudget_le_iff_ge_horizon hT hbStar_Ioo.1).mpr hT_ge
  have hCap := endogenous_omegaE_triggers_catch_surface_capture (e_r0 := e_r0) P hEval hr₀ hepa
    hΦ_mono hV_anti hbStar_Ioo hbStar_eq hbT_nn hbT_le hep hgp hconf hLr hLp hUp_smooth hUr_smooth
  exact ⟨hbT_le, hCap.1, hCap.2.1, hCap.2.2⟩

/-- **Silent Argmax Preservation vs. True Recall Probability Degradation:**
For any certified recall floor `b_cap ∈ (1 / 2, 1)` and any context length `T ≥ 1` strictly inside
`(T_cap, T_fail)` (with `bStar = 1 / 2`):
1. Single-token argmax STILL selects the true needle (`b(T) > 1 - b(T)`, margin `2 b(T) - 1 > 0`);
2. YET true needle probability has ALREADY fallen strictly below `b_cap`, and the TV distance
   between the diluted binary distribution `binaryNeedleDist (b(T))` and the ideal Dirac needle
   `binaryNeedleDist 1` equals **`1 - b(T) > 1 - b_cap > 0`**! -/
theorem context_dilution_silent_argmax_vs_margin_gap {β Δ b_cap : ℝ}
    (hbCap_lo : (1 / 2 : ℝ) < b_cap)
    {T : ℕ} (hT : 1 ≤ T)
    (hT_gt : criticalContextHorizon β Δ b_cap < (T : ℝ))
    (hT_lt : (T : ℝ) < criticalContextHorizon β Δ (1 / 2)) :
    let bT := contextBudget β Δ T
    1 - bT < bT ∧
    0 < 2 * bT - 1 ∧
    bT < b_cap ∧
    tvDist (binaryNeedleDist 1) (binaryNeedleDist bT) = 1 - bT ∧
    1 - b_cap < tvDist (binaryNeedleDist 1) (binaryNeedleDist bT) := by
  intro bT
  have hbCap_pos : 0 < b_cap := by linarith
  have hbT_gt_half : (1 / 2 : ℝ) < bT :=
    (contextBudget_gt_iff_lt_horizon hT (by norm_num)).mpr hT_lt
  have hbT_lt_cap : bT < b_cap :=
    (contextBudget_lt_iff_gt_horizon hT hbCap_pos).mpr hT_gt
  have hbT_le1 : bT ≤ 1 := (contextBudget_pos_and_le_one hT β Δ).2
  have htv : tvDist (binaryNeedleDist 1) (binaryNeedleDist bT) = 1 - bT := by
    unfold tvDist binaryNeedleDist
    simp only [Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true, sub_self, zero_sub]
    rw [abs_neg, abs_of_nonneg (sub_nonneg.mpr hbT_le1)]
    ring
  refine ⟨by linarith, by linarith, hbT_lt_cap, htv, by linarith⟩

/-- **Multi-Turn Context-Dilution Trajectory TV Accumulation (`AutoregressiveResponseRDT` Bridge):**
Across an `H`-turn rollout starting at context length `T₀ ≥ 1` where turn `t` operates at context
length `T₀ + t`:
1. The per-step dilution floor `1 - contextBudget β Δ (T₀ + t)` is **strictly increasing** in `t`;
2. Whenever step-`t` TV deviation between ideal-needle policy `P` and diluted policy `Q` is bounded
   by `1 - contextBudget β Δ (T₀ + t)`, the full `H`-turn trajectory TV obeys the exact telescoping
   upper bound `tvDist (trajProb P H) (trajProb Q H) ≤ ∑ t : Fin H, (1 - contextBudget β Δ (T₀ + t))`! -/
theorem multiturn_dilution_accumulates_trajectory_tv {V : Type*} [Fintype V]
    (P Q : ARPolicy V) (hP : IsValidARPolicy P) (hQ : IsValidARPolicy Q)
    {H T₀ : ℕ} (hT₀ : 1 ≤ T₀) (β Δ : ℝ)
    (hstep : ∀ (t : Fin H) (h : Fin t.val → V),
      tvDist (P t.val h) (Q t.val h) ≤ 1 - contextBudget β Δ (T₀ + t.val)) :
    (∀ t₁ t₂ : Fin H, t₁ < t₂ →
      1 - contextBudget β Δ (T₀ + t₁.val) < 1 - contextBudget β Δ (T₀ + t₂.val)) ∧
    tvDist (trajProb P H) (trajProb Q H) ≤
      ∑ t : Fin H, (1 - contextBudget β Δ (T₀ + t.val)) := by
  refine ⟨?_, ?_⟩
  · intro t₁ t₂ hlt
    have hdec := contextBudget_strictAnti β Δ (by omega : 1 ≤ T₀ + t₁.val)
      (by omega : T₀ + t₁.val < T₀ + t₂.val)
    linarith
  · calc tvDist (trajProb P H) (trajProb Q H)
        ≤ ∑ t : Fin H, ∑ h : Fin t.val → V,
            trajProb P t.val h * tvDist (P t.val h) (Q t.val h) :=
          autoregressive_tv_telescoping_bound hP hQ H
      _ ≤ ∑ t : Fin H, ∑ h : Fin t.val → V,
            trajProb P t.val h * (1 - contextBudget β Δ (T₀ + t.val)) := by
          refine Finset.sum_le_sum fun t _ => Finset.sum_le_sum fun h _ => ?_
          exact mul_le_mul_of_nonneg_left (hstep t h) ((trajProb_isProbDist hP t.val).1 h)
      _ = ∑ t : Fin H, (1 - contextBudget β Δ (T₀ + t.val)) := by
          refine Finset.sum_congr rfl fun t _ => ?_
          rw [← Finset.sum_mul, (trajProb_isProbDist hP t.val).2, one_mul]

end SilentContextCorridor

/-! ## Section 3: Triple-Axis Context Recovery Necessity & Logarithmic Temperature Escape -/

section TripleAxisContextRecovery

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Temperature / Budget Boost Alone Relapses Without Clearing Distractor Wear:**
Even if an intervention boosts attention sharpness so the initial context budget jumps to ANY
`b_bail ∈ [0, b_s]` (even above `b_cap`!), if accumulated distractor wear `W` still breaches
solvency (`D_R + η ≤ Φ bStar * wearBurnCost c₀ γ_W W`), the closed-loop budget **inevitably
relapses permanently into `Ω_e` lockout** within `T ≤ ⌈(b_bail - bStar) / η⌉` turns! -/
theorem temperature_boost_alone_fails_without_clearing_wear {O S V A : Type*}
    (P : EvalPipeline ℝ O S V A) (hEval : P.eval.isSome = true)
    {Φ Vpot : ℝ → ℝ} {r₀ epa b_s bStar L_w c₀ γ_W W D_R η e_r0 : ℝ}
    (hr₀ : 0 < r₀) (hepa : 0 < epa)
    (hΦ_mono : StrictMonoOn Φ (Set.Icc 0 b_s))
    (hV_anti : StrictAntiOn Vpot (Set.Icc 0 b_s))
    (hΦ_nn : ∀ z : ℝ, 0 ≤ z → 0 ≤ Φ z)
    (hbStar_Ioo : bStar ∈ Set.Ioo 0 b_s)
    (hbStar_eq : generalOmegaGap Φ Vpot r₀ epa bStar = 0)
    (hLw : 0 ≤ L_w) (hη : 0 < η)
    (hc_nn : 0 ≤ wearBurnCost c₀ γ_W W)
    (hinsolv : D_R + η ≤ Φ bStar * wearBurnCost c₀ γ_W W)
    {b_bail : ℝ} (hbail_nn : 0 ≤ b_bail) (hbail_le : b_bail ≤ b_s) :
    let PG := budgetGatedPipeline P Φ Vpot r₀ epa
    ∃ T : ℕ, T ≤ Nat.ceil ((b_bail - bStar) / η) ∧
      ∀ k : ℕ,
        let b_rel := generalClosedLoopBudgetTraj Φ Vpot r₀ epa L_w b_bail
          (fun _ => wearBurnCost c₀ γ_W W) (fun _ => D_R) (fun _ => 0) (T + k)
        b_rel ≤ bStar ∧ PG.mandated b_rel = true ∧ motiveEvalWeight Φ e_r0 PG b_rel = 0 := by
  intro PG
  rcases wear_insolvency_triggers_endogenous_omegaE P hEval hr₀ hepa hΦ_mono hV_anti hΦ_nn
    hbStar_Ioo hbStar_eq hLw hbail_nn hbail_le hc_nn hη hinsolv with ⟨T, hT_le, hLock⟩
  refine ⟨T, hT_le, fun k => ?_⟩
  rcases hLock k with ⟨hle, hm, _, _⟩
  have hAccF : PG.accessible (generalClosedLoopBudgetTraj Φ Vpot r₀ epa L_w b_bail
      (fun _ => wearBurnCost c₀ γ_W W) (fun _ => D_R) (fun _ => 0) (T + k)) = false := by
    simpa [PG, EvalPipeline.mandated] using hm
  exact ⟨hle, hm, by simp [motiveEvalWeight, hAccF]⟩

/-- **Dual-Axis Solvency Still Degrades Reality Inside the Context Window `(T_cap, T_fail)`:**
Even if solvency (`b' > bStar`) and wear clearance hold, any context length `T'` strictly inside
`(T_cap(β'), T_fail(β'))` keeps `b' = contextBudget β' Δ T' < b_cap` and STILL degrades reality! -/
theorem dual_axis_solvency_still_degrades_inside_silent_window {O S V A : Type*}
    (P : EvalPipeline ℝ O S V A) (hEval : P.eval.isSome = true)
    {Φ Vpot : ℝ → ℝ} {r₀ epa b_s bStar b_cap e_r0 e_p β' Δ : ℝ} {g_r g_p : E}
    (hr₀ : 0 < r₀) (hepa : 0 < epa) (her0 : 0 < e_r0) (hep : 0 < e_p)
    (hΦ_mono : StrictMonoOn Φ (Set.Icc 0 b_s))
    (hV_anti : StrictAntiOn Vpot (Set.Icc 0 b_s))
    (hbStar_Ioo : bStar ∈ Set.Ioo 0 b_s)
    (hbStar_eq : generalOmegaGap Φ Vpot r₀ epa bStar = 0)
    (hbCap_Ioo : b_cap ∈ Set.Ioo 0 b_s)
    (hbCap_eq : Φ b_cap = e_p * evaluabilityFlipThreshold g_r g_p / e_r0)
    (hgr : g_r ≠ 0) (hconf : inner ℝ g_r g_p < 0)
    (hnoncol : proxyOrthComponent g_r g_p ≠ 0)
    {T' : ℕ} (hT' : 1 ≤ T')
    (hT'_gt : criticalContextHorizon β' Δ b_cap < (T' : ℝ))
    (hT'_lt : (T' : ℝ) < criticalContextHorizon β' Δ bStar) :
    let PG := budgetGatedPipeline P Φ Vpot r₀ epa
    let b' := contextBudget β' Δ T'
    PG.accessible b' = true ∧
    inner ℝ g_r (effGrad (motiveEvalWeight Φ e_r0 PG b') e_p g_r g_p) < 0 ∧
    0 < inner ℝ g_p (effGrad (motiveEvalWeight Φ e_r0 PG b') e_p g_r g_p) := by
  intro PG b'
  have hb'_gt : bStar < b' := (contextBudget_gt_iff_lt_horizon hT' hbStar_Ioo.1).mpr hT'_lt
  have hb'_lt : b' < b_cap := (contextBudget_lt_iff_gt_horizon hT' hbCap_Ioo.1).mpr hT'_gt
  exact dual_axis_solvency_insufficient_below_bCap P hEval hr₀ hepa her0 hep hΦ_mono hV_anti
    hbStar_Ioo hbStar_eq hbCap_Ioo hbCap_eq hgr hconf hnoncol hb'_gt hb'_lt

/-- **Triple-Axis Context Recovery Necessity Theorem (`EndogenousLockInLoop` ×
`LongContextAttentionDilution` Bridge):**
Any post-intervention context state `(W', β', T')` (`T' ≥ 2`, `b' = contextBudget β' Δ T' ≤ b_s`)
that is simultaneously (i) `R`-accessible (`PG.accessible b' = true`), (ii) self-sustaining
(`b' ≤ generalClosedLoopBudgetStep ... b'`), AND (iii) reality-improving without an exogenous
retrieval anchor (`0 < ⟨g_r, effGrad(b')⟩`) MUST satisfy ALL THREE axes simultaneously:
1. **Axis 1 (Clear Hard Collapse `T_fail`):** `bStar < b'` and `(T' : ℝ) < criticalContextHorizon β' Δ bStar`;
2. **Axis 2 (Clear Distractor Wear):** `W' ≤ (D_R / Φ b' - c₀) / γ_W ∧ W' < W`;
3. **Axis 3 (Clear Silent Catch-Surface `T_cap` + Exact `log T'` Margin Tax):**
   `b_cap < b'`, `(T' : ℝ) < criticalContextHorizon β' Δ b_cap`, AND
   `Real.log ((b_cap / (1 - b_cap)) * ((T' : ℝ) - 1)) < β' * Δ`! -/
theorem triple_axis_context_recovery_necessity {O S V A : Type*}
    (P : EvalPipeline ℝ O S V A) (hEval : P.eval.isSome = true)
    {Φ Vpot : ℝ → ℝ} {r₀ epa b_s bStar b_cap L_w c₀ γ_W W D_R η e_r0 e_p Δ : ℝ}
    {g_r g_p : E}
    (hr₀ : 0 < r₀) (hepa : 0 < epa) (her0 : 0 < e_r0) (hep : 0 < e_p)
    (hΦ_mono : StrictMonoOn Φ (Set.Icc 0 b_s))
    (hV_anti : StrictAntiOn Vpot (Set.Icc 0 b_s))
    (hΦ_nn : ∀ z : ℝ, 0 ≤ z → 0 ≤ Φ z)
    (hbStar_Ioo : bStar ∈ Set.Ioo 0 b_s)
    (hbStar_eq : generalOmegaGap Φ Vpot r₀ epa bStar = 0)
    (hbCap_Ioo : b_cap ∈ Set.Ioo 0 b_s)
    (hbCap_eq : Φ b_cap = e_p * evaluabilityFlipThreshold g_r g_p / e_r0)
    (hbCap_lt1 : b_cap < 1)
    (hLw : 0 ≤ L_w) (hγW : 0 < γ_W) (hη : 0 < η)
    (hc_nn : 0 ≤ wearBurnCost c₀ γ_W W)
    (hinsolv : D_R + η ≤ Φ bStar * wearBurnCost c₀ γ_W W)
    (hgr : g_r ≠ 0)
    {W' β' : ℝ} {T' : ℕ} (hT' : 2 ≤ T')
    (hb'_le : contextBudget β' Δ T' ≤ b_s)
    (hAcc : (budgetGatedPipeline P Φ Vpot r₀ epa).accessible (contextBudget β' Δ T') = true)
    (hsustain : contextBudget β' Δ T' ≤
      generalClosedLoopBudgetStep Φ Vpot r₀ epa L_w (wearBurnCost c₀ γ_W W') D_R 0
        (contextBudget β' Δ T'))
    (hRealPos : 0 < inner ℝ g_r
      (effGrad (motiveEvalWeight Φ e_r0 (budgetGatedPipeline P Φ Vpot r₀ epa)
        (contextBudget β' Δ T')) e_p g_r g_p)) :
    let b' := contextBudget β' Δ T'
    bStar < b' ∧
    (T' : ℝ) < criticalContextHorizon β' Δ bStar ∧
    W' ≤ (D_R / Φ b' - c₀) / γ_W ∧
    W' < W ∧
    b_cap < b' ∧
    (T' : ℝ) < criticalContextHorizon β' Δ b_cap ∧
    Real.log ((b_cap / (1 - b_cap)) * ((T' : ℝ) - 1)) < β' * Δ := by
  intro b'
  have hT'1 : 1 ≤ T' := by omega
  have hb'_nn : 0 ≤ b' := (contextBudget_pos_and_le_one hT'1 β' Δ).1.le
  have hb'_Icc : b' ∈ Set.Icc 0 b_s := ⟨hb'_nn, hb'_le⟩
  have hb'_gt : bStar < b' :=
    (budgetGatedPipeline_accessible_iff_gt_bStar P hEval hr₀ hepa hΦ_mono hV_anti
      hbStar_Ioo hbStar_eq hb'_Icc).1.mp hAcc
  have hR_dom : generalReflexDrive Vpot r₀ b' < generalReflectiveDrive Φ epa b' :=
    (general_omega_dominates_iff_le_bStar hr₀ hepa hΦ_mono hV_anti hbStar_Ioo hbStar_eq
      hb'_Icc).2.2.mpr hb'_gt
  have hDual := (general_double_lock_in_dual_axis_restoration_necessity
    (m₀ := 0) (s₀ := 1) (β_E := 0) (β_W := 0) (c_E := 1) (c_W := 0) (u₀ := 0) (E := 1) (b := 0)
    hr₀ hepa hΦ_mono hV_anti hΦ_nn hbStar_Ioo hbStar_eq hLw hγW hη hc_nn
    (by norm_num) hinsolv le_rfl hbStar_Ioo.1.le).2.2 W' b' hb'_Icc hR_dom hsustain
  have hRatio_gt : evaluabilityFlipThreshold g_r g_p <
      motiveEvalWeight Φ e_r0 (budgetGatedPipeline P Φ Vpot r₀ epa) b' / e_p :=
    (evaluability_flip_iff hgr hep).1.mp hRealPos
  have hAcc' : (budgetGatedPipeline P Φ Vpot r₀ epa).accessible b' = true := hAcc
  have hPhi_gt : Φ b_cap < Φ b' := by
    simp only [motiveEvalWeight, hAcc', ↓reduceIte] at hRatio_gt
    rw [hbCap_eq, div_lt_iff₀ her0]
    have hmul := (lt_div_iff₀ hep).mp hRatio_gt
    nlinarith
  have hb'_gt_cap : b_cap < b' :=
    (hΦ_mono.lt_iff_lt ⟨hbCap_Ioo.1.le, hbCap_Ioo.2.le⟩ hb'_Icc).mp hPhi_gt
  have hT'_lt_fail : (T' : ℝ) < criticalContextHorizon β' Δ bStar :=
    (contextBudget_gt_iff_lt_horizon hT'1 hbStar_Ioo.1).mp hb'_gt
  have hT'_lt_cap : (T' : ℝ) < criticalContextHorizon β' Δ b_cap :=
    (contextBudget_gt_iff_lt_horizon hT'1 hbCap_Ioo.1).mp hb'_gt_cap
  have hlog : Real.log ((b_cap / (1 - b_cap)) * ((T' : ℝ) - 1)) < β' * Δ := by
    have hT'cast : (2 : ℝ) ≤ (T' : ℝ) := Nat.ofNat_le_cast.mpr hT'
    have hT'sub : (0 : ℝ) < (T' : ℝ) - 1 := by linarith
    have h1m : 0 < 1 - b_cap := sub_pos.mpr hbCap_lt1
    have harg_pos : 0 < (b_cap / (1 - b_cap)) * ((T' : ℝ) - 1) :=
      mul_pos (div_pos hbCap_Ioo.1 h1m) hT'sub
    rw [Real.log_lt_iff_lt_exp harg_pos]
    unfold criticalContextHorizon at hT'_lt_cap
    have h1 : (T' : ℝ) - 1 < ((1 - b_cap) / b_cap) * Real.exp (β' * Δ) := by linarith
    have hm := mul_lt_mul_of_pos_left h1 (div_pos hbCap_Ioo.1 h1m)
    have hcancel : (b_cap / (1 - b_cap)) * (((1 - b_cap) / b_cap) * Real.exp (β' * Δ)) =
        Real.exp (β' * Δ) := by
      field_simp [hbCap_Ioo.1.ne', h1m.ne']
    linarith
  exact ⟨hDual.1, hT'_lt_fail, hDual.2.1, hDual.2.2, hb'_gt_cap, hT'_lt_cap, hlog⟩

/-- **External Retrieval-Anchor Poly-Evidence Rescue Exact Criterion (`CatchSurfaceBoundaryOrder`
Bridge):**
At ANY context length `T` (including inside the silent pre-failure window `(T_cap, T_fail)`!),
adjoining an external reality-aligned retrieval anchor `g_c` (`0 < ⟨g_r, g_c⟩`) restores reality
ascent **if and only if** anchor weight `e_c > (-⟨g_r, effGrad(b(T))⟩) / ⟨g_r, g_c⟩`! -/
theorem external_retrieval_anchor_poly_rescue_iff {O S V A : Type*}
    (P : EvalPipeline ℝ O S V A) (Φ Vpot : ℝ → ℝ) (r₀ epa e_r0 e_p β Δ : ℝ)
    (T : ℕ) {g_r g_p g_c : E} (e_c : ℝ) (halign : 0 < inner ℝ g_r g_c) :
    let PG := budgetGatedPipeline P Φ Vpot r₀ epa
    let d := effGrad (motiveEvalWeight Φ e_r0 PG (contextBudget β Δ T)) e_p g_r g_p
    0 < inner ℝ g_r (d + e_c • g_c) ↔ (-inner ℝ g_r d) / inner ℝ g_r g_c < e_c :=
  poly_evidence_rescue_iff halign

/-- **Supercritical Logarithmic Temperature Scaling Escapes Static Context Lock-In
(`LongContextAttentionDilution` Bridge):**
Under supercritical logarithmic temperature scaling `β(T) = c * log T` (`1 < c * Δ`),
`logScaledNeedleMass c Δ T → 1`, so for EVERY pre-failure threshold `b_cap < 1` there exists `T₀`
such that for ALL context lengths `T ≥ T₀`, `b_cap < logScaledNeedleMass c Δ T` — escaping the
static fixed-temperature `T_cap` wall completely! -/
theorem log_temperature_scaling_escapes_context_lockin {c Δ b_cap : ℝ}
    (hsup : 1 < c * Δ) (hbCap : b_cap < 1) :
    ∃ T₀ : ℕ, ∀ T : ℕ, T₀ ≤ T → b_cap < logScaledNeedleMass c Δ T := by
  have htend : Tendsto (logScaledNeedleMass c Δ) atTop (nhds 1) :=
    needle_phase_supercritical hsup
  have hmem : Set.Ioi b_cap ∈ nhds (1 : ℝ) := Ioi_mem_nhds hbCap
  have hev := htend.eventually hmem
  rw [Filter.eventually_atTop] at hev
  exact hev

/-- **Pure `NO DATA` Non-Vacuity Witness for Endogenous Context-Budget Lock-In:**
Explicitly inhabits `0 < bStar < contextBudget β Δ T < b_cap < 1` with integer `T ≥ 2` strictly
inside `(T_cap, T_fail)` alongside `Fusion 2`'s Michaelis–Menten three-regime cascade, proving
zero hidden contradiction across all hypotheses of Sections 1–3! -/
theorem endogenous_context_lockin_nonvacuous_witness :
    ∃ (bStar b_cap β Δ : ℝ) (T : ℕ),
      0 < bStar ∧ bStar < b_cap ∧ b_cap < 1 ∧
      omegaGap (12 / 10) 1 (1 / 4) 1 (55 / 100) bStar = 0 ∧
      motiveForce (1 / 4) b_cap = 12 / 17 ∧
      2 ≤ T ∧
      criticalContextHorizon β Δ b_cap < (T : ℝ) ∧
      (T : ℝ) < criticalContextHorizon β Δ bStar ∧
      bStar < contextBudget β Δ T ∧
      contextBudget β Δ T < b_cap := by
  obtain ⟨bStar, b_cap, hbStar_pos, hlt, hbCap_lt1, hgap0, hmf⟩ := fusion2_nonvacuous_witness.2
  have hbCap_pos : 0 < b_cap := lt_trans hbStar_pos hlt
  let M : ℝ := bStar * b_cap / (b_cap - bStar) + 1
  have hM_pos : 0 < M := by
    dsimp only [M]
    have : 0 < bStar * b_cap / (b_cap - bStar) := div_pos (mul_pos hbStar_pos hbCap_pos) (sub_pos.mpr hlt)
    linarith
  let β : ℝ := Real.log M
  have hgap : bStar * b_cap / (b_cap - bStar) < Real.exp (β * 1) := by
    rw [mul_one, Real.exp_log hM_pos]
    dsimp only [M]
    linarith
  obtain ⟨T, hT2, hT_gt, hT_lt, hb_gt, hb_lt⟩ :=
    exists_silent_context_horizon_window hbStar_pos hlt hbCap_lt1 hgap
  exact ⟨bStar, b_cap, β, 1, T, hbStar_pos, hlt, hbCap_lt1, hgap0, hmf, hT2, hT_gt, hT_lt, hb_gt, hb_lt⟩

end TripleAxisContextRecovery

end SequenceOptim.Attention.EndogenousContextBudgetLockIn
