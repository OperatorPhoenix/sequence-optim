import Mathlib
import SequenceOptim.Attention.EndogenousContextBudgetLockIn
import SequenceOptim.Attention.LongContextAttentionDilution
import Relic.EndogenousLockInLoop
import SequenceOptim.Foundations.TrajectoryTVCoupling
import Relic.CatchSurfaceBoundaryOrder
import Relic.TwoTimescaleEDCHysteresis

/-!
# Cascaded Multi-Head Retrieval Resilience, the Redundancy Cliff Paradox & Early-Warning Lower-Layer Monitoring

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent) formalization of **multi-head and cascaded multi-layer long-context
retrieval resilience**, proving the **Redundancy Cliff Paradox** and the **Early-Warning
Lower-Layer Monitoring Theorem**, wired directly to `EndogenousContextBudgetLockIn`,
`LongContextAttentionDilution`, `EndogenousLockInLoop`, `AutoregressiveResponseRDT`,
`CatchSurfaceBoundaryOrder`, and `TwoTimescaleEDCHysteresis`:

1. **Section 1 — Parallel & Cascaded Multi-Layer Retrieval Horizon Expansion:**
   - `cascadedDistractorLoad`, `cascadedBudget`, `cascadedHorizon`, `parallelAdditiveLogitBudget`,
     `postSoftmaxPoEBudget`, `parallelResidualMargin`: explicitly separating (a) `L`-layer
     distractor-filtering cascades (`ρ_i ∈ (0, 1)`), (b) pre-softmax additive-logit `K`-head
     aggregation (`contextBudget (K * β) Δ T`), (c) post-softmax binary Product-of-Experts
     `p₁^K / (p₁^K + (1 - p₁)^K)`, and (d) additive residual-stream margin aggregation.
   - `cascadedBudget_one`, `cascadedBudget_pos_and_le_one`, `cascadedBudget_strictAnti`,
     `cascadedBudget_gt_single_head`: exact bounds and strict dominance of cascaded retrieval over
     the base lower head `contextBudget β Δ T`.
   - **`cascadedBudget_lt_iff_gt_horizon`**, **`cascadedBudget_gt_iff_lt_horizon`**,
     **`cascadedBudget_le_iff_ge_horizon`**: exact `↔` threshold-crossing equivalences.
   - **`cascadedHorizon_multiplicative_expansion`** & **`cascadedHorizon_uniform_exponential`**:
     exact multiplicative distractor-capacity expansion
     `cascadedHorizon β Δ ρ b_thr - 1 = (criticalContextHorizon β Δ b_thr - 1) * ∏ i, (ρ i)⁻¹`
     (exponential `(1 / ρ)^n` under uniform filtering `ρ ∈ (0, 1)`!) plus the full-horizon
     lower bound `T_fail^{(L)} ≥ (1 / 2) * T_fail^{(1)} * ∏ i, (ρ i)⁻¹` whenever `T_fail^{(1)} ≥ 2`!
   - **`parallelAdditiveLogit_horizon_exponential_expansion`**: pre-softmax additive-logit `K`-head
     aggregation (`parallelAdditiveLogitBudget`) crosses `b_thr` at `criticalContextHorizon (K * β) Δ b_thr`
     and expands distractor capacity exponentially by `(exp (β * Δ)) ^ (K - 1)`!
   - **`postSoftmaxPoEBudget_eq_odds_product`**, **`postSoftmaxPoEBudget_eq_log_form`**, and
     **`parallelResidualMargin_homog_eq_log_form`**: exact bridge identities tying
     `postSoftmaxPoEBudget` and `parallelResidualMargin` to their log-distractor forms at
     `u = Real.log ((T : ℝ) - 1)`!

2. **Section 2 — The Redundancy Cliff Paradox (Both Halves Proved Simultaneously!):**
   - **Half A — Backup Upper Heads Strictly Widen the Silent Pre-Failure Corridor:**
     - **`backup_heads_strictly_widen_silent_corridor`**: certifies that the base silent corridor
       itself has strictly positive width (`0 < T_fail^{(1)} - T_cap^{(1)}`) AND backup filtering
       stages (`n ≥ 1`, `ρ_i ∈ (0, 1)`) strictly widen `(T_cap^{(1)}, T_fail^{(L)})` over
       `(T_cap^{(1)}, T_fail^{(1)})` by exact extra blind-zone width `T_fail^{(L)} - T_fail^{(1)} > 0`!
     - **`lower_head_omega_lockout_while_cascade_accessible`** (`EndogenousLockInLoop` bridge):
       for EVERY context length `T ∈ [T_fail^{(1)}, T_fail^{(L)})`, the lower retrieval head has
       **ALREADY suffered full hard `Ω_e` collapse** (`PG.mandated b₁(T) = true`, `motiveEvalWeight = 0`),
       **YET** the cascaded aggregate output stays **formally `R`-accessible / argmax-locked**
       (`PG.accessible b_L(T) = true`, `contextRecallArgmax bStar b_L(T) = true`)!
   - **Half B — Strictly Steeper Collapse Cliff at Simultaneous Saturation:**
     - `cascadeGainStep`: smooth logistic-gain cascade transfer `x ↦ (1 + exp(-(4 g (x - 1/2))))⁻¹`.
     - **`parallel_margin_saturation_slope_exact`**: for `K` parallel additive-residual heads at
       simultaneous saturation `u = θ` (matching `parallelResidualMargin_homog_eq_log_form`), the
       log-context aggregate margin slope equals **`-K / 2`** (exact linear `K×` cliff steepening
       vs. single head `-1 / 2`)!
     - **`poe_cliff_saturation_slope_and_plunge`**: for `K` post-softmax binary PoE heads
       (matching `postSoftmaxPoEBudget_eq_log_form`) at `u = θ`, probability slope equals
       **`-K / 4`** (`K×` steeper than `-1 / 4`), AND for EVERY excess `δ > 0` past `θ` and
       `K ≥ 2`, `b_K(θ + δ) < b_1(θ + δ)`!
     - **`cascaded_depth_exponential_cliff_slope`**: for an `L`-stage cascade of gain `g` at its
       critical fixed point `1 / 2`, **`HasDerivAt (cascadeGainStep g)^[L] (g ^ L) (1 / 2)`** —
       exact **exponential `g ^ L` collapse-cliff steepening** in cascade depth `L`!

3. **Section 3 — Early-Warning Lower-Layer Monitoring Theorem & Non-Vacuity:**
   - **`early_warning_lower_layer_monitoring_order`**: proves the strict 3-horizon chain
     **`T_cap^{(1)} < T_cap^{(L)} < T_fail^{(L)}`** with exact positive lead time
     `T_cap^{(L)} - T_cap^{(1)} = ((1 - b_cap) / b_cap) * exp(β Δ) * ((∏ i, (ρ i)⁻¹) - 1) > 0`!
   - **`early_warning_parallel_additive_logit_order`**: exact pre-softmax additive-logit `K`-head
     3-horizon ordering `T_cap^{(1)} < T_cap^{(K)} < T_fail^{(K)}` (for `parallelAdditiveLogitBudget`)
     for every `K ≥ 2` and `β * Δ > 0`!
   - **`exists_early_warning_context_length`**: whenever lead time `> 1`, exhibits an explicit
     integer context length `T ≥ 2` where the lower-layer head monitor **ALREADY trips**
     (`b₁(T) < b_cap`), while the aggregate output monitor is **STILL completely green**
     (`b_cap < b_L(T)` and `bStar < b_L(T)`)!
   - **`redundancy_cliff_paradox_capstone`** & **`cascaded_resilience_nonvacuous_witness`**:
     unifies horizon expansion + widened silent corridor + steeper cliff + early-warning lead time,
     with an explicit pure `NO DATA` inhabitation witness!

### Literature Attribution (Honest Positioning, `#590` §31)
- **Convergent Prior Art (`CONVERGENT_PRIOR_ART`):**
  - **Catherine Olsson, Nelson Elhage, Neel Nanda, Nicholas Joseph, Nova DasSarma, Tom Henighan,
    Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Dawn Drain, Deep Ganguli,
    Zac Hatfield-Dodds, Danny Hernandez, Scott Johnston, Andy Jones, Jackson Kernion, Liane Lovitt,
    Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish & Chris Olah**
    (`arXiv:2209.11895`), *In-context Learning and Induction Heads*;
  - **Nelson F. Liu et al.** (TACL 2024, `arXiv:2307.03172`), *Lost in the Middle: How Language
    Models Use Long Contexts*;
  - **Wenhao Wu, Yizhong Wang, Guangxuan Xiao, Hao Peng & Yao Fu** (ICLR 2025, `arXiv:2404.15574`),
    *Retrieval Head Mechanistically Explains Long-Context Factuality*;
  - **Federico Barbero et al.** (NeurIPS 2024, `arXiv:2406.04267`), *Transformers Need Glasses!
    Information Over-Squashing in Language Tasks*.
- **ATLAS Lean 4 Contribution (`GENUINELY_NOVEL` in Lean 4):**
  First `0 sorry` Lean 4 formalization of parallel & cascaded multi-layer retrieval horizon
  expansion (`∏ (1 / ρ_i)` / `(exp(β Δ))^(K-1)`), the **Redundancy Cliff Paradox** (simultaneous
  widening of the silent pre-failure blind zone AND linear-`K` / exponential-`g^L` collapse cliff
  steepening), and the **Early-Warning Lower-Layer Monitoring Theorem** (`T_cap^{(1)} < T_cap^{(L)} < T_fail^{(L)}`)!
-/

set_option autoImplicit false

namespace SequenceOptim.Foundations.CascadedMultiHeadResilience

open scoped BigOperators
open Finset Filter Topology
open SequenceOptim.Attention.EndogenousContextBudgetLockIn
open SequenceOptim.Attention.LongContextAttentionDilution
open Relic.EndogenousLockInLoop
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open SequenceOptim.Foundations.TrajectoryTVCoupling
open Relic.CatchSurfaceBoundaryOrder
open Relic.TwoTimescaleEDCHysteresis

/-! ## Section 1: Parallel & Cascaded Multi-Layer Retrieval Horizon Expansion -/

section CascadedHorizonExpansion

/-- Surviving effective distractor load after `n` upstream distractor-filtering stages with
suppression factors `ρ : Fin n → ℝ`: `(∏ i, ρ i) * (T - 1) * exp(-(β * Δ))`. -/
noncomputable def cascadedDistractorLoad {n : ℕ} (β Δ : ℝ) (ρ : Fin n → ℝ) (T : ℕ) : ℝ :=
  (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))

/-- Effective cascaded needle attention budget after `n` upstream filtering stages `ρ`:
`1 / (1 + (∏ i, ρ i) * (T - 1) * exp(-(β * Δ)))`. -/
noncomputable def cascadedBudget {n : ℕ} (β Δ : ℝ) (ρ : Fin n → ℝ) (T : ℕ) : ℝ :=
  1 / (1 + cascadedDistractorLoad β Δ ρ T)

/-- Exact continuous critical context horizon where `cascadedBudget β Δ ρ T = b_thr`:
`1 + ((1 - b_thr) / b_thr) * exp(β * Δ) * (∏ i, (ρ i)⁻¹)`. -/
noncomputable def cascadedHorizon {n : ℕ} (β Δ : ℝ) (ρ : Fin n → ℝ) (b_thr : ℝ) : ℝ :=
  1 + ((1 - b_thr) / b_thr) * Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹)

/-- Pre-softmax additive-logit `K`-head attention budget `contextBudget (K * β) Δ T`
(`(1 + (T - 1) exp(-K β Δ))⁻¹`, exponential horizon expansion in `K`). -/
noncomputable def parallelAdditiveLogitBudget (K : ℕ) (β Δ : ℝ) (T : ℕ) : ℝ :=
  contextBudget ((K : ℝ) * β) Δ T

/-- Post-softmax binary Product-of-Experts `K`-head attention budget:
multiplying the independent binary needle-vs-distractor odds of `K` heads yields
`p₁^K / (p₁^K + (1 - p₁)^K) = (1 + ((T - 1) exp(-β Δ))^K)⁻¹` (`K×` steeper saturation cliff). -/
noncomputable def postSoftmaxPoEBudget (K : ℕ) (β Δ : ℝ) (T : ℕ) : ℝ :=
  (1 + (((T : ℝ) - 1) * Real.exp (-(β * Δ))) ^ K)⁻¹

/-- Parallel `K`-head additive residual-stream retrieval margin around threshold `bStar`. -/
noncomputable def parallelResidualMargin {K : ℕ} (w β Δ : Fin K → ℝ) (bStar : ℝ) (T : ℕ) : ℝ :=
  ∑ h : Fin K, w h * (contextBudget (β h) (Δ h) T - bStar)

theorem cascadedBudget_one {n : ℕ} (β Δ : ℝ) (ρ : Fin n → ℝ) :
    cascadedBudget β Δ ρ 1 = 1 := by
  unfold cascadedBudget cascadedDistractorLoad
  simp

theorem cascadedBudget_pos_and_le_one {n : ℕ} (β Δ : ℝ) {ρ : Fin n → ℝ}
    (hρ : ∀ i : Fin n, 0 < ρ i) {T : ℕ} (hT : 1 ≤ T) :
    0 < cascadedBudget β Δ ρ T ∧ cascadedBudget β Δ ρ T ≤ 1 := by
  unfold cascadedBudget cascadedDistractorLoad
  have hprod : 0 < ∏ i : Fin n, ρ i := Finset.prod_pos fun i _ => hρ i
  have hT1 : (0 : ℝ) ≤ (T : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (T : ℝ) := Nat.one_le_cast.mpr hT
    linarith
  have hload : 0 ≤ (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ)) :=
    mul_nonneg (mul_nonneg hprod.le hT1) (Real.exp_pos _).le
  refine ⟨div_pos one_pos (by linarith), (div_le_one (by linarith)).mpr (by linarith)⟩

theorem cascadedBudget_strictAnti {n : ℕ} {β Δ : ℝ} {ρ : Fin n → ℝ}
    (hρ : ∀ i : Fin n, 0 < ρ i) {T₁ T₂ : ℕ} (hT₁ : 1 ≤ T₁) (hlt : T₁ < T₂) :
    cascadedBudget β Δ ρ T₂ < cascadedBudget β Δ ρ T₁ := by
  unfold cascadedBudget cascadedDistractorLoad
  have hprod : 0 < ∏ i : Fin n, ρ i := Finset.prod_pos fun i _ => hρ i
  have h1 : (1 : ℝ) ≤ (T₁ : ℝ) := Nat.one_le_cast.mpr hT₁
  have h12 : (T₁ : ℝ) < (T₂ : ℝ) := Nat.cast_lt.mpr hlt
  have hexp : 0 < Real.exp (-(β * Δ)) := Real.exp_pos _
  have hd1 : 0 < 1 + (∏ i : Fin n, ρ i) * ((T₁ : ℝ) - 1) * Real.exp (-(β * Δ)) := by
    have hnn : 0 ≤ (∏ i : Fin n, ρ i) * ((T₁ : ℝ) - 1) * Real.exp (-(β * Δ)) :=
      mul_nonneg (mul_nonneg hprod.le (by linarith)) hexp.le
    linarith
  have hd2 : 1 + (∏ i : Fin n, ρ i) * ((T₁ : ℝ) - 1) * Real.exp (-(β * Δ)) <
      1 + (∏ i : Fin n, ρ i) * ((T₂ : ℝ) - 1) * Real.exp (-(β * Δ)) := by
    have hm : (∏ i : Fin n, ρ i) * ((T₁ : ℝ) - 1) < (∏ i : Fin n, ρ i) * ((T₂ : ℝ) - 1) :=
      mul_lt_mul_of_pos_left (by linarith) hprod
    have hm2 := mul_lt_mul_of_pos_right hm hexp
    linarith
  exact one_div_lt_one_div_of_lt hd1 hd2

/-- Strict helper: `n ≥ 1` filtering factors `ρ i ∈ (0, 1)` satisfy `∏ ρ i < 1` and `1 < ∏ (ρ i)⁻¹`. -/
private theorem prod_lt_one_and_inv_gt_one {n : ℕ} (hn : 1 ≤ n) {ρ : Fin n → ℝ}
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hρ1 : ∀ i : Fin n, ρ i < 1) :
    (0 < ∏ i : Fin n, ρ i) ∧ (∏ i : Fin n, ρ i < 1) ∧ (1 < ∏ i : Fin n, (ρ i)⁻¹) := by
  have hpos : 0 < ∏ i : Fin n, ρ i := Finset.prod_pos fun i _ => hρ0 i
  have h0 : (⟨0, by omega⟩ : Fin n) ∈ (Finset.univ : Finset (Fin n)) := Finset.mem_univ _
  have hlt1 : ∏ i : Fin n, ρ i < 1 := by
    rw [← Finset.mul_prod_erase Finset.univ ρ h0]
    have hrest_le : ∏ i ∈ Finset.univ.erase ⟨0, by omega⟩, ρ i ≤ 1 :=
      Finset.prod_le_one (fun i _ => (hρ0 i).le) (fun i _ => (hρ1 i).le)
    have hrest_pos : 0 < ∏ i ∈ Finset.univ.erase ⟨0, by omega⟩, ρ i :=
      Finset.prod_pos fun i _ => hρ0 i
    have h0_lt : ρ ⟨0, by omega⟩ < 1 := hρ1 ⟨0, by omega⟩
    nlinarith
  have hinv_eq : (∏ i : Fin n, (ρ i)⁻¹) = (∏ i : Fin n, ρ i)⁻¹ :=
    Finset.prod_inv_distrib ρ
  have hinv_gt1 : 1 < ∏ i : Fin n, (ρ i)⁻¹ := by
    rw [hinv_eq]
    exact one_lt_inv_iff₀.mpr ⟨hpos, hlt1⟩
  exact ⟨hpos, hlt1, hinv_gt1⟩

/-- Every nontrivial distractor-filtering cascade strictly boosts attention budget over the base
single head for all `T ≥ 2`. -/
theorem cascadedBudget_gt_single_head {n : ℕ} (hn : 1 ≤ n) {β Δ : ℝ} {ρ : Fin n → ℝ}
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hρ1 : ∀ i : Fin n, ρ i < 1) {T : ℕ} (hT : 2 ≤ T) :
    contextBudget β Δ T < cascadedBudget β Δ ρ T := by
  obtain ⟨hpos, hlt1, _⟩ := prod_lt_one_and_inv_gt_one hn hρ0 hρ1
  unfold contextBudget needleMassBound cascadedBudget cascadedDistractorLoad
  have hT_gt : (0 : ℝ) < (T : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (T : ℝ) := Nat.ofNat_le_cast.mpr hT
    linarith
  have hexp : 0 < Real.exp (-(β * Δ)) := Real.exp_pos _
  have hd_casc : 0 < 1 + (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ)) := by
    have : 0 < (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ)) :=
      mul_pos (mul_pos hpos hT_gt) hexp
    linarith
  have hd_lt : 1 + (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ)) <
      1 + ((T : ℝ) - 1) * Real.exp (-(β * Δ)) := by
    have h1 : (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) < 1 * ((T : ℝ) - 1) :=
      mul_lt_mul_of_pos_right hlt1 hT_gt
    rw [one_mul] at h1
    have h2 := mul_lt_mul_of_pos_right h1 hexp
    linarith
  exact one_div_lt_one_div_of_lt hd_casc hd_lt

/-- **Exact Cascaded Upper-Threshold Horizon Equivalence (`b_L(T) < b_thr ↔ T_crit^{(L)} < T`):** -/
theorem cascadedBudget_lt_iff_gt_horizon {n : ℕ} {β Δ b_thr : ℝ} {ρ : Fin n → ℝ}
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hb0 : 0 < b_thr) {T : ℕ} (hT : 1 ≤ T) :
    cascadedBudget β Δ ρ T < b_thr ↔ cascadedHorizon β Δ ρ b_thr < (T : ℝ) := by
  unfold cascadedBudget cascadedDistractorLoad cascadedHorizon
  have hprod_pos : 0 < ∏ i : Fin n, ρ i := Finset.prod_pos fun i _ => hρ0 i
  have hinv_eq : (∏ i : Fin n, (ρ i)⁻¹) = (∏ i : Fin n, ρ i)⁻¹ :=
    Finset.prod_inv_distrib ρ
  have hprod_cancel : (∏ i : Fin n, ρ i) * (∏ i : Fin n, (ρ i)⁻¹) = 1 := by
    rw [hinv_eq, mul_inv_cancel₀ hprod_pos.ne']
  have h1 : (0 : ℝ) ≤ (T : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (T : ℝ) := Nat.one_le_cast.mpr hT
    linarith
  have hexp_neg : 0 < Real.exp (-(β * Δ)) := Real.exp_pos _
  have hexp_pos : 0 < Real.exp (β * Δ) := Real.exp_pos _
  have hinv_pos : 0 < ∏ i : Fin n, (ρ i)⁻¹ := Finset.prod_pos fun i _ => inv_pos.mpr (hρ0 i)
  have hden : 0 < 1 + (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ)) := by
    have : 0 ≤ (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ)) :=
      mul_nonneg (mul_nonneg hprod_pos.le h1) hexp_neg.le
    linarith
  rw [div_lt_iff₀ hden]
  have hprod_exp : Real.exp (β * Δ) * Real.exp (-(β * Δ)) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hmul_iff : 1 < b_thr * (1 + (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))) ↔
      ((1 - b_thr) / b_thr) * Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹) < (T : ℝ) - 1 := by
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_lt_iff₀ hb0]
    constructor
    · intro h
      have hsub : 1 - b_thr <
          b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))) := by linarith
      have hm := mul_lt_mul_of_pos_right hsub (mul_pos hexp_pos hinv_pos)
      have hr : b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))) *
            (Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹)) = ((T : ℝ) - 1) * b_thr := by
        calc b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))) *
              (Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹))
            = ((T : ℝ) - 1) * b_thr * (Real.exp (β * Δ) * Real.exp (-(β * Δ))) *
              ((∏ i : Fin n, ρ i) * (∏ i : Fin n, (ρ i)⁻¹)) := by ring
          _ = ((T : ℝ) - 1) * b_thr := by rw [hprod_exp, hprod_cancel, mul_one, mul_one]
      have hl : (1 - b_thr) * (Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹)) =
          (1 - b_thr) * Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹) := by ring
      linarith
    · intro h
      have hm := mul_lt_mul_of_pos_right h (mul_pos hexp_neg hprod_pos)
      have hl : (1 - b_thr) * Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹) *
            (Real.exp (-(β * Δ)) * (∏ i : Fin n, ρ i)) = 1 - b_thr := by
        calc (1 - b_thr) * Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹) *
              (Real.exp (-(β * Δ)) * (∏ i : Fin n, ρ i))
            = (1 - b_thr) * (Real.exp (β * Δ) * Real.exp (-(β * Δ))) *
              ((∏ i : Fin n, ρ i) * (∏ i : Fin n, (ρ i)⁻¹)) := by ring
          _ = 1 - b_thr := by rw [hprod_exp, hprod_cancel, mul_one, mul_one]
      have hr : ((T : ℝ) - 1) * b_thr * (Real.exp (-(β * Δ)) * (∏ i : Fin n, ρ i)) =
          b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))) := by ring
      linarith
  rw [hmul_iff]
  constructor <;> intro h <;> linarith

/-- **Exact Cascaded Lower-Threshold Horizon Equivalence (`b_thr < b_L(T) ↔ T < T_crit^{(L)}`):** -/
theorem cascadedBudget_gt_iff_lt_horizon {n : ℕ} {β Δ b_thr : ℝ} {ρ : Fin n → ℝ}
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hb0 : 0 < b_thr) {T : ℕ} (hT : 1 ≤ T) :
    b_thr < cascadedBudget β Δ ρ T ↔ (T : ℝ) < cascadedHorizon β Δ ρ b_thr := by
  unfold cascadedBudget cascadedDistractorLoad cascadedHorizon
  have hprod_pos : 0 < ∏ i : Fin n, ρ i := Finset.prod_pos fun i _ => hρ0 i
  have hinv_eq : (∏ i : Fin n, (ρ i)⁻¹) = (∏ i : Fin n, ρ i)⁻¹ :=
    Finset.prod_inv_distrib ρ
  have hprod_cancel : (∏ i : Fin n, ρ i) * (∏ i : Fin n, (ρ i)⁻¹) = 1 := by
    rw [hinv_eq, mul_inv_cancel₀ hprod_pos.ne']
  have h1 : (0 : ℝ) ≤ (T : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (T : ℝ) := Nat.one_le_cast.mpr hT
    linarith
  have hexp_neg : 0 < Real.exp (-(β * Δ)) := Real.exp_pos _
  have hexp_pos : 0 < Real.exp (β * Δ) := Real.exp_pos _
  have hinv_pos : 0 < ∏ i : Fin n, (ρ i)⁻¹ := Finset.prod_pos fun i _ => inv_pos.mpr (hρ0 i)
  have hden : 0 < 1 + (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ)) := by
    have : 0 ≤ (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ)) :=
      mul_nonneg (mul_nonneg hprod_pos.le h1) hexp_neg.le
    linarith
  rw [lt_div_iff₀ hden]
  have hprod_exp : Real.exp (β * Δ) * Real.exp (-(β * Δ)) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hmul_iff : b_thr * (1 + (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))) < 1 ↔
      (T : ℝ) - 1 < ((1 - b_thr) / b_thr) * Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹) := by
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div, lt_div_iff₀ hb0]
    constructor
    · intro h
      have hsub : b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))) <
          1 - b_thr := by linarith
      have hm := mul_lt_mul_of_pos_right hsub (mul_pos hexp_pos hinv_pos)
      have hl : b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))) *
            (Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹)) = ((T : ℝ) - 1) * b_thr := by
        calc b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))) *
              (Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹))
            = ((T : ℝ) - 1) * b_thr * (Real.exp (β * Δ) * Real.exp (-(β * Δ))) *
              ((∏ i : Fin n, ρ i) * (∏ i : Fin n, (ρ i)⁻¹)) := by ring
          _ = ((T : ℝ) - 1) * b_thr := by rw [hprod_exp, hprod_cancel, mul_one, mul_one]
      have hr : (1 - b_thr) * (Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹)) =
          (1 - b_thr) * Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹) := by ring
      linarith
    · intro h
      have hm := mul_lt_mul_of_pos_right h (mul_pos hexp_neg hprod_pos)
      have hr : (1 - b_thr) * Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹) *
            (Real.exp (-(β * Δ)) * (∏ i : Fin n, ρ i)) = 1 - b_thr := by
        calc (1 - b_thr) * Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹) *
              (Real.exp (-(β * Δ)) * (∏ i : Fin n, ρ i))
            = (1 - b_thr) * (Real.exp (β * Δ) * Real.exp (-(β * Δ))) *
              ((∏ i : Fin n, ρ i) * (∏ i : Fin n, (ρ i)⁻¹)) := by ring
          _ = 1 - b_thr := by rw [hprod_exp, hprod_cancel, mul_one, mul_one]
      have hl : ((T : ℝ) - 1) * b_thr * (Real.exp (-(β * Δ)) * (∏ i : Fin n, ρ i)) =
          b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * Δ))) := by ring
      linarith
  rw [hmul_iff]
  constructor <;> intro h <;> linarith

theorem cascadedBudget_le_iff_ge_horizon {n : ℕ} {β Δ b_thr : ℝ} {ρ : Fin n → ℝ}
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hb0 : 0 < b_thr) {T : ℕ} (hT : 1 ≤ T) :
    cascadedBudget β Δ ρ T ≤ b_thr ↔ cascadedHorizon β Δ ρ b_thr ≤ (T : ℝ) := by
  rw [← not_lt, ← not_lt]
  exact not_congr (cascadedBudget_gt_iff_lt_horizon hρ0 hb0 hT)

/-- **Exact Multiplicative Cascaded Horizon Expansion (`T_fail^{(L)} - 1 = (T_fail^{(1)} - 1) ∏ ρ_i⁻¹`):**
1. Exact distractor-capacity expansion `cascadedHorizon β Δ ρ b_thr - 1 = (criticalContextHorizon β Δ b_thr - 1) * ∏ i, (ρ i)⁻¹`;
2. Whenever `criticalContextHorizon β Δ b_thr ≥ 2` and `ρ i > 0`, the full horizon satisfies
   `(1 / 2) * criticalContextHorizon β Δ b_thr * (∏ i, (ρ i)⁻¹) ≤ cascadedHorizon β Δ ρ b_thr`! -/
theorem cascadedHorizon_multiplicative_expansion {n : ℕ} (β Δ b_thr : ℝ) (ρ : Fin n → ℝ)
    (hρ0 : ∀ i : Fin n, 0 < ρ i) :
    cascadedHorizon β Δ ρ b_thr - 1 =
      (criticalContextHorizon β Δ b_thr - 1) * (∏ i : Fin n, (ρ i)⁻¹) ∧
    (2 ≤ criticalContextHorizon β Δ b_thr →
      (1 / 2 : ℝ) * criticalContextHorizon β Δ b_thr * (∏ i : Fin n, (ρ i)⁻¹) ≤
        cascadedHorizon β Δ ρ b_thr) := by
  have hexact : cascadedHorizon β Δ ρ b_thr - 1 =
      (criticalContextHorizon β Δ b_thr - 1) * (∏ i : Fin n, (ρ i)⁻¹) := by
    unfold cascadedHorizon criticalContextHorizon
    ring
  refine ⟨hexact, fun hge2 => ?_⟩
  have hinv_pos : 0 < ∏ i : Fin n, (ρ i)⁻¹ := Finset.prod_pos fun i _ => inv_pos.mpr (hρ0 i)
  have hhalf : (1 / 2 : ℝ) * criticalContextHorizon β Δ b_thr ≤ criticalContextHorizon β Δ b_thr - 1 := by
    linarith
  have hm := mul_le_mul_of_nonneg_right hhalf hinv_pos.le
  linarith

/-- **Uniform-Filtering Exponential Horizon Expansion (`(1 / ρ)^n`):**
With `n` uniform filtering stages of suppression factor `ρ ∈ (0, 1)`, distractor capacity expands
exponentially by `(ρ⁻¹)^n`! -/
theorem cascadedHorizon_uniform_exponential (n : ℕ) (β Δ b_thr ρ : ℝ) :
    cascadedHorizon β Δ (fun _ : Fin n => ρ) b_thr - 1 =
      (criticalContextHorizon β Δ b_thr - 1) * (ρ⁻¹) ^ n := by
  unfold cascadedHorizon criticalContextHorizon
  simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  ring

/-- **Pre-Softmax Additive-Logit `K`-Head Exponential Horizon Expansion:**
Combining `K ≥ 1` parallel heads additively in pre-softmax logits (`parallelAdditiveLogitBudget`)
crosses `b_thr` at `criticalContextHorizon (K * β) Δ b_thr` and expands distractor capacity
exponentially by `(exp (β * Δ)) ^ (K - 1)`! -/
theorem parallelAdditiveLogit_horizon_exponential_expansion {K : ℕ} (hK : 1 ≤ K)
    (β Δ b_thr : ℝ) :
    criticalContextHorizon ((K : ℝ) * β) Δ b_thr - 1 =
      (criticalContextHorizon β Δ b_thr - 1) * (Real.exp (β * Δ)) ^ (K - 1) ∧
    (0 < b_thr → ∀ T : ℕ, 1 ≤ T →
      (parallelAdditiveLogitBudget K β Δ T < b_thr ↔
        criticalContextHorizon ((K : ℝ) * β) Δ b_thr < (T : ℝ))) := by
  refine ⟨?_, fun hb0 T hT => contextBudget_lt_iff_gt_horizon hT hb0⟩
  unfold criticalContextHorizon
  have hKeq : (K : ℝ) * β * Δ = β * Δ + ((K - 1 : ℕ) : ℝ) * (β * Δ) := by
    have hcast : ((K - 1 : ℕ) : ℝ) = (K : ℝ) - 1 := by
      rw [Nat.cast_sub hK, Nat.cast_one]
    rw [hcast]
    ring
  rw [hKeq, Real.exp_add, Real.exp_nat_mul]
  ring

/-- **Post-Softmax Binary PoE Odds-Product Identity:**
For every `T ≥ 1`, `postSoftmaxPoEBudget K β Δ T` equals the exact `K`-head binary Product-of-Experts
combination `p₁^K / (p₁^K + (1 - p₁)^K)` where `p₁ = contextBudget β Δ T`! -/
theorem postSoftmaxPoEBudget_eq_odds_product (K : ℕ) (β Δ : ℝ) {T : ℕ} (hT : 1 ≤ T) :
    let p₁ := contextBudget β Δ T
    postSoftmaxPoEBudget K β Δ T = p₁ ^ K / (p₁ ^ K + (1 - p₁) ^ K) := by
  intro p₁
  let r : ℝ := ((T : ℝ) - 1) * Real.exp (-(β * Δ))
  have hr_nn : 0 ≤ r := by
    dsimp only [r]
    have h1 : (1 : ℝ) ≤ (T : ℝ) := Nat.one_le_cast.mpr hT
    exact mul_nonneg (by linarith) (Real.exp_pos _).le
  have hden_pos : 0 < 1 + r := by linarith
  have hp1 : p₁ = 1 / (1 + r) := rfl
  have h1mp1 : 1 - p₁ = r / (1 + r) := by
    rw [hp1]
    field_simp [hden_pos.ne']
    ring
  have hpow_pos : 0 < (1 + r) ^ K := pow_pos hden_pos K
  have hsum_pos : 0 < 1 + r ^ K := by linarith [pow_nonneg hr_nn K]
  unfold postSoftmaxPoEBudget
  change (1 + r ^ K)⁻¹ = p₁ ^ K / (p₁ ^ K + (1 - p₁) ^ K)
  rw [h1mp1, hp1, div_pow, div_pow, one_pow]
  field_simp [hpow_pos.ne', hsum_pos.ne']

/-- **Exact Log-Distractor Bridge for Post-Softmax Binary PoE:**
For every `T ≥ 2`, `postSoftmaxPoEBudget K β Δ T` equals `(1 + exp(K * (u - β Δ)))⁻¹` at
`u = Real.log ((T : ℝ) - 1)` — tying `postSoftmaxPoEBudget` directly to
`poe_cliff_saturation_slope_and_plunge`! -/
theorem postSoftmaxPoEBudget_eq_log_form (K : ℕ) (β Δ : ℝ) {T : ℕ} (hT : 2 ≤ T) :
    postSoftmaxPoEBudget K β Δ T =
      (1 + Real.exp ((K : ℝ) * (Real.log ((T : ℝ) - 1) - β * Δ)))⁻¹ := by
  have hT_sub_pos : (0 : ℝ) < (T : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (T : ℝ) := Nat.ofNat_le_cast.mpr hT
    linarith
  unfold postSoftmaxPoEBudget
  congr 2
  have hbase : ((T : ℝ) - 1) * Real.exp (-(β * Δ)) =
      Real.exp (Real.log ((T : ℝ) - 1) - β * Δ) := by
    rw [Real.exp_sub, Real.exp_log hT_sub_pos, Real.exp_neg, div_eq_mul_inv]
  rw [hbase, ← Real.exp_nat_mul]

/-- **Exact Log-Distractor Bridge for Homogeneous Parallel Residual Margin:**
For every `T ≥ 2`, homogeneous `parallelResidualMargin (fun _ => 2) (fun _ => β) (fun _ => Δ) (1/2) T`
equals `(K : ℝ) * (2 * (1 + exp(u - β Δ))⁻¹ - 1)` at `u = Real.log ((T : ℝ) - 1)` — tying
`parallelResidualMargin` directly to `parallel_margin_saturation_slope_exact`! -/
theorem parallelResidualMargin_homog_eq_log_form (K : ℕ) (β Δ : ℝ) {T : ℕ} (hT : 2 ≤ T) :
    parallelResidualMargin (fun _ : Fin K => (2 : ℝ)) (fun _ => β) (fun _ => Δ) (1 / 2) T =
      (K : ℝ) * (2 * (1 + Real.exp (Real.log ((T : ℝ) - 1) - β * Δ))⁻¹ - 1) := by
  have hT_sub_pos : (0 : ℝ) < (T : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (T : ℝ) := Nat.ofNat_le_cast.mpr hT
    linarith
  unfold parallelResidualMargin contextBudget needleMassBound
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, one_div]
  have hbase : ((T : ℝ) - 1) * Real.exp (-(β * Δ)) =
      Real.exp (Real.log ((T : ℝ) - 1) - β * Δ) := by
    rw [Real.exp_sub, Real.exp_log hT_sub_pos, Real.exp_neg, div_eq_mul_inv]
  rw [hbase]
  ring

end CascadedHorizonExpansion

/-! ## Section 2: The Redundancy Cliff Paradox (Widened Blind Zone + Steeper Collapse Cliff) -/

section RedundancyCliffParadox

/-- **Redundancy Cliff Paradox — Half A1 (Backup Heads Strictly Widen a Positive Silent Corridor):**
Whenever `n ≥ 1` backup filtering stages satisfy `ρ i ∈ (0, 1)` and `0 < bStar < b_cap < 1`:
1. The base single-head silent corridor itself has strictly positive width
   `0 < criticalContextHorizon β Δ bStar - criticalContextHorizon β Δ b_cap`;
2. `criticalContextHorizon β Δ bStar < cascadedHorizon β Δ ρ bStar` strictly;
3. The silent pre-failure blind-zone width `T_fail^{(L)} - T_cap^{(1)}` is **STRICTLY WIDER**
   than the single-head silent corridor `T_fail^{(1)} - T_cap^{(1)}`! -/
theorem backup_heads_strictly_widen_silent_corridor {n : ℕ} (hn : 1 ≤ n)
    {β Δ bStar b_cap : ℝ} {ρ : Fin n → ℝ}
    (hbStar : 0 < bStar) (hlt : bStar < b_cap) (hbCap : b_cap < 1)
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hρ1 : ∀ i : Fin n, ρ i < 1) :
    0 < criticalContextHorizon β Δ bStar - criticalContextHorizon β Δ b_cap ∧
    criticalContextHorizon β Δ bStar < cascadedHorizon β Δ ρ bStar ∧
    criticalContextHorizon β Δ bStar - criticalContextHorizon β Δ b_cap <
      cascadedHorizon β Δ ρ bStar - criticalContextHorizon β Δ b_cap := by
  obtain ⟨_, _, hinv_gt1⟩ := prod_lt_one_and_inv_gt_one hn hρ0 hρ1
  have hbase_corridor : 0 < criticalContextHorizon β Δ bStar - criticalContextHorizon β Δ b_cap :=
    sub_pos.mpr (criticalContextHorizon_strictAnti_threshold hbStar hlt).2
  have hbStar_lt1 : bStar < 1 := lt_trans hlt hbCap
  have hbase_pos : 0 < ((1 - bStar) / bStar) * Real.exp (β * Δ) :=
    mul_pos (div_pos (sub_pos.mpr hbStar_lt1) hbStar) (Real.exp_pos _)
  have hgt : criticalContextHorizon β Δ bStar < cascadedHorizon β Δ ρ bStar := by
    unfold criticalContextHorizon cascadedHorizon
    have hm : ((1 - bStar) / bStar) * Real.exp (β * Δ) * 1 <
        ((1 - bStar) / bStar) * Real.exp (β * Δ) * (∏ i : Fin n, (ρ i)⁻¹) :=
      mul_lt_mul_of_pos_left hinv_gt1 hbase_pos
    linarith
  exact ⟨hbase_corridor, hgt, by linarith⟩

/-- **Redundancy Cliff Paradox — Half A2 (Lower Head in Hard `Ω_e` Lockout While Cascade Stays
Formally Accessible & Argmax-Locked, `EndogenousLockInLoop` Bridge):**
For EVERY context length `T ∈ [T_fail^{(1)}, T_fail^{(L)})`:
- Lower retrieval head `b₁(T) = contextBudget β Δ T` has **ALREADY collapsed into `Ω_e` lockout**
  (`b₁(T) ≤ bStar`, `PG.mandated b₁(T) = true`, `motiveEvalWeight = 0`);
- **YET** the cascaded aggregate head `b_L(T) = cascadedBudget β Δ ρ T` stays **formally
  `R`-accessible and argmax-locked** (`bStar < b_L(T)`, `PG.accessible b_L(T) = true`,
  `contextRecallArgmax bStar b_L(T) = true`)! -/
theorem lower_head_omega_lockout_while_cascade_accessible {O S V A : Type*}
    (P : EvalPipeline ℝ O S V A) (hEval : P.eval.isSome = true)
    {Φ Vpot : ℝ → ℝ} {r₀ epa b_s bStar e_r0 β Δ : ℝ} {n : ℕ} {ρ : Fin n → ℝ}
    (hr₀ : 0 < r₀) (hepa : 0 < epa)
    (hΦ_mono : StrictMonoOn Φ (Set.Icc 0 b_s))
    (hV_anti : StrictAntiOn Vpot (Set.Icc 0 b_s))
    (hbStar_Ioo : bStar ∈ Set.Ioo 0 b_s)
    (hbStar_eq : generalOmegaGap Φ Vpot r₀ epa bStar = 0)
    (hbs1 : 1 ≤ b_s)
    (hρ0 : ∀ i : Fin n, 0 < ρ i)
    {T : ℕ} (hT : 1 ≤ T)
    (hT_ge1 : criticalContextHorizon β Δ bStar ≤ (T : ℝ))
    (hT_ltL : (T : ℝ) < cascadedHorizon β Δ ρ bStar) :
    let PG := budgetGatedPipeline P Φ Vpot r₀ epa
    let b1 := contextBudget β Δ T
    let bL := cascadedBudget β Δ ρ T
    b1 ≤ bStar ∧
    PG.mandated b1 = true ∧
    motiveEvalWeight Φ e_r0 PG b1 = 0 ∧
    bStar < bL ∧
    PG.accessible bL = true ∧
    contextRecallArgmax bStar bL = true := by
  intro PG b1 bL
  have hb1_bounds := contextBudget_pos_and_le_one hT β Δ
  have hbL_bounds := cascadedBudget_pos_and_le_one β Δ hρ0 hT
  have hb1_Icc : b1 ∈ Set.Icc 0 b_s := ⟨hb1_bounds.1.le, le_trans hb1_bounds.2 hbs1⟩
  have hbL_Icc : bL ∈ Set.Icc 0 b_s := ⟨hbL_bounds.1.le, le_trans hbL_bounds.2 hbs1⟩
  have hb1_le : b1 ≤ bStar := (contextBudget_le_iff_ge_horizon hT hbStar_Ioo.1).mpr hT_ge1
  have hbL_gt : bStar < bL := (cascadedBudget_gt_iff_lt_horizon hρ0 hbStar_Ioo.1 hT).mpr hT_ltL
  have hm1 : PG.mandated b1 = true :=
    (budgetGatedPipeline_accessible_iff_gt_bStar P hEval hr₀ hepa hΦ_mono hV_anti
      hbStar_Ioo hbStar_eq hb1_Icc).2.mpr hb1_le
  have hAcc1F : PG.accessible b1 = false := by
    simpa [PG, EvalPipeline.mandated] using hm1
  have hAccL : PG.accessible bL = true :=
    (budgetGatedPipeline_accessible_iff_gt_bStar P hEval hr₀ hepa hΦ_mono hV_anti
      hbStar_Ioo hbStar_eq hbL_Icc).1.mpr hbL_gt
  exact ⟨hb1_le, hm1, by simp [motiveEvalWeight, hAcc1F], hbL_gt, hAccL, decide_eq_true hbL_gt⟩

/-- **Redundancy Cliff Paradox — Half B1 (Linear `K×` Aggregate Margin Cliff Slope):**
For `K` parallel additive-residual heads at simultaneous saturation `u = θ` (log-distractor count
`u = log(T - 1)`), the exact log-context derivative of aggregate margin
`M_K(u) = K * (2 * (1 + exp(u - θ))⁻¹ - 1)` equals **`-(K : ℝ) / 2`** — scaling linearly in `K`! -/
theorem parallel_margin_saturation_slope_exact (K : ℕ) (θ : ℝ) :
    HasDerivAt (fun u : ℝ => (K : ℝ) * (2 * (1 + Real.exp (u - θ))⁻¹ - 1))
      (-(K : ℝ) / 2) θ := by
  have hsub : HasDerivAt (fun u : ℝ => u - θ) 1 θ := (hasDerivAt_id θ).sub_const θ
  have hexp : HasDerivAt (fun u : ℝ => Real.exp (u - θ)) (Real.exp (θ - θ) * 1) θ := hsub.exp
  have hden : HasDerivAt (fun u : ℝ => 1 + Real.exp (u - θ)) (Real.exp (θ - θ) * 1) θ :=
    hexp.const_add 1
  have hne : 1 + Real.exp (θ - θ) ≠ 0 := by positivity
  have hinv := hden.inv hne
  have hfull := ((hinv.const_mul 2).sub_const 1).const_mul (K : ℝ)
  have hval : (K : ℝ) * (2 * (-(Real.exp (θ - θ) * 1) / (1 + Real.exp (θ - θ)) ^ 2)) =
      -(K : ℝ) / 2 := by
    rw [sub_self, Real.exp_zero]; ring
  rw [hval] at hfull
  exact hfull

/-- **Redundancy Cliff Paradox — Half B2 (Linear `K×` PoE Probability Cliff & Post-Threshold Plunge):**
For `K` parallel PoE heads `b_K(u) = (1 + exp(K * (u - θ)))⁻¹`:
1. At simultaneous saturation `u = θ`, `HasDerivAt b_K (-(K : ℝ) / 4) θ` (`K×` steeper than single
   head `-1 / 4`!);
2. For EVERY `K ≥ 2` and EVERY excess `δ > 0` past saturation (`u = θ + δ`),
   `b_K(θ + δ) < b_1(θ + δ)` — the redundant `K`-head system plunges strictly faster once saturated! -/
theorem poe_cliff_saturation_slope_and_plunge (K : ℕ) (θ : ℝ) :
    HasDerivAt (fun u : ℝ => (1 + Real.exp ((K : ℝ) * (u - θ)))⁻¹) (-(K : ℝ) / 4) θ ∧
    (2 ≤ K → ∀ δ : ℝ, 0 < δ →
      (1 + Real.exp ((K : ℝ) * ((θ + δ) - θ)))⁻¹ < (1 + Real.exp ((1 : ℝ) * ((θ + δ) - θ)))⁻¹) := by
  refine ⟨?_, ?_⟩
  · have hlin : HasDerivAt (fun u : ℝ => (K : ℝ) * (u - θ)) ((K : ℝ) * 1) θ :=
      ((hasDerivAt_id θ).sub_const θ).const_mul (K : ℝ)
    have hden := hlin.exp.const_add 1
    have hne : 1 + Real.exp ((K : ℝ) * (θ - θ)) ≠ 0 := by positivity
    have hinv := hden.inv hne
    have hval : -(Real.exp ((K : ℝ) * (θ - θ)) * ((K : ℝ) * 1)) /
        (1 + Real.exp ((K : ℝ) * (θ - θ))) ^ 2 = -(K : ℝ) / 4 := by
      rw [sub_self, mul_zero, Real.exp_zero]; ring
    rw [hval] at hinv
    exact hinv
  · intro hK δ hδ
    have hK_gt1 : (1 : ℝ) < (K : ℝ) := by exact_mod_cast (by omega : 1 < K)
    have hsub : (θ + δ) - θ = δ := by ring
    rw [hsub, one_mul]
    have hexp_lt : Real.exp δ < Real.exp ((K : ℝ) * δ) :=
      Real.exp_lt_exp.mpr (by nlinarith)
    have hd1 : 0 < 1 + Real.exp δ := by positivity
    exact inv_strictAnti₀ hd1 (by linarith)

/-- Smooth logistic-gain cascade stage `x ↦ (1 + exp(-(4 * g * (x - 1 / 2))))⁻¹` with fixed
point `1 / 2` and exact derivative `g` at `1 / 2`. -/
noncomputable def cascadeGainStep (g x : ℝ) : ℝ :=
  (1 + Real.exp (-(4 * g * (x - 1 / 2))))⁻¹

theorem cascadeGainStep_fixed_half (g : ℝ) : cascadeGainStep g (1 / 2) = 1 / 2 := by
  unfold cascadeGainStep
  norm_num

theorem cascadeGainStep_hasDerivAt_half (g : ℝ) :
    HasDerivAt (cascadeGainStep g) g (1 / 2) := by
  unfold cascadeGainStep
  have h1 : HasDerivAt (fun x : ℝ => -(4 * g * (x - 1 / 2))) (-(4 * g * 1)) (1 / 2) :=
    (((hasDerivAt_id (1 / 2 : ℝ)).sub_const (1 / 2)).const_mul (4 * g)).neg
  have h2 := h1.exp.const_add 1
  have hne : 1 + Real.exp (-(4 * g * (1 / 2 - 1 / 2))) ≠ 0 := by positivity
  have h3 := h2.inv hne
  have hval : -(Real.exp (-(4 * g * (1 / 2 - 1 / 2))) * -(4 * g * 1)) /
      (1 + Real.exp (-(4 * g * (1 / 2 - 1 / 2)))) ^ 2 = g := by
    norm_num
  rw [hval] at h3
  exact h3

/-- **Redundancy Cliff Paradox — Half B3 (Exponential `g ^ L` Cascade-Depth Cliff Slope):**
Iterating `L` logistic-gain cascade stages (`cascadeGainStep g`) fixes `1 / 2` and multiplies the
critical cliff slope **EXPONENTIALLY in cascade depth `L`**:
`HasDerivAt ((cascadeGainStep g)^[L]) (g ^ L) (1 / 2)`! -/
theorem cascaded_depth_exponential_cliff_slope (g : ℝ) :
    ∀ L : ℕ,
      ((cascadeGainStep g)^[L]) (1 / 2) = 1 / 2 ∧
      HasDerivAt ((cascadeGainStep g)^[L]) (g ^ L) (1 / 2)
  | 0 => ⟨rfl, by simpa using hasDerivAt_id (1 / 2 : ℝ)⟩
  | L + 1 => by
    obtain ⟨hfix, hder⟩ := cascaded_depth_exponential_cliff_slope g L
    refine ⟨?_, ?_⟩
    · rw [Function.iterate_succ_apply', hfix, cascadeGainStep_fixed_half]
    · rw [Function.iterate_succ']
      have hstep : HasDerivAt (cascadeGainStep g) g (((cascadeGainStep g)^[L]) (1 / 2)) := by
        rw [hfix]
        exact cascadeGainStep_hasDerivAt_half g
      have hcomp := HasDerivAt.comp (1 / 2 : ℝ) hstep hder
      rwa [← pow_succ'] at hcomp

end RedundancyCliffParadox

/-! ## Section 3: Early-Warning Lower-Layer Monitoring Theorem & Non-Vacuity -/

section EarlyWarningMonitoring

/-- **Early-Warning Lower-Layer Monitoring Theorem (`T_cap^{(1)} < T_cap^{(L)} < T_fail^{(L)}`):**
For ANY `0 < bStar < b_cap < 1` and ANY nontrivial filtering cascade `ρ : Fin n → ℝ` (`n ≥ 1`,
`0 < ρ i < 1`):
1. Strict 3-horizon ordering: `T_cap^{(1)} < T_cap^{(L)} < T_fail^{(L)}`;
2. Exact positive early-warning lead time of lower-layer head sharpness `b₁(T)` over aggregate
   output sharpness `b_L(T)`:
   `T_cap^{(L)} - T_cap^{(1)} = ((1 - b_cap) / b_cap) * exp(β Δ) * ((∏ i, (ρ i)⁻¹) - 1) > 0`;
3. Total lower-layer lead time before aggregate hard collapse strictly exceeds the output-only
   warning window `T_fail^{(L)} - T_cap^{(L)}`! -/
theorem early_warning_lower_layer_monitoring_order {n : ℕ} (hn : 1 ≤ n)
    {β Δ bStar b_cap : ℝ} {ρ : Fin n → ℝ}
    (hbStar : 0 < bStar) (hlt : bStar < b_cap) (hbCap : b_cap < 1)
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hρ1 : ∀ i : Fin n, ρ i < 1) :
    let T_cap1 := criticalContextHorizon β Δ b_cap
    let T_capL := cascadedHorizon β Δ ρ b_cap
    let T_failL := cascadedHorizon β Δ ρ bStar
    T_cap1 < T_capL ∧
    T_capL < T_failL ∧
    T_capL - T_cap1 = ((1 - b_cap) / b_cap) * Real.exp (β * Δ) * ((∏ i : Fin n, (ρ i)⁻¹) - 1) ∧
    T_failL - T_capL < T_failL - T_cap1 := by
  intro T_cap1 T_capL T_failL
  obtain ⟨_, _, hinv_gt1⟩ := prod_lt_one_and_inv_gt_one hn hρ0 hρ1
  have hbCap_pos : 0 < b_cap := lt_trans hbStar hlt
  have hinv_pos : 0 < ∏ i : Fin n, (ρ i)⁻¹ := by linarith
  have hlead : T_capL - T_cap1 =
      ((1 - b_cap) / b_cap) * Real.exp (β * Δ) * ((∏ i : Fin n, (ρ i)⁻¹) - 1) := by
    dsimp only [T_cap1, T_capL]
    unfold cascadedHorizon criticalContextHorizon
    ring
  have hlead_pos : 0 < T_capL - T_cap1 := by
    rw [hlead]
    exact mul_pos (mul_pos (div_pos (sub_pos.mpr hbCap) hbCap_pos) (Real.exp_pos _))
      (sub_pos.mpr hinv_gt1)
  have h23 : T_capL < T_failL := by
    dsimp only [T_capL, T_failL]
    unfold cascadedHorizon
    have hfrac : (1 - b_cap) / b_cap < (1 - bStar) / bStar := by
      rw [div_lt_div_iff₀ hbCap_pos hbStar]
      nlinarith
    have hm1 := mul_lt_mul_of_pos_right hfrac (Real.exp_pos (β * Δ))
    have hm2 := mul_lt_mul_of_pos_right hm1 hinv_pos
    linarith
  exact ⟨by linarith, h23, hlead, by linarith⟩

/-- **Pre-Softmax Additive-Logit `K`-Head Early-Warning 3-Horizon Ordering
(`T_cap^{(1)} < T_cap^{(K)} < T_fail^{(K)}`):**
For `K ≥ 2` parallel pre-softmax additive-logit heads (`parallelAdditiveLogitBudget`) with
`0 < β * Δ` and `0 < bStar < b_cap < 1`:
`criticalContextHorizon β Δ b_cap < criticalContextHorizon (K * β) Δ b_cap < criticalContextHorizon (K * β) Δ bStar`
(and at any `T ≥ 1`, `parallelAdditiveLogitBudget K β Δ T < b_cap ↔ criticalContextHorizon (K * β) Δ b_cap < T`)! -/
theorem early_warning_parallel_additive_logit_order {K : ℕ} (hK : 2 ≤ K) {β Δ bStar b_cap : ℝ}
    (hβΔ : 0 < β * Δ) (hbStar : 0 < bStar) (hlt : bStar < b_cap) (hbCap : b_cap < 1) :
    criticalContextHorizon β Δ b_cap < criticalContextHorizon ((K : ℝ) * β) Δ b_cap ∧
    criticalContextHorizon ((K : ℝ) * β) Δ b_cap < criticalContextHorizon ((K : ℝ) * β) Δ bStar ∧
    ∀ T : ℕ, 1 ≤ T →
      (parallelAdditiveLogitBudget K β Δ T < b_cap ↔
        criticalContextHorizon ((K : ℝ) * β) Δ b_cap < (T : ℝ)) := by
  have hbCap_pos : 0 < b_cap := lt_trans hbStar hlt
  have hK_gt1 : (1 : ℝ) < (K : ℝ) := by exact_mod_cast (by omega : 1 < K)
  have h12 : criticalContextHorizon β Δ b_cap < criticalContextHorizon ((K : ℝ) * β) Δ b_cap := by
    unfold criticalContextHorizon
    have hexp_lt : Real.exp (β * Δ) < Real.exp ((K : ℝ) * β * Δ) :=
      Real.exp_lt_exp.mpr (by nlinarith)
    have hfrac_pos : 0 < (1 - b_cap) / b_cap := div_pos (sub_pos.mpr hbCap) hbCap_pos
    have hm := mul_lt_mul_of_pos_left hexp_lt hfrac_pos
    linarith
  have h23 : criticalContextHorizon ((K : ℝ) * β) Δ b_cap <
      criticalContextHorizon ((K : ℝ) * β) Δ bStar :=
    (criticalContextHorizon_strictAnti_threshold hbStar hlt).2
  exact ⟨h12, h23, fun T hT => contextBudget_lt_iff_gt_horizon hT hbCap_pos⟩

/-- **Concrete Integer Early-Warning Witness:**
Whenever the lower-layer lead time exceeds `1` (`1 < T_cap^{(L)} - T_cap^{(1)}`), there EXISTS an
explicit integer context length `T ≥ 2` where:
- Lower-layer head monitor **ALREADY fires** (`contextBudget β Δ T < b_cap`),
- **YET** the cascaded aggregate monitor is **STILL green** (`b_cap < cascadedBudget β Δ ρ T` AND
  `bStar < cascadedBudget β Δ ρ T`)! -/
theorem exists_early_warning_context_length {n : ℕ} (hn : 1 ≤ n)
    {β Δ bStar b_cap : ℝ} {ρ : Fin n → ℝ}
    (hbStar : 0 < bStar) (hlt : bStar < b_cap) (hbCap : b_cap < 1)
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hρ1 : ∀ i : Fin n, ρ i < 1)
    (hlead : 1 < cascadedHorizon β Δ ρ b_cap - criticalContextHorizon β Δ b_cap) :
    ∃ T : ℕ, 2 ≤ T ∧
      contextBudget β Δ T < b_cap ∧
      b_cap < cascadedBudget β Δ ρ T ∧
      bStar < cascadedBudget β Δ ρ T := by
  have hbCap_pos : 0 < b_cap := lt_trans hbStar hlt
  have hTcap1_gt1 : 1 < criticalContextHorizon β Δ b_cap := by
    unfold criticalContextHorizon
    have hpos : 0 < ((1 - b_cap) / b_cap) * Real.exp (β * Δ) :=
      mul_pos (div_pos (sub_pos.mpr hbCap) hbCap_pos) (Real.exp_pos _)
    linarith
  let T : ℕ := Nat.floor (criticalContextHorizon β Δ b_cap) + 1
  have hT_ge2 : 2 ≤ T := by
    dsimp only [T]
    have hfl : 1 ≤ Nat.floor (criticalContextHorizon β Δ b_cap) :=
      Nat.le_floor (by rw [Nat.cast_one]; exact hTcap1_gt1.le)
    omega
  have hT1 : 1 ≤ T := by omega
  have hT_gt : criticalContextHorizon β Δ b_cap < (T : ℝ) := by
    dsimp only [T]; push_cast; exact Nat.lt_floor_add_one _
  have hT_ltL : (T : ℝ) < cascadedHorizon β Δ ρ b_cap := by
    dsimp only [T]; push_cast
    have hfl_le : (Nat.floor (criticalContextHorizon β Δ b_cap) : ℝ) ≤
        criticalContextHorizon β Δ b_cap := Nat.floor_le (by linarith)
    linarith
  have hord := early_warning_lower_layer_monitoring_order hn (β := β) (Δ := Δ) hbStar hlt hbCap hρ0 hρ1
  have hT_lt_fail : (T : ℝ) < cascadedHorizon β Δ ρ bStar := lt_trans hT_ltL hord.2.1
  exact ⟨T, hT_ge2,
    (contextBudget_lt_iff_gt_horizon hT1 hbCap_pos).mpr hT_gt,
    (cascadedBudget_gt_iff_lt_horizon hρ0 hbCap_pos hT1).mpr hT_ltL,
    (cascadedBudget_gt_iff_lt_horizon hρ0 hbStar hT1).mpr hT_lt_fail⟩

/-- **Unified Redundancy Cliff Paradox & Early-Warning Capstone:**
Simultaneously certifies all four laws for any `n ≥ 1` filtering cascade `ρ i ∈ (0, 1)`, arbitrary
head count `K : ℕ`, arbitrary `L`-stage logistic cascade of gain `g : ℝ`, and thresholds
`0 < bStar < b_cap < 1`:
1. Exact multiplicative distractor-capacity expansion `∏ (ρ i)⁻¹`;
2. Strictly positive base silent corridor (`0 < T_fail^{(1)} - T_cap^{(1)}`) strictly widened by
   backup filtering stages (`T_fail^{(1)} < T_fail^{(L)}`);
3. Exact saturation collapse-cliff slopes: `-K / 2` linear residual-margin slope, `-K / 4`
   post-softmax binary PoE slope, and `g ^ L` exponential cascade-depth slope;
4. Strict 3-horizon Early-Warning Lower-Layer Monitoring ordering `T_cap^{(1)} < T_cap^{(L)} < T_fail^{(L)}`! -/
theorem redundancy_cliff_paradox_capstone {n K L : ℕ} (hn : 1 ≤ n)
    {β Δ bStar b_cap g θ : ℝ} {ρ : Fin n → ℝ}
    (hbStar : 0 < bStar) (hlt : bStar < b_cap) (hbCap : b_cap < 1)
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hρ1 : ∀ i : Fin n, ρ i < 1) :
    (cascadedHorizon β Δ ρ bStar - 1 =
      (criticalContextHorizon β Δ bStar - 1) * (∏ i : Fin n, (ρ i)⁻¹)) ∧
    (0 < criticalContextHorizon β Δ bStar - criticalContextHorizon β Δ b_cap ∧
      criticalContextHorizon β Δ bStar - criticalContextHorizon β Δ b_cap <
        cascadedHorizon β Δ ρ bStar - criticalContextHorizon β Δ b_cap) ∧
    HasDerivAt (fun u : ℝ => (K : ℝ) * (2 * (1 + Real.exp (u - θ))⁻¹ - 1)) (-(K : ℝ) / 2) θ ∧
    HasDerivAt (fun u : ℝ => (1 + Real.exp ((K : ℝ) * (u - θ)))⁻¹) (-(K : ℝ) / 4) θ ∧
    HasDerivAt ((cascadeGainStep g)^[L]) (g ^ L) (1 / 2) ∧
    (criticalContextHorizon β Δ b_cap < cascadedHorizon β Δ ρ b_cap ∧
      cascadedHorizon β Δ ρ b_cap < cascadedHorizon β Δ ρ bStar) := by
  have hexp := (cascadedHorizon_multiplicative_expansion β Δ bStar ρ hρ0).1
  have hwid := backup_heads_strictly_widen_silent_corridor hn (β := β) (Δ := Δ) hbStar hlt hbCap hρ0 hρ1
  have hpar := parallel_margin_saturation_slope_exact K θ
  have hpoe := (poe_cliff_saturation_slope_and_plunge K θ).1
  have hcas := (cascaded_depth_exponential_cliff_slope g L).2
  have hew := early_warning_lower_layer_monitoring_order hn (β := β) (Δ := Δ) hbStar hlt hbCap hρ0 hρ1
  exact ⟨hexp, ⟨hwid.1, hwid.2.2⟩, hpar, hpoe, hcas, hew.1, hew.2.1⟩

/-- **Pure `NO DATA` Non-Vacuity Witness for `CascadedMultiHeadResilience`:**
Explicitly inhabits `n = 2`, uniform filtering `ρ = 1/2` (`∏ ρ_i⁻¹ = 4`), `bStar = 1/2`,
`b_cap = 3/4`, `β = 2`, `Δ = 1`, exhibiting an integer context length `T ≥ 2` where the lower head
has ALREADY tripped (`contextBudget < 3/4`) while the 2-stage cascade remains green (`3/4 < cascadedBudget`)! -/
theorem cascaded_resilience_nonvacuous_witness :
    ∃ (T : ℕ), 2 ≤ T ∧
      contextBudget 2 1 T < (3 / 4 : ℝ) ∧
      (3 / 4 : ℝ) < cascadedBudget 2 1 (fun _ : Fin 2 => (1 / 2 : ℝ)) T ∧
      (1 / 2 : ℝ) < cascadedBudget 2 1 (fun _ : Fin 2 => (1 / 2 : ℝ)) T := by
  have hlead : 1 < cascadedHorizon 2 1 (fun _ : Fin 2 => (1 / 2 : ℝ)) (3 / 4) -
      criticalContextHorizon 2 1 (3 / 4) := by
    have hew := (early_warning_lower_layer_monitoring_order (n := 2) (by omega)
      (β := 2) (Δ := 1) (bStar := 1 / 2) (b_cap := 3 / 4)
      (ρ := fun _ : Fin 2 => (1 / 2 : ℝ))
      (by norm_num) (by norm_num) (by norm_num)
      (fun _ => by norm_num) (fun _ => by norm_num)).2.2.1
    rw [hew]
    have hprod : (∏ _i : Fin 2, ((1 / 2 : ℝ))⁻¹) = 4 := by
      simp only [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
      norm_num
    rw [hprod]
    have hexp_ge : (2 : ℝ) ≤ Real.exp (2 * 1) := by
      have h1 := Real.add_one_le_exp (2 * 1 : ℝ)
      linarith
    have hsimp : (1 - 3 / 4 : ℝ) / (3 / 4) * Real.exp (2 * 1) * (4 - 1) = Real.exp (2 * 1) := by
      ring
    rw [hsimp]
    linarith
  exact exists_early_warning_context_length (n := 2) (by omega)
    (by norm_num) (by norm_num) (by norm_num)
    (fun _ => by norm_num) (fun _ => by norm_num) hlead

end EarlyWarningMonitoring

end SequenceOptim.Foundations.CascadedMultiHeadResilience
