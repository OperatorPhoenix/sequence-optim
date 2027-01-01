import Mathlib
import SequenceOptim.Foundations.AttentionIntrinsicGauge
import SequenceOptim.Foundations.DobrushinHodgeRankCollapse
import AlgebraicInference.Foundations.SoftmaxJacobian
import AlgebraicInference.Foundations.SoftmaxLipschitz
import AlgebraicInference.Foundations.DobrushinContraction
import SequenceOptim.Attention.LongContextAttentionDilution

/-!
# Attention Circuit Composition Algebra: Virtual Heads, Q/K/V-Composition, Dobrushin–Hodge Contraction & Induction-Head Copying

Machine-checked, `0 sorry` general-law formalization of the algebra and geometry of 2-layer
multi-head transformer attention circuits, bridging Elhage et al.'s path-expansion and Q/K/V
composition calculus directly into the `ATLAS` gauge, Hodge-Dobrushin contraction, polytope
coupling, and long-context phase-transition stack (`AttentionIntrinsicGauge`,
`DobrushinHodgeRankCollapse`, `AttentionSoftmaxPolytopeGeometry`, `LongContextAttentionDilution`).

## Prior-Art Positioning (Honest Attribution)
Two-layer residual path expansion, virtual attention heads, Q/K/V composition, and 2-layer
induction heads were introduced and analyzed in Elhage et al. (2021, *A Mathematical Framework for
Transformer Circuits*), Olsson et al. (`arXiv:2209.11895`, *In-Context Learning and Induction
Heads*), Bietti et al. (NeurIPS 2023, `arXiv:2306.00802`), Nichani, Damian & Lee (ICML 2024,
`arXiv:2402.14735`), and Sanford, Hsu & Telgarsky (`arXiv:2402.09268`, `arXiv:2408.14332`).
This module contributes a pure `NO DATA`, `0 sorry` Lean 4 formalization unifying:
(1) exact zero-residual 2-layer path expansion with head-wise `GL(d_v)` invariance,
(2) exact Virtual-Head Dobrushin–Hodge Double Contraction
`τ(A₂ A₁) ≤ tanh(β₂ Ω(L₂) / 4) · tanh(β₁ Ω(L₁) / 4)` and value-diameter contraction,
(3) exact 4-term Q/K/V-composition bilinear expansion with term-wise `GL(d_k)` and `GL(d_v)` gauge
invariance plus orthogonal-subspace pure K-composition reduction, and
(4) exact 2-layer 1-shot bigram induction-head copying certificate wired directly to
`LongContextAttentionDilution`'s `c Δ > 1` supercritical phase transition and
`AlgebraicInference.Foundations.DobrushinContraction.prob_diff_norm_le_tvDist_mul_diam`.

## Theorem Roster
1. **Exact Zero-Residual 2-Layer Path-Expansion Identity & `GL(d_v)` OV Gauge Invariance:**
   - `attnLayerOut`, `virtualHeadPattern`, `virtualHeadOV`, `ovCircuit`
   - `twoLayer_path_expansion_exact`, `twoLayer_path_residual_zero`: exact 4-term decomposition
     `X₂ = X₀ + ∑_h A₁ h X₀ OV₁ h + ∑_k A₂ k X₀ OV₂ k + ∑_k ∑_h (A₂ k A₁ h) X₀ (OV₁ h OV₂ k)`.
   - `virtualHead_isRowStochastic`: product of row-stochastic attention patterns is row-stochastic.
   - `ov_gl_gauge_invariant`, `twoLayer_path_ov_gl_gauge_invariant`: exact invariance of every
     direct, single-layer, and virtual-head OV term under head-wise `GL(d_v)` gauges.
2. **Virtual-Head Dobrushin–Hodge Double Contraction:**
   - `dobrushin_eq_dobrushinCoeff`, `rowSoftmaxTemp_isRowStochastic`
   - `virtualHead_dobrushin_le_mul`, `virtualHead_dobrushin_hodge_contraction`,
     `virtualHead_dobrushinCoeff_hodge_contraction`:
     `τ(A₂ A₁) ≤ τ(A₂) τ(A₁) ≤ tanh(β₂ Ω(L₂) / 4) · tanh(β₁ Ω(L₁) / 4)`.
   - `virtualHead_diam_hodge_contraction`: token convex-hull diameter contracts by the product of
     both layers' Hodge-oscillation bounds in any real normed space `E`.
   - `virtualHead_rankOne_of_left_flat`, `virtualHead_rankOne_of_right_flat`: if either layer has
     vanishing 4-cycle Hodge oscillation `Ω(L) = 0`, the virtual head collapses identically to rank 1.
3. **Exact Q/K/V-Composition Bilinear Decomposition & `GL(d_k)` / `GL(d_v)` Gauge Invariance:**
   - `qkLogits`, `qkLogits_eq_bilinear`, `qk_composition_four_term_exact`,
     `qk_composition_head_expansion`: exact Direct + Q-Comp + K-Comp + QK-Comp expansion.
   - `qk_composition_gl_dk_gauge_invariant`, `qk_composition_gl_dv_gauge_invariant`: exact
     invariance of all four Q/K-composition terms under Layer-2 `GL(d_k)` and Layer-1 `GL(d_v)` gauges.
   - `qk_composition_pure_k_comp_of_annihilated_q`: orthogonal-subspace annihilation (`OV₁ h W_Q = 0`)
     kills Q-Comp and QK-Comp identically, isolating pure K-composition.
4. **Exact 2-Layer Induction-Head Copying Certificate (`LongContextAttentionDilution` Bridge):**
   - `prevShift`, `prevShiftMatrix`, `prevShift_zero`, `prevShift_succ`, `prevShift_eq_matApply`
   - `inductionLogit`, `inductionLogit_succ_eq_inner`, `inductionLogit_succ_self_eq_norm_sq`
   - `induction_head_mass_ge`: exact 1-shot bigram attention lower bound
     `needleMassBound N β Δ ≤ A₂(T, p + 1)`.
   - `tvDist_probVec_single`, `probVec_sub_target_norm_le`, `induction_head_output_error_le`,
     `induction_head_output_error_le_needleBound`: exact copied-token value error ceiling
     `‖out_T - V_{p+1}‖ ≤ (1 - A₂(T, p+1)) · D ≤ (1 - needleMassBound N β Δ) · D`.
   - `induction_head_log_scaling_exact_copy`: under `β(N) = c log N` with `c Δ > 1`, worst-case
     induction mass `→ 1` and worst-case copying error `→ 0` as `N → ∞`.
   - `induction_head_unit_margin_certificate`: concrete non-vacuous unit-embedding realization
     discharging the margin hypothesis automatically for matched bigrams with bounded distractor
     inner product `≤ 1 - Δ`.

Extent: pure `NO DATA` / `law` (arbitrary finite index/head types, arbitrary real normed and
inner-product spaces, symbolic temperatures `β`, margins `Δ`, and diameters `D`; zero stored
weights or empirical fixtures).
-/

namespace SequenceOptim.Foundations.AttentionCircuitCompositionAlgebra
open SequenceOptim.Foundations SequenceOptim.Attention

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Matrix Filter Topology
open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Foundations.DobrushinHodgeRankCollapse
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open SequenceOptim.Attention.LongContextAttentionDilution
open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open SequenceOptim.Foundations.TropicalUniformBallConvergence

/-! ## 1. Exact Zero-Residual 2-Layer Path-Expansion Identity & `GL(d_v)` Gauge Invariance -/

section PathExpansion

variable {N d H₁ H₂ : Type*} [Fintype N] [Fintype d] [Fintype H₁] [Fintype H₂]

/-- Residual multi-head attention layer output:
`X' = X + ∑_h A_h X OV_h` (with token rows `N` and model dimension `d`). -/
def attnLayerOut (A : H₁ → Matrix N N ℝ) (OV : H₁ → Matrix d d ℝ)
    (X : Matrix N d ℝ) : Matrix N d ℝ :=
  X + ∑ h : H₁, A h * X * OV h

/-- Virtual attention pattern formed by composing Layer-2 head `A₂` after Layer-1 head `A₁`. -/
def virtualHeadPattern (A₂ A₁ : Matrix N N ℝ) : Matrix N N ℝ :=
  A₂ * A₁

/-- Virtual OV circuit formed by composing Layer-1 `OV₁` then Layer-2 `OV₂` (acting on row vectors). -/
def virtualHeadOV (OV₁ OV₂ : Matrix d d ℝ) : Matrix d d ℝ :=
  OV₁ * OV₂

/-- Factored head OV circuit `W_V * W_O` through value-head dimension `dv`. -/
def ovCircuit {dv : Type*} [Fintype dv] (W_V : Matrix d dv ℝ) (W_O : Matrix dv d ℝ) :
    Matrix d d ℝ :=
  W_V * W_O

/-- **Exact Zero-Residual 2-Layer Path-Expansion Identity (Elhage et al. 2021):**
Composing two multi-head residual attention layers decomposes identically into:
Direct path + Layer-1 direct heads + Layer-2 direct heads + Virtual Attention Heads
`(A₂ k * A₁ h) * X₀ * (OV₁ h * OV₂ k)`. -/
theorem twoLayer_path_expansion_exact
    (A₁ : H₁ → Matrix N N ℝ) (OV₁ : H₁ → Matrix d d ℝ)
    (A₂ : H₂ → Matrix N N ℝ) (OV₂ : H₂ → Matrix d d ℝ)
    (X₀ : Matrix N d ℝ) :
    attnLayerOut A₂ OV₂ (attnLayerOut A₁ OV₁ X₀) =
      X₀ +
        (∑ h : H₁, A₁ h * X₀ * OV₁ h) +
        (∑ k : H₂, A₂ k * X₀ * OV₂ k) +
        ∑ k : H₂, ∑ h : H₁,
          virtualHeadPattern (A₂ k) (A₁ h) * X₀ * virtualHeadOV (OV₁ h) (OV₂ k) := by
  unfold attnLayerOut virtualHeadPattern virtualHeadOV
  have hterm : ∀ k : H₂,
      A₂ k * (X₀ + ∑ h : H₁, A₁ h * X₀ * OV₁ h) * OV₂ k =
        A₂ k * X₀ * OV₂ k + ∑ h : H₁, (A₂ k * A₁ h) * X₀ * (OV₁ h * OV₂ k) := by
    intro k
    rw [Matrix.mul_add, Matrix.add_mul, Matrix.mul_sum, Matrix.sum_mul]
    congr 1
    refine Finset.sum_congr rfl fun h _ => ?_
    simp only [Matrix.mul_assoc]
  simp_rw [hterm, Finset.sum_add_distrib, add_assoc]

/-- Zero-residual formulation of the 2-layer path expansion (`residual = 0` identically). -/
theorem twoLayer_path_residual_zero
    (A₁ : H₁ → Matrix N N ℝ) (OV₁ : H₁ → Matrix d d ℝ)
    (A₂ : H₂ → Matrix N N ℝ) (OV₂ : H₂ → Matrix d d ℝ)
    (X₀ : Matrix N d ℝ) :
    attnLayerOut A₂ OV₂ (attnLayerOut A₁ OV₁ X₀) -
      (X₀ +
        (∑ h : H₁, A₁ h * X₀ * OV₁ h) +
        (∑ k : H₂, A₂ k * X₀ * OV₂ k) +
        ∑ k : H₂, ∑ h : H₁,
          virtualHeadPattern (A₂ k) (A₁ h) * X₀ * virtualHeadOV (OV₁ h) (OV₂ k)) = 0 := by
  rw [twoLayer_path_expansion_exact, sub_self]

/-- Every virtual attention pattern composed from row-stochastic heads is row-stochastic. -/
theorem virtualHead_isRowStochastic {A₂ A₁ : Matrix N N ℝ}
    (hA₂ : IsRowStochastic A₂) (hA₁ : IsRowStochastic A₁) :
    IsRowStochastic (virtualHeadPattern A₂ A₁) :=
  AlgebraicInference.Foundations.DobrushinContraction.isRowStochastic_mul hA₂ hA₁

omit [Fintype d] in
/-- **Exact `GL(d_v)` `OV` Gauge Invariance:** replacing `(W_V, W_O)` by `(W_V G, G⁻¹ W_O)` for any
`G * Ginv = 1` leaves `OV = W_V W_O` identically unchanged. -/
theorem ov_gl_gauge_invariant {dv : Type*} [Fintype dv] [DecidableEq dv]
    (W_V : Matrix d dv ℝ) (W_O : Matrix dv d ℝ)
    (G Ginv : Matrix dv dv ℝ) (hG : G * Ginv = 1) :
    ovCircuit (W_V * G) (Ginv * W_O) = ovCircuit W_V W_O := by
  unfold ovCircuit
  rw [Matrix.mul_assoc, ← Matrix.mul_assoc G Ginv W_O, hG, Matrix.one_mul]

/-- Every term of the 2-layer path expansion (Layer-1 heads, Layer-2 heads, and every Virtual Head
`OV₁ h * OV₂ k`) is strictly invariant under independent per-head `GL(d_v)` gauge transformations. -/
theorem twoLayer_path_ov_gl_gauge_invariant {dv₁ dv₂ : Type*}
    [Fintype dv₁] [DecidableEq dv₁] [Fintype dv₂] [DecidableEq dv₂]
    (A₁ : H₁ → Matrix N N ℝ) (W_V₁ : H₁ → Matrix d dv₁ ℝ) (W_O₁ : H₁ → Matrix dv₁ d ℝ)
    (G₁ Ginv₁ : H₁ → Matrix dv₁ dv₁ ℝ) (hG₁ : ∀ h, G₁ h * Ginv₁ h = 1)
    (A₂ : H₂ → Matrix N N ℝ) (W_V₂ : H₂ → Matrix d dv₂ ℝ) (W_O₂ : H₂ → Matrix dv₂ d ℝ)
    (G₂ Ginv₂ : H₂ → Matrix dv₂ dv₂ ℝ) (hG₂ : ∀ k, G₂ k * Ginv₂ k = 1)
    (X₀ : Matrix N d ℝ) :
    attnLayerOut A₂ (fun k => ovCircuit (W_V₂ k * G₂ k) (Ginv₂ k * W_O₂ k))
      (attnLayerOut A₁ (fun h => ovCircuit (W_V₁ h * G₁ h) (Ginv₁ h * W_O₁ h)) X₀) =
      attnLayerOut A₂ (fun k => ovCircuit (W_V₂ k) (W_O₂ k))
        (attnLayerOut A₁ (fun h => ovCircuit (W_V₁ h) (W_O₁ h)) X₀) := by
  have h1 : (fun h => ovCircuit (W_V₁ h * G₁ h) (Ginv₁ h * W_O₁ h)) =
      (fun h => ovCircuit (W_V₁ h) (W_O₁ h)) := by
    funext h
    exact ov_gl_gauge_invariant (W_V₁ h) (W_O₁ h) (G₁ h) (Ginv₁ h) (hG₁ h)
  have h2 : (fun k => ovCircuit (W_V₂ k * G₂ k) (Ginv₂ k * W_O₂ k)) =
      (fun k => ovCircuit (W_V₂ k) (W_O₂ k)) := by
    funext k
    exact ov_gl_gauge_invariant (W_V₂ k) (W_O₂ k) (G₂ k) (Ginv₂ k) (hG₂ k)
  rw [h1, h2]

end PathExpansion

/-! ## 2. Virtual-Head Dobrushin–Hodge Double Contraction -/

section VirtualHeadContraction

variable {N : Type*} [Fintype N] [Nonempty N]

/-- Exact definitional bridge unifying `AlgebraicInference.Foundations.DobrushinContraction.dobrushin` and
`SequenceOptim.Foundations.DobrushinHodgeRankCollapse.dobrushinCoeff`. -/
theorem dobrushin_eq_dobrushinCoeff (A : Matrix N N ℝ) :
    AlgebraicInference.Foundations.DobrushinContraction.dobrushin A =
      SequenceOptim.Foundations.DobrushinHodgeRankCollapse.dobrushinCoeff A := by
  apply le_antisymm
  · rw [AlgebraicInference.Foundations.DobrushinContraction.dobrushin_le_iff]
    intro i₁ i₂
    exact SequenceOptim.Foundations.DobrushinHodgeRankCollapse.tvDist_le_dobrushinCoeff A i₁ i₂
  · rw [SequenceOptim.Foundations.DobrushinHodgeRankCollapse.dobrushinCoeff_le_iff]
    intro i₁ i₂
    exact AlgebraicInference.Foundations.DobrushinContraction.tvDist_le_dobrushin A i₁ i₂

/-- Every temperature-scaled softmax matrix `rowSoftmaxTemp β L` is row-stochastic. -/
theorem rowSoftmaxTemp_isRowStochastic (β : ℝ) (L : Matrix N N ℝ) :
    AlgebraicInference.Foundations.DobrushinContraction.IsRowStochastic
      (SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling.rowSoftmaxTemp β L) := by
  refine ⟨fun i j => le_of_lt ?_, fun i => ?_⟩
  · exact AttentionIntrinsicGauge.rowSoftmax_pos (fun a b => β * L a b) i j
  · exact AttentionIntrinsicGauge.rowSoftmax_sum_one (fun a b => β * L a b) i

/-- Submultiplicativity of the Dobrushin ergodicity coefficient on any virtual attention head
formed by two softmax attention layers. -/
theorem virtualHead_dobrushin_le_mul (β₁ β₂ : ℝ) (L₁ L₂ : Matrix N N ℝ) :
    AlgebraicInference.Foundations.DobrushinContraction.dobrushin
        (virtualHeadPattern (rowSoftmaxTemp β₂ L₂) (rowSoftmaxTemp β₁ L₁)) ≤
      AlgebraicInference.Foundations.DobrushinContraction.dobrushin (rowSoftmaxTemp β₂ L₂) *
        AlgebraicInference.Foundations.DobrushinContraction.dobrushin (rowSoftmaxTemp β₁ L₁) :=
  AlgebraicInference.Foundations.DobrushinContraction.dobrushin_mul_le
    (rowSoftmaxTemp_isRowStochastic β₂ L₂) (rowSoftmaxTemp β₁ L₁)

/-- **MAIN THEOREM — Virtual-Head Dobrushin–Hodge Double Contraction:**
For any Layer-1 and Layer-2 inverse temperatures `β₁, β₂ ≥ 0` and logit matrices `L₁, L₂`,
the composed virtual attention head `A₂ * A₁` satisfies
`τ(A₂ * A₁) ≤ τ(A₂) * τ(A₁) ≤ tanh(β₂ Ω(L₂) / 4) * tanh(β₁ Ω(L₁) / 4)`,
so virtual-head token diversity contracts quadratically in the two layers' `GL(d_k)`-invariant
4-cycle Hodge oscillations. -/
theorem virtualHead_dobrushin_hodge_contraction {β₁ β₂ : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₂ : 0 ≤ β₂)
    (L₁ L₂ : Matrix N N ℝ) :
    AlgebraicInference.Foundations.DobrushinContraction.dobrushin
        (virtualHeadPattern (rowSoftmaxTemp β₂ L₂) (rowSoftmaxTemp β₁ L₁)) ≤
      Real.tanh (β₂ * hodgeOscillation L₂ / 4) *
        Real.tanh (β₁ * hodgeOscillation L₁ / 4) := by
  have hmul := virtualHead_dobrushin_le_mul β₁ β₂ L₁ L₂
  have h1 : AlgebraicInference.Foundations.DobrushinContraction.dobrushin (rowSoftmaxTemp β₁ L₁) ≤
      Real.tanh (β₁ * hodgeOscillation L₁ / 4) := by
    rw [dobrushin_eq_dobrushinCoeff]
    exact (dobrushin_rowSoftmaxTemp_le_tanh_hodge β₁ hβ₁ L₁).1
  have h2 : AlgebraicInference.Foundations.DobrushinContraction.dobrushin (rowSoftmaxTemp β₂ L₂) ≤
      Real.tanh (β₂ * hodgeOscillation L₂ / 4) := by
    rw [dobrushin_eq_dobrushinCoeff]
    exact (dobrushin_rowSoftmaxTemp_le_tanh_hodge β₂ hβ₂ L₂).1
  have h1_nn : 0 ≤ AlgebraicInference.Foundations.DobrushinContraction.dobrushin (rowSoftmaxTemp β₁ L₁) :=
    AlgebraicInference.Foundations.DobrushinContraction.dobrushin_nonneg _
  have h2_nn : 0 ≤ Real.tanh (β₂ * hodgeOscillation L₂ / 4) :=
    le_trans (AlgebraicInference.Foundations.DobrushinContraction.dobrushin_nonneg _) h2
  exact le_trans hmul (mul_le_mul h2 h1 h1_nn h2_nn)

/-- Equivalent `SequenceOptim.Foundations.DobrushinHodgeRankCollapse.dobrushinCoeff` phrasing of the virtual-head double
contraction. -/
theorem virtualHead_dobrushinCoeff_hodge_contraction {β₁ β₂ : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₂ : 0 ≤ β₂)
    (L₁ L₂ : Matrix N N ℝ) :
    SequenceOptim.Foundations.DobrushinHodgeRankCollapse.dobrushinCoeff
        (virtualHeadPattern (rowSoftmaxTemp β₂ L₂) (rowSoftmaxTemp β₁ L₁)) ≤
      Real.tanh (β₂ * hodgeOscillation L₂ / 4) *
        Real.tanh (β₁ * hodgeOscillation L₁ / 4) := by
  rw [← dobrushin_eq_dobrushinCoeff]
  exact virtualHead_dobrushin_hodge_contraction hβ₁ hβ₂ L₁ L₂

/-- **Virtual-Head Value-Diameter Hodge Contraction:** in ANY real normed space `E`, a virtual
head `A₂ * A₁` contracts the convex-hull diameter of token values `V : N → E` by at least
`tanh(β₂ Ω(L₂) / 4) * tanh(β₁ Ω(L₁) / 4)`. -/
theorem virtualHead_diam_hodge_contraction {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {β₁ β₂ : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₂ : 0 ≤ β₂) (L₁ L₂ : Matrix N N ℝ) (V : N → E) :
    AlgebraicInference.Foundations.DobrushinContraction.vecDiam
        (matApply (virtualHeadPattern (rowSoftmaxTemp β₂ L₂) (rowSoftmaxTemp β₁ L₁)) V) ≤
      Real.tanh (β₂ * hodgeOscillation L₂ / 4) *
        Real.tanh (β₁ * hodgeOscillation L₁ / 4) *
        AlgebraicInference.Foundations.DobrushinContraction.vecDiam V := by
  have hstoch : IsRowStochastic (virtualHeadPattern (rowSoftmaxTemp β₂ L₂) (rowSoftmaxTemp β₁ L₁)) :=
    virtualHead_isRowStochastic (rowSoftmaxTemp_isRowStochastic β₂ L₂)
      (rowSoftmaxTemp_isRowStochastic β₁ L₁)
  have hdiam := AlgebraicInference.Foundations.DobrushinContraction.dobrushin_diam_contraction hstoch V
  exact le_trans hdiam
    (mul_le_mul_of_nonneg_right (virtualHead_dobrushin_hodge_contraction hβ₁ hβ₂ L₁ L₂)
      (AlgebraicInference.Foundations.DobrushinContraction.vecDiam_nonneg V))

/-- If Layer-1 has zero 4-cycle Hodge oscillation (`Ω(L₁) = 0`), then every virtual head `A₂ * A₁`
collapses identically to rank 1 (`∀ i i' j, (A₂ * A₁) i j = (A₂ * A₁) i' j`). -/
theorem virtualHead_rankOne_of_layer1_flat {β₁ β₂ : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₂ : 0 ≤ β₂)
    {L₁ : Matrix N N ℝ} (L₂ : Matrix N N ℝ) (hflat : hodgeOscillation L₁ = 0) :
    ∀ i i' j : N,
      virtualHeadPattern (rowSoftmaxTemp β₂ L₂) (rowSoftmaxTemp β₁ L₁) i j =
        virtualHeadPattern (rowSoftmaxTemp β₂ L₂) (rowSoftmaxTemp β₁ L₁) i' j := by
  rw [← AlgebraicInference.Foundations.DobrushinContraction.dobrushin_eq_zero_iff]
  apply le_antisymm _ (AlgebraicInference.Foundations.DobrushinContraction.dobrushin_nonneg _)
  have h := virtualHead_dobrushin_hodge_contraction hβ₁ hβ₂ L₁ L₂
  rw [hflat, mul_zero, zero_div, Real.tanh_zero, mul_zero] at h
  exact h

/-- If Layer-2 has zero 4-cycle Hodge oscillation (`Ω(L₂) = 0`), then every virtual head `A₂ * A₁`
collapses identically to rank 1. -/
theorem virtualHead_rankOne_of_layer2_flat {β₁ β₂ : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₂ : 0 ≤ β₂)
    (L₁ : Matrix N N ℝ) {L₂ : Matrix N N ℝ} (hflat : hodgeOscillation L₂ = 0) :
    ∀ i i' j : N,
      virtualHeadPattern (rowSoftmaxTemp β₂ L₂) (rowSoftmaxTemp β₁ L₁) i j =
        virtualHeadPattern (rowSoftmaxTemp β₂ L₂) (rowSoftmaxTemp β₁ L₁) i' j := by
  rw [← AlgebraicInference.Foundations.DobrushinContraction.dobrushin_eq_zero_iff]
  apply le_antisymm _ (AlgebraicInference.Foundations.DobrushinContraction.dobrushin_nonneg _)
  have h := virtualHead_dobrushin_hodge_contraction hβ₁ hβ₂ L₁ L₂
  rw [hflat, mul_zero, zero_div, Real.tanh_zero, zero_mul] at h
  exact h

end VirtualHeadContraction

/-! ## 3. Exact Q/K/V-Composition Bilinear Decomposition & `GL(d_k)` / `GL(d_v)` Gauge Invariance -/

section QKComposition

variable {N d dk H₁ : Type*} [Fintype N] [Fintype d] [Fintype dk] [Fintype H₁]

/-- Attention pre-softmax QK logit matrix `(X W_Q) (X W_K)ᵀ`. -/
def qkLogits (X : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ) : Matrix N N ℝ :=
  (X * W_Q) * (X * W_K)ᵀ

omit [Fintype N] in
/-- Bilinear form identity `qkLogits X W_Q W_K = X * (W_Q * W_Kᵀ) * Xᵀ`. -/
theorem qkLogits_eq_bilinear (X : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ) :
    qkLogits X W_Q W_K = X * (W_Q * W_Kᵀ) * Xᵀ := by
  unfold qkLogits
  rw [Matrix.transpose_mul]
  simp only [Matrix.mul_assoc]

/-- Direct (residual-skip) QK logit contribution. -/
def qkDirect (X₀ : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ) : Matrix N N ℝ :=
  (X₀ * W_Q) * (X₀ * W_K)ᵀ

/-- Q-Composition logit contribution `(ΔX W_Q)(X₀ W_K)ᵀ`. -/
def qkQComp (X₀ ΔX : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ) : Matrix N N ℝ :=
  (ΔX * W_Q) * (X₀ * W_K)ᵀ

/-- K-Composition logit contribution `(X₀ W_Q)(ΔX W_K)ᵀ`. -/
def qkKComp (X₀ ΔX : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ) : Matrix N N ℝ :=
  (X₀ * W_Q) * (ΔX * W_K)ᵀ

/-- Joint QK-Composition logit contribution `(ΔX W_Q)(ΔX W_K)ᵀ`. -/
def qkQKComp (ΔX : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ) : Matrix N N ℝ :=
  (ΔX * W_Q) * (ΔX * W_K)ᵀ

omit [Fintype N] in
/-- **Exact 4-Term Q/K-Composition Decomposition:**
For any residual update `X₁ = X₀ + ΔX`, Layer-2 attention logits decompose with zero residual into
`Direct + Q-Composition + K-Composition + QK-Composition`. -/
theorem qk_composition_four_term_exact (X₀ ΔX : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ) :
    qkLogits (X₀ + ΔX) W_Q W_K =
      qkDirect X₀ W_Q W_K + qkQComp X₀ ΔX W_Q W_K +
        qkKComp X₀ ΔX W_Q W_K + qkQKComp ΔX W_Q W_K := by
  unfold qkLogits qkDirect qkQComp qkKComp qkQKComp
  simp only [Matrix.add_mul, Matrix.mul_add, Matrix.transpose_add]
  abel

/-- **Exact Multi-Head Bilinear Q/K-Composition Expansion:**
When `ΔX = ∑_h A₁ h X₀ OV₁ h`, the Q-Comp, K-Comp, and QK-Comp terms expand explicitly into
per-head bilinear circuits. -/
theorem qk_composition_head_expansion
    (A₁ : H₁ → Matrix N N ℝ) (OV₁ : H₁ → Matrix d d ℝ)
    (X₀ : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ) :
    let ΔX : Matrix N d ℝ := ∑ h : H₁, A₁ h * X₀ * OV₁ h
    qkQComp X₀ ΔX W_Q W_K =
        ∑ h : H₁, A₁ h * X₀ * (OV₁ h * W_Q * W_Kᵀ) * X₀ᵀ ∧
      qkKComp X₀ ΔX W_Q W_K =
        ∑ h : H₁, X₀ * (W_Q * W_Kᵀ * (OV₁ h)ᵀ) * X₀ᵀ * (A₁ h)ᵀ ∧
      qkQKComp ΔX W_Q W_K =
        ∑ h₁ : H₁, ∑ h₂ : H₁,
          A₁ h₁ * X₀ * (OV₁ h₁ * W_Q * W_Kᵀ * (OV₁ h₂)ᵀ) * X₀ᵀ * (A₁ h₂)ᵀ := by
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · unfold qkQComp
    rw [Matrix.sum_mul, Matrix.sum_mul, Matrix.transpose_mul]
    refine Finset.sum_congr rfl fun h _ => ?_
    simp only [Matrix.mul_assoc]
  · unfold qkKComp
    rw [Matrix.sum_mul, Matrix.transpose_sum, Matrix.mul_sum]
    refine Finset.sum_congr rfl fun h _ => ?_
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  · unfold qkQKComp
    have hK : (∑ h : H₁, A₁ h * X₀ * OV₁ h) * W_K = ∑ h : H₁, A₁ h * X₀ * OV₁ h * W_K :=
      Matrix.sum_mul _ _ _
    rw [Matrix.sum_mul, hK, Matrix.transpose_sum, Matrix.sum_mul]
    refine Finset.sum_congr rfl fun h₁ _ => ?_
    rw [Matrix.mul_sum]
    refine Finset.sum_congr rfl fun h₂ _ => ?_
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]

omit [Fintype N] in
/-- **Term-Wise `GL(d_k)` Gauge Invariance of Q/K-Composition (`AttentionIntrinsicGauge` Bridge):**
Under `(W_Q, W_K) ↦ (W_Q G, W_K (G⁻¹)ᵀ)` with `G * Ginv = 1`, ALL FOUR terms (Direct, Q-Comp,
K-Comp, QK-Comp) and the total Layer-2 logits are individually identically invariant. -/
theorem qk_composition_gl_dk_gauge_invariant [DecidableEq dk]
    (X₀ ΔX : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ)
    (G Ginv : Matrix dk dk ℝ) (hG : G * Ginv = 1) :
    qkDirect X₀ (W_Q * G) (W_K * Ginvᵀ) = qkDirect X₀ W_Q W_K ∧
      qkQComp X₀ ΔX (W_Q * G) (W_K * Ginvᵀ) = qkQComp X₀ ΔX W_Q W_K ∧
      qkKComp X₀ ΔX (W_Q * G) (W_K * Ginvᵀ) = qkKComp X₀ ΔX W_Q W_K ∧
      qkQKComp ΔX (W_Q * G) (W_K * Ginvᵀ) = qkQKComp ΔX W_Q W_K ∧
      qkLogits (X₀ + ΔX) (W_Q * G) (W_K * Ginvᵀ) = qkLogits (X₀ + ΔX) W_Q W_K := by
  have hpair : ∀ U V : Matrix N d ℝ,
      (U * (W_Q * G)) * (V * (W_K * Ginvᵀ))ᵀ = (U * W_Q) * (V * W_K)ᵀ := by
    intro U V
    rw [← Matrix.mul_assoc U W_Q G, ← Matrix.mul_assoc V W_K Ginvᵀ]
    exact AttentionIntrinsicGauge.qkLogits_gl_gauge_invariant (U * W_Q) (V * W_K) G Ginv hG
  exact ⟨hpair X₀ X₀, hpair ΔX X₀, hpair X₀ ΔX, hpair ΔX ΔX, hpair (X₀ + ΔX) (X₀ + ΔX)⟩

/-- **Term-Wise `GL(d_v)` Gauge Invariance of Q/K-Composition:**
Under Layer-1 head-wise `GL(d_v)` gauge transformations `(W_V h, W_O h) ↦ (W_V h G_h, G_h⁻¹ W_O h)`,
the Layer-1 update `ΔX` and every Q/K-composition logit term remain identically invariant. -/
theorem qk_composition_gl_dv_gauge_invariant {dv : Type*} [Fintype dv] [DecidableEq dv]
    (A₁ : H₁ → Matrix N N ℝ) (W_V : H₁ → Matrix d dv ℝ) (W_O : H₁ → Matrix dv d ℝ)
    (G Ginv : H₁ → Matrix dv dv ℝ) (hG : ∀ h, G h * Ginv h = 1)
    (X₀ : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ) :
    let ΔX := ∑ h : H₁, A₁ h * X₀ * ovCircuit (W_V h) (W_O h)
    let ΔX' := ∑ h : H₁, A₁ h * X₀ * ovCircuit (W_V h * G h) (Ginv h * W_O h)
    qkQComp X₀ ΔX' W_Q W_K = qkQComp X₀ ΔX W_Q W_K ∧
      qkKComp X₀ ΔX' W_Q W_K = qkKComp X₀ ΔX W_Q W_K ∧
      qkQKComp ΔX' W_Q W_K = qkQKComp ΔX W_Q W_K ∧
      qkLogits (X₀ + ΔX') W_Q W_K = qkLogits (X₀ + ΔX) W_Q W_K := by
  have hΔ : (∑ h : H₁, A₁ h * X₀ * ovCircuit (W_V h * G h) (Ginv h * W_O h)) =
      ∑ h : H₁, A₁ h * X₀ * ovCircuit (W_V h) (W_O h) := by
    refine Finset.sum_congr rfl fun h _ => ?_
    rw [ov_gl_gauge_invariant (W_V h) (W_O h) (G h) (Ginv h) (hG h)]
  dsimp only
  rw [hΔ]
  exact ⟨rfl, rfl, rfl, rfl⟩

/-- **Orthogonal-Subspace Pure K-Composition Reduction (Induction-Head Mechanism):**
If every Layer-1 head writes into a subspace annihilated by the Layer-2 query matrix
(`∀ h, OV₁ h * W_Q = 0`), then Q-Comp and QK-Comp vanish identically, leaving ONLY
`Direct + K-Comp`. If in addition `X₀ * W_Q * (X₀ * W_K)ᵀ = 0` (direct residual channel orthogonal
to the key readout), Layer-2 logits equal pure K-Composition identically. -/
theorem qk_composition_pure_k_comp_of_annihilated_q
    (A₁ : H₁ → Matrix N N ℝ) (OV₁ : H₁ → Matrix d d ℝ)
    (X₀ : Matrix N d ℝ) (W_Q W_K : Matrix d dk ℝ)
    (hann : ∀ h : H₁, OV₁ h * W_Q = 0) :
    let ΔX : Matrix N d ℝ := ∑ h : H₁, A₁ h * X₀ * OV₁ h
    qkQComp X₀ ΔX W_Q W_K = 0 ∧
      qkQKComp ΔX W_Q W_K = 0 ∧
      qkLogits (X₀ + ΔX) W_Q W_K = qkDirect X₀ W_Q W_K + qkKComp X₀ ΔX W_Q W_K := by
  have hΔQ : (∑ h : H₁, A₁ h * X₀ * OV₁ h) * W_Q = 0 := by
    rw [Matrix.sum_mul]
    refine Finset.sum_eq_zero fun h _ => ?_
    rw [Matrix.mul_assoc, Matrix.mul_assoc, hann h, Matrix.mul_zero, Matrix.mul_zero]
  have hQ0 : qkQComp X₀ (∑ h : H₁, A₁ h * X₀ * OV₁ h) W_Q W_K = 0 := by
    unfold qkQComp
    rw [hΔQ, Matrix.zero_mul]
  have hQK0 : qkQKComp (∑ h : H₁, A₁ h * X₀ * OV₁ h) W_Q W_K = 0 := by
    unfold qkQKComp
    rw [hΔQ, Matrix.zero_mul]
  refine ⟨hQ0, hQK0, ?_⟩
  rw [qk_composition_four_term_exact, hQ0, hQK0, add_zero, add_zero]

end QKComposition

/-! ## 4. Exact 2-Layer Induction-Head Copying Certificate (`LongContextAttentionDilution` Bridge) -/

section InductionHead

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Causal previous-token shift operator (Layer-1 previous-token head output):
position `0` receives `0`, and position `t > 0` receives the embedding at `t - 1`. -/
def prevShift {N : ℕ} (tok : Fin N → E) (t : Fin N) : E :=
  if h : 0 < t.val then tok ⟨t.val - 1, by omega⟩ else 0

/-- Explicit `N × N` subdiagonal shift matrix realizing `prevShift` as a Layer-1 causal attention
pattern (`P_{t, s} = 1` iff `t = s + 1`, else `0`). -/
def prevShiftMatrix (N : ℕ) : Matrix (Fin N) (Fin N) ℝ :=
  fun t s => if t.val = s.val + 1 then 1 else 0

omit [InnerProductSpace ℝ E] in
theorem prevShift_zero {N : ℕ} (hN : 0 < N) (tok : Fin N → E) :
    prevShift tok ⟨0, hN⟩ = 0 := by
  simp [prevShift]

omit [InnerProductSpace ℝ E] in
theorem prevShift_succ {N : ℕ} (tok : Fin N → E) {p : Fin N} (hp : p.val + 1 < N) :
    prevShift tok ⟨p.val + 1, hp⟩ = tok p := by
  have hpos : 0 < p.val + 1 := Nat.succ_pos p.val
  simp [prevShift, hpos]

/-- Matrix-action realization: `prevShift tok = matApply (prevShiftMatrix N) tok` identically. -/
theorem prevShift_eq_matApply {N : ℕ} (tok : Fin N → E) (t : Fin N) :
    prevShift tok t = matApply (prevShiftMatrix N) tok t := by
  unfold prevShift matApply prevShiftMatrix
  split_ifs with hpos
  · let s₀ : Fin N := ⟨t.val - 1, by omega⟩
    have huniq : ∀ s : Fin N, (if t.val = s.val + 1 then (1 : ℝ) else 0) • tok s =
        if s = s₀ then tok s₀ else 0 := by
      intro s
      by_cases hs : s = s₀
      · subst hs
        have heq : t.val = s₀.val + 1 := by simp [s₀]; omega
        simp [heq]
      · have hne : t.val ≠ s.val + 1 := by
          intro h
          apply hs
          ext
          simp [s₀]
          omega
        simp [hs, hne]
    simp_rw [huniq]
    simp [s₀]
  · symm
    refine Finset.sum_eq_zero fun s _ => ?_
    have hne : t.val ≠ s.val + 1 := by omega
    simp [hne]

/-- Layer-2 K-composition induction-head logit: current query `tok t` (Channel 0) matched against
the Layer-1 shifted previous-token key `prevShift tok s` (Channel 1). -/
noncomputable def inductionLogit {N : ℕ} (tok : Fin N → E) (t s : Fin N) : ℝ :=
  inner ℝ (tok t) (prevShift tok s)

theorem inductionLogit_succ_eq_inner {N : ℕ} (tok : Fin N → E) (T : Fin N)
    {p : Fin N} (hp : p.val + 1 < N) :
    inductionLogit tok T ⟨p.val + 1, hp⟩ = inner ℝ (tok T) (tok p) := by
  unfold inductionLogit
  rw [prevShift_succ tok hp]

theorem inductionLogit_succ_self_eq_norm_sq {N : ℕ} (tok : Fin N → E) (T : Fin N)
    {p : Fin N} (hp : p.val + 1 < N) (hmatch : tok p = tok T) :
    inductionLogit tok T ⟨p.val + 1, hp⟩ = ‖tok T‖ ^ 2 := by
  rw [inductionLogit_succ_eq_inner tok T hp, hmatch, real_inner_self_eq_norm_sq]

/-- **Exact 1-Shot Bigram Induction-Head Attention Mass Lower Bound (`LongContextAttentionDilution`
Bridge):** If the target successor `s* = p + 1` beats every competing key `j ≠ s*` in Layer-2
K-composition logit by at least `Δ`, then for every inverse temperature `β ≥ 0`,
`1 / (1 + (N - 1) exp(-β Δ)) ≤ A₂(T, s*)`. -/
theorem induction_head_mass_ge {N : ℕ} (hN : 1 ≤ N) {β Δ : ℝ} (hβ : 0 ≤ β)
    (tok : Fin N → E) (T s : Fin N)
    (hgap : ∀ j : Fin N, j ≠ s → Δ ≤ inductionLogit tok T s - inductionLogit tok T j) :
    needleMassBound N β Δ ≤
      AlgebraicInference.Foundations.LogSumExpAndMass.softmax β (inductionLogit tok T) s := by
  haveI : Nonempty (Fin N) := Fin.pos_iff_nonempty.mp (by omega)
  have h := LongContextAttentionDilution.needle_mass_ge hβ (inductionLogit tok T) s hgap
  simpa [Fintype.card_fin] using h

/-- Exact total-variation distance between a probability vector `p` and the point mass `δ_s` is
`1 - p s`. -/
theorem tvDist_probVec_single {ι : Type*} [Fintype ι] [DecidableEq ι]
    {p : ι → ℝ} (hp : IsProbVec p) (s : ι) :
    AlgebraicInference.Foundations.DobrushinContraction.tvDist p (Pi.single s (1 : ℝ) : ι → ℝ) = 1 - p s := by
  unfold AlgebraicInference.Foundations.DobrushinContraction.tvDist
  have hsplit : ∑ j : ι, |p j - (Pi.single s (1 : ℝ) : ι → ℝ) j| =
      |p s - 1| + ∑ j ∈ Finset.univ.erase s, |p j - 0| := by
    rw [← Finset.add_sum_erase Finset.univ (fun j => |p j - (Pi.single s (1 : ℝ) : ι → ℝ) j|)
      (Finset.mem_univ s)]
    congr 1
    · simp [Pi.single_eq_same]
    · refine Finset.sum_congr rfl fun j hj => ?_
      rw [Pi.single_eq_of_ne (Finset.mem_erase.mp hj).1]
  have hps_le : p s ≤ 1 := by
    rw [← hp.2]
    exact Finset.single_le_sum (fun j _ => hp.1 j) (Finset.mem_univ s)
  have hrest : ∑ j ∈ Finset.univ.erase s, |p j - 0| = 1 - p s := by
    have h1 : ∑ j ∈ Finset.univ.erase s, |p j - 0| = ∑ j ∈ Finset.univ.erase s, p j := by
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [sub_zero, abs_of_nonneg (hp.1 j)]
    have h2 : p s + ∑ j ∈ Finset.univ.erase s, p j = 1 := by
      rw [Finset.add_sum_erase Finset.univ p (Finset.mem_univ s), hp.2]
    linarith
  rw [hsplit, hrest, abs_of_nonpos (by linarith)]
  ring

/-- **Exact Copied-Value Error Ceiling (`AttentionSoftmaxPolytopeGeometry` Coupling Bridge):**
In ANY real normed space `F`, for ANY probability vector `p` and value family `V : ι → F` of
pairwise diameter `≤ D`, `‖(∑_j p_j • V_j) - V_s‖ ≤ (1 - p_s) * D`. -/
theorem probVec_sub_target_norm_le {ι : Type*} [Fintype ι] [DecidableEq ι]
    {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    {p : ι → ℝ} (hp : IsProbVec p) (V : ι → F) {D : ℝ} (hD : ∀ j k : ι, ‖V j - V k‖ ≤ D) (s : ι) :
    ‖(∑ j : ι, p j • V j) - V s‖ ≤ (1 - p s) * D := by
  let q : ι → ℝ := Pi.single s (1 : ℝ)
  have hq_sum : ∑ j : ι, q j = 1 := by simp [q]
  have hq_val : ∑ j : ι, q j • V j = V s := by
    simp [q]
  rw [← hq_val, ← tvDist_probVec_single hp s]
  exact AlgebraicInference.Foundations.DobrushinContraction.prob_diff_norm_le_tvDist_mul_diam hp.2 hq_sum V hD

/-- **Exact 2-Layer Induction-Head Copying Output Error Bound:**
In ANY real normed space `F`, the Layer-2 induction-head output `out_T = ∑_j A₂(T, j) • V_j`
copies the target successor value `V_s` within `(1 - A₂(T, s)) * D ≤ (1 - needleMassBound N β Δ) * D`. -/
theorem induction_head_output_error_le {N : ℕ} (hN : 1 ≤ N)
    {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    {β Δ : ℝ} (hβ : 0 ≤ β) (tok : Fin N → E) (T s : Fin N)
    (hgap : ∀ j : Fin N, j ≠ s → Δ ≤ inductionLogit tok T s - inductionLogit tok T j)
    (V : Fin N → F) {D : ℝ} (hD : ∀ j k : Fin N, ‖V j - V k‖ ≤ D) :
    let p := AlgebraicInference.Foundations.LogSumExpAndMass.softmax β (inductionLogit tok T)
    ‖(∑ j : Fin N, p j • V j) - V s‖ ≤ (1 - p s) * D ∧
      (1 - p s) * D ≤ (1 - needleMassBound N β Δ) * D := by
  haveI : Nonempty (Fin N) := Fin.pos_iff_nonempty.mp (by omega)
  have hp : IsProbVec (AlgebraicInference.Foundations.LogSumExpAndMass.softmax β (inductionLogit tok T)) :=
    ⟨fun j => (AlgebraicInference.Foundations.LogSumExpAndMass.softmax_pos β (inductionLogit tok T) j).le,
      AlgebraicInference.Foundations.LogSumExpAndMass.softmax_sum_one β (inductionLogit tok T)⟩
  have hD_nn : 0 ≤ D := le_trans (norm_nonneg (V s - V s)) (hD s s)
  have hmass := induction_head_mass_ge hN hβ tok T s hgap
  refine ⟨probVec_sub_target_norm_le hp V hD s, ?_⟩
  exact mul_le_mul_of_nonneg_right (by linarith) hD_nn

/-- **Supercritical Long-Context Exact Copying (`LongContextAttentionDilution` Phase Bridge):**
Under logarithmic temperature scaling `β(N) = c * log N` with `1 < c * Δ`, the guaranteed
1-shot bigram induction attention mass converges to `1` and the guaranteed copied-value error
ceiling `(1 - logScaledNeedleMass c Δ N) * D` converges to `0` as `N → ∞`. -/
theorem induction_head_log_scaling_exact_copy {c Δ : ℝ} (hsup : 1 < c * Δ) (D : ℝ) :
    Tendsto (logScaledNeedleMass c Δ) atTop (nhds 1) ∧
      Tendsto (fun N : ℕ => (1 - logScaledNeedleMass c Δ N) * D) atTop (nhds 0) := by
  have hlim : Tendsto (logScaledNeedleMass c Δ) atTop (nhds 1) :=
    LongContextAttentionDilution.needle_phase_supercritical hsup
  refine ⟨hlim, ?_⟩
  have h0 : (1 - (1 : ℝ)) * D = 0 := by ring
  rw [← h0]
  exact ((tendsto_const_nhds.sub hlim).mul tendsto_const_nhds)

/-- **Concrete Non-Vacuous Unit-Embedding Induction-Head Certificate:**
Whenever current token `tok T` has unit norm, matches a prior occurrence `tok p = tok T`
(`p + 1 < N`), and every non-target shifted key `prevShift tok j` (`j ≠ p + 1`) has inner product
with `tok T` at most `1 - Δ` (e.g., orthogonal vocabulary embeddings yield `Δ = 1`), the 2-layer
induction circuit achieves both the exact needle attention mass lower bound and exact copied-value
error ceiling. -/
theorem induction_head_unit_margin_certificate {N : ℕ}
    {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]
    {β Δ : ℝ} (hβ : 0 ≤ β) (tok : Fin N → E) (T p : Fin N) (hp : p.val + 1 < N)
    (hunit : ‖tok T‖ = 1) (hmatch : tok p = tok T)
    (hsep : ∀ j : Fin N, j ≠ ⟨p.val + 1, hp⟩ → inner ℝ (tok T) (prevShift tok j) ≤ 1 - Δ)
    (V : Fin N → F) {D : ℝ} (hD : ∀ j k : Fin N, ‖V j - V k‖ ≤ D) :
    let s : Fin N := ⟨p.val + 1, hp⟩
    let attn := AlgebraicInference.Foundations.LogSumExpAndMass.softmax β (inductionLogit tok T)
    needleMassBound N β Δ ≤ attn s ∧
      ‖(∑ j : Fin N, attn j • V j) - V s‖ ≤ (1 - needleMassBound N β Δ) * D := by
  have hN : 1 ≤ N := by omega
  have hgap : ∀ j : Fin N, j ≠ ⟨p.val + 1, hp⟩ →
      Δ ≤ inductionLogit tok T ⟨p.val + 1, hp⟩ - inductionLogit tok T j := by
    intro j hj
    rw [inductionLogit_succ_self_eq_norm_sq tok T hp hmatch, hunit, one_pow]
    have hle := hsep j hj
    unfold inductionLogit
    linarith
  have hmass := induction_head_mass_ge hN hβ tok T ⟨p.val + 1, hp⟩ hgap
  have herr := induction_head_output_error_le hN hβ tok T ⟨p.val + 1, hp⟩ hgap V hD
  exact ⟨hmass, le_trans herr.1 herr.2⟩

end InductionHead

end SequenceOptim.Foundations.AttentionCircuitCompositionAlgebra
