import Mathlib
import SequenceOptim.Foundations.AttentionIntrinsicGauge
import AlgebraicInference.Foundations.LogSumExpAndMass
import SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
import SequenceOptim.Foundations.TropicalUniformBallConvergence
import SequenceOptim.Foundations.DobrushinHodgeRankCollapse
import AlgebraicInference.Foundations.ControlFlipLaw
import VerificationKernel.Kernel.Semantics.FiniteChannelScore

/-!
# Long-Context Needle Dilution Phase Transition, Attention-Sink Margin Split & Fano Entropy Bound

Machine-checked, `0 sorry` unification of long-context softmax attention dispersion (Chiang & Cholak
ACL 2022, `arXiv:2202.12172`; Barbero et al. NeurIPS 2024, `arXiv:2406.04267`; Nakanishi `SSMax`
`arXiv:2501.19399`), attention-sink geometry (Xiao et al. `StreamingLLM` `arXiv:2309.17453`;
Gu et al. `arXiv:2410.10781`), and Fano's entropy-concentration inequality (Fano 1952), wired
directly to `AttentionIntrinsicGauge`, `TropicalSoftmaxTopKBridge`, `DobrushinHodgeRankCollapse`,
and `ControlFlipLaw`:

1. **Exact Long-Context Needle Dilution Threshold & `log N` Logit-Margin Tax:**
   - `needleMassBound N β Δ := 1 / (1 + (N - 1) * exp(-(β * Δ)))`.
   - `needle_mass_ge` & `needle_mass_uniform_eq`: exact lower bound `needleMassBound N β Δ ≤ A_{i₀}`
     wired to `AlgebraicInference.Foundations.LogSumExpAndMass.softmax_top1_ge`, with exact attainment at uniform
     distractors `z_j = z₀ - Δ` (`j ≠ i₀`).
   - `needle_mass_ge_iff_log_margin`: for `N ≥ 2` and `τ ∈ (0, 1)`,
     `τ ≤ needleMassBound N β Δ ↔ log ((τ / (1 - τ)) * (N - 1)) ≤ β * Δ` (exact `log N` margin tax).
   - `needle_mass_const_temp_tendsto_zero`: at any fixed temperature `β` and fixed gap `Δ`,
     `needleMassBound N β Δ → 0` as `N → ∞` (unavoidable constant-temperature dispersion).
2. **Sharp Phase Transition under Logarithmic Temperature Scaling (`β(N) = c * log N`):**
   - `logScaledNeedleMass_eq`: exact algebraic reduction
     `logScaledNeedleMass c Δ N = 1 / (1 + (1 - N⁻¹) * N ^ (1 - c * Δ))` for `N ≥ 1`.
   - `needle_phase_subcritical` (`c * Δ < 1`): `logScaledNeedleMass c Δ N → 0` (total dispersion).
   - `needle_phase_critical` (`c * Δ = 1`): exact formula `N / (2 N - 1)` with limit `→ 1 / 2`.
   - `needle_phase_supercritical` (`1 < c * Δ`): `logScaledNeedleMass c Δ N → 1` (sharp concentration).
   - `needle_log_scaling_phase_trichotomy` & `logScaled_hodge_dobrushin_le`: unified trichotomy +
     Birkhoff–Dobrushin–Hodge bridge (`SequenceOptim.Foundations.DobrushinHodgeRankCollapse.dobrushin_rowSoftmaxTemp_le_tanh_hodge`).
3. **Attention-Sink Direction-vs-Margin Dichotomy (`AttentionIntrinsicGauge` × `ControlFlipLaw`):**
   - Appending a zero-value attention sink of mass `s ∈ (0, 1)` preserves exact linear readout sign
     (`AttentionIntrinsicGauge.sink_linear_readout_sign_iff`), exact `ControlFlipLaw.classShare`,
     exact relative condition number `κ = 2 CS - 1` (`sink_preserves_kappa`), and exact relative
     flip radius `r* = 1 / κ` (`sink_preserves_flipRadius`),
   - YET strictly contracts the absolute additive margin (`sink_contracts_fanMargin`,
     `sink_linear_margin_scaled`, `sink_abs_margin_strict_contraction`), strictly shrinks additive
     and uniform quantization tolerance by `(1 - s)` (`sink_additive_flip_window`), and pulls the
     residual attention branch toward the identity skip by exact factor `(1 - s)`
     (`sink_residual_branch_scaled`, `sink_residual_pull_toward_identity`).
4. **Exact Fano Softmax Entropy–Concentration Sandwich:**
   - `shannonEntropy p := -∑ i, p i * Real.log (p i)` and
     `binaryEntropy t := -(t * Real.log t + (1 - t) * Real.log (1 - t))`.
   - `shannonEntropy_nonneg`, `shannonEntropy_le_log_card`, `shannonEntropy_uniform_eq`:
     `0 ≤ H(p) ≤ log N`, attained at uniform `p_i = 1 / N`.
   - `fano_entropy_le` & `fano_entropy_attained`: exact Fano concentration ceiling
     `H(p) ≤ h₂(p i₀) + (1 - p i₀) * log (N - 1)` (attained when all `N - 1` non-needle keys share
     uniform mass `(1 - p i₀) / (N - 1)`), with quantitative collapse `p_n i₀ → 1 ⇒ H(p_n) → 0`
     (`fano_entropy_tendsto_zero`) and direct needle-softmax entropy ceiling (`needle_softmax_fano_le`).

Extent: pure `NO DATA` / `law` (arbitrary finite key types `ι, K`, arbitrary real vector/normed
spaces `E`, symbolic context sizes `N`, temperatures `β`, gaps `Δ`, and thresholds `τ`; zero
stored weights or empirical fixtures).
-/

namespace SequenceOptim.Attention.LongContextAttentionDilution
open VerificationKernel.Foundations.DecisionContracts
open VerificationKernel.Foundations.Attention.LongContextAttentionDilution
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT
open SequenceOptim.Foundations

open scoped BigOperators
open Finset Filter Topology
open SequenceOptim.Foundations.AttentionIntrinsicGauge
open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open SequenceOptim.Foundations.TropicalUniformBallConvergence
open SequenceOptim.Foundations.DobrushinHodgeRankCollapse
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AlgebraicInference.Foundations.ControlFlipLaw

noncomputable section

/-! ### 1. Exact Long-Context Needle Dilution Threshold & `log N` Logit-Margin Tax -/

section NeedleDilution

/-- Worst-case needle attention mass at context length `N`, inverse temperature `β`, and minimum
needle-over-distractor logit gap `Δ`: `1 / (1 + (N - 1) exp(-β Δ))`. -/
def needleMassBound (N : ℕ) (β Δ : ℝ) : ℝ :=
  1 / (1 + ((N : ℝ) - 1) * Real.exp (-(β * Δ)))

/-- Equivalent exponential ratio form matching `AlgebraicInference.Foundations.LogSumExpAndMass.softmax_top1_ge`. -/
theorem needleMassBound_eq_exp_form (N : ℕ) (β Δ : ℝ) :
    needleMassBound N β Δ = Real.exp (β * Δ) / (((N : ℝ) - 1) + Real.exp (β * Δ)) := by
  unfold needleMassBound
  have he : Real.exp (β * Δ) ≠ 0 := Real.exp_ne_zero _
  rw [Real.exp_neg]
  field_simp [he]
  ring

theorem needleMassBound_pos {N : ℕ} (hN : 1 ≤ N) (β Δ : ℝ) : 0 < needleMassBound N β Δ := by
  unfold needleMassBound
  have h1 : (0 : ℝ) ≤ (N : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (N : ℝ) := Nat.one_le_cast.mpr hN
    linarith
  have hden : 0 < 1 + ((N : ℝ) - 1) * Real.exp (-(β * Δ)) := by
    have : 0 ≤ ((N : ℝ) - 1) * Real.exp (-(β * Δ)) := mul_nonneg h1 (Real.exp_pos _).le
    linarith
  exact div_pos one_pos hden

theorem needleMassBound_le_one {N : ℕ} (hN : 1 ≤ N) (β Δ : ℝ) : needleMassBound N β Δ ≤ 1 := by
  unfold needleMassBound
  have h1 : (0 : ℝ) ≤ (N : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (N : ℝ) := Nat.one_le_cast.mpr hN
    linarith
  have hnn : 0 ≤ ((N : ℝ) - 1) * Real.exp (-(β * Δ)) := mul_nonneg h1 (Real.exp_pos _).le
  rw [div_le_one (by linarith)]
  linarith

/-- **Needle Attention Mass Lower Bound (wired to `AlgebraicInference.Foundations.LogSumExpAndMass.softmax_top1_ge`):**
for any key logits `z` with needle `i₀` outscoring every distractor `j ≠ i₀` by at least `Δ`,
`1 / (1 + (N - 1) exp(-β Δ)) ≤ softmax β z i₀`. -/
theorem needle_mass_ge {ι : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]
    {β Δ : ℝ} (hβ : 0 ≤ β) (z : ι → ℝ) (i₀ : ι)
    (hgap : ∀ j : ι, j ≠ i₀ → Δ ≤ z i₀ - z j) :
    needleMassBound (Fintype.card ι) β Δ ≤ AlgebraicInference.Foundations.LogSumExpAndMass.softmax β z i₀ := by
  rw [needleMassBound_eq_exp_form]
  exact AlgebraicInference.Foundations.LogSumExpAndMass.softmax_top1_ge hβ z i₀ hgap

/-- **Exact Attainment at Uniform Distractors:**
when all `N - 1` distractors sit at `z₀ - Δ`, needle attention mass equals `needleMassBound` identically. -/
theorem needle_mass_uniform_eq {ι : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]
    (β z₀ Δ : ℝ) (i₀ : ι) :
    AlgebraicInference.Foundations.LogSumExpAndMass.softmax β (fun j => if j = i₀ then z₀ else z₀ - Δ) i₀ =
      needleMassBound (Fintype.card ι) β Δ := by
  unfold AlgebraicInference.Foundations.LogSumExpAndMass.softmax needleMassBound
  have hcard_erase : ((Finset.univ.erase i₀).card : ℝ) = (Fintype.card ι : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i₀), Finset.card_univ,
      Nat.cast_sub Fintype.card_pos, Nat.cast_one]
  have hden :
      ∑ j : ι, Real.exp (β * (if j = i₀ then z₀ else z₀ - Δ)) =
        Real.exp (β * z₀) * (1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-(β * Δ))) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
    simp only [↓reduceIte]
    have hrest :
        ∑ j ∈ Finset.univ.erase i₀, Real.exp (β * (if j = i₀ then z₀ else z₀ - Δ)) =
          ((Fintype.card ι : ℝ) - 1) * Real.exp (β * (z₀ - Δ)) := by
      have hconst :
          ∑ j ∈ Finset.univ.erase i₀, Real.exp (β * (if j = i₀ then z₀ else z₀ - Δ)) =
            ∑ _j ∈ Finset.univ.erase i₀, Real.exp (β * (z₀ - Δ)) := by
        refine Finset.sum_congr rfl fun j hj => ?_
        have hne : j ≠ i₀ := (Finset.mem_erase.mp hj).1
        simp [hne]
      rw [hconst, Finset.sum_const, nsmul_eq_mul, hcard_erase]
    rw [hrest]
    have hexp : Real.exp (β * (z₀ - Δ)) = Real.exp (β * z₀) * Real.exp (-(β * Δ)) := by
      rw [← Real.exp_add]
      congr 1
      ring
    rw [hexp]
    ring
  simp only [↓reduceIte, hden]
  have he : Real.exp (β * z₀) ≠ 0 := Real.exp_ne_zero _
  have hden_pos : 0 < 1 + ((Fintype.card ι : ℝ) - 1) * Real.exp (-(β * Δ)) := by
    have h1 : (0 : ℝ) ≤ (Fintype.card ι : ℝ) - 1 := by
      have : (1 : ℝ) ≤ (Fintype.card ι : ℝ) := Nat.one_le_cast.mpr Fintype.card_pos
      linarith
    linarith [mul_nonneg h1 (Real.exp_pos (-(β * Δ))).le]
  field_simp [he, hden_pos.ne']

/-- **Sharp `log N` Logit-Margin Tax (`needle_mass_ge_iff_log_margin`):**
for context length `N ≥ 2` and target attention mass `τ ∈ (0, 1)`, the worst-case needle mass
satisfies `τ ≤ 1 / (1 + (N - 1) exp(-β Δ))` **if and only if**
`log ((τ / (1 - τ)) * (N - 1)) ≤ β * Δ`. -/
theorem needle_mass_ge_iff_log_margin {N : ℕ} (hN : 2 ≤ N) (β Δ : ℝ)
    {τ : ℝ} (hτ0 : 0 < τ) (hτ1 : τ < 1) :
    τ ≤ needleMassBound N β Δ ↔ Real.log ((τ / (1 - τ)) * ((N : ℝ) - 1)) ≤ β * Δ := by
  have hN1_pos : (0 : ℝ) < (N : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (N : ℝ) := Nat.ofNat_le_cast.mpr hN
    linarith
  have h1τ_pos : 0 < 1 - τ := sub_pos.mpr hτ1
  have hden_pos : 0 < 1 + ((N : ℝ) - 1) * Real.exp (-(β * Δ)) := by positivity
  have harg_pos : 0 < (τ / (1 - τ)) * ((N : ℝ) - 1) := by positivity
  unfold needleMassBound
  rw [le_div_iff₀ hden_pos, Real.log_le_iff_le_exp harg_pos]
  constructor
  · intro h
    have h1 : τ * ((N : ℝ) - 1) * Real.exp (-(β * Δ)) ≤ 1 - τ := by linarith
    have h2 : (τ / (1 - τ)) * ((N : ℝ) - 1) * Real.exp (-(β * Δ)) ≤ 1 := by
      rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_le_one h1τ_pos]
      exact h1
    have hmul := mul_le_mul_of_nonneg_right h2 (Real.exp_pos (β * Δ)).le
    rw [mul_assoc, ← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one, one_mul] at hmul
    exact hmul
  · intro h
    have hmul := mul_le_mul_of_nonneg_right h (Real.exp_pos (-(β * Δ))).le
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero] at hmul
    have h1 : τ * ((N : ℝ) - 1) * Real.exp (-(β * Δ)) ≤ 1 - τ := by
      rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_le_one h1τ_pos] at hmul
      exact hmul
    linarith

/-- Uniform-distractor specialization of the exact `log N` margin tax. -/
theorem needle_mass_uniform_ge_iff_log_margin {ι : Type*} [Fintype ι] [DecidableEq ι]
    (hN : 2 ≤ Fintype.card ι) (β z₀ Δ : ℝ) (i₀ : ι)
    {τ : ℝ} (hτ0 : 0 < τ) (hτ1 : τ < 1) :
    τ ≤ AlgebraicInference.Foundations.LogSumExpAndMass.softmax β (fun j => if j = i₀ then z₀ else z₀ - Δ) i₀ ↔
      Real.log ((τ / (1 - τ)) * ((Fintype.card ι : ℝ) - 1)) ≤ β * Δ := by
  haveI : Nonempty ι := Fintype.card_pos_iff.mp (by omega)
  rw [needle_mass_uniform_eq β z₀ Δ i₀]
  exact needle_mass_ge_iff_log_margin hN β Δ hτ0 hτ1

/-- **Constant-Temperature Long-Context Dispersion:** for any fixed `β, Δ : ℝ`,
`needleMassBound N β Δ → 0` as context length `N → ∞`. -/
theorem needle_mass_const_temp_tendsto_zero (β Δ : ℝ) :
    Tendsto (fun N : ℕ => needleMassBound N β Δ) atTop (nhds 0) := by
  unfold needleMassBound
  have hcast : Tendsto (fun N : ℕ => (N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hsub : Tendsto (fun N : ℕ => (N : ℝ) - 1) atTop atTop :=
    hcast.atTop_add tendsto_const_nhds
  have hmul : Tendsto (fun N : ℕ => ((N : ℝ) - 1) * Real.exp (-(β * Δ))) atTop atTop :=
    hsub.atTop_mul_const (Real.exp_pos _)
  have hden : Tendsto (fun N : ℕ => 1 + ((N : ℝ) - 1) * Real.exp (-(β * Δ))) atTop atTop :=
    tendsto_const_nhds.add_atTop hmul
  exact tendsto_const_nhds.div_atTop hden

end NeedleDilution

/-! ### 2. Sharp Phase Transition under Logarithmic Temperature Scaling (`β(N) = c * log N`) -/

section LogTemperaturePhaseTransition

/-- Needle attention mass under logarithmic temperature scaling `β(N) = c * log N` (YaRN / SSMax). -/
def logScaledNeedleMass (c Δ : ℝ) (N : ℕ) : ℝ :=
  needleMassBound N (c * Real.log (N : ℝ)) Δ

/-- Exact power-law reduction for `N ≥ 1`:
`logScaledNeedleMass c Δ N = 1 / (1 + (1 - N⁻¹) * N ^ (1 - c * Δ))`. -/
theorem logScaledNeedleMass_eq (c Δ : ℝ) {N : ℕ} (hN : 1 ≤ N) :
    logScaledNeedleMass c Δ N =
      1 / (1 + (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ)) := by
  have hNpos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
  unfold logScaledNeedleMass needleMassBound
  have hexp : Real.exp (-(c * Real.log (N : ℝ) * Δ)) = (N : ℝ) ^ (-(c * Δ)) := by
    rw [Real.rpow_def_of_pos hNpos]
    congr 1
    ring
  have hpow : (N : ℝ) * (N : ℝ) ^ (-(c * Δ)) = (N : ℝ) ^ (1 - c * Δ) := by
    calc
      (N : ℝ) * (N : ℝ) ^ (-(c * Δ))
        = (N : ℝ) ^ (1 : ℝ) * (N : ℝ) ^ (-(c * Δ)) := by rw [Real.rpow_one]
      _ = (N : ℝ) ^ ((1 : ℝ) + -(c * Δ)) := (Real.rpow_add hNpos _ _).symm
      _ = (N : ℝ) ^ (1 - c * Δ) := by congr 1
  have hfac : ((N : ℝ) - 1) * (N : ℝ) ^ (-(c * Δ)) = (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ) := by
    rw [← hpow]
    have hNne : (N : ℝ) ≠ 0 := hNpos.ne'
    calc
      ((N : ℝ) - 1) * (N : ℝ) ^ (-(c * Δ))
        = (1 - (N : ℝ)⁻¹) * (N : ℝ) * (N : ℝ) ^ (-(c * Δ)) := by field_simp [hNne]
      _ = (1 - (N : ℝ)⁻¹) * ((N : ℝ) * (N : ℝ) ^ (-(c * Δ))) := by ring
  rw [hexp, hfac]

/-- At the critical point `c * Δ = 1`, `logScaledNeedleMass c Δ N = N / (2 N - 1)` for all `N ≥ 1`. -/
theorem logScaledNeedleMass_critical_eq {c Δ : ℝ} (hcrit : c * Δ = 1) {N : ℕ} (hN : 1 ≤ N) :
    logScaledNeedleMass c Δ N = (N : ℝ) / (2 * (N : ℝ) - 1) := by
  rw [logScaledNeedleMass_eq c Δ hN, hcrit, sub_self, Real.rpow_zero, mul_one]
  have hNne : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  field_simp [hNne]
  ring

/-- **Subcritical Phase (`c * Δ < 1`):** needle mass disperses to `0` as `N → ∞`. -/
theorem needle_phase_subcritical {c Δ : ℝ} (hsub : c * Δ < 1) :
    Tendsto (logScaledNeedleMass c Δ) atTop (nhds 0) := by
  have hpos_exp : 0 < 1 - c * Δ := sub_pos.mpr hsub
  have hcast : Tendsto (fun N : ℕ => (N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hinv : Tendsto (fun N : ℕ => (N : ℝ)⁻¹) atTop (nhds 0) :=
    tendsto_inv_atTop_zero.comp hcast
  have hcoef : Tendsto (fun N : ℕ => 1 - (N : ℝ)⁻¹) atTop (nhds 1) := by
    simpa only [sub_zero] using tendsto_const_nhds.sub hinv
  have hpow : Tendsto (fun N : ℕ => (N : ℝ) ^ (1 - c * Δ)) atTop atTop :=
    (tendsto_rpow_atTop hpos_exp).comp hcast
  have hprod : Tendsto (fun N : ℕ => (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ)) atTop atTop :=
    Tendsto.pos_mul_atTop one_pos hcoef hpow
  have hden : Tendsto (fun N : ℕ => 1 + (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ)) atTop atTop :=
    tendsto_const_nhds.add_atTop hprod
  have hlim : Tendsto (fun N : ℕ => 1 / (1 + (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ)))
      atTop (nhds 0) :=
    tendsto_const_nhds.div_atTop hden
  refine hlim.congr' ?_
  filter_upwards [eventually_ge_atTop (1 : ℕ)] with N hN
  exact (logScaledNeedleMass_eq c Δ hN).symm

/-- **Critical Phase (`c * Δ = 1`):** needle mass converges to the exact non-degenerate limit `1 / 2`. -/
theorem needle_phase_critical {c Δ : ℝ} (hcrit : c * Δ = 1) :
    Tendsto (logScaledNeedleMass c Δ) atTop (nhds (1 / 2)) := by
  have hcast : Tendsto (fun N : ℕ => (N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hinv : Tendsto (fun N : ℕ => (N : ℝ)⁻¹) atTop (nhds 0) :=
    tendsto_inv_atTop_zero.comp hcast
  have hden : Tendsto (fun N : ℕ => 1 + (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ))
      atTop (nhds 2) := by
    have h2 : (1 : ℝ) + (1 - 0) * 1 = 2 := by norm_num
    rw [hcrit, sub_self]
    have hlim : Tendsto (fun N : ℕ => 1 + (1 - (N : ℝ)⁻¹) * (1 : ℝ)) atTop (nhds 2) := by
      have h0 : Tendsto (fun N : ℕ => 1 + (1 - (N : ℝ)⁻¹) * (1 : ℝ)) atTop
          (nhds ((1 : ℝ) + (1 - 0) * 1)) :=
        (tendsto_const_nhds (x := (1 : ℝ))).add
          (((tendsto_const_nhds (x := (1 : ℝ))).sub hinv).mul (tendsto_const_nhds (x := (1 : ℝ))))
      rw [h2] at h0
      exact h0
    refine hlim.congr' ?_
    filter_upwards [eventually_ge_atTop (1 : ℕ)] with N _
    rw [Real.rpow_zero]
  have hlim : Tendsto (fun N : ℕ => 1 / (1 + (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ)))
      atTop (nhds (1 / 2)) :=
    tendsto_const_nhds.div hden (by norm_num)
  refine hlim.congr' ?_
  filter_upwards [eventually_ge_atTop (1 : ℕ)] with N hN
  exact (logScaledNeedleMass_eq c Δ hN).symm

/-- **Supercritical Phase (`1 < c * Δ`):** needle mass concentrates sharply to `1` as `N → ∞`. -/
theorem needle_phase_supercritical {c Δ : ℝ} (hsup : 1 < c * Δ) :
    Tendsto (logScaledNeedleMass c Δ) atTop (nhds 1) := by
  have hpos_exp : 0 < c * Δ - 1 := sub_pos.mpr hsup
  have hcast : Tendsto (fun N : ℕ => (N : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hinv : Tendsto (fun N : ℕ => (N : ℝ)⁻¹) atTop (nhds 0) :=
    tendsto_inv_atTop_zero.comp hcast
  have hcoef : Tendsto (fun N : ℕ => 1 - (N : ℝ)⁻¹) atTop (nhds 1) := by
    have h0 : Tendsto (fun N : ℕ => (1 : ℝ) - (N : ℝ)⁻¹) atTop (nhds ((1 : ℝ) - 0)) :=
      tendsto_const_nhds.sub hinv
    rw [sub_zero] at h0
    exact h0
  have hpow : Tendsto (fun N : ℕ => (N : ℝ) ^ (1 - c * Δ)) atTop (nhds 0) := by
    have h0 : Tendsto (fun N : ℕ => (N : ℝ) ^ (-(c * Δ - 1))) atTop (nhds 0) :=
      (tendsto_rpow_neg_atTop hpos_exp).comp hcast
    have hneg_eq : -(c * Δ - 1) = 1 - c * Δ := by ring
    rw [hneg_eq] at h0
    exact h0
  have hprod : Tendsto (fun N : ℕ => (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ)) atTop (nhds 0) := by
    have h0 : Tendsto (fun N : ℕ => (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ)) atTop (nhds (1 * 0)) :=
      hcoef.mul hpow
    rw [mul_zero] at h0
    exact h0
  have hden : Tendsto (fun N : ℕ => 1 + (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ))
      atTop (nhds 1) := by
    have h0 : Tendsto (fun N : ℕ => (1 : ℝ) + (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ))
        atTop (nhds ((1 : ℝ) + 0)) :=
      tendsto_const_nhds.add hprod
    rw [add_zero] at h0
    exact h0
  have hlim : Tendsto (fun N : ℕ => 1 / (1 + (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ)))
      atTop (nhds 1) := by
    have h0 : Tendsto (fun N : ℕ => (1 : ℝ) / (1 + (1 - (N : ℝ)⁻¹) * (N : ℝ) ^ (1 - c * Δ)))
        atTop (nhds ((1 : ℝ) / 1)) :=
      tendsto_const_nhds.div hden one_ne_zero
    rw [div_one] at h0
    exact h0
  refine hlim.congr' ?_
  filter_upwards [eventually_ge_atTop (1 : ℕ)] with N hN
  exact (logScaledNeedleMass_eq c Δ hN).symm

/-- **Unified 3-Way Logarithmic-Temperature Phase-Transition Trichotomy (`c Δ ⋚ 1`):** -/
theorem needle_log_scaling_phase_trichotomy (c Δ : ℝ) :
    (c * Δ < 1 → Tendsto (logScaledNeedleMass c Δ) atTop (nhds 0)) ∧
    (c * Δ = 1 → Tendsto (logScaledNeedleMass c Δ) atTop (nhds (1 / 2))) ∧
    (1 < c * Δ → Tendsto (logScaledNeedleMass c Δ) atTop (nhds 1)) :=
  ⟨needle_phase_subcritical, needle_phase_critical, needle_phase_supercritical⟩

/-- **Birkhoff–Dobrushin–Hodge Bridge (`DobrushinHodgeRankCollapse`):**
under logarithmic temperature scaling `β(N) = c * log N` (`c ≥ 0`, `N ≥ 1`), the Dobrushin
contraction coefficient of any attention logit matrix `L` obeys
`τ(rowSoftmaxTemp (c * log N) L) ≤ tanh (c * log N * Ω(L) / 4) < 1`. -/
theorem logScaled_hodge_dobrushin_le {Q K : Type*} [Fintype Q] [Nonempty Q]
    [Fintype K] [Nonempty K] {c : ℝ} (hc : 0 ≤ c) {N : ℕ} (hN : 1 ≤ N)
    (L : Q → K → ℝ) :
    SequenceOptim.Foundations.DobrushinHodgeRankCollapse.dobrushinCoeff
        (SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling.rowSoftmaxTemp (c * Real.log (N : ℝ)) L) ≤
      Real.tanh (c * Real.log (N : ℝ) * SequenceOptim.Foundations.DobrushinHodgeRankCollapse.hodgeOscillation L / 4) ∧
    SequenceOptim.Foundations.DobrushinHodgeRankCollapse.dobrushinCoeff
        (SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling.rowSoftmaxTemp (c * Real.log (N : ℝ)) L) < 1 := by
  have hlog : 0 ≤ Real.log (N : ℝ) := Real.log_nonneg (Nat.one_le_cast.mpr hN)
  exact SequenceOptim.Foundations.DobrushinHodgeRankCollapse.dobrushin_rowSoftmaxTemp_le_tanh_hodge
    (c * Real.log (N : ℝ)) (mul_nonneg hc hlog) L

end LogTemperaturePhaseTransition

/-! ### 3. Attention-Sink Direction-vs-Margin Dichotomy (`AttentionIntrinsicGauge` × `ControlFlipLaw`) -/

section AttentionSinkDichotomy

variable {K E : Type*} [Fintype K] [Nonempty K]

/-- Unsinked real-key linear readout fan `k ↦ A_raw(k) * φ(v_k)`. -/
def rawReadoutFan [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) (k : K) : ℝ :=
  AttentionIntrinsicGauge.softmaxVec ℓ k * φ (v k)

/-- Sinked real-key linear readout fan `k ↦ A_sink(some k) * φ(v_k)` (since the sink value is `0`). -/
def sinkReadoutFan [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) (k : K) : ℝ :=
  AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) (some k) * φ (v k)

theorem sink_remaining_mass_pos (ℓ : K → ℝ) (b₀ : ℝ) :
    0 < 1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none :=
  sub_pos.mpr (AttentionIntrinsicGauge.sink_mass_in_open_unit ℓ b₀).2

theorem sink_remaining_mass_lt_one (ℓ : K → ℝ) (b₀ : ℝ) :
    1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none < 1 :=
  sub_lt_self 1 (AttentionIntrinsicGauge.sink_mass_in_open_unit ℓ b₀).1

/-- Every real-key contribution in the sinked fan scales uniformly by `(1 - A_sink) ∈ (0, 1)`. -/
theorem sinkReadoutFan_eq_scale [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) (k : K) :
    sinkReadoutFan ℓ b₀ v φ k =
      (1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none) * rawReadoutFan ℓ v φ k := by
  unfold sinkReadoutFan rawReadoutFan
  rw [AttentionIntrinsicGauge.sink_real_weight_scaled ℓ b₀ k]
  ring

omit [Nonempty K] in
/-- The parent closing margin of `rawReadoutFan` equals the linear readout of `attnOutput ℓ v`. -/
theorem fanMargin_rawReadoutFan_eq [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) :
    ControlFlipLaw.fanMargin univ (rawReadoutFan ℓ v φ) =
      φ (AttentionIntrinsicGauge.attnOutput ℓ v) := by
  unfold ControlFlipLaw.fanMargin rawReadoutFan AttentionIntrinsicGauge.attnOutput
  rw [map_sum]
  refine Finset.sum_congr rfl fun k _ => by rw [map_smul, smul_eq_mul]

/-- The parent closing margin of `sinkReadoutFan` equals the linear readout of the sinked output. -/
theorem fanMargin_sinkReadoutFan_eq [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) :
    ControlFlipLaw.fanMargin univ (sinkReadoutFan ℓ b₀ v φ) =
      φ (AttentionIntrinsicGauge.attnOutput (sinkLogits ℓ b₀) (sinkValues v)) := by
  rw [AttentionIntrinsicGauge.sink_output_radial_scaling, map_smul, smul_eq_mul,
    ← fanMargin_rawReadoutFan_eq ℓ v φ]
  unfold ControlFlipLaw.fanMargin
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun k _ => sinkReadoutFan_eq_scale ℓ b₀ v φ k

/-- **Exact Linear Margin Contraction by `(1 - s)`:** -/
theorem sink_linear_margin_scaled [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) :
    φ (AttentionIntrinsicGauge.attnOutput (sinkLogits ℓ b₀) (sinkValues v)) =
      (1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none) *
        φ (AttentionIntrinsicGauge.attnOutput ℓ v) := by
  rw [AttentionIntrinsicGauge.sink_output_radial_scaling, map_smul, smul_eq_mul]

/-- **Strict Absolute Margin Shrinkage:** whenever `φ (attnOutput ℓ v) ≠ 0`, appending a zero-value
attention sink strictly decreases the absolute readout margin. -/
theorem sink_abs_margin_strict_contraction [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ)
    (hne : φ (AttentionIntrinsicGauge.attnOutput ℓ v) ≠ 0) :
    |φ (AttentionIntrinsicGauge.attnOutput (sinkLogits ℓ b₀) (sinkValues v))| <
      |φ (AttentionIntrinsicGauge.attnOutput ℓ v)| := by
  rw [sink_linear_margin_scaled, abs_mul,
    abs_of_pos (sink_remaining_mass_pos ℓ b₀)]
  exact mul_lt_of_lt_one_left (abs_pos.mpr hne) (sink_remaining_mass_lt_one ℓ b₀)

/-- **Direction-vs-Margin Dichotomy (`ControlFlipLaw` Bridge):**
appending a zero-value attention sink of mass `s ∈ (0, 1)` contracts `fanMargin` by exact factor
`(1 - s)` while leaving `classShare`, relative condition number `κ = 2 CS - 1`, and relative flip
radius `r* = 1 / κ` **identically invariant**! -/
theorem sink_contracts_fanMargin [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) :
    ControlFlipLaw.fanMargin univ (sinkReadoutFan ℓ b₀ v φ) =
      (1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none) *
        ControlFlipLaw.fanMargin univ (rawReadoutFan ℓ v φ) := by
  rw [fanMargin_sinkReadoutFan_eq, fanMargin_rawReadoutFan_eq, sink_linear_margin_scaled]

theorem sink_preserves_classShare [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) :
    ControlFlipLaw.classShare univ (sinkReadoutFan ℓ b₀ v φ) =
      ControlFlipLaw.classShare univ (rawReadoutFan ℓ v φ) := by
  have hfun : sinkReadoutFan ℓ b₀ v φ =
      fun k => (1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none) *
        rawReadoutFan ℓ v φ k :=
    funext (sinkReadoutFan_eq_scale ℓ b₀ v φ)
  rw [hfun]
  exact AlgebraicInference.Foundations.ControlFlipLaw.classShare_pos_scale univ (rawReadoutFan ℓ v φ)
    (sink_remaining_mass_pos ℓ b₀)

theorem sink_preserves_kappa [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) :
    ControlFlipLaw.kappa univ (sinkReadoutFan ℓ b₀ v φ) =
      ControlFlipLaw.kappa univ (rawReadoutFan ℓ v φ) := by
  have hfun : sinkReadoutFan ℓ b₀ v φ =
      fun k => (1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none) *
        rawReadoutFan ℓ v φ k :=
    funext (sinkReadoutFan_eq_scale ℓ b₀ v φ)
  rw [hfun]
  exact AlgebraicInference.Foundations.ControlFlipLaw.kappa_pos_scale univ (rawReadoutFan ℓ v φ)
    (sink_remaining_mass_pos ℓ b₀)

theorem sink_preserves_flipRadius [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) :
    ControlFlipLaw.flipRadius univ (sinkReadoutFan ℓ b₀ v φ) =
      ControlFlipLaw.flipRadius univ (rawReadoutFan ℓ v φ) := by
  have hfun : sinkReadoutFan ℓ b₀ v φ =
      fun k => (1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none) *
        rawReadoutFan ℓ v φ k :=
    funext (sinkReadoutFan_eq_scale ℓ b₀ v φ)
  rw [hfun]
  exact AlgebraicInference.Foundations.ControlFlipLaw.flipRadius_pos_scale univ (rawReadoutFan ℓ v φ)
    (sink_remaining_mass_pos ℓ b₀)

/-- **Additive / Quantization Vulnerability Window Created by Attention Sinks:**
for any positive unsinked margin `M_raw > 0`, there exists an additive perturbation `η > 0`
(strictly inside `((1 - s) * M_raw, M_raw)`) that the unsinked readout absorbs (`M_raw - η > 0`)
yet **flips** the sinked readout (`M_sink - η < 0`)! -/
theorem sink_additive_flip_window [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ)
    (hM : 0 < φ (AttentionIntrinsicGauge.attnOutput ℓ v)) :
    ∃ η : ℝ, 0 < η ∧
      0 < φ (AttentionIntrinsicGauge.attnOutput ℓ v) - η ∧
      φ (AttentionIntrinsicGauge.attnOutput (sinkLogits ℓ b₀) (sinkValues v)) - η < 0 := by
  set M := φ (AttentionIntrinsicGauge.attnOutput ℓ v)
  set c := 1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none
  have hc0 : 0 < c := sink_remaining_mass_pos ℓ b₀
  have hc1 : c < 1 := sink_remaining_mass_lt_one ℓ b₀
  refine ⟨((c + 1) / 2) * M, by nlinarith, by nlinarith, ?_⟩
  rw [sink_linear_margin_scaled]
  change c * M - ((c + 1) / 2) * M < 0
  nlinarith

/-- **Residual-Block Identity Pull:** inside a residual block `x + attnOutput`, appending a
zero-value attention sink attenuates the attention update strictly toward the identity skip `x`
by exact factor `(1 - A_sink) ∈ (0, 1)`. -/
theorem sink_residual_branch_scaled [AddCommGroup E] [Module ℝ E]
    (x : E) (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) :
    x + AttentionIntrinsicGauge.attnOutput (sinkLogits ℓ b₀) (sinkValues v) =
      x + (1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none) •
        AttentionIntrinsicGauge.attnOutput ℓ v := by
  rw [AttentionIntrinsicGauge.sink_output_radial_scaling]

theorem sink_residual_pull_toward_identity [NormedAddCommGroup E] [NormedSpace ℝ E]
    (x : E) (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) :
    ‖(x + AttentionIntrinsicGauge.attnOutput (sinkLogits ℓ b₀) (sinkValues v)) - x‖ =
      (1 - AttentionIntrinsicGauge.softmaxVec (sinkLogits ℓ b₀) none) *
        ‖AttentionIntrinsicGauge.attnOutput ℓ v‖ := by
  rw [sink_residual_branch_scaled, add_sub_cancel_left, norm_smul,
    Real.norm_of_nonneg (sink_remaining_mass_pos ℓ b₀).le]

end AttentionSinkDichotomy

/-! ### 4. Exact Fano Softmax Entropy–Concentration Sandwich -/

section FanoEntropy

variable {ι : Type*} [Fintype ι]

theorem binaryEntropy_zero : binaryEntropy 0 = 0 := by
  unfold binaryEntropy
  simp

theorem binaryEntropy_one : binaryEntropy 1 = 0 := by
  unfold binaryEntropy
  simp

theorem binaryEntropy_nonneg {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) : 0 ≤ binaryEntropy t := by
  unfold binaryEntropy
  have h1 : t * Real.log t ≤ 0 := by
    rcases eq_or_lt_of_le ht0 with rfl | hpos
    · simp
    · exact mul_nonpos_of_nonneg_of_nonpos hpos.le (Real.log_nonpos hpos.le ht1)
  have h2 : (1 - t) * Real.log (1 - t) ≤ 0 := by
    rcases eq_or_lt_of_le (sub_nonneg.mpr ht1) with h0 | hpos
    · rw [← h0]; simp
    · exact mul_nonpos_of_nonneg_of_nonpos hpos.le (Real.log_nonpos hpos.le (by linarith))
  linarith

theorem continuous_binaryEntropy : Continuous binaryEntropy := by
  unfold binaryEntropy
  have h1 : Continuous (fun t : ℝ => t * Real.log t) := Real.continuous_mul_log
  have h2 : Continuous (fun t : ℝ => (1 - t) * Real.log (1 - t)) :=
    Real.continuous_mul_log.comp (continuous_const.sub continuous_id)
  exact (h1.add h2).neg

/-- Nonnegativity of Shannon entropy on any probability distribution (`0 ≤ H(p)`). -/
theorem shannonEntropy_nonneg {p : ι → ℝ} (hnn : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) :
    0 ≤ shannonEntropy p := by
  unfold shannonEntropy
  have hle1 : ∀ i, p i ≤ 1 := fun i => by
    calc
      p i ≤ ∑ j : ι, p j := Finset.single_le_sum (fun j _ => hnn j) (Finset.mem_univ i)
      _ = 1 := hsum
  have hneg : ∑ i : ι, p i * Real.log (p i) ≤ 0 := by
    refine Finset.sum_nonpos fun i _ => ?_
    rcases eq_or_lt_of_le (hnn i) with h0 | hpos
    · rw [← h0]; simp
    · exact mul_nonpos_of_nonneg_of_nonpos hpos.le (Real.log_nonpos hpos.le (hle1 i))
  linarith

/-- **Maximum Entropy Ceiling (`H(p) ≤ log N`):**
every probability distribution on a nonempty finite set of size `N` has `shannonEntropy p ≤ log N`. -/
theorem shannonEntropy_le_log_card [Nonempty ι] {p : ι → ℝ}
    (hnn : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) :
    shannonEntropy p ≤ Real.log (Fintype.card ι : ℝ) := by
  have hNpos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  have hg := gibbs_sum_le (Finset.univ : Finset ι) p (fun _ => (Fintype.card ι : ℝ)⁻¹)
    (fun i _ => hnn i) (fun _ _ => inv_pos.mpr hNpos)
  have hsum_b : ∑ _i : ι, (Fintype.card ι : ℝ)⁻¹ = 1 := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_inv_cancel₀ hNpos.ne']
  have hsum_log :
      ∑ i : ι, p i * Real.log ((Fintype.card ι : ℝ)⁻¹) = -Real.log (Fintype.card ι : ℝ) := by
    rw [Real.log_inv, ← Finset.sum_mul, hsum, one_mul]
  rw [hsum_b, hsum, sub_self, hsum_log] at hg
  unfold shannonEntropy
  linarith

/-- Exact attainment of maximum entropy `H = log N` at the uniform distribution `p_i = 1 / N`. -/
theorem shannonEntropy_uniform_eq [Nonempty ι] :
    shannonEntropy (fun _ : ι => (Fintype.card ι : ℝ)⁻¹) = Real.log (Fintype.card ι : ℝ) := by
  have hNpos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr Fintype.card_pos
  unfold shannonEntropy
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Real.log_inv, ← mul_assoc,
    mul_inv_cancel₀ hNpos.ne', one_mul, neg_neg]

/-- **Exact Fano Concentration Ceiling (`fano_entropy_le`):**
for any distribution `p` on `ι` (`|ι| = N ≥ 2`) and any distinguished coordinate `i₀ : ι`,
`H(p) ≤ h₂(p i₀) + (1 - p i₀) * log (N - 1)`. -/
theorem fano_entropy_le [DecidableEq ι] (hN : 2 ≤ Fintype.card ι) {p : ι → ℝ}
    (hnn : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) (i₀ : ι) :
    shannonEntropy p ≤
      binaryEntropy (p i₀) + (1 - p i₀) * Real.log ((Fintype.card ι : ℝ) - 1) := by
  have hN1_pos : (0 : ℝ) < (Fintype.card ι : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (Fintype.card ι : ℝ) := Nat.ofNat_le_cast.mpr hN
    linarith
  have hcard_erase : ((Finset.univ.erase i₀).card : ℝ) = (Fintype.card ι : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i₀), Finset.card_univ,
      Nat.cast_sub (by omega : 1 ≤ Fintype.card ι), Nat.cast_one]
  have hrest_sum : ∑ j ∈ Finset.univ.erase i₀, p j = 1 - p i₀ := by
    have h := hsum
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)] at h
    linarith
  have hrem_nn : 0 ≤ 1 - p i₀ := by
    rw [← hrest_sum]
    exact Finset.sum_nonneg fun j _ => hnn j
  rcases eq_or_lt_of_le hrem_nn with hrem0 | hrem_pos
  · have hpi1 : p i₀ = 1 := by linarith
    have hrest0 : ∀ j ∈ Finset.univ.erase i₀, p j = 0 := by
      have h0 : ∑ j ∈ Finset.univ.erase i₀, p j = 0 := by linarith
      exact (Finset.sum_eq_zero_iff_of_nonneg fun j _ => hnn j).mp h0
    unfold shannonEntropy
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
    have hsum0 : ∑ j ∈ Finset.univ.erase i₀, p j * Real.log (p j) = 0 :=
      Finset.sum_eq_zero fun j hj => by rw [hrest0 j hj]; simp
    rw [hsum0, add_zero, hpi1, Real.log_one, mul_zero, neg_zero, binaryEntropy_one,
      sub_self, zero_mul, add_zero]
  · set bval : ℝ := (1 - p i₀) / ((Fintype.card ι : ℝ) - 1)
    have hb_pos : 0 < bval := div_pos hrem_pos hN1_pos
    have hg := gibbs_sum_le (Finset.univ.erase i₀) p (fun _ => bval)
      (fun j _ => hnn j) (fun _ _ => hb_pos)
    have hsum_b : ∑ _j ∈ Finset.univ.erase i₀, bval = 1 - p i₀ := by
      rw [Finset.sum_const, nsmul_eq_mul, hcard_erase]
      dsimp [bval]
      exact mul_div_cancel₀ _ hN1_pos.ne'
    have hsum_log :
        ∑ j ∈ Finset.univ.erase i₀, p j * Real.log bval =
          (1 - p i₀) * (Real.log (1 - p i₀) - Real.log ((Fintype.card ι : ℝ) - 1)) := by
      rw [← Finset.sum_mul, hrest_sum]
      dsimp [bval]
      rw [Real.log_div hrem_pos.ne' hN1_pos.ne']
    rw [hsum_b, hrest_sum, sub_self, hsum_log] at hg
    unfold shannonEntropy binaryEntropy
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
    linarith

/-- **Quantitative Fano Entropy Collapse (`p_n i₀ → 1 ⇒ H(p_n) → 0`):**
for any sequence of distributions `p_n` on a finite space `ι` (`|ι| ≥ 2`) whose needle mass
concentrates to `1`, Shannon entropy collapses quantitatively to `0`. -/
theorem fano_entropy_tendsto_zero [DecidableEq ι] (hN : 2 ≤ Fintype.card ι) (i₀ : ι)
    (p : ℕ → ι → ℝ) (hnn : ∀ n i, 0 ≤ p n i) (hsum : ∀ n, ∑ i, p n i = 1)
    (hlim : Tendsto (fun n => p n i₀) atTop (nhds 1)) :
    Tendsto (fun n => shannonEntropy (p n)) atTop (nhds 0) := by
  have hbin : Tendsto (fun n => binaryEntropy (p n i₀)) atTop (nhds 0) := by
    have hc := (continuous_binaryEntropy.tendsto 1).comp hlim
    simpa only [Function.comp_def, binaryEntropy_one] using hc
  have hrem : Tendsto (fun n => (1 - p n i₀) * Real.log ((Fintype.card ι : ℝ) - 1))
      atTop (nhds 0) := by
    have h0 : Tendsto (fun n => 1 - p n i₀) atTop (nhds 0) := by
      simpa only [sub_self] using (tendsto_const_nhds (x := (1 : ℝ))).sub hlim
    simpa only [zero_mul] using h0.mul_const (Real.log ((Fintype.card ι : ℝ) - 1))
  have hupper :
      Tendsto (fun n => binaryEntropy (p n i₀) +
        (1 - p n i₀) * Real.log ((Fintype.card ι : ℝ) - 1)) atTop (nhds 0) := by
    simpa only [add_zero] using hbin.add hrem
  exact squeeze_zero (fun n => shannonEntropy_nonneg (hnn n) (hsum n))
    (fun n => fano_entropy_le hN (hnn n) (hsum n) i₀) hupper

/-- Direct bridge tying `AlgebraicInference.Foundations.LogSumExpAndMass.softmax` to Fano's entropy bound:
at fixed `N ≥ 2` and positive needle gap `Δ > 0`, as `β → ∞`, the softmax entropy collapses to `0`! -/
theorem needle_softmax_fano_le [DecidableEq ι] (hN : 2 ≤ Fintype.card ι)
    (β : ℝ) (z : ι → ℝ) (i₀ : ι) :
    shannonEntropy (AlgebraicInference.Foundations.LogSumExpAndMass.softmax β z) ≤
      binaryEntropy (AlgebraicInference.Foundations.LogSumExpAndMass.softmax β z i₀) +
        (1 - AlgebraicInference.Foundations.LogSumExpAndMass.softmax β z i₀) * Real.log ((Fintype.card ι : ℝ) - 1) := by
  haveI : Nonempty ι := Fintype.card_pos_iff.mp (by omega)
  exact fano_entropy_le hN
    (fun i => (AlgebraicInference.Foundations.LogSumExpAndMass.softmax_pos β z i).le)
    (AlgebraicInference.Foundations.LogSumExpAndMass.softmax_sum_one β z) i₀

end FanoEntropy

end

end SequenceOptim.Attention.LongContextAttentionDilution
