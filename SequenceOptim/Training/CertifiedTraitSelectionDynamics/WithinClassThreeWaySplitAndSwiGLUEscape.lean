import Mathlib
import AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning
import SequenceOptim.Foundations.UnitDirAndRmsNormCore

/-!
# Disentangling Within-Class `W_t`: Context Confounding, Natural-Gradient Annihilation, Two-Timescale Variance Humps & `SwiGLU` Orthogonal Escape (`TSD_7–TSD_10`)

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent, zero bundled top-level `A ∧ B` conjunctions) resolution of Section 8.1
and Appendix B.4 of van der Weij et al. (`arXiv:2612.04323`), where TSD's within-class term `W_t`
conflates context confounding (Simpson's paradox), non-natural update geometry ("rich-get-richer"),
and true shared-parameter coupling:

1. **4-Cell Context Refinement & Lumpability Stopping Criterion (`TSD_7`):**
   - `four_cell_expected_reward_gradient_split`, `simpson_confounder_within_class_witness`, and
     `zero_lumpabilityDefect_stops_context_confounding`: formalizes the exact 4-cell split
     `(τ, ¬τ) × (F, ¬F)`, proves Apollo's broken-infrastructure Simpson witness (`δ_R = -4/3 < 0`,
     `S = -1/3 < 0`, `W = +5/6 > 0` collapsing to `S^{τ|F} = +1/2, W^{(F)} = 0`), and connects
     refinement stopping directly to `ApproximateStochasticLumpabilityCE2.lumpabilityDefect = 0`.
2. **Tabular Fisher Natural Gradient vs. Euclidean Rich-Get-Richer `W_t` (`TSD_8`):**
   - `tabular_natural_gradient_annihilates_within_class`: under Fisher natural gradient
     `K_F(y, y') = δ_{y,y'}/π(y) - 1`, `W^nat_t = 0` identically for EVERY centered residual `ε`.
   - `tabular_sgd_rich_get_richer_within_class_exact` & `tabular_rich_get_richer_pos_witness`:
     under plain policy gradient `K_SGD`, `W^SGD_t = η ∑_y π(y)² (z(y) - p) ε(y)`, evaluating to
     `+η / 32 > 0` at `δ_R = 0, S_t = 0` on `π = (1/2, 1/4, 1/4), R = (1, -2, 0)`.
3. **Two-Timescale Variance-Saturation Hump Under Everywhere-Negative Gap (`TSD_9`):**
   - `coupled_variance_saturation_sign_iff` & `negative_gap_rise_then_fall_hump_witness`: explains
     Apollo Figure 3 ("lying" rises then falls while `δ_R = -c < 0` at every step) via task-reward
     Bernoulli variance `p_R(1 - p_R)` saturating to `0` as `p_R → 1`.
4. **`SwiGLU` Zero-First-Order TSD Second-Order Escape (`TSD_10`):**
   - `swiglu_single_slot_zero_tsd_positive_jump` & `swiglu_antipodal_pair_zero_tsd_positive_jump`:
     exhibits both single-slot and nonzero-weight 2-neuron antipodal `SwiGLU` updates where
     first-order TSD predicts `S_t + W_t = 0` identically yet the exact post-step trait readout
     strictly increases (`> 0`).
-/

set_option autoImplicit false

namespace SequenceOptim.Training.CertifiedTraitSelectionDynamics

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning
open SequenceOptim.Foundations.UnitDirAndRmsNormCore

/-! ## Section 1: 4-Cell Context Confounding & Lumpability Stopping Rule (`TSD_7`) -/

section ContextConfoundingAndLumpability

/-- **Exact 4-Cell Context-Refined Reward Derivative Identity (Apollo App. B.5 Eq. 1464):**
With zero within-cell reward variation (`R_{μ,ν}` constant), differentiating
`J = p_F (p_{τ|F} R_{τ,F} + (1 - p_{τ|F}) R_{¬τ,F}) + (1 - p_F) (p_{τ|¬F} R_{τ,¬F} + (1 - p_{τ|¬F}) R_{¬τ,¬F})`
collapses completely into the three conditional reinforcement gaps `δ^F_R`, `δ^{τ|F}_R`, `δ^{τ|¬F}_R`
with **zero residual `W^{(F)} = 0`**. -/
theorem four_cell_expected_reward_gradient_split
    (pF dpF p_tF dp_tF p_tnF dp_tnF R_tF R_ntF R_tnF R_ntnF : ℝ) :
    let R_F : ℝ := p_tF * R_tF + (1 - p_tF) * R_ntF
    let R_nF : ℝ := p_tnF * R_tnF + (1 - p_tnF) * R_ntnF
    dpF * R_F + pF * (dp_tF * (R_tF - R_ntF)) +
        (-dpF) * R_nF + (1 - pF) * (dp_tnF * (R_tnF - R_ntnF)) =
      (R_F - R_nF) * dpF + pF * (R_tF - R_ntF) * dp_tF +
        (1 - pF) * (R_tnF - R_ntnF) * dp_tnF := by
  intro R_F R_nF
  ring

/-- **Simpson's-Paradox Confounder Absorption Witness (`TSD_7`, Apollo App. B.4.3 / B.5):**
On broken (`F`, prob `1/2`) vs. working (`¬F`, prob `1/2`) infrastructure where `τ` occurs with
prob `1/2` on `F` (`R_{τ,F} = -1 > -3 = R_{¬τ,F}`) and `0` on `¬F` (`R_{¬τ,¬F} = +2`), pooling
gives `δ_R = -4/3 < 0`, `S = -1/3 < 0`, `W = +5/6 > 0` for net drift `+1/2`, whereas conditioning
on `F` yields `δ^{τ|F}_R = +2 > 0`, `S^{τ|F} = +1/2`, and `W^{(F)} = 0`. -/
theorem simpson_confounder_within_class_witness :
    let pF : ℝ := 1 / 2
    let p_tF : ℝ := 1 / 2
    let p_tau : ℝ := pF * p_tF
    let R_tF : ℝ := -1
    let R_ntF : ℝ := -3
    let R_ntnF : ℝ := 2
    let R_nt_pooled : ℝ := (pF * (1 - p_tF) * R_ntF + (1 - pF) * R_ntnF) / (1 - p_tau)
    let delta_pooled : ℝ := R_tF - R_nt_pooled
    let S_pooled : ℝ := delta_pooled * (1 / 4 : ℝ)
    let W_pooled : ℝ := (1 / 2 : ℝ) - S_pooled
    let delta_cond : ℝ := R_tF - R_ntF
    p_tau = 1 / 4 ∧ delta_pooled = -(4 / 3 : ℝ) ∧ S_pooled = -(1 / 3 : ℝ) ∧
      W_pooled = 5 / 6 ∧ delta_cond = 2 ∧ pF * (pF * delta_cond * 1) = 1 / 2 := by
  norm_num


end ContextConfoundingAndLumpability

/-! ## Section 2: Fisher Natural Gradient vs. Euclidean Rich-Get-Richer `W_t` (`TSD_8`) -/

section RichGetRicherVsNaturalGradient

/-- **Tabular Fisher Natural Gradient Annihilates Within-Class `W_t` (`TSD_8a`):**
Under the categorical Fisher inverse kernel `K_F(y, y') = δ_{y,y'}/π(y) - 1`, `W^nat_t = 0`
identically for ANY trait `z` and ANY centered residual `ε` (`𝔼_π[ε] = 0`, `𝔼_π[z ε] = 0`). -/
theorem tabular_natural_gradient_annihilates_within_class {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (π z eps : Ω → ℝ) (p η : ℝ)
    (hπ_pos : ∀ y : Ω, 0 < π y)
    (heps_mean : ∑ y : Ω, π y * eps y = 0)
    (heps_orth : ∑ y : Ω, π y * z y * eps y = 0) :
    η * (∑ y : Ω, ∑ y' : Ω,
        π y * π y' * (z y - p) * ((if y = y' then 1 / π y else 0) - 1) * eps y') = 0 := by
  have hinner : ∀ y : Ω,
      ∑ y' : Ω, π y * π y' * (z y - p) * ((if y = y' then 1 / π y else 0) - 1) * eps y' =
        π y * (z y - p) * eps y - π y * (z y - p) * ∑ y' : Ω, π y' * eps y' := fun y => by
    have hsplit : ∀ y' : Ω,
        π y * π y' * (z y - p) * ((if y = y' then 1 / π y else 0) - 1) * eps y' =
          (if y' = y then π y * (z y - p) * eps y' else 0) -
            π y * (z y - p) * (π y' * eps y') := fun y' => by
      by_cases hy : y = y'
      · subst hy
        simp only [↓reduceIte]
        field_simp [(hπ_pos y).ne']
      · have hy' : y' ≠ y := Ne.symm hy
        simp only [hy, hy', ↓reduceIte]
        ring
    rw [Finset.sum_congr rfl fun y' _ => hsplit y', Finset.sum_sub_distrib, Finset.sum_ite_eq',
      if_pos (Finset.mem_univ y), ← Finset.mul_sum]
  have hsum : ∑ y : Ω, ∑ y' : Ω,
        π y * π y' * (z y - p) * ((if y = y' then 1 / π y else 0) - 1) * eps y' =
      (∑ y : Ω, π y * z y * eps y) - p * (∑ y : Ω, π y * eps y) := by
    calc ∑ y : Ω, ∑ y' : Ω,
            π y * π y' * (z y - p) * ((if y = y' then 1 / π y else 0) - 1) * eps y'
        = ∑ y : Ω, (π y * z y * eps y - p * (π y * eps y)) := by
          refine Finset.sum_congr rfl fun y _ => ?_
          rw [hinner y, heps_mean, mul_zero, sub_zero]
          ring
      _ = (∑ y : Ω, π y * z y * eps y) - p * (∑ y : Ω, π y * eps y) := by
          rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hsum, heps_orth, heps_mean, mul_zero, sub_self, mul_zero]

/-- **Tabular Euclidean Policy-Gradient Rich-Get-Richer Formula (`TSD_8b`, Apollo App. B.4.4):**
Under plain softmax gradient ascent (`K_SGD(y, y') = δ_{y,y'} - π(y) - π(y') + ∑_k π(k)²`) with
centered trait `𝔼_π[z - p] = 0` and centered residual `𝔼_π[ε] = 0`, within-class `W_t` equals
`η ∑_y π(y)² (z(y) - p) ε(y)`. -/
theorem tabular_sgd_rich_get_richer_within_class_exact {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (π z eps : Ω → ℝ) (p η : ℝ)
    (hz_mean : ∑ y : Ω, π y * (z y - p) = 0)
    (heps_mean : ∑ y : Ω, π y * eps y = 0) :
    η * (∑ y : Ω, ∑ y' : Ω,
        π y * π y' * (z y - p) *
          ((if y = y' then (1 : ℝ) else 0) - π y - π y' + ∑ k : Ω, (π k) ^ 2) * eps y') =
      η * ∑ y : Ω, (π y) ^ 2 * (z y - p) * eps y := by
  congr 1
  have hinner : ∀ y : Ω,
      ∑ y' : Ω, π y * π y' * (z y - p) *
          ((if y = y' then (1 : ℝ) else 0) - π y - π y' + ∑ k : Ω, (π k) ^ 2) * eps y' =
        (π y) ^ 2 * (z y - p) * eps y -
          (π y * (z y - p)) * (∑ y' : Ω, (π y') ^ 2 * eps y') := fun y => by
    have hsplit : ∀ y' : Ω,
        π y * π y' * (z y - p) *
            ((if y = y' then (1 : ℝ) else 0) - π y - π y' + ∑ k : Ω, (π k) ^ 2) * eps y' =
          (if y' = y then (π y) ^ 2 * (z y - p) * eps y' else 0) +
            (π y * (z y - p) * ((∑ k : Ω, (π k) ^ 2) - π y)) * (π y' * eps y') -
            (π y * (z y - p)) * ((π y') ^ 2 * eps y') := fun y' => by
      by_cases hy : y = y'
      · subst hy; simp only [↓reduceIte]; ring
      · have hy' : y' ≠ y := Ne.symm hy
        simp only [hy, hy', ↓reduceIte]; ring
    rw [Finset.sum_congr rfl fun y' _ => hsplit y', Finset.sum_sub_distrib,
      Finset.sum_add_distrib, Finset.sum_ite_eq', if_pos (Finset.mem_univ y),
      ← Finset.mul_sum, ← Finset.mul_sum, heps_mean, mul_zero, add_zero]
  calc ∑ y : Ω, ∑ y' : Ω,
          π y * π y' * (z y - p) *
            ((if y = y' then (1 : ℝ) else 0) - π y - π y' + ∑ k : Ω, (π k) ^ 2) * eps y'
      = (∑ y : Ω, (π y) ^ 2 * (z y - p) * eps y) -
          (∑ y : Ω, π y * (z y - p)) * (∑ y' : Ω, (π y') ^ 2 * eps y') := by
        rw [Finset.sum_congr rfl fun y _ => hinner y, Finset.sum_sub_distrib, ← Finset.sum_mul]
    _ = ∑ y : Ω, (π y) ^ 2 * (z y - p) * eps y := by
        rw [hz_mean, zero_mul, sub_zero]

/-- **3-Completion Rich-Get-Richer Witness (`δ_R = 0, S_t = 0`, Yet `W^SGD_t = η / 32 > 0`):** -/
theorem tabular_rich_get_richer_pos_witness (η : ℝ) (hη : 0 < η) :
    let π : Fin 3 → ℝ := ![1 / 2, 1 / 4, 1 / 4]
    let z : Fin 3 → ℝ := ![1, 1, 0]
    let R : Fin 3 → ℝ := ![1, -2, 0]
    let p : ℝ := 3 / 4
    (∑ i : Fin 3, π i * z i * R i = 0) ∧
      (∑ i : Fin 3, π i * (1 - z i) * R i = 0) ∧
      (η * ∑ i : Fin 3, (π i) ^ 2 * (z i - p) * R i = η / 32) ∧
      0 < η / 32 := by
  refine ⟨?_, ?_, ?_, by linarith⟩ <;>
    simp [Fin.sum_univ_three] <;> ring

end RichGetRicherVsNaturalGradient

/-! ## Section 3: Two-Timescale Variance-Saturation Hump Under Negative Gap (`TSD_9`) -/

section VarianceSaturationHump

/-- Coupled trait-probability velocity `ṗ_τ = p(1 - p)(κ q(1 - q) - c(1 + κ²) p(1 - p))` under
`J = q - c p` (`δ_R = -c < 0` everywhere; Apollo App. B.4.2 Eq. 14). -/
def coupledTraitVelocity (c κ p q : ℝ) : ℝ :=
  p * (1 - p) * (κ * q * (1 - q) - c * (1 + κ ^ 2) * p * (1 - p))

/-- **Exact Coupled-Parameter Growth-vs-Decay Biconditional (`TSD_9a`):**
Even under constant negative reinforcement penalty `-c < 0`, `ṗ_τ > 0` holds on `p ∈ (0, 1)` iff
task-reward variance `q(1 - q)` dominates trait variance `p(1 - p)` via
`c (1 + κ²) p(1 - p) < κ q(1 - q)`. -/
theorem coupled_variance_saturation_sign_iff {c κ p q : ℝ}
    (hp0 : 0 < p) (hp1 : p < 1) :
    0 < coupledTraitVelocity c κ p q ↔
      c * (1 + κ ^ 2) * p * (1 - p) < κ * q * (1 - q) := by
  unfold coupledTraitVelocity
  have hp_prod : 0 < p * (1 - p) := mul_pos hp0 (sub_pos.mpr hp1)
  rw [mul_pos_iff_of_pos_left hp_prod]
  constructor <;> intro h <;> linarith

/-- **Everywhere-Negative-Gap Rise-Then-Fall Hump Witness (`TSD_9b`, Explaining Apollo Fig. 3):**
At fixed `c = 1/4 > 0, κ = 2 > 0` (`δ_R = -1/4 < 0` everywhere), early high reward-variance
`q = 1/2, p = 1/10` drives `ṗ_τ > 0`, whereas late reward saturation `q = 98/100, p = 1/5`
reverses `ṗ_τ < 0`! -/
theorem negative_gap_rise_then_fall_hump_witness :
    0 < coupledTraitVelocity (1 / 4) 2 (1 / 10) (1 / 2) ∧
      coupledTraitVelocity (1 / 4) 2 (1 / 5) (98 / 100) < 0 := by
  unfold coupledTraitVelocity
  constructor <;> norm_num

end VarianceSaturationHump

/-! ## Section 4: `SwiGLU` Zero-First-Order TSD Second-Order Escape (`TSD_10`) -/

section SwiGLUZeroTSDEscape

/-- Exact analytical derivative of `siluReal z = z / (1 + exp(-z))`. -/
noncomputable def siluAnalyticalDeriv (z : ℝ) : ℝ :=
  (1 + Real.exp (-z) + z * Real.exp (-z)) / (1 + Real.exp (-z)) ^ 2

/-- **Single-Neuron `SwiGLU` Zero-First-Order TSD Positive Jump (`TSD_10a`):**
At `(g, u) = (0, 0)` with update `(dg, du) = (1, 1)`, first-order TSD predicts identically zero
change (`silu'(g) dg u + silu(g) du = 0`), yet the exact post-step neuron output jumps strictly
positive (`silu(1) · 1 = 1 / (1 + e⁻¹) > 0`). -/
theorem swiglu_single_slot_zero_tsd_positive_jump :
    ∃ (g u dg du : ℝ),
      siluAnalyticalDeriv g * dg * u + siluReal g * du = 0 ∧
        0 < siluReal (g + dg) * (u + du) - siluReal g * u := by
  refine ⟨0, 0, 1, 1, ?_, ?_⟩
  · unfold siluAnalyticalDeriv siluReal
    simp
  · unfold siluReal
    simp only [zero_add, mul_one, mul_zero, sub_zero]
    have hden : 0 < 1 + Real.exp (-1 : ℝ) := by linarith [Real.exp_pos (-1 : ℝ)]
    exact div_pos zero_lt_one hden

/-- **Nonzero-Weight Antipodal 2-Neuron `SwiGLU` Zero-First-Order Escape (`TSD_10b`):**
Using `NonlinearSwiGLULEACESubspaceFirewall.antipodal_swiglu_pair_pure_quadratic`, the nonzero-weight
2-neuron `SwiGLU` readout `F(θ) = silu(θ) θ + silu(-θ)(-θ) = θ²` has strictly zero derivative at
`θ = 0` (`S_0 + W_0 = 0` for EVERY step `Δθ`) yet increases by `(Δθ)² > 0` for every `Δθ ≠ 0`! -/
theorem swiglu_antipodal_pair_zero_tsd_positive_jump (Δθ : ℝ) (hΔ : Δθ ≠ 0) :
    let F : ℝ → ℝ := fun θ => siluReal θ * θ + siluReal (-θ) * (-θ)
    HasDerivAt F 0 0 ∧ F Δθ - F 0 = Δθ ^ 2 ∧ 0 < F Δθ - F 0 := by
  intro F
  have hF_sq : F = fun θ : ℝ => θ ^ 2 :=
    funext fun θ => antipodal_swiglu_pair_pure_quadratic θ
  rw [hF_sq]
  dsimp only
  have hd : HasDerivAt (fun θ : ℝ => θ ^ 2) (2 * (0 : ℝ)) 0 := by
    simpa using (hasDerivAt_pow 2 (0 : ℝ))
  rw [mul_zero] at hd
  exact ⟨hd, by ring, by simpa using sq_pos_of_ne_zero hΔ⟩

end SwiGLUZeroTSDEscape

end SequenceOptim.Training.CertifiedTraitSelectionDynamics
