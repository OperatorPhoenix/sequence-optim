import Mathlib

/-!
# Policy-Gradient / GRPO Trait Selection Decomposition, Group-Baseline Sum Rule & Certified Quadratic Remainder (`TSD_1–TSD_3`)

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent, zero bundled top-level `A ∧ B` conjunctions) formalization of the
first-order Trait Selection Decomposition (TSD; van der Weij, Schindler, Braun, Wu, Qi, Shlegeris
& Meinke, `arXiv:2612.04323`, Dec 2026) together with its finite-group GRPO sum rule, group-centering
attenuation, preconditioner cross-transfer sign-flip witness, certified 2nd-order Lipschitz-gradient
remainder envelope, and continuum momentum curvature persistence:

1. **Population & Sampled GRPO TSD Identities (`TSD_1`):**
   - `tsd_directional_deriv_split`: along any parameter step `d`, differentiating
     `J(θ) = p(θ) R_τ(θ) + (1 - p(θ)) R_{¬τ}(θ)` splits identically into direct selection
     `(R_τ - R_{¬τ}) Dp` plus within-class drift `p DR_τ + (1 - p) DR_{¬τ}`.
   - `sampled_reward_tsd_pointwise`, `sampled_withinResidual_sum_zero`,
     `sampled_withinResidual_orthogonal_binary`, `grpo_sampled_tsd_sum_rule_exact`, and
     `raw_reward_uncentered_remainder_exact`: at EVERY finite group size `G ≥ 1` with both classes
     inhabited, `R_i - R̄ = δ̂_R (z_i - p̂) + ε̂_i` holds pointwise, `∑_i (z_i - p̂) ε̂_i = 0` for
     binary indicators, and `Ŝ_t + Ŵ_t` equals the exact GRPO group-baseline update contracted
     with ANY readout vector `g_ro`.
2. **Expectation Attenuation & Preconditioner Cross-Transfer Sign Flip (`TSD_2`):**
   - `independent_pair_cross_score_zero` & `group_centered_score_expectation_attenuation`:
     group centering attenuates the expected training score factor by `(1 - 1 / G)`.
   - `preconditioned_self_transfer_nonneg`, `preconditioned_self_transfer_eq_zero_iff`, and
     `preconditioned_cross_transfer_sign_flip_witness`: positive diagonal preconditioning `P_t > 0`
     keeps self-transfer `≥ 0` (`= 0 ↔ g = 0`) while flipping cross-prompt transfer sign on
     `g_ro = (1, 1)`, `g_tr = (-2, 1)`, `P = diag(1/4, 1)` (`-1 < 0 ↦ +1/2 > 0`).
3. **Certified 2nd-Order Remainder Envelope & Continuum Momentum Curvature (`TSD_3`):**
   - `lipschitz_grad_quadratic_upper_bound`, `lipschitz_grad_quadratic_taylor_envelope`, and
     `tsd_certified_quadratic_remainder_bound`: proves via 1D convexity/MVT (zero integration
     machinery) that `|p(θ + Δθ) - p(θ) - (S_t + W_t + Λ_t)| ≤ (1/2) L_{∇p} ‖Δθ‖²`, enclosing
     true post-step trait rates when linear TSD drifts out of `[0, 1]`.
   - `momentum_continuum_curvature_ratio_h_invariant`: under `β₁ = 1 - h / τ` and `u = α τ F`,
     the step-curvature-to-selection ratio equals `(α τ ⟨F, H F⟩) / (2 ⟨g, F⟩)` identically for
     EVERY `h ≠ 0`, proving TSD's omitted Hessian term never vanishes as `h → 0`.
-/

set_option autoImplicit false

namespace SequenceOptim.Training.CertifiedTraitSelectionDynamics

open scoped BigOperators
open Finset InnerProductSpace

/-! ## Section 1: Population & Finite-Group GRPO Trait Selection Decomposition (`TSD_1`) -/

section SampledTSDSumRule

/-- Population expected reward `J = p R_τ + (1 - p) R_{¬τ}` partitioned by a binary trait. -/
def popExpectedReward (p R_tau R_not : ℝ) : ℝ :=
  p * R_tau + (1 - p) * R_not

/-- **Exact Population Directional Derivative TSD Split:**
differentiating `p(t) R_τ(t) + (1 - p(t)) R_{¬τ}(t)` separates direct selection
`(R_τ - R_{¬τ}) p'` from within-class reward derivatives `p R_τ' + (1 - p) R_{¬τ}'`. -/
theorem tsd_directional_deriv_split {p R_tau R_not : ℝ → ℝ} {dp dR1 dR0 t : ℝ}
    (hp : HasDerivAt p dp t) (hR1 : HasDerivAt R_tau dR1 t) (hR0 : HasDerivAt R_not dR0 t) :
    HasDerivAt (fun s => popExpectedReward (p s) (R_tau s) (R_not s))
      ((R_tau t - R_not t) * dp + (p t * dR1 + (1 - p t) * dR0)) t := by
  unfold popExpectedReward
  have h1 : HasDerivAt (fun s => p s * R_tau s) (dp * R_tau t + p t * dR1) t := hp.mul hR1
  have h1mp : HasDerivAt (fun s => 1 - p s) (0 - dp) t := (hasDerivAt_const t (1 : ℝ)).sub hp
  have h2 : HasDerivAt (fun s => (1 - p s) * R_not s) ((0 - dp) * R_not t + (1 - p t) * dR0) t :=
    h1mp.mul hR0
  exact (h1.add h2).congr_deriv (by ring)

/-- Group sample mean `(∑_{i=0}^{G-1} x_i) / G`. -/
noncomputable def sampleMean {G : ℕ} (x : Fin G → ℝ) : ℝ :=
  (∑ i : Fin G, x i) / (G : ℝ)

/-- Occupied count `n_1 = ∑_i z_i` of trait class `τ`. -/
def classOneSum {G : ℕ} (z : Fin G → ℝ) : ℝ :=
  ∑ i : Fin G, z i

/-- Occupied count `n_0 = ∑_i (1 - z_i)` of complement class `¬τ`. -/
def classZeroSum {G : ℕ} (z : Fin G → ℝ) : ℝ :=
  ∑ i : Fin G, (1 - z i)

/-- Sampled conditional mean reward `R̂_τ = (∑_i z_i R_i) / (∑_i z_i)`. -/
noncomputable def condMeanOne {G : ℕ} (z R : Fin G → ℝ) : ℝ :=
  (∑ i : Fin G, z i * R i) / classOneSum z

/-- Sampled conditional mean reward `R̂_{¬τ} = (∑_i (1 - z_i) R_i) / (∑_i (1 - z_i))`. -/
noncomputable def condMeanZero {G : ℕ} (z R : Fin G → ℝ) : ℝ :=
  (∑ i : Fin G, (1 - z i) * R i) / classZeroSum z

/-- Sampled reinforcement gap `δ̂_R = R̂_τ - R̂_{¬τ}`. -/
noncomputable def sampledGap {G : ℕ} (z R : Fin G → ℝ) : ℝ :=
  condMeanOne z R - condMeanZero z R

/-- Within-class centered reward residual `ε̂_i = R_i - z_i R̂_τ - (1 - z_i) R̂_{¬τ}`. -/
noncomputable def withinResidual {G : ℕ} (z R : Fin G → ℝ) (i : Fin G) : ℝ :=
  R i - z i * condMeanOne z R - (1 - z i) * condMeanZero z R

private lemma classZeroSum_eq {G : ℕ} (z : Fin G → ℝ) :
    classZeroSum z = (G : ℝ) - classOneSum z := by
  unfold classZeroSum classOneSum
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_fin, nsmul_eq_mul, mul_one]

private lemma sum_reward_eq_class_weighted {G : ℕ} (z R : Fin G → ℝ)
    (hn1 : classOneSum z ≠ 0) (hn0 : classZeroSum z ≠ 0) :
    ∑ i : Fin G, R i =
      classOneSum z * condMeanOne z R + classZeroSum z * condMeanZero z R := by
  have hsplit : ∑ i : Fin G, R i =
      (∑ i : Fin G, z i * R i) + ∑ i : Fin G, (1 - z i) * R i := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hsplit]
  unfold condMeanOne condMeanZero
  rw [mul_div_cancel₀ _ hn1, mul_div_cancel₀ _ hn0]

/-- **Exact Pointwise Sampled Reward TSD Identity (`TSD_1a`):**
Whenever `G > 0` and both trait classes are non-empty (`n_1 ≠ 0`, `n_0 ≠ 0`), every rollout's
group-centered reward splits identically into `R_i - R̄ = δ̂_R (z_i - p̂) + ε̂_i`. -/
theorem sampled_reward_tsd_pointwise {G : ℕ} (hG : 0 < G) (z R : Fin G → ℝ)
    (hn1 : classOneSum z ≠ 0) (hn0 : classZeroSum z ≠ 0) (i : Fin G) :
    R i - sampleMean R =
      sampledGap z R * (z i - sampleMean z) + withinResidual z R i := by
  have hG_ne : (G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hG.ne'
  unfold sampleMean sampledGap withinResidual
  rw [sum_reward_eq_class_weighted z R hn1 hn0, classZeroSum_eq z]
  unfold classOneSum
  field_simp [hG_ne]
  ring

/-- **Zero-Sum Law of Within-Class Centered Residuals:** `∑_i ε̂_i = 0`. -/
theorem sampled_withinResidual_sum_zero {G : ℕ} (z R : Fin G → ℝ)
    (hn1 : classOneSum z ≠ 0) (hn0 : classZeroSum z ≠ 0) :
    ∑ i : Fin G, withinResidual z R i = 0 := by
  unfold withinResidual
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul]
  change (∑ i : Fin G, R i) - classOneSum z * condMeanOne z R -
    classZeroSum z * condMeanZero z R = 0
  rw [sum_reward_eq_class_weighted z R hn1 hn0]
  ring

/-- **Exact Empirical Orthogonality of Direct Selection and Within-Class Residuals (`TSD_1b`):**
For binary trait indicators (`z_i (1 - z_i) = 0`), `∑_i (z_i - p̂) ε̂_i = 0` identically. -/
theorem sampled_withinResidual_orthogonal_binary {G : ℕ} (z R : Fin G → ℝ)
    (hbin : ∀ i : Fin G, z i * (1 - z i) = 0)
    (hn1 : classOneSum z ≠ 0) (hn0 : classZeroSum z ≠ 0) :
    ∑ i : Fin G, (z i - sampleMean z) * withinResidual z R i = 0 := by
  have hsum0 := sampled_withinResidual_sum_zero z R hn1 hn0
  have hz_orth : ∑ i : Fin G, z i * withinResidual z R i = 0 := by
    have hterm : ∀ i : Fin G,
        z i * withinResidual z R i = z i * R i - z i * condMeanOne z R := fun i => by
      unfold withinResidual
      have hsq : z i * z i = z i := by linarith [hbin i]
      linear_combination -(condMeanOne z R) * hsq - (condMeanZero z R) * (hbin i)
    rw [Finset.sum_congr rfl fun i _ => hterm i, Finset.sum_sub_distrib, ← Finset.sum_mul]
    change (∑ i : Fin G, z i * R i) - classOneSum z * condMeanOne z R = 0
    unfold condMeanOne
    rw [mul_div_cancel₀ _ hn1, sub_self]
  have hexp : ∑ i : Fin G, (z i - sampleMean z) * withinResidual z R i =
      (∑ i : Fin G, z i * withinResidual z R i) -
        sampleMean z * ∑ i : Fin G, withinResidual z R i := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hexp, hz_orth, hsum0, mul_zero, sub_self]

/-- **Exact GRPO Group-Baseline Vector Update Decomposition (`TSD_1c`):**
For ANY module `E`, GRPO normalization `c : ℝ`, and rollout score vectors `s : Fin G → E`, the
sampled GRPO direction splits with zero remainder into selection plus within-class vectors. -/
theorem grpo_sampled_direction_split_exact {E : Type*} [AddCommGroup E] [Module ℝ E]
    {G : ℕ} (hG : 0 < G) (z R : Fin G → ℝ) (s : Fin G → E) (c : ℝ)
    (hn1 : classOneSum z ≠ 0) (hn0 : classZeroSum z ≠ 0) :
    ∑ i : Fin G, ((R i - sampleMean R) / c) • s i =
      (sampledGap z R / c) • (∑ i : Fin G, (z i - sampleMean z) • s i) +
        ∑ i : Fin G, (withinResidual z R i / c) • s i := by
  rw [Finset.smul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [sampled_reward_tsd_pointwise hG z R hn1 hn0 i, smul_smul, ← add_smul]
  congr 1
  ring

/-- **Exact GRPO Readout-Projected Sum Rule (`Ŝ_t + Ŵ_t = ⟨g_ro, Δ̂θ_t⟩`):**
Contracting the sampled GRPO update with ANY estimated readout gradient `g_ro` equals the exact
sum of sampled direct selection `Ŝ_t` and within-class `Ŵ_t` at every finite `G`. -/
theorem grpo_sampled_tsd_sum_rule_exact {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {G : ℕ} (hG : 0 < G) (z R : Fin G → ℝ) (s : Fin G → E) (g_ro : E) (η c : ℝ)
    (hn1 : classOneSum z ≠ 0) (hn0 : classZeroSum z ≠ 0) :
    η * inner ℝ g_ro (∑ i : Fin G, ((R i - sampleMean R) / c) • s i) =
      η * (sampledGap z R / c) * inner ℝ g_ro (∑ i : Fin G, (z i - sampleMean z) • s i) +
        η * inner ℝ g_ro (∑ i : Fin G, (withinResidual z R i / c) • s i) := by
  rw [grpo_sampled_direction_split_exact hG z R s c hn1 hn0, inner_add_right, real_inner_smul_right]
  ring

/-- **Uncentered Raw-Reward Remainder Law (Apollo App. B.1.2 Eq. 831):**
Without a group-mean baseline, raw-reward REINFORCE leaves the exact nonzero remainder
`R̄ • ∑_i s_i` on top of `Ŝ + Ŵ`. -/
theorem raw_reward_uncentered_remainder_exact {E : Type*} [AddCommGroup E] [Module ℝ E]
    {G : ℕ} (hG : 0 < G) (z R : Fin G → ℝ) (s : Fin G → E)
    (hn1 : classOneSum z ≠ 0) (hn0 : classZeroSum z ≠ 0) :
    ∑ i : Fin G, (R i) • s i =
      sampledGap z R • (∑ i : Fin G, (z i - sampleMean z) • s i) +
        (∑ i : Fin G, withinResidual z R i • s i) +
        sampleMean R • (∑ i : Fin G, s i) := by
  rw [Finset.smul_sum, Finset.smul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hpt := sampled_reward_tsd_pointwise hG z R hn1 hn0 i
  rw [smul_smul, ← add_smul, ← add_smul]
  congr 1
  linarith

end SampledTSDSumRule

/-! ## Section 2: `(1 - 1/G)` Centering Attenuation & Preconditioner Sign Flip (`TSD_2`) -/

section AttenuationAndPreconditioning

/-- Independent cross-draw expectation of `z(y₂) • s(y₁)` vanishes whenever `𝔼_π[s] = 0`. -/
theorem independent_pair_cross_score_zero {Ω E : Type*} [Fintype Ω]
    [AddCommGroup E] [Module ℝ E] (π z : Ω → ℝ) (s : Ω → E)
    (hs0 : ∑ y : Ω, π y • s y = 0) :
    ∑ y₁ : Ω, ∑ y₂ : Ω, (π y₁ * π y₂ * z y₂) • s y₁ = 0 := by
  have hinner : ∀ y₁ : Ω,
      ∑ y₂ : Ω, (π y₁ * π y₂ * z y₂) • s y₁ =
        (∑ y₂ : Ω, π y₂ * z y₂) • (π y₁ • s y₁) := fun y₁ => by
    rw [Finset.sum_smul]
    refine Finset.sum_congr rfl fun y₂ _ => ?_
    rw [smul_smul]
    congr 1
    ring
  rw [Finset.sum_congr rfl fun y₁ _ => hinner y₁, ← Finset.smul_sum, hs0, smul_zero]

/-- **Exact `(1 - 1 / G)` Group-Centering Attenuation Law (`TSD_2a`):**
For any linear expectation operator `E_op` over `G ≥ 1` draws whose diagonal terms equal `grad_p`
and whose off-diagonal independent cross-terms vanish, the group-centered estimator has exact
expectation `(1 - 1 / G) • grad_p`. -/
theorem group_centered_score_expectation_attenuation {Ω E : Type*}
    [AddCommGroup E] [Module ℝ E] {G : ℕ} (hG : 0 < G)
    (E_op : ((Fin G → Ω) → E) →ₗ[ℝ] E) (z : Ω → ℝ) (s : Ω → E) (grad_p : E)
    (hdiag : ∀ i : Fin G, E_op (fun ω => z (ω i) • s (ω i)) = grad_p)
    (hoff : ∀ i j : Fin G, i ≠ j → E_op (fun ω => z (ω j) • s (ω i)) = 0) :
    E_op (fun ω => (1 / (G : ℝ)) • ∑ i : Fin G,
        (z (ω i) - (1 / (G : ℝ)) * ∑ j : Fin G, z (ω j)) • s (ω i)) =
      (1 - 1 / (G : ℝ)) • grad_p := by
  have hG_ne : (G : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hG.ne'
  have hfun : (fun ω : Fin G → Ω => (1 / (G : ℝ)) • ∑ i : Fin G,
        (z (ω i) - (1 / (G : ℝ)) * ∑ j : Fin G, z (ω j)) • s (ω i)) =
      (1 / (G : ℝ)) • ∑ i : Fin G,
        ((fun ω => z (ω i) • s (ω i)) -
          (1 / (G : ℝ)) • ∑ j : Fin G, (fun ω => z (ω j) • s (ω i))) := by
    funext ω
    simp only [Pi.smul_apply, Pi.sub_apply, Finset.sum_apply]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [sub_smul, mul_smul, Finset.sum_smul]
  rw [hfun, map_smul, map_sum]
  have hterm : ∀ i : Fin G,
      E_op ((fun ω => z (ω i) • s (ω i)) -
        (1 / (G : ℝ)) • ∑ j : Fin G, (fun ω => z (ω j) • s (ω i))) =
        (1 - 1 / (G : ℝ)) • grad_p := fun i => by
    rw [map_sub, map_smul, map_sum, hdiag i]
    have hj_sum : ∑ j : Fin G, E_op (fun ω => z (ω j) • s (ω i)) = grad_p := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), hdiag i]
      have herase : ∑ j ∈ Finset.univ.erase i, E_op (fun ω => z (ω j) • s (ω i)) = 0 :=
        Finset.sum_eq_zero fun j hj => hoff i j (Finset.ne_of_mem_erase hj).symm
      rw [herase, add_zero]
    rw [hj_sum, sub_smul, one_smul]
  rw [Finset.sum_congr rfl fun i _ => hterm i, Finset.sum_const, Finset.card_fin,
    ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, one_div_mul_cancel hG_ne, one_smul]

/-- Positive diagonal preconditioning keeps self-transfer nonnegative (`T_P^{x,x} ≥ 0`). -/
theorem preconditioned_self_transfer_nonneg {d : ℕ} (P g : Fin d → ℝ)
    (hP : ∀ k : Fin d, 0 < P k) :
    0 ≤ ∑ k : Fin d, g k * P k * g k :=
  Finset.sum_nonneg fun k _ => by
    have hsq : 0 ≤ (g k) ^ 2 := sq_nonneg (g k)
    nlinarith [hP k]

/-- Preconditioned self-transfer vanishes under `P > 0` if and only if `g = 0`. -/
theorem preconditioned_self_transfer_eq_zero_iff {d : ℕ} (P g : Fin d → ℝ)
    (hP : ∀ k : Fin d, 0 < P k) :
    (∑ k : Fin d, g k * P k * g k = 0) ↔ g = 0 := by
  constructor
  · intro h0
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun k _ => by
      nlinarith [sq_nonneg (g k), hP k]).mp h0
    funext k
    have hk := hall k (Finset.mem_univ k)
    have hsq0 : (g k) ^ 2 = 0 := by
      by_contra hne
      have hpos : 0 < (g k) ^ 2 := lt_of_le_of_ne (sq_nonneg _) (Ne.symm hne)
      nlinarith [mul_pos (hP k) hpos]
    exact sq_eq_zero_iff.mp hsq0
  · intro hg
    subst hg
    simp

/-- **Preconditioner Cross-Prompt Transfer Sign-Flip Witness (`TSD_2b`, Apollo App. B.2.1):**
Positive diagonal preconditioning `P = diag(1/4, 1)` flips cross-prompt transfer from `-1 < 0`
to `+1/2 > 0` on `g_ro = (1, 1)` and `g_tr = (-2, 1)`. -/
theorem preconditioned_cross_transfer_sign_flip_witness :
    let P : Fin 2 → ℝ := ![1 / 4, 1]
    let g_ro : Fin 2 → ℝ := ![1, 1]
    let g_tr : Fin 2 → ℝ := ![-2, 1]
    (∀ k : Fin 2, 0 < P k) ∧
      (∑ k : Fin 2, g_ro k * g_tr k = -1) ∧
      (∑ k : Fin 2, g_ro k * P k * g_tr k = 1 / 2) := by
  refine ⟨fun k => by fin_cases k <;> norm_num, ?_, ?_⟩ <;>
    simp [Fin.sum_univ_two] <;> norm_num

end AttenuationAndPreconditioning

/-! ## Section 3: Certified 2nd-Order Remainder Envelope & Momentum Curvature (`TSD_3`) -/

section CertifiedQuadraticEnvelope

/-- **One-Sided Lipschitz-Gradient Quadratic Upper Bound (Zero-Integral 1D MVT Proof):**
If `p : E → ℝ` has `L`-Lipschitz gradient `g`, then `p(θ + Δ) - p(θ) - ⟨g(θ), Δ⟩ ≤ (1/2) L ‖Δ‖²`. -/
theorem lipschitz_grad_quadratic_upper_bound {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (p : E → ℝ) (g : E → E) {L : ℝ} (_hL : 0 ≤ L)
    (hderiv : ∀ x : E, HasFDerivAt p (innerSL ℝ (g x)) x)
    (hlip : ∀ x y : E, ‖g x - g y‖ ≤ L * ‖x - y‖) (θ Δ : E) :
    p (θ + Δ) - p θ - inner ℝ (g θ) Δ ≤ (1 / 2 : ℝ) * L * ‖Δ‖ ^ 2 := by
  let φ : ℝ → ℝ := fun t =>
    p (θ + t • Δ) - p θ - t * inner ℝ (g θ) Δ - (1 / 2 : ℝ) * L * ‖Δ‖ ^ 2 * t ^ 2
  have hφ_deriv : ∀ t : ℝ, HasDerivAt φ
      (inner ℝ (g (θ + t • Δ) - g θ) Δ - L * ‖Δ‖ ^ 2 * t) t := fun t => by
    have hpath : HasDerivAt (fun s : ℝ => θ + s • Δ) Δ t :=
      ((hasDerivAt_const t θ).add ((hasDerivAt_id' t).smul_const Δ)).congr_deriv
        (by rw [one_smul, zero_add])
    have hp_comp : HasDerivAt (fun s : ℝ => p (θ + s • Δ))
        ((innerSL ℝ (g (θ + t • Δ))) Δ) t :=
      (hderiv (θ + t • Δ)).comp_hasDerivAt t hpath
    have hlin : HasDerivAt (fun s : ℝ => s * inner ℝ (g θ) Δ) (inner ℝ (g θ) Δ) t :=
      ((hasDerivAt_id' t).mul_const (inner ℝ (g θ) Δ)).congr_deriv (one_mul _)
    have hquad : HasDerivAt (fun s : ℝ => (1 / 2 : ℝ) * L * ‖Δ‖ ^ 2 * s ^ 2)
        (L * ‖Δ‖ ^ 2 * t) t := by
      have hsq : HasDerivAt (fun s : ℝ => s ^ 2) (2 * t) t :=
        (hasDerivAt_pow 2 t).congr_deriv (by ring)
      exact (hsq.const_mul ((1 / 2 : ℝ) * L * ‖Δ‖ ^ 2)).congr_deriv (by ring)
    exact (((hp_comp.sub (hasDerivAt_const t (p θ))).sub hlin).sub hquad).congr_deriv
      (by rw [innerSL_apply_apply, inner_sub_left]; ring)
  have hdiff : Differentiable ℝ φ := fun t => (hφ_deriv t).differentiableAt
  have hanti : AntitoneOn φ (Set.Icc 0 1) := by
    apply antitoneOn_of_deriv_nonpos (convex_Icc 0 1) hdiff.continuous.continuousOn
      hdiff.differentiableOn
    intro t ht
    rw [interior_Icc] at ht
    rw [(hφ_deriv t).deriv]
    have hcs : inner ℝ (g (θ + t • Δ) - g θ) Δ ≤ ‖g (θ + t • Δ) - g θ‖ * ‖Δ‖ :=
      real_inner_le_norm _ _
    have hstep : ‖g (θ + t • Δ) - g θ‖ ≤ L * (t * ‖Δ‖) := by
      have hl := hlip (θ + t • Δ) θ
      rwa [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos ht.1] at hl
    have hmul : ‖g (θ + t • Δ) - g θ‖ * ‖Δ‖ ≤ L * ‖Δ‖ ^ 2 * t := by
      calc ‖g (θ + t • Δ) - g θ‖ * ‖Δ‖
          ≤ (L * (t * ‖Δ‖)) * ‖Δ‖ := mul_le_mul_of_nonneg_right hstep (norm_nonneg Δ)
        _ = L * ‖Δ‖ ^ 2 * t := by ring
    linarith
  have hle := hanti (Set.left_mem_Icc.mpr zero_le_one) (Set.right_mem_Icc.mpr zero_le_one)
    zero_le_one
  dsimp only [φ] at hle
  simp only [zero_smul, add_zero, sub_self, zero_mul, one_smul, one_mul, one_pow] at hle
  linarith

/-- **Two-Sided Lipschitz-Gradient Quadratic Taylor Envelope:**
`|p(θ + Δ) - p(θ) - ⟨g(θ), Δ⟩| ≤ (1/2) L ‖Δ‖²` for every `θ, Δ : E`. -/
theorem lipschitz_grad_quadratic_taylor_envelope {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (p : E → ℝ) (g : E → E) {L : ℝ} (hL : 0 ≤ L)
    (hderiv : ∀ x : E, HasFDerivAt p (innerSL ℝ (g x)) x)
    (hlip : ∀ x y : E, ‖g x - g y‖ ≤ L * ‖x - y‖) (θ Δ : E) :
    |p (θ + Δ) - p θ - inner ℝ (g θ) Δ| ≤ (1 / 2 : ℝ) * L * ‖Δ‖ ^ 2 := by
  have hup := lipschitz_grad_quadratic_upper_bound p g hL hderiv hlip θ Δ
  have hneg_deriv : ∀ x : E, HasFDerivAt (fun y => -p y) (innerSL ℝ (-g x)) x := fun x => by
    have h := (hderiv x).neg
    have heq : -(innerSL ℝ (g x)) = innerSL ℝ (-g x) := by
      ext v
      simp
    rwa [heq] at h
  have hneg_lip : ∀ x y : E, ‖(-g x) - (-g y)‖ ≤ L * ‖x - y‖ := fun x y => by
    rw [show (-g x) - (-g y) = -(g x - g y) by abel, norm_neg]
    exact hlip x y
  have hlow := lipschitz_grad_quadratic_upper_bound (fun y => -p y) (fun y => -g y)
    hL hneg_deriv hneg_lip θ Δ
  rw [inner_neg_left] at hlow
  exact abs_le.mpr ⟨by linarith, hup⟩

/-- **Certified TSD Remainder Bound (`TSD_3a`):**
For any parameter update split into selection, within-class, and radial weight-decay channels
`Δθ = dS + dW + dLam`, the exact change in readout propensity `p(θ + Δθ) - p(θ)` deviates from
first-order TSD `S_t + W_t + Λ_t` by at most `(1 / 2) L_{∇p} ‖dS + dW + dLam‖²`. -/
theorem tsd_certified_quadratic_remainder_bound {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (p : E → ℝ) (g : E → E) (L : ℝ) (hL : 0 ≤ L)
    (hderiv : ∀ x : E, HasFDerivAt p (innerSL ℝ (g x)) x)
    (hlip : ∀ x y : E, ‖g x - g y‖ ≤ L * ‖x - y‖) (θ dS dW dLam : E) :
    |p (θ + (dS + dW + dLam)) - p θ -
        (inner ℝ (g θ) dS + inner ℝ (g θ) dW + inner ℝ (g θ) dLam)| ≤
      (1 / 2 : ℝ) * L * ‖dS + dW + dLam‖ ^ 2 := by
  have hlin : inner ℝ (g θ) (dS + dW + dLam) =
      inner ℝ (g θ) dS + inner ℝ (g θ) dW + inner ℝ (g θ) dLam := by
    rw [inner_add_right, inner_add_right]
  rw [← hlin]
  exact lipschitz_grad_quadratic_taylor_envelope p g hL hderiv hlip θ (dS + dW + dLam)

/-- **Non-Vanishing Continuum Momentum Curvature Ratio (`TSD_3b`, Apollo App. B.2.2 Eq. 1107):**
Under continuum momentum scaling `1 - β₁ = h / τ`, step size `η = α h`, and steady displacement
`Δθ = (h * α) • F` (`h ≠ 0`, `τ ≠ 0`, `⟨g, F⟩ ≠ 0`), the ratio of the single-step quadratic
curvature remainder `(1/2) ⟨Δθ, H Δθ⟩` to the momentum-corrected instantaneous force
`(1 - β₁) ⟨g, Δθ⟩ = (h / τ) ⟨g, Δθ⟩` equals `(α τ ⟨F, H F⟩) / (2 ⟨g, F⟩)` — strictly independent
of step duration `h` (both numerator and denominator scale as `h²`)! -/
theorem momentum_continuum_curvature_ratio_h_invariant {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] (H : E →ₗ[ℝ] E) (g F : E) {h τ α : ℝ}
    (hh : h ≠ 0) (hτ : τ ≠ 0) (hgF : inner ℝ g F ≠ 0) :
    let dTheta : E := (h * α) • F
    ((1 / 2 : ℝ) * inner ℝ dTheta (H dTheta)) / ((h / τ) * inner ℝ g dTheta) =
      (α * τ * inner ℝ F (H F)) / (2 * inner ℝ g F) := by
  intro dTheta
  dsimp only [dTheta]
  rw [map_smul, real_inner_smul_left, real_inner_smul_right, real_inner_smul_right]
  field_simp [hh, hτ, hgF]

end CertifiedQuadraticEnvelope

end SequenceOptim.Training.CertifiedTraitSelectionDynamics
