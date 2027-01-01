import Mathlib
import SequenceOptim.Training.KLSoftmaxDuality.GibbsAndRLHF

/-!
# Doob-Martingale Tokenwise KL & PPO/GAE Attribution vs. Sequence-Uniform `1/L` Dilution (`TSD_4–TSD_6`)

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent, zero bundled top-level `A ∧ B` conjunctions) resolution of the token-level
KL attribution anomaly reported in Appendix B.1.4 of van der Weij et al. (`arXiv:2612.04323`) and
the `k_3` reverse-KL gradient mismatch of Tang & Munos (`arXiv:2506.09477`):

1. **Apollo's Sequence-Uniform `1/L` KL Dilution Pathology (`TSD_4`):**
   - `apollo_uniform_kl_first_token_slope` & `apollo_uniform_kl_within_class_leak`: when a trait `z`
     is decided at token `0` of an `L`-token rollout (`L ≥ 2`) and later tokens match `π_ref`
     (`κ_{t>0} = 0`), projecting `κ_t` onto rollout-uniform `(z - p)` yields `γ_unif = γ_1 / L`,
     attributing only `1 / L` of a purely restoring force to `S^KL` and leaking `(L - 1) / L` into
     `W^KL` (matching the ~81–84% `W^KL` share observed in UK AISI replays).
2. **ATLAS Doob-Martingale Prefix-Increment Exactness (`TSD_5`):**
   - `doob_martingale_variance_pythagorean`: pairwise orthogonal martingale increments
     `ΔM_t = M_{t+1} - M_t` satisfy `𝔼[∑_{t=0}^{L-1} (ΔM_t)²] = 𝔼[(M_L - M_0)²]` — strictly
     invariant to rollout length `L`!
   - `doob_martingale_score_decomposition`: under martingale-score cross-time orthogonality
     (`𝔼[ΔM_u s_t] = 0` for `u ≠ t`), `𝔼[(M_L - M_0) ∑_t s_t] = ∑_t 𝔼[ΔM_t s_t]`, so projecting
     tokenwise KL or PPO/GAE coefficients onto `ΔM_t` still contracts through the exact rollout
     transfer matrix `T^{ro,tr}`!
   - `doob_kl_selection_recovers_full_restoring_force`: for any prefix-adapted baseline `b_t`
     orthogonal to `ΔM_t` with `κ_t = b_t + γ_1 ΔM_t`, the Doob slope equals `γ_1` identically
     (`100%` recovery in `S^KL_Doob`, **`0` leak into `W^KL_Doob`** across ALL horizons `L`).
3. **Token-Level `k_3 = e^r - r - 1` Expectational Exactness vs. Reverse-KL Gradient (`TSD_6`):**
   - `k3_expectation_eq_forward_klDiv`, `k3_grad_excess_nonneg`, `k3_grad_excess_eq_zero_iff`, and
     `k3_score_weight_eq_prob_diff`: proves `𝔼_π[e^r - r - 1] = D_KL(π ‖ π_ref)` while the
     differentiated coefficient `e^r - 1` satisfies `π(v)(e^{r(v)} - 1) = π_ref(v) - π(v)` with
     nonnegative pointwise gap `(e^r - 1) - r = k_3(r) ≥ 0` (`= 0 ↔ r = 0`).
-/

set_option autoImplicit false

namespace SequenceOptim.Training.CertifiedTraitSelectionDynamics

open scoped BigOperators
open Finset
open SequenceOptim.Training.KLSoftmaxDuality
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction

/-! ## Section 1: Apollo's Sequence-Uniform `1/L` KL Dilution Pathology (`TSD_4`) -/

section UniformKLDilution

/-- **Sequence-Uniform Tokenwise KL `1/L` Dilution Law (`TSD_4a`, Apollo App. B.1.4):**
On an `L`-token rollout (`1 ≤ L`) where only token `0` carries a trait-dependent KL restoring force
`κ_0(y) = c_0 + γ_1 (z(y) - p)` and `κ_t(y) = 0` for `t > 0`, Apollo's rollout-uniform slope
`γ_unif` equals `γ_1 / L`. -/
theorem apollo_uniform_kl_first_token_slope {L : ℕ} (hL : 1 ≤ L) {Ω : Type*} [Fintype Ω]
    (π z : Ω → ℝ) (p c₀ γ₁ : ℝ) (κ : Fin L → Ω → ℝ)
    (hvar : (∑ y : Ω, π y * (z y - p) ^ 2) ≠ 0)
    (hmean0 : ∑ y : Ω, π y * (z y - p) = 0)
    (hκ0 : ∀ y : Ω, κ ⟨0, hL⟩ y = c₀ + γ₁ * (z y - p))
    (hκ_rest : ∀ (t : Fin L) (y : Ω), t.val ≠ 0 → κ t y = 0) :
    (∑ y : Ω, π y * ((z y - p) * ∑ t : Fin L, κ t y)) /
        (∑ y : Ω, π y * ((z y - p) ^ 2 * (L : ℝ))) =
      γ₁ / (L : ℝ) := by
  have hL_ne : (L : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  let t0 : Fin L := ⟨0, hL⟩
  have hsum_t : ∀ y : Ω, ∑ t : Fin L, κ t y = c₀ + γ₁ * (z y - p) := fun y => by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ t0), hκ0 y]
    have her : ∑ t ∈ Finset.univ.erase t0, κ t y = 0 :=
      Finset.sum_eq_zero fun t ht => hκ_rest t y (fun hv =>
        (Finset.ne_of_mem_erase ht) (Fin.ext hv))
    rw [her, add_zero]
  have hnum : ∑ y : Ω, π y * ((z y - p) * ∑ t : Fin L, κ t y) =
      γ₁ * ∑ y : Ω, π y * (z y - p) ^ 2 := by
    calc ∑ y : Ω, π y * ((z y - p) * ∑ t : Fin L, κ t y)
        = ∑ y : Ω, (c₀ * (π y * (z y - p)) + γ₁ * (π y * (z y - p) ^ 2)) :=
          Finset.sum_congr rfl fun y _ => by rw [hsum_t y]; ring
      _ = c₀ * (∑ y : Ω, π y * (z y - p)) + γ₁ * ∑ y : Ω, π y * (z y - p) ^ 2 := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
      _ = γ₁ * ∑ y : Ω, π y * (z y - p) ^ 2 := by rw [hmean0, mul_zero, zero_add]
  have hden : ∑ y : Ω, π y * ((z y - p) ^ 2 * (L : ℝ)) =
      (L : ℝ) * ∑ y : Ω, π y * (z y - p) ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun y _ => by ring
  rw [hnum, hden]
  field_simp [hvar, hL_ne]

/-- **Exact `(L - 1) / L` Misattribution Leak into `W^KL` (`TSD_4b`):**
For every rollout length `L ≥ 2`, sequence-uniform projection misattributes the exact residual
`((L - 1) / L) γ₁` of a first-token restoring slope `γ₁` away from `S^KL` into `W^KL`. -/
theorem apollo_uniform_kl_within_class_leak {L : ℕ} (hL : 2 ≤ L) (γ₁ : ℝ) :
    γ₁ - γ₁ / (L : ℝ) = ((L : ℝ) - 1) / (L : ℝ) * γ₁ := by
  have hL_ne : (L : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  field_simp [hL_ne]

/-- **Strict Positivity of the `(L - 1) / L` Uniform KL Leak Fraction (`TSD_4c`):** -/
theorem apollo_uniform_kl_leak_fraction_pos {L : ℕ} (hL : 2 ≤ L) :
    0 < ((L : ℝ) - 1) / (L : ℝ) := by
  have hL_pos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast (show 0 < L by omega)
  have hL_gt1 : (1 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  exact div_pos (by linarith) hL_pos

end UniformKLDilution

/-! ## Section 2: Doob-Martingale Prefix-Increment Orthogonality & Full KL Recovery (`TSD_5`) -/

section DoobMartingaleKLLaw

/-- Martingale increment `ΔM_t(y) = M_{t+1}(y) - M_t(y)` along step `t : Fin L`. -/
def doobInc {L : ℕ} {Ω : Type*} (M : Fin (L + 1) → Ω → ℝ) (t : Fin L) (y : Ω) : ℝ :=
  M t.succ y - M t.castSucc y

/-- Telescoping sum of prefix martingale increments equals total trait deviation `M_L - M_0`. -/
theorem doobInc_sum_eq_total {L : ℕ} {Ω : Type*} (M : Fin (L + 1) → Ω → ℝ) (y : Ω) :
    ∑ t : Fin L, doobInc M t y = M (Fin.last L) y - M 0 y := by
  induction L with
  | zero =>
    simp [Fin.last]
  | succ n ih =>
    rw [Fin.sum_univ_castSucc]
    have hprev := ih (fun k => M k.castSucc)
    dsimp only [doobInc] at hprev ⊢
    have hcast : ∀ t : Fin n, (t.castSucc).succ = (t.succ).castSucc := fun _ => rfl
    have hsum_eq : (∑ i : Fin n, (M i.castSucc.succ y - M i.castSucc.castSucc y)) =
        ∑ t : Fin n, (M t.succ.castSucc y - M t.castSucc.castSucc y) :=
      Finset.sum_congr rfl fun t _ => by rw [hcast t]
    rw [hsum_eq, hprev]
    simp only [Fin.castSucc_zero, Fin.succ_last]
    ring

/-- **Doob-Martingale Variance Pythagoras Law (`TSD_5a` — Horizon-`L` Invariance):**
Whenever prefix increments `ΔM_t` are pairwise orthogonal under `π`, the summed step-variance
`𝔼_π[∑_{t=0}^{L-1} (ΔM_t)²]` equals the rollout trait variance `𝔼_π[(M_L - M_0)²]` identically,
eliminating the spurious factor `L` in TSD's denominator! -/
theorem doob_martingale_variance_pythagorean {L : ℕ} {Ω : Type*} [Fintype Ω]
    (π : Ω → ℝ) (M : Fin (L + 1) → Ω → ℝ)
    (horth : ∀ u t : Fin L, u ≠ t → ∑ y : Ω, π y * (doobInc M u y * doobInc M t y) = 0) :
    ∑ y : Ω, π y * (∑ t : Fin L, (doobInc M t y) ^ 2) =
      ∑ y : Ω, π y * (M (Fin.last L) y - M 0 y) ^ 2 := by
  have hsq : ∀ y : Ω, (M (Fin.last L) y - M 0 y) ^ 2 =
      ∑ u : Fin L, ∑ t : Fin L, doobInc M u y * doobInc M t y := fun y => by
    rw [← doobInc_sum_eq_total M y, sq, Finset.sum_mul]
    exact Finset.sum_congr rfl fun u _ => Finset.mul_sum _ _ _
  symm
  calc ∑ y : Ω, π y * (M (Fin.last L) y - M 0 y) ^ 2
      = ∑ y : Ω, ∑ u : Fin L, ∑ t : Fin L, π y * (doobInc M u y * doobInc M t y) := by
        refine Finset.sum_congr rfl fun y _ => ?_
        rw [hsq y, Finset.mul_sum]
        exact Finset.sum_congr rfl fun u _ => Finset.mul_sum _ _ _
    _ = ∑ u : Fin L, ∑ t : Fin L, ∑ y : Ω, π y * (doobInc M u y * doobInc M t y) := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun u _ => Finset.sum_comm
    _ = ∑ u : Fin L, (doobInc M u |> fun _ => ∑ y : Ω, π y * (doobInc M u y) ^ 2) := by
        refine Finset.sum_congr rfl fun u _ => ?_
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ u)]
        have her : ∑ t ∈ Finset.univ.erase u,
            (∑ y : Ω, π y * (doobInc M u y * doobInc M t y)) = 0 :=
          Finset.sum_eq_zero fun t ht => horth u t (Finset.ne_of_mem_erase ht).symm
        rw [her, add_zero]
        exact Finset.sum_congr rfl fun y _ => by ring
    _ = ∑ y : Ω, π y * (∑ u : Fin L, (doobInc M u y) ^ 2) := by
        dsimp only
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun y _ => (Finset.mul_sum _ _ _).symm

/-- **Doob-Martingale Score Decomposition (`TSD_5b` — Preserves Exact Rollout Transfer `T`):**
Under cross-time martingale-score orthogonality (`𝔼_π[ΔM_u s_t] = 0` for `u ≠ t`), the rollout
propensity gradient `𝔼_π[(M_L - M_0) ∑_t s_t]` equals `∑_t 𝔼_π[ΔM_t s_t]`. -/
theorem doob_martingale_score_decomposition {L : ℕ} {Ω E : Type*} [Fintype Ω]
    [AddCommGroup E] [Module ℝ E] (π : Ω → ℝ) (M : Fin (L + 1) → Ω → ℝ) (s : Fin L → Ω → E)
    (horth : ∀ u t : Fin L, u ≠ t → ∑ y : Ω, (π y * doobInc M u y) • s t y = 0) :
    ∑ y : Ω, (π y * (M (Fin.last L) y - M 0 y)) • (∑ t : Fin L, s t y) =
      ∑ t : Fin L, ∑ y : Ω, (π y * doobInc M t y) • s t y := by
  have hexp : ∀ y : Ω,
      (π y * (M (Fin.last L) y - M 0 y)) • (∑ t : Fin L, s t y) =
        ∑ t : Fin L, ∑ u : Fin L, (π y * doobInc M u y) • s t y := fun y => by
    rw [← doobInc_sum_eq_total M y, Finset.mul_sum, Finset.smul_sum]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [Finset.sum_smul]
  calc ∑ y : Ω, (π y * (M (Fin.last L) y - M 0 y)) • (∑ t : Fin L, s t y)
      = ∑ y : Ω, ∑ t : Fin L, ∑ u : Fin L, (π y * doobInc M u y) • s t y :=
        Finset.sum_congr rfl fun y _ => hexp y
    _ = ∑ t : Fin L, ∑ u : Fin L, ∑ y : Ω, (π y * doobInc M u y) • s t y := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun t _ => Finset.sum_comm
    _ = ∑ t : Fin L, ∑ y : Ω, (π y * doobInc M t y) • s t y := by
        refine Finset.sum_congr rfl fun t _ => ?_
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ t)]
        have her : ∑ u ∈ Finset.univ.erase t,
            (∑ y : Ω, (π y * doobInc M u y) • s t y) = 0 :=
          Finset.sum_eq_zero fun u hu => horth u t (Finset.ne_of_mem_erase hu)
        rw [her, add_zero]

/-- **Exact `100%` Doob-Martingale KL / PPO-GAE Selection Recovery (`TSD_5c` — `0` `W^KL` Leak):**
For ANY horizon `L`, prefix-adapted baseline `b_t` orthogonal to `ΔM_t`, and tokenwise force
`κ_t(y) = b_t(y) + γ_1 ΔM_t(y)`, the Doob projection slope equals `γ_1` identically with zero
length dilution and zero leak into `W^KL`! -/
theorem doob_kl_selection_recovers_full_restoring_force {L : ℕ} {Ω : Type*} [Fintype Ω]
    (π : Ω → ℝ) (M : Fin (L + 1) → Ω → ℝ) (b κ : Fin L → Ω → ℝ) (γ₁ : ℝ)
    (hvar : (∑ y : Ω, π y * (M (Fin.last L) y - M 0 y) ^ 2) ≠ 0)
    (horth : ∀ u t : Fin L, u ≠ t → ∑ y : Ω, π y * (doobInc M u y * doobInc M t y) = 0)
    (hbase : ∀ t : Fin L, ∑ y : Ω, π y * (doobInc M t y * b t y) = 0)
    (hκ : ∀ (t : Fin L) (y : Ω), κ t y = b t y + γ₁ * doobInc M t y) :
    (∑ y : Ω, π y * (∑ t : Fin L, doobInc M t y * κ t y)) /
        (∑ y : Ω, π y * (M (Fin.last L) y - M 0 y) ^ 2) =
      γ₁ := by
  have hpyth := doob_martingale_variance_pythagorean π M horth
  have hbase_sum : ∑ y : Ω, π y * (∑ t : Fin L, doobInc M t y * b t y) = 0 := by
    calc ∑ y : Ω, π y * (∑ t : Fin L, doobInc M t y * b t y)
        = ∑ y : Ω, ∑ t : Fin L, π y * (doobInc M t y * b t y) :=
          Finset.sum_congr rfl fun y _ => Finset.mul_sum _ _ _
      _ = ∑ t : Fin L, ∑ y : Ω, π y * (doobInc M t y * b t y) := Finset.sum_comm
      _ = 0 := Finset.sum_eq_zero fun t _ => hbase t
  have hnum : ∑ y : Ω, π y * (∑ t : Fin L, doobInc M t y * κ t y) =
      γ₁ * ∑ y : Ω, π y * (M (Fin.last L) y - M 0 y) ^ 2 := by
    calc ∑ y : Ω, π y * (∑ t : Fin L, doobInc M t y * κ t y)
        = ∑ y : Ω, (π y * (∑ t : Fin L, doobInc M t y * b t y) +
            γ₁ * (π y * ∑ t : Fin L, (doobInc M t y) ^ 2)) := by
          refine Finset.sum_congr rfl fun y _ => ?_
          have hin : ∑ t : Fin L, doobInc M t y * κ t y =
              (∑ t : Fin L, doobInc M t y * b t y) + γ₁ * ∑ t : Fin L, (doobInc M t y) ^ 2 := by
            rw [Finset.mul_sum, ← Finset.sum_add_distrib]
            exact Finset.sum_congr rfl fun t _ => by rw [hκ t y]; ring
          rw [hin]
          ring
      _ = (∑ y : Ω, π y * (∑ t : Fin L, doobInc M t y * b t y)) +
            γ₁ * ∑ y : Ω, π y * (∑ t : Fin L, (doobInc M t y) ^ 2) := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum]
      _ = γ₁ * ∑ y : Ω, π y * (M (Fin.last L) y - M 0 y) ^ 2 := by
          rw [hbase_sum, zero_add, hpyth]
  rw [hnum, mul_div_cancel_right₀ _ hvar]

/-! ### Level 2: Probabilistic Centered Variance Decomposition (`TSD_5d`) -/

/-- Probability-weighted expectation `𝔼_π[X] = ∑ y, π(y) X(y)` on a finite sample space `Ω`. -/
def probMean {Ω : Type*} [Fintype Ω] (π X : Ω → ℝ) : ℝ :=
  ∑ y : Ω, π y * X y

/-- Probability-weighted centered variance `Var_π(X) = ∑ y, π(y) (X(y) - 𝔼_π[X])²`. -/
def probVar {Ω : Type*} [Fintype Ω] (π X : Ω → ℝ) : ℝ :=
  ∑ y : Ω, π y * (X y - probMean π X) ^ 2

/-- **Nonnegativity of Probabilistic Centered Variance (`Var_π(X) ≥ 0`):** -/
theorem probVar_nonneg {Ω : Type*} [Fintype Ω] {π : Ω → ℝ}
    (hπ : IsProbVec π) (X : Ω → ℝ) :
    0 ≤ probVar π X :=
  Finset.sum_nonneg fun y _ => mul_nonneg (hπ.1 y) (sq_nonneg _)

/-- **Second-Moment Bias Identity (`𝔼_π[X²] = Var_π(X) + (𝔼_π[X])²`):**
Separates the raw weighted second moment from true centered variance by `(𝔼_π[X])²`. -/
theorem probSecondMoment_eq_probVar_add_sq_mean {Ω : Type*} [Fintype Ω] {π : Ω → ℝ}
    (hπ : IsProbVec π) (X : Ω → ℝ) :
    ∑ y : Ω, π y * X y ^ 2 = probVar π X + (probMean π X) ^ 2 := by
  set μ : ℝ := probMean π X
  have hexp : probVar π X =
      (∑ y : Ω, π y * X y ^ 2) - 2 * μ * (∑ y : Ω, π y * X y) + μ ^ 2 * (∑ y : Ω, π y) := by
    unfold probVar
    have hpt : ∀ y : Ω,
        π y * (X y - μ) ^ 2 = (π y * X y ^ 2 - 2 * μ * (π y * X y)) + μ ^ 2 * π y :=
      fun y => by ring
    calc ∑ y : Ω, π y * (X y - μ) ^ 2
        = ∑ y : Ω, ((π y * X y ^ 2 - 2 * μ * (π y * X y)) + μ ^ 2 * π y) :=
          Finset.sum_congr rfl fun y _ => hpt y
      _ = (∑ y : Ω, (π y * X y ^ 2 - 2 * μ * (π y * X y))) + ∑ y : Ω, μ ^ 2 * π y :=
          Finset.sum_add_distrib
      _ = ((∑ y : Ω, π y * X y ^ 2) - ∑ y : Ω, 2 * μ * (π y * X y)) + ∑ y : Ω, μ ^ 2 * π y := by
          rw [Finset.sum_sub_distrib]
      _ = (∑ y : Ω, π y * X y ^ 2) - 2 * μ * (∑ y : Ω, π y * X y) + μ ^ 2 * (∑ y : Ω, π y) := by
          rw [← Finset.mul_sum, ← Finset.mul_sum]
  have hμ : ∑ y : Ω, π y * X y = μ := rfl
  rw [hexp, hμ, hπ.2]
  ring

/-- **Zero-Mean Telescoping for Centered Increments:**
If every increment `ΔM_t` has zero `π`-expectation, the total deviation `M_L - M_0` has zero
`π`-expectation. -/
theorem doob_total_mean_zero_of_inc_mean_zero {L : ℕ} {Ω : Type*} [Fintype Ω]
    (π : Ω → ℝ) (M : Fin (L + 1) → Ω → ℝ)
    (hmean : ∀ t : Fin L, probMean π (doobInc M t) = 0) :
    probMean π (fun y => M (Fin.last L) y - M 0 y) = 0 := by
  unfold probMean at hmean ⊢
  calc ∑ y : Ω, π y * (M (Fin.last L) y - M 0 y)
      = ∑ y : Ω, ∑ t : Fin L, π y * doobInc M t y := by
        refine Finset.sum_congr rfl fun y _ => ?_
        rw [← doobInc_sum_eq_total M y, Finset.mul_sum]
    _ = ∑ t : Fin L, ∑ y : Ω, π y * doobInc M t y := Finset.sum_comm
    _ = 0 := Finset.sum_eq_zero fun t _ => hmean t

/-- **Level 2 — Probabilistic Centered Variance Pythagorean Law (`TSD_5d`):**
Under a genuine probability distribution `hπ : IsProbVec π`, zero-mean increments `hmean`, and
pairwise orthogonality `horth`, true centered step variances sum exactly to the true centered total
variance `∑ t, Var_π(ΔM_t) = Var_π(M_L - M_0)`. -/
theorem probabilistic_centered_variance_pythagorean {L : ℕ} {Ω : Type*} [Fintype Ω]
    {π : Ω → ℝ} (hπ : IsProbVec π) (M : Fin (L + 1) → Ω → ℝ)
    (hmean : ∀ t : Fin L, probMean π (doobInc M t) = 0)
    (horth : ∀ u t : Fin L, u ≠ t → ∑ y : Ω, π y * (doobInc M u y * doobInc M t y) = 0) :
    ∑ t : Fin L, probVar π (doobInc M t) = probVar π (fun y => M (Fin.last L) y - M 0 y) := by
  have hstep : ∀ t : Fin L, probVar π (doobInc M t) = ∑ y : Ω, π y * (doobInc M t y) ^ 2 :=
    fun t => by
      have h2 := probSecondMoment_eq_probVar_add_sq_mean hπ (doobInc M t)
      rw [hmean t, zero_pow (by norm_num : 2 ≠ 0), add_zero] at h2
      exact h2.symm
  have htot_mean : probMean π (fun y => M (Fin.last L) y - M 0 y) = 0 :=
    doob_total_mean_zero_of_inc_mean_zero π M hmean
  have htot : probVar π (fun y => M (Fin.last L) y - M 0 y) =
      ∑ y : Ω, π y * (M (Fin.last L) y - M 0 y) ^ 2 := by
    have h2 := probSecondMoment_eq_probVar_add_sq_mean hπ (fun y => M (Fin.last L) y - M 0 y)
    rw [htot_mean, zero_pow (by norm_num : 2 ≠ 0), add_zero] at h2
    exact h2.symm
  rw [htot]
  calc ∑ t : Fin L, probVar π (doobInc M t)
      = ∑ t : Fin L, ∑ y : Ω, π y * (doobInc M t y) ^ 2 :=
        Finset.sum_congr rfl fun t _ => hstep t
    _ = ∑ y : Ω, ∑ t : Fin L, π y * (doobInc M t y) ^ 2 := Finset.sum_comm
    _ = ∑ y : Ω, π y * (∑ t : Fin L, (doobInc M t y) ^ 2) :=
        Finset.sum_congr rfl fun y _ => (Finset.mul_sum _ _ _).symm
    _ = ∑ y : Ω, π y * (M (Fin.last L) y - M 0 y) ^ 2 :=
        doob_martingale_variance_pythagorean π M horth

/-! ### Level 3: Finite Prefix-Filtration Doob Martingale Decomposition (`TSD_5e`) -/

/-- Helper: monotone one-step prefix refinement iterates across arbitrary ordered indices `i ≤ j`. -/
private lemma prefixOf_refine_le {L : ℕ} {Ω α : Type*} (prefixOf : Fin (L + 1) → Ω → α)
    (hrefine : ∀ (t : Fin L) (y₁ y₂ : Ω),
      prefixOf t.succ y₁ = prefixOf t.succ y₂ → prefixOf t.castSucc y₁ = prefixOf t.castSucc y₂)
    {y₁ y₂ : Ω} :
    ∀ (d : ℕ) (i j : Fin (L + 1)), i.val + d = j.val →
      prefixOf j y₁ = prefixOf j y₂ → prefixOf i y₁ = prefixOf i y₂
  | 0, i, j, hd, hEq => by
      have hij : i = j := Fin.ext (by omega)
      rw [hij]
      exact hEq
  | d + 1, i, j, hd, hEq => by
      let k : Fin L := ⟨j.val - 1, by omega⟩
      have hk_succ : k.succ = j := Fin.ext (by dsimp [k]; omega)
      have hk_eq : prefixOf k.castSucc y₁ = prefixOf k.castSucc y₂ :=
        hrefine k y₁ y₂ (by rwa [hk_succ])
      exact prefixOf_refine_le prefixOf hrefine d i k.castSucc (by dsimp [k]; omega) hk_eq

/-- **Level 3a — Filtration Martingale Increments Have Zero Expectation:**
Summing the fiberwise conditional-expectation condition `hmart` over all prefix atoms `c` yields
`𝔼_π[ΔM_t] = 0` for every step `t : Fin L`. -/
theorem filtration_martingale_inc_mean_zero {L : ℕ} {Ω α : Type*} [Fintype Ω] [DecidableEq α]
    (π : Ω → ℝ) (M : Fin (L + 1) → Ω → ℝ) (prefixOf : Fin (L + 1) → Ω → α)
    (hmart : ∀ (t : Fin L) (c : α),
      ∑ y ∈ Finset.univ.filter (fun y => prefixOf t.castSucc y = c),
        π y * doobInc M t y = 0) :
    ∀ t : Fin L, probMean π (doobInc M t) = 0 := by
  intro t
  unfold probMean
  rw [← Finset.sum_fiberwise_of_maps_to
    (g := prefixOf t.castSucc)
    (t := Finset.univ.image (prefixOf t.castSucc))
    (fun y hy => Finset.mem_image_of_mem _ hy)]
  exact Finset.sum_eq_zero fun c _ => hmart t c

/-- **Level 3b — Filtration Martingale Increments Are Pairwise Orthogonal:**
Under monotone prefix refinement `hrefine`, adaptedness `hadapted`, and fiberwise conditional
expectation `hmart`, distinct-step increments `ΔM_u` and `ΔM_t` (`u ≠ t`) are orthogonal under `π`. -/
theorem filtration_martingale_inc_orthogonal {L : ℕ} {Ω α : Type*} [Fintype Ω] [DecidableEq α]
    (π : Ω → ℝ) (M : Fin (L + 1) → Ω → ℝ) (prefixOf : Fin (L + 1) → Ω → α)
    (hrefine : ∀ (t : Fin L) (y₁ y₂ : Ω),
      prefixOf t.succ y₁ = prefixOf t.succ y₂ → prefixOf t.castSucc y₁ = prefixOf t.castSucc y₂)
    (hadapted : ∀ (t : Fin (L + 1)) (y₁ y₂ : Ω),
      prefixOf t y₁ = prefixOf t y₂ → M t y₁ = M t y₂)
    (hmart : ∀ (t : Fin L) (c : α),
      ∑ y ∈ Finset.univ.filter (fun y => prefixOf t.castSucc y = c),
        π y * doobInc M t y = 0) :
    ∀ u t : Fin L, u ≠ t → ∑ y : Ω, π y * (doobInc M u y * doobInc M t y) = 0 := by
  have hlt_case : ∀ u t : Fin L, u.val < t.val →
      ∑ y : Ω, π y * (doobInc M u y * doobInc M t y) = 0 := fun u t hlt => by
    rw [← Finset.sum_fiberwise_of_maps_to
      (g := prefixOf t.castSucc)
      (t := Finset.univ.image (prefixOf t.castSucc))
      (fun y hy => Finset.mem_image_of_mem _ hy)]
    refine Finset.sum_eq_zero fun c hc => ?_
    rcases Finset.mem_image.mp hc with ⟨y₀, _, hy₀c⟩
    have hconst : ∀ y ∈ Finset.univ.filter (fun y => prefixOf t.castSucc y = c),
        doobInc M u y = doobInc M u y₀ := fun y hy => by
      have hyc : prefixOf t.castSucc y = prefixOf t.castSucc y₀ := by
        rw [(Finset.mem_filter.mp hy).2, hy₀c]
      have hsucc : prefixOf u.succ y = prefixOf u.succ y₀ :=
        prefixOf_refine_le prefixOf hrefine (t.castSucc.val - u.succ.val) u.succ t.castSucc
          (by simp only [Fin.val_castSucc, Fin.val_succ]; omega) hyc
      have hcast : prefixOf u.castSucc y = prefixOf u.castSucc y₀ :=
        prefixOf_refine_le prefixOf hrefine (t.castSucc.val - u.castSucc.val) u.castSucc t.castSucc
          (by simp only [Fin.val_castSucc]; omega) hyc
      unfold doobInc
      rw [hadapted u.succ y y₀ hsucc, hadapted u.castSucc y y₀ hcast]
    calc ∑ y ∈ Finset.univ.filter (fun y => prefixOf t.castSucc y = c),
          π y * (doobInc M u y * doobInc M t y)
        = ∑ y ∈ Finset.univ.filter (fun y => prefixOf t.castSucc y = c),
          doobInc M u y₀ * (π y * doobInc M t y) :=
          Finset.sum_congr rfl fun y hy => by rw [hconst y hy]; ring
      _ = doobInc M u y₀ *
          ∑ y ∈ Finset.univ.filter (fun y => prefixOf t.castSucc y = c),
            π y * doobInc M t y := (Finset.mul_sum _ _ _).symm
      _ = 0 := by rw [hmart t c, mul_zero]
  intro u t hne
  rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hne) with hlt | hgt
  · exact hlt_case u t hlt
  · have hswap : ∑ y : Ω, π y * (doobInc M u y * doobInc M t y) =
        ∑ y : Ω, π y * (doobInc M t y * doobInc M u y) :=
      Finset.sum_congr rfl fun y _ => by ring
    rw [hswap]
    exact hlt_case t u hgt

/-- **Level 3 — Finite Prefix-Filtration Doob Martingale Variance Decomposition (`TSD_5e`):**
Every probability distribution `hπ : IsProbVec π` and prefix-adapted martingale `M` on a refining
finite filtration `(prefixOf, hrefine, hadapted, hmart)` automatically satisfies the centered
Pythagorean variance decomposition `∑ t, Var_π(ΔM_t) = Var_π(M_L - M_0)`. -/
theorem doob_filtration_martingale_variance_decomposition {L : ℕ} {Ω α : Type*}
    [Fintype Ω] [DecidableEq α] {π : Ω → ℝ} (hπ : IsProbVec π)
    (M : Fin (L + 1) → Ω → ℝ) (prefixOf : Fin (L + 1) → Ω → α)
    (hrefine : ∀ (t : Fin L) (y₁ y₂ : Ω),
      prefixOf t.succ y₁ = prefixOf t.succ y₂ → prefixOf t.castSucc y₁ = prefixOf t.castSucc y₂)
    (hadapted : ∀ (t : Fin (L + 1)) (y₁ y₂ : Ω),
      prefixOf t y₁ = prefixOf t y₂ → M t y₁ = M t y₂)
    (hmart : ∀ (t : Fin L) (c : α),
      ∑ y ∈ Finset.univ.filter (fun y => prefixOf t.castSucc y = c),
        π y * doobInc M t y = 0) :
    ∑ t : Fin L, probVar π (doobInc M t) = probVar π (fun y => M (Fin.last L) y - M 0 y) :=
  probabilistic_centered_variance_pythagorean hπ M
    (filtration_martingale_inc_mean_zero π M prefixOf hmart)
    (filtration_martingale_inc_orthogonal π M prefixOf hrefine hadapted hmart)

end DoobMartingaleKLLaw

/-! ## Section 3: Token-Level `k_3 = e^r - r - 1` Expectational KL vs. Reverse-KL Gradient (`TSD_6`) -/

section TokenwiseK3Estimator

/-- Standard non-negative Bregman KL estimator `k_3(r) = exp(r) - r - 1`. -/
noncomputable def k3Estimator (r : ℝ) : ℝ :=
  Real.exp r - r - 1

/-- **Expectational Exactness of `k_3` (`𝔼_π[k_3(log(π_ref/π))] = D_KL(π ‖ π_ref)`, `TSD_6a`):** -/
theorem k3_expectation_eq_forward_klDiv {V : Type*} [Fintype V] {π π_ref : V → ℝ}
    (hπ : IsStrictProbVec π) (href : IsStrictProbVec π_ref) :
    ∑ v : V, π v * k3Estimator (Real.log (π_ref v / π v)) = klDiv π π_ref := by
  unfold k3Estimator klDiv
  have hterm : ∀ v : V,
      π v * (Real.exp (Real.log (π_ref v / π v)) - Real.log (π_ref v / π v) - 1) =
        π_ref v - π v + π v * Real.log (π v / π_ref v) := fun v => by
    have hpos_π := hπ.1 v
    have hpos_ref := href.1 v
    rw [Real.exp_log (div_pos hpos_ref hpos_π),
      Real.log_div hpos_ref.ne' hpos_π.ne', Real.log_div hpos_π.ne' hpos_ref.ne']
    field_simp [hpos_π.ne']
    ring
  rw [Finset.sum_congr rfl fun v _ => hterm v, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    href.2, hπ.2, sub_self, zero_add]

/-- **Pointwise Nonnegativity of Differentiated `k_3` Gradient Excess (`(e^r - 1) - r ≥ 0`):** -/
theorem k3_grad_excess_nonneg (r : ℝ) :
    0 ≤ (Real.exp r - 1) - r := by
  linarith [Real.add_one_le_exp r]

/-- **Strict Zero Characterization of Differentiated `k_3` Gradient Excess (`= 0 ↔ r = 0`):** -/
theorem k3_grad_excess_eq_zero_iff (r : ℝ) :
    (Real.exp r - 1) - r = 0 ↔ r = 0 := by
  refine ⟨fun h => ?_, fun hr => by subst hr; simp⟩
  by_contra hne
  have hlt := Real.add_one_lt_exp hne
  linarith

/-- **Reverse-KL Score-Weight Identity (`π(v) (e^{r(v)} - 1) = π_ref(v) - π(v)`, `TSD_6b`):**
Differentiating `k_3(r_θ)` without differentiating the sampling measure weights token scores by
`π_ref(v) - π(v)` rather than `π(v) log(π_ref(v) / π(v))` (Tang & Munos `arXiv:2506.09477`). -/
theorem k3_score_weight_eq_prob_diff {V : Type*} {π π_ref : V → ℝ}
    (hπ : ∀ v : V, 0 < π v) (href : ∀ v : V, 0 < π_ref v) (v : V) :
    π v * (Real.exp (Real.log (π_ref v / π v)) - 1) = π_ref v - π v := by
  rw [Real.exp_log (div_pos (href v) (hπ v))]
  field_simp [(hπ v).ne']

end TokenwiseK3Estimator

end SequenceOptim.Training.CertifiedTraitSelectionDynamics
