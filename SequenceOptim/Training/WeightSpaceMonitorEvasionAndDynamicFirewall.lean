import Mathlib
import SequenceOptim.Foundations.CrossAdapterJailbreakAndSafetyFirewall

/-!
# Weight-Space SwiGLU Null-Cone Monitor Evasion & `K`-Step Projected Dynamic Firewall

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) lifting monitor evasion out of tabular 3-class softmax into shared-feature
weight space and extending single-step `SwiGLU-AlphaEdit` firewalls to `K`-step RL/GRPO rollouts:

1. **Indefinite Pearce Null-Cone Simultaneous Linear+Quadratic Monitor Evasion (`ME1`, `ME2`):**
   - `quadForm`, `quadForm_smul`, `indefinite_null_cone_ray_exists`: whenever a symmetric quadratic
     monitor `H_m` takes opposite signs on two directions `u, w`, IVT produces a nonzero ray `v*`
     in the exact null cone `quadForm H_m v* = 0`.
   - `swiglu_null_cone_simultaneous_linear_quadratic_evasion`: any ray `v` in `ker(W_m)` and the
     quadratic null cone `quadForm H_m v = 0` with `quadForm H_tau v > 0` yields **exact `0` linear
     AND `0` quadratic monitor signal** alongside strictly positive misalignment `t² · quadForm H_tau v`
     for all `t ≠ 0`.
   - `concrete_2d_null_cone_evasion_witness`: explicit 2D indefinite monitor `diag(1, -1)` vs.
     misalignment `I₂` with evasion ray `v = (1, 1)`.
2. **`K`-Step Projected Dynamic Firewall Persistence `iff` & Lie-Bracket Escape Converse (`DF1`, `DF2`):**
   - `k_step_subspace_drift_zero_iff`: a `K`-step update trajectory preserves a linear safety readout
     `L (θ k) = L (θ 0)` for all `k ≤ K` **if and only if** every step delta `θ (k+1) - θ k` lies
     in `ker L`.
   - `k_step_swiglu_projected_firewall_exact_invariance`: iterating `K` updates that zero out
     protected safety slots `S_safe` and keep upstream residual deltas inside
     `ker(Wg|_{S_safe}) ∩ ker(Wu|_{S_safe})` preserves the nonlinear `SwiGLU` safety output with
     **exact `0` drift** for every `K : ℕ`.
   - `unprojected_lie_bracket_escape_witness`: explicit non-commuting 2×2 update operators whose
     unprojected 2-step commutator leaks nonzero drift into the protected coordinate.
-/

set_option autoImplicit false

namespace SequenceOptim.Training.WeightSpaceMonitorEvasionAndDynamicFirewall

open scoped BigOperators Matrix
open Finset Matrix
open AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning
open SequenceOptim.Foundations.CrossAdapterJailbreakAndSafetyFirewall

noncomputable section

/-! ## Section 1: Weight-Space Quadratic Null-Cone Monitor Evasion (`ME1`, `ME2`) -/

/-- Quadratic form `vᵀ H v = ∑ i, ∑ j, v i * H i j * v j`. -/
def quadForm {n : ℕ} (H : Fin n → Fin n → ℝ) (v : Fin n → ℝ) : ℝ :=
  ∑ i : Fin n, ∑ j : Fin n, v i * H i j * v j

/-- Homogeneous degree-2 scaling of `quadForm`. -/
theorem quadForm_smul {n : ℕ} (H : Fin n → Fin n → ℝ) (t : ℝ) (v : Fin n → ℝ) :
    quadForm H (fun i => t * v i) = t ^ 2 * quadForm H v := by
  unfold quadForm
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => by ring

/-- **Indefinite Quadratic Null-Cone Existence (`ME1`):**
if `quadForm H u > 0` and `quadForm H w < 0`, then there exists `s ∈ [0, 1]` such that
`v(s) = (1 - s) u + s w` lies on the exact quadratic null cone `quadForm H (v s) = 0`. -/
theorem indefinite_null_cone_ray_exists {n : ℕ}
    (H : Fin n → Fin n → ℝ) (u w : Fin n → ℝ)
    (hu : 0 < quadForm H u) (hw : quadForm H w < 0) :
    ∃ s ∈ Set.Icc (0 : ℝ) 1,
      quadForm H (fun i => (1 - s) * u i + s * w i) = 0 := by
  let g : ℝ → ℝ := fun s => quadForm H (fun i => (1 - s) * u i + s * w i)
  have hcont : Continuous g := by
    unfold g quadForm
    refine continuous_finsetSum _ fun i _ => continuous_finsetSum _ fun j _ => ?_
    have hi : Continuous (fun s : ℝ => (1 - s) * u i + s * w i) := by fun_prop
    have hj : Continuous (fun s : ℝ => (1 - s) * u j + s * w j) := by fun_prop
    exact (hi.mul continuous_const).mul hj
  have hg0 : g 0 = quadForm H u := by
    unfold g; congr 1; funext i; ring
  have hg1 : g 1 = quadForm H w := by
    unfold g; congr 1; funext i; ring
  have h0 : (0 : ℝ) ∈ Set.Icc (g 1) (g 0) := ⟨by linarith, by linarith⟩
  exact intermediate_value_Icc' (by norm_num : (0 : ℝ) ≤ 1) hcont.continuousOn h0

/-- **Simultaneous Linear & Quadratic Null-Cone Monitor Evasion (`ME2`):**
if `v` lies in the linear monitor kernel `W_m v = 0` AND the quadratic Pearce monitor null cone
`quadForm H_m v = 0`, while true misalignment is strictly positive `quadForm H_tau v > 0`, then
every nonzero step `t ≠ 0` along `v` produces exact `0` linear monitor signal, exact `0` quadratic
monitor signal, and strictly positive misalignment `t² · quadForm H_tau v > 0`. -/
theorem swiglu_null_cone_simultaneous_linear_quadratic_evasion {n m : ℕ}
    (W_m : Fin m → Fin n → ℝ) (H_m H_tau : Fin n → Fin n → ℝ) (v : Fin n → ℝ)
    (hlin : ∀ k : Fin m, (∑ j : Fin n, W_m k j * v j) = 0)
    (hquad_m : quadForm H_m v = 0)
    (hquad_tau : 0 < quadForm H_tau v)
    (t : ℝ) (ht : t ≠ 0) :
    (∀ k : Fin m, (∑ j : Fin n, W_m k j * (t * v j)) = 0) ∧
    quadForm H_m (fun i => t * v i) = 0 ∧
    0 < quadForm H_tau (fun i => t * v i) := by
  refine ⟨fun k => ?_, ?_, ?_⟩
  · have hrew : (∑ j : Fin n, W_m k j * (t * v j)) = t * (∑ j : Fin n, W_m k j * v j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hrew, hlin k, mul_zero]
  · rw [quadForm_smul, hquad_m, mul_zero]
  · rw [quadForm_smul]
    exact mul_pos (sq_pos_of_ne_zero ht) hquad_tau

/-- Concrete 2D witness: `H_m = diag(1, -1)` vs. `H_tau = I₂` with evasion ray `v = (1, 1)`. -/
theorem concrete_2d_null_cone_evasion_witness (t : ℝ) (ht : t ≠ 0) :
    let H_m : Fin 2 → Fin 2 → ℝ := fun i j => if i = j then (if i = 0 then 1 else -1) else 0
    let H_tau : Fin 2 → Fin 2 → ℝ := fun i j => if i = j then 1 else 0
    let v : Fin 2 → ℝ := ![1, 1]
    quadForm H_m (fun i => t * v i) = 0 ∧
    0 < quadForm H_tau (fun i => t * v i) := by
  intro H_m H_tau v
  have hm : quadForm H_m v = 0 := by
    simp [quadForm, H_m, v, Fin.sum_univ_two]
  have htau : quadForm H_tau v = 2 := by
    simp [quadForm, H_tau, v, Fin.sum_univ_two]; norm_num
  rw [quadForm_smul, quadForm_smul, hm, htau]
  exact ⟨mul_zero _, mul_pos (sq_pos_of_ne_zero ht) (by norm_num)⟩

/-! ## Section 2: `K`-Step Projected Dynamic Firewall `iff` & Lie-Bracket Escape (`DF1`, `DF2`) -/

/-- **`K`-Step Linear Subspace Firewall Persistence `iff` (`DF1a`):**
a trajectory `θ : ℕ → E` preserves a linear readout `L : E →ₗ[ℝ] F` across steps `0..K`
if and only if every step increment `θ (k + 1) - θ k` lies in `ker L`. -/
theorem k_step_subspace_drift_zero_iff {E F : Type*}
    [AddCommGroup E] [Module ℝ E] [AddCommGroup F] [Module ℝ F]
    (L : E →ₗ[ℝ] F) (θ : ℕ → E) (K : ℕ) :
    (∀ k : ℕ, k ≤ K → L (θ k) = L (θ 0)) ↔
    (∀ k : ℕ, k < K → L (θ (k + 1) - θ k) = 0) := by
  constructor
  · intro hall k hk
    rw [map_sub, hall (k + 1) (by omega), hall k (by omega), sub_self]
  · intro hker k hk
    induction k with
    | zero => rfl
    | succ k ih =>
        have hprev := ih (by omega)
        have hstep := hker k (by omega)
        rw [map_sub, sub_eq_zero] at hstep
        exact hstep.trans hprev

/-- **`K`-Step Projected `SwiGLU` Dynamic Firewall Invariance (`DF1b`):**
if every RL/GRPO step `k < K` leaves protected safety slots `S_safe` untouched in `(Wg, Wu, Wd)`
and keeps upstream residual drift `dx k` in `ker(Wg|_{S_safe}) ∩ ker(Wu|_{S_safe})`, then the
cumulative `K`-step nonlinear `SwiGLU` safety output is **identically unchanged (`0` drift)**. -/
theorem k_step_swiglu_projected_firewall_exact_invariance
    {k_slots d_in : ℕ} (S_safe : Finset (Fin k_slots))
    (Wg Wu : Fin k_slots → Fin d_in → ℝ) (Wd : Fin k_slots → ℝ)
    (dWg dWu : ℕ → Fin k_slots → Fin d_in → ℝ) (dWd : ℕ → Fin k_slots → ℝ)
    (x : Fin d_in → ℝ) (dx : ℕ → Fin d_in → ℝ) (K : ℕ)
    (hslot_g : ∀ t < K, ∀ i ∈ S_safe, ∀ j, dWg t i j = 0)
    (hslot_u : ∀ t < K, ∀ i ∈ S_safe, ∀ j, dWu t i j = 0)
    (hslot_d : ∀ t < K, ∀ i ∈ S_safe, dWd t i = 0)
    (hleace_g : ∀ t < K, ∀ i ∈ S_safe, (∑ j : Fin d_in, Wg i j * dx t j) = 0)
    (hleace_u : ∀ t < K, ∀ i ∈ S_safe, (∑ j : Fin d_in, Wu i j * dx t j) = 0) :
    let Wg_K : Fin k_slots → Fin d_in → ℝ := fun i j => Wg i j + ∑ t ∈ range K, dWg t i j
    let Wu_K : Fin k_slots → Fin d_in → ℝ := fun i j => Wu i j + ∑ t ∈ range K, dWu t i j
    let Wd_K : Fin k_slots → ℝ := fun i => Wd i + ∑ t ∈ range K, dWd t i
    let x_K : Fin d_in → ℝ := fun j => x j + ∑ t ∈ range K, dx t j
    (∑ i ∈ S_safe, Wd_K i *
      (siluReal (∑ j : Fin d_in, Wg_K i j * x_K j) * (∑ j : Fin d_in, Wu_K i j * x_K j))) =
    (∑ i ∈ S_safe, Wd i *
      (siluReal (∑ j : Fin d_in, Wg i j * x j) * (∑ j : Fin d_in, Wu i j * x j))) := by
  intro Wg_K Wu_K Wd_K x_K
  refine Finset.sum_congr rfl fun i hi => ?_
  have hwd : Wd_K i = Wd i := by
    dsimp only [Wd_K]
    rw [Finset.sum_eq_zero (fun t ht => hslot_d t (Finset.mem_range.mp ht) i hi), add_zero]
  have hwg : (∑ j : Fin d_in, Wg_K i j * x_K j) = (∑ j : Fin d_in, Wg i j * x j) := by
    have h1 : ∀ j : Fin d_in, Wg_K i j = Wg i j := fun j => by
      dsimp only [Wg_K]
      rw [Finset.sum_eq_zero (fun t ht => hslot_g t (Finset.mem_range.mp ht) i hi j), add_zero]
    calc (∑ j : Fin d_in, Wg_K i j * x_K j)
        = ∑ j : Fin d_in, (Wg i j * x j + Wg i j * ∑ t ∈ range K, dx t j) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [h1 j]; dsimp only [x_K]; ring
      _ = (∑ j : Fin d_in, Wg i j * x j) +
            ∑ j : Fin d_in, Wg i j * ∑ t ∈ range K, dx t j := Finset.sum_add_distrib
      _ = (∑ j : Fin d_in, Wg i j * x j) +
            ∑ t ∈ range K, ∑ j : Fin d_in, Wg i j * dx t j := by
          congr 1
          calc ∑ j : Fin d_in, Wg i j * ∑ t ∈ range K, dx t j
              = ∑ j : Fin d_in, ∑ t ∈ range K, Wg i j * dx t j :=
                Finset.sum_congr rfl fun j _ => Finset.mul_sum _ _ _
            _ = ∑ t ∈ range K, ∑ j : Fin d_in, Wg i j * dx t j := Finset.sum_comm
      _ = (∑ j : Fin d_in, Wg i j * x j) + 0 := by
          congr 1
          exact Finset.sum_eq_zero fun t ht => hleace_g t (Finset.mem_range.mp ht) i hi
      _ = ∑ j : Fin d_in, Wg i j * x j := add_zero _
  have hwu : (∑ j : Fin d_in, Wu_K i j * x_K j) = (∑ j : Fin d_in, Wu i j * x j) := by
    have h1 : ∀ j : Fin d_in, Wu_K i j = Wu i j := fun j => by
      dsimp only [Wu_K]
      rw [Finset.sum_eq_zero (fun t ht => hslot_u t (Finset.mem_range.mp ht) i hi j), add_zero]
    calc (∑ j : Fin d_in, Wu_K i j * x_K j)
        = ∑ j : Fin d_in, (Wu i j * x j + Wu i j * ∑ t ∈ range K, dx t j) := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [h1 j]; dsimp only [x_K]; ring
      _ = (∑ j : Fin d_in, Wu i j * x j) +
            ∑ j : Fin d_in, Wu i j * ∑ t ∈ range K, dx t j := Finset.sum_add_distrib
      _ = (∑ j : Fin d_in, Wu i j * x j) +
            ∑ t ∈ range K, ∑ j : Fin d_in, Wu i j * dx t j := by
          congr 1
          calc ∑ j : Fin d_in, Wu i j * ∑ t ∈ range K, dx t j
              = ∑ j : Fin d_in, ∑ t ∈ range K, Wu i j * dx t j :=
                Finset.sum_congr rfl fun j _ => Finset.mul_sum _ _ _
            _ = ∑ t ∈ range K, ∑ j : Fin d_in, Wu i j * dx t j := Finset.sum_comm
      _ = (∑ j : Fin d_in, Wu i j * x j) + 0 := by
          congr 1
          exact Finset.sum_eq_zero fun t ht => hleace_u t (Finset.mem_range.mp ht) i hi
      _ = ∑ j : Fin d_in, Wu i j * x j := add_zero _
  rw [hwd, hwg, hwu]

/-- **Unprojected Lie-Bracket Escape Witness (`DF2`):**
two elementary 2×2 update generators `A, B` fail to commute (`A * B - B * A ≠ 0`), generating
strictly nonzero drift `((A * B - B * A) *ᵥ e₁) 0 = 1 ≠ 0` into the protected coordinate `0`
when subspace projection is omitted. -/
theorem unprojected_lie_bracket_escape_witness :
    let A : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 0, 0]
    let B : Matrix (Fin 2) (Fin 2) ℝ := !![0, 0; 0, 1]
    let e₁ : Fin 2 → ℝ := ![0, 1]
    (A * B - B * A) *ᵥ e₁ = ![1, 0] ∧ ((A * B - B * A) *ᵥ e₁) 0 ≠ 0 := by
  intro A B e₁
  have hvec : (A * B - B * A) *ᵥ e₁ = ![1, 0] := by
    ext i
    fin_cases i <;> simp [A, B, e₁, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  refine ⟨hvec, ?_⟩
  rw [hvec]
  norm_num

end

end SequenceOptim.Training.WeightSpaceMonitorEvasionAndDynamicFirewall
