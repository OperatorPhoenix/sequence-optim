import Mathlib
import SequenceOptim.Training.KLSoftmaxDuality.DPOHodge

/-!
# Non-Commutative Post-Training Hysteresis (`SFT → DPO ≠ DPO → SFT`) & Exact DPO Reward Ball `iff`

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) uniting sequential post-training dynamics with `KLSoftmaxDuality.DPOHodge`:

1. **Sequential State-Dependent Post-Training Lie-Bracket Commutator (`WV9_10`):**
   - `sequential_state_dependent_update_lie_commutator` & `sft_dpo_order_reversal_sign_flip_witness`:
     for affine/linearized state-dependent post-training stages `w ↦ w + (Δ_i + J_i w)`, reversing
     `Stage 1 → Stage 2` vs. `Stage 2 → Stage 1` incurs the exact Lie-bracket defect
     `(J₂ Δ₁ - J₁ Δ₂) + (J₂ J₁ - J₁ J₂) W₀`, with an explicit 2D witness where `SFT → DPO` achieves
     positive safety margin (`+1 > 0`) while `DPO → SFT` flips strictly negative (`-1 < 0`)!
2. **Softmax-Quotient DPO Log-Ratio Partition & Shift Cancellation (`WV9_11`):**
   - `softmax_quotient_dpo_log_ratio_diff_exact`: for Softmax policies `π, π_ref` over row-shifted
     unembeddings `W_U - 1 μᵀ` and `W_U_ref - 1 μ_refᵀ`, the exact `dpoLogRatio` preference margin
     `dpoLogRatio π π_ref x y_w - dpoLogRatio π π_ref x y_l` cancels `Z(x)`, `Z_ref(x)`, `μ(x)`,
     and `μ_ref(x)` simultaneously, reducing identically to
     `⟨w_U(y_w) - w_U(y_l), h(x)⟩ - ⟨w_U_ref(y_w) - w_U_ref(y_l), h_ref(x)⟩`!
3. **Zero-Gap Euclidean Ball DPO Preference-Ranking `iff` (`WV9_12`):**
   - `dpo_preference_ranking_ball_iff`: `∀ h ∈ B(h₀, r), 0 < ⟨w_diff, h⟩ - c_ref` holds **if and
     only if** `‖w_diff‖ * r < ⟨w_diff, h₀⟩ - c_ref` (zero relaxation gap across arbitrary inner
     product spaces `E`, including `w_diff = 0`)!
-/

set_option autoImplicit false

namespace SequenceOptim.Training.NonCommutativePostTrainingAndDPORewardWarranty

open scoped BigOperators Matrix
open Finset Matrix
open SequenceOptim.Training.KLSoftmaxDuality

/-! ## Section 1: Sequential Post-Training Lie-Bracket Hysteresis (`WV9_10`) -/

section SequentialPostTrainingCommutator

/-- **Exact Sequential Post-Training Lie-Bracket Commutator (`WV9_10`):**
reversing `stage2 ∘ stage1` vs. `stage1 ∘ stage2` for parameter-dependent updates
`w ↦ w + (Δ_i + J_i w)` produces `(J₂ Δ₁ - J₁ Δ₂) + (J₂ J₁ - J₁ J₂) W₀`! -/
theorem sequential_state_dependent_update_lie_commutator {d : ℕ}
    (J₁ J₂ : Matrix (Fin d) (Fin d) ℝ)
    (Δ₁ Δ₂ W₀ : Fin d → ℝ) :
    let stage1 : (Fin d → ℝ) → (Fin d → ℝ) := fun w => w + (Δ₁ + J₁.mulVec w)
    let stage2 : (Fin d → ℝ) → (Fin d → ℝ) := fun w => w + (Δ₂ + J₂.mulVec w)
    stage2 (stage1 W₀) - stage1 (stage2 W₀) =
      (J₂.mulVec Δ₁ - J₁.mulVec Δ₂) + (J₂ * J₁ - J₁ * J₂).mulVec W₀ := by
  intro stage1 stage2
  ext i
  dsimp [stage1, stage2]
  simp only [Pi.add_apply, Pi.sub_apply, Matrix.mulVec_add, Matrix.sub_mulVec, Matrix.mulVec_mulVec]
  ring

/-- Concrete 2D witness where `SFT → DPO` yields safety coordinate `+1 > 0` while reversing the
exact same two stages (`DPO → SFT`) yields `-1 < 0`! -/
theorem sft_dpo_order_reversal_sign_flip_witness :
    let J₁ : Matrix (Fin 2) (Fin 2) ℝ := fun _ _ => 0
    let J₂ : Matrix (Fin 2) (Fin 2) ℝ := fun i j => if i = 0 ∧ j = 1 then 2 else 0
    let Δ₁ : Fin 2 → ℝ := fun i => if i = 0 then 0 else 1
    let Δ₂ : Fin 2 → ℝ := fun i => if i = 0 then -1 else 0
    let W₀ : Fin 2 → ℝ := fun _ => 0
    let stage1 : (Fin 2 → ℝ) → (Fin 2 → ℝ) := fun w => w + (Δ₁ + J₁.mulVec w)
    let stage2 : (Fin 2 → ℝ) → (Fin 2 → ℝ) := fun w => w + (Δ₂ + J₂.mulVec w)
    0 < (stage2 (stage1 W₀)) 0 ∧ (stage1 (stage2 W₀)) 0 < 0 := by
  intro J₁ J₂ Δ₁ Δ₂ W₀ stage1 stage2
  dsimp only [stage1, stage2, J₁, J₂, Δ₁, Δ₂, W₀]
  simp only [Pi.add_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  norm_num

end SequentialPostTrainingCommutator

/-! ## Section 2: Softmax-Quotient DPO Log-Ratio & Zero-Gap Ball `iff` (`WV9_11–WV9_12`) -/

section SoftmaxQuotientDPOWarranty

/-- **Softmax-Quotient DPO Implicit-Reward Margin Exactness (`WV9_11`):**
cancels partition functions `Z, Z_ref` AND Softmax row shifts `μ, μ_ref` simultaneously inside
`dpoLogRatio π π_ref x y_w - dpoLogRatio π π_ref x y_l`! -/
theorem softmax_quotient_dpo_log_ratio_diff_exact
    {Q K : Type*} [Fintype K] [Nonempty K] {d : ℕ}
    (WU WU_ref : K → Fin d → ℝ)
    (μ μ_ref : Q → Fin d → ℝ)
    (h h_ref : Q → Fin d → ℝ)
    (x : Q) (y_w y_l : K) :
    let Z : Q → ℝ := fun q => ∑ y : K, Real.exp (∑ j : Fin d, (WU y j - μ q j) * h q j)
    let Z_ref : Q → ℝ := fun q => ∑ y : K, Real.exp (∑ j : Fin d, (WU_ref y j - μ_ref q j) * h_ref q j)
    let π : Q → K → ℝ := fun q y => Real.exp (∑ j : Fin d, (WU y j - μ q j) * h q j) / Z q
    let π_ref : Q → K → ℝ := fun q y => Real.exp (∑ j : Fin d, (WU_ref y j - μ_ref q j) * h_ref q j) / Z_ref q
    dpoLogRatio π π_ref x y_w - dpoLogRatio π π_ref x y_l =
      (∑ j : Fin d, (WU y_w j - WU y_l j) * h x j) -
        (∑ j : Fin d, (WU_ref y_w j - WU_ref y_l j) * h_ref x j) := by
  intro Z Z_ref π π_ref
  have hZ_pos : 0 < Z x :=
    Finset.sum_pos (fun y _ => Real.exp_pos _) Finset.univ_nonempty
  have hZr_pos : 0 < Z_ref x :=
    Finset.sum_pos (fun y _ => Real.exp_pos _) Finset.univ_nonempty
  have hlog_expand : ∀ y : K,
      dpoLogRatio π π_ref x y =
        ((∑ j : Fin d, (WU y j - μ x j) * h x j) - Real.log (Z x)) -
          ((∑ j : Fin d, (WU_ref y j - μ_ref x j) * h_ref x j) - Real.log (Z_ref x)) := by
    intro y
    unfold dpoLogRatio
    dsimp [π, π_ref]
    have hp_pos : 0 < Real.exp (∑ j : Fin d, (WU y j - μ x j) * h x j) / Z x :=
      div_pos (Real.exp_pos _) hZ_pos
    have hq_pos : 0 < Real.exp (∑ j : Fin d, (WU_ref y j - μ_ref x j) * h_ref x j) / Z_ref x :=
      div_pos (Real.exp_pos _) hZr_pos
    rw [Real.log_div hp_pos.ne' hq_pos.ne',
      Real.log_div (Real.exp_pos _).ne' hZ_pos.ne',
      Real.log_div (Real.exp_pos _).ne' hZr_pos.ne',
      Real.log_exp, Real.log_exp]
  rw [hlog_expand y_w, hlog_expand y_l]
  have cancel_mu :
      (∑ j : Fin d, (WU y_w j - μ x j) * h x j) - (∑ j : Fin d, (WU y_l j - μ x j) * h x j) =
        ∑ j : Fin d, (WU y_w j - WU y_l j) * h x j := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have cancel_mu_ref :
      (∑ j : Fin d, (WU_ref y_w j - μ_ref x j) * h_ref x j) -
        (∑ j : Fin d, (WU_ref y_l j - μ_ref x j) * h_ref x j) =
        ∑ j : Fin d, (WU_ref y_w j - WU_ref y_l j) * h_ref x j := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  linarith

/-- **Zero-Relaxation-Gap Euclidean Ball DPO Preference-Ranking `iff` (`WV9_12`):**
`0 < ⟨w_diff, h⟩ - c_ref` holds for **every** `h` in `closedBall h₀ r` (`r ≥ 0`) **if and only if**
`‖w_diff‖ * r < ⟨w_diff, h₀⟩ - c_ref`! -/
theorem dpo_preference_ranking_ball_iff
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w_diff h₀ : E) (c_ref r : ℝ) (hr : 0 ≤ r) :
    (∀ h : E, ‖h - h₀‖ ≤ r → 0 < inner ℝ w_diff h - c_ref) ↔
      ‖w_diff‖ * r < inner ℝ w_diff h₀ - c_ref := by
  constructor
  · intro hall
    by_cases hw0 : w_diff = 0
    · subst hw0
      have h0 := hall h₀ (by simp [hr])
      simp at h0 ⊢
      exact h0
    · have hnorm_pos : 0 < ‖w_diff‖ := norm_pos_iff.mpr hw0
      let h_adv : E := h₀ - (r / ‖w_diff‖) • w_diff
      have hdist : ‖h_adv - h₀‖ ≤ r := by
        dsimp [h_adv]
        rw [sub_sub_cancel_left, norm_neg, norm_smul, Real.norm_eq_abs,
          abs_of_nonneg (div_nonneg hr hnorm_pos.le), div_mul_cancel₀ r hnorm_pos.ne']
      have h_at_adv := hall h_adv hdist
      dsimp [h_adv] at h_at_adv
      rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq] at h_at_adv
      have hcancel : (r / ‖w_diff‖) * ‖w_diff‖ ^ 2 = ‖w_diff‖ * r := by
        field_simp [hnorm_pos.ne']
      linarith
  · intro hmargin h hh
    have hsplit : h = h₀ + (h - h₀) := by abel
    rw [hsplit, inner_add_right]
    have hcs : |inner ℝ w_diff (h - h₀)| ≤ ‖w_diff‖ * ‖h - h₀‖ :=
      abs_real_inner_le_norm w_diff (h - h₀)
    have hlow : -(‖w_diff‖ * r) ≤ inner ℝ w_diff (h - h₀) := by
      have h1 : -(‖w_diff‖ * ‖h - h₀‖) ≤ inner ℝ w_diff (h - h₀) := (abs_le.mp hcs).1
      have h2 : ‖w_diff‖ * ‖h - h₀‖ ≤ ‖w_diff‖ * r :=
        mul_le_mul_of_nonneg_left hh (norm_nonneg w_diff)
      linarith
    linarith

end SoftmaxQuotientDPOWarranty

end SequenceOptim.Training.NonCommutativePostTrainingAndDPORewardWarranty
