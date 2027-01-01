import Mathlib
import EconomicNetworks.Hodge.SpectralGraphExpansionHodge

/-!
# Exact `L`-Smooth Descent Lemma & Sharp `2 / L` Edge-of-Stability Bifurcation

Exact quadratic-bound descent, unique optimality of `η = 1 / L`, the 3-regime Edge-of-Stability
trichotomy (`0 < η < 2/L`, `η = 2/L`, `η > 2/L`), and sharpness of
`SpectralGraphExpansionHodge.sheafStep`'s `2 / λ_max` consensus threshold.
-/

namespace SequenceOptim.Training.StochasticGradientNoiseEscape

set_option autoImplicit false

open scoped BigOperators
open Filter Topology
open EconomicNetworks.Hodge.DiscreteHodge
open EconomicNetworks.Foundations.CellularSheafObstruction
open EconomicNetworks.Hodge.SpectralGraphExpansionHodge

section EdgeOfStability

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- `L`-smoothness quadratic upper bound:
`f(y) ≤ f(x) + ⟨g(x), y - x⟩ + (L / 2) ‖y - x‖²` for all `x, y : E`. -/
def IsLSmooth (f : E → ℝ) (g : E → E) (L : ℝ) : Prop :=
  ∀ x y : E, f y ≤ f x + inner ℝ (g x) (y - x) + (L / 2) * ‖y - x‖ ^ 2

/-- One step of gradient descent with step size `η` along gradient field `g`. -/
def gdStep (g : E → E) (η : ℝ) (w : E) : E :=
  w - η • g w

/-- Homogeneous quadratic form `f(w) = (1 / 2) ⟨w, H w⟩` of a linear operator `H`. -/
noncomputable def quadForm (H : E →ₗ[ℝ] E) (w : E) : ℝ :=
  (1 / 2 : ℝ) * inner ℝ w (H w)

/-- One step of gradient descent on the quadratic form `quadForm H`: `w ↦ w - η H w`. -/
def quadStep (H : E →ₗ[ℝ] E) (η : ℝ) (w : E) : E :=
  w - η • H w

/-- **Exact `L`-Smooth Descent Lemma:**
For any `L`-smooth pair `(f, g)` and ANY step size `η : ℝ`,
`f(w - η g(w)) ≤ f(w) - η (1 - η L / 2) ‖g(w)‖²`. -/
theorem lsmooth_descent_lemma {f : E → ℝ} {g : E → E} {L : ℝ}
    (hsmooth : IsLSmooth f g L) (η : ℝ) (w : E) :
    f (gdStep g η w) ≤ f w - η * (1 - η * L / 2) * ‖g w‖ ^ 2 := by
  have h := hsmooth w (gdStep g η w)
  have hdiff : gdStep g η w - w = -(η • g w) := by unfold gdStep; abel
  rw [hdiff, inner_neg_right, real_inner_smul_right, real_inner_self_eq_norm_sq, norm_neg,
    norm_smul, Real.norm_eq_abs, mul_pow, sq_abs] at h
  linarith

/-- **Strict Descent Below the `2 / L` Edge-of-Stability Threshold:**
Whenever `0 < L`, `0 < η < 2 / L`, and `g w ≠ 0`, one GD step strictly decreases `f`. -/
theorem lsmooth_strict_descent_of_lt_two_div {f : E → ℝ} {g : E → E} {L η : ℝ}
    (hsmooth : IsLSmooth f g L) (hL : 0 < L) (hη0 : 0 < η) (hη2 : η < 2 / L)
    {w : E} (hg : g w ≠ 0) :
    f (gdStep g η w) < f w := by
  have hdesc := lsmooth_descent_lemma hsmooth η w
  have hηL : η * L < 2 := (lt_div_iff₀ hL).mp hη2
  have hdrop : 0 < η * (1 - η * L / 2) * ‖g w‖ ^ 2 :=
    mul_pos (mul_pos hη0 (by linarith)) (pow_pos (norm_pos_iff.mpr hg) 2)
  linarith

/-- **Optimal `L`-Smooth Step Size (`η = 1 / L`):**
`η = 1 / L` uniquely maximizes the guaranteed descent coefficient `η (1 - η L / 2)` over `ℝ`,
achieving `f(w - (1/L) g(w)) ≤ f(w) - (1 / (2 L)) ‖g(w)‖²`. -/
theorem lsmooth_optimal_step_descent {f : E → ℝ} {g : E → E} {L : ℝ}
    (hsmooth : IsLSmooth f g L) (hL : 0 < L) (w : E) :
    f (gdStep g (1 / L) w) ≤ f w - (1 / (2 * L)) * ‖g w‖ ^ 2 ∧
    (∀ η : ℝ, η * (1 - η * L / 2) ≤ (1 / L) * (1 - (1 / L) * L / 2)) ∧
    (∀ η : ℝ, η * (1 - η * L / 2) = (1 / L) * (1 - (1 / L) * L / 2) ↔ η = 1 / L) := by
  have hcoef_eq : (1 / L) * (1 - (1 / L) * L / 2) = 1 / (2 * L) := by field_simp [hL.ne']; ring
  have hident : ∀ η : ℝ, (1 / (2 * L)) - η * (1 - η * L / 2) = (L / 2) * (η - 1 / L) ^ 2 := fun η => by
    field_simp [hL.ne']; ring
  refine ⟨by simpa only [hcoef_eq] using lsmooth_descent_lemma hsmooth (1 / L) w, fun η => ?_, fun η => ?_⟩
  · rw [hcoef_eq]; linarith [hident η, mul_nonneg (show (0 : ℝ) ≤ L / 2 by linarith) (sq_nonneg (η - 1 / L))]
  · rw [hcoef_eq]
    refine ⟨fun heq => ?_, fun h => by rw [h, hcoef_eq]⟩
    have h0 : (L / 2) * (η - 1 / L) ^ 2 = 0 := by linarith [hident η]
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp ((mul_eq_zero.mp h0).resolve_left (by linarith)))

/-- **Exact Residual-Zero Quadratic Taylor Identity:**
For any symmetric operator `H`, `quadForm H y = quadForm H x + ⟨H x, y - x⟩ + quadForm H (y - x)`. -/
theorem quadForm_taylor_exact {H : E →ₗ[ℝ] E} (hH : H.IsSymmetric) (x y : E) :
    quadForm H y = quadForm H x + inner ℝ (H x) (y - x) + quadForm H (y - x) := by
  unfold quadForm
  conv_lhs => rw [show y = x + (y - x) by abel]
  rw [map_add, inner_add_left, inner_add_right, inner_add_right]
  have h1 : inner ℝ (y - x) (H x) = inner ℝ x (H (y - x)) :=
    (real_inner_comm (y - x) (H x)).symm.trans (hH x (y - x))
  linarith [hH x (y - x)]

/-- Any symmetric operator `H` with quadratic upper bound `⟨v, H v⟩ ≤ L ‖v‖²` makes
`(quadForm H, H)` strictly `L`-smooth. -/
theorem quadForm_isLSmooth {H : E →ₗ[ℝ] E} (hH : H.IsSymmetric) {L : ℝ}
    (hub : ∀ v : E, inner ℝ v (H v) ≤ L * ‖v‖ ^ 2) :
    IsLSmooth (quadForm H) H L := fun x y => by
  rw [quadForm_taylor_exact hH x y]; unfold quadForm; linarith [hub (y - x)]

/-- **Exact Eigenmode Trajectory of Quadratic Gradient Descent:**
Along any eigenmode `H v = L • v`, `(I - η H)^t v = (1 - η L)^t • v`, with exact norm
`|1 - η L|^t ‖v‖` and exact quadratic energy `(1 - η L)^{2t} quadForm H v`. -/
theorem quadStep_eigen_iter (H : E →ₗ[ℝ] E) {v : E} {L : ℝ}
    (heig : H v = L • v) (η : ℝ) (t : ℕ) :
    (quadStep H η)^[t] v = (1 - η * L) ^ t • v ∧
    ‖(quadStep H η)^[t] v‖ = |1 - η * L| ^ t * ‖v‖ ∧
    quadForm H ((quadStep H η)^[t] v) = (1 - η * L) ^ (2 * t) * quadForm H v := by
  have hvec : (quadStep H η)^[t] v = (1 - η * L) ^ t • v := by
    induction t with
    | zero => simp
    | succ t ih =>
      rw [Function.iterate_succ_apply', ih, quadStep, map_smul, heig, smul_smul, smul_smul, ← sub_smul]
      congr 1; rw [pow_succ']; ring
  refine ⟨hvec, by rw [hvec, norm_smul, Real.norm_eq_abs, abs_pow], ?_⟩
  rw [hvec]; unfold quadForm; rw [map_smul, real_inner_smul_left, real_inner_smul_right]
  rw [show (1 - η * L) ^ (2 * t) = (1 - η * L) ^ t * (1 - η * L) ^ t by rw [← pow_add, show t + t = 2 * t by omega]]
  ring

/-- **Exact 3-Regime Edge-of-Stability Bifurcation Trichotomy (`η = 2 / L`):**
For ANY linear operator `H`, nonzero eigenvector `v` with positive eigenvalue `L > 0`
(`H v = L • v`), and positive step size `η > 0`, letting `w_t = (quadStep H η)^[t] v`:
1. **Stable Convergence (`0 < η < 2 / L`):** `|1 - η L| < 1`, monotone norm & energy decay, and
   `‖w_t‖ → 0` and `quadForm H w_t → 0` as `t → ∞`;
2. **Exact Edge of Stability (`η = 2 / L`):** exact 2-period non-decaying oscillation
   `w_{t+1} = -w_t`, `w_t = (-1)^t • v`, `w_{t+2} = w_t`, `‖w_t‖ = ‖v‖`, and
   `quadForm H w_t = quadForm H v` for all `t`;
3. **Instability / Escape (`η > 2 / L`):** strict monotone growth `‖w_t‖ < ‖w_{t+1}‖` and
   `quadForm H w_t < quadForm H w_{t+1}`, with `‖w_t‖ → +∞` and `quadForm H w_t → +∞`! -/
theorem edge_of_stability_trichotomy (H : E →ₗ[ℝ] E) {v : E} {L η : ℝ}
    (hL : 0 < L) (hv : v ≠ 0) (heig : H v = L • v) (hη : 0 < η) :
    let w : ℕ → E := fun t => (quadStep H η)^[t] v
    (η < 2 / L →
      |1 - η * L| < 1 ∧
      (∀ t, ‖w (t + 1)‖ ≤ ‖w t‖ ∧ quadForm H (w (t + 1)) ≤ quadForm H (w t)) ∧
      Tendsto (fun t => ‖w t‖) atTop (nhds 0) ∧
      Tendsto (fun t => quadForm H (w t)) atTop (nhds 0)) ∧
    (η = 2 / L →
      ∀ t, w t = (-1 : ℝ) ^ t • v ∧ w (t + 1) = -w t ∧ w (t + 2) = w t ∧
        ‖w t‖ = ‖v‖ ∧ quadForm H (w t) = quadForm H v) ∧
    (2 / L < η →
      (∀ t, ‖w t‖ < ‖w (t + 1)‖ ∧ quadForm H (w t) < quadForm H (w (t + 1))) ∧
      Tendsto (fun t => ‖w t‖) atTop atTop ∧
      Tendsto (fun t => quadForm H (w t)) atTop atTop) := by
  intro w
  have hv_pos : 0 < ‖v‖ := norm_pos_iff.mpr hv
  have hfv_pos : 0 < quadForm H v := by
    rw [show quadForm H v = (1 / 2 : ℝ) * L * ‖v‖ ^ 2 by
      unfold quadForm; rw [heig, real_inner_smul_right, real_inner_self_eq_norm_sq]; ring]
    positivity
  have hiter := fun t => quadStep_eigen_iter H heig η t
  refine ⟨?_, ?_, ?_⟩
  · intro hlt
    have hηL_lt2 : η * L < 2 := (lt_div_iff₀ hL).mp hlt
    have habs_lt : |1 - η * L| < 1 := abs_lt.mpr ⟨by linarith, by linarith [mul_pos hη hL]⟩
    have hsq_lt : (1 - η * L) ^ 2 < 1 := by rw [← sq_abs]; nlinarith [abs_nonneg (1 - η * L)]
    refine ⟨habs_lt, fun t => ?_, ?_, ?_⟩
    · constructor
      · change ‖(quadStep H η)^[t + 1] v‖ ≤ ‖(quadStep H η)^[t] v‖
        rw [(hiter (t + 1)).2.1, (hiter t).2.1, pow_succ]
        nlinarith [mul_nonneg (pow_nonneg (abs_nonneg (1 - η * L)) t) hv_pos.le]
      · change quadForm H ((quadStep H η)^[t + 1] v) ≤ quadForm H ((quadStep H η)^[t] v)
        rw [(hiter (t + 1)).2.2, (hiter t).2.2, pow_mul, pow_mul, pow_succ]
        nlinarith [mul_nonneg (pow_nonneg (sq_nonneg (1 - η * L)) t) hfv_pos.le]
    · rw [show (fun t => ‖w t‖) = fun t => |1 - η * L| ^ t * ‖v‖ from funext fun t => (hiter t).2.1]
      simpa only [zero_mul] using (tendsto_pow_atTop_nhds_zero_of_lt_one (abs_nonneg _) habs_lt).mul_const ‖v‖
    · rw [show (fun t => quadForm H (w t)) = fun t => ((1 - η * L) ^ 2) ^ t * quadForm H v from
        funext fun t => by rw [(hiter t).2.2, pow_mul]]
      simpa only [zero_mul] using (tendsto_pow_atTop_nhds_zero_of_lt_one (sq_nonneg _) hsq_lt).mul_const (quadForm H v)
  · intro heq t
    have hmul : 1 - η * L = -1 := by rw [heq, div_mul_cancel₀ _ hL.ne']; norm_num
    have hwt : w t = (-1 : ℝ) ^ t • v := by simpa [w, hmul] using (hiter t).1
    have hwt1 : w (t + 1) = -w t := by
      rw [show w (t + 1) = (-1 : ℝ) ^ (t + 1) • v by simpa [w, hmul] using (hiter (t + 1)).1,
        hwt, pow_succ, mul_neg_one, neg_smul]
    have hwt2 : w (t + 2) = w t := by
      rw [show w (t + 2) = (-1 : ℝ) ^ (t + 2) • v by simpa [w, hmul] using (hiter (t + 2)).1,
        hwt, pow_add, show (-1 : ℝ) ^ 2 = 1 by norm_num, mul_one]
    exact ⟨hwt, hwt1, hwt2, by simpa [w, hmul] using (hiter t).2.1,
      by have := (hiter t).2.2; rw [hmul, pow_mul] at this; simpa [w] using this⟩
  · intro hgt
    have hηL_gt2 : 2 < η * L := (div_lt_iff₀ hL).mp hgt
    have hrate_gt1 : 1 < η * L - 1 := by linarith
    have habs_eq : |1 - η * L| = η * L - 1 := by rw [abs_of_neg (by linarith)]; ring
    have hsq_gt1 : 1 < (η * L - 1) ^ 2 := by nlinarith
    have hsq_eq : (1 - η * L) ^ 2 = (η * L - 1) ^ 2 := by ring
    refine ⟨fun t => ?_, ?_, ?_⟩
    · constructor
      · change ‖(quadStep H η)^[t] v‖ < ‖(quadStep H η)^[t + 1] v‖
        rw [(hiter t).2.1, (hiter (t + 1)).2.1, habs_eq, pow_succ]
        nlinarith [mul_pos (pow_pos (by linarith : 0 < η * L - 1) t) hv_pos]
      · change quadForm H ((quadStep H η)^[t] v) < quadForm H ((quadStep H η)^[t + 1] v)
        rw [(hiter t).2.2, (hiter (t + 1)).2.2, pow_mul, pow_mul, hsq_eq, pow_succ ((η * L - 1) ^ 2) t]
        nlinarith [mul_pos (pow_pos (by linarith : 0 < (η * L - 1) ^ 2) t) hfv_pos]
    · rw [show (fun t => ‖w t‖) = fun t => (η * L - 1) ^ t * ‖v‖ from
        funext fun t => by rw [(hiter t).2.1, habs_eq]]
      exact (tendsto_pow_atTop_atTop_of_one_lt hrate_gt1).atTop_mul_const hv_pos
    · rw [show (fun t => quadForm H (w t)) = fun t => ((η * L - 1) ^ 2) ^ t * quadForm H v from
        funext fun t => by rw [(hiter t).2.2, pow_mul, hsq_eq]]
      exact (tendsto_pow_atTop_atTop_of_one_lt hsq_gt1).atTop_mul_const hfv_pos

/-- **Sharpness of `SpectralGraphExpansionHodge`'s `2 / λ_max` Sheaf Consensus Threshold:**
Along any nonzero-eigenvalue eigenmode `e_i = sheafEigenbasis F i` (`μ_i > 0`) of the cellular
sheaf Laplacian `L_F`, `sheafStep F η` undergoes the exact 3-regime Edge-of-Stability bifurcation
at `η = 2 / μ_i` (converges `< 2/μ_i`, exact 2-cycle at `= 2/μ_i`, diverges to `+∞` for `> 2/μ_i`). -/
theorem sheafLaplacian_edge_of_stability_bifurcation {V E_g : Type*} [Fintype V] [Fintype E_g]
    {G : DirGraph V E_g} (F : CellularSheaf G)
    (i : Fin (Module.finrank ℝ (C0 F))) {η : ℝ}
    (hμ : 0 < sheafEigenvalues F i) (hη : 0 < η) :
    let e := sheafEigenbasis F i
    let μ := sheafEigenvalues F i
    (η < 2 / μ → Tendsto (fun t => ‖(sheafStep F η)^[t] e‖) atTop (nhds 0)) ∧
    (η = 2 / μ → ∀ t, (sheafStep F η)^[t] e = (-1 : ℝ) ^ t • e ∧
      ‖(sheafStep F η)^[t] e‖ = 1) ∧
    (2 / μ < η → Tendsto (fun t => ‖(sheafStep F η)^[t] e‖) atTop atTop) := by
  intro e μ
  have he_norm : ‖e‖ = 1 := (sheafEigenbasis F).orthonormal.1 i
  have he_ne : e ≠ 0 := fun h0 => by rw [h0, norm_zero] at he_norm; norm_num at he_norm
  have hstep_eq : (sheafStep F η : C0 F → C0 F) = quadStep (sheafLaplacian F) η :=
    funext fun φ => by simp [sheafStep, quadStep]
  have htri := edge_of_stability_trichotomy (sheafLaplacian F) hμ he_ne
    (sheafLaplacian_apply_eigenbasis F i) hη
  rw [hstep_eq]
  exact ⟨fun hlt => (htri.1 hlt).2.2.1,
    fun heq t => ⟨(htri.2.1 heq t).1, (htri.2.1 heq t).2.2.2.1.trans he_norm⟩,
    fun hgt => (htri.2.2 hgt).2.1⟩

end EdgeOfStability

end SequenceOptim.Training.StochasticGradientNoiseEscape
