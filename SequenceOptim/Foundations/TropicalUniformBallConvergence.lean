import Mathlib
import AlgebraicInference.Foundations.LogSumExpAndMass

/-!
# Certified Uniform-Ball Tropical Convergence over `TopKRouterPolytope`

Defines the minimum wall-normal norm `minWallNorm`, proves the uniform closed-ball pairwise margin
lower bound `closedBall_margin_lower`, and proves finite inverse-temperature uniform-ball
certification and `β → ∞` convergence theorems for both Top-1 `ℓ₁` error and general Top-`k`
probability tail across `Metric.closedBall x r` (`r < topKRadius`).
-/

namespace SequenceOptim.Foundations.TropicalUniformBallConvergence
open AlgebraicInference.Foundations.LogSumExpAndMass

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.ConeAndWallBall

section UniformBallConvergence

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Minimum cross-boundary wall-normal norm `m_min = min_{i ∈ S, j ∉ S} ‖W_i - W_j‖`. -/
noncomputable def minWallNorm (W : ι → V) (S : Finset ι) (hwall : (wallPairs S).Nonempty) : ℝ :=
  (wallPairs S).inf' hwall (fun p => ‖W p.1 - W p.2‖)

theorem minWallNorm_pos {W : ι → V} {S : Finset ι} (hwall : (wallPairs S).Nonempty)
    {x : V} (hx : x ∈ TopKCone W S) :
    0 < minWallNorm W S hwall := by
  rw [minWallNorm, Finset.lt_inf'_iff]
  intro p hp; rw [mem_wallPairs_iff] at hp
  exact wallNormal_norm_pos_of_mem_topKCone hx hp.1 hp.2

/-- **Uniform Closed-Ball Margin Lower Bound:**
Inside any closed Euclidean ball `‖δ‖ ≤ r < r*(x, S)`, every cross-boundary logit gap
`⟨W_i - W_j, x + δ⟩` is uniformly bounded below by `(r*(x, S) - r) * m_min > 0`. -/
theorem closedBall_margin_lower {W : ι → V} {S : Finset ι} (hwall : (wallPairs S).Nonempty)
    {x δ : V} (hx : x ∈ TopKCone W S) {r : ℝ} (hr : r < topKRadius W S hwall x) (hδ : ‖δ‖ ≤ r)
    {i j : ι} (hi : i ∈ S) (hj : j ∉ S) :
    (topKRadius W S hwall x - r) * minWallNorm W S hwall ≤
      inner ℝ (W i) (x + δ) - inner ℝ (W j) (x + δ) := by
  have hp : (i, j) ∈ wallPairs S := (mem_wallPairs_iff S (i, j)).mpr ⟨hi, hj⟩
  have hnorm_pos := wallNormal_norm_pos_of_mem_topKCone hx hi hj
  have hrad_le : topKRadius W S hwall x ≤ wallDist W x (i, j) := Finset.inf'_le (wallDist W x) hp
  have hinner_x : ‖W i - W j‖ * topKRadius W S hwall x ≤ inner ℝ (W i - W j) x := by
    have h := (le_div_iff₀ hnorm_pos).mp hrad_le; linarith
  have hcs : -inner ℝ (W i - W j) δ ≤ ‖W i - W j‖ * ‖δ‖ :=
    le_trans (neg_le_abs _) (abs_real_inner_le_norm (W i - W j) δ)
  have hnorm_δ := mul_le_mul_of_nonneg_left hδ hnorm_pos.le
  have hstep1 : (topKRadius W S hwall x - r) * ‖W i - W j‖ ≤ inner ℝ (W i - W j) (x + δ) := by
    rw [inner_add_right]; linarith
  have hstep2 := mul_le_mul_of_nonneg_left
    (Finset.inf'_le (fun p : ι × ι => ‖W p.1 - W p.2‖) hp) (by linarith : 0 ≤ topKRadius W S hwall x - r)
  rw [← inner_sub_left]; exact le_trans hstep2 hstep1

private theorem exp_ge_of_inv_mul_log_le {Δ a β : ℝ} (hΔ : 0 < Δ) (ha : 0 < a)
    (hβ : Δ⁻¹ * Real.log a ≤ β) : a ≤ Real.exp (β * Δ) := by
  have hlog : Real.log a ≤ β * Δ := by
    have hmul := mul_le_mul_of_nonneg_left hβ hΔ.le
    have hsimp : Δ * (Δ⁻¹ * Real.log a) = Real.log a := by field_simp [hΔ.ne']
    linarith
  calc a = Real.exp (Real.log a) := (Real.exp_log ha).symm
    _ ≤ Real.exp (β * Δ) := Real.exp_le_exp.mpr hlog

/-- **Certified Uniform-Ball Top-1 Tropical Convergence (`TopKRouterPolytope` Bridge):**
For `x ∈ TopKCone W {i₀}` (`1 < |ι|`), any closed ball radius `r < r*(x, {i₀})`, any target `ℓ₁`
error `0 < ε < 2`, and any `β ≥ 0` above the explicit logarithmic threshold
`((r* - r) * m_min)⁻¹ * log ((N - 1) * (2 - ε) / ε)`, EVERY point `x + δ` with `‖δ‖ ≤ r` satisfies
`‖softmax β (W (x + δ)) - e_{i₀}‖₁ ≤ ε` uniformly. -/
theorem certified_uniform_ball_top1_l1 {W : ι → V} {i₀ : ι} (hcard : 1 < Fintype.card ι)
    (hwall : (wallPairs ({i₀} : Finset ι)).Nonempty)
    {x : V} (hx : x ∈ TopKCone W {i₀}) {r ε β : ℝ}
    (hr : r < topKRadius W {i₀} hwall x) (hε0 : 0 < ε) (hε2 : ε < 2) (hβ0 : 0 ≤ β)
    (hβ : ((topKRadius W {i₀} hwall x - r) * minWallNorm W {i₀} hwall)⁻¹ *
      Real.log ((((Fintype.card ι : ℝ) - 1) * (2 - ε)) / ε) ≤ β) :
    ∀ δ : V, ‖δ‖ ≤ r →
      l1Dist (softmax β (fun j => inner ℝ (W j) (x + δ))) (oneHot i₀) ≤ ε := by
  haveI : Nonempty ι := Fintype.card_pos_iff.mp (Nat.zero_lt_of_lt hcard)
  let Δ : ℝ := (topKRadius W {i₀} hwall x - r) * minWallNorm W {i₀} hwall
  have hΔ_pos : 0 < Δ := mul_pos (by linarith) (minWallNorm_pos hwall hx)
  have hN1_pos : (0 : ℝ) < (Fintype.card ι : ℝ) - 1 := by
    have : (1 : ℝ) < (Fintype.card ι : ℝ) := by exact_mod_cast hcard
    linarith
  have hexp_ge := exp_ge_of_inv_mul_log_le hΔ_pos
    (div_pos (mul_pos hN1_pos (by linarith)) hε0) hβ
  have hbound_ε :
      2 * ((Fintype.card ι : ℝ) - 1) / (((Fintype.card ι : ℝ) - 1) + Real.exp (β * Δ)) ≤ ε := by
    rw [div_le_iff₀ (by positivity)]
    linarith [(div_le_iff₀ hε0).mp hexp_ge]
  intro δ hδ
  exact le_trans (softmax_l1_oneHot_le hβ0 _ i₀ fun j hj =>
    closedBall_margin_lower hwall hx hr hδ (Finset.mem_singleton_self i₀) (by simp [hj])) hbound_ε

/-- Uniform convergence over `Metric.closedBall x r`: for every `ε > 0`, there is a single finite
inverse temperature `β₀` making `‖softmax β (W y) - e_{i₀}‖₁ ≤ ε` across the ENTIRE closed ball. -/
theorem top1_softmax_closedBall_uniform_converges {W : ι → V} {i₀ : ι}
    (hcard : 1 < Fintype.card ι) (hwall : (wallPairs ({i₀} : Finset ι)).Nonempty)
    {x : V} (hx : x ∈ TopKCone W {i₀}) {r : ℝ} (hr : r < topKRadius W {i₀} hwall x) :
    ∀ ε : ℝ, 0 < ε →
      ∃ β₀ : ℝ, ∀ β : ℝ, β₀ ≤ β → ∀ y ∈ Metric.closedBall x r,
        l1Dist (softmax β (fun j => inner ℝ (W j) y)) (oneHot i₀) ≤ ε := by
  intro ε hε
  let ε' : ℝ := min ε 1
  refine ⟨max 0 (((topKRadius W {i₀} hwall x - r) * minWallNorm W {i₀} hwall)⁻¹ *
    Real.log ((((Fintype.card ι : ℝ) - 1) * (2 - ε')) / ε')), fun β hβ y hy => ?_⟩
  have hle := certified_uniform_ball_top1_l1 hcard hwall hx hr (lt_min hε zero_lt_one)
    (lt_of_le_of_lt (min_le_right ε 1) (by norm_num)) (le_trans (le_max_left _ _) hβ)
    (le_trans (le_max_right _ _) hβ) (y - x) (by simpa [Metric.mem_closedBall, dist_eq_norm] using hy)
  rw [add_sub_cancel] at hle
  exact le_trans hle (min_le_left ε 1)

/-- Pointwise `Filter.Tendsto` tropical convergence to `e_{i₀}` at every point in `Metric.closedBall x r`. -/
theorem top1_softmax_tendsto_oneHot {W : ι → V} {i₀ : ι} (hcard : 1 < Fintype.card ι)
    (hwall : (wallPairs ({i₀} : Finset ι)).Nonempty) {x : V} (hx : x ∈ TopKCone W {i₀})
    {r : ℝ} (hr : r < topKRadius W {i₀} hwall x) {y : V} (hy : y ∈ Metric.closedBall x r) :
    Filter.Tendsto (fun β : ℝ => l1Dist (softmax β (fun j => inner ℝ (W j) y)) (oneHot i₀))
      Filter.atTop (nhds 0) := by
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨β₀, hβ₀⟩ := top1_softmax_closedBall_uniform_converges hcard hwall hx hr (ε / 2) (half_pos hε)
  refine ⟨β₀, fun β hβ => ?_⟩
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (l1Dist_nonneg _ _)]
  linarith [hβ₀ β hβ y hy]

/-- **Certified Uniform-Ball General Top-`k` Tail Concentration (`TopKRouterPolytope` Bridge):**
For any nontrivial `S` (`(wallPairs S).Nonempty`), `x ∈ TopKCone W S`, `r < r*(x, S)`, `0 < ε < 1`,
and `β ≥ 0` above `((r* - r) * m_min)⁻¹ * log ((|Sᶜ| * (1 - ε)) / (|S| * ε))`, EVERY `x + δ`
with `‖δ‖ ≤ r` has Top-`k` probability tail `1 - ∑_{i ∈ S} softmax β (W (x + δ)) i ≤ ε`. -/
theorem certified_uniform_ball_topk_tail {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x : V} (hx : x ∈ TopKCone W S) {r ε β : ℝ}
    (hr : r < topKRadius W S hwall x) (hε0 : 0 < ε) (hε1 : ε < 1) (hβ0 : 0 ≤ β)
    (hβ : ((topKRadius W S hwall x - r) * minWallNorm W S hwall)⁻¹ *
      Real.log (((Sᶜ.card : ℝ) * (1 - ε)) / ((S.card : ℝ) * ε)) ≤ β) :
    ∀ δ : V, ‖δ‖ ≤ r →
      1 - ∑ i ∈ S, softmax β (fun j => inner ℝ (W j) (x + δ)) i ≤ ε := by
  have hS := ((wallPairs_nonempty_iff S).mp hwall).1
  have hSc := ((wallPairs_nonempty_iff S).mp hwall).2
  have hS_pos : (0 : ℝ) < (S.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr hS)
  have hSc_pos : (0 : ℝ) < (Sᶜ.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr hSc)
  let Δ : ℝ := (topKRadius W S hwall x - r) * minWallNorm W S hwall
  have hΔ_pos : 0 < Δ := mul_pos (by linarith) (minWallNorm_pos hwall hx)
  have hexp_ge := exp_ge_of_inv_mul_log_le hΔ_pos
    (div_pos (mul_pos hSc_pos (by linarith)) (mul_pos hS_pos hε0)) hβ
  have hbound_ε :
      ((Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) /
        ((S.card : ℝ) + (Sᶜ.card : ℝ) * Real.exp (-(β * Δ))) ≤ ε := by
    rw [div_le_iff₀ (by positivity)]
    have hmul : (Sᶜ.card : ℝ) * (1 - ε) ≤ (S.card : ℝ) * ε * Real.exp (β * Δ) := by
      linarith [(div_le_iff₀ (mul_pos hS_pos hε0)).mp hexp_ge]
    have hmul_neg := mul_le_mul_of_nonneg_right hmul (Real.exp_pos (-(β * Δ))).le
    have hexp_cancel : Real.exp (β * Δ) * Real.exp (-(β * Δ)) = 1 := by rw [← Real.exp_add]; simp
    have hsimp : (S.card : ℝ) * ε * Real.exp (β * Δ) * Real.exp (-(β * Δ)) = (S.card : ℝ) * ε := by
      linear_combination ((S.card : ℝ) * ε) * hexp_cancel
    linarith
  intro δ hδ
  exact le_trans (softmax_topk_tail_le hβ0 _ S hS fun i hi j hj =>
    closedBall_margin_lower hwall hx hr hδ hi hj) hbound_ε

/-- Uniform Top-`k` tail convergence across the entire closed ball `Metric.closedBall x r`. -/
theorem topk_softmax_closedBall_uniform_converges {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x : V} (hx : x ∈ TopKCone W S)
    {r : ℝ} (hr : r < topKRadius W S hwall x) :
    ∀ ε : ℝ, 0 < ε →
      ∃ β₀ : ℝ, ∀ β : ℝ, β₀ ≤ β → ∀ y ∈ Metric.closedBall x r,
        1 - ∑ i ∈ S, softmax β (fun j => inner ℝ (W j) y) i ≤ ε := by
  intro ε hε
  let ε' : ℝ := min ε (1 / 2)
  refine ⟨max 0 (((topKRadius W S hwall x - r) * minWallNorm W S hwall)⁻¹ *
    Real.log (((Sᶜ.card : ℝ) * (1 - ε')) / ((S.card : ℝ) * ε'))), fun β hβ y hy => ?_⟩
  have hle := certified_uniform_ball_topk_tail hwall hx hr (lt_min hε (by norm_num))
    (lt_of_le_of_lt (min_le_right ε (1 / 2)) (by norm_num)) (le_trans (le_max_left _ _) hβ)
    (le_trans (le_max_right _ _) hβ) (y - x) (by simpa [Metric.mem_closedBall, dist_eq_norm] using hy)
  rw [add_sub_cancel] at hle
  exact le_trans hle (min_le_left ε (1 / 2))

/-- Pointwise `Filter.Tendsto`: total Top-`k` softmax mass converges to `1` at every point in
`Metric.closedBall x r` as `β → ∞`. -/
theorem topk_softmax_mass_tendsto_one {W : ι → V} {S : Finset ι}
    (hwall : (wallPairs S).Nonempty) {x : V} (hx : x ∈ TopKCone W S)
    {r : ℝ} (hr : r < topKRadius W S hwall x) {y : V} (hy : y ∈ Metric.closedBall x r) :
    Filter.Tendsto (fun β : ℝ => ∑ i ∈ S, softmax β (fun j => inner ℝ (W j) y) i)
      Filter.atTop (nhds 1) := by
  haveI : Nonempty ι := let ⟨i, _⟩ := ((wallPairs_nonempty_iff S).mp hwall).1; ⟨i⟩
  rw [Metric.tendsto_atTop]
  intro ε hε
  obtain ⟨β₀, hβ₀⟩ := topk_softmax_closedBall_uniform_converges hwall hx hr (ε / 2) (half_pos hε)
  refine ⟨β₀, fun β hβ => ?_⟩
  have hsum_le_one : ∑ i ∈ S, softmax β (fun j => inner ℝ (W j) y) i ≤ 1 :=
    (Finset.sum_le_univ_sum_of_nonneg fun j => (softmax_pos β _ j).le).trans_eq (softmax_sum_one β _)
  rw [Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr hsum_le_one)]
  linarith [hβ₀ β hβ y hy]

end UniformBallConvergence

end SequenceOptim.Foundations.TropicalUniformBallConvergence
