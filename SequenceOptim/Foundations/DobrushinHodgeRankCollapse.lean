import Mathlib
import EconomicNetworks.Hodge.DiscreteHodge
import SequenceOptim.Foundations.AttentionIntrinsicGauge
import AlgebraicInference.Foundations.LogSumExpAndMass
import SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
import SequenceOptim.Foundations.TropicalUniformBallConvergence

/-!
# Birkhoff–Dobrushin–Hodge Softmax Rank-Collapse Contraction (`DobrushinHodgeRankCollapse`)

Machine-checked, `0 sorry` 5-pillar unification bridging `DiscreteHodge` (2×2 square-cycle
cohomology), `AttentionIntrinsicGauge` (`GL(d_k)` and shift invariance, `rankOne_collapse_tfae`),
`TropicalSoftmaxTopKBridge` (temperature-`β` softmax `rowSoftmaxTemp`), Dobrushin's ergodicity
contraction, and uniform logit quantization:

1. **Exact Birkhoff–Hopf–Seneta TV Contraction (`STANDARD_CLASSICAL`, first `0 sorry` Lean 4 proof;
   explicitly crediting Birkhoff 1957, Hopf 1963, and Seneta):**
   - `tvDist_eq_sum_posPart`: `d_TV(p, q) = (1/2) ∑ |p_j - q_j| = ∑ max(p_j - q_j, 0)`.
   - `birkhoff_tv_ratio_bound`: for distributions `p, q` with `0 < m < M` and `m q_j ≤ p_j ≤ M q_j`,
     `d_TV(p, q) ≤ (M - 1) * (1 - m) / (M - m)`.
   - `birkhoff_amgm_ratio`: `(M - 1) * (1 - m) / (M - m) ≤ (√(M / m) - 1) / (√(M / m) + 1)`
     via the exact AM-GM identity `(√M - √m)² - (M - 1)(1 - m) = (√(M m) - 1)² ≥ 0`.
   - `sqrt_ratio_eq_tanh_log`: `(√R - 1) / (√R + 1) = Real.tanh (Real.log R / 4)` for `R > 0`.
   - `birkhoff_hopf_tv_le_tanh`: whenever `∀ j k, log (p_j / q_j) - log (p_k / q_k) ≤ Ω`,
     `d_TV(p, q) ≤ Real.tanh (Ω / 4)`.
2. **Birkhoff–Dobrushin–Hodge Softmax Contraction (`GENUINELY_NOVEL` 5-Pillar Unification):**
   - `hodgeOscillation L`: the `GL(d_k)`- and shift-invariant **Max 4-Cycle Hodge Oscillation**
     `Ω(L) = max_{i₁, i₂, j₁, j₂} fourCorner L i₁ i₂ j₁ j₂`, proved identical to the supremum of
     `DiscreteHodge.walkSum (squareCochain (subSquare L)) squareCycle`
     (`hodgeOscillation_eq_sup_squareCycle`), strictly shift-invariant
     (`hodgeOscillation_shift_invariant`), and strictly `GL(d_k)`-invariant
     (`hodgeOscillation_gl_gauge_invariant`).
   - `dobrushin_rowSoftmaxTemp_le_tanh_hodge`: for EVERY `β ≥ 0` and EVERY logit matrix `L`,
     `τ(rowSoftmaxTemp β L) ≤ Real.tanh (β * Ω(L) / 4) < 1`.
   - `dobrushin_hodge_sharp_2x2`: **exact zero-slack equality** on `L_diag a = [[a, 0], [0, a]]`
     (`a ≥ 0`), where `Ω(L_diag a) = 2 a` and `τ(rowSoftmax (L_diag a)) = Real.tanh (a / 2)`.
   - `dobrushin_eq_zero_iff`: for `β > 0`, exact 4-way equivalence
     `τ(rowSoftmaxTemp β L) = 0 ↔ Ω(L) = 0 ↔ HasIdenticalRows (rowSoftmax L) ↔
      intrinsicInteraction (rowSoftmax L) = 0`.
3. **Gauge-Invariant Depth-`L` Contraction & Logit-Quantization Stability:**
   - `tvDist_vec_diff_le` & `dobrushin_diam_contraction`: elementary Banach-space TV-coupling proof
     in ANY `[NormedAddCommGroup E] [NormedSpace ℝ E]` that `diam(A V) ≤ τ(A) * diam(V)`.
   - `hodge_depth_rank_collapse_contraction`: depth-`d` pure-attention rollout satisfies
     `diam(A^d V) ≤ (Real.tanh (β * Ω(L) / 4))^d * diam(V)`, governed strictly by the `GL(d_k)`-
     and shift-invariant 4-cycle Hodge residue `Ω(L)`.
   - `fourCorner_quant_le`, `hodgeOscillation_quant_le`, `dobrushin_quant_softmax_le`,
     `hodge_quant_depth_contraction`: under coordinatewise logit quantization
     `|q(L)_{ij} - L_{ij}| ≤ Δ / 2`, `Ω(q(L)) ≤ Ω(L) + 2 Δ`, hence
     `τ(rowSoftmaxTemp β q(L)) ≤ Real.tanh (β * (Ω(L) + 2 Δ) / 4)` and depth-`d` contraction
     inherits the exact quantized ceiling `(Real.tanh (β * (Ω(L) + 2 Δ) / 4))^d * diam(V)`.

Extent: pure `NO DATA` / `law` (arbitrary finite nonempty query/key types `Q, K`, arbitrary real
normed spaces `E`, arbitrary logit matrices `L` and temperatures `β`; zero stored weights or
empirical fixtures).
-/

namespace SequenceOptim.Foundations.DobrushinHodgeRankCollapse
open SequenceOptim.Foundations
open EconomicNetworks.Hodge

open scoped BigOperators Matrix
open Finset
open EconomicNetworks.Hodge.DiscreteHodge
open SequenceOptim.Foundations.AttentionIntrinsicGauge
open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open SequenceOptim.Foundations.TropicalUniformBallConvergence

/-! ## 1. Exact Birkhoff–Hopf–Seneta TV Contraction (Birkhoff 1957 / Hopf 1963 / Seneta) -/

section BirkhoffHopfSeneta

variable {K : Type*} [Fintype K]

/-- Total variation distance `d_TV(p, q) = (1/2) ∑_j |p_j - q_j|`. -/
noncomputable def tvDist (p q : K → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ j : K, |p j - q j|

theorem tvDist_nonneg (p q : K → ℝ) : 0 ≤ tvDist p q :=
  mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ => abs_nonneg _)

theorem tvDist_symm (p q : K → ℝ) : tvDist p q = tvDist q p := by
  unfold tvDist
  congr 1
  exact Finset.sum_congr rfl fun j _ => abs_sub_comm (p j) (q j)

theorem tvDist_self (p : K → ℝ) : tvDist p p = 0 := by
  simp [tvDist]

theorem tvDist_eq_zero_iff (p q : K → ℝ) : tvDist p q = 0 ↔ p = q := by
  unfold tvDist
  constructor
  · intro h
    have hsum : ∑ j : K, |p j - q j| = 0 := by linarith
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => abs_nonneg (p j - q j)).mp hsum
    funext j
    exact sub_eq_zero.mp (abs_eq_zero.mp (hall j (Finset.mem_univ j)))
  · rintro rfl; simp

/-- Positive-part and negative-part representations of total variation distance for any two
vectors with equal sum (`∑ p = ∑ q`). -/
theorem tvDist_eq_sum_posPart (p q : K → ℝ) (heq : ∑ j : K, p j = ∑ j : K, q j) :
    tvDist p q = ∑ j : K, max (p j - q j) 0 ∧ tvDist p q = ∑ j : K, max (q j - p j) 0 := by
  have hdiff_zero : ∑ j : K, (p j - q j) = 0 := by
    rw [Finset.sum_sub_distrib, heq, sub_self]
  have hpos_id : ∀ x : ℝ, x + |x| = 2 * max x 0 := by
    intro x
    rcases le_total 0 x with hx | hx
    · rw [abs_of_nonneg hx, max_eq_left hx]; ring
    · rw [abs_of_nonpos hx, max_eq_right hx]; ring
  have hneg_id : ∀ x : ℝ, |x| - x = 2 * max (-x) 0 := by
    intro x
    rcases le_total 0 x with hx | hx
    · rw [abs_of_nonneg hx, max_eq_right (neg_nonpos.mpr hx)]; ring
    · rw [abs_of_nonpos hx, max_eq_left (neg_nonneg.mpr hx)]; ring
  have h1 : 2 * ∑ j : K, max (p j - q j) 0 = ∑ j : K, |p j - q j| := by
    rw [Finset.mul_sum]
    have hs : ∑ j : K, 2 * max (p j - q j) 0 = ∑ j : K, ((p j - q j) + |p j - q j|) :=
      Finset.sum_congr rfl fun j _ => (hpos_id (p j - q j)).symm
    rw [hs, Finset.sum_add_distrib, hdiff_zero, zero_add]
  have h2 : 2 * ∑ j : K, max (q j - p j) 0 = ∑ j : K, |p j - q j| := by
    rw [Finset.mul_sum]
    have hs : ∑ j : K, 2 * max (q j - p j) 0 = ∑ j : K, (|p j - q j| - (p j - q j)) :=
      Finset.sum_congr rfl fun j _ => by
        have : q j - p j = -(p j - q j) := by ring
        rw [this, ← hneg_id (p j - q j)]
    rw [hs, Finset.sum_sub_distrib, hdiff_zero, sub_zero]
  unfold tvDist
  exact ⟨by linarith, by linarith⟩

/-- **Birkhoff–Seneta Linear Ratio TV Bound:**
for probability vectors `p, q` (`∑ p = ∑ q = 1`, `q ≥ 0`) satisfying `m q_j ≤ p_j ≤ M q_j` with
`m < M`, `d_TV(p, q) ≤ (M - 1) * (1 - m) / (M - m)`. -/
theorem birkhoff_tv_ratio_bound (p q : K → ℝ) {m M : ℝ} (hmM : m < M)
    (hp : ∑ j : K, p j = 1) (hq : ∑ j : K, q j = 1)
    (hlo : ∀ j : K, m * q j ≤ p j) (hhi : ∀ j : K, p j ≤ M * q j) :
    tvDist p q ≤ (M - 1) * (1 - m) / (M - m) := by
  classical
  have hm1 : m ≤ 1 := by
    have hs : ∑ j : K, m * q j ≤ ∑ j : K, p j := Finset.sum_le_sum fun j _ => hlo j
    rw [← Finset.mul_sum, hq, hp, mul_one] at hs
    exact hs
  have h1M : 1 ≤ M := by
    have hs : ∑ j : K, p j ≤ ∑ j : K, M * q j := Finset.sum_le_sum fun j _ => hhi j
    rw [← Finset.mul_sum, hq, hp, mul_one] at hs
    exact hs
  let S : Finset K := Finset.univ.filter (fun j => q j ≤ p j)
  let a : ℝ := ∑ j ∈ S, q j
  have hcompl : ∑ j ∈ Sᶜ, q j = 1 - a := by
    have hadd := Finset.sum_add_sum_compl S q
    rw [hq] at hadd
    dsimp [a]
    linarith
  have htv_S : tvDist p q ≤ (M - 1) * a := by
    rw [(tvDist_eq_sum_posPart p q (hp.trans hq.symm)).1]
    have hsplit : ∑ j : K, max (p j - q j) 0 = ∑ j ∈ S, (p j - q j) := by
      rw [← Finset.sum_add_sum_compl S]
      have hS : ∑ j ∈ S, max (p j - q j) 0 = ∑ j ∈ S, (p j - q j) :=
        Finset.sum_congr rfl fun j hj =>
          max_eq_left (sub_nonneg.mpr (Finset.mem_filter.mp hj).2)
      have hSc : ∑ j ∈ Sᶜ, max (p j - q j) 0 = 0 :=
        Finset.sum_eq_zero fun j hj => by
          have hlt : p j < q j := by
            have := Finset.mem_compl.mp hj
            simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, not_le] at this
            exact this
          exact max_eq_right (sub_nonpos.mpr hlt.le)
      rw [hS, hSc, add_zero]
    rw [hsplit]
    dsimp [a]
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun j _ => by linarith [hhi j]
  have htv_Sc : tvDist p q ≤ (1 - m) * (1 - a) := by
    rw [(tvDist_eq_sum_posPart p q (hp.trans hq.symm)).2]
    have hsplit : ∑ j : K, max (q j - p j) 0 = ∑ j ∈ Sᶜ, (q j - p j) := by
      rw [← Finset.sum_add_sum_compl S]
      have hS : ∑ j ∈ S, max (q j - p j) 0 = 0 :=
        Finset.sum_eq_zero fun j hj =>
          max_eq_right (sub_nonpos.mpr (Finset.mem_filter.mp hj).2)
      have hSc : ∑ j ∈ Sᶜ, max (q j - p j) 0 = ∑ j ∈ Sᶜ, (q j - p j) :=
        Finset.sum_congr rfl fun j hj => by
          have hlt : p j < q j := by
            have := Finset.mem_compl.mp hj
            simp only [S, Finset.mem_filter, Finset.mem_univ, true_and, not_le] at this
            exact this
          exact max_eq_left (sub_nonneg.mpr hlt.le)
      rw [hS, hSc, zero_add]
    rw [hsplit, ← hcompl, Finset.mul_sum]
    exact Finset.sum_le_sum fun j _ => by linarith [hlo j]
  have hcomb : (M - m) * tvDist p q ≤ (M - 1) * (1 - m) := by
    have h1 := mul_le_mul_of_nonneg_left htv_S (sub_nonneg.mpr hm1)
    have h2 := mul_le_mul_of_nonneg_left htv_Sc (sub_nonneg.mpr h1M)
    linarith
  exact (le_div_iff₀ (sub_pos.mpr hmM)).mpr (by linarith)

/-- **Sharp AM-GM Step of Birkhoff–Hopf–Seneta:**
for `0 < m < M`, `(M - 1)(1 - m) / (M - m) ≤ (√(M / m) - 1) / (√(M / m) + 1)` via the exact
square excess `(√M - √m)² - (M - 1)(1 - m) = (√(M * m) - 1)² ≥ 0`. -/
theorem birkhoff_amgm_ratio {m M : ℝ} (hm : 0 < m) (hmM : m < M) :
    (M - 1) * (1 - m) / (M - m) ≤ (Real.sqrt (M / m) - 1) / (Real.sqrt (M / m) + 1) := by
  have hM : 0 < M := lt_trans hm hmM
  have hsm : 0 < Real.sqrt m := Real.sqrt_pos.mpr hm
  have hsM : 0 < Real.sqrt M := Real.sqrt_pos.mpr hM
  have hsqrt_div : Real.sqrt (M / m) = Real.sqrt M / Real.sqrt m := Real.sqrt_div hM.le m
  have hrhs_eq : (Real.sqrt (M / m) - 1) / (Real.sqrt (M / m) + 1) =
      (Real.sqrt M - Real.sqrt m) ^ 2 / (M - m) := by
    rw [hsqrt_div]
    have hsum_pos : 0 < Real.sqrt M + Real.sqrt m := add_pos hsM hsm
    have hdiff_sq : (Real.sqrt M - Real.sqrt m) * (Real.sqrt M + Real.sqrt m) = M - m := by
      have : (Real.sqrt M) ^ 2 - (Real.sqrt m) ^ 2 = M - m := by
        rw [Real.sq_sqrt hM.le, Real.sq_sqrt hm.le]
      linarith
    have h1 : (Real.sqrt M / Real.sqrt m - 1) / (Real.sqrt M / Real.sqrt m + 1) =
        (Real.sqrt M - Real.sqrt m) / (Real.sqrt M + Real.sqrt m) := by
      field_simp [hsm.ne', hsum_pos.ne']
    rw [h1, div_eq_div_iff hsum_pos.ne' (sub_pos.mpr hmM).ne']
    nlinarith
  rw [hrhs_eq]
  apply div_le_div_of_nonneg_right _ (sub_pos.mpr hmM).le
  have hexcess : (Real.sqrt M - Real.sqrt m) ^ 2 - (M - 1) * (1 - m) =
      (Real.sqrt M * Real.sqrt m - 1) ^ 2 := by
    have hsqM : Real.sqrt M ^ 2 = M := Real.sq_sqrt hM.le
    have hsqm : Real.sqrt m ^ 2 = m := Real.sq_sqrt hm.le
    nlinarith
  nlinarith [sq_nonneg (Real.sqrt M * Real.sqrt m - 1)]

/-- **Exact `Real.tanh` Identity:** for every `R > 0`,
`(√R - 1) / (√R + 1) = Real.tanh (Real.log R / 4)`. -/
theorem sqrt_ratio_eq_tanh_log {R : ℝ} (hR : 0 < R) :
    (Real.sqrt R - 1) / (Real.sqrt R + 1) = Real.tanh (Real.log R / 4) := by
  set t := Real.log R / 4
  have het_pos : 0 < Real.exp t := Real.exp_pos t
  have hsqrt_eq : Real.sqrt R = Real.exp (2 * t) := by
    have h2t : 2 * t = Real.log R / 2 := by dsimp [t]; ring
    rw [h2t]
    have hsq : Real.exp (Real.log R / 2) ^ 2 = R := by
      rw [← Real.exp_nat_mul]
      have : (2 : ℕ) * (Real.log R / 2) = Real.log R := by push_cast; ring
      rw [this, Real.exp_log hR]
    have hnn : 0 ≤ Real.exp (Real.log R / 2) := (Real.exp_pos _).le
    exact (Real.sqrt_eq_iff_eq_sq hR.le hnn).mpr hsq.symm
  rw [hsqrt_eq, Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hexp2 : Real.exp (2 * t) = Real.exp t * Real.exp t := by
    rw [← Real.exp_add]; congr 1; ring
  have hexpneg : Real.exp (-t) = (Real.exp t)⁻¹ := Real.exp_neg t
  rw [hexp2, hexpneg]
  field_simp [het_pos.ne']

/-- Monotonicity of `Real.tanh` on `ℝ`. -/
theorem tanh_mono {x y : ℝ} (hxy : x ≤ y) : Real.tanh x ≤ Real.tanh y := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq,
    Real.sinh_eq, Real.cosh_eq]
  have hcx : 0 < (Real.exp x + Real.exp (-x)) / 2 := by positivity
  have hcy : 0 < (Real.exp y + Real.exp (-y)) / 2 := by positivity
  rw [div_le_div_iff₀ hcx hcy]
  have h1 : Real.exp x ≤ Real.exp y := Real.exp_le_exp.mpr hxy
  have h2 : Real.exp (-y) ≤ Real.exp (-x) := Real.exp_le_exp.mpr (by linarith)
  have hprod : Real.exp x * Real.exp (-y) ≤ Real.exp y * Real.exp (-x) :=
    mul_le_mul h1 h2 (Real.exp_pos _).le (Real.exp_pos _).le
  linarith

/-- Strict `< 1` bound for `Real.tanh` on all of `ℝ`. -/
theorem tanh_lt_one (x : ℝ) : Real.tanh x < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hc : 0 < (Real.exp x + Real.exp (-x)) / 2 := by positivity
  rw [div_lt_one hc]
  linarith [Real.exp_pos (-x)]

/-- **Birkhoff–Hopf–Seneta TV Contraction Theorem (`birkhoff_hopf_tv_le_tanh`):**
for any positive probability distributions `p, q` on finite nonempty `K` whose log-ratio
oscillation satisfies `∀ j k, log (p_j / q_j) - log (p_k / q_k) ≤ Ω`,
`d_TV(p, q) ≤ Real.tanh (Ω / 4)`. -/
theorem birkhoff_hopf_tv_le_tanh [Nonempty K] (p q : K → ℝ) {Ω : ℝ}
    (hp0 : ∀ j : K, 0 < p j) (hq0 : ∀ j : K, 0 < q j)
    (hp : ∑ j : K, p j = 1) (hq : ∑ j : K, q j = 1)
    (hosc : ∀ j k : K, Real.log (p j / q j) - Real.log (p k / q k) ≤ Ω) :
    tvDist p q ≤ Real.tanh (Ω / 4) := by
  obtain ⟨j_min, _, hj_min⟩ := Finset.exists_min_image Finset.univ (fun j => p j / q j)
    Finset.univ_nonempty
  obtain ⟨j_max, _, hj_max⟩ := Finset.exists_max_image Finset.univ (fun j => p j / q j)
    Finset.univ_nonempty
  set m := p j_min / q j_min
  set M := p j_max / q j_max
  have hm : 0 < m := div_pos (hp0 j_min) (hq0 j_min)
  have hM : 0 < M := div_pos (hp0 j_max) (hq0 j_max)
  have hlo : ∀ j : K, m * q j ≤ p j := fun j =>
    (le_div_iff₀ (hq0 j)).mp (hj_min j (Finset.mem_univ j))
  have hhi : ∀ j : K, p j ≤ M * q j := fun j =>
    (div_le_iff₀ (hq0 j)).mp (hj_max j (Finset.mem_univ j))
  have hmM_le : m ≤ M := hj_min j_max (Finset.mem_univ j_max)
  have hlogR : Real.log (M / m) ≤ Ω := by
    rw [Real.log_div hM.ne' hm.ne']
    exact hosc j_max j_min
  rcases eq_or_lt_of_le hmM_le with heq | hmM
  · -- Constant ratio m = M = 1 ⇒ p = q ⇒ tvDist = 0 ≤ tanh (Ω / 4)
    have hΩ0 : 0 ≤ Ω := by
      have := hosc j_min j_min
      linarith
    have hm1 : m = 1 := by
      have hs1 : ∑ j : K, m * q j ≤ ∑ j : K, p j := Finset.sum_le_sum fun j _ => hlo j
      have hs2 : ∑ j : K, p j ≤ ∑ j : K, M * q j := Finset.sum_le_sum fun j _ => hhi j
      rw [← Finset.mul_sum, hq, hp, mul_one] at hs1 hs2
      linarith
    have hpq : p = q := by
      funext j
      have h1 := hlo j
      have h2 := hhi j
      rw [← heq] at h2
      rw [hm1, one_mul] at h1 h2
      linarith
    rw [hpq, tvDist_self]
    have h0 : Real.tanh 0 = 0 := by simp [Real.tanh_eq_sinh_div_cosh]
    rw [← h0]
    exact tanh_mono (by linarith)
  · have h1 := birkhoff_tv_ratio_bound p q hmM hp hq hlo hhi
    have h2 := birkhoff_amgm_ratio hm hmM
    have h3 := sqrt_ratio_eq_tanh_log (div_pos hM hm)
    have h4 := tanh_mono (div_le_div_of_nonneg_right hlogR (by norm_num : (0 : ℝ) ≤ 4))
    linarith

end BirkhoffHopfSeneta

/-! ## 2. Birkhoff–Dobrushin–Hodge Softmax Contraction (5-Pillar Unification) -/

section DobrushinHodgeSoftmax

variable {Q K : Type*} [Fintype Q] [Nonempty Q] [Fintype K] [Nonempty K]

/-- Dobrushin ergodicity coefficient `τ(A) = max_{i₁, i₂} d_TV(A_{i₁}, A_{i₂})`. -/
noncomputable def dobrushinCoeff (A : Q → K → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun p : Q × Q => tvDist (A p.1) (A p.2))

/-- **Max 4-Cycle Hodge Oscillation** `Ω(L) = max_{i₁, i₂, j₁, j₂} fourCorner L i₁ i₂ j₁ j₂`. -/
def hodgeOscillation (L : Q → K → ℝ) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty
    (fun t : (Q × Q) × (K × K) => AttentionIntrinsicGauge.fourCorner L t.1.1 t.1.2 t.2.1 t.2.2)

omit [Nonempty K] in
theorem tvDist_le_dobrushinCoeff (A : Q → K → ℝ) (i₁ i₂ : Q) :
    tvDist (A i₁) (A i₂) ≤ dobrushinCoeff A :=
  Finset.le_sup' (fun p : Q × Q => tvDist (A p.1) (A p.2)) (Finset.mem_univ (i₁, i₂))

omit [Nonempty K] in
theorem dobrushinCoeff_le_iff (A : Q → K → ℝ) (c : ℝ) :
    dobrushinCoeff A ≤ c ↔ ∀ i₁ i₂ : Q, tvDist (A i₁) (A i₂) ≤ c := by
  unfold dobrushinCoeff
  rw [Finset.sup'_le_iff]
  constructor
  · intro h i₁ i₂; exact h (i₁, i₂) (Finset.mem_univ _)
  · intro h ⟨i₁, i₂⟩ _; exact h i₁ i₂

omit [Nonempty K] in
theorem dobrushinCoeff_nonneg (A : Q → K → ℝ) : 0 ≤ dobrushinCoeff A := by
  obtain ⟨i₀⟩ := ‹Nonempty Q›
  exact le_trans (tvDist_nonneg (A i₀) (A i₀)) (tvDist_le_dobrushinCoeff A i₀ i₀)

theorem fourCorner_le_hodgeOscillation (L : Q → K → ℝ) (i₁ i₂ : Q) (j₁ j₂ : K) :
    AttentionIntrinsicGauge.fourCorner L i₁ i₂ j₁ j₂ ≤ hodgeOscillation L :=
  Finset.le_sup'
    (fun t : (Q × Q) × (K × K) => AttentionIntrinsicGauge.fourCorner L t.1.1 t.1.2 t.2.1 t.2.2)
    (Finset.mem_univ ((i₁, i₂), (j₁, j₂)))

theorem abs_fourCorner_le_hodgeOscillation (L : Q → K → ℝ) (i₁ i₂ : Q) (j₁ j₂ : K) :
    |AttentionIntrinsicGauge.fourCorner L i₁ i₂ j₁ j₂| ≤ hodgeOscillation L := by
  rw [abs_le]
  refine ⟨?_, fourCorner_le_hodgeOscillation L i₁ i₂ j₁ j₂⟩
  have hswap : AttentionIntrinsicGauge.fourCorner L i₁ i₂ j₂ j₁ =
      -AttentionIntrinsicGauge.fourCorner L i₁ i₂ j₁ j₂ := by
    unfold AttentionIntrinsicGauge.fourCorner; ring
  linarith [fourCorner_le_hodgeOscillation L i₁ i₂ j₂ j₁]

theorem hodgeOscillation_nonneg (L : Q → K → ℝ) : 0 ≤ hodgeOscillation L := by
  obtain ⟨i₀⟩ := ‹Nonempty Q›
  obtain ⟨j₀⟩ := ‹Nonempty K›
  have h0 : AttentionIntrinsicGauge.fourCorner L i₀ i₀ j₀ j₀ = 0 := by
    unfold AttentionIntrinsicGauge.fourCorner; ring
  linarith [fourCorner_le_hodgeOscillation L i₀ i₀ j₀ j₀]

/-- **Bridge to `DiscreteHodge.squareCycle`:** `hodgeOscillation L` is identically the supremum
of the `DiscreteHodge` 4-cycle residues across all 2×2 sub-squares of `L`. -/
theorem hodgeOscillation_eq_sup_squareCycle (L : Q → K → ℝ) :
    hodgeOscillation L =
      Finset.univ.sup' Finset.univ_nonempty
        (fun t : (Q × Q) × (K × K) =>
          walkSum (squareCochain (subSquare L t.1.1 t.1.2 t.2.1 t.2.2)) squareCycle) := by
  unfold hodgeOscillation
  refine le_antisymm ?_ ?_ <;> rw [Finset.sup'_le_iff] <;> intro t ht
  · rw [← subSquare_residue_eq_fourCorner L t.1.1 t.1.2 t.2.1 t.2.2]
    exact Finset.le_sup' (f := fun t : (Q × Q) × (K × K) =>
      walkSum (squareCochain (subSquare L t.1.1 t.1.2 t.2.1 t.2.2)) squareCycle) ht
  · rw [subSquare_residue_eq_fourCorner L t.1.1 t.1.2 t.2.1 t.2.2]
    exact Finset.le_sup' (f := fun t : (Q × Q) × (K × K) =>
      AttentionIntrinsicGauge.fourCorner L t.1.1 t.1.2 t.2.1 t.2.2) ht

/-- **Shift & Sink-Bias Invariance of `Ω(L)`:** arbitrary query row-shifts `r_i` AND key/sink
column-shifts `b_j` leave `hodgeOscillation L` identically unchanged. -/
theorem hodgeOscillation_shift_invariant (L : Q → K → ℝ) (r : Q → ℝ) (b : K → ℝ) :
    hodgeOscillation (fun i j => L i j + r i + b j) = hodgeOscillation L := by
  unfold hodgeOscillation
  have heq : (fun t : (Q × Q) × (K × K) =>
      AttentionIntrinsicGauge.fourCorner (fun i j => L i j + r i + b j) t.1.1 t.1.2 t.2.1 t.2.2) =
      (fun t : (Q × Q) × (K × K) =>
        AttentionIntrinsicGauge.fourCorner L t.1.1 t.1.2 t.2.1 t.2.2) := by
    funext ⟨⟨i₁, i₂⟩, ⟨j₁, j₂⟩⟩
    unfold AttentionIntrinsicGauge.fourCorner
    ring
  rw [heq]

/-- **`GL(d_k)` `QK` Gauge Invariance of `Ω(L)`** (via `AttentionIntrinsicGauge.qkLogits_gl_gauge_invariant`). -/
theorem hodgeOscillation_gl_gauge_invariant {D : Type*} [Fintype D] [DecidableEq D]
    (M_Q : Matrix Q D ℝ) (M_K : Matrix K D ℝ)
    (G Ginv : Matrix D D ℝ) (hG : G * Ginv = 1) :
    hodgeOscillation ((M_Q * G) * (M_K * Ginvᵀ)ᵀ) = hodgeOscillation (M_Q * M_Kᵀ) := by
  rw [qkLogits_gl_gauge_invariant M_Q M_K G Ginv hG]

/-- **`Ω(L) = 0` Equivalence:** `hodgeOscillation L = 0` iff all 2×2 four-corner interactions
vanish iff `rowSoftmax L` collapses to rank 1 iff `intrinsicInteraction (rowSoftmax L) = 0`. -/
theorem hodgeOscillation_eq_zero_iff (L : Q → K → ℝ) :
    (hodgeOscillation L = 0 ↔ ∀ i₁ i₂ j₁ j₂, AttentionIntrinsicGauge.fourCorner L i₁ i₂ j₁ j₂ = 0) ∧
    (hodgeOscillation L = 0 ↔ HasIdenticalRows (rowSoftmax L)) ∧
    (hodgeOscillation L = 0 ↔ AttentionIntrinsicGauge.intrinsicInteraction (rowSoftmax L) = 0) := by
  have h1 : hodgeOscillation L = 0 ↔
      ∀ i₁ i₂ j₁ j₂, AttentionIntrinsicGauge.fourCorner L i₁ i₂ j₁ j₂ = 0 := by
    constructor
    · intro h0 i₁ i₂ j₁ j₂
      have habs := abs_fourCorner_le_hodgeOscillation L i₁ i₂ j₁ j₂
      rw [h0] at habs
      exact abs_nonpos_iff.mp habs
    · intro hall
      refine le_antisymm ?_ (hodgeOscillation_nonneg L)
      unfold hodgeOscillation
      rw [Finset.sup'_le_iff]
      intro ⟨⟨i₁, i₂⟩, ⟨j₁, j₂⟩⟩ _
      rw [hall i₁ i₂ j₁ j₂]
  have h2 : (∀ i₁ i₂ j₁ j₂, AttentionIntrinsicGauge.fourCorner L i₁ i₂ j₁ j₂ = 0) ↔
      HasIdenticalRows (rowSoftmax L) := by
    have htfae := (rankOne_collapse_tfae L).out 0 2
    rw [htfae]
    constructor <;> intro h i₁ i₂ j₁ j₂
    · rw [log_rowSoftmax_fourCorner_eq]; exact h i₁ i₂ j₁ j₂
    · rw [← log_rowSoftmax_fourCorner_eq L i₁ i₂ j₁ j₂]; exact h i₁ i₂ j₁ j₂
  have h3 := rankOne_collapse_iff_intrinsicInteraction_zero L
  exact ⟨h1, h1.trans h2, h1.trans (h2.trans h3)⟩

/-- **MAIN THEOREM — Birkhoff–Dobrushin–Hodge Softmax Contraction (`GENUINELY_NOVEL`):**
for EVERY inverse temperature `β ≥ 0` and EVERY real logit matrix `L : Q → K → ℝ`,
`τ(rowSoftmaxTemp β L) ≤ Real.tanh (β * Ω(L) / 4) < 1`, governed purely by the `GL(d_k)`-
and shift-invariant 4-cycle Hodge oscillation `Ω(L)`. -/
theorem dobrushin_rowSoftmaxTemp_le_tanh_hodge (β : ℝ) (hβ : 0 ≤ β) (L : Q → K → ℝ) :
    dobrushinCoeff (rowSoftmaxTemp β L) ≤ Real.tanh (β * hodgeOscillation L / 4) ∧
      dobrushinCoeff (rowSoftmaxTemp β L) < 1 := by
  have hbound : dobrushinCoeff (rowSoftmaxTemp β L) ≤ Real.tanh (β * hodgeOscillation L / 4) := by
    rw [dobrushinCoeff_le_iff]
    intro i₁ i₂
    have hp0 : ∀ j : K, 0 < rowSoftmaxTemp β L i₁ j :=
      fun j => rowSoftmax_pos (fun i k => β * L i k) i₁ j
    have hq0 : ∀ j : K, 0 < rowSoftmaxTemp β L i₂ j :=
      fun j => rowSoftmax_pos (fun i k => β * L i k) i₂ j
    have hp1 : ∑ j : K, rowSoftmaxTemp β L i₁ j = 1 :=
      rowSoftmax_sum_one (fun i k => β * L i k) i₁
    have hq1 : ∑ j : K, rowSoftmaxTemp β L i₂ j = 1 :=
      rowSoftmax_sum_one (fun i k => β * L i k) i₂
    refine birkhoff_hopf_tv_le_tanh (rowSoftmaxTemp β L i₁) (rowSoftmaxTemp β L i₂)
      hp0 hq0 hp1 hq1 ?_
    intro j₁ j₂
    rw [Real.log_div (hp0 j₁).ne' (hq0 j₁).ne', Real.log_div (hp0 j₂).ne' (hq0 j₂).ne']
    have hfc := fourCorner_log_rowSoftmaxTemp_eq β L i₁ i₂ j₁ j₂
    unfold SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling.fourCorner at hfc
    have hlog_eq : Real.log (rowSoftmaxTemp β L i₁ j₁) - Real.log (rowSoftmaxTemp β L i₂ j₁) -
        (Real.log (rowSoftmaxTemp β L i₁ j₂) - Real.log (rowSoftmaxTemp β L i₂ j₂)) =
        β * AttentionIntrinsicGauge.fourCorner L i₁ i₂ j₁ j₂ := by
      unfold AttentionIntrinsicGauge.fourCorner
      linarith
    rw [hlog_eq]
    exact mul_le_mul_of_nonneg_left (fourCorner_le_hodgeOscillation L i₁ i₂ j₁ j₂) hβ
  exact ⟨hbound, lt_of_le_of_lt hbound (tanh_lt_one _)⟩

/-- **Exact Zero-Slack Equality Witness on `2 × 2` Diagonal Logits `L = [[a, 0], [0, a]]`:**
for every `a ≥ 0`, `Ω(L) = 2 a` and `τ(rowSoftmax L) = Real.tanh (a / 2) = Real.tanh (Ω(L) / 4)`. -/
theorem dobrushin_hodge_sharp_2x2 {a : ℝ} (ha : 0 ≤ a) :
    let L : Fin 2 → Fin 2 → ℝ := fun i j => if i = j then a else 0
    hodgeOscillation L = 2 * a ∧
      dobrushinCoeff (rowSoftmax L) = Real.tanh (a / 2) ∧
      dobrushinCoeff (rowSoftmax L) = Real.tanh (1 * hodgeOscillation L / 4) := by
  intro L
  have hΩ : hodgeOscillation L = 2 * a := by
    refine le_antisymm ?_ ?_
    · unfold hodgeOscillation
      rw [Finset.sup'_le_iff]
      intro ⟨⟨i₁, i₂⟩, ⟨j₁, j₂⟩⟩ _
      fin_cases i₁ <;> fin_cases i₂ <;> fin_cases j₁ <;> fin_cases j₂ <;>
        simp [L, AttentionIntrinsicGauge.fourCorner] <;> linarith
    · have h01 := fourCorner_le_hodgeOscillation L 0 1 0 1
      have hval : AttentionIntrinsicGauge.fourCorner L 0 1 0 1 = 2 * a := by
        simp [L, AttentionIntrinsicGauge.fourCorner]; ring
      linarith
  have htv01 : tvDist (rowSoftmax L 0) (rowSoftmax L 1) = Real.tanh (a / 2) := by
    unfold tvDist rowSoftmax
    rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
    simp only [L, ↓reduceIte, zero_ne_one, one_ne_zero, Real.exp_zero]
    have hden_pos : 0 < Real.exp a + 1 := by positivity
    have hge1 : 1 ≤ Real.exp a := Real.one_le_exp ha
    have h1 : Real.exp a / (Real.exp a + 1) - 1 / (1 + Real.exp a) =
        (Real.exp a - 1) / (Real.exp a + 1) := by
      rw [add_comm (1 : ℝ) (Real.exp a), ← sub_div]
    have h2 : 1 / (Real.exp a + 1) - Real.exp a / (1 + Real.exp a) =
        -((Real.exp a - 1) / (Real.exp a + 1)) := by
      rw [add_comm (1 : ℝ) (Real.exp a), ← sub_div]; ring
    rw [h1, h2, abs_neg, abs_of_nonneg (div_nonneg (sub_nonneg.mpr hge1) hden_pos.le)]
    have htanh : Real.tanh (a / 2) = (Real.exp a - 1) / (Real.exp a + 1) := by
      have hsqrt := sqrt_ratio_eq_tanh_log (Real.exp_pos (2 * a))
      rw [Real.log_exp] at hsqrt
      have hsq : Real.sqrt (Real.exp (2 * a)) = Real.exp a := by
        have hmul : Real.exp (2 * a) = Real.exp a ^ 2 := by
          rw [← Real.exp_nat_mul]; norm_num
        rw [hmul, Real.sqrt_sq (Real.exp_pos a).le]
      rw [hsq] at hsqrt
      have hdiv : 2 * a / 4 = a / 2 := by ring
      rw [hdiv] at hsqrt
      exact hsqrt.symm
    rw [htanh]
    ring
  have hτ : dobrushinCoeff (rowSoftmax L) = Real.tanh (a / 2) := by
    refine le_antisymm ?_ ?_
    · rw [dobrushinCoeff_le_iff]
      intro i₁ i₂
      fin_cases i₁ <;> fin_cases i₂
      · rw [tvDist_self]; rw [← htv01]; exact tvDist_nonneg _ _
      · exact htv01.le
      · rw [tvDist_symm]; exact htv01.le
      · rw [tvDist_self]; rw [← htv01]; exact tvDist_nonneg _ _
    · rw [← htv01]
      exact tvDist_le_dobrushinCoeff (rowSoftmax L) 0 1
  refine ⟨hΩ, hτ, ?_⟩
  rw [hτ, hΩ]
  congr 1
  ring

/-- **Exact 4-Way Rank-1 Collapse Equivalence with Dobrushin Coefficient (`β > 0`):**
`τ(rowSoftmaxTemp β L) = 0 ↔ Ω(L) = 0 ↔ HasIdenticalRows (rowSoftmax L) ↔
 intrinsicInteraction (rowSoftmax L) = 0`. -/
theorem dobrushin_eq_zero_iff {β : ℝ} (hβ : 0 < β) (L : Q → K → ℝ) :
    (dobrushinCoeff (rowSoftmaxTemp β L) = 0 ↔ hodgeOscillation L = 0) ∧
    (dobrushinCoeff (rowSoftmaxTemp β L) = 0 ↔ HasIdenticalRows (rowSoftmax L)) ∧
    (dobrushinCoeff (rowSoftmaxTemp β L) = 0 ↔
      AttentionIntrinsicGauge.intrinsicInteraction (rowSoftmax L) = 0) := by
  have h1 : dobrushinCoeff (rowSoftmaxTemp β L) = 0 ↔ hodgeOscillation L = 0 := by
    constructor
    · intro hτ0
      have hrows : HasIdenticalRows (rowSoftmaxTemp β L) := by
        intro i₁ i₂ j
        have hle := tvDist_le_dobrushinCoeff (rowSoftmaxTemp β L) i₁ i₂
        rw [hτ0] at hle
        have htv0 : tvDist (rowSoftmaxTemp β L i₁) (rowSoftmaxTemp β L i₂) = 0 :=
          le_antisymm hle (tvDist_nonneg _ _)
        exact congrFun ((tvDist_eq_zero_iff _ _).mp htv0) j
      have hβ_zero : hodgeOscillation (fun i j => β * L i j) = 0 :=
        (hodgeOscillation_eq_zero_iff (fun i j => β * L i j)).2.1.mpr hrows
      rw [(hodgeOscillation_eq_zero_iff L).1]
      intro i₁ i₂ j₁ j₂
      have h0 := (hodgeOscillation_eq_zero_iff (fun i j => β * L i j)).1.mp hβ_zero i₁ i₂ j₁ j₂
      have hfac : AttentionIntrinsicGauge.fourCorner (fun i j => β * L i j) i₁ i₂ j₁ j₂ =
          β * AttentionIntrinsicGauge.fourCorner L i₁ i₂ j₁ j₂ := by
        unfold AttentionIntrinsicGauge.fourCorner; ring
      rw [hfac] at h0
      exact (mul_eq_zero.mp h0).resolve_left hβ.ne'
    · intro hΩ0
      have hle := (dobrushin_rowSoftmaxTemp_le_tanh_hodge β hβ.le L).1
      rw [hΩ0, mul_zero, zero_div] at hle
      have ht0 : Real.tanh 0 = 0 := by simp [Real.tanh_eq_sinh_div_cosh]
      rw [ht0] at hle
      exact le_antisymm hle (dobrushinCoeff_nonneg _)
  have hΩ := hodgeOscillation_eq_zero_iff L
  exact ⟨h1, h1.trans hΩ.2.1, h1.trans hΩ.2.2⟩

end DobrushinHodgeSoftmax

/-! ## 3. Gauge-Invariant Depth-`L` Contraction & Logit-Quantization Stability -/

section DepthContractionAndQuantization

variable {Q E : Type*} [Fintype Q] [Nonempty Q]

/-- Attention mixing action `(A V)_i = ∑_j A_{ij} • V_j`. -/
def matAction [AddCommGroup E] [Module ℝ E] (A : Q → Q → ℝ) (V : Q → E) (i : Q) : E :=
  ∑ j : Q, A i j • V j

/-- Depth-`d` iterated attention rollout `A^d V`. -/
def iterAction [AddCommGroup E] [Module ℝ E] (A : Q → Q → ℝ) : ℕ → (Q → E) → (Q → E)
  | 0, V => V
  | d + 1, V => matAction A (iterAction A d V)

/-- Norm diameter of a token-representation table `V : Q → E`: `max_{i, j} ‖V_i - V_j‖`. -/
noncomputable def vecDiam [NormedAddCommGroup E] (V : Q → E) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun p : Q × Q => ‖V p.1 - V p.2‖)

theorem norm_sub_le_vecDiam [NormedAddCommGroup E] (V : Q → E) (i j : Q) :
    ‖V i - V j‖ ≤ vecDiam V :=
  Finset.le_sup' (fun p : Q × Q => ‖V p.1 - V p.2‖) (Finset.mem_univ (i, j))

theorem vecDiam_nonneg [NormedAddCommGroup E] (V : Q → E) : 0 ≤ vecDiam V := by
  obtain ⟨i₀⟩ := ‹Nonempty Q›
  exact le_trans (norm_nonneg _) (norm_sub_le_vecDiam V i₀ i₀)

/-- **Elementary Banach-Space TV-Coupling Contraction:**
for any two vectors `p, q : Q → ℝ` with equal sum `∑ p = ∑ q` and any `V : Q → E` in ANY real
normed space, `‖∑_j p_j • V_j - ∑_j q_j • V_j‖ ≤ d_TV(p, q) * vecDiam V`. -/
theorem tvDist_vec_diff_le [NormedAddCommGroup E] [NormedSpace ℝ E]
    (p q : Q → ℝ) (heq : ∑ j : Q, p j = ∑ j : Q, q j) (V : Q → E) :
    ‖∑ j : Q, p j • V j - ∑ j : Q, q j • V j‖ ≤ tvDist p q * vecDiam V := by
  set T := tvDist p q
  have hT0 : 0 ≤ T := tvDist_nonneg p q
  rcases eq_or_lt_of_le hT0 with hTzero | hTpos
  · have hpq : p = q := (tvDist_eq_zero_iff p q).mp hTzero.symm
    rw [hpq, sub_self, norm_zero, ← hTzero, zero_mul]
  · let dp : Q → ℝ := fun j => max (p j - q j) 0
    let dm : Q → ℝ := fun j => max (q j - p j) 0
    have hdp_nn : ∀ j, 0 ≤ dp j := fun j => le_max_right _ _
    have hdm_nn : ∀ j, 0 ≤ dm j := fun j => le_max_right _ _
    have hdp_sum : ∑ j : Q, dp j = T := (tvDist_eq_sum_posPart p q heq).1.symm
    have hdm_sum : ∑ j : Q, dm j = T := (tvDist_eq_sum_posPart p q heq).2.symm
    have hsplit_pt : ∀ j, p j - q j = dp j - dm j := by
      intro j
      dsimp [dp, dm]
      rcases le_total (q j) (p j) with h | h
      · rw [max_eq_left (sub_nonneg.mpr h), max_eq_right (sub_nonpos.mpr h), sub_zero]
      · rw [max_eq_right (sub_nonpos.mpr h), max_eq_left (sub_nonneg.mpr h)]; ring
    have hvec_id : ∑ j : Q, p j • V j - ∑ j : Q, q j • V j =
        T⁻¹ • ∑ j : Q, ∑ k : Q, (dp j * dm k) • (V j - V k) := by
      have h1 : ∑ j : Q, p j • V j - ∑ j : Q, q j • V j =
          ∑ j : Q, dp j • V j - ∑ k : Q, dm k • V k := by
        rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun j _ => by rw [← sub_smul, hsplit_pt j, sub_smul]
      have h2 : ∑ j : Q, ∑ k : Q, (dp j * dm k) • (V j - V k) =
          T • (∑ j : Q, dp j • V j - ∑ k : Q, dm k • V k) := by
        simp_rw [smul_sub, Finset.sum_sub_distrib]
        have hleft : ∑ j : Q, ∑ k : Q, (dp j * dm k) • V j = T • ∑ j : Q, dp j • V j := by
          have hinner : ∀ j : Q, ∑ k : Q, (dp j * dm k) • V j = (dp j * T) • V j := by
            intro j
            rw [← Finset.sum_smul, ← Finset.mul_sum, hdm_sum]
          simp_rw [hinner, mul_comm _ T, mul_smul, ← Finset.smul_sum]
        have hright : ∑ j : Q, ∑ k : Q, (dp j * dm k) • V k = T • ∑ k : Q, dm k • V k := by
          rw [Finset.sum_comm]
          have hinner : ∀ k : Q, ∑ j : Q, (dp j * dm k) • V k = (T * dm k) • V k := by
            intro k
            rw [← Finset.sum_smul, ← Finset.sum_mul, hdp_sum]
          simp_rw [hinner, mul_smul, ← Finset.smul_sum]
        rw [hleft, hright]
      rw [h1, h2, inv_smul_smul₀ hTpos.ne']
    rw [hvec_id, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hTpos)]
    have hnorm_le : ‖∑ j : Q, ∑ k : Q, (dp j * dm k) • (V j - V k)‖ ≤
        ∑ j : Q, ∑ k : Q, (dp j * dm k) * vecDiam V := by
      calc ‖∑ j : Q, ∑ k : Q, (dp j * dm k) • (V j - V k)‖
          ≤ ∑ j : Q, ‖∑ k : Q, (dp j * dm k) • (V j - V k)‖ := norm_sum_le _ _
        _ ≤ ∑ j : Q, ∑ k : Q, ‖(dp j * dm k) • (V j - V k)‖ :=
            Finset.sum_le_sum fun j _ => norm_sum_le _ _
        _ = ∑ j : Q, ∑ k : Q, (dp j * dm k) * ‖V j - V k‖ := by
            refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
            rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (hdp_nn j) (hdm_nn k))]
        _ ≤ ∑ j : Q, ∑ k : Q, (dp j * dm k) * vecDiam V :=
            Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun k _ =>
              mul_le_mul_of_nonneg_left (norm_sub_le_vecDiam V j k)
                (mul_nonneg (hdp_nn j) (hdm_nn k))
    have hsum_prod : ∑ j : Q, ∑ k : Q, (dp j * dm k) * vecDiam V = T * T * vecDiam V := by
      simp_rw [← Finset.sum_mul, ← Finset.mul_sum, hdm_sum, ← Finset.sum_mul, hdp_sum]
    rw [hsum_prod] at hnorm_le
    calc T⁻¹ * ‖∑ j : Q, ∑ k : Q, (dp j * dm k) • (V j - V k)‖
        ≤ T⁻¹ * (T * T * vecDiam V) := mul_le_mul_of_nonneg_left hnorm_le (inv_pos.mpr hTpos).le
      _ = T * vecDiam V := by field_simp [hTpos.ne']

/-- **One-Step Dobrushin Diameter Contraction:**
for any row-sum-1 matrix `A : Q → Q → ℝ`, `vecDiam (matAction A V) ≤ τ(A) * vecDiam V`. -/
theorem dobrushin_diam_contraction [NormedAddCommGroup E] [NormedSpace ℝ E]
    (A : Q → Q → ℝ) (hsum : ∀ i : Q, ∑ j : Q, A i j = 1) (V : Q → E) :
    vecDiam (matAction A V) ≤ dobrushinCoeff A * vecDiam V := by
  unfold vecDiam
  rw [Finset.sup'_le_iff]
  intro ⟨i₁, i₂⟩ _
  calc ‖matAction A V i₁ - matAction A V i₂‖
      ≤ tvDist (A i₁) (A i₂) * vecDiam V :=
        tvDist_vec_diff_le (A i₁) (A i₂) ((hsum i₁).trans (hsum i₂).symm) V
    _ ≤ dobrushinCoeff A * vecDiam V :=
        mul_le_mul_of_nonneg_right (tvDist_le_dobrushinCoeff A i₁ i₂) (vecDiam_nonneg V)

/-- **Depth-`d` Iterated Dobrushin Contraction:** `vecDiam (A^d V) ≤ τ(A)^d * vecDiam V`. -/
theorem dobrushin_depth_contraction [NormedAddCommGroup E] [NormedSpace ℝ E]
    (A : Q → Q → ℝ) (hsum : ∀ i : Q, ∑ j : Q, A i j = 1) (d : ℕ) (V : Q → E) :
    vecDiam (iterAction A d V) ≤ (dobrushinCoeff A) ^ d * vecDiam V := by
  induction d with
  | zero => simp [iterAction]
  | succ n ih =>
    simp only [iterAction, pow_succ']
    calc vecDiam (matAction A (iterAction A n V))
        ≤ dobrushinCoeff A * vecDiam (iterAction A n V) := dobrushin_diam_contraction A hsum _
      _ ≤ dobrushinCoeff A * ((dobrushinCoeff A) ^ n * vecDiam V) :=
          mul_le_mul_of_nonneg_left ih (dobrushinCoeff_nonneg A)
      _ = dobrushinCoeff A * (dobrushinCoeff A) ^ n * vecDiam V := by ring

/-- **Gauge-Invariant Depth-`d` Hodge Rank-Collapse Contraction:**
pure-attention rollout of depth `d` with logit matrix `L` and inverse temperature `β ≥ 0`
contracts representation diameter exponentially at rate `Real.tanh (β * Ω(L) / 4) < 1`, governed
strictly by the `GL(d_k)`- and shift-invariant 4-cycle Hodge residue `Ω(L)`. -/
theorem hodge_depth_rank_collapse_contraction [NormedAddCommGroup E] [NormedSpace ℝ E]
    (β : ℝ) (hβ : 0 ≤ β) (L : Q → Q → ℝ) (d : ℕ) (V : Q → E) :
    vecDiam (iterAction (rowSoftmaxTemp β L) d V) ≤
      (Real.tanh (β * hodgeOscillation L / 4)) ^ d * vecDiam V := by
  have h1 := dobrushin_depth_contraction (rowSoftmaxTemp β L)
    (fun i => rowSoftmax_sum_one (fun p q => β * L p q) i) d V
  have hτ := (dobrushin_rowSoftmaxTemp_le_tanh_hodge β hβ L).1
  have hpow : (dobrushinCoeff (rowSoftmaxTemp β L)) ^ d ≤
      (Real.tanh (β * hodgeOscillation L / 4)) ^ d :=
    pow_le_pow_left₀ (dobrushinCoeff_nonneg _) hτ d
  exact le_trans h1 (mul_le_mul_of_nonneg_right hpow (vecDiam_nonneg V))

/-! ### Logit-Quantization Stability of 4-Cycle Hodge Oscillation & Contraction -/

section LogitQuantization

variable {K : Type*} [Fintype K] [Nonempty K]

omit [Fintype Q] [Nonempty Q] [Fintype K] [Nonempty K] in
/-- Coordinatewise logit quantization `|qL i j - L i j| ≤ Δ / 2` perturbs every 2×2 four-corner
Hodge residue by at most `2 * Δ`. -/
theorem fourCorner_quant_le (L qL : Q → K → ℝ) {Δ : ℝ}
    (hq : ∀ i j, |qL i j - L i j| ≤ Δ / 2) (i₁ i₂ : Q) (j₁ j₂ : K) :
    |AttentionIntrinsicGauge.fourCorner qL i₁ i₂ j₁ j₂ -
        AttentionIntrinsicGauge.fourCorner L i₁ i₂ j₁ j₂| ≤ 2 * Δ := by
  unfold AttentionIntrinsicGauge.fourCorner
  have hrew : (qL i₁ j₁ - qL i₁ j₂ - qL i₂ j₁ + qL i₂ j₂) -
      (L i₁ j₁ - L i₁ j₂ - L i₂ j₁ + L i₂ j₂) =
      (qL i₁ j₁ - L i₁ j₁) + (-(qL i₁ j₂ - L i₁ j₂)) +
        (-(qL i₂ j₁ - L i₂ j₁)) + (qL i₂ j₂ - L i₂ j₂) := by ring
  rw [hrew]
  have htri :
      |(qL i₁ j₁ - L i₁ j₁) + -(qL i₁ j₂ - L i₁ j₂) + -(qL i₂ j₁ - L i₂ j₁) +
          (qL i₂ j₂ - L i₂ j₂)| ≤
        |qL i₁ j₁ - L i₁ j₁| + |qL i₁ j₂ - L i₁ j₂| + |qL i₂ j₁ - L i₂ j₁| +
          |qL i₂ j₂ - L i₂ j₂| := by
    have t1 := abs_add_le
      ((qL i₁ j₁ - L i₁ j₁) + -(qL i₁ j₂ - L i₁ j₂) + -(qL i₂ j₁ - L i₂ j₁))
      (qL i₂ j₂ - L i₂ j₂)
    have t2 := abs_add_le
      ((qL i₁ j₁ - L i₁ j₁) + -(qL i₁ j₂ - L i₁ j₂))
      (-(qL i₂ j₁ - L i₂ j₁))
    have t3 := abs_add_le (qL i₁ j₁ - L i₁ j₁) (-(qL i₁ j₂ - L i₁ j₂))
    rw [abs_neg] at t2 t3
    linarith
  linarith [hq i₁ j₁, hq i₁ j₂, hq i₂ j₁, hq i₂ j₂]

/-- **Quantized Hodge-Oscillation Bound:** `Ω(q(L)) ≤ Ω(L) + 2 Δ` (and `|Ω(q(L)) - Ω(L)| ≤ 2 Δ`). -/
theorem hodgeOscillation_quant_le (L qL : Q → K → ℝ) {Δ : ℝ}
    (hq : ∀ i j, |qL i j - L i j| ≤ Δ / 2) :
    hodgeOscillation qL ≤ hodgeOscillation L + 2 * Δ := by
  change Finset.univ.sup' Finset.univ_nonempty
      (fun t : (Q × Q) × (K × K) => AttentionIntrinsicGauge.fourCorner qL t.1.1 t.1.2 t.2.1 t.2.2) ≤
    hodgeOscillation L + 2 * Δ
  rw [Finset.sup'_le_iff]
  intro ⟨⟨i₁, i₂⟩, ⟨j₁, j₂⟩⟩ _
  have hdiff := fourCorner_quant_le L qL hq i₁ i₂ j₁ j₂
  have hle := fourCorner_le_hodgeOscillation L i₁ i₂ j₁ j₂
  linarith [le_of_abs_le hdiff]

/-- **Quantized Birkhoff–Dobrushin–Hodge Softmax Contraction:**
under coordinatewise logit quantization `|qL i j - L i j| ≤ Δ / 2` and `β ≥ 0`,
`τ(rowSoftmaxTemp β qL) ≤ Real.tanh (β * (Ω(L) + 2 Δ) / 4)`. -/
theorem dobrushin_quant_softmax_le (β : ℝ) (hβ : 0 ≤ β) (L qL : Q → K → ℝ) {Δ : ℝ}
    (hq : ∀ i j, |qL i j - L i j| ≤ Δ / 2) :
    dobrushinCoeff (rowSoftmaxTemp β qL) ≤
      Real.tanh (β * (hodgeOscillation L + 2 * Δ) / 4) := by
  have h1 := (dobrushin_rowSoftmaxTemp_le_tanh_hodge β hβ qL).1
  have h2 := hodgeOscillation_quant_le L qL hq
  have harg : β * hodgeOscillation qL / 4 ≤ β * (hodgeOscillation L + 2 * Δ) / 4 :=
    div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left h2 hβ) (by norm_num)
  exact le_trans h1 (tanh_mono harg)

/-- **Quantized Depth-`d` Rank-Collapse Contraction:**
coordinatewise logit quantization shifts the depth-`d` contraction base by at most `+2 Δ`
inside the 4-cycle Hodge oscillation. -/
theorem hodge_quant_depth_contraction [NormedAddCommGroup E] [NormedSpace ℝ E]
    (β : ℝ) (hβ : 0 ≤ β) (L qL : Q → Q → ℝ) {Δ : ℝ}
    (hq : ∀ i j, |qL i j - L i j| ≤ Δ / 2) (d : ℕ) (V : Q → E) :
    vecDiam (iterAction (rowSoftmaxTemp β qL) d V) ≤
      (Real.tanh (β * (hodgeOscillation L + 2 * Δ) / 4)) ^ d * vecDiam V := by
  have h1 := dobrushin_depth_contraction (rowSoftmaxTemp β qL)
    (fun i => rowSoftmax_sum_one (fun p q => β * qL p q) i) d V
  have hτ := dobrushin_quant_softmax_le β hβ L qL hq
  have hpow : (dobrushinCoeff (rowSoftmaxTemp β qL)) ^ d ≤
      (Real.tanh (β * (hodgeOscillation L + 2 * Δ) / 4)) ^ d :=
    pow_le_pow_left₀ (dobrushinCoeff_nonneg _) hτ d
  exact le_trans h1 (mul_le_mul_of_nonneg_right hpow (vecDiam_nonneg V))

end LogitQuantization

end DepthContractionAndQuantization

end SequenceOptim.Foundations.DobrushinHodgeRankCollapse
