import Mathlib
import VerificationKernel.Kernel.Decisions.NormalizedRead
import VerificationKernel.Kernel.Decisions.NormalizedFlipRadius

/-!
# Final Normalization Scale and Pre-Norm Convexity Dichotomy

Defines `normScale`, `normVec`, `sigmaMin`, bridges `NormalizedReadBall.read` to linear readout on
`normVec` (`read_eq_logit_normVec`), proves convexity of `normScale` (`normScale_convex`),
constructs the dimension-`≥ 2` orthogonal-energy midpoint flip (`prenorm_midpoint_flips_of_pos_bias`),
and establishes the exact pre-norm convexity dichotomy (`prenorm_strict_region_convex_iff`).
-/

namespace SequenceOptim.Foundations.ReadoutConvexityPreNorm
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity

open VerificationKernel.Mechanics.Recovered

section NormalizationAndPreNorm

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Minimum normalization scale on the ball `B(x₀, r)`: `σ_min = √(ε + max(‖x₀‖ - r, 0)² / D)`. -/
noncomputable def sigmaMin (D eps r₀ r : ℝ) : ℝ :=
  Real.sqrt (eps + (max (r₀ - r) 0) ^ 2 / D)

theorem sigmaMin_pos {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (r₀ r : ℝ) :
    0 < sigmaMin D eps r₀ r :=
  Real.sqrt_pos.mpr (by positivity)

/-- Compatibility bridge: `NormalizedReadBall.read` equals the linear readout on `normVec`. -/
theorem read_eq_logit_normVec (D eps A b : ℝ) (e x : E) :
    NormalizedReadBall.read D eps A b e x =
      b + inner ℝ (A • e) (normVec D eps x) := by
  unfold NormalizedReadBall.read normVec normScale
  rw [real_inner_smul_left, real_inner_smul_right, div_eq_mul_inv]; ring

/-- `x ↦ σ(x) = √(ε + ‖x‖² / D)` is convex on every real inner-product space `E`. -/
theorem normScale_convex {D eps : ℝ} (hD : 0 < D) (heps : 0 ≤ eps) :
    ConvexOn ℝ Set.univ (normScale (E := E) D eps) := by
  refine ⟨convex_univ, fun x _ y _ α β hα hβ hαβ => ?_⟩
  change normScale D eps (α • x + β • y) ≤ α * normScale D eps x + β * normScale D eps y
  set sx := normScale D eps x
  set sy := normScale D eps y
  have hsx0 : 0 ≤ sx := Real.sqrt_nonneg _
  have hsy0 : 0 ≤ sy := Real.sqrt_nonneg _
  have hsx2 : sx ^ 2 = eps + ‖x‖ ^ 2 / D := normScale_sq hD heps x
  have hsy2 : sy ^ 2 = eps + ‖y‖ ^ 2 / D := normScale_sq hD heps y
  have hcs : eps + ‖x‖ * ‖y‖ / D ≤ sx * sy := by
    have hdiff : (sx * sy) ^ 2 - (eps + ‖x‖ * ‖y‖ / D) ^ 2 = (eps / D) * (‖x‖ - ‖y‖) ^ 2 := by
      rw [mul_pow, hsx2, hsy2]; field_simp [hD.ne']; ring
    nlinarith [div_nonneg heps hD.le, sq_nonneg (‖x‖ - ‖y‖),
      show 0 ≤ eps + ‖x‖ * ‖y‖ / D by positivity, mul_nonneg hsx0 hsy0,
      sq_nonneg (sx * sy - (eps + ‖x‖ * ‖y‖ / D))]
  have htri : ‖α • x + β • y‖ ≤ α * ‖x‖ + β * ‖y‖ := by
    simpa [norm_smul, Real.norm_eq_abs, abs_of_nonneg hα, abs_of_nonneg hβ] using norm_add_le (α • x) (β • y)
  have hdiv : ‖α • x + β • y‖ ^ 2 / D ≤ (α * ‖x‖ + β * ‖y‖) ^ 2 / D :=
    div_le_div_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg _) htri 2) hD.le
  have hexpand : eps + (α * ‖x‖ + β * ‖y‖) ^ 2 / D =
      α ^ 2 * sx ^ 2 + β ^ 2 * sy ^ 2 + 2 * α * β * (eps + ‖x‖ * ‖y‖ / D) := by
    have he1 : eps = (α + β) ^ 2 * eps := by rw [hαβ]; ring
    rw [hsx2, hsy2]
    calc eps + (α * ‖x‖ + β * ‖y‖) ^ 2 / D
        = (α + β) ^ 2 * eps + (α * ‖x‖ + β * ‖y‖) ^ 2 / D := by rw [← he1]
      _ = α ^ 2 * (eps + ‖x‖ ^ 2 / D) + β ^ 2 * (eps + ‖y‖ ^ 2 / D) +
          2 * α * β * (eps + ‖x‖ * ‖y‖ / D) := by field_simp [hD.ne']; ring
  unfold normScale; rw [Real.sqrt_le_iff]
  exact ⟨add_nonneg (mul_nonneg hα hsx0) (mul_nonneg hβ hsy0), by nlinarith [mul_nonneg hα hβ]⟩

/-- For nonpositive bias `b ≤ 0` (including bias-free RMSNorm `b = 0`), the pre-norm strict
winner region `{x | 0 < read D eps A b e x}` is convex. -/
theorem prenorm_strict_region_convex_of_nonpos_bias {D eps A b : ℝ} {e : E}
    (hD : 0 < D) (heps : 0 < eps) (hb : b ≤ 0) :
    Convex ℝ {x : E | 0 < NormalizedReadBall.read D eps A b e x} := by
  have hmul : ∀ z : E, 0 < NormalizedReadBall.read D eps A b e z ↔
      (-b) * normScale D eps z < A * inner ℝ e z := fun z => by
    have hsz := normScale_pos hD heps z
    unfold NormalizedReadBall.read normScale at *
    constructor
    · intro h
      have h1 := mul_pos h hsz
      rw [add_mul, div_mul_cancel₀ _ hsz.ne'] at h1; linarith
    · intro h
      have h1 : 0 < (b * Real.sqrt (eps + ‖z‖ ^ 2 / D) + A * inner ℝ e z) /
          Real.sqrt (eps + ‖z‖ ^ 2 / D) := div_pos (by linarith) hsz
      rwa [add_div, mul_div_cancel_right₀ _ hsz.ne'] at h1
  intro x hx y hy α β hα hβ hαβ
  change 0 < NormalizedReadBall.read D eps A b e (α • x + β • y)
  change 0 < NormalizedReadBall.read D eps A b e x at hx
  change 0 < NormalizedReadBall.read D eps A b e y at hy
  rw [hmul] at hx hy ⊢
  have hconv : normScale D eps (α • x + β • y) ≤ α * normScale D eps x + β * normScale D eps y :=
    (normScale_convex hD heps.le).2 (Set.mem_univ x) (Set.mem_univ y) hα hβ hαβ
  have hle : (-b) * normScale D eps (α • x + β • y) ≤
      α * ((-b) * normScale D eps x) + β * ((-b) * normScale D eps y) := by
    nlinarith [mul_le_mul_of_nonneg_left hconv (neg_nonneg.mpr hb)]
  have hlin : A * inner ℝ e (α • x + β • y) = α * (A * inner ℝ e x) + β * (A * inner ℝ e y) := by
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]; ring
  rw [hlin]
  rcases eq_or_lt_of_le hα with rfl | hαpos
  · have hβ1 : β = 1 := by linarith
    subst hβ1; linarith
  · linarith [add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left hx hαpos) (mul_le_mul_of_nonneg_left hy.le hβ)]

/-- When `0 < A` and `A * √D ≤ b`, the rival is unreachable on the entire `D1` image ball `Y_f`,
so every pre-norm vector strictly favors the winner (`{x | 0 < read D eps A b e x} = Set.univ`). -/
theorem prenorm_strict_region_univ_of_large_bias {D eps A b : ℝ} {e : E}
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (he : ‖e‖ = 1) (hb : A * Real.sqrt D ≤ b) :
    ∀ x : E, 0 < NormalizedReadBall.read D eps A b e x := fun x => by
  have hs := normScale_pos hD heps x
  have hcs : |inner ℝ e x| ≤ ‖x‖ := by simpa [he] using abs_real_inner_le_norm e x
  have hnorm_lt : ‖x‖ < Real.sqrt D * normScale D eps x := by
    have hsq : ‖x‖ ^ 2 < (Real.sqrt D * normScale D eps x) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt hD.le, normScale_sq hD heps.le x]; field_simp [hD.ne']; nlinarith
    nlinarith [norm_nonneg x, show 0 ≤ Real.sqrt D * normScale D eps x by positivity,
      sq_nonneg (Real.sqrt D * normScale D eps x - ‖x‖)]
  have hinner : -(Real.sqrt D * normScale D eps x) < inner ℝ e x := by linarith [neg_abs_le (inner ℝ e x)]
  have hmul : -(b * normScale D eps x) < A * inner ℝ e x := by
    nlinarith [mul_lt_mul_of_pos_left hinner hA, mul_le_mul_of_nonneg_right hb hs.le]
  unfold NormalizedReadBall.read normScale at *
  have hdiv : 0 < (b * Real.sqrt (eps + ‖x‖ ^ 2 / D) + A * inner ℝ e x) /
      Real.sqrt (eps + ‖x‖ ^ 2 / D) := div_pos (by linarith) hs
  rwa [add_div, mul_div_cancel_right₀ _ hs.ne'] at hdiv

/-- **Pre-norm non-convexity construction (`0 < b < A √D`):**
in any inner-product space of dimension `≥ 2` (orthogonal unit pair `e ⊥ u`), orthogonal energy
`±s • u` dilutes the negative margin at both `x₁ = -t • e + s • u` and `x₂ = -t • e - s • u` so
both strictly favor the winner, while their midpoint `(x₁ + x₂) / 2 = -t • e` cancels the
orthogonal energy and strictly flips to the rival. -/
theorem prenorm_midpoint_flips_of_pos_bias {D eps A b : ℝ} {e u : E}
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A) (hb0 : 0 < b) (hb : b < A * Real.sqrt D)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) :
    ∃ x₁ x₂ : E,
      0 < NormalizedReadBall.read D eps A b e x₁ ∧
      0 < NormalizedReadBall.read D eps A b e x₂ ∧
      NormalizedReadBall.read D eps A b e ((1 / 2 : ℝ) • x₁ + (1 / 2 : ℝ) • x₂) < 0 := by
  have hgap : 0 < A ^ 2 - b ^ 2 / D := by
    have hsq : b ^ 2 < (A * Real.sqrt D) ^ 2 := by nlinarith
    rw [mul_pow, Real.sq_sqrt hD.le] at hsq
    rwa [sub_pos, div_lt_iff₀ hD]
  let t : ℝ := Real.sqrt (b ^ 2 * eps / (A ^ 2 - b ^ 2 / D) + 1)
  have ht_pos : 0 < t := Real.sqrt_pos.mpr (by positivity)
  have ht_sq : t ^ 2 = b ^ 2 * eps / (A ^ 2 - b ^ 2 / D) + 1 := Real.sq_sqrt (by positivity)
  let s : ℝ := A * t * Real.sqrt D / b + 1
  have hs_pos : 0 < s := by positivity
  let x₁ : E := (-t) • e + s • u
  let x₂ : E := (-t) • e + (-s) • u
  have hmid : (1 / 2 : ℝ) • x₁ + (1 / 2 : ℝ) • x₂ = (-t) • e := by
    dsimp [x₁, x₂]; simp only [smul_add, smul_smul]
    calc ((1 / 2 : ℝ) * -t) • e + ((1 / 2 : ℝ) * s) • u +
          (((1 / 2 : ℝ) * -t) • e + ((1 / 2 : ℝ) * -s) • u)
        = (((1 / 2 : ℝ) * -t) + ((1 / 2 : ℝ) * -t)) • e +
          (((1 / 2 : ℝ) * s) + ((1 / 2 : ℝ) * -s)) • u := by rw [add_smul, add_smul]; abel
      _ = (-t) • e := by
          rw [show (1 / 2 : ℝ) * -t + (1 / 2 : ℝ) * -t = -t by ring,
              show (1 / 2 : ℝ) * s + (1 / 2 : ℝ) * -s = 0 by ring, zero_smul, add_zero]
  have hnorm_orth : ∀ c : ℝ, ‖(-t) • e + c • u‖ ^ 2 = t ^ 2 + c ^ 2 := fun c => by
    rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      he, hu, mul_one, mul_one, sq_abs, sq_abs, real_inner_smul_left, real_inner_smul_right, heu]; ring
  have hinner_orth : ∀ c : ℝ, inner ℝ e ((-t) • e + c • u) = -t := fun c => by
    rw [inner_add_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_self_eq_norm_sq, he, heu]; ring
  have hpos_end : ∀ c : ℝ, c ^ 2 = s ^ 2 →
      0 < NormalizedReadBall.read D eps A b e ((-t) • e + c • u) := fun c hc2 => by
    unfold NormalizedReadBall.read; rw [hinner_orth c, hnorm_orth c, hc2]
    have hrad : 0 < eps + (t ^ 2 + s ^ 2) / D := by positivity
    have hden : 0 < Real.sqrt (eps + (t ^ 2 + s ^ 2) / D) := Real.sqrt_pos.mpr hrad
    have hbs_gt : A * t * Real.sqrt D < b * s := by
      have := (div_lt_iff₀ hb0).mp (show A * t * Real.sqrt D / b < s by dsimp [s]; linarith); linarith
    have hsq_lt : (A * t) ^ 2 < (b * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D)) ^ 2 := by
      have h1 : (A * t * Real.sqrt D) ^ 2 < (b * s) ^ 2 := by
        nlinarith [mul_pos (mul_pos hA ht_pos) (Real.sqrt_pos.mpr hD), mul_pos hb0 hs_pos]
      rw [mul_pow, Real.sq_sqrt hD.le] at h1
      have h2 : (A * t) ^ 2 < b ^ 2 * (s ^ 2 / D) := by rw [mul_div_assoc', lt_div_iff₀ hD]; nlinarith
      rw [mul_pow b, Real.sq_sqrt hrad.le]
      nlinarith [show 0 < b ^ 2 * (eps + t ^ 2 / D) by positivity,
        show b ^ 2 * (eps + (t ^ 2 + s ^ 2) / D) = b ^ 2 * (eps + t ^ 2 / D) + b ^ 2 * (s ^ 2 / D) by ring]
    have hlt_b : A * t < b * Real.sqrt (eps + (t ^ 2 + s ^ 2) / D) := by
      nlinarith [mul_pos hA ht_pos, mul_pos hb0 hden]
    have hdiv := (div_lt_iff₀ hden).mpr hlt_b
    rw [show A * -t / Real.sqrt (eps + (t ^ 2 + s ^ 2) / D) =
      -(A * t / Real.sqrt (eps + (t ^ 2 + s ^ 2) / D)) by ring]; linarith
  have hneg_mid : NormalizedReadBall.read D eps A b e ((-t) • e) < 0 := by
    unfold NormalizedReadBall.read
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq, he,
      norm_smul, Real.norm_eq_abs, he, mul_one, sq_abs]
    have hrad : 0 < eps + (-t) ^ 2 / D := by positivity
    have hden : 0 < Real.sqrt (eps + (-t) ^ 2 / D) := Real.sqrt_pos.mpr hrad
    have hsq_gt : (b * Real.sqrt (eps + (-t) ^ 2 / D)) ^ 2 < (A * t) ^ 2 := by
      have h1 : b ^ 2 * eps < (A ^ 2 - b ^ 2 / D) * t ^ 2 := by
        rw [ht_sq, mul_add, mul_div_cancel₀ _ hgap.ne', mul_one]; linarith
      rw [mul_pow, Real.sq_sqrt hrad.le, show (-t) ^ 2 = t ^ 2 by ring]
      nlinarith [show (A ^ 2 - b ^ 2 / D) * t ^ 2 = (A * t) ^ 2 - b ^ 2 * (t ^ 2 / D) by ring]
    have hgt_b : b * Real.sqrt (eps + (-t) ^ 2 / D) < A * t := by
      nlinarith [mul_pos hA ht_pos, mul_pos hb0 hden]
    have hdiv := (lt_div_iff₀ hden).mpr hgt_b
    rw [show A * (-t * 1 ^ 2) / Real.sqrt (eps + (-t) ^ 2 / D) =
      -(A * t / Real.sqrt (eps + (-t) ^ 2 / D)) by ring]; linarith
  exact ⟨x₁, x₂, hpos_end s rfl, hpos_end (-s) (by ring), hmid ▸ hneg_mid⟩

/-- **Exact pre-norm readout convexity dichotomy (`↔`):**
for `D > 0`, `ε > 0`, `A > 0` in dimension `≥ 2` (`e ⊥ u` unit vectors), the pre-norm strict
winner region `{x : E | 0 < read D eps A b e x}` is convex if and only if either `b ≤ 0`
(hyperboloid sheet / bias-free cone) or `A * √D ≤ b` (rival unreachable on `Y_f`). -/
theorem prenorm_strict_region_convex_iff {D eps A b : ℝ} {e u : E}
    (hD : 0 < D) (heps : 0 < eps) (hA : 0 < A)
    (he : ‖e‖ = 1) (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) :
    Convex ℝ {x : E | 0 < NormalizedReadBall.read D eps A b e x} ↔
      (b ≤ 0 ∨ A * Real.sqrt D ≤ b) := by
  refine ⟨fun hconv => by_contra fun hnot => ?_, fun hb => hb.elim
    (prenorm_strict_region_convex_of_nonpos_bias hD heps)
    (fun hb => by
      rw [show {x : E | 0 < NormalizedReadBall.read D eps A b e x} = Set.univ from
        Set.eq_univ_of_forall (prenorm_strict_region_univ_of_large_bias hD heps hA he hb)]
      exact convex_univ)⟩
  push Not at hnot
  obtain ⟨x₁, x₂, h1, h2, hmid⟩ := prenorm_midpoint_flips_of_pos_bias hD heps hA hnot.1 hnot.2 he hu heu
  exact not_lt_of_gt (hconv h1 h2 (by norm_num) (by norm_num) (by norm_num)) hmid

end NormalizationAndPreNorm

end SequenceOptim.Foundations.ReadoutConvexityPreNorm
