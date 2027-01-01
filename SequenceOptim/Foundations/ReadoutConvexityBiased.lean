import Mathlib
import VerificationKernel.Kernel.Decisions.NormalizedRead
import VerificationKernel.Kernel.Decisions.EditGauge
import SequenceOptim.Foundations.ReadoutConvexityLinear
import SequenceOptim.Foundations.ReadoutConvexityPreNorm
import SequenceOptim.Foundations.ReadoutConvexityShell

/-!
# Biased Pre-Norm Ball Exactness (`↔`) and Strict Radial Dominance Over `funnel_ball_margin_screen`

Bridges `VerificationKernel.Kernel.Decisions.NormalizedRead` (`NormalizedReadSlice.envelope`,
`NormalizedReadBall.threshold_iff`, `NormalizedRegionLift.scale`),
`VerificationKernel.Kernel.Decisions.EditGauge` (`rmsScale`, `rmsLogit`, `last_mlp_regional_warranty`), and
`SequenceOptim.DecisionContracts.ReadoutConvexity` (`PreNormConvexityDichotomy`,
`ShellLipschitzAndDominance`):

1. **Definitional & coordinate scale unification:** `normScale = NormalizedRegionLift.scale`
   (`rfl`, matching `QuadraticHyperboloidCurvature.regionLift_scale_eq_normScale`),
   `EditGauge.rmsScale eps r = normScale m eps (WithLp.toLp 2 r)`, and exact reduction of
   arbitrary biased Pre-Norm readout margins to `NormalizedReadBall.read`.
2. **Exact biased Pre-Norm ball certification (`↔`):** zero-relaxation-gap `↔` characterization
   of ball-wide pairwise margins, `ClosedGreedyCell`, `StrictGreedyCell`, `TieBrokenGreedyCell`,
   and biased `EditGauge` (`ComponentChoiceFold.Prefix`) warranties on arbitrary Euclidean balls
   `‖x - x₀‖ ≤ r` in any real inner-product space of dimension `≥ 2`.
3. **Universal dominance & strict radial separation over `funnel_ball_margin_screen`:**
   proves `funnel_ball_margin_screen ≤ NormalizedReadSlice.envelope` unconditionally on every
   real inner-product space `E` (even 1D, via 2D slice realization), and exhibits an explicit
   one-parameter family of radial balls (`D = 1, ε = 1, A = 1, μ = 2, β = 0, r = 3/2`,
   `b ∈ (-1/√5, 1/√5)`, including `b = 0`, `b = -1/4`, and the provably non-convex biased regime
   `b = 1/4 ∈ (0, A√D)`) where `funnel_ball_margin_screen < 0` fails while
   `NormalizedReadSlice.envelope ≥ b + 1/√5 > 0` certifies exact strict winner preservation,
   together with a boundary sharpness witness at `b = -1/2`.

Extent: pure `NO DATA` / `law` (arbitrary real inner-product spaces `E`, arbitrary vocabularies
`K`, symbolic parameters; zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Foundations.ReadoutConvexityBiased
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open SequenceOptim.Foundations.ReadoutConvexityLinear
open SequenceOptim.Foundations.ReadoutConvexityPreNorm
open SequenceOptim.Foundations.ReadoutConvexityShell

open scoped BigOperators
open VerificationKernel.Mechanics.Recovered

noncomputable section

/-! ## Section 1: Scale Unification & Biased Readout Bridges -/

section ScaleUnification

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

omit [InnerProductSpace ℝ E] in
/-- Definitional unification: `ReadoutConvexity.normScale` equals `NormalizedRegionLift.scale`
(`rfl`, symmetric to `QuadraticHyperboloidCurvature.regionLift_scale_eq_normScale`). -/
theorem normScale_eq_regionLift_scale (D eps : ℝ) (x : E) :
    normScale D eps x = NormalizedRegionLift.scale D eps x :=
  rfl

/-- `EditGauge.rmsScale` on `Fin m → ℝ` equals `normScale m` on `EuclideanSpace ℝ (Fin m)`. -/
theorem rmsScale_eq_normScale {m : ℕ} (eps : ℝ) (r : Fin m → ℝ) :
    EditGauge.rmsScale eps r = normScale (m : ℝ) eps (WithLp.toLp 2 r) := by
  unfold EditGauge.rmsScale normScale
  congr 2
  rw [EuclideanSpace.norm_sq_eq]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  change (r i) ^ 2 = ‖r i‖ ^ 2
  rw [Real.norm_eq_abs, sq_abs]

/-- Folded gain-times-unembedding vector `γ * Uₑ k` in `EuclideanSpace ℝ (Fin m)`. -/
def foldedRead {m : ℕ} (Uₑ : ℕ → Fin m → ℝ) (γ : Fin m → ℝ) (k : ℕ) :
    EuclideanSpace ℝ (Fin m) :=
  WithLp.toLp 2 (γ * Uₑ k)

/-- Biased RMSNorm readout logit: `EditGauge.rmsLogit Uₑ γ eps r b + bias b`, covering both
final-norm shift folded into the unembedding bias and explicit output bias. -/
def biasedRmsLogit {m : ℕ} (Uₑ : ℕ → Fin m → ℝ) (γ : Fin m → ℝ) (bias : ℕ → ℝ)
    (eps : ℝ) (r : Fin m → ℝ) (b : ℕ) : ℝ :=
  EditGauge.rmsLogit Uₑ γ eps r b + bias b

/-- Setting `bias = 0` recovers `EditGauge.rmsLogit` identically. -/
theorem biasedRmsLogit_zero_bias {m : ℕ} (Uₑ : ℕ → Fin m → ℝ) (γ : Fin m → ℝ)
    (eps : ℝ) (r : Fin m → ℝ) (b : ℕ) :
    biasedRmsLogit Uₑ γ 0 eps r b = EditGauge.rmsLogit Uₑ γ eps r b := by
  simp [biasedRmsLogit]

/-- `biasedRmsLogit` equals the linear readout `logit` on `normVec (m : ℝ) eps (WithLp.toLp 2 r)`. -/
theorem biasedRmsLogit_eq_logit_normVec {m : ℕ} (Uₑ : ℕ → Fin m → ℝ) (γ : Fin m → ℝ)
    (bias : ℕ → ℝ) (eps : ℝ) (r : Fin m → ℝ) (b : ℕ) :
    biasedRmsLogit Uₑ γ bias eps r b =
      logit (foldedRead Uₑ γ) bias b (normVec (m : ℝ) eps (WithLp.toLp 2 r)) := by
  unfold biasedRmsLogit logit normVec foldedRead
  rw [EditGauge.rmsLogit_eq, rmsScale_eq_normScale, real_inner_smul_right]
  have hinner : inner ℝ (WithLp.toLp 2 (γ * Uₑ b)) (WithLp.toLp 2 r) = (γ * Uₑ b) ⬝ᵥ r := by
    rw [PiLp.inner_apply]
    simp only [dotProduct, RCLike.inner_apply, conj_trivial, Pi.mul_apply]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hinner]
  ring

open Classical in
/-- Canonical unit direction for the readout difference `a s - a j` (falling back to `e₀` when
`a s - a j = 0`, where `‖a s - a j‖ = 0` makes the direction irrelevant). -/
def pairDir {K : Type*} (a : K → E) (s j : K) (e₀ : E) : E :=
  if a s - a j = 0 then e₀ else ‖a s - a j‖⁻¹ • (a s - a j)

theorem pairDir_norm {K : Type*} (a : K → E) (s j : K) {e₀ : E} (he₀ : ‖e₀‖ = 1) :
    ‖pairDir a s j e₀‖ = 1 := by
  classical
  unfold pairDir
  split_ifs with h
  · exact he₀
  · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg _)),
      inv_mul_cancel₀ (norm_ne_zero_iff.mpr h)]

theorem pairDir_smul {K : Type*} (a : K → E) (s j : K) (e₀ : E) :
    a s - a j = ‖a s - a j‖ • pairDir a s j e₀ := by
  classical
  unfold pairDir
  split_ifs with h
  · simp [h]
  · rw [smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.mpr h), one_smul]

/-- Exact reduction of any biased Pre-Norm pairwise readout margin to `NormalizedReadBall.read`. -/
theorem margin_normVec_eq_normalizedReadBall {K : Type*} (D eps : ℝ) (a : K → E) (c : K → ℝ)
    (s j : K) {e : E} (hdir : a s - a j = ‖a s - a j‖ • e) (x : E) :
    margin a c s j (normVec D eps x) =
      NormalizedReadBall.read D eps ‖a s - a j‖ (c s - c j) e x := by
  rw [read_eq_logit_normVec, ← hdir]
  unfold margin logit
  rw [inner_sub_left]
  ring

/-- 1D scalar slice envelope for the biased Pre-Norm pairwise margin `(s, j)` on `B(x₀, r)` along
a unit direction `e` aligned with `a s - a j`. -/
def pairMarginEnvelope {K : Type*} (D eps : ℝ) (a : K → E) (c : K → ℝ) (s j : K)
    (r : ℝ) (x₀ e : E) (t : ℝ) : ℝ :=
  NormalizedReadSlice.envelope D eps ‖a s - a j‖ (c s - c j) r
    (inner ℝ e x₀) ‖x₀ - (inner ℝ e x₀) • e‖ t

/-- Tie-broken pairwise margin sign contract (FM.101 / `Prefix`): strictly positive against
lower-index rivals (`j < s`) and nonnegative against higher-or-equal-index rivals (`s ≤ j`). -/
def PairMarginRule {K : Type*} [LinearOrder K] (s j : K) (val : ℝ) : Prop :=
  if j < s then 0 < val else 0 ≤ val

theorem mem_tieBrokenGreedyCell_iff_pairMarginRule {K : Type*} [LinearOrder K]
    (a : K → E) (c : K → ℝ) (s : K) (ν : E) :
    ν ∈ TieBrokenGreedyCell a c s ↔ ∀ j : K, PairMarginRule s j (margin a c s j ν) := by
  constructor
  · intro h j
    unfold PairMarginRule margin
    split_ifs with hlt
    · exact sub_pos.mpr (h.2 j hlt)
    · exact sub_nonneg.mpr (h.1 j)
  · intro h
    refine ⟨fun j => ?_, fun j hlt => ?_⟩
    · have hj := h j
      unfold PairMarginRule margin at hj
      split_ifs at hj with hlt'
      · linarith
      · linarith
    · have hj := h j
      unfold PairMarginRule margin at hj
      rw [if_pos hlt] at hj
      linarith

end ScaleUnification

/-! ## Section 2: Exact Biased Pre-Norm Ball Certification (`↔`) & `EditGauge` Upgrade -/

section BiasedBallCertification

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- In any real inner-product space containing an orthonormal pair `(e₁, e₂)` (dimension `≥ 2`,
finite or infinite), every unit vector `e` admits a perpendicular unit partner `u`. -/
private lemma exists_unit_orth_of_orthonormal_pair {e₁ e₂ e : E}
    (he₁ : ‖e₁‖ = 1) (he₂ : ‖e₂‖ = 1) (h12 : inner ℝ e₁ e₂ = 0) (he : ‖e‖ = 1) :
    ∃ u : E, ‖u‖ = 1 ∧ inner ℝ e u = 0 := by
  let w₁ : E := e₁ - (inner ℝ e e₁) • e
  let w₂ : E := e₂ - (inner ℝ e e₂) • e
  have horth₁ : inner ℝ e w₁ = 0 := (NormalizedReadBall.chart e e₁ he).1
  have horth₂ : inner ℝ e w₂ = 0 := (NormalizedReadBall.chart e e₂ he).1
  by_cases h1 : w₁ ≠ 0
  · refine ⟨‖w₁‖⁻¹ • w₁, ?_, ?_⟩
    · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg _)),
        inv_mul_cancel₀ (norm_ne_zero_iff.mpr h1)]
    · rw [real_inner_smul_right, horth₁, mul_zero]
  · push Not at h1
    have h2 : w₂ ≠ 0 := by
      intro hw₂
      have he₁_eq : e₁ = (inner ℝ e e₁) • e := sub_eq_zero.mp h1
      have he₂_eq : e₂ = (inner ℝ e e₂) • e := sub_eq_zero.mp hw₂
      have hprod : inner ℝ e e₁ * inner ℝ e e₂ = 0 := by
        have h := h12
        rw [he₁_eq, he₂_eq, real_inner_smul_left, real_inner_smul_right,
          real_inner_self_eq_norm_sq, he] at h
        linarith
      rcases mul_eq_zero.mp hprod with hc₁ | hc₂
      · rw [hc₁, zero_smul] at he₁_eq
        rw [he₁_eq, norm_zero] at he₁
        norm_num at he₁
      · rw [hc₂, zero_smul] at he₂_eq
        rw [he₂_eq, norm_zero] at he₂
        norm_num at he₂
    refine ⟨‖w₂‖⁻¹ • w₂, ?_, ?_⟩
    · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg _)),
        inv_mul_cancel₀ (norm_ne_zero_iff.mpr h2)]
    · rw [real_inner_smul_right, horth₂, mul_zero]

omit [InnerProductSpace ℝ E] in
private lemma norm_sub_le_iff_sq_le {r : ℝ} (hr : 0 ≤ r) (x x₀ : E) :
    ‖x - x₀‖ ≤ r ↔ ‖x - x₀‖ ^ 2 ≤ r ^ 2 := by
  constructor
  · intro h; exact pow_le_pow_left₀ (norm_nonneg _) h 2
  · intro h; nlinarith [norm_nonneg (x - x₀), sq_nonneg (r - ‖x - x₀‖)]

/-- **Exact Biased Pre-Norm Ball Margin Biconditional (`↔`, weak threshold):**
for any `D > 0`, `ε > 0`, `r ≥ 0`, arbitrary biased linear readout `(a, c)`, and unit direction
`e` aligned with `a s - a j` admitting a perpendicular unit partner `u`, the pairwise margin
`M_{s,j}(ν(x))` stays `≥ m` across the entire pre-norm Euclidean ball `‖x - x₀‖ ≤ r` **if and
only if** the 1D `NormalizedReadSlice.envelope` stays `≥ m` on `[μ - r, μ + r]`. -/
theorem biased_prenorm_ball_margin_ge_iff {K : Type*} {D eps r : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hr : 0 ≤ r)
    (a : K → E) (c : K → ℝ) (s j : K) (m : ℝ) (x₀ e u : E)
    (he : ‖e‖ = 1) (hdir : a s - a j = ‖a s - a j‖ • e)
    (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) :
    (∀ x : E, ‖x - x₀‖ ≤ r → m ≤ margin a c s j (normVec D eps x)) ↔
      (∀ t : ℝ, (t - inner ℝ e x₀) ^ 2 ≤ r ^ 2 →
        m ≤ pairMarginEnvelope D eps a c s j r x₀ e t) := by
  obtain ⟨hv, hrep⟩ := NormalizedReadBall.chart e x₀ he
  have hiff := NormalizedReadBall.threshold_iff D eps ‖a s - a j‖ (c s - c j) r
    (inner ℝ e x₀) m e (x₀ - (inner ℝ e x₀) • e) u hD heps (norm_nonneg _) he hv hu heu
  unfold pairMarginEnvelope
  rw [← hiff]
  constructor
  · intro h x hx
    rw [hrep] at hx
    rw [← margin_normVec_eq_normalizedReadBall D eps a c s j hdir x]
    exact h x ((norm_sub_le_iff_sq_le hr x x₀).mpr hx)
  · intro h x hx
    rw [margin_normVec_eq_normalizedReadBall D eps a c s j hdir x]
    exact h x (by rw [hrep]; exact (norm_sub_le_iff_sq_le hr x x₀).mp hx)

/-- **Exact Biased Pre-Norm Ball Margin Biconditional (`↔`, strict threshold):**
strict (`<`) counterpart of `biased_prenorm_ball_margin_ge_iff`. -/
theorem biased_prenorm_ball_margin_gt_iff {K : Type*} {D eps r : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hr : 0 ≤ r)
    (a : K → E) (c : K → ℝ) (s j : K) (m : ℝ) (x₀ e u : E)
    (he : ‖e‖ = 1) (hdir : a s - a j = ‖a s - a j‖ • e)
    (hu : ‖u‖ = 1) (heu : inner ℝ e u = 0) :
    (∀ x : E, ‖x - x₀‖ ≤ r → m < margin a c s j (normVec D eps x)) ↔
      (∀ t : ℝ, (t - inner ℝ e x₀) ^ 2 ≤ r ^ 2 →
        m < pairMarginEnvelope D eps a c s j r x₀ e t) := by
  obtain ⟨hv, hrep⟩ := NormalizedReadBall.chart e x₀ he
  have hiff := NormalizedReadBall.strict_threshold_iff D eps ‖a s - a j‖ (c s - c j) r
    (inner ℝ e x₀) m e (x₀ - (inner ℝ e x₀) • e) u hD heps (norm_nonneg _) he hv hu heu
  unfold pairMarginEnvelope
  rw [← hiff]
  constructor
  · intro h x hx
    rw [hrep] at hx
    rw [← margin_normVec_eq_normalizedReadBall D eps a c s j hdir x]
    exact h x ((norm_sub_le_iff_sq_le hr x x₀).mpr hx)
  · intro h x hx
    rw [margin_normVec_eq_normalizedReadBall D eps a c s j hdir x]
    exact h x (by rw [hrep]; exact (norm_sub_le_iff_sq_le hr x x₀).mp hx)

/-- **Exact Biased Pre-Norm Ball `ClosedGreedyCell` Certification (`↔`):**
for any orthonormal pair `(e₁, e₂)` in `E`, every point of `B(x₀, r)` maps into
`ClosedGreedyCell a c s` **if and only if** every rival's 1D slice envelope is `≥ 0`. -/
theorem biased_prenorm_ball_closedGreedyCell_iff {K : Type*} {D eps r : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hr : 0 ≤ r)
    {e₁ e₂ : E} (he₁ : ‖e₁‖ = 1) (he₂ : ‖e₂‖ = 1) (h12 : inner ℝ e₁ e₂ = 0)
    (a : K → E) (c : K → ℝ) (s : K) (x₀ : E) :
    (∀ x : E, ‖x - x₀‖ ≤ r → normVec D eps x ∈ ClosedGreedyCell a c s) ↔
      (∀ j : K, ∀ t : ℝ, (t - inner ℝ (pairDir a s j e₁) x₀) ^ 2 ≤ r ^ 2 →
        0 ≤ pairMarginEnvelope D eps a c s j r x₀ (pairDir a s j e₁) t) := by
  constructor
  · intro h j
    have he := pairDir_norm a s j he₁
    obtain ⟨u, hu, heu⟩ := exists_unit_orth_of_orthonormal_pair he₁ he₂ h12 he
    exact (biased_prenorm_ball_margin_ge_iff hD heps hr a c s j 0 x₀ (pairDir a s j e₁) u
      he (pairDir_smul a s j e₁) hu heu).mp fun x hx => sub_nonneg.mpr (h x hx j)
  · intro h x hx j
    have he := pairDir_norm a s j he₁
    obtain ⟨u, hu, heu⟩ := exists_unit_orth_of_orthonormal_pair he₁ he₂ h12 he
    have hm := (biased_prenorm_ball_margin_ge_iff hD heps hr a c s j 0 x₀ (pairDir a s j e₁) u
      he (pairDir_smul a s j e₁) hu heu).mpr (h j) x hx
    unfold margin at hm
    linarith

/-- **Exact Biased Pre-Norm Ball `StrictGreedyCell` Certification (`↔`):**
for any orthonormal pair `(e₁, e₂)` in `E`, every point of `B(x₀, r)` maps into
`StrictGreedyCell a c s` **if and only if** every distinct rival's 1D slice envelope is `> 0`. -/
theorem biased_prenorm_ball_strictGreedyCell_iff {K : Type*} {D eps r : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hr : 0 ≤ r)
    {e₁ e₂ : E} (he₁ : ‖e₁‖ = 1) (he₂ : ‖e₂‖ = 1) (h12 : inner ℝ e₁ e₂ = 0)
    (a : K → E) (c : K → ℝ) (s : K) (x₀ : E) :
    (∀ x : E, ‖x - x₀‖ ≤ r → normVec D eps x ∈ StrictGreedyCell a c s) ↔
      (∀ j : K, j ≠ s → ∀ t : ℝ, (t - inner ℝ (pairDir a s j e₁) x₀) ^ 2 ≤ r ^ 2 →
        0 < pairMarginEnvelope D eps a c s j r x₀ (pairDir a s j e₁) t) := by
  constructor
  · intro h j hjs
    have he := pairDir_norm a s j he₁
    obtain ⟨u, hu, heu⟩ := exists_unit_orth_of_orthonormal_pair he₁ he₂ h12 he
    exact (biased_prenorm_ball_margin_gt_iff hD heps hr a c s j 0 x₀ (pairDir a s j e₁) u
      he (pairDir_smul a s j e₁) hu heu).mp fun x hx => sub_pos.mpr (h x hx j hjs)
  · intro h x hx j hjs
    have he := pairDir_norm a s j he₁
    obtain ⟨u, hu, heu⟩ := exists_unit_orth_of_orthonormal_pair he₁ he₂ h12 he
    have hm := (biased_prenorm_ball_margin_gt_iff hD heps hr a c s j 0 x₀ (pairDir a s j e₁) u
      he (pairDir_smul a s j e₁) hu heu).mpr (h j hjs) x hx
    unfold margin at hm
    linarith

/-- **Exact Biased Pre-Norm Ball `TieBrokenGreedyCell` Certification (`↔`):**
upgrades lowest-index tie-broken greedy cell certification from bias-free cones to arbitrary
biased Pre-Norm readouts on any Euclidean ball `‖x - x₀‖ ≤ r` (dimension `≥ 2`), with zero
relaxation gap. -/
theorem biased_prenorm_ball_tieBrokenGreedyCell_iff {K : Type*} [LinearOrder K] {D eps r : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hr : 0 ≤ r)
    {e₁ e₂ : E} (he₁ : ‖e₁‖ = 1) (he₂ : ‖e₂‖ = 1) (h12 : inner ℝ e₁ e₂ = 0)
    (a : K → E) (c : K → ℝ) (s : K) (x₀ : E) :
    (∀ x : E, ‖x - x₀‖ ≤ r → normVec D eps x ∈ TieBrokenGreedyCell a c s) ↔
      (∀ j : K, ∀ t : ℝ, (t - inner ℝ (pairDir a s j e₁) x₀) ^ 2 ≤ r ^ 2 →
        PairMarginRule s j (pairMarginEnvelope D eps a c s j r x₀ (pairDir a s j e₁) t)) := by
  constructor
  · intro h j
    have he := pairDir_norm a s j he₁
    obtain ⟨u, hu, heu⟩ := exists_unit_orth_of_orthonormal_pair he₁ he₂ h12 he
    unfold PairMarginRule
    split_ifs with hlt
    · exact (biased_prenorm_ball_margin_gt_iff hD heps hr a c s j 0 x₀ (pairDir a s j e₁) u
        he (pairDir_smul a s j e₁) hu heu).mp fun x hx =>
        sub_pos.mpr ((h x hx).2 j hlt)
    · exact (biased_prenorm_ball_margin_ge_iff hD heps hr a c s j 0 x₀ (pairDir a s j e₁) u
        he (pairDir_smul a s j e₁) hu heu).mp fun x hx =>
        sub_nonneg.mpr ((h x hx).1 j)
  · intro h x hx
    rw [mem_tieBrokenGreedyCell_iff_pairMarginRule]
    intro j
    have he := pairDir_norm a s j he₁
    obtain ⟨u, hu, heu⟩ := exists_unit_orth_of_orthonormal_pair he₁ he₂ h12 he
    have hj := h j
    unfold PairMarginRule at hj ⊢
    split_ifs with hlt
    · exact (biased_prenorm_ball_margin_gt_iff hD heps hr a c s j 0 x₀ (pairDir a s j e₁) u
        he (pairDir_smul a s j e₁) hu heu).mpr (by simpa [hlt] using hj) x hx
    · exact (biased_prenorm_ball_margin_ge_iff hD heps hr a c s j 0 x₀ (pairDir a s j e₁) u
        he (pairDir_smul a s j e₁) hu heu).mpr (by simpa [hlt] using hj) x hx

/-! ### Upgrade of `EditGauge.last_mlp_regional_warranty` to Arbitrary Biased Pre-Norm Readouts -/

section BiasedEditGauge

/-- Standard basis vector `e₀` in `EuclideanSpace ℝ (Fin m)` when `2 ≤ m`. -/
def stdBasis0 {m : ℕ} (hm : 2 ≤ m) : EuclideanSpace ℝ (Fin m) :=
  EuclideanSpace.single ⟨0, by omega⟩ (1 : ℝ)

/-- Standard basis vector `e₁` in `EuclideanSpace ℝ (Fin m)` when `2 ≤ m`. -/
def stdBasis1 {m : ℕ} (hm : 2 ≤ m) : EuclideanSpace ℝ (Fin m) :=
  EuclideanSpace.single ⟨1, by omega⟩ (1 : ℝ)

private lemma stdBasis0_norm {m : ℕ} (hm : 2 ≤ m) : ‖stdBasis0 hm‖ = 1 := by
  simp [stdBasis0]

private lemma stdBasis1_norm {m : ℕ} (hm : 2 ≤ m) : ‖stdBasis1 hm‖ = 1 := by
  simp [stdBasis1]

private lemma stdBasis01_inner {m : ℕ} (hm : 2 ≤ m) :
    inner ℝ (stdBasis0 hm) (stdBasis1 hm) = 0 := by
  simp [stdBasis0, stdBasis1, EuclideanSpace.inner_single_left]

private lemma toLp_norm_sq_eq_sum {m : ℕ} (v : Fin m → ℝ) :
    ‖WithLp.toLp 2 v‖ ^ 2 = ∑ i : Fin m, (v i) ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq]
  refine Finset.sum_congr rfl fun i _ => ?_
  change ‖v i‖ ^ 2 = (v i) ^ 2
  rw [Real.norm_eq_abs, sq_abs]

/-- **Exact Biased `EditGauge` Ball `Prefix` Characterization (`↔`):**
upgrades the bias-free RMSNorm decision contract (`EditGauge.last_mlp_regional_warranty`, where
`bias = 0` lets `(rmsScale eps r)⁻¹` cancel out) to **arbitrary biased Pre-Norm readouts**
`biasedRmsLogit Uₑ γ bias eps (r₀ + δ) b`: token `t` remains the exact `ComponentChoiceFold.Prefix`
lowest-index winner across every residual perturbation `δ` with `∑ i, (δ i)^2 ≤ ρ^2` **if and
only if** the 1D `NormalizedReadSlice.envelope` satisfies `PairMarginRule t b` for every eligible
rival `b < n`. -/
theorem biased_rms_ball_prefix_iff {m : ℕ} (hm : 2 ≤ m)
    (Uₑ : ℕ → Fin m → ℝ) (γ : Fin m → ℝ) (bias : ℕ → ℝ)
    {eps ρ : ℝ} (heps : 0 < eps) (hρ : 0 ≤ ρ)
    (eligible : ℕ → Prop) (n t : ℕ) (ht : t < n) (het : eligible t)
    (r₀ : Fin m → ℝ) :
    (∀ δ : Fin m → ℝ, ∑ i : Fin m, (δ i) ^ 2 ≤ ρ ^ 2 →
      ComponentChoiceFold.Prefix
        (fun b => -biasedRmsLogit Uₑ γ bias eps (r₀ + δ) b) eligible n (some t)) ↔
    (∀ b < n, eligible b →
      ∀ s : ℝ,
        (s - inner ℝ (pairDir (foldedRead Uₑ γ) t b (stdBasis0 hm)) (WithLp.toLp 2 r₀)) ^ 2 ≤ ρ ^ 2 →
        PairMarginRule t b
          (pairMarginEnvelope (m : ℝ) eps (foldedRead Uₑ γ) bias t b ρ
            (WithLp.toLp 2 r₀) (pairDir (foldedRead Uₑ γ) t b (stdBasis0 hm)) s)) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (show 0 < m by omega)
  have he₀ := stdBasis0_norm hm
  have he₁ := stdBasis1_norm hm
  have h01 := stdBasis01_inner hm
  let x₀ : EuclideanSpace ℝ (Fin m) := WithLp.toLp 2 r₀
  let a := foldedRead Uₑ γ
  constructor
  · intro h b hbn heb
    have he := pairDir_norm a t b he₀
    obtain ⟨u, hu, heu⟩ := exists_unit_orth_of_orthonormal_pair he₀ he₁ h01 he
    unfold PairMarginRule
    split_ifs with hbt
    · refine (biased_prenorm_ball_margin_gt_iff hm_pos heps hρ a bias t b 0 x₀
        (pairDir a t b (stdBasis0 hm)) u he (pairDir_smul a t b (stdBasis0 hm)) hu heu).mp ?_
      intro x hx
      let δ : Fin m → ℝ := fun i => x i - r₀ i
      have hδ : ∑ i : Fin m, (δ i) ^ 2 ≤ ρ ^ 2 := by
        have hsq : ‖x - x₀‖ ^ 2 ≤ ρ ^ 2 := (norm_sub_le_iff_sq_le hρ x x₀).mp hx
        have hxeq : x - x₀ = WithLp.toLp 2 δ := by
          ext i; rfl
        rwa [hxeq, toLp_norm_sq_eq_sum] at hsq
      have hpref := (ComponentChoiceFold.prefix_some_iff _ eligible n t).mp (h δ hδ)
      have hlt := hpref.2.2.1 b hbn heb hbt
      have hadd : WithLp.toLp 2 (r₀ + δ) = x := by
        ext i; simp [δ]
      have hlt' : biasedRmsLogit Uₑ γ bias eps (r₀ + δ) b <
          biasedRmsLogit Uₑ γ bias eps (r₀ + δ) t := by linarith
      rw [biasedRmsLogit_eq_logit_normVec, biasedRmsLogit_eq_logit_normVec, hadd] at hlt'
      unfold margin
      linarith
    · refine (biased_prenorm_ball_margin_ge_iff hm_pos heps hρ a bias t b 0 x₀
        (pairDir a t b (stdBasis0 hm)) u he (pairDir_smul a t b (stdBasis0 hm)) hu heu).mp ?_
      intro x hx
      let δ : Fin m → ℝ := fun i => x i - r₀ i
      have hδ : ∑ i : Fin m, (δ i) ^ 2 ≤ ρ ^ 2 := by
        have hsq : ‖x - x₀‖ ^ 2 ≤ ρ ^ 2 := (norm_sub_le_iff_sq_le hρ x x₀).mp hx
        have hxeq : x - x₀ = WithLp.toLp 2 δ := by
          ext i; rfl
        rwa [hxeq, toLp_norm_sq_eq_sum] at hsq
      have hpref := (ComponentChoiceFold.prefix_some_iff _ eligible n t).mp (h δ hδ)
      have hle := hpref.2.2.2 b hbn heb (le_of_not_gt hbt)
      have hadd : WithLp.toLp 2 (r₀ + δ) = x := by
        ext i; simp [δ]
      have hle' : biasedRmsLogit Uₑ γ bias eps (r₀ + δ) b ≤
          biasedRmsLogit Uₑ γ bias eps (r₀ + δ) t := by linarith
      rw [biasedRmsLogit_eq_logit_normVec, biasedRmsLogit_eq_logit_normVec, hadd] at hle'
      unfold margin
      linarith
  · intro h δ hδ
    rw [ComponentChoiceFold.prefix_some_iff]
    let x : EuclideanSpace ℝ (Fin m) := WithLp.toLp 2 (r₀ + δ)
    have hx : ‖x - x₀‖ ≤ ρ := by
      refine (norm_sub_le_iff_sq_le hρ x x₀).mpr ?_
      have hsub : x - x₀ = WithLp.toLp 2 δ := by
        ext i; change r₀ i + δ i - r₀ i = δ i; ring
      rw [hsub, toLp_norm_sq_eq_sum]
      exact hδ
    refine ⟨ht, het, fun b hbn heb hbt => ?_, fun b hbn heb htb => ?_⟩
    · have he := pairDir_norm a t b he₀
      obtain ⟨u, hu, heu⟩ := exists_unit_orth_of_orthonormal_pair he₀ he₁ h01 he
      have hb_env : ∀ s : ℝ, (s - inner ℝ (pairDir a t b (stdBasis0 hm)) x₀) ^ 2 ≤ ρ ^ 2 →
          0 < pairMarginEnvelope (m : ℝ) eps a bias t b ρ x₀ (pairDir a t b (stdBasis0 hm)) s := by
        intro s hs
        have h1 := h b hbn heb s hs
        unfold PairMarginRule at h1
        rwa [if_pos hbt] at h1
      have hm_gt := (biased_prenorm_ball_margin_gt_iff hm_pos heps hρ a bias t b 0 x₀
        (pairDir a t b (stdBasis0 hm)) u he (pairDir_smul a t b (stdBasis0 hm)) hu heu).mpr hb_env x hx
      rw [biasedRmsLogit_eq_logit_normVec, biasedRmsLogit_eq_logit_normVec]
      change -(logit a bias t (normVec (m : ℝ) eps x)) < -(logit a bias b (normVec (m : ℝ) eps x))
      unfold margin at hm_gt
      linarith
    · have he := pairDir_norm a t b he₀
      obtain ⟨u, hu, heu⟩ := exists_unit_orth_of_orthonormal_pair he₀ he₁ h01 he
      have hb_env : ∀ s : ℝ, (s - inner ℝ (pairDir a t b (stdBasis0 hm)) x₀) ^ 2 ≤ ρ ^ 2 →
          0 ≤ pairMarginEnvelope (m : ℝ) eps a bias t b ρ x₀ (pairDir a t b (stdBasis0 hm)) s := by
        intro s hs
        have h1 := h b hbn heb s hs
        unfold PairMarginRule at h1
        rwa [if_neg (not_lt.mpr htb)] at h1
      have hm_ge := (biased_prenorm_ball_margin_ge_iff hm_pos heps hρ a bias t b 0 x₀
        (pairDir a t b (stdBasis0 hm)) u he (pairDir_smul a t b (stdBasis0 hm)) hu heu).mpr hb_env x hx
      rw [biasedRmsLogit_eq_logit_normVec, biasedRmsLogit_eq_logit_normVec]
      change -(logit a bias t (normVec (m : ℝ) eps x)) ≤ -(logit a bias b (normVec (m : ℝ) eps x))
      unfold margin at hm_ge
      linarith

/-- **Biased Last-MLP Regional Warranty (arbitrary biased RMSNorm + unembedding):**
upgrades `EditGauge.last_mlp_regional_warranty` from bias-free (`bias = 0`) to arbitrary biased
Pre-Norm readouts: if the edit `ΔW` writes `a ᵥ* ΔW` of squared Euclidean norm `≤ ρ²` across
an activation region `region`, and every eligible rival's 1D `NormalizedReadSlice.envelope`
satisfies `PairMarginRule t b`, then `t` stays the exact `ComponentChoiceFold.Prefix` winner at
every activation `a ∈ region`. -/
theorem biased_last_mlp_regional_warranty {m h : ℕ} (hm : 2 ≤ m)
    (Uₑ : ℕ → Fin m → ℝ) (γ : Fin m → ℝ) (bias : ℕ → ℝ)
    {eps ρ : ℝ} (heps : 0 < eps) (hρ : 0 ≤ ρ)
    (ΔW : Matrix (Fin h) (Fin m) ℝ) (region : Set (Fin h → ℝ))
    (eligible : ℕ → Prop) (n t : ℕ) (ht : t < n) (het : eligible t)
    (hwrite : ∀ a ∈ region, ∑ i : Fin m, ((Matrix.vecMul a ΔW) i) ^ 2 ≤ ρ ^ 2)
    (r₀ : Fin m → ℝ)
    (henv : ∀ b < n, eligible b →
      ∀ s : ℝ,
        (s - inner ℝ (pairDir (foldedRead Uₑ γ) t b (stdBasis0 hm)) (WithLp.toLp 2 r₀)) ^ 2 ≤ ρ ^ 2 →
        PairMarginRule t b
          (pairMarginEnvelope (m : ℝ) eps (foldedRead Uₑ γ) bias t b ρ
            (WithLp.toLp 2 r₀) (pairDir (foldedRead Uₑ γ) t b (stdBasis0 hm)) s))
    (a : Fin h → ℝ) (ha : a ∈ region) :
    ComponentChoiceFold.Prefix
      (fun b => -biasedRmsLogit Uₑ γ bias eps (r₀ + Matrix.vecMul a ΔW) b) eligible n (some t) :=
  (biased_rms_ball_prefix_iff hm Uₑ γ bias heps hρ eligible n t ht het r₀).mpr henv
    (Matrix.vecMul a ΔW) (hwrite a ha)

end BiasedEditGauge

end BiasedBallCertification

/-! ## Section 3: Universal Dominance & Strict Radial Separation Over `funnel_ball_margin_screen` -/

section RadialDominance

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Universal Dominance of `NormalizedReadSlice.envelope` Over `funnel_ball_margin_screen`:**
for **every** real inner-product space `E` (including 1D, with no orthogonal-partner hypothesis),
**every** biased Pre-Norm readout `(a, c)`, **every** ball `B(x₀, r)` (`r ≥ 0`), and **every**
slice coordinate `t` with `(t - μ)² ≤ r²`, the exact 1D slice envelope dominates the isotropic
two-point Lipschitz funnel screen:
`M_{s,j}(ν(x₀)) - ‖a_s - a_j‖ · r / σ_min(‖x₀‖, r) ≤ envelope(t)`.

Proof: realize the 2D slice `(μ, β)` and its attaining point `(t, minimizingNorm β (radius r μ t) t)`
inside `EuclideanSpace ℝ (Fin 2)` and apply `funnel_ball_margin_screen` directly to that exact
attaining vector! -/
theorem funnel_ball_margin_screen_le_envelope {K : Type*} {D eps r : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hr : 0 ≤ r)
    (a : K → E) (c : K → ℝ) (s j : K) (x₀ e : E)
    (he : ‖e‖ = 1) (hdir : a s - a j = ‖a s - a j‖ • e)
    (t : ℝ) (ht : (t - inner ℝ e x₀) ^ 2 ≤ r ^ 2) :
    margin a c s j (normVec D eps x₀) -
      ‖a s - a j‖ * r / sigmaMin D eps ‖x₀‖ r ≤
    pairMarginEnvelope D eps a c s j r x₀ e t := by
  let μ : ℝ := inner ℝ e x₀
  let v : E := x₀ - μ • e
  let β : ℝ := ‖v‖
  let A : ℝ := ‖a s - a j‖
  let b : ℝ := c s - c j
  have hv_orth : inner ℝ e v = 0 := (NormalizedReadBall.chart e x₀ he).1
  have hrep : μ • e + v = x₀ := (NormalizedReadBall.chart e x₀ he).2
  have hx0_sq : ‖x₀‖ ^ 2 = μ ^ 2 + β ^ 2 := by
    rw [← hrep]
    exact NormalizedReadSlice.orthogonal_sq e v μ he hv_orth
  let sMin : ℝ := NormalizedReadSlice.minimizingNorm β (NormalizedReadSlice.radius r μ t) t
  have hadm : NormalizedReadSlice.admitted r μ β t sMin :=
    NormalizedReadSlice.minimizing_admitted r μ β t (norm_nonneg _) ht
  let e₂ : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 0 (1 : ℝ)
  let u₂ : EuclideanSpace ℝ (Fin 2) := EuclideanSpace.single 1 (1 : ℝ)
  have he₂ : ‖e₂‖ = 1 := by simp [e₂]
  have hu₂ : ‖u₂‖ = 1 := by simp [u₂]
  have he₂u₂ : inner ℝ e₂ u₂ = 0 := by
    simp [e₂, u₂, EuclideanSpace.inner_single_left]
  let y₀ : EuclideanSpace ℝ (Fin 2) := μ • e₂ + β • u₂
  let yₜ : EuclideanSpace ℝ (Fin 2) := t • e₂ + sMin • u₂
  have hy0_norm_sq : ‖y₀‖ ^ 2 = ‖x₀‖ ^ 2 := by
    have horth : inner ℝ e₂ (β • u₂) = 0 := by rw [real_inner_smul_right, he₂u₂, mul_zero]
    rw [NormalizedReadSlice.orthogonal_sq e₂ (β • u₂) μ he₂ horth, norm_smul, Real.norm_eq_abs,
      abs_of_nonneg (norm_nonneg _), hu₂, mul_one, hx0_sq]
  have hy0_norm : ‖y₀‖ = ‖x₀‖ := by
    nlinarith [norm_nonneg y₀, norm_nonneg x₀, sq_nonneg (‖y₀‖ - ‖x₀‖)]
  have hdist : ‖yₜ - y₀‖ ≤ r := by
    have hdiff : yₜ - y₀ = (t - μ) • e₂ + (sMin - β) • u₂ := by
      dsimp [yₜ, y₀]; rw [sub_smul, sub_smul]; abel
    have horth : inner ℝ e₂ ((sMin - β) • u₂) = 0 := by
      rw [real_inner_smul_right, he₂u₂, mul_zero]
    have hsq : ‖yₜ - y₀‖ ^ 2 ≤ r ^ 2 := by
      rw [hdiff, NormalizedReadSlice.orthogonal_sq e₂ ((sMin - β) • u₂) (t - μ) he₂ horth,
        norm_smul, Real.norm_eq_abs, hu₂, mul_one, sq_abs]
      exact hadm.2
    exact (norm_sub_le_iff_sq_le hr yₜ y₀).mpr hsq
  let a₂ : Bool → EuclideanSpace ℝ (Fin 2) := fun k => if k then A • e₂ else 0
  let c₂ : Bool → ℝ := fun k => if k then b else 0
  have ha₂_norm : ‖a₂ true - a₂ false‖ = A := by
    have hdiff : a₂ true - a₂ false = A • e₂ := by simp [a₂]
    rw [hdiff, norm_smul, Real.norm_eq_abs, abs_of_nonneg (norm_nonneg (a s - a j)), he₂, mul_one]
  have hscreen := funnel_ball_margin_screen hD heps a₂ c₂ true false hdist
  have hm0 : margin a₂ c₂ true false (normVec D eps y₀) = margin a c s j (normVec D eps x₀) := by
    rw [margin_normVec_eq_normalizedReadBall D eps a c s j hdir x₀]
    have hdir₂ : a₂ true - a₂ false = ‖a₂ true - a₂ false‖ • e₂ := by
      rw [ha₂_norm]; simp [a₂]
    rw [margin_normVec_eq_normalizedReadBall D eps a₂ c₂ true false hdir₂ y₀, ha₂_norm]
    have hinner_y0 : inner ℝ e₂ y₀ = μ := by
      dsimp [y₀]
      rw [inner_add_right, real_inner_smul_right, real_inner_smul_right,
        real_inner_self_eq_norm_sq, he₂, he₂u₂]
      ring
    have hc2 : c₂ true - c₂ false = b := by simp [c₂]
    unfold NormalizedReadBall.read
    rw [hc2, hinner_y0, hy0_norm_sq]
  have hmt : margin a₂ c₂ true false (normVec D eps yₜ) =
      pairMarginEnvelope D eps a c s j r x₀ e t := by
    have hdir₂ : a₂ true - a₂ false = ‖a₂ true - a₂ false‖ • e₂ := by
      rw [ha₂_norm]; simp [a₂]
    rw [margin_normVec_eq_normalizedReadBall D eps a₂ c₂ true false hdir₂ yₜ, ha₂_norm]
    have hc2 : c₂ true - c₂ false = b := by simp [c₂]
    rw [hc2]
    have horth : inner ℝ e₂ (sMin • u₂) = 0 := by rw [real_inner_smul_right, he₂u₂, mul_zero]
    have hnorm_s : ‖sMin • u₂‖ = sMin := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hadm.1, hu₂, mul_one]
    have hchart := NormalizedReadBall.read_chart D eps A b t e₂ (sMin • u₂) he₂ horth
    rw [hnorm_s] at hchart
    exact hchart
  rw [hm0, hmt, ha₂_norm, hy0_norm] at hscreen
  exact hscreen

/-- Every threshold certified by `funnel_ball_margin_screen` is automatically certified by
`NormalizedReadSlice.envelope`. -/
theorem funnel_screen_certifies_implies_envelope_certifies {K : Type*} {D eps r m : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hr : 0 ≤ r)
    (a : K → E) (c : K → ℝ) (s j : K) (x₀ e : E)
    (he : ‖e‖ = 1) (hdir : a s - a j = ‖a s - a j‖ • e)
    (hfunnel : m < margin a c s j (normVec D eps x₀) -
      ‖a s - a j‖ * r / sigmaMin D eps ‖x₀‖ r)
    (t : ℝ) (ht : (t - inner ℝ e x₀) ^ 2 ≤ r ^ 2) :
    m < pairMarginEnvelope D eps a c s j r x₀ e t :=
  lt_of_lt_of_le hfunnel (funnel_ball_margin_screen_le_envelope hD heps hr a c s j x₀ e he hdir t ht)

/-! ### Explicit Concrete Radial Ball Witness Family (Strict Separation Over `funnel_ball_margin_screen`) -/

/-- Exact evaluation of `funnel_ball_margin_screen` on the radial ball
`(D = 1, ε = 1, A = 1, x₀ = 2 • e, r = 3/2)` with bias `b`: it equals `b - 1 / √5`. -/
theorem radial_ball_funnel_screen_eq (e : E) (he : ‖e‖ = 1) (b : ℝ) :
    margin (fun k : Bool => if k then e else 0) (fun k : Bool => if k then b else 0)
        true false (normVec 1 1 ((2 : ℝ) • e)) -
      ‖e - 0‖ * (3 / 2 : ℝ) / sigmaMin 1 1 ‖(2 : ℝ) • e‖ (3 / 2) =
    b - 1 / Real.sqrt 5 := by
  have hnorm2 : ‖(2 : ℝ) • e‖ = 2 := by
    rw [norm_smul, Real.norm_eq_abs, he, mul_one]; norm_num
  have hscale : normScale 1 1 ((2 : ℝ) • e) = Real.sqrt 5 := by
    unfold normScale; rw [hnorm2]; norm_num
  have hsig : sigmaMin 1 1 ‖(2 : ℝ) • e‖ (3 / 2) = Real.sqrt 5 / 2 := by
    unfold sigmaMin
    rw [hnorm2, show max ((2 : ℝ) - 3 / 2) 0 = 1 / 2 by norm_num,
      show (1 : ℝ) + (1 / 2) ^ 2 / 1 = 5 / 4 by norm_num,
      Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 5),
      show Real.sqrt 4 = 2 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
  have hm : margin (fun k : Bool => if k then e else 0) (fun k : Bool => if k then b else 0)
      true false (normVec 1 1 ((2 : ℝ) • e)) = b + 2 / Real.sqrt 5 := by
    unfold margin logit normVec
    simp only [ite_true, Bool.false_eq_true, ite_false, inner_zero_left, zero_add, sub_zero]
    rw [hscale, real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq, he]
    ring
  rw [hm, hsig, sub_zero, he]
  have hsq5 : Real.sqrt 5 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 5)).ne'
  field_simp [hsq5]
  ring

/-- **Strict radial witness (funnel failure):** on `(D = 1, ε = 1, A = 1, x₀ = 2 • e, r = 3/2)`
with any bias `b < 1 / √5` (including `b = 0`, `b = -1/4`, and `b = 1/4`),
`funnel_ball_margin_screen` is **strictly negative** and fails to certify winner preservation. -/
theorem radial_ball_funnel_screen_neg (e : E) (he : ‖e‖ = 1) (b : ℝ)
    (hb : b < 1 / Real.sqrt 5) :
    margin (fun k : Bool => if k then e else 0) (fun k : Bool => if k then b else 0)
        true false (normVec 1 1 ((2 : ℝ) • e)) -
      ‖e - 0‖ * (3 / 2 : ℝ) / sigmaMin 1 1 ‖(2 : ℝ) • e‖ (3 / 2) < 0 := by
  rw [radial_ball_funnel_screen_eq e he b]
  linarith

/-- **Exact radial slice lower bound:** on `(D = 1, ε = 1, A = 1, μ = 2, β = 0, r = 3/2)`,
for every `t` with `(t - 2)² ≤ (3/2)²`, the exact 1D envelope satisfies
`b + 1 / √5 ≤ NormalizedReadSlice.envelope 1 1 1 b (3/2) 2 0 t` (attained at `t = 1/2`),
exceeding `funnel_ball_margin_screen = b - 1 / √5` by the strict gap `2 / √5 > 0.894`. -/
theorem radial_ball_envelope_lower_bound (b t : ℝ) (ht : (t - 2) ^ 2 ≤ (3 / 2 : ℝ) ^ 2) :
    b + 1 / Real.sqrt 5 ≤ NormalizedReadSlice.envelope 1 1 1 b (3 / 2) 2 0 t := by
  have ht_ge : (1 / 2 : ℝ) ≤ t := by nlinarith [sq_nonneg (t - 1 / 2)]
  have ht_nonneg : (0 : ℝ) ≤ t := by linarith
  have hrad_sq : (NormalizedReadSlice.radius (3 / 2) 2 t) ^ 2 = (3 / 2 : ℝ) ^ 2 - (t - 2) ^ 2 :=
    NormalizedReadSlice.radius_sq (3 / 2) 2 t ht
  have hden_eq : (1 : ℝ) + (t ^ 2 + (NormalizedReadSlice.radius (3 / 2) 2 t) ^ 2) / 1 =
      4 * t - 3 / 4 := by
    rw [hrad_sq]; ring
  have hden_pos : (0 : ℝ) < 4 * t - 3 / 4 := by linarith
  have hsqrt_pos : (0 : ℝ) < Real.sqrt (4 * t - 3 / 4) := Real.sqrt_pos.mpr hden_pos
  have hsq5_pos : (0 : ℝ) < Real.sqrt 5 := Real.sqrt_pos.mpr (by norm_num)
  have hpoly : 4 * t - 3 / 4 ≤ 5 * t ^ 2 := by
    have hfac : 20 * t ^ 2 - 16 * t + 3 = (2 * t - 1) * (10 * t - 3) := by ring
    nlinarith [mul_nonneg (show 0 ≤ 2 * t - 1 by linarith) (show 0 ≤ 10 * t - 3 by linarith)]
  have hratio : 1 / Real.sqrt 5 ≤ t / Real.sqrt (4 * t - 3 / 4) := by
    rw [div_le_div_iff₀ hsq5_pos hsqrt_pos, one_mul]
    have hsq_le : (Real.sqrt (4 * t - 3 / 4)) ^ 2 ≤ (t * Real.sqrt 5) ^ 2 := by
      rw [Real.sq_sqrt hden_pos.le, mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 5)]
      linarith
    nlinarith [hsqrt_pos, mul_nonneg ht_nonneg hsq5_pos.le,
      sq_nonneg (t * Real.sqrt 5 - Real.sqrt (4 * t - 3 / 4))]
  unfold NormalizedReadSlice.envelope NormalizedReadSlice.score
    NormalizedReadSlice.minimizingNorm NormalizedReadSlice.upper
  rw [if_pos ht_nonneg, zero_add, one_mul, hden_eq]
  linarith

/-- **Strict radial witness (envelope certification):** on `(D = 1, ε = 1, A = 1, μ = 2, β = 0, r = 3/2)`,
for every bias `b > -1 / √5`, `NormalizedReadSlice.envelope` is **strictly positive** across the
entire slice `(t - 2)² ≤ (3/2)²`. -/
theorem radial_ball_envelope_pos (b t : ℝ) (hb : -(1 / Real.sqrt 5) < b)
    (ht : (t - 2) ^ 2 ≤ (3 / 2 : ℝ) ^ 2) :
    0 < NormalizedReadSlice.envelope 1 1 1 b (3 / 2) 2 0 t :=
  lt_of_lt_of_le (by linarith) (radial_ball_envelope_lower_bound b t ht)

/-- **Strict radial witness (ball-wide exact preservation):** for every `e : E` with `‖e‖ = 1`
and every bias `b > -1 / √5`, every vector `x` in the radial ball `‖x - 2 • e‖ ≤ 3/2` maps
strictly into `StrictGreedyCell`, even in the range `b ∈ (-1/√5, 1/√5)` where
`funnel_ball_margin_screen < 0` fails! -/
theorem radial_ball_strict_winner_preserved (e : E) (he : ‖e‖ = 1) (b : ℝ)
    (hb : -(1 / Real.sqrt 5) < b) (x : E) (hx : ‖x - (2 : ℝ) • e‖ ≤ 3 / 2) :
    normVec 1 1 x ∈
      StrictGreedyCell (fun k : Bool => if k then e else 0) (fun k : Bool => if k then b else 0)
        true := by
  intro j hjs
  cases j with
  | true => exact absurd rfl hjs
  | false =>
    let t := inner ℝ e x
    let w := x - t • e
    obtain ⟨hw, hrep⟩ := NormalizedReadBall.chart e x he
    have hball : ‖(t - 2) • e + (w - 0)‖ ^ 2 ≤ (3 / 2 : ℝ) ^ 2 := by
      have hsub : (t - 2) • e + (w - 0) = x - (2 : ℝ) • e := by
        rw [sub_zero, sub_smul, ← add_sub_right_comm, hrep]
      rw [hsub]
      exact (norm_sub_le_iff_sq_le (by norm_num) x ((2 : ℝ) • e)).mp hx
    have ha := NormalizedReadSlice.source_admitted e 0 w t 2 (3 / 2) he (inner_zero_right e) hw hball
    have hlo := NormalizedReadSlice.complete_lower 1 1 1 b (3 / 2) 2 ‖(0 : E)‖ t ‖w‖
      one_pos one_pos zero_le_one ha
    have ht_bd := (NormalizedReadSlice.slice_bounds (3 / 2) 2 ‖(0 : E)‖ t ‖w‖ ha).1
    rw [norm_zero] at hlo
    have hpos : 0 < NormalizedReadSlice.score 1 1 1 b t ‖w‖ :=
      lt_of_lt_of_le (radial_ball_envelope_pos b t hb ht_bd) hlo
    have hread : margin (fun k : Bool => if k then e else 0)
        (fun k : Bool => if k then b else 0) true false (normVec 1 1 x) =
        NormalizedReadSlice.score 1 1 1 b t ‖w‖ := by
      have hdir : (if true then e else 0) - (if false then e else 0) =
          ‖(if true then e else 0) - (if false then e else 0)‖ • e := by simp [he]
      rw [margin_normVec_eq_normalizedReadBall 1 1
        (fun k : Bool => if k then e else 0) (fun k : Bool => if k then b else 0)
        true false hdir x]
      have hnorm_e : ‖(if true then e else 0) - (if false then e else 0)‖ = 1 := by simp [he]
      have hb_eq : (if true then b else 0) - (if false then b else 0) = b := by simp
      rw [hnorm_e, hb_eq]
      conv_lhs => rw [← hrep]
      exact NormalizedReadBall.read_chart 1 1 1 b t e w he hw
    rw [← hread] at hpos
    unfold margin at hpos
    linarith

/-- Concrete non-convex biased instantiation (`b = 1/4 ∈ (0, A√D)`): `funnel_ball_margin_screen`
is strictly negative on `B(2 • e, 3/2)` and fails to certify. -/
theorem radial_ball_nonconvex_biased_funnel_fails (e : E) (he : ‖e‖ = 1) :
    margin (fun k : Bool => if k then e else 0)
        (fun k : Bool => if k then (1 / 4 : ℝ) else 0) true false (normVec 1 1 ((2 : ℝ) • e)) -
      ‖e - 0‖ * (3 / 2 : ℝ) / sigmaMin 1 1 ‖(2 : ℝ) • e‖ (3 / 2) < 0 := by
  refine radial_ball_funnel_screen_neg e he (1 / 4) ?_
  have hsq5_pos : (0 : ℝ) < Real.sqrt 5 := Real.sqrt_pos.mpr (by norm_num)
  rw [lt_div_iff₀ hsq5_pos]
  have hlt : Real.sqrt 5 < 4 := by
    rw [Real.sqrt_lt' (by norm_num : (0 : ℝ) < 4)]; norm_num
  linarith

/-- Concrete non-convex biased instantiation (`b = 1/4 ∈ (0, A√D)`): `NormalizedReadSlice.envelope`
is strictly positive across the entire slice `(t - 2)² ≤ (3/2)²`, certifying exact preservation
right inside the provably non-convex pre-norm regime (`prenorm_strict_region_convex_iff`). -/
theorem radial_ball_nonconvex_biased_envelope_certifies (t : ℝ)
    (ht : (t - 2) ^ 2 ≤ (3 / 2 : ℝ) ^ 2) :
    0 < NormalizedReadSlice.envelope 1 1 1 (1 / 4) (3 / 2) 2 0 t := by
  refine radial_ball_envelope_pos (1 / 4) t ?_ ht
  have hpos : (0 : ℝ) < 1 / Real.sqrt 5 := div_pos one_pos (Real.sqrt_pos.mpr (by norm_num))
  linarith

/-- **Planted boundary sharpness witness (`b = -1/2 < -1/√5`):** on the same radial ball
`B(2 • e, 3/2)`, the boundary point `x = (1/2) • e` satisfies `‖x - 2 • e‖ ≤ 3/2` and flips
the margin strictly negative (`-1/2 + 1/√5 < 0`), confirming the `1/√5` radial threshold is
exact and the `↔` converse is non-vacuous. -/
theorem radial_ball_boundary_flip_witness (e : E) (he : ‖e‖ = 1) :
    margin (fun k : Bool => if k then e else 0)
      (fun k : Bool => if k then (-1 / 2 : ℝ) else 0) true false
      (normVec 1 1 ((1 / 2 : ℝ) • e)) < 0 := by
  have hnorm : ‖(1 / 2 : ℝ) • e‖ = 1 / 2 := by
    rw [norm_smul, Real.norm_eq_abs, he, mul_one]; norm_num
  have hscale : normScale 1 1 ((1 / 2 : ℝ) • e) = Real.sqrt 5 / 2 := by
    unfold normScale
    rw [hnorm, show (1 : ℝ) + (1 / 2) ^ 2 / 1 = 5 / 4 by norm_num,
      Real.sqrt_div (by norm_num : (0 : ℝ) ≤ 5),
      show Real.sqrt 4 = 2 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
  have hm : margin (fun k : Bool => if k then e else 0)
      (fun k : Bool => if k then (-1 / 2 : ℝ) else 0) true false
      (normVec 1 1 ((1 / 2 : ℝ) • e)) = -1 / 2 + 1 / Real.sqrt 5 := by
    unfold margin logit normVec
    simp only [ite_true, Bool.false_eq_true, ite_false, inner_zero_left, zero_add, sub_zero]
    rw [hscale, real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq, he]
    have hsq5 : Real.sqrt 5 ≠ 0 := (Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 5)).ne'
    field_simp [hsq5]
    ring
  rw [hm]
  have hsq5_pos : (0 : ℝ) < Real.sqrt 5 := Real.sqrt_pos.mpr (by norm_num)
  have h2lt : (2 : ℝ) < Real.sqrt 5 := by
    rw [Real.lt_sqrt (by norm_num : (0 : ℝ) ≤ 2)]; norm_num
  have hdiv : 1 / Real.sqrt 5 < 1 / 2 := by
    rw [div_lt_div_iff₀ hsq5_pos (by norm_num)]; linarith
  linarith

end RadialDominance

end

end SequenceOptim.Foundations.ReadoutConvexityBiased
