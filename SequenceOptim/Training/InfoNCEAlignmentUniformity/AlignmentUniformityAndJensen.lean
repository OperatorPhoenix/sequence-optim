import Mathlib
import SequenceOptim.Foundations.NeuralCollapseGeometry
import AlgebraicInference.Foundations.LogSumExpAndMass
import SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
import SequenceOptim.Foundations.TropicalUniformBallConvergence
import SequenceOptim.Training.KLSoftmaxDuality

/-!
# InfoNCE Alignment–Uniformity Decomposition, KL/Tropical Bridges & Strict Jensen Core

Exact Euclidean and information-theoretic preliminaries for contrastive InfoNCE loss in arbitrary
real inner-product spaces `E`: alignment–uniformity decomposition, one-hot KL divergence identity,
tropical `β → +∞` sandwich/limit, derivative-free strict Jensen inequalities, and the paired
hypersphere Gram-sum bound (`∑_{i ≠ j} (⟨u_i, v_j⟩ - ⟨u_i, v_i⟩) ≥ -K²`).
-/

namespace SequenceOptim.Training.InfoNCEAlignmentUniformity

set_option autoImplicit false

open scoped BigOperators
open Finset Filter
open SequenceOptim.Foundations.NeuralCollapseGeometry
open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open SequenceOptim.Foundations.TropicalUniformBallConvergence
open SequenceOptim.Training.KLSoftmaxDuality

/-! ## Section 1: InfoNCE Alignment–Uniformity Decomposition, KL Identity & Tropical Limit -/

section AlignmentUniformity

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Per-anchor InfoNCE contrastive cross-entropy loss `-log softmax_β(⟨u_i, v_·⟩)_i`. -/
noncomputable def infoNCEAnchor {K : ℕ} (β : ℝ) (u v : Fin K → E) (i : Fin K) : ℝ :=
  -Real.log (softmax β (fun j => inner ℝ (u i) (v j)) i)

/-- Batch-averaged InfoNCE contrastive loss `(1 / K) ∑_i infoNCEAnchor β u v i`. -/
noncomputable def infoNCELoss {K : ℕ} (β : ℝ) (u v : Fin K → E) : ℝ :=
  (1 / (K : ℝ)) * ∑ i : Fin K, infoNCEAnchor β u v i

/-- Symmetric CLIP InfoNCE contrastive loss `(1 / 2) (L(u → v) + L(v → u))`. -/
noncomputable def symInfoNCELoss {K : ℕ} (β : ℝ) (u v : Fin K → E) : ℝ :=
  (1 / 2 : ℝ) * (infoNCELoss β u v + infoNCELoss β v u)

/-- Contrastive Alignment score `(1 / K) ∑_i ⟨u_i, v_i⟩` (Wang & Isola 2020). -/
noncomputable def alignment {K : ℕ} (u v : Fin K → E) : ℝ :=
  (1 / (K : ℝ)) * ∑ i : Fin K, inner ℝ (u i) (v i)

/-- Contrastive Uniformity log-partition term `(1 / K) ∑_i log (∑_j exp (β ⟨u_i, v_j⟩))`. -/
noncomputable def uniformity {K : ℕ} (β : ℝ) (u v : Fin K → E) : ℝ :=
  (1 / (K : ℝ)) * ∑ i : Fin K, Real.log (∑ j : Fin K, Real.exp (β * inner ℝ (u i) (v j)))

/-- Exact Simplex-ETF InfoNCE global lower-bound constant
`log (1 + (K - 1) * exp (-β * (K / (K - 1))))`. -/
noncomputable def infoNCEETFFloor (K : ℕ) (β : ℝ) : ℝ :=
  Real.log (1 + ((K : ℝ) - 1) * Real.exp (-β * ((K : ℝ) / ((K : ℝ) - 1))))

/-- Per-anchor InfoNCE equals `-β ⟨u_i, v_i⟩ + log ∑_j exp(β ⟨u_i, v_j⟩)`. -/
theorem infoNCEAnchor_eq {K : ℕ} (hK : 1 ≤ K) (β : ℝ) (u v : Fin K → E) (i : Fin K) :
    infoNCEAnchor β u v i =
      -β * inner ℝ (u i) (v i) + Real.log (∑ j : Fin K, Real.exp (β * inner ℝ (u i) (v j))) := by
  haveI : Nonempty (Fin K) := Fin.pos_iff_nonempty.mp (by omega)
  unfold infoNCEAnchor; rw [log_softmax]; ring

/-- Per-anchor InfoNCE rewritten in off-diagonal margin-difference form:
`log (1 + ∑_{j ≠ i} exp (β (⟨u_i, v_j⟩ - ⟨u_i, v_i⟩)))`. -/
theorem infoNCEAnchor_eq_log_one_add {K : ℕ} (hK : 1 ≤ K) (β : ℝ) (u v : Fin K → E) (i : Fin K) :
    infoNCEAnchor β u v i =
      Real.log (1 + ∑ j ∈ Finset.univ.erase i,
        Real.exp (β * (inner ℝ (u i) (v j) - inner ℝ (u i) (v i)))) := by
  rw [infoNCEAnchor_eq hK]
  have hsplit : ∑ j : Fin K, Real.exp (β * inner ℝ (u i) (v j)) =
      Real.exp (β * inner ℝ (u i) (v i)) *
        (1 + ∑ j ∈ Finset.univ.erase i,
          Real.exp (β * (inner ℝ (u i) (v j) - inner ℝ (u i) (v i)))) := by
    rw [← Finset.add_sum_erase Finset.univ (fun j => Real.exp (β * inner ℝ (u i) (v j)))
      (Finset.mem_univ i), mul_add, mul_one, Finset.mul_sum]
    congr 1; refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Real.exp_add]; congr 1; ring
  have hpos_s : 0 < 1 + ∑ j ∈ Finset.univ.erase i,
      Real.exp (β * (inner ℝ (u i) (v j) - inner ℝ (u i) (v i))) :=
    add_pos_of_pos_of_nonneg zero_lt_one (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
  rw [hsplit, Real.log_mul (Real.exp_pos _).ne' hpos_s.ne', Real.log_exp]; ring

/-- **`KLSoftmaxDuality` Bridge:** Per-anchor InfoNCE loss is literally the KL divergence from
the one-hot positive target `Pi.single i 1` to the similarity softmax distribution. -/
theorem infoNCEAnchor_eq_klDiv_oneHot {K : ℕ} (β : ℝ) (u v : Fin K → E) (i : Fin K) :
    infoNCEAnchor β u v i =
      klDiv (Pi.single i (1 : ℝ)) (softmax β (fun j => inner ℝ (u i) (v j))) := by
  unfold infoNCEAnchor klDiv
  rw [Finset.sum_eq_single i]
  · simp [Real.log_inv]
  · intro j _ hji; simp [Pi.single_eq_of_ne hji]
  · intro hi; exact absurd (Finset.mem_univ i) hi

/-- Per-anchor InfoNCE is strictly nonnegative (`≥ 0`), via `KLSoftmaxDuality.klDiv_nonneg`. -/
theorem infoNCEAnchor_nonneg {K : ℕ} (β : ℝ) (u v : Fin K → E) (i : Fin K) :
    0 ≤ infoNCEAnchor β u v i := by
  haveI : Nonempty (Fin K) := ⟨i⟩
  rw [infoNCEAnchor_eq_klDiv_oneHot]
  exact klDiv_nonneg
    ⟨fun j => by by_cases h : j = i <;> simp [h], by simp⟩
    ⟨fun j => softmax_pos β _ j, softmax_sum_one β _⟩

/-- **Exact Alignment + Uniformity Decomposition (`infoNCELoss_eq_alignment_uniformity`):**
`infoNCELoss β u v = -β * alignment u v + uniformity β u v`. -/
theorem infoNCELoss_eq_alignment_uniformity {K : ℕ} (hK : 1 ≤ K) (β : ℝ) (u v : Fin K → E) :
    infoNCELoss β u v = -β * alignment u v + uniformity β u v := by
  unfold infoNCELoss alignment uniformity
  simp_rw [infoNCEAnchor_eq hK, Finset.sum_add_distrib, ← Finset.mul_sum]; ring

/-- Alignment is symmetric: `alignment u v = alignment v u`. -/
theorem alignment_symm {K : ℕ} (u v : Fin K → E) :
    alignment u v = alignment v u := by
  unfold alignment; congr 1
  exact Finset.sum_congr rfl fun i _ => real_inner_comm (v i) (u i)

/-- **Symmetric CLIP Alignment + Uniformity Decomposition:**
`symInfoNCELoss β u v = -β * alignment u v + (1 / 2) * (uniformity β u v + uniformity β v u)`. -/
theorem symInfoNCELoss_eq_alignment_uniformity {K : ℕ} (hK : 1 ≤ K) (β : ℝ) (u v : Fin K → E) :
    symInfoNCELoss β u v =
      -β * alignment u v + (1 / 2 : ℝ) * (uniformity β u v + uniformity β v u) := by
  unfold symInfoNCELoss
  rw [infoNCELoss_eq_alignment_uniformity hK, infoNCELoss_eq_alignment_uniformity hK, alignment_symm v u]
  ring

/-- **Exact Tropical Sandwich for Per-Anchor InfoNCE (`TropicalSoftmaxTopKBridge` bridge):**
For `β > 0` and `M_i = max_j ⟨u_i, v_j⟩`,
`M_i - ⟨u_i, v_i⟩ ≤ β⁻¹ * infoNCEAnchor β u v i ≤ M_i - ⟨u_i, v_i⟩ + log K / β`. -/
theorem infoNCEAnchor_tropical_sandwich {K : ℕ} (hK : 1 ≤ K) {β : ℝ} (hβ : 0 < β)
    (u v : Fin K → E) (i : Fin K) :
    let hne : (Finset.univ : Finset (Fin K)).Nonempty :=
      Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega))
    let M := Finset.univ.sup' hne (fun j : Fin K => inner ℝ (u i) (v j))
    M - inner ℝ (u i) (v i) ≤ β⁻¹ * infoNCEAnchor β u v i ∧
      β⁻¹ * infoNCEAnchor β u v i ≤ M - inner ℝ (u i) (v i) + Real.log (K : ℝ) / β := by
  haveI : Nonempty (Fin K) := Fin.pos_iff_nonempty.mp (by omega)
  intro hne M
  have hsand := logSumExp_sandwich hβ (fun j : Fin K => inner ℝ (u i) (v j))
  have hrel : β⁻¹ * infoNCEAnchor β u v i =
      logSumExp β (fun j : Fin K => inner ℝ (u i) (v j)) - inner ℝ (u i) (v i) := by
    rw [infoNCEAnchor_eq hK]; unfold logSumExp; field_simp [hβ.ne']; ring
  rw [hrel]
  rw [show (Fintype.card (Fin K) : ℝ) = (K : ℝ) by simp] at hsand
  exact ⟨by linarith [hsand.1], by linarith [hsand.2]⟩

/-- Batch-averaged worst-margin gap `(1 / K) ∑_i (max_j ⟨u_i, v_j⟩ - ⟨u_i, v_i⟩)`. -/
noncomputable def batchMaxGap {K : ℕ} (hK : 1 ≤ K) (u v : Fin K → E) : ℝ :=
  let hne : (Finset.univ : Finset (Fin K)).Nonempty :=
    Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega))
  (1 / (K : ℝ)) * ∑ i : Fin K,
    (Finset.univ.sup' hne (fun j : Fin K => inner ℝ (u i) (v j)) - inner ℝ (u i) (v i))

/-- **Batch Tropical Sandwich for InfoNCE:**
`batchMaxGap hK u v ≤ β⁻¹ * infoNCELoss β u v ≤ batchMaxGap hK u v + log K / β`. -/
theorem infoNCELoss_tropical_sandwich {K : ℕ} (hK : 1 ≤ K) {β : ℝ} (hβ : 0 < β)
    (u v : Fin K → E) :
    batchMaxGap hK u v ≤ β⁻¹ * infoNCELoss β u v ∧
      β⁻¹ * infoNCELoss β u v ≤ batchMaxGap hK u v + Real.log (K : ℝ) / β := by
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (by omega)
  have hrew : β⁻¹ * infoNCELoss β u v = (1 / (K : ℝ)) * ∑ i : Fin K, (β⁻¹ * infoNCEAnchor β u v i) := by
    unfold infoNCELoss; rw [← Finset.mul_sum]; ring
  rw [hrew]; unfold batchMaxGap
  set hne : (Finset.univ : Finset (Fin K)).Nonempty :=
    Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega))
  constructor
  · exact mul_le_mul_of_nonneg_left
      (Finset.sum_le_sum fun i _ => (infoNCEAnchor_tropical_sandwich hK hβ u v i).1) (by positivity)
  · have hsum_le := Finset.sum_le_sum (s := Finset.univ)
      fun i _ => (infoNCEAnchor_tropical_sandwich hK hβ u v i).2
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum_le
    calc (1 / (K : ℝ)) * ∑ i : Fin K, (β⁻¹ * infoNCEAnchor β u v i)
        ≤ (1 / (K : ℝ)) * ((∑ i : Fin K, (Finset.univ.sup' hne
            (fun j : Fin K => inner ℝ (u i) (v j)) - inner ℝ (u i) (v i))) +
            (K : ℝ) * (Real.log (K : ℝ) / β)) :=
          mul_le_mul_of_nonneg_left hsum_le (by positivity)
      _ = (1 / (K : ℝ)) * (∑ i : Fin K, (Finset.univ.sup' hne
            (fun j : Fin K => inner ℝ (u i) (v j)) - inner ℝ (u i) (v i))) +
            Real.log (K : ℝ) / β := by field_simp [hKpos.ne']

/-- **Exact Tropical Zero-Temperature Limit (`β → +∞`):**
`β⁻¹ * infoNCELoss β u v → batchMaxGap hK u v` as `β → +∞`. -/
theorem infoNCELoss_div_beta_tendsto {K : ℕ} (hK : 1 ≤ K) (u v : Fin K → E) :
    Tendsto (fun β => β⁻¹ * infoNCELoss β u v) atTop (nhds (batchMaxGap hK u v)) := by
  have hupper : Tendsto (fun β : ℝ => batchMaxGap hK u v + Real.log (K : ℝ) / β) atTop
      (nhds (batchMaxGap hK u v + 0)) :=
    tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id)
  rw [add_zero] at hupper
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hupper ?_ ?_
  · filter_upwards [eventually_gt_atTop (0 : ℝ)] with β hβ
    exact (infoNCELoss_tropical_sandwich hK hβ u v).1
  · filter_upwards [eventually_gt_atTop (0 : ℝ)] with β hβ
    exact (infoNCELoss_tropical_sandwich hK hβ u v).2

end AlignmentUniformity

/-! ## Section 2: Paired Hypersphere Gram-Sum Bound & Elementary Strict Jensen Core -/

section StrictJensenAndGram

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Derivative-Free Strict Exponential Jensen Inequality:**
For any nonempty `S : Finset ι`, `β > 0`, and `f : ι → ℝ`, letting `μ = (∑_S f) / |S|`,
`|S| * exp (β * μ) ≤ ∑_{j ∈ S} exp (β * f j)`, with equality **iff** `∀ j ∈ S, f j = μ`. -/
theorem sum_exp_ge_card_mul_exp_avg {ι : Type*} (S : Finset ι) (hS : S.Nonempty)
    {β : ℝ} (hβ : 0 < β) (f : ι → ℝ) :
    let μ := (∑ j ∈ S, f j) / (S.card : ℝ)
    (S.card : ℝ) * Real.exp (β * μ) ≤ ∑ j ∈ S, Real.exp (β * f j) ∧
      ((S.card : ℝ) * Real.exp (β * μ) = ∑ j ∈ S, Real.exp (β * f j) ↔
        ∀ j ∈ S, f j = μ) := by
  intro μ
  have hScard : (0 : ℝ) < (S.card : ℝ) := Nat.cast_pos.mpr hS.card_pos
  have hsum_zero : ∑ j ∈ S, (1 + β * (f j - μ)) = (S.card : ℝ) := by
    rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, mul_one, ← Finset.mul_sum,
      Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul,
      mul_div_cancel₀ _ hScard.ne', sub_self, mul_zero, add_zero]
  have hterm : ∀ j ∈ S, 1 + β * (f j - μ) ≤ Real.exp (β * (f j - μ)) := fun j _ => by
    linarith [Real.add_one_le_exp (β * (f j - μ))]
  have hscale : ∑ j ∈ S, Real.exp (β * f j) =
      Real.exp (β * μ) * ∑ j ∈ S, Real.exp (β * (f j - μ)) := by
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Real.exp_add]; congr 1; ring
  have hexp_pos : 0 < Real.exp (β * μ) := Real.exp_pos _
  refine ⟨?_, ?_, ?_⟩
  · rw [hscale, mul_comm (S.card : ℝ)]
    exact mul_le_mul_of_nonneg_left (hsum_zero ▸ Finset.sum_le_sum hterm) hexp_pos.le
  · intro heq
    rw [hscale, mul_comm (S.card : ℝ)] at heq
    have hall := (Finset.sum_eq_sum_iff_of_le hterm).mp
      (hsum_zero.trans (mul_left_cancel₀ hexp_pos.ne' heq))
    intro j hj; by_contra hne
    have hlt := Real.add_one_lt_exp (mul_ne_zero hβ.ne' (sub_ne_zero.mpr hne))
    linarith [hall j hj]
  · intro hall
    rw [Finset.sum_congr rfl fun j hj => by rw [hall j hj], Finset.sum_const, nsmul_eq_mul]

/-- **Derivative-Free Strict Tangent Inequality for `t ↦ log (1 + c * exp (β * t))`:**
For `c > 0`, `β > 0`, and any base point `t₀ : ℝ`, letting `p = (c exp(β t₀)) / (1 + c exp(β t₀))`,
`log (1 + c exp(β t₀)) + β p (t - t₀) ≤ log (1 + c exp(β t))`, with equality **iff** `t = t₀`! -/
theorem logOneAddExp_strict_tangent {c β : ℝ} (hc : 0 < c) (hβ : 0 < β) (t₀ t : ℝ) :
    let a := c * Real.exp (β * t₀)
    let p := a / (1 + a)
    Real.log (1 + c * Real.exp (β * t₀)) + β * p * (t - t₀) ≤
      Real.log (1 + c * Real.exp (β * t)) ∧
      (Real.log (1 + c * Real.exp (β * t₀)) + β * p * (t - t₀) =
        Real.log (1 + c * Real.exp (β * t)) ↔ t = t₀) := by
  intro a p
  have ha : 0 < a := mul_pos hc (Real.exp_pos _)
  have h1a : 0 < 1 + a := by linarith
  have hp_pos : 0 < p := div_pos ha h1a
  have h1mp : 0 < 1 - p := by linarith [(div_lt_one h1a).mpr (by linarith : a < 1 + a)]
  set u := β * (t - t₀)
  have hexp_ident : (1 + c * Real.exp (β * t)) / ((1 + a) * Real.exp (p * u)) =
      (1 - p) * Real.exp (-p * u) + p * Real.exp ((1 - p) * u) := by
    have h1 : c * Real.exp (β * t) = a * Real.exp u := by
      dsimp only [a, u]; rw [mul_assoc, ← Real.exp_add]; congr 2; ring
    have h2 : 1 - p = 1 / (1 + a) := by dsimp only [p]; field_simp [h1a.ne']; ring
    have he1 : Real.exp u / Real.exp (p * u) = Real.exp ((1 - p) * u) := by
      rw [← Real.exp_sub]; congr 1; ring
    have he2 : 1 / Real.exp (p * u) = Real.exp (-p * u) := by
      rw [one_div, ← Real.exp_neg]; congr 1; ring
    rw [h1]
    calc (1 + a * Real.exp u) / ((1 + a) * Real.exp (p * u))
        = (1 / (1 + a)) * (1 / Real.exp (p * u)) +
            (a / (1 + a)) * (Real.exp u / Real.exp (p * u)) := by
            field_simp [h1a.ne', (Real.exp_pos (p * u)).ne']
      _ = (1 - p) * Real.exp (-p * u) + p * Real.exp ((1 - p) * u) := by rw [he1, he2, ← h2]
  have hlog_diff : Real.log (1 + c * Real.exp (β * t)) -
      (Real.log (1 + c * Real.exp (β * t₀)) + β * p * (t - t₀)) =
      Real.log ((1 - p) * Real.exp (-p * u) + p * Real.exp ((1 - p) * u)) := by
    rw [← hexp_ident, Real.log_div (by positivity) (mul_pos h1a (Real.exp_pos _)).ne',
      Real.log_mul h1a.ne' (Real.exp_pos _).ne', Real.log_exp]
    dsimp only [a, u]; ring
  refine ⟨?_, ?_, ?_⟩
  · have hge : 1 ≤ (1 - p) * Real.exp (-p * u) + p * Real.exp ((1 - p) * u) := by
      nlinarith [Real.add_one_le_exp (-p * u), Real.add_one_le_exp ((1 - p) * u)]
    linarith [Real.log_nonneg hge, hlog_diff]
  · intro heq; by_contra hne
    have h1 := Real.add_one_lt_exp
      (mul_ne_zero (neg_ne_zero.mpr hp_pos.ne') (mul_ne_zero hβ.ne' (sub_ne_zero.mpr hne)))
    have hgt : 1 < (1 - p) * Real.exp (-p * u) + p * Real.exp ((1 - p) * u) := by
      nlinarith [Real.add_one_le_exp ((1 - p) * u)]
    linarith [Real.log_pos hgt, hlog_diff]
  · rintro rfl; ring

/-- Algebraic expansion of the paired off-diagonal margin sum:
`∑_{i ≠ j} (⟨u_i, v_j⟩ - ⟨u_i, v_i⟩) = ∑_i ⟨u_i, (∑_j v_j) - K • v_i⟩`. -/
theorem paired_gram_sum_eq {K : ℕ} (u v : Fin K → E) :
    ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, (inner ℝ (u i) (v j) - inner ℝ (u i) (v i)) =
      ∑ i : Fin K, inner ℝ (u i) ((∑ j : Fin K, v j) - (K : ℝ) • v i) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [inner_sub_right, inner_sum, real_inner_smul_right, Finset.sum_sub_distrib, Finset.sum_const,
    Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have h1 : ∑ j ∈ Finset.univ.erase i, inner ℝ (u i) (v j) =
      (∑ j : Fin K, inner ℝ (u i) (v j)) - inner ℝ (u i) (v i) := by
    linarith [Finset.add_sum_erase Finset.univ (fun j => inner ℝ (u i) (v j)) (Finset.mem_univ i)]
  rw [h1]
  cases K with
  | zero => exact Fin.elim0 i
  | succ m => simp only [Nat.add_sub_cancel, Nat.cast_add, Nat.cast_one]; ring

/-- Exact quadratic identity `∑_i ‖(∑_j v_j) - K • v_i‖² = K³ - K ‖∑_j v_j‖²` for unit `v`. -/
theorem sum_norm_sq_centered_scaled {K : ℕ} {v : Fin K → E} (hv : IsUnitFamily v) :
    ∑ i : Fin K, ‖(∑ j : Fin K, v j) - (K : ℝ) • v i‖ ^ 2 =
      (K : ℝ) ^ 3 - (K : ℝ) * ‖∑ j : Fin K, v j‖ ^ 2 := by
  set S := ∑ j : Fin K, v j
  have hterm : ∀ i : Fin K,
      ‖S - (K : ℝ) • v i‖ ^ 2 = ‖S‖ ^ 2 - 2 * (K : ℝ) * inner ℝ S (v i) + (K : ℝ) ^ 2 := fun i => by
    rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
      abs_of_nonneg (Nat.cast_nonneg K), hv i, mul_one]; ring
  simp_rw [hterm]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, ← Finset.mul_sum, ← inner_sum, real_inner_self_eq_norm_sq]
  ring

/-- **Paired Hypersphere Gram-Sum Lower Bound & Exact Equality `iff` (`paired_gram_sum_ge_and_eq_iff`):**
For ANY two unit families `u, v : Fin K → E` (`K ≥ 2`, without assuming `u = v`!),
`-K² ≤ ∑_{i ≠ j} (⟨u_i, v_j⟩ - ⟨u_i, v_i⟩)`, with equality **if and only if**
`(∀ i, u_i = v_i) ∧ ∑_j v_j = 0`! -/
theorem paired_gram_sum_ge_and_eq_iff {K : ℕ} (hK : 2 ≤ K) {u v : Fin K → E}
    (hu : IsUnitFamily u) (hv : IsUnitFamily v) :
    -((K : ℝ) ^ 2) ≤
        ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, (inner ℝ (u i) (v j) - inner ℝ (u i) (v i)) ∧
      ((∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, (inner ℝ (u i) (v j) - inner ℝ (u i) (v i)) =
          -((K : ℝ) ^ 2)) ↔
        (∀ i : Fin K, u i = v i) ∧ ∑ j : Fin K, v j = 0) := by
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (by omega)
  set V := ∑ j : Fin K, v j
  have hsum_neg : -(∑ i : Fin K, ‖V - (K : ℝ) • v i‖) ≤
      ∑ i : Fin K, inner ℝ (u i) (V - (K : ℝ) • v i) := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum fun i _ => (abs_le.mp ?_).1
    simpa [hu i] using abs_real_inner_le_norm (u i) (V - (K : ℝ) • v i)
  have hnorm_sq : (∑ i : Fin K, ‖V - (K : ℝ) • v i‖) ^ 2 ≤
      (K : ℝ) ^ 4 - (K : ℝ) ^ 2 * ‖V‖ ^ 2 := by
    have h1 := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin K)))
      (f := fun i => ‖V - (K : ℝ) • v i‖)
    rw [Finset.card_univ, Fintype.card_fin, sum_norm_sq_centered_scaled hv] at h1; nlinarith
  have hnorm_le : ∑ i : Fin K, ‖V - (K : ℝ) • v i‖ ≤ (K : ℝ) ^ 2 := by
    have hnn : 0 ≤ ∑ i : Fin K, ‖V - (K : ℝ) • v i‖ := Finset.sum_nonneg fun _ _ => norm_nonneg _
    nlinarith [show (0 : ℝ) ≤ (K : ℝ) ^ 2 * ‖V‖ ^ 2 by positivity]
  refine ⟨by rw [paired_gram_sum_eq]; linarith, ?_, ?_⟩
  · intro heq
    rw [paired_gram_sum_eq] at heq
    have hVzero : V = 0 := norm_eq_zero.mp (by
      have hsq : ((K : ℝ) ^ 2) ^ 2 ≤ (∑ i : Fin K, ‖V - (K : ℝ) • v i‖) ^ 2 := by nlinarith
      have hVnorm_sq : ‖V‖ ^ 2 ≤ 0 := by nlinarith [sq_pos_of_pos hKpos]
      nlinarith [norm_nonneg V])
    change ∑ i : Fin K, inner ℝ (u i) (V - (K : ℝ) • v i) = -((K : ℝ) ^ 2) at heq
    rw [hVzero] at heq
    have halign : ∑ i : Fin K, inner ℝ (u i) (v i) = (K : ℝ) := by
      simp_rw [zero_sub, inner_neg_right, real_inner_smul_right] at heq
      rw [Finset.sum_neg_distrib, ← Finset.mul_sum] at heq; nlinarith
    have hle1 : ∀ i ∈ (Finset.univ : Finset (Fin K)), inner ℝ (u i) (v i) ≤ (1 : ℝ) := fun i _ => by
      simpa [hu i, hv i] using real_inner_le_norm (u i) (v i)
    have hsum1 : ∑ i : Fin K, inner ℝ (u i) (v i) = ∑ _i : Fin K, (1 : ℝ) := by
      rw [halign, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    have hall1 := (Finset.sum_eq_sum_iff_of_le hle1).mp hsum1
    exact ⟨fun i => (inner_eq_one_iff_eq_of_unit (hu i) (hv i)).mp (hall1 i (Finset.mem_univ i)),
      hVzero⟩
  · rintro ⟨huv, hVzero⟩
    rw [paired_gram_sum_eq]
    have hterm : ∀ i : Fin K, inner ℝ (u i) ((∑ j : Fin K, v j) - (K : ℝ) • v i) = -(K : ℝ) := fun i => by
      rw [show (∑ j : Fin K, v j) = V from rfl, hVzero, huv i, zero_sub, inner_neg_right,
        real_inner_smul_right, real_inner_self_eq_norm_sq, hv i]; ring
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

end StrictJensenAndGram

end SequenceOptim.Training.InfoNCEAlignmentUniformity
