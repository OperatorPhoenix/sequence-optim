import Mathlib
import AlgebraicInference.Foundations.LogSumExpAndMass

/-!
# Exact Linear Temperature Scaling of Intrinsic Interaction & 2×2 Log-Attention 4-Cycles

Defines temperature-`β` row-wise softmax `rowSoftmaxTemp`, row/column/double-centering operators,
doubly-centered log-attention `intrinsicInteraction`, and 2×2 `fourCorner` cycles, and proves exact
linear scaling in `β` (`C(A_β) = β • C(A_1)`) and full row/column shift invariance.
-/

namespace SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open AlgebraicInference.Foundations.LogSumExpAndMass

open scoped BigOperators
open Finset

section IntrinsicInteractionTemperature

variable {Q K : Type*}

/-- Temperature-`β` row-wise softmax `A_β(L)_{ij} = exp(β L_{ij}) / ∑_k exp(β L_{ik})`
(equals `AttentionIntrinsicGauge.rowSoftmax L` identically at `β = 1`). -/
noncomputable def rowSoftmaxTemp [Fintype K] (β : ℝ) (L : Q → K → ℝ) (i : Q) (j : K) : ℝ :=
  softmax β (L i) j

/-- Row-centering operator `(M P_K)_{ij} = M_{ij} - (1/|K|) ∑_k M_{ik}` (aligned 1-to-1 with
`AttentionIntrinsicGauge.rowCenter`). -/
noncomputable def rowCenter [Fintype K] (M : Q → K → ℝ) (i : Q) (j : K) : ℝ :=
  M i j - (∑ k : K, M i k) / (Fintype.card K : ℝ)

/-- Column-centering operator `(P_Q M)_{ij} = M_{ij} - (1/|Q|) ∑_q M_{qj}` (aligned 1-to-1 with
`AttentionIntrinsicGauge.colCenter`). -/
noncomputable def colCenter [Fintype Q] (M : Q → K → ℝ) (i : Q) (j : K) : ℝ :=
  M i j - (∑ q : Q, M q j) / (Fintype.card Q : ℝ)

/-- Double-centering operator `(P_Q M P_K)_{ij} = colCenter (rowCenter M) i j`. -/
noncomputable def doubleCenter [Fintype Q] [Fintype K] (M : Q → K → ℝ) (i : Q) (j : K) : ℝ :=
  colCenter (rowCenter M) i j

/-- Doubly-centered log-attention intrinsic interaction `C(A) = P_Q (log A) P_K`. -/
noncomputable def intrinsicInteraction [Fintype Q] [Fintype K] (A : Q → K → ℝ) : Q → K → ℝ :=
  doubleCenter (fun i j => Real.log (A i j))

/-- Alternating 2×2 four-corner interaction (discrete 4-cycle) of a matrix `M`. -/
def fourCorner (M : Q → K → ℝ) (i₁ i₂ : Q) (j₁ j₂ : K) : ℝ :=
  M i₁ j₁ - M i₁ j₂ - M i₂ j₁ + M i₂ j₂

theorem rowCenter_log_rowSoftmaxTemp [Fintype K] [Nonempty K] (β : ℝ) (L : Q → K → ℝ)
    (i : Q) (j : K) :
    rowCenter (fun q k => Real.log (rowSoftmaxTemp β L q k)) i j = β * rowCenter L i j := by
  have hK : (Fintype.card K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  unfold rowCenter rowSoftmaxTemp
  simp_rw [log_softmax]
  rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← Finset.mul_sum]
  field_simp [hK]; ring

/-- **Exact Linear Temperature Scaling of Intrinsic Interaction:**
`C(A_β) = P_Q (log A_β) P_K = β • (P_Q L P_K)` identically for ALL `β : ℝ` (zero higher-order
temperature distortion). -/
theorem intrinsicInteraction_temp_eq_smul_logits [Fintype Q] [Fintype K] [Nonempty K]
    (β : ℝ) (L : Q → K → ℝ) (i : Q) (j : K) :
    intrinsicInteraction (rowSoftmaxTemp β L) i j = β * doubleCenter L i j := by
  unfold intrinsicInteraction doubleCenter colCenter
  simp_rw [rowCenter_log_rowSoftmaxTemp]
  rw [← Finset.mul_sum]; ring

/-- **Exact Scaling Relative to Unit Temperature (`C(A_β) = β • C(A_1)`).** -/
theorem intrinsicInteraction_temp_eq_smul_one [Fintype Q] [Fintype K] [Nonempty K]
    (β : ℝ) (L : Q → K → ℝ) (i : Q) (j : K) :
    intrinsicInteraction (rowSoftmaxTemp β L) i j =
      β * intrinsicInteraction (rowSoftmaxTemp 1 L) i j := by
  rw [intrinsicInteraction_temp_eq_smul_logits β L i j,
    intrinsicInteraction_temp_eq_smul_logits 1 L i j, one_mul]

/-- **Shift Invariance of Temperature-Scaled Intrinsic Interaction:**
Adding arbitrary query row shifts `r i` and key/sink column shifts `c j` leaves
`intrinsicInteraction (rowSoftmaxTemp β L)` identically unchanged. -/
theorem intrinsicInteraction_temp_shift_invariant [Fintype Q] [Nonempty Q] [Fintype K] [Nonempty K]
    (β : ℝ) (L : Q → K → ℝ) (r : Q → ℝ) (c : K → ℝ) (i : Q) (j : K) :
    intrinsicInteraction (rowSoftmaxTemp β (fun q k => L q k + r q + c k)) i j =
      intrinsicInteraction (rowSoftmaxTemp β L) i j := by
  rw [intrinsicInteraction_temp_eq_smul_logits, intrinsicInteraction_temp_eq_smul_logits]
  congr 1
  have hK : (Fintype.card K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hQ : (Fintype.card Q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hrow : ∀ q k, rowCenter (fun q' k' => L q' k' + r q' + c k') q k =
      rowCenter L q k + (c k - (∑ l : K, c l) / (Fintype.card K : ℝ)) := fun q k => by
    unfold rowCenter
    simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    field_simp [hK]; ring
  unfold doubleCenter colCenter
  simp_rw [hrow]
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp [hQ]; ring

/-- **Exact Linear Temperature Scaling of 2×2 Log-Attention 4-Cycles:**
`fourCorner (log A_β) i₁ i₂ j₁ j₂ = β * fourCorner L i₁ i₂ j₁ j₂` identically for ALL `β : ℝ`. -/
theorem fourCorner_log_rowSoftmaxTemp_eq [Fintype K] [Nonempty K] (β : ℝ) (L : Q → K → ℝ)
    (i₁ i₂ : Q) (j₁ j₂ : K) :
    fourCorner (fun q k => Real.log (rowSoftmaxTemp β L q k)) i₁ i₂ j₁ j₂ =
      β * fourCorner L i₁ i₂ j₁ j₂ := by
  unfold fourCorner rowSoftmaxTemp; simp_rw [log_softmax]; ring

end IntrinsicInteractionTemperature

end SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
