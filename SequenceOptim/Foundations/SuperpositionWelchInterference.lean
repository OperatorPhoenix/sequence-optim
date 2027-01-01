import Mathlib
import VerificationKernel.Kernel.Algebra.CouplingGauge
import AlgebraicInference.Foundations.ControlFlipLaw
import VerificationKernel.Kernel.Source.FarkasReduced

/-!
# Superposition Welch Interference Floor, ETF Exactness & Preservation Wall

Machine-checked, `0 sorry` general-law formalization of the eigenvalue-free Welch coherence
bound for oversubscribed feature dictionaries (`M > d > 0` unit vectors in `ℝᵈ`), its exact
Equiangular Tight Frame (ETF) equality characterization, its direct quantitative coupling into
`ControlFlipLaw` (`classShare`, `kappa = 2*CS - 1`, `flipRadius`), and the oversubscribed
zero-leakage preservation wall certified via `VerificationKernel.Kernel.Source.FarkasReduced.farkas_rect`.

## Prior-Art Positioning (Honest Attribution)
The Welch bound (Welch 1974), Equiangular Tight Frame characterization, and superposition
interference geometry are studied in frame theory and recent mechanistic interpretability work
(Ivanitskiy, Jasper, King & Mixon `2608.27540`; Javidnia `2603.00824`). This module contributes
a completely eigenvalue-free Lean 4 formalization wired directly through
`VerificationKernel.Mechanics.Recovered.CouplingGauge.coupling_fro`, `AlgebraicInference.Foundations.ControlFlipLaw`,
and `VerificationKernel.Mechanics.Recovered.SourceConstraintSearch.farkas_rect`.

## Theorem Roster
1. **Eigenvalue-Free Welch Bound & ETF Equality `iff` (`trace_gram_sq_eq_trace_frameOp_sq`,
   `frameOp_sq_trace_exact_excess`, `welch_offdiag_sum_exact_excess`, `welch_offdiag_sum_ge`,
   `welch_offdiag_sum_eq_iff_tight`, `welch_coherence_sq_floor`, `welch_coherence_abs_floor`,
   `welch_equality_iff_etf`):**
   - Directly invokes `CouplingGauge.coupling_fro` to establish `tr(G²) = tr(S²)` where
     `G = Fᵀ F` and `S = F Fᵀ`.
   - Exact frame-potential excess:
     `tr(S²) = M² / d + ∑_{a,b} (S a b - (M / d) δ_{ab})²`,
     giving `∑_{i ≠ j} ⟨f_i, f_j⟩² ≥ M (M - d) / d` with equality iff `S = (M / d) • 1` (tight frame).
   - Sharp Welch coherence floor: for `0 < d < M`,
     `∃ i ≠ j, (M - d) / (d (M - 1)) ≤ ⟨f_i, f_j⟩²` (and `√((M-d)/(d(M-1))) ≤ |⟨f_i, f_j⟩|`).
   - Exact ETF characterization: every off-diagonal `⟨f_i, f_j⟩² ≤ μ_W²` **if and only if**
     `F` is an Equiangular Tight Frame (`F Fᵀ = (M / d) • 1` and all off-diagonal `⟨f_i, f_j⟩² = μ_W²`).
2. **Superposition → `ControlFlipLaw` Cancellation Floor (`welch_forces_superposition_cancellation`,
   `welch_forces_superposition_flip`, `superposition_fan_kappa_floor`):**
   - For ANY oversubscribed unit dictionary (`0 < d < M`) and opposing amplitude `α > 0`,
     Welch coherence forces a pair `i ≠ j` whose signed superposition `f_i + (σ * α) f_j`
     either flips sign outright (`α * μ_W ≥ 1`) or suffers `classShare ≥ 1 / (1 - α μ_W)`,
     `kappa ≥ (1 + α μ_W) / (1 - α μ_W)`, and `flipRadius ≤ (1 - α μ_W) / (1 + α μ_W) < 1`!
   - Multi-feature active superposition bound: `1 + 2 I_neg / M_net ≤ kappa` and
     `flipRadius ≤ M_net / (M_net + 2 I_neg)`.
3. **Oversubscribed Dictionary Preservation Wall (`oversubscribed_exists_nonzero_kernel`,
   `spanning_zero_leakage_only_zero`, `tight_frame_zero_leakage_only_zero`,
   `tight_frame_farkas_preservation_wall`, `etf_superposition_editability_tradeoff`):**
   - Every oversubscribed dictionary (`d < M`) has a nontrivial linear dependence `F α = 0`, `α ≠ 0`.
   - Every tight frame (`F Fᵀ = c • 1`, `c ≠ 0` — including every Welch-optimal ETF) spans `ℝᵈ`,
     forcing `Fᵀ w = 0 → w = 0` and yielding an explicit `FarkasReduced.farkas_rect` dual ray
     certifying that NO edit `w` satisfies `Fᵀ w = 0 ∧ τ ≤ a ⬝ᵥ w` for any `τ > 0`!
-/

namespace SequenceOptim.Foundations.SuperpositionWelchInterference

set_option autoImplicit false

open scoped BigOperators
open Matrix Finset
open VerificationKernel.Mechanics.Recovered.CouplingGauge
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AlgebraicInference.Foundations.ControlFlipLaw
open VerificationKernel.Mechanics.Recovered.SourceConstraintSearch

/-! ## 1. Eigenvalue-Free Welch Bound & Equiangular Tight Frame Exactness -/

section WelchBound

/-- Feature Gram matrix `G = Fᵀ * F` (`G i j = ⟨f_i, f_j⟩`). -/
def gram {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) : Matrix (Fin M) (Fin M) ℝ :=
  F.transpose * F

/-- Frame operator `S = F * Fᵀ` on `ℝᵈ`. -/
def frameOp {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  F * F.transpose

/-- A dictionary of `M` unit-norm feature columns in `ℝᵈ`: `∀ j, (Fᵀ F) j j = 1`. -/
def IsUnitDictionary {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) : Prop :=
  ∀ j : Fin M, gram F j j = 1

/-- Squared Welch coherence threshold `μ_W² = (M - d) / (d * (M - 1))`. -/
noncomputable def welchSq (d M : ℕ) : ℝ :=
  ((M : ℝ) - (d : ℝ)) / ((d : ℝ) * ((M : ℝ) - 1))

/-- Welch coherence threshold `μ_W = √((M - d) / (d * (M - 1)))`. -/
noncomputable def welchBound (d M : ℕ) : ℝ :=
  Real.sqrt (welchSq d M)

theorem welchSq_pos {d M : ℕ} (hd : 0 < d) (hM : d < M) : 0 < welchSq d M := by
  unfold welchSq
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hM_gt : (d : ℝ) < (M : ℝ) := Nat.cast_lt.mpr hM
  have hM1_pos : (0 : ℝ) < (M : ℝ) - 1 := by
    have : (1 : ℝ) < (M : ℝ) := by exact_mod_cast (show 1 < M by omega)
    linarith
  exact div_pos (sub_pos.mpr hM_gt) (mul_pos hd_pos hM1_pos)

theorem welchBound_pos {d M : ℕ} (hd : 0 < d) (hM : d < M) : 0 < welchBound d M :=
  Real.sqrt_pos.mpr (welchSq_pos hd hM)

/-- **`CouplingGauge.coupling_fro` Bridge (`tr(G²) = tr(S²)`):**
Proves equality of the squared Frobenius norms of the Gram matrix `G = Fᵀ F` and the frame
operator `S = F Fᵀ` directly via `VerificationKernel.Mechanics.Recovered.CouplingGauge.coupling_fro`. -/
theorem trace_gram_sq_eq_trace_frameOp_sq {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) :
    (gram F * gram F).trace = (frameOp F * frameOp F).trace := by
  have h := coupling_fro d d M F F.transpose
  have hS : (F * F.transpose).transpose = F * F.transpose := by
    rw [Matrix.transpose_mul, Matrix.transpose_transpose]
  rw [hS, Matrix.transpose_transpose] at h
  exact h.symm

/-- Trace of the frame operator equals `M` for any unit-norm dictionary. -/
theorem trace_frameOp_eq_card {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ)
    (hunit : IsUnitDictionary F) :
    (frameOp F).trace = (M : ℝ) := by
  unfold frameOp
  rw [Matrix.trace_mul_comm]
  change (gram F).trace = (M : ℝ)
  simp only [Matrix.trace, Matrix.diag]
  rw [Finset.sum_congr rfl (fun j _ => hunit j)]
  simp

/-- Helper: trace of `S²` for a symmetric matrix `S` equals the sum of squares of all entries. -/
theorem trace_sq_of_symm {k : ℕ} (S : Matrix (Fin k) (Fin k) ℝ) (hsym : S.transpose = S) :
    (S * S).trace = ∑ a : Fin k, ∑ b : Fin k, (S a b) ^ 2 := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply]
  apply Finset.sum_congr rfl
  intro a _
  apply Finset.sum_congr rfl
  intro b _
  have hab : S b a = S a b := by
    have := congrFun (congrFun hsym a) b
    simpa [Matrix.transpose_apply] using this
  rw [hab, sq]

theorem frameOp_transpose {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) :
    (frameOp F).transpose = frameOp F := by
  unfold frameOp
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]

theorem gram_transpose {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) :
    (gram F).transpose = gram F := by
  unfold gram
  rw [Matrix.transpose_mul, Matrix.transpose_transpose]

/-- **Exact Frame-Potential Excess Identity (Zero Eigenvalues Required):**
For any unit dictionary `F` in `ℝᵈ` (`d > 0`),
`tr(S²) = M² / d + ∑_{a, b} (S a b - (M / d) δ_{ab})²`. -/
theorem frameOp_sq_trace_exact_excess {d M : ℕ} (hd : 0 < d)
    (F : Matrix (Fin d) (Fin M) ℝ) (hunit : IsUnitDictionary F) :
    (frameOp F * frameOp F).trace =
      (M : ℝ) ^ 2 / (d : ℝ) +
        ∑ a : Fin d, ∑ b : Fin d,
          (frameOp F a b - ((M : ℝ) / (d : ℝ)) * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 := by
  let c : ℝ := (M : ℝ) / (d : ℝ)
  let D : Matrix (Fin d) (Fin d) ℝ := frameOp F - c • (1 : Matrix (Fin d) (Fin d) ℝ)
  have hDsym : D.transpose = D := by
    dsimp only [D]
    rw [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_one, frameOp_transpose]
  have hDsum : (D * D).trace =
      ∑ a : Fin d, ∑ b : Fin d,
        (frameOp F a b - c * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 := by
    rw [trace_sq_of_symm D hDsym]
    apply Finset.sum_congr rfl
    intro a _
    apply Finset.sum_congr rfl
    intro b _
    simp [D, smul_eq_mul]
  have hDexpand : (D * D).trace = (frameOp F * frameOp F).trace - (M : ℝ) ^ 2 / (d : ℝ) := by
    have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hd)
    dsimp only [D]
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.one_mul, Matrix.mul_one, Matrix.trace_sub, Matrix.trace_smul,
      trace_frameOp_eq_card F hunit]
    have htr1 : (1 : Matrix (Fin d) (Fin d) ℝ).trace = (d : ℝ) := by
      simp [Matrix.trace]
    rw [htr1]
    simp only [smul_eq_mul, c]
    field_simp [hd_ne]
    ring
  linarith [hDsum, hDexpand]

/-- **Exact Off-Diagonal Coherence Excess Identity:**
`∑_{i ≠ j} ⟨f_i, f_j⟩² = M (M - d) / d + ∑_{a, b} (S a b - (M / d) δ_{ab})²`. -/
theorem welch_offdiag_sum_exact_excess {d M : ℕ} (hd : 0 < d)
    (F : Matrix (Fin d) (Fin M) ℝ) (hunit : IsUnitDictionary F) :
    (∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (gram F i j) ^ 2) =
      (M : ℝ) * ((M : ℝ) - (d : ℝ)) / (d : ℝ) +
        ∑ a : Fin d, ∑ b : Fin d,
          (frameOp F a b - ((M : ℝ) / (d : ℝ)) * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 := by
  have hG : (gram F * gram F).trace =
      (M : ℝ) + ∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (gram F i j) ^ 2 := by
    rw [trace_sq_of_symm (gram F) (gram_transpose F)]
    have hsplit : ∀ i : Fin M,
        (∑ j : Fin M, (gram F i j) ^ 2) =
          (1 : ℝ) + ∑ j ∈ Finset.univ.erase i, (gram F i j) ^ 2 := by
      intro i
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), hunit i, one_pow]
    simp_rw [hsplit, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_one]
  have hS := frameOp_sq_trace_exact_excess hd F hunit
  have heq := trace_gram_sq_eq_trace_frameOp_sq F
  have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hd)
  have halg : (M : ℝ) ^ 2 / (d : ℝ) - (M : ℝ) = (M : ℝ) * ((M : ℝ) - (d : ℝ)) / (d : ℝ) := by
    field_simp [hd_ne]
  linarith

/-- **Sum-of-Squares Welch Lower Bound:**
`M (M - d) / d ≤ ∑_{i ≠ j} ⟨f_i, f_j⟩²`. -/
theorem welch_offdiag_sum_ge {d M : ℕ} (hd : 0 < d)
    (F : Matrix (Fin d) (Fin M) ℝ) (hunit : IsUnitDictionary F) :
    (M : ℝ) * ((M : ℝ) - (d : ℝ)) / (d : ℝ) ≤
      ∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (gram F i j) ^ 2 := by
  rw [welch_offdiag_sum_exact_excess hd F hunit]
  have hnn : 0 ≤ ∑ a : Fin d, ∑ b : Fin d,
      (frameOp F a b - ((M : ℝ) / (d : ℝ)) * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 :=
    Finset.sum_nonneg (fun _ _ => Finset.sum_nonneg (fun _ _ => sq_nonneg _))
  linarith

/-- **Tight-Frame Equality Characterization:**
The off-diagonal coherence sum attains `M (M - d) / d` **if and only if** `F` is a tight frame
(`F Fᵀ = (M / d) • 1`). -/
theorem welch_offdiag_sum_eq_iff_tight {d M : ℕ} (hd : 0 < d)
    (F : Matrix (Fin d) (Fin M) ℝ) (hunit : IsUnitDictionary F) :
    (∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (gram F i j) ^ 2) =
        (M : ℝ) * ((M : ℝ) - (d : ℝ)) / (d : ℝ) ↔
      frameOp F = ((M : ℝ) / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
  rw [welch_offdiag_sum_exact_excess hd F hunit, add_eq_left]
  constructor
  · intro hz
    have h1 := (Finset.sum_eq_zero_iff_of_nonneg
      (fun a (_ : a ∈ Finset.univ) => Finset.sum_nonneg (fun b _ => sq_nonneg _))).mp hz
    ext a b
    have h2 := (Finset.sum_eq_zero_iff_of_nonneg
      (fun b (_ : b ∈ Finset.univ) => sq_nonneg _)).mp (h1 a (Finset.mem_univ a))
    have hab := sq_eq_zero_iff.mp (h2 b (Finset.mem_univ b))
    simp only [Matrix.smul_apply, smul_eq_mul]
    linarith
  · intro htight
    apply Finset.sum_eq_zero
    intro a _
    apply Finset.sum_eq_zero
    intro b _
    have hab := congrFun (congrFun htight a) b
    simp only [Matrix.smul_apply, smul_eq_mul] at hab
    rw [hab, sub_self, zero_pow two_ne_zero]

/-- Helper: count of ordered distinct pairs `(i, j)` in `Fin M` is `M * (M - 1)`. -/
private theorem sum_offdiag_const {M : ℕ} (hM : 1 ≤ M) (c : ℝ) :
    (∑ i : Fin M, ∑ _j ∈ Finset.univ.erase i, c) = (M : ℝ) * ((M : ℝ) - 1) * c := by
  have hinner : ∀ i : Fin M, (∑ _j ∈ Finset.univ.erase i, c) = ((M : ℝ) - 1) * c := by
    intro i
    rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, Nat.cast_sub hM, Nat.cast_one]
  simp_rw [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- **Sharp Welch Coherence Floor (Squared Form):**
For EVERY oversubscribed unit dictionary (`0 < d < M`), there exists a distinct feature pair
`i ≠ j` with `(M - d) / (d (M - 1)) ≤ ⟨f_i, f_j⟩²`. -/
theorem welch_coherence_sq_floor {d M : ℕ} (hd : 0 < d) (hM : d < M)
    (F : Matrix (Fin d) (Fin M) ℝ) (hunit : IsUnitDictionary F) :
    ∃ i j : Fin M, i ≠ j ∧ welchSq d M ≤ (gram F i j) ^ 2 := by
  by_contra hnone
  push Not at hnone
  have hM1 : 1 ≤ M := by omega
  have hM_gt1 : 1 < M := by omega
  have hstrict : (∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (gram F i j) ^ 2) <
      ∑ i : Fin M, ∑ _j ∈ Finset.univ.erase i, welchSq d M := by
    apply Finset.sum_lt_sum
    · intro i _
      apply Finset.sum_le_sum
      intro j hj
      exact (hnone i j (Finset.ne_of_mem_erase hj).symm).le
    · refine ⟨⟨0, by omega⟩, Finset.mem_univ _, ?_⟩
      apply Finset.sum_lt_sum
      · intro j hj
        exact (hnone ⟨0, by omega⟩ j (Finset.ne_of_mem_erase hj).symm).le
      · refine ⟨⟨1, by omega⟩, Finset.mem_erase.mpr ⟨by simp [Fin.ext_iff], Finset.mem_univ _⟩, ?_⟩
        exact hnone ⟨0, by omega⟩ ⟨1, by omega⟩ (by simp [Fin.ext_iff])
  rw [sum_offdiag_const hM1] at hstrict
  have hM1_ne : (M : ℝ) - 1 ≠ 0 := by
    have : (1 : ℝ) < (M : ℝ) := Nat.one_lt_cast.mpr hM_gt1
    linarith
  have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hd)
  have hprod : (M : ℝ) * ((M : ℝ) - 1) * welchSq d M =
      (M : ℝ) * ((M : ℝ) - (d : ℝ)) / (d : ℝ) := by
    unfold welchSq
    field_simp [hM1_ne, hd_ne]
  have hge := welch_offdiag_sum_ge hd F hunit
  linarith

/-- **Sharp Welch Coherence Floor (Absolute Inner-Product Form):**
For EVERY oversubscribed unit dictionary (`0 < d < M`), there exists a distinct feature pair
`i ≠ j` with `√((M - d) / (d (M - 1))) ≤ |⟨f_i, f_j⟩|`. -/
theorem welch_coherence_abs_floor {d M : ℕ} (hd : 0 < d) (hM : d < M)
    (F : Matrix (Fin d) (Fin M) ℝ) (hunit : IsUnitDictionary F) :
    ∃ i j : Fin M, i ≠ j ∧ welchBound d M ≤ |gram F i j| := by
  rcases welch_coherence_sq_floor hd hM F hunit with ⟨i, j, hij, hsq⟩
  refine ⟨i, j, hij, ?_⟩
  unfold welchBound
  rw [← Real.sqrt_sq (abs_nonneg (gram F i j)), sq_abs]
  exact Real.sqrt_le_sqrt hsq

/-- **Exact Equiangular Tight Frame (ETF) Characterization:**
An oversubscribed unit dictionary (`0 < d < M`) attains the Welch coherence bound
(`∀ i ≠ j, ⟨f_i, f_j⟩² ≤ μ_W²`) **if and only if** it is an Equiangular Tight Frame
(`F Fᵀ = (M / d) • 1` AND `∀ i ≠ j, ⟨f_i, f_j⟩² = μ_W²`). -/
theorem welch_equality_iff_etf {d M : ℕ} (hd : 0 < d) (hM : d < M)
    (F : Matrix (Fin d) (Fin M) ℝ) (hunit : IsUnitDictionary F) :
    (∀ i j : Fin M, i ≠ j → (gram F i j) ^ 2 ≤ welchSq d M) ↔
      (frameOp F = ((M : ℝ) / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) ∧
        ∀ i j : Fin M, i ≠ j → (gram F i j) ^ 2 = welchSq d M) := by
  constructor
  · intro hle
    have hM1 : 1 ≤ M := by omega
    have hM1_ne : (M : ℝ) - 1 ≠ 0 := by
      have : (1 : ℝ) < (M : ℝ) := Nat.one_lt_cast.mpr (by omega)
      linarith
    have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hd)
    have hsum_le : (∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (gram F i j) ^ 2) ≤
        (M : ℝ) * ((M : ℝ) - (d : ℝ)) / (d : ℝ) := by
      have h1 : (∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (gram F i j) ^ 2) ≤
          ∑ i : Fin M, ∑ _j ∈ Finset.univ.erase i, welchSq d M := by
        apply Finset.sum_le_sum
        intro i _
        apply Finset.sum_le_sum
        intro j hj
        exact hle i j (Finset.ne_of_mem_erase hj).symm
      rw [sum_offdiag_const hM1] at h1
      have hprod : (M : ℝ) * ((M : ℝ) - 1) * welchSq d M =
          (M : ℝ) * ((M : ℝ) - (d : ℝ)) / (d : ℝ) := by
        unfold welchSq
        field_simp [hM1_ne, hd_ne]
      linarith
    have hsum_eq : (∑ i : Fin M, ∑ j ∈ Finset.univ.erase i, (gram F i j) ^ 2) =
        (M : ℝ) * ((M : ℝ) - (d : ℝ)) / (d : ℝ) :=
      le_antisymm hsum_le (welch_offdiag_sum_ge hd F hunit)
    have htight : frameOp F = ((M : ℝ) / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) :=
      (welch_offdiag_sum_eq_iff_tight hd F hunit).mp hsum_eq
    refine ⟨htight, fun i j hij => ?_⟩
    by_contra hneq
    have hlt : (gram F i j) ^ 2 < welchSq d M := lt_of_le_of_ne (hle i j hij) hneq
    have hsum_lt : (∑ a : Fin M, ∑ b ∈ Finset.univ.erase a, (gram F a b) ^ 2) <
        ∑ a : Fin M, ∑ _b ∈ Finset.univ.erase a, welchSq d M := by
      apply Finset.sum_lt_sum
      · intro a _
        apply Finset.sum_le_sum
        intro b hb
        exact hle a b (Finset.ne_of_mem_erase hb).symm
      · refine ⟨i, Finset.mem_univ i, ?_⟩
        apply Finset.sum_lt_sum
        · intro b hb
          exact hle i b (Finset.ne_of_mem_erase hb).symm
        · exact ⟨j, Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩, hlt⟩
    rw [sum_offdiag_const hM1] at hsum_lt
    have hprod : (M : ℝ) * ((M : ℝ) - 1) * welchSq d M =
        (M : ℝ) * ((M : ℝ) - (d : ℝ)) / (d : ℝ) := by
      unfold welchSq
      field_simp [hM1_ne, hd_ne]
    linarith
  · rintro ⟨_, heq⟩ i j hij
    exact (heq i j hij).le

end WelchBound

/-! ## 2. Superposition → `ControlFlipLaw` Cancellation Floor & `flipRadius` Ceiling -/

section ControlFlipBridge

/-- Feature readout fan of a superposition `x = f_{i₀} + ∑_{j ∈ s} c_j f_j` evaluated along
unit feature `f_{i₀}` (`fan i₀ = 1`, `fan j = c_j * ⟨f_{i₀}, f_j⟩`). -/
def superpositionFan {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ) (i₀ : Fin M)
    (c : Fin M → ℝ) (k : Fin M) : ℝ :=
  if k = i₀ then gram F i₀ i₀ else c k * gram F i₀ k

/-- **General Multi-Feature Superposition Cancellation Floor (`ControlFlipLaw` Bridge):**
For any active interfering feature set `s` (`i₀ ∉ s`) with total opposing interference
`I_neg := ∑_{j ∈ s} max (-(c j * ⟨f_{i₀}, f_j⟩)) 0` and net positive readout margin
`M_net := fanMargin (insert i₀ s) fan > 0`:
- `1 + 2 * I_neg / M_net ≤ kappa (insert i₀ s) fan`,
- `flipRadius (insert i₀ s) fan ≤ M_net / (M_net + 2 * I_neg)`! -/
theorem superposition_fan_kappa_floor {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ)
    (hunit : IsUnitDictionary F) (i₀ : Fin M) (s : Finset (Fin M)) (hi₀ : i₀ ∉ s)
    (c : Fin M → ℝ)
    (hpos : 0 < fanMargin (insert i₀ s) (superpositionFan F i₀ c)) :
    let fan := superpositionFan F i₀ c
    let M_net := fanMargin (insert i₀ s) fan
    let I_neg := ∑ j ∈ s, max (-(c j * gram F i₀ j)) 0
    1 + 2 * I_neg / M_net ≤ kappa (insert i₀ s) fan ∧
      flipRadius (insert i₀ s) fan ≤ M_net / (M_net + 2 * I_neg) := by
  intro fan M_net I_neg
  have hN_eq : negMass (insert i₀ s) fan = I_neg := by
    unfold negMass
    rw [Finset.sum_insert hi₀]
    have hi0_val : max (-fan i₀) 0 = 0 := by
      have : fan i₀ = 1 := by simp [fan, superpositionFan, hunit i₀]
      rw [this]
      norm_num
    rw [hi0_val, zero_add]
    apply Finset.sum_congr rfl
    intro j hj
    have hji : j ≠ i₀ := fun h => hi₀ (h ▸ hj)
    simp [fan, superpositionFan, hji]
  have hG_eq : grossMass (insert i₀ s) fan = M_net + 2 * I_neg := by
    have h1 := posMass_sub_negMass (insert i₀ s) fan
    have h2 := posMass_add_negMass (insert i₀ s) fan
    rw [hN_eq] at h1 h2
    dsimp only [M_net]
    linarith
  have hI_nn : 0 ≤ I_neg := Finset.sum_nonneg (fun _ _ => le_max_right _ _)
  have hM_ne : M_net ≠ 0 := ne_of_gt hpos
  have hkappa : kappa (insert i₀ s) fan = 1 + 2 * I_neg / M_net := by
    unfold kappa
    change grossMass (insert i₀ s) fan / M_net = 1 + 2 * I_neg / M_net
    rw [hG_eq, add_div, div_self hM_ne]
  have hrad : flipRadius (insert i₀ s) fan = M_net / (M_net + 2 * I_neg) := by
    unfold flipRadius kappa
    change (grossMass (insert i₀ s) fan / M_net)⁻¹ = M_net / (M_net + 2 * I_neg)
    rw [hG_eq, inv_div]
  exact ⟨hkappa.ge, hrad.le⟩

/-- **Welch-Forced Superposition Cancellation & `flipRadius` Ceiling (`ControlFlipLaw` Bridge):**
For EVERY oversubscribed unit dictionary `F` (`0 < d < M`) and EVERY opposing interference
amplitude `α > 0` with `α * μ_W < 1`, there exists a feature pair `i ≠ j` and sign `σ ∈ {+1, -1}`
such that the 2-feature superposition `f_i + (σ * α) f_j` either already flips sign
(`fanMargin {i, j} fan ≤ 0`) OR has positive margin with:
- `1 / (1 - α * μ_W) ≤ classShare {i, j} fan`,
- `(1 + α * μ_W) / (1 - α * μ_W) ≤ kappa {i, j} fan`,
- `flipRadius {i, j} fan ≤ (1 - α * μ_W) / (1 + α * μ_W) < 1`! -/
theorem welch_forces_superposition_cancellation {d M : ℕ} (hd : 0 < d) (hM : d < M)
    (F : Matrix (Fin d) (Fin M) ℝ) (hunit : IsUnitDictionary F)
    {α : ℝ} (hα : 0 < α) (hαlt : α * welchBound d M < 1) :
    ∃ (i j : Fin M) (σ : ℝ),
      i ≠ j ∧ (σ = 1 ∨ σ = -1) ∧
      let fan := superpositionFan F i (fun _ => σ * α)
      fanMargin {i, j} fan ≤ 0 ∨
        (0 < fanMargin {i, j} fan ∧
          1 / (1 - α * welchBound d M) ≤ classShare {i, j} fan ∧
          (1 + α * welchBound d M) / (1 - α * welchBound d M) ≤ kappa {i, j} fan ∧
          flipRadius {i, j} fan ≤ (1 - α * welchBound d M) / (1 + α * welchBound d M) ∧
          flipRadius {i, j} fan < 1) := by
  rcases welch_coherence_abs_floor hd hM F hunit with ⟨i, j, hij, hcoh⟩
  let σ : ℝ := if 0 ≤ gram F i j then -1 else 1
  have hσ : σ = 1 ∨ σ = -1 := by
    dsimp only [σ]; split_ifs <;> [right; left] <;> rfl
  refine ⟨i, j, σ, hij, hσ, ?_⟩
  intro fan
  have hj_val : fan j = -(α * |gram F i j|) := by
    simp only [fan, superpositionFan, Ne.symm hij, ↓reduceIte, σ]
    split_ifs with hnonneg
    · rw [abs_of_nonneg hnonneg]; ring
    · rw [abs_of_neg (lt_of_not_ge hnonneg)]; ring
  have hi_val : fan i = 1 := by
    simp [fan, superpositionFan, hunit i]
  have hnotmem : i ∉ ({j} : Finset (Fin M)) := by simp [hij]
  have hmargin : fanMargin {i, j} fan = 1 - α * |gram F i j| := by
    unfold fanMargin
    rw [Finset.sum_insert hnotmem, Finset.sum_singleton, hi_val, hj_val]
    ring
  by_cases hm : fanMargin {i, j} fan ≤ 0
  · exact Or.inl hm
  · right
    have hm_pos : 0 < fanMargin {i, j} fan := lt_of_not_ge hm
    set q : ℝ := α * |gram F i j|
    set q0 : ℝ := α * welchBound d M
    have hq_ge : q0 ≤ q := mul_le_mul_of_nonneg_left hcoh hα.le
    have hq0_pos : 0 < q0 := mul_pos hα (welchBound_pos hd hM)
    have hq_pos : 0 < q := lt_of_lt_of_le hq0_pos hq_ge
    have hq_lt1 : q < 1 := by linarith
    have hpos_eq : posMass {i, j} fan = 1 := by
      unfold posMass
      rw [Finset.sum_insert hnotmem, Finset.sum_singleton, hi_val, hj_val]
      have h1 : max (1 : ℝ) 0 = 1 := max_eq_left zero_le_one
      have h2 : max (-q) 0 = 0 := max_eq_right (by linarith)
      rw [h1, h2, add_zero]
    have hgross_eq : grossMass {i, j} fan = 1 + q := by
      unfold grossMass
      rw [Finset.sum_insert hnotmem, Finset.sum_singleton, hi_val, hj_val,
        abs_one, abs_neg, abs_of_pos hq_pos]
    have hCS_eq : classShare {i, j} fan = 1 / (1 - q) := by
      unfold classShare; rw [hpos_eq, hmargin]
    have hK_eq : kappa {i, j} fan = (1 + q) / (1 - q) := by
      unfold kappa; rw [hgross_eq, hmargin]
    have hR_eq : flipRadius {i, j} fan = (1 - q) / (1 + q) := by
      unfold flipRadius; rw [hK_eq, inv_div]
    have hCS_ge : 1 / (1 - q0) ≤ 1 / (1 - q) :=
      one_div_le_one_div_of_le (by linarith) (by linarith)
    have hK_ge : (1 + q0) / (1 - q0) ≤ (1 + q) / (1 - q) := by
      rw [div_le_div_iff₀ (by linarith) (by linarith)]
      nlinarith
    have hR_le : (1 - q) / (1 + q) ≤ (1 - q0) / (1 + q0) := by
      rw [div_le_div_iff₀ (by linarith) (by linarith)]
      nlinarith
    have hR_lt1 : (1 - q) / (1 + q) < 1 := by
      rw [div_lt_one (by linarith)]
      linarith
    exact ⟨hm_pos, hCS_eq ▸ hCS_ge, hK_eq ▸ hK_ge, hR_eq ▸ hR_le, hR_eq ▸ hR_lt1⟩

/-- **Welch-Forced Outright Sign Flip (`α * μ_W ≥ 1`):**
Once opposing amplitude reaches `α * μ_W ≥ 1`, EVERY oversubscribed unit dictionary (`0 < d < M`)
admits a 2-feature superposition whose readout margin flips nonpositive (`fanMargin ≤ 0`). -/
theorem welch_forces_superposition_flip {d M : ℕ} (hd : 0 < d) (hM : d < M)
    (F : Matrix (Fin d) (Fin M) ℝ) (hunit : IsUnitDictionary F)
    {α : ℝ} (hα : 0 < α) (hαge : 1 ≤ α * welchBound d M) :
    ∃ (i j : Fin M) (σ : ℝ),
      i ≠ j ∧ (σ = 1 ∨ σ = -1) ∧
      fanMargin {i, j} (superpositionFan F i (fun _ => σ * α)) ≤ 0 := by
  rcases welch_coherence_abs_floor hd hM F hunit with ⟨i, j, hij, hcoh⟩
  let σ : ℝ := if 0 ≤ gram F i j then -1 else 1
  have hσ : σ = 1 ∨ σ = -1 := by
    dsimp only [σ]; split_ifs <;> [right; left] <;> rfl
  refine ⟨i, j, σ, hij, hσ, ?_⟩
  have hnotmem : i ∉ ({j} : Finset (Fin M)) := by simp [hij]
  have hi_val : superpositionFan F i (fun _ => σ * α) i = 1 := by
    simp [superpositionFan, hunit i]
  have hj_val : superpositionFan F i (fun _ => σ * α) j = -(α * |gram F i j|) := by
    simp only [superpositionFan, Ne.symm hij, ↓reduceIte, σ]
    split_ifs with hnonneg
    · rw [abs_of_nonneg hnonneg]; ring
    · rw [abs_of_neg (lt_of_not_ge hnonneg)]; ring
  unfold fanMargin
  rw [Finset.sum_insert hnotmem, Finset.sum_singleton, hi_val, hj_val]
  have hmul : α * welchBound d M ≤ α * |gram F i j| :=
    mul_le_mul_of_nonneg_left hcoh hα.le
  linarith

end ControlFlipBridge

/-! ## 3. Oversubscribed Dictionary Preservation Wall (`FarkasReduced` Bridge) -/

section PreservationWall

/-- **Pigeonhole Linear Dependence of Every Oversubscribed Dictionary (`d < M`):**
Whenever `M > d`, the `M` feature vectors in `ℝᵈ` are linearly dependent:
`∃ α : Fin M → ℝ, α ≠ 0 ∧ F.mulVec α = 0`. -/
theorem oversubscribed_exists_nonzero_kernel {d M : ℕ} (hM : d < M)
    (F : Matrix (Fin d) (Fin M) ℝ) :
    ∃ α : Fin M → ℝ, α ≠ 0 ∧ F.mulVec α = 0 := by
  have hrk := LinearMap.finrank_range_add_finrank_ker (Matrix.toLin' F)
  have hrange : Module.finrank ℝ (LinearMap.range (Matrix.toLin' F)) ≤ d := by
    have hle : Module.finrank ℝ (LinearMap.range (Matrix.toLin' F)) ≤
        Module.finrank ℝ (Fin d → ℝ) := Submodule.finrank_le _
    simpa using hle
  have hdom : Module.finrank ℝ (Fin M → ℝ) = M := by simp
  have hker_pos : 0 < Module.finrank ℝ (LinearMap.ker (Matrix.toLin' F)) := by omega
  have hne_bot : LinearMap.ker (Matrix.toLin' F) ≠ ⊥ := by
    intro hbot
    rw [hbot, finrank_bot] at hker_pos
    omega
  rcases Submodule.exists_mem_ne_zero_of_ne_bot hne_bot with ⟨α, hmem, hne⟩
  exact ⟨α, hne, LinearMap.mem_ker.mp hmem⟩

/-- If `F` spans `ℝᵈ` (`range (Matrix.toLin' F) = ⊤`), then ZERO nonzero edits preserve all `M`
features (`Fᵀ.mulVec w = 0 → w = 0`). -/
theorem spanning_zero_leakage_only_zero {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ)
    (hspan : LinearMap.range (Matrix.toLin' F) = ⊤) (w : Fin d → ℝ)
    (hzero : F.transpose.mulVec w = 0) : w = 0 := by
  have hdot : ∀ v : Fin d → ℝ, v ⬝ᵥ w = 0 := by
    intro v
    have hv : v ∈ LinearMap.range (Matrix.toLin' F) := by rw [hspan]; trivial
    rcases hv with ⟨α, rfl⟩
    change F.mulVec α ⬝ᵥ w = 0
    rw [dotProduct_comm, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose,
      hzero, zero_dotProduct]
  funext i
  have hi := hdot (Pi.single i (1 : ℝ))
  simpa [dotProduct, Pi.single_apply] using hi

/-- Every tight frame (`F * Fᵀ = c • 1`, `c ≠ 0`) spans `ℝᵈ` and admits NO nonzero zero-leakage
edit (`Fᵀ w = 0 → w = 0`). -/
theorem tight_frame_zero_leakage_only_zero {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ)
    (c : ℝ) (hc : c ≠ 0) (htight : frameOp F = c • (1 : Matrix (Fin d) (Fin d) ℝ))
    (w : Fin d → ℝ) (hzero : F.transpose.mulVec w = 0) : w = 0 := by
  have hmul : (F * F.transpose).mulVec w = 0 := by
    rw [← Matrix.mulVec_mulVec, hzero, Matrix.mulVec_zero]
  change frameOp F *ᵥ w = 0 at hmul
  rw [htight, Matrix.smul_mulVec, Matrix.one_mulVec] at hmul
  exact (smul_eq_zero.mp hmul).resolve_left hc

/-- **Tight-Frame Farkas Preservation Wall (Certified via `FarkasReduced.farkas_rect`):**
For ANY tight frame `F` (`F Fᵀ = c • 1`, `c ≠ 0` — including every Welch-optimal ETF!),
ANY target direction `a : Fin d → ℝ`, and ANY positive target margin `τ > 0`,
`VerificationKernel.Mechanics.Recovered.SourceConstraintSearch.farkas_rect` explicitly certifies that NO edit
`w : Fin d → ℝ` can simultaneously satisfy zero leakage (`Fᵀ w = 0`) and target margin `τ ≤ a ⬝ᵥ w`! -/
theorem tight_frame_farkas_preservation_wall {d M : ℕ} (F : Matrix (Fin d) (Fin M) ℝ)
    (c : ℝ) (hc : c ≠ 0) (htight : frameOp F = c • (1 : Matrix (Fin d) (Fin d) ℝ))
    (a : Fin d → ℝ) (τ : ℝ) (hτ : 0 < τ) :
    ¬ ∃ w : Fin d → ℝ, F.transpose.mulVec w = 0 ∧ τ ≤ a ⬝ᵥ w := by
  -- Express `a = F *ᵥ α` explicitly via `α := c⁻¹ • (Fᵀ *ᵥ a)`
  let α : Fin M → ℝ := c⁻¹ • (F.transpose.mulVec a)
  have hα_repr : F.mulVec α = a := by
    dsimp only [α]
    rw [Matrix.mulVec_smul, Matrix.mulVec_mulVec]
    change c⁻¹ • (frameOp F).mulVec a = a
    rw [htight, Matrix.smul_mulVec, Matrix.one_mulVec, smul_smul, inv_mul_cancel₀ hc, one_smul]
  -- Assemble the `(2 * M + 1)`-row Farkas system `[Fᵀ; -Fᵀ; aᵀ] w + [0; 0; -τ] ≥ 0`
  let K : ℕ := M + M + 1
  let G : Matrix (Fin K) (Fin d) ℝ := fun k j =>
    if h1 : k.1 < M then F j ⟨k.1, h1⟩
    else if h2 : k.1 < M + M then -F j ⟨k.1 - M, by omega⟩
    else a j
  let b : Fin K → ℝ := fun k =>
    if k.1 < M + M then 0 else -τ
  let lam : Fin K → ℝ := fun k =>
    if h1 : k.1 < M then max (-α ⟨k.1, h1⟩) 0
    else if h2 : k.1 < M + M then max (α ⟨k.1 - M, by omega⟩) 0
    else 1
  have hpos : ∀ k : Fin K, 0 ≤ lam k := by
    intro k
    dsimp only [lam]
    split_ifs <;> [exact le_max_right _ _; exact le_max_right _ _; exact zero_le_one]
  have hker : Matrix.vecMul lam G = 0 := by
    funext j
    simp only [Matrix.vecMul, dotProduct, Pi.zero_apply]
    rw [Fin.sum_univ_castSucc]
    have hlast : lam (Fin.last (M + M)) * G (Fin.last (M + M)) j = a j := by
      have h1 : ¬ (M + M < M) := by omega
      simp [lam, G, h1]
    rw [hlast]
    have hfirst : (∑ i : Fin (M + M), lam i.castSucc * G i.castSucc j) = -F.mulVec α j := by
      rw [Fin.sum_univ_add]
      have hpart1 : (∑ i : Fin M, lam (Fin.castAdd M i).castSucc * G (Fin.castAdd M i).castSucc j) =
          ∑ i : Fin M, max (-α i) 0 * F j i := by
        apply Finset.sum_congr rfl
        intro i _
        have hi : i.1 < M := i.2
        simp [lam, G, hi]
      have hpart2 : (∑ i : Fin M, lam (Fin.natAdd M i).castSucc * G (Fin.natAdd M i).castSucc j) =
          ∑ i : Fin M, -(max (α i) 0 * F j i) := by
        apply Finset.sum_congr rfl
        intro i _
        have h1 : ¬ (M + i.1 < M) := by omega
        have h2 : M + i.1 < M + M := by omega
        change (if h1' : M + i.1 < M then max (-α ⟨M + i.1, h1'⟩) 0
          else if h2' : M + i.1 < M + M then max (α ⟨M + i.1 - M, by omega⟩) 0 else 1) *
          (if h1' : M + i.1 < M then F j ⟨M + i.1, h1'⟩
          else if h2' : M + i.1 < M + M then -F j ⟨M + i.1 - M, by omega⟩ else a j) =
          -(max (α i) 0 * F j i)
        simp only [h1, h2, ↓reduceDIte]
        have hsub : (⟨M + i.1 - M, by omega⟩ : Fin M) = i :=
          Fin.ext (Nat.add_sub_cancel_left M i.1)
        rw [hsub]
        ring
      rw [hpart1, hpart2, ← Finset.sum_add_distrib]
      have hcomb : ∀ i : Fin M,
          max (-α i) 0 * F j i + -(max (α i) 0 * F j i) = -(F j i * α i) := by
        intro i
        have hsplit : max (α i) 0 - max (-α i) 0 = α i := by
          rcases le_total 0 (α i) with h | h
          · rw [max_eq_left h, max_eq_right (neg_nonpos.mpr h), sub_zero]
          · rw [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]; ring
        calc
          max (-α i) 0 * F j i + -(max (α i) 0 * F j i)
              = -(F j i * (max (α i) 0 - max (-α i) 0)) := by ring
          _ = -(F j i * α i) := by rw [hsplit]
      simp_rw [hcomb, Finset.sum_neg_distrib]
      rfl
    rw [hfirst, hα_repr]
    ring
  have hneg : lam ⬝ᵥ b < 0 := by
    simp only [dotProduct]
    rw [Fin.sum_univ_castSucc]
    have hzero_sum : (∑ i : Fin (M + M), lam i.castSucc * b i.castSucc) = 0 := by
      apply Finset.sum_eq_zero
      intro i _
      have hi : i.1 < M + M := i.2
      simp [b, hi]
    have hlast : lam (Fin.last (M + M)) * b (Fin.last (M + M)) = -τ := by
      have h1 : ¬ (M + M < M) := by omega
      simp [lam, b, h1]
    rw [hzero_sum, hlast, zero_add]
    linarith
  have hfarkas := farkas_rect K d G b lam hpos hker hneg
  rintro ⟨w, hzw, htw⟩
  apply hfarkas
  refine ⟨w, fun k => ?_⟩
  by_cases h1 : k.1 < M
  · have h12 : k.1 < M + M := by omega
    have hG_row : G.mulVec w k = (F.transpose.mulVec w) ⟨k.1, h1⟩ := by
      simp only [Matrix.mulVec, dotProduct, G, h1, ↓reduceDIte, Matrix.transpose_apply]
    have hb_k : b k = 0 := by simp [b, h12]
    rw [hG_row, hb_k, congrFun hzw ⟨k.1, h1⟩, Pi.zero_apply, add_zero]
  · by_cases h2 : k.1 < M + M
    · have hG_row : G.mulVec w k = -(F.transpose.mulVec w) ⟨k.1 - M, by omega⟩ := by
        simp only [Matrix.mulVec, dotProduct, G, h1, h2, ↓reduceDIte, Matrix.transpose_apply,
          neg_mul, Finset.sum_neg_distrib]
      have hb_k : b k = 0 := by simp [b, h2]
      rw [hG_row, hb_k, congrFun hzw ⟨k.1 - M, by omega⟩, Pi.zero_apply, neg_zero, add_zero]
    · have hG_row : G.mulVec w k = a ⬝ᵥ w := by
        simp only [Matrix.mulVec, dotProduct, G, h1, h2, ↓reduceDIte]
      have hb_k : b k = -τ := by simp [b, h2]
      rw [hG_row, hb_k]
      linarith

/-- **Superposition–Editability Tradeoff Theorem (Welch ETF × `FarkasReduced`):**
Every Welch-optimal Equiangular Tight Frame (`0 < d < M`, `∀ i ≠ j, ⟨f_i, f_j⟩² ≤ μ_W²`)
minimizes worst-case superposition coherence, YET pays the complete zero-leakage preservation
wall: for ANY target `(a, τ)` with `τ > 0`, NO edit `w` can satisfy `Fᵀ w = 0 ∧ τ ≤ a ⬝ᵥ w`! -/
theorem etf_superposition_editability_tradeoff {d M : ℕ} (hd : 0 < d) (hM : d < M)
    (F : Matrix (Fin d) (Fin M) ℝ) (hunit : IsUnitDictionary F)
    (hwelch : ∀ i j : Fin M, i ≠ j → (gram F i j) ^ 2 ≤ welchSq d M)
    (a : Fin d → ℝ) (τ : ℝ) (hτ : 0 < τ) :
    (frameOp F = ((M : ℝ) / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) ∧
      ∀ i j : Fin M, i ≠ j → (gram F i j) ^ 2 = welchSq d M) ∧
    (¬ ∃ w : Fin d → ℝ, F.transpose.mulVec w = 0 ∧ τ ≤ a ⬝ᵥ w) := by
  have hetf := (welch_equality_iff_etf hd hM F hunit).mp hwelch
  have hc_ne : ((M : ℝ) / (d : ℝ)) ≠ 0 :=
    ne_of_gt (div_pos (Nat.cast_pos.mpr (by omega)) (Nat.cast_pos.mpr hd))
  exact ⟨hetf, tight_frame_farkas_preservation_wall F ((M : ℝ) / (d : ℝ)) hc_ne hetf.1 a τ hτ⟩

end PreservationWall

end SequenceOptim.Foundations.SuperpositionWelchInterference
