import Mathlib
import SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
import SequenceOptim.Foundations.LoRANuclearNormAndOrbit
import SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap

/-!
# Spectral Operator Norm, Muon Polar Steepest Descent & Nuclear-vs-Frobenius `√r` Ratio

Defines `matToCLM`, `IsOpNormLe`, `svdMatrix`, `polarFactor`, proves exact spectral–nuclear
duality (`muon_polar_steepest_descent` and uniqueness), bridges directly to
`LoRAGaugeOptimality.lora_nuclear_norm_attained`, and proves the `√r` nuclear-vs-Frobenius
speedup sandwich.
-/

namespace SequenceOptim.Training.MuonSpectralNormGauge

open scoped BigOperators
open Matrix Finset
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap

noncomputable section

section SpectralDualSteepestDescent

/-- Matrix as a continuous linear map between finite-dimensional real Euclidean spaces. -/
def matToCLM {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) :
    EuclideanSpace ℝ (Fin n) →L[ℝ] EuclideanSpace ℝ (Fin m) :=
  (Matrix.toEuclideanLin M).toContinuousLinearMap

/-- Algebraic operator-norm bound `‖M x‖₂² ≤ L² ‖x‖₂²` for all `x : Fin n → ℝ`. -/
def IsOpNormLe {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) (L : ℝ) : Prop :=
  ∀ x : Fin n → ℝ, (M.mulVec x) ⬝ᵥ (M.mulVec x) ≤ L ^ 2 * (x ⬝ᵥ x)

/-- SVD-factored matrix `U * diag(σ) * Vᵀ`. -/
def svdMatrix {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ) (σ : Fin r → ℝ)
    (V : Matrix (Fin n) (Fin r) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  U * Matrix.diagonal σ * V.transpose

/-- Polar factor `P = U * Vᵀ` associated with orthonormal singular frames `U, V`. -/
def polarFactor {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ)
    (V : Matrix (Fin n) (Fin r) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  U * V.transpose

theorem euclid_norm_sq_eq_dot {n : ℕ} (v : EuclideanSpace ℝ (Fin n)) :
    ‖v‖ ^ 2 = v.ofLp ⬝ᵥ v.ofLp := by
  rw [EuclideanSpace.norm_sq_eq]; simp only [Real.norm_eq_abs, sq_abs]; simp only [dotProduct, sq]

theorem matToCLM_apply_ofLp {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ)
    (v : EuclideanSpace ℝ (Fin n)) :
    (matToCLM M v).ofLp = M.mulVec v.ofLp := rfl

/-- Exact equivalence between ContinuousLinearMap operator norm `‖matToCLM M‖ ≤ L` and the
quadratic inequality `IsOpNormLe M L` (for `0 ≤ L`). -/
theorem matOpNorm_le_iff_isOpNormLe {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ)
    {L : ℝ} (hL : 0 ≤ L) :
    ‖matToCLM M‖ ≤ L ↔ IsOpNormLe M L := by
  rw [ContinuousLinearMap.opNorm_le_iff hL]
  refine ⟨fun h x => ?_, fun h v => ?_⟩
  · have hsq := pow_le_pow_left₀ (norm_nonneg _) (h (WithLp.toLp 2 x)) 2
    simpa only [mul_pow, euclid_norm_sq_eq_dot, matToCLM_apply_ofLp] using hsq
  · have hsq : ‖matToCLM M v‖ ^ 2 ≤ (L * ‖v‖) ^ 2 := by
      rw [mul_pow, euclid_norm_sq_eq_dot, euclid_norm_sq_eq_dot, matToCLM_apply_ofLp]; exact h v.ofLp
    nlinarith [mul_nonneg hL (norm_nonneg v), norm_nonneg (matToCLM M v),
      sq_nonneg (L * ‖v‖ - ‖matToCLM M v‖)]

/-- Semi-orthogonal left multiplication preserves Euclidean vector norm:
`Uᵀ U = 1 → (U *ᵥ y) ⬝ᵥ (U *ᵥ y) = y ⬝ᵥ y`. -/
theorem mulVec_dot_eq_of_semiOrth {m r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (y : Fin r → ℝ) :
    (U.mulVec y) ⬝ᵥ (U.mulVec y) = y ⬝ᵥ y := by
  rw [dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hU, Matrix.one_mulVec]

/-- Semi-orthogonal transpose projection contracts Euclidean norm:
`Vᵀ V = 1 → (Vᵀ *ᵥ x) ⬝ᵥ (Vᵀ *ᵥ x) ≤ x ⬝ᵥ x`. -/
theorem transpose_mulVec_dot_le_of_semiOrth {n r : ℕ} (V : Matrix (Fin n) (Fin r) ℝ)
    (hV : V.transpose * V = 1) (x : Fin n → ℝ) :
    (V.transpose.mulVec x) ⬝ᵥ (V.transpose.mulVec x) ≤ x ⬝ᵥ x := by
  let p : Fin n → ℝ := V.mulVec (V.transpose.mulVec x)
  have hp_sq : p ⬝ᵥ p = (V.transpose.mulVec x) ⬝ᵥ (V.transpose.mulVec x) :=
    mulVec_dot_eq_of_semiOrth V hV _
  have hxp : x ⬝ᵥ p = (V.transpose.mulVec x) ⬝ᵥ (V.transpose.mulVec x) := by
    dsimp only [p]; rw [dotProduct_mulVec, ← Matrix.mulVec_transpose]
  have hperp_nn : 0 ≤ (x - p) ⬝ᵥ (x - p) := Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm p x] at hperp_nn
  linarith

/-- The polar factor `P = U Vᵀ` is always a spectral contraction (`‖P‖_op ≤ 1`). -/
theorem polarFactor_opNorm_le_one {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ)
    (V : Matrix (Fin n) (Fin r) ℝ) (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) :
    ‖matToCLM (polarFactor U V)‖ ≤ 1 := by
  rw [matOpNorm_le_iff_isOpNormLe _ zero_le_one]
  intro x
  rw [one_pow, one_mul, polarFactor, ← Matrix.mulVec_mulVec,
    mulVec_dot_eq_of_semiOrth U hU (V.transpose.mulVec x)]
  exact transpose_mulVec_dot_le_of_semiOrth V hV x

/-- Whenever `0 < r`, the polar factor `P = U Vᵀ` has exact spectral operator norm `‖P‖_op = 1`. -/
theorem polarFactor_opNorm_eq_one {m n r : ℕ} (hr : 0 < r)
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) :
    ‖matToCLM (polarFactor U V)‖ = 1 := by
  refine le_antisymm (polarFactor_opNorm_le_one U V hU hV) ?_
  let e0 : Fin r → ℝ := fun k => if k = ⟨0, hr⟩ then 1 else 0
  let v0 : Fin n → ℝ := V.mulVec e0
  have he0_dot : e0 ⬝ᵥ e0 = 1 := by simp [dotProduct, e0]
  have hPv0 : (polarFactor U V).mulVec v0 = U.mulVec e0 := by
    dsimp only [polarFactor, v0]; rw [Matrix.mulVec_mulVec, Matrix.mul_assoc, hV, Matrix.mul_one]
  have hnorm_v0 : ‖WithLp.toLp 2 v0‖ = 1 := by
    have hsq : ‖WithLp.toLp 2 v0‖ ^ 2 = 1 := by
      rw [euclid_norm_sq_eq_dot]; exact (mulVec_dot_eq_of_semiOrth V hV e0).trans he0_dot
    nlinarith [norm_nonneg (WithLp.toLp 2 v0)]
  have hnorm_Pv0 : ‖matToCLM (polarFactor U V) (WithLp.toLp 2 v0)‖ = 1 := by
    have hsq : ‖matToCLM (polarFactor U V) (WithLp.toLp 2 v0)‖ ^ 2 = 1 := by
      rw [euclid_norm_sq_eq_dot, matToCLM_apply_ofLp, hPv0]
      exact (mulVec_dot_eq_of_semiOrth U hU e0).trans he0_dot
    nlinarith [norm_nonneg (matToCLM (polarFactor U V) (WithLp.toLp 2 v0))]
  simpa only [hnorm_v0, hnorm_Pv0, mul_one] using (matToCLM (polarFactor U V)).le_opNorm (WithLp.toLp 2 v0)

private theorem semiOrth_col_dot {m r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (i : Fin r) :
    (fun a => U a i) ⬝ᵥ (fun a => U a i) = 1 := by
  simpa [Matrix.mul_apply, Matrix.transpose_apply, dotProduct, Matrix.one_apply] using
    congrFun (congrFun hU i) i

private theorem entry_ut_delta_v_eq {m n r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (Δ : Matrix (Fin m) (Fin n) ℝ) (i : Fin r) :
    (U.transpose * Δ * V) i i = (fun a => U a i) ⬝ᵥ (Δ.mulVec fun b => V b i) := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.mulVec, dotProduct]
  calc ∑ x : Fin n, (∑ a : Fin m, U a i * Δ a x) * V x i
      = ∑ x : Fin n, ∑ a : Fin m, U a i * (Δ a x * V x i) :=
        Finset.sum_congr rfl fun _ _ => by rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => by ring
    _ = ∑ a : Fin m, ∑ x : Fin n, U a i * (Δ a x * V x i) := Finset.sum_comm
    _ = ∑ a : Fin m, U a i * ∑ x : Fin n, Δ a x * V x i :=
        Finset.sum_congr rfl fun _ _ => (Finset.mul_sum _ _ _).symm

private theorem diag_ut_delta_v_le_one {m n r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (Δ : Matrix (Fin m) (Fin n) ℝ) (hΔ : IsOpNormLe Δ 1) (i : Fin r) :
    (U.transpose * Δ * V) i i ≤ 1 := by
  rw [entry_ut_delta_v_eq]
  have hcs : ((fun a => U a i) ⬝ᵥ Δ.mulVec fun b => V b i) ^ 2 ≤
      ((fun a => U a i) ⬝ᵥ fun a => U a i) * ((Δ.mulVec fun b => V b i) ⬝ᵥ (Δ.mulVec fun b => V b i)) := by
    simpa [dotProduct, sq] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun a => U a i) (Δ.mulVec fun b => V b i)
  have hΔv : (Δ.mulVec fun b => V b i) ⬝ᵥ (Δ.mulVec fun b => V b i) ≤ 1 := by
    simpa only [one_pow, one_mul, semiOrth_col_dot V hV i] using hΔ (fun b => V b i)
  rw [semiOrth_col_dot U hU i, one_mul] at hcs
  nlinarith [sq_nonneg (((fun a => U a i) ⬝ᵥ Δ.mulVec fun b => V b i) - 1)]

/-- Trace inner product of an SVD matrix `G = U diag(σ) Vᵀ` with any `Δ` equals
`∑_i σ_i (Uᵀ Δ V)_{ii}`. -/
theorem trace_svd_transpose_mul {m n r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ)
    (Δ : Matrix (Fin m) (Fin n) ℝ) :
    ((svdMatrix U σ V).transpose * Δ).trace = ∑ i : Fin r, σ i * (U.transpose * Δ * V) i i := by
  have htr : ((svdMatrix U σ V).transpose * Δ).trace =
      (Matrix.diagonal σ * (U.transpose * Δ * V)).trace := by
    unfold svdMatrix
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose]
    calc (V * (Matrix.diagonal σ * U.transpose) * Δ).trace
        = (V * (Matrix.diagonal σ * (U.transpose * Δ))).trace := by simp only [Matrix.mul_assoc]
      _ = (Matrix.diagonal σ * (U.transpose * Δ) * V).trace := Matrix.trace_mul_comm _ _
      _ = (Matrix.diagonal σ * (U.transpose * Δ * V)).trace := by simp only [Matrix.mul_assoc]
  rw [htr]; simp only [Matrix.trace, Matrix.diag, Matrix.diagonal_mul]

/-- **Exact Spectral–Nuclear Dual Steepest Descent (Theorem 1 — Muon Polar Optimality):**
For ANY SVD-factored gradient `G = U diag(σ) Vᵀ` (`Uᵀ U = 1`, `Vᵀ V = 1`, `σ ≥ 0`):
1. Every unit-spectral-norm step `Δ` (`‖Δ‖_op ≤ 1`) satisfies `tr(Gᵀ Δ) ≤ ∑_i σ_i`;
2. The polar factor `P = U Vᵀ` is feasible (`‖P‖_op ≤ 1`, `= 1` when `r > 0`) and attains
   exact equality `tr(Gᵀ P) = ∑_i σ_i`;
3. **Strict Uniqueness on Active Frame:** If `∀ i, 0 < σ i`, ANY unit-op-norm maximizer `Δ`
   satisfies `Δ * V = U` (hence `Δ = U Vᵀ = P` uniquely whenever `V * Vᵀ = 1`). -/
theorem muon_polar_steepest_descent {m n r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) (hσ : ∀ i, 0 ≤ σ i) :
    let G := svdMatrix U σ V
    let P := polarFactor U V
    ‖matToCLM P‖ ≤ 1 ∧
      (G.transpose * P).trace = ∑ i : Fin r, σ i ∧
      (∀ Δ : Matrix (Fin m) (Fin n) ℝ, ‖matToCLM Δ‖ ≤ 1 →
        (G.transpose * Δ).trace ≤ ∑ i : Fin r, σ i) ∧
      ((∀ i, 0 < σ i) → ∀ Δ : Matrix (Fin m) (Fin n) ℝ, ‖matToCLM Δ‖ ≤ 1 →
        (G.transpose * Δ).trace = ∑ i : Fin r, σ i → Δ * V = U) := by
  intro G P
  have hP_trace : (G.transpose * P).trace = ∑ i : Fin r, σ i := by
    rw [trace_svd_transpose_mul]
    have hmid : U.transpose * P * V = 1 := by
      dsimp only [P, polarFactor]
      calc U.transpose * (U * V.transpose) * V = (U.transpose * U) * (V.transpose * V) := by simp only [Matrix.mul_assoc]
        _ = 1 := by rw [hU, hV, Matrix.one_mul]
    rw [hmid]; simp only [Matrix.one_apply_eq, mul_one]
  refine ⟨polarFactor_opNorm_le_one U V hU hV, hP_trace, fun Δ hΔ => ?_, fun hσ_pos Δ hΔ heq => ?_⟩
  · have hΔ' := (matOpNorm_le_iff_isOpNormLe Δ zero_le_one).mp hΔ
    rw [trace_svd_transpose_mul]
    exact Finset.sum_le_sum fun i _ => by nlinarith [hσ i, diag_ut_delta_v_le_one U V hU hV Δ hΔ' i]
  · have hΔ' := (matOpNorm_le_iff_isOpNormLe Δ zero_le_one).mp hΔ
    rw [trace_svd_transpose_mul] at heq
    have hdiff_zero : ∑ i : Fin r, σ i * (1 - (U.transpose * Δ * V) i i) = 0 := by
      have hrew : ∑ i : Fin r, σ i * (1 - (U.transpose * Δ * V) i i) =
          (∑ i : Fin r, σ i) - ∑ i : Fin r, σ i * (U.transpose * Δ * V) i i := by
        rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun _ _ => by ring
      linarith
    have hdiag_one : ∀ i : Fin r, (U.transpose * Δ * V) i i = 1 := fun i => by
      have hzero := (Finset.sum_eq_zero_iff_of_nonneg fun j _ =>
        mul_nonneg (hσ j) (sub_nonneg.mpr (diag_ut_delta_v_le_one U V hU hV Δ hΔ' j))).mp hdiff_zero i
        (Finset.mem_univ i)
      linarith [(mul_eq_zero.mp hzero).resolve_left (hσ_pos i).ne']
    ext a i
    let ui : Fin m → ℝ := fun x => U x i
    let vi : Fin n → ℝ := fun y => V y i
    have hui := semiOrth_col_dot U hU i
    have hinner : ui ⬝ᵥ Δ.mulVec vi = 1 := (entry_ut_delta_v_eq U V Δ i).symm.trans (hdiag_one i)
    have hvi : vi ⬝ᵥ vi = 1 := semiOrth_col_dot V hV i
    have hΔv : (Δ.mulVec vi) ⬝ᵥ (Δ.mulVec vi) ≤ 1 := by
      simpa only [one_pow, one_mul, hvi] using hΔ' vi
    have hsq_zero : (Δ.mulVec vi - ui) ⬝ᵥ (Δ.mulVec vi - ui) = 0 :=
      le_antisymm (by rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm (Δ.mulVec vi) ui]; linarith)
        (Finset.sum_nonneg fun _ _ => mul_self_nonneg _)
    have ha_zero := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => mul_self_nonneg _).mp hsq_zero a (Finset.mem_univ a)
    simpa [Matrix.mul_apply, Matrix.mulVec, dotProduct, ui, vi] using sub_eq_zero.mp (mul_self_eq_zero.mp ha_zero)

/-- Global uniqueness of the polar steepest-descent maximizer when `V` is square orthogonal
(`V * Vᵀ = 1`) and all singular values are strictly positive. -/
theorem muon_polar_steepest_descent_unique {m n : ℕ}
    (U : Matrix (Fin m) (Fin n) ℝ) (V : Matrix (Fin n) (Fin n) ℝ) (σ : Fin n → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) (hV' : V * V.transpose = 1)
    (hσ : ∀ i, 0 < σ i) {Δ : Matrix (Fin m) (Fin n) ℝ} (hΔ : ‖matToCLM Δ‖ ≤ 1)
    (hmax : ((svdMatrix U σ V).transpose * Δ).trace = ∑ i : Fin n, σ i) :
    Δ = polarFactor U V := by
  have hΔV := (muon_polar_steepest_descent U V σ hU hV (fun i => (hσ i).le)).2.2.2 hσ Δ hΔ hmax
  calc Δ = Δ * (V * V.transpose) := by rw [hV', Matrix.mul_one]
    _ = (Δ * V) * V.transpose := by simp only [Matrix.mul_assoc]
    _ = polarFactor U V := by rw [hΔV]; rfl

/-- **Direct Bridge to `LoRAGaugeOptimality`:**
Factoring `G = U diag(σ) Vᵀ` into balanced LoRA factors `B = U diag(√σ)`, `A = diag(√σ) Vᵀ`
achieves exact `loraCost B A = 2 * ∑ σ_i = 2 * tr(Gᵀ P)` matching the variational nuclear-norm
floor `LoRAGaugeOptimality.frobenius_sum_sub_two_trace_identity`. -/
theorem svd_polar_matches_lora_balanced_nuclear {m n r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) (hσ : ∀ i, 0 ≤ σ i) :
    let B : Matrix (Fin m) (Fin r) ℝ := U * Matrix.diagonal (fun i => Real.sqrt (σ i))
    let A : Matrix (Fin r) (Fin n) ℝ := Matrix.diagonal (fun i => Real.sqrt (σ i)) * V.transpose
    B * A = svdMatrix U σ V ∧
      B.transpose * B = A * A.transpose ∧
      loraCost B A = 2 * ((svdMatrix U σ V).transpose * polarFactor U V).trace := by
  intro B A
  have h := lora_nuclear_norm_attained U V hU hV σ hσ
  have hP := (muon_polar_steepest_descent U V σ hU hV hσ).2.1
  exact ⟨h.1, h.2.2.2.1, by linarith [h.2.2.2.2]⟩

/-- Squared Frobenius norm of an SVD-factored matrix equals `∑_i σ_i²`. -/
theorem svdMatrix_frobSq {m n r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) :
    frobSq (svdMatrix U σ V) = ∑ i : Fin r, (σ i) ^ 2 := by
  rw [frobSq_eq_trace_transpose_mul]
  unfold svdMatrix
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose]
  have htr : (V * (Matrix.diagonal σ * U.transpose) * (U * Matrix.diagonal σ * V.transpose)).trace =
      (Matrix.diagonal σ * Matrix.diagonal σ).trace := calc
    (V * (Matrix.diagonal σ * U.transpose) * (U * Matrix.diagonal σ * V.transpose)).trace
        = (V * (Matrix.diagonal σ * (U.transpose * U) * Matrix.diagonal σ) * V.transpose).trace := by simp only [Matrix.mul_assoc]
      _ = (V * (Matrix.diagonal σ * Matrix.diagonal σ) * V.transpose).trace := by rw [hU, Matrix.mul_one]
      _ = (V.transpose * (V * (Matrix.diagonal σ * Matrix.diagonal σ))).trace := Matrix.trace_mul_comm _ _
      _ = ((V.transpose * V) * (Matrix.diagonal σ * Matrix.diagonal σ)).trace := by simp only [Matrix.mul_assoc]
      _ = (Matrix.diagonal σ * Matrix.diagonal σ).trace := by rw [hV, Matrix.one_mul]
  rw [htr, Matrix.diagonal_mul_diagonal]
  simp only [Matrix.trace, Matrix.diag, Matrix.diagonal_apply_eq, sq]

/-- **Exact `√r` Nuclear-vs-Frobenius Speedup Sandwich:**
For `G = U diag(σ) Vᵀ` (`σ ≥ 0`), Muon's per-step inner product `∑ σ_i` satisfies
`‖G‖_F ≤ ∑ σ_i ≤ √r · ‖G‖_F` (attaining full `√r` speedup on isotropic spectra `σ_i = c`). -/
theorem nuclear_vs_frobenius_sqrt_ratio {m n r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) (hσ : ∀ i, 0 ≤ σ i) :
    Real.sqrt (frobSq (svdMatrix U σ V)) ≤ ∑ i : Fin r, σ i ∧
      ∑ i : Fin r, σ i ≤ Real.sqrt (r : ℝ) * Real.sqrt (frobSq (svdMatrix U σ V)) := by
  rw [svdMatrix_frobSq U V σ hU hV]
  have hsum_nn : 0 ≤ ∑ i : Fin r, σ i := Finset.sum_nonneg fun i _ => hσ i
  have hsq_nn : 0 ≤ ∑ i : Fin r, (σ i) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  constructor
  · have hle : ∑ i : Fin r, (σ i) ^ 2 ≤ (∑ i : Fin r, σ i) ^ 2 := calc
      ∑ i : Fin r, (σ i) ^ 2 ≤ ∑ i : Fin r, σ i * ∑ j : Fin r, σ j :=
        Finset.sum_le_sum fun i _ => by rw [sq]; exact mul_le_mul_of_nonneg_left (Finset.single_le_sum (fun j _ => hσ j) (Finset.mem_univ i)) (hσ i)
      _ = (∑ i : Fin r, σ i) ^ 2 := by rw [← Finset.sum_mul, sq]
    rw [← Real.sqrt_sq hsum_nn]; exact Real.sqrt_le_sqrt hle
  · have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin r)) (fun _ => (1 : ℝ)) σ
    simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at hcs
    have hsq_rhs : (Real.sqrt (r : ℝ) * Real.sqrt (∑ i : Fin r, (σ i) ^ 2)) ^ 2 = (r : ℝ) * ∑ i : Fin r, (σ i) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg r), Real.sq_sqrt hsq_nn]
    nlinarith [show 0 ≤ Real.sqrt (r : ℝ) * Real.sqrt (∑ i : Fin r, (σ i) ^ 2) by positivity,
      sq_nonneg (Real.sqrt (r : ℝ) * Real.sqrt (∑ i : Fin r, (σ i) ^ 2) - ∑ i : Fin r, σ i)]

end SpectralDualSteepestDescent

end

end SequenceOptim.Training.MuonSpectralNormGauge
