import Mathlib
import AlgebraicInference.Foundations.UnitSumGates
import AlgebraicInference.Foundations.ParityCollapseAndMatrix
import AlgebraicInference.Foundations.GaugeOptimality
import SequenceOptim.Foundations.NonBilinearityObstruction
import SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram

/-!
# Variational Nuclear-Norm Floor, Rank-1 Bridge & Unbounded `GL(r)` Orbit Amplification

Proves the elementary variational nuclear-norm identity and lower bound, exact balanced-SVD
attainment, rank-1 specialization to `SwiGLUEvenBilinear.balanced_gauge_edit_cost_min`, and
unbounded `GL(r)` orbit cost amplification and surjective factor-norm ratio (`PRISM 2606.00944`).
-/

namespace SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram

set_option autoImplicit false

open scoped BigOperators
open Matrix
open AlgebraicInference.Foundations.UnitSumGates
open AlgebraicInference.Foundations.ParityCollapseAndMatrix
open AlgebraicInference.Foundations.GaugeOptimality
open SequenceOptim.Foundations.NonBilinearityObstruction

section NuclearNormFloor

/-- Projection contraction helper: if `Uᵀ U = 1`, then `‖B‖_F² = ‖Uᵀ B‖_F² + ‖B - U (Uᵀ B)‖_F²`
(hence `‖Uᵀ B‖_F² ≤ ‖B‖_F²`). -/
theorem frobSq_eq_proj_add_perp {m r k : ℕ}
    (U : Matrix (Fin m) (Fin k) ℝ) (B : Matrix (Fin m) (Fin r) ℝ)
    (hU : U.transpose * U = 1) :
    frobSq B = frobSq (U.transpose * B) + frobSq (B - U * (U.transpose * B)) := by
  have h1 : frobSq (B - U * (U.transpose * B)) = frobSq B - frobSq (U.transpose * B) := by
    rw [frobSq_eq_trace_transpose_mul (B - U * (U.transpose * B)),
      frobSq_eq_trace_transpose_mul B, frobSq_eq_trace_transpose_mul (U.transpose * B),
      ← Matrix.trace_sub]
    congr 1
    rw [Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub,
      Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
    have hmid : B.transpose * U * U.transpose * (U * (U.transpose * B)) =
        B.transpose * U * (U.transpose * B) := by
      calc B.transpose * U * U.transpose * (U * (U.transpose * B))
          = B.transpose * U * ((U.transpose * U) * (U.transpose * B)) := by simp only [Matrix.mul_assoc]
        _ = B.transpose * U * (U.transpose * B) := by rw [hU, Matrix.one_mul]
    rw [hmid]; simp only [Matrix.mul_assoc]; abel
  linarith

/-- **Elementary Variational Nuclear-Norm Identity & Lower Bound (`Srebro 2004`, `#229`):**
For ANY factorization `B, A` and ANY semi-orthogonal pair `U` (`Uᵀ U = 1`), `V` (`Vᵀ V = 1`):
`‖B‖_F² + ‖A‖_F² - 2 tr(Uᵀ (B * A) V) = ‖Uᵀ B - Vᵀ Aᵀ‖_F² + ‖B - U (Uᵀ B)‖_F² + ‖Aᵀ - V (Vᵀ Aᵀ)‖_F² ≥ 0`. -/
theorem frobenius_sum_sub_two_trace_identity {m r n k : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (U : Matrix (Fin m) (Fin k) ℝ) (V : Matrix (Fin n) (Fin k) ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) :
    loraCost B A - 2 * (U.transpose * (B * A) * V).trace =
      frobSq (U.transpose * B - V.transpose * A.transpose) +
        frobSq (B - U * (U.transpose * B)) +
        frobSq (A.transpose - V * (V.transpose * A.transpose)) := by
  have hB := frobSq_eq_proj_add_perp U B hU
  have hA := frobSq_eq_proj_add_perp V A.transpose hV
  rw [frobSq_transpose] at hA
  have hsq : frobSq (U.transpose * B - V.transpose * A.transpose) =
      frobSq (U.transpose * B) + frobSq (V.transpose * A.transpose) -
        2 * (U.transpose * (B * A) * V).trace := by
    rw [frobSq_eq_trace_mul_transpose (U.transpose * B - V.transpose * A.transpose),
      frobSq_eq_trace_mul_transpose (U.transpose * B),
      frobSq_eq_trace_mul_transpose (V.transpose * A.transpose),
      Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub,
      Matrix.trace_sub, Matrix.trace_sub, Matrix.trace_sub]
    have hcross1 : ((U.transpose * B) * (V.transpose * A.transpose).transpose).trace =
        (U.transpose * (B * A) * V).trace := by
      rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_transpose]
      simp only [Matrix.mul_assoc]
    have hcross2 : ((V.transpose * A.transpose) * (U.transpose * B).transpose).trace =
        (U.transpose * (B * A) * V).trace := by
      rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_transpose]; exact hcross1
    rw [hcross1, hcross2]; ring
  unfold loraCost; linarith

/-- **Variational Nuclear-Norm Lower Bound (`2 ‖B * A‖_* ≤ ‖B‖_F² + ‖A‖_F²`):**
For EVERY factorization `B * A` and EVERY semi-orthogonal pair `Uᵀ U = 1, Vᵀ V = 1`,
`2 * tr(Uᵀ (B * A) V) ≤ ‖B‖_F² + ‖A‖_F²`. -/
theorem lora_nuclear_norm_variational_bound {m r n k : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (U : Matrix (Fin m) (Fin k) ℝ) (V : Matrix (Fin n) (Fin k) ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) :
    2 * (U.transpose * (B * A) * V).trace ≤ loraCost B A := by
  have hid := frobenius_sum_sub_two_trace_identity B A U V hU hV
  linarith [frobSq_nonneg (U.transpose * B - V.transpose * A.transpose),
    frobSq_nonneg (B - U * (U.transpose * B)),
    frobSq_nonneg (A.transpose - V * (V.transpose * A.transpose))]

/-- **Exact Nuclear-Norm Attainment by Balanced SVD Factorization:**
Given singular values `σ : Fin r → ℝ` (`σ i ≥ 0`) and semi-orthogonal `U, V` (`Uᵀ U = 1`, `Vᵀ V = 1`),
setting `B = U * diag(√σ)` and `A = diag(√σ) * Vᵀ` gives:
1. `B * A = U * diag(σ) * Vᵀ`,
2. Balanced Gram `Bᵀ * B = diag(σ) = A * Aᵀ`,
3. Exact attainment `loraCost B A = 2 * ∑ i, σ i`! -/
theorem lora_nuclear_norm_attained {m r n : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (σ : Fin r → ℝ) (hσ : ∀ i, 0 ≤ σ i) :
    let B := U * Matrix.diagonal (fun i => Real.sqrt (σ i))
    let A := Matrix.diagonal (fun i => Real.sqrt (σ i)) * V.transpose
    B * A = U * Matrix.diagonal σ * V.transpose ∧
    B.transpose * B = Matrix.diagonal σ ∧
    A * A.transpose = Matrix.diagonal σ ∧
    B.transpose * B = A * A.transpose ∧
    loraCost B A = 2 * ∑ i : Fin r, σ i := by
  intro B A
  let D : Matrix (Fin r) (Fin r) ℝ := Matrix.diagonal (fun i => Real.sqrt (σ i))
  have hsq : D * D = Matrix.diagonal σ := by
    rw [Matrix.diagonal_mul_diagonal]; congr 1; exact funext fun i => Real.mul_self_sqrt (hσ i)
  have hprod : B * A = U * Matrix.diagonal σ * V.transpose := by
    change (U * D) * (D * V.transpose) = _; rw [Matrix.mul_assoc, ← Matrix.mul_assoc D D, hsq, ← Matrix.mul_assoc]
  have hBtB : B.transpose * B = Matrix.diagonal σ := by
    change (U * D).transpose * (U * D) = _
    rw [Matrix.transpose_mul, Matrix.diagonal_transpose, Matrix.mul_assoc, ← Matrix.mul_assoc U.transpose U,
      hU, Matrix.one_mul, hsq]
  have hAAt : A * A.transpose = Matrix.diagonal σ := by
    change (D * V.transpose) * (D * V.transpose).transpose = _
    rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose,
      Matrix.mul_assoc, ← Matrix.mul_assoc V.transpose V, hV, Matrix.one_mul, hsq]
  have hcost : loraCost B A = 2 * ∑ i : Fin r, σ i := by
    unfold loraCost; rw [frobSq_eq_trace_transpose_mul B, frobSq_eq_trace_mul_transpose A,
      hBtB, hAAt, Matrix.trace_diagonal]; ring
  exact ⟨hprod, hBtB, hAAt, hBtB.trans hAAt.symm, hcost⟩

/-- **Rank-1 Bridge to `SwiGLUEvenBilinear.balanced_gauge_edit_cost_min`:**
For `r = 1`, representing column `d : EuclideanSpace ℝ (Fin m)` and row `u : EuclideanSpace ℝ (Fin n)`
as `m × 1` and `1 × n` matrices, scalar gauge scaling `α ≠ 0` gives
`loraCost (B * α⁻¹) (α * A) = SwiGLUEvenBilinear.gaugeEditCost α u d ≥ 2 ‖u‖ ‖d‖`! -/
theorem lora_rank1_matches_balanced_gauge {m n : ℕ}
    (u : EuclideanSpace ℝ (Fin n)) (d : EuclideanSpace ℝ (Fin m))
    (α : ℝ) (hα : α ≠ 0) :
    let B : Matrix (Fin m) (Fin 1) ℝ := fun i _ => d i
    let A : Matrix (Fin 1) (Fin n) ℝ := fun _ j => u j
    let G : (Matrix (Fin 1) (Fin 1) ℝ)ˣ :=
      { val := fun _ _ => α⁻¹
        inv := fun _ _ => α
        val_inv := by ext i j; fin_cases i; fin_cases j; simp [Matrix.mul_apply, inv_mul_cancel₀ hα]
        inv_val := by ext i j; fin_cases i; fin_cases j; simp [Matrix.mul_apply, mul_inv_cancel₀ hα] }
    loraCost (B * G.val) (G.inv * A) = gaugeEditCost α u d ∧
      2 * (‖u‖ * ‖d‖) ≤ loraCost (B * G.val) (G.inv * A) := by
  intro B A G
  have hnorm_d : ‖α⁻¹ • d‖ ^ 2 = frobSq (B * G.val) := by
    rw [EuclideanSpace.norm_sq_eq]; unfold frobSq
    simp only [Fin.sum_univ_one, B, G, Matrix.mul_apply, PiLp.smul_apply, smul_eq_mul,
      Real.norm_eq_abs, sq_abs]
    exact Finset.sum_congr rfl fun _ _ => by ring
  have hnorm_u : ‖α • u‖ ^ 2 = frobSq (G.inv * A) := by
    rw [EuclideanSpace.norm_sq_eq]; unfold frobSq
    simp only [Fin.sum_univ_one, A, G, Matrix.mul_apply, PiLp.smul_apply, smul_eq_mul,
      Real.norm_eq_abs, sq_abs]
  have heq : loraCost (B * G.val) (G.inv * A) = gaugeEditCost α u d := by
    unfold loraCost gaugeEditCost; rw [← hnorm_d, ← hnorm_u, add_comm]
  exact ⟨heq, heq ▸ gaugeEditCost_ge_two_mul hα u d⟩

end NuclearNormFloor

section UnboundedOrbit

/-- Scalar gauge unit `c • I_r ∈ GL(r, ℝ)` (`c ≠ 0`). -/
noncomputable def scalarUnit {r : ℕ} (c : ℝ) (hc : c ≠ 0) : (Matrix (Fin r) (Fin r) ℝ)ˣ where
  val := c • (1 : Matrix (Fin r) (Fin r) ℝ)
  inv := c⁻¹ • (1 : Matrix (Fin r) (Fin r) ℝ)
  val_inv := by rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul, mul_inv_cancel₀ hc, one_smul]
  inv_val := by rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul, inv_mul_cancel₀ hc, one_smul]

theorem frobSq_smul {p q : ℕ} (c : ℝ) (M : Matrix (Fin p) (Fin q) ℝ) :
    frobSq (c • M) = c ^ 2 * frobSq M := by
  unfold frobSq; simp only [Matrix.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]

/-- **Unbounded `GL(r)` Orbit Amplification (`PRISM` `2606.00944`):**
For ANY nonzero LoRA update `B * A ≠ 0` and ANY threshold `M : ℝ`, there exists `G ∈ GL(r, ℝ)`
producing the EXACT SAME update `(B * G) * (G⁻¹ * A) = B * A` while pushing
`loraCost (B * G) (G⁻¹ * A) > M`! -/
theorem lora_orbit_unbounded {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hne : B * A ≠ 0) (M : ℝ) :
    ∃ G : (Matrix (Fin r) (Fin r) ℝ)ˣ,
      (B * G.val) * (G.inv * A) = B * A ∧
      M < loraCost (B * G.val) (G.inv * A) := by
  have hBpos : 0 < frobSq B := frobSq_pos_of_ne_zero fun h => hne (by rw [h, Matrix.zero_mul])
  let c : ℝ := 1 + |M| / frobSq B
  have hc_ge1 : 1 ≤ c := by dsimp only [c]; linarith [div_nonneg (abs_nonneg M) hBpos.le]
  refine ⟨scalarUnit c (by linarith), lora_gl_gauge_invariant B A _, ?_⟩
  unfold loraCost scalarUnit
  simp only [Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, Matrix.one_mul, frobSq_smul]
  have hc_sq : c ≤ c ^ 2 := by nlinarith
  have h1 : c * frobSq B = frobSq B + |M| := by dsimp only [c]; field_simp [hBpos.ne']
  nlinarith [le_abs_self M, mul_nonneg (sq_nonneg c⁻¹) (frobSq_nonneg A)]

/-- **Unbounded Factor-Norm Ratio Along the Same LoRA Orbit:**
For any `B * A ≠ 0` and any target ratio `R > 0`, there exists `G ∈ GL(r, ℝ)` with
`(B * G) * (G⁻¹ * A) = B * A` and `frobSq (B * G) / frobSq (G⁻¹ * A) = R`. -/
theorem lora_orbit_ratio_surjective {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hne : B * A ≠ 0) {R : ℝ} (hR : 0 < R) :
    ∃ G : (Matrix (Fin r) (Fin r) ℝ)ˣ,
      (B * G.val) * (G.inv * A) = B * A ∧
      frobSq (B * G.val) / frobSq (G.inv * A) = R := by
  have hBpos : 0 < frobSq B := frobSq_pos_of_ne_zero fun h => hne (by rw [h, Matrix.zero_mul])
  have hApos : 0 < frobSq A := frobSq_pos_of_ne_zero fun h => hne (by rw [h, Matrix.mul_zero])
  let t : ℝ := Real.sqrt (R * frobSq A / frobSq B)
  have ht_pos : 0 < t := Real.sqrt_pos.mpr (div_pos (mul_pos hR hApos) hBpos)
  let c : ℝ := Real.sqrt t
  have hc_pos : 0 < c := Real.sqrt_pos.mpr ht_pos
  have hc_sq : c ^ 2 = t := Real.sq_sqrt ht_pos.le
  have ht_sq : t ^ 2 = R * frobSq A / frobSq B := Real.sq_sqrt (by positivity)
  refine ⟨scalarUnit c hc_pos.ne', lora_gl_gauge_invariant B A _, ?_⟩
  unfold scalarUnit
  simp only [Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, Matrix.one_mul, frobSq_smul, inv_pow, hc_sq]
  calc t * frobSq B / (t⁻¹ * frobSq A) = t ^ 2 * frobSq B / frobSq A := by field_simp [ht_pos.ne', hApos.ne']
    _ = (R * frobSq A / frobSq B) * frobSq B / frobSq A := by rw [ht_sq]
    _ = R := by field_simp [hBpos.ne', hApos.ne']

end UnboundedOrbit

end SequenceOptim.Foundations.LoRANuclearNormAndOrbit
