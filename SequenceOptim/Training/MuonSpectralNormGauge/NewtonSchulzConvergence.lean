import Mathlib
import SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
import SequenceOptim.Foundations.LoRANuclearNormAndOrbit
import SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
import SequenceOptim.Training.MuonSpectralNormGauge.SpectralPolarSteepestDescent

/-!
# Exact Newton–Schulz Polar Convergence (Scalar & Matrix Spectral Form)

Exact 3rd-order and 5th-order Newton–Schulz defect identities, 1-step basin capture
`(0, √3) → (0, 1]`, quadratic doubling and global convergence on `(0, √3)`, `O(m) × O(n)`
equivariance of matrix Newton–Schulz, and exact Frobenius convergence to the polar factor `U Vᵀ`.
-/

namespace SequenceOptim.Training.MuonSpectralNormGauge

open scoped BigOperators
open Matrix Finset Filter
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap

noncomputable section

section NewtonSchulzConvergence

/-- Standard 3rd-order Newton–Schulz scalar polar iteration `f(x) = (1/2) x (3 - x²)`. -/
def nsStep (x : ℝ) : ℝ :=
  (1 / 2 : ℝ) * x * (3 - x ^ 2)

/-- 5th-order (Muon-style) Newton–Schulz scalar polar iteration
`f₅(x) = (1/8) x (15 - 10 x² + 3 x⁴)` with exact cubic local contraction. -/
def nsStep5 (x : ℝ) : ℝ :=
  (1 / 8 : ℝ) * x * (15 - 10 * x ^ 2 + 3 * x ^ 4)

/-- Matrix Newton–Schulz polar iteration `X_{k+1} = (3/2) X_k - (1/2) X_k X_kᵀ X_k`. -/
def nsMatStep {m n : ℕ} (X : Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  ((3 / 2 : ℝ) • X) - ((1 / 2 : ℝ) • (X * X.transpose * X))

/-- **Exact 3rd-Order Newton–Schulz Defect Identity:**
`1 - f(x) = (1 - x)² (1 + x / 2)` identically for all `x : ℝ`. -/
theorem nsStep_one_sub (x : ℝ) : 1 - nsStep x = (1 - x) ^ 2 * (1 + x / 2) := by
  unfold nsStep; ring

/-- **Exact 5th-Order Cubic Defect Identity:**
`1 - f₅(x) = (1 - x)³ (1 + (9/8) x + (3/8) x²)` identically for all `x : ℝ`
(cubic convergence rate `0 ≤ 1 - f₅(x) ≤ (5/2) (1 - x)³` on `[0, 1]`). -/
theorem nsStep5_one_sub_cubic (x : ℝ) :
    1 - nsStep5 x = (1 - x) ^ 3 * (1 + (9 / 8 : ℝ) * x + (3 / 8 : ℝ) * x ^ 2) := by
  unfold nsStep5; ring

/-- **1-Step Basin Capture `(0, √3) → (0, 1]`:**
Every singular value in `(0, √3)` lands strictly inside `(0, 1]` after a single Newton–Schulz
step. -/
theorem nsStep_maps_Ioo_sqrt3_into_Ioc_one {x : ℝ} (hx0 : 0 < x) (hx3 : x < Real.sqrt 3) :
    0 < nsStep x ∧ nsStep x ≤ 1 := by
  have hxsq : x ^ 2 < 3 := by
    have h := pow_lt_pow_left₀ hx3 hx0.le two_ne_zero
    rwa [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)] at h
  exact ⟨by unfold nsStep; exact mul_pos (mul_pos (by norm_num) hx0) (by linarith),
    by linarith [nsStep_one_sub x, mul_nonneg (sq_nonneg (1 - x)) (show (0 : ℝ) ≤ 1 + x / 2 by linarith)]⟩

/-- **Quadratic Contraction & Monotonicity on `(0, 1]`:**
For `x ∈ (0, 1]`, `x ≤ f(x) ≤ 1` and `0 ≤ 1 - f(x) ≤ (3/2) (1 - x)²`. -/
theorem nsStep_contraction_on_Ioc {x : ℝ} (hx0 : 0 < x) (hx1 : x ≤ 1) :
    x ≤ nsStep x ∧ nsStep x ≤ 1 ∧ 0 ≤ 1 - nsStep x ∧ 1 - nsStep x ≤ (3 / 2 : ℝ) * (1 - x) ^ 2 := by
  have hdef := nsStep_one_sub x
  have hinc : nsStep x - x = (1 / 2 : ℝ) * x * (1 - x ^ 2) := by unfold nsStep; ring
  have hnn : 0 ≤ (1 - x) ^ 2 * (1 + x / 2) := mul_nonneg (sq_nonneg _) (by linarith)
  exact ⟨by nlinarith, by linarith, by linarith, by nlinarith [sq_nonneg (1 - x)]⟩

/-- Iterates starting in `(0, 1]` stay monotonically inside `[x, 1]`. -/
theorem nsStep_iter_mem_Icc {x : ℝ} (hx0 : 0 < x) (hx1 : x ≤ 1) (k : ℕ) :
    x ≤ nsStep^[k] x ∧ nsStep^[k] x ≤ 1 := by
  induction k with
  | zero => exact ⟨le_rfl, hx1⟩
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    have hstep := nsStep_contraction_on_Ioc (lt_of_lt_of_le hx0 ih.1) ih.2
    exact ⟨ih.1.trans hstep.1, hstep.2.1⟩

/-- **Super-Exponential Quadratic Doubling on `(0, 1]`:**
`(3/2) (1 - f^[k] x) ≤ ((3/2) (1 - x)) ^ (2 ^ k)` for every `k : ℕ`! -/
theorem nsStep_iter_quadratic_doubling {x : ℝ} (hx0 : 0 < x) (hx1 : x ≤ 1) (k : ℕ) :
    (3 / 2 : ℝ) * (1 - nsStep^[k] x) ≤ ((3 / 2 : ℝ) * (1 - x)) ^ (2 ^ k) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', pow_succ, pow_mul]
    have hmem := nsStep_iter_mem_Icc hx0 hx1 k
    have hstep := nsStep_contraction_on_Ioc (lt_of_lt_of_le hx0 hmem.1) hmem.2
    have h1 : (3 / 2 : ℝ) * (1 - nsStep (nsStep^[k] x)) ≤ ((3 / 2 : ℝ) * (1 - nsStep^[k] x)) ^ 2 := by
      nlinarith [hstep.2.2.2]
    have h2 := pow_le_pow_left₀ (show (0 : ℝ) ≤ (3 / 2 : ℝ) * (1 - nsStep^[k] x) by linarith [hmem.2]) ih 2
    exact h1.trans (by simpa [pow_mul] using h2)

/-- Unconditional geometric error bound on `(0, 1]`:
`0 ≤ 1 - f^[k] x ≤ (1 - x / 2)^k * (1 - x)`. -/
theorem nsStep_iter_geom_bound {x : ℝ} (hx0 : 0 < x) (hx1 : x ≤ 1) (k : ℕ) :
    0 ≤ 1 - nsStep^[k] x ∧ 1 - nsStep^[k] x ≤ (1 - x / 2) ^ k * (1 - x) := by
  induction k with
  | zero => simp [hx1]
  | succ k ih =>
    rw [Function.iterate_succ_apply', pow_succ']
    have hmem := nsStep_iter_mem_Icc hx0 hx1 k
    have hstep := nsStep_contraction_on_Ioc (lt_of_lt_of_le hx0 hmem.1) hmem.2
    have hfac_le : (1 - nsStep^[k] x) * (1 + nsStep^[k] x / 2) ≤ 1 - x / 2 := by
      have : (1 - nsStep^[k] x) * (1 + nsStep^[k] x / 2) = 1 - nsStep^[k] x / 2 - (nsStep^[k] x) ^ 2 / 2 := by ring
      nlinarith [hmem.1, sq_nonneg (nsStep^[k] x)]
    have hstep_le : 1 - nsStep (nsStep^[k] x) ≤ (1 - x / 2) * (1 - nsStep^[k] x) := by
      rw [nsStep_one_sub, show (1 - nsStep^[k] x) ^ 2 * (1 + nsStep^[k] x / 2) =
        ((1 - nsStep^[k] x) * (1 + nsStep^[k] x / 2)) * (1 - nsStep^[k] x) by ring]
      exact mul_le_mul_of_nonneg_right hfac_le ih.1
    refine ⟨hstep.2.2.1, hstep_le.trans ?_⟩
    calc (1 - x / 2) * (1 - nsStep^[k] x)
        ≤ (1 - x / 2) * ((1 - x / 2) ^ k * (1 - x)) := mul_le_mul_of_nonneg_left ih.2 (by linarith)
      _ = (1 - x / 2) * (1 - x / 2) ^ k * (1 - x) := by ring

/-- **Global Scalar Newton–Schulz Convergence on the Entire Open Basin `(0, √3)`:**
`∀ x ∈ (0, √3), Filter.Tendsto (fun k => nsStep^[k] x) atTop (nhds 1)`. -/
theorem nsStep_iter_tendsto_one {x : ℝ} (hx0 : 0 < x) (hx3 : x < Real.sqrt 3) :
    Tendsto (fun k => nsStep^[k] x) atTop (nhds 1) := by
  have ⟨hy0, hy1⟩ := nsStep_maps_Ioo_sqrt3_into_Ioc_one hx0 hx3
  set y : ℝ := nsStep x
  have hpow : Tendsto (fun k : ℕ => (1 - y / 2) ^ k * (1 - y)) atTop (nhds 0) := by
    simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith) (by linarith)).mul_const (1 - y)
  have hshift := squeeze_zero (fun k => (nsStep_iter_geom_bound hy0 hy1 k).1)
    (fun k => (nsStep_iter_geom_bound hy0 hy1 k).2) hpow
  have hlim_y : Tendsto (fun k : ℕ => nsStep^[k] y) atTop (nhds 1) := by
    simpa only [sub_sub_cancel, sub_zero] using (tendsto_const_nhds (x := (1 : ℝ))).sub hshift
  rw [← tendsto_add_atTop_iff_nat 1,
    show (fun k : ℕ => nsStep^[k + 1] x) = fun k => nsStep^[k] y from funext fun k => Function.iterate_succ_apply _ _ _]
  exact hlim_y

/-- Every finite Newton–Schulz matrix iterate is strictly `O(m) × O(n)`-equivariant! -/
theorem nsMatStep_orthogonal_equivariant {m n : ℕ}
    (Q₁ : Matrix (Fin m) (Fin m) ℝ) (Q₂ : Matrix (Fin n) (Fin n) ℝ)
    (hQ₁ : Q₁.transpose * Q₁ = 1) (hQ₂ : Q₂.transpose * Q₂ = 1)
    (X : Matrix (Fin m) (Fin n) ℝ) :
    nsMatStep (Q₁ * X * Q₂.transpose) = Q₁ * nsMatStep X * Q₂.transpose := by
  unfold nsMatStep
  have hcube : (Q₁ * X * Q₂.transpose) * (Q₁ * X * Q₂.transpose).transpose * (Q₁ * X * Q₂.transpose) =
      Q₁ * (X * X.transpose * X) * Q₂.transpose := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose]
    calc (Q₁ * X * Q₂.transpose) * (Q₂ * (X.transpose * Q₁.transpose)) * (Q₁ * X * Q₂.transpose)
        = Q₁ * X * (Q₂.transpose * Q₂) * X.transpose * (Q₁.transpose * Q₁) * X * Q₂.transpose := by simp only [Matrix.mul_assoc]
      _ = Q₁ * (X * X.transpose * X) * Q₂.transpose := by rw [hQ₂, hQ₁, Matrix.mul_one, Matrix.mul_one]; simp only [Matrix.mul_assoc]
  rw [hcube, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_smul, Matrix.smul_mul]

/-- Matrix Newton–Schulz acts entrywise by `nsStep` on singular values of `U diag(s) Vᵀ`. -/
theorem nsMatStep_svd_eq {m n r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (s : Fin r → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) :
    nsMatStep (svdMatrix U s V) = svdMatrix U (fun i => nsStep (s i)) V := by
  unfold nsMatStep svdMatrix
  have hcube : (U * Matrix.diagonal s * V.transpose) * (U * Matrix.diagonal s * V.transpose).transpose *
      (U * Matrix.diagonal s * V.transpose) = U * Matrix.diagonal (fun i => (s i) ^ 3) * V.transpose := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.diagonal_transpose]
    calc (U * Matrix.diagonal s * V.transpose) * (V * (Matrix.diagonal s * U.transpose)) * (U * Matrix.diagonal s * V.transpose)
        = U * Matrix.diagonal s * (V.transpose * V) * Matrix.diagonal s * (U.transpose * U) *
            Matrix.diagonal s * V.transpose := by simp only [Matrix.mul_assoc]
      _ = U * (Matrix.diagonal s * Matrix.diagonal s * Matrix.diagonal s) * V.transpose := by
          rw [hV, hU, Matrix.mul_one, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = U * Matrix.diagonal (fun i => (s i) ^ 3) * V.transpose := by
          rw [Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]; congr 3; exact funext fun _ => by ring
  have hsmul : ∀ (c : ℝ) (d : Fin r → ℝ),
      c • (U * Matrix.diagonal d * V.transpose) = U * Matrix.diagonal (fun i => c * d i) * V.transpose := fun c d => by
    rw [← Matrix.smul_mul, ← Matrix.mul_smul]; congr 2; ext i j; by_cases h : i = j <;> simp [h]
  rw [hcube, hsmul, hsmul, ← Matrix.sub_mul, ← Matrix.mul_sub]
  congr 2; ext i j
  by_cases h : i = j
  · subst h; simp only [Matrix.sub_apply, Matrix.diagonal_apply_eq, nsStep]; ring
  · simp [h]

/-- Exact `k`-th iterate of matrix Newton–Schulz on an SVD-factored matrix. -/
theorem nsMatStep_iter_svd_eq {m n r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (s : Fin r → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) (k : ℕ) :
    nsMatStep^[k] (svdMatrix U s V) = svdMatrix U (fun i => nsStep^[k] (s i)) V := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', ih, nsMatStep_svd_eq U V _ hU hV]
    congr 1; exact funext fun i => (Function.iterate_succ_apply' _ _ _).symm

/-- **Exact Matrix Newton–Schulz Convergence to the Polar Factor (Theorem 3):**
For ANY `X₀ = U diag(s) Vᵀ` with `Uᵀ U = 1`, `Vᵀ V = 1`, and `∀ i, 0 < s_i < √3`,
`frobSq (nsMatStep^[k] X₀ - U Vᵀ) = ∑_i (nsStep^[k] s_i - 1)² → 0` as `k → ∞`! -/
theorem nsMatStep_iter_tendsto_polar {m n r : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (s : Fin r → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin r, 0 < s i ∧ s i < Real.sqrt 3) :
    Tendsto (fun k => frobSq (nsMatStep^[k] (svdMatrix U s V) - polarFactor U V))
      atTop (nhds 0) := by
  have hfrob : ∀ k : ℕ, frobSq (nsMatStep^[k] (svdMatrix U s V) - polarFactor U V) =
      ∑ i : Fin r, (nsStep^[k] (s i) - 1) ^ 2 := fun k => by
    rw [nsMatStep_iter_svd_eq U V s hU hV k]
    have hdiff : svdMatrix U (fun i => nsStep^[k] (s i)) V - polarFactor U V =
        svdMatrix U (fun i => nsStep^[k] (s i) - 1) V := by
      unfold svdMatrix polarFactor
      rw [show U * V.transpose = U * Matrix.diagonal (fun _ : Fin r => (1 : ℝ)) * V.transpose by
        rw [Matrix.diagonal_one, Matrix.mul_one], ← Matrix.sub_mul, ← Matrix.mul_sub]
      congr 2; ext i j; by_cases h : i = j <;> simp [h]
    rw [hdiff, svdMatrix_frobSq U V _ hU hV]
  simp_rw [hfrob]
  have hterm : ∀ i : Fin r, Tendsto (fun k => (nsStep^[k] (s i) - 1) ^ 2) atTop (nhds 0) := fun i => by
    simpa using ((nsStep_iter_tendsto_one (hs i).1 (hs i).2).sub (tendsto_const_nhds (x := (1 : ℝ)))).pow 2
  simpa using tendsto_finsetSum (Finset.univ : Finset (Fin r)) fun i _ => hterm i

end NewtonSchulzConvergence

end

end SequenceOptim.Training.MuonSpectralNormGauge
