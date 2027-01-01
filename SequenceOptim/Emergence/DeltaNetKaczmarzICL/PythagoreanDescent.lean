import Mathlib
import AlgebraicInference.Foundations.ControlFlipLaw

/-!
# Kaczmarz–DeltaNet ICL: Frobenius Geometry & Exact Pythagorean Descent

Frobenius inner product / norm primitives, the ungated DeltaNet / Kaczmarz update
`deltaKaczmarzStep`, the row-wise bridge to `ControlFlipLaw.eraseWrite`, general and
normalized Kaczmarz (`arXiv:2605.08587`) Pythagorean error descent identities, the exact
`0 ≤ β ≤ 2` contraction window, unique steepest descent at `β = 1`, and the `β = 2`
Householder reflection isometry.
-/

namespace SequenceOptim.Emergence.DeltaNetKaczmarzICL

open scoped BigOperators Matrix
open Matrix Finset
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AlgebraicInference.Foundations.ControlFlipLaw

section PythagoreanDescent

/-- Frobenius inner product `⟨A, B⟩_F = ∑_{i,j} A_{ij} B_{ij}` on real matrices. -/
def frobInner {dv dk : ℕ} (A B : Matrix (Fin dv) (Fin dk) ℝ) : ℝ :=
  ∑ i : Fin dv, ∑ j : Fin dk, A i j * B i j

/-- Squared Frobenius norm `‖A‖_F² = ∑_{i,j} A_{ij}²` on real matrices. -/
def frobNormSq {dv dk : ℕ} (A : Matrix (Fin dv) (Fin dk) ℝ) : ℝ :=
  ∑ i : Fin dv, ∑ j : Fin dk, (A i j) ^ 2

/-- Ungated DeltaNet / Kaczmarz associative-memory update:
`S' = S + β • (v - S *ᵥ k) ⊗ k`. -/
def deltaKaczmarzStep {dv dk : ℕ} (β : ℝ) (k : Fin dk → ℝ) (v : Fin dv → ℝ)
    (S : Matrix (Fin dv) (Fin dk) ℝ) : Matrix (Fin dv) (Fin dk) ℝ :=
  S + β • Matrix.vecMulVec (v - S.mulVec k) k

/-- Exact associative-memory interpolation predicate `∀ t, S *ᵥ k_t = v_t`. -/
def IsInterpolator {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ) (v : Fin m → Fin dv → ℝ)
    (S : Matrix (Fin dv) (Fin dk) ℝ) : Prop :=
  ∀ t : Fin m, S.mulVec (k t) = v t

theorem frobNormSq_nonneg {dv dk : ℕ} (A : Matrix (Fin dv) (Fin dk) ℝ) :
    0 ≤ frobNormSq A :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem frobNormSq_zero {dv dk : ℕ} :
    frobNormSq (0 : Matrix (Fin dv) (Fin dk) ℝ) = 0 := by
  simp [frobNormSq]

theorem frobNormSq_eq_zero_iff {dv dk : ℕ} (A : Matrix (Fin dv) (Fin dk) ℝ) :
    frobNormSq A = 0 ↔ A = 0 := by
  constructor
  · intro h
    ext i j
    have hi : ∑ j' : Fin dk, (A i j') ^ 2 = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg fun _ _ =>
        Finset.sum_nonneg fun _ _ => sq_nonneg _).mp h i (Finset.mem_univ i)
    exact sq_eq_zero_iff.mp
      ((Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp hi j (Finset.mem_univ j))
  · rintro rfl; exact frobNormSq_zero

theorem frobInner_comm {dv dk : ℕ} (A B : Matrix (Fin dv) (Fin dk) ℝ) :
    frobInner A B = frobInner B A :=
  Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_comm _ _

theorem frobNormSq_eq_sum_row_dot {dv dk : ℕ} (A : Matrix (Fin dv) (Fin dk) ℝ) :
    frobNormSq A = ∑ i : Fin dv, (A i) ⬝ᵥ (A i) :=
  Finset.sum_congr rfl fun _ _ => by simp only [dotProduct, sq]

theorem frobNormSq_eq_sum_row_euclid_sq {dv dk : ℕ} (A : Matrix (Fin dv) (Fin dk) ℝ) :
    frobNormSq A = ∑ i : Fin dv, ‖WithLp.toLp 2 (A i)‖ ^ 2 := by
  rw [frobNormSq_eq_sum_row_dot]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [EuclideanSpace.norm_sq_eq]
  simp only [Real.norm_eq_abs, sq_abs]
  simp only [dotProduct, sq]

theorem frobNormSq_add {dv dk : ℕ} (A B : Matrix (Fin dv) (Fin dk) ℝ) :
    frobNormSq (A + B) = frobNormSq A + 2 * frobInner A B + frobNormSq B := by
  simp only [frobNormSq, frobInner, Matrix.add_apply, add_sq, Finset.sum_add_distrib,
    Finset.mul_sum]
  ring_nf

theorem frobNormSq_sub {dv dk : ℕ} (A B : Matrix (Fin dv) (Fin dk) ℝ) :
    frobNormSq (A - B) = frobNormSq A - 2 * frobInner A B + frobNormSq B := by
  have hneg_in : frobInner A (-B) = -frobInner A B := by
    simp only [frobInner, Matrix.neg_apply, mul_neg, Finset.sum_neg_distrib]
  have hneg_sq : frobNormSq (-B) = frobNormSq B := by
    simp only [frobNormSq, Matrix.neg_apply, neg_sq]
  rw [sub_eq_add_neg, frobNormSq_add, hneg_in, hneg_sq]
  ring

theorem vecMulVec_mulVec_eq {m n : ℕ} (u : Fin m → ℝ) (v q : Fin n → ℝ) :
    (Matrix.vecMulVec u v).mulVec q = (v ⬝ᵥ q) • u := by
  ext i
  simp only [Matrix.mulVec, dotProduct, Matrix.vecMulVec_apply, Pi.smul_apply, smul_eq_mul,
    Finset.sum_mul]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- Equivalence with the DeltaNet generalized Householder matrix update form
`S' = S * (I - β k kᵀ) + β v kᵀ`. -/
theorem deltaKaczmarzStep_eq_householder_form {dv dk : ℕ} (β : ℝ) (k : Fin dk → ℝ)
    (v : Fin dv → ℝ) (S : Matrix (Fin dv) (Fin dk) ℝ) :
    deltaKaczmarzStep β k v S =
      S * (1 - β • Matrix.vecMulVec k k) + β • Matrix.vecMulVec v k := by
  ext i j
  simp only [deltaKaczmarzStep, Matrix.add_apply, Matrix.smul_apply, Matrix.sub_apply,
    Matrix.vecMulVec_apply, Pi.sub_apply, smul_eq_mul, Matrix.mul_sub, Matrix.mul_one,
    Matrix.mul_smul, Matrix.mul_apply, Matrix.mulVec, dotProduct]
  have hsum : ∑ x : Fin dk, S i x * (k x * k j) = (∑ x : Fin dk, S i x * k x) * k j := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => by ring
  rw [hsum]; ring

/-- **Exact Error Matrix Recurrence:**
For any consistent target `S*` (`S* *ᵥ k = v`),
`S' - S* = (S - S*) * (I - β k kᵀ)`. -/
theorem deltaKaczmarzStep_error_recurrence {dv dk : ℕ} (β : ℝ) (k : Fin dk → ℝ)
    (v : Fin dv → ℝ) (S S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hstar : S_star.mulVec k = v) :
    deltaKaczmarzStep β k v S - S_star =
      (S - S_star) * (1 - β • Matrix.vecMulVec k k) := by
  rw [Matrix.mul_sub, Matrix.mul_one, Matrix.mul_smul]
  ext i j
  have hv : v i = S_star.mulVec k i := (congrFun hstar i).symm
  simp only [deltaKaczmarzStep, Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply,
    Matrix.vecMulVec_apply, Pi.sub_apply, smul_eq_mul, Matrix.mul_apply, hv, Matrix.mulVec,
    dotProduct]
  have hsum : ∑ x : Fin dk, (S i x - S_star i x) * (k x * k j) =
      ((∑ x : Fin dk, S i x * k x) - ∑ x : Fin dk, S_star i x * k x) * k j := by
    rw [← Finset.sum_sub_distrib, Finset.sum_mul]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [hsum]; ring

/-- **Direct Row-Wise Bridge to `ControlFlipLaw.eraseWrite`:**
Under `S* *ᵥ k = v`, every output row `i` of the error matrix `S' - S*` evolves literally by
`ControlFlipLaw.eraseWrite (row_i(S - S*)) k β`. -/
theorem deltaKaczmarzStep_error_row_eq_eraseWrite {dv dk : ℕ} (β : ℝ) (k : Fin dk → ℝ)
    (v : Fin dv → ℝ) (S S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hstar : S_star.mulVec k = v) (i : Fin dv) :
    WithLp.toLp 2 ((deltaKaczmarzStep β k v S - S_star) i) =
      eraseWrite (WithLp.toLp 2 ((S - S_star) i)) (WithLp.toLp 2 k) β := by
  have hv : v i = S_star.mulVec k i := (congrFun hstar i).symm
  ext j
  simp only [eraseWrite, deltaKaczmarzStep, WithLp.ofLp_sub, WithLp.ofLp_smul,
    Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, Matrix.vecMulVec_apply,
    Pi.sub_apply, Pi.smul_apply, smul_eq_mul, hv, EuclideanSpace.inner_eq_star_dotProduct,
    star_trivial, Matrix.mulVec, dotProduct]
  have hinner : ∑ x : Fin dk, (S i x - S_star i x) * k x =
      (∑ x : Fin dk, S i x * k x) - ∑ x : Fin dk, S_star i x * k x := by
    rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun _ _ => by ring
  rw [hinner]; ring

/-- **General Key-Norm Pythagorean Kaczmarz–DeltaNet Descent Identity:**
For arbitrary `k : Fin dk → ℝ`, `β : ℝ`, and consistent target `S* *ᵥ k = v`:
`‖S' - S*‖_F² = ‖S - S*‖_F² - β (2 - β ‖k‖₂²) ‖(S - S*) k‖₂²`. -/
theorem deltaKaczmarzStep_pythagorean_descent_general {dv dk : ℕ} (β : ℝ) (k : Fin dk → ℝ)
    (v : Fin dv → ℝ) (S S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hstar : S_star.mulVec k = v) :
    frobNormSq (deltaKaczmarzStep β k v S - S_star) =
      frobNormSq (S - S_star) -
        β * (2 - β * (k ⬝ᵥ k)) * ((S - S_star).mulVec k ⬝ᵥ (S - S_star).mulVec k) := by
  set E := S - S_star
  set r := E.mulVec k
  have hsplit : deltaKaczmarzStep β k v S - S_star = E - β • Matrix.vecMulVec r k := by
    ext i j
    have hv : v i = S_star.mulVec k i := (congrFun hstar i).symm
    simp only [deltaKaczmarzStep, E, r, Matrix.sub_mulVec, Matrix.sub_apply, Matrix.add_apply,
      Matrix.smul_apply, Matrix.vecMulVec_apply, Pi.sub_apply, smul_eq_mul, hv]
    ring
  have hin : frobInner E (β • Matrix.vecMulVec r k) = β * (r ⬝ᵥ r) := by
    simp only [frobInner, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul, dotProduct,
      Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hr : ∑ j : Fin dk, E i j * k j = r i := rfl
    calc ∑ j : Fin dk, E i j * (β * (r i * k j))
        = β * r i * ∑ j : Fin dk, E i j * k j := by
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
      _ = β * (r i * r i) := by rw [hr]; ring
  have hsq : frobNormSq (β • Matrix.vecMulVec r k) = β ^ 2 * (k ⬝ᵥ k) * (r ⬝ᵥ r) := by
    simp only [frobNormSq, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul, dotProduct]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    calc ∑ j : Fin dk, (β * (r i * k j)) ^ 2
        = (β ^ 2 * (r i * r i)) * ∑ j : Fin dk, k j * k j := by
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
      _ = β ^ 2 * (∑ j : Fin dk, k j * k j) * (r i * r i) := by ring
  rw [hsplit, frobNormSq_sub, hin, hsq]
  ring

/-- **Normalized Kaczmarz Step Identity (*Kaczmarz Linear Attention*, `arXiv:2605.08587`):**
For any nonzero key (`k ⬝ᵥ k ≠ 0`) with step size `β = η / (k ⬝ᵥ k)`:
`‖S' - S*‖_F² = ‖S - S*‖_F² - (η (2 - η) / ‖k‖₂²) ‖(S - S*) k‖₂²`. -/
theorem deltaKaczmarzStep_normalized_kaczmarz_descent {dv dk : ℕ} (η : ℝ) (k : Fin dk → ℝ)
    (v : Fin dv → ℝ) (S S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : k ⬝ᵥ k ≠ 0) (hstar : S_star.mulVec k = v) :
    frobNormSq (deltaKaczmarzStep (η / (k ⬝ᵥ k)) k v S - S_star) =
      frobNormSq (S - S_star) -
        (η * (2 - η) / (k ⬝ᵥ k)) * ((S - S_star).mulVec k ⬝ᵥ (S - S_star).mulVec k) := by
  rw [deltaKaczmarzStep_pythagorean_descent_general (η / (k ⬝ᵥ k)) k v S S_star hstar]
  have hcoef : (η / (k ⬝ᵥ k)) * (2 - (η / (k ⬝ᵥ k)) * (k ⬝ᵥ k)) = η * (2 - η) / (k ⬝ᵥ k) := by
    field_simp [hk]
  rw [hcoef]

/-- **Exact Unit-Key Pythagorean Frobenius Descent (Theorem 1):**
For unit key `k ⬝ᵥ k = 1` and consistent target `S* *ᵥ k = v`:
`‖S' - S*‖_F² = ‖S - S*‖_F² - β (2 - β) ‖(S - S*) k‖₂²`. -/
theorem deltaKaczmarzStep_pythagorean_descent {dv dk : ℕ} (β : ℝ) (k : Fin dk → ℝ)
    (v : Fin dv → ℝ) (S S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : k ⬝ᵥ k = 1) (hstar : S_star.mulVec k = v) :
    frobNormSq (deltaKaczmarzStep β k v S - S_star) =
      frobNormSq (S - S_star) -
        β * (2 - β) * ((S - S_star).mulVec k ⬝ᵥ (S - S_star).mulVec k) := by
  rw [deltaKaczmarzStep_pythagorean_descent_general β k v S S_star hstar, hk, mul_one]

/-- Residual-form Pythagorean descent: `‖S' - S*‖_F² = ‖S - S*‖_F² - β (2 - β) ‖S k - v‖₂²`. -/
theorem deltaKaczmarzStep_pythagorean_descent_residual {dv dk : ℕ} (β : ℝ) (k : Fin dk → ℝ)
    (v : Fin dv → ℝ) (S S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : k ⬝ᵥ k = 1) (hstar : S_star.mulVec k = v) :
    frobNormSq (deltaKaczmarzStep β k v S - S_star) =
      frobNormSq (S - S_star) -
        β * (2 - β) * ((S.mulVec k - v) ⬝ᵥ (S.mulVec k - v)) := by
  rw [deltaKaczmarzStep_pythagorean_descent β k v S S_star hk hstar, Matrix.sub_mulVec, hstar]

/-- **Exact Stability Window `↔ 0 ≤ β ≤ 2`:**
For any nontrivial value dimension `0 < dv` and unit key `k`, the DeltaNet Kaczmarz step is
monotone non-increasing in Frobenius error for every consistent pair `(S, S*)` if and only if
`0 ≤ β ≤ 2` (with an explicit expansion witness whenever `β < 0` or `β > 2`). -/
theorem deltaKaczmarzStep_contractive_iff {dv dk : ℕ} (hdv : 0 < dv) (β : ℝ) (k : Fin dk → ℝ)
    (v : Fin dv → ℝ) (hk : k ⬝ᵥ k = 1) :
    (∀ S S_star : Matrix (Fin dv) (Fin dk) ℝ, S_star.mulVec k = v →
      frobNormSq (deltaKaczmarzStep β k v S - S_star) ≤ frobNormSq (S - S_star)) ↔
      0 ≤ β ∧ β ≤ 2 := by
  constructor
  · intro hmono
    let e0 : Fin dv → ℝ := fun i => if i = ⟨0, hdv⟩ then 1 else 0
    let S_star : Matrix (Fin dv) (Fin dk) ℝ := Matrix.vecMulVec v k
    let S : Matrix (Fin dv) (Fin dk) ℝ := S_star + Matrix.vecMulVec e0 k
    have hstar : S_star.mulVec k = v := by simp [S_star, vecMulVec_mulVec_eq, hk]
    have hdiff : (S - S_star).mulVec k = e0 := by
      rw [show S - S_star = Matrix.vecMulVec e0 k by simp [S], vecMulVec_mulVec_eq, hk, one_smul]
    have he0 : e0 ⬝ᵥ e0 = 1 := by simp [dotProduct, e0]
    have hstep := hmono S S_star hstar
    rw [deltaKaczmarzStep_pythagorean_descent β k v S S_star hk hstar, hdiff, he0, mul_one] at hstep
    have hprod : 0 ≤ β * (2 - β) := by linarith
    constructor <;> nlinarith
  · rintro ⟨h0, h2⟩ S S_star hstar
    rw [deltaKaczmarzStep_pythagorean_descent β k v S S_star hk hstar]
    have hres : 0 ≤ (S - S_star).mulVec k ⬝ᵥ (S - S_star).mulVec k :=
      Finset.sum_nonneg fun _ _ => mul_self_nonneg _
    have hprod : 0 ≤ β * (2 - β) := mul_nonneg h0 (sub_nonneg.mpr h2)
    nlinarith

/-- **Unique Steepest Per-Step Descent at `β = 1`:**
`β * (2 - β) = 1 - (β - 1)² ≤ 1`, so `β = 1` uniquely minimizes post-step squared Frobenius error
among ALL real step sizes `β : ℝ` (strictly whenever `β ≠ 1` and `S *ᵥ k ≠ v`). -/
theorem deltaKaczmarzStep_steepest_at_one {dv dk : ℕ} (β : ℝ) (k : Fin dk → ℝ)
    (v : Fin dv → ℝ) (S S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : k ⬝ᵥ k = 1) (hstar : S_star.mulVec k = v) :
    frobNormSq (deltaKaczmarzStep 1 k v S - S_star) ≤
        frobNormSq (deltaKaczmarzStep β k v S - S_star) ∧
      (β ≠ 1 → S.mulVec k ≠ v →
        frobNormSq (deltaKaczmarzStep 1 k v S - S_star) <
          frobNormSq (deltaKaczmarzStep β k v S - S_star)) := by
  rw [deltaKaczmarzStep_pythagorean_descent_residual 1 k v S S_star hk hstar,
    deltaKaczmarzStep_pythagorean_descent_residual β k v S S_star hk hstar]
  have hres_nn : 0 ≤ (S.mulVec k - v) ⬝ᵥ (S.mulVec k - v) :=
    Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  have hquad : 1 * (2 - 1) - β * (2 - β) = (β - 1) ^ 2 := by ring
  refine ⟨by nlinarith [sq_nonneg (β - 1)], fun hβ hne => ?_⟩
  have hres_pos : 0 < (S.mulVec k - v) ⬝ᵥ (S.mulVec k - v) := by
    refine lt_of_le_of_ne hres_nn fun heq => hne (funext fun i => ?_)
    have hi := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => mul_self_nonneg _).mp heq.symm i
      (Finset.mem_univ i)
    exact sub_eq_zero.mp (mul_self_eq_zero.mp hi)
  nlinarith [sq_pos_of_ne_zero (sub_ne_zero.mpr hβ)]

/-- **Sharp `β = 1` ICL-Descent vs. `β = 2` Parity-Reflection Trade-Off:**
At `β = 2` on a unit key, the step is an exact Frobenius isometry (zero error reduction) and
reflects the recalled value across `v`: `S' *ᵥ k = 2 • v - S *ᵥ k`. -/
theorem deltaKaczmarzStep_two_isometry {dv dk : ℕ} (k : Fin dk → ℝ) (v : Fin dv → ℝ)
    (S S_star : Matrix (Fin dv) (Fin dk) ℝ) (hk : k ⬝ᵥ k = 1) (hstar : S_star.mulVec k = v) :
    frobNormSq (deltaKaczmarzStep 2 k v S - S_star) = frobNormSq (S - S_star) ∧
      (deltaKaczmarzStep 2 k v S).mulVec k = (2 : ℝ) • v - S.mulVec k := by
  constructor
  · rw [deltaKaczmarzStep_pythagorean_descent 2 k v S S_star hk hstar]; ring
  · ext i
    simp only [deltaKaczmarzStep, Matrix.add_mulVec, Matrix.smul_mulVec, vecMulVec_mulVec_eq,
      hk, one_smul, Pi.add_apply, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
    ring

end PythagoreanDescent

end SequenceOptim.Emergence.DeltaNetKaczmarzICL
