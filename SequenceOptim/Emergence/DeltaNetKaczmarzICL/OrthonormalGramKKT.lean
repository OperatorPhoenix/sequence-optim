import Mathlib
import SequenceOptim.Foundations.ExactGramEditDichotomy
import SequenceOptim.Emergence.DeltaNetKaczmarzICL.PythagoreanDescent

/-!
# Kaczmarz–DeltaNet ICL: 1-Pass Orthonormal Equivalence to Minimum-Norm Gram-KKT

Exact closed form for a 1-pass `β = 1` DeltaNet sweep over pairwise orthonormal keys from
arbitrary `S₀`, direct row-wise bridge to `ExactGramEditDichotomy.IsKKTCertificate` and
`kkt_pythagorean_surplus`, and unique minimum-Frobenius-norm / minimal-perturbation optimality.
-/

namespace SequenceOptim.Emergence.DeltaNetKaczmarzICL

open scoped BigOperators Matrix
open Matrix Finset
open SequenceOptim.Foundations.ExactGramEditDichotomy

section OrthonormalGramKKT

/-- Sequential 1-pass DeltaNet associative-memory write over `t = 0, ..., m - 1` at `β = 1`. -/
def deltaKaczmarzPass {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ) (v : Fin m → Fin dv → ℝ)
    (S₀ : Matrix (Fin dv) (Fin dk) ℝ) : Matrix (Fin dv) (Fin dk) ℝ :=
  (List.finRange m).foldl (fun S t => deltaKaczmarzStep 1 (k t) (v t) S) S₀

/-- Closed-form outer-product associative memory `S_m = ∑_{t : Fin m} v_t ⊗ k_t`. -/
def outerSumState {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ) (v : Fin m → Fin dv → ℝ) :
    Matrix (Fin dv) (Fin dk) ℝ :=
  ∑ t : Fin m, Matrix.vecMulVec (v t) (k t)

/-- Exact recall of `outerSumState k v` on pairwise orthonormal keys. -/
theorem outerSumState_orthonormal_recall {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ)
    (horth : ∀ a b : Fin m, k a ⬝ᵥ k b = if a = b then 1 else 0) :
    IsInterpolator k v (outerSumState k v) := by
  intro t
  ext i
  simp only [outerSumState, Matrix.mulVec, dotProduct, Matrix.sum_apply, Matrix.vecMulVec_apply]
  calc ∑ j : Fin dk, (∑ s : Fin m, v s i * k s j) * k t j
      = ∑ s : Fin m, ∑ j : Fin dk, v s i * (k s j * k t j) := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun _ _ => by
          rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun _ _ => by ring
    _ = ∑ s : Fin m, v s i * (if s = t then 1 else 0) :=
        Finset.sum_congr rfl fun s _ => by rw [← Finset.mul_sum]; exact congrArg _ (horth s t)
    _ = v t i := by simp

private theorem deltaKaczmarzFold_orthonormal_eq {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ)
    (horth : ∀ a b : Fin m, k a ⬝ᵥ k b = if a = b then 1 else 0) :
    ∀ (L : List (Fin m)) (S₀ : Matrix (Fin dv) (Fin dk) ℝ),
      L.Nodup →
      L.foldl (fun S t => deltaKaczmarzStep 1 (k t) (v t) S) S₀ =
        S₀ + (L.map (fun t => Matrix.vecMulVec (v t - S₀.mulVec (k t)) (k t))).sum
  | [], S₀, _ => by simp
  | a :: L, S₀, hnd => by
      rw [List.nodup_cons] at hnd
      rcases hnd with ⟨haL, hndL⟩
      simp only [List.foldl_cons, List.map_cons, List.sum_cons]
      have hstep : deltaKaczmarzStep 1 (k a) (v a) S₀ =
          S₀ + Matrix.vecMulVec (v a - S₀.mulVec (k a)) (k a) := by
        simp [deltaKaczmarzStep]
      rw [hstep, deltaKaczmarzFold_orthonormal_eq k v horth L _ hndL]
      have horth_map :
          L.map (fun t =>
            Matrix.vecMulVec (v t - (S₀ + Matrix.vecMulVec (v a - S₀.mulVec (k a)) (k a)).mulVec (k t)) (k t)) =
          L.map (fun t => Matrix.vecMulVec (v t - S₀.mulVec (k t)) (k t)) := by
        refine List.map_congr_left fun t ht => ?_
        have hne : a ≠ t := fun h => haL (h ▸ ht)
        have hka : k a ⬝ᵥ k t = 0 := by rw [horth a t, if_neg hne]
        rw [Matrix.add_mulVec, vecMulVec_mulVec_eq, hka, zero_smul, add_zero]
      rw [horth_map, add_assoc]

/-- **Exact Closed Form of a 1-Pass Orthonormal DeltaNet Sweep (Arbitrary `S₀`):**
Starting from any initial state `S₀`, 1 pass at `β = 1` over pairwise orthonormal keys yields
`S_m = S₀ + ∑_t (v_t - S₀ *ᵥ k_t) ⊗ k_t`. -/
theorem deltaKaczmarzPass_orthonormal_general {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ : Matrix (Fin dv) (Fin dk) ℝ)
    (horth : ∀ a b : Fin m, k a ⬝ᵥ k b = if a = b then 1 else 0) :
    deltaKaczmarzPass k v S₀ =
      S₀ + ∑ t : Fin m, Matrix.vecMulVec (v t - S₀.mulVec (k t)) (k t) := by
  unfold deltaKaczmarzPass
  rw [deltaKaczmarzFold_orthonormal_eq k v horth (List.finRange m) S₀ (List.nodup_finRange m)]
  rfl

/-- **Exact 1-Pass Closed Form from `S₀ = 0`:**
`deltaKaczmarzPass k v 0 = ∑_{t : Fin m} v_t ⊗ k_t`. -/
theorem deltaKaczmarzPass_orthonormal_eq_outerSum {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ)
    (horth : ∀ a b : Fin m, k a ⬝ᵥ k b = if a = b then 1 else 0) :
    deltaKaczmarzPass k v 0 = outerSumState k v := by
  rw [deltaKaczmarzPass_orthonormal_general k v 0 horth]
  simp [outerSumState]

/-- 1-pass orthonormal sweep from ANY `S₀` achieves exact associative recall on every context key. -/
theorem deltaKaczmarzPass_orthonormal_recall {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ : Matrix (Fin dv) (Fin dk) ℝ)
    (horth : ∀ a b : Fin m, k a ⬝ᵥ k b = if a = b then 1 else 0) :
    IsInterpolator k v (deltaKaczmarzPass k v S₀) := by
  intro t
  rw [deltaKaczmarzPass_orthonormal_general k v S₀ horth, Matrix.add_mulVec]
  have hsum : (∑ s : Fin m, Matrix.vecMulVec (v s - S₀.mulVec (k s)) (k s)).mulVec (k t) =
      v t - S₀.mulVec (k t) :=
    outerSumState_orthonormal_recall k (fun s => v s - S₀.mulVec (k s)) horth t
  rw [hsum]; abel

/-- Orthonormal context keys have identity Gram matrix `G = I` in `ExactGramEditDichotomy`. -/
theorem orthonormal_gramMatrix_eq_one {dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (horth : ∀ a b : Fin m, k a ⬝ᵥ k b = if a = b then 1 else 0) :
    gramMatrix (fun t : Fin m => WithLp.toLp 2 (k t)) = (1 : Matrix (Fin m) (Fin m) ℝ) := by
  ext a b
  simp only [gramMatrix, EuclideanSpace.inner_eq_star_dotProduct, star_trivial, Matrix.one_apply]
  change k b ⬝ᵥ k a = if a = b then 1 else 0
  rw [dotProduct_comm, horth a b]

/-- Row `i` of `outerSumState k v` is literally `ExactGramEditDichotomy.gramSynthesize` applied
to the key rows and target row entries `v · i`. -/
theorem outerSumState_row_eq_gramSynthesize {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (i : Fin dv) :
    WithLp.toLp 2 ((outerSumState k v) i) =
      gramSynthesize (fun t : Fin m => WithLp.toLp 2 (k t)) (fun t : Fin m => v t i) := by
  ext j
  simp only [outerSumState, gramSynthesize, Matrix.sum_apply, Matrix.vecMulVec_apply,
    WithLp.ofLp_sum, WithLp.ofLp_smul, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]

/-- **Direct Row-Wise `ExactGramEditDichotomy.IsKKTCertificate` Witness:**
Sign-aligning each orthonormal key row `r'_t = sgn(v_t i) • k_t` produces a bona fide
nonnegative-dual `IsKKTCertificate` whose `gramSynthesize` is literally row `i` of `S_m`. -/
theorem orthonormal_row_isKKTCertificate {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ)
    (horth : ∀ a b : Fin m, k a ⬝ᵥ k b = if a = b then 1 else 0) (i : Fin dv) :
    let sgn : Fin m → ℝ := fun t => if 0 ≤ v t i then 1 else -1
    let r' : Fin m → EuclideanSpace ℝ (Fin dk) := fun t => sgn t • WithLp.toLp 2 (k t)
    let h' : Fin m → ℝ := fun t => |v t i|
    IsKKTCertificate r' h' h' ∧
      gramSynthesize r' h' = WithLp.toLp 2 ((outerSumState k v) i) := by
  intro sgn r' h'
  have hG' : gramMatrix r' = 1 := by
    ext a b
    dsimp only [gramMatrix, r']
    rw [real_inner_smul_left, real_inner_smul_right, Matrix.one_apply,
      EuclideanSpace.inner_eq_star_dotProduct, star_trivial]
    change sgn a * (sgn b * (k b ⬝ᵥ k a)) = if a = b then 1 else 0
    rw [dotProduct_comm, horth a b]
    by_cases hab : a = b
    · subst hab; rw [if_pos rfl, mul_one]; by_cases h : 0 ≤ v a i <;> simp [sgn, h]
    · rw [if_neg hab, mul_zero, mul_zero]
  have hmul : (gramMatrix r').mulVec h' = h' := by rw [hG', Matrix.one_mulVec]
  refine ⟨⟨fun t => abs_nonneg (v t i), fun t => by rw [hmul], fun t => by rw [hmul]; ring⟩, ?_⟩
  rw [outerSumState_row_eq_gramSynthesize]
  refine Finset.sum_congr rfl fun t _ => ?_
  dsimp only [r', h', sgn]
  rw [smul_smul]; congr 1
  by_cases ht : 0 ≤ v t i
  · simp [ht, abs_of_nonneg ht]
  · push Not at ht; simp [not_le.mpr ht, abs_of_neg ht]

/-- **Row-Wise Pythagorean Minimum-Norm Surplus via `ExactGramEditDichotomy.kkt_pythagorean_surplus`:**
For any orthonormal key family and any row `u` satisfying `∀ t, ⟨k_t, u⟩ = y_t`:
`‖u‖² - ‖gramSynthesize k y‖² = ‖u - gramSynthesize k y‖²`. -/
theorem orthonormal_row_pythagorean_via_gramKKT {dk m : ℕ}
    (k : Fin m → EuclideanSpace ℝ (Fin dk)) (y : Fin m → ℝ)
    (horth : ∀ a b : Fin m, inner ℝ (k a) (k b) = if a = b then 1 else 0)
    (u : EuclideanSpace ℝ (Fin dk)) (hu : ∀ t : Fin m, inner ℝ (k t) u = y t) :
    ‖u‖ ^ 2 - ‖gramSynthesize k y‖ ^ 2 = ‖u - gramSynthesize k y‖ ^ 2 := by
  have hG : gramMatrix k = 1 := by ext a b; exact horth a b
  have hcs : ∀ t : Fin m, y t * ((gramMatrix k).mulVec y t - y t) = 0 := fun t => by
    rw [hG, Matrix.one_mulVec]; ring
  have hsurp := kkt_pythagorean_surplus k y y u hcs
  have hslack : ∑ t : Fin m, y t * (inner ℝ (k t) u - y t) = 0 :=
    Finset.sum_eq_zero fun t _ => by rw [hu t]; ring
  rw [hslack, mul_zero, add_zero] at hsurp
  exact hsurp

/-- **Exact 1-Pass Orthonormal Minimum-Frobenius-Norm Interpolator (Theorem 2, via `ExactGramEditDichotomy`):**
Starting from `S₀ = 0`, the 1-pass `β = 1` DeltaNet state `S_m = deltaKaczmarzPass k v 0` achieves
exact recall AND satisfies the exact Pythagorean Frobenius surplus
`‖S‖_F² = ‖S_m‖_F² + ‖S - S_m‖_F²` against EVERY interpolator `S` (hence unique global minimum
Frobenius norm). -/
theorem deltaKaczmarzPass_pythagorean_min_frob {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ)
    (horth : ∀ a b : Fin m, k a ⬝ᵥ k b = if a = b then 1 else 0)
    (S : Matrix (Fin dv) (Fin dk) ℝ) (hS : IsInterpolator k v S) :
    frobNormSq S =
      frobNormSq (deltaKaczmarzPass k v 0) + frobNormSq (S - deltaKaczmarzPass k v 0) := by
  rw [deltaKaczmarzPass_orthonormal_eq_outerSum k v horth,
    frobNormSq_eq_sum_row_euclid_sq S, frobNormSq_eq_sum_row_euclid_sq (outerSumState k v),
    frobNormSq_eq_sum_row_euclid_sq (S - outerSumState k v), ← Finset.sum_add_distrib]
  have horthE : ∀ a b : Fin m,
      inner ℝ (WithLp.toLp 2 (k a)) (WithLp.toLp 2 (k b)) = if a = b then 1 else 0 := fun a b => by
    rw [EuclideanSpace.inner_eq_star_dotProduct, star_trivial]
    change k b ⬝ᵥ k a = if a = b then 1 else 0
    rw [dotProduct_comm, horth a b]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hu : ∀ t : Fin m, inner ℝ (WithLp.toLp 2 (k t)) (WithLp.toLp 2 (S i)) = v t i := fun t => by
    rw [EuclideanSpace.inner_eq_star_dotProduct, star_trivial]; exact congrFun (hS t) i
  have hsurp := orthonormal_row_pythagorean_via_gramKKT
    (fun t => WithLp.toLp 2 (k t)) (fun t => v t i) horthE (WithLp.toLp 2 (S i)) hu
  rw [← outerSumState_row_eq_gramSynthesize k v i] at hsurp
  have hsub : WithLp.toLp 2 (S i) - WithLp.toLp 2 ((outerSumState k v) i) =
      WithLp.toLp 2 ((S - outerSumState k v) i) := rfl
  rw [hsub] at hsurp
  linarith

/-- Strict uniqueness of the 1-pass orthonormal minimum-Frobenius-norm interpolator. -/
theorem deltaKaczmarzPass_min_frob_unique {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ)
    (horth : ∀ a b : Fin m, k a ⬝ᵥ k b = if a = b then 1 else 0)
    (S : Matrix (Fin dv) (Fin dk) ℝ) (hS : IsInterpolator k v S) :
    frobNormSq (deltaKaczmarzPass k v 0) ≤ frobNormSq S ∧
      (frobNormSq S = frobNormSq (deltaKaczmarzPass k v 0) ↔ S = deltaKaczmarzPass k v 0) := by
  have hpyth := deltaKaczmarzPass_pythagorean_min_frob k v horth S hS
  have hnonneg := frobNormSq_nonneg (S - deltaKaczmarzPass k v 0)
  refine ⟨by linarith, ⟨fun heq => sub_eq_zero.mp ((frobNormSq_eq_zero_iff _).mp (by linarith)),
    fun h => h ▸ rfl⟩⟩

/-- **Minimal-Perturbation Generalization (Arbitrary Initial State `S₀`):**
Starting from ANY pre-existing memory state `S₀`, 1 pass at `β = 1` over orthonormal keys
produces the unique interpolator minimizing Frobenius distance `‖S - S₀‖_F²` from `S₀`. -/
theorem deltaKaczmarzPass_min_perturbation_from_init {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ S : Matrix (Fin dv) (Fin dk) ℝ)
    (horth : ∀ a b : Fin m, k a ⬝ᵥ k b = if a = b then 1 else 0)
    (hS : IsInterpolator k v S) :
    frobNormSq (S - S₀) =
      frobNormSq (deltaKaczmarzPass k v S₀ - S₀) + frobNormSq (S - deltaKaczmarzPass k v S₀) := by
  let v' : Fin m → Fin dv → ℝ := fun t => v t - S₀.mulVec (k t)
  have hS' : IsInterpolator k v' (S - S₀) := fun t => by rw [Matrix.sub_mulVec, hS t]
  have hdiff : deltaKaczmarzPass k v S₀ - S₀ = deltaKaczmarzPass k v' 0 := by
    rw [deltaKaczmarzPass_orthonormal_general k v S₀ horth,
      deltaKaczmarzPass_orthonormal_eq_outerSum k v' horth]
    simp [outerSumState, v']
  have hrem : S - deltaKaczmarzPass k v S₀ = (S - S₀) - deltaKaczmarzPass k v' 0 := by
    rw [← hdiff]; abel
  rw [hdiff, hrem]
  exact deltaKaczmarzPass_pythagorean_min_frob k v' horth (S - S₀) hS'

end OrthonormalGramKKT

end SequenceOptim.Emergence.DeltaNetKaczmarzICL
