import SequenceOptim.Foundations.JointRelativeFrontier
import Mathlib.LinearAlgebra.Matrix.Kronecker

/-! # Robust multi-input, multi-output Hankel blocks under induced row error -/
namespace SequenceOptim.Foundations.MultichannelHankel

open Matrix Finset JointRelativeFrontier
open scoped Matrix BigOperators Kronecker
noncomputable section
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {d n : ℕ}

abbrev State (n : ℕ) := Fin n → ℝ

/-- Kronecker lifting preserves the inverse row budget, even for mixed channel errors. -/
theorem det_ne_of_channel_block_rows (H R : Matrix ι ι ℝ)
    (A : Matrix (ι × Fin d) (ι × Fin d) ℝ) (hR : R*H=1) (r e : ℝ)
    (hr : ∀ i, ∑ j, |R i j| ≤ r)
    (he : ∀ i (u : Fin d), ∑ j, ∑ v, |(if u=v then H i j else 0)-A (i,u) (j,v)| ≤ e)
    (hs : r*e<1) : A.det ≠ 0 := by
  let I : Matrix (Fin d) (Fin d) ℝ := 1
  have entry (B : Matrix ι ι ℝ) (i j : ι) (u v : Fin d) :
      (B ⊗ₖ I) (i,u) (j,v) = if u=v then B i j else 0 := by
    simp [Matrix.kroneckerMap_apply,I,Matrix.one_apply,mul_ite]
  have inv : (R ⊗ₖ I)*(H ⊗ₖ I)=1 := by
    rw [← Matrix.mul_kronecker_mul,hR]
    simp only [I,Matrix.one_mul,Matrix.one_kronecker_one]
  apply det_ne_of_row_budgets _ _ _ inv r e _ _ hs
  · rintro ⟨i,u⟩
    rw [Fintype.sum_prod_type]; simpa only [entry,apply_ite abs,abs_zero,Finset.sum_ite_eq,mem_univ,if_true] using hr i
  · rintro ⟨i,u⟩
    simpa only [Fintype.sum_prod_type,entry] using he i u

/-- Nonzero sampled determinant forces the cardinality of the time/channel
index into the single shared state. Both diagonal scalings may vary by time. -/
theorem width_of_scaled_sample {a : ι → ℕ} {l w : ι → ℝ}
    (x : Fin d → State n) (T : State n →ₗ[ℝ] State n) (o : Fin d → State n →ₗ[ℝ] ℝ)
    (Z : Matrix (ι × Fin d) (ι × Fin d) ℝ)
    (hz : ∀ i u j v, Z (i,u) (j,v) = (l i*w j)*o u ((T^(a j+(a i-1))) (x v)))
    (detZ : Z.det ≠ 0) : Fintype.card ι*d ≤ n := by
  let reach (j : ι × Fin d) := (w j.1) • (T^(a j.1)) (x j.2)
  let obs : State n →ₗ[ℝ] (ι × Fin d → ℝ) := LinearMap.pi fun p =>
    (l p.1) • ((o p.2).comp (T^(a p.1-1)))
  have obscol (j : ι × Fin d) : obs (reach j) = Z.col j := by
    funext i
    obtain ⟨s,u⟩ := i
    obtain ⟨t,v⟩ := j
    rw [Matrix.col_apply,hz,Nat.add_comm,pow_add,Module.End.mul_apply]
    simp [obs,reach,smul_eq_mul]
    ring
  have linear : LinearIndependent ℝ reach := by
    apply LinearIndependent.of_comp obs
    simpa only [Function.comp_def,obscol] using Matrix.linearIndependent_cols_of_det_ne_zero detZ
  simpa [State] using linear.fintype_card_le_finrank

/-- The sum across all input errors for one output and time. -/
def rowError (x : Fin d → State n) (T : State n →ₗ[ℝ] State n)
    (o : Fin d → State n →ₗ[ℝ] ℝ) (k : ℕ) (u : Fin d) : ℝ :=
  ∑ v, |(if u=v then 1/((k:ℝ)+1) else 0)-o u ((T^k) (x v))|

/-- A common time normalization converts the per-time induced error into
a row-sum perturbation of the sampled block. -/
theorem width_of_normalized_sample (a : ι → ℕ) (ha : ∀ i,0<a i) (l w : ι → ℝ)
    (hl : ∀ i,0≤l i) (hw : ∀ j,0≤w j) (H : ℕ) (δ : ℝ)
    (x : Fin d → State n) (T : State n →ₗ[ℝ] State n) (o : Fin d → State n →ₗ[ℝ] ℝ)
    (hwin : ∀ i j,a j+(a i-1)≤H) (fit : ∀ k ≤ H,∀ u,rowError x T o k u ≤ δ/((k:ℝ)+1))
    (cert : ∀ Z : Matrix (ι × Fin d) (ι × Fin d) ℝ,
      (∀ i (u : Fin d) j, (∑ v, |(if u=v then l i*w j/((a i:ℝ)+a j) else 0)-Z (i,u) (j,v)|)
        ≤ δ*(l i*w j/((a i:ℝ)+a j))) → Z.det ≠ 0) : Fintype.card ι*d ≤ n := by
  let Z : Matrix (ι × Fin d) (ι × Fin d) ℝ := Matrix.of fun i j =>
    (l i.1*w j.1)*o i.2 ((T^(a j.1+(a i.1-1))) (x j.2))
  apply width_of_scaled_sample x T o Z (fun _ _ _ _ => rfl) (cert Z ?_)
  intro i u j
  let k := a j+(a i-1)
  have time : (k:ℝ)+1 = (a i:ℝ)+a j := by
    simp only [k,Nat.cast_add,Nat.cast_sub (show 1 ≤ a i from ha i),Nat.cast_one]
    ring
  have c0 := mul_nonneg (hl i) (hw j)
  have entry (v : Fin d) : (if u=v then l i*w j/((a i:ℝ)+a j) else 0)-Z (i,u) (j,v) =
      (l i*w j)*((if u=v then 1/((k:ℝ)+1) else 0)-o u ((T^k) (x v))) := by
    rw [time]
    dsimp only [Z,Matrix.of_apply,k]
    split <;> ring
  calc
    _ = (l i*w j)*rowError x T o k u := by
      simp only [entry,abs_mul,abs_of_nonneg c0,rowError,Finset.mul_sum]
    _ ≤ (l i*w j)*(δ/((k:ℝ)+1)) := mul_le_mul_of_nonneg_left (fit k (hwin i j) u) c0
    _ = _ := by rw [time]; ring

end
end SequenceOptim.Foundations.MultichannelHankel
