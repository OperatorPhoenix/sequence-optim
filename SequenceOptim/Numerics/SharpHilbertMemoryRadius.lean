import SequenceOptim.Numerics.RobustAttentionMemory

/-!
# Sharp finite-window error of lower-width uniform attention memory

Ordered Cauchy determinants are positive by Schur elimination. Cofactors give strict
checkerboard signs for the Hilbert inverse. The alternating extremal Hankel perturbation
has a null vector whose last entry is nonzero; its null equations give a shorter recurrence.
-/

namespace SequenceOptim.Numerics.SharpHilbertMemoryRadius

open Matrix Finset
open SequenceOptim.Attention.UniformAttentionHankel
open scoped BigOperators Matrix
noncomputable section

/-- Any square Cauchy minor on increasing nodes with positive denominators is positive. -/
theorem ordered_cauchy_det_pos {n : ℕ} (x y : Fin n → ℝ) (hx : StrictMono x)
    (hy : StrictMono y) (hp : ∀ i j, 0 < x i + y j) :
    0 < (Matrix.of fun i j => 1 / (x i + y j)).det := by
  induction n with
  | zero => simp
  | succ n ih =>
    let u (i : Fin n) := x i.castSucc
    let v (i : Fin n) := y i.castSucc
    let X := x (Fin.last n)
    let Y := y (Fin.last n)
    let A : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j => 1/(u i + v j)
    let B : Matrix (Fin n) (Fin 1) ℝ := Matrix.of fun i _ => 1/(u i + Y)
    let C : Matrix (Fin 1) (Fin n) ℝ := Matrix.of fun _ j => 1/(X + v j)
    let D : Matrix (Fin 1) (Fin 1) ℝ := Matrix.of fun _ _ => 1/(X+Y)
    have hXY : 0 < X+Y := hp _ _
    let D' : Matrix (Fin 1) (Fin 1) ℝ := Matrix.of fun _ _ => X+Y
    letI : Invertible D :=
      ⟨D', by ext i j; fin_cases i; fin_cases j; simp [D', D, Matrix.mul_apply, hXY.ne'],
        by ext i j; fin_cases i; fin_cases j; simp [D', D, Matrix.mul_apply, hXY.ne']⟩
    have hd : 0 < D.det := by
      rw [Matrix.det_unique]
      exact one_div_pos.mpr hXY
    have hA : 0 < A.det := ih u v (fun _ _ h => hx h) (fun _ _ h => hy h) (fun _ _ => hp _ _)
    let rowFactor (i : Fin n) := (X-u i)/(u i+Y)
    let colFactor (j : Fin n) := (Y-v j)/(X+v j)
    have hr (i : Fin n) : 0 < rowFactor i :=
      div_pos (sub_pos.mpr (hx i.castSucc_lt_last)) (hp _ _)
    have hc (j : Fin n) : 0 < colFactor j :=
      div_pos (sub_pos.mpr (hy j.castSucc_lt_last)) (hp _ _)
    have hs : A - B * ⅟D * C = diagonal rowFactor * A * diagonal colFactor := by
      ext i j
      change (A - B * D' * C) i j = _
      rw [Matrix.mul_diagonal, Matrix.diagonal_mul]
      simp only [Matrix.sub_apply, Matrix.mul_apply,
        Fin.sum_univ_one, Matrix.of_apply, A, B, C, D', rowFactor, colFactor]
      have h1 : u i + v j ≠ 0 := (hp _ _).ne'
      have h2 : u i + Y ≠ 0 := (hp _ _).ne'
      have h3 : X + v j ≠ 0 := (hp _ _).ne'
      field_simp
      ring
    let M : Matrix (Fin (n+1)) (Fin (n+1)) ℝ := Matrix.of fun i j => 1/(x i+y j)
    have hblock : M.submatrix finSumFinEquiv finSumFinEquiv = Matrix.fromBlocks A B C D := by
      ext i j
      rcases i with i | i <;> rcases j with j | j
      · rfl
      · fin_cases j; rfl
      · fin_cases i; rfl
      · fin_cases i; fin_cases j; rfl
    change 0 < M.det
    rw [← Matrix.det_submatrix_equiv_self finSumFinEquiv M, hblock, Matrix.det_fromBlocks₂₂, hs,
      Matrix.det_mul, Matrix.det_mul, Matrix.det_diagonal, Matrix.det_diagonal]
    exact mul_pos hd (mul_pos (mul_pos (Finset.prod_pos (fun _ _ => hr _)) hA)
      (Finset.prod_pos (fun _ _ => hc _)))

/-- Every signed inverse entry is strictly positive, including all corner entries. -/
theorem hilbert_inverse_checkerboard (r : ℕ) (i j : Fin r) :
    0 < (-1:ℝ)^i.val * (hilbert r 1)⁻¹ i j * (-1:ℝ)^j.val := by
  cases r with
  | zero => exact Fin.elim0 i
  | succ n =>
    have hH : 0 < (hilbert (n+1) 1).det := by
      apply ordered_cauchy_det_pos (fun i : Fin (n+1) => (i.val:ℝ))
        (fun j => 1+(j.val:ℝ))
      · intro i j hij; exact Nat.cast_lt.mpr (Fin.mk_lt_mk.mp hij)
      · intro i j hij; exact add_lt_add_right (Nat.cast_lt.mpr (Fin.mk_lt_mk.mp hij)) _
      · intro i j; positivity
    have hminor : 0 < ((hilbert (n+1) 1).submatrix j.succAbove i.succAbove).det := by
      apply ordered_cauchy_det_pos (fun p : Fin n => ((j.succAbove p).val:ℝ))
        (fun p => 1+((i.succAbove p).val:ℝ))
      · intro a b hab; exact Nat.cast_lt.mpr (Fin.mk_lt_mk.mp (j.strictMono_succAbove hab))
      · intro a b hab; exact add_lt_add_right (Nat.cast_lt.mpr (Fin.mk_lt_mk.mp (i.strictMono_succAbove hab))) _
      · intro a b; positivity
    rw [Matrix.inv_def, Matrix.smul_apply, smul_eq_mul, Ring.inverse_eq_inv,
      Matrix.adjugate_fin_succ_eq_det_submatrix, pow_add]
    have oddSign (k : ℕ) : (-1:ℝ)^k * (-1)^k = 1 := by rw [← mul_pow]; norm_num
    calc
      0 < (hilbert (n+1) 1).det⁻¹ * ((hilbert (n+1) 1).submatrix j.succAbove i.succAbove).det :=
        mul_pos (inv_pos.mpr hH) hminor
      _ = _ := by
        symm
        calc
          _ = ((-1:ℝ)^i.val * (-1)^i.val) * ((-1:ℝ)^j.val * (-1)^j.val) *
              ((hilbert (n+1) 1).det⁻¹ * ((hilbert (n+1) 1).submatrix j.succAbove i.succAbove).det) := by ring
          _ = _ := by rw [oddSign, oddSign, one_mul, one_mul]


/-- The positive denominator of the sharp max-error radius on a width-m comparison. -/
def inverseMass (m : ℕ) : ℝ := ∑ i, ∑ j, |(hilbert (m+1) 1)⁻¹ i j|

private def sign {r : ℕ} (i : Fin r) : ℝ := (-1)^i.val

private theorem signed_abs {r : ℕ} (i j : Fin r) :
    sign i * (hilbert r 1)⁻¹ i j * sign j = |(hilbert r 1)⁻¹ i j| := by
  unfold sign
  rw [← abs_of_pos (hilbert_inverse_checkerboard r i j)]
  simp [abs_mul]

theorem inverseMass_pos (m : ℕ) : 0 < inverseMass m := by
  apply Finset.sum_pos _ Finset.univ_nonempty
  intro i _
  apply Finset.sum_pos _ Finset.univ_nonempty
  intro j _
  exact (signed_abs i j) ▸ hilbert_inverse_checkerboard (m+1) i j

/-- The critical alternating perturbation is singular for every nonempty Hilbert block. -/
theorem boundary_hilbert_singular (m : ℕ) :
    (Matrix.of fun i j : Fin (m+1) => hilbert (m+1) 1 i j -
      (-1:ℝ)^(i.val+j.val)/inverseMass m).det = 0 :=
  RobustAttentionMemory.alternating_hilbert_singular _ (Matrix.mul_nonsing_inv _
    (isUnit_iff_ne_zero.mpr (hilbert_det_ne_zero _ 1 zero_lt_one))) signed_abs (inverseMass_pos m)

/-- A linear companion shift realizes a scalar sequence through its last verified recurrence. -/
theorem realizes_window_recurrence (m : ℕ) (hm : 0 < m) (g : ℕ → ℝ) (c : Fin m → ℝ)
    (hrec : ∀ k ≤ m, g (k+m) = ∑ j, c j * g (k+j.val)) :
    ∃ (x : Fin m → ℝ) (T : (Fin m → ℝ) →ₗ[ℝ] (Fin m → ℝ)) (o : (Fin m → ℝ) →ₗ[ℝ] ℝ),
      ∀ k ≤ 2*m, o ((T^k) x) = g k := by
  let state (k : ℕ) (i : Fin m) := g (k+i.val)
  let T : (Fin m → ℝ) →ₗ[ℝ] (Fin m → ℝ) := LinearMap.pi fun i =>
    if h : i.val+1 < m then LinearMap.proj ⟨i.val+1,h⟩
    else ∑ j, c j • LinearMap.proj j
  have shift (i : Fin m) (h : i.val+1 < m) (z : Fin m → ℝ) : T z i = z ⟨i.val+1,h⟩ := by
    simp [T, LinearMap.pi_apply, h]
  have step (k : ℕ) (hk : k ≤ m) : T (state k) = state (k+1) := by
    funext i
    by_cases hi : i.val+1 < m
    · rw [shift i hi]
      change g (k+(i.val+1)) = g (k+1+i.val)
      congr 1
      omega
    · have hil : i.val+1=m := by have := i.isLt; omega
      simp only [T, LinearMap.pi_apply, dif_neg hi, LinearMap.sum_apply, LinearMap.smul_apply,
        LinearMap.proj_apply, smul_eq_mul, state]
      rw [show k+1+i.val=k+m by omega, hrec k hk]
  have states (k : ℕ) (hk : k ≤ m+1) : (T^k) (state 0) = state k := by
    induction k with
    | zero => rfl
    | succ k ih => rw [pow_succ', Module.End.mul_apply, ih (by omega), step k (by omega)]
  have read (k : ℕ) (i : Fin m) (hk : i.val+k < m) (z : Fin m → ℝ) :
      (T^k) z i = z ⟨i.val+k,hk⟩ := by
    induction k generalizing i with
    | zero => rfl
    | succ k ih =>
      rw [pow_succ', Module.End.mul_apply, shift i (by omega), ih _ (by dsimp; omega)]
      congr 1
      apply Fin.ext
      dsimp
      omega
  let first : Fin m := ⟨0,hm⟩
  refine ⟨state 0,T,LinearMap.proj first, fun k hk => ?_⟩
  change (T^k) (state 0) first = g k
  by_cases hk' : k ≤ m+1
  · rw [states k hk']
    simp [state, first]
  · obtain ⟨d,rfl⟩ := Nat.exists_eq_add_of_le (show m+1 ≤ k by omega)
    rw [add_comm (m+1) d, pow_add, Module.End.mul_apply, states (m+1) le_rfl,
      read d first (by dsimp [first]; omega)]
    simp [state, first, Nat.add_comm]

/-- The critical alternating perturbation of the first 2m+1 outputs is realized by m states. -/
theorem endpoint_finite_linear_width (m : ℕ) (β : ℝ) :
    ∃ (x : Fin m → ℝ) (T : (Fin m → ℝ) →ₗ[ℝ] (Fin m → ℝ)) (o : (Fin m → ℝ) →ₗ[ℝ] ℝ),
      ∀ k ≤ 2*m, o ((T^k) x) = needleOutput β k - (-1:ℝ)^k / inverseMass m := by
  by_cases hm : 0 < m
  · let H := hilbert (m+1) 1
    let R := H⁻¹
    let s : Fin (m+1) → ℝ := sign
    let u := R *ᵥ s
    let S := inverseMass m
    let g (k : ℕ) := needleOutput β k - (-1:ℝ)^k/S
    have hsu : dotProduct s u = S := by
      unfold S inverseMass u dotProduct Matrix.mulVec
      simp only [dotProduct, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
        simpa only [mul_assoc] using signed_abs i j
    have hHu : H *ᵥ u = s := by
      dsimp only [u, R]
      rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr
        (hilbert_det_ne_zero _ 1 zero_lt_one)), Matrix.one_mulVec]
    have hlast : u (Fin.last m) ≠ 0 := by
      have hs (i : Fin (m+1)) : 0 < s i * u i := by
        change 0 < s i * ∑ j, R i j * s j
        rw [Finset.mul_sum]
        apply Finset.sum_pos _ Finset.univ_nonempty
        intro j _
        simpa only [s, sign, R, H, mul_assoc] using hilbert_inverse_checkerboard (m+1) i j
      exact (mul_ne_zero_iff.mp (hs (Fin.last m)).ne').2
    have hsum (i : Fin (m+1)) : (∑ j : Fin (m+1), g (i.val+j.val) * u j) = 0 := by
      have hentry (j : Fin (m+1)) : g (i.val+j.val) = H i j - s i/S * s j := by
        simp only [g, needleOutput_eq, Nat.cast_add, H, hilbert, Matrix.of_apply, s, sign, pow_add]
        ring
      simp only [hentry, sub_mul, Finset.sum_sub_distrib, mul_assoc]
      rw [← Finset.mul_sum]
      change (H *ᵥ u) i - s i / S * dotProduct s u = 0
      rw [hHu, hsu, div_mul_cancel₀ _ (inverseMass_pos m).ne', sub_self]
    let c (j : Fin m) := -(u j.castSucc)/u (Fin.last m)
    apply realizes_window_recurrence m hm g c
    intro k hk
    have h := hsum ⟨k,by omega⟩
    rw [Fin.sum_univ_castSucc] at h
    change (∑ j : Fin m, g (k+j.val) * u j.castSucc) + g (k+m)*u (Fin.last m) = 0 at h
    have eqSum : (∑ j : Fin m, c j * g (k+j.val)) =
        -(∑ j : Fin m, g (k+j.val) * u j.castSucc) / u (Fin.last m) := by
      rw [← Finset.sum_neg_distrib, Finset.sum_div]
      apply Finset.sum_congr rfl
      intro j _
      dsimp [c]
      ring
    rw [eqSum]
    apply (eq_div_iff hlast).mpr
    linarith
  · have hm0 : m=0 := by omega
    subst m
    refine ⟨0,0,0,fun k hk => ?_⟩
    have hk0 : k=0 := by omega
    subst k
    have h : hilbert 1 1 = 1 := by ext i j; fin_cases i; fin_cases j; norm_num [hilbert]
    simp [inverseMass, h, needleOutput_eq]

/-- Every width-m realization attains an error at least the reciprocal inverse mass somewhere
in the first 2m+1 outputs. This lower bound and the construction give the exact minimax error. -/
theorem some_error_ge_radius (m : ℕ) (x : Fin m → ℝ)
    (T : (Fin m → ℝ) →ₗ[ℝ] (Fin m → ℝ)) (o : (Fin m → ℝ) →ₗ[ℝ] ℝ) (β : ℝ) :
    ∃ k ≤ 2*m, (inverseMass m)⁻¹ ≤ |needleOutput β k - o ((T^k) x)| := by
  let error (k : ℕ) := |needleOutput β k - o ((T^k) x)|
  let w := Finset.range (2*m+1)
  obtain ⟨k,hk,hmax⟩ := w.exists_max_image error ⟨0, Finset.mem_range.mpr (by omega)⟩
  have hk' : k ≤ 2*m := by have := Finset.mem_range.mp hk; omega
  refine ⟨k,hk',?_⟩
  by_contra! h
  have hbudget : error k * inverseMass m < 1 := by
    simpa only [inv_mul_cancel₀ (inverseMass_pos m).ne'] using
      mul_lt_mul_of_pos_right h (inverseMass_pos m)
  have hw := RobustAttentionMemory.width_ge_of_approximate_needle (r := m+1) x T o β (error k)
    (abs_nonneg _) hbudget (fun t ht => hmax t (Finset.mem_range.mpr (by omega)))
  omega

end
end SequenceOptim.Numerics.SharpHilbertMemoryRadius
