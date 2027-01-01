import SequenceOptim.Attention.LongContextAttentionDilution
import SequenceOptim.Crystallization.FiniteHankelCertificate

/-!
# Finite linear memory for uniform softmax attention

One distinguished token has value one; each following token has value zero. Tied logits
make the head output the reciprocal of its context length. Its unary Hankel blocks are
Hilbert matrices, allowing exact state-width tests over the reals.
-/

namespace SequenceOptim.Attention.UniformAttentionHankel

open scoped BigOperators Polynomial
open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open SequenceOptim.Foundations.TropicalUniformBallConvergence
open SequenceOptim.Crystallization.SwitchedHankelRealization
open SequenceOptim.Crystallization

noncomputable section

/-- A real scalar attention head with equal logits and a single nonzero value. -/
def needleOutput (β : ℝ) (k : ℕ) : ℝ :=
  ∑ j : Fin (k + 1), softmax β (fun _ => 0) j * (if j = 0 then 1 else 0)

theorem needleOutput_eq (β : ℝ) (k : ℕ) : needleOutput β k = 1 / ((k : ℝ) + 1) := by
  simp [needleOutput, softmax, mul_ite]

/-- A shifted Hilbert matrix, in suffix-by-prefix order. -/
def hilbert (r : ℕ) (a : ℝ) : Matrix (Fin r) (Fin r) ℝ :=
  Matrix.of fun i j => 1 / ((i.val : ℝ) + (a + (j.val : ℝ)))

private def clearedTerm {r : ℕ} (a : ℝ) (c : Fin r → ℝ) (j : Fin r) : ℝ[X] :=
  Polynomial.C (c j) * ∏ k ∈ Finset.univ.erase j, (Polynomial.X + Polynomial.C (a + (k.val : ℝ)))

private theorem clearedTerm_eval {r : ℕ} (a : ℝ) (c : Fin r → ℝ) (j : Fin r) (t : ℝ) :
    (clearedTerm a c j).eval t = c j * ∏ k ∈ Finset.univ.erase j, (t + (a + (k.val : ℝ))) := by
  simp [clearedTerm, Polynomial.eval_prod]

private theorem clearedTerm_natDegree {r : ℕ} (a : ℝ) (c : Fin (r+1) → ℝ) (j : Fin (r+1)) :
    (clearedTerm a c j).natDegree ≤ r := by
  apply (Polynomial.natDegree_C_mul_le ..).trans
  apply (Polynomial.natDegree_prod_le ..).trans
  calc
    _ ≤ ∑ _k ∈ Finset.univ.erase j, 1 :=
      Finset.sum_le_sum fun k _ => (Polynomial.natDegree_add_le ..).trans (by simp)
    _ = r := by simp

/-- Multiplying a vanishing linear combination of reciprocal columns by their common
denominator gives a polynomial of degree less than the number of sample points.
Evaluation at the opposite poles then isolates each coefficient. -/
theorem hilbert_det_ne_zero (r : ℕ) (a : ℝ) (ha : 0 < a) : (hilbert r a).det ≠ 0 := by
  cases r with
  | zero => simp
  | succ r =>
    apply isUnit_iff_ne_zero.mp
    apply (Matrix.isUnit_iff_isUnit_det _).mp
    apply Matrix.linearIndependent_cols_iff_isUnit.mp
    apply Matrix.mulVec_injective_iff.mp
    change Function.Injective (hilbert (r+1) a).mulVecLin
    apply LinearMap.ker_eq_bot.mp
    rw [Matrix.ker_mulVecLin_eq_bot_iff]
    intro c hzero
    let P := ∑ j, clearedTerm a c j
    have hdeg : P.natDegree ≤ r :=
      Polynomial.natDegree_sum_le_of_forall_le _ _ (fun j _ => clearedTerm_natDegree a c j)
    have hev (i : Fin (r+1)) : P.eval (i.val : ℝ) = 0 := by
      let d (j : Fin (r+1)) := (i.val : ℝ) + (a + (j.val : ℝ))
      have hd (j : Fin (r+1)) : d j ≠ 0 := by dsimp [d]; positivity
      have hsum : ∑ j, (1 / d j) * c j = 0 := congrFun hzero i
      change (∑ j, clearedTerm a c j).eval (i.val : ℝ) = 0
      rw [Polynomial.eval_finsetSum]
      calc
        _ = ∑ j, ((1 / d j) * c j) * ∏ k, d k := by
          apply Finset.sum_congr rfl
          intro j _
          rw [clearedTerm_eval, ← Finset.mul_prod_erase Finset.univ d (Finset.mem_univ j)]
          change c j * (∏ k ∈ Finset.univ.erase j, d k) = (1 / d j * c j) * (d j * _)
          field_simp [hd j]
        _ = 0 := by rw [← Finset.sum_mul, hsum, zero_mul]
    have hp : P = 0 := Polynomial.eq_zero_of_natDegree_lt_card_of_eval_eq_zero P
      (f := fun i : Fin (r+1) => (i.val : ℝ))
      (fun _ _ h => Fin.ext (Nat.cast_injective h)) hev (by simpa using hdeg)
    funext j
    let pole := -(a + (j.val : ℝ))
    have hpol : P.eval pole = 0 := by rw [hp, Polynomial.eval_zero]
    change (∑ k, clearedTerm a c k).eval pole = 0 at hpol
    rw [Polynomial.eval_finsetSum, Finset.sum_eq_single j] at hpol
    · rw [clearedTerm_eval] at hpol
      apply (mul_eq_zero.mp hpol).resolve_right
      apply Finset.prod_ne_zero_iff.mpr
      intro k hk he
      have hne := (Finset.mem_erase.mp hk).1
      apply hne
      apply Fin.ext
      apply Nat.cast_injective (R := ℝ)
      dsimp [pole] at he
      linarith
    · intro k _ hkj
      rw [clearedTerm_eval]
      have hj : j ∈ Finset.univ.erase k := Finset.mem_erase.mpr ⟨Ne.symm hkj, Finset.mem_univ _⟩
      rw [Finset.prod_eq_zero hj (by dsimp [pole]; ring), mul_zero]
    · simp

private theorem unary_word_power {n : ℕ} (A : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ))
    (x : Fin n → ℝ) (k : ℕ) : wordMap (fun _ : Unit => A) (List.replicate k ()) x = (A ^ k) x := by
  induction k generalizing x with
  | zero => rfl
  | succ k ih =>
    rw [List.replicate_succ, pow_succ, Module.End.mul_apply]
    exact ih (A x)

/-- Matching the uniform head through `2r - 2` zero-value tokens already requires
at least `r` state coordinates for any exact time-invariant linear update and linear readout. -/
theorem width_ge_of_needle_prefix {n r : ℕ} (x : Fin n → ℝ)
    (A : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ) (β : ℝ)
    (h : ∀ k ≤ 2*r-2, o ((A ^ k) x) = needleOutput β k) : r ≤ n := by
  let p (i : Fin r) := List.replicate i.val ()
  apply FiniteHankelCertificate.width_ge_of_invertible_block x (fun _ : Unit => A) o p p
  have he : FiniteHankelCertificate.block
      (FiniteHankelCertificate.response x (fun _ : Unit => A) o) p p = hilbert r 1 := by
    ext i j
    change o (wordMap (fun _ : Unit => A) (List.replicate j.val () ++ List.replicate i.val ()) x) =
      1 / ((i.val : ℝ) + (1 + (j.val : ℝ)))
    rw [← List.replicate_add, unary_word_power, h _ (by have := i.isLt; have := j.isLt; omega),
      needleOutput_eq]
    push_cast
    ring
  rw [he]
  exact hilbert_det_ne_zero r 1 zero_lt_one

/-- With arbitrary context length, every fixed linear width misses some exact output. -/
theorem no_fixed_width_needle_realization {n : ℕ} (x : Fin n → ℝ)
    (A : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ) (β : ℝ) :
    ∃ k ≤ 2*n, o ((A ^ k) x) ≠ needleOutput β k := by
  by_contra! hall
  have hbad := width_ge_of_needle_prefix (r := n+1) x A o β (by simpa [Nat.mul_add] using hall)
  omega

private def window {n : ℕ} (f : ℕ → ℝ) (k : ℕ) (i : Fin n) := f (k + i.val)

/-- Finite partial realization. Independent windows of length `r` determine a linear
shift fitting the first `2r` samples. This argument applies to any scalar sequence with
an invertible leading Hankel block. -/
theorem realizes_two_windows (r : ℕ) (hr : 0 < r) (f : ℕ → ℝ)
    (hi : LinearIndependent ℝ (fun j : Fin r => window (n := r) f j.val)) :
    ∃ (x : Fin r → ℝ) (A : (Fin r → ℝ) →ₗ[ℝ] (Fin r → ℝ)) (o : (Fin r → ℝ) →ₗ[ℝ] ℝ),
      ∀ k < 2*r, o ((A ^ k) x) = f k := by
  let b := basisOfLinearIndependentOfCardEqFinrank' _ hi (by simp)
  have hb (i : Fin r) : b i = window f i.val := by
    exact congrFun (coe_basisOfLinearIndependentOfCardEqFinrank' _ hi (by simp)) i
  let A : (Fin r → ℝ) →ₗ[ℝ] (Fin r → ℝ) := b.constr ℝ (fun i => window f (i.val + 1))
  have hA (i : Fin r) : A (window f i.val) = window f (i.val + 1) := by
    rw [← hb]
    exact b.constr_basis ..
  have hstate (k : ℕ) (hk : k ≤ r) : (A ^ k) (window f 0) = window f k := by
    induction k with
    | zero => rfl
    | succ k ih =>
      rw [pow_succ', Module.End.mul_apply, ih (by omega)]
      exact hA ⟨k, by omega⟩
  have hshift (i j : Fin r) (hij : i.val+1=j.val) (v : Fin r → ℝ) : A v i = v j := by
    suffices (LinearMap.proj i).comp A = LinearMap.proj j from LinearMap.congr_fun this v
    apply b.ext
    intro t
    change A (b t) i = b t j
    rw [hb, hA]
    simp only [window]
    congr 1
    omega
  have hread (k : ℕ) (i : Fin r) (hk : i.val + k < r) (v : Fin r → ℝ) :
      (A ^ k) v i = v ⟨i.val + k, hk⟩ := by
    induction k generalizing i with
    | zero => rfl
    | succ k ih =>
      rw [pow_succ', Module.End.mul_apply, hshift i ⟨i.val+1, by omega⟩ rfl,
        ih _ (by dsimp; omega)]
      congr 1
      apply Fin.ext
      dsimp
      omega
  let first : Fin r := ⟨0, hr⟩
  refine ⟨window f 0, A, LinearMap.proj first, fun k hk => ?_⟩
  change (A ^ k) (window f 0) first = f k
  by_cases hkr : k ≤ r
  · simp [hstate k hkr, window, first]
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le (show r ≤ k by omega)
    rw [add_comm r d, pow_add, Module.End.mul_apply, hstate r le_rfl, hread d first
      (by dsimp [first]; omega)]
    simp [window, first, Nat.add_comm]

/-- A width-r linear machine matches the first 2r outputs. Combined with the lower
bound this gives the exact minimum at either endpoint 2r−1 or 2r samples. -/
theorem width_r_matches_two_r_outputs (r : ℕ) (hr : 0 < r) (β : ℝ) :
    ∃ (x : Fin r → ℝ) (A : (Fin r → ℝ) →ₗ[ℝ] (Fin r → ℝ)) (o : (Fin r → ℝ) →ₗ[ℝ] ℝ),
      ∀ k < 2*r, o ((A ^ k) x) = needleOutput β k := by
  apply realizes_two_windows r hr
  have hcol := Matrix.linearIndependent_cols_of_det_ne_zero (hilbert_det_ne_zero r 1 zero_lt_one)
  have heq : (fun j : Fin r => window (n := r) (needleOutput β) j.val) = (hilbert r 1).col := by
    funext j i
    change needleOutput β (j.val + i.val) = 1 / ((i.val : ℝ) + (1 + (j.val : ℝ)))
    rw [needleOutput_eq]
    push_cast
    ring
  rw [heq]
  exact hcol

/-- Widths of exact linear realizations through the first `L` context lengths. -/
def Fits (L n : ℕ) (β : ℝ) : Prop :=
  ∃ (x : Fin n → ℝ) (A : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ),
    ∀ k < L, o ((A ^ k) x) = needleOutput β k

/-- The least width on every nonempty initial segment is the ceiling of half the
number of observed context lengths. -/
theorem least_width (L : ℕ) (hL : 0 < L) (β : ℝ) :
    IsLeast {n | Fits L n β} ((L + 1) / 2) := by
  let r := (L + 1) / 2
  have hr : 0 < r := by dsimp [r]; omega
  constructor
  · obtain ⟨x, A, o, h⟩ := width_r_matches_two_r_outputs r hr β
    exact ⟨x, A, o, fun k hk => h k (by dsimp [r]; omega)⟩
  · rintro n ⟨x, A, o, h⟩
    apply width_ge_of_needle_prefix x A o β
    intro k hk
    exact h k (by omega)

/-- The span of the head's exact continuation rows on unary words has infinite dimension. -/
theorem infinite_hankel_row_space (β : ℝ) :
    ¬Module.Finite ℝ (rowSpace (fun w : List Unit => needleOutput β w.length)) := by
  let f := fun w : List Unit => needleOutput β w.length
  intro hf
  let n := Module.finrank ℝ (rowSpace f)
  obtain ⟨x, T, o, h⟩ := (realizes_iff_hankel_finrank f n).mpr ⟨hf, le_rfl⟩
  let A := T ()
  have hc : T = fun _ => A := by funext a; cases a; rfl
  obtain ⟨k, _, hmiss⟩ := no_fixed_width_needle_realization x A o β
  apply hmiss
  have hw := h (List.replicate k ())
  rw [← wordMap_apply, hc, unary_word_power] at hw
  simpa [f] using hw

end
end SequenceOptim.Attention.UniformAttentionHankel
