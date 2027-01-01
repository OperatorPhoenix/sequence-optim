import SequenceOptim.Attention.UniformAttentionHankel

/-!
# Robust Hankel minors and stable approximations of the reciprocal attention response

The single nonzero value under uniform attention gives h(k)=1/(k+1). A finite inverse
certificate excludes low-dimensional linear realizations under nonzero entrywise error.
A positive sum of stable geometric modes approximates every horizon with explicit error.
-/

namespace SequenceOptim.Numerics.RobustAttentionMemory

open Matrix Finset
open scoped BigOperators Matrix Interval

noncomputable section

private theorem det_ne_zero_of_null {r : ℕ} (A : Matrix (Fin r) (Fin r) ℝ)
    (h : ∀ x, A *ᵥ x = 0 → x = 0) : A.det ≠ 0 := by
  apply isUnit_iff_ne_zero.mp
  apply (Matrix.isUnit_iff_isUnit_det _).mp
  apply Matrix.linearIndependent_cols_iff_isUnit.mp
  apply Matrix.mulVec_injective_iff.mp
  change Function.Injective A.mulVecLin
  exact LinearMap.ker_eq_bot.mp (Matrix.ker_mulVecLin_eq_bot_iff.mpr h)

private theorem abs_mulVec_le {r : ℕ} (M : Matrix (Fin r) (Fin r) ℝ) (x : Fin r → ℝ)
    (i : Fin r) : |(M *ᵥ x) i| ≤ ∑ j, |M i j| * |x j| := by
  simpa [Matrix.mulVec, dotProduct, abs_mul] using
    Finset.abs_sum_le_sum_abs (fun j => M i j * x j) Finset.univ

/-- A verified left inverse gives a componentwise perturbation radius in entrywise max norm. -/
theorem det_ne_zero_of_inverse_budget {r : ℕ} (H R A : Matrix (Fin r) (Fin r) ℝ)
    (hR : R * H = 1) (δ : ℝ) (_hδ : 0 ≤ δ) (he : ∀ i j, |H i j - A i j| ≤ δ)
    (hsmall : δ * (∑ i, ∑ j, |R i j|) < 1) : A.det ≠ 0 := by
  apply det_ne_zero_of_null A
  intro x hx
  let L := ∑ j, |x j|
  have hy (i : Fin r) : |(H *ᵥ x) i| ≤ δ * L := by
    have hEq : (H - A) *ᵥ x = H *ᵥ x := by simp [Matrix.sub_mulVec, hx]
    rw [← hEq]
    refine (abs_mulVec_le _ _ i).trans ?_
    rw [show δ * L = ∑ j, δ * |x j| from Finset.mul_sum ..]
    exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (he i j) (abs_nonneg _)
  have hxEq : R *ᵥ (H *ᵥ x) = x := by rw [Matrix.mulVec_mulVec, hR, Matrix.one_mulVec]
  have hL : L ≤ (∑ i, ∑ j, |R i j|) * (δ * L) := by
    rw [Finset.sum_mul]
    apply Finset.sum_le_sum
    intro i _
    rw [← congrFun hxEq i, Finset.sum_mul]
    exact (abs_mulVec_le _ _ i).trans (Finset.sum_le_sum fun j _ =>
      mul_le_mul_of_nonneg_left (hy j) (abs_nonneg _))
  have hzero : L ≤ 0 := by
    by_contra! hpos
    linarith [mul_lt_mul_of_pos_right hsmall hpos,
      show (∑ i, ∑ j, |R i j|) * (δ * L) = δ * (∑ i, ∑ j, |R i j|) * L by ring]
  funext i
  apply abs_nonpos_iff.mp
  exact (Finset.single_le_sum (fun j _ => abs_nonneg (x j)) (Finset.mem_univ i)).trans hzero

/-- When a diagonal sign change makes every inverse entry nonnegative, a rank-one
perturbation reaches singularity at the reciprocal absolute inverse sum. -/
theorem signed_rank_one_singular {r : ℕ} (H R : Matrix (Fin r) (Fin r) ℝ)
    (s : Fin r → ℝ) (hR : H * R = 1)
    (hsg : ∀ i j, s i * R i j * s j = |R i j|) (hpos : 0 < ∑ i, ∑ j, |R i j|) :
    (H - ((∑ i, ∑ j, |R i j|)⁻¹) • Matrix.vecMulVec s s).det = 0 := by
  let S := ∑ i, ∑ j, |R i j|
  let u := R *ᵥ s
  have hsu : dotProduct s u = S := by
    unfold S u dotProduct Matrix.mulVec
    simp only [dotProduct, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by
      simpa only [mul_assoc] using hsg i j
  have hu : u ≠ 0 := by
    intro h
    rw [h, dotProduct_zero] at hsu
    exact hpos.ne hsu
  have hHu : H *ᵥ u = s := by
    dsimp [u]
    rw [Matrix.mulVec_mulVec, hR, Matrix.one_mulVec]
  have hout : (Matrix.vecMulVec s s) *ᵥ u = S • s := by
    ext i
    change (∑ j, (s i * s j) * u j) = S * s i
    rw [← hsu, mul_comm (dotProduct _ _) _, dotProduct, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => mul_assoc ..
  have hnull : (H - S⁻¹ • Matrix.vecMulVec s s) *ᵥ u = 0 := by
    rw [Matrix.sub_mulVec, Matrix.smul_mulVec, hout, smul_smul, inv_mul_cancel₀ hpos.ne',
      one_smul, hHu, sub_self]
  by_contra hdet
  have hinj := Matrix.mulVec_injective_iff.mpr (Matrix.linearIndependent_cols_of_det_ne_zero hdet)
  exact hu (hinj (hnull.trans (Matrix.mulVec_zero _).symm))

open SequenceOptim.Attention.UniformAttentionHankel
open SequenceOptim.Crystallization
open SwitchedHankelRealization

/-- A uniform error budget on the first `2r-1` attention outputs certifies state width `r`. -/
theorem width_ge_of_approximate_needle {n r : ℕ} (x : Fin n → ℝ)
    (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ) (β δ : ℝ)
    (hδ : 0 ≤ δ) (hbudget : δ * (∑ i, ∑ j, |(hilbert r 1)⁻¹ i j|) < 1)
    (hfit : ∀ k ≤ 2*r-2, |needleOutput β k - o ((T^k) x)| ≤ δ) : r ≤ n := by
  let p (i : Fin r) := List.replicate i.val ()
  apply FiniteHankelCertificate.width_ge_of_invertible_block x (fun _ : Unit => T) o p p
  apply det_ne_zero_of_inverse_budget (hilbert r 1) (hilbert r 1)⁻¹ _
    (Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr (hilbert_det_ne_zero _ _ zero_lt_one)))
    δ hδ _ hbudget
  intro i j
  have hpower (k : ℕ) (z : Fin n → ℝ) :
      wordMap (fun _ : Unit => T) (List.replicate k ()) z = (T^k) z := by
    induction k generalizing z with
    | zero => rfl
    | succ k ih => rw [List.replicate_succ, pow_succ, Module.End.mul_apply]; exact ih _
  have h := hfit (j.val+i.val) (by have := i.isLt; have := j.isLt; omega)
  rw [needleOutput_eq] at h
  change |1/((i.val:ℝ)+(1+(j.val:ℝ))) -
    o (wordMap (fun _ : Unit => T) (List.replicate j.val () ++ List.replicate i.val ()) x)| ≤ δ
  rw [← List.replicate_add, hpower]
  simpa only [Nat.cast_add, add_comm, add_left_comm, add_assoc] using h

/-- The sign outer product for alternating signs is itself Hankel. Thus a certified
checkerboard inverse gives an extremal perturbation of the scalar output sequence. -/
theorem alternating_hilbert_singular {r : ℕ} (R : Matrix (Fin r) (Fin r) ℝ)
    (hR : hilbert r 1 * R = 1)
    (hs : ∀ i j, (-1:ℝ)^i.val * R i j * (-1)^j.val = |R i j|)
    (hp : 0 < ∑ i, ∑ j, |R i j|) :
    (Matrix.of fun i j : Fin r => hilbert r 1 i j -
      (-1:ℝ)^(i.val+j.val)/(∑ i, ∑ j, |R i j|)).det = 0 := by
  have h := signed_rank_one_singular _ _ (fun i : Fin r => (-1:ℝ)^i.val) hR hs hp
  convert h using 2
  ext i j
  simp [Matrix.vecMulVec, pow_add, div_eq_mul_inv, mul_comm]

/-- Power-series remainder on the unit interval after rescaling around its center.
The factor `1 - c^k - b` is the exact mass left after the constant and linear terms. -/
private theorem normalized_power_tail (c : ℝ) (hc : 0 ≤ c) (hc' : c ≤ 1) (k : ℕ) :
    ∃ b : ℝ, 0 ≤ b ∧ 0 ≤ 1 - c ^ k - b ∧ ∀ t : ℝ, |t| ≤ 1 →
      |(c + (1-c)*t)^k - c^k - b*t| ≤ (1-c^k-b)*t^2 := by
  induction k with
  | zero => exact ⟨0, le_rfl, by simp, by simp⟩
  | succ k ih =>
    obtain ⟨b, hb, hrem, htail⟩ := ih
    let b' := c*b + (1-c)*c^k
    have hcp : 0 ≤ 1-c := sub_nonneg.mpr hc'
    have budget : 1 - c^(k+1) - b' = 1 - c^k - b + (1-c)*b := by
      dsimp [b']
      ring
    refine ⟨b', by dsimp [b']; positivity, budget ▸ add_nonneg hrem (mul_nonneg hcp hb), ?_⟩
    intro t ht
    let y := c + (1-c)*t
    have hy : |y| ≤ 1 := by
      calc
        |y| ≤ |c| + |(1-c)*t| := abs_add_le ..
        _ ≤ c + (1-c)*1 := by
          rw [abs_of_nonneg hc, abs_mul, abs_of_nonneg hcp]
          gcongr
        _ = 1 := by ring
    have hsplit : y^(k+1) - c^(k+1) - b'*t =
        y*(y^k - c^k - b*t) + (1-c)*b*t^2 := by
      rw [pow_succ y, pow_succ c]
      dsimp only [b', y]
      ring
    change |y^(k+1) - c^(k+1) - b'*t| ≤ _
    rw [hsplit, budget, add_mul (1-c^k-b) ((1-c)*b)]
    refine (abs_add_le ..).trans (add_le_add ?_ ?_)
    · rw [abs_mul]
      exact (mul_le_mul_of_nonneg_right hy (abs_nonneg _)).trans
        (by simpa [y] using htail t ht)
    · rw [abs_of_nonneg (by positivity : 0 ≤ (1-c)*b*t^2)]

/-- A midpoint power quadrature bound depending on half-width relative to the distance
from the center to one, uniform in the integer exponent. -/
private theorem midpoint_cell_bound (a b : ℝ) (ha : 0 ≤ a) (hab : a < b) (hb : b ≤ 1) (k : ℕ) :
    let c := (a+b)/2
    |(b^(k+1)-a^(k+1))/((k:ℝ)+1) - (b-a)*c^k| ≤
      (b-a) * (((b-a)/2)/(1-c))^2 := by
  intro c
  have hc : 0 ≤ c := by dsimp [c]; linarith
  have hc' : c < 1 := by dsimp [c]; linarith
  have hd : 0 < 1-c := by linarith
  obtain ⟨lin, hlin, hrem, htail⟩ := normalized_power_tail c hc hc'.le k
  let slope := lin / (1-c)
  let affine (x : ℝ) := c^k + slope*(x-c)
  have hpoint (x : ℝ) (hx : x ∈ Set.Icc a b) :
      |x^k - affine x| ≤ (((b-a)/2)/(1-c))^2 := by
    have hx' : |x-c| ≤ (b-a)/2 := by
      rw [abs_le]
      dsimp [c]
      constructor <;> linarith [hx.1, hx.2]
    let t := (x-c)/(1-c)
    have ht : |t| ≤ ((b-a)/2)/(1-c) := by
      rw [abs_div, abs_of_pos hd]
      exact div_le_div_of_nonneg_right hx' hd.le
    have ht1 : |t| ≤ 1 := ht.trans (by rw [div_le_one hd]; dsimp [c]; linarith)
    have hsub : c + (1-c)*t = x := by dsimp [t]; field_simp; ring
    have h := htail t ht1
    rw [hsub] at h
    have haff : x^k - affine x = x^k - c^k - lin*t := by dsimp [affine, slope, t]; ring
    rw [haff]
    have hone : 1-c^k-lin ≤ 1 := by linarith [pow_nonneg hc k]
    refine h.trans ((mul_le_mul_of_nonneg_right hone (sq_nonneg t)).trans ?_)
    rw [one_mul, ← sq_abs t]
    exact pow_le_pow_left₀ (abs_nonneg t) ht 2
  have hbound := intervalIntegral.norm_integral_le_of_norm_le_const (a := a) (b := b)
    (f := fun x : ℝ => x^k - affine x) (C := (((b-a)/2)/(1-c))^2) (by
      intro x hx
      rw [Set.uIoc_of_le hab.le] at hx
      exact hpoint x ⟨hx.1.le, hx.2⟩)
  have haffint : (∫ x in a..b, affine x) = (b-a)*c^k := by
    dsimp [affine]
    rw [intervalIntegral.integral_add (by apply Continuous.intervalIntegrable; fun_prop)
        (by apply Continuous.intervalIntegrable; fun_prop),
      intervalIntegral.integral_const_mul, intervalIntegral.integral_sub
        (by apply Continuous.intervalIntegrable; fun_prop) (by apply Continuous.intervalIntegrable; fun_prop),
      integral_id, intervalIntegral.integral_const, intervalIntegral.integral_const]
    simp only [smul_eq_mul]
    dsimp [c]
    ring
  rw [intervalIntegral.integral_sub (by apply Continuous.intervalIntegrable; fun_prop)
      (by apply Continuous.intervalIntegrable; dsimp [affine]; fun_prop), integral_pow,
    haffint, Real.norm_eq_abs, abs_of_pos (sub_pos.mpr hab)] at hbound
  simpa [mul_comm] using hbound

private def edge (m j : ℕ) : ℝ := 1 - (j:ℝ)^3 / (m:ℝ)^3

private theorem cubic_cell_weight (M j : ℝ) (hM : 0 < M) (hj : 0 ≤ j) :
    let a := 1 - (j+1)^3/M
    let b := 1 - j^3/M
    (b-a) * (((b-a)/2)/(1-(a+b)/2))^2 ≤ 7/M := by
  intro a b
  let D := (j+1)^3
  let B := j^3
  have hBD : 0 < B+D := by dsimp [B,D]; positivity
  have hd : b-a = (D-B)/M := by dsimp [a,b,D,B]; ring
  have hc : 1-(a+b)/2 = (B+D)/(2*M) := by dsimp [a,b,D,B]; ring
  rw [hd, hc]
  have heq : (D-B)/M * (((D-B)/M/2)/((B+D)/(2*M)))^2 = ((D-B)^3/(B+D)^2)/M := by
    field_simp
  rw [heq]
  apply div_le_div_of_nonneg_right _ hM.le
  apply (div_le_iff₀ (sq_pos_of_pos hBD)).mpr
  dsimp [B,D]
  rw [← sub_nonneg]
  ring_nf
  positivity

/-- Cubic-graded midpoint atoms give normalized positive weights and strictly stable
geometric modes, with a uniform error budget for *all* integer horizons. -/
theorem positive_modes_uniform_quadratic (m : ℕ) (hm : 0 < m) :
    ∃ (w q : Fin m → ℝ), (∀ i, 0 < w i ∧ 0 ≤ q i ∧ q i < 1) ∧
      (∑ i, w i) = 1 ∧ ∀ k : ℕ,
        |(1/((k:ℝ)+1)) - ∑ i, w i * q i ^ k| ≤ 7/(m:ℝ)^2 := by
  let w (i : Fin m) := edge m i.val - edge m (i.val+1)
  let q (i : Fin m) := (edge m (i.val+1) + edge m i.val)/2
  have hmR : 0 < (m:ℝ)^3 := by positivity
  have ends (i : Fin m) : 0 ≤ edge m (i.val+1) ∧
      edge m (i.val+1) < edge m i.val ∧ edge m i.val ≤ 1 := by
    have hle : (i.val+1:ℝ) ≤ (m:ℝ) := by exact_mod_cast i.isLt
    dsimp [edge]
    push_cast
    constructor
    · exact sub_nonneg.mpr ((div_le_one hmR).mpr (pow_le_pow_left₀ (by positivity) hle 3))
    constructor
    · apply sub_lt_sub_left
      apply div_lt_div_of_pos_right _ hmR
      exact pow_lt_pow_left₀ (by linarith) (by positivity) (by decide)
    · linarith [div_nonneg (pow_nonneg (Nat.cast_nonneg i.val) 3) hmR.le]
  have e0 : edge m 0 = 1 := by simp [edge]
  have em : edge m m = 0 := by simp [edge, hm.ne']
  refine ⟨w, q, ?_, ?_, ?_⟩
  · intro i
    obtain ⟨ha, hab, hb⟩ := ends i
    dsimp [w, q]
    exact ⟨by linarith, by linarith, by linarith⟩
  · dsimp [w]
    rw [Fin.sum_univ_eq_sum_range (fun j => edge m j - edge m (j+1)),
      Finset.sum_range_sub', e0, em]
    ring
  · intro k
    let P (j : ℕ) := (edge m j)^(k+1)/((k:ℝ)+1)
    have hp : (∑ i : Fin m, (P i.val - P (i.val+1))) = 1/((k:ℝ)+1) := by
      rw [Fin.sum_univ_eq_sum_range (fun j => P j - P (j+1)), Finset.sum_range_sub']
      simp [P, e0, em]
    have hcell (i : Fin m) : |(P i.val-P (i.val+1)) - w i*(q i)^k| ≤ 7/(m:ℝ)^3 := by
      obtain ⟨ha, hab, hb⟩ := ends i
      have h := midpoint_cell_bound _ _ ha hab hb k
      have hg := cubic_cell_weight ((m:ℝ)^3) (i.val:ℝ) hmR (by positivity)
      change |((edge m i.val)^(k+1)/_ - (edge m (i.val+1))^(k+1)/_) - _| ≤ _
      rw [← sub_div]
      refine h.trans ?_
      simpa [edge] using hg
    rw [← hp, ← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun i _ => hcell i).trans ?_)
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hm0 : (m:ℝ) ≠ 0 := by positivity
    apply le_of_eq
    field_simp

end
end SequenceOptim.Numerics.RobustAttentionMemory
