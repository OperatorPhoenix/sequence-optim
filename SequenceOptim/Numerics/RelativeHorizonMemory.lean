import SequenceOptim.Attention.UniformAttentionHankel
import SequenceOptim.Numerics.RelativeHorizonQuadrature
import Mathlib.LinearAlgebra.Matrix.Gershgorin

/-! # Relative precision on finite and infinite reciprocal-response horizons -/
namespace SequenceOptim.Numerics.RelativeHorizonMemory
open Matrix Finset
open scoped BigOperators Matrix
open SequenceOptim.Attention.UniformAttentionHankel
open SequenceOptim.Crystallization
open SwitchedHankelRealization
noncomputable section

private def gap (A : ℝ) (i j : ℕ) : ℝ :=
  if j < i then A⁻¹^(i-1-j+1) else if i < j then A⁻¹^(j-1-i+1) else 0

private theorem gap_sum {r : ℕ} (A : ℝ) (ha : 1 < A) (i : Fin r) :
    (∑ j ∈ univ.erase i, gap A i.val j.val) ≤ 2/(A-1) := by
  let g (j : ℕ) := A⁻¹^(j+1)
  have hpos : 0 < A := by linarith
  have geo (n : ℕ) : (∑ j ∈ range n, g j) ≤ 1/(A-1) := by
    have he (l : ℕ) : (∑ j ∈ range l, g j)*(A-1) = 1-A⁻¹^l := by
      induction l with
      | zero => simp
      | succ l ih =>
        rw [sum_range_succ,add_mul,ih]
        dsimp [g]
        rw [pow_succ]
        field_simp
        ring
    apply (le_div_iff₀ (by linarith)).mpr
    rw [he]
    linarith [pow_nonneg (inv_nonneg.mpr hpos.le) n]
  let k := r-(i.val+1)
  have eq : i.val+1+k=r := by dsimp [k]; omega
  have left : (∑ j ∈ range i.val, gap A i.val j) = ∑ j ∈ range i.val,g j := by
    rw [← Finset.sum_range_reflect g i.val]
    exact Finset.sum_congr rfl fun j hj => by simp [gap,g,Finset.mem_range.mp hj]
  have right : (∑ j ∈ range k, gap A i.val (i.val+1+j)) = ∑ j ∈ range k, g j := by
    exact Finset.sum_congr rfl fun j _ => by
      simp [gap,g, show ¬i.val+1+j < i.val by omega,show i.val < i.val+1+j by omega]
  rw [Finset.sum_erase_eq_sub (mem_univ i), show gap A i.val i.val = 0 by simp [gap],sub_zero,
    Fin.sum_univ_eq_sum_range (gap A i.val), ← congrArg Finset.range eq, Finset.sum_range_add,
    Finset.sum_range_succ,left,right,show gap A i.val i.val=0 by simp [gap],add_zero]
  exact (add_le_add (geo i.val) (geo k)).trans_eq (by ring)

private theorem kernel_le_gap (A : ℝ) (ha : 1 < A) {i j : ℕ} (hne : i ≠ j) :
    A^i*A^j/(A^(2*i)+A^(2*j)) ≤ gap A i j := by
  have hA : 0 < A := by linarith
  have ordered (u v : ℕ) (huv : u < v) :
      A^u*A^v/(A^(2*u)+A^(2*v)) ≤ A⁻¹^(v-1-u+1) := by
    let d := v-1-u+1
    have hv : v = u+d := by dsimp [d]; omega
    have rat : A⁻¹^d = A^u/A^v := by
      have hepow : A^v = A^u*A^d := (congrArg (fun l : ℕ => A^l) hv).trans (pow_add ..)
      rw [hepow,inv_pow]
      field_simp
    change _ ≤ A⁻¹^d
    rw [rat,show A^(2*u)=(A^u)^2 by rw [←pow_mul,Nat.mul_comm],
      show A^(2*v)=(A^v)^2 by rw [←pow_mul,Nat.mul_comm]]
    apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
    nlinarith [mul_nonneg (pow_nonneg hA.le u) (sq_nonneg (A^u))]
  by_cases hij : i < j
  · simpa [gap,hij,not_lt.mpr hij.le] using ordered i j hij
  · have hji : j < i := by omega
    simpa [gap,hji,hij,mul_comm,add_comm] using ordered j i hji

/-- A width-n stationary real response must exceed the relative tolerance by the
stated finite horizon. Geometric node separation makes the scaled block diagonally dominant. -/
theorem geometric_horizon_obstruction (n A : ℕ) (hA : 1 < A) (δ : ℝ) (hδ : 0 ≤ δ)
    (hgap : 4*(1+δ) < (1-δ)*((A:ℝ)-1)) (x : Fin n → ℝ)
    (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ) :
    ∃ k ≤ 2*A^(2*n)-1, δ/((k:ℝ)+1) < |1/((k:ℝ)+1) - o ((T^k) x)| := by
  classical
  by_contra! hall
  let a (i : Fin (n+1)) := A^(2*i.val)
  let p (i : Fin (n+1)) := List.replicate (a i) ()
  let s (i : Fin (n+1)) := List.replicate (a i-1) ()
  let M := FiniteHankelCertificate.block (FiniteHankelCertificate.response x (fun _ : Unit => T) o) p s
  let v (i : Fin (n+1)) := (A:ℝ)^i.val
  let Z := Matrix.diagonal v * M * Matrix.diagonal v
  let H (i j : Fin (n+1)) : ℝ := v i*v j/((a i:ℝ)+a j)
  have hA' : 1 < (A:ℝ) := by exact_mod_cast hA
  have hA0 : 0 < (A:ℝ) := by linarith
  have apos (i) : 0 < a i := pow_pos (by omega) _
  have vpos (i) : 0 < v i := pow_pos hA0 _
  have ac (i) : (a i:ℝ)=(A:ℝ)^(2*i.val) := by simp [a]
  have Zi (i j : Fin (n+1)) : Z i j = (v i*v j)*M i j := by
    simp only [Z,Matrix.mul_diagonal,Matrix.diagonal_mul]
    ring
  have hw (k : ℕ) (z : Fin n → ℝ) : wordMap (fun _ : Unit => T) (List.replicate k ()) z = (T^k) z := by
    induction k generalizing z with
    | zero => rfl
    | succ k ih => rw [List.replicate_succ,pow_succ,Module.End.mul_apply]; exact ih _
  have Mij (i j) : M i j = o ((T^(a j+(a i-1))) x) := by
    change o (wordMap (fun _ : Unit => T) (List.replicate (a j) () ++ List.replicate (a i-1) ()) x) = _
    rw [← List.replicate_add,hw]
  have bounds (i j) : (1-δ)*H i j ≤ Z i j ∧ Z i j ≤ (1+δ)*H i j := by
    have hmax (k : Fin (n+1)) : a k ≤ A^(2*n) :=
      Nat.pow_le_pow_right (by omega) (by have := k.isLt; omega)
    have fit := hall (a j+(a i-1)) (by have := hmax i; have := hmax j; have := apos i; omega)
    rw [Nat.cast_add,Nat.cast_sub (by have := apos i; omega),Nat.cast_one,
      show (a j:ℝ)+((a i:ℝ)-1)+1=(a i:ℝ)+(a j:ℝ) by ring, ← Mij] at fit
    obtain ⟨l,u⟩ := abs_le.mp fit
    have v0 := (mul_pos (vpos i) (vpos j)).le
    have l' := mul_le_mul_of_nonneg_left l v0
    have u' := mul_le_mul_of_nonneg_left u v0
    rw [Zi]
    dsimp [H]
    simp only [div_eq_mul_inv] at l' u' ⊢
    constructor <;> linarith only [l',u']
  have hδ1 : δ < 1 := by
    by_contra! h
    nlinarith [mul_nonpos_of_nonpos_of_nonneg (by linarith : 1-δ ≤ 0) (by linarith : 0 ≤ (A:ℝ)-1)]
  have zpos (i j) : 0 < Z i j := (mul_pos (sub_pos.mpr hδ1)
    (div_pos (mul_pos (vpos i) (vpos j)) (add_pos (Nat.cast_pos.mpr (apos i)) (Nat.cast_pos.mpr (apos j))))).trans_le (bounds i j).1
  have diagonal (i) : H i i = 1/2 := by
    simp only [H,v,ac,pow_mul]
    field_simp
    ring
  have detZ : Z.det ≠ 0 := by
    apply det_ne_zero_of_sum_row_lt_diag
    intro i
    simp only [Real.norm_eq_abs,abs_of_pos (zpos _ _)]
    calc
      _ ≤ ∑ j ∈ univ.erase i,(1+δ)*gap (A:ℝ) i.val j.val := Finset.sum_le_sum fun j hj =>
        (bounds i j).2.trans (mul_le_mul_of_nonneg_left
          (by simpa only [H,v,ac] using kernel_le_gap (A:ℝ) hA' (Fin.val_ne_of_ne (Finset.mem_erase.mp hj).1.symm))
          (by linarith))
      _ ≤ (1+δ)*(2/((A:ℝ)-1)) := by
        rw [← Finset.mul_sum]
        exact mul_le_mul_of_nonneg_left (gap_sum _ hA' i) (by linarith)
      _ < (1-δ)*(1/2) := by
        rw [← mul_div_assoc]
        apply (div_lt_iff₀ (by linarith)).mpr
        linarith
      _ ≤ _ := (diagonal i) ▸ (bounds i i).1
  have detM : M.det ≠ 0 := by intro hz; simp [Z,Matrix.det_mul,hz] at detZ
  have hbad := FiniteHankelCertificate.width_ge_of_invertible_block x (fun _ : Unit => T) o p s detM
  omega


/-- Every fixed finite width misses each uniform relative accuracy below one. -/
theorem no_uniform_relative_accuracy (n : ℕ) (δ : ℝ) (hδ : 0 ≤ δ) (h1 : δ < 1)
    (x : Fin n → ℝ) (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ) :
    ∃ k : ℕ, δ/((k:ℝ)+1) < |1/((k:ℝ)+1)-o ((T^k) x)| := by
  obtain ⟨A,hA⟩ := exists_nat_gt (1+4*(1+δ)/(1-δ))
  have hd : 0 < 1-δ := sub_pos.mpr h1
  have ha' : (1:ℝ) < A := by linarith [div_pos (by linarith : 0<4*(1+δ)) hd]
  have hgap := (div_lt_iff₀ hd).mp (show 4*(1+δ)/(1-δ) < (A:ℝ)-1 by linarith)
  obtain ⟨k,_,hk⟩ := geometric_horizon_obstruction n A (by exact_mod_cast ha') δ hδ
    (by linarith) x T o
  exact ⟨k,hk⟩

/-- Fitting the first H+1 outputs to a non-strict relative tolerance. -/
def FitsRelative (δ : ℝ) (H n : ℕ) : Prop :=
  ∃ (x : Fin n → ℝ) (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ),
    ∀ k ≤ H, |1/((k:ℝ)+1)-o ((T^k) x)| ≤ δ/((k:ℝ)+1)

/-- At zero tolerance the minimum is the exact finite-Hankel width. -/
theorem zero_tolerance_least_width (H : ℕ) :
    IsLeast {n | FitsRelative 0 H n} ((H+2)/2) := by
  have he (n : ℕ) : FitsRelative 0 H n ↔ SequenceOptim.Attention.UniformAttentionHankel.Fits (H+1) n 0 := by
    constructor
    · rintro ⟨x,T,o,h⟩
      refine ⟨x,T,o,fun k hk => ?_⟩
      have hk' := h k (by omega)
      rw [zero_div,abs_nonpos_iff,sub_eq_zero] at hk'
      rw [needleOutput_eq]
      exact hk'.symm
    · rintro ⟨x,T,o,h⟩
      refine ⟨x,T,o,fun k hk => ?_⟩
      rw [h k (by omega),needleOutput_eq,sub_self,abs_zero,zero_div]
  have h := least_width (H+1) (by omega) 0
  exact ⟨(he _).mpr h.1,fun n hn => h.2 ((he n).mp hn)⟩

/-- The zero machine reaches relative error one at every horizon. -/
theorem one_le_tolerance_width_zero (δ : ℝ) (hδ : 1 ≤ δ) (H : ℕ) : FitsRelative δ H 0 := by
  refine ⟨0,0,0,fun k _ => ?_⟩
  simp only [LinearMap.zero_apply,sub_zero,abs_of_nonneg (by positivity : 0 ≤ 1/((k:ℝ)+1))]
  exact div_le_div_of_nonneg_right hδ (by positivity)

theorem negative_tolerance_no_fit (δ : ℝ) (hδ : δ < 0) (H n : ℕ) : ¬FitsRelative δ H n := by
  rintro ⟨x,T,o,h⟩
  have hz := (abs_nonneg _).trans (h 0 (Nat.zero_le _))
  norm_num at hz
  linarith

private theorem modes_fit {δ : ℝ} {H n : ℕ} (w q : Fin n → ℝ)
    (h : ∀ k ≤ H, |1/((k:ℝ)+1)-∑ i,w i*q i^k| ≤ δ/((k:ℝ)+1)) : FitsRelative δ H n := by
  let x : Fin n → ℝ := fun _ => 1
  let T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) := LinearMap.pi fun i => q i • LinearMap.proj i
  let o : (Fin n → ℝ) →ₗ[ℝ] ℝ := ∑ i,w i • LinearMap.proj i
  have hs (k : ℕ) (i) : (T^k) x i = q i^k := by
    induction k with
    | zero => simp [x]
    | succ k ih =>
      rw [pow_succ' T,Module.End.mul_apply,pow_succ' (q i)]
      change q i * ((T^k) x i) = _
      rw [ih]
  refine ⟨x,T,o,fun k hk => ?_⟩
  simpa only [o,LinearMap.sum_apply,LinearMap.smul_apply,LinearMap.proj_apply,smul_eq_mul,hs] using h k hk

private theorem dyadic_horizon_lower {δ : ℝ} {A : ℕ} (ha : 1 < A) (hd : 0 ≤ δ)
    (hg : 4*(1+δ) < (1-δ)*((A:ℝ)-1)) (h n : ℕ) (hfit : FitsRelative δ (2^h) n) :
    h/(2*A^2) ≤ n := by
  by_contra! hn
  obtain ⟨x,T,o,hfit⟩ := hfit
  obtain ⟨k,hk,hbad⟩ := geometric_horizon_obstruction n A ha δ hd hg x T o
  let c := 2*A^2
  have hc : 0 < c := by dsimp [c]; positivity
  have hn' : c*(n+1) ≤ h :=
    (Nat.le_div_iff_mul_le hc).mp (show n+1 ≤ h/c by exact hn) |> fun h => by simpa [Nat.mul_comm] using h
  have hpow : 2*A^(2*n) ≤ 2^h := by
    have hb : 2*A^2 ≤ 2^c := (Nat.lt_two_pow_self (n := c)).le
    calc
      2*A^(2*n) ≤ (2*A^2)^(n+1) := by
        rw [pow_succ,mul_pow,← pow_mul]
        have h1 : 1 ≤ 2^n := Nat.one_le_pow _ _ (by decide)
        have h2 : 1 ≤ A^2 := Nat.one_le_pow _ _ (by omega)
        nlinarith [Nat.mul_le_mul_left (A^(2*n)) h1, Nat.mul_le_mul_left (2^n*A^(2*n)) h2]
      _ ≤ (2^c)^(n+1) := Nat.pow_le_pow_left hb _
      _ = 2^(c*(n+1)) := (pow_mul ..).symm
      _ ≤ 2^h := Nat.pow_le_pow_right (by decide) hn'
  exact (not_lt_of_ge (hfit k (by omega))) hbad


private theorem exact_fits_relative (δ : ℝ) (hd : 0 ≤ δ) (H : ℕ) :
    ∃ n, FitsRelative δ H n := by
  obtain ⟨x,T,o,h⟩ := (zero_tolerance_least_width H).1
  exact ⟨_,x,T,o,fun k hk => (h k hk).trans (div_le_div_of_nonneg_right hd (by positivity))⟩

/-- Minimum state width for relative tolerance δ throughout the integer interval 0…H. -/
def minimumRelativeWidth (δ : ℝ) (hd : 0 ≤ δ) (H : ℕ) : ℕ := by
  classical
  exact Nat.find (exact_fits_relative δ hd H)

private theorem horizon_budget (δ : ℝ) (hδ : 0 < δ) (h1 : δ < 1) :
    ∃ r : ℝ, ∃ J : ℕ, 0 < r ∧ r < 1 ∧ 0 < J ∧ ∀ h : ℕ,
      (1-r)/r + (((2^h:ℕ):ℝ)+1)*r^(J*(h+2)) ≤ δ := by
  let r : ℝ := 1/(1+δ/2)
  have hr : 0 < r := by dsimp [r]; positivity
  have hr' : r < 1 := by dsimp [r]; apply (div_lt_one (by positivity)).mpr; linarith
  obtain ⟨J,hJ⟩ := exists_pow_lt_of_lt_one (by linarith : 0 < δ/2) hr'
  have hJ0 : 0 < J := by by_contra! hz; have := Nat.le_zero.mp hz; simp [this] at hJ; linarith
  refine ⟨r,J,hr,hr',hJ0,fun h => ?_⟩
  have ratio : (1-r)/r=δ/2 := by dsimp [r]; field_simp; ring
  have hrJ : r^J ≤ 1/2 := by linarith
  have h' : r^(J*(h+2)) ≤ (1/2:ℝ)^(h+1)*(δ/2) := by
    rw [pow_mul,pow_succ]
    exact mul_le_mul (pow_le_pow_left₀ (pow_nonneg hr.le _) hrJ _) hJ.le
      (pow_nonneg hr.le _) (by positivity)
  have hcast : (((2^h:ℕ):ℝ)+1) ≤ (2:ℝ)^(h+1) := by
    push_cast
    rw [pow_succ]
    linarith [one_le_pow₀ (by norm_num : (1:ℝ) ≤ 2) (n := h)]
  have bound := mul_le_mul hcast h' (pow_nonneg hr.le _) (by positivity)
  calc
    _ ≤ δ/2 + (2:ℝ)^(h+1)*((1/2:ℝ)^(h+1)*(δ/2)) := by rw [ratio]; linarith
    _ = δ := by rw [← mul_assoc,← mul_pow]; norm_num


/-- Every arbitrarily late tail contains a relative violation. Sampling times d(k+1)−1
gives the reciprocal sequence again after multiplying the readout by d. -/
theorem relative_error_after_burn_in (n L : ℕ) (δ : ℝ) (hδ : 0 ≤ δ) (h1 : δ < 1)
    (x : Fin n → ℝ) (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ) :
    ∃ k : ℕ, L ≤ k ∧ δ/((k:ℝ)+1) < |1/((k:ℝ)+1)-o ((T^k) x)| := by
  let d := L+1
  have hd : 0 < (d:ℝ) := by dsimp [d]; positivity
  obtain ⟨k,hk⟩ := no_uniform_relative_accuracy n δ hδ h1 ((T^L) x) (T^d) ((d:ℝ) • o)
  let j := d*k+L
  refine ⟨j,by dsimp [j]; omega,?_⟩
  have denom : (j:ℝ)+1=(d:ℝ)*((k:ℝ)+1) := by dsimp [j,d]; push_cast; ring
  have out : ((d:ℝ) • o) (((T^d)^k) ((T^L) x)) = (d:ℝ)*o ((T^j) x) := by
    rw [← pow_mul, LinearMap.smul_apply, ← Module.End.mul_apply, ← pow_add]
    rfl
  rw [out] at hk
  have hleft : (d:ℝ)*(δ/((j:ℝ)+1))=δ/((k:ℝ)+1) := by rw [denom]; field_simp
  have hs : (d:ℝ)*(1/((j:ℝ)+1))=1/((k:ℝ)+1) := by rw [denom]; field_simp
  apply lt_of_mul_lt_mul_left (a := (d:ℝ)) _ hd.le
  rw [hleft, ← abs_of_pos hd, ← abs_mul]
  rw [mul_sub,hs]
  exact hk

private theorem relative_width_mono {δ : ℝ} (hd : 0 ≤ δ) {G H : ℕ} (hh : G ≤ H) :
    minimumRelativeWidth δ hd G ≤ minimumRelativeWidth δ hd H := by
  classical
  obtain ⟨x,T,o,h⟩ := Nat.find_spec (exact_fits_relative δ hd H)
  exact Nat.find_min' _ ⟨x,T,o,fun k hk => h k (hk.trans hh)⟩

/-- At any fixed relative tolerance strictly between zero and one, width grows linearly
in the binary exponent of the horizon, with constants depending only on the tolerance. -/
theorem fixed_relative_logarithmic_width (δ : ℝ) (hδ : 0 < δ) (h1 : δ < 1) :
    ∃ C J : ℕ, 0 < C ∧ 0 < J ∧ ∀ h : ℕ,
      h/C ≤ minimumRelativeWidth δ hδ.le (2^h) ∧
      minimumRelativeWidth δ hδ.le (2^h) ≤ J*(h+2)+1 := by
  classical
  obtain ⟨A,hA⟩ := exists_nat_gt (1+4*(1+δ)/(1-δ))
  have hd : 0 < 1-δ := sub_pos.mpr h1
  have ha' : (1:ℝ) < A := by linarith [div_pos (by linarith : 0<4*(1+δ)) hd]
  have ha : 1 < A := by exact_mod_cast ha'
  have hg := (div_lt_iff₀ hd).mp (show 4*(1+δ)/(1-δ) < (A:ℝ)-1 by linarith)
  obtain ⟨r,J,hr,hr',hJ,budget⟩ := horizon_budget δ hδ h1
  refine ⟨2*A^2,J,by positivity,hJ,fun h => ⟨?_,?_⟩⟩
  · exact dyadic_horizon_lower ha hδ.le (by linarith) h _ (Nat.find_spec _)
  · obtain ⟨w,q,_,_,fit⟩ := RelativeHorizonQuadrature.relative_geometric_midpoint_upper
      (J*(h+2)) (2^h) r δ hr hr' (budget h)
    exact Nat.find_min' _ (modes_fit w q fit)

/-- Binary bracketing transfers the fixed-tolerance growth theorem to every positive integer horizon. -/
theorem all_horizon_relative_width_bounds (δ : ℝ) (hδ : 0 < δ) (h1 : δ < 1) :
    ∃ C J : ℕ, 0 < C ∧ 0 < J ∧ ∀ H : ℕ, 0 < H → ∃ h : ℕ, 2^h ≤ H ∧ H < 2^(h+1) ∧
      h/C ≤ minimumRelativeWidth δ hδ.le H ∧ minimumRelativeWidth δ hδ.le H ≤ J*(h+3)+1 := by
  obtain ⟨C,J,hC,hJ,bounds⟩ := fixed_relative_logarithmic_width δ hδ h1
  refine ⟨C,J,hC,hJ,fun H hH => ?_⟩
  obtain ⟨h,hl,hu⟩ := exists_nat_pow_near hH (by decide : 1 < (2:ℕ))
  exact ⟨h,hl,hu,(bounds h).1.trans (relative_width_mono hδ.le hl),
    (relative_width_mono hδ.le hu.le).trans (bounds (h+1)).2⟩

end
end SequenceOptim.Numerics.RelativeHorizonMemory

