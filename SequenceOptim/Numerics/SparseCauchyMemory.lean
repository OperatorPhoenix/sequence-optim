import SequenceOptim.Numerics.RootExponentialMemory
import SequenceOptim.Numerics.SparseCauchyNodes
import Mathlib.LinearAlgebra.Lagrange

/-!
# Sparse integer Hankel lower bounds for stationary linear memory

Positive Cauchy interpolation gives a componentwise inverse formula. Separated integer
scales turn its inverse budget into a lower bound for approximating all reciprocal outputs.
-/
namespace SequenceOptim.Numerics.SparseCauchyMemory

open Polynomial Matrix Finset
open scoped BigOperators Matrix
noncomputable section

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def cauchy (a : ι → ℝ) : Matrix ι ι ℝ := Matrix.of fun i j => 1/(a i+a j)
def ratioProduct (a : ι → ℝ) (i : ι) := ∏ l ∈ univ.erase i, (a i+a l)/|a i-a l|

private def denom (a : ι → ℝ) (i : ι) := ∏ l, (a i+a l)
private def diff (a : ι → ℝ) (i : ι) := ∏ l ∈ univ.erase i, (a l-a i)
private def leftInverse (a : ι → ℝ) : Matrix ι ι ℝ :=
  Matrix.of fun j i => denom a i * (Lagrange.basis univ a i).eval (-a j) / diff a j

private theorem diff_ne {a : ι → ℝ} (hinj : Function.Injective a) (j : ι) : diff a j ≠ 0 := by
  apply Finset.prod_ne_zero_iff.mpr
  exact fun l hl => sub_ne_zero.mpr (hinj.ne (Finset.mem_erase.mp hl).1)

private theorem leftInverse_mul {a : ι → ℝ} (ha : ∀ i, 0 < a i) (hinj : Function.Injective a) :
    leftInverse a * cauchy a = 1 := by
  ext j k
  let P : ℝ[X] := ∏ l ∈ univ.erase k, (X+C (a l))
  have evalP (x : ℝ) : P.eval x = ∏ l ∈ univ.erase k, (x+a l) := by simp [P,eval_prod]
  have hdeg : P.degree < #(univ : Finset ι) := by
    apply degree_le_natDegree.trans_lt
    apply WithBot.coe_lt_coe.mpr
    refine (natDegree_prod_le ..).trans_lt ?_
    simpa [natDegree_X_add_C] using Finset.card_erase_lt_of_mem (mem_univ k)
  have hinterp := congrArg (Polynomial.eval (-a j)) (Lagrange.eq_interpolate hinj.injOn hdeg)
  simp only [Lagrange.interpolate_apply,eval_finsetSum,eval_mul,eval_C] at hinterp
  have hden (i : ι) : denom a i / (a i + a k) = P.eval (a i) := by
    rw [evalP, eq_comm, eq_div_iff (add_pos (ha i) (ha k)).ne']
    exact Finset.prod_erase_mul _ _ (mem_univ k)
  have hmat : (leftInverse a * cauchy a) j k = P.eval (-a j) / diff a j := by
    rw [Matrix.mul_apply, hinterp, Finset.sum_div]
    apply Finset.sum_congr rfl
    intro i _
    simp only [leftInverse, cauchy,Matrix.of_apply,← hden]
    ring
  rw [hmat, Matrix.one_apply]
  by_cases hjk : j=k
  · subst k
    simp only [evalP]
    change (∏ l ∈ univ.erase j, (-a j+a l)) / diff a j = 1
    simpa [diff, sub_eq_neg_add] using div_self (diff_ne hinj j)
  · rw [if_neg hjk,evalP]
    have hz : (∏ l ∈ univ.erase k, (-a j+a l)) = 0 := by
      apply Finset.prod_eq_zero (Finset.mem_erase.mpr ⟨hjk,mem_univ j⟩)
      ring
    rw [hz,zero_div]

/-- Schechter's Cauchy inverse specializes to this absolute entry formula for positive nodes. -/
theorem cauchy_inverse_abs {a : ι → ℝ} (ha : ∀ i, 0 < a i) (hinj : Function.Injective a) (j i : ι) :
    |(cauchy a)⁻¹ j i| = 4*a j*a i/(a j+a i) * ratioProduct a j * ratioProduct a i := by
  let B (i : ι) := ∏ l ∈ univ.erase i, |a i-a l|
  let C' (i : ι) := ∏ l ∈ univ.erase i, (a i+a l)
  let U := ∏ l ∈ univ.erase i, (a j+a l)
  have hb (k : ι) : B k ≠ 0 := Finset.prod_ne_zero_iff.mpr fun l hl =>
    abs_ne_zero.mpr (sub_ne_zero.mpr (hinj.ne (Finset.mem_erase.mp hl).1.symm))
  have hd (k : ι) : denom a k = (2*a k)*C' k := by
    rw [denom, ← univ.mul_prod_erase (fun l => a k+a l) (mem_univ k)]
    ring
  have hU : U*(a j+a i) = denom a j := Finset.prod_erase_mul _ _ (mem_univ i)
  have hr (k : ι) : ratioProduct a k = C' k/B k := Finset.prod_div_distrib _ _
  have habs (k : ι) : |diff a k| = B k := by
    rw [diff, Finset.abs_prod]
    exact Finset.prod_congr rfl fun l _ => abs_sub_comm _ _
  have hl : |(Lagrange.basis univ a i).eval (-a j)| = U/B i := by
    rw [Lagrange.basis,eval_prod, Finset.abs_prod, ← Finset.prod_div_distrib]
    apply Finset.prod_congr rfl
    intro l _
    simp only [Lagrange.basisDivisor,eval_mul,eval_C,eval_sub,eval_X,abs_mul,abs_inv]
    rw [show -a j-a l = -(a j+a l) by ring, abs_neg, abs_of_pos (add_pos (ha j) (ha l))]
    ring
  have hdpos : 0 < denom a i := Finset.prod_pos fun l _ => add_pos (ha i) (ha l)
  rw [Matrix.inv_eq_left_inv (leftInverse_mul ha hinj), leftInverse, Matrix.of_apply,abs_div,abs_mul,
    abs_of_pos hdpos, hl, habs, hr, hr, hd]
  rw [hd] at hU
  have hs := (add_pos (ha j) (ha i)).ne'
  field_simp [hb,hs]
  linear_combination (2*a i*C' i)*hU


/-- An a priori bound on the separated-node products controls the componentwise inverse mass. -/
theorem cauchy_inverse_mass_bound {a : ι → ℝ} (ha : ∀ i, 0 < a i) (hinj : Function.Injective a)
    (A P : ℝ) (hu : ∀ i, a i ≤ A) (hp : ∀ i, ratioProduct a i ≤ P) :
    (∑ i, ∑ j, |(cauchy a)⁻¹ i j|) ≤ (Fintype.card ι:ℝ)^2 * (4*A*P^2) := by
  have hprod (i : ι) : 0 ≤ ratioProduct a i :=
    Finset.prod_nonneg fun j _ => div_nonneg (add_pos (ha i) (ha j)).le (abs_nonneg _)
  have each (i j : ι) : |(cauchy a)⁻¹ i j| ≤ 4*A*P^2 := by
    rw [cauchy_inverse_abs ha hinj]
    have hfrac : 4*a i*a j/(a i+a j) ≤ 4*A := by
      apply (div_le_iff₀ (add_pos (ha i) (ha j))).mpr
      have h1 := mul_le_mul_of_nonneg_right (hu i) (ha j).le
      have h2 := mul_nonneg (le_trans (ha i).le (hu i)) (ha i).le
      nlinarith
    have h4 : 0 ≤ 4*A := by linarith [(ha i).le,hu i]
    calc
      _ ≤ (4*A)*P*P := mul_le_mul (mul_le_mul hfrac (hp i) (hprod _) h4)
        (hp j) (hprod _) (mul_nonneg h4 ((hprod i).trans (hp i)))
      _ = _ := by ring
  calc
    _ ≤ ∑ _i : ι, ∑ _j : ι, 4*A*P^2 :=
      Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => each i j
    _ = _ := by simp only [Finset.sum_const,Finset.card_univ,nsmul_eq_mul]; ring

open SequenceOptim.Attention.UniformAttentionHankel
open SequenceOptim.Crystallization
open SwitchedHankelRealization

/-- Integer Cauchy samples appear with prefix a_j and suffix a_i−1.
A componentwise error times inverse mass below one forces full sample-block width. -/
theorem width_of_integer_cauchy_samples {n : ℕ} (a : ι → ℕ) (ha : ∀ i, 0 < a i)
    (hinj : Function.Injective a) (x : Fin n → ℝ)
    (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ) (β δ : ℝ) (hδ : 0 ≤ δ)
    (hsmall : δ*(∑ i, ∑ j, |(cauchy (fun i => (a i:ℝ)))⁻¹ i j|) < 1)
    (hfit : ∀ i j, |needleOutput β (a j + (a i-1)) - o ((T^(a j+(a i-1))) x)| ≤ δ) :
    Fintype.card ι ≤ n := by
  let e := (Fintype.equivFin ι).symm
  let a' (i : ι) : ℝ := a i
  let H := cauchy a'
  let R := H⁻¹
  have hR : R*H=1 := by
    have hp (i : ι) : 0 < a' i := Nat.cast_pos.mpr (ha i)
    have hj : Function.Injective a' := by intro i j he; exact hinj (Nat.cast_inj.mp he)
    change (cauchy a')⁻¹ * cauchy a' = 1
    rw [Matrix.inv_eq_left_inv (leftInverse_mul hp hj),leftInverse_mul hp hj]
  let p (i : Fin (Fintype.card ι)) := List.replicate (a (e i)) ()
  let s (i : Fin (Fintype.card ι)) := List.replicate (a (e i)-1) ()
  apply FiniteHankelCertificate.width_ge_of_invertible_block x (fun _ : Unit => T) o p s
  apply RobustAttentionMemory.det_ne_zero_of_inverse_budget (H.submatrix e e) (R.submatrix e e) _
    (by rw [Matrix.submatrix_mul_equiv, hR, Matrix.submatrix_one_equiv]) δ hδ
  · intro i j
    have hw (k : ℕ) (z : Fin n → ℝ) : wordMap (fun _ : Unit => T) (List.replicate k ()) z = (T^k) z := by
      induction k generalizing z with
      | zero => rfl
      | succ k ih => rw [List.replicate_succ,pow_succ,Module.End.mul_apply]; exact ih _
    change |1/((a (e i):ℝ)+(a (e j):ℝ)) -
      o (wordMap (fun _ : Unit => T) (List.replicate (a (e j)) () ++ List.replicate (a (e i)-1) ()) x)| ≤ δ
    rw [← List.replicate_add,hw]
    have h := hfit (e i) (e j)
    rw [needleOutput_eq, Nat.cast_add, Nat.cast_sub (by have := ha (e i); omega), Nat.cast_one] at h
    simpa only [show (a (e j):ℝ) + ((a (e i):ℝ)-1)+1=(a (e i):ℝ)+(a (e j):ℝ) by ring] using h
  · change δ*(∑ i,∑ j, |R (e i) (e j)|) < 1
    have hsum (i : ι) : (∑ j, |R i (e j)|) = ∑ j, |R i j| := e.sum_comp (fun j => |R i j|)
    simp only [hsum]
    rw [e.sum_comp (fun i => ∑ j, |R i j|)]
    exact hsmall


private theorem grid_budget (q : ℕ) (hq : 0 < q) (a : Fin q × Fin q → ℕ) (ha : ∀ i, 0 < a i)
    (hinj : Function.Injective a) (hu : ∀ i, a i ≤ 4^q*(2*q))
    (hratio : ∀ i, ratioProduct (fun i => (a i:ℝ)) i ≤ (2:ℝ)^(18*q)) :
    (∑ i, ∑ j, |(cauchy (fun i => (a i:ℝ)))⁻¹ i j|) ≤ (2:ℝ)^(48*q) := by
  let z : ℝ := 2^q
  have hz : 2 ≤ z := by
    have h := pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show 1 ≤ q by omega)
    simpa [z] using h
  have hqz : (q:ℝ) ≤ z := by dsimp [z]; exact_mod_cast (Nat.lt_two_pow_self (n := q)).le
  have h0 : 0 ≤ z := by linarith
  have hu' (i) : (a i:ℝ) ≤ (4:ℝ)^q*(2*q) := by exact_mod_cast hu i
  have h := cauchy_inverse_mass_bound (fun i => Nat.cast_pos.mpr (ha i))
    (fun _ _ he => hinj (Nat.cast_inj.mp he)) _ _ hu' hratio
  refine h.trans ?_
  simp only [Fintype.card_prod,Fintype.card_fin,Nat.cast_mul]
  rw [show (4:ℝ)^q=z^2 by dsimp [z]; rw [← pow_mul, mul_comm]; norm_num [pow_mul],
    show (2:ℝ)^(18*q)=z^18 by dsimp [z]; rw [← pow_mul,mul_comm],
    show (2:ℝ)^(48*q)=z^48 by dsimp [z]; rw [← pow_mul,mul_comm]]
  calc
    _ = 8*(q:ℝ)^5*z^38 := by ring
    _ ≤ z^3*z^5*z^38 := by
      gcongr
      · nlinarith [pow_le_pow_left₀ (by norm_num : (0:ℝ) ≤ 2) hz 3]
    _ = z^46 := by ring
    _ ≤ z^48 := pow_le_pow_right₀ (by linarith) (by decide)

private theorem finite_error_of_grid (q n : ℕ) (hn : n < q*q)
    (a : Fin q × Fin q → ℕ) (ha : ∀ i, 0 < a i) (hinj : Function.Injective a)
    (hu : ∀ i, a i ≤ 4^q*(2*q))
    (hmass : (∑ i, ∑ j, |(cauchy (fun i => (a i:ℝ)))⁻¹ i j|) ≤ (2:ℝ)^(48*q))
    (x : Fin n → ℝ) (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ))
    (o : (Fin n → ℝ) →ₗ[ℝ] ℝ) (β : ℝ) :
    ∃ k ≤ 4^q*(4*q), ((2:ℝ)^(48*q))⁻¹ ≤ |needleOutput β k - o ((T^k) x)| := by
  let E (k : ℕ) := |needleOutput β k - o ((T^k) x)|
  let W := 4^q*(4*q)
  obtain ⟨k,hk,hmax⟩ := (Finset.range (W+1)).exists_max_image E ⟨0,Finset.mem_range.mpr (by omega)⟩
  refine ⟨k,(Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)),?_⟩
  by_contra! h
  have hfit (i j) : E (a j+(a i-1)) ≤ E k := by
    apply hmax _ (Finset.mem_range.mpr ?_)
    have hw : W = 4^q*(2*q) + 4^q*(2*q) := by dsimp [W]; ring
    have := hu i
    have := hu j
    omega
  have hsmall : E k * (∑ i, ∑ j, |(cauchy (fun i => (a i:ℝ)))⁻¹ i j|) < 1 := by
    have hp : 0 < (2:ℝ)^(48*q) := by positivity
    refine (mul_le_mul_of_nonneg_left hmass (abs_nonneg _)).trans_lt ?_
    exact (mul_lt_mul_of_pos_right h hp).trans_eq (inv_mul_cancel₀ hp.ne')
  have hwid := width_of_integer_cauchy_samples a ha hinj x T o β (E k) (abs_nonneg _) hsmall hfit
  simp only [Fintype.card_prod,Fintype.card_fin] at hwid
  omega


/-- Strict all-horizons absolute tolerance using a real stationary linear update. -/
def FitsAt (ε : ℝ) (n : ℕ) : Prop :=
  ∃ (x : Fin n → ℝ) (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ),
    ∀ k : ℕ, |1/((k:ℝ)+1) - o ((T^k) x)| < ε

/-- A b-bit absolute error threshold for the complete scalar output sequence. -/
def Fits (b n : ℕ) : Prop := FitsAt ((2:ℝ)^b)⁻¹ n

private theorem dyadic_lower_of_finite_witness (b n : ℕ) (hfit : Fits b n)
    (hex : ∀ q : ℕ, 0 < q → n < q*q → ∀ (x : Fin n → ℝ)
      (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ),
      ∃ k ≤ 4^q*(4*q), ((2:ℝ)^(48*q))⁻¹ ≤ |needleOutput 0 k - o ((T^k) x)|) :
    (b/48)^2 ≤ n := by
  obtain ⟨x,T,o,h⟩ := hfit
  by_contra! hsmall
  let q := b/48
  have hn : n < q*q := by simpa [q,pow_two] using hsmall
  have hq : 0 < q := by by_contra! hz; have := Nat.le_zero.mp hz; simp [this] at hn
  obtain ⟨k,_,he⟩ := hex q hq hn x T o
  rw [needleOutput_eq] at he
  have hqb : 48*q ≤ b := by dsimp [q]; omega
  have hpow := pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) hqb
  exact (lt_irrefl _ <| (h k).trans_le ((inv_anti₀ (by positivity) hpow).trans he))

private theorem dyadic_upper_from_modes (b : ℕ)
    (h : ∃ w q : Fin ((2*(b+1)+1)*((b+1)+1)+1) → ℝ,
      (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ (∑ i,w i)=1 ∧
      ∀ k : ℕ, |1/((k:ℝ)+1) - ∑ i,w i*q i^k| ≤ 2*(2/3:ℝ)^(2*(b+1)+1)) :
    Fits b ((2*(b+1)+1)*((b+1)+1)+1) := by
  obtain ⟨w,q,_,_,he⟩ := h
  let n := (2*(b+1)+1)*((b+1)+1)+1
  let T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) := LinearMap.pi fun i => q i • LinearMap.proj i
  let o : (Fin n → ℝ) →ₗ[ℝ] ℝ := ∑ i,w i • LinearMap.proj i
  let x : Fin n → ℝ := fun _ => 1
  have hs (k : ℕ) (i : Fin n) : (T^k) x i = q i^k := by
    induction k with
    | zero => simp [x]
    | succ k ih =>
      rw [pow_succ' T,Module.End.mul_apply,pow_succ' (q i)]
      change q i * ((T^k) x i) = _
      rw [ih]
  refine ⟨x,T,o,fun k => ?_⟩
  have hout : o ((T^k) x) = ∑ i,w i*q i^k := by
    simp only [o,LinearMap.sum_apply,LinearMap.smul_apply,LinearMap.proj_apply,smul_eq_mul,hs]
  rw [hout]
  refine (he k).trans_lt ?_
  have hp : (0:ℝ)<(1/2:ℝ)^b := by positivity
  calc
    2*(2/3:ℝ)^(2*(b+1)+1) = (16/27)*(4/9:ℝ)^b := by
      rw [pow_succ, pow_mul, pow_succ]
      norm_num
      ring
    _ ≤ (16/27)*(1/2:ℝ)^b := mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by norm_num) (by norm_num) b) (by norm_num)
    _ < (1/2:ℝ)^b := by linarith
    _ = ((2:ℝ)^b)⁻¹ := by simp


open SparseCauchyNodes

/-- Absolute inverse mass for the explicit q-by-q grid of integer scales and offsets. -/
theorem sparse_grid_inverse_budget (q : ℕ) (hq : 0 < q) :
    (∑ i, ∑ j, |(cauchy (fun i => (node q i:ℝ)))⁻¹ i j|) ≤ (2:ℝ)^(48*q) :=
  grid_budget q hq (node q) (node_pos q hq) (node_injective q hq) (node_le q hq)
    (node_ratio_product_le q hq)

/-- Every stationary real linear response of width below q² incurs the stated error
at an integer horizon inside the explicit finite witness window. -/
theorem finite_horizon_width_obstruction (q n : ℕ) (hq : 0 < q) (hn : n < q*q)
    (x : Fin n → ℝ) (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ))
    (o : (Fin n → ℝ) →ₗ[ℝ] ℝ) (β : ℝ) :
    ∃ k ≤ 4^q*(4*q), ((2:ℝ)^(48*q))⁻¹ ≤ |needleOutput β k - o ((T^k) x)| :=
  finite_error_of_grid q n hn (node q) (node_pos q hq) (node_injective q hq) (node_le q hq)
    (sparse_grid_inverse_budget q hq) x T o β

/-- Inverting the finite obstruction gives a quadratic bound in the dyadic precision b. -/
theorem width_ge_of_dyadic_precision (b n : ℕ) (hfit : Fits b n) : (b/48)^2 ≤ n :=
  dyadic_lower_of_finite_witness b n hfit
    (fun q hq hn x T o => finite_horizon_width_obstruction q n hq hn x T o 0)

/-- Positive stable diagonal dynamics give the companion upper bound with the same order in b. -/
theorem dyadic_width_exists (b : ℕ) : Fits b ((2*b+3)*(b+2)+1) := by
  have h := dyadic_upper_from_modes b (RootExponentialMemory.positive_modes_root_exponential (b+1))
  convert h using 1
  ring

private theorem exists_fit (b : ℕ) : ∃ n, Fits b n := ⟨_,dyadic_width_exists b⟩

/-- Minimum real stationary linear state width for strict absolute error 2⁻ᵇ on every horizon. -/
def minimumWidth (b : ℕ) : ℕ := by
  classical
  exact Nat.find (exists_fit b)

/-- The minimum width at b bits of absolute output precision grows quadratically in b. -/
theorem minimum_width_dyadic_bounds (b : ℕ) :
    (b/48)^2 ≤ minimumWidth b ∧ minimumWidth b ≤ (2*b+3)*(b+2)+1 := by
  classical
  exact ⟨width_ge_of_dyadic_precision b _ (Nat.find_spec (exists_fit b)),
    Nat.find_min' (exists_fit b) (dyadic_width_exists b)⟩


/-- Every absolute tolerance in (0,1] belongs to a dyadic interval on which the lower
and upper bounds are both quadratic in the interval's binary precision index. -/
theorem width_bounds_at_tolerance (ε : ℝ) (hε : 0 < ε) (h1 : ε ≤ 1) :
    ∃ b : ℕ, ((2:ℝ)^(b+1))⁻¹ < ε ∧ ε ≤ ((2:ℝ)^b)⁻¹ ∧
      (∀ n, FitsAt ε n → (b/48)^2 ≤ n) ∧ FitsAt ε ((2*(b+1)+3)*((b+1)+2)+1) := by
  obtain ⟨b,hlo,hhi⟩ := exists_nat_pow_near_of_lt_one hε h1
    (by norm_num : (0:ℝ) < 2⁻¹) (by norm_num : (2:ℝ)⁻¹ < 1)
  rw [inv_pow] at hlo hhi
  refine ⟨b,hlo,hhi,fun n hn => ?_,?_⟩
  · obtain ⟨x,T,o,h⟩ := hn
    exact width_ge_of_dyadic_precision b n ⟨x,T,o,fun k => (h k).trans_le hhi⟩
  · obtain ⟨x,T,o,h⟩ := dyadic_width_exists (b+1)
    exact ⟨x,T,o,fun k => (h k).trans hlo⟩

end
end SequenceOptim.Numerics.SparseCauchyMemory
