import SequenceOptim.Numerics.SparseCauchyMemory
import SequenceOptim.Numerics.RectangularCauchyNodes
import SequenceOptim.Numerics.RelativeHorizonMemory
import SequenceOptim.Numerics.JointAbsoluteFrontier
import SequenceOptim.Foundations.JointRelativeQuadrature

/-! # Finite-rank certificates at relative accuracy across unrestricted scales -/
namespace SequenceOptim.Foundations.JointRelativeFrontier

open SequenceOptim.Numerics
open Matrix Finset SparseCauchyMemory
open scoped Matrix BigOperators
noncomputable section
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

omit [DecidableEq ι] in
private theorem abs_mulVec_bound (A : Matrix ι ι ℝ) (z : ι → ℝ) (i : ι) :
    |(A *ᵥ z) i| ≤ ∑ j, |A i j| * |z j| := by
  simpa [Matrix.mulVec,dotProduct,abs_mul] using
    Finset.abs_sum_le_sum_abs (fun j => A i j*z j) univ

/-- Row sums of a left inverse and of an additive error suffice for invertibility. -/
theorem det_ne_of_row_budgets (H R A : Matrix ι ι ℝ) (hR : R*H=1) (r e : ℝ)
    (hr : ∀ i, ∑ j, |R i j| ≤ r) (he : ∀ i, ∑ j, |H i j-A i j| ≤ e)
    (hs : r*e<1) : A.det ≠ 0 := by
  classical
  rcases isEmpty_or_nonempty ι with _ | _
  · simp
  apply isUnit_iff_ne_zero.mp
  apply (Matrix.isUnit_iff_isUnit_det _).mp
  apply Matrix.linearIndependent_cols_iff_isUnit.mp
  apply Matrix.mulVec_injective_iff.mp
  change Function.Injective A.mulVecLin
  apply LinearMap.ker_eq_bot.mp
  apply Matrix.ker_mulVecLin_eq_bot_iff.mpr
  intro x hx
  obtain ⟨i,_,hmax⟩ := univ.exists_max_image (fun i => |x i|) univ_nonempty
  let M := |x i|
  have M0 : 0 ≤ M := abs_nonneg _
  have em : 0 ≤ e := (sum_nonneg fun j _ => abs_nonneg _).trans (he i)
  have hy (j : ι) : |(H *ᵥ x) j| ≤ e*M := by
    have eq : (H-A) *ᵥ x = H *ᵥ x := by simp [Matrix.sub_mulVec,hx]
    rw [← eq]
    refine (abs_mulVec_bound _ _ _).trans ?_
    calc
      _ ≤ ∑ k, |H j k-A j k| * M := sum_le_sum fun k _ =>
        mul_le_mul_of_nonneg_left (hmax k (mem_univ _)) (abs_nonneg _)
      _ = (∑ k, |H j k-A j k|)*M := (sum_mul ..).symm
      _ ≤ _ := mul_le_mul_of_nonneg_right (he j) M0
  have hEq : R *ᵥ (H *ᵥ x) = x := by rw [Matrix.mulVec_mulVec,hR,Matrix.one_mulVec]
  have hm : M ≤ (r*e)*M := calc
    _ = |(R *ᵥ (H *ᵥ x)) i| := by rw [hEq]
    _ ≤ _ := abs_mulVec_bound _ _ _
    _ ≤ ∑ j, |R i j| * (e*M) := sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hy j) (abs_nonneg _)
    _ = (∑ j, |R i j|)*(e*M) := (sum_mul ..).symm
    _ ≤ r*(e*M) := mul_le_mul_of_nonneg_right (hr i) (mul_nonneg em M0)
    _ = _ := (mul_assoc ..).symm
  have hz : M ≤ 0 := by
    by_contra! hp
    have h := mul_lt_mul_of_pos_right hs hp
    linarith
  funext j
  exact abs_nonpos_iff.mp ((hmax j (mem_univ _)).trans hz)

private theorem inverse_cauchy_mul {a : ι → ℝ} (hp : ∀ i, 0 < a i) (hi : Function.Injective a) :
    (cauchy a)⁻¹*cauchy a = 1 := by
  classical
  rcases isEmpty_or_nonempty ι with _ | h
  · exact Subsingleton.elim _ _
  apply Matrix.nonsing_inv_mul
  by_contra hu
  obtain ⟨i⟩ := h
  have hP : 0 < ratioProduct a i := prod_pos fun j hj => div_pos (add_pos (hp i) (hp j))
    (abs_pos.mpr (sub_ne_zero.mpr (hi.ne (mem_erase.mp hj).1.symm)))
  have pos : 0 < |(cauchy a)⁻¹ i i| := by
    rw [cauchy_inverse_abs hp hi]
    exact mul_pos (mul_pos (div_pos (mul_pos (mul_pos (by norm_num) (hp i)) (hp i))
      (add_pos (hp i) (hp i))) hP) hP
  simp [Matrix.nonsing_inv_apply_not_isUnit _ hu] at pos

private theorem diag_cancel (d : ι → ℝ) (hd : ∀ i, 0 < d i) :
    Matrix.diagonal (fun i => (d i)⁻¹) * Matrix.diagonal d = 1 := by
  rw [Matrix.diagonal_mul_diagonal]
  simp [(hd _).ne']

/-- A row bound for the normalized Cauchy kernel controls every relative perturbation.
The number of rows does not appear in this certificate. -/
theorem relative_scaled_cauchy_det (a d : ι → ℝ) (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 < d i)
    (hi : Function.Injective a) (q P S δ : ℝ) (hq : 0 < q) (hδ : 0 ≤ δ)
    (hu : ∀ i, a i ≤ 2*q*(d i)^2) (hP : ∀ i, ratioProduct a i ≤ P)
    (hS : ∀ i, ∑ j, q*d i*d j/(a i+a j) ≤ S)
    (hs : (16*P^2*S)*(δ*S)<1) (Y : Matrix ι ι ℝ)
    (hY : ∀ i j, |(cauchy a) i j-Y i j| ≤ δ*(cauchy a) i j) : Y.det ≠ 0 := by
  let l (i : ι) := q*d i
  let G := Matrix.diagonal l*cauchy a*Matrix.diagonal d
  let R := Matrix.diagonal (fun i => (d i)⁻¹)*(cauchy a)⁻¹*Matrix.diagonal (fun i => (l i)⁻¹)
  let Z := Matrix.diagonal l*Y*Matrix.diagonal d
  have hl (i : ι) : 0 < l i := mul_pos hq (hd i)
  have lp := diag_cancel l hl
  have dp := diag_cancel d hd
  have inv : R*G=1 := by
    dsimp only [R,G]
    calc
      _ = Matrix.diagonal (fun i => (d i)⁻¹)*((cauchy a)⁻¹*
        ((Matrix.diagonal (fun i => (l i)⁻¹)*Matrix.diagonal l)*cauchy a))*Matrix.diagonal d := by
          simp only [Matrix.mul_assoc]
      _ = _ := by rw [lp,Matrix.one_mul,inverse_cauchy_mul ha hi,Matrix.mul_one,dp]
  have g (i j) : G i j=q*d i*d j/(a i+a j) := by
    simp only [G,Matrix.mul_diagonal,Matrix.diagonal_mul,cauchy,Matrix.of_apply,l]
    ring
  have gp (i j) : 0 ≤ G i j := by rw [g]; exact (div_pos (mul_pos (hl i) (hd j)) (add_pos (ha i) (ha j))).le
  have rp (i) : 0 ≤ ratioProduct a i :=
    prod_nonneg fun j _ => div_nonneg (add_pos (ha i) (ha j)).le (abs_nonneg _)
  have boundR (i j) : |R i j| ≤ (16*P^2)*G i j := by
    have eq : |R i j| =
        ((4*a i*a j/(a i+a j))/(d i*(q*d j)))*ratioProduct a i*ratioProduct a j := by
      simp only [R,Matrix.mul_diagonal,Matrix.diagonal_mul,abs_mul,abs_inv,
        abs_of_pos (hd i),abs_of_pos (hl j),cauchy_inverse_abs ha hi,l]
      ring
    have pref : (4*a i*a j/(a i+a j))/(d i*(q*d j)) ≤ 16*G i j := by
      rw [g]
      apply (div_le_iff₀ (mul_pos (hd i) (hl j))).mpr
      have h := mul_le_mul (hu i) (hu j) (ha j).le (by positivity)
      field_simp [show 0 < a i+a j from add_pos (ha i) (ha j)]
      nlinarith only [h]
    rw [eq]
    calc
      _ ≤ (16*G i j)*P*P := mul_le_mul
        (mul_le_mul pref (hP i) (rp _) (by linarith [gp i j])) (hP j) (rp _)
        (mul_nonneg (by linarith [gp i j]) ((rp _).trans (hP i)))
      _ = _ := by ring
  have boundE (i j) : |G i j-Z i j| ≤ δ*G i j := by
    have eq : G i j-Z i j = l i*((cauchy a) i j-Y i j)*d j := by
      simp only [G,Z,Matrix.mul_diagonal,Matrix.diagonal_mul]
      ring
    rw [eq,abs_mul,abs_mul,abs_of_pos (hl i),abs_of_pos (hd j)]
    calc
      _ ≤ (l i*(δ*(cauchy a) i j))*d j :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hY i j) (hl i).le) (hd j).le
      _ = _ := by simp only [G,Matrix.mul_diagonal,Matrix.diagonal_mul]; ring
  have Hsum (i : ι) : ∑ j,G i j ≤ S := by simpa only [g] using hS i
  have detZ := det_ne_of_row_budgets G R Z inv (16*P^2*S) (δ*S)
    (fun i => (sum_le_sum (fun j _ => boundR i j)).trans (by
      rw [← Finset.mul_sum]; exact mul_le_mul_of_nonneg_left (Hsum i) (by positivity)))
    (fun i => (sum_le_sum (fun j _ => boundE i j)).trans (by
      rw [← Finset.mul_sum]; exact mul_le_mul_of_nonneg_left (Hsum i) hδ)) hs
  intro hz
  simp [Z, Matrix.det_mul,hz] at detZ

private def decay (s t : ℕ) : ℝ := if t<s then (1/2:ℝ)^(s-1-t+1) else (1/2:ℝ)^(t-s)

private theorem decay_sum {L : ℕ} (s : Fin L) : ∑ t : Fin L, decay s.val t.val ≤ 3 := by
  let g (k : ℕ) := (1/2:ℝ)^(k+1)
  have geo (n : ℕ) : ∑ j ∈ range n,g j ≤ 1 := by
    have he (m : ℕ) : (∑ j ∈ range m,g j) = 1-(1/2:ℝ)^m := by
      induction m with
      | zero => simp
      | succ m ih => rw [sum_range_succ,ih]; dsimp [g]; rw [pow_succ]; ring
    rw [he]
    linarith [pow_nonneg (by norm_num : (0:ℝ) ≤ 1/2) n]
  let k := L-(s.val+1)
  have eq : s.val+1+k=L := by dsimp [k]; omega
  have left : (∑ j ∈ range s.val,decay s.val j) = ∑ j ∈ range s.val,g j := by
    rw [← sum_range_reflect g s.val]
    exact sum_congr rfl fun j hj => by simp [decay,g,mem_range.mp hj]
  have right : (∑ j ∈ range k,decay s.val (s.val+1+j)) = ∑ j ∈ range k,g j := by
    apply sum_congr rfl
    intro j _
    simp [decay,g,show ¬s.val+1+j<s.val by omega,show s.val+1+j-s.val=j+1 by omega]
  rw [Fin.sum_univ_eq_sum_range (decay s.val),← congrArg range eq,sum_range_add,sum_range_succ,
    left,right,show decay s.val s.val=1 by simp [decay]]
  linarith [geo s.val,geo k]

open RectangularCauchyNodes

private def scale {L q : ℕ} (i : Fin L × Fin q) : ℝ := 2^i.1.val

private theorem node_bounds {L q : ℕ} (i : Fin L × Fin q) :
    (q:ℝ)*(scale i)^2 ≤ node q i ∧ (node q i:ℝ) ≤ 2*q*(scale i)^2 := by
  have hp : (4:ℝ)^i.1.val=(scale i)^2 := by
    dsimp [scale]
    rw [← pow_mul, Nat.mul_comm]
    norm_num [pow_mul]
  simp only [node,Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat,Nat.cast_add,hp]
  have hi : (i.2.val:ℝ) ≤ q := by exact_mod_cast i.2.isLt.le
  have ha : 0 ≤ (i.2.val:ℝ) := by positivity
  constructor
  · nlinarith only [mul_nonneg (sq_nonneg (scale i)) ha]
  · nlinarith only [mul_le_mul_of_nonneg_left hi (sq_nonneg (scale i))]

private theorem normalized_row_sum (q L : ℕ) (hq : 0 < q) (i : Fin L × Fin q) :
    (∑ j : Fin L × Fin q, (q:ℝ)*scale i*scale j/((node q i:ℝ)+(node q j:ℝ))) ≤ 3*q := by
  have hqr : (0:ℝ)<q := by exact_mod_cast hq
  let K (i j : Fin L × Fin q) := (q:ℝ)*scale i*scale j/((node q i:ℝ)+(node q j:ℝ))
  have sc (j : Fin L × Fin q) : 0 < scale j := by dsimp [scale]; positivity
  have pt (i j : Fin L × Fin q) : 0 < (node q i:ℝ)+(node q j:ℝ) :=
    add_pos (Nat.cast_pos.mpr (node_pos q hq i)) (Nat.cast_pos.mpr (node_pos q hq j))
  have ratio (i j : Fin L × Fin q) : K i j ≤ scale i/scale j := by
    apply (div_le_div_iff₀ (pt i j) (sc j)).mpr
    have hi : 0 ≤ (node q i:ℝ) := by positivity
    nlinarith only [mul_le_mul_of_nonneg_left (node_bounds j).1 (sc i).le,
      mul_nonneg (sc i).le hi]
  have swap (i j : Fin L × Fin q) : K i j=K j i := by dsimp [K]; ring
  have dec (i j : Fin L × Fin q) (h : i.1.val ≤ j.1.val) :
      scale i/scale j=(1/2:ℝ)^(j.1.val-i.1.val) := by
    have hh : j.1.val=i.1.val+(j.1.val-i.1.val) := by omega
    have he : scale j=scale i*(2:ℝ)^(j.1.val-i.1.val) :=
      (congrArg (fun m : ℕ => (2:ℝ)^m) hh).trans (pow_add ..)
    rw [he,one_div,inv_pow]
    field_simp [(sc i).ne']
  have bounded (j : Fin L × Fin q) : K i j ≤ decay i.1.val j.1.val := by
    by_cases h : j.1.val < i.1.val
    · rw [swap,decay,if_pos h,show i.1.val-1-j.1.val+1=i.1.val-j.1.val by omega,← dec j i h.le]
      exact ratio j i
    · rw [decay,if_neg h,← dec i j (by omega)]
      exact ratio i j
  calc
    _ ≤ ∑ j : Fin L × Fin q,decay i.1.val j.1.val := sum_le_sum fun j _ => bounded j
    _ = (q:ℝ)*(∑ t : Fin L,decay i.1.val t.val) := by
      rw [Fintype.sum_prod_type]
      simp [Finset.mul_sum]
    _ ≤ _ := by simpa [mul_comm] using mul_le_mul_of_nonneg_left (decay_sum i.1) hqr.le

open SequenceOptim.Crystallization
open SwitchedHankelRealization

/-- Positive precision can be certified on q offsets per scale, with no bound on
the number of scales. The witness is an actual integer context length. -/
theorem relative_rectangular_width (q L n : ℕ) (hq : 0 < q) (hn : n < q*L)
    (x : Fin n → ℝ) (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ) :
    ∃ k ≤ 4*q*4^L, ((2:ℝ)^(48*q))⁻¹/((k:ℝ)+1) < |1/((k:ℝ)+1)-o ((T^k) x)| := by
  classical
  by_contra! hall
  let a : Fin L × Fin q → ℕ := node q
  let ar (i : Fin L × Fin q) := (a i:ℝ)
  let P := (2:ℝ)^(18*q)
  let δ := ((2:ℝ)^(48*q))⁻¹
  let Y : Matrix (Fin L × Fin q) (Fin L × Fin q) ℝ :=
    Matrix.of fun i j => o ((T^(a j+(a i-1))) x)
  have ap (i) : 0 < a i := node_pos q hq i
  have apos (i) : 0 < ar i := Nat.cast_pos.mpr (ap i)
  have inj : Function.Injective ar := fun _ _ h => node_injective q hq (Nat.cast_inj.mp h)
  have dpos (i : Fin L × Fin q) : 0 < scale i := by dsimp [scale]; positivity
  have hY (i j) : |(cauchy ar) i j-Y i j| ≤ δ*(cauchy ar) i j := by
    have hi := node_le q hq i
    have hj := node_le q hq j
    change a i ≤ 4^L*(2*q) at hi
    change a j ≤ 4^L*(2*q) at hj
    have hw : 4*q*4^L=4^L*(2*q)+4^L*(2*q) := by ring
    have h := hall (a j+(a i-1)) (by omega)
    rw [Nat.cast_add,Nat.cast_sub (by have := ap i; omega),Nat.cast_one,
      show (a j:ℝ)+((a i:ℝ)-1)+1=ar i+ar j by dsimp [ar]; ring] at h
    simpa only [δ,Y,cauchy,Matrix.of_apply,div_eq_mul_inv,one_mul] using h
  have hbudget : (16*P^2*(3*(q:ℝ)))*(δ*(3*q))<1 := by
    have hp : 0 < (2:ℝ)^(48*q) := by positivity
    have hc : (144:ℝ) ≤ (2:ℝ)^(8*q) := by
      exact (show (144:ℝ) ≤ (2:ℝ)^8 by norm_num).trans
        (pow_le_pow_right₀ (by norm_num) (by omega))
    have hqr : (q:ℝ) ≤ (2:ℝ)^q := by exact_mod_cast (Nat.lt_two_pow_self (n:=q)).le
    have hq2 := pow_le_pow_left₀ (by positivity : 0 ≤ (q:ℝ)) hqr 2
    have hbound : 144*(q:ℝ)^2*P^2 < (2:ℝ)^(48*q) := calc
      _ ≤ (2:ℝ)^(8*q)*((2:ℝ)^q)^2*P^2 :=
        mul_le_mul_of_nonneg_right (mul_le_mul hc hq2 (sq_nonneg _) (by positivity)) (sq_nonneg _)
      _ = (2:ℝ)^(46*q) := by dsimp [P]; rw [← pow_mul,← pow_mul,← pow_add,← pow_add]; congr 1; omega
      _ < _ := pow_lt_pow_right₀ (by norm_num) (by omega)
    change (16*P^2*(3*(q:ℝ)))*(((2:ℝ)^(48*q))⁻¹*(3*q)) < 1
    calc
      _ = (144*(q:ℝ)^2*P^2)/((2:ℝ)^(48*q)) := by ring
      _ < 1 := (div_lt_one hp).mpr hbound
  have detY := relative_scaled_cauchy_det ar scale apos dpos inj q P (3*q) δ
    (Nat.cast_pos.mpr hq) (by dsimp [δ]; positivity) (fun i => (node_bounds i).2)
    (fun i => node_ratio_product_le q hq i) (normalized_row_sum q L hq) hbudget Y hY
  let e := (Fintype.equivFin (Fin L × Fin q)).symm
  let p (i : Fin (Fintype.card (Fin L × Fin q))) := List.replicate (a (e i)) ()
  let s (i : Fin (Fintype.card (Fin L × Fin q))) := List.replicate (a (e i)-1) ()
  have hw (k : ℕ) (z : Fin n → ℝ) :
      wordMap (fun _ : Unit => T) (List.replicate k ()) z=(T^k) z := by
    induction k generalizing z with
    | zero => rfl
    | succ k ih => rw [List.replicate_succ,pow_succ,Module.End.mul_apply]; exact ih _
  have eq : FiniteHankelCertificate.block (FiniteHankelCertificate.response x (fun _ : Unit => T) o)
      p s = Y.submatrix e e := by
    ext i j
    change o (wordMap (fun _ : Unit => T) (List.replicate (a (e j)) () ++
      List.replicate (a (e i)-1) ()) x) = o ((T^_) x)
    rw [← List.replicate_add,hw]
  have width := FiniteHankelCertificate.width_ge_of_invertible_block x (fun _ : Unit => T) o p s
    (by rw [eq,Matrix.det_submatrix_equiv_self]; exact detY)
  exact hn.not_ge (by simpa [Nat.mul_comm] using width)

open RelativeHorizonMemory

/-- The joint relative-precision scale, including the coarse-precision regime. -/
def relativeScale (b H : ℕ) :=
  let q := min (b/48) (H/16)
  (q+1)*(1+Nat.log 4 (H/(16*(q+1))))

private theorem half_log_bound (H n : ℕ) (fit : FitsRelative (1/2) H n) :
    1+Nat.log 4 (H/16) ≤ 6*n := by
  obtain ⟨x,T,o,h⟩ := fit
  have hn : 0 < n := by
    by_contra! hz
    obtain rfl : n=0 := by omega
    have hx : x=0 := Subsingleton.elim _ _
    have h0 := h 0 (Nat.zero_le _)
    rw [hx,pow_zero,Module.End.one_apply,map_zero] at h0
    norm_num at h0
  obtain ⟨k,hk,he⟩ := geometric_horizon_obstruction n 16 (by decide) (1/2) (by norm_num)
    (by norm_num) x T o
  have hH : H<2*16^(2*n) := by
    have : H<k := by by_contra! hle; exact he.not_ge (h k hle)
    omega
  have hpow : H/16<4^(4*n+1) := calc
    _ ≤ H := Nat.div_le_self _ _
    _ < 2*16^(2*n) := hH
    _ ≤ _ := by
      rw [show (16:ℕ)=4^2 by decide,← pow_mul,show 2*(2*n)=4*n by ring,pow_succ]
      omega
  have := Nat.log_lt_of_lt_pow' (by omega : 4*n+1 ≠ 0) hpow
  omega

/-- Lower bound for every finite horizon and every positive dyadic precision index,
allowing arbitrary real stationary updates and non-strict output error. -/
theorem relative_joint_lower (b H n : ℕ) (hb : 0 < b) (fit : FitsRelative ((2:ℝ)^b)⁻¹ H n) :
    relativeScale b H ≤ 6*n := by
  let q := min (b/48) (H/16)
  let D := 1+Nat.log 4 (H/(16*(q+1)))
  change (q+1)*D ≤ 6*n
  have hqb : q ≤ b/48 := min_le_left _ _
  have hqH : q ≤ H/16 := min_le_right _ _
  obtain ⟨x,T,o,h⟩ := fit
  by_cases hq : q=0
  · have hh : ((2:ℝ)^b)⁻¹ ≤ 1/2 := by
      have h2 : (2:ℝ) ≤ 2^b := by simpa using (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show 1 ≤ b by omega))
      simpa only [one_div] using inv_anti₀ (by norm_num : (0:ℝ)<2) h2
    have lower := half_log_bound H n ⟨x,T,o,fun k hk =>
      (h k hk).trans (div_le_div_of_nonneg_right hh (by positivity))⟩
    simpa [D,hq] using lower
  have qpos : 0 < q := by omega
  let L := 1+Nat.log 4 (H/(16*q))
  have hH : 16*q ≤ H := by omega
  have hd : 0 < H/(16*q) := Nat.div_pos hH (by positivity)
  have hw : 4*q*4^L ≤ H := calc
    _ = (16*q)*4^(Nat.log 4 (H/(16*q))) := by dsimp [L]; rw [pow_add]; ring
    _ ≤ (16*q)*(H/(16*q)) := Nat.mul_le_mul_left _ (Nat.pow_log_le_self _ hd.ne')
    _ ≤ _ := by simpa [Nat.mul_comm] using Nat.div_mul_le_self H (16*q)
  have hwidth : q*L ≤ n := by
    by_contra! hn
    obtain ⟨k,hk,he⟩ := relative_rectangular_width q L n qpos hn x T o
    have hbits := inv_anti₀ (by positivity : 0<(2:ℝ)^(48*q))
      (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show 48*q ≤ b by omega))
    exact he.not_ge ((h k (hk.trans hw)).trans (div_le_div_of_nonneg_right hbits (by positivity)))
  have hquot : H/(16*(q+1)) ≤ H/(16*q) := Nat.div_le_div_left (by omega) (by positivity)
  have hDL : D ≤ L := Nat.add_le_add_left (Nat.log_mono_right hquot) _
  calc
    _ ≤ (2*q)*L := Nat.mul_le_mul (by omega) hDL
    _ = 2*(q*L) := by ring
    _ ≤ 2*n := Nat.mul_le_mul_left _ hwidth
    _ ≤ _ := by omega

/-- Positive normalized stable modes achieving strict finite relative error. -/
def PositiveRelativeFit (b H n : ℕ) : Prop :=
  ∃ w r : Fin n → ℝ, (∀ i, 0 < w i ∧ 0 < r i ∧ r i < 1) ∧ (∑ i,w i)=1 ∧
    ∀ k ≤ H, |1/((k:ℝ)+1)-∑ i,w i*r i^k| < ((2:ℝ)^b)⁻¹/((k:ℝ)+1)

private theorem positive_relative_frontier_of_panels (b H : ℕ)
    (panel : ∀ J : ℕ, H ≤ (b+1)*2^J → PositiveRelativeFit b H ((J+1)*(8*b+25))) :
    ∃ n ≤ 3000*relativeScale b H, PositiveRelativeFit b H n := by
  let q := min (b/48) (H/16)
  let L := 1+Nat.log 4 (H/(16*(q+1)))
  change ∃ n ≤ 3000*((q+1)*L), PositiveRelativeFit b H n
  have hL : 0 < L := by dsimp [L]; omega
  by_cases short : q=H/16
  · have hH : H ≤ (b+1)*2^H := calc
      _ ≤ 2^H := (Nat.lt_two_pow_self (n:=H)).le
      _ ≤ _ := Nat.le_mul_of_pos_left _ (by omega)
    obtain ⟨w,r,hp,hw,he⟩ := panel H hH
    obtain ⟨n,hn,f,v,hv,hnorm,hk⟩ := JointAbsoluteFrontier.compress_positive_moments H _ w r
      (fun i => (hp i).1) hw
    refine ⟨n,hn.trans ?_,v,r ∘ f,fun i => ⟨hv i,(hp _).2⟩,hnorm,fun k hkH => ?_⟩
    · have hshort : H+1 ≤ 16*(q+1) := by omega
      exact hshort.trans (by nlinarith [Nat.mul_le_mul_left (q+1) hL])
    · simpa only [Function.comp_apply,hk k hkH] using he k hkH
  have qeq : q=b/48 := by dsimp [q] at short ⊢; omega
  have hpow : H/(16*(q+1)) < 4^L := by
    simpa only [L,Nat.add_comm 1 (Nat.log 4 (H/(16*(q+1))))] using Nat.lt_pow_succ_log_self (by decide : 1<4) (H/(16*(q+1)))
  have hH : H ≤ (b+1)*2^(4+2*L) := calc
    _ ≤ 4^L*(16*(q+1)) := ((Nat.div_lt_iff_lt_mul (by positivity)).mp hpow).le
    _ ≤ 4^L*(16*(b+1)) := Nat.mul_le_mul_left _ (by omega)
    _ = _ := by rw [pow_add (2:ℕ) 4 (2*L),pow_mul (2:ℕ) 2 L]; ring
  refine ⟨_,?_,panel (4+2*L) hH⟩
  have hcost := Nat.mul_le_mul (show 4+2*L+1 ≤ 7*L by omega)
    (show 8*b+25 ≤ 401*(q+1) by omega)
  nlinarith only [hcost,Nat.zero_le ((q+1)*L)]

/-- A normalized positive stable mixture achieves relative precision throughout
the joint range, at a universal multiple of the explicit two-parameter scale. -/
theorem positive_joint_relative_upper (b H : ℕ) :
    ∃ n ≤ 3000*relativeScale b H, PositiveRelativeFit b H n := by
  apply positive_relative_frontier_of_panels b H
  intro J hJ
  obtain ⟨w,r,hp,hw,he⟩ := JointRelativeQuadrature.joint_relative_upper b J H hJ
  refine ⟨w,r,hp,hw,fun k hk => (lt_div_iff₀ (by positivity)).mpr ?_⟩
  simpa [mul_comm] using he k hk

/-- Any finite real weighted geometric mixture is a stationary linear realization
of precisely the same width, for all horizons. -/
theorem geometric_outputs_realized {n : ℕ} (w r : Fin n → ℝ) :
    ∃ (x : Fin n → ℝ) (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ),
      ∀ k : ℕ, o ((T^k) x)=∑ i,w i*r i^k := by
  let x : Fin n → ℝ := fun _ => 1
  let T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) := LinearMap.pi fun i => r i • LinearMap.proj i
  let o : (Fin n → ℝ) →ₗ[ℝ] ℝ := ∑ i,w i • LinearMap.proj i
  have hs (k : ℕ) (i : Fin n) : (T^k) x i=r i^k := by
    induction k with
    | zero => simp [x]
    | succ k ih =>
      rw [pow_succ' T,Module.End.mul_apply,pow_succ' (r i)]
      change r i*((T^k) x i)=_
      rw [ih]
  exact ⟨x,T,o,fun k => by
    simp only [o,LinearMap.sum_apply,LinearMap.smul_apply,LinearMap.proj_apply,smul_eq_mul,hs]⟩

/-- The arbitrary-matrix minimum at weak relative dyadic tolerance. -/
def minimumWidth (b H : ℕ) := minimumRelativeWidth ((2:ℝ)^b)⁻¹ (by positivity) H

private theorem minimum_least (b H : ℕ) : IsLeast {n | FitsRelative ((2:ℝ)^b)⁻¹ H n} (minimumWidth b H) := by
  classical
  exact ⟨Nat.find_spec _,fun _ => Nat.find_min' _⟩

/-- A single pair of constants characterizes minimum width for every positive
dyadic precision and horizon. Width continues growing as new scales become visible. -/
theorem joint_relative_width (b H : ℕ) (hb : 0 < b) :
    relativeScale b H ≤ 6*minimumWidth b H ∧ minimumWidth b H ≤ 3000*relativeScale b H := by
  have hl := minimum_least b H
  obtain ⟨n,hn,w,r,_,_,he⟩ := positive_joint_relative_upper b H
  obtain ⟨x,T,o,hout⟩ := geometric_outputs_realized w r
  exact ⟨relative_joint_lower b H _ hb hl.1,(hl.2 ⟨x,T,o,fun k hk => by rw [hout]; exact (he k hk).le⟩).trans hn⟩

/-- Weak relative accuracy one is attained by the zero-dimensional response. -/
theorem zero_bit_width (H : ℕ) : minimumWidth 0 H=0 := by
  apply Nat.eq_zero_of_le_zero
  apply (minimum_least 0 H).2
  simpa using one_le_tolerance_width_zero 1 le_rfl H

/-- At strict relative tolerance one a single decay works on the entire infinite
sequence. Width zero already fails at k=0. -/
theorem strict_unit_relative_least : IsLeast {n : ℕ | ∃ (x : Fin n → ℝ)
    (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ),
    ∀ k : ℕ, |1/((k:ℝ)+1)-o ((T^k) x)| < 1/((k:ℝ)+1)} 1 := by
  constructor
  · obtain ⟨x,T,o,hout⟩ := geometric_outputs_realized (n := 1) (fun _ => 1) (fun _ => 1/2)
    refine ⟨x,T,o,fun k => ?_⟩
    have hc : (k:ℝ)+1 ≤ (2:ℝ)^k := by exact_mod_cast Nat.lt_two_pow_self (n:=k)
    have ha : (1/2:ℝ)^k ≤ 1/((k:ℝ)+1) := by
      simpa only [one_div,inv_pow] using inv_anti₀ (by positivity : 0<(k:ℝ)+1) hc
    rw [hout]
    simp only [Fin.sum_univ_one,one_mul]
    rw [abs_of_nonneg (sub_nonneg.mpr ha)]
    linarith [pow_pos (by norm_num : (0:ℝ)<1/2) k]
  · rintro n ⟨x,T,o,h⟩
    by_contra! hz
    obtain rfl : n=0 := by omega
    have hx : x=0 := Subsingleton.elim _ _
    have he := h 0
    rw [hx,pow_zero,Module.End.one_apply,map_zero] at he
    norm_num at he

private theorem scale_next (b H : ℕ) : relativeScale (b+1) H ≤ 2*relativeScale b H := by
  let q := min (b/48) (H/16)
  let r := min ((b+1)/48) (H/16)
  have hr : q ≤ r := by dsimp [q,r]; omega
  have hr' : r ≤ q+1 := by dsimp [q,r]; omega
  have hd : H/(16*(r+1)) ≤ H/(16*(q+1)) := Nat.div_le_div_left (by omega) (by positivity)
  have step := Nat.mul_le_mul (show r+1 ≤ 2*(q+1) by omega)
    (Nat.add_le_add_left (Nat.log_mono_right (b:=4) hd) 1)
  exact step.trans_eq (by dsimp only [relativeScale]; ring)

/-- For every real tolerance up to one half, adjacent dyadic precisions bound the
same minimum within universal constants. -/
theorem real_relative_width (δ : ℝ) (hd : 0 < δ) (hu : δ ≤ 1/2) (H : ℕ) :
    ∃ b : ℕ, 0 < b ∧ ((2:ℝ)^(b+1))⁻¹ < δ ∧ δ ≤ ((2:ℝ)^b)⁻¹ ∧
      relativeScale b H ≤ 6*minimumRelativeWidth δ hd.le H ∧
      minimumRelativeWidth δ hd.le H ≤ 6000*relativeScale b H := by
  classical
  obtain ⟨b,lo,hi⟩ := exists_nat_pow_near_of_lt_one hd (by linarith : δ ≤ 1)
    (by norm_num : (0:ℝ)<2⁻¹) (by norm_num : (2:ℝ)⁻¹<1)
  rw [inv_pow] at lo hi
  have hb : 0 < b := by
    by_contra! hz
    obtain rfl : b=0 := by omega
    norm_num at lo
    linarith
  have least : IsLeast {n | FitsRelative δ H n} (minimumRelativeWidth δ hd.le H) :=
    ⟨Nat.find_spec _,fun _ => Nat.find_min' _⟩
  obtain ⟨x,T,o,fit⟩ := least.1
  refine ⟨b,hb,lo,hi,relative_joint_lower b H _ hb ⟨x,T,o,fun k hk =>
    (fit k hk).trans (div_le_div_of_nonneg_right hi (by positivity))⟩,?_⟩
  obtain ⟨n,hn,w,r,_,_,he⟩ := positive_joint_relative_upper (b+1) H
  obtain ⟨x',T',o',hout⟩ := geometric_outputs_realized w r
  have realFit : FitsRelative δ H n := by
    refine ⟨x',T',o',fun k hk => ?_⟩
    rw [hout]
    exact (he k hk).le.trans (div_le_div_of_nonneg_right lo.le (by positivity))
  exact (least.2 realFit).trans <| hn.trans <| (Nat.mul_le_mul_left 3000 (scale_next b H)).trans_eq (by ring)

end
end SequenceOptim.Foundations.JointRelativeFrontier
