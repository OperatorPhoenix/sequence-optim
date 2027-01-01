import SequenceOptim.Numerics.SparseCauchyMemory
import SequenceOptim.Numerics.RectangularCauchyNodes

/-! # Row sums for Cauchy samples across arbitrary integer scales -/
namespace SequenceOptim.Numerics.CauchyRowCertificate
open Matrix Finset SparseCauchyMemory RectangularCauchyNodes
open scoped Matrix BigOperators
noncomputable section
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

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

/-- Preconditioning the Cauchy kernel bounds each absolute inverse row sum. -/
theorem scaled_inverse_row_certificate (a d : ι → ℝ) (ha : ∀ i, 0 < a i) (hd : ∀ i, 0 < d i)
    (hi : Function.Injective a) (q P S : ℝ) (hq : 0 < q)
    (hu : ∀ i, a i ≤ 2*q*(d i)^2) (hP : ∀ i, ratioProduct a i ≤ P)
    (hS : ∀ i, ∑ j, q*d i*d j/(a i+a j) ≤ S) :
    ∃ R : Matrix ι ι ℝ,
      R*(Matrix.of fun i j => q*d i*d j/(a i+a j))=1 ∧ ∀ i, ∑ j, |R i j| ≤ 16*P^2*S := by
  let l (i : ι) := q*d i
  let G := Matrix.diagonal l*cauchy a*Matrix.diagonal d
  let R := Matrix.diagonal (fun i => (d i)⁻¹)*(cauchy a)⁻¹*Matrix.diagonal (fun i => (l i)⁻¹)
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
  have Hsum (i : ι) : ∑ j,G i j ≤ S := by simpa only [g] using hS i
  have eq : G=Matrix.of fun i j => q*d i*d j/(a i+a j) := Matrix.ext g
  refine ⟨R,eq ▸ inv,fun i => (sum_le_sum (fun j _ => boundR i j)).trans ?_⟩
  rw [← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (Hsum i) (by positivity)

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

def scale {L q : ℕ} (i : Fin L × Fin q) : ℝ := 2^i.1.val

theorem node_bounds {L q : ℕ} (i : Fin L × Fin q) :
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

theorem normalized_row_sum (q L : ℕ) (hq : 0 < q) (i : Fin L × Fin q) :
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

/-- The inverse and perturbation row budgets multiply to less than one. -/
theorem relative_precision_budget (q : ℕ) (hq : 0 < q) :
    (16*((2:ℝ)^(18*q))^2*(3*q))*(((2:ℝ)^(48*q))⁻¹*(3*q))<1 := by
  let P := (2:ℝ)^(18*q)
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

/-- Off-diagonal row mass of the symmetrically scaled geometric Cauchy matrix. -/
theorem geometric_offdiagonal_mass {r : ℕ} (A : ℝ) (hA : 1 < A) (i : Fin r) :
    (∑ j ∈ univ.erase i, A^i.val*A^j.val/(A^(2*i.val)+A^(2*j.val))) ≤ 2/(A-1) :=
  (sum_le_sum (fun _ hj => kernel_le_gap A hA
    (Fin.val_ne_of_ne (Finset.mem_erase.mp hj).1.symm))).trans (gap_sum A hA i)

end
end SequenceOptim.Numerics.CauchyRowCertificate
