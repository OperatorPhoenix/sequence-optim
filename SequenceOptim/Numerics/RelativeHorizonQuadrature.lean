import Mathlib

/-! # Positive geometric midpoint quadrature through a finite horizon

For x^k the left and right rectangle sums bracket the integral. The widths of
successive cells have a constant ratio, so their endpoint sums can be compared
uniformly relative to the integral. -/
namespace SequenceOptim.Numerics.RelativeHorizonQuadrature
open scoped BigOperators Interval
open MeasureTheory

private noncomputable def edge (r : ℝ) (j : ℕ) := 1-r^j
private noncomputable def width (r : ℝ) (j : ℕ) := (1-r)*r^j
private noncomputable def midpoint (x y : ℝ) := (x+y)/2
private noncomputable def primitive (k : ℕ) (x : ℝ) := x^(k+1)/((k:ℝ)+1)

private theorem cell {r : ℝ} (hr : 0<r) (h1 : r<1) (j : ℕ) :
    0 ≤ edge r j ∧ edge r j < edge r (j+1) ∧ edge r (j+1) < 1 := by
  have hp : 0<r^j := pow_pos hr _
  have hle : r^j ≤ 1 := pow_le_one₀ hr.le h1.le
  unfold edge
  rw [pow_succ]
  refine ⟨by linarith, by nlinarith [mul_pos hp (sub_pos.mpr h1)], by nlinarith [mul_pos hp hr]⟩

private theorem cell_width (r : ℝ) (j : ℕ) : edge r (j+1) - edge r j = width r j := by
  simp [edge,width,pow_succ]; ring

private theorem rectangle {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) (k : ℕ) :
    (y-x)*x^k ≤ primitive k y - primitive k x ∧
      primitive k y - primitive k x ≤ (y-x)*y^k := by
  have hl := intervalIntegral.integral_mono_on (μ := volume) hxy
    (f := fun _ : ℝ => x^k) (g := fun u : ℝ => u^k)
    (continuous_const.intervalIntegrable _ _) ((continuous_id.pow k).intervalIntegrable _ _)
    (fun u hu => pow_le_pow_left₀ hx hu.1 k)
  have hu := intervalIntegral.integral_mono_on (μ := volume) hxy
    (f := fun u : ℝ => u^k) (g := fun _ : ℝ => y^k)
    ((continuous_id.pow k).intervalIntegrable _ _) (continuous_const.intervalIntegrable _ _)
    (fun u hu => pow_le_pow_left₀ (hx.trans hu.1) hu.2 k)
  simpa [intervalIntegral.integral_const, integral_pow, primitive, sub_div] using And.intro hl hu

private theorem shifted_endpoints (r : ℝ) (f : ℕ → ℝ) (L : ℕ) :
    r*(∑ j ∈ Finset.range L, width r j*f (j+1)) =
      (∑ j ∈ Finset.range L, width r j*f j) + width r L*f L - width r 0*f 0 := by
  induction L with
  | zero => simp
  | succ j ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, mul_add, ih]
    simp only [width,pow_succ]
    ring

private theorem mass (r : ℝ) (L : ℕ) : (∑ j ∈ Finset.range L, width r j) + r^L = 1 := by
  induction L with
  | zero => simp
  | succ j ih => rw [Finset.sum_range_succ, pow_succ, width]; linarith only [ih]

private theorem rectangle_bounds {r : ℝ} (hr : 0<r) (h1 : r<1) (L k : ℕ) :
    let a := edge r
    let f := fun j => (a j)^k
    let lo := (∑ j ∈ Finset.range L, width r j*f j) + r^L*f L
    let hi := (∑ j ∈ Finset.range L, width r j*f (j+1)) + r^L
    (lo ≤ 1/((k:ℝ)+1) ∧ 1/((k:ℝ)+1) ≤ hi) ∧ hi ≤ lo/r+r^L := by
  let a := edge r
  let f := fun j => (a j)^k
  let lo := (∑ j ∈ Finset.range L, width r j*f j) + r^L*f L
  let hi := (∑ j ∈ Finset.range L, width r j*f (j+1)) + r^L
  have hw (j : ℕ) : 0 ≤ width r j := mul_nonneg (sub_nonneg.mpr h1.le) (pow_nonneg hr.le _)
  have fw (j : ℕ) : 0 ≤ f j := pow_nonneg (cell hr h1 j).1 _
  have last : a L ≤ 1 := by dsimp [a,edge]; linarith [pow_pos hr L]
  have partial_bounds (l : ℕ) :
      (∑ j ∈ Finset.range l, width r j*f j) ≤ primitive k (a l) ∧
      primitive k (a l) ≤ ∑ j ∈ Finset.range l, width r j * f (j+1) := by
    induction l with
    | zero => simp [a,edge,primitive]
    | succ j ih =>
      have h := rectangle (cell hr h1 j).1 (cell hr h1 j).2.1.le k
      rw [cell_width] at h
      simp only [Finset.sum_range_succ]
      change width r j * f j ≤ primitive k (a (j+1))-primitive k (a j) ∧
        primitive k (a (j+1))-primitive k (a j) ≤ width r j * f (j+1) at h
      constructor <;> linarith only [ih.1,ih.2,h.1,h.2]
  have tail := rectangle (cell hr h1 L).1 last k
  change (1-a L)*f L ≤ primitive k 1-primitive k (a L) ∧
    primitive k 1-primitive k (a L) ≤ (1-a L)*1^k at tail
  rw [show 1-a L=r^L by simp [a,edge], one_pow, mul_one,
    show primitive k 1=1/((k:ℝ)+1) by simp [primitive] ] at tail
  have integ : lo ≤ 1/((k:ℝ)+1) ∧ 1/((k:ℝ)+1) ≤ hi := by
    dsimp only [lo,hi]; constructor <;> linarith only [(partial_bounds L).1,(partial_bounds L).2,tail.1,tail.2]
  have shift := shifted_endpoints r f L
  have endle : width r L*f L ≤ r^L*f L := by
    apply mul_le_mul_of_nonneg_right _ (fw L)
    dsimp [width]
    nlinarith [mul_nonneg hr.le (pow_nonneg hr.le L)]
  have start := mul_nonneg (hw 0) (fw 0)
  have distance : hi ≤ lo/r + r^L := by
    have h : r*(∑ j ∈ Finset.range L, width r j*f (j+1)) ≤ lo := by
      dsimp only [lo]; linarith only [shift,endle,start]
    exact add_le_add ((le_div_iff₀ hr).mpr (by simpa only [mul_comm r] using h)) le_rfl
  exact ⟨integ,distance⟩

/-- The left geometric rectangle sum retains all terminal mass. It bounds the
reciprocal from below and captures at least r times its value minus the tail. -/
theorem left_geometric_moment_bracket (r : ℝ) (hr : 0<r) (h1 : r<1) (L k : ℕ) :
    let M := (∑ j ∈ Finset.range L,(1-r)*r^j*(1-r^j)^k)+r^L*(1-r^L)^k
    M ≤ 1/((k:ℝ)+1) ∧ r*(1/((k:ℝ)+1)-r^L) ≤ M := by
  let M := (∑ j ∈ Finset.range L,(1-r)*r^j*(1-r^j)^k)+r^L*(1-r^L)^k
  obtain ⟨⟨lo,hi⟩,dist⟩ := rectangle_bounds hr h1 L k
  refine ⟨lo,?_⟩
  have h : 1/((k:ℝ)+1) ≤ M/r+r^L := hi.trans dist
  change r*(1/((k:ℝ)+1)-r^L) ≤ M
  rw [mul_comm r]
  exact (le_div_iff₀ hr).mp (by linarith)

/-- The geometric panels and their terminal interval have total mass one. -/
theorem geometric_masses_sum (r : ℝ) (L : ℕ) :
    (∑ j ∈ Finset.range L,(1-r)*r^j)+r^L=1 := mass r L

private theorem bracket {r : ℝ} (hr : 0<r) (h1 : r<1) (L k : ℕ) :
    let a := edge r
    let m := fun j => midpoint (a j) (a (j+1))
    let M := (∑ j ∈ Finset.range L, width r j*(m j)^k) + r^L*(midpoint (a L) 1)^k
    |1/((k:ℝ)+1)-M| ≤ ((1-r)/r) * (1/((k:ℝ)+1)) + r^L := by
  let a := edge r
  let f := fun j => (a j)^k
  let lo := (∑ j ∈ Finset.range L, width r j*f j) + r^L*f L
  let hi := (∑ j ∈ Finset.range L, width r j*f (j+1)) + r^L
  let M := (∑ j ∈ Finset.range L, width r j*(midpoint (a j) (a (j+1)))^k) + r^L*(midpoint (a L) 1)^k
  change |1/((k:ℝ)+1)-M| ≤ _
  have hw (j : ℕ) : 0 ≤ width r j := mul_nonneg (sub_nonneg.mpr h1.le) (pow_nonneg hr.le _)
  have last : a L ≤ 1 := by dsimp [a,edge]; linarith [pow_pos hr L]
  obtain ⟨integ,distance⟩ := rectangle_bounds hr h1 L k
  have mid {x y : ℝ} (hx : 0 ≤ x) (hxy : x ≤ y) :
      x^k ≤ (midpoint x y)^k ∧ (midpoint x y)^k ≤ y^k := by
    have hm : x ≤ midpoint x y := by dsimp [midpoint]; linarith
    exact ⟨pow_le_pow_left₀ hx hm _, pow_le_pow_left₀ (hx.trans hm) (by dsimp [midpoint]; linarith) _⟩
  have mids (j : ℕ) := mid (cell hr h1 j).1 (cell hr h1 j).2.1.le
  have tq := mid (cell hr h1 L).1 last
  rw [one_pow] at tq
  have sample : lo ≤ M ∧ M ≤ hi := by
    refine ⟨add_le_add (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (mids j).1 (hw j))
        (mul_le_mul_of_nonneg_left tq.1 (pow_nonneg hr.le L)), ?_⟩
    exact add_le_add (Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (mids j).2 (hw j))
      (by simpa using mul_le_mul_of_nonneg_left tq.2 (pow_nonneg hr.le L))
  have net : hi-lo ≤ ((1-r)/r)*(1/((k:ℝ)+1)) + r^L := calc
    hi-lo ≤ lo/r+r^L-lo := by linarith only [distance]
    _ = ((1-r)/r)*lo+r^L := by field_simp; ring
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_left integ.1 (div_nonneg (sub_nonneg.mpr h1.le) hr.le)) le_rfl
  exact (abs_le.mpr ⟨by linarith only [integ.1,sample.2], by linarith only [integ.2,sample.1]⟩).trans net

/-- Positive stable midpoint modes give a finite-horizon relative error guarantee. -/
theorem relative_geometric_midpoint_upper (L H : ℕ) (r δ : ℝ) (hr : 0<r) (h1 : r<1)
    (hbudget : (1-r)/r + ((H:ℝ)+1)*r^L ≤ δ) :
    ∃ w q : Fin (L+1) → ℝ, (∀ i, 0<w i ∧ 0<q i ∧ q i<1) ∧ (∑ i,w i)=1 ∧
      ∀ k ≤ H, |1/((k:ℝ)+1)-∑ i,w i*q i^k| ≤ δ/((k:ℝ)+1) := by
  let w : Fin (L+1) → ℝ := Fin.lastCases (r^L) (fun i : Fin L => width r i.val)
  let q : Fin (L+1) → ℝ := Fin.lastCases (midpoint (edge r L) 1)
    (fun i : Fin L => midpoint (edge r i.val) (edge r (i.val+1)))
  refine ⟨w,q,?_,?_,?_⟩
  · refine Fin.lastCases ?_ (fun i => ?_)
    · simp only [w,q,Fin.lastCases_last]
      have h := cell hr h1 L
      have h' : edge r L < 1 := h.2.1.trans h.2.2
      refine ⟨pow_pos hr _, ?_, ?_⟩ <;> dsimp [midpoint] <;> linarith [h.1]
    · simp only [w,q,Fin.lastCases_castSucc]
      have h := cell hr h1 i.val
      refine ⟨mul_pos (sub_pos.mpr h1) (pow_pos hr _), ?_, ?_⟩ <;> dsimp [midpoint] <;> linarith [h.1,h.2.1,h.2.2]
  · simpa [Fin.sum_univ_castSucc,w,Fin.sum_univ_eq_sum_range] using mass r L
  · intro k hk
    have h := bracket hr h1 L k
    simp only [Fin.sum_univ_castSucc,w,q,Fin.lastCases_castSucc,Fin.lastCases_last]
    rw [Fin.sum_univ_eq_sum_range (fun j => width r j * midpoint (edge r j) (edge r (j+1)) ^ k)]
    apply h.trans
    have hδ : (1-r)/r+((k:ℝ)+1)*r^L ≤ δ :=
      (add_le_add le_rfl (mul_le_mul_of_nonneg_right (by exact_mod_cast Nat.succ_le_succ hk : (k:ℝ)+1 ≤ (H:ℝ)+1)
        (pow_nonneg hr.le L))).trans hbudget
    calc _ = ((1-r)/r+((k:ℝ)+1)*r^L)/((k:ℝ)+1) := by field_simp
         _ ≤ _ := div_le_div_of_nonneg_right hδ (by positivity)

end SequenceOptim.Numerics.RelativeHorizonQuadrature
