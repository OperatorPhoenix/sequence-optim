import SequenceOptim.Numerics.StableRadauMemory

/-!
# Root-exponential positive stable memory for the reciprocal response
A reflected exterior-node rule handles the first third of [0,1]. Affine transport of
the remaining two thirds preserves uniform moment bounds by positivity of the binomial
coefficients. Repeating this decomposition yields strictly stable, normalized modes.
-/
namespace SequenceOptim.Numerics.RootExponentialMemory

open Polynomial Finset Set MeasureTheory
open SequenceOptim.Numerics.StableRadauMemory
open SequenceOptim.Numerics.SharpHilbertMemoryRadius
open scoped Interval BigOperators
noncomputable section

private def leftMap : ℝ[X] := C (1/3) - C (1/3)*X
private def rightMap : ℝ[X] := C (1/3) + C (2/3)*X

private theorem moment_power (k : ℕ) : moment (X^k) = 1/((k:ℝ)+1) := by
  simp [moment,integral_pow]

private theorem moment_split (k : ℕ) : moment (X^k) =
    (1/3)*moment (leftMap^k) + (2/3)*moment (rightMap^k) := by
  have left := intervalIntegral.smul_integral_comp_sub_mul
    (a := (0:ℝ)) (b := 1) (fun x : ℝ => x^k) (1/3) (1/3)
  have right := intervalIntegral.smul_integral_comp_add_mul
    (a := (0:ℝ)) (b := 1) (fun x : ℝ => x^k) (2/3) (1/3)
  simp only [smul_eq_mul] at left right
  norm_num only [mul_zero, mul_one, sub_zero, sub_self, add_zero, add_div'] at left right

  simp only [moment, leftMap, rightMap, LinearMap.coe_mk, AddHom.coe_mk, eval_pow, eval_X,
    eval_sub, eval_add, eval_C, eval_mul]
  rw [left,right]
  norm_num
  ring

/-- Affine contraction preserves an absolute bound shared by every monomial moment error. -/
theorem affine_moment_error (F : ℝ[X] →ₗ[ℝ] ℝ) (ε a b : ℝ)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hab : a+b=1)
    (h : ∀ j : ℕ, |F (X^j)| ≤ ε) (k : ℕ) : |F ((C a + C b*X)^k)| ≤ ε := by
  let T := C a + C b*X
  have allP (n : ℕ) (j : ℕ) : |F (X^j*T^n)| ≤ ε := by
    induction n generalizing j with
    | zero => simpa using h j
    | succ n ih =>
      have split : X^j*T^(n+1) = a • (X^j*T^n) + b • (X^(j+1)*T^n) := by
        rw [pow_succ T, pow_succ X, smul_eq_C_mul, smul_eq_C_mul]
        dsimp [T]
        ring
      rw [split, map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
      refine (abs_add_le ..).trans ?_
      rw [abs_mul,abs_mul,abs_of_nonneg ha,abs_of_nonneg hb]
      exact (add_le_add (mul_le_mul_of_nonneg_left (ih j) ha)
        (mul_le_mul_of_nonneg_left (ih (j+1)) hb)).trans_eq (by rw [← add_mul,hab,one_mul])
  simpa [T] using allP k 0

private theorem reflected_rule (p : ℕ) :
    ∃ w q : Fin (p+1) → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i ≤ 2/3) ∧ (∑ i,w i)=1 ∧
      ∀ k : ℕ, |moment (leftMap^k) - ∑ i,w i*q i^k| ≤ (2/3:ℝ)^(2*p+1) := by
  obtain ⟨u,t,ht,_,hex⟩ := positive_exterior_rule p
  let d := (inverseMass p)⁻¹
  let w : Fin (p+1) → ℝ := Fin.cons d u
  let q : Fin (p+1) → ℝ := Fin.cons (2/3:ℝ) (fun i => 1/3-(1/3)*t i)
  have hp (i : Fin (p+1)) : 0 < w i ∧ 0 < q i ∧ q i ≤ 2/3 := by
    refine Fin.cases ⟨inv_pos.mpr (inverseMass_pos p),by norm_num [q],le_rfl⟩ (fun j => ?_) i
    simp only [w,q,Fin.cons_succ]
    obtain ⟨hu,ht0,ht1⟩ := ht j
    exact ⟨hu,by linarith,by linarith⟩
  have norm : (∑ i,w i)=1 := by
    have h := hex (1:ℝ[X]) (by simp)
    rw [Fin.sum_univ_succ]
    simpa [w,d,moment] using h.symm
  refine ⟨w,q,hp,norm, fun k => ?_⟩
  by_cases hk : k ≤ 2*p
  · have hdeg : (leftMap^k).natDegree ≤ 2*p := by
      have h1 : leftMap.natDegree ≤ 1 := by
        apply (natDegree_sub_le ..).trans
        simp
      rw [natDegree_pow]
      simpa using (Nat.mul_le_mul_left k h1).trans (by simpa)
    have h := hex (leftMap^k) hdeg
    rw [Fin.sum_univ_succ]
    rw [h]
    norm_num [w,q,d,leftMap]
  · let B := (2/3:ℝ)^k
    have HB : B ≤ (2/3:ℝ)^(2*p+1) :=
      pow_le_pow_of_le_one (by norm_num) (by norm_num) (by omega)
    have bounds (v : ℝ) (h0 : 0 ≤ v) (h1 : v ≤ 2/3) : 0 ≤ v^k ∧ v^k ≤ B :=
      ⟨pow_nonneg h0 _, pow_le_pow_left₀ h0 h1 _⟩
    have ma : 0 ≤ moment (leftMap^k) ∧ moment (leftMap^k) ≤ B := by
      have he (x : ℝ) (hx : x ∈ Icc (0:ℝ) 1) : 0 ≤ (leftMap^k).eval x ∧ (leftMap^k).eval x ≤ B := by
        simp only [leftMap,eval_pow,eval_sub,eval_C,eval_mul,eval_X]
        exact bounds _ (by linarith [hx.2]) (by linarith [hx.1])
      constructor
      · apply intervalIntegral.integral_nonneg zero_le_one (fun x hx => (he x hx).1)
      · have h := intervalIntegral.integral_mono_on (μ := volume) (a := (0:ℝ)) (b := 1) zero_le_one
          ((leftMap^k).continuous.intervalIntegrable _ _) (continuous_const.intervalIntegrable _ _)
          (fun x hx => (he x hx).2)
        simpa [moment] using h
    have mb : 0 ≤ ∑ i,w i*q i^k := Finset.sum_nonneg fun i _ =>
      mul_nonneg (hp i).1.le (pow_nonneg (hp i).2.1.le _)
    have mb' : (∑ i,w i*q i^k) ≤ B := by
      calc
        _ ≤ ∑ i,w i*B := Finset.sum_le_sum fun i _ =>
          mul_le_mul_of_nonneg_left (bounds _ (hp i).2.1.le (hp i).2.2).2 (hp i).1.le
        _ = B := by rw [← Finset.sum_mul, norm, one_mul]
    exact (abs_le.mpr ⟨by linarith [ma.1],by linarith [ma.2]⟩ : |_ - _| ≤ B).trans HB


private def Modes (n : ℕ) (ε : ℝ) : Prop :=
  ∃ w q : Fin n → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ (∑ i,w i)=1 ∧
    ∀ k : ℕ, |1/((k:ℝ)+1) - ∑ i,w i*q i^k| ≤ ε
/-- L reflected panels of order p and one midpoint tail give a normalized strictly stable
positive-mode approximation to every reciprocal output at once. -/
theorem positive_modes_geometric_panels (p L : ℕ) :
    ∃ w q : Fin (L*(p+1)+1) → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ (∑ i,w i)=1 ∧
      ∀ k : ℕ, |1/((k:ℝ)+1) - ∑ i,w i*q i^k| ≤ (2/3:ℝ)^(2*p+1)+(2/3:ℝ)^L := by
  classical
  obtain ⟨u,t,ht,hn,he⟩ := reflected_rule p
  induction L with
  | zero =>
    refine ⟨fun _ => 1, fun _ => 1/2, fun _ => ⟨by norm_num,by norm_num,by norm_num⟩, by simp, ?_⟩
    intro k
    simp only [one_mul, pow_zero]
    have h1 : 0 ≤ 1/((k:ℝ)+1) := by positivity
    have h2 : 1/((k:ℝ)+1) ≤ 1 := by
      apply (div_le_iff₀ (by positivity)).mpr
      simp
    have h3 : 0 ≤ (1/2:ℝ)^k := by positivity
    have h4 : (1/2:ℝ)^k ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
    have herr : |1/((k:ℝ)+1)-(1/2:ℝ)^k| ≤ 1 := abs_le.mpr ⟨by linarith,by linarith⟩
    have hbound : 1 ≤ (2/3:ℝ)^(2*p+1)+1 := le_add_of_nonneg_left (by positivity)
    simpa using herr.trans hbound
  | succ L ih =>
    obtain ⟨w,q,hpos,hw,hfit⟩ := ih
    change Modes ((L+1)*(p+1)+1) _
    rw [show (L+1)*(p+1)+1 = (p+1)+(L*(p+1)+1) by rw [Nat.succ_mul]; omega]
    unfold Modes
    let w' := Fin.append (fun i => (1/3:ℝ)*u i) (fun j => (2/3:ℝ)*w j)
    let q' := Fin.append t (fun j => (1/3:ℝ)+(2/3)*q j)
    refine ⟨w',q',?_,?_,fun k => ?_⟩
    · intro i
      refine Fin.addCases (fun j => ?_) (fun j => ?_) i
      · simp only [w',q',Fin.append_left]
        exact ⟨by positivity [(ht j).1],(ht j).2.1,by linarith [(ht j).2.2]⟩
      · simp only [w',q',Fin.append_right]
        exact ⟨by positivity [(hpos j).1], by linarith [(hpos j).2.1], by linarith [(hpos j).2.2]⟩
    · simp only [w', Fin.sum_univ_add, Fin.append_left, Fin.append_right, ← Finset.mul_sum, hn, hw]
      norm_num
    · let F : ℝ[X] →ₗ[ℝ] ℝ := moment - ∑ j,w j • leval (q j)
      let E : ℝ := (2/3)^(2*p+1)+(2/3)^L
      have mono (j : ℕ) : |F (X^j)| ≤ E := by
        simpa [F, E, LinearMap.sum_apply, leval, moment_power] using hfit j
      have affine := affine_moment_error F E (1/3) (2/3) (by norm_num) (by norm_num) (by norm_num) mono k
      have right : |moment (rightMap^k) - ∑ j,w j*((1/3:ℝ)+(2/3)*q j)^k| ≤ E := by
        simpa [F, rightMap, leval, LinearMap.sum_apply] using affine
      let leftError := moment (leftMap^k) - ∑ i,u i*t i^k
      let rightError := moment (rightMap^k) - ∑ j,w j*((1/3:ℝ)+(2/3)*q j)^k
      have eqError : 1/((k:ℝ)+1) - ∑ i,w' i*q' i^k = (1/3)*leftError+(2/3)*rightError := by
        rw [← moment_power, moment_split]
        simp only [w', q', Fin.sum_univ_add, Fin.append_left, Fin.append_right, mul_assoc,
          ← Finset.mul_sum, leftError, rightError]
        ring
      rw [eqError]
      refine (abs_add_le ..).trans ?_
      rw [abs_mul,abs_mul,abs_of_pos (by norm_num : (0:ℝ)<1/3),abs_of_pos (by norm_num : (0:ℝ)<2/3)]
      refine (add_le_add (mul_le_mul_of_nonneg_left (he k) (by norm_num))
        (mul_le_mul_of_nonneg_left right (by norm_num))).trans ?_
      dsimp [E]
      rw [pow_succ (2/3:ℝ) L]
      linarith

/-- Balancing panel count against local polynomial degree gives root-exponential convergence
in the number of modes, with explicit width and error constants. -/
theorem positive_modes_root_exponential (p : ℕ) :
    ∃ w q : Fin ((2*p+1)*(p+1)+1) → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ (∑ i,w i)=1 ∧
      ∀ k : ℕ, |1/((k:ℝ)+1) - ∑ i,w i*q i^k| ≤ 2*(2/3:ℝ)^(2*p+1) := by
  obtain ⟨w,q,hp,hw,he⟩ := positive_modes_geometric_panels p (2*p+1)
  exact ⟨w,q,hp,hw,fun k => by simpa only [two_mul] using he k⟩

end
end SequenceOptim.Numerics.RootExponentialMemory
