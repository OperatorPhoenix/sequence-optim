import SequenceOptim.Numerics.JointHorizonQuadrature

/-! # Relative error from halving quadrature

The error contributed by the left half is bounded by a moment at 3/4.
Integration over [3/4,7/8] pays this error; the affine image of [3/4,1]
occupies the remaining [7/8,1]. The finite terminal interval carries a separate
error bound whose mass and distance beyond one both halve at each step.
-/
namespace SequenceOptim.Foundations.JointRelativeQuadrature
open Polynomial Finset Set MeasureTheory
open SequenceOptim.Numerics.StableRadauMemory SequenceOptim.Numerics.JointHorizonQuadrature
open scoped BigOperators Interval
noncomputable section

private def tail : ℝ[X] →ₗ[ℝ] ℝ where
  toFun p := ∫ x : ℝ in (3/4)..1, p.eval x
  map_add' p q := by
    simp only [eval_add]
    exact intervalIntegral.integral_add (p.continuous.intervalIntegrable _ _) (q.continuous.intervalIntegrable _ _)
  map_smul' r p := by simp [smul_eq_C_mul, intervalIntegral.integral_const_mul]

private theorem budget (k : ℕ) :
    (1/2:ℝ)*(3/4)^k+(1/2)*4*tail (rightMap^k) ≤ 4*tail (X^k) := by
  have lift := intervalIntegral.smul_integral_comp_add_mul
    (a := (3/4:ℝ)) (b := 1) (fun x : ℝ => x^k) (1/2) (1/2)
  have joined := intervalIntegral.integral_add_adjacent_intervals
    (μ := volume) (a := (3/4:ℝ)) (b := 7/8) (c := 1) (f := fun x : ℝ => x^k)
    ((continuous_id.pow k).intervalIntegrable _ _) ((continuous_id.pow k).intervalIntegrable _ _)
  have pay := intervalIntegral.integral_mono_on (μ := volume) (a := (3/4:ℝ)) (b := 7/8) (by norm_num)
    (f := fun _ => (3/4:ℝ)^k) (g := fun x => x^k)
    (continuous_const.intervalIntegrable _ _) ((continuous_id.pow k).intervalIntegrable _ _)
    (fun x hx => pow_le_pow_left₀ (by norm_num) hx.1 _)
  norm_num only [smul_eq_mul,intervalIntegral.integral_const,
    show (7/8:ℝ)-3/4=1/8 by norm_num, show (1/2:ℝ)+1/2*(3/4)=7/8 by norm_num,
    show (1/2:ℝ)+1/2*1=1 by norm_num] at pay lift
  simp only [tail,rightMap,LinearMap.coe_mk,AddHom.coe_mk,eval_pow,eval_X,eval_add,eval_C,eval_mul]
  linarith only [pay,lift,joined]

private theorem tail_bounds (k : ℕ) : 0 ≤ tail (X^k) ∧ tail (X^k) ≤ 1/((k:ℝ)+1) := by
  change 0 ≤ ∫ x : ℝ in (3/4:ℝ)..1, (X^k : ℝ[X]).eval x ∧ _
  simp only [eval_pow,eval_X]
  have h := intervalIntegral.integral_add_adjacent_intervals
    (μ := volume) (a := (0:ℝ)) (b := 3/4) (c := 1) (f := fun x : ℝ => x^k)
    ((continuous_id.pow k).intervalIntegrable _ _) ((continuous_id.pow k).intervalIntegrable _ _)
  have nonneg (a b : ℝ) (h0 : 0 ≤ a) (hab : a ≤ b) : 0 ≤ ∫ x : ℝ in a..b, x^k :=
    intervalIntegral.integral_nonneg hab (fun x hx => pow_nonneg (h0.trans hx.1) _)
  refine ⟨nonneg _ _ (by norm_num) (by norm_num),?_⟩
  have hh : (∫ x : ℝ in (0:ℝ)..1, x^k) = 1/((k:ℝ)+1) := by simp [integral_pow]
  simp only [tail,LinearMap.coe_mk,AddHom.coe_mk,eval_pow,eval_X]
  linarith only [h,hh,nonneg 0 (3/4) le_rfl (by norm_num)]

private theorem affine_domination (F M : ℝ[X] →ₗ[ℝ] ℝ)
    (h : ∀ j : ℕ, |F (X^j)| ≤ M (X^j)) (k : ℕ) :
    |F (rightMap^k)| ≤ M (rightMap^k) := by
  have aux (n j : ℕ) : |F (X^j*rightMap^n)| ≤ M (X^j*rightMap^n) := by
    induction n generalizing j with
    | zero => simpa using h j
    | succ n ih =>
      have hp : X^j*rightMap^(n+1) = (1/2:ℝ) • (X^j*rightMap^n) + (1/2:ℝ) • (X^(j+1)*rightMap^n) := by
        rw [pow_succ rightMap,pow_succ X,smul_eq_C_mul,smul_eq_C_mul]; dsimp [rightMap]; ring
      rw [hp,map_add,map_add,map_smul,map_smul,map_smul,map_smul]
      simp only [smul_eq_mul]
      refine (abs_add_le ..).trans ?_
      rw [abs_mul,abs_mul,abs_of_pos (by norm_num : (0:ℝ)<1/2)]
      linarith only [ih j,ih (j+1)]
  simpa using aux k 0

private def Modes (n : ℕ) (e : ℕ → ℝ) : Prop :=
  ∃ w q : Fin n → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ (∑ i,w i)=1 ∧
    ∀ k : ℕ, |1/((k:ℝ)+1) - ∑ i,w i*q i^k| ≤ e k

private def coeff (p : ℕ) : ℝ := 4*(2/3:ℝ)^p

private theorem local_rule (p : ℕ) : Modes (p+1) (fun k => coeff p*(3/2:ℝ)^k) := by
  have raw := panel_envelope p 0
  change Modes ((0+1)*(p+1)) _ at raw
  rw [show (0+1)*(p+1)=p+1 by omega] at raw
  obtain ⟨w,q,hp,hw,he⟩ := raw
  refine ⟨w,q,hp,hw,fun k => ?_⟩
  by_cases hk : k ≤ p
  · have h := he k
    norm_num only [pow_zero,inv_one,one_add_one_eq_two] at h
    refine h.trans ?_
    have hk' : (2:ℝ)^k ≤ 2^p := pow_le_pow_right₀ (by norm_num) hk
    have h1 : 1 ≤ (2:ℝ)^p := one_le_pow₀ (by norm_num)
    have ht : (1/2:ℝ)^p ≤ (2/3:ℝ)^p := pow_le_pow_left₀ (by norm_num) (by norm_num) _
    have H : ((2:ℝ)^(2*p))⁻¹*(3+2^k) ≤ 4*(1/2:ℝ)^p := by
      rw [Nat.mul_comm 2 p,pow_mul,one_div,inv_pow]
      field_simp
      nlinarith
    exact H.trans ((mul_le_mul_of_nonneg_left ht (by norm_num)).trans
      (le_mul_of_one_le_right (by positivity) (one_le_pow₀ (by norm_num))))
  · have pos : 0 ≤ ∑ i,w i*q i^k := Finset.sum_nonneg fun i _ =>
      mul_nonneg (hp i).1.le (pow_nonneg (hp i).2.1.le _)
    have bound : ∑ i,w i*q i^k ≤ 1 := by
      rw [←hw]; exact Finset.sum_le_sum fun i _ => mul_le_of_le_one_right (hp i).1.le (pow_le_one₀ (hp i).2.1.le (hp i).2.2.le)
    have hr : 1/((k:ℝ)+1) ≤ 1 := (div_le_iff₀ (by positivity)).mpr (by simp)
    have e : |1/((k:ℝ)+1)-∑ i,w i*q i^k| ≤ 1 := abs_le.mpr
      ⟨by linarith [show 0 ≤ 1/((k:ℝ)+1) by positivity],by linarith⟩
    have hpk : (3/2:ℝ)^p ≤ (3/2)^k := pow_le_pow_right₀ (by norm_num) (by omega)
    have unit : (2/3:ℝ)^p * (3/2)^p = 1 := by rw [←mul_pow]; norm_num
    exact e.trans (by dsimp [coeff]; nlinarith [mul_le_mul_of_nonneg_left hpk (show 0 ≤ (2/3:ℝ)^p by positivity)])

private def width (L : ℕ) : ℝ := (1/2)^L
private def outer (L : ℕ) : ℝ := 1+width L/2

private theorem majorant (p L : ℕ) : Modes ((L+1)*(p+1))
    (fun k => coeff p*(4*tail (X^k)+width L*(outer L)^k)) := by
  classical
  obtain ⟨u,t,ht,hu,localFit⟩ := local_rule p
  have cpos : 0 ≤ coeff p := by dsimp [coeff]; positivity
  induction L with
  | zero =>
    rw [show (0+1)*(p+1)=p+1 by omega]
    refine ⟨u,t,ht,hu,fun k => (localFit k).trans ?_⟩
    have hx : outer 0=(3/2:ℝ) := by norm_num [outer,width]
    change coeff p*(3/2:ℝ)^k ≤ coeff p*(4*tail (X^k)+width 0*(outer 0)^k)
    rw [hx,show width 0=1 by simp [width],one_mul]
    exact mul_le_mul_of_nonneg_left (by linarith [(tail_bounds k).1]) cpos
  | succ L ih =>
    obtain ⟨w,q,hpos,hw,hfit⟩ := ih
    rw [show (L+1+1)*(p+1) = (p+1)+(L+1)*(p+1) by rw [Nat.succ_mul]; omega]
    let w' : Fin ((p+1)+(L+1)*(p+1)) → ℝ := Fin.append (fun i => (1/2:ℝ)*u i) (fun i => (1/2:ℝ)*w i)
    let q' : Fin ((p+1)+(L+1)*(p+1)) → ℝ := Fin.append (fun i => (1/2:ℝ)*t i) (fun i => (1/2:ℝ)+(1/2)*q i)
    refine ⟨w',q',?_,?_,fun k => ?_⟩
    · intro i
      refine Fin.addCases (fun j => ?_) (fun j => ?_) i
      · simp only [w',q',Fin.append_left]
        exact ⟨by linarith [(ht j).1],by linarith [(ht j).2.1],by linarith [(ht j).2.2]⟩
      · simp only [w',q',Fin.append_right]
        exact ⟨by linarith [(hpos j).1],by linarith [(hpos j).2.1],by linarith [(hpos j).2.2]⟩
    · simp only [w',Fin.sum_univ_add,Fin.append_left,Fin.append_right,←Finset.mul_sum,hu,hw]
      norm_num
    · let F : ℝ[X] →ₗ[ℝ] ℝ := moment - ∑ j,w j • leval (q j)
      let M : ℝ[X] →ₗ[ℝ] ℝ := coeff p • ((4:ℝ) • tail + width L • leval (outer L))
      have mono (j : ℕ) : |F (X^j)| ≤ M (X^j) := by
        have hm : moment (X^j)=1/((j:ℝ)+1) := by simp [moment,integral_pow]
        simpa [F,M,hm,leval,LinearMap.sum_apply,mul_add] using hfit j
      have hout : (1/2:ℝ)+(1/2)*outer L = outer (L+1) := by simp [outer,width,pow_succ]; ring
      let G := moment (rightMap^k) - ∑ i,w i*((1/2:ℝ)+(1/2)*q i)^k
      have right : |G| ≤ coeff p*(4*tail (rightMap^k)+width L*(outer (L+1))^k) := by
        have he := affine_domination F M mono k
        rw [←hout]
        simpa [G,F,M,leval,rightMap,LinearMap.sum_apply,mul_add] using he
      let E := (1/2:ℝ)^k*(1/((k:ℝ)+1)-∑ i,u i*t i^k)
      have left : |E| ≤ coeff p*(3/4:ℝ)^k := by
        dsimp [E]
        rw [abs_mul,abs_of_pos (pow_pos (by norm_num) _)]
        calc
          _ ≤ (1/2:ℝ)^k*(coeff p*(3/2:ℝ)^k) :=
            mul_le_mul_of_nonneg_left (localFit k) (by positivity)
          _ = _ := by rw [mul_left_comm,←mul_pow]; norm_num
      have split : 1/((k:ℝ)+1) - ∑ i,w' i*q' i^k = (1/2)*E+(1/2)*G := by
        have hm := moment_halves k
        have hp : moment (X^k)=1/((k:ℝ)+1) := by simp [moment,integral_pow]
        rw [hp] at hm
        rw [Fin.sum_univ_add]
        simp only [w',q',Fin.append_left,Fin.append_right,mul_pow,E,G]
        have hleft : (∑ i,(1/2*u i)*((1/2:ℝ)^k*t i^k)) =
            (1/2)*(1/2:ℝ)^k*(∑ i,u i*t i^k) := by
          rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro i _; ring
        rw [hleft]
        simp_rw [mul_assoc, ← Finset.mul_sum]
        linarith only [hm]
      rw [split]
      refine (abs_add_le ..).trans ?_
      rw [abs_mul (1/2:ℝ) E,abs_mul (1/2:ℝ) G,abs_of_pos (by norm_num : (0:ℝ)<1/2)]
      rw [show width (L+1)=width L*(1/2) by simp [width,pow_succ] ]
      dsimp only
      linarith only [left,right,mul_le_mul_of_nonneg_left (budget k) cpos]

private theorem parameter_linear_bound (b : ℕ) : (b:ℝ)+2 ≤ 2*(2:ℝ)^b := by
  induction b with
  | zero => norm_num
  | succ b ih => push_cast; rw [pow_succ]; linarith only [ih,show 1 ≤ (2:ℝ)^b from one_le_pow₀ (by norm_num)]

/-- Simultaneous finite-horizon and relative-precision upper, with positive normalized
weights and all rates strictly inside the open unit interval. -/
theorem joint_relative_upper (b L H : ℕ) (h : H ≤ (b+1)*2^L) :
    ∃ w q : Fin ((L+1)*(8*b+25)) → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ (∑ i,w i)=1 ∧
      ∀ k ≤ H, ((k:ℝ)+1)*|1/((k:ℝ)+1)-∑ i,w i*q i^k| < ((2:ℝ)^b)⁻¹ := by
  obtain ⟨w,q,hpos,hw,he⟩ := majorant (8*b+24) L
  refine ⟨w,q,hpos,hw,fun k hk => ?_⟩
  have hwpos : 0 < width L := by dsimp [width]; positivity
  have hwl : width L ≤ 1 := pow_le_one₀ (by norm_num) (by norm_num)
  have hab : width L = ((2:ℝ)^L)⁻¹ := by simp [width,inv_pow]
  have hk' : (k:ℝ) ≤ (b+1)*(2:ℝ)^L := by exact_mod_cast hk.trans h
  have hkt : (k:ℝ)*width L ≤ b+1 := by
    rw [hab,←div_eq_mul_inv]; exact (div_le_iff₀ (by positivity)).mpr hk'
  have hk1 : ((k:ℝ)+1)*width L ≤ b+2 := by linarith
  have hexp : (outer L)^k ≤ (4:ℝ)^(b+1) := calc
    _ ≤ (Real.exp (width L))^k := pow_le_pow_left₀ (by dsimp [outer]; positivity)
      (by dsimp [outer]; linarith only [Real.add_one_le_exp (width L),hwpos]) _
    _ = Real.exp (k*width L) := (Real.exp_nat_mul ..).symm
    _ ≤ Real.exp ((b:ℝ)+1) := Real.exp_le_exp.mpr hkt
    _ = (Real.exp 1)^(b+1) := by rw [←Real.exp_nat_mul]; simp
    _ ≤ _ := pow_le_pow_left₀ (Real.exp_pos _).le (by linarith [Real.exp_one_lt_d9]) _
  have hbound : ((k:ℝ)+1)*tail (X^k) ≤ 1 := by
    have := (le_div_iff₀ (show 0 < (k:ℝ)+1 by positivity)).mp (tail_bounds k).2
    linarith
  have hrem := mul_le_mul hk1 hexp (show 0 ≤ (outer L)^k by dsimp [outer]; positivity)
    (show 0 ≤ (b:ℝ)+2 by positivity)
  let R := (2:ℝ)^b
  have hr : 1 ≤ R := one_le_pow₀ (by norm_num)
  have hpoly : (b:ℝ)+2 ≤ 2*R := parameter_linear_bound b
  have hfour : (4:ℝ)^(b+1) = 4*R^2 := by
    dsimp [R]; rw [pow_succ,show (4:ℝ)=2^2 by norm_num,←pow_mul,Nat.mul_comm,pow_mul]; ring
  rw [hfour] at hrem
  have hall : ((k:ℝ)+1)*(4*tail (X^k)+width L*(outer L)^k) ≤ 4+8*R^3 := by
    nlinarith only [hbound,hrem,mul_le_mul_of_nonneg_right hpoly (show 0 ≤ 4*R^2 by positivity)]
  have small : coeff (8*b+24) ≤ 4*((2:ℝ)^(4*b+12))⁻¹ := by
    dsimp [coeff]
    rw [show 8*b+24 = 2*(4*b+12) by omega,pow_mul,← inv_pow]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by norm_num) (by norm_num) _) (by norm_num)
  have denom : (2:ℝ)^(4*b+12) = R^4*4096 := by dsimp [R]; rw [pow_add,Nat.mul_comm 4 b,pow_mul]; norm_num
  have positive : 0 < R := by linarith
  have hC : 0 ≤ coeff (8*b+24) := by dsimp [coeff]; positivity
  calc
    _ ≤ ((k:ℝ)+1)*(coeff (8*b+24)*(4*tail (X^k)+width L*(outer L)^k)) :=
      mul_le_mul_of_nonneg_left (he k) (by positivity)
    _ = coeff (8*b+24)*(((k:ℝ)+1)*(4*tail (X^k)+width L*(outer L)^k)) := by ring
    _ ≤ coeff (8*b+24)*(4+8*R^3) := mul_le_mul_of_nonneg_left hall hC
    _ ≤ (4*((2:ℝ)^(4*b+12))⁻¹)*(4+8*R^3) := mul_le_mul_of_nonneg_right small (by positivity)
    _ < _ := by
      rw [denom]
      change (4*(R^4*4096)⁻¹)*(4+8*R^3) < R⁻¹
      rw [← one_div R]
      field_simp
      nlinarith only [one_le_pow₀ hr (n:=3)]

end
end SequenceOptim.Foundations.JointRelativeQuadrature
