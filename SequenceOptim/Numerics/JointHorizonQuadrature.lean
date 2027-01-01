import SequenceOptim.Numerics.StableRadauMemory

/-! # Positive quadrature for joint horizon and precision bounds

An exterior-node quadrature integrates low powers exactly. Moving its exterior
atom into the interval and halving successive panels controls the error with an
exponential envelope whose base approaches one with the panel depth.
-/
namespace SequenceOptim.Numerics.JointHorizonQuadrature
open Polynomial Finset Set MeasureTheory
open SequenceOptim.Numerics.StableRadauMemory SequenceOptim.Numerics.SharpHilbertMemoryRadius
open scoped BigOperators Interval
noncomputable section

private theorem moment_power (k : ℕ) : moment (X^k) = 1/((k:ℝ)+1) := by
  simp [moment, integral_pow]

/-- A normalized positive rule with interior nodes and a geometric moment-error envelope. -/
private theorem terminal_rule (p : ℕ) :
    ∃ w q : Fin (p+1) → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ (∑ i,w i)=1 ∧
      ∀ k : ℕ, |1/((k:ℝ)+1) - ∑ i,w i*q i^k| ≤ ((2:ℝ)^(2*p))⁻¹*(2+2^k) := by
  classical
  obtain ⟨u,t,ht,_,hex⟩ := positive_exterior_rule p
  let d := (inverseMass p)⁻¹
  let P : ℝ[X] := (1-X)^(2*p)
  have hpdeg : P.natDegree ≤ 2*p := by
    have h : (1-X : ℝ[X]).natDegree ≤ 1 := (natDegree_sub_le ..).trans (by simp)
    simpa [P, natDegree_pow] using Nat.mul_le_mul_left (2*p) h
  have hm : moment P ≤ 1 := by
    have h := intervalIntegral.integral_mono_on (μ := volume) (a := (0:ℝ)) (b := 1) zero_le_one
      (P.continuous.intervalIntegrable _ _) (continuous_const.intervalIntegrable _ _)
      (g := fun _ => (1:ℝ)) (fun x hx => by
        simpa [P] using pow_le_one₀ (by linarith [hx.2] : 0 ≤ 1-x) (by linarith [hx.1] : 1-x ≤ 1) (n := 2*p))
    simpa [moment] using h
  have hs : 0 ≤ ∑ i,u i * P.eval (t i) := Finset.sum_nonneg fun i _ => by
    simp only [P,eval_pow,eval_sub,eval_one,eval_X]
    exact mul_nonneg (ht i).1.le (pow_nonneg (by linarith [(ht i).2.2]) _)
  have hd : d ≤ ((2:ℝ)^(2*p))⁻¹ := by
    rw [← one_div, le_div_iff₀ (by positivity)]
    rw [hex P hpdeg] at hm
    have hh : P.eval (-1) = (2:ℝ)^(2*p) := by norm_num [P]
    rw [hh] at hm
    dsimp [d]
    linarith
  let w : Fin (p+1) → ℝ := Fin.cons d u
  let q : Fin (p+1) → ℝ := Fin.cons (1/2:ℝ) t
  have pos (i : Fin (p+1)) : 0 < w i ∧ 0 < q i ∧ q i < 1 :=
    Fin.cases ⟨inv_pos.mpr (inverseMass_pos p),by norm_num [q],by norm_num [q]⟩ (fun j => ht j) i
  have unit : (∑ i,w i)=1 := by
    have h := hex (1:ℝ[X]) (by simp)
    rw [Fin.sum_univ_succ]
    simpa [w,d,moment] using h.symm
  refine ⟨w,q,pos,unit,fun k => ?_⟩
  let B := ((2:ℝ)^(2*p))⁻¹
  have hB : 0 < B := by dsimp [B]; positivity
  by_cases hk : k ≤ 2*p
  · have h := hex (X^k) (by simpa)
    rw [moment_power] at h
    simp only [eval_pow,eval_X] at h
    rw [h, Fin.sum_univ_succ]
    simp only [w,q,Fin.cons_succ,Fin.cons_zero]
    change |d*(-1:ℝ)^k + _ - (d*(1/2:ℝ)^k + _)| ≤ B*(2+2^k)
    rw [show d*(-1:ℝ)^k + (∑ i,u i*t i^k) - (d*(1/2:ℝ)^k + ∑ i,u i*t i^k) =
      d*((-1:ℝ)^k-(1/2:ℝ)^k) by ring, abs_mul, abs_of_pos (inv_pos.mpr (inverseMass_pos p))]
    have hsub : |(-1:ℝ)^k-(1/2:ℝ)^k| ≤ 2 := by
      have h0 : |(1/2:ℝ)^k| ≤ 1 := by rw [abs_of_nonneg (by positivity)]; exact pow_le_one₀ (by norm_num) (by norm_num)
      have h1 : |(-1:ℝ)^k| = 1 := by simp
      have ha := abs_add_le ((-1:ℝ)^k) (-((1/2:ℝ)^k))
      rw [abs_neg, ← sub_eq_add_neg] at ha
      linarith only [ha,h0,h1]
    calc
        _ ≤ d*2 := mul_le_mul_of_nonneg_left hsub (inv_pos.mpr (inverseMass_pos p)).le
        _ ≤ B*2 := mul_le_mul_of_nonneg_right hd (by norm_num)
        _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith [pow_pos (by norm_num : (0:ℝ)<2) k]) hB.le
  · have happrox0 : 0 ≤ ∑ i,w i*q i^k :=
      Finset.sum_nonneg fun i _ => mul_nonneg (pos i).1.le (pow_nonneg (pos i).2.1.le _)
    have happrox1 : ∑ i,w i*q i^k ≤ 1 := by
      rw [←unit]
      exact Finset.sum_le_sum fun i _ => mul_le_of_le_one_right (pos i).1.le (pow_le_one₀ (pos i).2.1.le (pos i).2.2.le)
    have hr : 1/((k:ℝ)+1) ≤ 1 := (div_le_iff₀ (by positivity)).mpr (by simp)
    have h : 1 ≤ B*(2:ℝ)^k := by
      calc
        1 = B*2^(2*p) := by dsimp [B]; field_simp
        _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by norm_num) (by omega)) hB.le
    exact (abs_le.mpr ⟨by linarith [show 0 ≤ 1/((k:ℝ)+1) by positivity],by linarith⟩ : |1/((k:ℝ)+1) - ∑ i,w i*q i^k| ≤ 1).trans
      (h.trans (by nlinarith))

private theorem affine_envelope (F : ℝ[X] →ₗ[ℝ] ℝ) (A B v : ℝ)
    (h : ∀ j : ℕ, |F (X^j)| ≤ A+B*v^j) (k : ℕ) :
    |F ((C (1/2:ℝ) + C (1/2:ℝ)*X)^k)| ≤ A+B*((1+v)/2)^k := by
  let T : ℝ[X] := C (1/2) + C (1/2)*X
  have aux (n j : ℕ) : |F (X^j*T^n)| ≤ A+B*v^j*((1+v)/2)^n := by
    induction n generalizing j with
    | zero => simpa using h j
    | succ n ih =>
      have decomp : X^j*T^(n+1) = (1/2:ℝ) • (X^j*T^n) + (1/2:ℝ) • (X^(j+1)*T^n) := by
        rw [pow_succ T, pow_succ X,smul_eq_C_mul,smul_eq_C_mul]; dsimp [T]; ring
      rw [decomp,map_add,map_smul,map_smul,smul_eq_mul,smul_eq_mul]
      refine (abs_add_le ..).trans ?_
      rw [abs_mul,abs_mul,abs_of_pos (by norm_num : (0:ℝ)<1/2)]
      have h0 := ih j
      have h1 := ih (j+1)
      rw [pow_succ v] at h1
      rw [pow_succ ((1+v)/2)]
      linarith only [h0,h1]
  simpa [T] using aux k 0

/-- Monomial substitution on the right half of the unit interval. -/
def rightMap : ℝ[X] := C (1/2) + C (1/2)*X

/-- Split a uniform moment into its two affine half-interval moments. -/
theorem moment_halves (k : ℕ) :
    moment (X^k) = (1/2)*(1/2)^k*moment (X^k)+(1/2)*moment (rightMap^k) := by
  have left := intervalIntegral.smul_integral_comp_mul_left (a := (0:ℝ)) (b := 1)
    (fun x : ℝ => x^k) (1/2:ℝ)
  have right := intervalIntegral.smul_integral_comp_add_mul
    (a := (0:ℝ)) (b := 1) (fun x : ℝ => x^k) (1/2) (1/2)
  simp only [smul_eq_mul] at left right
  norm_num only [mul_zero,mul_one,add_zero,add_div'] at left right
  simp only [moment,rightMap,LinearMap.coe_mk,AddHom.coe_mk,eval_pow,eval_X,eval_add,eval_C,eval_mul]
  have add := intervalIntegral.integral_add_adjacent_intervals
    (μ := volume) (a := (0:ℝ)) (b := 1/2) (c := 1) (f := fun x : ℝ => x^k)
    ((continuous_id.pow k).intervalIntegrable _ _) ((continuous_id.pow k).intervalIntegrable _ _)
  simp_rw [mul_pow,intervalIntegral.integral_const_mul] at left
  rw [← mul_assoc] at left
  simp only [one_div] at *
  linarith

private def Envelope (n : ℕ) (B v : ℝ) : Prop :=
  ∃ w q : Fin n → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ (∑ i,w i)=1 ∧
    ∀ k : ℕ, |1/((k:ℝ)+1) - ∑ i,w i*q i^k| ≤ B*(3+v^k)

/-- Each halving panel reduces the growth of the terminal moment-error envelope. -/
theorem panel_envelope (p L : ℕ) :
    ∃ w q : Fin ((L+1)*(p+1)) → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ (∑ i,w i)=1 ∧
      ∀ k : ℕ, |1/((k:ℝ)+1) - ∑ i,w i*q i^k| ≤ ((2:ℝ)^(2*p))⁻¹*(3+(1+((2:ℝ)^L)⁻¹)^k) := by
  classical
  let B := ((2:ℝ)^(2*p))⁻¹
  have hB : 0 < B := by dsimp [B]; positivity
  obtain ⟨u,t,ht,hu,he⟩ := terminal_rule p
  change Envelope ((L+1)*(p+1)) B (1+((2:ℝ)^L)⁻¹)
  induction L with
  | zero =>
    rw [show (0+1)*(p+1)=p+1 by omega, pow_zero,inv_one]
    unfold Envelope
    refine ⟨u,t,ht,hu,fun k => (he k).trans ?_⟩
    norm_num only [one_add_one_eq_two]
    exact mul_le_mul_of_nonneg_left (by linarith) hB.le
  | succ L ih =>
    obtain ⟨w,q,hpos,hw,hfit⟩ := ih
    rw [show (L+1+1)*(p+1) = (p+1) + ((L+1)*(p+1)) by rw [Nat.succ_mul]; omega]
    unfold Envelope
    let w' : Fin ((p+1)+(L+1)*(p+1)) → ℝ := Fin.append (fun i => (1/2:ℝ)*u i) (fun i => (1/2:ℝ)*w i)
    let q' : Fin ((p+1)+(L+1)*(p+1)) → ℝ := Fin.append (fun i => (1/2:ℝ)*t i) (fun i => (1/2:ℝ)+(1/2)*q i)
    refine ⟨w',q',?_,?_,fun k => ?_⟩
    · intro i
      refine Fin.addCases (fun j => ?_) (fun j => ?_) i
      · simp only [w',q',Fin.append_left]
        exact ⟨by linarith [(ht j).1],by linarith [(ht j).2.1],by linarith [(ht j).2.2]⟩
      · simp only [w',q',Fin.append_right]
        exact ⟨by linarith [(hpos j).1],by linarith [(hpos j).2.1],by linarith [(hpos j).2.2]⟩
    · simp only [w',Fin.sum_univ_add,Fin.append_left,Fin.append_right,← Finset.mul_sum,hu,hw]
      norm_num
    · let v := 1+((2:ℝ)^L)⁻¹
      let F : ℝ[X] →ₗ[ℝ] ℝ := moment - ∑ j,w j • leval (q j)
      have hmono (j : ℕ) : |F (X^j)| ≤ 3*B+B*v^j := by
        have := hfit j
        calc
          _ ≤ B*(3+v^j) := by simpa [F,B,v,moment_power,leval,LinearMap.sum_apply] using this
          _ = _ := by ring
      have affine := affine_envelope F (3*B) B v hmono k
      have right : |moment (rightMap^k) - ∑ i,w i*((1/2:ℝ)+(1/2)*q i)^k| ≤
          3*B+B*((1+v)/2)^k := by
        simpa [F,rightMap,leval,LinearMap.sum_apply] using affine
      let E := (1/2:ℝ)^k*(1/((k:ℝ)+1) - ∑ i,u i*t i^k)
      have left : |E| ≤ 3*B := by
        dsimp [E]
        rw [abs_mul,abs_of_pos (pow_pos (by norm_num) _)]
        refine (mul_le_mul_of_nonneg_left (he k) (by positivity)).trans ?_
        change (1/2:ℝ)^k*(B*(2+2^k)) ≤ 3*B
        have h0 := pow_le_one₀ (by norm_num : (0:ℝ) ≤ 1/2) (by norm_num : (1/2:ℝ) ≤ 1) (n:=k)
        have h1 : (1/2:ℝ)^k*2^k=1 := by rw [← mul_pow]; norm_num
        nlinarith [mul_le_mul_of_nonneg_right h0 hB.le, congrArg (fun x : ℝ => B*x) h1]
      let G := moment (rightMap^k) - ∑ i,w i*((1/2:ℝ)+(1/2)*q i)^k
      have split : 1/((k:ℝ)+1) - ∑ i,w' i*q' i^k = (1/2)*E+(1/2)*G := by
        have hm := moment_halves k
        rw [moment_power] at hm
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
      have hv : (1+v)/2 = 1+((2:ℝ)^(L+1))⁻¹ := by dsimp [v]; rw [pow_succ]; field_simp; ring
      rw [hv] at right
      change _ ≤ B*(3+(1+((2:ℝ)^(L+1))⁻¹)^k)
      change |G| ≤ _ at right
      have hterm : 0 ≤ B*(1+((2:ℝ)^(L+1))⁻¹)^k := by positivity
      linarith

/-- Through any horizon at most (b+1) times 2^L, this many positive stable modes
give strictly better than b bits of absolute accuracy. -/
theorem joint_horizon_precision_upper (b L H : ℕ) (h : H ≤ (b+1)*2^L) :
    ∃ w q : Fin ((L+1)*(2*b+5)) → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ (∑ i,w i)=1 ∧
      ∀ k ≤ H, |1/((k:ℝ)+1) - ∑ i,w i*q i^k| < ((2:ℝ)^b)⁻¹ := by
  obtain ⟨w,q,hpos,hu,he⟩ := panel_envelope (2*b+4) L
  refine ⟨w,q,hpos,hu,fun k hk => (he k).trans_lt ?_⟩
  let t := ((2:ℝ)^L)⁻¹
  have ht : 0 ≤ t := by dsimp [t]; positivity
  have hk' : (k:ℝ) ≤ (b+1)*(2:ℝ)^L := by exact_mod_cast hk.trans h
  have hkt : (k:ℝ)*t ≤ b+1 := by
    dsimp [t]
    rw [← div_eq_mul_inv]
    exact (div_le_iff₀ (by positivity)).mpr hk'
  have hpow : (1+t)^k ≤ (4:ℝ)^(b+1) := calc
    _ ≤ (Real.exp t)^k := pow_le_pow_left₀ (by positivity)
      (by simpa [add_comm] using Real.add_one_le_exp t) _
    _ = Real.exp (k*t) := (Real.exp_nat_mul ..).symm
    _ ≤ Real.exp ((b:ℝ)+1) := Real.exp_le_exp.mpr hkt
    _ = (Real.exp 1)^(b+1) := by rw [←Real.exp_nat_mul]; simp
    _ ≤ _ := pow_le_pow_left₀ (Real.exp_pos _).le (by linarith [Real.exp_one_lt_d9]) _
  have positive : 0 < (2:ℝ)^b := by positivity
  have one : 1 ≤ (2:ℝ)^b := one_le_pow₀ (by norm_num)
  have four : (4:ℝ)^(b+1) = 4*((2:ℝ)^b)^2 := by
    rw [pow_succ,show (4:ℝ) = 2^2 by norm_num,← pow_mul, Nat.mul_comm, pow_mul]; ring
  have exponent : (2:ℝ)^(2*(2*b+4)) = ((2:ℝ)^b)^4*256 := by
    rw [show 2*(2*b+4) = b*4+8 by omega, pow_add, pow_mul]; norm_num
  rw [four] at hpow
  rw [exponent, mul_comm, ← div_eq_mul_inv, ← one_div ((2:ℝ)^b)]
  apply (div_lt_div_iff₀ (by positivity) positive).mpr
  change (3+(1+t)^k)*(2:ℝ)^b < _
  have sq : 1 ≤ ((2:ℝ)^b)^2 := one_le_pow₀ one
  have cube : ((2:ℝ)^b)^3 ≤ ((2:ℝ)^b)^4 := pow_le_pow_right₀ one (by decide)
  nlinarith [mul_le_mul_of_nonneg_right hpow positive.le, mul_le_mul_of_nonneg_right sq positive.le]

end
end SequenceOptim.Numerics.JointHorizonQuadrature
