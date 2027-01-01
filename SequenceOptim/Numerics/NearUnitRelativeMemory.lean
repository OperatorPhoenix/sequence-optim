import SequenceOptim.Foundations.JointRelativeFrontier

/-! # Finite memory at relative tolerances approaching one -/
namespace SequenceOptim.Numerics.NearUnitRelativeMemory
open SequenceOptim.Foundations

open Finset RelativeHorizonMemory
open scoped BigOperators
noncomputable section

private def rate (r : ℝ) (j : ℕ) := if j=0 then 1/4 else 1-r^j
private def mass (r : ℝ) (j : ℕ) := (1-r)*r^j

private theorem rate_bounds {r : ℝ} (h0 : 0<r) (h1 : r<1) (j : ℕ) :
    0 < rate r j ∧ rate r j < 1 := by
  by_cases h : j=0
  · simp [rate,h]
    norm_num
  · simp only [rate,if_neg h]
    constructor
    · exact sub_pos.mpr (pow_lt_one₀ h0.le h1 h)
    · linarith [pow_pos h0 j]

/-- A stable positive left-rectangle rule includes the terminal mass and moves
the initial zero rate to one quarter. -/
theorem near_unit_strict_positive_rule (r η : ℝ) (hr : 0<r) (h1 : r<1) (he : 0<η) (hle : 2*η ≤ r)
    (L H : ℕ) (hL : 0<L) (hbudget : ((H:ℝ)+1)*r^L ≤ 1/2) :
    ∃ w d : Fin (L+1) → ℝ, (∀ i, 0<w i ∧ 0<d i ∧ d i<1) ∧ (∑ i,w i)=1 ∧
      ∀ k ≤ H, |1/((k:ℝ)+1)-∑ i,w i*d i^k| < (1-η)/((k:ℝ)+1) := by
  let w : Fin (L+1) → ℝ := Fin.lastCases (r^L) (fun i : Fin L => mass r i.val)
  let d : Fin (L+1) → ℝ := Fin.lastCases (1-r^L) (fun i : Fin L => rate r i.val)
  have wm : (∑ i,w i)=1 := by
    simp only [w,Fin.sum_univ_castSucc,Fin.lastCases_castSucc,Fin.lastCases_last]
    rw [Fin.sum_univ_eq_sum_range (mass r)]
    exact RelativeHorizonQuadrature.geometric_masses_sum r L
  refine ⟨w,d,?_,wm,fun k hk => ?_⟩
  · refine Fin.lastCases ?_ (fun i => ?_)
    · simp only [w,d,Fin.lastCases_last]
      exact ⟨pow_pos hr _,sub_pos.mpr (pow_lt_one₀ hr.le h1 hL.ne'),by linarith [pow_pos hr L]⟩
    · simp only [w,d,Fin.lastCases_castSucc]
      exact ⟨mul_pos (by linarith) (pow_pos hr _),rate_bounds hr h1 i.val⟩
  by_cases hk0 : k=0
  · subst k
    simp [wm]
    linarith
  let M := (∑ j ∈ range L,mass r j*(1-r^j)^k)+r^L*(1-r^L)^k
  have hb := RelativeHorizonQuadrature.left_geometric_moment_bracket r hr h1 L k
  change M ≤ 1/((k:ℝ)+1) ∧ r*(1/((k:ℝ)+1)-r^L) ≤ M at hb
  have add (j : ℕ) : mass r j*(rate r j)^k =
      mass r j*(1-r^j)^k + (if j=0 then (1-r)*(1/4:ℝ)^k else 0) := by
    by_cases hj : j=0 <;> simp [rate,mass,hj,hk0]
  have hsum : ∑ i,w i*d i^k=M+(1-r)*(1/4:ℝ)^k := by
    simp only [w,d,Fin.sum_univ_castSucc,Fin.lastCases_castSucc,Fin.lastCases_last]
    rw [Fin.sum_univ_eq_sum_range (fun j => mass r j*(rate r j)^k)]
    simp only [add,sum_add_distrib,sum_ite_eq',mem_range, hL,if_true,M]
    ring
  have den : 0<(k:ℝ)+1 := by positivity
  have tail : r^L ≤ (1/2)/((k:ℝ)+1) := by
    apply (le_div_iff₀ den).mpr
    have hk' : (k:ℝ)+1 ≤ (H:ℝ)+1 := by exact_mod_cast Nat.succ_le_succ hk
    simpa [mul_comm] using (mul_le_mul_of_nonneg_right hk' (pow_nonneg hr.le L)).trans hbudget
  have half : (1/2:ℝ)^k ≤ 1/2 := by
    simpa using pow_le_pow_of_le_one (by norm_num : (0:ℝ)≤1/2) (by norm_num : (1/2:ℝ)≤1) (show 1≤k by omega)
  have add_bound : (1-r)*(1/4:ℝ)^k ≤ (1/2)/((k:ℝ)+1) := by
    apply (le_div_iff₀ den).mpr
    have hc : (k:ℝ)+1 ≤ (2:ℝ)^k := by exact_mod_cast Nat.lt_two_pow_self (n:=k)
    calc
      _ ≤ ((1/4:ℝ)^k)*(2:ℝ)^k := mul_le_mul
        (mul_le_of_le_one_left (by positivity) (by linarith)) hc den.le (by positivity)
      _ = (1/2:ℝ)^k := by rw [← mul_pow]; norm_num
      _ ≤ _ := half
  have low : η*(1/((k:ℝ)+1)) ≤ M := calc
    _ ≤ (r/2)*(1/((k:ℝ)+1)) := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
    _ ≤ r*(1/((k:ℝ)+1)-r^L) := by
      have ht := mul_le_mul_of_nonneg_left tail hr.le
      simp only [div_eq_mul_inv] at ht ⊢
      linarith
    _ ≤ _ := hb.2
  have apos : 0 < (1-r)*(1/4:ℝ)^k := mul_pos (by linarith) (by positivity)
  have upper : (1/2:ℝ)/((k:ℝ)+1) < (1-η)/((k:ℝ)+1) :=
    div_lt_div_of_pos_right (by linarith) den
  rw [hsum]
  apply abs_lt.mpr
  constructor
  · linarith only [hb.1,add_bound,upper]
  · have hi : (1-η)/((k:ℝ)+1) = 1/((k:ℝ)+1)-η*(1/((k:ℝ)+1)) := by ring
    rw [hi]
    linarith

/-- The weak formulation follows from the strictly positive rule. -/
theorem near_unit_positive_rule (r η : ℝ) (hr : 0<r) (h1 : r<1) (he : 0<η) (hle : 2*η ≤ r)
    (L H : ℕ) (hL : 0<L) (hbudget : ((H:ℝ)+1)*r^L ≤ 1/2) :
    ∃ w d : Fin (L+1) → ℝ, (∀ i, 0<w i ∧ 0<d i ∧ d i<1) ∧ (∑ i,w i)=1 ∧
      ∀ k ≤ H, |1/((k:ℝ)+1)-∑ i,w i*d i^k| ≤ (1-η)/((k:ℝ)+1) := by
  obtain ⟨w,d,hp,hw,h⟩ := near_unit_strict_positive_rule r η hr h1 he hle L H hL hbudget
  exact ⟨w,d,hp,hw,fun k hk => (h k hk).le⟩

def slackScale (t h : ℕ) := 1+h/(t+1)

private theorem tolerance_bounds (t : ℕ) (ht : 0<t) (δ : ℝ)
    (hlo : ((2:ℝ)^(t+1))⁻¹ < 1-δ) (hhi : 1-δ ≤ ((2:ℝ)^t)⁻¹) :
    1/2 ≤ δ ∧ δ<1 := by
  have hp : (2:ℝ) ≤ 2^t := by simpa using (pow_le_pow_right₀ (by norm_num : (1:ℝ)≤2) (show 1≤t by omega))
  have hhalf := inv_anti₀ (by norm_num : (0:ℝ)<2) hp
  have hs : 0<((2:ℝ)^(t+1))⁻¹ := by positivity
  constructor <;> linarith

private theorem width_positive_of_fit {δ : ℝ} (hu : δ<1) {H n : ℕ} (hf : FitsRelative δ H n) : 0<n := by
  by_contra! hz
  obtain rfl : n=0 := by omega
  obtain ⟨x,T,o,h⟩ := hf
  have hx : x=0 := Subsingleton.elim _ _
  have he := h 0 (Nat.zero_le _)
  rw [hx,pow_zero,Module.End.one_apply,map_zero] at he
  norm_num at he
  linarith

/-- Weak error below one still forces a number of states proportional to the
horizon exponent divided by the number of slack bits. -/
theorem slack_dyadic_lower (t h n : ℕ) (ht : 0<t) (δ : ℝ)
    (hlo : ((2:ℝ)^(t+1))⁻¹ < 1-δ) (hhi : 1-δ ≤ ((2:ℝ)^t)⁻¹) (hf : FitsRelative δ (2^h) n) :
    slackScale t h ≤ 7*n := by
  have hδ := tolerance_bounds t ht δ hlo hhi
  have hn := width_positive_of_fit hδ.2 hf
  obtain ⟨x,T,o,hfit⟩ := hf
  let A := 2^(t+5)
  have hA : 1<A := Nat.one_lt_pow (by omega : t+5 ≠ 0) (by decide)
  have hcast : (A:ℝ)=16*(2:ℝ)^(t+1) := by
    dsimp [A]; push_cast
    rw [show t+5=4+(t+1) by omega,pow_add]
    norm_num
  have hprod : 1 < (1-δ)*(2:ℝ)^(t+1) := (div_lt_iff₀ (by positivity)).mp (by simpa only [one_div] using hlo)
  have gap : 4*(1+δ)<(1-δ)*((A:ℝ)-1) := by rw [hcast]; nlinarith only [hprod,hδ.1,hδ.2]
  obtain ⟨k,hk,he⟩ := geometric_horizon_obstruction n A hA δ (by linarith [hδ.1]) gap x T o
  have hp : (2:ℕ)^h < 2*A^(2*n) := by
    have : (2:ℕ)^h<k := by by_contra! hle; exact he.not_ge (hfit k hle)
    omega
  have eq : 2*A^(2*n)=2^(1+(t+5)*(2*n)) := by rw [pow_add (2:ℕ) 1 _,pow_mul (2:ℕ) (t+5) (2*n)]; rfl
  rw [eq] at hp
  have hh := (pow_lt_pow_iff_right₀ (by decide : 1<(2:ℕ))).mp hp
  have hd : h/(t+1) ≤ 6*n := by
    apply Nat.div_le_of_le_mul
    have hlim := Nat.mul_le_mul_right (2*n) (show t+5≤3*(t+1) by omega)
    nlinarith only [hlim,hh]
  dsimp [slackScale]
  omega

/-- Normalized positive, strictly stable mixtures at a real relative tolerance. -/
def PositiveFit (δ : ℝ) (H n : ℕ) : Prop :=
  ∃ w r : Fin n → ℝ, (∀ i, 0<w i ∧ 0<r i ∧ r i<1) ∧ (∑ i,w i)=1 ∧
    ∀ k ≤ H, |1/((k:ℝ)+1)-∑ i,w i*r i^k| < δ/((k:ℝ)+1)

/-- The two central slack bits can use half-relative accuracy. For finer slack,
the geometrically spaced lower rectangles need only four panels per scale unit. -/
theorem slack_dyadic_positive_upper (t h : ℕ) (ht : 0<t) (δ : ℝ)
    (hlo : ((2:ℝ)^(t+1))⁻¹ < 1-δ) (hhi : 1-δ ≤ ((2:ℝ)^t)⁻¹) :
    ∃ n ≤ 66*slackScale t h, PositiveFit δ (2^h) n := by
  have hδ := tolerance_bounds t ht δ hlo hhi
  by_cases ht1 : t=1
  · subst t
    obtain ⟨w,r,hp,hw,he⟩ := JointRelativeQuadrature.joint_relative_upper 1 h (2^h)
      (by have := Nat.zero_le (2^h); omega)
    refine ⟨_,by dsimp [slackScale]; omega,w,r,hp,hw,fun k hk => ?_⟩
    apply (lt_div_iff₀ (by positivity)).mpr
    rw [mul_comm]
    exact (he k hk).trans_le (by simpa only [pow_one,one_div] using hδ.1)
  let S := slackScale t h
  let L := 4*S
  let r := ((2:ℝ)^(t-1))⁻¹
  have ht2 : 2 ≤ t := by omega
  have rp : 0<r := by dsimp [r]; positivity
  have r1 : r<1 := inv_lt_one_of_one_lt₀ (one_lt_pow₀ (by norm_num) (by omega : t-1 ≠ 0))
  have eqr : r=2*((2:ℝ)^t)⁻¹ := by
    have eqt : (2:ℝ)^t=2^(t-1)*2 := by rw [← pow_succ,show t-1+1=t by omega]
    rw [eqt,mul_inv_rev,← mul_assoc]
    norm_num [r]
  have hle : 2*(1-δ)≤r := by rw [eqr]; linarith
  have hS : 0 < S := by dsimp [S,slackScale]; exact Nat.add_pos_left (by decide) _
  have hpH : h<S*(t+1) := (Nat.div_lt_iff_lt_mul (by omega : 0<t+1)).mp
    (show h/(t+1)<S by dsimp [S,slackScale]; omega)
  have hcost : h+2 ≤ (t-1)*L := by
    have hm := Nat.mul_le_mul_right S (show t+2 ≤ 4*(t-1) by omega)
    dsimp [L]
    nlinarith
  have ratio : r^L=((2:ℝ)^((t-1)*L))⁻¹ := by
    change (((2:ℝ)^(t-1))⁻¹)^L = _
    rw [inv_pow,pow_mul (2:ℝ) (t-1) L]
  have hbudget : (((2^h:ℕ):ℝ)+1)*r^L ≤ 1/2 := by
    push_cast
    rw [ratio,← div_eq_mul_inv]
    apply (div_le_iff₀ (by positivity)).mpr
    have hc := pow_le_pow_right₀ (by norm_num : (1:ℝ)≤2) hcost
    rw [pow_add (2:ℝ) h 2] at hc
    nlinarith only [hc,one_le_pow₀ (by norm_num : (1:ℝ)≤2) (n:=h)]
  obtain ⟨w,d,hp,hw,he⟩ := near_unit_strict_positive_rule r (1-δ) rp r1 (by linarith [hδ.2])
    hle L (2^h) (by dsimp [L]; omega) hbudget
  exact ⟨L+1,by change 4*S+1 ≤ 66*S; omega,w,d,hp,hw,fun k hk => by simpa using he k hk⟩

private theorem fits_realization {δ : ℝ} {H n : ℕ} (hf : PositiveFit δ H n) : FitsRelative δ H n := by
  obtain ⟨w,r,_,_,he⟩ := hf
  obtain ⟨x,T,o,hout⟩ := JointRelativeFrontier.geometric_outputs_realized w r
  exact ⟨x,T,o,fun k hk => by rw [hout]; exact (he k hk).le⟩

private theorem least_at (δ : ℝ) (hd : 0≤δ) (H : ℕ) :
    IsLeast {n | FitsRelative δ H n} (minimumRelativeWidth δ hd H) := by
  classical
  exact ⟨Nat.find_spec _,fun _ => Nat.find_min' _⟩

/-- A uniform two-sided bound for every dyadic horizon and slack strip. -/
theorem slack_dyadic_width (t h : ℕ) (ht : 0<t) (δ : ℝ)
    (hlo : ((2:ℝ)^(t+1))⁻¹ < 1-δ) (hhi : 1-δ ≤ ((2:ℝ)^t)⁻¹) :
    ∃ n : ℕ, slackScale t h ≤ 7*n ∧ n ≤ 66*slackScale t h ∧ IsLeast {m | FitsRelative δ (2^h) m} n := by
  have hδ := tolerance_bounds t ht δ hlo hhi
  have hl := least_at δ (by linarith [hδ.1]) (2^h)
  obtain ⟨n,hn,hf⟩ := slack_dyadic_positive_upper t h ht δ hlo hhi
  exact ⟨_,slack_dyadic_lower t h _ ht δ hlo hhi hl.1,(hl.2 (fits_realization hf)).trans hn,hl⟩

private theorem scale_succ (t h : ℕ) : slackScale t (h+1) ≤ 2*slackScale t h := by
  have hh : h/(t+1) < slackScale t h := by dsimp [slackScale]; omega
  have hmul := (Nat.div_lt_iff_lt_mul (by omega : 0<t+1)).mp hh
  have hdiv : (h+1)/(t+1) ≤ slackScale t h :=
    Nat.div_le_of_le_mul (by simpa [Nat.mul_comm] using Nat.succ_le_of_lt hmul)
  change 1+(h+1)/(t+1) ≤ 2*slackScale t h
  have pos : 0 < slackScale t h := by dsimp [slackScale]; exact Nat.add_pos_left (by decide) _
  omega

/-- For every real weak tolerance between a half and one and every finite
horizon, a single pair of universal constants bounds the minimum real width. -/
theorem near_unit_all_horizons (δ : ℝ) (hd : 1/2≤δ) (hu : δ<1) (H : ℕ) :
    ∃ t : ℕ, 0<t ∧ ((2:ℝ)^(t+1))⁻¹ < 1-δ ∧ 1-δ ≤ ((2:ℝ)^t)⁻¹ ∧
      ∃ n : ℕ, slackScale t (Nat.log 2 H) ≤ 7*n ∧ n ≤ 132*slackScale t (Nat.log 2 H) ∧
        IsLeast {m | FitsRelative δ H m} n := by
  obtain ⟨t,lo,hi⟩ := exists_nat_pow_near_of_lt_one (by linarith : 0<1-δ) (by linarith : 1-δ≤1)
    (by norm_num : (0:ℝ)<2⁻¹) (by norm_num : (2:ℝ)⁻¹<1)
  rw [inv_pow] at lo hi
  have ht : 0<t := by
    by_contra! hz
    obtain rfl : t=0 := by omega
    norm_num at lo
    linarith
  have least := least_at δ (by linarith) H
  let h := Nat.log 2 H
  have hp : H ≤ 2^(h+1) := (Nat.lt_pow_succ_log_self (by decide : 1<2) H).le
  obtain ⟨u,hub,ufit⟩ := slack_dyadic_positive_upper t (h+1) ht δ lo hi
  have ub : minimumRelativeWidth δ (by linarith) H ≤ 132*slackScale t h := by
    obtain ⟨x,T,o,he⟩ := fits_realization ufit
    refine (least.2 ⟨x,T,o,fun k hk => he k (hk.trans hp)⟩).trans (hub.trans ?_)
    exact (Nat.mul_le_mul_left 66 (scale_succ t h)).trans_eq (by ring)
  refine ⟨t,ht,lo,hi,_,?_,ub,least⟩
  by_cases hzero : H=0
  · have pos := width_positive_of_fit hu least.1
    simp [hzero,slackScale]
    subst H
    omega
  · have hl : 2^h ≤ H := Nat.pow_log_le_self _ hzero
    obtain ⟨x,T,o,he⟩ := least.1
    exact slack_dyadic_lower t h _ ht δ lo hi ⟨x,T,o,fun k hk => he k (hk.trans hl)⟩

end
end SequenceOptim.Numerics.NearUnitRelativeMemory
