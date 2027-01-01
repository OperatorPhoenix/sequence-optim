import SequenceOptim.Numerics.CauchyRowCertificate
import SequenceOptim.Foundations.MultichannelHankel

/-! # Channel count, relative precision and the finite-horizon memory frontier -/
namespace SequenceOptim.Numerics.MultichannelMemory
open SequenceOptim.Foundations

open Matrix Finset RectangularCauchyNodes CauchyRowCertificate MultichannelHankel JointRelativeFrontier
open scoped Matrix BigOperators
noncomputable section

/-- Below d*q*L states a mixed response exceeds the per-time relative
induced infinity norm at an observed integer time. -/
theorem rectangular_channel_obstruction (d q L n : ℕ) (hq : 0<q) (hn : n<d*(q*L))
    (x : Fin d → State n) (T : State n →ₗ[ℝ] State n) (o : Fin d → State n →ₗ[ℝ] ℝ) :
    ∃ k ≤ 4*q*4^L, ∃ u, ((2:ℝ)^(48*q))⁻¹/((k:ℝ)+1) < rowError x T o k u := by
  by_contra! fit
  let a : Fin L × Fin q → ℕ := node q
  let ar (i : Fin L × Fin q) := (a i:ℝ)
  let G : Matrix (Fin L × Fin q) (Fin L × Fin q) ℝ :=
    Matrix.of fun i j => (q:ℝ)*scale i*scale j/(ar i+ar j)
  let P := (2:ℝ)^(18*q)
  let δ := ((2:ℝ)^(48*q))⁻¹
  have hδ : 0 ≤ δ := by dsimp [δ]; positivity
  have hpos : (0:ℝ)<q := Nat.cast_pos.mpr hq
  have ap (i) : 0<a i := node_pos q hq i
  have sp (i : Fin L × Fin q) : 0<scale i := by dsimp [scale]; positivity
  have width := width_of_normalized_sample a ap (fun i => (q:ℝ)*scale i) scale
    (fun i => (mul_pos hpos (sp i)).le) (fun i => (sp i).le) _ δ x T o (fun i j => ?_) fit ?_
  · exact hn.not_ge (by simpa [Nat.mul_comm,Nat.mul_left_comm,Nat.mul_assoc] using width)
  · have hi := node_le q hq i
    have hj := node_le q hq j
    change a i ≤ 4^L*(2*q) at hi
    change a j ≤ 4^L*(2*q) at hj
    have : 4*q*4^L=4^L*(2*q)+4^L*(2*q) := by ring
    omega
  · intro Z he
    have ht (i) : 0<ar i := Nat.cast_pos.mpr (ap i)
    have hi : Function.Injective ar := fun _ _ h => node_injective q hq (Nat.cast_inj.mp h)
    obtain ⟨R,inv,hr⟩ := scaled_inverse_row_certificate ar scale ht sp hi q P (3*q) hpos
      (fun i => (node_bounds i).2) (fun i => node_ratio_product_le q hq i) (normalized_row_sum q L hq)
    apply det_ne_of_channel_block_rows G R Z inv _ _ hr _ (relative_precision_budget q hq)
    intro i u
    calc
      _ ≤ ∑ j, δ*G i j := sum_le_sum fun j _ => he i u j
      _ = δ*(∑ j,G i j) := (Finset.mul_sum ..).symm
      _ ≤ δ*(3*q) := mul_le_mul_of_nonneg_left (normalized_row_sum q L hq i) hδ

/-- At the first sample, operator error strictly below one already requires d states. -/
theorem width_at_zero {d n : ℕ} (x : Fin d → State n) (T : State n →ₗ[ℝ] State n)
    (o : Fin d → State n →ₗ[ℝ] ℝ) (δ : ℝ) (hδ : δ<1)
    (fit : ∀ u,rowError x T o 0 u ≤ δ) : d≤n := by
  let Y : Matrix (Fin d) (Fin d) ℝ := Matrix.of fun u v => o u (x v)
  have det := det_ne_of_row_budgets (1:Matrix (Fin d) (Fin d) ℝ) 1 Y (by simp) 1 δ
    (fun i => by simp [Matrix.one_apply,apply_ite abs]) (fun i => by
      simpa [rowError,Y,Matrix.one_apply] using fit i) (by simpa using hδ)
  let obs : State n →ₗ[ℝ] (Fin d → ℝ) := LinearMap.pi o
  have hi : LinearIndependent ℝ x := by
    apply LinearIndependent.of_comp obs
    exact Matrix.linearIndependent_cols_of_det_ne_zero det
  simpa [State] using hi.fintype_card_le_finrank

private theorem diagonal_center {ι : Type*} [Fintype ι] [DecidableEq ι] {d : ℕ}
    (G : ι → ι → ℝ) (gp : ∀ i j,0≤G i j) (gd : ∀ i,G i i=1/2)
    (S δ : ℝ) (hδ : 0≤δ) (off : ∀ i, ∑ j ∈ univ.erase i,G i j ≤ S)
    (budget : 2*(S+δ*(1/2+S))<1)
    (Z : Matrix (ι × Fin d) (ι × Fin d) ℝ)
    (fit : ∀ i (u : Fin d) j, (∑ v, |(if u=v then G i j else 0)-Z (i,u) (j,v)|) ≤ δ*G i j) :
    Z.det ≠ 0 := by
  let H : Matrix ι ι ℝ := Matrix.diagonal fun _ => 1/2
  let R : Matrix ι ι ℝ := Matrix.diagonal fun _ => 2
  have inv : R*H=1 := by simp [R,H,Matrix.diagonal_mul_diagonal]
  have hr (i : ι) : (∑ j, |R i j|) ≤ 2 := by
    simp [R,Matrix.diagonal_apply,apply_ite abs]
  apply det_ne_of_channel_block_rows H R Z inv 2 _ hr _ budget
  intro i u
  have hdiff (j : ι) : (∑ v : Fin d, |(if u=v then H i j else 0)-(if u=v then G i j else 0)|) =
      (if j=i then 0 else G i j) := by
    have entry (v : Fin d) : |(if u=v then H i j else 0)-(if u=v then G i j else 0)| =
        if u=v then |H i j-G i j| else 0 := by split <;> simp_all
    simp only [entry,Finset.sum_ite_eq,mem_univ,if_true]
    by_cases h : j=i
    · subst j; simp [H,gd]
    · simp [h,H,Ne.symm h,abs_of_nonneg (gp i j)]
  have row (j : ι) : (∑ v, |(if u=v then H i j else 0)- Z (i,u) (j,v)|) ≤
      (if j=i then 0 else G i j)+δ*G i j := calc
    _ ≤ ∑ v, (|(if u=v then H i j else 0)-(if u=v then G i j else 0)|+
        |(if u=v then G i j else 0)-Z (i,u) (j,v)|) :=
      sum_le_sum fun v _ => abs_sub_le _ _ _
    _ ≤ _ := by rw [sum_add_distrib,hdiff]; exact add_le_add (le_refl _) (fit i u j)
  have offeq : (∑ j, if j=i then 0 else G i j)=∑ j ∈ univ.erase i,G i j := by
    rw [← Finset.sum_erase_add _ _ (mem_univ i)]
    simp only [if_true,add_zero]
    exact sum_congr rfl fun j hj => if_neg (mem_erase.mp hj).1
  have entire : (∑ j,G i j) ≤ 1/2+S := by
    rw [← Finset.sum_erase_add _ _ (mem_univ i),gd]
    linarith [off i]
  calc
    _ ≤ _ := sum_le_sum fun j _ => row j
    _ ≤ _ := by
      rw [sum_add_distrib,offeq,← Finset.mul_sum]
      exact add_le_add (off i) (mul_le_mul_of_nonneg_left entire hδ)

/-- A geometric time grid gives a coarse-precision obstruction with an
arbitrary number of channels and a direct dependence on the tolerance. -/
theorem geometric_channel_width (d n m A : ℕ) (hA : 1<A) (δ : ℝ) (hδ : 0≤δ)
    (hgap : 4*(1+δ)<(1-δ)*((A:ℝ)-1)) (x : Fin d → State n) (T : State n →ₗ[ℝ] State n)
    (o : Fin d → State n →ₗ[ℝ] ℝ)
    (fit : ∀ k ≤ 2*A^(2*m)-1, ∀ u,rowError x T o k u ≤ δ/((k:ℝ)+1)) : (m+1)*d ≤ n := by
  let a (i : Fin (m+1)) := A^(2*i.val)
  let v (i : Fin (m+1)) := (A:ℝ)^i.val
  have hA' : 1 < (A:ℝ) := by exact_mod_cast hA
  have hA0 : 0 < (A:ℝ) := by linarith
  have ap (i) : 0<a i := pow_pos (by omega) _
  have vp (i) : 0≤v i := pow_nonneg hA0.le _
  have hmax (i : Fin (m+1)) : a i ≤ A^(2*m) :=
    Nat.pow_le_pow_right (by omega) (by have := i.isLt; omega)
  have win (i j) : a j+(a i-1)≤2*A^(2*m)-1 := by
    have := hmax i; have := hmax j; have := ap i; omega
  have width := width_of_normalized_sample a ap v v vp vp _ δ x T o win fit ?_
  · simpa using width
  · intro Z he
    let G (i j : Fin (m+1)) := v i*v j/((a i:ℝ)+a j)
    have gp (i j) : 0≤G i j := div_nonneg (mul_nonneg (vp _) (vp _)) (by positivity)
    have ac (i) : (a i:ℝ)=(A:ℝ)^(2*i.val) := by simp [a]
    have gd (i) : G i i=1/2 := by simp only [G,v,ac,pow_mul]; field_simp; ring
    have off (i) : (∑ j ∈ univ.erase i,G i j)≤2/((A:ℝ)-1) := by
      simpa only [G,v,ac] using geometric_offdiagonal_mass (A:ℝ) hA' i
    apply diagonal_center G gp gd _ δ hδ off _ Z he
    have hpositive : 0<(A:ℝ)-1 := by linarith
    have hgood : 4*(1+δ)/((A:ℝ)-1)<1-δ := (div_lt_iff₀ hpositive).mpr hgap
    calc
      2*(2/((A:ℝ)-1)+δ*(1/2+2/((A:ℝ)-1))) = δ+4*(1+δ)/((A:ℝ)-1) := by ring
      _ < 1 := by linarith

private theorem half_channel_log (d n H : ℕ) (x : Fin d → State n) (T : State n →ₗ[ℝ] State n)
    (o : Fin d → State n →ₗ[ℝ] ℝ) (fit : ∀ k≤H,∀ u,rowError x T o k u ≤ (1/2)/((k:ℝ)+1)) :
    d*(1+Nat.log 4 (H/16)) ≤ 6*n := by
  by_cases hd : d=0
  · simp [hd]
  have hd0 : 0<d := by omega
  have dn := width_at_zero x T o (1/2) (by norm_num) (fun u => by simpa using fit 0 (Nat.zero_le _) u)
  let m := n/d
  have hm : 0 < m := Nat.div_pos dn hd0
  have hmd : m*d ≤ n := Nat.div_mul_le_self _ _
  have bad : n<(m+1)*d := (Nat.div_lt_iff_lt_mul hd0).mp (by change m < m+1; omega)
  have hH : H<2*16^(2*m)-1 := by
    by_contra! h
    exact bad.not_ge (geometric_channel_width d n m 16 (by decide) (1/2) (by norm_num) (by norm_num)
      x T o (fun k hk => fit k (hk.trans h)))
  have hpow : H/16<4^(4*m+1) := calc
    _ ≤ H := Nat.div_le_self _ _
    _ < 2*16^(2*m) := by omega
    _ ≤ _ := by
      rw [show (16:ℕ)=4^2 by decide,← pow_mul,show 2*(2*m)=4*m by ring,pow_succ]
      omega
  have lg := Nat.log_lt_of_lt_pow' (by omega : 4*m+1 ≠ 0) hpow
  calc
    _ ≤ d*(6*m) := Nat.mul_le_mul_left _ (by omega)
    _ = 6*(m*d) := by ring
    _ ≤ _ := Nat.mul_le_mul_left _ hmd

/-- Joint horizon, positive dyadic relative accuracy and channel lower bound
for every real stationary linear realization. -/
theorem channel_joint_lower (b H d n : ℕ) (hb : 0<b) (x : Fin d → State n)
    (T : State n →ₗ[ℝ] State n) (o : Fin d → State n →ₗ[ℝ] ℝ)
    (fit : ∀ k ≤ H,∀ u,rowError x T o k u ≤ ((2:ℝ)^b)⁻¹/((k:ℝ)+1)) :
    d*relativeScale b H ≤ 6*n := by
  let q := min (b/48) (H/16)
  let D := 1+Nat.log 4 (H/(16*(q+1)))
  change d*((q+1)*D) ≤ 6*n
  have hqb : q ≤ b/48 := min_le_left _ _
  have hqH : q ≤ H/16 := min_le_right _ _
  by_cases hq : q=0
  · have hh : ((2:ℝ)^b)⁻¹ ≤ 1/2 := by
      have h2 : (2:ℝ) ≤ 2^b := by simpa using (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show 1 ≤ b by omega))
      simpa only [one_div] using inv_anti₀ (by norm_num : (0:ℝ)<2) h2
    have low := half_channel_log d n H x T o (fun k hk u =>
      (fit k hk u).trans (div_le_div_of_nonneg_right hh (by positivity)))
    simpa [D,hq] using low
  have qpos : 0 < q := by omega
  let L := 1+Nat.log 4 (H/(16*q))
  have hH : 16*q ≤ H := by omega
  have hd : 0 < H/(16*q) := Nat.div_pos hH (by positivity)
  have window : 4*q*4^L ≤ H := calc
    _ = (16*q)*4^(Nat.log 4 (H/(16*q))) := by dsimp [L]; rw [pow_add]; ring
    _ ≤ (16*q)*(H/(16*q)) := Nat.mul_le_mul_left _ (Nat.pow_log_le_self _ hd.ne')
    _ ≤ _ := by simpa [Nat.mul_comm] using Nat.div_mul_le_self H (16*q)
  have width : d*(q*L) ≤ n := by
    by_contra! hn
    obtain ⟨k,hk,u,he⟩ := rectangular_channel_obstruction d q L n qpos hn x T o
    have bits := inv_anti₀ (by positivity : 0<(2:ℝ)^(48*q))
      (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show 48*q ≤ b by omega))
    exact he.not_ge ((fit k (hk.trans window) u).trans (div_le_div_of_nonneg_right bits (by positivity)))
  have hquot : H/(16*(q+1)) ≤ H/(16*q) := Nat.div_le_div_left (by omega) (by positivity)
  have hDL : D ≤ L := Nat.add_le_add_left (Nat.log_mono_right hquot) _
  calc
    _ ≤ d*((2*q)*L) := Nat.mul_le_mul_left _ (Nat.mul_le_mul (by omega) hDL)
    _ = 2*(d*(q*L)) := by ring
    _ ≤ 2*n := Nat.mul_le_mul_left _ width
    _ ≤ _ := by omega

/-- The d independent copies of the scalar positive mixture use a common
diagonal update, with one copy of each stable rate for each channel. -/
theorem parallel_geometric_realization (d m : ℕ) (w r : Fin m → ℝ) :
    ∃ (x : Fin d → State (d*m)) (o : Fin d → State (d*m) →ₗ[ℝ] ℝ),
      let T : State (d*m) →ₗ[ℝ] State (d*m) :=
        LinearMap.pi fun i => r (finProdFinEquiv.symm i).2 • LinearMap.proj i
      ∀ k u v, o u ((T^k) (x v)) = if u=v then ∑ j,w j*r j^k else 0 := by
  let e : Fin d × Fin m ≃ Fin (d*m) := finProdFinEquiv
  let x (v : Fin d) (j : Fin (d*m)) : ℝ := if (e.symm j).1=v then 1 else 0
  let o (u : Fin d) : State (d*m) →ₗ[ℝ] ℝ := ∑ j : Fin m,w j • LinearMap.proj (e (u,j))
  let T : State (d*m) →ₗ[ℝ] State (d*m) := LinearMap.pi fun i => r (e.symm i).2 • LinearMap.proj i
  have hs (k : ℕ) (i : Fin (d*m)) (v) : (T^k) (x v) i=r (e.symm i).2^k*x v i := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [pow_succ' T,Module.End.mul_apply,pow_succ' (r (e.symm i).2)]
      change r (e.symm i).2*((T^k) (x v) i)=_
      rw [ih,mul_assoc]
  refine ⟨x,o,?_⟩
  change ∀ k u v, o u ((T^k) (x v))=_
  intro k u v
  simp only [o,LinearMap.sum_apply,LinearMap.smul_apply,LinearMap.proj_apply,smul_eq_mul,hs,x,Equiv.symm_apply_apply]
  by_cases h : u=v <;> simp [h]

/-- The per-time induced error is strictly attained at width O(d times the
scalar horizon-precision scale) by parallel strictly stable modes. -/
theorem channel_joint_upper (b H d : ℕ) :
    ∃ n ≤ 3000*(d*relativeScale b H), ∃ (x : Fin d → State n) (T : State n →ₗ[ℝ] State n)
      (o : Fin d → State n →ₗ[ℝ] ℝ), ∀ k ≤ H,∀ u,
      rowError x T o k u < ((2:ℝ)^b)⁻¹/((k:ℝ)+1) := by
  obtain ⟨m,hm,w,r,_,_,fit⟩ := positive_joint_relative_upper b H
  obtain ⟨x,o,ho⟩ := parallel_geometric_realization d m w r
  let T : State (d*m) →ₗ[ℝ] State (d*m) :=
    LinearMap.pi fun i => r (finProdFinEquiv.symm i).2 • LinearMap.proj i
  refine ⟨d*m,(Nat.mul_le_mul_left d hm).trans_eq (by ring),x,T,o,?_⟩
  intro k hk u
  have entry (v : Fin d) : |(if u=v then 1/((k:ℝ)+1) else 0)-o u ((T^k) (x v))| =
    if u=v then |1/((k:ℝ)+1)-∑ j,w j*r j^k| else 0 := by
    rw [show o u ((T^k) (x v)) = _ from ho k u v]
    split <;> simp_all
  simpa only [rowError,entry,Finset.sum_ite_eq,mem_univ,if_true] using fit k hk

/-- The same upper width satisfies the non-strict operator convention. -/
theorem channel_joint_upper_weak (b H d : ℕ) :
    ∃ n ≤ 3000*(d*relativeScale b H), ∃ (x : Fin d → State n) (T : State n →ₗ[ℝ] State n)
      (o : Fin d → State n →ₗ[ℝ] ℝ), ∀ k ≤ H,∀ u,
      rowError x T o k u ≤ ((2:ℝ)^b)⁻¹/((k:ℝ)+1) := by
  obtain ⟨n,h,x,T,o,fit⟩ := channel_joint_upper b H d
  exact ⟨n,h,x,T,o,fun k hk u => (fit k hk u).le⟩

end
end SequenceOptim.Numerics.MultichannelMemory
