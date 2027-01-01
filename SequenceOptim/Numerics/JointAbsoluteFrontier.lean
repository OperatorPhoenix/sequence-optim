import SequenceOptim.Numerics.JointHorizonQuadrature
import SequenceOptim.Numerics.SparseCauchyMemory
import Mathlib.Analysis.Convex.Caratheodory
import Mathlib.LinearAlgebra.AffineSpace.FiniteDimensional

/-!
# Finite-horizon absolute precision for the reciprocal trace

Restricting the positive Cauchy inverse formula to a subset of its nodes only decreases
each surviving absolute inverse entry. Rectangular subsets decouple the horizon and
the number of sampled offsets per scale.
-/

namespace SequenceOptim.Numerics.JointAbsoluteFrontier

open Finset SparseCauchyMemory SparseCauchyNodes
open SequenceOptim.Attention.UniformAttentionHankel
open scoped BigOperators Matrix
noncomputable section

variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [DecidableEq κ]

private theorem ratio_restrict {a : κ → ℝ} (ha : ∀ i, 0 < a i) (hinj : Function.Injective a)
    (f : ι ↪ κ) (i : ι) : ratioProduct (a ∘ f) i ≤ ratioProduct a (f i) := by
  let R (j : κ) := (a (f i)+a j)/|a (f i)-a j|
  have hsub : (univ.erase i).map f ⊆ univ.erase (f i) := by
    intro j hj
    obtain ⟨k,hk,rfl⟩ := mem_map.mp hj
    exact mem_erase.mpr ⟨f.injective.ne (mem_erase.mp hk).1, mem_univ _⟩
  calc
    _ = ∏ j ∈ (univ.erase i).map f, R j := (prod_map (univ.erase i) f R).symm
    _ ≤ ∏ j ∈ univ.erase (f i), R j := by
      apply prod_le_prod_of_subset_of_one_le hsub
      · exact fun j _ => div_nonneg (add_pos (ha _) (ha j)).le (abs_nonneg _)
      · intro j hj _
        apply (one_le_div (abs_pos.mpr (sub_ne_zero.mpr (hinj.ne (mem_erase.mp hj).1.symm)))).mpr
        exact abs_le.mpr ⟨by linarith [ha (f i)],by linarith [ha j]⟩
    _ = _ := rfl

omit [DecidableEq ι] [DecidableEq κ] in
private theorem sum_embedding_le (f : ι ↪ κ) (g : κ → ℝ) (h : ∀ i, 0 ≤ g i) :
    ∑ i, g (f i) ≤ ∑ j, g j := by
  calc
    _ = ∑ j ∈ univ.map f, g j := (sum_map _ _ _).symm
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) (fun j _ _ => h j)

private theorem ratio_nonneg {a : ι → ℝ} (ha : ∀ i, 0 < a i) (i : ι) : 0 ≤ ratioProduct a i :=
  prod_nonneg fun j _ => div_nonneg (add_pos (ha _) (ha j)).le (abs_nonneg _)

/-- Removing any subset of positive distinct nodes decreases the total absolute
inverse mass of the symmetric Cauchy matrix. -/
theorem cauchy_inverse_mass_restriction {a : κ → ℝ} (ha : ∀ i, 0 < a i)
    (hinj : Function.Injective a) (f : ι ↪ κ) :
    (∑ i, ∑ j, |(cauchy (a ∘ f))⁻¹ i j|) ≤ ∑ u, ∑ v, |(cauchy a)⁻¹ u v| := by
  have entry (i j : ι) : |(cauchy (a ∘ f))⁻¹ i j| ≤ |(cauchy a)⁻¹ (f i) (f j)| := by
    rw [cauchy_inverse_abs (a := a ∘ f) (fun i => ha (f i)) (hinj.comp f.injective) i j,
      cauchy_inverse_abs ha hinj]
    simp only [Function.comp_apply]
    have hcoef : 0 ≤ 4*a (f i)*a (f j)/(a (f i)+a (f j)) := div_nonneg (mul_nonneg (mul_nonneg (by norm_num) (ha _).le) (ha _).le) (add_pos (ha _) (ha _)).le
    exact mul_le_mul (mul_le_mul_of_nonneg_left (ratio_restrict ha hinj f i)
      hcoef) (ratio_restrict ha hinj f j) (ratio_nonneg (a := a ∘ f) (fun i => ha (f i)) _)
      (mul_nonneg hcoef (ratio_nonneg ha _))
  calc
    _ ≤ ∑ i, ∑ j, |(cauchy a)⁻¹ (f i) (f j)| :=
      sum_le_sum fun i _ => sum_le_sum fun j _ => entry i j
    _ ≤ ∑ i, ∑ j, |(cauchy a)⁻¹ (f i) j| :=
      sum_le_sum fun i _ => sum_embedding_le f _ (fun _ => abs_nonneg _)
    _ ≤ _ := sum_embedding_le f _ (fun _ => sum_nonneg fun _ _ => abs_nonneg _)

/-- A q-by-L subset of the integer Cauchy grid supplies qL independent
samples inside a horizon determined by L, for every real stationary machine. -/
theorem rectangular_sparse_lower (q L n : ℕ) (hq : 0 < q) (hs : L ≤ q) (hn : n < q*L)
    (x : Fin n → ℝ) (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ)
    (β : ℝ) : ∃ k ≤ (4*q)*4^L, ((2:ℝ)^(48*q))⁻¹ ≤ |needleOutput β k-o ((T^k) x)| := by
  let f : Fin L × Fin q ↪ Fin q × Fin q := (Fin.castLEEmb hs).prodMap (.refl _)
  let a := node q ∘ f
  have ha (i) : 0 < a i := node_pos q hq (f i)
  have hinj : Function.Injective a := (node_injective q hq).comp f.injective
  have hu (i : Fin L × Fin q) : a i ≤ 4^L*(2*q) := by
    change 4^i.1.val*(q+i.2.val) ≤ _
    exact Nat.mul_le_mul (Nat.pow_le_pow_right (by decide) i.1.isLt.le) (by have := i.2.isLt; omega)
  have hm : (∑ i, ∑ j, |(cauchy (fun i => (a i:ℝ)))⁻¹ i j|) ≤ (2:ℝ)^(48*q) :=
    (cauchy_inverse_mass_restriction (a := fun i => (node q i:ℝ))
      (fun i => Nat.cast_pos.mpr (node_pos q hq i))
      (fun _ _ h => node_injective q hq (Nat.cast_inj.mp h)) f).trans (sparse_grid_inverse_budget q hq)
  let E (k : ℕ) := |needleOutput β k-o ((T^k) x)|
  let W := (4*q)*4^L
  obtain ⟨k,hk,hmax⟩ := (range (W+1)).exists_max_image E ⟨0,mem_range.mpr (by omega)⟩
  refine ⟨k,Nat.lt_succ_iff.mp (mem_range.mp hk),?_⟩
  by_contra! h
  have hfit (i j) : E (a j+(a i-1)) ≤ E k := by
    apply hmax _ (mem_range.mpr ?_)
    have hw : W = 4^L*(2*q)+4^L*(2*q) := by dsimp [W]; ring
    have := hu i
    have := hu j
    omega
  have hp : 0 < (2:ℝ)^(48*q) := by positivity
  have hb := (mul_le_mul_of_nonneg_left hm (show 0 ≤ E k from abs_nonneg _)).trans_lt
    ((mul_lt_mul_of_pos_right h hp).trans_eq (inv_mul_cancel₀ hp.ne'))
  have hw := width_of_integer_cauchy_samples a ha hinj x T o β (E k) (abs_nonneg _) hb hfit
  exact hn.not_ge (by simpa [Nat.mul_comm] using hw)

/-- The number of integer offsets per scale allowed by the accuracy and horizon. -/
def rows (b H : ℕ) := min (b/48) (H/16)

/-- The number of retained scales after meeting the horizon and precision budgets. -/
def scales (b H : ℕ) := min (rows b H) (1+Nat.log 4 (H/(16*rows b H)))

/-- State width on a finite horizon at strict absolute precision 2⁻ᵇ. -/
def FitsAbsolute (b H n : ℕ) : Prop :=
  ∃ (x : Fin n → ℝ) (T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ)) (o : (Fin n → ℝ) →ₗ[ℝ] ℝ),
    ∀ k ≤ H, |1/((k:ℝ)+1)-o ((T^k) x)| < ((2:ℝ)^b)⁻¹

/-- Inverting the rectangular witness gives a lower bound for every accuracy and horizon. -/
theorem finite_absolute_frontier_lower (b H n : ℕ) (hfit : FitsAbsolute b H n) :
    rows b H * scales b H ≤ n := by
  let q := rows b H
  let L := scales b H
  change q*L ≤ n
  by_contra! hn
  have hq : 0 < q := by by_contra! h; have := Nat.le_zero.mp h; simp [this] at hn
  have hqb : q ≤ b/48 := min_le_left _ _
  have hqh : q ≤ H/16 := min_le_right _ _
  have hH : 16*q ≤ H := by omega
  have hd : 0 < H/(16*q) := Nat.div_pos hH (by positivity)
  have hLq : L ≤ q := min_le_left _ _
  have hLD : L ≤ 1+Nat.log 4 (H/(16*q)) := min_le_right _ _
  have hw : (4*q)*4^L ≤ H := calc
    _ ≤ (4*q)*4^(1+Nat.log 4 (H/(16*q))) :=
      Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) hLD)
    _ = (16*q)*4^(Nat.log 4 (H/(16*q))) := by rw [pow_add]; ring
    _ ≤ (16*q)*(H/(16*q)) := Nat.mul_le_mul_left _ (Nat.pow_log_le_self _ hd.ne')
    _ ≤ H := by simpa [Nat.mul_comm] using Nat.div_mul_le_self H (16*q)
  obtain ⟨x,T,o,h⟩ := hfit
  obtain ⟨k,hk,he⟩ := rectangular_sparse_lower q L n hq hLq hn x T o 0
  rw [needleOutput_eq] at he
  have hb := pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 2) (show 48*q ≤ b by omega)
  exact (h k (hk.trans hw)).not_ge ((inv_anti₀ (by positivity) hb).trans he)

private theorem exact_prefix_fit (b H : ℕ) : FitsAbsolute b H ((H+2)/2) := by
  obtain ⟨x,T,o,h⟩ := (least_width (H+1) (by omega) 0).1
  refine ⟨x,T,o,fun k hk => ?_⟩
  have he := h k (by omega)
  rw [needleOutput_eq] at he
  rw [he,sub_self,abs_zero]
  positivity

private theorem exists_fit (b H : ℕ) : ∃ n, FitsAbsolute b H n := ⟨_,exact_prefix_fit b H⟩

/-- Least real stationary width for this finite absolute-error specification. -/
def minimumWidth (b H : ℕ) : ℕ := by
  classical
  exact Nat.find (exists_fit b H)

theorem minimum_width_is_least (b H : ℕ) : IsLeast {n | FitsAbsolute b H n} (minimumWidth b H) := by
  classical
  exact ⟨Nat.find_spec _,fun _ => Nat.find_min' _⟩

/-- The constant-factor comparison scale, defined including zero precision and horizon. -/
def frontierScale (b H : ℕ) := (rows b H+1)*(scales b H+1)

private theorem positive_width (b H n : ℕ) (hf : FitsAbsolute b H n) : 0 < n := by
  by_contra! h
  have hz : n=0 := by omega
  subst n
  obtain ⟨x,T,o,fit⟩ := hf
  have hx : x=0 := Subsingleton.elim _ _
  have h := fit 0 (Nat.zero_le _)
  rw [hx,pow_zero,Module.End.one_apply,map_zero] at h
  norm_num at h
  have hp := one_le_pow₀ (by norm_num : (1:ℝ) ≤ 2) (n := b)
  exact h.not_ge (inv_le_one_of_one_le₀ hp)

theorem frontier_scale_lower (b H n : ℕ) (hf : FitsAbsolute b H n) :
    frontierScale b H ≤ 4*n := by
  let q := rows b H
  let L := scales b H
  have hl : q*L ≤ n := finite_absolute_frontier_lower b H n hf
  have hLq : L ≤ q := min_le_left _ _
  have hpos := positive_width b H n hf
  change (q+1)*(L+1) ≤ 4*n
  by_cases hq : q=0
  · have : L=0 := by omega
    simp [hq,this]
    omega
  · have hL : 1 ≤ L := le_min (by omega) (by omega)
    calc
      _ ≤ (2*q)*(2*L) := Nat.mul_le_mul (by omega) (by omega)
      _ = 4*(q*L) := by ring
      _ ≤ _ := Nat.mul_le_mul_left _ hl

private theorem modes_fit {b H n : ℕ} (w r : Fin n → ℝ)
    (h : ∀ k ≤ H, |1/((k:ℝ)+1)-∑ i,w i*r i^k| < ((2:ℝ)^b)⁻¹) : FitsAbsolute b H n := by
  let T : (Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) := LinearMap.pi fun i => r i • LinearMap.proj i
  let o : (Fin n → ℝ) →ₗ[ℝ] ℝ := ∑ i,w i • LinearMap.proj i
  let x : Fin n → ℝ := fun _ => 1
  have hs (k : ℕ) (i : Fin n) : (T^k) x i = r i^k := by
    induction k with
    | zero => simp [x]
    | succ k ih =>
      rw [pow_succ' T,Module.End.mul_apply,pow_succ' (r i)]
      change r i*((T^k) x i) = _
      rw [ih]
  refine ⟨x,T,o,fun k hk => ?_⟩
  simpa only [o,LinearMap.sum_apply,LinearMap.smul_apply,LinearMap.proj_apply,smul_eq_mul,hs] using h k hk

private theorem frontier_upper_from_panel_bound (b H : ℕ) (P : ℕ → Prop)
    (exactPrefix : ∃ n ≤ H+1, P n) (global : P ((2*b+3)*(b+2)+1))
    (panel : ∀ J : ℕ, H ≤ (b+1)*2^J → P ((J+1)*(2*b+5))) :
    ∃ n ≤ 5000*frontierScale b H, P n := by
  let q := rows b H
  let L := scales b H
  change ∃ n ≤ 5000*((q+1)*(L+1)), P n
  have hqH : q ≤ H/16 := min_le_right _ _
  have hqb : q ≤ b/48 := min_le_left _ _

  by_cases short : q=H/16
  · obtain ⟨n,hn,hfit⟩ := exactPrefix
    refine ⟨n,hn.trans ?_,hfit⟩
    have h : H+1 ≤ 16*(q+1) := by omega
    exact h.trans (by nlinarith [Nat.zero_le ((q+1)*L)])
  have qeq : q=b/48 := by
    dsimp [q,rows] at short ⊢
    omega
  by_cases sat : L=q
  · rw [sat]
    refine ⟨_,?_,global⟩
    have h1 : 2*b+3 ≤ 97*(q+1) := by omega
    have h2 : b+2 ≤ 49*(q+1) := by omega
    have hp := Nat.mul_le_mul h1 h2
    nlinarith [Nat.zero_le (q*q)]
  have qpos : 0 < q := by
    have := (min_le_left (rows b H) (1+Nat.log 4 (H/(16*rows b H))))
    change L ≤ q at this
    omega
  have leq : L=1+Nat.log 4 (H/(16*q)) := by
    change min q (1+Nat.log 4 (H/(16*q))) ≠ q at sat
    change min q (1+Nat.log 4 (H/(16*q))) = _
    omega
  have hpow : H/(16*q)<4^L := by
    rw [leq,Nat.add_comm]
    exact Nat.lt_pow_succ_log_self (by decide) _
  have hH : H ≤ (b+1)*2^(2*L) := by
    have h := (Nat.div_lt_iff_lt_mul (by positivity : 0<16*q)).mp hpow
    calc
      H ≤ 4^L*(16*q) := h.le
      _ ≤ 4^L*(b+1) := Nat.mul_le_mul_left _ (by omega)
      _ = _ := by rw [pow_mul]; ring
  refine ⟨_,?_,panel (2*L) hH⟩
  have ht : 2*b+5 ≤ 99*(q+1) := by omega
  have h := Nat.mul_le_mul (show 2*L+1 ≤ 2*(L+1) by omega) ht
  nlinarith [Nat.zero_le (q*L)]

/-- Carathéodory compression on the nonconstant moment coordinates. At most H+1
original rates preserve all moments from zero to H, with positive normalized weights. -/
theorem compress_positive_moments (H n : ℕ) (w r : Fin n → ℝ)
    (hp : ∀ i, 0 < w i) (hw : (∑ i,w i)=1) :
    ∃ m ≤ H+1, ∃ (f : Fin m → Fin n) (v : Fin m → ℝ), (∀ i, 0 < v i) ∧
      (∑ i,v i)=1 ∧ ∀ k ≤ H, (∑ i,v i*r (f i)^k)=∑ i,w i*r i^k := by
  classical
  let A (i : Fin n) (j : Fin H) : ℝ := r i^(j.val+1)
  let y := ∑ i,w i • A i
  have hy : y ∈ convexHull ℝ (Set.range A) :=
    mem_convexHull_of_exists_fintype w A (fun i => (hp i).le) hw (fun i => ⟨i,rfl⟩) rfl
  obtain ⟨τ,inst,z,v,hz,hi,hv,hn,he⟩ := eq_pos_convex_span_of_mem_convexHull hy
  letI : Fintype τ := inst
  have pick (i : τ) : ∃ j, A j = z i := hz ⟨i,rfl⟩
  choose f hf using pick
  let e := (Fintype.equivFin τ).symm
  have hcard := hi.card_le_finrank_succ.trans
    (Nat.add_le_add_right (vectorSpan ℝ (Set.range z)).finrank_le 1)
  refine ⟨Fintype.card τ,by simpa using hcard,f ∘ e,v ∘ e,fun i => hv _,?_,?_⟩
  · exact (e.sum_comp v).trans hn
  · intro k hk
    cases k with
    | zero => simp [e.sum_comp,hw,hn]
    | succ k =>
      let j : Fin H := ⟨k,by omega⟩
      have coord := congrFun he j
      simp only [y,Finset.sum_apply,Pi.smul_apply,smul_eq_mul] at coord
      calc
        _ = ∑ i,v i*r (f i)^(k+1) := e.sum_comp (fun i => v i*r (f i)^(k+1))
        _ = ∑ i,v i*z i j := Finset.sum_congr rfl fun i _ =>
          congrArg (v i * ·) (congrFun (hf i) j)
        _ = _ := coord

/-- Existence of positive normalized decays meeting all requested finite moments. -/
def PositiveFit (b H n : ℕ) : Prop :=
  ∃ w r : Fin n → ℝ, (∀ i, 0 < w i ∧ 0 < r i ∧ r i < 1) ∧ (∑ i,w i)=1 ∧
      ∀ k ≤ H, |1/((k:ℝ)+1)-∑ i,w i*r i^k| < ((2:ℝ)^b)⁻¹

private theorem global_positive_fit (b H : ℕ) : PositiveFit b H ((2*b+3)*(b+2)+1) := by
  have eqn : (2*(b+1)+1)*((b+1)+1)+1=(2*b+3)*(b+2)+1 := by ring
  rw [← eqn]
  obtain ⟨w,r,hp,hw,he⟩ := RootExponentialMemory.positive_modes_root_exponential (b+1)
  refine ⟨w,r,hp,hw,fun k _ => (he k).trans_lt ?_⟩
  have hp' : (0:ℝ)<(1/2:ℝ)^b := by positivity
  calc
    2*(2/3:ℝ)^(2*(b+1)+1) = (16/27)*(4/9:ℝ)^b := by
      rw [pow_succ,pow_mul,pow_succ]
      norm_num
      ring
    _ ≤ (16/27)*(1/2:ℝ)^b := mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by norm_num) (by norm_num) b) (by norm_num)
    _ < (1/2:ℝ)^b := by linarith
    _ = ((2:ℝ)^b)⁻¹ := by simp

private theorem short_positive_fit (b H : ℕ) : ∃ n ≤ H+1, PositiveFit b H n := by
  obtain ⟨w,r,hp,hw,he⟩ := global_positive_fit b H
  obtain ⟨n,hn,f,v,hv,hv1,hm⟩ := compress_positive_moments H _ w r (fun i => (hp i).1) hw
  exact ⟨n,hn,v,r ∘ f,fun i => ⟨hv i,(hp _).2⟩,hv1,fun k hk => by
    simpa only [Function.comp_apply,hm k hk] using he k hk⟩

/-- A positive stable realization reaches the same joint scale at every finite
horizon, including when exact interpolation would cost more than a long-horizon fit. -/
theorem positive_joint_frontier (b H : ℕ) :
    ∃ n ≤ 5000*frontierScale b H, PositiveFit b H n :=
  frontier_upper_from_panel_bound b H _ (short_positive_fit b H) (global_positive_fit b H)
    (fun J h => JointHorizonQuadrature.joint_horizon_precision_upper b J H h)

/-- One constant-factor pair controls the minimum stationary width for the full
joint range of dyadic absolute accuracies and finite integer horizons. -/
theorem joint_absolute_width (b H : ℕ) :
    frontierScale b H ≤ 4*minimumWidth b H ∧ minimumWidth b H ≤ 5000*frontierScale b H := by
  have hl := minimum_width_is_least b H
  obtain ⟨n,hn,w,r,_,_,h⟩ := positive_joint_frontier b H
  exact ⟨frontier_scale_lower b H _ hl.1,(hl.2 (modes_fit w r h)).trans hn⟩

end
end SequenceOptim.Numerics.JointAbsoluteFrontier
