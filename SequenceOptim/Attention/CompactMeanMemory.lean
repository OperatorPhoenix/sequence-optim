import Mathlib

/-! # Which zero prefixes can share a stable memory?

After n zeros and k ones, the required readout is k/(n+k). Geometrically
separated prefix lengths have an integer common suffix that keeps their outputs
apart. This gives a finite metric packing bound and a compact-state obstruction.
-/
namespace SequenceOptim.Attention.CompactMeanMemory
open Filter Set

/-- The difference between two future means increases through the exact integer
threshold k(k+1) ≤ ab. Equality gives two adjacent maximizing suffix lengths. -/
theorem common_suffix_increment (a b k : ℕ) (ha : 0<a) (hb : a<b) :
    ((k:ℝ)/((a:ℝ)+k) - k/((b:ℝ)+k) ≤ ((k:ℝ)+1)/(a+k+1) - ((k:ℝ)+1)/(b+k+1)) ↔
    k*(k+1) ≤ a*b := by
  have ha' : (0:ℝ)<a := by exact_mod_cast ha
  have hba : (a:ℝ)<b := by exact_mod_cast hb
  have hb' : (0:ℝ)<b := ha'.trans hba
  have pos : 0 < ((a:ℝ)+k)*((b:ℝ)+k)*((a:ℝ)+k+1)*((b:ℝ)+k+1) := by positivity
  have form :
      ((((k:ℝ)+1)/(a+k+1)-((k:ℝ)+1)/(b+k+1))-(k/((a:ℝ)+k)-k/((b:ℝ)+k))) *
        (((a:ℝ)+k)*((b:ℝ)+k)*((a:ℝ)+k+1)*((b:ℝ)+k+1)) =
        ((b:ℝ)-a)*((a:ℝ)*b-k*(k+1)) := by
    field_simp
    ring
  rw [← sub_nonneg, ← mul_nonneg_iff_of_pos_right pos, form, mul_nonneg_iff_of_pos_left (sub_pos.mpr hba),sub_nonneg]
  exact_mod_cast Iff.rfl

private theorem peak_gap (A u v : ℕ) (hu : 0<u) (hA : 0<A) (h : A*u ≤ v) :
    ((A:ℝ)-1)/(A+1) ≤ ((u*v:ℕ):ℝ)/((u^2:ℕ)+(u*v:ℕ)) - ((u*v:ℕ):ℝ)/((v^2:ℕ)+(u*v:ℕ)) := by
  have huv : 0<v := (Nat.mul_pos hA hu).trans_le h
  have u0 : (0:ℝ)<u := by exact_mod_cast hu
  have v0 : (0:ℝ)<v := by exact_mod_cast huv
  have hh : (A:ℝ)*u ≤ v := by exact_mod_cast h
  push_cast
  have h1 : (u:ℝ)*v/(u^2+u*v) = v/(u+v) := by field_simp
  have h2 : (u:ℝ)*v/(v^2+u*v) = u/(u+v) := by field_simp; ring
  rw [h1,h2, ← sub_div]
  apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
  linarith only [hh]

private theorem readout_separation {S : Type*} (A u v : ℕ) (hu : 0<u) (hA : 0<A) (h : A*u ≤ v)
    (s : ℕ → S) (f : ℕ → S → ℝ) (e : ℝ)
    (first : |f (u*v) (s (u^2))-((u*v:ℕ):ℝ)/((u^2:ℕ)+(u*v:ℕ))| ≤ e)
    (last : |f (u*v) (s (v^2))-((u*v:ℕ):ℝ)/((v^2:ℕ)+(u*v:ℕ))| ≤ e) :
    ((A:ℝ)-1)/(A+1)-2*e ≤ |f (u*v) (s (u^2))-f (u*v) (s (v^2))| := by
  linarith only [peak_gap A u v hu hA h,(abs_le.mp first).1,(abs_le.mp last).2,
    le_abs_self (f (u*v) (s (u^2))-f (u*v) (s (v^2)))]

/-- Distinct lengths at geometric-square scales force separated metric states by a
finite horizon, if all common-suffix readouts share a Lipschitz constant. -/
theorem finite_geometric_packing {S : Type*} [MetricSpace S] (A d H : ℕ)
    (ha : 2 ≤ A) (hh : 2*A^(2*d) ≤ H) (s : ℕ → S) (f : ℕ → S → ℝ) (K e : ℝ)
    (lip : ∀ k x y, |f k x-f k y| ≤ K*dist x y)
    (fit : ∀ n k : ℕ, 0<n → n+k ≤ H → |f k (s n)-(k:ℝ)/(n+k)| ≤ e) :
    ∀ i j : Fin (d+1), i ≠ j → ((A:ℝ)-1)/(A+1)-2*e ≤ K*dist (s (A^(2*i.val))) (s (A^(2*j.val))) := by
  have ia : 1 ≤ A := by omega
  have a0 : 0<A := by omega
  have sq (j : ℕ) : A^(2*j)=(A^j)^2 := by rw [Nat.mul_comm,pow_mul]
  have ordered (i j : Fin (d+1)) (hij : i<j) :
      ((A:ℝ)-1)/(A+1)-2*e ≤ K*dist (s (A^(2*i.val))) (s (A^(2*j.val))) := by
    let u := A^i.val
    let v := A^j.val
    have hu : 0<u := Nat.pow_pos a0
    have hv : 0<v := Nat.pow_pos a0
    have uv : u ≤ v := Nat.pow_le_pow_right ia hij.le
    have hau : A*u ≤ v := by
      change A*A^i.val ≤ A^j.val
      rw [←pow_succ']
      exact Nat.pow_le_pow_right ia hij
    have vd : v ≤ A^d := Nat.pow_le_pow_right ia (by omega)
    have uv2 : u*v ≤ v^2 := by simpa [pow_two] using Nat.mul_le_mul_right v uv
    have max2 : 2*v^2 ≤ H := (Nat.mul_le_mul_left 2 (Nat.pow_le_pow_left vd 2)).trans (by simpa [sq] using hh)
    have s1 : u^2+u*v ≤ H := by have := Nat.pow_le_pow_left uv 2; omega
    have s2 : v^2+u*v ≤ H := by omega
    have sep := readout_separation A u v hu a0 hau s f e (fit (u^2) (u*v) (by positivity) s1)
      (fit (v^2) (u*v) (by positivity) s2)
    simpa [sq,u,v] using sep.trans (lip (u*v) (s (u^2)) (s (v^2)))
  intro i j h
  rcases lt_or_gt_of_ne h with h|h
  · exact ordered i j h
  · rw [dist_comm]; exact ordered j i h

/-- Compactness with uniform equicontinuity of the suffix readouts rules out every
uniform error below one half, even on words consisting of zeros followed by ones. -/
theorem compact_half_floor {S : Type*} [MetricSpace S] [CompactSpace S]
    (s : ℕ → S) (f : ℕ → S → ℝ) (e : ℝ)
    (equ : ∀ ε : ℝ, 0<ε → ∃ η : ℝ, 0<η ∧ ∀ i x y, dist x y < η → |f i x-f i y| < ε)
    (fit : ∀ n k : ℕ, 0<n → |f k (s n)-(k:ℝ)/(n+k)| ≤ e) : (1/2:ℝ) ≤ e := by
  by_contra! he
  have ht : 0<1-2*e := by linarith
  obtain ⟨A,ha⟩ := exists_nat_gt (max (1:ℝ) ((1+2*e)/(1-2*e)))
  have a1 : (1:ℝ)<A := (le_max_left ..).trans_lt ha
  have ia : 1 ≤ A := by exact_mod_cast a1.le
  have a0 : 0<A := by omega
  have hg : 0 < ((A:ℝ)-1)/(A+1)-2*e := by
    have := (div_lt_iff₀ ht).mp ((le_max_right ..).trans_lt ha)
    apply sub_pos.mpr
    apply (lt_div_iff₀ (by positivity)).mpr
    linarith
  obtain ⟨η,hη,close⟩ := equ _ hg
  let x (i : ℕ) := s ((A^i)^2)
  obtain ⟨a,_,φ,hφ,hconv⟩ := isCompact_univ.tendsto_subseq (x:=x) (fun _ => Set.mem_univ _)
  obtain ⟨k,hk⟩ := Metric.tendsto_atTop.mp hconv (η/2) (by positivity)
  have hd : dist (x (φ k)) (x (φ (k+1))) < η := by
    have h0 := hk k le_rfl
    have h1 := hk (k+1) (by omega)
    change dist (x (φ k)) a < η/2 at h0
    change dist (x (φ (k+1))) a < η/2 at h1
    linarith [dist_triangle_right (x (φ k)) (x (φ (k+1))) a]
  let u := A^(φ k)
  let v := A^(φ (k+1))
  have hu : 0<u := Nat.pow_pos a0
  have hv : 0<v := Nat.pow_pos a0
  have hh : A*u ≤ v := by
    dsimp [u,v]; rw [←pow_succ']; exact Nat.pow_le_pow_right ia (hφ (Nat.lt_succ_self k))
  exact (not_lt_of_ge (readout_separation A u v hu a0 hh s f e (fit _ _ (by positivity))
    (fit _ _ (by positivity)))) (close (u*v) _ _ hd)

private abbrev UnitCoord := Set.Icc (0:ℝ) 1
private abbrev Square := UnitCoord × UnitCoord

private def start : Square := (⟨0,by norm_num⟩,⟨1,by norm_num⟩)
private def bit (b : Bool) : ℝ := if b then 1 else 0
private noncomputable def update (b : Bool) (s : Square) : Square :=
  (⟨(1-(s.2:ℝ))*(s.1:ℝ)+(s.2:ℝ)*bit b,by
    have hb : 0 ≤ bit b ∧ bit b ≤ 1 := by cases b <;> norm_num [bit]
    constructor
    · exact add_nonneg (mul_nonneg (sub_nonneg.mpr s.2.property.2) s.1.property.1) (mul_nonneg s.2.property.1 hb.1)
    · have h0 := mul_le_mul_of_nonneg_left s.1.property.2 (sub_nonneg.mpr s.2.property.2)
      have h1 := mul_le_mul_of_nonneg_left hb.2 s.2.property.1
      linarith⟩,
   ⟨(s.2:ℝ)/(1+s.2),by
     have h : 0 < 1+(s.2:ℝ) := by linarith [s.2.property.1]
     exact ⟨div_nonneg s.2.property.1 h.le,(div_le_iff₀ h).mpr (by linarith)⟩⟩)

private theorem cont_update (b : Bool) : Continuous (update b) := by
  have den (s : Square) : 1+(s.2:ℝ) ≠ 0 := ne_of_gt (by linarith [s.2.property.1])
  unfold update
  fun_prop (disch := first | exact den _ | exact den | positivity)

private noncomputable def run (w : List Bool) := w.foldl (fun s b => update b s) start

private theorem invariants (w : List Bool) :
    ((run w).1:ℝ)*w.length=w.count true ∧ ((run w).2:ℝ)*((w.length:ℝ)+1)=1 := by
  induction w using List.reverseRecOn with
  | nil => norm_num [run,start]
  | append_singleton w b ih =>
    obtain ⟨hm,ht⟩ := ih
    let m : ℝ := (run w).1
    let t : ℝ := (run w).2
    have tp : 0 < 1+t := by dsimp [t]; linarith [(run w).2.property.1]
    have f : run (w++[b])=update b (run w) := by simp [run,List.foldl_append]
    rw [f]
    simp only [List.length_append,List.length_singleton,Nat.cast_add,Nat.cast_one,List.count_append]
    change m*(w.length:ℝ)=(w.count true:ℝ) at hm
    change t*((w.length:ℝ)+1)=1 at ht
    constructor
    · change ((1-t)*m+t*bit b)*((w.length:ℝ)+1) = (w.count true:ℝ)+([b].count true:ℝ)
      have hmt := congrArg (fun z : ℝ => m*z) ht
      cases b <;> simp [bit] <;> nlinarith only [hm,ht,hmt]
    · change t/(1+t)*((w.length:ℝ)+1+1)=1
      rw [div_mul_eq_mul_div,div_eq_iff tp.ne']
      linarith only [ht]

/-- Continuous symbol updates on a compact square can compute every binary mean.
The reciprocal coordinate is persistent and supplies the next averaging weight. -/
theorem continuous_square_realization :
    ∃ (initial : Set.Icc (0:ℝ) 1 × Set.Icc (0:ℝ) 1)
      (step : Bool → (Set.Icc (0:ℝ) 1 × Set.Icc (0:ℝ) 1) → (Set.Icc (0:ℝ) 1 × Set.Icc (0:ℝ) 1)),
      (∀ b, Continuous (step b)) ∧ ∀ w : List Bool,
      ((w.foldl (fun s b => step b s) initial).1:ℝ) = (w.count true:ℝ)/(w.length:ℝ) := by
  refine ⟨start,update,cont_update,fun w => ?_⟩
  by_cases hw : w=[]
  · subst w; norm_num [start]
  · have hpos : 0 < w.length := List.length_pos_iff.mpr hw
    exact (eq_div_iff (show (w.length:ℝ) ≠ 0 by exact_mod_cast hpos.ne')).mpr (invariants w).1

end SequenceOptim.Attention.CompactMeanMemory
