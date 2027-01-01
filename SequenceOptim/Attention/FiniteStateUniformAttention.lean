import SequenceOptim.Attention.UniformAttentionHankel

/-! # Finite-state uniform attention on adversarial binary streams

A finite cardinal state space has different approximation limits on all binary words
and on the single-needle unary slice. Transitions and readouts are independent of time.
-/
namespace SequenceOptim.Attention.FiniteStateUniformAttention
open scoped BigOperators
noncomputable section

variable {S : Type*} [Fintype S]

/-- The scalar attention output on binary values with equal logits. -/
def mean (w : List Bool) : ℝ := (w.count true : ℝ)/w.length

def block (i t : ℕ) : List Bool := List.replicate i false ++ List.replicate t true

private theorem block_mean (i t : ℕ) : mean (block i t) = (t:ℝ)/(i+t) := by
  simp [block,mean,List.count_replicate]

private theorem block_nonempty (i t : ℕ) (ht : 0 < t) : block i t ≠ [] := by
  intro h
  have hl := congrArg List.length h
  simp [block] at hl
  omega

omit [Fintype S] in
private theorem fold_zeros (step : S → Bool → S) (s : S) (i : ℕ) :
    (List.replicate i false).foldl step s = (fun x => step x false)^[i] s := by
  induction i generalizing s with
  | zero => rfl
  | succ i ih => simpa [List.replicate_succ,Function.iterate_succ_apply] using ih (step s false)

/-- On the unary orbit a nonempty loop begins before the S-th transition. -/
private theorem cycle (f : S → S) (s : S) :
    ∃ i d : ℕ, 0 < d ∧ i+d ≤ Fintype.card S ∧ ∀ k : ℕ, f^[i+k*d] s = f^[i] s := by
  obtain ⟨a,b,hab,he⟩ := Fintype.exists_ne_map_eq_of_card_lt
    (fun i : Fin (Fintype.card S + 1) => f^[i.val] s) (by simp)
  have ordered : ∃ i j : Fin (Fintype.card S+1), i < j ∧ f^[i.val] s = f^[j.val] s := by
    rcases lt_or_gt_of_ne hab with h | h
    · exact ⟨a,b,h,he⟩
    · exact ⟨b,a,h,he.symm⟩
  obtain ⟨i,j,hij,heq⟩ := ordered
  let d := j.val-i.val
  have hgap : i.val+d = j.val := by dsimp [d]; omega
  have hloop : f^[d] (f^[i.val] s) = f^[i.val] s := by
    rw [← Function.iterate_add_apply, Nat.add_comm,hgap,←heq]
  refine ⟨i.val,d,by dsimp [d]; omega,by omega,fun k => ?_⟩
  induction k with
  | zero => simp
  | succ k ih =>
    rw [show i.val+(k+1)*d = d+(i.val+k*d) by ring,Function.iterate_add_apply,ih,hloop]

/-- At horizon S(L²+L+2), S states force this explicit additive error. -/
theorem finite_horizon_floor (step : S → Bool → S) (s₀ : S) (readout : S → ℝ)
    (L : ℕ) (hL : 1 ≤ L) {δ : ℝ}
    (good : ∀ w : List Bool, w ≠ [] → w.length ≤ Fintype.card S * (L^2+L+2) →
      |readout (w.foldl step s₀) - mean w| ≤ δ) :
    ((L:ℝ)-1)/(2*(L+1)) ≤ δ := by
  let m := Fintype.card S
  letI : Nonempty S := ⟨s₀⟩
  have hm : 0 < m := Fintype.card_pos
  let f := fun x => step x false
  obtain ⟨i,d,hd,hsmall,rep⟩ := cycle f s₀
  change i+d ≤ m at hsmall
  let target := L^2*m
  let k := target/d+1
  let N := i+k*d
  let T := L*m
  have hround : target < k*d := by
    dsimp [k]; rw [Nat.mul_comm]; exact Nat.lt_mul_div_succ _ hd
  have hupper : k*d ≤ target+d := by dsimp [k]; rw [Nat.add_mul,one_mul]; exact Nat.add_le_add_right (Nat.div_mul_le_self _ _) _
  have ht : 0 < T := Nat.mul_pos (by omega) hm
  have horizon : N+T ≤ m*(L^2+L+2) := by
    dsimp [N,T]
    calc i+k*d+L*m ≤ i+(target+d)+L*m := by omega
         _ ≤ m*(L^2+L+2) := by dsimp [target]; nlinarith
  have ihor : i+T ≤ m*(L^2+L+2) := by dsimp [N] at horizon; omega
  have hit : (block i T).foldl step s₀ = (block N T).foldl step s₀ := by
    simp only [block,List.foldl_append,fold_zeros]
    rw [show (fun x => step x false)^[N] s₀ = (fun x => step x false)^[i] s₀ from rep k]
  have small := good _ (block_nonempty i T ht) (by simpa [block,m] using ihor)
  have large := good _ (block_nonempty N T ht) (by simpa [block,m] using horizon)
  rw [hit,block_mean] at small
  rw [block_mean] at large
  have htR : (0:ℝ)<T := by exact_mod_cast ht
  have realL : (1:ℝ)≤L := by exact_mod_cast hL
  have hl : (L:ℝ)*i ≤ T := by exact_mod_cast (Nat.mul_le_mul_left L (show i ≤ m by omega))
  have hn : (T:ℝ)*L ≤ N := by
    exact_mod_cast (show T*L ≤ N by dsimp [T,N,target] at *; nlinarith)
  have high : (L:ℝ)/(L+1) ≤ T/((i:ℝ)+T) := (div_le_div_iff₀ (by positivity) (by positivity)).mpr (by linarith)
  have low : (T:ℝ)/((N:ℝ)+T) ≤ 1/(L+1) := (div_le_div_iff₀ (by positivity) (by positivity)).mpr (by linarith)
  have hsep : (L:ℝ)/(L+1) - 1/(L+1) ≤ 2*δ := by linarith [(abs_le.mp small).1,(abs_le.mp large).2]
  rw [← sub_div] at hsep
  calc ((L:ℝ)-1)/(2*(L+1)) = ((L:ℝ)-1)/(L+1)/2 := by rw [div_div,mul_comm (2:ℝ)]
       _ ≤ δ := by linarith

private theorem half_of_bounds {δ : ℝ} (h : ∀ L : ℕ, 1 ≤ L → ((L:ℝ)-1)/(2*(L+1)) ≤ δ) :
    1/2 ≤ δ := by
  by_contra! bad
  have hpos : 0 < 1-2*δ := by linarith
  obtain ⟨l,hl⟩ := exists_nat_gt ((1+2*δ)/(1-2*δ))
  have hl' : (1+2*δ) < ((l+1:ℕ):ℝ)*(1-2*δ) := (div_lt_iff₀ hpos).mp (by push_cast; linarith)
  have hb := (div_le_iff₀ (by positivity : (0:ℝ)<2*(((l+1:ℕ):ℝ)+1))).mp (h (l+1) (by omega))
  linarith

theorem deterministic_half_floor (step : S → Bool → S) (s₀ : S) (r : S → ℝ) {δ : ℝ}
    (good : ∀ w : List Bool, w ≠ [] → |r (w.foldl step s₀) - mean w| ≤ δ) : 1/2 ≤ δ :=
  half_of_bounds fun L hL => finite_horizon_floor step s₀ r L hL (fun w hw _ => good w hw)

/-- The constant half output attains the all-word bound, even on a one-state machine. -/
theorem constant_half (w : List Bool) : |1/2 - mean w| ≤ (1/2:ℝ) := by
  have hnon : 0 ≤ mean w := by dsimp [mean]; positivity
  have hle : mean w ≤ 1 := by
    by_cases hw : w.length = 0
    · simp [mean,hw]
    · apply (div_le_one (by exact_mod_cast Nat.pos_of_ne_zero hw)).mpr
      exact_mod_cast (List.count_le_length (a := true) (l := w))
  exact abs_le.mpr ⟨by linarith,by linarith⟩


/-- On the unary slice after the initial one, even arbitrary deterministic transitions
and real outputs have error at least the midpoint of the strongest unavoidable tail. -/
theorem needle_floor (z : S → S) (s₀ : S) (r : S → ℝ) {ε : ℝ}
    (good : ∀ k : ℕ, |r (z^[k] s₀) - 1/((k:ℝ)+1)| ≤ ε) :
    1/(2*(Fintype.card S:ℝ)) ≤ ε := by
  obtain ⟨i,d,hd,hsmall,hrepeat⟩ := cycle z s₀
  have hread : r (z^[i] s₀) ≤ ε := by
    by_contra! h
    let v := r (z^[i] s₀)-ε
    have hv : 0 < v := by dsimp [v]; linarith
    obtain ⟨k,hk⟩ := exists_nat_gt (1/v)
    have hk' : 1 < (k:ℝ)*v := (div_lt_iff₀ hv).mp hk
    have hbig : (k:ℝ) ≤ ((i+k*d:ℕ):ℝ)+1 := by
      exact_mod_cast (show k ≤ i+k*d+1 by have := Nat.mul_le_mul_left k (show 1 ≤ d by omega); simpa using (by omega : k ≤ i+k*d+1))
    have hlt : 1/(((i+k*d:ℕ):ℝ)+1) < v := (div_lt_iff₀ (by positivity)).mpr
      (by nlinarith [mul_le_mul_of_nonneg_right hbig hv.le])
    have hh := (abs_le.mp (good (i+k*d))).2
    rw [hrepeat k] at hh
    dsimp [v] at hlt
    linarith
  have hi : (i:ℝ)+1 ≤ (Fintype.card S:ℝ) := by exact_mod_cast (show i+1 ≤ Fintype.card S by omega)
  have hrec := one_div_le_one_div_of_le (by positivity : (0:ℝ) < (i:ℝ)+1) hi
  have hh := (abs_le.mp (good i)).1
  calc 1/(2*(Fintype.card S:ℝ)) = (1/(Fintype.card S:ℝ))/2 := by rw [div_div,mul_comm (2:ℝ)]
       _ ≤ ε := by linarith

/-- The saturating counter uses exactly m+1 possible states, starting after the needle. -/
def saturate (m : ℕ) (i : Fin (m+1)) : Fin (m+1) :=
  ⟨min (i.val+1) m, by omega⟩

def needleReadout (m : ℕ) (i : Fin (m+1)) : ℝ :=
  if i.val=m then 1/(2*((m:ℝ)+1)) else 1/((i.val:ℝ)+1)

theorem saturating_needle (m k : ℕ) :
    |needleReadout m ((saturate m)^[k] 0) - 1/((k:ℝ)+1)| ≤ 1/(2*((m:ℝ)+1)) := by
  have hval (j : ℕ) : (((saturate m)^[j] 0).val) = min j m := by
    induction j with
    | zero => simp
    | succ j ih => rw [Function.iterate_succ_apply']; change min (_+1) m = _; rw [ih]; omega
  rw [needleReadout,hval]
  by_cases hk : k < m
  · rw [min_eq_left hk.le,if_neg hk.ne,sub_self,abs_zero]
    positivity
  · have hmk : m ≤ k := by omega
    rw [min_eq_right hmk,if_pos rfl]
    have hpos : (0:ℝ) < m+1 := by positivity
    have hlt : (m:ℝ)+1 ≤ (k:ℝ)+1 := by exact_mod_cast Nat.succ_le_succ hmk
    have he := one_div_le_one_div_of_le hpos hlt
    have hid : 1/(2*((m:ℝ)+1)) = (1/((m:ℝ)+1))/2 := by rw [div_div,mul_comm (2:ℝ)]
    rw [hid]
    exact abs_le.mpr ⟨by linarith,by have := (show (0:ℝ) ≤ 1/(k+1) by positivity); linarith⟩

open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open SequenceOptim.Foundations.TropicalUniformBallConvergence

/-- Equal-logit attention applied to the actual values of every token. -/
def uniformRead (β : ℝ) (w : List Bool) : ℝ :=
  ∑ i : Fin w.length, softmax β (fun _ => 0) i * (if w[i.val] then 1 else 0)

theorem uniformRead_eq_mean (β : ℝ) (w : List Bool) : uniformRead β w = mean w := by
  have count (v : List Bool) : (∑ i : Fin v.length, (if v[i.val] then 1 else 0 : ℝ)) = v.count true := by
    induction v with
    | nil => simp
    | cons a v ih =>
      simp only [List.length_cons]
      rw [Fin.sum_univ_succ]
      cases a
      · simp; exact ih
      · simp; exact (congrArg (1 + ·) ih).trans (add_comm _ _)
  simp only [uniformRead,softmax,mul_zero,Real.exp_zero,Finset.sum_const,Finset.card_univ,Fintype.card_fin,
    nsmul_eq_mul,mul_one,← Finset.mul_sum,count,mean]
  ring


open Matrix Filter
open scoped Topology

private def probability {s : ℕ} (v : Fin s → ℝ) : Prop := (∀ i, 0 ≤ v i) ∧ ∑ i, v i = 1

private theorem step_prob {s : ℕ} (P : Matrix (Fin s) (Fin s) ℝ) (hP : ∀ i, probability (P i))
    (v : Fin s → ℝ) (hv : probability v) : probability (Matrix.vecMul v P) := by
  constructor
  · intro j
    change 0 ≤ ∑ i, v i * P i j
    exact Finset.sum_nonneg fun i _ => mul_nonneg (hv.1 i) ((hP i).1 j)
  · change (∑ j, ∑ i, v i * P i j) = 1
    rw [Finset.sum_comm]
    simp only [← Finset.mul_sum, (fun i => (hP i).2), mul_one, hv.2]

private theorem prob_norm {s : ℕ} {v : Fin s → ℝ} (hv : probability v) : ‖v‖ ≤ 1 := by
  apply (pi_norm_le_iff_of_nonneg zero_le_one).mpr
  intro i
  rw [Real.norm_eq_abs, abs_of_nonneg (hv.1 i), ← hv.2]
  exact Finset.single_le_sum (fun i _ => hv.1 i) (Finset.mem_univ _)

private theorem future_norm {s : ℕ} (P : Matrix (Fin s) (Fin s) ℝ) (hP : ∀ i, probability (P i))
    (r : Fin s → ℝ) : ‖Matrix.mulVec P r‖ ≤ ‖r‖ := by
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr
  intro i
  change |∑ j, P i j * r j| ≤ ‖r‖
  calc
    _ ≤ ∑ j, |P i j * r j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ j, P i j * ‖r‖ := by
      apply Finset.sum_le_sum
      intro j _
      rw [abs_mul,abs_of_nonneg ((hP i).1 j)]
      exact mul_le_mul_of_nonneg_left (norm_le_pi_norm r j) ((hP i).1 j)
    _ = ‖r‖ := by rw [← Finset.sum_mul,(hP i).2,one_mul]

private theorem dot_bound {s : ℕ} (u v g : Fin s → ℝ) :
    |dotProduct u g - dotProduct v g| ≤ (s:ℝ)*‖g‖*‖u-v‖ := by
  rw [←sub_dotProduct]
  apply (Finset.abs_sum_le_sum_abs _ _).trans
  calc (∑ i, |(u-v) i * g i|) ≤ ∑ _ : Fin s, ‖u-v‖*‖g‖ := by
         apply Finset.sum_le_sum
         intro i _
         rw [abs_mul]
         exact mul_le_mul (norm_le_pi_norm (u-v) i) (norm_le_pi_norm g i) (abs_nonneg _) (norm_nonneg _)
       _ = _ := by simp [nsmul_eq_mul]; ring

/-- For each deterministic input word, a fixed row-stochastic kernel transports state mass,
and the output is the expectation of an arbitrary fixed real value of the final state. -/
theorem stochastic_half_floor {s : ℕ} (P : Bool → Matrix (Fin s) (Fin s) ℝ)
    (hP : ∀ b i, (∀ j, 0 ≤ P b i j) ∧ ∑ j, P b i j = 1)
    (v r : Fin s → ℝ) (hv : (∀ i, 0 ≤ v i) ∧ ∑ i, v i = 1) {δ : ℝ}
    (good : ∀ w : List Bool, w ≠ [] →
      |dotProduct (w.foldl (fun q b => Matrix.vecMul q (P b)) v) r - mean w| ≤ δ) :
    1/2 ≤ δ := by
  let step := fun (q : Fin s → ℝ) (b : Bool) => Matrix.vecMul q (P b)
  let pref (i : ℕ) := (List.replicate i false).foldl step v
  have pprob (w : List Bool) (v₀ : Fin s → ℝ) (hv₀ : probability v₀) :
      probability (w.foldl step v₀) := by
    induction w generalizing v₀ with
    | nil => exact hv₀
    | cons x xs ih => exact ih _ (step_prob _ (hP x) _ hv₀)
  have hbounded (i : ℕ) : pref i ∈ Metric.closedBall (0 : Fin s → ℝ) 1 := by
    rw [Metric.mem_closedBall,dist_zero_right]
    exact prob_norm (pprob _ v hv)
  obtain ⟨a,_,φ,hφ,hconv⟩ := (isCompact_closedBall (0 : Fin s → ℝ) 1).tendsto_subseq hbounded
  let future (k : ℕ) := ((P true).mulVec)^[k] r
  have rnorm (k : ℕ) : ‖future k‖ ≤ ‖r‖ := by
    induction k with
    | zero => exact le_rfl
    | succ k ih => change ‖((P true).mulVec)^[k+1] r‖ ≤ _; rw [Function.iterate_succ_apply']; exact (future_norm _ (hP true) _).trans ih
  have reply (q : Fin s → ℝ) (t : ℕ) :
      dotProduct ((List.replicate t true).foldl step q) r = dotProduct q (future t) := by
    induction t generalizing q with
    | zero => rfl
    | succ t ih =>
      rw [List.replicate_succ,List.foldl_cons,ih]
      change dotProduct (Matrix.vecMul q (P true)) _ = _
      rw [← Matrix.dotProduct_mulVec]
      congr 1
      exact (Function.iterate_succ_apply' _ t r).symm
  let B := (s:ℝ)*‖r‖
  have hB : 0 ≤ B := by dsimp [B]; positivity
  apply half_of_bounds
  intro L hL
  by_contra! hbad
  let G := ((L:ℝ)-1)/(L+1)-2*δ
  have hG : 0 < G := by
    dsimp [G]
    rw [show (2:ℝ)*((L:ℝ)+1) = ((L:ℝ)+1)*2 by ring,← div_div] at hbad
    linarith
  let η := G/(3*(B+1))
  have hη : 0 < η := by dsimp [η]; positivity
  obtain ⟨K,hK⟩ := (Metric.tendsto_atTop.mp hconv) η hη
  let i := φ K
  let m := i+1
  let T := L*m
  let J := max K (L^2*m)
  let N := φ J
  have ht : 0 < T := by dsimp [T,m]; positivity
  have hN : L^2*m ≤ N := (le_max_right _ _).trans (hφ.id_le J)
  have hdist : ‖pref i - pref N‖ < 2*η := by
    rw [←dist_eq_norm]
    have hi := hK K le_rfl
    have hj := hK J (le_max_left _ _)
    change dist (pref i) a < η at hi
    change dist (pref N) a < η at hj
    linarith [dist_triangle_right (pref i) (pref N) a]
  have htR : (0:ℝ) < T := by exact_mod_cast ht
  have hl : (L:ℝ)*i ≤ T := by exact_mod_cast (Nat.mul_le_mul_left L (Nat.le_succ i))
  have hn : (T:ℝ)*L ≤ N := by exact_mod_cast (show T*L ≤ N by dsimp [T]; nlinarith)
  have high : (L:ℝ)/(L+1) ≤ T/((i:ℝ)+T) := (div_le_div_iff₀ (by positivity) (by positivity)).mpr (by linarith)
  have low : (T:ℝ)/((N:ℝ)+T) ≤ 1/(L+1) := (div_le_div_iff₀ (by positivity) (by positivity)).mpr (by linarith)
  have read (j : ℕ) : |dotProduct (pref j) (future T) - (T:ℝ)/((j:ℝ)+T)| ≤ δ := by
    have g := good _ (block_nonempty j T ht)
    rw [block_mean,block,List.foldl_append] at g
    simpa only [←reply,step,pref] using g
  have close := (dot_bound (pref i) (pref N) (future T)).trans
    (mul_le_mul (mul_le_mul_of_nonneg_left (rnorm T) (Nat.cast_nonneg _)) hdist.le
      (norm_nonneg _) hB)
  have hgap : G ≤ B*(2*η) := by
    dsimp only [G]
    rw [sub_div]
    linarith [(abs_le.mp (read i)).1,(abs_le.mp (read N)).2,(abs_le.mp close).2]
  have hηeq : η * (3*(B+1)) = G := (div_mul_cancel₀ _ (by positivity))
  nlinarith [mul_nonneg hB hη.le]

/-- Any smaller error on all words up to H forces H < S(L²+L+2). -/
theorem horizon_requires_states (step : S → Bool → S) (s₀ : S) (r : S → ℝ)
    (L H : ℕ) (hL : 1 ≤ L) {δ : ℝ} (hδ : δ < ((L:ℝ)-1)/(2*(L+1)))
    (good : ∀ w : List Bool, w ≠ [] → w.length ≤ H → |r (w.foldl step s₀) - mean w| ≤ δ) :
    H < Fintype.card S * (L^2+L+2) := by
  by_contra! h
  exact (not_le_of_gt hδ) (finite_horizon_floor step s₀ r L hL
    (fun w hw hlen => good w hw (hlen.trans h)))

/-- With exactly m+1 states the reciprocal needle has minimum possible error 1/(2(m+1)). -/
theorem needle_budget_iff (m : ℕ) (ε : ℝ) :
    (∃ (z : Fin (m+1) → Fin (m+1)) (s₀ : Fin (m+1)) (r : Fin (m+1) → ℝ),
      ∀ k : ℕ, |r (z^[k] s₀) - 1/((k:ℝ)+1)| ≤ ε) ↔ 1/(2*((m:ℝ)+1)) ≤ ε := by
  constructor
  · rintro ⟨z,s₀,r,h⟩
    simpa using needle_floor z s₀ r h
  · intro h
    exact ⟨saturate m,0,needleReadout m,fun k => (saturating_needle m k).trans h⟩

end
end SequenceOptim.Attention.FiniteStateUniformAttention

