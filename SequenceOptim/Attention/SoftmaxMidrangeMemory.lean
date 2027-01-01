import SequenceOptim.Attention.SoftmaxAllWidths

/-!
# A continuous nonlinear scalar for delayed probability queries
-/

namespace SequenceOptim.Attention.SoftmaxMidrangeMemory

open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Attention.SoftmaxQueryWidth
open SequenceOptim.Attention.ScalarSoftmaxQueryWidth
open SequenceOptim.Attention.SoftmaxAllWidths
open scoped BigOperators InnerProductSpace Topology
open Set Filter

noncomputable section

private abbrev V (n : ℕ) := EuclideanSpace ℝ (Fin n)

/-- Midpoint between the smallest and largest token values. -/
def midrange {n : ℕ} [Nonempty (Fin n)] (v : V n) : ℝ :=
  (Finset.univ.sup' Finset.univ_nonempty (fun i => v i) +
    Finset.univ.inf' Finset.univ_nonempty (fun i => v i))/2

theorem continuous_midrange {n : ℕ} [Nonempty (Fin n)] : Continuous (@midrange n _) := by
  unfold midrange
  apply Continuous.div_const
  apply Continuous.add
  · apply Continuous.finset_sup'_apply
    intro i _
    fun_prop
  · apply Continuous.finset_inf'_apply
    intro i _
    fun_prop

private theorem diameter_bound {n : ℕ} (v : V n) (hv : ‖v‖ ≤ 1) (i j : Fin n) :
    v i - v j ≤ Real.sqrt 2 := by
  by_cases hh : i=j
  · simp [hh]
  have hnorm : ‖vertex i - vertex j‖^2 = 2 := by
    rw [norm_sub_sq_real]
    norm_num [vertex, EuclideanSpace.inner_single_left, hh]
  have heq : ‖vertex i - vertex j‖ = Real.sqrt 2 := by
    have ht := Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2)
    nlinarith [norm_nonneg (vertex i - vertex j),Real.sqrt_nonneg 2]
  have hi := real_inner_le_norm (vertex i - vertex j) v
  rw [heq,inner_sub_left] at hi
  simp only [vertex,EuclideanSpace.inner_single_left,map_one,one_mul] at hi
  exact hi.trans (by simpa using mul_le_mul_of_nonneg_left hv (Real.sqrt_nonneg 2))

/-- A fixed encoder and the identity decoder attain the universal probability-query upper bound. -/
theorem midrange_error {n : ℕ} [Nonempty (Fin n)] (p v : V n) (hp : ∀ i, 0 ≤ p i)
    (hs : ∑ i, p i = 1) (hv : ‖v‖ ≤ 1) : |midrange v - inner ℝ p v| ≤ 1 / Real.sqrt 2 := by
  obtain ⟨i,_,hi⟩ := Finset.exists_mem_eq_sup' (s := Finset.univ) Finset.univ_nonempty (fun j => v j)
  obtain ⟨j,_,hj⟩ := Finset.exists_mem_eq_inf' (s := Finset.univ) Finset.univ_nonempty (fun j => v j)
  have hlo (k) : v j ≤ v k := hj ▸ Finset.inf'_le (fun j => v j) (Finset.mem_univ k)
  have hhi (k) : v k ≤ v i := hi ▸ Finset.le_sup' (fun j => v j) (Finset.mem_univ k)
  have havg : inner ℝ p v = ∑ k, p k * v k := by simp [PiLp.inner_apply,mul_comm]
  have hlower : v j ≤ inner ℝ p v := by
    rw [havg]
    calc
      _ = ∑ k, p k * v j := by rw [← Finset.sum_mul,hs,one_mul]
      _ ≤ _ := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hlo k) (hp k)
  have hupper : inner ℝ p v ≤ v i := by
    rw [havg]
    calc
      _ ≤ ∑ k, p k * v i := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hhi k) (hp k)
      _ = _ := by rw [← Finset.sum_mul,hs,one_mul]
  have ht : 1 / Real.sqrt 2 = Real.sqrt 2 / 2 := by
    apply (div_eq_iff (Real.sqrt_pos.mpr (by norm_num : (0:ℝ)<2)).ne').mpr
    nlinarith [Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2)]
  rw [midrange,hi,hj,ht,abs_le]
  have hd := diameter_bound v hv i j
  constructor <;> linarith

/-- Two exposed coordinate responses force exactly the error achieved by the
midrange. The lower bound assumes continuity only on the unit sphere. -/
theorem probability_rows_continuous_isLeast {n : ℕ} {Q : Type*} (p : Q → V n)
    (hp : ∀ q i, 0 ≤ p q i) (hs : ∀ q, ∑ i, p q i = 1) (a b : Fin n) (hab : a ≠ b)
    (ha : vertex a ∈ closure (range p)) (hb : vertex b ∈ closure (range p)) :
    IsLeast {ε : ℝ | ∃ (S : V n → ℝ) (D : ℝ → Q → ℝ), ContinuousOn S (Metric.sphere 0 1) ∧
      ∀ v, ‖v‖ ≤ 1 → ∀ q, |D (S v) q - inner ℝ (p q) v| ≤ ε} (1 / Real.sqrt 2) := by
  letI : Nonempty (Fin n) := ⟨a⟩
  constructor
  · exact ⟨midrange,fun z _ => z,continuous_midrange.continuousOn,
      fun v hv q => midrange_error (p q) v (hp q) (hs q) hv⟩
  · rintro ε ⟨S,D,hS,hD⟩
    exact continuous_two_vertex_floor p a b hab ha hb S D hS hD

theorem free_vertex_in_closure {n : ℕ} (i : Fin n) : vertex i ∈ closure (range (freeRows n)) := by
  let k (j : Fin n) : ℝ := if j=i then 1 else 0
  have hlim := scalarRow_tendsto_max k i (by intro j hj; simp [k,hj])
  apply mem_closure_of_tendsto hlim
  refine Eventually.of_forall (fun t => ⟨fun j => t*k j,?_⟩)
  rfl

/-- Exact nonlinear scalar optimum for an actual head with freely chosen logits. -/
theorem free_continuous_isLeast {n : ℕ} (hn : 2 ≤ n) :
    IsLeast {ε : ℝ | ∃ (S : V n → ℝ) (D : ℝ → (Fin n → ℝ) → ℝ), ContinuousOn S (Metric.sphere 0 1) ∧
      ∀ v, ‖v‖ ≤ 1 → ∀ q, |D (S v) q - inner ℝ (freeRows n q) v| ≤ ε} (1 / Real.sqrt 2) := by
  let a : Fin n := ⟨0,by omega⟩
  let b : Fin n := ⟨1,by omega⟩
  letI : Nonempty (Fin n) := ⟨a⟩
  exact probability_rows_continuous_isLeast _ (fun q i => (rowSoftmax_pos (fun (x : Fin n → ℝ) j => x j) q i).le)
    (fun q => rowSoftmax_sum_one (fun (x : Fin n → ℝ) j => x j) q) a b
    (by simp [a,b]) (free_vertex_in_closure a) (free_vertex_in_closure b)

/-- With at least three tokens, every one-linear-coordinate encoding strategy
has strictly larger worst-query error than the continuous nonlinear midrange. -/
theorem free_strict_linear_gap {n : ℕ} (hn : 3 ≤ n) {ε : ℝ} (h : ε ∈ rowAchievable (freeRows n) 1) :
    1 / Real.sqrt 2 < ε := by
  have hd := (free_logits_isLeast (by omega : 0<n) 1).2 h
  have hn' : (2:ℝ) < n := by exact_mod_cast (by omega : 2<n)
  have hp : (1:ℝ)/(n:ℝ)<1/2 := (div_lt_div_iff₀ (by linarith) (by norm_num)).mpr (by linarith)
  have hsq : (1 / Real.sqrt 2)^2 = (1:ℝ)/2 := by rw [div_pow,Real.sq_sqrt (by norm_num)]; norm_num
  have ht := Real.sq_sqrt (by linarith : 0 ≤ 1 - (1:ℝ)/n)
  simp only [Nat.cast_one] at hd
  have hlt : 1 / Real.sqrt 2 < Real.sqrt (1 - (1:ℝ)/n) := by
    nlinarith [Real.sqrt_nonneg (1-(1:ℝ)/n),show 0 ≤ 1/Real.sqrt 2 by positivity]
  exact hlt.trans_le hd

end
end SequenceOptim.Attention.SoftmaxMidrangeMemory

