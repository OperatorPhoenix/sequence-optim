import SequenceOptim.Attention.SoftmaxQueryWidth

/-!
# Sharp one-number memory for scalar-key attention

The worst individual query error on a Euclidean unit ball depends on the possible
maximizing coordinates and the vertices approached by increasingly extreme queries.
-/

namespace SequenceOptim.Attention.ScalarSoftmaxQueryWidth

open scoped BigOperators InnerProductSpace Topology
open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Attention.SoftmaxQueryWidth
open Filter

noncomputable section

/-- The normalized attention row for a public scalar key vector and a subsequent real query. -/
def scalarRow {n : ℕ} (k : Fin n → ℝ) (t : ℝ) : EuclideanSpace ℝ (Fin n) :=
  WithLp.toLp 2 (fun i => rowSoftmax (fun (q : ℝ) j => q * k j) t i)

private theorem vertex_coord {n : ℕ} (i j : Fin n) :
    vertex i j = if j = i then 1 else 0 := by simp [vertex, PiLp.single_apply, eq_comm]

/-- A unique maximum is approached as positive queries grow without bound. -/
theorem scalarRow_tendsto_max {n : ℕ} (k : Fin n → ℝ) (b : Fin n)
    (hb : ∀ i, i ≠ b → k i < k b) : Tendsto (scalarRow k) atTop (𝓝 (vertex b)) := by
  letI : Nonempty (Fin n) := ⟨b⟩
  let g (i : Fin n) (t : ℝ) := Real.exp (t * (k i - k b))
  let u (i : Fin n) : ℝ := if i = b then 1 else 0
  have hgi (i : Fin n) : Tendsto (g i) atTop (𝓝 (u i)) := by
    by_cases hi : i = b
    · subst i
      simp [g, u]
    · have hx : Tendsto (fun t : ℝ => t * (k i - k b)) atTop atBot :=
        tendsto_id.atTop_mul_const_of_neg (sub_neg.mpr (hb i hi))
      simpa only [g, u, if_neg hi, Function.comp_def] using Real.tendsto_exp_atBot.comp hx
  have hden : Tendsto (fun t => ∑ i, g i t) atTop (𝓝 1) := by
    simpa [u] using tendsto_finsetSum Finset.univ (fun i _ => hgi i)
  have hshift : rowSoftmax (fun (t : ℝ) i => t * k i) =
      rowSoftmax (fun (t : ℝ) i => t * (k i - k b)) :=
    (rowSoftmax_eq_iff _ _).mpr ⟨fun t => -(t * k b), fun _ _ => by ring⟩
  apply (PiLp.continuous_toLp 2 _).continuousAt.tendsto.comp
    (g := WithLp.toLp 2) (f := fun t i => rowSoftmax (fun (q : ℝ) j => q * k j) t i)
  apply tendsto_pi_nhds.mpr
  intro i
  rw [hshift]
  change Tendsto (fun t => g i t / (∑ j, g j t)) atTop (𝓝 (vertex b i))
  rw [vertex_coord]
  simpa only [u, div_one, Pi.div_def] using (hgi i).div hden one_ne_zero

/-- Sum of coordinate directions indexed by the possible modes. -/
def modeSumDirection {n : ℕ} (V : Finset (Fin n)) : EuclideanSpace ℝ (Fin n) :=
  ∑ j ∈ V, vertex j

private theorem mask_coord {n : ℕ} (V : Finset (Fin n)) (i : Fin n) :
    modeSumDirection V i = if i ∈ V then 1 else 0 := by
  simp [modeSumDirection, vertex_coord]

private theorem mask_inner {n : ℕ} (V : Finset (Fin n)) (v : EuclideanSpace ℝ (Fin n)) :
    inner ℝ (modeSumDirection V) v = ∑ j ∈ V, v j := by
  simp [modeSumDirection, sum_inner, vertex, EuclideanSpace.inner_single_left]

private theorem mask_energy {n : ℕ} (V : Finset (Fin n)) : ‖modeSumDirection V‖ ^ 2 = V.card := by
  rw [← real_inner_self_eq_norm_sq, mask_inner]
  simp [mask_coord]

/-- Projecting onto the uniform direction on the designated modal coordinates gives this bound
for every probability row with a maximizer among them. -/
theorem modal_row_bound {n : ℕ} (p : EuclideanSpace ℝ (Fin n)) (V : Finset (Fin n)) (hr : 2 ≤ V.card)
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) {j : Fin n} (hj : j ∈ V) (hm : ∀ i, p i ≤ p j) :
    ‖p - ((∑ i ∈ V, p i) / V.card) • modeSumDirection V‖ ^ 2 ≤ 1 - 1 / V.card := by
  let P := ∑ i ∈ V, p i
  let r : ℝ := V.card
  have hr2 : 2 ≤ r := by dsimp [r]; exact_mod_cast hr
  have hr0 : 0 < r := by linarith
  have hP : p j ≤ P := Finset.single_le_sum (fun i _ => hp i) hj
  have haj : p j ≤ 1 := hs ▸ Finset.single_le_sum (fun i _ => hp i) (Finset.mem_univ j)
  have he : ‖p‖ ^ 2 ≤ p j := by
    rw [EuclideanSpace.real_norm_sq_eq]
    calc
      _ ≤ ∑ i, p i * p j := Finset.sum_le_sum (fun i _ => by
        rw [pow_two]; exact mul_le_mul_of_nonneg_left (hm i) (hp i))
      _ = _ := by rw [← Finset.sum_mul, hs, one_mul]
  have hP2 := pow_le_pow_left₀ (hp j) hP 2
  have hlast := mul_nonneg (sub_nonneg.mpr haj) (show 0 ≤ r - 1 - p j by linarith)
  have heq : ‖p - (P / r) • modeSumDirection V‖ ^ 2 = ‖p‖^2 - P^2 / r := by
    rw [norm_sub_sq_real, real_inner_smul_right, real_inner_comm (modeSumDirection V) p, mask_inner, norm_smul,
      mul_pow, Real.norm_eq_abs, sq_abs, mask_energy]
    change ‖p‖ ^ 2 - 2 * (P / r * P) + (P / r)^2 * r = _
    field_simp
    ring
  change ‖p - (P / r) • modeSumDirection V‖ ^ 2 ≤ 1 - 1/r
  rw [heq]
  field_simp
  nlinarith [mul_le_mul_of_nonneg_right he hr0.le]

/-- If each row has a maximizer in `V` and every coordinate vertex of `V` lies in the row
closure, the exact one-number error depends only on the number of such vertices. -/
theorem exposed_modes_isLeast {Q : Type*} {n : ℕ} (p : Q → EuclideanSpace ℝ (Fin n))
    (V : Finset (Fin n)) (hr : 2 ≤ V.card) (hp : ∀ q i, 0 ≤ p q i) (hs : ∀ q, ∑ i, p q i = 1)
    (hm : ∀ q, ∃ j ∈ V, ∀ i, p q i ≤ p q j)
    (hc : ∀ j ∈ V, vertex j ∈ closure (Set.range p)) :
    IsLeast (rowAchievable p 1) (Real.sqrt (1 - 1 / V.card)) := by
  have hr2 : (2 : ℝ) ≤ V.card := by exact_mod_cast hr
  have hr0 : (0 : ℝ) < V.card := by linarith
  have htarget : 0 ≤ 1 - 1 / (V.card : ℝ) := sub_nonneg.mpr ((div_le_one hr0).mpr (by linarith))
  constructor
  · refine ⟨LinearMap.pi (fun _ => innerₛₗ ℝ (modeSumDirection V)),
      fun z q => ((∑ i ∈ V, p q i) / V.card) * z 0, ?_⟩
    intro v hv q
    obtain ⟨j, hj, hmj⟩ := hm q
    let c : ℝ := (∑ i ∈ V, p q i) / V.card
    change |c * inner ℝ (modeSumDirection V) v - inner ℝ (p q) v| ≤ _
    rw [← real_inner_smul_left, abs_sub_comm, ← inner_sub_left]
    have hb := modal_row_bound (p q) V hr (hp q) (hs q) hj hmj
    have hn : ‖p q - c • modeSumDirection V‖ ≤ Real.sqrt (1 - 1 / V.card) := by
      apply le_of_sq_le_sq _ (Real.sqrt_nonneg _)
      rwa [Real.sq_sqrt htarget]
    exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul_of_nonneg_left hv (norm_nonneg _)).trans
      (by simpa only [mul_one] using hn))
  · intro ε hε
    obtain ⟨W, hd, hW⟩ := (rowAchievable_iff_subspace _ _ _).mp hε
    have hclosed : IsClosed {v : EuclideanSpace ℝ (Fin n) | ‖v - W.starProjection v‖ ≤ ε} :=
      isClosed_le (continuous_id.sub W.starProjection.continuous).norm continuous_const
    have hclosure := closure_minimal (by
      rintro _ ⟨q, rfl⟩
      exact hW q : Set.range p ⊆ {v | ‖v - W.starProjection v‖ ≤ ε}) hclosed
    have hres (i) (hi : i ∈ V) : ‖Wᗮ.starProjection (vertex i)‖ ≤ ε := by
      have hb := hclosure (hc i hi)
      have hsplit : vertex i - W.starProjection (vertex i) = Wᗮ.starProjection (vertex i) :=
        sub_eq_of_eq_add' (W.starProjection_add_starProjection_orthogonal _).symm
      change ‖vertex i - W.starProjection (vertex i)‖ ≤ ε at hb
      rwa [hsplit] at hb
    obtain ⟨i, hi⟩ := Finset.card_pos.mp (show 0 < V.card by omega)
    have he := (norm_nonneg _).trans (hres i hi)
    have htotal : (∑ j ∈ V, ‖W.starProjection (vertex j)‖^2) ≤ 1 := by
      refine (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ V) (fun j _ _ => sq_nonneg _)).trans ?_
      rw [vertex_projection_energy]
      exact_mod_cast hd
    have hpoint (j) (hj : j ∈ V) : 1 - ε^2 ≤ ‖W.starProjection (vertex j)‖^2 := by
      have hx := W.norm_sq_eq_add_norm_sq_starProjection (vertex j)
      have hu : ‖vertex j‖ = 1 := by simp [vertex]
      rw [hu] at hx
      have hy := pow_le_pow_left₀ (norm_nonneg _) (hres j hj) 2
      linarith
    have hh := (Finset.sum_le_sum hpoint).trans htotal
    simp only [Finset.sum_const, nsmul_eq_mul] at hh
    apply Real.sqrt_le_iff.mpr ⟨he, ?_⟩
    field_simp
    linarith

/-- The actual answer produced by a normalized scalar-key row. -/
theorem scalarRow_inner {n : ℕ} (k : Fin n → ℝ) (t : ℝ) (v : EuclideanSpace ℝ (Fin n)) :
    inner ℝ (scalarRow k t) v = SoftmaxQueryRank.answer k v.ofLp t := by
  simp [scalarRow, SoftmaxQueryRank.answer, PiLp.inner_apply, mul_comm]

private theorem min_vertex_mem {n : ℕ} (k : Fin n → ℝ) (a : Fin n) (ha : ∀ i, i ≠ a → k a < k i) :
    vertex a ∈ closure (Set.range (scalarRow k)) := by
  have hneg := scalarRow_tendsto_max (fun j => -k j) a (fun j hj => neg_lt_neg (ha j hj))
  apply mem_closure_of_tendsto hneg
  exact Eventually.of_forall (fun t => ⟨-t, by ext j; simp [scalarRow, rowSoftmax]⟩)

private theorem max_vertex_mem {n : ℕ} (k : Fin n → ℝ) (b : Fin n) (hb : ∀ i, i ≠ b → k i < k b) :
    vertex b ∈ closure (Set.range (scalarRow k)) :=
  mem_closure_of_tendsto (scalarRow_tendsto_max k b hb) (Eventually.of_forall Set.mem_range_self)

/-- With unique extreme scalar keys, one real linear measurement has sharp individual-query
error `1/√2` over all real queries; interior keys may coincide. -/
theorem scalar_keys_one_number {n : ℕ} (k : Fin n → ℝ) (a b : Fin n) (hab : a ≠ b)
    (ha : ∀ i, i ≠ a → k a < k i) (hb : ∀ i, i ≠ b → k i < k b) :
    IsLeast (rowAchievable (scalarRow k) 1) (1 / Real.sqrt 2) := by
  letI : Nonempty (Fin n) := ⟨a⟩
  let V : Finset (Fin n) := {a, b}
  have hcard : V.card = 2 := by simp [V, hab]
  have hp (t : ℝ) (i : Fin n) : 0 ≤ scalarRow k t i :=
    (rowSoftmax_pos (fun (q : ℝ) j => q * k j) t i).le
  have hs (t : ℝ) : ∑ i, scalarRow k t i = 1 :=
    rowSoftmax_sum_one (fun (q : ℝ) j => q * k j) t
  have hm (t : ℝ) : ∃ j ∈ V, ∀ i, scalarRow k t i ≤ scalarRow k t j := by
    rcases le_total 0 t with ht | ht
    · refine ⟨b, by simp [V], ?_⟩
      intro i
      have hkb : k i ≤ k b := by by_cases hi : i = b; simp [hi]; exact (hb i hi).le
      exact div_le_div_of_nonneg_right (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hkb ht))
        (rowSoftmax_denom_pos (fun (q : ℝ) j => q * k j) t).le
    · refine ⟨a, by simp [V], ?_⟩
      intro i
      have hka : k a ≤ k i := by by_cases hi : i = a; simp [hi]; exact (ha i hi).le
      exact div_le_div_of_nonneg_right (Real.exp_le_exp.mpr (mul_le_mul_of_nonpos_left hka ht))
        (rowSoftmax_denom_pos (fun (q : ℝ) j => q * k j) t).le
  have hc (i : Fin n) (hi : i ∈ V) : vertex i ∈ closure (Set.range (scalarRow k)) := by
    rcases Finset.mem_insert.mp hi with h | h
    · subst i
      exact min_vertex_mem k a ha
    · have hi' : i = b := Finset.mem_singleton.mp h
      subst i
      exact max_vertex_mem k b hb
  have hout := exposed_modes_isLeast (scalarRow k) V (by omega) hp hs hm hc
  rw [hcard] at hout
  have hrad : 1 - 1 / (2 : ℝ) = (2 : ℝ)⁻¹ := by norm_num
  change IsLeast _ (Real.sqrt (1 - 1 / (2 : ℝ))) at hout
  rw [hrad, Real.sqrt_inv] at hout
  simpa only [one_div] using hout

private theorem circle_antipodes {n : ℕ} (a b : Fin n) (hab : a ≠ b)
    (S : EuclideanSpace ℝ (Fin n) → ℝ) (hS : ContinuousOn S (Metric.sphere 0 1)) :
    ∃ v : EuclideanSpace ℝ (Fin n), ‖v‖ = 1 ∧ S v = S (-v) ∧ v a ^ 2 + v b ^ 2 = 1 := by
  let u : ℝ → EuclideanSpace ℝ (Fin n) := fun t => Real.cos t • vertex a + Real.sin t • vertex b
  have hu : Continuous u := (Real.continuous_cos.smul continuous_const).add
    (Real.continuous_sin.smul continuous_const)
  have hunit (t : ℝ) : ‖u t‖ = 1 := by
    have horth : inner ℝ (Real.cos t • vertex a) (Real.sin t • vertex b) = 0 := by
      rw [real_inner_smul_left, real_inner_smul_right]
      simp [vertex, EuclideanSpace.inner_single_left, hab]
    have hsq := norm_add_sq_eq_norm_sq_add_norm_sq_real horth
    simp only [← sq] at hsq
    change ‖u t‖ ^ 2 = _ at hsq
    simp [vertex, norm_smul] at hsq
    exact hsq.resolve_right (by linarith [norm_nonneg (u t)])
  have hpos : Continuous (fun t => S (u t)) :=
    hS.comp_continuous hu (fun t => by simpa [Metric.mem_sphere] using hunit t)
  have hneg : Continuous (fun t => S (-u t)) :=
    hS.comp_continuous hu.neg (fun t => by simpa [Metric.mem_sphere] using hunit t)
  have flip : u Real.pi = -u 0 := by simp [u]
  obtain ⟨t, ht⟩ : ∃ t, S (u t) = S (-u t) := by
    rcases le_total (S (u 0)) (S (-u 0)) with h | h
    · exact intermediate_value_univ₂ (b := Real.pi) hpos hneg h (by simpa [flip] using h)
    · exact intermediate_value_univ₂ (a := Real.pi) hpos hneg (by simpa [flip] using h) h
  refine ⟨u t, hunit t, ht, ?_⟩
  simp [u, vertex_coord, hab, Ne.symm hab, add_comm]

/-- Two limiting coordinate rows already force a `1/√2` floor for every scalar encoder continuous
on the unit sphere. The decoder can be discontinuous in both the code and the subsequent query. -/
theorem continuous_two_vertex_floor {Q : Type*} {n : ℕ} (p : Q → EuclideanSpace ℝ (Fin n))
    (a b : Fin n) (hab : a ≠ b) (ha : vertex a ∈ closure (Set.range p))
    (hb : vertex b ∈ closure (Set.range p))
    (S : EuclideanSpace ℝ (Fin n) → ℝ) (D : ℝ → Q → ℝ) (hS : ContinuousOn S (Metric.sphere 0 1))
    {ε : ℝ} (h : ∀ v, ‖v‖ ≤ 1 → ∀ q, |D (S v) q - inner ℝ (p q) v| ≤ ε) :
    1 / Real.sqrt 2 ≤ ε := by
  obtain ⟨v, hv, heq, habv⟩ := circle_antipodes a b hab S hS
  have he (q : Q) : |inner ℝ (p q) v| ≤ ε := by
    have hpos := abs_le.mp (h v hv.le q)
    have hneg := abs_le.mp (h (-v) (by simpa using hv.le) q)
    rw [← heq, inner_neg_right] at hneg
    apply abs_le.mpr
    constructor <;> linarith [hpos.1, hpos.2, hneg.1, hneg.2]
  have hc : IsClosed {x : EuclideanSpace ℝ (Fin n) | |inner ℝ x v| ≤ ε} :=
    isClosed_le (continuous_id.inner continuous_const).abs continuous_const
  have href := closure_minimal (by
    rintro _ ⟨q, rfl⟩
    exact he q : Set.range p ⊆ {x | |inner ℝ x v| ≤ ε}) hc
  have hcoord (i : Fin n) (hi : vertex i ∈ closure (Set.range p)) : |v i| ≤ ε := by
    have hval := href hi
    change |inner ℝ (vertex i) v| ≤ ε at hval
    simpa [vertex, EuclideanSpace.inner_single_left] using hval
  have h₁ := pow_le_pow_left₀ (abs_nonneg _) (hcoord a ha) 2
  have h₂ := pow_le_pow_left₀ (abs_nonneg _) (hcoord b hb) 2
  rw [sq_abs] at h₁ h₂
  apply le_of_sq_le_sq _ ((abs_nonneg _).trans (hcoord a ha))
  rw [div_pow, Real.sq_sqrt (by norm_num), one_pow]
  linarith

/-- Even nonlinear one-number memories continuous only on the unit sphere have exactly the same
sharp error for all real scalar-key queries. -/
theorem scalar_keys_continuous_one_number {n : ℕ} (k : Fin n → ℝ) (a b : Fin n) (hab : a ≠ b)
    (ha : ∀ i, i ≠ a → k a < k i) (hb : ∀ i, i ≠ b → k i < k b) :
    IsLeast {ε : ℝ | ∃ (S : EuclideanSpace ℝ (Fin n) → ℝ) (D : ℝ → ℝ → ℝ),
      ContinuousOn S (Metric.sphere 0 1) ∧ ∀ v, ‖v‖ ≤ 1 → ∀ q,
      |D (S v) q - inner ℝ (scalarRow k q) v| ≤ ε} (1 / Real.sqrt 2) := by
  constructor
  · obtain ⟨S, D, h⟩ := (scalar_keys_one_number k a b hab ha hb).1
    refine ⟨fun v => S v 0, fun z => D (fun _ => z),
      ((continuous_apply 0).comp S.continuous_of_finiteDimensional).continuousOn, ?_⟩
    intro v hv q
    have heq : (fun _ : Fin 1 => S v 0) = S v := by ext j; fin_cases j; rfl
    change |D (fun _ : Fin 1 => S v 0) q - _| ≤ _
    rw [heq]
    exact h v hv q
  · rintro ε ⟨S, D, hS, h⟩
    exact continuous_two_vertex_floor (scalarRow k) a b hab (min_vertex_mem k a ha)
      (max_vertex_mem k b hb) S D hS h

end

end SequenceOptim.Attention.ScalarSoftmaxQueryWidth
