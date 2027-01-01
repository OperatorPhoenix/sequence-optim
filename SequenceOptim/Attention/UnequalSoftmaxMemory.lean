import SequenceOptim.Attention.VectorSoftmaxHullWidth
import Mathlib.Analysis.Convex.Strict.Extreme

/-!
# One scalar measurement with unequal softmax multiplicities

The query controls one orthogonal group-mean response per vertex location when
all locations are vertices. A positive-part sum decides the exact precision.
-/

namespace SequenceOptim.Attention.UnequalSoftmaxMemory

open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Attention.SoftmaxQueryWidth
open SequenceOptim.Attention.ScalarSoftmaxQueryWidth
open SequenceOptim.Attention.VectorSoftmaxHullWidth
open scoped BigOperators Topology InnerProductSpace
open Set Filter

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- Bessel's inequality summed across a reconstruction subspace. -/
theorem projection_budget {G : Type*} [Fintype G] (u : G → E) (hu : Orthonormal ℝ u)
    (W : Submodule ℝ E) : ∑ g, ‖W.starProjection (u g)‖^2 ≤ Module.finrank ℝ W := by
  let b := stdOrthonormalBasis ℝ W
  calc
    _ = ∑ g, ∑ j : Fin (Module.finrank ℝ W), inner ℝ (u g) (b j : E) ^ 2 := by
      apply Finset.sum_congr rfl
      intro g _
      change ‖W.orthogonalProjectionOnto (u g)‖ ^ 2 = _
      rw [← b.sum_sq_inner_left]
      simp only [Submodule.inner_orthogonalProjectionOnto_eq_of_mem_right]
    _ = ∑ j : Fin (Module.finrank ℝ W), ∑ g, inner ℝ (u g) (b j : E) ^ 2 := Finset.sum_comm
    _ ≤ ∑ j : Fin (Module.finrank ℝ W), ‖b j‖ ^ 2 := Finset.sum_le_sum (fun j _ => by
      change _ ≤ ‖(b j : E)‖ ^ 2
      simpa only [Real.norm_eq_abs, sq_abs] using (hu.sum_inner_products_le (b j : E) (s := Finset.univ)))
    _ = _ := by simp [b.orthonormal.norm_eq_one]

/-- Exact width-one feasibility for arbitrary positively scaled orthonormal query rows. -/
theorem orthogonal_width_one_iff {G : Type*} [Fintype G] [Nonempty G]
    (u : G → E) (hu : Orthonormal ℝ u) (s : G → ℝ) (hs : ∀ g, 0 < s g) (ε : ℝ) :
    ε ∈ rowAchievable (fun g => s g • u g) 1 ↔
      0 ≤ ε ∧ ∑ g, max 0 (1 - (ε / s g)^2) ≤ 1 := by
  classical
  constructor
  · intro h
    obtain ⟨W, hd, hW⟩ := (rowAchievable_iff_subspace _ _ _).mp h
    have hres (g) : s g * ‖Wᗮ.starProjection (u g)‖ ≤ ε := by
      have hb := hW g
      rw [map_smul, ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (hs g)] at hb
      rwa [sub_eq_of_eq_add' (W.starProjection_add_starProjection_orthogonal _).symm] at hb
    let j : G := Classical.choice inferInstance
    have he := (mul_nonneg (hs j).le (norm_nonneg _)).trans (hres j)
    refine ⟨he, ?_⟩
    have hpoint (g) : max 0 (1 - (ε / s g)^2) ≤ ‖W.starProjection (u g)‖^2 := by
      apply max_le (sq_nonneg _)
      have hh : ‖Wᗮ.starProjection (u g)‖ ≤ ε / s g := (le_div_iff₀ (hs g)).mpr (by simpa [mul_comm] using hres g)
      have hp := W.norm_sq_eq_add_norm_sq_starProjection (u g)
      rw [hu.norm_eq_one] at hp
      have hsq := pow_le_pow_left₀ (norm_nonneg _) hh 2
      linarith
    exact (Finset.sum_le_sum (fun g _ => hpoint g)).trans
      ((projection_budget u hu W).trans (by exact_mod_cast hd))
  · rintro ⟨he, hbudget⟩
    let a (g : G) := Real.sqrt (max 0 (1 - (ε / s g)^2))
    let w := ∑ g, a g • u g
    have ha (g) : a g ^ 2 = max 0 (1 - (ε / s g)^2) := Real.sq_sqrt (le_max_left _ _)
    have hwg (g) : inner ℝ w (u g) = a g := by simpa [w] using hu.inner_left_fintype a g
    have hw : ‖w‖^2 ≤ 1 := by
      rw [← real_inner_self_eq_norm_sq]
      calc
        inner ℝ w w = ∑ g, a g ^ 2 := by
          conv_lhs => rhs; change (∑ g, a g • u g)
          simp only [inner_sum, real_inner_smul_right, hwg, sq]
        _ ≤ _ := by simpa only [ha] using hbudget
    refine ⟨LinearMap.pi (fun _ => innerₛₗ ℝ w), fun z g => s g * a g * z 0, ?_⟩
    intro v hv g
    have hl : ‖a g • w - u g‖^2 ≤ 1 - a g^2 := by
      rw [norm_sub_sq_real, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs,
        real_inner_smul_left, hwg, hu.norm_eq_one]
      nlinarith [mul_le_mul_of_nonneg_left hw (sq_nonneg (a g))]
    have hr : ‖s g • (a g • w - u g)‖ ≤ ε := by
      apply le_of_sq_le_sq _ he
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (hs g), mul_pow]
      have hsq : 1 - a g ^ 2 ≤ (ε / s g)^2 := by rw [ha]; linarith [le_max_right 0 (1 - (ε / s g)^2)]
      calc
        _ ≤ (s g)^2 * (ε / s g)^2 := mul_le_mul_of_nonneg_left (hl.trans hsq) (sq_nonneg _)
        _ = _ := by field_simp [(hs g).ne']
    change |s g * a g * inner ℝ w v - inner ℝ (s g • u g) v| ≤ ε
    have hform : inner ℝ (s g • (a g • w - u g)) v =
        s g * a g * inner ℝ w v - inner ℝ (s g • u g) v := by simp [inner_sub_left, real_inner_smul_left]; ring
    rw [← hform]
    exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul_of_nonneg_left hv (norm_nonneg _)).trans
      (by simpa only [mul_one] using hr))

/-- The distinct public key locations, each of which may carry several independent values. -/
def sites {n : ℕ} [DecidableEq E] (k : Fin n → E) : Finset E := Finset.univ.image k

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] in
private theorem fiber_pos {n : ℕ} [DecidableEq E] (k : Fin n → E) (x : ↥(sites k)) :
    0 < (keyFiber k x).card := by
  obtain ⟨i, _, hi⟩ := Finset.mem_image.mp x.property
  exact Finset.card_pos.mpr ⟨i, by simpa [keyFiber] using hi⟩

private theorem mode_coord {n : ℕ} (A : Finset (Fin n)) (i : Fin n) :
    modeSumDirection A i = if i ∈ A then 1 else 0 := by simp [modeSumDirection, vertex]

private theorem mode_inner {n : ℕ} (A : Finset (Fin n)) (v : EuclideanSpace ℝ (Fin n)) :
    inner ℝ (modeSumDirection A) v = ∑ i ∈ A, v i := by
  simp [modeSumDirection, vertex, sum_inner, EuclideanSpace.inner_single_left]

/-- The response row that averages the independent values at one key location. -/
def meanRow {n : ℕ} [DecidableEq E] (k : Fin n → E) (x : ↥(sites k)) :
    EuclideanSpace ℝ (Fin n) := ((keyFiber k x).card : ℝ)⁻¹ • modeSumDirection (keyFiber k x)

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] in
/-- Each group mean is an orthogonal unit row scaled by the inverse square root
of its multiplicity. -/
theorem mean_rows_orthonormal_form {n : ℕ} [DecidableEq E] (k : Fin n → E) :
    ∃ (s : ↥(sites k) → ℝ) (u : ↥(sites k) → EuclideanSpace ℝ (Fin n)),
      (∀ x, 0 < s x) ∧ Orthonormal ℝ u ∧ (fun x => s x • u x) = meanRow k ∧
      ∀ ε x, (ε / s x)^2 = ((keyFiber k x).card : ℝ)*ε^2 := by
  let c (x : ↥(sites k)) : ℝ := (keyFiber k x).card
  let s (x : ↥(sites k)) := (Real.sqrt (c x))⁻¹
  let u (x : ↥(sites k)) := s x • modeSumDirection (keyFiber k x)
  have hc (x : ↥(sites k)) : 0 < c x := by dsimp [c]; exact_mod_cast fiber_pos k x
  have hs (x) : 0 < s x := inv_pos.mpr (Real.sqrt_pos.mpr (hc x))
  have hss (x) : s x * s x = (c x)⁻¹ := by
    rw [← sq]
    simp [s, inv_pow, Real.sq_sqrt (hc x).le]
  have hu : Orthonormal ℝ u := by
    classical
    apply orthonormal_iff_ite.mpr
    intro x y
    simp only [u, real_inner_smul_left, real_inner_smul_right, mode_inner]
    by_cases hxy : x = y
    · subst y
      simp only [if_true, mode_coord, Finset.sum_ite_mem, Finset.inter_self, Finset.sum_const,
        nsmul_eq_mul, mul_one]
      change s x * (s x * c x) = 1
      rw [← mul_assoc, hss, inv_mul_cancel₀ (hc x).ne']
    · rw [if_neg hxy]
      have hzero : ∑ i ∈ keyFiber k x, modeSumDirection (keyFiber k y) i = 0 := Finset.sum_eq_zero (fun i hi => by
        rw [mode_coord, if_neg]
        intro hj
        exact hxy (Subtype.ext ((Finset.mem_filter.mp hi).2.symm.trans (Finset.mem_filter.mp hj).2)))
      rw [hzero, mul_zero, mul_zero]
  have hrows : (fun x => s x • u x) = meanRow k := by
    funext x
    simp only [u, smul_smul, hss, c, meanRow]
  exact ⟨s,u,hs,hu,hrows,fun ε x => by simp [s, mul_pow, c, mul_comm]⟩

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] in
private theorem weighted_fibers {n : ℕ} [DecidableEq E] (hn : 0 < n) (k : Fin n → E) (ε : ℝ) :
    ε ∈ rowAchievable (meanRow k) 1 ↔ 0 ≤ ε ∧
      ∑ x ∈ sites k, max 0 (1 - ((keyFiber k x).card : ℝ) * ε^2) ≤ 1 := by
  letI : Nonempty ↥(sites k) := ⟨⟨k ⟨0,hn⟩, Finset.mem_image.mpr ⟨_, Finset.mem_univ _, rfl⟩⟩⟩
  obtain ⟨s,u,hs,hu,hrows,heq⟩ := mean_rows_orthonormal_form k
  rw [← hrows, orthogonal_width_one_iff _ hu s hs]
  simp only [heq]
  rw [Finset.sum_coe_sort (sites k) (fun x => max 0 (1 - ((keyFiber k x).card : ℝ)*ε^2))]

omit [FiniteDimensional ℝ E] in
private theorem actual_row_mixture {n : ℕ} [DecidableEq E] (k : Fin n → E) (q : E)
    (label : Fin n → ↥(sites k)) (hlabel : ∀ i, (label i).val = k i) :
    vectorRow k q = ∑ i, vectorRow k q i • meanRow k (label i) := by
  ext j
  let p := vectorRow k q
  have hc : ((keyFiber k (label j)).card : ℝ) ≠ 0 := by exact_mod_cast (fiber_pos k (label j)).ne'
  have hterm (i : Fin n) : (p i • meanRow k (label i)) j =
      if k i = k j then ((keyFiber k (label j)).card : ℝ)⁻¹ * p j else 0 := by
    by_cases hi : k i = k j
    · have hx : label i = label j := Subtype.ext (by simpa only [hlabel] using hi)
      have hp : p i = p j := by change Real.exp (inner ℝ q (k i)) / _ = _; rw [hi]; rfl
      simp [meanRow, mode_coord, hx, hlabel, keyFiber, hi, hp, mul_comm]
    · simp [meanRow, mode_coord, hlabel, keyFiber, hi, Ne.symm hi]
  change p j = (∑ i, p i • meanRow k (label i)) j
  simp only [WithLp.ofLp_sum, Finset.sum_apply, hterm]
  rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
  change p j = ((keyFiber k (k j)).card : ℝ) * (((keyFiber k (label j)).card : ℝ)⁻¹ * p j)
  rw [← hlabel j, ← mul_assoc, mul_inv_cancel₀ hc, one_mul]

/-- At every width, retrieving all softmax queries is equivalent to retrieving the
group means when all distinct public keys are vertices. -/
theorem all_vertex_iff_mean_rows {n : ℕ} [DecidableEq E] (hn : 0 < n) (k : Fin n → E)
    (hex : ∀ i, k i ∈ (keyHull k).extremePoints ℝ) (m : ℕ) (ε : ℝ) :
    ε ∈ rowAchievable (vectorRow k) m ↔ ε ∈ rowAchievable (meanRow k) m := by
  letI : Nonempty (Fin n) := ⟨⟨0,hn⟩⟩
  constructor
  · intro h
    obtain ⟨W, hd, hW⟩ := (rowAchievable_iff_subspace _ _ _).mp h
    have hc : IsClosed {v : EuclideanSpace ℝ (Fin n) | ‖v - W.starProjection v‖ ≤ ε} :=
      isClosed_le (continuous_id.sub W.starProjection.continuous).norm continuous_const
    have ht := closure_minimal (by rintro _ ⟨q,rfl⟩; exact hW q :
      range (vectorRow k) ⊆ {v | ‖v - W.starProjection v‖ ≤ ε}) hc
    apply (rowAchievable_iff_subspace _ _ _).mpr
    refine ⟨W, hd, fun x => ?_⟩
    obtain ⟨i, _, hi⟩ := Finset.mem_image.mp x.property
    exact ht (vertex_fiber_limit k x (hi ▸ hex i))
  · rintro ⟨S, D, hD⟩
    let label (i : Fin n) : ↥(sites k) := ⟨k i, Finset.mem_image.mpr ⟨i, Finset.mem_univ _, rfl⟩⟩
    refine ⟨S, fun z q => ∑ i, (vectorRow k q) i * D z (label i), ?_⟩
    intro v hv q
    let p := vectorRow k q
    have hp (i : Fin n) : 0 ≤ p i := (rowSoftmax_pos (fun z j => inner ℝ z (k j)) q i).le
    have hs : ∑ i, p i = 1 := rowSoftmax_sum_one (fun z j => inner ℝ z (k j)) q
    have hmix : inner ℝ p v = ∑ i, p i * inner ℝ (meanRow k (label i)) v := by
      conv_lhs => lhs; rw [show p = _ from actual_row_mixture k q label (fun _ => rfl)]
      simp only [sum_inner, real_inner_smul_left, p]
    change |(∑ i, p i * D (S v) (label i)) - inner ℝ p v| ≤ ε
    rw [hmix, ← Finset.sum_sub_distrib]
    calc
      _ ≤ ∑ i, |p i * D (S v) (label i) - p i * inner ℝ (meanRow k (label i)) v| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, p i * ε := Finset.sum_le_sum (fun i _ => by
        rw [← mul_sub, abs_mul, abs_of_nonneg (hp i)]
        exact mul_le_mul_of_nonneg_left (hD v hv (label i)) (hp i))
      _ = _ := by rw [← Finset.sum_mul, hs, one_mul]

/-- When every key location is a vertex, the positive-part sum decides every feasible
absolute error threshold for arbitrary positive multiplicities. -/
theorem all_vertex_width_iff {n : ℕ} [DecidableEq E] (hn : 0 < n) (k : Fin n → E)
    (hex : ∀ i, k i ∈ (keyHull k).extremePoints ℝ) (ε : ℝ) :
    ε ∈ rowAchievable (vectorRow k) 1 ↔ 0 ≤ ε ∧
      ∑ x ∈ sites k, max 0 (1 - ((keyFiber k x).card : ℝ) * ε^2) ≤ 1 :=
  (all_vertex_iff_mean_rows hn k hex 1 ε).trans (weighted_fibers hn k ε)

/-- The same two endpoint key locations before a singleton interior key is inserted. -/
def endpointKeys (i : Fin 64) : ℝ := if i = 0 then 0 else Real.log 126

/-- Insert a single intermediate location at `log 2`. There are still 63 values at `log 126`. -/
def interiorKeys (i : Fin 65) : ℝ := if i = 0 then 0 else if i = 1 then Real.log 2 else Real.log 126

/-- Before inserting the interior key, the exact one-number error is one eighth. -/
theorem before_insertion_isLeast : IsLeast (rowAchievable (vectorRow endpointKeys) 1) (1/8) := by
  have hpos : 0 < Real.log 126 := Real.log_pos (by norm_num)
  have hs : sites endpointKeys = {0, Real.log 126} := by
    ext x
    constructor
    · rintro hx
      obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hx
      by_cases h : i = 0 <;> simp [endpointKeys, h]
    · intro hx
      rcases Finset.mem_insert.mp hx with h|h
      · exact Finset.mem_image.mpr ⟨0, Finset.mem_univ _, by simp [endpointKeys, h]⟩
      · exact Finset.mem_image.mpr ⟨1, Finset.mem_univ _, by simpa [endpointKeys] using (Finset.mem_singleton.mp h).symm⟩
  have hex (i : Fin 64) : endpointKeys i ∈ (keyHull endpointKeys).extremePoints ℝ := by
    have hr : range endpointKeys = {0, Real.log 126} := by
      simpa only [sites, Finset.coe_image, Finset.coe_univ, image_univ, Finset.coe_insert,
        Finset.coe_singleton] using congrArg (fun s : Finset ℝ => (s : Set ℝ)) hs
    rw [keyHull, hr, convexHull_pair, segment_eq_Icc hpos.le, Set.extremePoints_Icc hpos.le]
    by_cases h : i = 0 <;> simp [endpointKeys, h]
  have ha : keyFiber endpointKeys 0 = {0} := by
    ext i
    by_cases h : i = 0 <;> simp [keyFiber, endpointKeys, h, hpos.ne']
  have hb : keyFiber endpointKeys (Real.log 126) = Finset.univ.erase 0 := by
    ext i
    by_cases h : i = 0 <;> simp [keyFiber, endpointKeys, h, hpos.ne]
  have hf (ε : ℝ) : ε ∈ rowAchievable (vectorRow endpointKeys) 1 ↔
      0 ≤ ε ∧ max 0 (1 - ε^2) + max 0 (1 - 63 * ε^2) ≤ 1 := by
    rw [all_vertex_width_iff (by decide) endpointKeys hex, hs, Finset.sum_insert (by simpa using hpos.ne),
      Finset.sum_singleton, ha, hb]
    norm_num
  constructor
  · norm_num [hf]
  · intro ε hε
    obtain ⟨he, h⟩ := (hf ε).mp hε
    apply le_of_sq_le_sq _ he
    norm_num
    linarith [le_max_right 0 (1 - ε^2), le_max_right 0 (1 - 63*ε^2)]

private theorem two_coordinate_collision {n : ℕ} (a b : Fin n) (hab : a ≠ b)
    (S : EuclideanSpace ℝ (Fin n) → ℝ) (hS : ContinuousOn S (Metric.sphere 0 1)) :
    ∃ x y : ℝ, x^2+y^2=1 ∧
      S (x • vertex a + y • vertex b) = S (-(x • vertex a + y • vertex b)) ∧
      ‖x • vertex a + y • vertex b‖ = 1 := by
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
  have hf : u Real.pi = -u 0 := by simp [u]
  obtain ⟨t, ht⟩ : ∃ t, S (u t) = S (-u t) := by
    rcases le_total (S (u 0)) (S (-u 0)) with h|h
    · exact intermediate_value_univ₂ (b := Real.pi) hpos hneg h (by simpa [hf] using h)
    · exact intermediate_value_univ₂ (a := Real.pi) hpos hneg (by simpa [hf] using h) h
  exact ⟨_, _, by linarith [Real.sin_sq_add_cos_sq t], ht, hunit t⟩

private theorem interior_query_weights :
    scalarRow interiorKeys (-1) 0 = 1/2 ∧ scalarRow interiorKeys (-1) 1 = 1/4 := by
  have hex (i : Fin 65) : Real.exp ((-1:ℝ)*interiorKeys i) =
      1/126 + (if i = 0 then 1-1/126 else 0) + (if i = 1 then 1/2-1/126 else 0) := by
    by_cases h0 : i = 0
    · subst i
      norm_num [interiorKeys]
    by_cases h1 : i = 1
    · subst i
      norm_num [interiorKeys, Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 2)]
    · norm_num [interiorKeys, h0, h1, Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 126)]
  have hd : ∑ i : Fin 65, Real.exp ((-1:ℝ)*interiorKeys i) = 2 := by
    simp_rw [hex, Finset.sum_add_distrib]
    norm_num
  change Real.exp ((-1:ℝ)*interiorKeys 0) / _ = _ ∧ Real.exp ((-1:ℝ)*interiorKeys 1) / _ = _
  rw [hd, hex, hex]
  norm_num

/-- The newly inserted scalar key forces error at least `1/√37 > 1/8`, even for a nonlinear
one-number encoder continuous only on the unit sphere and any query-dependent decoder. -/
theorem after_insertion_floor (S : EuclideanSpace ℝ (Fin 65) → ℝ) (D : ℝ → ℝ → ℝ)
    (hS : ContinuousOn S (Metric.sphere 0 1)) {ε : ℝ}
    (h : ∀ v, ‖v‖ ≤ 1 → ∀ t, |D (S v) t - inner ℝ (scalarRow interiorKeys t) v| ≤ ε) :
    1 / Real.sqrt 37 ≤ ε := by
  obtain ⟨x,y,hn,he,hu⟩ := two_coordinate_collision (0 : Fin 65) 1 (by decide) S hS
  let v := x • vertex (0 : Fin 65) + y • vertex 1
  have habs (t) : |inner ℝ (scalarRow interiorKeys t) v| ≤ ε := by
    have hp := abs_le.mp (h v hu.le t)
    have hm := abs_le.mp (h (-v) (by simpa using hu.le) t)
    change S v = S (-v) at he
    rw [← he, inner_neg_right] at hm
    apply abs_le.mpr
    constructor <;> linarith [hp.1,hp.2,hm.1,hm.2]
  have hclosed : IsClosed {w : EuclideanSpace ℝ (Fin 65) | |inner ℝ w v| ≤ ε} :=
    isClosed_le (continuous_id.inner continuous_const).abs continuous_const
  have hc := closure_minimal (by rintro _ ⟨t,rfl⟩; exact habs t :
    range (scalarRow interiorKeys) ⊆ {w | |inner ℝ w v| ≤ ε}) hclosed
  have hl : vertex (0 : Fin 65) ∈ closure (range (scalarRow interiorKeys)) := by
    have hh := scalarRow_tendsto_max (fun i => -interiorKeys i) 0 (by
      intro i hi
      simp [interiorKeys, hi]
      split_ifs <;> apply Real.log_pos <;> norm_num)
    apply mem_closure_of_tendsto hh
    exact Eventually.of_forall (fun t => ⟨-t, by ext j; simp [scalarRow, rowSoftmax]⟩)
  have hx := hc hl
  change |inner ℝ (vertex (0 : Fin 65)) v| ≤ ε at hx
  have hx' : |x| ≤ ε := by simpa [v, vertex, EuclideanSpace.inner_single_left] using hx
  have hmix := habs (-1)
  obtain ⟨w0,w1⟩ := interior_query_weights
  have hresp : inner ℝ (scalarRow interiorKeys (-1)) v = x/2+y/4 := by
    rw [real_inner_comm v, show v = _ from rfl, inner_add_left, real_inner_smul_left,
      real_inner_smul_left]
    simpa only [vertex, EuclideanSpace.inner_single_left, one_mul, map_one, w0, w1] using
      (show x * scalarRow interiorKeys (-1) 0 + y * scalarRow interiorKeys (-1) 1 = _ by rw [w0,w1]; ring)
  rw [hresp, abs_le] at hmix
  have hy : |y| ≤ 6*ε := by
    obtain ⟨hx₁,hx₂⟩ := abs_le.mp hx'
    apply abs_le.mpr
    constructor <;> linarith [hmix.1,hmix.2]
  have hx2 := pow_le_pow_left₀ (abs_nonneg x) hx' 2
  have hy2 := pow_le_pow_left₀ (abs_nonneg y) hy 2
  rw [sq_abs] at hx2 hy2
  apply le_of_sq_le_sq _ ((abs_nonneg _).trans hx')
  rw [div_pow, Real.sq_sqrt (by norm_num), one_pow]
  nlinarith

theorem insertion_threshold_strict : (1/8 : ℝ) < 1 / Real.sqrt 37 := by
  have hp := Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 37)
  have hs := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 37)
  apply (lt_div_iff₀ hp).mpr
  nlinarith

/-- Every subset of distinct locations gives a rational squared-error lower certificate. -/
def subsetThreshold {X : Type*} (V : Finset X) (c : X → ℝ) : ℝ :=
  V.powerset.sup' ⟨∅, Finset.mem_powerset.mpr (Finset.empty_subset _)⟩
    (fun J => ((J.card - 1 : ℕ) : ℝ) / ∑ x ∈ J, c x)

private theorem sum_positiveParts {X : Type*} (V : Finset X) (f : X → ℝ) :
    (∑ x ∈ V, max 0 (f x)) ≤ 1 ↔ ∀ J ⊆ V, (∑ x ∈ J, f x) ≤ 1 := by
  classical
  constructor
  · intro h J hJ
    refine (Finset.sum_le_sum (fun x (_ : x ∈ J) => le_max_right 0 (f x))).trans ?_
    exact (Finset.sum_le_sum_of_subset_of_nonneg hJ (fun x _ _ => le_max_left 0 (f x))).trans h
  · intro h
    have ht := h (V.filter fun x => 0 ≤ f x) (Finset.filter_subset _ _)
    rw [Finset.sum_filter] at ht
    apply le_trans (le_of_eq ?_) ht
    apply Finset.sum_congr rfl
    intro x _
    by_cases hx : 0 ≤ f x
    · simp [hx]
    · simp [hx, max_eq_left (le_of_not_ge hx)]

private theorem subset_threshold_iff {X : Type*} (V : Finset X) (c : X → ℝ) (hc : ∀ x ∈ V, 0 < c x)
    (t : ℝ) (ht : 0 ≤ t) :
    (∑ x ∈ V, max 0 (1 - c x*t)) ≤ 1 ↔ subsetThreshold V c ≤ t := by
  classical
  rw [sum_positiveParts, subsetThreshold, Finset.sup'_le_iff]
  have hs (J : Finset X) : (∑ x ∈ J, (1 - c x * t)) = (J.card : ℝ) - (∑ x ∈ J, c x)*t := by
    rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
    simp
  constructor
  · intro h J hJ
    have hsub := Finset.mem_powerset.mp hJ
    rcases J.eq_empty_or_nonempty with rfl | hne
    · simpa using ht
    rw [Nat.cast_sub (by have := Finset.card_pos.mpr hne; omega : 1 ≤ J.card), Nat.cast_one]
    apply (div_le_iff₀ (Finset.sum_pos (fun x hx => hc x (hsub hx)) hne)).mpr
    have hh := h J hsub
    rw [hs] at hh
    linarith
  · intro h J hJ
    rcases J.eq_empty_or_nonempty with rfl | hne
    · simp
    have hh := h J (Finset.mem_powerset.mpr hJ)
    rw [Nat.cast_sub (by have := Finset.card_pos.mpr hne; omega : 1 ≤ J.card), Nat.cast_one] at hh
    have hx := (div_le_iff₀ (Finset.sum_pos (fun x hj => hc x (hJ hj)) hne)).mp hh
    rw [hs]
    linarith

/-- Exact minimum error as a finite maximum of rational certificates determined solely by the
integer vertex multiplicities. Each certificate uses a subset's size and its total multiplicity. -/
theorem all_vertex_subset_isLeast {n : ℕ} [DecidableEq E] (hn : 0 < n) (k : Fin n → E)
    (hex : ∀ i, k i ∈ (keyHull k).extremePoints ℝ) :
    IsLeast (rowAchievable (vectorRow k) 1)
      (Real.sqrt (subsetThreshold (sites k) (fun x => ((keyFiber k x).card : ℝ)))) := by
  let c (x : E) : ℝ := (keyFiber k x).card
  let R := subsetThreshold (sites k) c
  have hc (x) (hx : x ∈ sites k) : 0 < c x := by
    dsimp [c]
    exact_mod_cast fiber_pos k ⟨x,hx⟩
  have hnonneg : 0 ≤ R := by
    have hmem : (∅ : Finset E) ∈ (sites k).powerset := Finset.mem_powerset.mpr (Finset.empty_subset _)
    have h := Finset.le_sup' (s := (sites k).powerset) (fun J => ((J.card-1 : ℕ) : ℝ) / ∑ x ∈ J, c x) hmem
    simpa [R, subsetThreshold] using h
  constructor
  · apply (all_vertex_width_iff hn k hex _).mpr
    refine ⟨Real.sqrt_nonneg _, ?_⟩
    change (∑ x ∈ sites k, max 0 (1 - c x * (Real.sqrt R)^2)) ≤ 1
    rw [Real.sq_sqrt hnonneg]
    exact (subset_threshold_iff (sites k) c hc R hnonneg).mpr le_rfl
  · intro ε hε
    obtain ⟨he, hb⟩ := (all_vertex_width_iff hn k hex ε).mp hε
    exact Real.sqrt_le_iff.mpr ⟨he, (subset_threshold_iff (sites k) c hc (ε^2) (sq_nonneg ε)).mp hb⟩

end

end SequenceOptim.Attention.UnequalSoftmaxMemory
