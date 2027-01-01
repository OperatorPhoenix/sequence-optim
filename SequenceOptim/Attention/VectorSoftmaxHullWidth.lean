import SequenceOptim.Attention.ScalarSoftmaxQueryWidth
import Mathlib.Analysis.Convex.KreinMilman
import Mathlib.Analysis.Convex.Topology
import Mathlib.Analysis.InnerProductSpace.Dual

/-!
# Convex-hull vertices determine one-number memory for vector-key softmax

Queries range over the full real key space. Each vertex of the finite key hull
is exposed by a ray. Interior keys may carry arbitrary independent values.
-/

namespace SequenceOptim.Attention.VectorSoftmaxHullWidth

open scoped BigOperators InnerProductSpace Topology
open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Attention.SoftmaxQueryWidth
open SequenceOptim.Attention.ScalarSoftmaxQueryWidth
open Filter Set

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- The row of a dot-product attention head for an arbitrary later vector query. -/
def vectorRow {n : ℕ} (k : Fin n → E) (q : E) : EuclideanSpace ℝ (Fin n) :=
  WithLp.toLp 2 (fun i => rowSoftmax (fun x j => inner ℝ x (k j)) q i)

omit [FiniteDimensional ℝ E] in
/-- Evaluation of the row is the scalar answer of dot-product softmax attention. -/
theorem vectorRow_answer {n : ℕ} (k : Fin n → E) (q : E) (v : EuclideanSpace ℝ (Fin n)) :
    inner ℝ (vectorRow k q) v =
      ∑ i, rowSoftmax (fun x j => inner ℝ x (k j)) q i * v i := by
  simp [PiLp.inner_apply, vectorRow, mul_comm]

/-- Convex hull of the public key locations. -/
abbrev keyHull {n : ℕ} (k : Fin n → E) := convexHull ℝ (range k)

omit [FiniteDimensional ℝ E] in
/-- Every vector query has a maximizing key at some vertex of the finite key hull. -/
theorem query_max_vertex {n : ℕ} (k : Fin n → E) (V : Finset E)
    (hV : (V : Set E) = (keyHull k).extremePoints ℝ) (hn : V.Nonempty) (q : E) :
    ∃ x ∈ V, ∀ i, inner ℝ q (k i) ≤ inner ℝ q x := by
  have hcompact := (finite_range k).isCompact_convexHull ℝ
  have heq := closure_convexHull_extremePoints hcompact (convex_convexHull ℝ (range k))
  rw [← hV, (V.finite_toSet.isClosed_convexHull ℝ).closure_eq] at heq
  obtain ⟨x, hx, hmax⟩ := V.exists_max_image (fun y => inner ℝ q y) hn
  refine ⟨x, hx, fun i => ?_⟩
  have hi : k i ∈ convexHull ℝ (V : Set E) := heq.symm ▸ subset_convexHull ℝ _ (mem_range_self i)
  exact convexHull_min (fun j hj => hmax j hj)
    (convex_halfSpace_le (innerₛₗ ℝ q).isLinear (inner ℝ q x)) hi

/-- A vector strictly separates a hull vertex from every different key location, even if several
positions carry the vertex key. -/
theorem vertex_exposing_query {n : ℕ} (k : Fin n → E) (x : E)
    (hx : x ∈ (keyHull k).extremePoints ℝ) :
    ∃ q : E, ∀ i, k i ≠ x → inner ℝ q (k i) < inner ℝ q x := by
  let other := range k \ {x}
  have hother : other ⊆ keyHull k \ {x} := fun y hy => ⟨subset_convexHull ℝ _ hy.1, hy.2⟩
  have hn : x ∉ convexHull ℝ other := fun he =>
    ((convex_convexHull ℝ (range k)).mem_extremePoints_iff_mem_sdiff_convexHull_sdiff.mp hx).2
      (convexHull_mono hother he)
  have hclosed := ((finite_range k).subset (sdiff_subset : other ⊆ range k)).isClosed_convexHull ℝ
  obtain ⟨L, r, hlo, hhi⟩ := geometric_hahn_banach_closed_point (convex_convexHull ℝ other) hclosed hn
  letI := FiniteDimensional.complete ℝ E
  refine ⟨(InnerProductSpace.toDual ℝ E).symm L, fun i hi => ?_⟩
  simp only [InnerProductSpace.toDual_symm_apply]
  exact (hlo (k i) (subset_convexHull ℝ _ ⟨mem_range_self i, hi⟩)).trans hhi

omit [FiniteDimensional ℝ E] in
private theorem vertex_ray {n : ℕ} (k : Fin n → E) (q : E) (t : ℝ) :
    vectorRow k (t • q) = scalarRow (fun i => inner ℝ q (k i)) t := by
  ext i
  simp [vectorRow, scalarRow, rowSoftmax, real_inner_smul_left]

/-- For vertices represented by single key positions, the exact linear one-number width depends
only on their count. Nonvertex key locations may be repeated arbitrarily. -/
theorem key_hull_one_number {n : ℕ} (k : Fin n → E) (V : Finset (Fin n))
    (hV : ∀ i, i ∈ V ↔ k i ∈ (keyHull k).extremePoints ℝ)
    (hu : ∀ i ∈ V, ∀ j, k j = k i → j = i) (hr : 2 ≤ V.card) :
    IsLeast (rowAchievable (vectorRow k) 1) (Real.sqrt (1 - 1 / V.card)) := by
  classical
  have hn := Finset.card_pos.mp (show 0 < V.card by omega)
  letI : Nonempty (Fin n) := ⟨hn.choose⟩
  have him : (↑(V.image k) : Set E) = (keyHull k).extremePoints ℝ := by
    ext x
    constructor
    · rintro hx
      obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp hx
      exact (hV i).mp hi
    · intro hx
      obtain ⟨i, rfl⟩ := extremePoints_convexHull_subset hx
      exact Finset.mem_image.mpr ⟨i, (hV i).mpr hx, rfl⟩
  apply exposed_modes_isLeast _ _ hr
  · intro q i
    exact (rowSoftmax_pos (fun x j => inner ℝ x (k j)) q i).le
  · intro q
    exact rowSoftmax_sum_one (fun x j => inner ℝ x (k j)) q
  · intro q
    obtain ⟨x, hx, hmax⟩ := query_max_vertex k (V.image k) him (hn.image _) q
    obtain ⟨j, hj, rfl⟩ := Finset.mem_image.mp hx
    exact ⟨j, hj, fun i => div_le_div_of_nonneg_right (Real.exp_le_exp.mpr (hmax i))
      (rowSoftmax_denom_pos (fun x j => inner ℝ x (k j)) q).le⟩
  · intro j hj
    obtain ⟨q, hq⟩ := vertex_exposing_query k (k j) ((hV j).mp hj)
    have htop := scalarRow_tendsto_max (fun i => inner ℝ q (k i)) j
      (fun i hi => hq i (fun he => hi (hu j hj i he)))
    apply mem_closure_of_tendsto htop
    exact Eventually.of_forall (fun t => ⟨t • q, vertex_ray k q t⟩)

/-- All value positions carrying the same public key location. -/
def keyFiber {n : ℕ} [DecidableEq E] (k : Fin n → E) (x : E) : Finset (Fin n) :=
  Finset.univ.filter (fun i => k i = x)

private theorem mode_coord {n : ℕ} (s : Finset (Fin n)) (i : Fin n) :
    modeSumDirection s i = if i ∈ s then 1 else 0 := by
  simp [modeSumDirection, vertex]

private theorem mode_inner {n : ℕ} (s : Finset (Fin n)) (v : EuclideanSpace ℝ (Fin n)) :
    inner ℝ (modeSumDirection s) v = ∑ i ∈ s, v i := by
  simp [modeSumDirection, sum_inner, vertex, EuclideanSpace.inner_single_left]

private theorem mode_norm_sq {n : ℕ} (s : Finset (Fin n)) : ‖modeSumDirection s‖ ^ 2 = s.card := by
  rw [← real_inner_self_eq_norm_sq, mode_inner]
  simp [mode_coord]

/-- A query ray exposing a repeated vertex converges to the uniform average on the entire fiber. -/
theorem vertex_fiber_limit {n : ℕ} [DecidableEq E] (k : Fin n → E) (x : E)
    (hx : x ∈ (keyHull k).extremePoints ℝ) :
    ((keyFiber k x).card : ℝ)⁻¹ • modeSumDirection (keyFiber k x) ∈ closure (range (vectorRow k)) := by
  obtain ⟨j, hj⟩ := extremePoints_convexHull_subset hx
  letI : Nonempty (Fin n) := ⟨j⟩
  obtain ⟨q, hq⟩ := vertex_exposing_query k x hx
  let z (i : Fin n) := inner ℝ q (k i)
  let zmax := inner ℝ q x
  let A := keyFiber k x
  have hp : 0 < A.card := Finset.card_pos.mpr ⟨j, by simpa [A, keyFiber] using hj⟩
  have hc : (A.card : ℝ) ≠ 0 := by exact_mod_cast hp.ne'
  let g (i : Fin n) (t : ℝ) := Real.exp (t * (z i - zmax))
  let u (i : Fin n) : ℝ := if k i = x then 1 else 0
  have hgi (i : Fin n) : Tendsto (g i) atTop (𝓝 (u i)) := by
    by_cases hi : k i = x
    · simp [g, u, z, zmax, hi]
    · have hh : Tendsto (fun t : ℝ => t * (z i - zmax)) atTop atBot :=
        tendsto_id.atTop_mul_const_of_neg (sub_neg.mpr (hq i hi))
      simpa only [g, u, if_neg hi, Function.comp_def] using Real.tendsto_exp_atBot.comp hh
  have hsum : ∑ i, u i = (A.card : ℝ) := by simp [u, A, keyFiber]
  have hd := tendsto_finsetSum Finset.univ (fun i _ => hgi i)
  rw [hsum] at hd
  have hshift : rowSoftmax (fun (t : ℝ) i => t * z i) = rowSoftmax (fun (t : ℝ) i => t * (z i - zmax)) :=
    (rowSoftmax_eq_iff _ _).mpr ⟨fun t => -(t * zmax), fun _ _ => by ring⟩
  have hlim : Tendsto (scalarRow z) atTop (𝓝 ((A.card : ℝ)⁻¹ • modeSumDirection A)) := by
    apply (PiLp.continuous_toLp 2 _).continuousAt.tendsto.comp
      (g := WithLp.toLp 2) (f := fun t i => rowSoftmax (fun (q : ℝ) j => q * z j) t i)
    apply tendsto_pi_nhds.mpr
    intro i
    rw [hshift]
    change Tendsto (fun t => g i t / (∑ j, g j t)) atTop (𝓝 ((A.card : ℝ)⁻¹ * modeSumDirection A i))
    rw [mode_coord]
    have hh := (hgi i).div hd hc
    simpa only [Pi.div_def, div_eq_inv_mul, Pi.mul_def, Pi.inv_def, u, A, keyFiber,
      Finset.mem_filter, Finset.mem_univ, true_and] using hh
  exact mem_closure_of_tendsto hlim (Eventually.of_forall (fun t => ⟨t • q, vertex_ray k q t⟩))

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] in
private theorem fiber_disjoint {n : ℕ} [DecidableEq E] (k : Fin n → E) (V : Finset E) :
    (V : Set E).PairwiseDisjoint (keyFiber k) := by
  intro x _ y _ hxy
  apply Finset.disjoint_left.mpr
  intro i hi hj
  exact hxy ((Finset.mem_filter.mp hi).2.symm.trans (Finset.mem_filter.mp hj).2)

private theorem fiber_projection_energy {n : ℕ} (s : Finset (Fin n)) (hs : 0 < s.card)
    (W : Submodule ℝ (EuclideanSpace ℝ (Fin n))) :
    ‖W.starProjection ((s.card : ℝ)⁻¹ • modeSumDirection s)‖^2 ≤
      (s.card : ℝ)⁻¹ * ∑ i ∈ s, ‖W.starProjection (vertex i)‖^2 := by
  have hpos : (0 : ℝ) < s.card := by exact_mod_cast hs
  rw [map_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity), mul_pow,
    modeSumDirection, map_sum]
  have hnorm := pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le s (fun i => W.starProjection (vertex i))) 2
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq s (fun _ => (1 : ℝ)) (fun i => ‖W.starProjection (vertex i)‖)
  simp only [one_mul, one_pow, Finset.sum_const, nsmul_eq_mul, mul_one] at hcs
  calc
    _ ≤ (s.card : ℝ)⁻¹ ^ 2 * ((s.card : ℝ) * ∑ i ∈ s, ‖W.starProjection (vertex i)‖ ^ 2) :=
      mul_le_mul_of_nonneg_left (hnorm.trans hcs) (sq_nonneg _)
    _ = _ := by field_simp

/-- The sharp one-number error when each of the r extreme locations is repeated c times.
Interior locations may have any multiplicity and carry independent values. -/
theorem equal_vertex_multiplicity {n : ℕ} [DecidableEq E] (k : Fin n → E) (V : Finset E)
    (hV : (V : Set E) = (keyHull k).extremePoints ℝ) (hr : 2 ≤ V.card)
    (c : ℕ) (hc : 0 < c) (hf : ∀ x ∈ V, (keyFiber k x).card = c) :
    IsLeast (rowAchievable (vectorRow k) 1) (Real.sqrt ((1 - 1 / V.card) / c)) := by
  let r : ℝ := V.card
  let d : ℝ := c
  let U := V.biUnion (keyFiber k)
  have hd : 0 < d := by dsimp [d]; exact_mod_cast hc
  have hr2 : 2 ≤ r := by dsimp [r]; exact_mod_cast hr
  have hr0 : 0 < r := by linarith
  have hU : (U.card : ℝ) = r*d := by
    have hb : U.card = V.card * c := by
      rw [show U.card = ∑ x ∈ V, (keyFiber k x).card from Finset.card_biUnion (fiber_disjoint k V)]
      calc
        _ = ∑ _x ∈ V, c := Finset.sum_congr rfl hf
        _ = _ := by simp
    change (U.card : ℝ) = (V.card : ℝ) * c
    exact_mod_cast hb
  have hnonnull := Finset.card_pos.mp (show 0 < V.card by omega)
  obtain ⟨x₀, hx₀⟩ := hnonnull
  obtain ⟨i₀, hi₀⟩ := Finset.card_pos.mp (show 0 < (keyFiber k x₀).card by rwa [hf x₀ hx₀])
  letI : Nonempty (Fin n) := ⟨i₀⟩
  have htarget : 0 ≤ (1 - 1/r)/d :=
    div_nonneg (sub_nonneg.mpr ((div_le_one hr0).mpr (by linarith))) hd.le
  constructor
  · refine ⟨LinearMap.pi (fun _ => innerₛₗ ℝ (modeSumDirection U)),
      fun z q => ((∑ i ∈ U, vectorRow k q i) / (r*d)) * z 0, ?_⟩
    intro v hv q
    let p := vectorRow k q
    let P := ∑ i ∈ U, p i
    obtain ⟨x, hx, hmax⟩ := query_max_vertex k V hV ⟨x₀,hx₀⟩ q
    obtain ⟨j, hj⟩ := Finset.card_pos.mp (show 0 < (keyFiber k x).card by rwa [hf x hx])
    have hjx := (Finset.mem_filter.mp hj).2
    have hp (i : Fin n) : 0 ≤ p i := (rowSoftmax_pos (fun z j => inner ℝ z (k j)) q i).le
    have hs : ∑ i, p i = 1 := rowSoftmax_sum_one (fun z j => inner ℝ z (k j)) q
    have hpi (i : Fin n) : p i ≤ p j := by
      apply div_le_div_of_nonneg_right (Real.exp_le_exp.mpr ?_)
        (rowSoftmax_denom_pos (fun z j => inner ℝ z (k j)) q).le
      simpa [hjx] using hmax i
    have hen : ‖p‖ ^ 2 ≤ p j := by
      rw [EuclideanSpace.real_norm_sq_eq]
      calc
        _ ≤ ∑ i, p i * p j := Finset.sum_le_sum (fun i _ => by
          rw [sq]; exact mul_le_mul_of_nonneg_left (hpi i) (hp i))
        _ = _ := by rw [← Finset.sum_mul, hs, one_mul]
    have htot : P ≤ 1 := hs ▸ Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ U) (fun i _ _ => hp i)
    have hmass : d * p j ≤ P := by
      have hclass (i : Fin n) (hi : i ∈ keyFiber k x) : p i = p j := by
        change Real.exp (inner ℝ q (k i)) / _ = Real.exp (inner ℝ q (k j)) / _
        rw [(Finset.mem_filter.mp hi).2, hjx]
      calc
        _ = ∑ _i ∈ keyFiber k x, p j := by simp [hf _ hx, d]
        _ = ∑ i ∈ keyFiber k x, p i := Finset.sum_congr rfl (fun i hi => (hclass i hi).symm)
        _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_biUnion_of_mem (keyFiber k) hx)
          (fun i _ _ => hp i)
    have hm2 := pow_le_pow_left₀ (mul_nonneg hd.le (hp j)) hmass 2
    have hs1 := hmass.trans htot
    have hprod := mul_nonneg (sub_nonneg.mpr hs1) (show 0 ≤ r - 1 - d * p j by linarith)
    have herr : ‖p - (P/(r*d)) • modeSumDirection U‖ ^ 2 ≤ (1 - 1/r)/d := by
      rw [norm_sub_sq_real, real_inner_smul_right, real_inner_comm (modeSumDirection U) p,
        mode_inner, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs, mode_norm_sq, hU]
      change ‖p‖ ^ 2 - 2 * (P/(r*d)*P) + (P/(r*d))^2*(r*d) ≤ _
      have heq : 2 * (P/(r*d)*P) - (P/(r*d))^2*(r*d) = P^2 / (r*d) := by field_simp; ring
      rw [show ‖p‖^2 - 2 * (P/(r*d)*P) + (P/(r*d))^2*(r*d) =
        ‖p‖^2 - P^2/(r*d) by linarith]
      field_simp
      nlinarith [mul_le_mul_of_nonneg_right hen (mul_nonneg hr0.le hd.le)]
    change |(P/(r*d)) * inner ℝ (modeSumDirection U) v - inner ℝ p v| ≤ _
    rw [← real_inner_smul_left, abs_sub_comm, ← inner_sub_left]
    have hn : ‖p - (P/(r*d)) • modeSumDirection U‖ ≤ Real.sqrt ((1-1/r)/d) :=
      le_of_sq_le_sq (by rwa [Real.sq_sqrt htarget]) (Real.sqrt_nonneg _)
    exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul_of_nonneg_left hv (norm_nonneg _)).trans
      (by simpa only [mul_one] using hn))
  · intro ε hε
    obtain ⟨W, hdim, hW⟩ := (rowAchievable_iff_subspace _ _ _).mp hε
    let u (x : E) := d⁻¹ • modeSumDirection (keyFiber k x)
    have hclosed : IsClosed {v : EuclideanSpace ℝ (Fin n) | ‖v - W.starProjection v‖ ≤ ε} :=
      isClosed_le (continuous_id.sub W.starProjection.continuous).norm continuous_const
    have hh := closure_minimal (by rintro _ ⟨q,rfl⟩; exact hW q :
      range (vectorRow k) ⊆ {v | ‖v - W.starProjection v‖ ≤ ε}) hclosed
    have hres (x) (hx : x ∈ V) : ‖Wᗮ.starProjection (u x)‖ ≤ ε := by
      have hxc : x ∈ (keyHull k).extremePoints ℝ := hV ▸ hx
      have hlim := vertex_fiber_limit k x hxc
      rw [hf x hx] at hlim
      have hb : ‖u x - W.starProjection (u x)‖ ≤ ε := hh hlim
      have hsplit := W.starProjection_add_starProjection_orthogonal (u x)
      rwa [sub_eq_of_eq_add' hsplit.symm] at hb
    have he := (norm_nonneg _).trans (hres x₀ hx₀)
    have hnorm (x) (hx : x ∈ V) : ‖u x‖ ^ 2 = d⁻¹ := by
      simp only [u, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hd), mul_pow,
        mode_norm_sq, hf x hx]
      change d⁻¹ ^ 2 * d = d⁻¹
      field_simp
    have hvis (x) (hx : x ∈ V) : d⁻¹ - ε^2 ≤ ‖W.starProjection (u x)‖^2 := by
      have hx₁ := W.norm_sq_eq_add_norm_sq_starProjection (u x)
      rw [hnorm x hx] at hx₁
      have hx₂ := pow_le_pow_left₀ (norm_nonneg _) (hres x hx) 2
      linarith
    have hbound : (∑ x ∈ V, ‖W.starProjection (u x)‖^2) ≤ d⁻¹ := by
      calc
        _ ≤ ∑ x ∈ V, d⁻¹ * ∑ i ∈ keyFiber k x, ‖W.starProjection (vertex i)‖^2 :=
          Finset.sum_le_sum (fun x hx => by
            have hfe := fiber_projection_energy (keyFiber k x) (by rwa [hf x hx] : 0 < _) W
            rw [hf x hx] at hfe
            exact hfe)
        _ = d⁻¹ * ∑ i ∈ U, ‖W.starProjection (vertex i)‖^2 := by
          rw [← Finset.mul_sum, Finset.sum_biUnion (fiber_disjoint k V)]
        _ ≤ d⁻¹ * ∑ i, ‖W.starProjection (vertex i)‖^2 :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ U)
            (fun i _ _ => sq_nonneg _)) (inv_nonneg.mpr hd.le)
        _ ≤ d⁻¹ := by
          rw [vertex_projection_energy]
          simpa only [mul_one] using mul_le_mul_of_nonneg_left (show (Module.finrank ℝ W : ℝ) ≤ 1 by
            exact_mod_cast hdim) (inv_nonneg.mpr hd.le)
    have htot := (Finset.sum_le_sum hvis).trans hbound
    simp only [Finset.sum_const, nsmul_eq_mul] at htot
    change r * (d⁻¹ - ε^2) ≤ d⁻¹ at htot
    apply Real.sqrt_le_iff.mpr ⟨he, ?_⟩
    change (1 - 1/r) / d ≤ ε^2
    rw [inv_eq_one_div] at htot
    field_simp at htot ⊢
    linarith

end

end SequenceOptim.Attention.VectorSoftmaxHullWidth
