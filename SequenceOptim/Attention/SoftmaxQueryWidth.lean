import SequenceOptim.Attention.SoftmaxSingularWidth
import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional

/-!
# Worst individual delayed-query error

For an arbitrary family of scalar linear queries on a Euclidean ball, the optimal
error of fixed linear information is its largest hidden row projection.
-/

namespace SequenceOptim.Attention.SoftmaxQueryWidth

open scoped BigOperators InnerProductSpace
open SequenceOptim.Foundations.AttentionIntrinsicGauge

noncomputable section

variable {Q E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- Thresholds attainable when the decoder receives a stored code and a subsequent query. -/
def rowAchievable (rows : Q → E) (m : ℕ) : Set ℝ :=
  {ε | ∃ (S : E →ₗ[ℝ] (Fin m → ℝ)) (D : (Fin m → ℝ) → Q → ℝ),
    ∀ v, ‖v‖ ≤ 1 → ∀ q, |D (S v) q - inner ℝ (rows q) v| ≤ ε}

/-- For each query the discarded component of its row gives exactly the unavoidable error. -/
theorem fixed_encoder_iff (rows : Q → E) {m : ℕ} (S : E →ₗ[ℝ] (Fin m → ℝ)) (ε : ℝ) :
    (∃ D : (Fin m → ℝ) → Q → ℝ, ∀ v, ‖v‖ ≤ 1 → ∀ q, |D (S v) q - inner ℝ (rows q) v| ≤ ε) ↔
    ∀ q, ‖(LinearMap.ker S).starProjection (rows q)‖ ≤ ε := by
  let K := LinearMap.ker S
  constructor
  · rintro ⟨D, h⟩ q
    let a := rows q
    let p := K.starProjection a
    have he : 0 ≤ ε := (abs_nonneg _).trans (h 0 (by simp) q)
    by_cases hz : p = 0
    · change ‖p‖ ≤ ε
      simpa [hz] using he
    have hp : p ∈ K := (K.orthogonalProjectionOnto a).property
    have hpa : inner ℝ a p = ‖p‖ ^ 2 := by
      have hx := K.starProjection_inner_eq_zero a p hp
      rw [inner_sub_left] at hx
      change inner ℝ a p - inner ℝ p p = 0 at hx
      rwa [real_inner_self_eq_norm_sq, sub_eq_zero] at hx
    let v := ‖p‖⁻¹ • p
    have hv : ‖v‖ = 1 := by simp [v, norm_smul, hz]
    have hSv : S v = 0 := K.smul_mem _ hp
    have hav : inner ℝ a v = ‖p‖ := by
      rw [show v = ‖p‖⁻¹ • p from rfl, real_inner_smul_right, hpa]
      field_simp [norm_ne_zero_iff.mpr hz]
    have h₁ := h v hv.le q
    have h₂ := h (-v) (by simpa using hv.le) q
    change |D (S v) q - inner ℝ a v| ≤ ε at h₁
    change |D (S (-v)) q - inner ℝ a (-v)| ≤ ε at h₂
    rw [hSv, hav, abs_le] at h₁
    rw [map_neg, hSv, neg_zero, inner_neg_right, hav, abs_le] at h₂
    change ‖p‖ ≤ ε
    linarith [h₁.1, h₂.2]
  · intro h
    let D (z : Fin m → ℝ) (q : Q) := inner ℝ (rows q - K.starProjection (rows q)) (Function.invFun S z)
    refine ⟨D, ?_⟩
    intro v hv q
    have hk : Function.invFun S (S v) - v ∈ K := by
      change S (_ - v) = 0
      rw [map_sub, Function.apply_invFun_apply (f := S) (a := v), sub_self]
    have hd : D (S v) q = inner ℝ (rows q - K.starProjection (rows q)) v := by
      have hx := K.starProjection_inner_eq_zero (rows q) _ hk
      rwa [inner_sub_right, sub_eq_zero] at hx
    rw [hd, inner_sub_left, sub_sub_cancel_left, abs_neg]
    exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul_of_nonneg_left hv (norm_nonneg _)).trans
      (by simpa only [mul_one] using h q))

/-- Optimizing over all width-m summaries is exactly approximating the entire row family by
a single subspace of dimension at most m. The query type may be infinite. -/
theorem rowAchievable_iff_subspace (rows : Q → E) (m : ℕ) (ε : ℝ) :
    ε ∈ rowAchievable rows m ↔ ∃ W : Submodule ℝ E, Module.finrank ℝ W ≤ m ∧
      ∀ q, ‖rows q - W.starProjection (rows q)‖ ≤ ε := by
  constructor
  · rintro ⟨S, D, h⟩
    let K := LinearMap.ker S
    have hr := S.finrank_range_add_finrank_ker
    have hc := K.finrank_add_finrank_orthogonal
    have hd := S.range.finrank_le
    rw [Module.finrank_fin_fun] at hd
    refine ⟨Kᗮ, by dsimp [K] at *; omega, ?_⟩
    intro q
    have he : rows q - Kᗮ.starProjection (rows q) = K.starProjection (rows q) := by
      rw [sub_eq_iff_eq_add]
      exact (K.starProjection_add_starProjection_orthogonal _).symm
    rw [he]
    exact (fixed_encoder_iff rows S ε).mp ⟨D, h⟩ q
  · rintro ⟨W, hw, h⟩
    obtain ⟨A, hi⟩ : ∃ A : W →ₗ[ℝ] (Fin m → ℝ), Function.Injective A :=
      finrank_le_iff_exists_linearMap.mp (by simpa using hw)
    let S := A.comp W.orthogonalProjectionOnto.toLinearMap
    have hk : LinearMap.ker S = Wᗮ := by
      rw [show LinearMap.ker S = LinearMap.ker W.orthogonalProjectionOnto.toLinearMap from
        LinearMap.ker_comp_of_ker_eq_bot _ (LinearMap.ker_eq_bot.mpr hi)]
      exact W.ker_orthogonalProjectionOnto
    obtain ⟨D, hD⟩ := (fixed_encoder_iff rows S ε).mpr (by
      intro q
      rw [hk]
      have he : Wᗮ.starProjection (rows q) = rows q - W.starProjection (rows q) := by
        apply eq_sub_of_add_eq'
        exact W.starProjection_add_starProjection_orthogonal _
      simpa only [he] using h q)
    exact ⟨S, D, hD⟩

/-- Public standard coordinate keys let a vector query set its logits independently. -/
def freeRows (n : ℕ) (q : Fin n → ℝ) : EuclideanSpace ℝ (Fin n) :=
  WithLp.toLp 2 (fun i => rowSoftmax (fun (u : Fin n → ℝ) j => u j) q i)

/-- Coordinate queries are the limiting free-logit rows. -/
def vertex {n : ℕ} (i : Fin n) : EuclideanSpace ℝ (Fin n) := EuclideanSpace.single i 1

private theorem vertex_apply {n : ℕ} (i j : Fin n) :
    vertex i j = if j = i then 1 else 0 := by simp [vertex, PiLp.single_apply, eq_comm]

private theorem vertex_inner {n : ℕ} (v : EuclideanSpace ℝ (Fin n)) (i : Fin n) :
    inner ℝ (vertex i) v = v i := by simp [vertex, EuclideanSpace.inner_single_left]

theorem freeRows_inner {n : ℕ} (q : Fin n → ℝ) (v : EuclideanSpace ℝ (Fin n)) :
    inner ℝ (freeRows n q) v = ∑ i, rowSoftmax (fun (u : Fin n → ℝ) j => u j) q i * v i := by
  simp [PiLp.inner_apply, freeRows, mul_comm]

private theorem vertex_limiting_bound {n : ℕ} (i : Fin n)
    (K : Submodule ℝ (EuclideanSpace ℝ (Fin n))) {ε : ℝ}
    (h : ∀ q, ‖K.starProjection (freeRows n q)‖ ≤ ε) : ‖K.starProjection (vertex i)‖ ≤ ε := by
  let ones : EuclideanSpace ℝ (Fin n) := WithLp.toLp 2 (fun _ => 1)
  let curve (t : ℝ) := (1 / (1 + n * t)) • (vertex i + t • ones)
  have ha (t : ℝ) (ht : 0 < t) : ∃ q, freeRows n q = curve t := by
    let q (j : Fin n) := Real.log ((if j = i then 1 else 0) + t)
    have hcoord (j : Fin n) : Real.exp (q j) = (if j = i then 1 else 0) + t :=
      Real.exp_log (by split_ifs <;> positivity)
    refine ⟨q, ?_⟩
    ext j
    change Real.exp (q j) / (∑ a, Real.exp (q a)) =
      (1 / (1 + n * t)) * (vertex i j + t * 1)
    simp only [hcoord, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, vertex_apply, mul_one]
    ring
  have hc : ContinuousAt curve 0 := by
    dsimp [curve]
    fun_prop (disch := norm_num)
  have hlim := (K.starProjection.continuous.continuousAt.comp hc).norm.tendsto
  change Filter.Tendsto (fun t => ‖K.starProjection (curve t)‖) _ _ at hlim
  have hz : curve 0 = vertex i := by simp [curve]
  have hh : ‖K.starProjection (curve 0)‖ ≤ ε := by
    apply le_of_tendsto (hlim.mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0)))
    filter_upwards [self_mem_nhdsWithin] with t ht
    obtain ⟨q, he⟩ := ha t ht
    simpa only [← he] using h q
  rwa [hz] at hh

/-- Every softmax row is a convex combination of coordinate queries. Conversely, individual
coordinate queries can be approached by finite logits. They yield the same error thresholds. -/
theorem freeRows_iff_vertices {n m : ℕ} (hn : 0 < n) (ε : ℝ) :
    ε ∈ rowAchievable (freeRows n) m ↔ ε ∈ rowAchievable (@vertex n) m := by
  letI : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  constructor
  · rintro ⟨S, D, h⟩
    have hp := (fixed_encoder_iff _ S ε).mp ⟨D, h⟩
    obtain ⟨D', hD'⟩ := (fixed_encoder_iff vertex S ε).mpr (fun i => vertex_limiting_bound i _ hp)
    exact ⟨S, D', hD'⟩
  · rintro ⟨S, D, h⟩
    let w (q : Fin n → ℝ) (i : Fin n) := rowSoftmax (fun (u : Fin n → ℝ) j => u j) q i
    have hw (q : Fin n → ℝ) (i : Fin n) : 0 ≤ w q i := by dsimp [w, rowSoftmax]; positivity
    have hsum (q : Fin n → ℝ) : ∑ i, w q i = 1 := by
      dsimp [w, rowSoftmax]
      rw [← Finset.sum_div, div_self (by positivity)]
    refine ⟨S, fun z q => ∑ i, w q i * D z i, ?_⟩
    intro v hv q
    rw [freeRows_inner]
    change |(∑ i, w q i * D (S v) i) - ∑ i, w q i * v i| ≤ ε
    rw [← Finset.sum_sub_distrib]
    calc
      _ ≤ ∑ i, |w q i * D (S v) i - w q i * v i| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, w q i * ε := Finset.sum_le_sum (fun i _ => by
        rw [← mul_sub, abs_mul, abs_of_nonneg (hw q i)]
        exact mul_le_mul_of_nonneg_left (by simpa only [vertex_inner] using h v hv i) (hw q i))
      _ = ε := by rw [← Finset.sum_mul, hsum, one_mul]

/-- Projection energy summed over all coordinate directions is the dimension of the subspace. -/
theorem vertex_projection_energy {n : ℕ} (K : Submodule ℝ (EuclideanSpace ℝ (Fin n))) :
    ∑ i, ‖K.starProjection (vertex i)‖ ^ 2 = Module.finrank ℝ K := by
  let b := stdOrthonormalBasis ℝ K
  calc
    _ = ∑ i : Fin n, ∑ j : Fin (Module.finrank ℝ K), ((b j : EuclideanSpace ℝ (Fin n)) i) ^ 2 := by
      apply Finset.sum_congr rfl
      intro i _
      change ‖K.orthogonalProjectionOnto (vertex i)‖ ^ 2 = _
      rw [← b.sum_sq_inner_left]
      simp only [Submodule.inner_orthogonalProjectionOnto_eq_of_mem_right, vertex_inner]
    _ = ∑ j : Fin (Module.finrank ℝ K), ‖(b j : EuclideanSpace ℝ (Fin n))‖ ^ 2 := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro j _
      exact (EuclideanSpace.real_norm_sq_eq _).symm
    _ = _ := by
      change (∑ j : Fin (Module.finrank ℝ K), ‖b j‖ ^ 2) = _
      simp [b.orthonormal.norm_eq_one]

/-- For unrestricted queries against standard coordinate keys, every width-m encoder pays the
coordinate-width lower bound, even allowing arbitrary nonlinear decoders and unbounded logits. -/
theorem freeRows_trace_floor {n m : ℕ} (hn : 0 < n) {ε : ℝ} (h : ε ∈ rowAchievable (freeRows n) m) :
    Real.sqrt (1 - (m : ℝ) / n) ≤ ε := by
  obtain ⟨S, D, hD⟩ := (freeRows_iff_vertices hn ε).mp h
  let K := LinearMap.ker S
  have hp := (fixed_encoder_iff vertex S ε).mp ⟨D, hD⟩
  have he := (norm_nonneg _).trans (hp ⟨0, hn⟩)
  have htr : (Module.finrank ℝ K : ℝ) ≤ n * ε ^ 2 := by
    rw [← vertex_projection_energy]
    calc
      _ ≤ ∑ _ : Fin n, ε ^ 2 := Finset.sum_le_sum (fun i _ => pow_le_pow_left₀ (norm_nonneg _) (hp i) 2)
      _ = _ := by simp
  have hr := S.finrank_range_add_finrank_ker
  have hdim := S.range.finrank_le
  simp only [Module.finrank_fin_fun, finrank_euclideanSpace_fin] at hr hdim
  have hnk : n ≤ m + Module.finrank ℝ K := by dsimp [K]; omega
  have hh : (n : ℝ) ≤ m + (Module.finrank ℝ K : ℝ) := by exact_mod_cast hnk
  apply (Real.sqrt_le_iff).mpr
  refine ⟨he, ?_⟩
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  field_simp [hn'.ne']
  nlinarith

private def flatUnit (n : ℕ) : EuclideanSpace ℝ (Fin n) :=
  WithLp.toLp 2 (fun _ => (Real.sqrt n)⁻¹)

private theorem flatUnit_norm {n : ℕ} (hn : 0 < n) : ‖flatUnit n‖ = 1 := by
  have hp : (0 : ℝ) < n := by exact_mod_cast hn
  have he := EuclideanSpace.real_norm_sq_eq (flatUnit n)
  simp only [flatUnit, WithLp.ofLp_toLp, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, inv_pow, Real.sq_sqrt hp.le, mul_inv_cancel₀ hp.ne'] at he
  change ‖flatUnit n‖ ^ 2 = 1 at he
  nlinarith [norm_nonneg (flatUnit n)]

private theorem flat_projection_norm {n : ℕ} (hn : 0 < n) (i : Fin n) :
    ‖(ℝ ∙ flatUnit n).starProjection (vertex i)‖ = 1 / Real.sqrt n := by
  rw [Submodule.starProjection_unit_singleton ℝ (flatUnit_norm hn), norm_smul, flatUnit_norm hn,
    mul_one, real_inner_comm, vertex_inner]
  simp [flatUnit, one_div, Real.sqrt_nonneg]

/-- With one hidden direction, subtracting the common value component attains the lower bound
for the entire continuum of free-logit queries. -/
theorem freeRows_codimension_one {n : ℕ} (hn : 0 < n) :
    IsLeast (rowAchievable (freeRows n) (n - 1)) (1 / Real.sqrt n) := by
  let L := ℝ ∙ flatUnit n
  have hp : (0 : ℝ) < n := by exact_mod_cast hn
  have hL : Module.finrank ℝ L = 1 := finrank_span_singleton (by
    intro hz
    have hu := flatUnit_norm hn
    rw [hz, norm_zero] at hu
    norm_num at hu)
  constructor
  · apply (freeRows_iff_vertices hn _).mpr
    apply (rowAchievable_iff_subspace _ _ _).mpr
    have hd := L.finrank_add_finrank_orthogonal
    rw [finrank_euclideanSpace_fin, hL] at hd
    refine ⟨Lᗮ, by omega, ?_⟩
    intro i
    have he : vertex i - Lᗮ.starProjection (vertex i) = L.starProjection (vertex i) :=
      sub_eq_of_eq_add (L.starProjection_add_starProjection_orthogonal _).symm
    rw [he]
    exact (flat_projection_norm hn i).le
  · intro ε hε
    have hl := freeRows_trace_floor hn hε
    have hv : Real.sqrt (1 - ((n - 1 : ℕ) : ℝ) / n) = 1 / Real.sqrt n := by
      rw [Nat.cast_sub (by omega : 1 ≤ n), Nat.cast_one, one_div, ← Real.sqrt_inv]
      congr 1
      field_simp
      ring
    rwa [hv] at hl

/-- One stored number for all independently settable logits is optimally the common component.
Each vertex loses squared length `1-1/n` after projection onto that line. -/
theorem freeRows_one_number {n : ℕ} (hn : 0 < n) :
    IsLeast (rowAchievable (freeRows n) 1) (Real.sqrt (1 - 1 / n)) := by
  let L := ℝ ∙ flatUnit n
  have hp : (0 : ℝ) < n := by exact_mod_cast hn
  have hn1 : 1 ≤ (n : ℝ) := by exact_mod_cast hn
  have hs := Real.sqrt_pos.mpr hp
  have hsq := Real.sq_sqrt hp.le
  constructor
  · apply (freeRows_iff_vertices hn _).mpr
    apply (rowAchievable_iff_subspace _ _ _).mpr
    have hL : Module.finrank ℝ L ≤ 1 := by
      simpa using (finrank_span_le_card ({flatUnit n} : Set (EuclideanSpace ℝ (Fin n))))
    refine ⟨L, hL, ?_⟩
    intro i
    have he := L.norm_sq_eq_add_norm_sq_starProjection (vertex i)
    have hflat : ‖L.starProjection (vertex i)‖ = 1 / Real.sqrt n := flat_projection_norm hn i
    have hvis : ‖vertex i‖ = 1 := by simp [vertex]
    rw [hvis, hflat] at he
    have hres : vertex i - L.starProjection (vertex i) = Lᗮ.starProjection (vertex i) :=
      sub_eq_of_eq_add' (L.starProjection_add_starProjection_orthogonal _).symm
    rw [hres]
    apply le_of_sq_le_sq _ (Real.sqrt_nonneg _)
    rw [Real.sq_sqrt (sub_nonneg.mpr ((div_le_one hp).mpr hn1))]
    rw [div_pow, hsq, one_pow] at he
    linarith
  · intro ε hε
    simpa using freeRows_trace_floor hn hε

open SoftmaxSingularWidth in
/-- The earlier fixed two-key head has sharp individual error `1/(2√2)` for one stored scalar. -/
theorem two_key_individual_isLeast :
    IsLeast {ε : ℝ | ∃ (S : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] (Fin 1 → ℝ))
      (D : (Fin 1 → ℝ) → Fin 2 → ℝ), ∀ v, ‖v‖ ≤ 1 → ∀ i,
      |D (S v) i - twoKeyResponse v i| ≤ ε} (1 / (2 * Real.sqrt 2)) := by
  have hs := Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 2)
  have hh := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  constructor
  · let a : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] ℝ :=
      (EuclideanSpace.proj 0).toLinearMap + (EuclideanSpace.proj 1).toLinearMap
    refine ⟨LinearMap.pi (fun _ => a), fun z _ => z 0 / 2, ?_⟩
    intro v hv i
    have hv2 : v 0 ^ 2 + v 1 ^ 2 ≤ 1 := by
      have hb := pow_le_pow_left₀ (norm_nonneg v) hv 2
      simpa only [one_pow, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two] using hb
    have hlog : Real.exp (Real.log 3) = 3 := Real.exp_log (by norm_num)
    apply le_of_sq_le_sq _ (by positivity)
    rw [sq_abs, div_pow, mul_pow, hh]
    change ((v 0 + v 1) / 2 - twoKeyResponse v i) ^ 2 ≤ _
    fin_cases i <;>
      simp [twoKeyResponse, Matrix.toEuclideanLin, Matrix.toLpLin_apply, SoftmaxQueryRank.weights,
        rowSoftmax, Fin.sum_univ_two, Real.exp_neg, hlog] <;> nlinarith [sq_nonneg (v 0 + v 1)]
  · rintro ε ⟨S, D, h⟩
    have he := (abs_nonneg _).trans (h 0 (by simp) 0)
    have hu : Real.sqrt 2 * ε ∈ achievable twoKeyResponse 1 := by
      refine ⟨S, fun z => WithLp.toLp 2 (D z), ?_⟩
      intro v hv
      apply le_of_sq_le_sq _ (mul_nonneg hs.le he)
      rw [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, mul_pow, hh]
      have h0 := pow_le_pow_left₀ (abs_nonneg _) (h v hv 0) 2
      have h1 := pow_le_pow_left₀ (abs_nonneg _) (h v hv 1) 2
      rw [sq_abs] at h0 h1
      change (D (S v) 0 - twoKeyResponse v 0)^2 + (D (S v) 1 - twoKeyResponse v 1)^2 ≤ _
      linarith
    have hl := two_key_one_scalar_isLeast.2 hu
    apply (div_le_iff₀ (by positivity : 0 < 2 * Real.sqrt 2)).mpr
    linarith

/-- When the number of possible values is a multiple of the storage width, disjoint equal-sized
group means are minimax optimal for the entire family of independent-logit softmax queries. -/
theorem freeRows_equal_groups (m k : ℕ) (hm : 0 < m) (hk : 0 < k) :
    IsLeast (rowAchievable (freeRows (m*k)) m) (Real.sqrt (1 - 1 / k)) := by
  let e : Fin m × Fin k ≃ Fin (m*k) := finProdFinEquiv
  let row (g : Fin m) : EuclideanSpace ℝ (Fin (m*k)) := WithLp.toLp 2
    (fun i => if (e.symm i).1 = g then (k : ℝ)⁻¹ else 0)
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  have hm' : (0 : ℝ) < m := by exact_mod_cast hm
  have hr (g : Fin m) : ‖row g‖ ^ 2 = (k : ℝ)⁻¹ := by
    rw [EuclideanSpace.real_norm_sq_eq, ← e.sum_comp]
    simp only [row, Equiv.symm_apply_apply, Fintype.sum_prod_type]
    simp
    field_simp
  constructor
  · apply (freeRows_iff_vertices (Nat.mul_pos hm hk) _).mpr
    refine ⟨LinearMap.pi (fun g => innerₛₗ ℝ (row g)), fun z i => z (e.symm i).1, ?_⟩
    intro v hv i
    let g := (e.symm i).1
    change |inner ℝ (row g) v - inner ℝ (vertex i) v| ≤ _
    rw [← inner_sub_left]
    have ha : ‖row g - vertex i‖ ^ 2 = 1 - 1 / k := by
      rw [norm_sub_sq_real, hr, real_inner_comm, vertex_inner]
      have hi : row g i = (k : ℝ)⁻¹ := by simp [row, g]
      simp [hi, vertex, one_div]
      ring
    have hb : ‖row g - vertex i‖ = Real.sqrt (1 - 1 / k) := by
      rw [← ha, Real.sqrt_sq (norm_nonneg _)]
    exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul_of_nonneg_left hv (norm_nonneg _)).trans
      (by simpa only [mul_one] using hb.le))
  · intro ε hε
    have hl := freeRows_trace_floor (Nat.mul_pos hm hk) hε
    have hh : (m : ℝ) / ((m*k : ℕ) : ℝ) = 1 / k := by push_cast; field_simp
    rwa [hh] at hl

end

end SequenceOptim.Attention.SoftmaxQueryWidth
