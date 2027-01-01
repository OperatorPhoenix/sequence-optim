import SequenceOptim.Attention.SoftmaxQueryRank
import Mathlib.Analysis.InnerProductSpace.SingularValues

/-!
# Sharp Euclidean errors for a linear summary and arbitrary decoder

For a fixed linear response operator, the least uniform error on the unit ball
equals its first discarded singular value. The decoder may be arbitrary.
-/

namespace SequenceOptim.Attention.SoftmaxSingularWidth

open scoped BigOperators
open SequenceOptim.Attention.SoftmaxQueryRank
open SequenceOptim.Foundations

noncomputable section

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]

private abbrev basis (T : E →ₗ[ℝ] F) :=
  T.isSymmetric_adjoint_comp_self.eigenvectorBasis rfl

private def coords (T : E →ₗ[ℝ] F) : E ≃ₗ[ℝ] (Fin (Module.finrank ℝ E) → ℝ) :=
  (basis T).repr.toLinearEquiv.trans (WithLp.linearEquiv 2 ℝ _)

private theorem norm_energy (T : E →ₗ[ℝ] F) (v : E) :
    ‖v‖ ^ 2 = ∑ i, (coords T v i) ^ 2 := by
  change ‖v‖ ^ 2 = ∑ i, ((basis T).repr v i) ^ 2
  simpa only [LinearIsometryEquiv.norm_map] using EuclideanSpace.real_norm_sq_eq ((basis T).repr v)

private theorem response_energy (T : E →ₗ[ℝ] F) (v : E) :
    ‖T v‖ ^ 2 = ∑ i : Fin (Module.finrank ℝ E), T.singularValues i ^ 2 * (coords T v i) ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, ← T.adjoint_inner_right v (T v),
    ← (basis T).repr.inner_map_map, PiLp.inner_apply]
  apply Finset.sum_congr rfl
  intro i _
  change inner ℝ ((basis T).repr v i)
    ((basis T).repr ((T.adjoint.comp T) v) i) = _
  rw [T.isSymmetric_adjoint_comp_self.eigenvectorBasis_apply_self_apply rfl v i,
    ← T.sq_singularValues_fin rfl i, Real.inner_apply]
  change (basis T).repr v i * (T.singularValues i ^ 2 * (basis T).repr v i) =
    T.singularValues i ^ 2 * ((basis T).repr v i) ^ 2
  ring

private def resize (a b : ℕ) : (Fin a → ℝ) →ₗ[ℝ] (Fin b → ℝ) :=
  LinearMap.pi fun i => if h : i.val < a then LinearMap.proj ⟨i.val, h⟩ else 0

private theorem resize_apply (a b : ℕ) (x : Fin a → ℝ) (i : Fin b) :
    resize a b x i = if h : i.val < a then x ⟨i.val, h⟩ else 0 := by
  by_cases h : i.val < a <;> simp [resize, h]

/-- Retaining leading right-singular coordinates has the stated error even with a linear decoder. -/
theorem linear_spectral_attainment (T : E →ₗ[ℝ] F) (m : ℕ) :
    ∃ (S : E →ₗ[ℝ] (Fin m → ℝ)) (D : (Fin m → ℝ) →ₗ[ℝ] F),
      ∀ v, ‖D (S v) - T v‖ ≤ T.singularValues m * ‖v‖ := by
  let n := Module.finrank ℝ E
  let c := coords T
  refine ⟨(resize n m).comp c.toLinearMap, T.comp (c.symm.toLinearMap.comp (resize m n)), ?_⟩
  intro v
  let w := c.symm (resize m n (resize n m (c v))) - v
  change ‖T (c.symm _) - T v‖ ≤ _
  rw [← map_sub]
  change ‖T w‖ ≤ _
  apply le_of_sq_le_sq _ (mul_nonneg (T.singularValues_nonneg _) (norm_nonneg _))
  rw [response_energy, mul_pow, norm_energy T v, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  have hw : coords T w i = resize m n (resize n m (c v)) i - c v i := by
    change c (c.symm _ - v) i = _
    rw [map_sub, LinearEquiv.apply_symm_apply, Pi.sub_apply]
  rw [hw, resize_apply]
  by_cases hi : i.val < m
  · rw [dif_pos hi, resize_apply, dif_pos (show (⟨i.val, hi⟩ : Fin m).val < n from i.isLt)]
    change T.singularValues i ^ 2 * (c v i - c v i) ^ 2 ≤ _
    rw [sub_self, zero_pow (by decide : 2 ≠ 0), mul_zero]
    exact mul_nonneg (sq_nonneg _) (sq_nonneg _)
  · simp only [hi, dite_false, zero_sub, even_two.neg_pow]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (T.singularValues_nonneg i)
      (T.singularValues_antitone (Nat.le_of_not_lt hi)) 2) (sq_nonneg _)

private theorem head_lower (T : E →ₗ[ℝ] F) (m : ℕ) (v : E)
    (hs : ∀ i : Fin (Module.finrank ℝ E), m < i.val → coords T v i = 0) :
    T.singularValues m * ‖v‖ ≤ ‖T v‖ := by
  apply le_of_sq_le_sq _ (norm_nonneg _)
  rw [mul_pow, norm_energy T v, Finset.mul_sum, response_energy]
  apply Finset.sum_le_sum
  intro i _
  by_cases h : i.val ≤ m
  · exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (T.singularValues_nonneg m)
      (T.singularValues_antitone h) 2) (sq_nonneg _)
  · simp [hs i (Nat.lt_of_not_ge h)]

private theorem head_kernel_unit (T : E →ₗ[ℝ] F) (m : ℕ) (hm : m < Module.finrank ℝ E)
    (S : E →ₗ[ℝ] (Fin m → ℝ)) :
    ∃ v : E, ‖v‖ = 1 ∧ S v = 0 ∧
      ∀ i : Fin (Module.finrank ℝ E), m < i.val → coords T v i = 0 := by
  let n := Module.finrank ℝ E
  let lift := (coords T).symm.toLinearMap.comp (resize (m+1) n)
  have hk : LinearMap.ker (S.comp lift) ≠ ⊥ :=
    LinearMap.ker_ne_bot_of_finrank_lt (by simp)
  obtain ⟨z, hz, hnz⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hk
  have htl : lift z ≠ 0 := by
    intro h
    apply hnz
    have hc := congrArg (coords T) h
    change coords T ((coords T).symm (resize (m+1) n z)) = coords T 0 at hc
    rw [LinearEquiv.apply_symm_apply, map_zero] at hc
    ext j
    let i : Fin n := ⟨j.val, lt_of_lt_of_le j.isLt hm⟩
    have hij := congrFun hc i
    simpa [resize_apply, i, j.isLt] using hij
  let v := ‖lift z‖⁻¹ • lift z
  have hv : ‖v‖ = 1 := by simp [v, norm_smul, htl]
  refine ⟨v, hv, ?_, ?_⟩
  · change S (‖lift z‖⁻¹ • lift z) = 0
    rw [map_smul, show S (lift z) = 0 from hz, smul_zero]
  · intro i hi
    change coords T (‖lift z‖⁻¹ • (coords T).symm _) i = 0
    rw [map_smul, LinearEquiv.apply_symm_apply, Pi.smul_apply, resize_apply]
    simp [show ¬ i.val < m+1 by omega]

omit [FiniteDimensional ℝ E] [FiniteDimensional ℝ F] in
private theorem antipodal_bound {Z : Type*} (T : E →ₗ[ℝ] F) (S : E → Z) (D : Z → F)
    {v : E} (hf : S v = S (-v)) {ε : ℝ} (hp : ‖D (S v) - T v‖ ≤ ε)
    (hn : ‖D (S (-v)) - T (-v)‖ ≤ ε) : ‖T v‖ ≤ ε := by
  have h : 2 * ‖T v‖ ≤ ‖D (S v) - T v‖ + ‖D (S (-v)) - T (-v)‖ := by
    calc
      2 * ‖T v‖ = ‖T v - T (-v)‖ := by
        rw [map_neg, sub_neg_eq_add, ← two_smul ℝ, norm_smul]
        norm_num
      _ ≤ ‖T v - D (S v)‖ + ‖D (S v) - T (-v)‖ := norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ = _ := by rw [norm_sub_rev (T v), ← hf]
  linarith

/-- All uniform errors attainable on the closed unit ball with a width-`m` linear summary. -/
def achievable (T : E →ₗ[ℝ] F) (m : ℕ) : Set ℝ :=
  {ε | ∃ (S : E →ₗ[ℝ] (Fin m → ℝ)) (D : (Fin m → ℝ) → F),
    ∀ v, ‖v‖ ≤ 1 → ‖D (S v) - T v‖ ≤ ε}

/-- Exact optimal recovery for a Euclidean unit ball, with no restriction on the decoder. -/
theorem singular_value_isLeast (T : E →ₗ[ℝ] F) (m : ℕ) :
    IsLeast (achievable T m) (T.singularValues m) := by
  constructor
  · obtain ⟨S, D, h⟩ := linear_spectral_attainment T m
    refine ⟨S, D, fun v hv => (h v).trans ?_⟩
    simpa only [mul_one] using mul_le_mul_of_nonneg_left hv (T.singularValues_nonneg m)
  · rintro ε ⟨S, D, h⟩
    by_cases hm : m < Module.finrank ℝ E
    · obtain ⟨v, hv, hk, hs⟩ := head_kernel_unit T m hm S
      have hlow := head_lower T m v hs
      rw [hv, mul_one] at hlow
      exact hlow.trans (antipodal_bound T S D (by rw [map_neg, hk, neg_zero]) (h v hv.le)
        (h (-v) (by simpa using hv.le)))
    · rw [T.singularValues_of_finrank_le (Nat.le_of_not_lt hm)]
      exact (norm_nonneg _).trans (h 0 (by simp))

/-- For fixed keys and a finite delayed query list, the same least error is read directly from
the row-normalized attention matrix. This holds for singular tables as well. -/
theorem softmax_spectral_width {n : ℕ} (q k : Fin n → ℝ) (m : ℕ) :
    IsLeast (achievable (Matrix.toEuclideanLin (weights q k)) m)
      ((Matrix.toEuclideanLin (weights q k)).singularValues m) :=
  singular_value_isLeast _ _

/-- The numbers of delayed queries and saved values may differ. -/
theorem rectangular_softmax_spectral_width {r n : ℕ} (q : Fin r → ℝ) (k : Fin n → ℝ) (m : ℕ) :
    let A : Matrix (Fin r) (Fin n) ℝ := Matrix.of fun i j =>
      AttentionIntrinsicGauge.rowSoftmax (fun a b => q a * k b) i j
    IsLeast (achievable (Matrix.toEuclideanLin A) m) ((Matrix.toEuclideanLin A).singularValues m) :=
  singular_value_isLeast _ _

/-- When all keys and queries in a square table are distinct, every width below the
number of keys has strictly positive minimax error. -/
theorem distinct_softmax_width_positive {n m : ℕ} (q k : Fin n → ℝ) (hq : Function.Injective q)
    (hk : Function.Injective k) (hm : m < n) :
    0 < (Matrix.toEuclideanLin (weights q k)).singularValues m := by
  apply (LinearMap.injective_iff_forall_lt_finrank_singularValues_pos _).mp _ m (by simpa using hm)
  intro v w h
  apply (WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).injective
  exact distinct_queries_faithful q k hq hk (congrArg WithLp.ofLp h)

/-- Two fixed keys `0, log 3` queried at `-1, 1`. -/
def twoKeyResponse : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] EuclideanSpace ℝ (Fin 2) :=
  Matrix.toEuclideanLin (weights (fun i => if i = 0 then -1 else 1)
    (fun j => if j = 0 then 0 else Real.log 3))

private theorem twoKey_apply (v : EuclideanSpace ℝ (Fin 2)) :
    twoKeyResponse v 0 = (3 * v 0 + v 1) / 4 ∧
    twoKeyResponse v 1 = (v 0 + 3 * v 1) / 4 := by
  have hlog : Real.exp (Real.log 3) = 3 := Real.exp_log (by norm_num)
  constructor <;>
    simp [twoKeyResponse, Matrix.toEuclideanLin, Matrix.toLpLin_apply, weights,
      AttentionIntrinsicGauge.rowSoftmax, Fin.sum_univ_two, Real.exp_neg, hlog] <;> ring

/-- With one stored scalar, the exact least Euclidean error for this attention head is one half. -/
theorem two_key_one_scalar_isLeast : IsLeast (achievable twoKeyResponse 1) (1 / 2) := by
  constructor
  · let a : EuclideanSpace ℝ (Fin 2) →ₗ[ℝ] ℝ :=
      (EuclideanSpace.proj 0).toLinearMap + (EuclideanSpace.proj 1).toLinearMap
    refine ⟨LinearMap.pi (fun _ => a),
      fun z => WithLp.toLp 2 (fun _ : Fin 2 => z 0 / 2), ?_⟩
    intro v hv
    have hv2 : v 0 ^ 2 + v 1 ^ 2 ≤ 1 := by
      have hh := pow_le_pow_left₀ (norm_nonneg v) hv 2
      simpa only [one_pow, EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two] using hh
    obtain ⟨h0, h1⟩ := twoKey_apply v
    apply le_of_sq_le_sq _ (by norm_num)
    rw [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two]
    change ((v 0 + v 1) / 2 - twoKeyResponse v 0)^2 +
      ((v 0 + v 1) / 2 - twoKeyResponse v 1)^2 ≤ _
    rw [h0, h1]
    nlinarith [sq_nonneg (v 0 + v 1)]
  · rintro ε ⟨S, D, h⟩
    obtain ⟨v, hv, hk, _⟩ := head_kernel_unit twoKeyResponse 1 (by simp) S
    have hbound := antipodal_bound twoKeyResponse S D (by rw [map_neg, hk, neg_zero])
      (h v hv.le) (h (-v) (by simpa using hv.le))
    refine le_trans ?_ hbound
    apply le_of_sq_le_sq _ (norm_nonneg _)
    obtain ⟨h0, h1⟩ := twoKey_apply v
    have hv2 := EuclideanSpace.real_norm_sq_eq v
    rw [hv, Fin.sum_univ_two] at hv2
    rw [EuclideanSpace.real_norm_sq_eq, Fin.sum_univ_two, h0, h1]
    nlinarith [sq_nonneg (v 0 + v 1)]

private theorem scalar_head_antipodes (T : E →ₗ[ℝ] F) (hn : 1 < Module.finrank ℝ E)
    (S : E → ℝ) (hS : ContinuousOn S (Metric.sphere 0 1)) :
    ∃ v : E, ‖v‖ = 1 ∧ S v = S (-v) ∧
      ∀ i : Fin (Module.finrank ℝ E), 1 < i.val → coords T v i = 0 := by
  let a : Fin (Module.finrank ℝ E) := ⟨0, by omega⟩
  let b : Fin (Module.finrank ℝ E) := ⟨1, hn⟩
  have hab : a ≠ b := by simp [a, b]
  let u : ℝ → E := fun t => Real.cos t • basis T a + Real.sin t • basis T b
  have hu : Continuous u := (Real.continuous_cos.smul continuous_const).add
    (Real.continuous_sin.smul continuous_const)
  have hunit (t : ℝ) : ‖u t‖ = 1 := by
    have hperp : inner ℝ (Real.cos t • basis T a) (Real.sin t • basis T b) = 0 := by
      rw [real_inner_smul_left, real_inner_smul_right, (basis T).orthonormal.inner_eq_zero hab]
      ring
    have hsq := norm_add_sq_eq_norm_sq_add_norm_sq_real hperp
    simp only [← sq] at hsq
    change ‖u t‖ ^ 2 = _ at hsq
    simp only [norm_smul, (basis T).orthonormal.norm_eq_one, mul_one, Real.norm_eq_abs, sq_abs] at hsq
    nlinarith [Real.sin_sq_add_cos_sq t, norm_nonneg (u t)]
  have hpos : Continuous (fun t => S (u t)) := hS.comp_continuous hu
    (fun t => by simpa [Metric.mem_sphere] using hunit t)
  have hneg : Continuous (fun t => S (-u t)) := hS.comp_continuous hu.neg
    (fun t => by simpa [Metric.mem_sphere] using hunit t)
  have flip : u Real.pi = -u 0 := by simp [u]
  obtain ⟨t, ht⟩ : ∃ t, S (u t) = S (-u t) := by
    rcases le_total (S (u 0)) (S (-u 0)) with h | h
    · exact intermediate_value_univ₂ (b := Real.pi) hpos hneg h (by simpa [flip] using h)
    · exact intermediate_value_univ₂ (a := Real.pi) hpos hneg (by simpa [flip] using h) h
  refine ⟨u t, hunit t, ht, ?_⟩
  intro i hi
  have hai : a ≠ i := fun he => by have := congrArg Fin.val he; simp [a] at this; omega
  have hbi : b ≠ i := fun he => by have := congrArg Fin.val he; simp [b] at this; omega
  change (basis T).repr (Real.cos t • basis T a + Real.sin t • basis T b) i = 0
  simp [hai, hbi]

/-- Among scalar summaries continuous on the unit sphere, the sharp error is also the second
singular value. Antipodal coincidence on the leading singular plane suffices. -/
theorem continuous_scalar_isLeast (T : E →ₗ[ℝ] F) :
    IsLeast {ε : ℝ | ∃ (S : E → ℝ) (D : ℝ → F), ContinuousOn S (Metric.sphere 0 1) ∧
      ∀ v, ‖v‖ ≤ 1 → ‖D (S v) - T v‖ ≤ ε} (T.singularValues 1) := by
  constructor
  · obtain ⟨S, D, h⟩ := (singular_value_isLeast T 1).1
    refine ⟨fun v => S v 0, fun z => D (fun _ => z),
      ((continuous_apply 0).comp S.continuous_of_finiteDimensional).continuousOn, ?_⟩
    intro v hv
    have hp : (fun _ : Fin 1 => S v 0) = S v := by ext j; fin_cases j; rfl
    change ‖D (fun _ : Fin 1 => S v 0) - T v‖ ≤ _
    rw [hp]
    exact h v hv
  · rintro ε ⟨S, D, hS, h⟩
    by_cases hn : 1 < Module.finrank ℝ E
    · obtain ⟨v, hv, he, hs⟩ := scalar_head_antipodes T hn S hS
      have hl := head_lower T 1 v hs
      rw [hv, mul_one] at hl
      exact hl.trans (antipodal_bound T S D he (h v hv.le) (h (-v) (by simpa using hv.le)))
    · rw [T.singularValues_of_finrank_le (Nat.le_of_not_lt hn)]
      exact (norm_nonneg _).trans (h 0 (by simp))

/-- At the two-key head, allowing any one-number summary continuous on the sphere still gives
exactly the same sharp half-unit threshold. -/
theorem two_key_continuous_scalar_isLeast :
    IsLeast {ε : ℝ | ∃ (S : EuclideanSpace ℝ (Fin 2) → ℝ)
      (D : ℝ → EuclideanSpace ℝ (Fin 2)), ContinuousOn S (Metric.sphere 0 1) ∧
      ∀ v, ‖v‖ ≤ 1 → ‖D (S v) - twoKeyResponse v‖ ≤ ε} (1 / 2) := by
  have he := (singular_value_isLeast twoKeyResponse 1).unique two_key_one_scalar_isLeast
  exact he ▸ continuous_scalar_isLeast twoKeyResponse

end

end SequenceOptim.Attention.SoftmaxSingularWidth
