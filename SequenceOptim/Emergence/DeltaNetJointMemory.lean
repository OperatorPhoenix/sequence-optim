import SequenceOptim.Emergence.DeltaNetActionSupport

/-! # Is one bounded initial DeltaNet memory consistent with all indicated futures?

Different observed contexts may have different complete future writes, terminal
queries and zero-memory scores. The Gram matrix tests their shared initial
memory after pulling each query backwards through its own source word.
-/

namespace SequenceOptim.Emergence.DeltaNetJointMemory

open SequenceOptim.Emergence.DeltaNetActionSuffix
open SequenceOptim.Emergence.DeltaNetActionSupport
open SequenceOptim.Emergence.DeltaNetFutureRoutes
open SequenceOptim.Emergence.DeltaNetRouteHorizon
open SequenceOptim.Crystallization.SwitchedHankelRealization
open Matrix
open scoped BigOperators Matrix

variable {E F H I A : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- A finite-dimensional Douglas factorization. The interpolating memory
can be chosen to vanish on the orthogonal complement of the query span. -/
theorem bounded_factor [AddCommGroup H] [Module ℝ H]
    (P : H →ₗ[ℝ] E) [FiniteDimensional ℝ (LinearMap.range P)] (Y : H →ₗ[ℝ] F) {B : ℝ} (hB : 0 ≤ B) :
    (∃ S, Gain B S ∧ S.comp P = Y) ↔ ∀ a, ‖Y a‖ ≤ B * ‖P a‖ := by
  constructor
  · rintro ⟨S, hs, rfl⟩ a
    exact hs _
  · intro h
    have hk : LinearMap.ker P ≤ LinearMap.ker Y := by
      intro a ha
      have hz := h a
      rw [LinearMap.mem_ker.mp ha, norm_zero, mul_zero] at hz
      exact LinearMap.mem_ker.mpr (norm_eq_zero.mp (le_antisymm hz (norm_nonneg _)))
    let C := ((LinearMap.ker P).liftQ Y hk).comp P.quotKerEquivRange.symm.toLinearMap
    have on_image (a : H) : C (P.rangeRestrict a) = Y a := by
      change (LinearMap.ker P).liftQ Y hk (P.quotKerEquivRange.symm ⟨P a, _⟩) = Y a
      rw [P.quotKerEquivRange_symm_apply_image]
      rfl
    have bound_range (x : LinearMap.range P) : ‖C x‖ ≤ B * ‖x‖ := by
      obtain ⟨a,ha⟩ := x.property
      have hx : x = P.rangeRestrict a := Subtype.ext ha.symm
      rw [hx,on_image]
      exact h a
    let proj := (LinearMap.range P).orthogonalProjectionOnto
    refine ⟨C.comp proj.toLinearMap, ?_, ?_⟩
    · intro x
      exact (bound_range (proj x)).trans (mul_le_mul_of_nonneg_left
        ((LinearMap.range P).norm_orthogonalProjectionOnto_apply_le x) hB)
    · ext a
      change C (proj (P a)) = Y a
      have same : proj (P a) = P.rangeRestrict a :=
        (LinearMap.range P).orthogonalProjectionOnto_mem_subspace_eq_self (P.rangeRestrict a)
      rw [same,on_image]

theorem joint_gain_iff [Fintype I] (p : I → E) (v : I → F)
    {B : ℝ} (hB : 0 ≤ B) :
    (∃ S, Gain B S ∧ ∀ i, S (p i) = v i) ↔
      ∀ a : I → ℝ, ‖∑ i, a i • v i‖ ≤ B * ‖∑ i, a i • p i‖ := by
  classical
  let P := Fintype.linearCombination ℝ p
  let V := Fintype.linearCombination ℝ v
  constructor
  · rintro ⟨S,hs,hit⟩ a
    have eq : S (∑ i, a i • p i) = ∑ i, a i • v i := by simp [hit]
    rw [← eq]
    exact hs _
  · intro h
    obtain ⟨S,hs,he⟩ := (bounded_factor P V hB).mpr h
    refine ⟨S,hs,fun i => ?_⟩
    simpa [P,V] using LinearMap.congr_fun he (Pi.single i 1)

/-- In inner-product value space the single finite matrix decides the common-gain condition. -/
theorem joint_gram_iff {G : Type} [NormedAddCommGroup G] [InnerProductSpace ℝ G]
    [Fintype I] (p : I → E) (v : I → G) {B : ℝ} (hB : 0 ≤ B) :
    (∃ S, Gain B S ∧ ∀ i, S (p i) = v i) ↔
      (B ^ 2 • Matrix.gram ℝ p - Matrix.gram ℝ v).PosSemidef := by
  let M := B ^ 2 • Matrix.gram ℝ p - Matrix.gram ℝ v
  have herm : M.IsHermitian :=
    ((Matrix.isHermitian_gram ℝ p).smul (show IsSelfAdjoint (B^2) by simp [IsSelfAdjoint])).sub
      (Matrix.isHermitian_gram ℝ v)
  have quad (a : I → ℝ) : star a ⬝ᵥ (M *ᵥ a) =
      B^2 * ‖∑ i, a i • p i‖^2 - ‖∑ i, a i • v i‖^2 := by
    simp only [M, Matrix.sub_mulVec, Matrix.smul_mulVec, dotProduct_sub,
      dotProduct_smul, Matrix.star_dotProduct_gram_mulVec, real_inner_self_eq_norm_sq,
      smul_eq_mul]
  change _ ↔ M.PosSemidef
  rw [joint_gain_iff p v hB, Matrix.posSemidef_iff_dotProduct_mulVec, and_iff_right herm]
  apply forall_congr'
  intro a
  rw [quad, sub_nonneg, ← mul_pow]
  exact (sq_le_sq₀ (norm_nonneg _) (mul_nonneg hB (norm_nonneg _))).symm

/-- Subtract each context's actual zero-memory baseline and transport its
query backwards before asking whether one bounded matrix can explain all reads. -/
theorem native_joint_gram {G : Type} [NormedAddCommGroup G] [InnerProductSpace ℝ G]
    [Fintype I] (W : I → A → Write E G) (w : I → List A)
    (q : I → E) (y : I → G) {B : ℝ} (hB : 0 ≤ B) :
    (∃ S, Gain B S ∧ ∀ i, run (W i) S (w i) (q i) = y i) ↔
      (B ^ 2 • Matrix.gram ℝ (fun i => wordMap (backward (W i)) (w i) (q i)) -
        Matrix.gram ℝ (fun i => y i - run (W i) 0 (w i) (q i))).PosSemidef := by
  rw [← joint_gram_iff _ _ hB]
  apply exists_congr
  intro S
  apply and_congr_right
  intro _
  apply forall_congr'
  intro i
  have hu := vector_response (W i) S 0 (w i) (q i)
  simp only [sub_zero] at hu
  rw [← hu]
  exact sub_left_inj.symm

/-- A joint incompatibility persists under per-context bounded readout error
whenever its signed combination exceeds the total transported error budget. -/
theorem noisy_witness_excludes [Fintype I] (p : I → E) (v : I → F) (ε a : I → ℝ) {B : ℝ}
    (strict : B * ‖∑ i, a i • p i‖ + ∑ i, |a i| * ε i < ‖∑ i, a i • v i‖) :
    ¬ ∃ S, Gain B S ∧ ∀ i, ‖v i - S (p i)‖ ≤ ε i := by
  rintro ⟨S,hs,err⟩
  have split : (∑ i, a i • v i) =
      S (∑ i, a i • p i) + ∑ i, a i • (v i - S (p i)) := by
    simp only [map_sum, map_smul, smul_sub, Finset.sum_sub_distrib]
    abel
  have he : ‖∑ i, a i • (v i - S (p i))‖ ≤ ∑ i, |a i| * ε i := by
    apply (norm_sum_le _ _).trans
    refine Finset.sum_le_sum fun i _ => ?_
    rw [norm_smul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (err i) (abs_nonneg _)
  rw [split] at strict
  exact (not_lt_of_ge ((norm_add_le _ _).trans (add_le_add (hs _) he))) strict

end SequenceOptim.Emergence.DeltaNetJointMemory
