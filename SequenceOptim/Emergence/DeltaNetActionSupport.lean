import SequenceOptim.Emergence.DeltaNetActionSuffix
import SequenceOptim.Emergence.DeltaNetRouteHorizon

/-! # The exact attainable output ball of a source-fixed DeltaNet suffix

Every point in the reported ball is attained by a legal initial matrix under the
specified gain bound. Reachability of that matrix from an earlier input is a
separate property of the source.
-/

namespace SequenceOptim.Emergence.DeltaNetActionSupport

open SequenceOptim.Emergence.DeltaNetActionSuffix
open SequenceOptim.Emergence.DeltaNetFutureRoutes
open SequenceOptim.Emergence.DeltaNetHouseholderContraction
open SequenceOptim.Emergence.DeltaNetRouteHorizon
open SequenceOptim.Crystallization.SwitchedHankelRealization

variable {E F A D : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- The image of a query vector under all memory matrices of gain at most B
is the entire ball. A rank-one matrix realizes each allowed displacement. -/
theorem gain_image (p : E) (v : F) {B : ℝ} (hB : 0 ≤ B) :
    (∃ S : E →ₗ[ℝ] F, Gain B S ∧ S p = v) ↔ ‖v‖ ≤ B * ‖p‖ := by
  constructor
  · rintro ⟨S, hS, rfl⟩
    exact hS p
  · intro hv
    by_cases hp : p = 0
    · subst p
      have hzero : v = 0 := norm_eq_zero.mp (le_antisymm (by simpa using hv) (norm_nonneg _))
      subst v
      exact ⟨0, fun x => by simp [mul_nonneg hB (norm_nonneg x)], by simp⟩
    have hp' : 0 < ‖p‖ := norm_pos_iff.mpr hp
    obtain ⟨f, hf, hfp⟩ := exists_dual_vector ℝ p hp'.ne'
    let b := (‖p‖)⁻¹ • v
    have hb : ‖b‖ ≤ B := by
      calc
        ‖b‖ = ‖v‖ / ‖p‖ := by
          rw [show b = (‖p‖)⁻¹ • v from rfl, norm_smul, Real.norm_of_nonneg (inv_nonneg.mpr hp'.le)]
          ring
        _ ≤ B := (div_le_iff₀ hp').mpr hv
    refine ⟨f.toLinearMap.smulRight b, ?_, ?_⟩
    · intro x
      change ‖f x • b‖ ≤ _
      rw [norm_smul, mul_comm B]
      have hx : ‖f x‖ ≤ ‖x‖ := by simpa [hf] using f.le_opNorm x
      exact mul_le_mul hx hb (norm_nonneg _) (norm_nonneg _)
    · change f p • ((‖p‖)⁻¹ • v) = v
      have hfp' : f p = ‖p‖ := by simpa using hfp
      rw [hfp', smul_smul, mul_inv_cancel₀ hp'.ne', one_smul]

/-- The linear part of a complete native suffix transports the terminal query backwards. -/
theorem vector_response (W : A → Write E F) (S T : E →ₗ[ℝ] F) (w : List A) (q : E) :
    run W S w q - run W T w q = (S - T) (wordMap (backward W) w q) := by
  induction w generalizing q with
  | nil => rfl
  | cons a w ih =>
    change (run W S w (backward W a q) + _) - (run W T w (backward W a q) + _) = _
    rw [add_sub_add_right_eq_sub]
    exact ih _

/-- Exact range in the value space, with a common attainable center and radius. -/
theorem attainable_output_ball (W : A → Write E F) (w : List A) (q : E) (y : F) {B : ℝ}
    (hB : 0 ≤ B) : (∃ S, Gain B S ∧ run W S w q = y) ↔
      ‖y - run W 0 w q‖ ≤ B * ‖wordMap (backward W) w q‖ := by
  let p := wordMap (backward W) w q
  have diff (S : E →ₗ[ℝ] F) : run W S w q - run W 0 w q = S p := by
    simpa [p] using vector_response W S 0 w q
  constructor
  · rintro ⟨S,hs,rfl⟩
    rw [diff]
    exact hs p
  · intro hy
    obtain ⟨S,hs,hy'⟩ := (gain_image p (y - run W 0 w q) hB).mpr hy
    exact ⟨S,hs,sub_left_inj.mp ((diff S).trans hy')⟩

/-- Any deterministic downstream map has a common decision on the gain ball
exactly when it is constant on the attainable response ball. -/
theorem common_decision_iff (W : A → Write E F) (w : List A) (q : E) {B : ℝ} (hB : 0 ≤ B)
    (act : F → D) (d : D) :
    (∀ S, Gain B S → act (run W S w q) = d) ↔ ∀ y,
      ‖y - run W 0 w q‖ ≤ B * ‖wordMap (backward W) w q‖ → act y = d := by
  constructor
  · intro hall y hy
    obtain ⟨S,hs,rfl⟩ := (attainable_output_ball W w q y hB).mpr hy
    exact hall S hs
  · intro hall S hs
    exact hall _ ((attainable_output_ball W w q _ hB).mp ⟨S,hs,rfl⟩)

/-- A strict decision permits a tie at the upper endpoint of the negative
interval. A tie at the lower endpoint of a positive-width interval can separate memories. -/
theorem strict_action_endpoints (W : A → Write E ℝ) (w : List A) (q : E) {B : ℝ} (hB : 0 ≤ B)
    (θ : ℝ) :
    (∀ S T, Gain B S → Gain B T → (θ < run W S w q ↔ θ < run W T w q)) ↔
      θ < run W 0 w q - B * ‖wordMap (backward W) w q‖ ∨
      run W 0 w q + B * ‖wordMap (backward W) w q‖ ≤ θ := by
  let c := run W 0 w q
  let radius := B * ‖wordMap (backward W) w q‖
  have hr : 0 ≤ radius := mul_nonneg hB (norm_nonneg _)
  have image (y : ℝ) : (∃ S, Gain B S ∧ run W S w q = y) ↔ |y - c| ≤ radius :=
    attainable_output_ball W w q y hB
  change _ ↔ θ < c - radius ∨ c + radius ≤ θ
  constructor
  · intro h
    obtain ⟨S,hs,hlo⟩ := (image (c - radius)).mpr (abs_le.mpr ⟨by linarith, by linarith⟩)
    obtain ⟨T,ht,hhi⟩ := (image (c + radius)).mpr (abs_le.mpr ⟨by linarith, by linarith⟩)
    have endpoints := h S T hs ht
    rw [hlo,hhi] at endpoints
    by_cases hx : θ < c + radius
    · exact Or.inl (endpoints.mpr hx)
    · exact Or.inr (le_of_not_gt hx)
  · intro h S T hs ht
    obtain ⟨hs₁,hs₂⟩ := abs_le.mp ((image _).mp ⟨S,hs,rfl⟩)
    obtain ⟨ht₁,ht₂⟩ := abs_le.mp ((image _).mp ⟨T,ht,rfl⟩)
    rcases h with h | h <;> constructor <;> intro <;> linarith

/-- Exact per-suffix constancy on an invariant ball excludes all longer
distinguishing words for any deterministic downstream decision map. -/
theorem exists_short_for_ball_constant (W : A → Write E F) (q : E) {B : ℝ} (hB : 0 ≤ B)
    (stable : ∀ (S : E →ₗ[ℝ] F), Gain B S → ∀ w, Gain B (run W S w))
    (act : F → D) (L : ℕ)
    (cert : ∀ u : List A, u.length = L → ∃ d, ∀ y,
      ‖y - run W 0 u q‖ ≤ B * ‖wordMap (backward W) u q‖ → act y = d)
    {S T : E →ₗ[ℝ] F} (hs : Gain B S) (ht : Gain B T) (w : List A)
    (hd : act (run W S w q) ≠ act (run W T w q)) : w.length < L := by
  by_contra! hlong
  let u := w.take L
  have hu : u.length = L := by simp [u, Nat.min_eq_left hlong]
  obtain ⟨d,hc⟩ := cert u hu
  have single := (common_decision_iff W u q hB act d).mpr hc
  have join (M : E →ₗ[ℝ] F) : run W M w = run W (run W M (w.drop L)) u := by
    simpa only [u, List.take_append_drop] using run_append W M (w.take L) (w.drop L)
  apply hd
  rw [join S, join T]
  exact (single _ (stable S hs _)).trans (single _ (stable T ht _)).symm

end SequenceOptim.Emergence.DeltaNetActionSupport
