import SequenceOptim.Emergence.DeltaNetFutureRoutes

/-! # Finite decision certificates from native DeltaNet suffixes

The most recent source write is at the head of each word. A certified invariant
gain bound and finitely many zero-memory suffix margins can decide an unbounded
family of binary output comparisons on a finite fixed-write alphabet.
-/

namespace SequenceOptim.Emergence.DeltaNetActionSuffix

open SequenceOptim.Emergence.DeltaNetHouseholderContraction
open SequenceOptim.Emergence.DeltaNetFutureRoutes

variable {E F A : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Epsilon-normalized keys may have norm strictly smaller than one. -/
theorem nonunit_key_norm_sq (β : ℝ) (k q : E) :
    ‖deltaHouseholder β k q‖ ^ 2 =
      ‖q‖ ^ 2 - β * (2 - β * ‖k‖ ^ 2) * (inner ℝ k q) ^ 2 := by
  unfold deltaHouseholder
  rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, real_inner_smul_right,
    real_inner_comm q k, mul_pow, sq_abs]
  ring

theorem nonunit_key_contraction {β : ℝ} {k : E} (hβ : 0 ≤ β) (hk : β * ‖k‖ ^ 2 ≤ 2)
    (q : E) : ‖deltaHouseholder β k q‖ ≤ ‖q‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [nonunit_key_norm_sq]
  exact sub_le_self _ (mul_nonneg (mul_nonneg hβ (sub_nonneg.mpr hk)) (sq_nonneg _))

/-- Every previous memory read is bounded in proportion to the query norm. -/
def Gain (B : ℝ) (S : E →ₗ[ℝ] F) : Prop := ∀ q, ‖S q‖ ≤ B * ‖q‖

/-- Sufficient inequalities on the actual common write parameters, including its fresh value. -/
structure BoundedWrite (ρ B : ℝ) (a : Write E F) : Prop where
  decay : |a.decay| ≤ ρ
  strength : 0 ≤ a.strength
  key : a.strength * ‖a.key‖ ^ 2 ≤ 2
  fresh : |a.strength| * ‖a.key‖ * ‖a.value‖ ≤ (1 - ρ) * B

omit [NormedSpace ℝ F] in
theorem query_contraction {ρ B : ℝ} {a : Write E F} (h : BoundedWrite ρ B a) (q : E) :
    ‖gatedDeltaOp a.decay a.strength a.key q‖ ≤ ρ * ‖q‖ := by
  rw [gatedDeltaOp, norm_smul, Real.norm_eq_abs]
  exact mul_le_mul h.decay (nonunit_key_contraction h.strength h.key q) (norm_nonneg _)
    ((abs_nonneg _).trans h.decay)

theorem fresh_bound {ρ B : ℝ} {a : Write E F} (h : BoundedWrite ρ B a) (q : E) :
    ‖(a.strength * inner ℝ a.key q) • a.value‖ ≤ (1 - ρ) * B * ‖q‖ := by
  rw [norm_smul, Real.norm_eq_abs, abs_mul]
  calc
    _ ≤ (|a.strength| * (‖a.key‖ * ‖q‖)) * ‖a.value‖ := by
      gcongr
      exact abs_real_inner_le_norm _ _
    _ = (|a.strength| * ‖a.key‖ * ‖a.value‖) * ‖q‖ := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right h.fresh (norm_nonneg _)

theorem gain_preserved {ρ B : ℝ} (hB : 0 ≤ B) {a : Write E F} (ha : BoundedWrite ρ B a)
    {S : E →ₗ[ℝ] F} (hS : Gain B S) : Gain B (deltaMemUpdate a.decay a.strength a.key a.value S) := by
  intro q
  change ‖S (gatedDeltaOp _ _ _ q) + _‖ ≤ _
  calc
    _ ≤ ‖S (gatedDeltaOp _ _ _ q)‖ + ‖(a.strength * inner ℝ a.key q) • a.value‖ := norm_add_le _ _
    _ ≤ B * (ρ * ‖q‖) + ((1 - ρ) * B * ‖q‖) :=
      add_le_add ((hS _).trans (mul_le_mul_of_nonneg_left (query_contraction ha q) hB))
        (fresh_bound ha q)
    _ = _ := by ring

/-- A letter is bound to one common source write in both trajectories. -/
noncomputable def run (W : A → Write E F) (S : E →ₗ[ℝ] F) (w : List A) : E →ₗ[ℝ] F :=
  native S (w.map W)

theorem run_append (W : A → Write E F) (S : E →ₗ[ℝ] F) (u v : List A) :
    run W S (u ++ v) = run W (run W S v) u := by
  induction u with
  | nil => rfl
  | cons a u ih =>
    exact congrArg (deltaMemUpdate (W a).decay (W a).strength (W a).key (W a).value) ih

theorem run_gain {ρ B : ℝ} (hB : 0 ≤ B) {W : A → Write E F} (hw : ∀ a, BoundedWrite ρ B (W a))
    {S : E →ₗ[ℝ] F} (hs : Gain B S) (u : List A) : Gain B (run W S u) := by
  induction u with
  | nil => exact hs
  | cons a u ih => exact gain_preserved hB (hw a) ih

/-- Every shared fresh write cancels in the paired source recurrence. -/
theorem run_forgets {ρ B D : ℝ} (hρ : 0 ≤ ρ) (hD : 0 ≤ D) {W : A → Write E F}
    (hw : ∀ a, BoundedWrite ρ B (W a)) {S T : E →ₗ[ℝ] F}
    (hd : ∀ q, ‖S q - T q‖ ≤ D * ‖q‖) (u : List A) (q : E) :
    ‖run W S u q - run W T u q‖ ≤ D * ρ ^ u.length * ‖q‖ := by
  induction u generalizing q with
  | nil => simpa [run, native] using hd q
  | cons a u ih =>
    let p := gatedDeltaOp (W a).decay (W a).strength (W a).key q
    change ‖(run W S u p + _) - (run W T u p + _)‖ ≤ _
    rw [add_sub_add_right_eq_sub]
    calc
      _ ≤ D * ρ ^ u.length * ‖p‖ := ih p
      _ ≤ D * ρ ^ u.length * (ρ * ‖q‖) :=
        mul_le_mul_of_nonneg_left (query_contraction (hw a) q) (mul_nonneg hD (pow_nonneg hρ _))
      _ = _ := by rw [List.length_cons, pow_succ]; ring

theorem strict_action_of_margin {s m θ ε : ℝ} (h : |s - m| ≤ ε) (hm : ε < |m - θ|) :
    θ < s ↔ θ < m := by
  obtain ⟨h₁,h₂⟩ := abs_le.mp h
  rcases le_total θ m with hθ | hθ
  · rw [abs_of_nonneg (sub_nonneg.mpr hθ)] at hm
    constructor <;> intro <;> linarith
  · rw [abs_of_nonpos (sub_nonpos.mpr hθ)] at hm
    constructor <;> intro <;> linarith

/-- A finite roster of strict suffix margins suffices for all longer trajectories.
The query and readout are fixed, and the starting memories may be any two points in the ball. -/
theorem exists_action_iff_short_action {ρ B : ℝ} (hρ : 0 ≤ ρ) (hB : 0 ≤ B)
    {W : A → Write E F} (hw : ∀ a, BoundedWrite ρ B (W a)) (r : F →L[ℝ] ℝ) (q : E)
    (θ : ℝ) (L : ℕ) (margin : ∀ u : List A, u.length = L →
      ‖r‖ * (B * ρ ^ L * ‖q‖) < |r (run W 0 u q) - θ|)
    {S T : E →ₗ[ℝ] F} (hs : Gain B S) (ht : Gain B T) :
    (∃ w, ¬ ((θ < r (run W S w q)) ↔ (θ < r (run W T w q)))) ↔
      ∃ w, w.length < L ∧ ¬ ((θ < r (run W S w q)) ↔ (θ < r (run W T w q))) := by
  constructor
  · rintro ⟨w, hne⟩
    by_cases hlen : w.length < L
    · exact ⟨w, hlen, hne⟩
    have htake : (w.take L).length = L := by simp [Nat.min_eq_left (by omega : L ≤ w.length)]
    have common (M : E →ₗ[ℝ] F) (hm : Gain B M) :
        θ < r (run W M w q) ↔ θ < r (run W 0 (w.take L) q) := by
      let P := run W M (w.drop L)
      have hp : Gain B P := run_gain hB hw hm _
      have hz : ∀ x, ‖P x - (0 : E →ₗ[ℝ] F) x‖ ≤ B * ‖x‖ := by simpa [Gain] using hp
      have hb := run_forgets hρ hB hw hz (w.take L) q
      rw [htake] at hb
      have hc : run W M w = run W P (w.take L) := by
        simpa only [List.take_append_drop] using run_append W M (w.take L) (w.drop L)
      rw [hc]
      apply strict_action_of_margin _ (margin _ htake)
      rw [← map_sub, ← Real.norm_eq_abs]
      exact (r.le_opNorm _).trans (mul_le_mul_of_nonneg_left hb (norm_nonneg _))
    exact False.elim (hne ((common _ hs).trans (common _ ht).symm))
  · rintro ⟨w, _, hw'⟩
    exact ⟨w, hw'⟩

/-- Contracting zero-value writes can preserve opposite strict-threshold choices forever. -/
theorem contraction_at_tie (n : ℕ) :
    ∃ a : Write ℝ ℝ, BoundedWrite (1/2) 1 a ∧
      native (LinearMap.id : ℝ →ₗ[ℝ] ℝ) (List.replicate n a) 1 = (1/4 : ℝ)^n ∧
      native (-LinearMap.id : ℝ →ₗ[ℝ] ℝ) (List.replicate n a) 1 = -(1/4 : ℝ)^n := by
  let a : Write ℝ ℝ := ⟨1/2, 1/2, 1, 0, 0⟩
  refine ⟨a, ⟨by norm_num [a], by norm_num [a], by norm_num [a], by norm_num [a]⟩, ?_⟩
  have read (S : ℝ →ₗ[ℝ] ℝ) : native S (List.replicate n a) 1 = (1/4 : ℝ)^n * S 1 := by
    induction n with
    | zero => simp [native]
    | succ n ih =>
      rw [List.replicate_succ, native]
      change deltaMemUpdate (1/2) (1/2) (1 : ℝ) (0 : ℝ) _ 1 = _
      rw [deltaMemUpdate_recall_key _ _ (by norm_num) _ _, ih, pow_succ]
      simp only [smul_eq_mul]
      ring
  constructor <;> rw [read] <;> simp

end SequenceOptim.Emergence.DeltaNetActionSuffix
