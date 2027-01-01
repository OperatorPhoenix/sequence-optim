import Mathlib
import VerificationKernel.Mechanics.Core.Crystallization

/-!
# Unbounded Crystallization Delay & Sharp Moore/Hopcroft Finite-Carrier Bound

Machine-checked (`0 sorry`, standard axioms only, pure general-law extent) formalization of
crystallization-tower depth lower and upper bounds directly inside
`VerificationKernel.Mechanics.Core.DeterministicSystem`:

1. **General Stabilization Fixed-Point Theorem (`depthRelation_stabilizes_of_step`,
   `futureEquivalent_iff_depthRelation_of_step`):**
   For ANY `DeterministicSystem` (finite or infinite, arbitrary universe), if one horizon step
   adds no new separation (`DepthRelation X n → DepthRelation X (n + 1)`), the finite-depth
   relation tower stabilizes permanently at `n` and coincides with `FutureEquivalent X`.
2. **Unbounded Crystallization Delay (`delaySystem`, `unbounded_crystallization_delay`,
   `no_universal_finite_horizon`):**
   On a fixed single-color, single-generator, Boolean-observation doctrine, for EVERY `k : ℕ`,
   the explicit `(k + 3)`-state countdown system `delaySystem k` carries states `x, y` satisfying
   `DepthRelation (delaySystem k) k () x y` (identical through horizon `k`) while
   `¬ DepthRelation (delaySystem k) (k + 1) () x y` (hence `¬ FutureEquivalent`).
   Consequently, NO universal finite horizon `H : ℕ` suffices to certify future equivalence
   across all finite-state deterministic systems.
3. **Sharp Moore/Hopcroft Finite-Carrier Upper Bound (`finite_carrier_stabilization_exact`,
   `finite_carrier_moore_bound`, `finite_carrier_moore_bound_of_obs_split`,
   `single_color_moore_bound`):**
   For ANY finite-carrier deterministic system (`[Fintype (Σ c : D.Color, X.State c)]`) with total
   state count `N := Fintype.card (Σ c : D.Color, X.State c)` and initial observation-partition
   class count `c₀ := numClasses (TotalDepthRel X 0)`:
   - Exact bound: `FutureEquivalent X c x y ↔ DepthRelation X (N - c₀) c x y`.
   - Unconditional bound: `FutureEquivalent X c x y ↔ DepthRelation X (N - 1) c x y`.
   - Split-observation Moore bound: whenever `∃ (c₀ : D.Color) (u v : X.State c₀), ¬ PresentEquivalent X c₀ u v`,
     `FutureEquivalent X c x y ↔ DepthRelation X (N - 2) c x y`.
4. **Exact Tightness of Both Bounds (`moore_bound_tight`, `general_bound_tight`):**
   - `delaySystem k` (`N = k + 3`, split present observations) fails to stabilize at `N - 3 = k`
     and stabilizes at `N - 2 = k + 1`, proving the `N - 2` Moore bound is exact for every `k`.
   - `tightDelaySystem k` (`N = k + 2`, trivial present observations, `live`/`nonlive` outcome
     distinction) fails to stabilize at `N - 2 = k` and stabilizes at `N - 1 = k + 1`, proving
     the general `N - 1` `DeterministicSystem` bound is also exact for every `k`.
-/

namespace SequenceOptim.Foundations.CrystallizationDelay

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem

/-! ## Section 1: General Stabilization Lemma (Arbitrary Systems) -/

section GeneralStabilization

universe uSemantic uState

variable
    {D : OutcomeDoctrine.{uSemantic}}
    {G : GeneratorRoster D}
    {O : ObservationDoctrine.{uSemantic, uSemantic} D}

/-- Monotonicity of the finite-depth relation tower: deeper horizons refine shallower ones. -/
theorem depthRelation_le_of_le
    (X : DeterministicSystem D G O)
    {m n : ℕ} (hmn : m ≤ n)
    {c : D.Color} {x y : X.State c}
    (h : DepthRelation X n c x y) :
    DepthRelation X m c x y := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hmn
  clear hmn
  induction d with
  | zero => simpa using h
  | succ d ih =>
      exact ih (depthRelation_succ_implies (m + d) h)

/-- If one refinement step from depth `n` to `n + 1` produces no new separations, then every
horizon `m ≥ n` coincides with depth `n`. -/
theorem depthRelation_stabilizes_of_step
    (X : DeterministicSystem D G O)
    (n : ℕ)
    (hstep : ∀ c (x y : X.State c),
      DepthRelation X n c x y → DepthRelation X (n + 1) c x y) :
    ∀ m, n ≤ m → ∀ c (x y : X.State c),
      DepthRelation X m c x y ↔ DepthRelation X n c x y := by
  intro m hnm
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hnm
  clear hnm
  induction d with
  | zero =>
      intro c x y
      simp
  | succ d ih =>
      intro c x y
      constructor
      · intro h
        exact depthRelation_le_of_le X (Nat.le_add_right n (d + 1)) h
      · intro hn
        have hstep_n : DepthRelation X (n + 1) c x y := hstep c x y hn
        exact futureStep_mono (fun d' u v huv => (ih d' u v).mpr huv) c x y hstep_n

/-- **Stabilization fixed-point theorem:** once `DepthRelation X n → DepthRelation X (n + 1)`,
depth `n` already captures complete `FutureEquivalent X`. -/
theorem futureEquivalent_iff_depthRelation_of_step
    (X : DeterministicSystem D G O)
    (n : ℕ)
    (hstep : ∀ c (x y : X.State c),
      DepthRelation X n c x y → DepthRelation X (n + 1) c x y)
    (c : D.Color) (x y : X.State c) :
    FutureEquivalent X c x y ↔ DepthRelation X n c x y := by
  constructor
  · intro hfe
    exact hfe n
  · intro hn m
    by_cases hnm : n ≤ m
    · exact (depthRelation_stabilizes_of_step X n hstep m hnm c x y).mpr hn
    · exact depthRelation_le_of_le X (Nat.le_of_lt (Nat.lt_of_not_ge hnm)) hn

/-- Contrapositively: if depth `n` has not yet stabilized, then EVERY earlier step `j ≤ n`
strictly refines `DepthRelation X j`. -/
theorem strict_refinement_before_stabilization
    (X : DeterministicSystem D G O)
    (n : ℕ)
    (hnot : ¬ ∀ c (x y : X.State c),
      DepthRelation X n c x y → DepthRelation X (n + 1) c x y) :
    ∀ j ≤ n, ∃ (c : D.Color) (x y : X.State c),
      DepthRelation X j c x y ∧ ¬ DepthRelation X (j + 1) c x y := by
  intro j hjn
  by_contra hall
  push Not at hall
  apply hnot
  intro c x y hn
  have hj : DepthRelation X j c x y := depthRelation_le_of_le X hjn hn
  exact (depthRelation_stabilizes_of_step X j hall (n + 1) (Nat.le_succ_of_le hjn) c x y).mpr hj

end GeneralStabilization

/-! ## Section 2: Unbounded Crystallization Delay (Explicit Finite-State Witnesses) -/

section UnboundedDelay

/-- Single-color, single-generator pure-live outcome doctrine (deterministic Moore machines). -/
def delayDoctrine : OutcomeDoctrine.{0} where
  Color := Unit
  Generator := fun _ => Unit
  LiveTag := fun _ => Unit
  target := fun _ _ => ()
  LiveLabel := fun _ _ => Unit
  NonliveTag := fun _ => PEmpty
  NonlivePayload := fun _ t => PEmpty.elim t
  hasExclusion := fun _ => false

/-- All generators (the single step generator `()`) are admitted. -/
def delayRoster : GeneratorRoster delayDoctrine where
  Admitted := fun _ => True

/-- Single Boolean present observation per state. -/
def delayObservation : ObservationDoctrine.{0, 0} delayDoctrine where
  Name := fun _ => Unit
  Value := fun _ => Bool

/-- Saturating countdown step `s ↦ s - 1` on `Fin m`. -/
def countdownStep {m : ℕ} (s : Fin m) : Fin m :=
  ⟨s.val - 1, Nat.lt_of_le_of_lt (Nat.sub_le _ _) s.isLt⟩

/-- Explicit `(k + 3)`-state finite deterministic system whose crystallization delay is `k + 1`:
only state `0` observes `true`, and every step decrements the state index saturating at `0`. -/
def delaySystem (k : ℕ) :
    DeterministicSystem.{0, 0, 0} delayDoctrine delayRoster delayObservation where
  State := fun _ => Fin (k + 3)
  observe := fun _ s => decide (s.val = 0)
  evaluate := fun _ s => OutcomeDoctrine.Outcome.live () () (countdownStep s)

instance : Unique delayDoctrine.Color := inferInstanceAs (Unique Unit)

instance (k : ℕ) (c : delayDoctrine.Color) : Fintype ((delaySystem k).State c) :=
  inferInstanceAs (Fintype (Fin (k + 3)))

/-- Exact closed-form characterization of `DepthRelation (delaySystem k) n`. -/
theorem delaySystem_depthRelation_iff (k n : ℕ) (x y : Fin (k + 3)) :
    DepthRelation (delaySystem k) n () x y ↔
      ∀ m ≤ n, decide (x.val ≤ m) = decide (y.val ≤ m) := by
  induction n generalizing x y with
  | zero =>
      constructor
      · intro h m hm
        have hm0 : m = 0 := Nat.eq_zero_of_le_zero hm
        subst hm0
        have h0 : decide (x.val = 0) = decide (y.val = 0) := h ()
        simpa [Nat.le_zero] using h0
      · intro h _
        have h0 : decide (x.val ≤ 0) = decide (y.val ≤ 0) := h 0 le_rfl
        change decide (x.val = 0) = decide (y.val = 0)
        simpa [Nat.le_zero] using h0
  | succ n ih =>
      constructor
      · intro h m hm
        cases m with
        | zero =>
            have h0 : decide (x.val = 0) = decide (y.val = 0) := h.1 ()
            simpa [Nat.le_zero] using h0
        | succ m =>
            have hstep := h.2 ⟨(), trivial⟩
            cases hstep with
            | live _ _ hrel =>
                have hsub := (ih (countdownStep x) (countdownStep y)).mp hrel m
                  (Nat.le_of_succ_le_succ hm)
                simpa [countdownStep, Nat.sub_le_iff_le_add] using hsub
      · intro h
        refine ⟨?_, ?_⟩
        · intro _
          have h0 : decide (x.val ≤ 0) = decide (y.val ≤ 0) := h 0 (Nat.zero_le _)
          change decide (x.val = 0) = decide (y.val = 0)
          simpa [Nat.le_zero] using h0
        · intro a
          rcases a with ⟨u, hu⟩
          cases u
          have hrel : DepthRelation (delaySystem k) n () (countdownStep x) (countdownStep y) := by
            apply (ih (countdownStep x) (countdownStep y)).mpr
            intro m hm
            have hm' : m + 1 ≤ n + 1 := Nat.succ_le_succ hm
            simpa [countdownStep, Nat.sub_le_iff_le_add] using h (m + 1) hm'
          exact OutcomeDoctrine.Outcome.Rel.live (D := delayDoctrine) (a := ()) () () hrel

/-- In `delaySystem k`, states `k + 1` and `k + 2` agree identically through horizon `k`. -/
theorem delaySystem_depth_k (k : ℕ) :
    DepthRelation (delaySystem k) k () ⟨k + 1, by omega⟩ ⟨k + 2, by omega⟩ := by
  rw [delaySystem_depthRelation_iff]
  intro m hm
  have h1 : ¬ (k + 1 ≤ m) := by omega
  have h2 : ¬ (k + 2 ≤ m) := by omega
  simp [h1, h2]

/-- In `delaySystem k`, states `k + 1` and `k + 2` separate at horizon `k + 1`. -/
theorem delaySystem_not_depth_succ (k : ℕ) :
    ¬ DepthRelation (delaySystem k) (k + 1) () ⟨k + 1, by omega⟩ ⟨k + 2, by omega⟩ := by
  rw [delaySystem_depthRelation_iff]
  intro h
  have hbad := h (k + 1) le_rfl
  have h2 : ¬ (k + 2 ≤ k + 1) := by omega
  simp [h2] at hbad

/-- Hence states `k + 1` and `k + 2` are not `FutureEquivalent` in `delaySystem k`. -/
theorem delaySystem_not_futureEquivalent (k : ℕ) :
    ¬ FutureEquivalent (delaySystem k) () ⟨k + 1, by omega⟩ ⟨k + 2, by omega⟩ :=
  fun hfe => delaySystem_not_depth_succ k (hfe (k + 1))

/-- `delaySystem k` is future-separated (minimal): distinct states have distinct complete futures. -/
theorem delaySystem_futureEquivalent_iff_eq (k : ℕ) (x y : Fin (k + 3)) :
    FutureEquivalent (delaySystem k) () x y ↔ x = y := by
  constructor
  · intro hfe
    apply Fin.ext
    have hx := (delaySystem_depthRelation_iff k x.val x y).mp (hfe x.val) x.val le_rfl
    have hy := (delaySystem_depthRelation_iff k y.val x y).mp (hfe y.val) y.val le_rfl
    have hxy : y.val ≤ x.val := by
      have : decide (y.val ≤ x.val) = true := by simpa using hx.symm
      exact of_decide_eq_true this
    have hyx : x.val ≤ y.val := by
      have : decide (x.val ≤ y.val) = true := by simpa using hy
      exact of_decide_eq_true this
    omega
  · rintro rfl
    exact futureEquivalent_refl (X := delaySystem k) () x

/-- `delaySystem k` is `FutureSeparated` in `VerificationKernel.Mechanics.Core.Crystallization`. -/
theorem delaySystem_futureSeparated (k : ℕ) :
    FutureSeparated (delaySystem k) := by
  intro c x y hfe
  cases c
  exact (delaySystem_futureEquivalent_iff_eq k x y).mp hfe

/-- The crystallized state space of `delaySystem k` is canonically equivalent to `Fin (k + 3)`. -/
def delaySystem_crystalEquiv (k : ℕ) :
    CrystalState (delaySystem k) () ≃ Fin (k + 3) where
  toFun := Quotient.lift id (fun x y hfe => (delaySystem_futureEquivalent_iff_eq k x y).mp hfe)
  invFun := crystalQuotient (delaySystem k) ()
  left_inv q := Quotient.inductionOn q (fun _ => rfl)
  right_inv _ := rfl

/-- **Unbounded Crystallization Delay Theorem:**
For every `k : ℕ`, there exists a finite-state `DeterministicSystem` (over the fixed single-color,
single-generator, Bool-observation doctrine) and two states `x, y` that agree through horizon `k`
yet separate at horizon `k + 1` (and thus are not future-equivalent). -/
theorem unbounded_crystallization_delay (k : ℕ) :
    ∃ (X : DeterministicSystem.{0, 0, 0} delayDoctrine delayRoster delayObservation),
      Nonempty (Fintype (X.State ())) ∧
        ∃ x y : X.State (),
          DepthRelation X k () x y ∧
          ¬ DepthRelation X (k + 1) () x y ∧
          ¬ FutureEquivalent X () x y :=
  ⟨delaySystem k, ⟨inferInstance⟩,
    ⟨k + 1, by omega⟩, ⟨k + 2, by omega⟩,
    delaySystem_depth_k k, delaySystem_not_depth_succ k, delaySystem_not_futureEquivalent k⟩

/-- **No Universal Finite Horizon Theorem:**
No fixed finite horizon `H : ℕ` certifies future equivalence across all finite-state deterministic
systems, even with a fixed 1-color, 1-generator, 1-bit observation doctrine. -/
theorem no_universal_finite_horizon :
    ¬ ∃ H : ℕ,
      ∀ (X : DeterministicSystem.{0, 0, 0} delayDoctrine delayRoster delayObservation),
        Nonempty (Fintype (X.State ())) →
        ∀ x y : X.State (), DepthRelation X H () x y → FutureEquivalent X () x y := by
  rintro ⟨H, hH⟩
  exact delaySystem_not_futureEquivalent H
    (hH (delaySystem H) ⟨inferInstance⟩ ⟨H + 1, by omega⟩ ⟨H + 2, by omega⟩
      (delaySystem_depth_k H))

/-! ### Tight `N - 1` Witness via Outcome-Constructor Distinction (`live` vs `nonlive`) -/

/-- Single-color, single-generator doctrine with one `live` tag and one `nonlive` tag. -/
def tightDoctrine : OutcomeDoctrine.{0} where
  Color := Unit
  Generator := fun _ => Unit
  LiveTag := fun _ => Unit
  target := fun _ _ => ()
  LiveLabel := fun _ _ => Unit
  NonliveTag := fun _ => Unit
  NonlivePayload := fun _ _ => Unit
  hasExclusion := fun _ => false

/-- All generators are admitted in `tightDoctrine`. -/
def tightRoster : GeneratorRoster tightDoctrine where
  Admitted := fun _ => True

/-- Trivial (empty) present observation doctrine: all states share one depth-0 class (`c₀ = 1`). -/
def tightObservation : ObservationDoctrine.{0, 0} tightDoctrine where
  Name := fun _ => PEmpty
  Value := fun i => PEmpty.elim i

/-- Explicit `(k + 2)`-state deterministic system whose present observations are trivial (`c₀ = 1`),
state `0` evaluates to `nonlive`, and states `s > 0` evaluate to `live (s - 1)`. -/
def tightDelaySystem (k : ℕ) :
    DeterministicSystem.{0, 0, 0} tightDoctrine tightRoster tightObservation where
  State := fun _ => Fin (k + 2)
  observe := fun i _ => PEmpty.elim i
  evaluate := fun _ s =>
    if s.val = 0 then
      OutcomeDoctrine.Outcome.nonlive () ()
    else
      OutcomeDoctrine.Outcome.live () () (countdownStep s)

instance : Unique tightDoctrine.Color := inferInstanceAs (Unique Unit)

instance (k : ℕ) (c : tightDoctrine.Color) : Fintype ((tightDelaySystem k).State c) :=
  inferInstanceAs (Fintype (Fin (k + 2)))

/-- Exact closed-form characterization of `DepthRelation (tightDelaySystem k) n`. -/
theorem tightDelaySystem_depthRelation_iff (k n : ℕ) (x y : Fin (k + 2)) :
    DepthRelation (tightDelaySystem k) n () x y ↔
      ∀ m < n, decide (x.val ≤ m) = decide (y.val ≤ m) := by
  induction n generalizing x y with
  | zero =>
      constructor
      · intro _ m hm
        exact absurd hm (Nat.not_lt_zero m)
      · intro _ i
        exact PEmpty.elim i
  | succ n ih =>
      constructor
      · intro h m hm
        have hstep := h.2 ⟨(), trivial⟩
        by_cases hx : x.val = 0
        · by_cases hy : y.val = 0
          · simp [hx, hy]
          · simp [tightDelaySystem, hx, hy] at hstep
            cases hstep
        · by_cases hy : y.val = 0
          · simp [tightDelaySystem, hx, hy] at hstep
            cases hstep
          · cases m with
            | zero =>
                have hx' : ¬ (x.val ≤ 0) := by omega
                have hy' : ¬ (y.val ≤ 0) := by omega
                simp [hx', hy']
            | succ m =>
                simp [tightDelaySystem, hx, hy] at hstep
                cases hstep with
                | live _ _ hrel =>
                    have hsub := (ih (countdownStep x) (countdownStep y)).mp hrel m
                      (Nat.lt_of_succ_lt_succ hm)
                    simpa [countdownStep, Nat.sub_le_iff_le_add] using hsub
      · intro h
        refine ⟨fun i => PEmpty.elim i, ?_⟩
        intro a
        rcases a with ⟨u, hu⟩
        cases u
        have h0 : decide (x.val ≤ 0) = decide (y.val ≤ 0) := h 0 (Nat.zero_lt_succ n)
        by_cases hx : x.val = 0
        · have hy : y.val = 0 := by
            have : decide (y.val ≤ 0) = true := by simpa [hx] using h0.symm
            exact Nat.eq_zero_of_le_zero (of_decide_eq_true this)
          change OutcomeDoctrine.Outcome.Rel (DepthRelation (tightDelaySystem k) n)
            (if x.val = 0 then OutcomeDoctrine.Outcome.nonlive () ()
              else OutcomeDoctrine.Outcome.live () () (countdownStep x))
            (if y.val = 0 then OutcomeDoctrine.Outcome.nonlive () ()
              else OutcomeDoctrine.Outcome.live () () (countdownStep y))
          simp only [hx, hy, ↓reduceIte]
          exact OutcomeDoctrine.Outcome.Rel.nonlive (D := tightDoctrine) (a := ()) () ()
        · have hy : y.val ≠ 0 := by
            intro hy0
            have hxeq : x.val = 0 := by
              have : decide (x.val ≤ 0) = true := by simpa [hy0] using h0
              exact Nat.eq_zero_of_le_zero (of_decide_eq_true this)
            exact hx hxeq
          have hrel : DepthRelation (tightDelaySystem k) n () (countdownStep x) (countdownStep y) := by
            apply (ih (countdownStep x) (countdownStep y)).mpr
            intro m hm
            have hm' : m + 1 < n + 1 := Nat.succ_lt_succ hm
            simpa [countdownStep, Nat.sub_le_iff_le_add] using h (m + 1) hm'
          change OutcomeDoctrine.Outcome.Rel (DepthRelation (tightDelaySystem k) n)
            (if x.val = 0 then OutcomeDoctrine.Outcome.nonlive () ()
              else OutcomeDoctrine.Outcome.live () () (countdownStep x))
            (if y.val = 0 then OutcomeDoctrine.Outcome.nonlive () ()
              else OutcomeDoctrine.Outcome.live () () (countdownStep y))
          simp only [hx, hy, ↓reduceIte]
          exact OutcomeDoctrine.Outcome.Rel.live (D := tightDoctrine) (a := ()) () () hrel

/-- In `tightDelaySystem k` (`N = k + 2` states), states `k` and `k + 1` agree at horizon `k`
(`= N - 2`) and separate at horizon `k + 1` (`= N - 1`). -/
theorem tightDelaySystem_depth_k_and_not_succ (k : ℕ) :
    DepthRelation (tightDelaySystem k) k () ⟨k, by omega⟩ ⟨k + 1, by omega⟩ ∧
    ¬ DepthRelation (tightDelaySystem k) (k + 1) () ⟨k, by omega⟩ ⟨k + 1, by omega⟩ := by
  constructor
  · rw [tightDelaySystem_depthRelation_iff]
    intro m hm
    have h1 : ¬ (k ≤ m) := by omega
    have h2 : ¬ (k + 1 ≤ m) := by omega
    simp [h1, h2]
  · rw [tightDelaySystem_depthRelation_iff]
    intro h
    have hbad := h k (Nat.lt_succ_self k)
    have h2 : ¬ (k + 1 ≤ k) := by omega
    simp [h2] at hbad

end UnboundedDelay

/-! ## Section 3: Equivalence-Class Counting & Sharp Moore/Hopcroft Upper Bound -/

section EquivalenceClassCount

open scoped Classical in
/-- Equivalence class of `x` under `R` as a `Finset α`. -/
noncomputable def eqClass {α : Type*} [Fintype α] (R : α → α → Prop) (x : α) : Finset α :=
  Finset.univ.filter (fun y => R x y)

open scoped Classical in
/-- The finite set of all equivalence classes of `R` on `α`. -/
noncomputable def eqClasses {α : Type*} [Fintype α] (R : α → α → Prop) : Finset (Finset α) :=
  Finset.univ.image (eqClass R)

/-- Exact count of equivalence classes of `R` on `α`. -/
noncomputable def numClasses {α : Type*} [Fintype α] (R : α → α → Prop) : ℕ :=
  (eqClasses R).card

section ClassLemmas

variable {α : Type*} [Fintype α]

theorem mem_eqClass_iff (R : α → α → Prop) (x y : α) :
    y ∈ eqClass R x ↔ R x y := by
  classical
  simp [eqClass]

theorem eqClass_eq_of_rel {R : α → α → Prop} (hR : Equivalence R) {x y : α} (hxy : R x y) :
    eqClass R x = eqClass R y := by
  ext z
  simp only [mem_eqClass_iff]
  exact ⟨fun hxz => hR.trans (hR.symm hxy) hxz, fun hyz => hR.trans hxy hyz⟩

theorem eqClass_ne_of_not_rel {R : α → α → Prop} (hR : Equivalence R) {x y : α} (hxy : ¬ R x y) :
    eqClass R x ≠ eqClass R y := by
  intro heq
  have hy : y ∈ eqClass R y := (mem_eqClass_iff R y y).mpr (hR.refl y)
  rw [← heq, mem_eqClass_iff] at hy
  exact hxy hy

/-- The number of equivalence classes never exceeds the carrier cardinality. -/
theorem numClasses_le_card (R : α → α → Prop) : numClasses R ≤ Fintype.card α := by
  classical
  unfold numClasses eqClasses
  calc
    (Finset.univ.image (eqClass R)).card ≤ (Finset.univ : Finset α).card := Finset.card_image_le
    _ = Fintype.card α := Finset.card_univ

/-- Any nonempty finite carrier has at least one equivalence class. -/
theorem one_le_numClasses (R : α → α → Prop) (x : α) : 1 ≤ numClasses R := by
  classical
  unfold numClasses eqClasses
  exact Finset.card_pos.mpr ⟨eqClass R x, Finset.mem_image_of_mem _ (Finset.mem_univ x)⟩

/-- Any two non-equivalent elements witness at least two distinct equivalence classes. -/
theorem two_le_numClasses_of_not_rel {R : α → α → Prop} (hR : Equivalence R)
    {x y : α} (hxy : ¬ R x y) :
    2 ≤ numClasses R := by
  classical
  unfold numClasses eqClasses
  have hne : eqClass R x ≠ eqClass R y := eqClass_ne_of_not_rel hR hxy
  have hsub : ({eqClass R x, eqClass R y} : Finset (Finset α)) ⊆ Finset.univ.image (eqClass R) := by
    intro C hC
    simp only [Finset.mem_insert, Finset.mem_singleton] at hC
    rcases hC with rfl | rfl <;> exact Finset.mem_image_of_mem _ (Finset.mem_univ _)
  have hcard : ({eqClass R x, eqClass R y} : Finset (Finset α)).card = 2 :=
    Finset.card_pair hne
  exact hcard ▸ Finset.card_le_card hsub

/-- **Strict Partition Refinement Lemma:**
If equivalence relation `S` strictly refines `R` on a finite carrier `α`, then `S` has strictly
more equivalence classes than `R`. -/
theorem numClasses_lt_of_strict_refinement
    {R S : α → α → Prop}
    (hR : Equivalence R) (hS : Equivalence S)
    (hle : ∀ u v, S u v → R u v)
    {x y : α} (hRxy : R x y) (hSxy : ¬ S x y) :
    numClasses R < numClasses S := by
  classical
  let coarsen : Finset α → Finset α :=
    fun C => Finset.univ.filter (fun z => ∃ w ∈ C, R w z)
  have hcoarsen : ∀ u : α, coarsen (eqClass S u) = eqClass R u := by
    intro u
    ext z
    simp only [coarsen, Finset.mem_filter, Finset.mem_univ, true_and, mem_eqClass_iff]
    constructor
    · rintro ⟨w, huw, hwz⟩
      exact hR.trans (hle u w huw) hwz
    · intro huz
      exact ⟨u, hS.refl u, huz⟩
  have hmem_y : eqClass S y ∈ eqClasses S := by
    unfold eqClasses
    exact Finset.mem_image_of_mem _ (Finset.mem_univ y)
  have hne_xy : eqClass S x ≠ eqClass S y := eqClass_ne_of_not_rel hS hSxy
  have himg_eq : ((eqClasses S).erase (eqClass S y)).image coarsen = eqClasses R := by
    ext C
    simp only [Finset.mem_image, eqClasses, Finset.mem_erase, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨D, ⟨_, ⟨u, rfl⟩⟩, rfl⟩
      exact ⟨u, (hcoarsen u).symm⟩
    · rintro ⟨u, rfl⟩
      by_cases hu : eqClass S u = eqClass S y
      · refine ⟨eqClass S x, ⟨hne_xy, ⟨x, rfl⟩⟩, ?_⟩
        have huy : S u y := by
          have hy : y ∈ eqClass S y := (mem_eqClass_iff S y y).mpr (hS.refl y)
          rw [← hu, mem_eqClass_iff] at hy
          exact hy
        rw [hcoarsen x]
        exact eqClass_eq_of_rel hR (hR.trans hRxy (hR.symm (hle u y huy)))
      · refine ⟨eqClass S u, ⟨hu, ⟨u, rfl⟩⟩, hcoarsen u⟩
  have hle_erase : numClasses R ≤ ((eqClasses S).erase (eqClass S y)).card := by
    rw [numClasses, ← himg_eq]
    exact Finset.card_image_le
  have herase_lt : ((eqClasses S).erase (eqClass S y)).card < numClasses S :=
    Finset.card_erase_lt_of_mem hmem_y
  exact Nat.lt_of_le_of_lt hle_erase herase_lt

end ClassLemmas

end EquivalenceClassCount

section MooreUpperBound

universe uSemantic uState

variable
    {D : OutcomeDoctrine.{uSemantic}}
    {G : GeneratorRoster D}
    {O : ObservationDoctrine.{uSemantic, uSemantic} D}

/-- Combined depth-`n` equivalence relation on the total color-indexed state carrier
`Σ c : D.Color, X.State c`. -/
def TotalDepthRel (X : DeterministicSystem D G O) (n : ℕ)
    (p q : Σ c : D.Color, X.State c) : Prop :=
  ∃ h : p.1 = q.1, DepthRelation X n q.1 (h ▸ p.2) q.2

theorem totalDepthRel_mk_iff (X : DeterministicSystem D G O) (n : ℕ)
    (c : D.Color) (x y : X.State c) :
    TotalDepthRel X n ⟨c, x⟩ ⟨c, y⟩ ↔ DepthRelation X n c x y := by
  constructor
  · rintro ⟨h, hrel⟩
    simpa using hrel
  · intro hrel
    exact ⟨rfl, hrel⟩

theorem totalDepthRel_equivalence (X : DeterministicSystem D G O) (n : ℕ) :
    Equivalence (TotalDepthRel X n) where
  refl p := ⟨rfl, depthRelation_refl n p.1 p.2⟩
  symm := by
    rintro ⟨c₁, x₁⟩ ⟨c₂, x₂⟩ ⟨h, hrel⟩
    cases h
    exact ⟨rfl, depthRelation_symm n hrel⟩
  trans := by
    rintro ⟨c₁, x₁⟩ ⟨c₂, x₂⟩ ⟨c₃, x₃⟩ ⟨h12, hr12⟩ ⟨h23, hr23⟩
    cases h12
    cases h23
    exact ⟨rfl, depthRelation_trans n hr12 hr23⟩

theorem totalDepthRel_succ_implies (X : DeterministicSystem D G O) (n : ℕ)
    (p q : Σ c : D.Color, X.State c)
    (h : TotalDepthRel X (n + 1) p q) :
    TotalDepthRel X n p q := by
  rcases h with ⟨hEq, hrel⟩
  exact ⟨hEq, depthRelation_succ_implies n hrel⟩

/-- Until stabilization occurs at depth `n`, each refinement step `0 → 1 → … → n + 1` strictly
increases the equivalence-class count by at least `1`. -/
theorem numClasses_totalDepthRel_ge_of_not_stabilized
    (X : DeterministicSystem D G O)
    [Fintype (Σ c : D.Color, X.State c)]
    (n : ℕ)
    (hnot : ¬ ∀ c (x y : X.State c),
      DepthRelation X n c x y → DepthRelation X (n + 1) c x y) :
    ∀ j ≤ n + 1,
      numClasses (TotalDepthRel X 0) + j ≤ numClasses (TotalDepthRel X j) := by
  intro j
  induction j with
  | zero =>
      intro _
      simp
  | succ j ih =>
      intro hj
      have hjn : j ≤ n := Nat.le_of_succ_le_succ hj
      have hih : numClasses (TotalDepthRel X 0) + j ≤ numClasses (TotalDepthRel X j) :=
        ih (Nat.le_succ_of_le hjn)
      rcases strict_refinement_before_stabilization X n hnot j hjn with
        ⟨c, x, y, hDj, hNotDsucc⟩
      have hlt : numClasses (TotalDepthRel X j) < numClasses (TotalDepthRel X (j + 1)) :=
        numClasses_lt_of_strict_refinement
          (totalDepthRel_equivalence X j)
          (totalDepthRel_equivalence X (j + 1))
          (totalDepthRel_succ_implies X j)
          ((totalDepthRel_mk_iff X j c x y).mpr hDj)
          (fun h => hNotDsucc ((totalDepthRel_mk_iff X (j + 1) c x y).mp h))
      omega

/-- **Exact Finite-Carrier Stabilization Depth (`N - c₀`):**
In ANY finite-carrier deterministic system with total state count
`N = Fintype.card (Σ c, X.State c)` and depth-0 observation-partition count
`c₀ = numClasses (TotalDepthRel X 0)`, the tower stabilizes by horizon `N - c₀`. -/
theorem finite_carrier_step_stabilizes_exact
    (X : DeterministicSystem D G O)
    [Fintype (Σ c : D.Color, X.State c)] :
    let N := Fintype.card (Σ c : D.Color, X.State c)
    let c₀ := numClasses (TotalDepthRel X 0)
    ∀ c (x y : X.State c),
      DepthRelation X (N - c₀) c x y → DepthRelation X (N - c₀ + 1) c x y := by
  intro N c₀
  by_contra hnot
  have hge := numClasses_totalDepthRel_ge_of_not_stabilized X (N - c₀) hnot (N - c₀ + 1) le_rfl
  have hle : numClasses (TotalDepthRel X (N - c₀ + 1)) ≤ N :=
    numClasses_le_card (TotalDepthRel X (N - c₀ + 1))
  have hc0_le : c₀ ≤ N := numClasses_le_card (TotalDepthRel X 0)
  omega

/-- **Sharp Exact Finite-Carrier Stabilization Theorem (`N - c₀`):**
Complete future equivalence coincides with horizon `N - c₀` (and every horizon `m ≥ N - c₀`). -/
theorem finite_carrier_stabilization_exact
    (X : DeterministicSystem D G O)
    [Fintype (Σ c : D.Color, X.State c)]
    (c : D.Color) (x y : X.State c) :
    FutureEquivalent X c x y ↔
      DepthRelation X
        (Fintype.card (Σ c : D.Color, X.State c) - numClasses (TotalDepthRel X 0)) c x y :=
  futureEquivalent_iff_depthRelation_of_step X
    (Fintype.card (Σ c : D.Color, X.State c) - numClasses (TotalDepthRel X 0))
    (finite_carrier_step_stabilizes_exact X) c x y

/-- **General Finite-Carrier Moore/Hopcroft Upper Bound (`N - 1`):**
For ANY finite-carrier deterministic system `X`, complete future equivalence coincides with
`DepthRelation X (N - 1)` where `N = Fintype.card (Σ c, X.State c)`. -/
theorem finite_carrier_moore_bound
    (X : DeterministicSystem D G O)
    [Fintype (Σ c : D.Color, X.State c)]
    (c : D.Color) (x y : X.State c) :
    FutureEquivalent X c x y ↔
      DepthRelation X (Fintype.card (Σ c : D.Color, X.State c) - 1) c x y := by
  have hc0 : 1 ≤ numClasses (TotalDepthRel X 0) :=
    one_le_numClasses (TotalDepthRel X 0) ⟨c, x⟩
  have hle :
      Fintype.card (Σ c : D.Color, X.State c) - numClasses (TotalDepthRel X 0) ≤
        Fintype.card (Σ c : D.Color, X.State c) - 1 :=
    Nat.sub_le_sub_left hc0 _
  constructor
  · intro hfe
    exact hfe _
  · intro hN1
    exact (finite_carrier_stabilization_exact X c x y).mpr
      (depthRelation_le_of_le X hle hN1)

/-- **Classic Moore Split-Observation Upper Bound (`N - 2`):**
Whenever at least two states are distinguished at depth `0` (i.e. present observations are not
constant across the state space), complete future equivalence already stabilizes by horizon `N - 2`. -/
theorem finite_carrier_moore_bound_of_obs_split
    (X : DeterministicSystem D G O)
    [Fintype (Σ c : D.Color, X.State c)]
    (hsplit : ∃ (c₀ : D.Color) (u v : X.State c₀), ¬ PresentEquivalent X c₀ u v)
    (c : D.Color) (x y : X.State c) :
    FutureEquivalent X c x y ↔
      DepthRelation X (Fintype.card (Σ c : D.Color, X.State c) - 2) c x y := by
  rcases hsplit with ⟨c₀, u, v, hne⟩
  have hc0 : 2 ≤ numClasses (TotalDepthRel X 0) :=
    two_le_numClasses_of_not_rel (totalDepthRel_equivalence X 0)
      (fun h => hne ((totalDepthRel_mk_iff X 0 c₀ u v).mp h))
  have hle :
      Fintype.card (Σ c : D.Color, X.State c) - numClasses (TotalDepthRel X 0) ≤
        Fintype.card (Σ c : D.Color, X.State c) - 2 :=
    Nat.sub_le_sub_left hc0 _
  constructor
  · intro hfe
    exact hfe _
  · intro hN2
    exact (finite_carrier_stabilization_exact X c x y).mpr
      (depthRelation_le_of_le X hle hN2)

/-- Specialization of the Moore/Hopcroft bound to single-color systems (`Unique D.Color`). -/
theorem single_color_moore_bound
    [Unique D.Color]
    (X : DeterministicSystem D G O)
    [Fintype (X.State default)]
    (x y : X.State default) :
    FutureEquivalent X default x y ↔
      DepthRelation X (Fintype.card (X.State default) - 1) default x y := by
  letI : Fintype D.Color := Fintype.ofSubsingleton default
  letI : ∀ c : D.Color, Fintype (X.State c) := fun c =>
    (Unique.eq_default c).symm ▸ (inferInstance : Fintype (X.State default))
  have hcard : Fintype.card (Σ c : D.Color, X.State c) = Fintype.card (X.State default) := by
    rw [Fintype.card_sigma, Fintype.sum_unique]
  simpa [hcard] using finite_carrier_moore_bound X default x y

/-- Specialization of the classic `N - 2` Moore bound to single-color systems with non-constant
present observations. -/
theorem single_color_moore_bound_of_obs_split
    [Unique D.Color]
    (X : DeterministicSystem D G O)
    [Fintype (X.State default)]
    (hsplit : ∃ u v : X.State default, ¬ PresentEquivalent X default u v)
    (x y : X.State default) :
    FutureEquivalent X default x y ↔
      DepthRelation X (Fintype.card (X.State default) - 2) default x y := by
  letI : Fintype D.Color := Fintype.ofSubsingleton default
  letI : ∀ c : D.Color, Fintype (X.State c) := fun c =>
    (Unique.eq_default c).symm ▸ (inferInstance : Fintype (X.State default))
  have hcard : Fintype.card (Σ c : D.Color, X.State c) = Fintype.card (X.State default) := by
    rw [Fintype.card_sigma, Fintype.sum_unique]
  rcases hsplit with ⟨u, v, hne⟩
  simpa [hcard] using finite_carrier_moore_bound_of_obs_split X ⟨default, u, v, hne⟩ default x y

/-- **Bridge to `VerificationKernel.Mechanics.Core.Crystallization`:**
On any finite-carrier deterministic system, the terminal crystallized quotient `crystalQuotient X`
already stabilizes at finite horizon `N - 1` (`N = Fintype.card (Σ c, X.State c)`). -/
theorem crystalQuotient_eq_iff_depthRelation_moore
    (X : DeterministicSystem D G O)
    [Fintype (Σ c : D.Color, X.State c)]
    (c : D.Color) (x y : X.State c) :
    crystalQuotient X c x = crystalQuotient X c y ↔
      DepthRelation X (Fintype.card (Σ c : D.Color, X.State c) - 1) c x y :=
  (crystalQuotient_eq_iff X c x y).trans (finite_carrier_moore_bound X c x y)

end MooreUpperBound

/-! ## Section 4: Exact Tightness of Both Bounds (`N - 2` and `N - 1`) -/

section Tightness

/-- **Tightness of the `N - 2` Moore Bound:**
For every `k : ℕ`, `delaySystem k` has `N = k + 3` states with split present observations;
horizon `N - 2 = k + 1` certifies future equivalence, while `N - 3 = k` strictly fails. -/
theorem moore_bound_tight (k : ℕ) :
    Fintype.card ((delaySystem k).State ()) = k + 3 ∧
      (∀ x y : (delaySystem k).State (),
        FutureEquivalent (delaySystem k) () x y ↔
          DepthRelation (delaySystem k) (Fintype.card ((delaySystem k).State ()) - 2) () x y) ∧
      (∃ x y : (delaySystem k).State (),
        DepthRelation (delaySystem k) (Fintype.card ((delaySystem k).State ()) - 3) () x y ∧
          ¬ FutureEquivalent (delaySystem k) () x y) := by
  have hcard : Fintype.card ((delaySystem k).State ()) = k + 3 := Fintype.card_fin (k + 3)
  refine ⟨hcard, ?_, ?_⟩
  · intro x y
    apply single_color_moore_bound_of_obs_split (delaySystem k)
    refine ⟨⟨0, by omega⟩, ⟨1, by omega⟩, ?_⟩
    intro h
    have h0 := h ()
    simp [delaySystem] at h0
  · refine ⟨⟨k + 1, by omega⟩, ⟨k + 2, by omega⟩, ?_, delaySystem_not_futureEquivalent k⟩
    rw [hcard]
    exact delaySystem_depth_k k

/-- **Tightness of the General `N - 1` `DeterministicSystem` Bound:**
For every `k : ℕ`, `tightDelaySystem k` has `N = k + 2` states; horizon `N - 1 = k + 1` certifies
future equivalence, while `N - 2 = k` strictly fails. -/
theorem general_bound_tight (k : ℕ) :
    Fintype.card ((tightDelaySystem k).State ()) = k + 2 ∧
      (∀ x y : (tightDelaySystem k).State (),
        FutureEquivalent (tightDelaySystem k) () x y ↔
          DepthRelation (tightDelaySystem k) (Fintype.card ((tightDelaySystem k).State ()) - 1) () x y) ∧
      (∃ x y : (tightDelaySystem k).State (),
        DepthRelation (tightDelaySystem k) (Fintype.card ((tightDelaySystem k).State ()) - 2) () x y ∧
          ¬ FutureEquivalent (tightDelaySystem k) () x y) := by
  have hcard : Fintype.card ((tightDelaySystem k).State ()) = k + 2 := Fintype.card_fin (k + 2)
  refine ⟨hcard, ?_, ?_⟩
  · intro x y
    exact single_color_moore_bound (tightDelaySystem k) x y
  · rcases tightDelaySystem_depth_k_and_not_succ k with ⟨hk, hnot⟩
    refine ⟨⟨k, by omega⟩, ⟨k + 1, by omega⟩, ?_, fun hfe => hnot (hfe (k + 1))⟩
    rw [hcard]
    exact hk

end Tightness

end SequenceOptim.Foundations.CrystallizationDelay
