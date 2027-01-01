import Mathlib

/-!
# Minimum width and finite witnesses for switched linear dynamics

A letter chooses a linear transition and a final linear functional reads the state. The Hankel
row at prefix `u` records all future responses `v ↦ f (u ++ v)`. Their span characterizes
the minimum possible linear state dimension. This is the classical weighted-automata
realization theorem (Carlyle–Paz, Fliess); see Stefan Kiefer, arXiv:2009.01217.
-/

namespace SequenceOptim.Crystallization.SwitchedHankelRealization

variable {K α E : Type} [Field K] [AddCommGroup E] [Module K E]

/-- Transition along a word in reading order. -/
def wordMap (T : α → E →ₗ[K] E) : List α → E →ₗ[K] E
  | [] => LinearMap.id
  | a :: w => (wordMap T w).comp (T a)

theorem wordMap_apply (T : α → E →ₗ[K] E) (w : List α) (x : E) :
    wordMap T w x = w.foldl (fun z a => T a z) x := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih => exact ih (T a x)

theorem wordMap_append (T : α → E →ₗ[K] E) (u v : List α) (x : E) :
    wordMap T (u ++ v) x = wordMap T v (wordMap T u x) := by
  simp only [wordMap_apply, List.foldl_append]

/-- Continuation response after reading the prefix. -/
def row (f : List α → K) (u : List α) (v : List α) : K := f (u ++ v)

/-- The full predictive row space includes every reachable prefix. -/
def rowSpace (f : List α → K) : Submodule K (List α → K) :=
  Submodule.span K (Set.range (row f))

private def rowState (f : List α → K) (u : List α) : rowSpace f :=
  ⟨row f u, Submodule.subset_span ⟨u, rfl⟩⟩

private def shift (a : α) : (List α → K) →ₗ[K] (List α → K) :=
  LinearMap.pi fun v => LinearMap.proj (a :: v)

private theorem shift_row (f : List α → K) (a : α) (u : List α) :
    shift a (row f u) = row f (u ++ [a]) := by
  ext v
  change f (u ++ a :: v) = f ((u ++ [a]) ++ v)
  simp

private theorem shift_preserves (f : List α → K) (a : α) :
    rowSpace f ≤ (rowSpace f).comap (shift a) := by
  apply Submodule.span_le.mpr
  rintro _ ⟨u, rfl⟩
  change shift a (row f u) ∈ rowSpace f
  rw [shift_row]
  exact (rowState f _).property

private def rowStep (f : List α → K) (a : α) : rowSpace f →ₗ[K] rowSpace f :=
  (shift a).restrict (shift_preserves f a)

private theorem rowStep_state (f : List α → K) (a : α) (u : List α) :
    rowStep f a (rowState f u) = rowState f (u ++ [a]) :=
  Subtype.ext (shift_row f a u)

/-- A linear realization maps every reached state to the entire row of its past word.
Consequently its dimension bounds every linearly independent family of such rows. -/
theorem rowSpace_le_observationRange (x : E) (T : α → E →ₗ[K] E) (o : E →ₗ[K] K)
    (f : List α → K) (h : ∀ w, o (wordMap T w x) = f w) :
    rowSpace f ≤ LinearMap.range (LinearMap.pi fun v => o.comp (wordMap T v)) := by
  apply Submodule.span_le.mpr
  rintro _ ⟨u, rfl⟩
  refine ⟨wordMap T u x, ?_⟩
  funext v
  exact (congrArg o (wordMap_append T u v x).symm).trans (h (u ++ v))

/-- Over any field and alphabet, a width-`n` switched linear realization exists exactly
when the continuation row space is finite-dimensional with dimension at most `n`.
The separate finiteness condition matters since Lean assigns infinite-dimensional spaces
natural-number finrank zero. Zero width is included. -/
theorem realizes_iff_hankel_finrank (f : List α → K) (n : ℕ) :
    (∃ (x : Fin n → K) (T : α → (Fin n → K) →ₗ[K] (Fin n → K))
        (o : (Fin n → K) →ₗ[K] K),
        ∀ w : List α, o (w.foldl (fun z a => T a z) x) = f w) ↔
      Module.Finite K (rowSpace f) ∧ Module.finrank K (rowSpace f) ≤ n := by
  constructor
  · rintro ⟨x, T, o, h⟩
    let obs := LinearMap.pi fun v => o.comp (wordMap T v)
    have hle : rowSpace f ≤ LinearMap.range obs :=
      rowSpace_le_observationRange x T o f (by simpa only [wordMap_apply] using h)
    letI := Submodule.finiteDimensional_of_le hle
    exact ⟨inferInstance, (Submodule.finrank_mono hle).trans
      (by simpa using LinearMap.finrank_range_le obs)⟩
  · rintro ⟨hfinite, hdim⟩
    letI := hfinite
    have hdim' : Module.finrank K (rowSpace f) ≤ Module.finrank K (Fin n → K) := by
      simpa using hdim
    obtain ⟨enc, hinj⟩ := finrank_le_iff_exists_linearMap.mp hdim'
    let dec := enc.leftInverse
    have retract (z : rowSpace f) : dec (enc z) = z :=
      LinearMap.leftInverse_apply_of_inj (LinearMap.ker_eq_bot.mpr hinj) z
    let T := fun a => (enc.comp (rowStep f a)).comp dec
    let o : (Fin n → K) →ₗ[K] K := ((LinearMap.proj []).comp (rowSpace f).subtype).comp dec
    have hword (w u : List α) :
        wordMap T w (enc (rowState f u)) = enc (rowState f (u ++ w)) := by
      induction w generalizing u with
      | nil => simp [wordMap]
      | cons a w ih =>
        change wordMap T w (enc (rowStep f a (dec (enc (rowState f u))))) = _
        rw [retract, rowStep_state, ih]
        simp
    refine ⟨enc (rowState f []), T, o, fun w => ?_⟩
    rw [← wordMap_apply, hword, List.nil_append]
    change (dec (enc (rowState f w))).val [] = f w
    rw [retract]
    simp [rowState, row]

/-- States spanned by words of length strictly below a given horizon. -/
private def shortSpan (T : α → E →ₗ[K] E) (x : E) (k : ℕ) : Submodule K E :=
  Submodule.span K {z | ∃ w : List α, w.length < k ∧ wordMap T w x = z}

private theorem shortSpan_mono (T : α → E →ₗ[K] E) (x : E) :
    Monotone (shortSpan T x) := by
  intro k l h
  apply Submodule.span_mono
  rintro z ⟨w, hw, hz⟩
  exact ⟨w, hw.trans_le h, hz⟩

private theorem shortSpan_step (T : α → E →ₗ[K] E) (x : E) (a : α) (k : ℕ) :
    shortSpan T x k ≤ (shortSpan T x (k + 1)).comap (T a) := by
  apply Submodule.span_le.mpr
  rintro _ ⟨w, hw, rfl⟩
  apply Submodule.subset_span
  exact ⟨w ++ [a], by simpa using hw, wordMap_append T w [a] x⟩

private theorem orbit_in_stable_span (T : α → E →ₗ[K] E) (x : E) (k : ℕ)
    (hstable : shortSpan T x (k + 1) ≤ shortSpan T x k) (w : List α) :
    wordMap T w x ∈ shortSpan T x k := by
  have hx : x ∈ shortSpan T x k :=
    hstable (Submodule.subset_span ⟨[], Nat.zero_lt_succ k, rfl⟩)
  suffices ∀ z ∈ shortSpan T x k, wordMap T w z ∈ shortSpan T x k from this x hx
  induction w with
  | nil => exact fun _ hz => hz
  | cons a w ih => exact fun z hz => ih (T a z) (hstable (shortSpan_step T x a k hz))

/-- A nonzero scalar output of a switched linear machine has a witnessing word shorter
than its state dimension. Letter transitions need not commute and the alphabet can be infinite. -/
theorem exists_short_nonzero_word {n : ℕ} (x : Fin n → K)
    (T : α → (Fin n → K) →ₗ[K] (Fin n → K)) (o : (Fin n → K) →ₗ[K] K)
    (hn : ∃ w : List α, o (w.foldl (fun z a => T a z) x) ≠ 0) :
    ∃ w : List α, w.length < n ∧ o (w.foldl (fun z a => T a z) x) ≠ 0 := by
  classical
  have hplateau : ∃ k ≤ n, shortSpan T x (k + 1) ≤ shortSpan T x k := by
    by_contra! growth
    have hdim : ∀ k ≤ n + 1, k ≤ Module.finrank K (shortSpan T x k) := by
      intro k
      induction k with
      | zero => simp
      | succ k ih =>
        intro hk
        have hkn : k ≤ n := by omega
        have hlt : shortSpan T x k < shortSpan T x (k + 1) :=
          lt_of_le_not_ge (shortSpan_mono T x (Nat.le_succ k)) (growth k hkn)
        exact Nat.succ_le_of_lt (lt_of_le_of_lt (ih (by omega))
          (Submodule.finrank_lt_finrank_of_lt hlt))
    have h := hdim (n + 1) le_rfl
    have hcap : Module.finrank K (shortSpan T x (n + 1)) ≤ n := by
      simpa using (shortSpan T x (n + 1)).finrank_le
    omega
  obtain ⟨k, hkn, hstable⟩ := hplateau
  obtain ⟨u, hu⟩ := hn
  rw [← wordMap_apply] at hu
  by_contra! hzero
  have hker : shortSpan T x n ≤ LinearMap.ker o := by
    apply Submodule.span_le.mpr
    rintro _ ⟨v, hv, rfl⟩
    exact (wordMap_apply T v x) ▸ hzero v hv
  exact hu (hker (shortSpan_mono T x hkn (orbit_in_stable_span T x k hstable u)))

end SequenceOptim.Crystallization.SwitchedHankelRealization
