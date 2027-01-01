import SequenceOptim.Emergence.DeltaNetHouseholderContraction

/-! # Shortest distinguishing futures in native Gated DeltaNet memory

The most recent write is the head of a context. Both memories receive the
same keys, values and gates. Scalar readouts may be chosen from any roster.
-/

namespace SequenceOptim.Emergence.DeltaNetFutureRoutes

open SequenceOptim.Emergence.DeltaNetHouseholderContraction

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- One common write specified by the source recurrence. -/
structure Write (E F : Type*) where
  decay : ℝ
  strength : ℝ
  key : E
  value : F
  /-- Alternative write strength in the comparison context. -/
  baseline : ℝ := 0

/-- The comparison corner has the same decay, key and value. -/
def Write.off (a : Write E F) : Write E F := {a with strength := a.baseline}

/-- The change in write strength between corners can be measured at two interior gates. -/
def Write.increment (a : Write E F) : Write E F := {a with strength := a.strength - a.baseline}

/-- Compute the actual memory in chronological order, with latest write first in the list. -/
noncomputable def native (S : E →ₗ[ℝ] F) : List (Write E F) → E →ₗ[ℝ] F
  | [] => S
  | a :: w => deltaMemUpdate a.decay a.strength a.key a.value (native S w)

/-- A difference between two actual memories on one common future. -/
noncomputable def gap (r : F →ₗ[ℝ] ℝ) (S T : E →ₗ[ℝ] F) (w : List (Write E F)) (q : E) : ℝ :=
  r (native S w q) - r (native T w q)

/-- The rank-one query transfer coefficient at one write. -/
noncomputable def link (a : Write E F) (q : E) : ℝ :=
  -(a.decay * a.strength * inner ℝ a.key q)

/-- Ordered key-overlap product, ending at the difference of the original memory reads. -/
noncomputable def route (r : F →ₗ[ℝ] ℝ) (S T : E →ₗ[ℝ] F) : List (Write E F) → E → ℝ
  | [], q => r (S q) - r (T q)
  | a :: w, q => link a q * route r S T w a.key

variable (r : F →ₗ[ℝ] ℝ) (S T : E →ₗ[ℝ] F)

/-- Shared source writes cancel even for arbitrary value vectors and non-unit keys. -/
theorem gap_cons (a : Write E F) (w : List (Write E F)) (q : E) :
    gap r S T (a :: w) q = a.decay * gap r S T w q + link a q * gap r S T w a.key := by
  simp only [gap, native, deltaMemUpdate, LinearMap.coe_mk, AddHom.coe_mk, gatedDeltaOp,
    deltaHouseholder, map_add, map_smul, map_sub, smul_eq_mul, link]
  ring

/-- A detected readout has an ordered subword with every key transfer nonzero. -/
theorem exists_route_of_gap (w : List (Write E F)) (q : E) (h : gap r S T w q ≠ 0) :
    ∃ u, u.Sublist w ∧ route r S T u q ≠ 0 := by
  induction w generalizing q with
  | nil => exact ⟨[], .slnil, h⟩
  | cons a w ih =>
    by_cases hq : gap r S T w q = 0
    · rw [gap_cons, hq, mul_zero, zero_add] at h
      obtain ⟨u, hu, hk⟩ := ih a.key (right_ne_zero_of_mul h)
      exact ⟨a :: u, hu.cons_cons a, mul_ne_zero (left_ne_zero_of_mul h) hk⟩
    · obtain ⟨u, hu, hk⟩ := ih q hq
      exact ⟨u, hu.cons a, hk⟩

/-- A nonzero route can be isolated on an actual subword using ordinary active writes. -/
theorem exists_gap_of_route (w : List (Write E F)) (q : E) (h : route r S T w q ≠ 0) :
    ∃ u, u.Sublist w ∧ gap r S T u q ≠ 0 := by
  induction w generalizing q with
  | nil => exact ⟨[], .slnil, h⟩
  | cons a w ih =>
    change link a q * route r S T w a.key ≠ 0 at h
    obtain ⟨u, hu, hk⟩ := ih a.key (right_ne_zero_of_mul h)
    by_cases hq : gap r S T u q = 0
    · refine ⟨a :: u, hu.cons_cons a, ?_⟩
      rw [gap_cons, hq, mul_zero, zero_add]
      exact mul_ne_zero (left_ne_zero_of_mul h) hk
    · exact ⟨u, hu.cons a, hq⟩

/-- When every proper subword has matched reads, the full context gap is exactly the
single ordered product. In particular there can be no cancellation at first detection. -/
theorem gap_eq_route_at_first (w : List (Write E F)) (q : E)
    (short : ∀ u, u.Sublist w → u.length < w.length → gap r S T u q = 0) :
    gap r S T w q = route r S T w q := by
  induction w generalizing q with
  | nil => rfl
  | cons a w ih =>
    have hw := short w (List.Sublist.refl w |>.cons a) (by simp)
    rw [gap_cons, hw, mul_zero, zero_add, route]
    by_cases hl : link a q = 0
    · simp [hl]
    · congr 1
      apply ih a.key
      intro u hu hlen
      have hq := short u (hu.cons a) (by simp; omega)
      have hau := short (a :: u) (hu.cons_cons a) (by simpa using hlen)
      rw [gap_cons, hq, mul_zero, zero_add] at hau
      exact (mul_eq_zero.mp hau).resolve_left hl

/-- Admitted contexts are paired with their allowable readouts and queries.
Deletion must keep that same readout and query admissible. -/
theorem detectable_by_iff_route_by
    (allow : List (Write E F) → (F →ₗ[ℝ] ℝ) → E → Prop)
    (closed : ∀ {u w r q}, u.Sublist w → allow w r q → allow u r q) (n : ℕ) :
    (∃ w r q, allow w r q ∧ w.length ≤ n ∧ gap r S T w q ≠ 0) ↔
      ∃ w r q, allow w r q ∧ w.length ≤ n ∧ route r S T w q ≠ 0 := by
  constructor
  · rintro ⟨w, ρ, q, ha, hn, h⟩
    obtain ⟨u, hu, hr⟩ := exists_route_of_gap ρ S T w q h
    exact ⟨u, ρ, q, closed hu ha, hu.length_le.trans hn, hr⟩
  · rintro ⟨w, ρ, q, ha, hn, h⟩
    obtain ⟨u, hu, hr⟩ := exists_gap_of_route ρ S T w q h
    exact ⟨u, ρ, q, closed hu ha, hu.length_le.trans hn, hr⟩

/-- Full mixed gate difference across the indicated corners. -/
noncomputable def contrast : List (Write E F) → (List (Write E F) → ℝ) → ℝ
  | [], f => f []
  | a :: w, f => contrast w (fun u => f (a :: u)) - contrast w (fun u => f (a.off :: u))

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F] in
theorem contrast_sub (w : List (Write E F)) (f g : List (Write E F) → ℝ) :
    contrast w (fun u => f u - g u) = contrast w f - contrast w g := by
  induction w generalizing f g with
  | nil => rfl
  | cons a w ih =>
    simp only [contrast, ih]
    ring

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F] in
theorem contrast_mul (w : List (Write E F)) (c : ℝ) (f : List (Write E F) → ℝ) :
    contrast w (fun u => c * f u) = c * contrast w f := by
  induction w generalizing f with
  | nil => rfl
  | cons a w ih =>
    simp only [contrast, ih]
    ring

/-- Exact arbitrary-order gate contrast on the native recurrence. -/
theorem contrast_eq_route (w : List (Write E F)) (q : E) :
    contrast w (fun u => gap r S T u q) = route r S T (w.map Write.increment) q := by
  induction w generalizing q with
  | nil => rfl
  | cons a w ih =>
    rw [contrast, ← contrast_sub]
    have he : (fun u => gap r S T (a :: u) q - gap r S T (a.off :: u) q) =
        fun u => link a.increment q * gap r S T u a.key := by
      funext u
      simp only [gap_cons, Write.off, Write.increment, link]
      ring
    rw [he, contrast_mul, ih, List.map_cons, route]
    rfl

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F] in
theorem contrast_congr_length (w : List (Write E F)) (f g : List (Write E F) → ℝ)
    (h : ∀ u, u.length = w.length → f u = g u) : contrast w f = contrast w g := by
  induction w generalizing f g with
  | nil => exact h [] rfl
  | cons a w ih =>
    change contrast w (fun u => f (a :: u)) - contrast w (fun u => f (a.off :: u)) =
      contrast w (fun u => g (a :: u)) - contrast w (fun u => g (a.off :: u))
    exact congrArg₂ (· - ·)
      (ih _ _ (fun u hu => h (a :: u) (by simpa using hu)))
      (ih _ _ (fun u hu => h (a.off :: u) (by simpa using hu)))

omit [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F] in
/-- An additive confound blind to any designated gate has zero full contrast. -/
theorem contrast_blind (before after : List (Write E F)) (a : Write E F)
    (f : List (Write E F) → ℝ)
    (blind : ∀ p s, p.length = before.length → s.length = after.length →
      f (p ++ a :: s) = f (p ++ a.off :: s)) :
    contrast (before ++ a :: after) f = 0 := by
  induction before generalizing f with
  | nil =>
    change contrast after (fun u => f (a :: u)) - contrast after (fun u => f (a.off :: u)) = 0
    exact sub_eq_zero.mpr (contrast_congr_length _ _ _ (fun u hu => blind [] u rfl hu))
  | cons b before ih =>
    change contrast (before ++ a :: after) (fun u => f (b :: u)) -
      contrast (before ++ a :: after) (fun u => f (b.off :: u)) = 0
    rw [ih _ (fun p s hp hs => blind (b :: p) s (by simpa using hp) hs),
      ih _ (fun p s hp hs => blind (b.off :: p) s (by simpa using hp) hs), sub_self]

end SequenceOptim.Emergence.DeltaNetFutureRoutes
