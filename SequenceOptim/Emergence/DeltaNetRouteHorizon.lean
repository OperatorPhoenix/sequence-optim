import SequenceOptim.Emergence.DeltaNetFutureRoutes
import SequenceOptim.Crystallization.SwitchedHankelRealization

/-! # A complete horizon and a key-graph search for fixed-alphabet DeltaNet futures

The terminal query roster determines the starting dimension of backward reachability.
An alphabet letter must select its own fixed write at every occurrence.
-/

namespace SequenceOptim.Emergence.DeltaNetRouteHorizon

open SequenceOptim.Crystallization.SwitchedHankelRealization
open SequenceOptim.Emergence.DeltaNetFutureRoutes SequenceOptim.Emergence.DeltaNetHouseholderContraction

section Switched

variable {K A E : Type} [Field K] [AddCommGroup E] [Module K E]

private def querySpace (T : A → E →ₗ[K] E) (Q : Set E) (n : ℕ) : Submodule K E :=
  Submodule.span K {v | ∃ q ∈ Q, ∃ w : List A, w.length ≤ n ∧ wordMap T w q = v}

private theorem base_le (T : A → E →ₗ[K] E) (Q : Set E) :
    Submodule.span K Q ≤ querySpace T Q 0 := by
  apply Submodule.span_le.mpr
  intro q hq
  exact Submodule.subset_span ⟨q,hq,[],le_rfl,rfl⟩

private theorem space_mono (T : A → E →ₗ[K] E) (Q : Set E) : Monotone (querySpace T Q) := by
  intro n m hnm
  apply Submodule.span_mono
  rintro _ ⟨q,hq,w,hw,rfl⟩
  exact ⟨q,hq,w,hw.trans hnm,rfl⟩

private theorem step_le (T : A → E →ₗ[K] E) (Q : Set E) (a : A) (n : ℕ) :
    querySpace T Q n ≤ (querySpace T Q (n+1)).comap (T a) := by
  apply Submodule.span_le.mpr
  rintro _ ⟨q,hq,w,hw,rfl⟩
  apply Submodule.subset_span
  exact ⟨q,hq,w ++ [a],by simpa using hw,wordMap_append T w [a] q⟩

private theorem stable_orbit (T : A → E →ₗ[K] E) (Q : Set E) (n : ℕ)
    (stable : querySpace T Q (n+1) ≤ querySpace T Q n) (q : E) (hq : q ∈ Q) (w : List A) :
    wordMap T w q ∈ querySpace T Q n := by
  have invariant (a : A) (x : E) (hx : x ∈ querySpace T Q n) :
      T a x ∈ querySpace T Q n := stable (step_le T Q a n hx)
  have go : ∀ x ∈ querySpace T Q n, wordMap T w x ∈ querySpace T Q n := by
    induction w with
    | nil => exact fun _ hx => hx
    | cons a w ih => exact fun x hx => ih (T a x) (invariant a x hx)
  exact go q (Submodule.subset_span ⟨q,hq,[],by simp,rfl⟩)

/-- Any detectable read has a witness of length at most the ambient dimension
minus the dimension already spanned by the actual query roster. -/
theorem exists_short_word_for_query_roster [FiniteDimensional K E]
    (T : A → E →ₗ[K] E) (Q : Set E) (r : E →ₗ[K] K)
    (h : ∃ q ∈ Q, ∃ w : List A, r (wordMap T w q) ≠ 0) :
    ∃ q ∈ Q, ∃ w : List A,
      w.length ≤ Module.finrank K E - Module.finrank K (Submodule.span K Q) ∧
        r (wordMap T w q) ≠ 0 := by
  let d := Module.finrank K E
  let b := Module.finrank K (Submodule.span K Q)
  have hb : b ≤ d := (Submodule.span K Q).finrank_le
  obtain ⟨n,hn,hs⟩ : ∃ n ≤ d-b, querySpace T Q (n+1) ≤ querySpace T Q n := by
    by_contra! hg
    have growth : ∀ n ≤ d-b+1, b+n ≤ Module.finrank K (querySpace T Q n) := by
      intro n
      induction n with
      | zero => exact fun _ => by simpa using Submodule.finrank_mono (base_le T Q)
      | succ n ih =>
        intro hn
        have ht : querySpace T Q n < querySpace T Q (n+1) :=
          lt_of_le_not_ge (space_mono T Q (Nat.le_succ n)) (hg n (by omega))
        have hinc := Submodule.finrank_lt_finrank_of_lt ht
        have hprev := ih (by omega)
        omega
    have exceeds := growth (d-b+1) le_rfl
    have cap : Module.finrank K (querySpace T Q (d-b+1)) ≤ d := (querySpace T Q _).finrank_le
    omega
  obtain ⟨q,hq,w,hw⟩ := h
  by_contra! hz
  have hker : querySpace T Q n ≤ LinearMap.ker r := by
    apply Submodule.span_le.mpr
    rintro _ ⟨v,hv,u,hu,rfl⟩
    exact hz v hv u (hu.trans hn)
  exact hw (hker (stable_orbit T Q n hs q hq w))

end Switched

section Native

variable {A E F : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

variable (W : A → Write E F) (r : F →ₗ[ℝ] ℝ) (S T : E →ₗ[ℝ] F)

/-- Backward linear transition obtained from each alphabet letter's actual memory write. -/
noncomputable def backward (a : A) : E →ₗ[ℝ] E :=
  gatedDeltaLM (W a).decay (W a).strength (W a).key

theorem gap_eq_backward (w : List A) (q : E) :
    gap r S T (w.map W) q = (r.comp (S - T)) (wordMap (backward W) w q) := by
  induction w generalizing q with
  | nil => simp [gap, native, wordMap]
  | cons a w ih =>
    have step : gap r S T ((W a) :: w.map W) q = gap r S T (w.map W) (backward W a q) := by
      simp only [gap, native, deltaMemUpdate, LinearMap.coe_mk, AddHom.coe_mk, map_add,
        backward, gatedDeltaLM]
      abel
    rw [List.map_cons, step, ih]
    rfl

/-- The dimension-minus-query-rank cutoff covers every length on a fixed alphabet. -/
theorem native_complete_horizon [FiniteDimensional ℝ E] (Q : Set E)
    (h : ∃ q ∈ Q, ∃ w : List A, gap r S T (w.map W) q ≠ 0) :
    ∃ q ∈ Q, ∃ w : List A,
      w.length ≤ Module.finrank ℝ E - Module.finrank ℝ (Submodule.span ℝ Q) ∧
        gap r S T (w.map W) q ≠ 0 := by
  simp only [gap_eq_backward] at h ⊢
  exact exists_short_word_for_query_roster (backward W) Q _ h

/-- A query is reached by depth zero if the original memory row distinguishes it.
One more layer may follow a nonzero key overlap from any previously reached key. -/
def reached : ℕ → Set E
  | 0 => {q | r (S q) ≠ r (T q)}
  | n+1 => reached n ∪ {q | ∃ a, link (W a) q ≠ 0 ∧ (W a).key ∈ reached n}

/-- The graph layers encode exactly the possible nonzero ordered routes by depth. -/
theorem reached_iff_route (n : ℕ) (q : E) : q ∈ reached W r S T n ↔
    ∃ w : List A, w.length ≤ n ∧ route r S T (w.map W) q ≠ 0 := by
  induction n generalizing q with
  | zero =>
    simp [reached, route, sub_ne_zero]
  | succ n ih =>
    change (_ ∨ _) ↔ _
    constructor
    · rintro (old | ⟨a, ha, hk⟩)
      · obtain ⟨w, hw, hr⟩ := (ih q).mp old
        exact ⟨w, hw.trans (Nat.le_succ n), hr⟩
      · obtain ⟨w, hw, hr⟩ := (ih _).mp hk
        exact ⟨a :: w, by simpa using hw, mul_ne_zero ha hr⟩
    · rintro ⟨w,hw,hr⟩
      cases w with
      | nil => exact Or.inl ((ih q).mpr ⟨[],by simp,hr⟩)
      | cons a w =>
        change link (W a) q * route r S T (w.map W) (W a).key ≠ 0 at hr
        exact Or.inr ⟨a,left_ne_zero_of_mul hr,
          (ih _).mpr ⟨w,by simpa using hw,right_ne_zero_of_mul hr⟩⟩

/-- The graph criterion decides actual native differences, including the shortest
distinguishing word length. For finite alphabets the only intermediate vertices are keys. -/
theorem reached_iff_native (n : ℕ) (q : E) : q ∈ reached W r S T n ↔
    ∃ w : List A, w.length ≤ n ∧ gap r S T (w.map W) q ≠ 0 := by
  rw [reached_iff_route]
  constructor
  · rintro ⟨w,hw,hr⟩
    obtain ⟨v,hv,hg⟩ := exists_gap_of_route r S T _ q hr
    obtain ⟨u,hu,rfl⟩ := List.sublist_map_iff.mp hv
    exact ⟨u,hu.length_le.trans hw,hg⟩
  · rintro ⟨w,hw,hg⟩
    obtain ⟨v,hv,hr⟩ := exists_route_of_gap r S T _ q hg
    obtain ⟨u,hu,rfl⟩ := List.sublist_map_iff.mp hv
    exact ⟨u,hu.length_le.trans hw,hr⟩

end Native

end SequenceOptim.Emergence.DeltaNetRouteHorizon
