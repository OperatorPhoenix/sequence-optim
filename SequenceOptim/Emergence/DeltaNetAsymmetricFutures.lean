import SequenceOptim.Emergence.DeltaNetFutureRoutes

/-! # Initial memory and changed future writes in a paired DeltaNet audit

Each input supplies its own actual writes, terminal query and readout. On the
left reference word, the observed scalar difference is exactly an initial
memory term plus a list of local source differences and two terminal terms.
-/

namespace SequenceOptim.Emergence.DeltaNetAsymmetricFutures

open SequenceOptim.Emergence.DeltaNetFutureRoutes
open SequenceOptim.Emergence.DeltaNetHouseholderContraction

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

abbrev PairedWord (E F : Type*) := List (Write E F × Write E F)

/-- Pull a query through the linear part of one source write. -/
noncomputable def pull (a : Write E F) (q : E) : E :=
  gatedDeltaOp a.decay a.strength a.key q

/-- A single discrepancy evaluated on the right trajectory's previous memory.
The first difference changes query transport, and the other two terms change the fresh write. -/
noncomputable def localDefect (r : F →ₗ[ℝ] ℝ) (M : E →ₗ[ℝ] F)
    (a b : Write E F) (q : E) : ℝ :=
  r (M (pull a q)) - r (M (pull b q)) +
    a.strength * inner ℝ a.key q * r a.value - b.strength * inner ℝ b.key q * r b.value

/-- At each position, evaluate the local discrepancy on the actual right prefix and
the query pulled back through every later left write. -/
noncomputable def writeDefects (r : F →ₗ[ℝ] ℝ) (T : E →ₗ[ℝ] F) :
    PairedWord E F → E → List ℝ
  | [], _ => []
  | (a,b) :: w, q => localDefect r (native T (w.map Prod.snd)) a b q ::
      writeDefects r T w (pull a q)

/-- The exact reference-path contribution of changing only the future stream. -/
theorem write_difference (r : F →ₗ[ℝ] ℝ) (T : E →ₗ[ℝ] F) (w : PairedWord E F) (q : E) :
    r (native T (w.map Prod.fst) q) - r (native T (w.map Prod.snd) q) =
      (writeDefects r T w q).sum := by
  induction w generalizing q with
  | nil => simp [writeDefects]
  | cons ab w ih =>
    rcases ab with ⟨a,b⟩
    simp only [List.map_cons, native, writeDefects, List.sum_cons]
    rw [← ih (pull a q)]
    simp only [localDefect, pull, deltaMemUpdate, LinearMap.coe_mk, AddHom.coe_mk,
      map_add, map_smul, smul_eq_mul]
    ring

variable (r t : F →ₗ[ℝ] ℝ) (S T : E →ₗ[ℝ] F) (w : PairedWord E F) (q z : E)

/-- Difference of the two actual scalar observations. -/
noncomputable def observed : ℝ :=
  r (native S (w.map Prod.fst) q) - t (native T (w.map Prod.snd) z)

/-- Terminal query, terminal readout and local future write differences. -/
noncomputable def sourceTerms : List ℝ :=
  let M := native T (w.map Prod.snd)
  (r (M q) - r (M z)) :: (r (M z) - t (M z)) :: writeDefects r T w q

/-- Native source decomposition with arbitrary differences in every future field. -/
theorem observed_eq_memory_add_sources :
    observed r t S T w q z = gap r S T (w.map Prod.fst) q + (sourceTerms r t T w q z).sum := by
  simp only [observed, gap, sourceTerms, List.sum_cons]
  rw [← write_difference]
  ring

/-- Correcting the observed difference recovers the exact first detectable memory route. -/
theorem corrected_first_route
    (short : ∀ u, u.Sublist (w.map Prod.fst) → u.length < w.length → gap r S T u q = 0) :
    observed r t S T w q z - (sourceTerms r t T w q z).sum =
      route r S T (w.map Prod.fst) q := by
  rw [observed_eq_memory_add_sources, add_sub_cancel_right]
  apply gap_eq_route_at_first
  intro u hu hn
  exact short u hu (by simpa using hn)

private theorem abs_list_sum (l : List ℝ) : |l.sum| ≤ (l.map abs).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.sum_cons, List.map_cons]
    exact (abs_add_le _ _).trans (add_le_add_right ih _)

/-- An interval for the signed memory contribution when the signs of source errors
are unavailable or uncertainties are conservatively added. -/
theorem memory_interval :
    let budget := ((sourceTerms r t T w q z).map abs).sum
    observed r t S T w q z - budget ≤ gap r S T (w.map Prod.fst) q ∧
      gap r S T (w.map Prod.fst) q ≤ observed r t S T w q z + budget := by
  dsimp only
  rw [observed_eq_memory_add_sources]
  have h := abs_list_sum (sourceTerms r t T w q z)
  rcases abs_le.mp h with ⟨hlo,hhi⟩
  constructor <;> linarith

/-- If the actual observation exceeds all source discrepancies in magnitude, some
ordered subword really exposes the initial memories at the reference query. -/
theorem exceeds_sources_implies_route
    (h : ((sourceTerms r t T w q z).map abs).sum < |observed r t S T w q z|) :
    ∃ u, u.Sublist (w.map Prod.fst) ∧ route r S T u q ≠ 0 := by
  apply exists_route_of_gap
  intro hz
  rw [observed_eq_memory_add_sources, hz, zero_add] at h
  exact (not_lt_of_ge (abs_list_sum _)) h

end SequenceOptim.Emergence.DeltaNetAsymmetricFutures
