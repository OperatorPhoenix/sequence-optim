import SequenceOptim.Emergence.DeltaNetRouteHorizon

/-! # Exact continuation tests with finite control and affine DeltaNet memory

A token may select different writes in different controller states. Tagging
the affine memory with its current state realizes all legal words in one
linear machine. The controller need only be finite; its transitions need not
be reversible, and the two starting states can differ.
-/

namespace SequenceOptim.Emergence.DeltaNetFiniteController

open SequenceOptim.Emergence.DeltaNetRouteHorizon
open SequenceOptim.Crystallization.SwitchedHankelRealization
open SequenceOptim.Emergence.DeltaNetHouseholderContraction
open SequenceOptim.Emergence.DeltaNetFutureRoutes (Write)

variable {K A C E : Type} [Field K] [AddCommGroup E] [Module K E]

structure Machine (K A C E : Type) [Field K] [AddCommGroup E] [Module K E] where
  next : C → A → C
  linear : C → A → E →ₗ[K] E
  bias : C → A → E
  read : C → E →ₗ[K] K
  offset : C → K

variable (P : Machine K A C E)

def step (s : C × E) (a : A) : C × E :=
  (P.next s.1 a, P.linear s.1 a s.2 + P.bias s.1 a)

def output (s : C × E) : K := P.read s.1 s.2 + P.offset s.1

def homogeneous (c : C) (a : A) : E × K →ₗ[K] E × K where
  toFun v := (P.linear c a v.1 + v.2 • P.bias c a, v.2)
  map_add' v w := by
    ext <;> simp [add_smul]
    abel
  map_smul' t v := by ext <;> simp [smul_add,smul_smul]

def homogeneousRead (c : C) : E × K →ₗ[K] K where
  toFun v := P.read c v.1 + v.2 * P.offset c
  map_add' v w := by simp [add_mul]; abel
  map_smul' t v := by simp [smul_eq_mul]; ring

variable [Fintype C] [DecidableEq C]

/-- Scatter each linear block into the cell selected by the actual controller transition. -/
def transition (a : A) : (C → E × K) →ₗ[K] (C → E × K) :=
  ∑ c : C, (LinearMap.single K (fun _ : C => E × K) (P.next c a)).comp
    ((homogeneous P c a).comp (LinearMap.proj c))

def readout : (C → E × K) →ₗ[K] K :=
  ∑ c : C, (homogeneousRead P c).comp (LinearMap.proj c)

/-- A real configuration occupies a single controller cell with homogeneous coordinate one. -/
def pack (s : C × E) : C → E × K := Pi.single s.1 (s.2, 1)

theorem transition_single (c : C) (a : A) (v : E × K) :
    transition P a (Pi.single c v) = Pi.single (P.next c a) (homogeneous P c a v) := by
  classical
  simp only [transition, LinearMap.sum_apply, LinearMap.comp_apply, LinearMap.proj_apply]
  rw [Finset.sum_eq_single c]
  · simp
  · intro j _ hj
    simp [Pi.single_eq_of_ne hj]
  · simp

theorem readout_single (c : C) (v : E × K) :
    readout P (Pi.single c v) = homogeneousRead P c v := by
  classical
  simp only [readout, LinearMap.sum_apply, LinearMap.comp_apply, LinearMap.proj_apply]
  rw [Finset.sum_eq_single c]
  · simp
  · intro j _ hj
    simp [Pi.single_eq_of_ne hj]
  · simp

theorem simulate (w : List A) (s : C × E) :
    wordMap (transition P) w (pack (K:=K) s) = pack (K:=K) (w.foldl (step P) s) := by
  induction w generalizing s with
  | nil => rfl
  | cons a w ih =>
    change wordMap (transition P) w (transition P a (Pi.single s.1 (s.2,1))) =
      pack (K:=K) (w.foldl (step P) (step P s a))
    rw [transition_single]
    have he : homogeneous P s.1 a (s.2,1) = ((step P s a).2,1) := by simp [homogeneous, step]
    rw [he]
    exact ih (step P s a)

/-- A single tagged initial difference handles arbitrary pairs of control states. -/
theorem observed_difference (w : List A) (s t : C × E) :
    readout P (wordMap (transition P) w (pack (K:=K) s - pack (K:=K) t)) =
      output P (w.foldl (step P) s) - output P (w.foldl (step P) t) := by
  rw [map_sub, map_sub, simulate, simulate]
  simp [pack, readout_single, homogeneousRead, output]

/-- A suffix detecting a linearly dependent prefix must already detect one of the
retained prefix vectors. This justifies discarding dependent vectors in breadth-first order. -/
theorem retained_prefix_witness (X : Set (C → E × K)) (z : C → E × K)
    (hz : z ∈ Submodule.span K X) (w : List A)
    (hw : readout P (wordMap (transition P) w z) ≠ 0) :
    ∃ x ∈ X, readout P (wordMap (transition P) w x) ≠ 0 := by
  by_contra! hall
  have hker : Submodule.span K X ≤ LinearMap.ker ((readout P).comp (wordMap (transition P) w)) :=
    Submodule.span_le.mpr (fun x hx => hall x hx)
  exact hw (hker hz)

/-- Complete scalar detection horizon for an affine finite-state controller. -/
theorem exists_short_controller_witness [FiniteDimensional K E] (s t : C × E)
    (h : ∃ w : List A, output P (w.foldl (step P) s) ≠ output P (w.foldl (step P) t)) :
    ∃ w : List A, w.length ≤ Fintype.card C * (Module.finrank K E + 1) - 1 ∧
      output P (w.foldl (step P) s) ≠ output P (w.foldl (step P) t) := by
  let z := pack (K:=K) s - pack (K:=K) t
  obtain ⟨v,hv⟩ := h
  have ho : readout P (wordMap (transition P) v z) ≠ 0 := by
    change readout P (wordMap (transition P) v (pack (K:=K) s - pack (K:=K) t)) ≠ 0
    rw [observed_difference]
    exact sub_ne_zero.mpr hv
  have hz : z ≠ 0 := by
    intro hh
    simp [hh] at ho
  obtain ⟨x,hx,w,hlen,hval⟩ := exists_short_word_for_query_roster
    (transition P) ({z} : Set (C → E × K)) (readout P) ⟨z,Set.mem_singleton _,v,ho⟩
  obtain rfl : x = z := hx
  refine ⟨w, ?_, ?_⟩
  · simpa [finrank_span_singleton hz, Module.finrank_pi_fintype, Module.finrank_prod] using hlen
  · change readout P (wordMap (transition P) w (pack (K:=K) s - pack (K:=K) t)) ≠ 0 at hval
    rwa [observed_difference, sub_ne_zero] at hval

section DeltaNet

variable {H V : Type} [NormedAddCommGroup H] [InnerProductSpace ℝ H]
  [NormedAddCommGroup V] [NormedSpace ℝ V]

/-- The homogeneous linear memory part is right composition with the native query update. -/
noncomputable def memoryLinear (a : Write H V) : (H →ₗ[ℝ] V) →ₗ[ℝ] (H →ₗ[ℝ] V) where
  toFun S := S.comp (gatedDeltaLM a.decay a.strength a.key)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

noncomputable def memoryBias (a : Write H V) : H →ₗ[ℝ] V :=
  deltaMemUpdate a.decay a.strength a.key a.value 0

theorem delta_affine (a : Write H V) (S : H →ₗ[ℝ] V) :
    memoryLinear a S + memoryBias a = deltaMemUpdate a.decay a.strength a.key a.value S := by
  ext q
  simp [memoryLinear, memoryBias, deltaMemUpdate, gatedDeltaLM, gatedDeltaOp, deltaHouseholderLM]

/-- A finite history may choose every DeltaNet write and the terminal scalar row and query. -/
noncomputable def deltaController (next : C → A → C) (W : C → A → Write H V)
    (rows : C → V →ₗ[ℝ] ℝ) (queries : C → H) : Machine ℝ A C (H →ₗ[ℝ] V) where
  next := next
  linear c a := memoryLinear (W c a)
  bias c a := memoryBias (W c a)
  read c := (rows c).comp (LinearMap.applyₗ (R := ℝ) (M := H) (M₂ := V) (queries c))
  offset _ := 0

omit [Fintype C] [DecidableEq C] in
theorem native_step (next : C → A → C) (W : C → A → Write H V) (rows : C → V →ₗ[ℝ] ℝ)
    (queries : C → H) (c : C) (S : H →ₗ[ℝ] V) (a : A) :
    step (deltaController next W rows queries) (c,S) a =
      (next c a, deltaMemUpdate (W c a).decay (W c a).strength (W c a).key (W c a).value S) := by
  exact Prod.ext rfl (delta_affine _ _)

end DeltaNet

end SequenceOptim.Emergence.DeltaNetFiniteController
