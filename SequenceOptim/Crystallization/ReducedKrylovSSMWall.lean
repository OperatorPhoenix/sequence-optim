import Mathlib
import VerificationKernel.Mechanics.Polynomial.FutureAlgebra
import VerificationKernel.Mechanics.Core.Crystallization
import AlgebraicInference.Foundations.FiniteStoneZaslavskyCore
import AlgebraicInference.Foundations.Sharpness2D
import AlgebraicInference.Foundations.ZaslavskyAndDepthL
import AlgebraicInference.Foundations.ReLUArbitraryDimWall

/-!
# Multi-Generator Reduced-Krylov Crystallization & Horizon-Independent Selective-SSM Zaslavsky Wall

Bridges the zero-import `VerificationKernel.Mechanics.Polynomial.FutureAlgebra` polynomial future-module
infrastructure to `AlgebraicInference.Foundations.ReLUArbitraryDimWall`,
establishing:

1. **Multi-Generator Reduced-Krylov Crystallization (`Section 1`):**
   - `constSubmodule P`: the scalar-constant submodule `range (Algebra.linearMap k P.functionAlgebra)`
     inside `P.functionAlgebra`, invariant under every `generatorPullback P a`.
   - `tildeFutureModule P G n`: the depth-`n` augmented future submodule
     `constSubmodule P ⊔ span_k { T_w^* o | |w| ≤ n }`.
   - `reducedFutureRank P G`: `Module.finrank k ((futureModule P G).map (constSubmodule P).mkQ)`,
     the exact dimension of the future module modulo constants (`HasQuotient`-clean, inheriting
     `Module.Finite` directly from `[FiniteDimensional k (futureModule P G)]`).
   - `polynomial_reduced_krylov_crystallization`: for ANY multi-generator `PolynomialMechanics k`
     with `[FiniteDimensional k (futureModule P G)]`,
     `FutureEquivalent (typedSystem P G) PUnit.unit x y ↔`
     `DepthRelation (typedSystem P G) (reducedFutureRank P G - 1) PUnit.unit x y`,
     generalizing single-generator Cayley–Hamilton `d - 1` collapse to arbitrary non-commuting
     multi-generator algebras and tightening the horizon from `dim(F_G)` to `r̄ - 1`.

2. **Subspace-Restricted 1-Layer ReLU Disconnected-Island Zaslavsky Wall (`Section 2`):**
   - `subspace_strict_chambers_le_zaslavsky` &
     `subspace_relu1Layer_disconnected_islands_le_zaslavsky`: if all `m` ReLU hyperplane normals
     `w i` lie in a subspace `W ≤ E`, then ANY `N` pairwise-disconnected positive decision islands
     of `relu1Layer c u a b w` (even with arbitrary linear skip `u ∈ E` outside `W`) satisfy
     `N ≤ zaslavskySum m (Module.finrank ℝ W)`.

3. **Affine Real Mechanics & Horizon-Independent Selective-SSM Zaslavsky Wall (`Section 3`):**
   - `AffineRealMechanics E` & `AffineRealMechanics.toPolynomialMechanics` (`functionAlgebra := ⊤`,
     avoiding subalgebra-squaring vacuity while keeping `futureModule` purely affine and
     finite-dimensional via `affineRealMechanics_finiteDimensional_futureModule`).
   - `wordPullbackVec`, `wordPullbackBias`, `wordPullback_affine_eq`, `affineObsSubspace`, and
     `affineObsSubspace_finrank_eq_reducedFutureRank`: exact Hilbert-adjoint / Riesz identification
     `Module.finrank ℝ (affineObsSubspace M G) = reducedFutureRank M.toPolynomialMechanics G`.
   - Split individual laws (zero bundled `A ∧ B` conjunctions):
     - `affine_polynomial_reducedFutureRank_le_finrank`:
       `reducedFutureRank M.toPolynomialMechanics G ≤ Module.finrank ℝ E`
     - `affine_reduced_krylov_crystallization`:
       automatic `r̄ - 1` crystallization for arbitrary non-commuting affine Selective-SSMs
     - `affine_polynomial_rollout_relu_zaslavsky_wall`:
       any `N` pairwise-disconnected positive decision islands of a width-`m` ReLU readout
       `affineRolloutReLU` over arbitrary-length Selective-SSM words `words : Fin m → List _`
       satisfy `N ≤ zaslavskySum m (reducedFutureRank M.toPolynomialMechanics G)` — completely
       independent of rollout horizon `max_i (words i).length`, contrasting nonlinear depth-`L`
       Telgarsky exponential `2^{L - 1}` explosion.
     - `affine_polynomial_rollout_relu_ambient_zaslavsky_wall`:
       ambient corollary `N ≤ zaslavskySum m (Module.finrank ℝ E)`.

4. **Concrete Non-Vacuous Multi-Generator Witness (`Section 4`):**
   - `witnessMechanics` on `EuclideanSpace ℝ (Fin 3)` with two non-commuting affine generators
     (`Bool`), nonzero state shifts, and nonzero observation bias: proves non-commutativity,
     `reducedFutureRank = 2 < 3`, horizon-`1` crystallization, strict failure at horizon `0`,
     unobservable-coordinate `FutureEquivalent`, exact `zaslavskySum m 2` Selective-SSM ReLU wall,
     and strict gap `zaslavskySum m 2 < zaslavskySum m 3` for all `m ≥ 3`.

Extent: pure `NO DATA` / `law` (arbitrary fields `k`, arbitrary finite-dimensional real
inner-product spaces `E`, arbitrary multi-generator affine transitions, arbitrary rollout word
lengths `words`; zero stored model weights or empirical fixtures).
-/

set_option autoImplicit false

namespace SequenceOptim.Crystallization.ReducedKrylovSSMWall

open scoped BigOperators
open Finset
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open AlgebraicInference.Foundations.FiniteStoneZaslavskyCore
open AlgebraicInference.Foundations.Sharpness2D
open AlgebraicInference.Foundations.ZaslavskyAndDepthL
open AlgebraicInference.Foundations.ReLUArbitraryDimWall
open VerificationKernel.Mechanics.Polynomial
open AlgebraicInference.Foundations.DecisionNerveCore

/-! ## Section 1: Multi-Generator Reduced-Krylov Crystallization on `PolynomialMechanics` -/

section ReducedKrylovCrystallization

/-- The scalar-constant submodule `k · 1 ≤ P.functionAlgebra`. -/
def constSubmodule {k : Type*} [Field k] (P : PolynomialMechanics k) :
    Submodule k P.functionAlgebra :=
  LinearMap.range (Algebra.linearMap k P.functionAlgebra)

/-- The depth-`n` augmented future submodule
`V_n = constSubmodule P ⊔ span_k { T_w^* o | |w| ≤ n }`. -/
def tildeFutureModule {k : Type*} [Field k] (P : PolynomialMechanics k)
    (G : GeneratorRoster (totalDoctrine P)) (n : ℕ) :
    Submodule k P.functionAlgebra :=
  constSubmodule P ⊔ Submodule.span k
    {f | ∃ (w : List (G.Generator PUnit.unit)) (o : P.Observation),
      w.length ≤ n ∧ wordPullback P G w (P.observe o) = f}

/-- The reduced future rank `r̄ = dim_k (F_G / (F_G ∩ k·1))` realized as the finrank of the
quotient image `(futureModule P G).map (constSubmodule P).mkQ`. -/
noncomputable def reducedFutureRank {k : Type*} [Field k] (P : PolynomialMechanics k)
    (G : GeneratorRoster (totalDoctrine P)) : ℕ :=
  Module.finrank k ((futureModule P G).map (constSubmodule P).mkQ)

theorem mem_constSubmodule_iff {k : Type*} [Field k] (P : PolynomialMechanics k)
    (f : P.functionAlgebra) :
    f ∈ constSubmodule P ↔ ∃ c : k, algebraMap k P.functionAlgebra c = f :=
  Iff.rfl

theorem constSubmodule_eval_eq {k : Type*} [Field k] (P : PolynomialMechanics k)
    {f : P.functionAlgebra} (hf : f ∈ constSubmodule P) (x y : P.State) :
    (f : P.State → k) x = (f : P.State → k) y := by
  rcases hf with ⟨c, rfl⟩
  rfl

theorem generatorPullback_eq_self_of_mem_constSubmodule {k : Type*} [Field k]
    (P : PolynomialMechanics k) (a : P.Generator) {f : P.functionAlgebra}
    (hf : f ∈ constSubmodule P) :
    generatorPullback P a f = f := by
  rcases hf with ⟨c, rfl⟩
  exact (generatorPullback P a).commutes c

theorem constSubmodule_le_tildeFutureModule {k : Type*} [Field k] (P : PolynomialMechanics k)
    (G : GeneratorRoster (totalDoctrine P)) (n : ℕ) :
    constSubmodule P ≤ tildeFutureModule P G n :=
  le_sup_left

theorem wordPullback_mem_tildeFutureModule {k : Type*} [Field k] (P : PolynomialMechanics k)
    (G : GeneratorRoster (totalDoctrine P)) {n : ℕ}
    (w : List (G.Generator PUnit.unit)) (o : P.Observation) (hw : w.length ≤ n) :
    wordPullback P G w (P.observe o) ∈ tildeFutureModule P G n :=
  Submodule.mem_sup_right (Submodule.subset_span ⟨w, o, hw, rfl⟩)

theorem observe_mem_tildeFutureModule {k : Type*} [Field k] (P : PolynomialMechanics k)
    (G : GeneratorRoster (totalDoctrine P)) (n : ℕ) (o : P.Observation) :
    P.observe o ∈ tildeFutureModule P G n := by
  simpa only [wordPullback_nil] using
    wordPullback_mem_tildeFutureModule P G [] o (Nat.zero_le n)

theorem tildeFutureModule_mono {k : Type*} [Field k] (P : PolynomialMechanics k)
    (G : GeneratorRoster (totalDoctrine P)) {m n : ℕ} (hmn : m ≤ n) :
    tildeFutureModule P G m ≤ tildeFutureModule P G n := by
  refine sup_le_sup_left (Submodule.span_mono ?_) (constSubmodule P)
  rintro f ⟨w, o, hw, rfl⟩
  exact ⟨w, o, hw.trans hmn, rfl⟩

theorem tildeFutureModule_le_sup_futureModule {k : Type*} [Field k] (P : PolynomialMechanics k)
    (G : GeneratorRoster (totalDoctrine P)) (n : ℕ) :
    tildeFutureModule P G n ≤ constSubmodule P ⊔ futureModule P G := by
  refine sup_le_sup_left (Submodule.span_mono ?_) (constSubmodule P)
  rintro f ⟨w, o, _, rfl⟩
  exact ⟨w, o, rfl⟩

theorem tildeFutureModule_map_mkQ_le {k : Type*} [Field k] (P : PolynomialMechanics k)
    (G : GeneratorRoster (totalDoctrine P)) (n : ℕ) :
    (tildeFutureModule P G n).map (constSubmodule P).mkQ ≤
      (futureModule P G).map (constSubmodule P).mkQ := by
  intro q hq
  rcases Submodule.mem_map.mp hq with ⟨f, hf, rfl⟩
  have hf' : f ∈ constSubmodule P ⊔ futureModule P G :=
    tildeFutureModule_le_sup_futureModule P G n hf
  rcases Submodule.mem_sup.mp hf' with ⟨c, hc, g, hg, rfl⟩
  refine Submodule.mem_map.mpr ⟨g, hg, ?_⟩
  rw [map_add]
  have hc0 : (constSubmodule P).mkQ c = 0 :=
    (Submodule.Quotient.mk_eq_zero (constSubmodule P)).mpr hc
  rw [hc0, zero_add]

theorem generatorPullback_mem_tildeFutureModule_succ {k : Type*} [Field k]
    (P : PolynomialMechanics k) (G : GeneratorRoster (totalDoctrine P))
    (n : ℕ) (a : G.Generator PUnit.unit) {f : P.functionAlgebra}
    (hf : f ∈ tildeFutureModule P G n) :
    generatorPullback P a.1 f ∈ tildeFutureModule P G (n + 1) := by
  rcases Submodule.mem_sup.mp hf with ⟨c, hc, s, hs, rfl⟩
  clear hf
  rw [map_add, generatorPullback_eq_self_of_mem_constSubmodule P a.1 hc]
  refine Submodule.add_mem _ (constSubmodule_le_tildeFutureModule P G (n + 1) hc) ?_
  induction hs using Submodule.span_induction with
  | mem g hg =>
    rcases hg with ⟨w, o, hw, rfl⟩
    have hlen : (a :: w).length ≤ n + 1 := Nat.succ_le_succ hw
    simpa only [wordPullback_cons] using
      wordPullback_mem_tildeFutureModule P G (a :: w) o hlen
  | zero =>
    rw [map_zero]
    exact (tildeFutureModule P G (n + 1)).zero_mem
  | add g₁ g₂ _ _ ih₁ ih₂ =>
    rw [map_add]
    exact (tildeFutureModule P G (n + 1)).add_mem ih₁ ih₂
  | smul r g _ ih =>
    rw [map_smul]
    exact (tildeFutureModule P G (n + 1)).smul_mem r ih

theorem futureModule_le_tildeFutureModule_of_succ_le {k : Type*} [Field k]
    (P : PolynomialMechanics k) (G : GeneratorRoster (totalDoctrine P)) (n : ℕ)
    (hplat : tildeFutureModule P G (n + 1) ≤ tildeFutureModule P G n) :
    futureModule P G ≤ tildeFutureModule P G n :=
  futureModule_le_of_observe_mem_of_pullback_stable P G (tildeFutureModule P G n)
    (observe_mem_tildeFutureModule P G n)
    (fun a _ hf => hplat (generatorPullback_mem_tildeFutureModule_succ P G n a hf))

private theorem tildeFutureModule_le_of_map_mkQ_le {k : Type*} [Field k]
    (P : PolynomialMechanics k) (G : GeneratorRoster (totalDoctrine P)) {m n : ℕ}
    (hle : (tildeFutureModule P G m).map (constSubmodule P).mkQ ≤
      (tildeFutureModule P G n).map (constSubmodule P).mkQ) :
    tildeFutureModule P G m ≤ tildeFutureModule P G n := by
  intro f hf
  have hmf : (constSubmodule P).mkQ f ∈ (tildeFutureModule P G n).map (constSubmodule P).mkQ :=
    hle (Submodule.mem_map_of_mem hf)
  rcases Submodule.mem_map.mp hmf with ⟨g, hg, hfg⟩
  have hdiff : f - g ∈ constSubmodule P := by
    rw [← Submodule.Quotient.mk_eq_zero]
    change (constSubmodule P).mkQ (f - g) = 0
    rw [map_sub, hfg, sub_self]
  have hsum : g + (f - g) = f := add_sub_cancel g f
  rw [← hsum]
  exact (tildeFutureModule P G n).add_mem hg (constSubmodule_le_tildeFutureModule P G n hdiff)

/-- **Reduced-Krylov Stabilization Theorem:**
for any finite-dimensional polynomial future module, `futureModule P G` is completely captured
inside `tildeFutureModule P G (reducedFutureRank P G - 1)`. -/
theorem futureModule_le_tildeFutureModule_reducedFutureRank_sub_one
    {k : Type*} [Field k] (P : PolynomialMechanics k) (G : GeneratorRoster (totalDoctrine P))
    [FiniteDimensional k (futureModule P G)] :
    futureModule P G ≤ tildeFutureModule P G (reducedFutureRank P G - 1) := by
  classical
  let qTop : Submodule k (P.functionAlgebra ⧸ constSubmodule P) :=
    (futureModule P G).map (constSubmodule P).mkQ
  let qChain : ℕ → Submodule k (P.functionAlgebra ⧸ constSubmodule P) :=
    fun n => (tildeFutureModule P G n).map (constSubmodule P).mkQ
  haveI : FiniteDimensional k qTop := Module.Finite.map (futureModule P G) (constSubmodule P).mkQ
  have hqle : ∀ n, qChain n ≤ qTop := tildeFutureModule_map_mkQ_le P G
  haveI : ∀ n, FiniteDimensional k (qChain n) :=
    fun n => Submodule.finiteDimensional_of_le (hqle n)
  let r : ℕ := reducedFutureRank P G
  change futureModule P G ≤ tildeFutureModule P G (r - 1)
  by_cases hr0 : r = 0
  · have hbot : qTop = ⊥ := Submodule.finrank_eq_zero.mp hr0
    intro f hf
    have hmk : (constSubmodule P).mkQ f = 0 := by
      have hmem : (constSubmodule P).mkQ f ∈ qTop := Submodule.mem_map_of_mem hf
      rw [hbot, Submodule.mem_bot] at hmem
      exact hmem
    have hc : f ∈ constSubmodule P := (Submodule.Quotient.mk_eq_zero (constSubmodule P)).mp hmk
    exact constSubmodule_le_tildeFutureModule P G (r - 1) hc
  · have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
    by_contra hnot
    have hq0_ne : qChain 0 ≠ ⊥ := by
      intro hbot0
      have hobs_const : ∀ o : P.Observation, P.observe o ∈ constSubmodule P := fun o => by
        have hmem : (constSubmodule P).mkQ (P.observe o) ∈ qChain 0 :=
          Submodule.mem_map_of_mem (observe_mem_tildeFutureModule P G 0 o)
        rw [hbot0, Submodule.mem_bot] at hmem
        exact (Submodule.Quotient.mk_eq_zero (constSubmodule P)).mp hmem
      have hF_const : futureModule P G ≤ constSubmodule P :=
        futureModule_le_of_observe_mem_of_pullback_stable P G (constSubmodule P) hobs_const
          (fun a _ hf => by
            rw [generatorPullback_eq_self_of_mem_constSubmodule P a.1 hf]
            exact hf)
      exact hnot (hF_const.trans (constSubmodule_le_tildeFutureModule P G (r - 1)))
    have hq0_pos : 1 ≤ Module.finrank k (qChain 0) := by
      have hne0 : Module.finrank k (qChain 0) ≠ 0 :=
        fun hz => hq0_ne (Submodule.finrank_eq_zero.mp hz)
      omega
    have hstrict : ∀ j : ℕ, j ≤ r - 1 → qChain j < qChain (j + 1) := fun j hj => by
      have hle_step : qChain j ≤ qChain (j + 1) :=
        Submodule.map_mono (tildeFutureModule_mono P G (Nat.le_succ j))
      refine lt_of_le_of_ne hle_step fun heq => ?_
      have hplat : tildeFutureModule P G (j + 1) ≤ tildeFutureModule P G j :=
        tildeFutureModule_le_of_map_mkQ_le P G heq.ge
      have hF_le : futureModule P G ≤ tildeFutureModule P G j :=
        futureModule_le_tildeFutureModule_of_succ_le P G j hplat
      exact hnot (hF_le.trans (tildeFutureModule_mono P G hj))
    have hclimb : ∀ m : ℕ, m ≤ r → m + 1 ≤ Module.finrank k (qChain m) := by
      intro m
      induction m with
      | zero =>
        intro _
        simpa using hq0_pos
      | succ m ih =>
        intro hm
        have hlt : qChain m < qChain (m + 1) := hstrict m (by omega)
        have hfin_lt : Module.finrank k (qChain m) < Module.finrank k (qChain (m + 1)) :=
          Submodule.finrank_lt_finrank_of_lt hlt
        have ihm := ih (by omega)
        omega
    have hr_climb : r + 1 ≤ Module.finrank k (qChain r) := hclimb r le_rfl
    have hr_le : Module.finrank k (qChain r) ≤ r :=
      Submodule.finrank_mono (hqle r)
    omega

/-- Exact finite-horizon word-length characterization of `DepthRelation` on `typedSystem P G`. -/
theorem depthRelation_typedSystem_iff_wordLength
    {k : Type*} [Field k] (P : PolynomialMechanics k) (G : GeneratorRoster (totalDoctrine P)) :
    ∀ (n : ℕ) (x y : P.State),
      DepthRelation (typedSystem P G) n PUnit.unit x y ↔
        ∀ (w : List (G.Generator PUnit.unit)) (o : P.Observation),
          w.length ≤ n →
            (wordPullback P G w (P.observe o) : P.State → k) x =
              (wordPullback P G w (P.observe o) : P.State → k) y
  | 0, x, y => by
    constructor
    · intro h w o hw
      cases w with
      | nil => exact h o
      | cons _ _ => simp at hw
    · intro h o
      exact h [] o le_rfl
  | n + 1, x, y => by
    constructor
    · rintro ⟨hpres, hstep⟩ w o hw
      cases w with
      | nil => exact hpres o
      | cons a w' =>
        have ha := hstep a
        cases ha with
        | live _ _ hrel =>
          have hw' : w'.length ≤ n := Nat.le_of_succ_le_succ hw
          have hih := (depthRelation_typedSystem_iff_wordLength P G n
            (P.transition a.1 x) (P.transition a.1 y)).mp hrel w' o hw'
          simpa only [wordPullback_cons, generatorPullback_apply] using hih
    · intro hall
      refine ⟨fun o => hall [] o (Nat.zero_le _), fun a => ?_⟩
      change OutcomeDoctrine.Outcome.Rel (DepthRelation (typedSystem P G) n)
        (.live PUnit.unit PUnit.unit (P.transition a.1 x))
        (.live PUnit.unit PUnit.unit (P.transition a.1 y))
      exact @OutcomeDoctrine.Outcome.Rel.live
        (totalDoctrine P)
        (fun _ => P.State)
        (fun _ => P.State)
        PUnit.unit
        a.1
        (DepthRelation (typedSystem P G) n)
        PUnit.unit
        PUnit.unit
        (P.transition a.1 x)
        (P.transition a.1 y)
        ((depthRelation_typedSystem_iff_wordLength P G n
          (P.transition a.1 x) (P.transition a.1 y)).mpr fun w' o hw' => by
          have hcons := hall (a :: w') o (Nat.succ_le_succ hw')
          simpa only [wordPullback_cons, generatorPullback_apply] using hcons)

/-- Exact submodule-fiber characterization of `DepthRelation` via `tildeFutureModule P G n`. -/
theorem depthRelation_typedSystem_iff_tildeFutureModule
    {k : Type*} [Field k] (P : PolynomialMechanics k) (G : GeneratorRoster (totalDoctrine P))
    (n : ℕ) (x y : P.State) :
    DepthRelation (typedSystem P G) n PUnit.unit x y ↔
      ∀ f ∈ tildeFutureModule P G n, (f : P.State → k) x = (f : P.State → k) y := by
  rw [depthRelation_typedSystem_iff_wordLength]
  constructor
  · intro hword f hf
    rcases Submodule.mem_sup.mp hf with ⟨c, hc, s, hs, rfl⟩
    clear hf
    have hc_eq : (c : P.State → k) x = (c : P.State → k) y := constSubmodule_eval_eq P hc x y
    have hs_eq : (s : P.State → k) x = (s : P.State → k) y := by
      induction hs using Submodule.span_induction with
      | mem g hg =>
        rcases hg with ⟨w, o, hw, rfl⟩
        exact hword w o hw
      | zero => rfl
      | add g₁ g₂ _ _ ih₁ ih₂ => exact congrArg₂ (· + ·) ih₁ ih₂
      | smul r g _ ih => exact congrArg (fun z => r * z) ih
    exact congrArg₂ (· + ·) hc_eq hs_eq
  · intro hmod w o hw
    exact hmod _ (wordPullback_mem_tildeFutureModule P G w o hw)

/-- **Multi-Generator Reduced-Krylov Crystallization Law (`polynomial_reduced_krylov_crystallization`):**
for ANY polynomial mechanics `P` over a field `k` and ANY admitted generator roster `G` with
`FiniteDimensional k (futureModule P G)`, full infinite-horizon `FutureEquivalent` collapses
identically to `DepthRelation (reducedFutureRank P G - 1)`. -/
theorem polynomial_reduced_krylov_crystallization
    {k : Type*} [Field k] (P : PolynomialMechanics k) (G : GeneratorRoster (totalDoctrine P))
    [FiniteDimensional k (futureModule P G)] (x y : P.State) :
    FutureEquivalent (typedSystem P G) PUnit.unit x y ↔
      DepthRelation (typedSystem P G) (reducedFutureRank P G - 1) PUnit.unit x y := by
  constructor
  · intro h
    exact h (reducedFutureRank P G - 1)
  · intro hdepth
    rw [futureEquivalent_iff_moduleFiber]
    have htilde := (depthRelation_typedSystem_iff_tildeFutureModule P G
      (reducedFutureRank P G - 1) x y).mp hdepth
    have hsub := futureModule_le_tildeFutureModule_reducedFutureRank_sub_one P G
    intro f
    exact htilde f.1 (hsub f.2)

end ReducedKrylovCrystallization

/-! ## Section 2: Subspace-Restricted 1-Layer ReLU Disconnected-Island Zaslavsky Wall -/

section SubspaceReLUWall

/-- **Subspace-Restricted Strict Open Chamber Bound:**
if all `m` hyperplane normals `w i` lie in a subspace `W ≤ E`, then any finite set `S` of
realizable strict open sign patterns satisfies `S.card ≤ zaslavskySum m (Module.finrank ℝ W)`. -/
theorem subspace_strict_chambers_le_zaslavsky
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {m : ℕ} (W : Submodule ℝ E) (w : Fin m → E) (b : Fin m → ℝ)
    (hw : ∀ i : Fin m, w i ∈ W) (S : Finset (Fin m → Bool))
    (hS : ∀ σ ∈ S, ∃ x : E,
      ∀ i : Fin m, if σ i then 0 < inner ℝ (w i) x + b i else inner ℝ (w i) x + b i < 0) :
    S.card ≤ zaslavskySum m (Module.finrank ℝ W) := by
  haveI : CompleteSpace W := FiniteDimensional.complete ℝ W
  haveI : W.HasOrthogonalProjection := Submodule.HasOrthogonalProjection.ofCompleteSpace W
  let wW : Fin m → W := fun i => ⟨w i, hw i⟩
  let L : Fin m → W →ₗ[ℝ] ℝ := fun i => (innerSL ℝ (wW i)).toLinearMap
  refine zaslavsky_region_bound m (Module.finrank ℝ W) le_rfl L b S fun σ hσ => ?_
  obtain ⟨x, hx⟩ := hS σ hσ
  have hx_sup : x ∈ W ⊔ Wᗮ := by
    rw [W.sup_orthogonal_of_hasOrthogonalProjection]
    trivial
  rcases Submodule.mem_sup.mp hx_sup with ⟨p, hpW, q, hqOrth, rfl⟩
  refine ⟨⟨p, hpW⟩, fun i => ?_⟩
  have hq_zero : inner ℝ (w i) q = 0 :=
    (Submodule.mem_orthogonal W q).mp hqOrth (w i) (hw i)
  have hL : L i ⟨p, hpW⟩ + b i = inner ℝ (w i) (p + q) + b i := by
    change inner ℝ (w i) p + b i = inner ℝ (w i) (p + q) + b i
    rw [inner_add_right, hq_zero, add_zero]
  rw [hL]
  exact hx i

/-- **Subspace-Restricted 1-Layer ReLU Disconnected-Island Capacity Wall:**
if all `m` ReLU hyperplane normals `w i` lie in a subspace `W ≤ E`, then ANY `N`
pairwise-disconnected positive decision islands of `relu1Layer c u a b w` (even with arbitrary
linear skip `u ∈ E` outside `W`) satisfy `N ≤ zaslavskySum m (Module.finrank ℝ W)`. -/
theorem subspace_relu1Layer_disconnected_islands_le_zaslavsky
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {m N : ℕ} (W : Submodule ℝ E) (c : ℝ) (u : E) (a b : Fin m → ℝ) (w : Fin m → E)
    (hw : ∀ i : Fin m, w i ∈ W) (pts : Fin N → E)
    (hpos : ∀ j : Fin N, 0 < relu1Layer c u a b w (pts j))
    (hdisconn : ∀ j₁ j₂ : Fin N, j₁ ≠ j₂ →
      ¬ CellJoined (fun x => @decide (0 < relu1Layer c u a b w x) (Classical.propDecidable _))
          true (pts j₁) (pts j₂)) :
    N ≤ zaslavskySum m (Module.finrank ℝ W) := by
  classical
  let D : E → Bool := fun x => @decide (0 < relu1Layer c u a b w x) (Classical.propDecidable _)
  let act : Finset (Fin m) := Finset.univ.filter fun i => w i ≠ 0
  have hopen : IsOpen (DecisionCell D true) := by
    have : DecisionCell D true = (relu1Layer c u a b w) ⁻¹' Set.Ioi 0 := by
      ext x; simp [DecisionCell, D]
    rw [this]
    exact isOpen_Ioi.preimage (relu1Layer_continuous c u a b w)
  have hex_int : ∀ k : Fin N, ∃ y : E,
      CellJoined D true (pts k) y ∧ 0 < relu1Layer c u a b w y ∧
      ∀ i ∈ act, inner ℝ (w i) y + b i ≠ 0 := fun k => by
    obtain ⟨r, hr, hball⟩ := Metric.isOpen_iff.mp hopen (pts k) (by simp [DecisionCell, D, hpos k])
    obtain ⟨y, hy_ball, hy_avoid⟩ := exists_ball_point_avoiding_hyperplanes act w b
      (fun _ hi => (Finset.mem_filter.mp hi).2) (pts k) hr
    have hj := ((convex_ball (pts k) r).isPathConnected ⟨pts k, Metric.mem_ball_self hr⟩).joinedIn
      (pts k) (Metric.mem_ball_self hr) y hy_ball
    exact ⟨y, hj.mono hball, by simpa [DecisionCell, D] using hball hy_ball, hy_avoid⟩
  choose y hy_join hy_pos hy_avoid using hex_int
  let kAct : ℕ := act.card
  let eAct : Fin kAct ≃ {i : Fin m // i ∈ act} :=
    (Fintype.equivFinOfCardEq (Fintype.card_coe act)).symm
  let wAct : Fin kAct → E := fun j => w (eAct j).1
  let bAct : Fin kAct → ℝ := fun j => b (eAct j).1
  let sig : Fin N → (Fin kAct → Bool) := fun p j => decide (0 < inner ℝ (wAct j) (y p) + bAct j)
  have hsig_inj : Function.Injective sig := fun p₁ p₂ hEq => by_contra fun hne => by
    let σFull : Fin m → Bool := fun i => decide (0 ≤ inner ℝ (w i) (y p₁) + b i)
    have hp1 : y p₁ ∈ ClosedSignCell w b σFull := fun i => by
      dsimp only [σFull]
      by_cases h : 0 ≤ inner ℝ (w i) (y p₁) + b i
      · simp [h]
      · simp [h]; linarith
    have hp2 : y p₂ ∈ ClosedSignCell w b σFull := fun i => by
      dsimp only [σFull]
      by_cases hact : i ∈ act
      · let j := eAct.symm ⟨i, hact⟩
        have hsig_j := congrFun hEq j
        have hj_eq : (eAct j).1 = i := congrArg Subtype.val (eAct.apply_symm_apply ⟨i, hact⟩)
        simp only [sig, wAct, bAct, hj_eq] at hsig_j
        by_cases h1 : 0 < inner ℝ (w i) (y p₁) + b i
        · have h2 : 0 < inner ℝ (w i) (y p₂) + b i :=
            of_decide_eq_true (hsig_j ▸ decide_eq_true h1)
          simp [h1.le, h2.le]
        · have hlt1 : inner ℝ (w i) (y p₁) + b i < 0 :=
            lt_of_le_of_ne (not_lt.mp h1) (hy_avoid p₁ i hact)
          have h2 : ¬ 0 < inner ℝ (w i) (y p₂) + b i :=
            of_decide_eq_false (hsig_j ▸ decide_eq_false h1)
          have hlt2 : inner ℝ (w i) (y p₂) + b i < 0 :=
            lt_of_le_of_ne (not_lt.mp h2) (hy_avoid p₂ i hact)
          simp [not_le.mpr hlt1, hlt2.le]
      · have hw0 : w i = 0 :=
          by_contra fun h => hact (Finset.mem_filter.mpr ⟨Finset.mem_univ i, h⟩)
        simp only [hw0, inner_zero_left, zero_add]
        by_cases hbi : 0 ≤ b i
        · simp [hbi]
        · simp [hbi]; linarith
    have hjoin_y : CellJoined D true (y p₁) (y p₂) :=
      (((relu1Layer_pos_on_signCell_convex c u a b w σFull).isPathConnected
        ⟨y p₁, hp1, hy_pos p₁⟩).joinedIn (y p₁) ⟨hp1, hy_pos p₁⟩ (y p₂) ⟨hp2, hy_pos p₂⟩).mono
        fun z hz => by simp [DecisionCell, D, hz.2]
    exact hdisconn p₁ p₂ hne
      (cellJoined_trans (hy_join p₁) (cellJoined_trans hjoin_y (cellJoined_symm (hy_join p₂))))
  let S : Finset (Fin kAct → Bool) := Finset.univ.image sig
  have hS_card : S.card = N := by
    rw [Finset.card_image_of_injective _ hsig_inj, Finset.card_fin]
  have hS_real : ∀ σ ∈ S, ∃ x : E,
      ∀ j : Fin kAct, if σ j then 0 < inner ℝ (wAct j) x + bAct j
        else inner ℝ (wAct j) x + bAct j < 0 := by
    intro σ hσ
    obtain ⟨p, _, rfl⟩ := Finset.mem_image.mp hσ
    refine ⟨y p, fun j => ?_⟩
    dsimp only [sig]
    by_cases h : 0 < inner ℝ (wAct j) (y p) + bAct j
    · simp [h]
    · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]
      exact lt_of_le_of_ne (not_lt.mp h) (hy_avoid p (eAct j).1 (eAct j).2)
  have hbound : S.card ≤ zaslavskySum kAct (Module.finrank ℝ W) :=
    subspace_strict_chambers_le_zaslavsky W wAct bAct (fun j => hw (eAct j).1) S hS_real
  exact le_trans (hS_card ▸ hbound)
    (zaslavskySum_mono_left ((Finset.card_le_univ act).trans_eq (Fintype.card_fin m))
      (Module.finrank ℝ W))

/-- Monotonicity of `zaslavskySum m d` in the dimension parameter `d`. -/
theorem zaslavskySum_mono_right (m : ℕ) {d₁ d₂ : ℕ} (hd : d₁ ≤ d₂) :
    zaslavskySum m d₁ ≤ zaslavskySum m d₂ :=
  Finset.sum_le_sum_of_subset (Finset.range_mono (Nat.succ_le_succ hd))

end SubspaceReLUWall

/-! ## Section 3: Affine Real Mechanics & Horizon-Independent Selective-SSM Zaslavsky Wall -/

section AffineSelectiveSSMWall

/-- Multi-generator affine real dynamical mechanics on a real inner-product space `E`:
each generator `a : Gen` acts as `x ↦ linPart a x + shiftPart a`, and each observation
`o : Obs` reads `x ↦ obsBias o + ⟨obsVec o, x⟩`. -/
structure AffineRealMechanics (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  Gen : Type
  Obs : Type
  linPart : Gen → (E →ₗ[ℝ] E)
  shiftPart : Gen → E
  obsVec : Obs → E
  obsBias : Obs → ℝ

/-- Embed `AffineRealMechanics E` into `PolynomialMechanics ℝ` with `functionAlgebra := ⊤`
(so algebra multiplication stays unrestricted while transitions and observations are affine,
keeping `futureModule` purely affine and non-vacuous). -/
noncomputable def AffineRealMechanics.toPolynomialMechanics
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (M : AffineRealMechanics E) : PolynomialMechanics ℝ where
  Generator := M.Gen
  Observation := M.Obs
  State := E
  functionAlgebra := ⊤
  transition := fun a x => M.linPart a x + M.shiftPart a
  pullback_mem := fun _ _ => trivial
  observe := fun o => ⟨fun x => M.obsBias o + inner ℝ (M.obsVec o) x, trivial⟩

/-- 1-hidden-layer ReLU readout over `m` arbitrary-length Selective-SSM word pullbacks
`(words i, obs i)` with arbitrary linear skip `⟨u₀, x⟩`. -/
noncomputable def affineRolloutReLU
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics))
    {m : ℕ} (c₀ : ℝ) (u₀ : E) (a b : Fin m → ℝ)
    (words : Fin m → List (G.Generator PUnit.unit)) (obs : Fin m → M.Obs) (x : E) : ℝ :=
  c₀ + inner ℝ u₀ x + ∑ i : Fin m,
    a i * max ((wordPullback M.toPolynomialMechanics G (words i)
      (M.toPolynomialMechanics.observe (obs i))).1 x + b i) 0

/-- Exact Riesz normal vector of the word pullback `T_w^* (observe o)` computed recursively via
Hilbert-space adjoints `A_a^*`. -/
noncomputable def wordPullbackVec
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics)) :
    List (G.Generator PUnit.unit) → M.Obs → E
  | [], o => M.obsVec o
  | a :: w, o => LinearMap.adjoint (M.linPart a.1) (wordPullbackVec M G w o)

/-- Exact scalar bias of the word pullback `T_w^* (observe o)`. -/
noncomputable def wordPullbackBias
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics)) :
    List (G.Generator PUnit.unit) → M.Obs → ℝ
  | [], o => M.obsBias o
  | a :: w, o =>
    wordPullbackBias M G w o + inner ℝ (wordPullbackVec M G w o) (M.shiftPart a.1)

/-- Exact affine representation of every multi-generator word pullback. -/
theorem wordPullback_affine_eq
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics))
    (w : List (G.Generator PUnit.unit)) (o : M.Obs) (x : E) :
    (wordPullback M.toPolynomialMechanics G w (M.toPolynomialMechanics.observe o)).1 x =
      wordPullbackBias M G w o + inner ℝ (wordPullbackVec M G w o) x := by
  induction w generalizing x with
  | nil => rfl
  | cons a w ih =>
    simp only [wordPullbackBias, wordPullbackVec]
    change (wordPullback M.toPolynomialMechanics G w
      (M.toPolynomialMechanics.observe o)).1 (M.linPart a.1 x + M.shiftPart a.1) = _
    rw [ih (M.linPart a.1 x + M.shiftPart a.1), inner_add_right, LinearMap.adjoint_inner_left]
    ring

/-- The observable linear-gradient subspace `W_obs(M, G) ≤ E` spanned by all word-pullback
normal vectors `wordPullbackVec M G w o`. -/
noncomputable def affineObsSubspace
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics)) :
    Submodule ℝ E :=
  Submodule.span ℝ
    {v : E | ∃ (w : List (G.Generator PUnit.unit)) (o : M.Obs), wordPullbackVec M G w o = v}

/-- Canonical embedding of affine functionals `(c, v) ↦ (x ↦ c + ⟨v, x⟩)` into
`M.toPolynomialMechanics.functionAlgebra`. -/
private noncomputable def affineFuncMap
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (M : AffineRealMechanics E) :
    (ℝ × E) →ₗ[ℝ] M.toPolynomialMechanics.functionAlgebra where
  toFun p := ⟨fun x => p.1 + inner ℝ p.2 x, trivial⟩
  map_add' p q := by
    apply Subtype.ext
    funext x
    change (p.1 + q.1) + inner ℝ (p.2 + q.2) x = (p.1 + inner ℝ p.2 x) + (q.1 + inner ℝ q.2 x)
    rw [inner_add_left]
    ring
  map_smul' r p := by
    apply Subtype.ext
    funext x
    change r * p.1 + inner ℝ (r • p.2) x = r * (p.1 + inner ℝ p.2 x)
    rw [real_inner_smul_left]
    ring

private theorem affineFuncMap_injective
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (M : AffineRealMechanics E) :
    Function.Injective (affineFuncMap M) := by
  intro p q hpq
  have hfun : ∀ x : E, p.1 + inner ℝ p.2 x = q.1 + inner ℝ q.2 x :=
    fun x => congrFun (congrArg Subtype.val hpq) x
  have h1 : p.1 = q.1 := by
    have h0 := hfun 0
    simp only [inner_zero_right, add_zero] at h0
    exact h0
  have h2 : p.2 = q.2 := by
    have hd := hfun (p.2 - q.2)
    have hlin : inner ℝ (p.2 - q.2) (p.2 - q.2) = 0 := by
      rw [inner_sub_left]
      linarith
    rw [real_inner_self_eq_norm_sq] at hlin
    have hnorm : ‖p.2 - q.2‖ = 0 := sq_eq_zero_iff.mp hlin
    exact sub_eq_zero.mp (norm_eq_zero.mp hnorm)
  exact Prod.ext h1 h2

private theorem futureModule_le_range_affineFuncMap
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics)) :
    futureModule M.toPolynomialMechanics G ≤ LinearMap.range (affineFuncMap M) := by
  refine futureModule_le M.toPolynomialMechanics G (LinearMap.range (affineFuncMap M)) fun w o => ?_
  refine ⟨(wordPullbackBias M G w o, wordPullbackVec M G w o), ?_⟩
  apply Subtype.ext
  funext x
  exact (wordPullback_affine_eq M G w o x).symm

/-- Every `AffineRealMechanics` on a finite-dimensional real inner-product space `E` automatically
has a finite-dimensional `futureModule`. -/
theorem affineRealMechanics_finiteDimensional_futureModule
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics)) :
    FiniteDimensional ℝ (futureModule M.toPolynomialMechanics G) := by
  let eAff : (ℝ × E) ≃ₗ[ℝ] LinearMap.range (affineFuncMap M) :=
    LinearEquiv.ofInjective (affineFuncMap M) (affineFuncMap_injective M)
  haveI : FiniteDimensional ℝ (LinearMap.range (affineFuncMap M)) :=
    LinearEquiv.finiteDimensional eAff
  exact Submodule.finiteDimensional_of_le (futureModule_le_range_affineFuncMap M G)

/-- Top-level linear-part extractor on `LinearMap.range (affineFuncMap M)` (avoids `isDefEq`
unfolding of `LinearEquiv.ofInjective` inside proof scripts). -/
private noncomputable def affineRangeEquiv
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (M : AffineRealMechanics E) :
    (ℝ × E) ≃ₗ[ℝ] LinearMap.range (affineFuncMap M) :=
  LinearEquiv.ofInjective (affineFuncMap M) (affineFuncMap_injective M)

private noncomputable def affineRangeLinPart
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (M : AffineRealMechanics E) :
    LinearMap.range (affineFuncMap M) →ₗ[ℝ] E :=
  (LinearMap.snd ℝ ℝ E).comp (affineRangeEquiv M).symm.toLinearMap

private theorem finrank_range_eq_of_ker_eq {R V W₁ W₂ : Type*} [DivisionRing R]
    [AddCommGroup V] [Module R V] [FiniteDimensional R V]
    [AddCommGroup W₁] [Module R W₁] [AddCommGroup W₂] [Module R W₂]
    (f : V →ₗ[R] W₁) (g : V →ₗ[R] W₂) (hker : LinearMap.ker f = LinearMap.ker g) :
    Module.finrank R (LinearMap.range f) = Module.finrank R (LinearMap.range g) := by
  have hf := LinearMap.finrank_range_add_finrank_ker f
  have hg := LinearMap.finrank_range_add_finrank_ker g
  rw [hker] at hf
  omega

/-- **Exact Riesz–Quotient Rank Identity:**
the `reducedFutureRank` of `M.toPolynomialMechanics` equals `Module.finrank ℝ (affineObsSubspace M G)`. -/
theorem affineObsSubspace_finrank_eq_reducedFutureRank
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics)) :
    Module.finrank ℝ (affineObsSubspace M G) =
      reducedFutureRank M.toPolynomialMechanics G := by
  haveI : FiniteDimensional ℝ (futureModule M.toPolynomialMechanics G) :=
    affineRealMechanics_finiteDimensional_futureModule M G
  have hle : futureModule M.toPolynomialMechanics G ≤ LinearMap.range (affineFuncMap M) :=
    futureModule_le_range_affineFuncMap M G
  let linPartMap : futureModule M.toPolynomialMechanics G →ₗ[ℝ] E :=
    (affineRangeLinPart M).comp (Submodule.inclusion hle)
  let qMap : futureModule M.toPolynomialMechanics G →ₗ[ℝ]
      (M.toPolynomialMechanics.functionAlgebra ⧸ constSubmodule M.toPolynomialMechanics) :=
    (constSubmodule M.toPolynomialMechanics).mkQ.comp
      (futureModule M.toPolynomialMechanics G).subtype
  have hlin_gen : ∀ (w : List (G.Generator PUnit.unit)) (o : M.Obs),
      linPartMap ⟨wordPullback M.toPolynomialMechanics G w (M.toPolynomialMechanics.observe o),
        futureGenerator_mem_futureModule M.toPolynomialMechanics G
          (wordPullback_mem_futureGeneratorSet M.toPolynomialMechanics G w o)⟩ =
        wordPullbackVec M G w o := fun w o => by
    have heq : Submodule.inclusion hle
        ⟨wordPullback M.toPolynomialMechanics G w (M.toPolynomialMechanics.observe o),
          futureGenerator_mem_futureModule M.toPolynomialMechanics G
            (wordPullback_mem_futureGeneratorSet M.toPolynomialMechanics G w o)⟩ =
        affineRangeEquiv M (wordPullbackBias M G w o, wordPullbackVec M G w o) := by
      apply Subtype.ext
      apply Subtype.ext
      funext x
      exact wordPullback_affine_eq M G w o x
    change ((affineRangeEquiv M).symm (Submodule.inclusion hle _)).2 = wordPullbackVec M G w o
    rw [heq, LinearEquiv.symm_apply_apply]
  have hrange_lin : LinearMap.range linPartMap = affineObsSubspace M G := by
    apply le_antisymm
    · let goodSub : Submodule ℝ M.toPolynomialMechanics.functionAlgebra :=
        ((affineObsSubspace M G).comap (affineRangeLinPart M)).map
          (LinearMap.range (affineFuncMap M)).subtype
      have hF_good : futureModule M.toPolynomialMechanics G ≤ goodSub := by
        refine futureModule_le M.toPolynomialMechanics G goodSub fun w o => ?_
        have hmem_F :
            wordPullback M.toPolynomialMechanics G w (M.toPolynomialMechanics.observe o) ∈
              futureModule M.toPolynomialMechanics G :=
          futureGenerator_mem_futureModule M.toPolynomialMechanics G
            (wordPullback_mem_futureGeneratorSet M.toPolynomialMechanics G w o)
        have hmem_range :
            wordPullback M.toPolynomialMechanics G w (M.toPolynomialMechanics.observe o) ∈
              LinearMap.range (affineFuncMap M) :=
          hle hmem_F
        refine Submodule.mem_map.mpr ⟨⟨_, hmem_range⟩, ?_, rfl⟩
        change linPartMap ⟨_, hmem_F⟩ ∈ affineObsSubspace M G
        rw [hlin_gen w o]
        exact Submodule.subset_span ⟨w, o, rfl⟩
      rintro v ⟨⟨f, hf⟩, rfl⟩
      rcases Submodule.mem_map.mp (hF_good hf) with ⟨g, hg, hgf⟩
      have hsub_eq : Submodule.inclusion hle ⟨f, hf⟩ = g := Subtype.ext hgf.symm
      change affineRangeLinPart M (Submodule.inclusion hle ⟨f, hf⟩) ∈ affineObsSubspace M G
      rw [hsub_eq]
      exact hg
    · refine Submodule.span_le.mpr ?_
      rintro v ⟨w, o, rfl⟩
      exact ⟨_, hlin_gen w o⟩
  have hrange_q : LinearMap.range qMap =
      (futureModule M.toPolynomialMechanics G).map (constSubmodule M.toPolynomialMechanics).mkQ := by
    ext q
    constructor
    · rintro ⟨⟨f, hf⟩, rfl⟩
      exact Submodule.mem_map.mpr ⟨f, hf, rfl⟩
    · intro hq
      rcases Submodule.mem_map.mp hq with ⟨f, hf, rfl⟩
      exact ⟨⟨f, hf⟩, rfl⟩
  have hker_eq : LinearMap.ker linPartMap = LinearMap.ker qMap := by
    ext ⟨f, hf⟩
    simp only [LinearMap.mem_ker, qMap, LinearMap.comp_apply, Submodule.coe_subtype]
    have hmk_iff : (constSubmodule M.toPolynomialMechanics).mkQ f = 0 ↔
        f ∈ constSubmodule M.toPolynomialMechanics :=
      Submodule.Quotient.mk_eq_zero (constSubmodule M.toPolynomialMechanics)
    rw [hmk_iff]
    set p : ℝ × E := (affineRangeEquiv M).symm (Submodule.inclusion hle ⟨f, hf⟩)
    have hp : affineFuncMap M p = f := by
      have h2 := (affineRangeEquiv M).apply_symm_apply (Submodule.inclusion hle ⟨f, hf⟩)
      exact congrArg Subtype.val h2
    change p.2 = 0 ↔ f ∈ constSubmodule M.toPolynomialMechanics
    constructor
    · intro hp2
      refine ⟨p.1, ?_⟩
      rw [← hp]
      apply Subtype.ext
      funext x
      change p.1 = p.1 + inner ℝ p.2 x
      rw [hp2, inner_zero_left, add_zero]
    · rintro ⟨c, hc⟩
      have hceq : affineFuncMap M (c, (0 : E)) = affineFuncMap M p := by
        rw [hp, ← hc]
        apply Subtype.ext
        funext x
        change c + inner ℝ (0 : E) x = c
        simp
      have hpair : (c, (0 : E)) = p := affineFuncMap_injective M hceq
      exact (congrArg Prod.snd hpair).symm
  have hfin := @finrank_range_eq_of_ker_eq ℝ (futureModule M.toPolynomialMechanics G) E
    (M.toPolynomialMechanics.functionAlgebra ⧸ constSubmodule M.toPolynomialMechanics)
    _ (Submodule.addCommGroup _) (Submodule.module _)
    (affineRealMechanics_finiteDimensional_futureModule M G) _ _ _ _ linPartMap qMap hker_eq
  rw [hrange_lin, hrange_q] at hfin
  exact hfin

/-- **Reduced Future Rank Upper Bound for Affine Selective-SSMs:**
`reducedFutureRank M.toPolynomialMechanics G ≤ Module.finrank ℝ E` (strict `<` whenever an
unobservable state direction exists). -/
theorem affine_polynomial_reducedFutureRank_le_finrank
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics)) :
    reducedFutureRank M.toPolynomialMechanics G ≤ Module.finrank ℝ E := by
  rw [← affineObsSubspace_finrank_eq_reducedFutureRank M G]
  exact Submodule.finrank_le (affineObsSubspace M G)

/-- **Multi-Generator Affine Selective-SSM Reduced-Krylov Crystallization:**
every finite-dimensional affine `AffineRealMechanics E` automatically crystallizes at horizon
`reducedFutureRank M.toPolynomialMechanics G - 1`. -/
theorem affine_reduced_krylov_crystallization
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics))
    (x y : E) :
    FutureEquivalent (typedSystem M.toPolynomialMechanics G) PUnit.unit x y ↔
      DepthRelation (typedSystem M.toPolynomialMechanics G)
        (reducedFutureRank M.toPolynomialMechanics G - 1) PUnit.unit x y := by
  haveI : FiniteDimensional ℝ (futureModule M.toPolynomialMechanics G) :=
    affineRealMechanics_finiteDimensional_futureModule M G
  exact polynomial_reduced_krylov_crystallization M.toPolynomialMechanics G x y

/-- Exact reduction of `affineRolloutReLU` to a 1-hidden-layer ReLU MLP whose normals lie in
`affineObsSubspace M G`. -/
theorem affineRolloutReLU_eq_relu1Layer
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics))
    {m : ℕ} (c₀ : ℝ) (u₀ : E) (a b : Fin m → ℝ)
    (words : Fin m → List (G.Generator PUnit.unit)) (obs : Fin m → M.Obs) (x : E) :
    affineRolloutReLU M G c₀ u₀ a b words obs x =
      relu1Layer c₀ u₀ a
        (fun i => wordPullbackBias M G (words i) (obs i) + b i)
        (fun i => wordPullbackVec M G (words i) (obs i)) x := by
  unfold affineRolloutReLU relu1Layer
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [wordPullback_affine_eq M G (words i) (obs i) x]
  ring_nf

/-- **Horizon-Independent Selective-SSM Zaslavsky Capacity Wall (`affine_polynomial_rollout_relu_zaslavsky_wall`):**
for ANY multi-generator affine Selective-SSM `M` on `E`, ANY width-`m` ReLU readout
`affineRolloutReLU` over ANY collection of rollout words `words : Fin m → List _` of arbitrary
lengths, ANY `N` pairwise-disconnected positive decision islands satisfy
`N ≤ zaslavskySum m (reducedFutureRank M.toPolynomialMechanics G)`. -/
theorem affine_polynomial_rollout_relu_zaslavsky_wall
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics))
    {m N : ℕ} (c₀ : ℝ) (u₀ : E) (a b : Fin m → ℝ)
    (words : Fin m → List (G.Generator PUnit.unit)) (obs : Fin m → M.Obs) (pts : Fin N → E)
    (hpos : ∀ j : Fin N, 0 < affineRolloutReLU M G c₀ u₀ a b words obs (pts j))
    (hdisconn : ∀ j₁ j₂ : Fin N, j₁ ≠ j₂ →
      ¬ CellJoined (fun x => @decide (0 < affineRolloutReLU M G c₀ u₀ a b words obs x)
          (Classical.propDecidable _)) true (pts j₁) (pts j₂)) :
    N ≤ zaslavskySum m (reducedFutureRank M.toPolynomialMechanics G) := by
  rw [← affineObsSubspace_finrank_eq_reducedFutureRank M G]
  have hfun : affineRolloutReLU M G c₀ u₀ a b words obs =
      relu1Layer c₀ u₀ a
        (fun i => wordPullbackBias M G (words i) (obs i) + b i)
        (fun i => wordPullbackVec M G (words i) (obs i)) :=
    funext (affineRolloutReLU_eq_relu1Layer M G c₀ u₀ a b words obs)
  rw [hfun] at hpos hdisconn
  exact subspace_relu1Layer_disconnected_islands_le_zaslavsky (affineObsSubspace M G)
    c₀ u₀ a (fun i => wordPullbackBias M G (words i) (obs i) + b i)
    (fun i => wordPullbackVec M G (words i) (obs i))
    (fun i => Submodule.subset_span ⟨words i, obs i, rfl⟩)
    pts hpos hdisconn

/-- Ambient-dimension corollary of `affine_polynomial_rollout_relu_zaslavsky_wall`:
`N ≤ zaslavskySum m (Module.finrank ℝ E)`. -/
theorem affine_polynomial_rollout_relu_ambient_zaslavsky_wall
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    (M : AffineRealMechanics E) (G : GeneratorRoster (totalDoctrine M.toPolynomialMechanics))
    {m N : ℕ} (c₀ : ℝ) (u₀ : E) (a b : Fin m → ℝ)
    (words : Fin m → List (G.Generator PUnit.unit)) (obs : Fin m → M.Obs) (pts : Fin N → E)
    (hpos : ∀ j : Fin N, 0 < affineRolloutReLU M G c₀ u₀ a b words obs (pts j))
    (hdisconn : ∀ j₁ j₂ : Fin N, j₁ ≠ j₂ →
      ¬ CellJoined (fun x => @decide (0 < affineRolloutReLU M G c₀ u₀ a b words obs x)
          (Classical.propDecidable _)) true (pts j₁) (pts j₂)) :
    N ≤ zaslavskySum m (Module.finrank ℝ E) :=
  (affine_polynomial_rollout_relu_zaslavsky_wall M G c₀ u₀ a b words obs pts hpos hdisconn).trans
    (zaslavskySum_mono_right m (affine_polynomial_reducedFutureRank_le_finrank M G))

end AffineSelectiveSSMWall

/-! ## Section 4: Concrete Non-Vacuous Multi-Generator Selective-SSM Witness (`ℝ³`, `r̄ = 2`) -/

section NonVacuousWitness

/-- Linear transition for generator `false` on `ℝ³`: `(x₀, x₁, x₂) ↦ (x₁, 0, x₂)`. -/
noncomputable def witnessLinFalse :
    EuclideanSpace ℝ (Fin 3) →ₗ[ℝ] EuclideanSpace ℝ (Fin 3) where
  toFun x := WithLp.toLp 2 ![x 1, 0, x 2]
  map_add' x y := by
    ext i
    fin_cases i <;> simp
  map_smul' r x := by
    ext i
    fin_cases i <;> simp

/-- Linear transition for generator `true` on `ℝ³`: `(x₀, x₁, x₂) ↦ (2 x₀ + x₁, x₁, -x₂)`. -/
noncomputable def witnessLinTrue :
    EuclideanSpace ℝ (Fin 3) →ₗ[ℝ] EuclideanSpace ℝ (Fin 3) where
  toFun x := WithLp.toLp 2 ![2 * x 0 + x 1, x 1, -(x 2)]
  map_add' x y := by
    ext i
    fin_cases i
    · simp; ring
    · simp
    · simp; ring
  map_smul' r x := by
    ext i
    fin_cases i
    · simp; ring
    · simp
    · simp

/-- Non-commuting 2-generator affine Selective-SSM on `ℝ³` with nonzero state shifts
`s_false = (1, 0, 0)`, `s_true = (0, 1, 2)` and nonzero observation bias `b₀ = 3`. -/
noncomputable def witnessMechanics : AffineRealMechanics (EuclideanSpace ℝ (Fin 3)) where
  Gen := Bool
  Obs := PUnit
  linPart := fun g => if g then witnessLinTrue else witnessLinFalse
  shiftPart := fun g => if g then WithLp.toLp 2 ![(0 : ℝ), 1, 2] else WithLp.toLp 2 ![(1 : ℝ), 0, 0]
  obsVec := fun _ => WithLp.toLp 2 ![(1 : ℝ), 0, 0]
  obsBias := fun _ => 3

/-- Full generator roster admitting both `false` and `true` transitions of `witnessMechanics`. -/
def witnessRoster : GeneratorRoster (totalDoctrine witnessMechanics.toPolynomialMechanics) where
  Admitted := fun _ => True

private theorem witnessMechanics_linPart_false :
    witnessMechanics.linPart false = witnessLinFalse := rfl

private theorem witnessMechanics_linPart_true :
    witnessMechanics.linPart true = witnessLinTrue := rfl

private theorem witnessMechanics_shiftPart_false :
    witnessMechanics.shiftPart false = WithLp.toLp 2 ![(1 : ℝ), 0, 0] := rfl

private theorem witnessMechanics_obsVec (o : PUnit) :
    witnessMechanics.obsVec o = WithLp.toLp 2 ![(1 : ℝ), 0, 0] := rfl

private theorem witnessMechanics_obsBias (o : PUnit) :
    witnessMechanics.obsBias o = 3 := rfl

private theorem witness_inner_eq (u v : EuclideanSpace ℝ (Fin 3)) :
    inner ℝ u v = u 0 * v 0 + u 1 * v 1 + u 2 * v 2 := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [star_trivial, dotProduct, Fin.sum_univ_three]
  ring

private theorem witnessLinFalse_adjoint_apply (v : EuclideanSpace ℝ (Fin 3)) :
    LinearMap.adjoint witnessLinFalse v = WithLp.toLp 2 ![(0 : ℝ), v 0, v 2] := by
  apply ext_inner_right ℝ
  intro x
  rw [LinearMap.adjoint_inner_left, witness_inner_eq, witness_inner_eq]
  simp only [witnessLinFalse, LinearMap.coe_mk, AddHom.coe_mk, WithLp.ofLp_toLp,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  ring

private theorem witnessLinTrue_adjoint_apply (v : EuclideanSpace ℝ (Fin 3)) :
    LinearMap.adjoint witnessLinTrue v = WithLp.toLp 2 ![2 * v 0, v 0 + v 1, -(v 2)] := by
  apply ext_inner_right ℝ
  intro x
  rw [LinearMap.adjoint_inner_left, witness_inner_eq, witness_inner_eq]
  simp only [witnessLinTrue, LinearMap.coe_mk, AddHom.coe_mk, WithLp.ofLp_toLp,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
  ring

/-- The two generators of `witnessMechanics` genuinely fail to commute on `e₁ = (0, 1, 0)`. -/
theorem witness_generators_noncommuting :
    let e1 : EuclideanSpace ℝ (Fin 3) := WithLp.toLp 2 ![(0 : ℝ), 1, 0]
    witnessMechanics.linPart false (witnessMechanics.linPart true e1) ≠
      witnessMechanics.linPart true (witnessMechanics.linPart false e1) := by
  intro e1 hEq
  have h0 := congrArg (fun v : EuclideanSpace ℝ (Fin 3) => v 0) hEq
  simp only [witnessMechanics_linPart_false, witnessMechanics_linPart_true,
    witnessLinFalse, witnessLinTrue, LinearMap.coe_mk, AddHom.coe_mk, e1, WithLp.ofLp_toLp,
    Matrix.cons_val_zero, Matrix.cons_val_one] at h0
  norm_num at h0

private theorem witness_wordPullbackVec_coord2
    (w : List (witnessRoster.Generator PUnit.unit)) (o : PUnit) :
    wordPullbackVec witnessMechanics witnessRoster w o 2 = 0 := by
  induction w with
  | nil =>
    change (witnessMechanics.obsVec o) 2 = 0
    rw [witnessMechanics_obsVec]
    simp
  | cons a w ih =>
    rcases a with ⟨g, _⟩
    cases g
    · change (LinearMap.adjoint (witnessMechanics.linPart false)
        (wordPullbackVec witnessMechanics witnessRoster w o)) 2 = 0
      rw [witnessMechanics_linPart_false, witnessLinFalse_adjoint_apply]
      simpa using ih
    · change (LinearMap.adjoint (witnessMechanics.linPart true)
        (wordPullbackVec witnessMechanics witnessRoster w o)) 2 = 0
      rw [witnessMechanics_linPart_true, witnessLinTrue_adjoint_apply]
      simp [ih]

/-- Exact characterization of `affineObsSubspace witnessMechanics witnessRoster` as the 2-D
coordinate plane `{v ∈ ℝ³ | v 2 = 0}`. -/
theorem witness_affineObsSubspace_eq_ker_coord2 :
    affineObsSubspace witnessMechanics witnessRoster =
      LinearMap.ker (EuclideanSpace.proj (2 : Fin 3) : EuclideanSpace ℝ (Fin 3) →L[ℝ] ℝ).toLinearMap := by
  apply le_antisymm
  · refine Submodule.span_le.mpr ?_
    rintro v ⟨w, o, rfl⟩
    exact witness_wordPullbackVec_coord2 w o
  · intro v hv
    have hv2 : v 2 = 0 := hv
    have he0 : (WithLp.toLp 2 ![(1 : ℝ), 0, 0] : EuclideanSpace ℝ (Fin 3)) ∈
        affineObsSubspace witnessMechanics witnessRoster :=
      Submodule.subset_span ⟨[], PUnit.unit, rfl⟩
    have he1 : (WithLp.toLp 2 ![(0 : ℝ), 1, 0] : EuclideanSpace ℝ (Fin 3)) ∈
        affineObsSubspace witnessMechanics witnessRoster := by
      refine Submodule.subset_span ⟨[⟨false, trivial⟩], PUnit.unit, ?_⟩
      change LinearMap.adjoint (witnessMechanics.linPart false)
        (witnessMechanics.obsVec PUnit.unit) = WithLp.toLp 2 ![(0 : ℝ), 1, 0]
      rw [witnessMechanics_linPart_false, witnessMechanics_obsVec, witnessLinFalse_adjoint_apply]
      ext i
      fin_cases i <;> simp
    have hdecomp : v = v 0 • WithLp.toLp 2 ![(1 : ℝ), 0, 0] +
        v 1 • WithLp.toLp 2 ![(0 : ℝ), 1, 0] := by
      ext i
      fin_cases i
      · simp
      · simp
      · simp [hv2]
    rw [hdecomp]
    exact Submodule.add_mem _ (Submodule.smul_mem _ (v 0) he0) (Submodule.smul_mem _ (v 1) he1)

/-- Exact rank computation for `witnessMechanics`: `reducedFutureRank = 2` (strictly below ambient
`Module.finrank ℝ (EuclideanSpace ℝ (Fin 3)) = 3`). -/
theorem witness_reducedFutureRank_eq_two :
    reducedFutureRank witnessMechanics.toPolynomialMechanics witnessRoster = 2 := by
  rw [← affineObsSubspace_finrank_eq_reducedFutureRank, witness_affineObsSubspace_eq_ker_coord2]
  let p2 : EuclideanSpace ℝ (Fin 3) →ₗ[ℝ] ℝ :=
    (EuclideanSpace.proj (2 : Fin 3) : EuclideanSpace ℝ (Fin 3) →L[ℝ] ℝ).toLinearMap
  have hrange : LinearMap.range p2 = ⊤ := Submodule.eq_top_iff'.mpr fun r =>
    ⟨WithLp.toLp 2 ![(0 : ℝ), 0, r], by simp [p2]⟩
  have hrn := LinearMap.finrank_range_add_finrank_ker p2
  rw [hrange, finrank_top, Module.finrank_self, finrank_euclideanSpace_fin] at hrn
  change Module.finrank ℝ (LinearMap.ker p2) = 2
  omega

/-- Exact horizon-`1` crystallization of the non-commuting witness `witnessMechanics`. -/
theorem witness_stabilizes_at_one (x y : EuclideanSpace ℝ (Fin 3)) :
    FutureEquivalent (typedSystem witnessMechanics.toPolynomialMechanics witnessRoster)
        PUnit.unit x y ↔
      DepthRelation (typedSystem witnessMechanics.toPolynomialMechanics witnessRoster)
        1 PUnit.unit x y := by
  have h := affine_reduced_krylov_crystallization witnessMechanics witnessRoster x y
  rw [witness_reducedFutureRank_eq_two] at h
  exact h

/-- Horizon-`0` indistinguishability of `0` and `e₁ = (0, 1, 0)` in `witnessMechanics`. -/
theorem witness_depth0_indistinguishable :
    DepthRelation (typedSystem witnessMechanics.toPolynomialMechanics witnessRoster) 0 PUnit.unit
      (0 : EuclideanSpace ℝ (Fin 3)) (WithLp.toLp 2 ![(0 : ℝ), 1, 0]) := by
  intro o
  change 3 + inner ℝ (WithLp.toLp 2 ![(1 : ℝ), 0, 0]) (0 : EuclideanSpace ℝ (Fin 3)) =
    3 + inner ℝ (WithLp.toLp 2 ![(1 : ℝ), 0, 0]) (WithLp.toLp 2 ![(0 : ℝ), 1, 0])
  rw [witness_inner_eq, witness_inner_eq]
  simp

/-- Strict depth-`1` separation of `0` and `e₁ = (0, 1, 0)` in `witnessMechanics`, proving the
reduced-Krylov horizon `r̄ - 1 = 1` is exact and unimprovable. -/
theorem witness_depth1_separated :
    ¬ DepthRelation (typedSystem witnessMechanics.toPolynomialMechanics witnessRoster) 1 PUnit.unit
      (0 : EuclideanSpace ℝ (Fin 3)) (WithLp.toLp 2 ![(0 : ℝ), 1, 0]) := by
  intro h1
  have hword := (depthRelation_typedSystem_iff_wordLength witnessMechanics.toPolynomialMechanics
    witnessRoster 1 _ _).mp h1 [⟨false, trivial⟩] PUnit.unit le_rfl
  change (wordPullback witnessMechanics.toPolynomialMechanics witnessRoster [⟨false, trivial⟩]
    (witnessMechanics.toPolynomialMechanics.observe PUnit.unit)).1 (0 : EuclideanSpace ℝ (Fin 3)) =
    (wordPullback witnessMechanics.toPolynomialMechanics witnessRoster [⟨false, trivial⟩]
    (witnessMechanics.toPolynomialMechanics.observe PUnit.unit)).1
      (WithLp.toLp 2 ![(0 : ℝ), 1, 0]) at hword
  rw [wordPullback_affine_eq, wordPullback_affine_eq] at hword
  simp only [wordPullbackVec, wordPullbackBias, witnessMechanics_linPart_false,
    witnessMechanics_shiftPart_false, witnessMechanics_obsVec, witnessMechanics_obsBias,
    witnessLinFalse_adjoint_apply, witness_inner_eq, PiLp.zero_apply] at hword
  simp at hword

/-- The unobservable coordinate `e₂ = (0, 0, 1)` is `FutureEquivalent` to `0` across ALL words. -/
theorem witness_unobs_coord_futureEquivalent :
    FutureEquivalent (typedSystem witnessMechanics.toPolynomialMechanics witnessRoster) PUnit.unit
      (0 : EuclideanSpace ℝ (Fin 3)) (WithLp.toLp 2 ![(0 : ℝ), 0, 1]) := by
  rw [futureEquivalent_iff_wordFiber]
  intro w o
  rw [← wordPullback_apply, ← wordPullback_apply]
  have h0 := wordPullback_affine_eq witnessMechanics witnessRoster w o (0 : EuclideanSpace ℝ (Fin 3))
  have he2 := wordPullback_affine_eq witnessMechanics witnessRoster w o (WithLp.toLp 2 ![(0 : ℝ), 0, 1])
  change (wordPullback witnessMechanics.toPolynomialMechanics witnessRoster w
    (witnessMechanics.toPolynomialMechanics.observe o)).1 (0 : EuclideanSpace ℝ (Fin 3)) =
    (wordPullback witnessMechanics.toPolynomialMechanics witnessRoster w
    (witnessMechanics.toPolynomialMechanics.observe o)).1 (WithLp.toLp 2 ![(0 : ℝ), 0, 1])
  rw [h0, he2, witness_inner_eq, witness_inner_eq, witness_wordPullbackVec_coord2]
  simp

/-- Exact horizon-independent `zaslavskySum m 2` disconnected-island ceiling for any width-`m`
`affineRolloutReLU` on `witnessMechanics`, regardless of rollout word lengths. -/
theorem witness_rollout_relu_wall_rank_two
    {m N : ℕ} (c₀ : ℝ) (u₀ : EuclideanSpace ℝ (Fin 3)) (a b : Fin m → ℝ)
    (words : Fin m → List (witnessRoster.Generator PUnit.unit)) (obs : Fin m → PUnit)
    (pts : Fin N → EuclideanSpace ℝ (Fin 3))
    (hpos : ∀ j : Fin N, 0 < affineRolloutReLU witnessMechanics witnessRoster
      c₀ u₀ a b words obs (pts j))
    (hdisconn : ∀ j₁ j₂ : Fin N, j₁ ≠ j₂ →
      ¬ CellJoined (fun x => @decide (0 < affineRolloutReLU witnessMechanics witnessRoster
          c₀ u₀ a b words obs x) (Classical.propDecidable _)) true (pts j₁) (pts j₂)) :
    N ≤ zaslavskySum m 2 := by
  have h := affine_polynomial_rollout_relu_zaslavsky_wall witnessMechanics witnessRoster
    c₀ u₀ a b words obs pts hpos hdisconn
  rw [witness_reducedFutureRank_eq_two] at h
  exact h

/-- Strict capacity separation: for every width `m ≥ 3`, the reduced-rank Selective-SSM wall
`zaslavskySum m 2` is strictly tighter than the ambient `ℝ³` wall `zaslavskySum m 3`. -/
theorem witness_wall_strictly_beats_ambient {m : ℕ} (hm : 3 ≤ m) :
    zaslavskySum m 2 < zaslavskySum m 3 := by
  have hdiff : zaslavskySum m 3 = zaslavskySum m 2 + Nat.choose m 3 := by
    unfold zaslavskySum
    rw [Finset.sum_range_succ]
  have hpos : 0 < Nat.choose m 3 := Nat.choose_pos hm
  omega

end NonVacuousWitness

end SequenceOptim.Crystallization.ReducedKrylovSSMWall
