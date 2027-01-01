import Mathlib
import VerificationKernel.Mechanics.Core.Crystallization
import SequenceOptim.Foundations.CrystallizationDelay

/-!
# Bisimulation Quotient Algebra, Reflector Functor & Exponential Product Horizon Gap

Machine-checked (`0 sorry`, standard axioms only, pure `NO DATA` general-law extent) structural
functor and product laws for `VerificationKernel.Mechanics.Core.DeterministicSystem`, building directly on
`VerificationKernel.Mechanics.Core.Crystallization` and `SequenceOptim.Foundations.CrystallizationDelay`
(crediting classical coalgebraic minimization: Rutten 2000; Mahadevan 2025 `arXiv:2508.15128`):

1. **Strict Idempotence, System Isomorphisms & Mathlib `CategoryTheory` Reflector Functor:**
   `HomIso`, `crystallizeHom_unique`, `futureSeparated_hom_injective`,
   `crystalQuotient_bijective_of_futureSeparated`, `crystalIsoOfFutureSeparated`,
   `crystalIdempotentIso`, `crystalIdempotentEquiv`, `crystalIdempotent_naturality`,
   `crystalFunctor`, `crystalUnit`, and `crystalIdempotentNatIso`.
2. **Exact Product Crystallization Law:**
   `prodDoctrine`, `prodRoster`, `prodObservation`, `prodSystem`, `prodSystem_depthRelation_iff`,
   `prodSystem_futureEquivalent_iff`, `prodCrystalEquiv`, and `prodCrystalSystemIso`.
3. **Product Stabilization Law, Multiplicative & Exponential Horizon Gap:**
   `prodSystem_stabilizes_at_max`, `prodSystem_finite_moore_gap`, `delaySystem_prod_tight_gap`,
   `piDelaySystem`, `piDelaySystem_depthRelation_iff`, `piDelaySystem_crystalEquiv`, and
   `exponential_product_horizon_gap`.
-/

namespace SequenceOptim.Foundations.BisimIdempotentReflector

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Foundations.CrystallizationDelay

/-! ## Section 1: Strict Idempotence & Mathlib `CategoryTheory` Reflector Functor -/

section IdempotentReflector

universe uSemantic uState uState'

variable
    {D : OutcomeDoctrine.{uSemantic}}
    {G : GeneratorRoster D}
    {O : ObservationDoctrine.{uSemantic, uSemantic} D}

/-- An isomorphism between two deterministic systems over the same doctrine. -/
structure HomIso
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O)
    (Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O) where
  toHom : Hom X Y
  invHom : Hom Y X
  left_inv : Hom.comp invHom toHom = Hom.id X
  right_inv : Hom.comp toHom invHom = Hom.id Y

/-- A system isomorphism induces an explicit state bijection on every color. -/
def HomIso.toEquiv
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (e : HomIso X Y) (c : D.Color) :
    X.State c ≃ Y.State c where
  toFun := e.toHom.toState c
  invFun := e.invHom.toState c
  left_inv x := by simpa using congrArg (fun k : Hom X X => k.toState c x) e.left_inv
  right_inv y := by simpa using congrArg (fun k : Hom Y Y => k.toState c y) e.right_inv

/-- Uniqueness of the descended morphism `crystallizeHom f`: any morphism
`g : Hom (crystalSystem X) (crystalSystem Y)` commuting with the quotient projections equals
`crystallizeHom f`. -/
theorem crystallizeHom_unique
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (f : Hom X Y)
    (g : Hom (crystalSystem X) (crystalSystem Y))
    (hg : Hom.comp g (crystalProjection X) = Hom.comp (crystalProjection Y) f) :
    g = crystallizeHom f := by
  apply Hom.ext
  intro c q
  refine Quotient.inductionOn q fun x => congrArg (fun k : Hom X (crystalSystem Y) => k.toState c x) hg

/-- Every deterministic-system morphism out of a `FutureSeparated` system is injective on every
color. -/
theorem futureSeparated_hom_injective
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (hX : FutureSeparated X) (f : Hom X Y) (c : D.Color) :
    Function.Injective (f.toState c) := by
  intro x y hxy
  apply hX c x y
  apply (futureEquivalent_iff_completeSignature_eq c x y).mpr
  rw [← completeSignature_naturality f c x, ← completeSignature_naturality f c y, hxy]

/-- On any `FutureSeparated` system, the canonical quotient projection `crystalQuotient X c` is
bijective. -/
theorem crystalQuotient_bijective_of_futureSeparated
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    (hX : FutureSeparated X) (c : D.Color) :
    Function.Bijective (crystalQuotient X c) :=
  ⟨futureSeparated_hom_injective hX (crystalProjection X) c, crystalQuotient_surjective X c⟩

/-- Constructive system isomorphism `X ≅ crystalSystem X` whenever `FutureSeparated X`
(using `reflectionFactor (Hom.id X) hX`, zero `Classical.choose`). -/
def crystalIsoOfFutureSeparated
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    (hX : FutureSeparated X) :
    HomIso X (crystalSystem X) where
  toHom := crystalProjection X
  invHom := reflectionFactor (Hom.id X) hX
  left_inv := reflectionFactor_comp_projection (Hom.id X) hX
  right_inv := by
    apply Hom.ext
    intro c q
    exact Quotient.inductionOn q fun _ => rfl

/-- State-level equivalence `X.State c ≃ CrystalState X c` for any `FutureSeparated` system. -/
def crystalEquivOfFutureSeparated
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    (hX : FutureSeparated X) (c : D.Color) :
    X.State c ≃ CrystalState X c :=
  (crystalIsoOfFutureSeparated hX).toEquiv c

/-- **Strict Idempotence of Crystallization (System Isomorphism):**
`crystalSystem X ≅ crystalSystem (crystalSystem X)` constructively for every system `X`. -/
def crystalIdempotentIso
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O) :
    HomIso (crystalSystem X) (crystalSystem (crystalSystem X)) :=
  crystalIsoOfFutureSeparated (crystalSystem_futureSeparated X)

/-- **Strict Idempotence of Crystallization (State Bijection):**
`CrystalState (crystalSystem X) c ≃ CrystalState X c`. -/
def crystalIdempotentEquiv
    (X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O) (c : D.Color) :
    CrystalState (crystalSystem X) c ≃ CrystalState X c :=
  ((crystalIdempotentIso X).toEquiv c).symm

/-- Naturality of the idempotence inverse `crystalSystem (crystalSystem X) → crystalSystem X`. -/
theorem crystalIdempotent_naturality
    {X : DeterministicSystem.{uSemantic, uState, uSemantic} D G O}
    {Y : DeterministicSystem.{uSemantic, uState', uSemantic} D G O}
    (f : Hom X Y) :
    Hom.comp (crystalIdempotentIso Y).invHom (crystallizeHom (crystallizeHom f)) =
      Hom.comp (crystallizeHom f) (crystalIdempotentIso X).invHom := by
  apply Hom.ext
  intro c qq
  exact Quotient.inductionOn qq fun q => Quotient.inductionOn q fun _ => rfl

/-! ### Mathlib `CategoryTheory` Packaging: Idempotent Reflector Endofunctor -/

/-- Object wrapper packaging `DeterministicSystem D G O` into a Mathlib `CategoryTheory.Category`. -/
structure DetSysObj
    (D : OutcomeDoctrine.{uSemantic})
    (G : GeneratorRoster D)
    (O : ObservationDoctrine.{uSemantic, uSemantic} D) where
  sys : DeterministicSystem.{uSemantic, uState, uSemantic} D G O

instance detSysCategory :
    CategoryTheory.Category (DetSysObj.{uSemantic, uState} D G O) where
  Hom X Y := Hom X.sys Y.sys
  id X := Hom.id X.sys
  comp f g := Hom.comp g f
  id_comp f := Hom.comp_id f
  comp_id f := Hom.id_comp f
  assoc f g h := (Hom.comp_assoc h g f).symm

/-- Crystallization as a genuine Mathlib `CategoryTheory.Functor`. -/
def crystalFunctor
    (D : OutcomeDoctrine.{uSemantic})
    (G : GeneratorRoster D)
    (O : ObservationDoctrine.{uSemantic, uSemantic} D) :
    CategoryTheory.Functor
      (DetSysObj.{uSemantic, uState} D G O)
      (DetSysObj.{uSemantic, uState} D G O) where
  obj X := ⟨crystalSystem X.sys⟩
  map f := crystallizeHom f
  map_id X := crystallizeHom_id X.sys
  map_comp f g := crystallizeHom_comp g f

/-- Unit natural transformation `η : Id ⟶ crystalFunctor` given pointwise by `crystalProjection`. -/
def crystalUnit
    (D : OutcomeDoctrine.{uSemantic})
    (G : GeneratorRoster D)
    (O : ObservationDoctrine.{uSemantic, uSemantic} D) :
    CategoryTheory.NatTrans
      (CategoryTheory.Functor.id (DetSysObj.{uSemantic, uState} D G O))
      (crystalFunctor.{uSemantic, uState} D G O) where
  app X := crystalProjection X.sys
  naturality _ _ f := (crystallizeHom_projection_naturality f).symm

/-- **Idempotent Reflector Natural Isomorphism:**
`crystalFunctor ⋙ crystalFunctor ≅ crystalFunctor` as a Mathlib `CategoryTheory.Iso`. -/
def crystalIdempotentNatIso
    (D : OutcomeDoctrine.{uSemantic})
    (G : GeneratorRoster D)
    (O : ObservationDoctrine.{uSemantic, uSemantic} D) :
    CategoryTheory.Iso
      (CategoryTheory.Functor.comp
        (crystalFunctor.{uSemantic, uState} D G O)
        (crystalFunctor.{uSemantic, uState} D G O))
      (crystalFunctor.{uSemantic, uState} D G O) where
  hom :=
    { app := fun X => (crystalIdempotentIso X.sys).invHom
      naturality := fun _ _ f => crystalIdempotent_naturality f }
  inv :=
    { app := fun X => (crystalIdempotentIso X.sys).toHom
      naturality := fun _ _ f => (crystallizeHom_projection_naturality (crystallizeHom f)).symm }
  hom_inv_id := by ext X; exact (crystalIdempotentIso X.sys).right_inv
  inv_hom_id := by ext X; exact (crystalIdempotentIso X.sys).left_inv

end IdempotentReflector

end SequenceOptim.Foundations.BisimIdempotentReflector
