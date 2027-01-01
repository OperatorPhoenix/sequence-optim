import SequenceOptim.Foundations.BisimIdempotentReflector

namespace SequenceOptim.Foundations.BisimProductCrystallization
open SequenceOptim.Foundations.BisimIdempotentReflector

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Foundations.CrystallizationDelay

/-! ## Section 2: Exact Product Crystallization Law (Arbitrary Doctrines `D₁, D₂`) -/

section ProductCrystallization

universe uSemantic uState₁ uState₂

/-- Product outcome doctrine with color pairs `(c₁, c₂)` and componentwise generators
`D₁.Generator c₁ ⊕ D₂.Generator c₂`. -/
def prodDoctrine
    (D₁ : OutcomeDoctrine.{uSemantic})
    (D₂ : OutcomeDoctrine.{uSemantic}) :
    OutcomeDoctrine.{uSemantic} where
  Color := D₁.Color × D₂.Color
  Generator := fun c => D₁.Generator c.1 ⊕ D₂.Generator c.2
  LiveTag := fun {_} a => match a with | .inl a₁ => D₁.LiveTag a₁ | .inr a₂ => D₂.LiveTag a₂
  target := fun {c} a tag => match a, tag with
    | .inl a₁, t₁ => (D₁.target a₁ t₁, c.2)
    | .inr a₂, t₂ => (c.1, D₂.target a₂ t₂)
  LiveLabel := fun {_} a tag => match a, tag with
    | .inl a₁, t₁ => D₁.LiveLabel a₁ t₁
    | .inr a₂, t₂ => D₂.LiveLabel a₂ t₂
  NonliveTag := fun {_} a => match a with | .inl a₁ => D₁.NonliveTag a₁ | .inr a₂ => D₂.NonliveTag a₂
  NonlivePayload := fun {_} a tag => match a, tag with
    | .inl a₁, t₁ => D₁.NonlivePayload a₁ t₁
    | .inr a₂, t₂ => D₂.NonlivePayload a₂ t₂
  hasExclusion := fun {_} a => match a with | .inl a₁ => D₁.hasExclusion a₁ | .inr a₂ => D₂.hasExclusion a₂

/-- Product generator roster admitting all left-factor and right-factor admitted generators. -/
def prodRoster
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    (G₁ : GeneratorRoster D₁)
    (G₂ : GeneratorRoster D₂) :
    GeneratorRoster (prodDoctrine D₁ D₂) where
  Admitted := fun {_} a => match a with | .inl a₁ => G₁.Admitted a₁ | .inr a₂ => G₂.Admitted a₂

/-- Product observation doctrine carrying the disjoint sum of observations from both factors. -/
def prodObservation
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    (O₁ : ObservationDoctrine.{uSemantic, uSemantic} D₁)
    (O₂ : ObservationDoctrine.{uSemantic, uSemantic} D₂) :
    ObservationDoctrine.{uSemantic, uSemantic} (prodDoctrine D₁ D₂) where
  Name := fun c => O₁.Name c.1 ⊕ O₂.Name c.2
  Value := fun {_} i => match i with | .inl i₁ => O₁.Value i₁ | .inr i₂ => O₂.Value i₂

/-- Lift a left-factor outcome into the product carrier while holding the right state `y` fixed. -/
def liftOutcomeLeft
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {XState : D₁.Color → Type uState₁}
    {YState : D₂.Color → Type uState₂}
    {c₁ : D₁.Color} {c₂ : D₂.Color} {a₁ : D₁.Generator c₁}
    (y : YState c₂) :
    D₁.Outcome XState a₁ →
      (prodDoctrine D₁ D₂).Outcome (c := (c₁, c₂)) (fun c => XState c.1 × YState c.2) (.inl a₁)
  | .live tag label next => .live tag label (next, y)
  | .nonlive tag payload => .nonlive tag payload
  | .excluded w => .excluded w

/-- Lift a right-factor outcome into the product carrier while holding the left state `x` fixed. -/
def liftOutcomeRight
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {XState : D₁.Color → Type uState₁}
    {YState : D₂.Color → Type uState₂}
    {c₁ : D₁.Color} {c₂ : D₂.Color} {a₂ : D₂.Generator c₂}
    (x : XState c₁) :
    D₂.Outcome YState a₂ →
      (prodDoctrine D₁ D₂).Outcome (c := (c₁, c₂)) (fun c => XState c.1 × YState c.2) (.inr a₂)
  | .live tag label next => .live tag label (x, next)
  | .nonlive tag payload => .nonlive tag payload
  | .excluded w => .excluded w

theorem outcomeRel_liftOutcomeLeft_iff
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {XState : D₁.Color → Type uState₁}
    {YState : D₂.Color → Type uState₂}
    {c₁ : D₁.Color} {c₂ : D₂.Color} {a₁ : D₁.Generator c₁}
    (R : (c : (prodDoctrine D₁ D₂).Color) →
      (XState c.1 × YState c.2) → (XState c.1 × YState c.2) → Prop)
    (y y' : YState c₂) (u v : D₁.Outcome XState a₁) :
    OutcomeDoctrine.Outcome.Rel R (liftOutcomeLeft y u) (liftOutcomeLeft y' v) ↔
      OutcomeDoctrine.Outcome.Rel (fun d₁ x x' => R (d₁, c₂) (x, y) (x', y')) u v := by
  constructor
  · intro h
    cases u with
    | live tag label _ => cases v <;> cases h; exact .live tag label ‹_›
    | nonlive tag payload => cases v <;> cases h; exact .nonlive tag payload
    | excluded w => cases v <;> cases h; exact .excluded w _
  · intro h
    cases h with
    | live tag label rel =>
        exact OutcomeDoctrine.Outcome.Rel.live (D := prodDoctrine D₁ D₂)
          (c := (c₁, c₂)) (a := Sum.inl a₁) tag label rel
    | nonlive tag payload =>
        exact OutcomeDoctrine.Outcome.Rel.nonlive (D := prodDoctrine D₁ D₂)
          (c := (c₁, c₂)) (a := Sum.inl a₁) tag payload
    | excluded l r =>
        exact OutcomeDoctrine.Outcome.Rel.excluded (D := prodDoctrine D₁ D₂)
          (c := (c₁, c₂)) (a := Sum.inl a₁) l r

theorem outcomeRel_liftOutcomeRight_iff
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {XState : D₁.Color → Type uState₁}
    {YState : D₂.Color → Type uState₂}
    {c₁ : D₁.Color} {c₂ : D₂.Color} {a₂ : D₂.Generator c₂}
    (R : (c : (prodDoctrine D₁ D₂).Color) →
      (XState c.1 × YState c.2) → (XState c.1 × YState c.2) → Prop)
    (x x' : XState c₁) (u v : D₂.Outcome YState a₂) :
    OutcomeDoctrine.Outcome.Rel R (liftOutcomeRight x u) (liftOutcomeRight x' v) ↔
      OutcomeDoctrine.Outcome.Rel (fun d₂ y y' => R (c₁, d₂) (x, y) (x', y')) u v := by
  constructor
  · intro h
    cases u with
    | live tag label _ => cases v <;> cases h; exact .live tag label ‹_›
    | nonlive tag payload => cases v <;> cases h; exact .nonlive tag payload
    | excluded w => cases v <;> cases h; exact .excluded w _
  · intro h
    cases h with
    | live tag label rel =>
        exact OutcomeDoctrine.Outcome.Rel.live (D := prodDoctrine D₁ D₂)
          (c := (c₁, c₂)) (a := Sum.inr a₂) tag label rel
    | nonlive tag payload =>
        exact OutcomeDoctrine.Outcome.Rel.nonlive (D := prodDoctrine D₁ D₂)
          (c := (c₁, c₂)) (a := Sum.inr a₂) tag payload
    | excluded l r =>
        exact OutcomeDoctrine.Outcome.Rel.excluded (D := prodDoctrine D₁ D₂)
          (c := (c₁, c₂)) (a := Sum.inr a₂) l r

/-- **Product Deterministic System (`X × Y`):**
Product state carrier `X.State c₁ × Y.State c₂`, product observations, and componentwise
transitions (valid for arbitrary `OutcomeDoctrine`, including `nonlive` and `excluded`). -/
def prodSystem
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {G₁ : GeneratorRoster D₁} {G₂ : GeneratorRoster D₂}
    {O₁ : ObservationDoctrine.{uSemantic, uSemantic} D₁}
    {O₂ : ObservationDoctrine.{uSemantic, uSemantic} D₂}
    (X : DeterministicSystem.{uSemantic, uState₁, uSemantic} D₁ G₁ O₁)
    (Y : DeterministicSystem.{uSemantic, uState₂, uSemantic} D₂ G₂ O₂) :
    DeterministicSystem.{uSemantic, max uState₁ uState₂, uSemantic}
      (prodDoctrine D₁ D₂) (prodRoster G₁ G₂) (prodObservation O₁ O₂) where
  State := fun c => X.State c.1 × Y.State c.2
  observe := fun {_} i p => match i with | .inl i₁ => X.observe i₁ p.1 | .inr i₂ => Y.observe i₂ p.2
  evaluate := fun {_} a p => match a with
    | ⟨.inl a₁, h₁⟩ => liftOutcomeLeft p.2 (X.evaluate ⟨a₁, h₁⟩ p.1)
    | ⟨.inr a₂, h₂⟩ => liftOutcomeRight p.1 (Y.evaluate ⟨a₂, h₂⟩ p.2)

theorem prodSystem_presentEquivalent_iff
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {G₁ : GeneratorRoster D₁} {G₂ : GeneratorRoster D₂}
    {O₁ : ObservationDoctrine.{uSemantic, uSemantic} D₁}
    {O₂ : ObservationDoctrine.{uSemantic, uSemantic} D₂}
    (X : DeterministicSystem.{uSemantic, uState₁, uSemantic} D₁ G₁ O₁)
    (Y : DeterministicSystem.{uSemantic, uState₂, uSemantic} D₂ G₂ O₂)
    (c₁ : D₁.Color) (c₂ : D₂.Color)
    (p q : X.State c₁ × Y.State c₂) :
    PresentEquivalent (prodSystem X Y) (c₁, c₂) p q ↔
      PresentEquivalent X c₁ p.1 q.1 ∧ PresentEquivalent Y c₂ p.2 q.2 :=
  ⟨fun h => ⟨fun i₁ => h (.inl i₁), fun i₂ => h (.inr i₂)⟩,
   fun ⟨h₁, h₂⟩ i => match i with | .inl i₁ => h₁ i₁ | .inr i₂ => h₂ i₂⟩

/-- **Exact Product Depth-Relation Law:**
For EVERY depth `n : ℕ` and arbitrary systems `X, Y`,
`DepthRelation (prodSystem X Y) n (c₁, c₂) p q ↔ DepthRelation X n c₁ p.1 q.1 ∧ DepthRelation Y n c₂ p.2 q.2`. -/
theorem prodSystem_depthRelation_iff
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {G₁ : GeneratorRoster D₁} {G₂ : GeneratorRoster D₂}
    {O₁ : ObservationDoctrine.{uSemantic, uSemantic} D₁}
    {O₂ : ObservationDoctrine.{uSemantic, uSemantic} D₂}
    (X : DeterministicSystem.{uSemantic, uState₁, uSemantic} D₁ G₁ O₁)
    (Y : DeterministicSystem.{uSemantic, uState₂, uSemantic} D₂ G₂ O₂)
    (n : ℕ) (c₁ : D₁.Color) (c₂ : D₂.Color)
    (p q : X.State c₁ × Y.State c₂) :
    DepthRelation (prodSystem X Y) n (c₁, c₂) p q ↔
      DepthRelation X n c₁ p.1 q.1 ∧ DepthRelation Y n c₂ p.2 q.2 := by
  induction n generalizing c₁ c₂ p q with
  | zero => exact prodSystem_presentEquivalent_iff X Y c₁ c₂ p q
  | succ n ih =>
      constructor
      · intro h
        rcases (prodSystem_presentEquivalent_iff X Y c₁ c₂ p q).mp h.1 with ⟨hobs1, hobs2⟩
        refine ⟨⟨hobs1, fun a₁ => ?_⟩, ⟨hobs2, fun a₂ => ?_⟩⟩
        · exact OutcomeDoctrine.Outcome.Rel.mono
            (fun d₁ u v huv => ((ih d₁ c₂ (u, p.2) (v, q.2)).mp huv).1)
            ((outcomeRel_liftOutcomeLeft_iff (R := DepthRelation (prodSystem X Y) n) p.2 q.2
              (X.evaluate a₁ p.1) (X.evaluate a₁ q.1)).mp (h.2 ⟨.inl a₁.1, a₁.2⟩))
        · exact OutcomeDoctrine.Outcome.Rel.mono
            (fun d₂ u v huv => ((ih c₁ d₂ (p.1, u) (q.1, v)).mp huv).2)
            ((outcomeRel_liftOutcomeRight_iff (R := DepthRelation (prodSystem X Y) n) p.1 q.1
              (Y.evaluate a₂ p.2) (Y.evaluate a₂ q.2)).mp (h.2 ⟨.inr a₂.1, a₂.2⟩))
      · rintro ⟨hX, hY⟩
        have hXn := depthRelation_succ_implies n hX
        have hYn := depthRelation_succ_implies n hY
        refine ⟨(prodSystem_presentEquivalent_iff X Y c₁ c₂ p q).mpr ⟨hX.1, hY.1⟩, ?_⟩
        rintro ⟨a₁ | a₂, hadm⟩
        · exact (outcomeRel_liftOutcomeLeft_iff (R := DepthRelation (prodSystem X Y) n) p.2 q.2
              (X.evaluate ⟨a₁, hadm⟩ p.1) (X.evaluate ⟨a₁, hadm⟩ q.1)).mpr
            (OutcomeDoctrine.Outcome.Rel.mono
              (fun d₁ u v huv => (ih d₁ c₂ (u, p.2) (v, q.2)).mpr ⟨huv, hYn⟩) (hX.2 ⟨a₁, hadm⟩))
        · exact (outcomeRel_liftOutcomeRight_iff (R := DepthRelation (prodSystem X Y) n) p.1 q.1
              (Y.evaluate ⟨a₂, hadm⟩ p.2) (Y.evaluate ⟨a₂, hadm⟩ q.2)).mpr
            (OutcomeDoctrine.Outcome.Rel.mono
              (fun d₂ u v huv => (ih c₁ d₂ (p.1, u) (q.1, v)).mpr ⟨hXn, huv⟩) (hY.2 ⟨a₂, hadm⟩))

/-- **Exact Product Future-Equivalence Law:**
`FutureEquivalent (prodSystem X Y) (c₁, c₂) p q ↔ FutureEquivalent X c₁ p.1 q.1 ∧ FutureEquivalent Y c₂ p.2 q.2`. -/
theorem prodSystem_futureEquivalent_iff
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {G₁ : GeneratorRoster D₁} {G₂ : GeneratorRoster D₂}
    {O₁ : ObservationDoctrine.{uSemantic, uSemantic} D₁}
    {O₂ : ObservationDoctrine.{uSemantic, uSemantic} D₂}
    (X : DeterministicSystem.{uSemantic, uState₁, uSemantic} D₁ G₁ O₁)
    (Y : DeterministicSystem.{uSemantic, uState₂, uSemantic} D₂ G₂ O₂)
    (c₁ : D₁.Color) (c₂ : D₂.Color)
    (p q : X.State c₁ × Y.State c₂) :
    FutureEquivalent (prodSystem X Y) (c₁, c₂) p q ↔
      FutureEquivalent X c₁ p.1 q.1 ∧ FutureEquivalent Y c₂ p.2 q.2 :=
  ⟨fun h => ⟨fun n => ((prodSystem_depthRelation_iff X Y n c₁ c₂ p q).mp (h n)).1,
             fun n => ((prodSystem_depthRelation_iff X Y n c₁ c₂ p q).mp (h n)).2⟩,
   fun ⟨hX, hY⟩ n => (prodSystem_depthRelation_iff X Y n c₁ c₂ p q).mpr ⟨hX n, hY n⟩⟩

/-- **Exact Product Crystallization Bijection:**
`CrystalState (prodSystem X Y) (c₁, c₂) ≃ CrystalState X c₁ × CrystalState Y c₂`
(constructive, zero `Classical.choose`). -/
def prodCrystalEquiv
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {G₁ : GeneratorRoster D₁} {G₂ : GeneratorRoster D₂}
    {O₁ : ObservationDoctrine.{uSemantic, uSemantic} D₁}
    {O₂ : ObservationDoctrine.{uSemantic, uSemantic} D₂}
    (X : DeterministicSystem.{uSemantic, uState₁, uSemantic} D₁ G₁ O₁)
    (Y : DeterministicSystem.{uSemantic, uState₂, uSemantic} D₂ G₂ O₂)
    (c₁ : D₁.Color) (c₂ : D₂.Color) :
    CrystalState (prodSystem X Y) (c₁, c₂) ≃ CrystalState X c₁ × CrystalState Y c₂ where
  toFun := Quotient.lift
    (fun p => (crystalQuotient X c₁ p.1, crystalQuotient Y c₂ p.2))
    (fun p q hpq => by
      rcases (prodSystem_futureEquivalent_iff X Y c₁ c₂ p q).mp hpq with ⟨hX, hY⟩
      exact Prod.ext (Quotient.sound hX) (Quotient.sound hY))
  invFun := fun qp =>
    Quotient.liftOn₂ qp.1 qp.2
      (fun x y => crystalQuotient (prodSystem X Y) (c₁, c₂) (x, y))
      (fun x₁ y₁ x₂ y₂ hx hy =>
        Quotient.sound ((prodSystem_futureEquivalent_iff X Y c₁ c₂ (x₁, y₁) (x₂, y₂)).mpr ⟨hx, hy⟩))
  left_inv q := Quotient.inductionOn q fun ⟨_, _⟩ => rfl
  right_inv := fun ⟨qx, qy⟩ => Quotient.inductionOn qx fun _ => Quotient.inductionOn qy fun _ => rfl

/-- Product of future-separated systems is future-separated. -/
theorem prodSystem_futureSeparated
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {G₁ : GeneratorRoster D₁} {G₂ : GeneratorRoster D₂}
    {O₁ : ObservationDoctrine.{uSemantic, uSemantic} D₁}
    {O₂ : ObservationDoctrine.{uSemantic, uSemantic} D₂}
    {X : DeterministicSystem.{uSemantic, uState₁, uSemantic} D₁ G₁ O₁}
    {Y : DeterministicSystem.{uSemantic, uState₂, uSemantic} D₂ G₂ O₂}
    (hX : FutureSeparated X) (hY : FutureSeparated Y) :
    FutureSeparated (prodSystem X Y) := by
  rintro ⟨c₁, c₂⟩ ⟨x₁, y₁⟩ ⟨x₂, y₂⟩ hfe
  rcases (prodSystem_futureEquivalent_iff X Y c₁ c₂ (x₁, y₁) (x₂, y₂)).mp hfe with ⟨h1, h2⟩
  exact Prod.ext (hX c₁ x₁ x₂ h1) (hY c₂ y₁ y₂ h2)

/-- **Exact Product Crystallization System Isomorphism (`HomIso`):**
`crystalSystem (prodSystem X Y) ≅ prodSystem (crystalSystem X) (crystalSystem Y)` as
deterministic systems (not merely as state sets!). -/
def prodCrystalSystemIso
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {G₁ : GeneratorRoster D₁} {G₂ : GeneratorRoster D₂}
    {O₁ : ObservationDoctrine.{uSemantic, uSemantic} D₁}
    {O₂ : ObservationDoctrine.{uSemantic, uSemantic} D₂}
    (X : DeterministicSystem.{uSemantic, uState₁, uSemantic} D₁ G₁ O₁)
    (Y : DeterministicSystem.{uSemantic, uState₂, uSemantic} D₂ G₂ O₂) :
    HomIso (crystalSystem (prodSystem X Y)) (prodSystem (crystalSystem X) (crystalSystem Y)) where
  toHom :=
    { toState := fun c => (prodCrystalEquiv X Y c.1 c.2).toFun
      observe_naturality := by
        rintro ⟨c₁, c₂⟩ (i₁ | i₂) q <;> exact Quotient.inductionOn q fun _ => rfl
      evaluate_naturality := by
        rintro ⟨c₁, c₂⟩ ⟨a₁ | a₂, hadm⟩ q
        · refine Quotient.inductionOn q fun p => ?_
          change OutcomeDoctrine.Outcome.map (fun (c : (prodDoctrine D₁ D₂).Color) => (prodCrystalEquiv X Y c.1 c.2).toFun)
              (OutcomeDoctrine.Outcome.map (crystalQuotient (prodSystem X Y))
                (liftOutcomeLeft p.2 (X.evaluate ⟨a₁, hadm⟩ p.1))) =
            liftOutcomeLeft (crystalQuotient Y c₂ p.2)
              (OutcomeDoctrine.Outcome.map (crystalQuotient X) (X.evaluate ⟨a₁, hadm⟩ p.1))
          cases X.evaluate ⟨a₁, hadm⟩ p.1 <;> rfl
        · refine Quotient.inductionOn q fun p => ?_
          change OutcomeDoctrine.Outcome.map (fun (c : (prodDoctrine D₁ D₂).Color) => (prodCrystalEquiv X Y c.1 c.2).toFun)
              (OutcomeDoctrine.Outcome.map (crystalQuotient (prodSystem X Y))
                (liftOutcomeRight p.1 (Y.evaluate ⟨a₂, hadm⟩ p.2))) =
            liftOutcomeRight (crystalQuotient X c₁ p.1)
              (OutcomeDoctrine.Outcome.map (crystalQuotient Y) (Y.evaluate ⟨a₂, hadm⟩ p.2))
          cases Y.evaluate ⟨a₂, hadm⟩ p.2 <;> rfl }
  invHom :=
    { toState := fun c => (prodCrystalEquiv X Y c.1 c.2).invFun
      observe_naturality := by
        rintro ⟨c₁, c₂⟩ (i₁ | i₂) ⟨qx, qy⟩ <;>
          exact Quotient.inductionOn qx fun _ => Quotient.inductionOn qy fun _ => rfl
      evaluate_naturality := by
        rintro ⟨c₁, c₂⟩ ⟨a₁ | a₂, hadm⟩ ⟨qx, qy⟩
        · refine Quotient.inductionOn qx fun x => Quotient.inductionOn qy fun y => ?_
          change OutcomeDoctrine.Outcome.map (fun (c : (prodDoctrine D₁ D₂).Color) => (prodCrystalEquiv X Y c.1 c.2).invFun)
              (liftOutcomeLeft (crystalQuotient Y c₂ y)
                (OutcomeDoctrine.Outcome.map (crystalQuotient X) (X.evaluate ⟨a₁, hadm⟩ x))) =
            OutcomeDoctrine.Outcome.map (crystalQuotient (prodSystem X Y))
              (liftOutcomeLeft y (X.evaluate ⟨a₁, hadm⟩ x))
          cases X.evaluate ⟨a₁, hadm⟩ x <;> rfl
        · refine Quotient.inductionOn qx fun x => Quotient.inductionOn qy fun y => ?_
          change OutcomeDoctrine.Outcome.map (fun (c : (prodDoctrine D₁ D₂).Color) => (prodCrystalEquiv X Y c.1 c.2).invFun)
              (liftOutcomeRight (crystalQuotient X c₁ x)
                (OutcomeDoctrine.Outcome.map (crystalQuotient Y) (Y.evaluate ⟨a₂, hadm⟩ y))) =
            OutcomeDoctrine.Outcome.map (crystalQuotient (prodSystem X Y))
              (liftOutcomeRight x (Y.evaluate ⟨a₂, hadm⟩ y))
          cases Y.evaluate ⟨a₂, hadm⟩ y <;> rfl }
  left_inv := by apply Hom.ext; rintro ⟨c₁, c₂⟩ q; exact (prodCrystalEquiv X Y c₁ c₂).left_inv q
  right_inv := by apply Hom.ext; rintro ⟨c₁, c₂⟩ qp; exact (prodCrystalEquiv X Y c₁ c₂).right_inv qp

end ProductCrystallization

end SequenceOptim.Foundations.BisimProductCrystallization
