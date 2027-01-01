import SequenceOptim.Foundations.BisimProductCrystallization

namespace SequenceOptim.Foundations.BisimProductHorizonGap
open SequenceOptim.Foundations.BisimIdempotentReflector
open SequenceOptim.Foundations.BisimProductCrystallization

open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Foundations.CrystallizationDelay

/-! ## Section 3: Product Stabilization Law, Multiplicative & Exponential Horizon Gap -/

section ProductHorizonGap

universe uSemantic uState₁ uState₂

/-- **Product Stabilization at `max kX kY`:**
If `X` stabilizes at horizon `kX` and `Y` stabilizes at horizon `kY`, then `prodSystem X Y`
stabilizes at horizon `max kX kY`. -/
theorem prodSystem_stabilizes_at_max
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {G₁ : GeneratorRoster D₁} {G₂ : GeneratorRoster D₂}
    {O₁ : ObservationDoctrine.{uSemantic, uSemantic} D₁}
    {O₂ : ObservationDoctrine.{uSemantic, uSemantic} D₂}
    (X : DeterministicSystem.{uSemantic, uState₁, uSemantic} D₁ G₁ O₁)
    (Y : DeterministicSystem.{uSemantic, uState₂, uSemantic} D₂ G₂ O₂)
    (kX kY : ℕ)
    (hX : ∀ c (x x' : X.State c), DepthRelation X kX c x x' → FutureEquivalent X c x x')
    (hY : ∀ c (y y' : Y.State c), DepthRelation Y kY c y y' → FutureEquivalent Y c y y')
    (c₁ : D₁.Color) (c₂ : D₂.Color) (p q : X.State c₁ × Y.State c₂) :
    FutureEquivalent (prodSystem X Y) (c₁, c₂) p q ↔
      DepthRelation (prodSystem X Y) (max kX kY) (c₁, c₂) p q := by
  rw [prodSystem_futureEquivalent_iff, prodSystem_depthRelation_iff]
  exact ⟨fun ⟨hfX, hfY⟩ => ⟨hfX _, hfY _⟩,
    fun ⟨hdX, hdY⟩ => ⟨hX c₁ p.1 q.1 (depthRelation_le_of_le X (le_max_left kX kY) hdX),
      hY c₂ p.2 q.2 (depthRelation_le_of_le Y (le_max_right kX kY) hdY)⟩⟩

/-- **Finite-Carrier Multiplicative Gap over the Naive Moore Bound:**
For any two finite-carrier deterministic systems `X` (`N_X` states) and `Y` (`N_Y` states),
`prodSystem X Y` has `N_X * N_Y` states yet stabilizes by horizon `max (N_X - 1) (N_Y - 1)` —
strictly beating the naive Moore bound `N_X * N_Y - 1` whenever `2 ≤ N_X` and `2 ≤ N_Y`. -/
theorem prodSystem_finite_moore_gap
    {D₁ D₂ : OutcomeDoctrine.{uSemantic}}
    {G₁ : GeneratorRoster D₁} {G₂ : GeneratorRoster D₂}
    {O₁ : ObservationDoctrine.{uSemantic, uSemantic} D₁}
    {O₂ : ObservationDoctrine.{uSemantic, uSemantic} D₂}
    (X : DeterministicSystem.{uSemantic, uState₁, uSemantic} D₁ G₁ O₁)
    (Y : DeterministicSystem.{uSemantic, uState₂, uSemantic} D₂ G₂ O₂)
    [Fintype (Σ c : D₁.Color, X.State c)]
    [Fintype (Σ c : D₂.Color, Y.State c)] :
    let NX := Fintype.card (Σ c : D₁.Color, X.State c)
    let NY := Fintype.card (Σ c : D₂.Color, Y.State c)
    (∀ (c₁ : D₁.Color) (c₂ : D₂.Color) (p q : X.State c₁ × Y.State c₂),
      FutureEquivalent (prodSystem X Y) (c₁, c₂) p q ↔
        DepthRelation (prodSystem X Y) (max (NX - 1) (NY - 1)) (c₁, c₂) p q) ∧
      (2 ≤ NX → 2 ≤ NY → max (NX - 1) (NY - 1) + (NX - 1) * (NY - 1) ≤ NX * NY - 1 ∧
        max (NX - 1) (NY - 1) < NX * NY - 1) := by
  intro NX NY
  refine ⟨fun c₁ c₂ p q => prodSystem_stabilizes_at_max X Y (NX - 1) (NY - 1)
    (fun c x x' h => (finite_carrier_moore_bound X c x x').mpr h)
    (fun c y y' h => (finite_carrier_moore_bound Y c y y').mpr h) c₁ c₂ p q,
    fun hNX hNY => ?_⟩
  have hprod : (NX - 1) * (NY - 1) + (NX - 1) + (NY - 1) = NX * NY - 1 := by
    obtain ⟨a, ha⟩ := Nat.exists_eq_add_of_le hNX
    obtain ⟨b, hb⟩ := Nat.exists_eq_add_of_le hNY
    rw [ha, hb]
    have hmul : (2 + a) * (2 + b) = ((a + 1) * (b + 1) + (a + 1) + (b + 1)) + 1 := by ring
    have h2 : 2 + a - 1 = a + 1 := by omega
    have h3 : 2 + b - 1 = b + 1 := by omega
    rw [hmul, Nat.add_sub_cancel, h2, h3]
  have hpos : 0 < (NX - 1) * (NY - 1) := Nat.mul_pos (by omega) (by omega)
  rcases le_total (NX - 1) (NY - 1) with hle | hge
  · rw [max_eq_right hle]; omega
  · rw [max_eq_left hge]; omega

instance (k₁ k₂ : ℕ) (c : (prodDoctrine delayDoctrine delayDoctrine).Color) :
    Fintype ((prodSystem (delaySystem k₁) (delaySystem k₂)).State c) :=
  inferInstanceAs (Fintype (Fin (k₁ + 3) × Fin (k₂ + 3)))

private theorem delaySystem_stabilizes (k : ℕ) (c : delayDoctrine.Color)
    (x x' : (delaySystem k).State c)
    (h : DepthRelation (delaySystem k) (k + 1) c x x') :
    FutureEquivalent (delaySystem k) c x x' := by
  cases c
  have ht := (moore_bound_tight k).2.1 x x'
  rw [(moore_bound_tight k).1] at ht
  exact ht.mpr h

/-- **Tight 2-Factor Product Witness (`delaySystem k₁ × delaySystem k₂`):**
For every `k₁ k₂ : ℕ`, `prodSystem (delaySystem k₁) (delaySystem k₂)` has `(k₁ + 3) * (k₂ + 3)`
states, stabilizes at exact depth `max k₁ k₂ + 1` (failing at `max k₁ k₂`), and strictly beats the
naive Moore split-observation bound `(k₁ + 3) * (k₂ + 3) - 2`. -/
theorem delaySystem_prod_tight_gap (k₁ k₂ : ℕ) :
    let P := prodSystem (delaySystem k₁) (delaySystem k₂)
    Fintype.card (P.State ((), ())) = (k₁ + 3) * (k₂ + 3) ∧
      (∀ p q : P.State ((), ()),
        FutureEquivalent P ((), ()) p q ↔ DepthRelation P (max k₁ k₂ + 1) ((), ()) p q) ∧
      (∃ p q : P.State ((), ()),
        DepthRelation P (max k₁ k₂) ((), ()) p q ∧ ¬ FutureEquivalent P ((), ()) p q) ∧
      max k₁ k₂ + 1 < Fintype.card (P.State ((), ())) - 2 := by
  intro P
  have hcard : Fintype.card (P.State ((), ())) = (k₁ + 3) * (k₂ + 3) := by
    change Fintype.card (Fin (k₁ + 3) × Fin (k₂ + 3)) = (k₁ + 3) * (k₂ + 3); simp
  refine ⟨hcard, ?_, ?_, ?_⟩
  · intro p q
    rw [show max k₁ k₂ + 1 = max (k₁ + 1) (k₂ + 1) by omega]
    exact prodSystem_stabilizes_at_max (delaySystem k₁) (delaySystem k₂) (k₁ + 1) (k₂ + 1)
      (delaySystem_stabilizes k₁) (delaySystem_stabilizes k₂) () () p q
  · rcases le_total k₁ k₂ with hle | hge
    · refine ⟨(⟨0, by omega⟩, ⟨k₂ + 1, by omega⟩), (⟨0, by omega⟩, ⟨k₂ + 2, by omega⟩), ?_, ?_⟩
      · rw [prodSystem_depthRelation_iff, max_eq_right hle]
        exact ⟨depthRelation_refl (X := delaySystem k₁) k₂ () ⟨0, by omega⟩, delaySystem_depth_k k₂⟩
      · rw [prodSystem_futureEquivalent_iff]
        exact fun ⟨_, hbad⟩ => delaySystem_not_futureEquivalent k₂ hbad
    · refine ⟨(⟨k₁ + 1, by omega⟩, ⟨0, by omega⟩), (⟨k₁ + 2, by omega⟩, ⟨0, by omega⟩), ?_, ?_⟩
      · rw [prodSystem_depthRelation_iff, max_eq_left hge]
        exact ⟨delaySystem_depth_k k₁, depthRelation_refl (X := delaySystem k₂) k₁ () ⟨0, by omega⟩⟩
      · rw [prodSystem_futureEquivalent_iff]
        exact fun ⟨hbad, _⟩ => delaySystem_not_futureEquivalent k₁ hbad
  · rw [hcard]
    rcases le_total k₁ k₂ with hle | hge
    · rw [max_eq_right hle]
      have : 3 * (k₂ + 3) ≤ (k₁ + 3) * (k₂ + 3) := Nat.mul_le_mul_right _ (by omega); omega
    · rw [max_eq_left hge]
      have : (k₁ + 3) * 3 ≤ (k₁ + 3) * (k₂ + 3) := Nat.mul_le_mul_left _ (by omega); omega

/-! ### `m`-Fold Indexed Product & Literal Exponential Horizon Gap (`(k + 3)^m` vs `k + 1`) -/

/-- Single-color `m`-coordinate componentwise outcome doctrine for `m`-fold delay products. -/
def piDelayDoctrine (m : ℕ) : OutcomeDoctrine.{0} where
  Color := Unit
  Generator := fun _ => Fin m
  LiveTag := fun _ => Unit
  target := fun _ _ => ()
  LiveLabel := fun _ _ => Unit
  NonliveTag := fun _ => PEmpty
  NonlivePayload := fun _ t => PEmpty.elim t
  hasExclusion := fun _ => false

def piDelayRoster (m : ℕ) : GeneratorRoster (piDelayDoctrine m) where
  Admitted := fun _ => True

def piDelayObservation (m : ℕ) : ObservationDoctrine.{0, 0} (piDelayDoctrine m) where
  Name := fun _ => Fin m
  Value := fun _ => Bool

/-- Explicit `m`-fold product of `delaySystem (ks i)` (`i : Fin m`), with state carrier
`∀ i : Fin m, Fin (ks i + 3)`, per-coordinate Boolean observation, and coordinatewise step
`Function.update s i (countdownStep (s i))`. -/
def piDelaySystem (m : ℕ) (ks : Fin m → ℕ) :
    DeterministicSystem.{0, 0, 0} (piDelayDoctrine m) (piDelayRoster m) (piDelayObservation m) where
  State := fun _ => ∀ i : Fin m, Fin (ks i + 3)
  observe := fun i s => decide ((s i).val = 0)
  evaluate := fun a s =>
    OutcomeDoctrine.Outcome.live () () (Function.update s a.1 (countdownStep (s a.1)))

instance (m : ℕ) (ks : Fin m → ℕ) (c : (piDelayDoctrine m).Color) :
    Fintype ((piDelaySystem m ks).State c) :=
  inferInstanceAs (Fintype (∀ i : Fin m, Fin (ks i + 3)))

/-- Exact coordinatewise characterization of `DepthRelation (piDelaySystem m ks) n`. -/
theorem piDelaySystem_depthRelation_iff (m : ℕ) (ks : Fin m → ℕ) (n : ℕ)
    (f g : ∀ i : Fin m, Fin (ks i + 3)) :
    DepthRelation (piDelaySystem m ks) n () f g ↔
      ∀ i : Fin m, DepthRelation (delaySystem (ks i)) n () (f i) (g i) := by
  induction n generalizing f g with
  | zero => exact ⟨fun h i _ => h i, fun h i => h i ()⟩
  | succ n ih =>
      constructor
      · intro h i
        refine ⟨fun _ => h.1 i, fun ⟨u, _⟩ => ?_⟩
        cases u
        cases h.2 ⟨i, trivial⟩ with
        | live _ _ hrel =>
            have hi := (ih _ _).mp hrel i
            simp only [Function.update_self] at hi
            exact OutcomeDoctrine.Outcome.Rel.live (D := delayDoctrine) (a := ()) () () hi
      · intro h
        refine ⟨fun i => (h i).1 (), fun ⟨i, _⟩ => ?_⟩
        have hrel : DepthRelation (piDelaySystem m ks) n ()
            (Function.update f i (countdownStep (f i)))
            (Function.update g i (countdownStep (g i))) :=
          (ih _ _).mpr fun j => by
            by_cases hji : j = i
            · subst hji; simp only [Function.update_self]
              cases (h j).2 ⟨(), trivial⟩ with | live _ _ hr => exact hr
            · simp only [Function.update_of_ne hji]
              exact depthRelation_succ_implies n (h j)
        exact OutcomeDoctrine.Outcome.Rel.live (D := piDelayDoctrine m) (a := i) () () hrel

theorem piDelaySystem_futureEquivalent_iff (m : ℕ) (ks : Fin m → ℕ)
    (f g : ∀ i : Fin m, Fin (ks i + 3)) :
    FutureEquivalent (piDelaySystem m ks) () f g ↔
      ∀ i : Fin m, FutureEquivalent (delaySystem (ks i)) () (f i) (g i) :=
  ⟨fun h i n => (piDelaySystem_depthRelation_iff m ks n f g).mp (h n) i,
   fun h n => (piDelaySystem_depthRelation_iff m ks n f g).mpr fun i => h i n⟩

/-- Exact `m`-fold product crystallization equivalence:
`CrystalState (piDelaySystem m ks) () ≃ ∀ i : Fin m, CrystalState (delaySystem (ks i)) ()`. -/
def piDelaySystem_crystalEquiv (m : ℕ) (ks : Fin m → ℕ) :
    CrystalState (piDelaySystem m ks) () ≃
      ∀ i : Fin m, CrystalState (delaySystem (ks i)) () where
  toFun := Quotient.lift
    (fun f i => crystalQuotient (delaySystem (ks i)) () (f i))
    (fun f g hfg => funext fun i => Quotient.sound ((piDelaySystem_futureEquivalent_iff m ks f g).mp hfg i))
  invFun := fun qf =>
    crystalQuotient (piDelaySystem m ks) () (fun i => (delaySystem_crystalEquiv (ks i)) (qf i))
  left_inv q := Quotient.inductionOn q fun f =>
    Quotient.sound ((piDelaySystem_futureEquivalent_iff m ks _ _).mpr fun i =>
      futureEquivalent_refl (X := delaySystem (ks i)) () (f i))
  right_inv qf := funext fun i => (delaySystem_crystalEquiv (ks i)).left_inv (qf i)

/-- Arithmetic exponential-vs-linear separation: for every `k : ℕ` and `m ≥ 2`,
`k + 1 < (k + 3) ^ m - 2`. -/
theorem exponential_moore_gap_arith (k m : ℕ) (hm : 2 ≤ m) :
    k + 1 < (k + 3) ^ m - 2 := by
  have hpow : (k + 3) ^ 2 ≤ (k + 3) ^ m := Nat.pow_le_pow_right (by omega) hm
  have hsq : (k + 3) ^ 2 = k * k + 6 * k + 9 := by ring
  omega

/-- **Literal Exponential Product Horizon Gap (`(k + 3)^m` states vs. constant depth `k + 1`):**
For EVERY `k : ℕ` and EVERY `m ≥ 2`, the `m`-fold product `P := piDelaySystem m (fun _ => k)` has
`(k + 3)^m` states, exact constant stabilization depth `k + 1`, failure at depth `k`, and
strict exponential gap `k + 1 < Fintype.card (P.State ()) - 2`! -/
theorem exponential_product_horizon_gap (k m : ℕ) (hm : 2 ≤ m) :
    let P := piDelaySystem m (fun _ => k)
    Fintype.card (P.State ()) = (k + 3) ^ m ∧
      (∀ f g : P.State (), FutureEquivalent P () f g ↔ DepthRelation P (k + 1) () f g) ∧
      (∃ f g : P.State (), DepthRelation P k () f g ∧ ¬ FutureEquivalent P () f g) ∧
      k + 1 < Fintype.card (P.State ()) - 2 := by
  intro P
  have hcard : Fintype.card (P.State ()) = (k + 3) ^ m := by
    change Fintype.card (Fin m → Fin (k + 3)) = (k + 3) ^ m; simp
  refine ⟨hcard, fun f g => ?_, ?_, hcard ▸ exponential_moore_gap_arith k m hm⟩
  · rw [piDelaySystem_futureEquivalent_iff, piDelaySystem_depthRelation_iff]
    exact ⟨fun h i => h i (k + 1), fun h i => delaySystem_stabilizes k () (f i) (g i) (h i)⟩
  · refine ⟨fun _ => (⟨k + 1, by omega⟩ : Fin (k + 3)),
      fun _ => (⟨k + 2, by omega⟩ : Fin (k + 3)),
      (piDelaySystem_depthRelation_iff _ _ _ _ _).mpr fun _ => delaySystem_depth_k k,
      fun h => delaySystem_not_futureEquivalent k
        ((piDelaySystem_futureEquivalent_iff _ _ _ _).mp h ⟨0, by omega⟩)⟩

end ProductHorizonGap

end SequenceOptim.Foundations.BisimProductHorizonGap
