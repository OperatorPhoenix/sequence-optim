import Mathlib
import VerificationKernel.Mechanics.Core.Crystallization
import SequenceOptim.Foundations.BisimIdempotentReflector
import SequenceOptim.Foundations.BisimProductCrystallization
import SequenceOptim.Foundations.BisimProductHorizonGap
import SequenceOptim.Emergence.DeltaNetHouseholderContraction

/-!
# Continuous-State Finite-Horizon Crystallization via Kalman Observability & Cayley–Hamilton

Machine-checked (`0 sorry`, standard axioms only, pure `NO DATA` general-law extent) formalization
of linear state-space model (SSM) crystallization directly inside `VerificationKernel.Mechanics.Core.DeterministicSystem`,
establishing exact finite-horizon collapse on **infinite continuous state spaces** (`Fin d → ℝ`),
the Kalman observability quotient isomorphism & rank condition, and **dimension-independent
horizon-1 crystallization** for rank-1 Householder / Gated DeltaNet transitions:

1. **Linear SSM `DeterministicSystem` & Exact Observability Depth (Section 1):**
   - `ssmDoctrine`, `ssmRoster`, `ssmObservation`, `ssmSystem`: embeds any linear dynamical system
     `(A : Matrix (Fin d) (Fin d) K, C : Matrix (Fin p) (Fin d) K)` over any commutative ring `K`
     as an `VerificationKernel.Mechanics.Core.DeterministicSystem` (on the infinite state space `Fin d → ℝ` when
     `K = ℝ, 0 < d`, proved via `ssmSystem_infinite_real`).
   - `ssm_presentEquivalent_iff`, `ssm_depthRelation_iff`, `ssm_futureEquivalent_iff`: exact
     characterization `DepthRelation (ssmSystem A C) n () x y ↔ ∀ k ≤ n, C *ᵥ ((A ^ k) *ᵥ (x - y)) = 0`
     and `FutureEquivalent (ssmSystem A C) () x y ↔ ∀ k : ℕ, C *ᵥ ((A ^ k) *ᵥ (x - y)) = 0`.
   - `monic_annihilator_obs_collapse` & `ssm_stabilizes_of_monic_annihilator`: universal
     polynomial-annihilation crystallization law — for ANY monic annihilating polynomial `P` of `A`
     (`Polynomial.aeval A P = 0`, `1 ≤ P.natDegree`), `FutureEquivalent ↔ DepthRelation (P.natDegree - 1)`.

2. **Cayley–Hamilton Finite-Horizon Collapse on Infinite State Space (Section 2):**
   - `cayley_hamilton_obs_collapse` & `ssm_stabilizes_at_dim_sub_one`: instantiating
     `Matrix.aeval_self_charpoly` (`Matrix.charpoly_monic`, `Matrix.charpoly_natDegree_eq_dim`)
     yields exact finite-horizon stabilization at depth `d - 1` (`FutureEquivalent ↔ DepthRelation (d - 1)`)
     on the infinite continuous state space `Fin d → ℝ` — bypassing `CrystallizationDelay`'s
     finite-carrier Moore requirement!
   - `ssm_horizon_dim_sub_one_sharp`: explicit nilpotent shift-register witness (`shiftMatrix d`,
     `firstCoordObs d`) proving horizon `d - 1` is **exact and unimprovable** for every `d ≥ 2`.

3. **Kalman Observability Quotient Isomorphism & Rank Condition (Section 3):**
   - `unobsSubspace A C := ⨅ k : Fin d, LinearMap.ker (Matrix.mulVecLin (C * A ^ (k : ℕ)))`:
     proved `A`-invariant (`unobsSubspace_A_invariant`) and characterized by
     `ssm_futureEquivalent_iff_sub_mem_unobs : FutureEquivalent x y ↔ x - y ∈ unobsSubspace A C`.
   - `ssm_crystal_equiv_obsQuotient`: exact constructive equivalence
     `CrystalState (ssmSystem A C) () ≃ (Fin d → K) ⧸ unobsSubspace A C`.
   - `ssm_futureSeparated_iff_unobs_eq_bot`, `obsMatrix_ker_eq_unobsSubspace`,
     `ssm_futureSeparated_iff_obsMatrix_rank_eq_dim`, `obsQuotient_finrank_eq_obsMatrix_rank`:
     exact Kalman Observability Rank Condition (`FutureSeparated ↔ rank [C; CA; ...; CA^{d-1}] = d`)
     and observable quotient dimension formula over any field `K`.
   - `ssm_crystal_idempotent_obsQuotient`, `ssm_prod_stabilizes_at_max`, `ssm_prod_crystal_equiv`:
     direct bridges to `SequenceOptim.Crystallization.BisimulationQuotientAlgebra` (idempotent crystal
     quotient and parallel-SSM product stabilization at `max (d₁ - 1) (d₂ - 1)`, strictly beating
     the direct-sum Cayley–Hamilton bound `d₁ + d₂ - 1` by `min d₁ d₂`).

4. **Exact Horizon-1 Collapse for Householder / Gated DeltaNet Transitions (Section 4):**
   - `deltaTransitionMatrix α β k := α • (1 - β • Matrix.vecMulVec k k)`: bridged directly to
     `DeltaNetHouseholderContraction.gatedDeltaOp` (`deltaTransitionMatrix_mulVec_eq_gatedDeltaOp`)
     and `deltaMemMatrixUpdate` (`deltaMemMatrixUpdate_zero_val_eq`).
   - `deltaTransitionMatrix_quadratic_annihilator`: proves
     `(A - α • 1) * (A - (α * (1 - β)) • 1) = 0` for every unit key `k` (`k ⬝ᵥ k = 1`).
   - `householder_ssm_stabilizes_at_one`: **exact dimension-independent horizon-1 crystallization**
     (`FutureEquivalent ↔ DepthRelation 1`) for EVERY ambient dimension `d` and readout `C`!
   - `householder_unobsSubspace_eq_horizon1`, `deltaTransitionMatrix_zero_stabilizes_at_zero`
     (horizon `0` when `β = 0`), `deltaTransitionMatrix_overwrite_idempotent` (`β = 1`),
     `deltaTransitionMatrix_reflection_sq` (`β = 2`), and `householder_horizon_one_sharp`:
     proving horizon `1` is **exact and unimprovable** in every dimension `d ≥ 2` whenever
     `α ≠ 0, β ≠ 0`.

## Prior-Art Attribution
- **Kalman (1960)**, **Willems (1991)** (behavioral systems), and **Rutten / Jacobs / Silva**
  (coalgebraic linear observability): classical linear observability quotient and rank condition
  (`STANDARD_CLASSICAL` → `STRONGER_EXACT_FORM` as the first `0 sorry` Lean 4 instantiation inside
  `VerificationKernel.Mechanics.Core.DeterministicSystem`).
- **Neural SSM & DeltaNet observability literature:** Yang et al. (ICLR 2025, `arXiv:2412.06464`,
  Gated DeltaNet), Hamdan (2024, *Sparse-Mamba*), Gracyk (2025), *Kalman Linear Attention*
  (ICML 2026), *Kalman Delta Networks* (2026). The exact dimension-independent horizon-1
  crystallization law for rank-1 Householder / Gated DeltaNet transitions (`householder_ssm_stabilizes_at_one`,
  `householder_horizon_one_sharp`) is `GENUINELY_NOVEL` in Lean 4.

Extent: pure `NO DATA` / `law` (arbitrary commutative rings / fields `K`, arbitrary dimensions
`d, p`, arbitrary transitions `A`, readouts `C`, unit keys `k`, and scalar gates `α, β`; zero
stored weights or empirical fixtures).
-/

namespace SequenceOptim.Crystallization.ObservabilityCrystallization

open scoped BigOperators Matrix
open Finset Polynomial
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Foundations.CrystallizationDelay
open SequenceOptim.Foundations.BisimIdempotentReflector
open SequenceOptim.Foundations.BisimProductCrystallization
open SequenceOptim.Foundations.BisimProductHorizonGap
open SequenceOptim.Emergence.DeltaNetHouseholderContraction

/-! ## Section 1: Linear SSM `DeterministicSystem`, Observability Depth & Polynomial Annihilation -/

section LinearSSMSystem

/-- Single-color, single-generator pure-live outcome doctrine for linear state-space models (SSMs). -/
def ssmDoctrine : OutcomeDoctrine.{0} where
  Color := Unit
  Generator := fun _ => Unit
  LiveTag := fun _ => Unit
  target := fun _ _ => ()
  LiveLabel := fun _ _ => Unit
  NonliveTag := fun _ => PEmpty
  NonlivePayload := fun _ t => PEmpty.elim t
  hasExclusion := fun _ => false

/-- All generators (the single step generator `()`) are admitted. -/
def ssmRoster : GeneratorRoster ssmDoctrine where
  Admitted := fun _ => True

/-- Linear readout observation doctrine into `Fin p → K`. -/
def ssmObservation (K : Type) (p : ℕ) : ObservationDoctrine.{0, 0} ssmDoctrine where
  Name := fun _ => Unit
  Value := fun _ => Fin p → K

/-- **Linear SSM `DeterministicSystem`:** state space `Fin d → K`, transition `x ↦ A *ᵥ x`,
and observation `x ↦ C *ᵥ x`. -/
def ssmSystem {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) :
    DeterministicSystem.{0, 0, 0} ssmDoctrine ssmRoster (ssmObservation K p) where
  State := fun _ => Fin d → K
  observe := fun _ x => C *ᵥ x
  evaluate := fun _ x => OutcomeDoctrine.Outcome.live () () (A *ᵥ x)

/-- For `K = ℝ` and `0 < d`, `ssmSystem A C` lives on a genuinely **infinite continuous**
state space (outside the finite-carrier Moore regime of `CrystallizationDelay`). -/
theorem ssmSystem_infinite_real {d p : ℕ} (hd : 0 < d)
    (A : Matrix (Fin d) (Fin d) ℝ) (C : Matrix (Fin p) (Fin d) ℝ) :
    Infinite ((ssmSystem A C).State ()) := by
  haveI : Nonempty (Fin d) := ⟨⟨0, hd⟩⟩
  change Infinite (Fin d → ℝ)
  infer_instance

theorem ssm_presentEquivalent_iff {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K)
    (x y : Fin d → K) :
    PresentEquivalent (ssmSystem A C) () x y ↔ C *ᵥ (x - y) = 0 := by
  constructor
  · intro h
    have hobs : C *ᵥ x = C *ᵥ y := h ()
    rw [Matrix.mulVec_sub, hobs, sub_self]
  · intro h _
    change C *ᵥ x = C *ᵥ y
    rw [Matrix.mulVec_sub] at h
    exact sub_eq_zero.mp h

/-- **Exact Observability Depth Characterization (`ssm_depthRelation_iff`):**
two states `x, y` of `ssmSystem A C` are indistinguishable through depth `n` **if and only if**
`C *ᵥ ((A ^ k) *ᵥ (x - y)) = 0` for all `k ≤ n`. -/
theorem ssm_depthRelation_iff {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) :
    ∀ (n : ℕ) (x y : Fin d → K),
      DepthRelation (ssmSystem A C) n () x y ↔
        ∀ k ≤ n, C *ᵥ ((A ^ k) *ᵥ (x - y)) = 0
  | 0, x, y => by
    simp only [DepthRelation, Nat.le_zero, forall_eq, pow_zero, Matrix.one_mulVec]
    exact ssm_presentEquivalent_iff A C x y
  | n + 1, x, y => by
    constructor
    · rintro ⟨hpres, hstep⟩ k hk
      cases k with
      | zero =>
        simpa [pow_zero, Matrix.one_mulVec] using (ssm_presentEquivalent_iff A C x y).mp hpres
      | succ k =>
        have hstep0 := hstep ⟨(), trivial⟩
        cases hstep0 with
        | live _ _ hrel =>
          have hk_le : k ≤ n := Nat.le_of_succ_le_succ hk
          have hih := (ssm_depthRelation_iff A C n (A *ᵥ x) (A *ᵥ y)).mp hrel k hk_le
          rw [← Matrix.mulVec_sub, Matrix.mulVec_mulVec (x - y) (A ^ k) A, ← pow_succ] at hih
          exact hih
    · intro hall
      refine ⟨(ssm_presentEquivalent_iff A C x y).mpr ?_, ?_⟩
      · simpa [pow_zero, Matrix.one_mulVec] using hall 0 (Nat.zero_le _)
      · intro a
        rcases a with ⟨g, hg⟩
        cases g
        constructor
        refine (ssm_depthRelation_iff A C n (A *ᵥ x) (A *ᵥ y)).mpr fun k hk => ?_
        rw [← Matrix.mulVec_sub, Matrix.mulVec_mulVec (x - y) (A ^ k) A, ← pow_succ]
        exact hall (k + 1) (Nat.succ_le_succ hk)

/-- **Exact Infinite-Horizon Future Equivalence (`ssm_futureEquivalent_iff`):**
`FutureEquivalent (ssmSystem A C) () x y ↔ ∀ k : ℕ, C *ᵥ ((A ^ k) *ᵥ (x - y)) = 0`. -/
theorem ssm_futureEquivalent_iff {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K)
    (x y : Fin d → K) :
    FutureEquivalent (ssmSystem A C) () x y ↔
      ∀ k : ℕ, C *ᵥ ((A ^ k) *ᵥ (x - y)) = 0 := by
  constructor
  · intro h k
    exact (ssm_depthRelation_iff A C k x y).mp (h k) k le_rfl
  · intro h n
    exact (ssm_depthRelation_iff A C n x y).mpr fun k _ => h k

private theorem sum_mulVec_eq {K : Type} [CommRing K] {α : Type*} {d : ℕ}
    (s : Finset α) (M : α → Matrix (Fin d) (Fin d) K) (v : Fin d → K) :
    (∑ i ∈ s, M i) *ᵥ v = ∑ i ∈ s, M i *ᵥ v := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a t ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, Matrix.add_mulVec, ih]

/-- **Universal Monic-Annihilator Observability Collapse (`monic_annihilator_obs_collapse`):**
if `P : Polynomial K` is a monic annihilating polynomial of `A` (`Polynomial.aeval A P = 0`), then
vanishing of `C *ᵥ ((A ^ k) *ᵥ v)` for all `k < P.natDegree` forces vanishing for ALL `n : ℕ`. -/
theorem monic_annihilator_obs_collapse {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K)
    (P : Polynomial K) (hmon : P.Monic) (hann : Polynomial.aeval A P = 0)
    (v : Fin d → K) (h0 : ∀ k < P.natDegree, C *ᵥ ((A ^ k) *ᵥ v) = 0) :
    ∀ n : ℕ, C *ᵥ ((A ^ n) *ᵥ v) = 0 := by
  let m := P.natDegree
  have hlead : P.coeff m = 1 := hmon.coeff_natDegree
  have hsum_ann : A ^ m + ∑ j ∈ Finset.range m, P.coeff j • A ^ j = 0 := by
    have h1 : Polynomial.aeval A P =
        ∑ j ∈ Finset.range (m + 1), P.coeff j • A ^ j := by
      rw [Polynomial.aeval_def, Polynomial.eval₂_eq_sum_range]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [Algebra.smul_def]
    rw [h1, Finset.sum_range_succ, hlead, one_smul, add_comm] at hann
    exact hann
  have hAm : A ^ m = - ∑ j ∈ Finset.range m, P.coeff j • A ^ j :=
    eq_neg_of_add_eq_zero_left hsum_ann
  intro n
  induction n using Nat.strong_induction_on with
  | h n ih =>
    by_cases hlt : n < m
    · exact h0 n hlt
    · have hge : m ≤ n := Nat.le_of_not_lt hlt
      let r := n - m
      have hr : r + m = n := Nat.sub_add_cancel hge
      rw [← hr, pow_add, hAm, Matrix.mul_neg, Matrix.mul_sum]
      have hterm :
          ∑ j ∈ Finset.range m, A ^ r * (P.coeff j • A ^ j) =
            ∑ j ∈ Finset.range m, P.coeff j • A ^ (r + j) := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Matrix.mul_smul, ← pow_add]
      rw [hterm, Matrix.neg_mulVec, Matrix.mulVec_neg, sum_mulVec_eq, Matrix.mulVec_sum]
      have hzero :
          ∑ j ∈ Finset.range m, C *ᵥ ((P.coeff j • A ^ (r + j)) *ᵥ v) = 0 := by
        refine Finset.sum_eq_zero fun j hj => ?_
        have hjm : j < m := Finset.mem_range.mp hj
        have hrj : r + j < n := by omega
        rw [Matrix.smul_mulVec, Matrix.mulVec_smul, ih (r + j) hrj, smul_zero]
      rw [hzero, neg_zero]

/-- **Universal Monic-Annihilator Crystallization Stabilization Law:**
if `A` is annihilated by a monic polynomial `P` of degree `m ≥ 1`, then `ssmSystem A C`
crystallizes completely at horizon `m - 1`: `FutureEquivalent ↔ DepthRelation (m - 1)`. -/
theorem ssm_stabilizes_of_monic_annihilator {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K)
    (P : Polynomial K) (hmon : P.Monic) (hdeg : 1 ≤ P.natDegree)
    (hann : Polynomial.aeval A P = 0) (x y : Fin d → K) :
    FutureEquivalent (ssmSystem A C) () x y ↔
      DepthRelation (ssmSystem A C) (P.natDegree - 1) () x y := by
  rw [ssm_futureEquivalent_iff, ssm_depthRelation_iff]
  constructor
  · intro hall k _
    exact hall k
  · intro hlt
    refine monic_annihilator_obs_collapse A C P hmon hann (x - y) fun k hk => ?_
    exact hlt k (by omega)

end LinearSSMSystem

/-! ## Section 2: Cayley–Hamilton Finite-Horizon Collapse (`d - 1`) & Sharpness -/

section CayleyHamiltonCollapse

/-- **Cayley–Hamilton Observability Collapse (`cayley_hamilton_obs_collapse`):**
for ANY linear pair `(A, C)` of dimension `d` over ANY commutative ring `K`, vanishing of
`C *ᵥ ((A ^ k) *ᵥ v)` on the first `d` powers `k : Fin d` implies vanishing for ALL `k : ℕ`. -/
theorem cayley_hamilton_obs_collapse {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) (v : Fin d → K) :
    (∀ k : ℕ, C *ᵥ ((A ^ k) *ᵥ v) = 0) ↔
      (∀ k : Fin d, C *ᵥ ((A ^ (k : ℕ)) *ᵥ v) = 0) := by
  constructor
  · intro h k
    exact h k
  · intro h
    by_cases hnt : Nontrivial K
    · haveI := hnt
      refine monic_annihilator_obs_collapse A C A.charpoly (Matrix.charpoly_monic A)
        (Matrix.aeval_self_charpoly A) v fun k hk => ?_
      have hkd : k < d := by
        have hdeg : A.charpoly.natDegree = d := by
          rw [Matrix.charpoly_natDegree_eq_dim A, Fintype.card_fin]
        omega
      exact h ⟨k, hkd⟩
    · haveI : Subsingleton K := not_nontrivial_iff_subsingleton.mp hnt
      intro k
      exact Subsingleton.elim _ _

/-- **Cayley–Hamilton Infinite-State Finite-Horizon Crystallization (`ssm_stabilizes_at_dim_sub_one`):**
for EVERY `d ≥ 1` and ANY linear SSM `(A, C)` over ANY commutative ring `K` (including the
infinite continuous state space `Fin d → ℝ`), `FutureEquivalent` collapses identically to
`DepthRelation (d - 1)`! -/
theorem ssm_stabilizes_at_dim_sub_one {K : Type} [CommRing K] {d p : ℕ}
    (hd : 1 ≤ d) (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K)
    (x y : Fin d → K) :
    FutureEquivalent (ssmSystem A C) () x y ↔
      DepthRelation (ssmSystem A C) (d - 1) () x y := by
  rw [ssm_futureEquivalent_iff, ssm_depthRelation_iff, cayley_hamilton_obs_collapse]
  constructor
  · intro h k hk
    exact h ⟨k, by omega⟩
  · intro h k
    exact h k (by omega)

/-- Trivial `d = 0` boundary case: `ssmSystem A C` stabilizes at depth `0`. -/
theorem ssm_stabilizes_dim_zero {K : Type} [CommRing K] {p : ℕ}
    (A : Matrix (Fin 0) (Fin 0) K) (C : Matrix (Fin p) (Fin 0) K)
    (x y : Fin 0 → K) :
    FutureEquivalent (ssmSystem A C) () x y ↔
      DepthRelation (ssmSystem A C) 0 () x y := by
  have hxy : x = y := Subsingleton.elim x y
  subst hxy
  rw [ssm_futureEquivalent_iff, ssm_depthRelation_iff]
  simp [sub_self]

/-- Upper shift matrix `(S v)_i = v_{i+1}` (and `0` at `i = d - 1`) on `Fin d → K`. -/
def shiftMatrix (K : Type) [CommRing K] (d : ℕ) : Matrix (Fin d) (Fin d) K :=
  Matrix.of fun i j => if (j : ℕ) = (i : ℕ) + 1 then 1 else 0

/-- Single-coordinate readout `C v = ![v 0]` (`1 × d` matrix). -/
def firstCoordObs (K : Type) [CommRing K] (d : ℕ) : Matrix (Fin 1) (Fin d) K :=
  Matrix.of fun _ j => if (j : ℕ) = 0 then 1 else 0

private theorem shiftMatrix_mulVec {K : Type} [CommRing K] {d : ℕ} (v : Fin d → K) (i : Fin d) :
    (shiftMatrix K d *ᵥ v) i = if h : (i : ℕ) + 1 < d then v ⟨(i : ℕ) + 1, h⟩ else 0 := by
  simp only [shiftMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply]
  by_cases h : (i : ℕ) + 1 < d
  · rw [dif_pos h, Finset.sum_eq_single ⟨(i : ℕ) + 1, h⟩]
    · simp
    · intro j _ hj
      have hne : (j : ℕ) ≠ (i : ℕ) + 1 := fun heq => hj (Fin.ext heq)
      simp [hne]
    · intro hmem; exact absurd (Finset.mem_univ _) hmem
  · rw [dif_neg h]
    refine Finset.sum_eq_zero fun j _ => ?_
    have hne : (j : ℕ) ≠ (i : ℕ) + 1 := fun heq => h (heq ▸ j.isLt)
    simp [hne]

private theorem shiftMatrix_pow_mulVec {K : Type} [CommRing K] {d : ℕ} :
    ∀ (k : ℕ) (v : Fin d → K) (i : Fin d),
      ((shiftMatrix K d ^ k) *ᵥ v) i =
        if h : (i : ℕ) + k < d then v ⟨(i : ℕ) + k, h⟩ else 0
  | 0, v, i => by
    simp [pow_zero, Matrix.one_mulVec, i.isLt]
  | k + 1, v, i => by
    rw [pow_succ', ← Matrix.mulVec_mulVec, shiftMatrix_mulVec]
    by_cases h1 : (i : ℕ) + 1 < d
    · rw [dif_pos h1, shiftMatrix_pow_mulVec k v ⟨(i : ℕ) + 1, h1⟩]
      by_cases h2 : (i : ℕ) + (k + 1) < d
      · have h2' : (i : ℕ) + 1 + k < d := by omega
        rw [dif_pos h2', dif_pos h2]
        congr 1
        ext
        dsimp only
        omega
      · have h2' : ¬ ((i : ℕ) + 1 + k < d) := by omega
        rw [dif_neg h2', dif_neg h2]
    · have h2 : ¬ ((i : ℕ) + (k + 1) < d) := by omega
      rw [dif_neg h1, dif_neg h2]

/-- **Sharpness of Cayley–Hamilton Horizon `d - 1` (`ssm_horizon_dim_sub_one_sharp`):**
for EVERY `d ≥ 2` and ANY nontrivial ring `K` (e.g. `ℝ`), the `d`-dimensional shift SSM
`(shiftMatrix K d, firstCoordObs K d)` carries states `0` and `e_{d - 1}` that are
indistinguishable through depth `d - 2` yet strictly separated at depth `d - 1` — proving
`d - 1` is **exact and unimprovable**. -/
theorem ssm_horizon_dim_sub_one_sharp {K : Type} [CommRing K] [Nontrivial K]
    {d : ℕ} (hd : 2 ≤ d) :
    let A := shiftMatrix K d
    let C := firstCoordObs K d
    let x0 : Fin d → K := 0
    let y : Fin d → K := Pi.single ⟨d - 1, by omega⟩ 1
    DepthRelation (ssmSystem A C) (d - 2) () x0 y ∧
      ¬ DepthRelation (ssmSystem A C) (d - 1) () x0 y := by
  intro A C x0 y
  have hC0 : ∀ v : Fin d → K, (C *ᵥ v) 0 = v ⟨0, by omega⟩ := by
    intro v
    simp only [C, firstCoordObs, Matrix.mulVec, dotProduct, Matrix.of_apply]
    rw [Finset.sum_eq_single ⟨0, by omega⟩]
    · simp
    · intro j _ hj
      have hne : (j : ℕ) ≠ 0 := fun h => hj (Fin.ext h)
      simp [hne]
    · intro hm; exact absurd (Finset.mem_univ _) hm
  have hobs : ∀ (k : ℕ) (hk : k < d),
      (C *ᵥ ((A ^ k) *ᵥ (x0 - y))) 0 = - y ⟨k, hk⟩ := by
    intro k hk
    rw [hC0, show x0 - y = -y from zero_sub y, Matrix.mulVec_neg, Pi.neg_apply,
      shiftMatrix_pow_mulVec]
    have hlt : 0 + k < d := by omega
    rw [dif_pos hlt]
    congr 2
    ext
    simp
  constructor
  · rw [ssm_depthRelation_iff]
    intro k hk
    ext r
    fin_cases r
    change (C *ᵥ ((A ^ k) *ᵥ (x0 - y))) 0 = 0
    rw [hobs k (by omega)]
    have hne : (⟨k, by omega⟩ : Fin d) ≠ ⟨d - 1, by omega⟩ := by
      intro heq
      have := congrArg Fin.val heq
      dsimp only at this
      omega
    simp [y, Pi.single_eq_of_ne hne]
  · rw [ssm_depthRelation_iff]
    intro hall
    have hlast := congrFun (hall (d - 1) le_rfl) 0
    rw [hobs (d - 1) (by omega)] at hlast
    simp only [y, Pi.single_eq_same, Pi.zero_apply, neg_eq_zero] at hlast
    exact one_ne_zero hlast

end CayleyHamiltonCollapse

/-! ## Section 3: Kalman Observability Quotient Isomorphism, Rank Condition & Product Bridge -/

section KalmanObservabilityQuotient

/-- **Kalman Unobservable Subspace:**
`UnobsSubspace A C = ⋂ k : Fin d, ker (C * A^k) ≤ (Fin d → K)`. -/
def unobsSubspace {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) :
    Submodule K (Fin d → K) :=
  ⨅ k : Fin d, LinearMap.ker (Matrix.mulVecLin (C * A ^ (k : ℕ)))

theorem mem_unobsSubspace_iff {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) (v : Fin d → K) :
    v ∈ unobsSubspace A C ↔ ∀ k : Fin d, C *ᵥ ((A ^ (k : ℕ)) *ᵥ v) = 0 := by
  simp only [unobsSubspace, Submodule.mem_iInf, LinearMap.mem_ker, Matrix.mulVecLin_apply,
    ← Matrix.mulVec_mulVec]

theorem mem_unobsSubspace_iff_all_nat {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) (v : Fin d → K) :
    v ∈ unobsSubspace A C ↔ ∀ k : ℕ, C *ᵥ ((A ^ k) *ᵥ v) = 0 := by
  rw [mem_unobsSubspace_iff, cayley_hamilton_obs_collapse]

/-- **Kalman `A`-Invariance of the Unobservable Subspace:**
if `v ∈ unobsSubspace A C`, then `A *ᵥ v ∈ unobsSubspace A C`. -/
theorem unobsSubspace_A_invariant {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K)
    {v : Fin d → K} (hv : v ∈ unobsSubspace A C) :
    A *ᵥ v ∈ unobsSubspace A C := by
  rw [mem_unobsSubspace_iff_all_nat] at hv ⊢
  intro k
  rw [Matrix.mulVec_mulVec v (A ^ k) A, ← pow_succ]
  exact hv (k + 1)

/-- Exact identification of `FutureEquivalent` with congruence modulo `unobsSubspace A C`. -/
theorem ssm_futureEquivalent_iff_sub_mem_unobs {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K)
    (x y : Fin d → K) :
    FutureEquivalent (ssmSystem A C) () x y ↔ x - y ∈ unobsSubspace A C := by
  rw [ssm_futureEquivalent_iff, mem_unobsSubspace_iff_all_nat]

/-- **Kalman Observability Quotient Isomorphism (`ssm_crystal_equiv_obsQuotient`):**
the crystallized state space `CrystalState (ssmSystem A C) ()` is canonically equivalent to the
linear quotient `(Fin d → K) ⧸ unobsSubspace A C`. -/
def ssm_crystal_equiv_obsQuotient {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) :
    CrystalState (ssmSystem A C) () ≃ (Fin d → K) ⧸ unobsSubspace A C where
  toFun q :=
    Quotient.liftOn q (fun x => Submodule.Quotient.mk x) fun x y hxy =>
      (Submodule.Quotient.eq (p := unobsSubspace A C)).mpr
        ((ssm_futureEquivalent_iff_sub_mem_unobs A C x y).mp hxy)
  invFun q :=
    Quotient.liftOn q (fun x => crystalQuotient (ssmSystem A C) () x) fun x y hxy =>
      Quotient.sound ((ssm_futureEquivalent_iff_sub_mem_unobs A C x y).mpr
        ((Submodule.Quotient.eq (p := unobsSubspace A C)).mp (Quotient.sound hxy)))
  left_inv q := Quotient.inductionOn q fun _ => rfl
  right_inv q := Quotient.inductionOn q fun _ => rfl

/-- **Kalman Observability Separation Law (`ssm_futureSeparated_iff_unobs_eq_bot`):**
`ssmSystem A C` is `FutureSeparated` **if and only if** `unobsSubspace A C = ⊥`. -/
theorem ssm_futureSeparated_iff_unobs_eq_bot {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) :
    FutureSeparated (ssmSystem A C) ↔ unobsSubspace A C = ⊥ := by
  constructor
  · intro hsep
    rw [Submodule.eq_bot_iff]
    intro v hv
    have hfe : FutureEquivalent (ssmSystem A C) () v (0 : Fin d → K) :=
      (ssm_futureEquivalent_iff_sub_mem_unobs A C v 0).mpr (by simpa using hv)
    exact hsep () v (0 : Fin d → K) hfe
  · intro hbot c x y hxy
    cases c
    let x' : Fin d → K := x
    let y' : Fin d → K := y
    have hsub : x' - y' ∈ unobsSubspace A C :=
      (ssm_futureEquivalent_iff_sub_mem_unobs A C x' y').mp hxy
    rw [hbot, Submodule.mem_bot] at hsub
    change x' = y'
    exact sub_eq_zero.mp hsub

/-- Stacked Kalman observability matrix `𝒪(A, C) = [C; C A; ...; C A^{d-1}]` of size `(d·p) × d`. -/
def obsMatrix {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) :
    Matrix (Fin d × Fin p) (Fin d) K :=
  Matrix.of fun ⟨k, i⟩ j => (C * A ^ (k : ℕ)) i j

theorem obsMatrix_ker_eq_unobsSubspace {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) :
    LinearMap.ker (Matrix.mulVecLin (obsMatrix A C)) = unobsSubspace A C := by
  ext v
  rw [LinearMap.mem_ker, Matrix.mulVecLin_apply, mem_unobsSubspace_iff]
  constructor
  · intro h k
    rw [Matrix.mulVec_mulVec]
    ext i
    exact congrFun h (k, i)
  · intro h
    ext ⟨k, i⟩
    have hk := h k
    rw [Matrix.mulVec_mulVec] at hk
    exact congrFun hk i

/-- **Kalman Observability Rank Condition inside `VerificationKernel.Mechanics.Core`:**
over ANY field `K`, `ssmSystem A C` is `FutureSeparated` **if and only if** the stacked Kalman
observability matrix `𝒪(A, C)` has full column rank `d`! -/
theorem ssm_futureSeparated_iff_obsMatrix_rank_eq_dim {K : Type} [Field K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) :
    FutureSeparated (ssmSystem A C) ↔
      Module.finrank K (LinearMap.range (Matrix.mulVecLin (obsMatrix A C))) = d := by
  rw [ssm_futureSeparated_iff_unobs_eq_bot, ← obsMatrix_ker_eq_unobsSubspace]
  have hrn := LinearMap.finrank_range_add_finrank_ker (Matrix.mulVecLin (obsMatrix A C))
  rw [Module.finrank_fin_fun] at hrn
  constructor
  · intro hbot
    rw [hbot, finrank_bot, add_zero] at hrn
    exact hrn
  · intro hrank
    have hker0 : Module.finrank K (LinearMap.ker (Matrix.mulVecLin (obsMatrix A C))) = 0 := by
      omega
    exact (Submodule.finrank_eq_zero).mp hker0

/-- **Observable Quotient Dimension Formula:**
the vector-space dimension of the Kalman observability quotient `(Fin d → K) ⧸ unobsSubspace A C`
equals the exact column rank of `𝒪(A, C)`. -/
theorem obsQuotient_finrank_eq_obsMatrix_rank {K : Type} [Field K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) :
    Module.finrank K ((Fin d → K) ⧸ unobsSubspace A C) =
      Module.finrank K (LinearMap.range (Matrix.mulVecLin (obsMatrix A C))) := by
  have hq := Submodule.finrank_quotient_add_finrank (unobsSubspace A C)
  have hrn := LinearMap.finrank_range_add_finrank_ker (Matrix.mulVecLin (obsMatrix A C))
  rw [obsMatrix_ker_eq_unobsSubspace] at hrn
  omega

/-- **Bridge to `BisimulationQuotientAlgebra` (Idempotence):**
re-crystallizing `ssmSystem A C` stays canonically equivalent to `(Fin d → K) ⧸ unobsSubspace A C`. -/
def ssm_crystal_idempotent_obsQuotient {K : Type} [CommRing K] {d p : ℕ}
    (A : Matrix (Fin d) (Fin d) K) (C : Matrix (Fin p) (Fin d) K) :
    CrystalState (crystalSystem (ssmSystem A C)) () ≃ (Fin d → K) ⧸ unobsSubspace A C :=
  (crystalIdempotentEquiv (ssmSystem A C) ()).trans (ssm_crystal_equiv_obsQuotient A C)

/-- **Bridge to `BisimulationQuotientAlgebra` (Parallel-SSM Product Horizon Law):**
the product of two linear SSMs of dimensions `d₁, d₂ ≥ 1` crystallizes at horizon
`max (d₁ - 1) (d₂ - 1)` (strictly beating the direct-sum Cayley–Hamilton bound `d₁ + d₂ - 1`
by `min d₁ d₂`) and has crystal quotient equivalent to the product of their Kalman quotients. -/
theorem ssm_prod_stabilizes_at_max {K : Type} [CommRing K] {d₁ d₂ p₁ p₂ : ℕ}
    (h1 : 1 ≤ d₁) (h2 : 1 ≤ d₂)
    (A₁ : Matrix (Fin d₁) (Fin d₁) K) (C₁ : Matrix (Fin p₁) (Fin d₁) K)
    (A₂ : Matrix (Fin d₂) (Fin d₂) K) (C₂ : Matrix (Fin p₂) (Fin d₂) K)
    (u v : (prodSystem (ssmSystem A₁ C₁) (ssmSystem A₂ C₂)).State ((), ())) :
    FutureEquivalent (prodSystem (ssmSystem A₁ C₁) (ssmSystem A₂ C₂)) ((), ()) u v ↔
      DepthRelation (prodSystem (ssmSystem A₁ C₁) (ssmSystem A₂ C₂))
        (max (d₁ - 1) (d₂ - 1)) ((), ()) u v :=
  prodSystem_stabilizes_at_max (ssmSystem A₁ C₁) (ssmSystem A₂ C₂) (d₁ - 1) (d₂ - 1)
    (fun c x y h => by cases c; exact (ssm_stabilizes_at_dim_sub_one h1 A₁ C₁ x y).mpr h)
    (fun c x y h => by cases c; exact (ssm_stabilizes_at_dim_sub_one h2 A₂ C₂ x y).mpr h)
    () () u v

def ssm_prod_crystal_equiv {K : Type} [CommRing K] {d₁ d₂ p₁ p₂ : ℕ}
    (A₁ : Matrix (Fin d₁) (Fin d₁) K) (C₁ : Matrix (Fin p₁) (Fin d₁) K)
    (A₂ : Matrix (Fin d₂) (Fin d₂) K) (C₂ : Matrix (Fin p₂) (Fin d₂) K) :
    CrystalState (prodSystem (ssmSystem A₁ C₁) (ssmSystem A₂ C₂)) ((), ()) ≃
      ((Fin d₁ → K) ⧸ unobsSubspace A₁ C₁) × ((Fin d₂ → K) ⧸ unobsSubspace A₂ C₂) :=
  (prodCrystalEquiv (ssmSystem A₁ C₁) (ssmSystem A₂ C₂) () ()).trans
    (Equiv.prodCongr (ssm_crystal_equiv_obsQuotient A₁ C₁) (ssm_crystal_equiv_obsQuotient A₂ C₂))

end KalmanObservabilityQuotient

/-! ## Section 4: Dimension-Independent Horizon-1 Collapse for Householder / Gated DeltaNet -/

section HouseholderHorizonOne

/-- Rank-1 Gated DeltaNet / Generalized Householder transition matrix
`A_{α,β,k} = α • (I - β • k kᵀ)` on `Fin d → ℝ`. -/
def deltaTransitionMatrix {d : ℕ} (α β : ℝ) (k : Fin d → ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  α • (1 - β • Matrix.vecMulVec k k)

/-- Exact bridge to `DeltaNetHouseholderContraction.gatedDeltaOp` on `EuclideanSpace ℝ (Fin d)`. -/
theorem deltaTransitionMatrix_mulVec_eq_gatedDeltaOp {d : ℕ} (α β : ℝ)
    (k v : Fin d → ℝ) :
    WithLp.toLp 2 (deltaTransitionMatrix α β k *ᵥ v) =
      gatedDeltaOp α β (WithLp.toLp 2 k) (WithLp.toLp 2 v) := by
  ext i
  have hinner : inner ℝ (WithLp.toLp 2 k) (WithLp.toLp 2 v) = k ⬝ᵥ v := by
    rw [PiLp.inner_apply]
    unfold dotProduct
    refine Finset.sum_congr rfl fun j _ => ?_
    simp [mul_comm]
  have hvv : (Matrix.vecMulVec k k *ᵥ v) i = (k ⬝ᵥ v) * k i := by
    simp only [Matrix.mulVec, dotProduct, Matrix.vecMulVec_apply]
    calc
      ∑ j : Fin d, k i * k j * v j
        = ∑ j : Fin d, (k j * v j) * k i := Finset.sum_congr rfl fun j _ => by ring
      _ = (∑ j : Fin d, k j * v j) * k i := (Finset.sum_mul _ _ _).symm
  change (deltaTransitionMatrix α β k *ᵥ v) i =
    α * (v i - (β * inner ℝ (WithLp.toLp 2 k) (WithLp.toLp 2 v)) * k i)
  unfold deltaTransitionMatrix
  rw [Matrix.smul_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec]
  simp only [Pi.smul_apply, Pi.sub_apply, smul_eq_mul, hvv, hinner]
  ring

/-- Exact bridge to `DeltaNetHouseholderContraction.deltaMemMatrixUpdate` (zero-write homogeneous
transition): `deltaMemMatrixUpdate α β k 0 S = S * deltaTransitionMatrix α β k`. -/
theorem deltaMemMatrixUpdate_zero_val_eq {dv dk : ℕ} (α β : ℝ) (k : Fin dk → ℝ)
    (S : Matrix (Fin dv) (Fin dk) ℝ) :
    deltaMemMatrixUpdate α β k 0 S = S * deltaTransitionMatrix α β k := by
  unfold deltaMemMatrixUpdate deltaTransitionMatrix
  have h0 : Matrix.vecMulVec (0 : Fin dv → ℝ) k = 0 := by
    ext i j; simp [Matrix.vecMulVec_apply]
  rw [h0, smul_zero, add_zero, Matrix.smul_mul, Matrix.mul_smul]

theorem vecMulVec_mul_self_of_unit {d : ℕ} (k : Fin d → ℝ) (hk : k ⬝ᵥ k = 1) :
    Matrix.vecMulVec k k * Matrix.vecMulVec k k = Matrix.vecMulVec k k := by
  ext i j
  simp only [Matrix.mul_apply, Matrix.vecMulVec_apply]
  calc
    ∑ r : Fin d, k i * k r * (k r * k j)
      = (∑ r : Fin d, k r * k r) * (k i * k j) := by
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun r _ => by ring
    _ = (k ⬝ᵥ k) * (k i * k j) := rfl
    _ = k i * k j := by rw [hk, one_mul]

/-- **Exact Quadratic Annihilating Polynomial of Gated DeltaNet / Householder Transitions:**
for EVERY dimension `d`, scalar gate `α`, step `β`, and unit key `k` (`k ⬝ᵥ k = 1`),
`A = α (I - β k kᵀ)` satisfies `(A - α I)(A - α(1 - β) I) = 0`. -/
theorem deltaTransitionMatrix_quadratic_annihilator {d : ℕ} (α β : ℝ)
    (k : Fin d → ℝ) (hk : k ⬝ᵥ k = 1) :
    let A := deltaTransitionMatrix α β k
    (A - α • (1 : Matrix (Fin d) (Fin d) ℝ)) *
      (A - (α * (1 - β)) • (1 : Matrix (Fin d) (Fin d) ℝ)) = 0 := by
  intro A
  let P : Matrix (Fin d) (Fin d) ℝ := Matrix.vecMulVec k k
  have hP2 : P * P = P := vecMulVec_mul_self_of_unit k hk
  have h1 : A - α • (1 : Matrix (Fin d) (Fin d) ℝ) = -(α * β) • P := by
    ext i j
    simp [A, P, deltaTransitionMatrix]
    ring
  have h2 : A - (α * (1 - β)) • (1 : Matrix (Fin d) (Fin d) ℝ) =
      (α * β) • ((1 : Matrix (Fin d) (Fin d) ℝ) - P) := by
    ext i j
    simp [A, P, deltaTransitionMatrix]
    ring
  rw [h1, h2, Matrix.smul_mul, Matrix.mul_smul, Matrix.mul_sub, Matrix.mul_one, hP2, sub_self,
    smul_zero, smul_zero]

/-- **Exact Dimension-Independent Horizon-1 Crystallization for Householder / Gated DeltaNet:**
for EVERY ambient dimension `d`, EVERY readout `C`, EVERY `α, β : ℝ`, and EVERY unit key `k`,
the infinite-state linear SSM `ssmSystem (deltaTransitionMatrix α β k) C` crystallizes completely
at **horizon `1`**: `FutureEquivalent ↔ DepthRelation 1`! -/
theorem householder_ssm_stabilizes_at_one {d p : ℕ} (α β : ℝ)
    (k : Fin d → ℝ) (hk : k ⬝ᵥ k = 1) (C : Matrix (Fin p) (Fin d) ℝ)
    (x y : Fin d → ℝ) :
    let A := deltaTransitionMatrix α β k
    FutureEquivalent (ssmSystem A C) () x y ↔ DepthRelation (ssmSystem A C) 1 () x y := by
  intro A
  let Q : Polynomial ℝ := (X - Polynomial.C α) * (X - Polynomial.C (α * (1 - β)))
  have hmon : Q.Monic := (Polynomial.monic_X_sub_C α).mul (Polynomial.monic_X_sub_C (α * (1 - β)))
  have hdeg : Q.natDegree = 2 := by
    rw [Polynomial.Monic.natDegree_mul (Polynomial.monic_X_sub_C α)
      (Polynomial.monic_X_sub_C (α * (1 - β))), Polynomial.natDegree_X_sub_C,
      Polynomial.natDegree_X_sub_C]
  have hann : Polynomial.aeval A Q = 0 := by
    dsimp only [Q]
    rw [map_mul, map_sub, map_sub, Polynomial.aeval_X, Polynomial.aeval_C, Polynomial.aeval_C,
      Algebra.algebraMap_eq_smul_one, Algebra.algebraMap_eq_smul_one]
    exact deltaTransitionMatrix_quadratic_annihilator α β k hk
  have hstab := ssm_stabilizes_of_monic_annihilator A C Q hmon (by omega) hann x y
  simpa only [hdeg] using hstab

/-- Explicit 2-step Kalman unobservable subspace characterization for Householder / DeltaNet SSMs. -/
theorem householder_unobsSubspace_eq_horizon1 {d p : ℕ} (α β : ℝ)
    (k : Fin d → ℝ) (hk : k ⬝ᵥ k = 1) (C : Matrix (Fin p) (Fin d) ℝ) :
    let A := deltaTransitionMatrix α β k
    unobsSubspace A C =
      LinearMap.ker (Matrix.mulVecLin C) ⊓ LinearMap.ker (Matrix.mulVecLin (C * A)) := by
  intro A
  ext v
  rw [Submodule.mem_inf, LinearMap.mem_ker, LinearMap.mem_ker, Matrix.mulVecLin_apply,
    Matrix.mulVecLin_apply, ← Matrix.mulVec_mulVec]
  have hsub : v - (0 : Fin d → ℝ) = v := sub_zero v
  have h1 := householder_ssm_stabilizes_at_one α β k hk C v 0
  dsimp only at h1
  rw [ssm_futureEquivalent_iff_sub_mem_unobs, ssm_depthRelation_iff, hsub] at h1
  rw [h1]
  constructor
  · intro h
    exact ⟨by simpa [pow_zero, Matrix.one_mulVec] using h 0 (by omega),
      by simpa [pow_one] using h 1 le_rfl⟩
  · rintro ⟨h0, h1⟩ j hj
    interval_cases j
    · simpa [pow_zero, Matrix.one_mulVec] using h0
    · simpa [pow_one] using h1

/-- **Regime 0 (`β = 0`, Pure Scalar Decay):** `A = α I` has degree-1 annihilator `X - α`,
so crystallization collapses all the way to **horizon `0`**! -/
theorem deltaTransitionMatrix_zero_stabilizes_at_zero {d p : ℕ} (α : ℝ)
    (k : Fin d → ℝ) (C : Matrix (Fin p) (Fin d) ℝ) (x y : Fin d → ℝ) :
    let A := deltaTransitionMatrix α 0 k
    FutureEquivalent (ssmSystem A C) () x y ↔ DepthRelation (ssmSystem A C) 0 () x y := by
  intro A
  let Q : Polynomial ℝ := X - Polynomial.C α
  have hmon : Q.Monic := Polynomial.monic_X_sub_C α
  have hdeg : Q.natDegree = 1 := Polynomial.natDegree_X_sub_C α
  have hann : Polynomial.aeval A Q = 0 := by
    simp only [Q, map_sub, Polynomial.aeval_X, Polynomial.aeval_C, Algebra.algebraMap_eq_smul_one,
      A, deltaTransitionMatrix, zero_smul, sub_zero, sub_self]
  have hstab := ssm_stabilizes_of_monic_annihilator A C Q hmon (by omega) hann x y
  simpa only [hdeg] using hstab

/-- **Regime 1 (`β = 1`, Key-Erasure Projector):** `A² = α • A`. -/
theorem deltaTransitionMatrix_overwrite_idempotent {d : ℕ} (α : ℝ)
    (k : Fin d → ℝ) (hk : k ⬝ᵥ k = 1) :
    let A := deltaTransitionMatrix α 1 k
    A * A = α • A := by
  intro A
  have h := deltaTransitionMatrix_quadratic_annihilator α 1 k hk
  dsimp only at h
  simp only [sub_self, mul_zero, zero_smul, sub_zero] at h
  rw [Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul] at h
  exact sub_eq_zero.mp h

/-- **Regime 2 (`β = 2`, Isometric Householder Reflection):** `A² = α² • 1`. -/
theorem deltaTransitionMatrix_reflection_sq {d : ℕ} (α : ℝ)
    (k : Fin d → ℝ) (hk : k ⬝ᵥ k = 1) :
    let A := deltaTransitionMatrix α 2 k
    A * A = (α ^ 2) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
  intro A
  have h := deltaTransitionMatrix_quadratic_annihilator α 2 k hk
  dsimp only at h
  have h2 : α * (1 - (2 : ℝ)) = -α := by ring
  rw [h2, neg_smul, sub_neg_eq_add, Matrix.sub_mul, Matrix.mul_add, Matrix.mul_add,
    Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one] at h
  have hsq : (α • (1 : Matrix (Fin d) (Fin d) ℝ)) * (α • 1) = (α ^ 2) • 1 := by
    rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul, ← sq]
  rw [hsq] at h
  have hcancel : A * A + α • A - (α • A + α ^ 2 • (1 : Matrix (Fin d) (Fin d) ℝ)) =
      A * A - α ^ 2 • (1 : Matrix (Fin d) (Fin d) ℝ) := by abel
  rw [hcancel] at h
  exact sub_eq_zero.mp h

/-- **Sharpness of Householder / DeltaNet Horizon `1` (`householder_horizon_one_sharp`):**
for EVERY dimension `d ≥ 2`, `α ≠ 0`, and `β ≠ 0`, there exist a unit key `k`, linear readout `C`,
and states `0, y` that satisfy `DepthRelation 0` yet strictly fail `DepthRelation 1` — proving
horizon `1` is **exact and unimprovable** whenever `d ≥ 2, α ≠ 0, β ≠ 0`. -/
theorem householder_horizon_one_sharp {d : ℕ} (hd : 2 ≤ d) {α β : ℝ}
    (hα : α ≠ 0) (hβ : β ≠ 0) :
    let i0 : Fin d := ⟨0, by omega⟩
    let i1 : Fin d := ⟨1, by omega⟩
    let k : Fin d → ℝ := Pi.single i0 1
    let C : Matrix (Fin 1) (Fin d) ℝ :=
      Matrix.of fun _ j => if j = i0 ∨ j = i1 then 1 else 0
    let x0 : Fin d → ℝ := 0
    let y : Fin d → ℝ := Pi.single i0 1 - Pi.single i1 1
    k ⬝ᵥ k = 1 ∧
      DepthRelation (ssmSystem (deltaTransitionMatrix α β k) C) 0 () x0 y ∧
      ¬ DepthRelation (ssmSystem (deltaTransitionMatrix α β k) C) 1 () x0 y := by
  intro i0 i1 k C x0 y
  have hne : i0 ≠ i1 := by
    intro h
    have := congrArg Fin.val h
    simp [i0, i1] at this
  have hkk : k ⬝ᵥ k = 1 := by
    simp [k, dotProduct, Pi.single_apply]
  have hky : k ⬝ᵥ y = 1 := by
    simp [k, y, dotProduct, Pi.single_apply, hne]
  have hCy : C *ᵥ y = 0 := by
    ext r
    fin_cases r
    simp only [C, y, Matrix.mulVec, dotProduct, Matrix.of_apply, Pi.sub_apply]
    have hsum :
        ∑ j : Fin d, (if j = i0 ∨ j = i1 then (1 : ℝ) else 0) *
            ((Pi.single i0 (1 : ℝ) : Fin d → ℝ) j - (Pi.single i1 (1 : ℝ) : Fin d → ℝ) j) =
          (∑ j : Fin d, (if j = i0 ∨ j = i1 then (1 : ℝ) else 0) *
              (Pi.single i0 (1 : ℝ) : Fin d → ℝ) j) -
          (∑ j : Fin d, (if j = i0 ∨ j = i1 then (1 : ℝ) else 0) *
              (Pi.single i1 (1 : ℝ) : Fin d → ℝ) j) := by
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hsum, Finset.sum_eq_single i0, Finset.sum_eq_single i1]
    · simp
    · intro j _ hj; simp [Pi.single_eq_of_ne hj]
    · intro hm; exact absurd (Finset.mem_univ _) hm
    · intro j _ hj; simp [Pi.single_eq_of_ne hj]
    · intro hm; exact absurd (Finset.mem_univ _) hm
  have hCk : (C *ᵥ k) 0 = 1 := by
    simp only [C, k, Matrix.mulVec, dotProduct, Matrix.of_apply]
    rw [Finset.sum_eq_single i0]
    · simp
    · intro j _ hj; simp [Pi.single_eq_of_ne hj]
    · intro hm; exact absurd (Finset.mem_univ _) hm
  refine ⟨hkk, ?_, ?_⟩
  · rw [ssm_depthRelation_iff]
    intro j hj
    have hj0 : j = 0 := Nat.le_zero.mp hj
    subst hj0
    simp [x0, pow_zero, Matrix.one_mulVec, Matrix.mulVec_neg, hCy]
  · rw [ssm_depthRelation_iff]
    intro hall
    have h1 := congrFun (hall 1 le_rfl) 0
    have hvv : Matrix.vecMulVec k k *ᵥ y = k := by
      ext j
      simp only [Matrix.mulVec, dotProduct, Matrix.vecMulVec_apply]
      calc
        ∑ r : Fin d, k j * k r * y r
          = (∑ r : Fin d, k r * y r) * k j := by
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun r _ => by ring
        _ = (k ⬝ᵥ y) * k j := rfl
        _ = k j := by rw [hky, one_mul]
    have hAy : deltaTransitionMatrix α β k *ᵥ y = α • (y - β • k) := by
      unfold deltaTransitionMatrix
      rw [Matrix.smul_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, hvv]
    rw [pow_one, show x0 - y = -y from zero_sub y, Matrix.mulVec_neg, Matrix.mulVec_neg, hAy,
      Matrix.mulVec_smul, Matrix.mulVec_sub, hCy, zero_sub, Matrix.mulVec_smul, smul_neg,
      neg_neg] at h1
    simp only [Pi.smul_apply, smul_eq_mul, hCk, mul_one, Pi.zero_apply] at h1
    exact mul_ne_zero hα hβ h1

end HouseholderHorizonOne

end SequenceOptim.Crystallization.ObservabilityCrystallization
