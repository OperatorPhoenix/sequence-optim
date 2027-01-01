import Mathlib
import AlgebraicInference.Foundations.MarginBallCore
import AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
import AlgebraicInference.Foundations.DecisionNerveCore
import Relic.Foundations.DecisionTopologyBifurcationCore
import AlgebraicInference.Foundations.DecisionNerveCore
import AlgebraicInference.Foundations.MarginBallCore
import AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
import SequenceOptim.Training.TrainingDynamicsAMGMDrift

/-!
# Training RDT Bifurcation Barriers: Local Čech-Nerve Basin Constancy, Mandatory Zero-Margin Cross-Entropy Grokking Barrier & Implicit Max-Margin Robustness

Machine-checked, `0 sorry` general-law formalization of topological phase transitions of neural
decision boundaries under continuous training / tutoring trajectories, wired directly to
`CertifiedCoverNerve`, `DecisionTopologyNerve`, `DecisionTopologyBifurcation`,
`CompositionalRDTAlgebra`, `TrainingDynamicsAMGMDrift`, and `ControlFlipLaw`.

## Prior-Art Positioning (Honest Attribution)
Delayed generalization / grokking transitions under weight-decayed training (Power et al.,
`arXiv:2201.02177`), implicit max-margin bias of gradient descent on separable / homogeneous
models (Soudry et al., `arXiv:1710.10345`; Lyu & Li, ICLR 2020, `arXiv:1906.05890`), and
topological evolution of neural decision regions (Naitzat, Zhitnikov & Lim, JMLR 2020,
`arXiv:2004.06093`) motivate the study of decision-boundary phase transitions during training.
This module contributes a pure `NO DATA`, `0 sorry` Lean 4 unification proving:
1. **Local Čech-Nerve Constancy on Positive-Margin Metric Parameter Basins:**
   For jointly continuous scores `f : Θ → X → Fin C → ℝ` on any compact domain `K ⊆ X` and any
   parameter `θ₀` with uniform positive margin `η₀ > 0` on `K`, compactness + the tube lemma yield
   an open metric ball `Metric.ball θ₀ ρ` (`ρ > 0`) on which EVERY pointwise strict winner, EVERY
   strict decision cell on `K`, the ENTIRE finite simplicial Čech decision nerve
   `CechDecisionSimplex f θ K U c σ`, and every restricted boundary adjacency are identically
   constant (with explicit quantitative radius `ρ = η₀ / (2 L_θ)` under parameter Lipschitzness);
2. **Mandatory Zero-Margin RDT Bifurcation Hypersurface & Universal `≥ log 2` Cross-Entropy Barrier:**
   Defining the exact continuous top-1-minus-top-2 gap `topTwoMargin s hC = max_c (s c - max_{j ≠ c} s j)`
   and multi-class cross-entropy loss `ceLoss s y = log(∑_j exp(s j)) - s y`, we prove that
   `topTwoMargin s = 0` iff there is a genuine top-place tie, which forces `Real.log 2 ≤ ceLoss s y`
   for EVERY label `y : Fin C` simultaneously! Along ANY continuous training / tutoring trajectory
   `γ : [0, 1] → Θ` that flips a label, alters ANY Čech decision simplex, or changes ANY restricted
   boundary adjacency on `K`, IVT forces an exact critical `(t*, x*) ∈ [0, 1] × K` with
   `topTwoMargin (f (γ t*) x*) = 0` and `Real.log 2 ≤ ceLoss (f (γ t*) x*) y`;
3. **Implicit Max-Margin Robustness Bridge (`CertifiedCoverNerve` × `TrainingDynamicsAMGMDrift` × `ControlFlipLaw`):**
   Increasing normalized margin `η / (2 L)` strictly expands certified input safety balls and
   `CertifiedCoverNerve.coverStabilityRadius`, decays post-bifurcation cross-entropy exponentially
   as `ceLoss s y ≤ log(1 + (C - 1) exp(-η))`, and on bounded weights/features certifies
   `ControlFlipLaw.kappa ≤ 2 R_w R_x / η` and `η / (2 R_w R_x) ≤ flipRadius` via
   `TrainingDynamicsAMGMDrift.tied_lmhead_kappa_bound`.

Extent: pure `NO DATA` / `law` (arbitrary metric/topological spaces `Θ, X`, arbitrary compact sets
`K`, arbitrary class count `C ≥ 2`, arbitrary covers `U`, and symbolic constants `η₀, L_θ, R_w, R_x`;
zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Training.TrainingRDTBifurcationBarriers

set_option autoImplicit false

open scoped BigOperators
open Finset Metric Filter Topology
open AlgebraicInference.Foundations.MarginBallCore
open AlgebraicInference.Foundations.OverlapGraphAndSeparationWall
open AlgebraicInference.Foundations.DecisionNerveCore
open Relic.Foundations.DecisionTopologyBifurcationCore
open SequenceOptim.Training.TrainingDynamicsAMGMDrift
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AlgebraicInference.Foundations.ControlFlipLaw

/-! ## 1. Local Čech-Nerve Constancy on Positive-Margin Metric Parameter Basins -/

section LocalNerveConstancy

/-- Strict winner cell of class `c : Fin C` for parameterized scores `f : Θ → X → Fin C → ℝ`. -/
def strictWinnerSet {Θ X : Type*} {C : ℕ} (f : Θ → X → Fin C → ℝ) (θ : Θ) (c : Fin C) : Set X :=
  {x : X | ∀ j : Fin C, j ≠ c → f θ x j < f θ x c}

/-- Uniform positive margin `η` on a domain `K ⊆ X` at parameter `θ`: every `x ∈ K` has a class
`c` beating all rivals by at least `η`. -/
def HasUniformMarginOn {Θ X : Type*} {C : ℕ} (f : Θ → X → Fin C → ℝ) (θ : Θ) (K : Set X)
    (η : ℝ) : Prop :=
  ∀ x ∈ K, ∃ c : Fin C, ∀ j : Fin C, j ≠ c → η ≤ f θ x c - f θ x j

/-- Finite simplicial Čech decision nerve on `K` for cover `U : I → Set X`: simplex `σ : Finset I`
is realized in class `c` at parameter `θ` iff `K ∩ strictWinnerSet f θ c ∩ ⋂_{i ∈ σ} U i` is
nonempty. -/
def CechDecisionSimplex {Θ X I : Type*} {C : ℕ} (f : Θ → X → Fin C → ℝ) (θ : Θ) (K : Set X)
    (U : I → Set X) (c : Fin C) (σ : Finset I) : Prop :=
  (K ∩ strictWinnerSet f θ c ∩ ⋂ i ∈ σ, U i).Nonempty

/-- Restricted boundary adjacency nerve edge on `K` between classes `c₁` and `c₂` at parameter `θ`. -/
def RestrictedBoundaryAdj {Θ X : Type*} [TopologicalSpace X] {C : ℕ}
    (f : Θ → X → Fin C → ℝ) (θ : Θ) (K : Set X) (c₁ c₂ : Fin C) : Prop :=
  (closure (K ∩ strictWinnerSet f θ c₁) ∩ closure (K ∩ strictWinnerSet f θ c₂)).Nonempty

/-- Bridge to `CertifiedCoverNerve.IsStrictWinner`: `x ∈ strictWinnerSet f θ c` is definitionally
`IsStrictWinner (fun j y => f θ y j) c x`. -/
theorem mem_strictWinnerSet_iff_isStrictWinner {Θ X : Type*} {C : ℕ}
    (f : Θ → X → Fin C → ℝ) (θ : Θ) (c : Fin C) (x : X) :
    x ∈ strictWinnerSet f θ c ↔ IsStrictWinner (fun j y => f θ y j) c x :=
  Iff.rfl

/-- Strict winners are unique: a point cannot belong to two distinct strict winner cells. -/
theorem strictWinnerSet_unique {Θ X : Type*} {C : ℕ}
    {f : Θ → X → Fin C → ℝ} {θ : Θ} {c₁ c₂ : Fin C} {x : X}
    (h1 : x ∈ strictWinnerSet f θ c₁) (h2 : x ∈ strictWinnerSet f θ c₂) :
    c₁ = c₂ := by
  by_contra hne
  have hlt1 := h1 c₂ (Ne.symm hne)
  have hlt2 := h2 c₁ hne
  linarith

/-- Uniform score drift strictly below `η₀ / 2` preserves every strict winner, every restricted
strict cell, every finite Čech decision simplex, and every restricted boundary adjacency on `K`. -/
theorem nerve_constancy_of_uniform_score_drift {Θ X I : Type*} [TopologicalSpace X] {C : ℕ}
    (f : Θ → X → Fin C → ℝ) {K : Set X} {θ₀ θ : Θ} {η₀ : ℝ}
    (hη : 0 < η₀) (hm : HasUniformMarginOn f θ₀ K η₀)
    (hdrift : ∀ x ∈ K, ∀ c : Fin C, |f θ x c - f θ₀ x c| < η₀ / 2) :
    (∀ x ∈ K, ∀ c : Fin C, x ∈ strictWinnerSet f θ c ↔ x ∈ strictWinnerSet f θ₀ c) ∧
      (∀ c : Fin C, K ∩ strictWinnerSet f θ c = K ∩ strictWinnerSet f θ₀ c) ∧
      (∀ (U : I → Set X) (c : Fin C) (σ : Finset I),
        CechDecisionSimplex f θ K U c σ ↔ CechDecisionSimplex f θ₀ K U c σ) ∧
      (∀ c₁ c₂ : Fin C,
        RestrictedBoundaryAdj f θ K c₁ c₂ ↔ RestrictedBoundaryAdj f θ₀ K c₁ c₂) := by
  have hwin : ∀ x ∈ K, ∀ c : Fin C, x ∈ strictWinnerSet f θ c ↔ x ∈ strictWinnerSet f θ₀ c := by
    intro x hx c
    obtain ⟨c₀, hc₀⟩ := hm x hx
    have h0 : x ∈ strictWinnerSet f θ₀ c₀ := fun j hj => by linarith [hc₀ j hj]
    have h1 : x ∈ strictWinnerSet f θ c₀ := by
      intro j hj
      have hgap := hc₀ j hj
      have hd_c := abs_lt.mp (hdrift x hx c₀)
      have hd_j := abs_lt.mp (hdrift x hx j)
      linarith
    constructor
    · intro hc
      have heq : c = c₀ := strictWinnerSet_unique hc h1
      rwa [heq]
    · intro hc
      have heq : c = c₀ := strictWinnerSet_unique hc h0
      rwa [heq]
  have hcells : ∀ c : Fin C, K ∩ strictWinnerSet f θ c = K ∩ strictWinnerSet f θ₀ c := by
    intro c
    ext x
    simp only [Set.mem_inter_iff]
    exact and_congr_right (fun hx => hwin x hx c)
  refine ⟨hwin, hcells, ?_, ?_⟩
  · intro U c σ
    unfold CechDecisionSimplex
    rw [hcells c]
  · intro c₁ c₂
    unfold RestrictedBoundaryAdj
    rw [hcells c₁, hcells c₂]

/-- Tube-lemma uniform score continuity on a compact domain `K`: for any jointly continuous
`f : Θ → X → Fin C → ℝ`, parameter `θ₀`, and `ε > 0`, there is an open metric ball `ball θ₀ ρ`
(`ρ > 0`) on which `|f θ x c - f θ₀ x c| < ε` uniformly across all `x ∈ K` and `c : Fin C`. -/
theorem exists_ball_uniform_score_drift_on_compact {Θ X : Type*}
    [PseudoMetricSpace Θ] [TopologicalSpace X] {C : ℕ}
    (f : Θ → X → Fin C → ℝ)
    (hf : ∀ c : Fin C, Continuous (fun p : Θ × X => f p.1 p.2 c))
    {K : Set X} (hK : IsCompact K) (θ₀ : Θ) {ε : ℝ} (hε : 0 < ε) :
    ∃ ρ : ℝ, 0 < ρ ∧
      ∀ θ ∈ Metric.ball θ₀ ρ, ∀ x ∈ K, ∀ c : Fin C, |f θ x c - f θ₀ x c| < ε := by
  by_cases hC0 : C = 0
  · subst hC0
    exact ⟨1, zero_lt_one, fun _ _ _ _ c => Fin.elim0 c⟩
  have hC_pos : 0 < C := Nat.pos_of_ne_zero hC0
  have hC_ne : (Finset.univ : Finset (Fin C)).Nonempty :=
    Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hC_pos)
  have hpt : ∀ x : X, ∃ r : ℝ, ∃ V : Set X,
      0 < r ∧ IsOpen V ∧ x ∈ V ∧
        ∀ θ ∈ Metric.ball θ₀ r, ∀ y ∈ V, ∀ c : Fin C, |f θ y c - f θ₀ x c| < ε / 2 := by
    intro x
    have hper : ∀ c : Fin C, ∃ r : ℝ, ∃ V : Set X,
        0 < r ∧ IsOpen V ∧ x ∈ V ∧
          ∀ θ ∈ Metric.ball θ₀ r, ∀ y ∈ V, |f θ y c - f θ₀ x c| < ε / 2 := by
      intro c
      have hcont : ContinuousAt (fun p : Θ × X => f p.1 p.2 c) (θ₀, x) := (hf c).continuousAt
      have hmem : (fun p : Θ × X => f p.1 p.2 c) ⁻¹' Metric.ball (f θ₀ x c) (ε / 2) ∈
          nhds (θ₀, x) :=
        hcont.preimage_mem_nhds (Metric.ball_mem_nhds _ (half_pos hε))
      rw [nhds_prod_eq] at hmem
      have hbasis := (Metric.nhds_basis_ball (x := θ₀)).prod (nhds_basis_opens x)
      rcases hbasis.mem_iff.mp hmem with ⟨⟨r, V⟩, ⟨hr, hxV, hVopen⟩, hsub⟩
      refine ⟨r, V, hr, hVopen, hxV, fun θ hθ y hy => ?_⟩
      have hpair : (θ, y) ∈ Metric.ball θ₀ r ×ˢ V := ⟨hθ, hy⟩
      have hball := hsub hpair
      simpa [Set.mem_preimage, Metric.mem_ball, Real.dist_eq] using hball
    choose rc Vc hrc hVopen hxV hbound using hper
    let r : ℝ := Finset.univ.inf' hC_ne rc
    let V : Set X := ⋂ c : Fin C, Vc c
    have hr_pos : 0 < r := (Finset.lt_inf'_iff hC_ne).mpr (fun c _ => hrc c)
    have hV_open : IsOpen V := isOpen_iInter_of_finite hVopen
    have hx_mem : x ∈ V := Set.mem_iInter.mpr hxV
    refine ⟨r, V, hr_pos, hV_open, hx_mem, fun θ hθ y hy c => ?_⟩
    have hθc : θ ∈ Metric.ball θ₀ (rc c) :=
      Metric.ball_subset_ball (Finset.inf'_le rc (Finset.mem_univ c)) hθ
    have hyc : y ∈ Vc c := Set.mem_iInter.mp hy c
    exact hbound c θ hθc y hyc
  choose r V hr_pos hV_open hx_mem hbound using hpt
  have hcov : K ⊆ ⋃ x : X, V x := fun x _ => Set.mem_iUnion.mpr ⟨x, hx_mem x⟩
  rcases hK.elim_finite_subcover V hV_open hcov with ⟨s, hs⟩
  by_cases hs_empty : s = ∅
  · subst hs_empty
    refine ⟨1, zero_lt_one, fun _ _ y hy _ => ?_⟩
    have hmem := hs hy
    simp at hmem
  have hs_ne : s.Nonempty := Finset.nonempty_iff_ne_empty.mpr hs_empty
  let ρ : ℝ := s.inf' hs_ne r
  have hρ_pos : 0 < ρ := (Finset.lt_inf'_iff hs_ne).mpr (fun x _ => hr_pos x)
  refine ⟨ρ, hρ_pos, fun θ hθ y hy c => ?_⟩
  rcases Set.mem_iUnion₂.mp (hs hy) with ⟨x, hxs, hyV⟩
  have hρ_le : ρ ≤ r x := Finset.inf'_le r hxs
  have hθx : θ ∈ Metric.ball θ₀ (r x) := Metric.ball_subset_ball hρ_le hθ
  have hθ0x : θ₀ ∈ Metric.ball θ₀ (r x) := Metric.mem_ball_self (hr_pos x)
  have h1 := hbound x θ hθx y hyV c
  have h2 := hbound x θ₀ hθ0x y hyV c
  have htri : |f θ y c - f θ₀ y c| ≤ |f θ y c - f θ₀ x c| + |f θ₀ y c - f θ₀ x c| := by
    have heq : f θ y c - f θ₀ y c = (f θ y c - f θ₀ x c) + -(f θ₀ y c - f θ₀ x c) := by ring
    rw [heq]
    calc |(f θ y c - f θ₀ x c) + -(f θ₀ y c - f θ₀ x c)|
        ≤ |f θ y c - f θ₀ x c| + |-(f θ₀ y c - f θ₀ x c)| := abs_add_le _ _
      _ = |f θ y c - f θ₀ x c| + |f θ₀ y c - f θ₀ x c| := by rw [abs_neg]
  linarith

/-- **MAIN THEOREM 1 — Local Čech-Nerve Constancy on Positive-Margin Parameter Basins:**
For jointly continuous scores `f : Θ → X → Fin C → ℝ` on compact `K`, any parameter `θ₀` with
uniform positive margin `η₀ > 0` lies inside an open metric ball `ball θ₀ ρ` (`ρ > 0`) on which
every strict decision cell on `K` and the entire finite simplicial Čech decision nerve are
identically constant! -/
theorem local_nerve_constancy_on_positive_margin_basin {Θ X I : Type*}
    [PseudoMetricSpace Θ] [TopologicalSpace X] {C : ℕ}
    (f : Θ → X → Fin C → ℝ)
    (hf : ∀ c : Fin C, Continuous (fun p : Θ × X => f p.1 p.2 c))
    {K : Set X} (hK : IsCompact K) (θ₀ : Θ) {η₀ : ℝ}
    (hη : 0 < η₀) (hm : HasUniformMarginOn f θ₀ K η₀) :
    ∃ ρ : ℝ, 0 < ρ ∧
      ∀ θ ∈ Metric.ball θ₀ ρ,
        (∀ c : Fin C, K ∩ strictWinnerSet f θ c = K ∩ strictWinnerSet f θ₀ c) ∧
        (∀ (U : I → Set X) (c : Fin C) (σ : Finset I),
          CechDecisionSimplex f θ K U c σ ↔ CechDecisionSimplex f θ₀ K U c σ) := by
  obtain ⟨ρ, hρ_pos, hdrift⟩ :=
    exists_ball_uniform_score_drift_on_compact f hf hK θ₀ (half_pos hη)
  refine ⟨ρ, hρ_pos, fun θ hθ => ?_⟩
  have hconst := nerve_constancy_of_uniform_score_drift (I := I) f hη hm (hdrift θ hθ)
  exact ⟨hconst.2.1, hconst.2.2.1⟩

/-- **Quantitative Lipschitz Parameter-Basin Nerve Constancy (`ρ = η₀ / (2 L_θ)`):**
When `f` is `L_θ`-Lipschitz in `θ` uniformly on `K` (`0 < L_θ`), every `θ` in the explicit open
ball `Metric.ball θ₀ (η₀ / (2 L_θ))` preserves all strict cells and the entire finite Čech
decision nerve identically (without requiring compactness of `K`). -/
theorem lipschitz_parameter_basin_nerve_constancy {Θ X I : Type*}
    [PseudoMetricSpace Θ] {C : ℕ}
    (f : Θ → X → Fin C → ℝ) {K : Set X} (θ₀ : Θ) {η₀ L_θ : ℝ}
    (hη : 0 < η₀) (hL : 0 < L_θ) (hm : HasUniformMarginOn f θ₀ K η₀)
    (hLip : ∀ θ : Θ, ∀ x ∈ K, ∀ c : Fin C, |f θ x c - f θ₀ x c| ≤ L_θ * dist θ θ₀) :
    ∀ θ ∈ Metric.ball θ₀ (η₀ / (2 * L_θ)),
      (∀ c : Fin C, K ∩ strictWinnerSet f θ c = K ∩ strictWinnerSet f θ₀ c) ∧
      (∀ (U : I → Set X) (c : Fin C) (σ : Finset I),
        CechDecisionSimplex f θ K U c σ ↔ CechDecisionSimplex f θ₀ K U c σ) := by
  intro θ hθ
  rw [Metric.mem_ball] at hθ
  have hdrift : ∀ x ∈ K, ∀ c : Fin C, |f θ x c - f θ₀ x c| < η₀ / 2 := by
    intro x hx c
    have h1 := hLip θ x hx c
    have h2 : L_θ * dist θ θ₀ < L_θ * (η₀ / (2 * L_θ)) := mul_lt_mul_of_pos_left hθ hL
    have h3 : L_θ * (η₀ / (2 * L_θ)) = η₀ / 2 := by
      field_simp [hL.ne']
    linarith
  letI : TopologicalSpace X := ⊥
  have hconst := nerve_constancy_of_uniform_score_drift (I := I) f hη hm hdrift
  exact ⟨hconst.2.1, hconst.2.2.1⟩

end LocalNerveConstancy

/-! ## 2. Mandatory Zero-Margin RDT Bifurcation Hypersurface & Cross-Entropy Grokking Barrier -/

section BifurcationGrokkingBarrier

private theorem fin_univ_nonempty_of_two_le {C : ℕ} (hC : 2 ≤ C) :
    (Finset.univ : Finset (Fin C)).Nonempty :=
  Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega))

private theorem fin_erase_nonempty_of_two_le {C : ℕ} (hC : 2 ≤ C) (c : Fin C) :
    (Finset.univ.erase c : Finset (Fin C)).Nonempty := by
  rw [← Finset.card_pos, Finset.card_erase_of_mem (Finset.mem_univ c),
    Finset.card_univ, Fintype.card_fin]
  omega

/-- Signed margin of class `c` against its strongest rival: `s c - max_{j ≠ c} s j`. -/
noncomputable def classSignedMargin {C : ℕ} (s : Fin C → ℝ) (c : Fin C) (hC : 2 ≤ C) : ℝ :=
  s c - (Finset.univ.erase c).sup' (fin_erase_nonempty_of_two_le hC c) s

/-- Exact top-1 minus top-2 score margin `max_c (s c - max_{j ≠ c} s j)`: always nonnegative,
strictly positive iff a unique strict winner exists, and `0` iff there is a top-place tie. -/
noncomputable def topTwoMargin {C : ℕ} (s : Fin C → ℝ) (hC : 2 ≤ C) : ℝ :=
  Finset.univ.sup' (fin_univ_nonempty_of_two_le hC) (fun c => classSignedMargin s c hC)

/-- Multi-class cross-entropy (log-sum-exp minus target logit) loss for score vector `s` and
target class `y`. -/
noncomputable def ceLoss {C : ℕ} (s : Fin C → ℝ) (y : Fin C) : ℝ :=
  Real.log (∑ j : Fin C, Real.exp (s j)) - s y

/-- Binary cross-entropy loss `log(1 + exp(-m))` at signed margin `m`. -/
noncomputable def bceLoss (m : ℝ) : ℝ :=
  Real.log (1 + Real.exp (-m))

theorem bceLoss_zero : bceLoss 0 = Real.log 2 := by
  unfold bceLoss
  norm_num

theorem bceLoss_ge_log_two_of_nonpos {m : ℝ} (hm : m ≤ 0) : Real.log 2 ≤ bceLoss m := by
  unfold bceLoss
  have h1 : (1 : ℝ) ≤ Real.exp (-m) := Real.one_le_exp (by linarith)
  exact Real.log_le_log (by norm_num) (by linarith)

/-- `topTwoMargin s hC` is always nonnegative. -/
theorem topTwoMargin_nonneg {C : ℕ} (hC : 2 ≤ C) (s : Fin C → ℝ) :
    0 ≤ topTwoMargin s hC := by
  obtain ⟨c_max, _, hc_max⟩ :=
    Finset.exists_max_image Finset.univ s (fin_univ_nonempty_of_two_le hC)
  have hsup_le :
      (Finset.univ.erase c_max).sup' (fin_erase_nonempty_of_two_le hC c_max) s ≤ s c_max :=
    Finset.sup'_le _ _ (fun j _ => hc_max j (Finset.mem_univ j))
  have hcm_nn : 0 ≤ classSignedMargin s c_max hC := by
    unfold classSignedMargin
    linarith
  exact le_trans hcm_nn
    (Finset.le_sup' (fun c => classSignedMargin s c hC) (Finset.mem_univ c_max))

/-- `classSignedMargin s c hC > 0` iff `c` strictly beats every rival `j ≠ c`. -/
theorem classSignedMargin_pos_iff {C : ℕ} (hC : 2 ≤ C) (s : Fin C → ℝ) (c : Fin C) :
    0 < classSignedMargin s c hC ↔ ∀ j : Fin C, j ≠ c → s j < s c := by
  unfold classSignedMargin
  rw [sub_pos, Finset.sup'_lt_iff]
  constructor
  · intro h j hj
    exact h j (Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩)
  · intro h j hj
    exact h j (Finset.mem_erase.mp hj).1

/-- Exact characterization of a top-place tie: `topTwoMargin s hC = 0` iff two distinct classes
both attain the global maximum score. -/
theorem topTwoMargin_eq_zero_iff_top_tie {C : ℕ} (hC : 2 ≤ C) (s : Fin C → ℝ) :
    topTwoMargin s hC = 0 ↔
      ∃ c₁ c₂ : Fin C, c₁ ≠ c₂ ∧ (∀ j : Fin C, s j ≤ s c₁) ∧ s c₁ = s c₂ := by
  constructor
  · intro hzero
    obtain ⟨c₁, _, hc₁_max⟩ :=
      Finset.exists_max_image Finset.univ s (fin_univ_nonempty_of_two_le hC)
    have hcm_le : classSignedMargin s c₁ hC ≤ 0 := by
      rw [← hzero]
      exact Finset.le_sup' (fun c => classSignedMargin s c hC) (Finset.mem_univ c₁)
    have hsup_le :
        (Finset.univ.erase c₁).sup' (fin_erase_nonempty_of_two_le hC c₁) s ≤ s c₁ :=
      Finset.sup'_le _ _ (fun j _ => hc₁_max j (Finset.mem_univ j))
    have hsup_eq :
        (Finset.univ.erase c₁).sup' (fin_erase_nonempty_of_two_le hC c₁) s = s c₁ := by
      unfold classSignedMargin at hcm_le
      linarith
    obtain ⟨c₂, hc₂_mem, hc₂_eq⟩ :=
      Finset.exists_mem_eq_sup' (fin_erase_nonempty_of_two_le hC c₁) s
    have hne : c₁ ≠ c₂ := (Finset.mem_erase.mp hc₂_mem).1.symm
    exact ⟨c₁, c₂, hne, fun j => hc₁_max j (Finset.mem_univ j), by linarith⟩
  · rintro ⟨c₁, c₂, hne, hmax, heq⟩
    apply le_antisymm _ (topTwoMargin_nonneg hC s)
    unfold topTwoMargin
    rw [Finset.sup'_le_iff]
    intro c _
    unfold classSignedMargin
    by_cases hc : c = c₁
    · subst hc
      have hge : s c₂ ≤ (Finset.univ.erase c).sup' (fin_erase_nonempty_of_two_le hC c) s :=
        Finset.le_sup' s (Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ c₂⟩)
      linarith
    · have hge : s c₁ ≤ (Finset.univ.erase c).sup' (fin_erase_nonempty_of_two_le hC c) s :=
        Finset.le_sup' s (Finset.mem_erase.mpr ⟨Ne.symm hc, Finset.mem_univ c₁⟩)
      have hle := hmax c
      linarith

/-- If a class `c₀` satisfies `classSignedMargin s c₀ hC = 0`, then `c₀` is tied for first place
and hence `topTwoMargin s hC = 0`. -/
theorem topTwoMargin_eq_zero_of_classSignedMargin_eq_zero {C : ℕ} (hC : 2 ≤ C)
    (s : Fin C → ℝ) {c₀ : Fin C} (hzero : classSignedMargin s c₀ hC = 0) :
    topTwoMargin s hC = 0 := by
  rw [topTwoMargin_eq_zero_iff_top_tie hC s]
  have hsup_eq :
      (Finset.univ.erase c₀).sup' (fin_erase_nonempty_of_two_le hC c₀) s = s c₀ := by
    unfold classSignedMargin at hzero
    linarith
  obtain ⟨c₂, hc₂_mem, hc₂_eq⟩ :=
    Finset.exists_mem_eq_sup' (fin_erase_nonempty_of_two_le hC c₀) s
  have hne : c₀ ≠ c₂ := (Finset.mem_erase.mp hc₂_mem).1.symm
  refine ⟨c₀, c₂, hne, fun j => ?_, by linarith⟩
  by_cases hj : j = c₀
  · rw [hj]
  · have hle : s j ≤ (Finset.univ.erase c₀).sup' (fin_erase_nonempty_of_two_le hC c₀) s :=
      Finset.le_sup' s (Finset.mem_erase.mpr ⟨hj, Finset.mem_univ j⟩)
    linarith

/-- **Universal `≥ log 2` Cross-Entropy Barrier at Any Top-Place Tie:**
Whenever `topTwoMargin s hC = 0`, EVERY target label `y : Fin C` incurs at least `Real.log 2`
cross-entropy loss! -/
theorem ceLoss_ge_log_two_of_topTwoMargin_eq_zero {C : ℕ} (hC : 2 ≤ C) (s : Fin C → ℝ)
    (hzero : topTwoMargin s hC = 0) (y : Fin C) :
    Real.log 2 ≤ ceLoss s y := by
  obtain ⟨c₁, c₂, hne, hmax, heq⟩ := (topTwoMargin_eq_zero_iff_top_tie hC s).mp hzero
  have hsum_ge : 2 * Real.exp (s y) ≤ ∑ j : Fin C, Real.exp (s j) := by
    have hpair : Real.exp (s c₁) + Real.exp (s c₂) ≤ ∑ j : Fin C, Real.exp (s j) := by
      have hsub : ({c₁, c₂} : Finset (Fin C)) ⊆ Finset.univ := Finset.subset_univ _
      have hle := Finset.sum_le_sum_of_subset_of_nonneg hsub
        (fun j _ _ => (Real.exp_pos (s j)).le)
      rwa [Finset.sum_pair hne] at hle
    have hexp_ge : Real.exp (s y) ≤ Real.exp (s c₁) := Real.exp_le_exp.mpr (hmax y)
    rw [← heq] at hpair
    linarith
  have hpos_lhs : 0 < 2 * Real.exp (s y) := mul_pos two_pos (Real.exp_pos (s y))
  have hlog_le := Real.log_le_log hpos_lhs hsum_ge
  rw [Real.log_mul (by norm_num) (Real.exp_pos (s y)).ne', Real.log_exp] at hlog_le
  unfold ceLoss
  linarith

private theorem continuousOn_finset_sup' {ι : Type*} [DecidableEq ι] {s : Finset ι}
    (hs : s.Nonempty) {g : ι → ℝ → ℝ} {S : Set ℝ}
    (hg : ∀ i ∈ s, ContinuousOn (g i) S) :
    ContinuousOn (fun t => s.sup' hs (fun i => g i t)) S := by
  induction s using Finset.induction_on with
  | empty => exact (Finset.not_nonempty_empty hs).elim
  | @insert a u ha ih =>
    by_cases hu : u.Nonempty
    · have heq : (fun t => (insert a u).sup' hs (fun i => g i t)) =
          (fun t => max (g a t) (u.sup' hu (fun i => g i t))) := by
        funext t
        exact Finset.sup'_insert hu (fun i => g i t)
      rw [heq]
      exact ContinuousOn.sup (hg a (Finset.mem_insert_self a u))
        (ih hu (fun i hi => hg i (Finset.mem_insert_of_mem hi)))
    · have hu_empty : u = ∅ := Finset.not_nonempty_iff_eq_empty.mp hu
      subst hu_empty
      have heq : (fun t => (insert a (∅ : Finset ι)).sup' hs (fun i => g i t)) = g a := by
        funext t
        exact Finset.sup'_singleton (b := a) (f := fun i => g i t)
      rw [heq]
      exact hg a (Finset.mem_insert_self a ∅)

/-- **MAIN THEOREM 2A — Pointwise Label-Flip Zero-Margin & `≥ log 2` Grokking Barrier:**
Along ANY continuous trajectory `γ : [0, 1] → Θ`, if `x` flips strict winner from `c₀` at `t = 0`
to `c₁ ≠ c₀` at `t = 1`, there exists an exact critical time `t* ∈ [0, 1]` where
`topTwoMargin (f (γ t*) x) = 0` AND `Real.log 2 ≤ ceLoss (f (γ t*) x) y` for every label `y`. -/
theorem continuous_path_label_flip_hits_zero_margin_and_ce_barrier {Θ X : Type*}
    {C : ℕ} (hC : 2 ≤ C) (f : Θ → X → Fin C → ℝ) (γ : ℝ → Θ) (x : X)
    (hcont : ∀ c : Fin C, ContinuousOn (fun t => f (γ t) x c) (Set.Icc 0 1))
    {c₀ c₁ : Fin C} (hne : c₀ ≠ c₁)
    (h0 : x ∈ strictWinnerSet f (γ 0) c₀) (h1 : x ∈ strictWinnerSet f (γ 1) c₁) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1,
      topTwoMargin (f (γ t) x) hC = 0 ∧
      ∀ y : Fin C, Real.log 2 ≤ ceLoss (f (γ t) x) y := by
  let g : ℝ → ℝ := fun t => classSignedMargin (f (γ t) x) c₀ hC
  have hg_cont : ContinuousOn g (Set.Icc 0 1) := by
    unfold g classSignedMargin
    exact (hcont c₀).sub
      (continuousOn_finset_sup' (fin_erase_nonempty_of_two_le hC c₀) (fun j _ => hcont j))
  have hg0_pos : 0 < g 0 := (classSignedMargin_pos_iff hC (f (γ 0) x) c₀).mpr h0
  have hg1_neg : g 1 < 0 := by
    unfold g classSignedMargin
    have hlt : f (γ 1) x c₀ < f (γ 1) x c₁ := h1 c₀ hne
    have hle : f (γ 1) x c₁ ≤
        (Finset.univ.erase c₀).sup' (fin_erase_nonempty_of_two_le hC c₀) (f (γ 1) x) :=
      Finset.le_sup' (f (γ 1) x) (Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ c₁⟩)
    linarith
  have hmem0 : (0 : ℝ) ∈ Set.Icc (g 1) (g 0) := ⟨hg1_neg.le, hg0_pos.le⟩
  obtain ⟨t, ht, hgt⟩ := intermediate_value_Icc' (by norm_num : (0 : ℝ) ≤ 1) hg_cont hmem0
  have htop0 : topTwoMargin (f (γ t) x) hC = 0 :=
    topTwoMargin_eq_zero_of_classSignedMargin_eq_zero hC (f (γ t) x) hgt
  exact ⟨t, ht, htop0, fun y => ceLoss_ge_log_two_of_topTwoMargin_eq_zero hC (f (γ t) x) htop0 y⟩

/-- **MAIN THEOREM 2B — Mandatory Čech-Nerve Bifurcation Hypersurface & Grokking Barrier:**
Along ANY continuous training/tutoring trajectory `γ : [0, 1] → Θ` between nondegenerate endpoints
on `K`, if ANY finite Čech decision simplex `CechDecisionSimplex f (γ t) K U c σ` changes between
`t = 0` and `t = 1`, then there exists `(t*, x*) ∈ [0, 1] × K` with exact zero margin
`topTwoMargin (f (γ t*) x*) = 0` and `Real.log 2 ≤ ceLoss (f (γ t*) x*) y` for all `y`. -/
theorem mandatory_cech_nerve_bifurcation_barrier {Θ X I : Type*}
    {C : ℕ} (hC : 2 ≤ C) (f : Θ → X → Fin C → ℝ) (γ : ℝ → Θ) (K : Set X) (U : I → Set X)
    (hcont : ∀ x ∈ K, ∀ c : Fin C, ContinuousOn (fun t => f (γ t) x c) (Set.Icc 0 1))
    (h0_all : ∀ x ∈ K, ∃ c : Fin C, x ∈ strictWinnerSet f (γ 0) c)
    (h1_all : ∀ x ∈ K, ∃ c : Fin C, x ∈ strictWinnerSet f (γ 1) c)
    (hdiff : ∃ (c : Fin C) (σ : Finset I),
      ¬ (CechDecisionSimplex f (γ 0) K U c σ ↔ CechDecisionSimplex f (γ 1) K U c σ)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ x ∈ K,
      topTwoMargin (f (γ t) x) hC = 0 ∧
      ∀ y : Fin C, Real.log 2 ≤ ceLoss (f (γ t) x) y := by
  obtain ⟨c, σ, hnotiff⟩ := hdiff
  have hcell_ne : K ∩ strictWinnerSet f (γ 0) c ≠ K ∩ strictWinnerSet f (γ 1) c := by
    intro heq
    apply hnotiff
    unfold CechDecisionSimplex
    rw [heq]
  have hex_flip : ∃ x ∈ K, ∃ c₀ c₁ : Fin C,
      c₀ ≠ c₁ ∧ x ∈ strictWinnerSet f (γ 0) c₀ ∧ x ∈ strictWinnerSet f (γ 1) c₁ := by
    by_contra hnone
    push Not at hnone
    apply hcell_ne
    ext x
    simp only [Set.mem_inter_iff]
    refine and_congr_right (fun hx => ?_)
    obtain ⟨c₀, hc₀⟩ := h0_all x hx
    obtain ⟨c₁, hc₁⟩ := h1_all x hx
    have heq01 : c₀ = c₁ := by
      by_contra hne
      exact hnone x hx c₀ c₁ hne hc₀ hc₁
    subst heq01
    constructor
    · intro h0; rwa [strictWinnerSet_unique h0 hc₀]
    · intro h1; rwa [strictWinnerSet_unique h1 hc₁]
  obtain ⟨x, hx, c₀, c₁, hne, h0, h1⟩ := hex_flip
  obtain ⟨t, ht, htop0, hce⟩ :=
    continuous_path_label_flip_hits_zero_margin_and_ce_barrier hC f γ x (hcont x hx) hne h0 h1
  exact ⟨t, ht, x, hx, htop0, hce⟩

/-- **Mandatory Boundary-Adjacency Bifurcation Hypersurface & Grokking Barrier:**
Same exact zero-margin + `≥ log 2` cross-entropy barrier whenever ANY restricted boundary
adjacency `RestrictedBoundaryAdj f (γ t) K c₁ c₂` changes along `γ : [0, 1] → Θ`. -/
theorem mandatory_boundary_adj_bifurcation_barrier {Θ X : Type*} [TopologicalSpace X]
    {C : ℕ} (hC : 2 ≤ C) (f : Θ → X → Fin C → ℝ) (γ : ℝ → Θ) (K : Set X)
    (hcont : ∀ x ∈ K, ∀ c : Fin C, ContinuousOn (fun t => f (γ t) x c) (Set.Icc 0 1))
    (h0_all : ∀ x ∈ K, ∃ c : Fin C, x ∈ strictWinnerSet f (γ 0) c)
    (h1_all : ∀ x ∈ K, ∃ c : Fin C, x ∈ strictWinnerSet f (γ 1) c)
    (hdiff : ∃ c₁ c₂ : Fin C,
      ¬ (RestrictedBoundaryAdj f (γ 0) K c₁ c₂ ↔ RestrictedBoundaryAdj f (γ 1) K c₁ c₂)) :
    ∃ t ∈ Set.Icc (0 : ℝ) 1, ∃ x ∈ K,
      topTwoMargin (f (γ t) x) hC = 0 ∧
      ∀ y : Fin C, Real.log 2 ≤ ceLoss (f (γ t) x) y := by
  obtain ⟨c₁, c₂, hnotiff⟩ := hdiff
  have hex_cell_ne : ∃ c : Fin C, K ∩ strictWinnerSet f (γ 0) c ≠ K ∩ strictWinnerSet f (γ 1) c := by
    by_contra hall
    push Not at hall
    apply hnotiff
    unfold RestrictedBoundaryAdj
    rw [hall c₁, hall c₂]
  obtain ⟨c, hcell_ne⟩ := hex_cell_ne
  have hex_flip : ∃ x ∈ K, ∃ a b : Fin C,
      a ≠ b ∧ x ∈ strictWinnerSet f (γ 0) a ∧ x ∈ strictWinnerSet f (γ 1) b := by
    by_contra hnone
    push Not at hnone
    apply hcell_ne
    ext x
    simp only [Set.mem_inter_iff]
    refine and_congr_right (fun hx => ?_)
    obtain ⟨a, ha⟩ := h0_all x hx
    obtain ⟨b, hb⟩ := h1_all x hx
    have heq : a = b := by
      by_contra hne
      exact hnone x hx a b hne ha hb
    subst heq
    constructor
    · intro h0; rwa [strictWinnerSet_unique h0 ha]
    · intro h1; rwa [strictWinnerSet_unique h1 hb]
  obtain ⟨x, hx, a, b, hne, h0, h1⟩ := hex_flip
  obtain ⟨t, ht, htop0, hce⟩ :=
    continuous_path_label_flip_hits_zero_margin_and_ce_barrier hC f γ x (hcont x hx) hne h0 h1
  exact ⟨t, ht, x, hx, htop0, hce⟩

end BifurcationGrokkingBarrier

/-! ## 3. Implicit Max-Margin Robustness Bridge (`CertifiedCoverNerve` × `TrainingDynamicsAMGMDrift` × `ControlFlipLaw`) -/

section ImplicitMaxMarginBridge

/-- **Certified Safety-Ball Expansion Under Normalized Max-Margin (`CertifiedCoverNerve` Bridge):**
For `L`-Lipschitz multi-class scores (`0 < L`) with `winnerMargin s c hy x₀ = η > 0`, the entire
open ball `Metric.ball x₀ (η / (2 L))` stays strictly inside `{x | IsStrictWinner s c x}`, so
strictly larger normalized margin `η / L` strictly expands the certified safety ball! -/
theorem max_margin_open_ball_strictWinner {E : Type*} [NormedAddCommGroup E]
    {C : ℕ} (s : Fin C → E → ℝ) (c : Fin C) (hy : (Finset.univ.erase c).Nonempty)
    {L : ℝ} (hL : 0 < L)
    (hLip : ∀ j : Fin C, ∀ x y : E, |s j x - s j y| ≤ L * ‖x - y‖)
    (x₀ : E) :
    Metric.ball x₀ (winnerMargin s c hy x₀ / (2 * L)) ⊆ {x : E | IsStrictWinner s c x} := by
  intro x hx
  rw [Metric.mem_ball, dist_eq_norm] at hx
  have hlip_m := multiclass_winnerMargin_lipschitz s c hy hLip
  have hdev := hlip_m x x₀
  have h2L_pos : 0 < 2 * L := mul_pos two_pos hL
  have hmul : 2 * L * ‖x - x₀‖ < winnerMargin s c hy x₀ := (lt_div_iff₀' h2L_pos).mp hx
  have hpos : 0 < winnerMargin s c hy x := by
    have hlo := (abs_le.mp hdev).1
    linarith
  exact (multiclass_winnerMargin_pos_iff s c hy x).mp hpos

/-- Monotone expansion of `CertifiedCoverNerve.coverStabilityRadius` under uniform margin gain:
adding `Δ > 0` to every ball-center margin strictly increases `coverStabilityRadius` by `Δ`! -/
theorem coverStabilityRadius_strict_mono_of_margin_gain {E Y I : Type*} [NormedAddCommGroup E]
    (M₁ M₂ : I → E → ℝ) (L : ℝ) (C : BallCover E Y I) (S : Finset I) (hS : S.Nonempty)
    {Δ : ℝ} (hΔ : 0 < Δ)
    (hgain : ∀ i ∈ S, M₁ i (C.center i) + Δ ≤ M₂ i (C.center i)) :
    coverStabilityRadius M₁ L C S hS + Δ ≤ coverStabilityRadius M₂ L C S hS ∧
      coverStabilityRadius M₁ L C S hS < coverStabilityRadius M₂ L C S hS := by
  have hle : coverStabilityRadius M₁ L C S hS + Δ ≤ coverStabilityRadius M₂ L C S hS := by
    change coverStabilityRadius M₁ L C S hS + Δ ≤ S.inf' hS (ballSlack M₂ L C)
    rw [Finset.le_inf'_iff]
    intro i hi
    have h1 : coverStabilityRadius M₁ L C S hS ≤ ballSlack M₁ L C i :=
      coverStabilityRadius_le_ballSlack M₁ L C S hS hi
    unfold ballSlack at h1 ⊢
    linarith [hgain i hi]
  exact ⟨hle, by linarith⟩

/-- **MAIN THEOREM 3 — Implicit Max-Margin Bounds Worst-Case Cancellation Fragility `κ` & Expands
`ControlFlipLaw.flipRadius` (`TrainingDynamicsAMGMDrift` × `ControlFlipLaw` Bridge):**
On bounded weights `‖W_c‖₂ ≤ R_w` and features `‖x‖₂ ≤ R_x`, every positive contrast margin
`η ≤ fanMargin` certifies:
- `kappa ≤ (2 * R_w * R_x) / η` (shrinking strictly as normalized margin `η / (R_w R_x)` grows),
- `η / (2 * R_w * R_x) ≤ flipRadius` (expanding strictly with normalized margin)! -/
theorem max_margin_bounds_cancellation_and_flipRadius {n C : ℕ}
    (W : Fin C → (Fin n → ℝ)) (x : Fin n → ℝ) {R_w R_x η : ℝ}
    (hRw : 0 ≤ R_w) (hRx : 0 ≤ R_x) (hη : 0 < η)
    (hW : ∀ c : Fin C, ∑ i : Fin n, (W c i) ^ 2 ≤ R_w ^ 2)
    (hx : ∑ i : Fin n, (x i) ^ 2 ≤ R_x ^ 2)
    (a b : Fin C)
    (hm : η ≤ fanMargin Finset.univ (fun i => (W a i - W b i) * x i)) :
    kappa Finset.univ (fun i => (W a i - W b i) * x i) ≤ (2 * R_w * R_x) / η ∧
      η / (2 * R_w * R_x) ≤ flipRadius Finset.univ (fun i => (W a i - W b i) * x i) := by
  have hM : 0 < fanMargin Finset.univ (fun i => (W a i - W b i) * x i) := lt_of_lt_of_le hη hm
  have hk_bd := (tied_lmhead_kappa_bound W x hRw hRx hW hx a b hM).2
  have hr_bd := tied_lmhead_flipRadius_floor W x hRw hRx hW hx a b hM
  have hnum_nn : 0 ≤ 2 * R_w * R_x := by positivity
  have hk_mono :
      (2 * R_w * R_x) / fanMargin Finset.univ (fun i => (W a i - W b i) * x i) ≤
        (2 * R_w * R_x) / η :=
    div_le_div_of_nonneg_left hnum_nn hη hm
  have hr_mono :
      η / (2 * R_w * R_x) ≤
        fanMargin Finset.univ (fun i => (W a i - W b i) * x i) / (2 * R_w * R_x) :=
    div_le_div_of_nonneg_right hm hnum_nn
  exact ⟨le_trans hk_bd hk_mono, le_trans hr_mono hr_bd⟩

/-- Unit-bounded specialization (`R_w = 1, R_x = 1`): `kappa ≤ 2 / η` and `η / 2 ≤ flipRadius`. -/
theorem unit_max_margin_bounds_cancellation {n C : ℕ}
    (W : Fin C → (Fin n → ℝ)) (x : Fin n → ℝ) {η : ℝ} (hη : 0 < η)
    (hW : ∀ c : Fin C, ∑ i : Fin n, (W c i) ^ 2 ≤ 1)
    (hx : ∑ i : Fin n, (x i) ^ 2 ≤ 1)
    (a b : Fin C)
    (hm : η ≤ fanMargin Finset.univ (fun i => (W a i - W b i) * x i)) :
    kappa Finset.univ (fun i => (W a i - W b i) * x i) ≤ 2 / η ∧
      η / 2 ≤ flipRadius Finset.univ (fun i => (W a i - W b i) * x i) := by
  have h := max_margin_bounds_cancellation_and_flipRadius W x zero_le_one zero_le_one hη
    (by simpa using hW) (by simpa using hx) a b hm
  simpa using h

/-- **Post-Bifurcation Exponential Cross-Entropy Decay With Margin:**
Whenever class `y` beats all rivals by at least `η` (`η ≤ classSignedMargin s y hC`),
`ceLoss s y ≤ log(1 + (C - 1) exp(-η))` — pairing cleanly with the `≥ log 2` barrier at `η = 0`. -/
theorem ceLoss_upper_bound_of_positive_margin {C : ℕ} (hC : 2 ≤ C) (s : Fin C → ℝ) (y : Fin C)
    {η : ℝ} (hm : η ≤ classSignedMargin s y hC) :
    ceLoss s y ≤ Real.log (1 + ((C : ℝ) - 1) * Real.exp (-η)) := by
  have hsum_le :
      ∑ j : Fin C, Real.exp (s j) ≤
        Real.exp (s y) * (1 + ((C : ℝ) - 1) * Real.exp (-η)) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ y)]
    have hrest :
        ∑ j ∈ Finset.univ.erase y, Real.exp (s j) ≤
          ((C : ℝ) - 1) * (Real.exp (s y) * Real.exp (-η)) := by
      calc ∑ j ∈ Finset.univ.erase y, Real.exp (s j)
          ≤ ∑ _j ∈ Finset.univ.erase y, Real.exp (s y) * Real.exp (-η) := by
            refine Finset.sum_le_sum (fun j hj => ?_)
            have hj_le : s j ≤
                (Finset.univ.erase y).sup' (fin_erase_nonempty_of_two_le hC y) s :=
              Finset.le_sup' s hj
            have hdiff : s j ≤ s y - η := by
              unfold classSignedMargin at hm
              linarith
            calc Real.exp (s j) ≤ Real.exp (s y - η) := Real.exp_le_exp.mpr hdiff
              _ = Real.exp (s y) * Real.exp (-η) := by
                  rw [sub_eq_add_neg, Real.exp_add]
        _ = ((Finset.univ.erase y).card : ℝ) * (Real.exp (s y) * Real.exp (-η)) := by simp
        _ = ((C : ℝ) - 1) * (Real.exp (s y) * Real.exp (-η)) := by
            rw [Finset.card_erase_of_mem (Finset.mem_univ y), Finset.card_univ, Fintype.card_fin,
              Nat.cast_sub (by omega : 1 ≤ C), Nat.cast_one]
    linarith
  have hsum_pos : 0 < ∑ j : Fin C, Real.exp (s j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos (s j)) (fin_univ_nonempty_of_two_le hC)
  have hfac_pos : 0 < 1 + ((C : ℝ) - 1) * Real.exp (-η) := by
    have hC1 : (0 : ℝ) ≤ (C : ℝ) - 1 := by
      have : (2 : ℝ) ≤ (C : ℝ) := by exact_mod_cast hC
      linarith
    have hexp_pos : 0 < Real.exp (-η) := Real.exp_pos (-η)
    nlinarith
  have hlog := Real.log_le_log hsum_pos hsum_le
  rw [Real.log_mul (Real.exp_pos (s y)).ne' hfac_pos.ne', Real.log_exp] at hlog
  unfold ceLoss
  linarith

end ImplicitMaxMarginBridge

end SequenceOptim.Training.TrainingRDTBifurcationBarriers
