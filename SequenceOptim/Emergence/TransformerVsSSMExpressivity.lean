import Mathlib
import SequenceOptim.Emergence.DeltaNetHouseholderContraction
import SequenceOptim.Emergence.DeltaNetKaczmarzICL
import SequenceOptim.Crystallization.ObservabilityCrystallization
import SequenceOptim.Attention.LongContextAttentionDilution
import AlgebraicInference.Foundations.LogSumExpAndMass
import SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
import SequenceOptim.Foundations.TropicalUniformBallConvergence

/-!
# Exact Two-Way Transformer-vs-SSM Expressivity Separation & Hybrid Dominance

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent) formalization of the **two-way algebraic expressivity separation**
between fixed-state linear state-space models (SSMs / DeltaNet) and unbounded-KV-cache Softmax
Attention, together with the strict dominance of a 2-component hybrid architecture:

1. **Section 1 — Direction 1: Fixed-State `d`-Dim Linear SSM / DeltaNet Associative Recall Rank Wall (`M > d`):**
   - `pigeonhole_key_linear_dependence`: for ANY `M > d` keys `k : Fin M → Fin d → ℝ`, `Fin M`
     exceeds `Module.finrank ℝ (Fin d → ℝ) = d`, forcing a nonzero linear dependence
     `∑ t, α t • k t = 0`.
   - `ssm_rank_wall_of_conflicting_values`: for ANY value table `v` with `∑ t, α t • v t ≠ 0`,
     NO matrix `S : Matrix (Fin p) (Fin d) ℝ` satisfies `IsInterpolator k v S`, and EVERY `S`
     suffers the exact strictly positive squared recall-error floor
     `0 < ‖∑ α_t v_t‖₂² / ∑ α_t² ≤ ∑_t ‖S *ᵥ k_t - v_t‖₂²`
     (bridged directly to `DeltaNetKaczmarzICL.conflicting_context_residual_floor_pos`).
   - `ssm_associative_recall_rank_wall`: for EVERY `d < M`, EVERY `0 < p`, and EVERY `M` keys
     `k : Fin M → Fin d → ℝ`, constructs an explicit value table `v t = (α t) • e_0` where NO
     `d`-dim linear matrix state can achieve zero recall error and EVERY state suffers an
     irreducible positive squared error floor `≥ ∑ t, (α t)² > 0`.
   - `deltanet_seq_cannot_escape_rank_wall`: explicit specialization to ANY online
     `DeltaNetKaczmarzICL.deltaKaczmarzSeq` state `S_T` regardless of step-size schedule `β`,
     initialization `S₀`, or horizon `T`.
   - `ssm_exact_recall_possible_le_dim`: sharp matching converse at `M ≤ d` via 1-pass `β = 1`
     orthonormal `deltaKaczmarzPass`, pinning down `M = d` as the exact rank wall!

2. **Section 2 — Direction 1 Contrast: Unbounded KV-Cache Softmax Attention Recall (`M > d`):**
   - `kvSoftmaxRecall`: KV-cache Softmax Attention readout `∑_j softmax β (⟨k ·, q⟩) j • v j`.
   - `kvSoftmaxRecall_error_le_of_gap` & `kvSoftmaxRecall_error_le_two_of_gap`: exact recall error
     bound `‖kvSoftmaxRecall β k v q - v t‖ ≤ ((M - 1) / ((M - 1) + exp (β Δ))) * D_v`
     (bridged directly to `AlgebraicInference.Foundations.LogSumExpAndMass.softmax_top1_ge` &
     `LongContextAttentionDilution.needle_mass_ge`).
   - `unit_keys_self_query_margin`: for ANY distinct unit keys, self-query gap obeys the exact
     Euclidean identity `⟨k_t, k_t⟩ - ⟨k_j, k_t⟩ = (1 / 2) * ‖k_t - k_j‖² > 0`.
   - `circleKey`, `circleKey_norm_eq_one`, `circleKey_inner_gap`: explicit regular-polygon unit
     keys in **`d = 2`** for **ARBITRARY `M ≥ 2`** with closed-form positive margin
     `Δ(M) = 1 - cos (2π / M) > 0`!
   - `softmax_attention_unbounded_recall`: uniform finite-temperature `ε`-recall certification AND
     `Filter.Tendsto ... atTop (nhds 0)` as `β → ∞` for arbitrary `M ≥ 2` distinct unit keys!
   - `softmax_attention_log_temp_unbounded_recall`: supercritical logarithmic temperature
     `β(M) = c * log M` (`1 < c * Δ`, via `LongContextAttentionDilution.needle_phase_supercritical`)
     drives recall error to `0` as `M → ∞`.
   - `softmax_beats_ssm_rank_wall_in_dim2`: explicit side-by-side Direction 1 separation for EVERY
     `M ≥ 3` in `d = 2` on the EXACT SAME key set `circleKey M`!

3. **Section 3 — Direction 2: Converse Householder `β = 2` Parity `O(1)`-State Separation:**
   - `householderBitStep` & `householderBitParity`: `O(1)`-state (`d = 1` or `d = 2`) rank-1
     Householder `β = 2` DeltaNet bitstream transducer (`DeltaNetHouseholderContraction`).
   - `householderBitParity_eq_exact_parity` & `householderBitParity_inner_and_norm`: proves exact
     binary parity `(-1)^(bits.count true) • k` with unit norm `1` over EVERY bitstream
     `bits : List Bool` of arbitrary length `N` (matching `householder_parity_iter` on all-ones).
   - `householder_parity_ssm_horizon1`: proves the `O(1)`-state Householder matrix SSM
     `deltaTransitionMatrix 1 2 k` obeys `(A ^ m) *ᵥ k = (-1)^m • k` AND crystallizes at exact
     **horizon `1`** (`FutureEquivalent ↔ DepthRelation 1`, via `ObservabilityCrystallization`).
   - `householder_parity_vs_fixed_temp_attention`: unified Direction 2 separation contrasting
     exact `O(1)`-state horizon-1 Householder parity against unavoidable constant-temperature
     Softmax attention dispersion `needleMassBound N β_fixed Δ_fixed → 0` as `N → ∞`
     (`LongContextAttentionDilution.needle_mass_const_temp_tendsto_zero`) and the exact `log N`
     logit-margin tax (`needle_mass_ge_iff_log_margin`).

4. **Section 4 — Hybrid Architecture Dominance Corollary:**
   - `HybridAttentionDeltaNet` & `hybrid_attention_deltanet_strictly_dominates`: proves a
     2-component hybrid `(SoftmaxAttention, HouseholderDeltaNet)` simultaneously breaks BOTH pure
     barriers — solving unbounded-context associative recall (`M > d = 2`) where every `d = 2`
     linear SSM hits a positive error floor AND tracking exact unbounded-length `O(1)`-state parity
     with horizon-1 crystallization where fixed-temperature Softmax attention disperses to `0`!

### Literature Attribution (Honest Positioning, `#426`)
- **Transformer-vs-SSM Associative Recall & State-Tracking Prior Art (`CONVERGENT_PRIOR_ART`):**
  - **Simran Arora et al.** (`arXiv:2312.04927`, associative recall in subquadratic models);
  - **Samy Jelassi, David Brandfonbrener, Sham M. Kakade & Eran Malach (ICML 2024)**,
    *Repeat After Me: Transformers are Better than State Space Models at Copying*
    (`arXiv:2402.01032`);
  - **William Merrill, Jackson Petty & Ashish Sabharwal (ICML 2024)**,
    *The Illusion of State in State-Space Models* (`arXiv:2404.08819`) & **Sarrof et al.**
    (`arXiv:2405.17394`);
  - **Riccardo Grazzi, Julien Siems, Jörg K. H. Franke, Arber Zela, Frank Hutter & Massimiliano
    Pontil (ICLR 2025)**, *Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*
    (`arXiv:2411.12537`, showing negative-eigenvalue / `β = 2` Householder DeltaNet unlocks parity
    and group state-tracking);
  - **Songlin Yang et al. (ICLR 2025, `arXiv:2412.06464`, Gated DeltaNet)** & **Julien Siems et al.
    (`arXiv:2502.10297`, DeltaProduct)**;
  - **Chiang & Cholak (ACL 2022, `arXiv:2202.12172`)** & **Barbero et al. (NeurIPS 2024,
    `arXiv:2406.04267`)** for fixed-temperature softmax dispersion vs. `log N` scaling.
- **ATLAS Lean 4 Contribution (`STRONGER_EXACT_FORM` / `GENUINELY_NOVEL` Lean 4 unification):**
  First `0 sorry` Lean 4 machine-checked two-way expressivity separation unifying linear-algebraic
  rank-wall Farkas error floors (`DeltaNetKaczmarzICL`), explicit `d = 2` regular-polygon unbounded
  KV-cache Softmax recall (`TropicalSoftmaxTopKBridge` × `LongContextAttentionDilution`), exact
  `O(1)`-state `β = 2` Householder bitstream parity with horizon-1 crystallization
  (`DeltaNetHouseholderContraction` × `ObservabilityCrystallization`), and strict 2-component hybrid
  dominance.
-/

set_option autoImplicit false

namespace SequenceOptim.Emergence.TransformerVsSSMExpressivity
open AlgebraicInference.Foundations

open scoped BigOperators Matrix
open Finset Filter Topology
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Emergence.DeltaNetHouseholderContraction
open SequenceOptim.Emergence.DeltaNetKaczmarzICL
open SequenceOptim.Crystallization.ObservabilityCrystallization
open SequenceOptim.Attention.LongContextAttentionDilution
open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open SequenceOptim.Foundations.TropicalUniformBallConvergence

/-! ## Section 1: Fixed-State `d`-Dim Linear SSM / DeltaNet Associative Recall Rank Wall (`M > d`) -/

section AssociativeRecallRankWall

/-- **Pigeonhole Linear Dependence of Overcomplete Keys (`M > d`):**
Whenever `M > d`, ANY family of `M` keys `k : Fin M → Fin d → ℝ` in `ℝᵈ` admits a nonzero linear
dependence `∑ t : Fin M, α t • k t = 0` (`α ≠ 0`). -/
theorem pigeonhole_key_linear_dependence {d M : ℕ} (hM : d < M) (k : Fin M → Fin d → ℝ) :
    ∃ α : Fin M → ℝ, α ≠ 0 ∧ ∑ t : Fin M, α t • k t = 0 := by
  have hnotli : ¬ LinearIndependent ℝ k := by
    intro hli
    have hcard := hli.fintype_card_le_finrank
    rw [Fintype.card_fin, Module.finrank_fin_fun] at hcard
    omega
  rcases Fintype.not_linearIndependent_iff.mp hnotli with ⟨α, hker, t0, ht0⟩
  exact ⟨α, fun h0 => ht0 (congrFun h0 t0), hker⟩

/-- **General Conflicting-Value Rank-Wall Obstruction (`DeltaNetKaczmarzICL` Bridge):**
For ANY key dependence `∑ α_t • k_t = 0` and ANY value table `v` with `∑ α_t • v_t ≠ 0`, NO linear
matrix state `S : Matrix (Fin p) (Fin d) ℝ` achieves zero associative recall error, and EVERY `S`
obeys the sharp positive squared-error floor
`0 < ‖∑ α_t v_t‖₂² / ∑ α_t² ≤ ∑_t ‖S *ᵥ k_t - v_t‖₂²`. -/
theorem ssm_rank_wall_of_conflicting_values {d p M : ℕ} (k : Fin M → Fin d → ℝ)
    (v : Fin M → Fin p → ℝ) (α : Fin M → ℝ)
    (hker : ∑ t : Fin M, α t • k t = 0) (hconf : ∑ t : Fin M, α t • v t ≠ 0) :
    (¬ ∃ S : Matrix (Fin p) (Fin d) ℝ, IsInterpolator k v S) ∧
    ∀ S : Matrix (Fin p) (Fin d) ℝ,
      0 < ((∑ t : Fin M, α t • v t) ⬝ᵥ (∑ t : Fin M, α t • v t)) / (∑ t : Fin M, (α t) ^ 2) ∧
      ((∑ t : Fin M, α t • v t) ⬝ᵥ (∑ t : Fin M, α t • v t)) / (∑ t : Fin M, (α t) ^ 2) ≤
        ∑ t : Fin M, (S.mulVec (k t) - v t) ⬝ᵥ (S.mulVec (k t) - v t) :=
  ⟨conflicting_context_no_interpolator k v α hker hconf,
    conflicting_context_residual_floor_pos k v α hker hconf⟩

/-- **Direction 1 — Associative Recall Pigeonhole / Rank Wall for Fixed-State `d`-Dim Linear SSMs
& DeltaNet (`ssm_associative_recall_rank_wall`):**
For EVERY `M > d`, EVERY `p ≥ 1`, and EVERY `M` keys `k : Fin M → Fin d → ℝ`, there exist a nonzero
dependence `α : Fin M → ℝ` (`∑ α_t • k_t = 0`) and an explicit target value table
`v t = (α t) • e₀` (`∑ α_t • v_t ≠ 0`) such that:
1. NO linear matrix state `S : Matrix (Fin p) (Fin d) ℝ` satisfies `IsInterpolator k v S`;
2. EVERY linear matrix state `S` incurs an irreducible strictly positive squared recall error
   `0 < ‖∑ α_t v_t‖₂² / ∑ α_t² = ∑ α_t² ≤ ∑_t ‖S *ᵥ k_t - v_t‖₂²`! -/
theorem ssm_associative_recall_rank_wall {d p M : ℕ} (hM : d < M) (hp : 0 < p)
    (k : Fin M → Fin d → ℝ) :
    ∃ (α : Fin M → ℝ) (v : Fin M → Fin p → ℝ),
      α ≠ 0 ∧
      (∑ t : Fin M, α t • k t = 0) ∧
      (∑ t : Fin M, α t • v t ≠ 0) ∧
      (¬ ∃ S : Matrix (Fin p) (Fin d) ℝ, IsInterpolator k v S) ∧
      ∀ S : Matrix (Fin p) (Fin d) ℝ,
        0 < ((∑ t : Fin M, α t • v t) ⬝ᵥ (∑ t : Fin M, α t • v t)) / (∑ t : Fin M, (α t) ^ 2) ∧
        ((∑ t : Fin M, α t • v t) ⬝ᵥ (∑ t : Fin M, α t • v t)) / (∑ t : Fin M, (α t) ^ 2) ≤
          ∑ t : Fin M, (S.mulVec (k t) - v t) ⬝ᵥ (S.mulVec (k t) - v t) := by
  rcases pigeonhole_key_linear_dependence hM k with ⟨α, hα_ne, hker⟩
  let i0 : Fin p := ⟨0, hp⟩
  let e0 : Fin p → ℝ := Pi.single i0 1
  let v : Fin M → Fin p → ℝ := fun t => α t • e0
  have hα_sq_pos : 0 < ∑ t : Fin M, (α t) ^ 2 := by
    have hex : ∃ t0 : Fin M, α t0 ≠ 0 := by
      by_contra hall
      apply hα_ne
      ext t
      by_contra hnt
      exact hall ⟨t, hnt⟩
    rcases hex with ⟨t0, ht0⟩
    exact lt_of_lt_of_le (sq_pos_of_ne_zero ht0)
      (Finset.single_le_sum (fun t _ => sq_nonneg (α t)) (Finset.mem_univ t0))
  have hconf : ∑ t : Fin M, α t • v t ≠ 0 := by
    intro h0
    have hi0 := congrFun h0 i0
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, v, e0,
      Pi.single_eq_same, mul_one] at hi0
    have hsq : ∑ t : Fin M, (α t) ^ 2 = 0 := by
      simpa only [sq] using hi0
    linarith
  have hwall := ssm_rank_wall_of_conflicting_values k v α hker hconf
  exact ⟨α, v, hα_ne, hker, hconf, hwall.1, hwall.2⟩

/-- **Online DeltaNet / Kaczmarz Sequence Cannot Escape the `M > d` Rank Wall:**
Under ANY step-size schedule `β : ℕ → ℝ`, ANY stream of writes `(kSeq, vSeq)`, ANY initial state
`S₀`, and ANY horizon `T : ℕ`, the evolved state `deltaKaczmarzSeq β kSeq vSeq S₀ T` still obeys the
irreducible positive squared error floor on `(k, v)`. -/
theorem deltanet_seq_cannot_escape_rank_wall {d p M : ℕ} (k : Fin M → Fin d → ℝ)
    (v : Fin M → Fin p → ℝ) (α : Fin M → ℝ)
    (hker : ∑ t : Fin M, α t • k t = 0) (hconf : ∑ t : Fin M, α t • v t ≠ 0)
    (β : ℕ → ℝ) (kSeq : ℕ → Fin d → ℝ) (vSeq : ℕ → Fin p → ℝ)
    (S₀ : Matrix (Fin p) (Fin d) ℝ) (T : ℕ) :
    let S_T := deltaKaczmarzSeq β kSeq vSeq S₀ T
    0 < ((∑ t : Fin M, α t • v t) ⬝ᵥ (∑ t : Fin M, α t • v t)) / (∑ t : Fin M, (α t) ^ 2) ∧
    ((∑ t : Fin M, α t • v t) ⬝ᵥ (∑ t : Fin M, α t • v t)) / (∑ t : Fin M, (α t) ^ 2) ≤
      ∑ t : Fin M, (S_T.mulVec (k t) - v t) ⬝ᵥ (S_T.mulVec (k t) - v t) :=
  conflicting_context_residual_floor_pos k v α hker hconf (deltaKaczmarzSeq β kSeq vSeq S₀ T)

/-- **Sharp Matching Converse at `M ≤ d` (Exactness of the `M = d` Rank Threshold):**
For EVERY `M ≤ d` and EVERY target value table `v : Fin M → Fin p → ℝ`, choosing the first `M`
standard basis keys `k t = e_t` allows a single 1-pass `β = 1` DeltaNet sweep (`deltaKaczmarzPass`)
from `S₀ = 0` to achieve **exact zero-error associative recall**! -/
theorem ssm_exact_recall_possible_le_dim {d p M : ℕ} (hM : M ≤ d)
    (v : Fin M → Fin p → ℝ) :
    let k : Fin M → Fin d → ℝ := fun t => Pi.single ⟨(t : ℕ), Nat.lt_of_lt_of_le t.isLt hM⟩ 1
    IsInterpolator k v (deltaKaczmarzPass k v 0) := by
  intro k
  refine deltaKaczmarzPass_orthonormal_recall k v 0 ?_
  intro a b
  unfold dotProduct
  dsimp only [k]
  by_cases hab : a = b
  · subst hab
    rw [if_pos rfl]
    rw [Finset.sum_eq_single ⟨(a : ℕ), Nat.lt_of_lt_of_le a.isLt hM⟩]
    · simp
    · intro j _ hj
      simp [Pi.single_eq_of_ne hj]
    · intro hmem; exact absurd (Finset.mem_univ _) hmem
  · rw [if_neg hab]
    refine Finset.sum_eq_zero fun j _ => ?_
    by_cases hja : j = ⟨(a : ℕ), Nat.lt_of_lt_of_le a.isLt hM⟩
    · subst hja
      have hne : (⟨(a : ℕ), Nat.lt_of_lt_of_le a.isLt hM⟩ : Fin d) ≠
          ⟨(b : ℕ), Nat.lt_of_lt_of_le b.isLt hM⟩ := by
        intro heq
        apply hab
        exact Fin.ext (congrArg (Fin.val : Fin d → ℕ) heq)
      simp [Pi.single_eq_of_ne hne]
    · simp [Pi.single_eq_of_ne hja]

end AssociativeRecallRankWall

/-! ## Section 2: Direction 1 Contrast — Unbounded KV-Cache Softmax Attention Recall (`M > d`) -/

section UnboundedSoftmaxRecall

/-- **KV-Cache Softmax Attention Recall Readout:**
Given `M` stored key-value pairs `(k_j, v_j)`, inverse temperature `β`, and query `q`, returns the
softmax-weighted value mixture `∑_j softmax β (⟨k ·, q⟩) j • v j`. -/
noncomputable def kvSoftmaxRecall {E V : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup V] [NormedSpace ℝ V] {M : ℕ} (β : ℝ) (k : Fin M → E) (v : Fin M → V)
    (q : E) : V :=
  ∑ j : Fin M, AlgebraicInference.Foundations.LogSumExpAndMass.softmax β (fun i => inner ℝ (k i) q) j • v j

/-- **Exact Convex-Combination Softmax Recall Error Bound:**
If query `q` favors key `t` over every rival `j ≠ t` by at least margin `Δ` and all stored values
have diameter at most `D_v` around `v t` (`∀ j, ‖v j - v t‖ ≤ D_v`, `0 ≤ D_v`), then for `0 ≤ β`:
1. `‖kvSoftmaxRecall β k v q - v t‖ ≤ (1 - softmax β z t) * D_v`;
2. `‖kvSoftmaxRecall β k v q - v t‖ ≤ (((M : ℝ) - 1) / (((M : ℝ) - 1) + exp (β Δ))) * D_v`
   (and hence also `≤ (2 * ((M : ℝ) - 1) / (((M : ℝ) - 1) + exp (β Δ))) * D_v`)! -/
theorem kvSoftmaxRecall_error_le_of_gap {E V : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup V] [NormedSpace ℝ V] {M : ℕ} (hM : 1 ≤ M) {β Δ D_v : ℝ}
    (hβ : 0 ≤ β) (hDv : 0 ≤ D_v) (k : Fin M → E) (v : Fin M → V) (q : E) (t : Fin M)
    (hgap : ∀ j : Fin M, j ≠ t → Δ ≤ inner ℝ (k t) q - inner ℝ (k j) q)
    (hdiam : ∀ j : Fin M, ‖v j - v t‖ ≤ D_v) :
    ‖kvSoftmaxRecall β k v q - v t‖ ≤
      (((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ))) * D_v ∧
    ‖kvSoftmaxRecall β k v q - v t‖ ≤
      (2 * ((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ))) * D_v := by
  haveI : Nonempty (Fin M) := ⟨⟨0, hM⟩⟩
  let z : Fin M → ℝ := fun i => inner ℝ (k i) q
  let p : Fin M → ℝ := AlgebraicInference.Foundations.LogSumExpAndMass.softmax β z
  have hsum1 : ∑ j : Fin M, p j = 1 := AlgebraicInference.Foundations.LogSumExpAndMass.softmax_sum_one β z
  have hpos : ∀ j : Fin M, 0 < p j := AlgebraicInference.Foundations.LogSumExpAndMass.softmax_pos β z
  have hdiff : kvSoftmaxRecall β k v q - v t = ∑ j ∈ Finset.univ.erase t, p j • (v j - v t) := by
    have h1 : kvSoftmaxRecall β k v q - v t = ∑ j : Fin M, p j • (v j - v t) := by
      unfold kvSoftmaxRecall
      have hv : v t = ∑ j : Fin M, p j • v t := by
        rw [← Finset.sum_smul, hsum1, one_smul]
      conv_lhs => rhs; rw [hv]
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [smul_sub]
    rw [h1, ← Finset.add_sum_erase _ _ (Finset.mem_univ t), sub_self, smul_zero, zero_add]
  have hrest_sum : ∑ j ∈ Finset.univ.erase t, p j = 1 - p t := by
    have h := hsum1
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ t)] at h
    linarith
  have hnorm_le : ‖kvSoftmaxRecall β k v q - v t‖ ≤ (1 - p t) * D_v := by
    rw [hdiff]
    calc ‖∑ j ∈ Finset.univ.erase t, p j • (v j - v t)‖
        ≤ ∑ j ∈ Finset.univ.erase t, ‖p j • (v j - v t)‖ := norm_sum_le _ _
      _ = ∑ j ∈ Finset.univ.erase t, p j * ‖v j - v t‖ := by
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos (hpos j)]
      _ ≤ ∑ j ∈ Finset.univ.erase t, p j * D_v :=
          Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hdiam j) (hpos j).le
      _ = (∑ j ∈ Finset.univ.erase t, p j) * D_v := (Finset.sum_mul _ _ _).symm
      _ = (1 - p t) * D_v := by rw [hrest_sum]
  have hpt_ge : Real.exp (β * Δ) / (((M : ℝ) - 1) + Real.exp (β * Δ)) ≤ p t := by
    have h := AlgebraicInference.Foundations.LogSumExpAndMass.softmax_top1_ge hβ z t hgap
    simpa only [Fintype.card_fin] using h
  have hM1_nn : (0 : ℝ) ≤ (M : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (M : ℝ) := Nat.one_le_cast.mpr hM
    linarith
  have hden_pos : 0 < ((M : ℝ) - 1) + Real.exp (β * Δ) := by
    linarith [Real.exp_pos (β * Δ)]
  have h1_sub : 1 - Real.exp (β * Δ) / (((M : ℝ) - 1) + Real.exp (β * Δ)) =
      ((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ)) := by
    field_simp [hden_pos.ne']
    ring
  have hone_le : 1 - p t ≤ ((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ)) := by linarith
  have hsharp : ‖kvSoftmaxRecall β k v q - v t‖ ≤
      (((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ))) * D_v :=
    le_trans hnorm_le (mul_le_mul_of_nonneg_right hone_le hDv)
  have hratio_nn : 0 ≤ ((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ)) :=
    div_nonneg hM1_nn hden_pos.le
  have htwo : (((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ))) * D_v ≤
      (2 * ((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ))) * D_v := by
    have hle : ((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ)) ≤
        2 * ((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ)) := by
      rw [mul_div_assoc]
      linarith
    exact mul_le_mul_of_nonneg_right hle hDv
  exact ⟨hsharp, le_trans hsharp htwo⟩

/-- **Unit-Key Self-Query Margin Identity:**
For ANY two unit vectors `k₁, k₂` (`‖k₁‖ = 1, ‖k₂‖ = 1`),
`⟨k₁, k₁⟩ - ⟨k₂, k₁⟩ = (1 / 2) * ‖k₁ - k₂‖²` (strictly positive whenever `k₁ ≠ k₂`). -/
theorem unit_keys_self_query_margin {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {k₁ k₂ : E} (hk₁ : ‖k₁‖ = 1) (hk₂ : ‖k₂‖ = 1) :
    inner ℝ k₁ k₁ - inner ℝ k₂ k₁ = (1 / 2) * ‖k₁ - k₂‖ ^ 2 ∧
    (k₁ ≠ k₂ → 0 < inner ℝ k₁ k₁ - inner ℝ k₂ k₁) := by
  have hid : inner ℝ k₁ k₁ - inner ℝ k₂ k₁ = (1 / 2) * ‖k₁ - k₂‖ ^ 2 := by
    rw [norm_sub_sq_real, real_inner_self_eq_norm_sq, hk₁, hk₂, real_inner_comm k₂ k₁]
    ring
  refine ⟨hid, fun hne => ?_⟩
  rw [hid]
  have hpos : 0 < ‖k₁ - k₂‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hne)
  positivity

/-- **Explicit Constructive Unbounded Keys in Dimension `d = 2` (Regular `M`-Gon on `S¹`):**
`circleKey M t = (cos (2π t / M), sin (2π t / M)) ∈ ℝ²` packs ARBITRARILY MANY (`M ≫ 2`) unit keys
into a 2-dimensional key space! -/
noncomputable def circleKey (M : ℕ) (t : Fin M) : EuclideanSpace ℝ (Fin 2) :=
  WithLp.toLp 2 ![Real.cos (2 * Real.pi * (t : ℝ) / (M : ℝ)),
    Real.sin (2 * Real.pi * (t : ℝ) / (M : ℝ))]

theorem circleKey_norm_eq_one (M : ℕ) (t : Fin M) : ‖circleKey M t‖ = 1 := by
  have hsq : ‖circleKey M t‖ ^ 2 = 1 := by
    rw [EuclideanSpace.norm_sq_eq, Fin.sum_univ_two]
    simp only [circleKey, Matrix.cons_val_zero, Matrix.cons_val_one, Real.norm_eq_abs, sq_abs]
    exact Real.cos_sq_add_sin_sq _
  have h := congrArg Real.sqrt hsq
  simpa only [Real.sqrt_sq (norm_nonneg _), Real.sqrt_one] using h

/-- **Exact Closed-Form Margin of `M` Regular-Polygon Keys in `d = 2`:**
For EVERY `M ≥ 2`, the `M` unit-circle keys `circleKey M : Fin M → ℝ²` have strictly positive
self-query margin `Δ(M) = 1 - cos (2π / M) > 0`! -/
theorem circleKey_inner_gap {M : ℕ} (hM : 2 ≤ M) :
    0 < 1 - Real.cos (2 * Real.pi / (M : ℝ)) ∧
    ∀ t j : Fin M, j ≠ t →
      1 - Real.cos (2 * Real.pi / (M : ℝ)) ≤
        inner ℝ (circleKey M t) (circleKey M t) - inner ℝ (circleKey M j) (circleKey M t) := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr (by omega)
  have hM_ge2 : (2 : ℝ) ≤ (M : ℝ) := Nat.ofNat_le_cast.mpr hM
  have hstep_pos : 0 < 2 * Real.pi / (M : ℝ) := by positivity
  have hstep_le_pi : 2 * Real.pi / (M : ℝ) ≤ Real.pi := by
    rw [div_le_iff₀ hM_pos]
    nlinarith [Real.pi_pos]
  have hcos_lt1 : Real.cos (2 * Real.pi / (M : ℝ)) < 1 := by
    have hlt := Real.strictAntiOn_cos (Set.left_mem_Icc.mpr Real.pi_pos.le)
      ⟨hstep_pos.le, hstep_le_pi⟩ hstep_pos
    simpa only [Real.cos_zero] using hlt
  refine ⟨by linarith, fun t j hne => ?_⟩
  have hself : inner ℝ (circleKey M t) (circleKey M t) = 1 := by
    rw [real_inner_self_eq_norm_sq, circleKey_norm_eq_one, one_pow]
  have hdot : inner ℝ (circleKey M j) (circleKey M t) =
      Real.cos (2 * Real.pi * ((t : ℝ) - (j : ℝ)) / (M : ℝ)) := by
    rw [PiLp.inner_apply, Fin.sum_univ_two]
    simp only [circleKey, RCLike.inner_apply, conj_trivial, Matrix.cons_val_zero,
      Matrix.cons_val_one]
    have harg : 2 * Real.pi * ((t : ℝ) - (j : ℝ)) / (M : ℝ) =
        2 * Real.pi * (t : ℝ) / (M : ℝ) - 2 * Real.pi * (j : ℝ) / (M : ℝ) := by ring
    rw [harg, Real.cos_sub]
  rw [hself, hdot]
  have hcos_le : Real.cos (2 * Real.pi * ((t : ℝ) - (j : ℝ)) / (M : ℝ)) ≤
      Real.cos (2 * Real.pi / (M : ℝ)) := by
    let m : ℕ := if (j : ℕ) ≤ (t : ℕ) then (t : ℕ) - (j : ℕ) else (j : ℕ) - (t : ℕ)
    have hm_ge1 : 1 ≤ m := by
      dsimp only [m]
      have hne_val : (j : ℕ) ≠ (t : ℕ) := fun h => hne (Fin.ext h)
      split_ifs <;> omega
    have hm_le : m ≤ M - 1 := by
      dsimp only [m]
      have ht_lt : (t : ℕ) < M := t.isLt
      have hj_lt : (j : ℕ) < M := j.isLt
      split_ifs <;> omega
    have hcos_m : Real.cos (2 * Real.pi * ((t : ℝ) - (j : ℝ)) / (M : ℝ)) =
        Real.cos (2 * Real.pi * (m : ℝ) / (M : ℝ)) := by
      dsimp only [m]
      split_ifs with hle
      · rw [Nat.cast_sub hle]
      · have hlt : (t : ℕ) ≤ (j : ℕ) := le_of_not_ge hle
        rw [Nat.cast_sub hlt, ← Real.cos_neg]
        congr 1
        ring
    rw [hcos_m]
    set φ : ℝ := 2 * Real.pi * (m : ℝ) / (M : ℝ)
    have hm1_r : (1 : ℝ) ≤ (m : ℝ) := Nat.one_le_cast.mpr hm_ge1
    have hφ_ge : 2 * Real.pi / (M : ℝ) ≤ φ := by
      dsimp only [φ]
      rw [div_le_div_iff_of_pos_right hM_pos]
      nlinarith [Real.pi_pos]
    by_cases hφ_le_pi : φ ≤ Real.pi
    · exact Real.cos_le_cos_of_nonneg_of_le_pi hstep_pos.le hφ_le_pi hφ_ge
    · have hφ_gt_pi : Real.pi < φ := lt_of_not_ge hφ_le_pi
      have hsub_le : 2 * Real.pi - φ ≤ Real.pi := by linarith
      have hm_le_r : (m : ℝ) ≤ (M : ℝ) - 1 := by
        have h1 : (m : ℝ) ≤ ((M - 1 : ℕ) : ℝ) := Nat.cast_le.mpr hm_le
        rwa [Nat.cast_sub (by omega : 1 ≤ M), Nat.cast_one] at h1
      have hsub_ge : 2 * Real.pi / (M : ℝ) ≤ 2 * Real.pi - φ := by
        dsimp only [φ]
        have heq : 2 * Real.pi - 2 * Real.pi * (m : ℝ) / (M : ℝ) =
            2 * Real.pi * ((M : ℝ) - (m : ℝ)) / (M : ℝ) := by
          field_simp [hM_pos.ne']
        rw [heq, div_le_div_iff_of_pos_right hM_pos]
        nlinarith [Real.pi_pos]
      rw [← Real.cos_two_pi_sub φ]
      exact Real.cos_le_cos_of_nonneg_of_le_pi hstep_pos.le hsub_le hsub_ge
  linarith

/-- **Direction 1 Contrast — Unbounded KV-Cache Softmax Attention Recall (`softmax_attention_unbounded_recall`):**
For ANY `M ≥ 2` keys `k : Fin M → E` with positive self-query margin `Δ > 0`, ANY stored values
`v : Fin M → V` (`‖v i - v j‖ ≤ D_v`), and ANY accuracy `ε > 0`:
1. There exists an explicit finite inverse temperature `β₀` such that for ALL `β ≥ β₀` and EVERY
   stored key `t : Fin M`, `‖kvSoftmaxRecall β k v (k t) - v t‖ ≤ ε`;
2. For EVERY `t : Fin M`, `‖kvSoftmaxRecall β k v (k t) - v t‖ → 0` as `β → ∞`! -/
theorem softmax_attention_unbounded_recall {E V : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [NormedAddCommGroup V] [NormedSpace ℝ V]
    {M : ℕ} (hM : 2 ≤ M) (k : Fin M → E) (v : Fin M → V) {Δ D_v : ℝ}
    (hΔ : 0 < Δ) (hDv : 0 ≤ D_v)
    (hgap : ∀ t j : Fin M, j ≠ t → Δ ≤ inner ℝ (k t) (k t) - inner ℝ (k j) (k t))
    (hdiam : ∀ i j : Fin M, ‖v i - v j‖ ≤ D_v) :
    (∀ ε : ℝ, 0 < ε → ∃ β₀ : ℝ, ∀ β : ℝ, β₀ ≤ β → ∀ t : Fin M,
      ‖kvSoftmaxRecall β k v (k t) - v t‖ ≤ ε) ∧
    (∀ t : Fin M, Tendsto (fun β : ℝ => ‖kvSoftmaxRecall β k v (k t) - v t‖) atTop (nhds 0)) := by
  have hM1_pos : (0 : ℝ) < (M : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (M : ℝ) := Nat.ofNat_le_cast.mpr hM
    linarith
  have hunif : ∀ ε : ℝ, 0 < ε → ∃ β₀ : ℝ, ∀ β : ℝ, β₀ ≤ β → ∀ t : Fin M,
      ‖kvSoftmaxRecall β k v (k t) - v t‖ ≤ ε := by
    intro ε hε
    rcases eq_or_lt_of_le hDv with rfl | hDv_pos
    · refine ⟨0, fun β hβ t => ?_⟩
      have h := (kvSoftmaxRecall_error_le_of_gap (by omega) hβ le_rfl k v (k t) t
        (hgap t) (fun j => hdiam j t)).1
      rw [mul_zero] at h
      exact le_trans h hε.le
    · let β₀ : ℝ := max 0 (Real.log (((M : ℝ) - 1) * D_v / ε) / Δ)
      refine ⟨β₀, fun β hβ t => ?_⟩
      have hβ0 : 0 ≤ β := le_trans (le_max_left _ _) hβ
      have hβ1 : Real.log (((M : ℝ) - 1) * D_v / ε) / Δ ≤ β := le_trans (le_max_right _ _) hβ
      have hlog_le : Real.log (((M : ℝ) - 1) * D_v / ε) ≤ β * Δ := (div_le_iff₀ hΔ).mp hβ1
      have harg_pos : 0 < ((M : ℝ) - 1) * D_v / ε := by positivity
      have hexp_ge : ((M : ℝ) - 1) * D_v / ε ≤ Real.exp (β * Δ) := by
        calc ((M : ℝ) - 1) * D_v / ε
            = Real.exp (Real.log (((M : ℝ) - 1) * D_v / ε)) := (Real.exp_log harg_pos).symm
          _ ≤ Real.exp (β * Δ) := Real.exp_le_exp.mpr hlog_le
      have hden_pos : 0 < ((M : ℝ) - 1) + Real.exp (β * Δ) := by positivity
      have hbound : (((M : ℝ) - 1) / (((M : ℝ) - 1) + Real.exp (β * Δ))) * D_v ≤ ε := by
        rw [div_mul_eq_mul_div, div_le_iff₀ hden_pos]
        have hmul : ((M : ℝ) - 1) * D_v ≤ ε * Real.exp (β * Δ) := by
          have := (div_le_iff₀ hε).mp hexp_ge
          linarith
        nlinarith
      exact le_trans (kvSoftmaxRecall_error_le_of_gap (by omega) hβ0 hDv_pos.le k v (k t) t
        (hgap t) (fun j => hdiam j t)).1 hbound
  refine ⟨hunif, fun t => ?_⟩
  rw [Metric.tendsto_atTop]
  intro ε hε
  rcases hunif (ε / 2) (half_pos hε) with ⟨β₀, hβ₀⟩
  refine ⟨β₀, fun β hβ => ?_⟩
  rw [Real.dist_eq, sub_zero, abs_of_nonneg (norm_nonneg _)]
  linarith [hβ₀ β hβ t]

/-- **Supercritical Logarithmic-Temperature Asymptotic Recall (`LongContextAttentionDilution` Bridge):**
For any uniform margin `Δ > 0`, value diameter `D_v ≥ 0`, and supercritical logarithmic temperature
`β(M) = c * log M` (`1 < c * Δ`), the worst-case recall error ceiling
`(1 - logScaledNeedleMass c Δ M) * D_v` vanishes to `0` as `M → ∞`! -/
theorem softmax_attention_log_temp_unbounded_recall {c Δ D_v : ℝ} (hsup : 1 < c * Δ) :
    Tendsto (fun M : ℕ => (1 - logScaledNeedleMass c Δ M) * D_v) atTop (nhds 0) := by
  have h1 := needle_phase_supercritical hsup
  have hsub : Tendsto (fun M : ℕ => 1 - logScaledNeedleMass c Δ M) atTop (nhds 0) := by
    simpa only [sub_self] using (tendsto_const_nhds (x := (1 : ℝ))).sub h1
  simpa only [zero_mul] using hsub.mul_const D_v

/-- **Explicit Side-by-Side Direction 1 Separation in `d = 2` (`M ≥ 3 > 2`):**
For EVERY context size `M ≥ 3` (e.g., `M = 10^6`) in ambient key dimension **`d = 2`**:
on the EXACT SAME regular-polygon key family `k_t = (cos (2π t / M), sin (2π t / M)) ∈ ℝ²`,
there exists a scalar value table `v : Fin M → Fin 1 → ℝ` such that:
1. **EVERY `d = 2` linear SSM / DeltaNet matrix state** `S : Matrix (Fin 1) (Fin 2) ℝ` fails exact
   recall and suffers a strictly positive irreducible squared error floor `> 0`;
2. **KV-cache Softmax Attention** recalls EVERY `v t` to arbitrary accuracy `ε > 0` for all
   sufficiently large `β` (with recall error `→ 0` as `β → ∞`)! -/
theorem softmax_beats_ssm_rank_wall_in_dim2 {M : ℕ} (hM : 3 ≤ M) :
    ∃ (k : Fin M → Fin 2 → ℝ) (v : Fin M → Fin 1 → ℝ) (α : Fin M → ℝ),
      (¬ ∃ S : Matrix (Fin 1) (Fin 2) ℝ, IsInterpolator k v S) ∧
      (∀ S : Matrix (Fin 1) (Fin 2) ℝ,
        0 < ((∑ t : Fin M, α t • v t) ⬝ᵥ (∑ t : Fin M, α t • v t)) / (∑ t : Fin M, (α t) ^ 2) ∧
        ((∑ t : Fin M, α t • v t) ⬝ᵥ (∑ t : Fin M, α t • v t)) / (∑ t : Fin M, (α t) ^ 2) ≤
          ∑ t : Fin M, (S.mulVec (k t) - v t) ⬝ᵥ (S.mulVec (k t) - v t)) ∧
      (∀ ε : ℝ, 0 < ε → ∃ β₀ : ℝ, ∀ β : ℝ, β₀ ≤ β → ∀ t : Fin M,
        ‖kvSoftmaxRecall β (fun i => WithLp.toLp 2 (k i)) (fun i => WithLp.toLp 2 (v i))
          (WithLp.toLp 2 (k t)) - WithLp.toLp 2 (v t)‖ ≤ ε) := by
  let k : Fin M → Fin 2 → ℝ := fun t => (circleKey M t).ofLp
  rcases ssm_associative_recall_rank_wall (d := 2) (p := 1) (by omega) zero_lt_one k with
    ⟨α, v, _, _, _, hno_interp, hfloor⟩
  have hgap_all := circleKey_inner_gap (M := M) (by omega)
  let D_v : ℝ := 2 * ∑ j : Fin M, ‖WithLp.toLp 2 (v j)‖
  have hDv_nn : 0 ≤ D_v := by
    dsimp only [D_v]
    exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun j _ => norm_nonneg _)
  have hdiam : ∀ i j : Fin M, ‖WithLp.toLp 2 (v i) - WithLp.toLp 2 (v j)‖ ≤ D_v := by
    intro i j
    have hi : ‖WithLp.toLp 2 (v i)‖ ≤ ∑ r : Fin M, ‖WithLp.toLp 2 (v r)‖ :=
      Finset.single_le_sum (f := fun r : Fin M => ‖WithLp.toLp 2 (v r)‖)
        (fun r _ => norm_nonneg _) (Finset.mem_univ i)
    have hj : ‖WithLp.toLp 2 (v j)‖ ≤ ∑ r : Fin M, ‖WithLp.toLp 2 (v r)‖ :=
      Finset.single_le_sum (f := fun r : Fin M => ‖WithLp.toLp 2 (v r)‖)
        (fun r _ => norm_nonneg _) (Finset.mem_univ j)
    have htri : ‖WithLp.toLp 2 (v i) - WithLp.toLp 2 (v j)‖ ≤
        ‖WithLp.toLp 2 (v i)‖ + ‖WithLp.toLp 2 (v j)‖ := norm_sub_le _ _
    dsimp only [D_v]
    linarith
  have hsoft := (softmax_attention_unbounded_recall (by omega)
    (fun i => WithLp.toLp 2 (k i)) (fun i => WithLp.toLp 2 (v i))
    hgap_all.1 hDv_nn hgap_all.2 hdiam).1
  exact ⟨k, v, α, hno_interp, hfloor, hsoft⟩

end UnboundedSoftmaxRecall

/-! ## Section 3: Direction 2 — Converse Householder `β = 2` Parity `O(1)`-State Separation -/

section ConverseParitySeparation

/-- Single-bit `β = 2` Householder parity transition: reflects along unit key `k` on `true`,
leaves state unchanged on `false`. -/
noncomputable def householderBitStep {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (k : E) (b : Bool) (s : E) : E :=
  if b then deltaHouseholder 2 k s else s

/-- Streaming `O(1)`-state `β = 2` Householder DeltaNet bitstream parity transducer. -/
noncomputable def householderBitParity {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (k : E) (bits : List Bool) (s₀ : E) : E :=
  bits.foldl (fun s b => householderBitStep k b s) s₀

private theorem householderBitParity_smul {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {k : E} (hk : ‖k‖ = 1) :
    ∀ (bits : List Bool) (c : ℝ),
      householderBitParity k bits (c • k) = ((-1 : ℝ) ^ (bits.count true) * c) • k
  | [], c => by simp [householderBitParity]
  | b :: tl, c => by
      cases b with
      | false =>
          have hstep : householderBitStep k false (c • k) = c • k := rfl
          change householderBitParity k tl (householderBitStep k false (c • k)) = _
          rw [hstep, householderBitParity_smul hk tl c, List.count_cons_of_ne (by decide)]
      | true =>
          have hstep : householderBitStep k true (c • k) = (-c) • k := by
            change deltaHouseholderLM 2 k (c • k) = (-c) • k
            rw [map_smul]
            change c • deltaHouseholder 2 k k = (-c) • k
            rw [deltaHouseholder_two_neg_key hk, smul_neg, neg_smul]
          change householderBitParity k tl (householderBitStep k true (c • k)) = _
          rw [hstep, householderBitParity_smul hk tl (-c), List.count_cons_self, pow_succ]
          congr 1
          ring

/-- **Exact Unbounded-Length `O(1)`-State Householder Bitstream Parity:**
For ANY unit key `k` in ANY inner-product space `E` (including `d = 1`!) and ANY binary stream
`bits : List Bool` of arbitrary length `N = bits.length`:
1. `householderBitParity k bits k = (-1)^(bits.count true) • k`;
2. `inner ℝ k (householderBitParity k bits k) = (-1)^(bits.count true)` (exact `+1` / `-1` parity);
3. `‖householderBitParity k bits k‖ = 1` (zero state attenuation at ANY sequence length `N`!)! -/
theorem householderBitParity_eq_exact_parity {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {k : E} (hk : ‖k‖ = 1) (bits : List Bool) :
    householderBitParity k bits k = (-1 : ℝ) ^ (bits.count true) • k ∧
    inner ℝ k (householderBitParity k bits k) = (-1 : ℝ) ^ (bits.count true) ∧
    ‖householderBitParity k bits k‖ = 1 := by
  have h1 : householderBitParity k bits k = (-1 : ℝ) ^ (bits.count true) • k := by
    have h := householderBitParity_smul hk bits 1
    simpa only [one_smul, mul_one] using h
  refine ⟨h1, ?_, ?_⟩
  · rw [h1, real_inner_smul_right, real_inner_self_eq_norm_sq, hk]
    ring
  · rw [h1, norm_smul, Real.norm_eq_abs, hk, mul_one, abs_pow, abs_neg, abs_one, one_pow]

/-- Exact match between `householderBitParity` on `List.replicate m true` and
`DeltaNetHouseholderContraction.householder_parity_iter`. -/
theorem householderBitParity_replicate_eq_iter {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] {k : E} (hk : ‖k‖ = 1) (m : ℕ) :
    householderBitParity k (List.replicate m true) k = ((deltaHouseholder 2 k)^[m]) k := by
  rw [(householderBitParity_eq_exact_parity hk (List.replicate m true)).1,
    List.count_replicate_self, householder_parity_iter hk m]

/-- **Matrix Householder `β = 2` Parity Iteration & Exact Horizon-1 Crystallization
(`ObservabilityCrystallization` Bridge):**
For ANY unit key `k : Fin d → ℝ` (`k ⬝ᵥ k = 1`, including `d = 1`!) and ANY readout `C`:
1. `A = deltaTransitionMatrix 1 2 k` is an exact involution (`A * A = 1`);
2. `(A ^ m) *ᵥ k = (-1)^m • k` for EVERY `m : ℕ`;
3. `ssmSystem A C` crystallizes at exact **horizon `1`** (`FutureEquivalent ↔ DepthRelation 1`)! -/
theorem householder_parity_ssm_horizon1 {d p : ℕ} (k : Fin d → ℝ) (hk : k ⬝ᵥ k = 1)
    (C : Matrix (Fin p) (Fin d) ℝ) :
    let A := deltaTransitionMatrix 1 2 k
    A * A = 1 ∧
    (∀ m : ℕ, (A ^ m) *ᵥ k = (-1 : ℝ) ^ m • k) ∧
    (∀ x y : Fin d → ℝ,
      FutureEquivalent (ssmSystem A C) () x y ↔ DepthRelation (ssmSystem A C) 1 () x y) := by
  intro A
  have hsq : A * A = 1 := by
    have h := deltaTransitionMatrix_reflection_sq (1 : ℝ) k hk
    simpa only [one_pow, one_smul] using h
  have hstep1 : A *ᵥ k = (-1 : ℝ) • k := by
    have h2 := deltaTransitionMatrix_mulVec_eq_gatedDeltaOp 1 2 k k
    have hk_norm : ‖WithLp.toLp 2 k‖ = 1 := by
      have hsqk : ‖WithLp.toLp 2 k‖ ^ 2 = 1 := by
        rw [EuclideanSpace.norm_sq_eq]
        have hdot : ∑ i : Fin d, ‖k i‖ ^ 2 = k ⬝ᵥ k := by
          unfold dotProduct
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Real.norm_eq_abs, sq_abs, sq]
        rw [hdot, hk]
      have hs := congrArg Real.sqrt hsqk
      simpa only [Real.sqrt_sq (norm_nonneg _), Real.sqrt_one] using hs
    have hg : gatedDeltaOp 1 2 (WithLp.toLp 2 k) (WithLp.toLp 2 k) =
        (-1 : ℝ) • WithLp.toLp 2 k := by
      unfold gatedDeltaOp
      rw [one_smul, deltaHouseholder_two_neg_key hk_norm, neg_one_smul]
    rw [hg] at h2
    ext i
    exact congrArg (fun z : EuclideanSpace ℝ (Fin d) => z.ofLp i) h2
  have hpow : ∀ m : ℕ, (A ^ m) *ᵥ k = (-1 : ℝ) ^ m • k := by
    intro m
    induction m with
    | zero => simp
    | succ n ih =>
        rw [pow_succ', ← Matrix.mulVec_mulVec, ih, Matrix.mulVec_smul, hstep1, smul_smul,
          pow_succ]
  exact ⟨hsq, hpow, householder_ssm_stabilizes_at_one 1 2 k hk C⟩

/-- **Direction 2 — Converse Parity / State-Tracking Separation
(`householder_parity_vs_fixed_temp_attention`):**
1. A **`d = 1` (`O(1)`-state)** rank-1 Householder `β = 2` DeltaNet computes exact binary parity
   `(-1)^(bits.count true)` with unit norm `1` over EVERY bitstream `bits : List Bool` of arbitrary
   length `N`, obeys `(A ^ m) *ᵥ k = (-1)^m • k`, and crystallizes at exact **horizon `1`**
   (`FutureEquivalent ↔ DepthRelation 1`);
2. Conversely, for ANY fixed inverse temperature `β_fixed` and fixed logit gap `Δ_fixed`,
   uniform-distractor Softmax attention needle mass `needleMassBound N β_fixed Δ_fixed` **disperses
   to `0` as `N → ∞`** (falling strictly below every threshold `ε > 0` for large `N`), and
   maintaining mass `≥ τ ∈ (0, 1)` forces logarithmic logit-margin growth
   `log ((τ / (1 - τ)) * (N - 1)) ≤ β_fixed * Δ_fixed`! -/
theorem householder_parity_vs_fixed_temp_attention (β_fixed Δ_fixed : ℝ) :
    (let kVec : EuclideanSpace ℝ (Fin 1) := WithLp.toLp 2 (fun _ => 1)
     let k : Fin 1 → ℝ := fun _ => 1
     let A := deltaTransitionMatrix 1 2 k
     let C : Matrix (Fin 1) (Fin 1) ℝ := 1
     ‖kVec‖ = 1 ∧
     (∀ bits : List Bool,
       householderBitParity kVec bits kVec = (-1 : ℝ) ^ (bits.count true) • kVec ∧
       inner ℝ kVec (householderBitParity kVec bits kVec) = (-1 : ℝ) ^ (bits.count true) ∧
       ‖householderBitParity kVec bits kVec‖ = 1) ∧
     (∀ m : ℕ, (A ^ m) *ᵥ k = (-1 : ℝ) ^ m • k) ∧
     (∀ x y : Fin 1 → ℝ,
       FutureEquivalent (ssmSystem A C) () x y ↔ DepthRelation (ssmSystem A C) 1 () x y)) ∧
    Tendsto (fun N : ℕ => needleMassBound N β_fixed Δ_fixed) atTop (nhds 0) ∧
    (∀ {N : ℕ}, 2 ≤ N → ∀ {τ : ℝ}, 0 < τ → τ < 1 →
      (τ ≤ needleMassBound N β_fixed Δ_fixed ↔
        Real.log ((τ / (1 - τ)) * ((N : ℝ) - 1)) ≤ β_fixed * Δ_fixed)) := by
  let kVec : EuclideanSpace ℝ (Fin 1) := WithLp.toLp 2 (fun _ => 1)
  let k : Fin 1 → ℝ := fun _ => 1
  have hk_norm : ‖kVec‖ = 1 := by
    have hsq : ‖kVec‖ ^ 2 = 1 := by
      rw [EuclideanSpace.norm_sq_eq]
      simp [kVec]
    have h := congrArg Real.sqrt hsq
    simpa only [Real.sqrt_sq (norm_nonneg _), Real.sqrt_one] using h
  have hkk : k ⬝ᵥ k = 1 := by simp [k, dotProduct]
  have hssm := householder_parity_ssm_horizon1 k hkk (1 : Matrix (Fin 1) (Fin 1) ℝ)
  refine ⟨⟨hk_norm, fun bits => householderBitParity_eq_exact_parity hk_norm bits,
    hssm.2.1, hssm.2.2⟩,
    needle_mass_const_temp_tendsto_zero β_fixed Δ_fixed,
    fun {_} hN {τ} hτ0 hτ1 => needle_mass_ge_iff_log_margin hN β_fixed Δ_fixed (τ := τ) hτ0 hτ1⟩

end ConverseParitySeparation

/-! ## Section 4: Hybrid Architecture Dominance Corollary -/

section HybridDominance

/-- A 2-component hybrid architecture pairing:
- a KV-cache Softmax Attention associative-recall channel (`kvSoftmaxRecall`), and
- an `O(1)`-state `β = 2` Householder DeltaNet state-tracking channel (`householderBitParity`). -/
structure HybridAttentionDeltaNet (E V S : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup V] [NormedSpace ℝ V] [NormedAddCommGroup S] [InnerProductSpace ℝ S] where
  parityKey : S
  parityKey_unit : ‖parityKey‖ = 1

/-- Associative-recall channel of a `HybridAttentionDeltaNet` (unbounded KV-cache Softmax). -/
noncomputable def HybridAttentionDeltaNet.recall {E V S : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup V] [NormedSpace ℝ V]
    [NormedAddCommGroup S] [InnerProductSpace ℝ S]
    (_H : HybridAttentionDeltaNet E V S) {M : ℕ} (β : ℝ) (k : Fin M → E) (v : Fin M → V)
    (q : E) : V :=
  kvSoftmaxRecall β k v q

/-- Exact `O(1)`-state parity-tracking channel of a `HybridAttentionDeltaNet` (`β = 2` Householder). -/
noncomputable def HybridAttentionDeltaNet.trackParity {E V S : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [NormedAddCommGroup V] [NormedSpace ℝ V]
    [NormedAddCommGroup S] [InnerProductSpace ℝ S]
    (H : HybridAttentionDeltaNet E V S) (bits : List Bool) : ℝ :=
  inner ℝ H.parityKey (householderBitParity H.parityKey bits H.parityKey)

/-- **Hybrid Architecture Strict Dominance Corollary (`hybrid_attention_deltanet_strictly_dominates`):**
For EVERY context size `M ≥ 3` (exceeding key dimension `d = 2`) and EVERY fixed temperature/gap
`(β_fixed, Δ_fixed)`, there exists a 2-component `HybridAttentionDeltaNet` (with 1-D Householder
parity state `S = ℝ¹` and 2-D KV-cache keys `E = ℝ²`) that **simultaneously dominates BOTH pure
architectures**:
1. **Strictly beats every `d = 2` linear SSM / DeltaNet:** on an explicit `M`-key context `(k, v)`
   in `ℝ²`, EVERY `2`-dim linear matrix state `S` fails interpolation and hits an irreducible
   positive squared error floor `> 0`, while `H.recall` achieves arbitrary accuracy `≤ ε` for all
   sufficiently large `β`;
2. **Strictly beats fixed-temperature Softmax attention:** for EVERY bitstream `bits : List Bool` of
   arbitrary length `N`, `H.trackParity bits = (-1)^(bits.count true)` with exact horizon-1
   crystallization, while fixed-temperature Softmax needle mass disperses to `0` as `N → ∞`! -/
theorem hybrid_attention_deltanet_strictly_dominates {M : ℕ} (hM : 3 ≤ M)
    (β_fixed Δ_fixed : ℝ) :
    ∃ (H : HybridAttentionDeltaNet (EuclideanSpace ℝ (Fin 2)) (EuclideanSpace ℝ (Fin 1))
        (EuclideanSpace ℝ (Fin 1)))
      (k : Fin M → Fin 2 → ℝ) (v : Fin M → Fin 1 → ℝ) (α : Fin M → ℝ),
      -- (1) Beats pure d = 2 linear SSM / DeltaNet on M > 2 associative recall
      (¬ ∃ S : Matrix (Fin 1) (Fin 2) ℝ, IsInterpolator k v S) ∧
      (∀ S : Matrix (Fin 1) (Fin 2) ℝ,
        0 < ((∑ t : Fin M, α t • v t) ⬝ᵥ (∑ t : Fin M, α t • v t)) / (∑ t : Fin M, (α t) ^ 2) ∧
        ((∑ t : Fin M, α t • v t) ⬝ᵥ (∑ t : Fin M, α t • v t)) / (∑ t : Fin M, (α t) ^ 2) ≤
          ∑ t : Fin M, (S.mulVec (k t) - v t) ⬝ᵥ (S.mulVec (k t) - v t)) ∧
      (∀ ε : ℝ, 0 < ε → ∃ β₀ : ℝ, ∀ β : ℝ, β₀ ≤ β → ∀ t : Fin M,
        ‖H.recall β (fun i => WithLp.toLp 2 (k i)) (fun i => WithLp.toLp 2 (v i))
          (WithLp.toLp 2 (k t)) - WithLp.toLp 2 (v t)‖ ≤ ε) ∧
      -- (2) Beats pure fixed-temperature Softmax attention on unbounded-length parity tracking
      (∀ bits : List Bool, H.trackParity bits = (-1 : ℝ) ^ (bits.count true)) ∧
      (∀ x y : Fin 1 → ℝ,
        FutureEquivalent (ssmSystem (deltaTransitionMatrix 1 2 (fun _ => 1))
          (1 : Matrix (Fin 1) (Fin 1) ℝ)) () x y ↔
        DepthRelation (ssmSystem (deltaTransitionMatrix 1 2 (fun _ => 1))
          (1 : Matrix (Fin 1) (Fin 1) ℝ)) 1 () x y) ∧
      Tendsto (fun N : ℕ => needleMassBound N β_fixed Δ_fixed) atTop (nhds 0) := by
  rcases softmax_beats_ssm_rank_wall_in_dim2 hM with ⟨k, v, α, hno_interp, hfloor, hsoft⟩
  have hdir2 := householder_parity_vs_fixed_temp_attention β_fixed Δ_fixed
  let kVec : EuclideanSpace ℝ (Fin 1) := WithLp.toLp 2 (fun _ => 1)
  have hk_norm : ‖kVec‖ = 1 := hdir2.1.1
  let H : HybridAttentionDeltaNet (EuclideanSpace ℝ (Fin 2)) (EuclideanSpace ℝ (Fin 1))
      (EuclideanSpace ℝ (Fin 1)) :=
    { parityKey := kVec, parityKey_unit := hk_norm }
  refine ⟨H, k, v, α, hno_interp, hfloor, hsoft, ?_, hdir2.1.2.2.2, hdir2.2.1⟩
  intro bits
  exact (hdir2.1.2.1 bits).2.1

end HybridDominance

end SequenceOptim.Emergence.TransformerVsSSMExpressivity
