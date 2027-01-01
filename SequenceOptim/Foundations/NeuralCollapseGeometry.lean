import Mathlib
import AlgebraicInference.Foundations.ConeAndWallBall
import SequenceOptim.Foundations.ReadoutConvexityLinear
import SequenceOptim.Foundations.ReadoutConvexityPreNorm
import SequenceOptim.Foundations.ReadoutConvexityShell
import SequenceOptim.Foundations.ReadoutConvexityBiased
import SequenceOptim.Foundations.SuperpositionWelchInterference

/-!
# Neural Collapse (`NC1–NC4`) Simplex ETF Margin Optimality & Maximum Certified `topKRadius`

Machine-checked, `0 sorry` general-law formalization of the exact Euclidean geometry of Neural
Collapse (`NC1` within-class collapse, `NC2` Simplex Equiangular Tight Frame convergence, `NC3`
self-duality, `NC4` nearest-class-center equivalence) and its sharp optimality theorem inside the
`ATLAS` readout and routing stack (`ReadoutConvexity`, `TopKRouterPolytope`,
`SuperpositionWelchInterference`).

## Prior-Art Positioning (Honest Attribution)
Neural Collapse (`NC1–NC4`) was discovered and formalized in the unconstrained features / layer-peeled
literature by Papyan, Han & Donoho (PNAS 2020, `arXiv:2008.08186`), Lu & Steinerberger
(`arXiv:2012.08465`), and Su, Zhang, Tsilivis & Kempe (TMLR 2024, `arXiv:2311.07444`). This module
proves the exact geometry purely in general real inner-product spaces (`NO DATA`, arbitrary `K ≥ 2`
and `E`) and contributes the machine-checked `iff` bridge showing that `IsSimplexETF w` is the
**unique global maximizer** of the worst-class certified Euclidean robustness radius
`AlgebraicInference.Foundations.ConeAndWallBall.topKRadius` (yielding exact zero-slack open-ball membership `iff` for
`TopKCone`, `SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell`, and `NearestClassCenter`, plus an explicit
strictly smaller adversarial flip witness for every non-Simplex-ETF unit classifier).

## Theorem Roster
1. **Simplex ETF (`NC2`), Coherence/Distance Floors, Welch Bridge & Explicit Realization:**
   - `sum_unit_norm_sq_eq`, `sum_offdiag_inner_ge`, `sum_offdiag_inner_eq_neg_iff`,
     `sum_offdiag_dist_sq_eq`: exact Gram-sum and pairwise squared-distance identities for any unit
     family `w : Fin K → E`.
   - `simplex_etf_coherence_floor`, `simplex_etf_max_min_dist_sq`: for every `K ≥ 2` unit family,
     `∃ i ≠ j, -1 / (K - 1) ≤ ⟨w_i, w_j⟩` and `‖w_i - w_j‖² ≤ 2K / (K - 1)`.
   - `simplex_etf_sum_zero`, `simplex_etf_injective`, `simplex_etf_iff_all_coherence_le`,
     `simplex_etf_iff_all_dist_sq_ge`, `simplex_etf_iff_centered_and_equiangular`: complete `iff`
     characterizations of `IsSimplexETF w`.
   - `simplex_etf_matches_welchSq`: exact algebraic match
     `(-1 / (K - 1))² = SuperpositionWelchInterference.welchSq (K - 1) K`.
   - `canonicalSimplexETF`, `canonicalSimplexETF_isSimplexETF`, `exists_simplexETF`: explicit
     non-vacuous realization in `EuclideanSpace ℝ (Fin K)` for every `K ≥ 2`.
2. **`NC1` Collapse & `NC3` Self-Duality ⇒ `NC4` Nearest-Class-Center Equivalence:**
   - `nc3_implies_nc4_strict`, `nc3_implies_nc4_closed`: for equal-norm classifier rows `‖w_i‖ = R`,
     uniform bias `b`, and self-dual prototypes `μ_i = α • w_i` (`α > 0`),
     `SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell` equals `NearestClassCenter` (and closed equals closed).
   - `nc3_strictGreedyCell_eq_topKCone`, `nc3_topKCone_eq_nearestClassCenter`: exact three-way
     identity `StrictGreedyCell w (fun _ => b) i = TopKCone w {i} = NearestClassCenter (α • w) i`.
   - `nc1_nc3_collapsed_classified`, `nc1_approximate_collapse_certified`: exact classification of
     collapsed (and radius-bounded approximately collapsed) within-class features.
3. **Simplex ETF Uniquely Maximizes Certified `AlgebraicInference.Foundations.ConeAndWallBall.topKRadius`:**
   - `nc_wallDist_eq`: exact closed form `wallDist w (α • w_c) (c, j) = α √((1 - ⟨w_c, w_j⟩) / 2)`.
   - `nc_worstClassRadius_le`: for EVERY unit family `w : Fin K → E` (`K ≥ 2`, `α > 0`),
     `worstClassRadius hK w α ≤ α √(K / (2(K - 1)))`.
   - `nc_worstClassRadius_eq_iff_simplexETF`: equality holds **if and only if** `IsSimplexETF w`.
   - `nc_simplexETF_exact_certified_ball_topKCone`, `nc_simplexETF_exact_certified_ball_greedy`,
     `nc_simplexETF_exact_certified_ball_ncc`: zero-slack open-ball `iff`
     `Metric.ball (α • w_c) r ⊆ C_c ↔ r ≤ α √(K / (2(K - 1)))`.
   - `nc_non_simplexETF_adversarial_flip`: every non-Simplex-ETF unit classifier admits an explicit
     class `c` and perturbation `‖δ‖ < α √(K / (2(K - 1)))` exiting `TopKCone w {c}`.

Extent: pure `NO DATA` / `law` (arbitrary real inner-product spaces `E`, arbitrary `K ≥ 2`, symbolic
scales `α, R, b`; zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Foundations.NeuralCollapseGeometry
open VerificationKernel.Foundations.DecisionContracts
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open SequenceOptim.Foundations.ReadoutConvexityLinear
open SequenceOptim.Foundations.ReadoutConvexityPreNorm

set_option autoImplicit false

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.ConeAndWallBall
open SequenceOptim.Foundations.ReadoutConvexityLinear
open SequenceOptim.Foundations.ReadoutConvexityPreNorm
open SequenceOptim.Foundations.ReadoutConvexityShell
open SequenceOptim.Foundations.ReadoutConvexityBiased
open SequenceOptim.Foundations.SuperpositionWelchInterference

/-! ## 1. Simplex ETF (`NC2`), Coherence/Distance Optimality & Explicit Realization -/

section SimplexETF

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A `K`-class family of unit-norm vectors in `E`. -/
def IsUnitFamily {K : ℕ} (w : Fin K → E) : Prop :=
  ∀ i : Fin K, ‖w i‖ = 1

/-- The Simplex Equiangular Tight Frame (`NC2`) off-diagonal inner product `-1 / (K - 1)`. -/
noncomputable def simplexCoherence (K : ℕ) : ℝ :=
  -(1 / ((K : ℝ) - 1))

/-- The Simplex ETF squared pairwise distance `2K / (K - 1)`. -/
noncomputable def simplexDistSq (K : ℕ) : ℝ :=
  2 * (K : ℝ) / ((K : ℝ) - 1)

/-- The unit-scale Simplex ETF certified wall-distance radius `√(K / (2(K - 1)))`. -/
noncomputable def simplexRadius (K : ℕ) : ℝ :=
  Real.sqrt ((K : ℝ) / (2 * ((K : ℝ) - 1)))

/-- A unit family `w : Fin K → E` forms a Simplex Equiangular Tight Frame (`NC2`):
every vector has unit norm and every distinct pair has inner product `-1 / (K - 1)`. -/
def IsSimplexETF {K : ℕ} (w : Fin K → E) : Prop :=
  IsUnitFamily w ∧ ∀ i j : Fin K, i ≠ j → inner ℝ (w i) (w j) = simplexCoherence K

private theorem cast_sub_one_pos {K : ℕ} (hK : 2 ≤ K) : (0 : ℝ) < (K : ℝ) - 1 := by
  have h1 : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
  linarith

private theorem cast_pos_of_two_le {K : ℕ} (hK : 2 ≤ K) : (0 : ℝ) < (K : ℝ) := by
  have h1 : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
  linarith

theorem simplexRadius_pos {K : ℕ} (hK : 2 ≤ K) : 0 < simplexRadius K := by
  unfold simplexRadius
  exact Real.sqrt_pos.mpr
    (div_pos (cast_pos_of_two_le hK) (mul_pos two_pos (cast_sub_one_pos hK)))

theorem simplexRadius_sq {K : ℕ} (hK : 2 ≤ K) :
    (simplexRadius K) ^ 2 = (K : ℝ) / (2 * ((K : ℝ) - 1)) := by
  unfold simplexRadius
  exact Real.sq_sqrt (div_nonneg (cast_pos_of_two_le hK).le
    (mul_pos two_pos (cast_sub_one_pos hK)).le)

theorem norm_sub_sq_unit {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) :
    ‖u - v‖ ^ 2 = 2 * (1 - inner ℝ u v) := by
  rw [norm_sub_sq_real, hu, hv]
  ring

theorem inner_lt_one_of_unit_ne {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) (hne : u ≠ v) :
    inner ℝ u v < 1 := by
  have hpos : 0 < ‖u - v‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr (sub_ne_zero.mpr hne))
  rw [norm_sub_sq_unit hu hv] at hpos
  linarith

theorem inner_eq_one_iff_eq_of_unit {u v : E} (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) :
    inner ℝ u v = 1 ↔ u = v := by
  constructor
  · intro h
    have hsq : ‖u - v‖ ^ 2 = 0 := by
      rw [norm_sub_sq_unit hu hv, h]
      ring
    have hnorm : ‖u - v‖ = 0 := by nlinarith [norm_nonneg (u - v)]
    exact sub_eq_zero.mp (norm_eq_zero.mp hnorm)
  · rintro rfl
    rw [real_inner_self_eq_norm_sq, hu]
    norm_num

/-- Exact expansion of `‖∑_i w_i‖²` into diagonal norms `K` plus off-diagonal inner products. -/
theorem sum_unit_norm_sq_eq {K : ℕ} {w : Fin K → E} (hunit : IsUnitFamily w) :
    ‖∑ i : Fin K, w i‖ ^ 2 =
      (K : ℝ) + ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) := by
  rw [← real_inner_self_eq_norm_sq, sum_inner]
  have hsplit : ∀ i : Fin K,
      inner ℝ (w i) (∑ j : Fin K, w j) =
        1 + ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) := by
    intro i
    rw [inner_sum, ← Finset.add_sum_erase Finset.univ (fun j => inner ℝ (w i) (w j))
      (Finset.mem_univ i), real_inner_self_eq_norm_sq, hunit i]
    norm_num
  simp_rw [hsplit, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one]

/-- Off-diagonal Gram sum lower bound `∑_{i ≠ j} ⟨w_i, w_j⟩ ≥ -K`. -/
theorem sum_offdiag_inner_ge {K : ℕ} {w : Fin K → E} (hunit : IsUnitFamily w) :
    -(K : ℝ) ≤ ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) := by
  have h0 : 0 ≤ ‖∑ i : Fin K, w i‖ ^ 2 := sq_nonneg _
  rw [sum_unit_norm_sq_eq hunit] at h0
  linarith

/-- Off-diagonal Gram sum equals `-K` if and only if the family is centered (`∑_i w_i = 0`). -/
theorem sum_offdiag_inner_eq_neg_iff {K : ℕ} {w : Fin K → E} (hunit : IsUnitFamily w) :
    (∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) = -(K : ℝ)) ↔
      ∑ i : Fin K, w i = 0 := by
  constructor
  · intro h
    have hsq : ‖∑ i : Fin K, w i‖ ^ 2 = 0 := by
      rw [sum_unit_norm_sq_eq hunit, h]
      ring
    exact norm_eq_zero.mp (by nlinarith [norm_nonneg (∑ i : Fin K, w i)])
  · intro hzero
    have hsq := sum_unit_norm_sq_eq hunit
    rw [hzero, norm_zero] at hsq
    linarith

private theorem sum_offdiag_const {K : ℕ} (hK : 2 ≤ K) (c : ℝ) :
    ∑ i : Fin K, ∑ _j ∈ Finset.univ.erase i, c = (K : ℝ) * ((K : ℝ) - 1) * c := by
  have hcard : ∀ i : Fin K, ((Finset.univ.erase i).card : ℝ) = (K : ℝ) - 1 := by
    intro i
    rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
    have h1 : 1 ≤ K := by omega
    rw [Nat.cast_sub h1, Nat.cast_one]
  simp only [Finset.sum_const, nsmul_eq_mul, hcard, Finset.card_univ, Fintype.card_fin]
  ring

/-- Exact pairwise squared-distance identity:
`∑_{i ≠ j} ‖w_i - w_j‖² = 2K² - 2‖∑_i w_i‖²`. -/
theorem sum_offdiag_dist_sq_eq {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E} (hunit : IsUnitFamily w) :
    ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, ‖w i - w j‖ ^ 2 =
      2 * (K : ℝ) ^ 2 - 2 * ‖∑ i : Fin K, w i‖ ^ 2 := by
  have hterm : ∀ i j : Fin K, ‖w i - w j‖ ^ 2 = 2 - 2 * inner ℝ (w i) (w j) := by
    intro i j
    rw [norm_sub_sq_unit (hunit i) (hunit j)]
    ring
  simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum, sum_offdiag_const hK (2 : ℝ)]
  rw [sum_unit_norm_sq_eq hunit]
  ring

/-- **Simplex ETF Coherence Floor (`NC2`):** For every `K ≥ 2` unit family, there exists a distinct
pair `i ≠ j` with inner product at least `-1 / (K - 1)`. -/
theorem simplex_etf_coherence_floor {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E} (hunit : IsUnitFamily w) :
    ∃ i j : Fin K, i ≠ j ∧ simplexCoherence K ≤ inner ℝ (w i) (w j) := by
  by_contra hnot
  have hlt : ∀ i : Fin K, ∀ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) < simplexCoherence K := by
    intro i j hj
    have hne : i ≠ j := (Finset.mem_erase.mp hj).1.symm
    exact lt_of_not_ge (fun hle => hnot ⟨i, j, hne, hle⟩)
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  have hne_i : (Finset.univ : Finset (Fin K)).Nonempty :=
    Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega))
  have hne_j : ∀ i : Fin K, (Finset.univ.erase i).Nonempty := by
    intro i
    rw [← Finset.card_pos, Finset.card_erase_of_mem (Finset.mem_univ i),
      Finset.card_univ, Fintype.card_fin]
    omega
  have hsum_lt :
      ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) <
        ∑ i : Fin K, ∑ _j ∈ Finset.univ.erase i, simplexCoherence K := by
    refine Finset.sum_lt_sum_of_nonempty hne_i (fun i _ => ?_)
    exact Finset.sum_lt_sum_of_nonempty (hne_j i) (fun j hj => hlt i j hj)
  rw [sum_offdiag_const hK (simplexCoherence K)] at hsum_lt
  have hrhs : (K : ℝ) * ((K : ℝ) - 1) * simplexCoherence K = -(K : ℝ) := by
    unfold simplexCoherence
    field_simp [hKm1.ne']
  have hge := sum_offdiag_inner_ge hunit
  linarith

/-- **Simplex ETF Max-Min Pairwise Distance Ceiling (`NC2`):** For every `K ≥ 2` unit family, there
exists a distinct pair `i ≠ j` with `‖w_i - w_j‖² ≤ 2K / (K - 1)`. -/
theorem simplex_etf_max_min_dist_sq {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E} (hunit : IsUnitFamily w) :
    ∃ i j : Fin K, i ≠ j ∧ ‖w i - w j‖ ^ 2 ≤ simplexDistSq K := by
  obtain ⟨i, j, hne, hle⟩ := simplex_etf_coherence_floor hK hunit
  refine ⟨i, j, hne, ?_⟩
  rw [norm_sub_sq_unit (hunit i) (hunit j)]
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  have htarget : 2 * (1 - simplexCoherence K) = simplexDistSq K := by
    unfold simplexCoherence simplexDistSq
    field_simp [hKm1.ne']
    ring
  linarith

/-- Every Simplex ETF (`K ≥ 2`) is automatically centered: `∑_i w_i = 0`. -/
theorem simplex_etf_sum_zero {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E} (hetf : IsSimplexETF w) :
    ∑ i : Fin K, w i = 0 := by
  rw [← sum_offdiag_inner_eq_neg_iff hetf.1]
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  have hsum :
      ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) =
        ∑ i : Fin K, ∑ _j ∈ Finset.univ.erase i, simplexCoherence K := by
    refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j hj => ?_))
    exact hetf.2 i j (Finset.mem_erase.mp hj).1.symm
  rw [hsum, sum_offdiag_const hK (simplexCoherence K)]
  unfold simplexCoherence
  field_simp [hKm1.ne']

/-- Every Simplex ETF (`K ≥ 2`) consists of pairwise distinct vectors. -/
theorem simplex_etf_injective {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E} (hetf : IsSimplexETF w) :
    Function.Injective w := by
  intro i j hij
  by_contra hne
  have h1 : inner ℝ (w i) (w j) = 1 :=
    (inner_eq_one_iff_eq_of_unit (hetf.1 i) (hetf.1 j)).mpr hij
  have h2 : inner ℝ (w i) (w j) = simplexCoherence K := hetf.2 i j hne
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  have hneg : simplexCoherence K < 0 := by
    unfold simplexCoherence
    exact neg_lt_zero.mpr (div_pos one_pos hKm1)
  linarith

/-- **Exact Coherence-Bound `iff` Characterization of `IsSimplexETF`:** A unit family achieves
`⟨w_i, w_j⟩ ≤ -1 / (K - 1)` for all `i ≠ j` if and only if it is a Simplex ETF. -/
theorem simplex_etf_iff_all_coherence_le {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E}
    (hunit : IsUnitFamily w) :
    (∀ i j : Fin K, i ≠ j → inner ℝ (w i) (w j) ≤ simplexCoherence K) ↔ IsSimplexETF w := by
  constructor
  · intro hall
    refine ⟨hunit, ?_⟩
    have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
    have hconst :
        ∑ i : Fin K, ∑ _j ∈ Finset.univ.erase i, simplexCoherence K = -(K : ℝ) := by
      rw [sum_offdiag_const hK (simplexCoherence K)]
      unfold simplexCoherence
      field_simp [hKm1.ne']
    have hsum_le :
        ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) ≤ -(K : ℝ) := by
      rw [← hconst]
      refine Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j hj => ?_))
      exact hall i j (Finset.mem_erase.mp hj).1.symm
    have hsum_eq :
        ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) =
          ∑ i : Fin K, ∑ _j ∈ Finset.univ.erase i, simplexCoherence K := by
      linarith [sum_offdiag_inner_ge hunit]
    have houter : ∀ i : Fin K,
        ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) =
          ∑ _j ∈ Finset.univ.erase i, simplexCoherence K := by
      have hle_row : ∀ i ∈ (Finset.univ : Finset (Fin K)),
          ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) ≤
            ∑ _j ∈ Finset.univ.erase i, simplexCoherence K := fun i _ =>
        Finset.sum_le_sum (fun j hj => hall i j (Finset.mem_erase.mp hj).1.symm)
      intro i
      exact (Finset.sum_eq_sum_iff_of_le hle_row).mp hsum_eq i (Finset.mem_univ i)
    intro i j hne
    have hle_entry : ∀ l ∈ Finset.univ.erase i, inner ℝ (w i) (w l) ≤ simplexCoherence K :=
      fun l hl => hall i l (Finset.mem_erase.mp hl).1.symm
    exact (Finset.sum_eq_sum_iff_of_le hle_entry).mp (houter i) j
      (Finset.mem_erase.mpr ⟨hne.symm, Finset.mem_univ j⟩)
  · intro hetf i j hne
    exact (hetf.2 i j hne).le

/-- **Exact Pairwise-Distance `iff` Characterization of `IsSimplexETF`:** A unit family achieves
`‖w_i - w_j‖² ≥ 2K / (K - 1)` for all `i ≠ j` if and only if it is a Simplex ETF. -/
theorem simplex_etf_iff_all_dist_sq_ge {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E}
    (hunit : IsUnitFamily w) :
    (∀ i j : Fin K, i ≠ j → simplexDistSq K ≤ ‖w i - w j‖ ^ 2) ↔ IsSimplexETF w := by
  rw [← simplex_etf_iff_all_coherence_le hK hunit]
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  have htarget : 2 * (1 - simplexCoherence K) = simplexDistSq K := by
    unfold simplexCoherence simplexDistSq
    field_simp [hKm1.ne']
    ring
  constructor <;> intro h i j hne
  · have hdist := h i j hne
    rw [norm_sub_sq_unit (hunit i) (hunit j)] at hdist
    linarith
  · have hcoh := h i j hne
    rw [norm_sub_sq_unit (hunit i) (hunit j)]
    linarith

/-- **Centered + Equiangular `iff` Simplex ETF (`NC2`):** A unit family is a Simplex ETF if and
only if it is centered (`∑_i w_i = 0`) and equiangular (`∃ c, ∀ i ≠ j, ⟨w_i, w_j⟩ = c`). -/
theorem simplex_etf_iff_centered_and_equiangular {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E}
    (hunit : IsUnitFamily w) :
    IsSimplexETF w ↔
      (∑ i : Fin K, w i = 0) ∧ ∃ c : ℝ, ∀ i j : Fin K, i ≠ j → inner ℝ (w i) (w j) = c := by
  constructor
  · intro hetf
    exact ⟨simplex_etf_sum_zero hK hetf, simplexCoherence K, hetf.2⟩
  · rintro ⟨hzero, c, hequi⟩
    have hsum : ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) = -(K : ℝ) :=
      (sum_offdiag_inner_eq_neg_iff hunit).mpr hzero
    have hsum_c :
        ∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, inner ℝ (w i) (w j) =
          (K : ℝ) * ((K : ℝ) - 1) * c := by
      rw [← sum_offdiag_const hK c]
      refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j hj => ?_))
      exact hequi i j (Finset.mem_erase.mp hj).1.symm
    have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_two_le hK
    have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
    have hc : c = simplexCoherence K := by
      unfold simplexCoherence
      have hmul : (K : ℝ) * ((K : ℝ) - 1) * c = -(K : ℝ) := by linarith
      field_simp [hKm1.ne']
      nlinarith
    exact ⟨hunit, fun i j hne => (hequi i j hne).trans hc⟩

/-- **Direct Bridge to `SuperpositionWelchInterference`:** In the `(K - 1)`-dimensional centered
subspace, the squared Simplex ETF coherence `(-1 / (K - 1))²` equals the exact Welch bound
`SuperpositionWelchInterference.welchSq (K - 1) K`. -/
theorem simplex_etf_matches_welchSq {K : ℕ} (hK : 2 ≤ K) :
    (simplexCoherence K) ^ 2 = SuperpositionWelchInterference.welchSq (K - 1) K := by
  unfold simplexCoherence SuperpositionWelchInterference.welchSq
  have h1 : 1 ≤ K := by omega
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  rw [Nat.cast_sub h1, Nat.cast_one]
  field_simp [hKm1.ne']
  ring

/-- Explicit canonical Simplex ETF realization in `ℝ^K` (living in the `(K - 1)`-dimensional
zero-sum hyperplane): `v_i = √(K / (K - 1)) (e_i - (1/K) ∑_j e_j)`. -/
noncomputable def canonicalSimplexETF (K : ℕ) (i : Fin K) : EuclideanSpace ℝ (Fin K) :=
  Real.sqrt ((K : ℝ) / ((K : ℝ) - 1)) •
    (EuclideanSpace.single i (1 : ℝ) -
      ((K : ℝ)⁻¹) • ∑ j : Fin K, EuclideanSpace.single j (1 : ℝ))

private theorem inner_single_one {K : ℕ} (i j : Fin K) :
    inner ℝ (EuclideanSpace.single i (1 : ℝ)) (EuclideanSpace.single j (1 : ℝ)) =
      if i = j then (1 : ℝ) else 0 := by
  rw [EuclideanSpace.inner_single_left]
  simp [PiLp.single_apply]

private theorem inner_single_sum_ones {K : ℕ} (i : Fin K) :
    inner ℝ (EuclideanSpace.single i (1 : ℝ)) (∑ j : Fin K, EuclideanSpace.single j (1 : ℝ)) = 1 := by
  rw [inner_sum]
  simp_rw [inner_single_one]
  simp

private theorem inner_sum_ones_self (K : ℕ) :
    inner ℝ (∑ j : Fin K, EuclideanSpace.single j (1 : ℝ))
      (∑ l : Fin K, EuclideanSpace.single l (1 : ℝ)) = (K : ℝ) := by
  rw [sum_inner]
  simp_rw [inner_single_sum_ones]
  simp

/-- Exact Gram matrix of `canonicalSimplexETF K`: `1` on the diagonal and `-1 / (K - 1)` off it. -/
theorem canonicalSimplexETF_inner {K : ℕ} (hK : 2 ≤ K) (i j : Fin K) :
    inner ℝ (canonicalSimplexETF K i) (canonicalSimplexETF K j) =
      if i = j then 1 else simplexCoherence K := by
  unfold canonicalSimplexETF simplexCoherence
  have hKpos : (0 : ℝ) < (K : ℝ) := cast_pos_of_two_le hK
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  let s : EuclideanSpace ℝ (Fin K) := ∑ l : Fin K, EuclideanSpace.single l (1 : ℝ)
  have h1 : inner ℝ (EuclideanSpace.single i (1 : ℝ)) s = 1 := inner_single_sum_ones i
  have h2 : inner ℝ s (EuclideanSpace.single j (1 : ℝ)) = 1 := by
    rw [real_inner_comm]
    exact inner_single_sum_ones j
  have h3 : inner ℝ s s = (K : ℝ) := inner_sum_ones_self K
  rw [real_inner_smul_left, real_inner_smul_right]
  have hscale :
      Real.sqrt ((K : ℝ) / ((K : ℝ) - 1)) * Real.sqrt ((K : ℝ) / ((K : ℝ) - 1)) =
        (K : ℝ) / ((K : ℝ) - 1) :=
    Real.mul_self_sqrt (div_nonneg hKpos.le hKm1.le)
  have hexp :
      inner ℝ (EuclideanSpace.single i (1 : ℝ) - (K : ℝ)⁻¹ • s)
        (EuclideanSpace.single j (1 : ℝ) - (K : ℝ)⁻¹ • s) =
        (if i = j then (1 : ℝ) else 0) - (K : ℝ)⁻¹ := by
    rw [inner_sub_left, inner_sub_right, inner_sub_right,
      real_inner_smul_left, real_inner_smul_right, real_inner_smul_left, real_inner_smul_right,
      inner_single_one, h1, h2, h3]
    field_simp [hKpos.ne']
    ring
  change Real.sqrt ((K : ℝ) / ((K : ℝ) - 1)) *
      (Real.sqrt ((K : ℝ) / ((K : ℝ) - 1)) *
        inner ℝ (EuclideanSpace.single i (1 : ℝ) - (K : ℝ)⁻¹ • s)
          (EuclideanSpace.single j (1 : ℝ) - (K : ℝ)⁻¹ • s)) = _
  rw [← mul_assoc, hscale, hexp]
  split_ifs with hij
  · field_simp [hKpos.ne', hKm1.ne']
  · field_simp [hKpos.ne', hKm1.ne']
    ring

/-- Non-vacuous realization: `canonicalSimplexETF K` is a Simplex ETF for every `K ≥ 2`. -/
theorem canonicalSimplexETF_isSimplexETF {K : ℕ} (hK : 2 ≤ K) :
    IsSimplexETF (canonicalSimplexETF K) := by
  refine ⟨?_, ?_⟩
  · intro i
    have hsq : ‖canonicalSimplexETF K i‖ ^ 2 = 1 := by
      rw [← real_inner_self_eq_norm_sq, canonicalSimplexETF_inner hK i i, if_pos rfl]
    nlinarith [norm_nonneg (canonicalSimplexETF K i)]
  · intro i j hne
    rw [canonicalSimplexETF_inner hK i j, if_neg hne]

theorem canonicalSimplexETF_sum_zero {K : ℕ} (hK : 2 ≤ K) :
    ∑ i : Fin K, canonicalSimplexETF K i = 0 :=
  simplex_etf_sum_zero hK (canonicalSimplexETF_isSimplexETF hK)

/-- Explicit existence of a centered Simplex ETF for every number of classes `K ≥ 2`. -/
theorem exists_simplexETF {K : ℕ} (hK : 2 ≤ K) :
    ∃ w : Fin K → EuclideanSpace ℝ (Fin K),
      IsSimplexETF w ∧ ∑ i : Fin K, w i = 0 :=
  ⟨canonicalSimplexETF K, canonicalSimplexETF_isSimplexETF hK, canonicalSimplexETF_sum_zero hK⟩

end SimplexETF

/-! ## 2. `NC1` Collapse & `NC3` Self-Duality ⇒ `NC4` Nearest-Class-Center Equivalence -/

section SelfDualityNCC

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {ι : Type*}

/-- Strict Nearest-Class-Center (Voronoi) cell of prototype `μ i`. -/
def NearestClassCenter (μ : ι → E) (i : ι) : Set E :=
  {x : E | ∀ j : ι, j ≠ i → ‖x - μ i‖ < ‖x - μ j‖}

/-- Closed Nearest-Class-Center (Voronoi) cell of prototype `μ i`. -/
def ClosedNearestClassCenter (μ : ι → E) (i : ι) : Set E :=
  {x : E | ∀ j : ι, ‖x - μ i‖ ≤ ‖x - μ j‖}

/-- `NC1` exact within-class variability collapse: every sample representation `h c n` of class `c`
collapses onto the class prototype `μ c`. -/
def IsNC1Collapsed {K m : ℕ} (h : Fin K → Fin m → E) (μ : Fin K → E) : Prop :=
  ∀ c : Fin K, ∀ n : Fin m, h c n = μ c

/-- `NC3` self-duality: class prototypes are a positive scalar multiple `α • w i` of the classifier
rows `w i`. -/
def IsNC3SelfDual (w μ : ι → E) (α : ℝ) : Prop :=
  0 < α ∧ ∀ i : ι, μ i = α • w i

theorem norm_sub_lt_iff_inner_gt {x u v : E} (hnorm : ‖u‖ = ‖v‖) :
    ‖x - u‖ < ‖x - v‖ ↔ inner ℝ v x < inner ℝ u x := by
  have hsq : ‖x - u‖ < ‖x - v‖ ↔ ‖x - u‖ ^ 2 < ‖x - v‖ ^ 2 := by
    constructor
    · intro h
      nlinarith [norm_nonneg (x - u), norm_nonneg (x - v)]
    · intro h
      nlinarith [norm_nonneg (x - u), norm_nonneg (x - v)]
  rw [hsq, norm_sub_sq_real, norm_sub_sq_real, hnorm, real_inner_comm x u, real_inner_comm x v]
  constructor <;> intro h <;> linarith

theorem norm_sub_le_iff_inner_ge {x u v : E} (hnorm : ‖u‖ = ‖v‖) :
    ‖x - u‖ ≤ ‖x - v‖ ↔ inner ℝ v x ≤ inner ℝ u x := by
  have hsq : ‖x - u‖ ≤ ‖x - v‖ ↔ ‖x - u‖ ^ 2 ≤ ‖x - v‖ ^ 2 := by
    constructor
    · intro h
      nlinarith [norm_nonneg (x - u), norm_nonneg (x - v)]
    · intro h
      nlinarith [norm_nonneg (x - u), norm_nonneg (x - v)]
  rw [hsq, norm_sub_sq_real, norm_sub_sq_real, hnorm, real_inner_comm x u, real_inner_comm x v]
  constructor <;> intro h <;> linarith

/-- **`NC3 ⇒ NC4` (Strict Equivalence with `SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell`):**
Under equal-norm classifier rows `‖w_i‖ = R`, uniform bias `b`, and self-dual prototypes
`μ_i = α • w_i` (`α > 0`), the strict linear classifier cell is identically the strict
Nearest-Class-Center Voronoi cell. -/
theorem nc3_implies_nc4_strict (w : ι → E) (R b α : ℝ)
    (hnorm : ∀ i : ι, ‖w i‖ = R) (hα : 0 < α) (i : ι) :
    SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell w (fun _ => b) i =
      NearestClassCenter (fun j => α • w j) i := by
  ext x
  simp only [SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell, ReadoutConvexity.logit, NearestClassCenter,
    Set.mem_setOf_eq]
  refine forall₂_congr (fun j _ => ?_)
  have hne : ‖α • w i‖ = ‖α • w j‖ := by
    simp only [norm_smul, hnorm i, hnorm j]
  rw [norm_sub_lt_iff_inner_gt hne, real_inner_smul_left, real_inner_smul_left]
  constructor <;> intro h
  · exact mul_lt_mul_of_pos_left (by linarith) hα
  · have hlt := (mul_lt_mul_iff_right₀ hα).mp h
    linarith

/-- **`NC3 ⇒ NC4` (Closed Equivalence with `SequenceOptim.Foundations.ReadoutConvexityLinear.ClosedGreedyCell`):**
Under equal-norm classifier rows, uniform bias, and self-dual prototypes, the closed linear greedy
cell is identically the closed Nearest-Class-Center Voronoi cell. -/
theorem nc3_implies_nc4_closed (w : ι → E) (R b α : ℝ)
    (hnorm : ∀ i : ι, ‖w i‖ = R) (hα : 0 < α) (i : ι) :
    SequenceOptim.Foundations.ReadoutConvexityLinear.ClosedGreedyCell w (fun _ => b) i =
      ClosedNearestClassCenter (fun j => α • w j) i := by
  ext x
  simp only [SequenceOptim.Foundations.ReadoutConvexityLinear.ClosedGreedyCell, ReadoutConvexity.logit, ClosedNearestClassCenter,
    Set.mem_setOf_eq]
  refine forall_congr' (fun j => ?_)
  have hne : ‖α • w i‖ = ‖α • w j‖ := by
    simp only [norm_smul, hnorm i, hnorm j]
  rw [norm_sub_le_iff_inner_ge hne, real_inner_smul_left, real_inner_smul_left]
  constructor <;> intro h
  · exact mul_le_mul_of_nonneg_left (by linarith) hα.le
  · have hle := (mul_le_mul_iff_right₀ hα).mp h
    linarith

/-- Uniform-bias `SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell` equals the Top-1 `AlgebraicInference.Foundations.ConeAndWallBall.TopKCone`. -/
theorem nc3_strictGreedyCell_eq_topKCone (w : ι → E) (b : ℝ) (i : ι) :
    SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell w (fun _ => b) i = AlgebraicInference.Foundations.ConeAndWallBall.TopKCone w {i} := by
  ext x
  simp only [SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell, ReadoutConvexity.logit,
    AlgebraicInference.Foundations.ConeAndWallBall.TopKCone, Set.mem_setOf_eq, Finset.mem_singleton]
  constructor
  · intro h a ha j hj
    subst ha
    rw [inner_sub_left]
    have := h j hj
    linarith
  · intro h j hj
    have := h i rfl j hj
    rw [inner_sub_left] at this
    linarith

/-- Under equal-norm rows and self-duality (`α > 0`), the Top-1 `TopKCone` equals `NearestClassCenter`. -/
theorem nc3_topKCone_eq_nearestClassCenter (w : ι → E) (R α : ℝ)
    (hnorm : ∀ i : ι, ‖w i‖ = R) (hα : 0 < α) (i : ι) :
    AlgebraicInference.Foundations.ConeAndWallBall.TopKCone w {i} = NearestClassCenter (fun j => α • w j) i := by
  rw [← nc3_strictGreedyCell_eq_topKCone w 0 i]
  exact nc3_implies_nc4_strict w R 0 α hnorm hα i

end SelfDualityNCC

/-! ## 3. Simplex ETF Uniquely Maximizes Certified `AlgebraicInference.Foundations.ConeAndWallBall.topKRadius` -/

section TopKRadiusOptimality

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- For `K ≥ 2`, every singleton Top-1 subset `{c} ⊆ Fin K` has at least one rival wall pair. -/
theorem singleton_wallPairs_nonempty {K : ℕ} (hK : 2 ≤ K) (c : Fin K) :
    (AlgebraicInference.Foundations.ConeAndWallBall.wallPairs ({c} : Finset (Fin K))).Nonempty := by
  apply AlgebraicInference.Foundations.ConeAndWallBall.wallPairs_nonempty_of_card
  · simp
  · simp only [Finset.card_singleton, Fintype.card_fin]
    omega

/-- A self-dual prototype `α • w c` (`α > 0`, unit `w`) lies in `TopKCone w {c}` if and only if
no other class row collides with `w c`. -/
theorem nc_prototype_mem_topKCone_iff {K : ℕ} {w : Fin K → E} (hunit : IsUnitFamily w)
    {α : ℝ} (hα : 0 < α) (c : Fin K) :
    α • w c ∈ AlgebraicInference.Foundations.ConeAndWallBall.TopKCone w {c} ↔ ∀ j : Fin K, j ≠ c → w j ≠ w c := by
  simp only [AlgebraicInference.Foundations.ConeAndWallBall.TopKCone, Set.mem_setOf_eq, Finset.mem_singleton]
  constructor
  · intro h j hj hEq
    have hpos := h c rfl j hj
    rw [hEq, sub_self, inner_zero_left] at hpos
    exact lt_irrefl 0 hpos
  · intro hne a ha j hj
    rw [ha]
    rw [real_inner_smul_right, inner_sub_left, real_inner_self_eq_norm_sq, hunit c, one_pow]
    have hlt : inner ℝ (w j) (w c) < 1 :=
      inner_lt_one_of_unit_ne (hunit j) (hunit c) (hne j hj)
    exact mul_pos hα (by linarith)

/-- Exact closed form for the Euclidean wall distance from a self-dual prototype `α • w c` to the
`(c, j)` decision boundary: `wallDist w (α • w c) (c, j) = α √((1 - ⟨w_c, w_j⟩) / 2)`. -/
theorem nc_wallDist_eq {K : ℕ} {w : Fin K → E} (hunit : IsUnitFamily w)
    (α : ℝ) {c j : Fin K} (hne : w c ≠ w j) :
    AlgebraicInference.Foundations.ConeAndWallBall.wallDist w (α • w c) (c, j) =
      α * Real.sqrt ((1 - inner ℝ (w c) (w j)) / 2) := by
  unfold AlgebraicInference.Foundations.ConeAndWallBall.wallDist
  have hlt : inner ℝ (w c) (w j) < 1 := inner_lt_one_of_unit_ne (hunit c) (hunit j) hne
  have hgap_pos : 0 < 1 - inner ℝ (w c) (w j) := by linarith
  have hnum : inner ℝ (w c - w j) (α • w c) = α * (1 - inner ℝ (w c) (w j)) := by
    rw [real_inner_smul_right, inner_sub_left, real_inner_self_eq_norm_sq, hunit c,
      real_inner_comm (w j) (w c)]
    ring
  have hden : ‖w c - w j‖ = Real.sqrt (2 * (1 - inner ℝ (w c) (w j))) := by
    rw [← norm_sub_sq_unit (hunit c) (hunit j), Real.sqrt_sq (norm_nonneg _)]
  have hden_pos : 0 < Real.sqrt (2 * (1 - inner ℝ (w c) (w j))) :=
    Real.sqrt_pos.mpr (by linarith)
  rw [hnum, hden, mul_div_assoc]
  congr 1
  have hlhs_nn : 0 ≤ (1 - inner ℝ (w c) (w j)) / Real.sqrt (2 * (1 - inner ℝ (w c) (w j))) :=
    div_nonneg hgap_pos.le hden_pos.le
  have hrhs_nn : 0 ≤ Real.sqrt ((1 - inner ℝ (w c) (w j)) / 2) := Real.sqrt_nonneg _
  have hsq :
      ((1 - inner ℝ (w c) (w j)) / Real.sqrt (2 * (1 - inner ℝ (w c) (w j)))) ^ 2 =
        (Real.sqrt ((1 - inner ℝ (w c) (w j)) / 2)) ^ 2 := by
    rw [div_pow, Real.sq_sqrt (by linarith), Real.sq_sqrt (by linarith)]
    field_simp [hgap_pos.ne']
  nlinarith

/-- If two class rows collide (`w c = w j`), the wall distance degenerates to `0`. -/
theorem nc_wallDist_eq_zero_of_eq {K : ℕ} {w : Fin K → E} {α : ℝ} {c j : Fin K}
    (heq : w c = w j) :
    AlgebraicInference.Foundations.ConeAndWallBall.wallDist w (α • w c) (c, j) = 0 := by
  unfold AlgebraicInference.Foundations.ConeAndWallBall.wallDist
  simp [heq]

/-- Worst-class certified Euclidean robustness radius across all `K` self-dual prototypes:
`min_{c : Fin K} topKRadius w {c} _ (α • w c)`. -/
noncomputable def worstClassRadius {K : ℕ} (hK : 2 ≤ K) (w : Fin K → E) (α : ℝ) : ℝ :=
  Finset.univ.inf'
    (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega)))
    (fun c : Fin K =>
      AlgebraicInference.Foundations.ConeAndWallBall.topKRadius w {c} (singleton_wallPairs_nonempty hK c) (α • w c))

/-- Every wall distance `wallDist w (α • w c) (c, j)` (`j ≠ c`) upper-bounds `worstClassRadius`. -/
theorem worstClassRadius_le_wallDist {K : ℕ} (hK : 2 ≤ K) (w : Fin K → E) (α : ℝ)
    {c j : Fin K} (hne : j ≠ c) :
    worstClassRadius hK w α ≤ AlgebraicInference.Foundations.ConeAndWallBall.wallDist w (α • w c) (c, j) := by
  have h1 : worstClassRadius hK w α ≤
      AlgebraicInference.Foundations.ConeAndWallBall.topKRadius w {c} (singleton_wallPairs_nonempty hK c) (α • w c) :=
    Finset.inf'_le _ (Finset.mem_univ c)
  have hp : (c, j) ∈ AlgebraicInference.Foundations.ConeAndWallBall.wallPairs ({c} : Finset (Fin K)) := by
    rw [AlgebraicInference.Foundations.ConeAndWallBall.mem_wallPairs_iff]
    exact ⟨Finset.mem_singleton_self c, fun h => hne (Finset.mem_singleton.mp h)⟩
  have h2 : AlgebraicInference.Foundations.ConeAndWallBall.topKRadius w {c} (singleton_wallPairs_nonempty hK c) (α • w c) ≤
      AlgebraicInference.Foundations.ConeAndWallBall.wallDist w (α • w c) (c, j) :=
    Finset.inf'_le (AlgebraicInference.Foundations.ConeAndWallBall.wallDist w (α • w c)) hp
  exact le_trans h1 h2

/-- **Universal Certified-Radius Ceiling (`NC2 × TopKRouterPolytope`):**
For EVERY `K ≥ 2` unit classifier family `w : Fin K → E` and scale `α > 0`, the worst-class
certified `AlgebraicInference.Foundations.ConeAndWallBall.topKRadius` cannot exceed the Simplex ETF radius
`α * √(K / (2(K - 1)))`. -/
theorem nc_worstClassRadius_le {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E} (hunit : IsUnitFamily w)
    {α : ℝ} (hα : 0 < α) :
    worstClassRadius hK w α ≤ α * simplexRadius K := by
  obtain ⟨i, j, hne, hcoh⟩ := simplex_etf_coherence_floor hK hunit
  have hle_wd := worstClassRadius_le_wallDist hK w α hne.symm
  by_cases heq : w i = w j
  · rw [nc_wallDist_eq_zero_of_eq heq] at hle_wd
    exact le_trans hle_wd (mul_pos hα (simplexRadius_pos hK)).le
  · rw [nc_wallDist_eq hunit α heq] at hle_wd
    refine le_trans hle_wd (mul_le_mul_of_nonneg_left ?_ hα.le)
    unfold simplexRadius
    apply Real.sqrt_le_sqrt
    have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
    have htarget : (1 - simplexCoherence K) / 2 = (K : ℝ) / (2 * ((K : ℝ) - 1)) := by
      unfold simplexCoherence
      field_simp [hKm1.ne']
      ring
    linarith

/-- For a Simplex ETF, every single class `c` achieves the exact certified radius
`α * √(K / (2(K - 1)))`. -/
theorem nc_simplexETF_topKRadius_eq {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E} (hetf : IsSimplexETF w)
    (α : ℝ) (c : Fin K) :
    AlgebraicInference.Foundations.ConeAndWallBall.topKRadius w {c} (singleton_wallPairs_nonempty hK c) (α • w c) =
      α * simplexRadius K := by
  have hinj := simplex_etf_injective hK hetf
  have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
  have htarget : (1 - simplexCoherence K) / 2 = (K : ℝ) / (2 * ((K : ℝ) - 1)) := by
    unfold simplexCoherence
    field_simp [hKm1.ne']
    ring
  have hwd : ∀ p ∈ AlgebraicInference.Foundations.ConeAndWallBall.wallPairs ({c} : Finset (Fin K)),
      AlgebraicInference.Foundations.ConeAndWallBall.wallDist w (α • w c) p = α * simplexRadius K := by
    intro p hp
    rw [AlgebraicInference.Foundations.ConeAndWallBall.mem_wallPairs_iff, Finset.mem_singleton, Finset.mem_singleton] at hp
    rcases p with ⟨a, j⟩
    dsimp only at hp
    rcases hp with ⟨hac, hjc⟩
    rw [hac]
    have hne_w : w c ≠ w j := fun h => hjc (hinj h).symm
    rw [nc_wallDist_eq hetf.1 α hne_w, hetf.2 c j (Ne.symm hjc), htarget]
    rfl
  apply le_antisymm
  · obtain ⟨p, hp⟩ := singleton_wallPairs_nonempty hK c
    calc AlgebraicInference.Foundations.ConeAndWallBall.topKRadius w {c} (singleton_wallPairs_nonempty hK c) (α • w c)
        ≤ AlgebraicInference.Foundations.ConeAndWallBall.wallDist w (α • w c) p := Finset.inf'_le _ hp
      _ = α * simplexRadius K := hwd p hp
  · unfold AlgebraicInference.Foundations.ConeAndWallBall.topKRadius
    rw [Finset.le_inf'_iff]
    intro p hp
    exact (hwd p hp).ge

/-- **Unique Global Maximality of Simplex ETF (`iff`):**
A unit classifier family `w : Fin K → E` (`K ≥ 2`, `α > 0`) achieves the maximum possible
worst-class certified `AlgebraicInference.Foundations.ConeAndWallBall.topKRadius` `α * √(K / (2(K - 1)))` **if and only if**
`w` is a Simplex ETF (`NC2`). -/
theorem nc_worstClassRadius_eq_iff_simplexETF {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E}
    (hunit : IsUnitFamily w) {α : ℝ} (hα : 0 < α) :
    worstClassRadius hK w α = α * simplexRadius K ↔ IsSimplexETF w := by
  constructor
  · intro heq
    rw [← simplex_etf_iff_all_coherence_le hK hunit]
    intro i j hne
    have hle : α * simplexRadius K ≤ AlgebraicInference.Foundations.ConeAndWallBall.wallDist w (α • w i) (i, j) := by
      rw [← heq]
      exact worstClassRadius_le_wallDist hK w α hne.symm
    have hpos : 0 < α * simplexRadius K := mul_pos hα (simplexRadius_pos hK)
    have hne_w : w i ≠ w j := by
      intro hw
      rw [nc_wallDist_eq_zero_of_eq hw] at hle
      linarith
    rw [nc_wallDist_eq hunit α hne_w] at hle
    have hsqrt_le : simplexRadius K ≤ Real.sqrt ((1 - inner ℝ (w i) (w j)) / 2) :=
      (mul_le_mul_iff_right₀ hα).mp hle
    have hsq_le : (simplexRadius K) ^ 2 ≤ (Real.sqrt ((1 - inner ℝ (w i) (w j)) / 2)) ^ 2 := by
      nlinarith [simplexRadius_pos hK, Real.sqrt_nonneg ((1 - inner ℝ (w i) (w j)) / 2)]
    have hgap_nn : 0 ≤ (1 - inner ℝ (w i) (w j)) / 2 := by
      have hlt := inner_lt_one_of_unit_ne (hunit i) (hunit j) hne_w
      linarith
    rw [simplexRadius_sq hK, Real.sq_sqrt hgap_nn] at hsq_le
    have hKm1 : (0 : ℝ) < (K : ℝ) - 1 := cast_sub_one_pos hK
    have htarget : (1 - simplexCoherence K) / 2 = (K : ℝ) / (2 * ((K : ℝ) - 1)) := by
      unfold simplexCoherence
      field_simp [hKm1.ne']
      ring
    linarith
  · intro hetf
    apply le_antisymm (nc_worstClassRadius_le hK hunit hα)
    unfold worstClassRadius
    rw [Finset.le_inf'_iff]
    intro c _
    exact (nc_simplexETF_topKRadius_eq hK hetf α c).ge

/-- **Zero-Slack Certified Open-Ball `iff` for Simplex ETF (`TopKCone`):**
Every open perturbation ball `Metric.ball (α • w c) r` stays inside `TopKCone w {c}` if and only if
`r ≤ α * √(K / (2(K - 1)))`. -/
theorem nc_simplexETF_exact_certified_ball_topKCone {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E}
    (hetf : IsSimplexETF w) {α : ℝ} (hα : 0 < α) (c : Fin K) (r : ℝ) :
    Metric.ball (α • w c) r ⊆ AlgebraicInference.Foundations.ConeAndWallBall.TopKCone w {c} ↔ r ≤ α * simplexRadius K := by
  have hmem : α • w c ∈ AlgebraicInference.Foundations.ConeAndWallBall.TopKCone w {c} :=
    (nc_prototype_mem_topKCone_iff hetf.1 hα c).mpr
      (fun j hj hEq => hj (simplex_etf_injective hK hetf hEq))
  rw [AlgebraicInference.Foundations.ConeAndWallBall.topk_metric_ball_iff (singleton_wallPairs_nonempty hK c) hmem r,
    nc_simplexETF_topKRadius_eq hK hetf α c]

/-- **Zero-Slack Certified Open-Ball `iff` for Simplex ETF (`SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell`):** -/
theorem nc_simplexETF_exact_certified_ball_greedy {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E}
    (hetf : IsSimplexETF w) {α : ℝ} (hα : 0 < α) (b : ℝ) (c : Fin K) (r : ℝ) :
    Metric.ball (α • w c) r ⊆ SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell w (fun _ => b) c ↔
      r ≤ α * simplexRadius K := by
  rw [nc3_strictGreedyCell_eq_topKCone w b c]
  exact nc_simplexETF_exact_certified_ball_topKCone hK hetf hα c r

/-- **Zero-Slack Certified Open-Ball `iff` for Simplex ETF (`NearestClassCenter`):** -/
theorem nc_simplexETF_exact_certified_ball_ncc {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E}
    (hetf : IsSimplexETF w) {α : ℝ} (hα : 0 < α) (c : Fin K) (r : ℝ) :
    Metric.ball (α • w c) r ⊆ NearestClassCenter (fun j => α • w j) c ↔
      r ≤ α * simplexRadius K := by
  rw [← nc3_topKCone_eq_nearestClassCenter w 1 α hetf.1 hα c]
  exact nc_simplexETF_exact_certified_ball_topKCone hK hetf hα c r

/-- **Approximate `NC1` Collapse Certification:** Under `NC2` (Simplex ETF) + `NC3` (self-duality),
any sample feature `h` whose distance to its class prototype `μ c = α • w c` is strictly less than
`α * √(K / (2(K - 1)))` is strictly classified as class `c` by the linear classifier, the Top-1
router, and the Nearest-Class-Center rule simultaneously. -/
theorem nc1_approximate_collapse_certified {K : ℕ} (hK : 2 ≤ K) {w μ : Fin K → E}
    (hetf : IsSimplexETF w) {α : ℝ} (hnc3 : IsNC3SelfDual w μ α) (b : ℝ)
    (c : Fin K) {h : E} (hdist : ‖h - μ c‖ < α * simplexRadius K) :
    h ∈ SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell w (fun _ => b) c ∧
      h ∈ AlgebraicInference.Foundations.ConeAndWallBall.TopKCone w {c} ∧
      h ∈ NearestClassCenter μ c := by
  have hball : h ∈ Metric.ball (α • w c) (α * simplexRadius K) := by
    rw [Metric.mem_ball, dist_eq_norm, ← hnc3.2 c]
    exact hdist
  have htop : h ∈ AlgebraicInference.Foundations.ConeAndWallBall.TopKCone w {c} :=
    ((nc_simplexETF_exact_certified_ball_topKCone hK hetf hnc3.1 c (α * simplexRadius K)).mpr
      le_rfl) hball
  have hgreedy : h ∈ SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell w (fun _ => b) c := by
    rwa [nc3_strictGreedyCell_eq_topKCone w b c]
  have hμeq : μ = fun j => α • w j := funext hnc3.2
  have hncc : h ∈ NearestClassCenter μ c := by
    rw [hμeq, ← nc3_topKCone_eq_nearestClassCenter w 1 α hetf.1 hnc3.1 c]
    exact htop
  exact ⟨hgreedy, htop, hncc⟩

/-- **Exact `NC1` + `NC2` + `NC3` Zero-Error Sample Classification:** Every exactly collapsed sample
`h c n = μ c` is strictly classified into class `c` under all three equivalent decision rules. -/
theorem nc1_nc2_nc3_collapsed_classified {K m : ℕ} (hK : 2 ≤ K) {w μ : Fin K → E}
    {h : Fin K → Fin m → E} (hnc1 : IsNC1Collapsed h μ) (hetf : IsSimplexETF w)
    {α : ℝ} (hnc3 : IsNC3SelfDual w μ α) (b : ℝ) (c : Fin K) (n : Fin m) :
    h c n ∈ SequenceOptim.Foundations.ReadoutConvexityLinear.StrictGreedyCell w (fun _ => b) c ∧
      h c n ∈ AlgebraicInference.Foundations.ConeAndWallBall.TopKCone w {c} ∧
      h c n ∈ NearestClassCenter μ c := by
  apply nc1_approximate_collapse_certified hK hetf hnc3 b c
  rw [hnc1 c n, sub_self, norm_zero]
  exact mul_pos hnc3.1 (simplexRadius_pos hK)

/-- **Strict Suboptimality Obstruction for Non-Simplex-ETF Classifiers:**
For EVERY `K ≥ 2` unit classifier family `w` that is NOT a Simplex ETF and every scale `α > 0`,
there exists a class `c` and an explicit perturbation `δ` of norm strictly smaller than the
Simplex ETF radius `α * √(K / (2(K - 1)))` that forces `α • w c + δ ∉ TopKCone w {c}`. -/
theorem nc_non_simplexETF_adversarial_flip {K : ℕ} (hK : 2 ≤ K) {w : Fin K → E}
    (hunit : IsUnitFamily w) (hnot : ¬ IsSimplexETF w) {α : ℝ} (hα : 0 < α) :
    ∃ c : Fin K, ∃ δ : E,
      ‖δ‖ < α * simplexRadius K ∧ α • w c + δ ∉ AlgebraicInference.Foundations.ConeAndWallBall.TopKCone w {c} := by
  have hlt_worst : worstClassRadius hK w α < α * simplexRadius K :=
    lt_of_le_of_ne (nc_worstClassRadius_le hK hunit hα)
      (fun heq => hnot ((nc_worstClassRadius_eq_iff_simplexETF hK hunit hα).mp heq))
  have hne : (Finset.univ : Finset (Fin K)).Nonempty :=
    Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp (by omega))
  obtain ⟨c, _, hceq⟩ := Finset.exists_mem_eq_inf' hne
    (fun c : Fin K =>
      AlgebraicInference.Foundations.ConeAndWallBall.topKRadius w {c} (singleton_wallPairs_nonempty hK c) (α • w c))
  by_cases hmem : α • w c ∈ AlgebraicInference.Foundations.ConeAndWallBall.TopKCone w {c}
  · obtain ⟨p, _, hnorm, _, hout⟩ :=
      AlgebraicInference.Foundations.ConeAndWallBall.exists_adversarial_boundary_witness
        (singleton_wallPairs_nonempty hK c) hmem
    refine ⟨c, AlgebraicInference.Foundations.ConeAndWallBall.boundaryStep w p
      (AlgebraicInference.Foundations.ConeAndWallBall.topKRadius w {c} (singleton_wallPairs_nonempty hK c) (α • w c)),
      ?_, hout⟩
    rw [hnorm, ← hceq]
    exact hlt_worst
  · refine ⟨c, 0, ?_, ?_⟩
    · rw [norm_zero]
      exact mul_pos hα (simplexRadius_pos hK)
    · simpa using hmem

end TopKRadiusOptimality

end SequenceOptim.Foundations.NeuralCollapseGeometry
