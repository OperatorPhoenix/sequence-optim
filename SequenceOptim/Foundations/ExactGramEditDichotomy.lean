import Mathlib
import VerificationKernel.Kernel.Source.FarkasReduced
import VerificationKernel.Kernel.Decisions.EditGauge
import VerificationKernel.Kernel.Algebra.CouplingGauge
import SequenceOptim.Foundations.CommitmentKinematics

/-!
# Exact Gram-Space Editing Dichotomy, SVD Leakage Bound & SGD Retention Dynamics

Machine-checked (`0 sorry`, standard axioms only, pure `NO DATA` general-law extent) formalization
bridging `tools/atlas_tools/forecast/least_euclidean.py` (`P2`), `FarkasReduced.farkas_rect`,
`EditGauge`, `CouplingGauge`, `[311]/[312]` SGD absorption dynamics, and `CommitmentKinematics`
(`FM.765`):

1. **Exact Gram-Space KKT Optimality, Strict Uniqueness & Gram-Only Value Identity
   (`kkt_value_identity`, `kkt_pythagorean_surplus`, `kkt_global_optimality`,
   `kkt_strict_uniqueness`, `kkt_gram_metric_invariance`):**
   Over ANY real inner-product space `E`, for `u* = ∑_k λ_k r_k` satisfying complementary
   slackness `λ_k (⟨r_k, u*⟩ - h_k) = 0`:
   - Exact Gram value identity: `‖u*‖² = ∑_k λ_k h_k = λᵀ G λ` (computable from `G` alone).
   - Exact Pythagorean KKT surplus (`least_euclidean.py:8-9`):
     `‖u‖² - ‖u*‖² = ‖u - u*‖² + 2 ∑_k λ_k (⟨r_k, u⟩ - h_k)`.
   - Global optimality (`‖u*‖ ≤ ‖u‖`), strict uniqueness (`‖u‖² = ‖u*‖² → u = u*`), and exact
     invariance across any row realizations sharing the same Gram matrix `G`.
2. **Null-Space Zero-Leakage Feasibility vs. Farkas Conflict Dichotomy (`AlphaEdit` / `AlphaEdit+`,
   `nullSpace_farkas_infeasible`, `projected_nullSpace_farkas_infeasible`,
   `nullSpace_kkt_optimal`, `nullSpace_kkt_vs_farkas_exclusive`,
   `alphaEditPlus_preservation_sacrifice_lower_bound`):**
   Directly invokes `VerificationKernel.Mechanics.Recovered.SourceConstraintSearch.farkas_rect` to certify exact
   infeasibility of zero-leakage null-space editing (`K₀ w = 0 ∧ A w ≥ τ`), proves projected
   null-space KKT optimality & mutual exclusivity with Farkas conflict rays, and proves a sharp
   quantitative lower bound `(λ · τ) / ‖μ‖₂ ≤ ‖K₀ w‖₂` on the minimum preservation leakage ANY
   `AlphaEdit+` relaxation must pay on conflicting batches.
3. **Truncated-SVD Leakage Bound (`BetaEdit` `2605.09285`, `truncated_svd_leakage_bound`,
   `truncated_svd_leakage_tight`, `betaEdit_sequential_leakage_bound`):**
   Proves from orthonormal-basis Bessel/Parseval algebra that projecting edits onto the subspace
   with singular values `≤ σ_cut` satisfies `‖K₀ᵀ (P̃ Δw)‖ ≤ σ_cut ‖Δw‖` (with exact attainment at
   `w = v_{i₀}` when `σ_{i₀} = σ_cut`), and bounds cumulative `T`-edit sequential leakage by
   `σ_cut ∑_t ‖Δw_t‖`.
4. **`[311]/[312]` 1-Step SGD Retention Orthogonality, IVT Interior Absorption Equilibrium,
   Gauge Sensitivity vs. Gram Invariance & `CommitmentKinematics` Bridge
   (`sgd_one_step_margin_change`, `sgd_edit_frobenius_overlap`,
   `sgd_rank1_zero_overlap_iff`, `absorption_equilibrium_exists`,
   `absorption_equilibrium_unique_and_attracting`, `bare_sgd_gauge_sensitivity_vs_gram_invariance`,
   `grafted_sgd_first_divergence_is_pure_term2`, `edited_sgd_no_basin_flip_certified`):**
   - Exact 1-step rank-1 SGD margin & Frobenius edit-overlap formulas showing exact Gram
     orthogonality for zero retention drift.
   - IVT existence (`D(0) > 0 ∧ D(g_edit) < 0 → ∃ g* ∈ (0, g_edit), D(g*) = 0`), plus uniqueness
     and strict monotone contraction of small-step projected SGD under strict antitonicity +
     Lipschitzness.
   - Contrasts bare-SGD `c²` / `c⁻²` gauge sensitivity against `EditGauge`/`CouplingGauge`
     invariance and Gram-metric optimality.
   - Wires Gram-KKT optimal edits directly into `CommitmentKinematics.first_divergence_is_pure_term2`
     and `CommitmentKinematics.no_basin_flip_of_lipschitz_clearance` (`Real.sqrt (λ · h)`
     plugging directly into the Lipschitz clearance bar).
-/

namespace SequenceOptim.Foundations.ExactGramEditDichotomy

open scoped BigOperators
open Matrix
open VerificationKernel.Mechanics.Recovered.SourceConstraintSearch
open VerificationKernel.Mechanics.Recovered.EditGauge
open VerificationKernel.Mechanics.Recovered.CouplingGauge
open SequenceOptim.Foundations.CommitmentKinematics

/-! ## Section 1: Exact Gram-Space KKT Optimality, Uniqueness & Gram-Only Value Identity -/

section GramKKT

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Gram matrix `G_{ij} = ⟨r_i, r_j⟩` of a finite family of constraint rows `r : Fin K → E`. -/
noncomputable def gramMatrix {K : ℕ} (r : Fin K → E) : Matrix (Fin K) (Fin K) ℝ :=
  fun i j => inner ℝ (r i) (r j)

/-- Primal feasibility: `⟨r_k, u⟩ ≥ h_k` for every constraint row `k`. -/
def IsFeasible {K : ℕ} (r : Fin K → E) (h : Fin K → ℝ) (u : E) : Prop :=
  ∀ k : Fin K, h k ≤ inner ℝ (r k) u

/-- Dual synthesis `u* = ∑_k λ_k r_k`. -/
def gramSynthesize {K : ℕ} (r : Fin K → E) (lam : Fin K → ℝ) : E :=
  ∑ k : Fin K, lam k • r k

/-- Exact Gram-only KKT certificate (`least_euclidean.py:6-9`): dual nonnegativity `λ ≥ 0`,
primal feasibility `(G λ)_k ≥ h_k`, and complementary slackness `λ_k ((G λ)_k - h_k) = 0`. -/
structure IsKKTCertificate {K : ℕ} (r : Fin K → E) (h : Fin K → ℝ) (lam : Fin K → ℝ) : Prop where
  dualNonneg : ∀ k : Fin K, 0 ≤ lam k
  primalFeasible : ∀ k : Fin K, h k ≤ (gramMatrix r).mulVec lam k
  compSlack : ∀ k : Fin K, lam k * ((gramMatrix r).mulVec lam k - h k) = 0

/-- The Gram matrix is symmetric. -/
theorem gramMatrix_transpose {K : ℕ} (r : Fin K → E) :
    (gramMatrix r).transpose = gramMatrix r := by
  ext i j
  exact real_inner_comm (r i) (r j)

/-- Inner product of row `r k` with `u* = ∑_j λ_j r_j` equals `(G λ)_k`. -/
theorem inner_row_gramSynthesize {K : ℕ} (r : Fin K → E) (lam : Fin K → ℝ) (k : Fin K) :
    inner ℝ (r k) (gramSynthesize r lam) = (gramMatrix r).mulVec lam k := by
  unfold gramSynthesize gramMatrix
  rw [inner_sum]
  simp only [Matrix.mulVec, dotProduct, real_inner_smul_right]
  refine Finset.sum_congr rfl ?_
  intro j _
  ring

/-- Primal feasibility of `u* = ∑_j λ_j r_j` is determined by the Gram alone. -/
theorem gramSynthesize_feasible_iff {K : ℕ} (r : Fin K → E) (h lam : Fin K → ℝ) :
    IsFeasible r h (gramSynthesize r lam) ↔ ∀ k : Fin K, h k ≤ (gramMatrix r).mulVec lam k := by
  unfold IsFeasible
  simp_rw [inner_row_gramSynthesize]

/-- Squared norm of `u* = ∑_k λ_k r_k` equals the Gram quadratic form `λᵀ G λ`. -/
theorem norm_sq_gramSynthesize_eq_quad {K : ℕ} (r : Fin K → E) (lam : Fin K → ℝ) :
    ‖gramSynthesize r lam‖ ^ 2 = lam ⬝ᵥ (gramMatrix r).mulVec lam := by
  rw [← real_inner_self_eq_norm_sq]
  have h : inner ℝ (gramSynthesize r lam) (gramSynthesize r lam) =
      ∑ k : Fin K, lam k * inner ℝ (r k) (gramSynthesize r lam) := by
    conv_lhs => rw [gramSynthesize]
    rw [sum_inner]
    refine Finset.sum_congr rfl fun k _ => real_inner_smul_left (r k) (gramSynthesize r lam) (lam k)
  rw [h]
  simp only [dotProduct, inner_row_gramSynthesize]

/-- **Gram-Only Value Identity (`least_euclidean.py:8`):**
Under complementary slackness `λ_k ((G λ)_k - h_k) = 0`, `‖u*‖² = λᵀ G λ = ∑_k λ_k h_k`
(computable purely from `λ` and `h` without forming `u*`). -/
theorem kkt_value_identity {K : ℕ} (r : Fin K → E) (h lam : Fin K → ℝ)
    (hcs : ∀ k : Fin K, lam k * ((gramMatrix r).mulVec lam k - h k) = 0) :
    ‖gramSynthesize r lam‖ ^ 2 = lam ⬝ᵥ h ∧
      lam ⬝ᵥ (gramMatrix r).mulVec lam = lam ⬝ᵥ h := by
  have hquad : lam ⬝ᵥ (gramMatrix r).mulVec lam = lam ⬝ᵥ h := by
    simp only [dotProduct]
    refine Finset.sum_congr rfl ?_
    intro k _
    have hk := hcs k
    linarith
  exact ⟨(norm_sq_gramSynthesize_eq_quad r lam).trans hquad, hquad⟩

/-- **Exact Pythagorean KKT Surplus Identity (`least_euclidean.py:8-9`):**
For ANY `u : E`, letting `u* = ∑_k λ_k r_k`, complementary slackness yields the residual-zero
identity `‖u‖² - ‖u*‖² = ‖u - u*‖² + 2 ∑_k λ_k (⟨r_k, u⟩ - h_k)`. -/
theorem kkt_pythagorean_surplus {K : ℕ} (r : Fin K → E) (h lam : Fin K → ℝ) (u : E)
    (hcs : ∀ k : Fin K, lam k * ((gramMatrix r).mulVec lam k - h k) = 0) :
    ‖u‖ ^ 2 - ‖gramSynthesize r lam‖ ^ 2 =
      ‖u - gramSynthesize r lam‖ ^ 2 +
        2 * ∑ k : Fin K, lam k * (inner ℝ (r k) u - h k) := by
  have hval : ‖gramSynthesize r lam‖ ^ 2 = ∑ k : Fin K, lam k * h k :=
    (kkt_value_identity r h lam hcs).1
  have hinner : inner ℝ (gramSynthesize r lam) u = ∑ k : Fin K, lam k * inner ℝ (r k) u := by
    unfold gramSynthesize
    rw [sum_inner]
    refine Finset.sum_congr rfl ?_
    intro k _
    exact real_inner_smul_left (r k) u (lam k)
  have hsq : ‖u - gramSynthesize r lam‖ ^ 2 =
      ‖u‖ ^ 2 - 2 * inner ℝ (gramSynthesize r lam) u + ‖gramSynthesize r lam‖ ^ 2 := by
    rw [norm_sub_sq_real, real_inner_comm]
  have hsum : (∑ k : Fin K, lam k * (inner ℝ (r k) u - h k)) =
      (∑ k : Fin K, lam k * inner ℝ (r k) u) - ∑ k : Fin K, lam k * h k := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl ?_
    intro k _
    ring
  rw [hsq, hsum, ← hinner, ← hval]
  ring

/-- **Global Optimality (`least_euclidean.py`):**
Every KKT-certified `u* = ∑_k λ_k r_k` is primal-feasible and minimizes `‖u‖²` (and `‖u‖`)
globally over the entire feasible polyhedron `{u | ∀ k, h k ≤ ⟨r k, u⟩}`. -/
theorem kkt_global_optimality {K : ℕ} {r : Fin K → E} {h lam : Fin K → ℝ}
    (hcert : IsKKTCertificate r h lam) :
    IsFeasible r h (gramSynthesize r lam) ∧
      ∀ u : E, IsFeasible r h u →
        ‖gramSynthesize r lam‖ ^ 2 ≤ ‖u‖ ^ 2 ∧ ‖gramSynthesize r lam‖ ≤ ‖u‖ := by
  refine ⟨(gramSynthesize_feasible_iff r h lam).mpr hcert.primalFeasible, ?_⟩
  intro u hu
  have hsurp := kkt_pythagorean_surplus r h lam u hcert.compSlack
  have hsum_nonneg : 0 ≤ ∑ k : Fin K, lam k * (inner ℝ (r k) u - h k) := by
    apply Finset.sum_nonneg
    intro k _
    exact mul_nonneg (hcert.dualNonneg k) (sub_nonneg.mpr (hu k))
  have hsq_le : ‖gramSynthesize r lam‖ ^ 2 ≤ ‖u‖ ^ 2 := by
    have hdiff_sq : 0 ≤ ‖u - gramSynthesize r lam‖ ^ 2 := sq_nonneg _
    linarith
  have hnorm_le : ‖gramSynthesize r lam‖ ≤ ‖u‖ := by
    nlinarith [norm_nonneg (gramSynthesize r lam), norm_nonneg u]
  exact ⟨hsq_le, hnorm_le⟩

/-- **Strict Uniqueness of the Least-Euclidean Edit:**
If a feasible `u` achieves the same squared norm as a KKT-certified `u*`, then `u = u*`. -/
theorem kkt_strict_uniqueness {K : ℕ} {r : Fin K → E} {h lam : Fin K → ℝ}
    (hcert : IsKKTCertificate r h lam) {u : E} (hu : IsFeasible r h u)
    (heq : ‖u‖ ^ 2 = ‖gramSynthesize r lam‖ ^ 2) :
    u = gramSynthesize r lam := by
  have hsurp := kkt_pythagorean_surplus r h lam u hcert.compSlack
  have hsum_nonneg : 0 ≤ ∑ k : Fin K, lam k * (inner ℝ (r k) u - h k) := by
    apply Finset.sum_nonneg
    intro k _
    exact mul_nonneg (hcert.dualNonneg k) (sub_nonneg.mpr (hu k))
  have hdiff_sq_zero : ‖u - gramSynthesize r lam‖ ^ 2 = 0 := by
    nlinarith [sq_nonneg ‖u - gramSynthesize r lam‖]
  have hnorm_zero : ‖u - gramSynthesize r lam‖ = 0 := by
    nlinarith [norm_nonneg (u - gramSynthesize r lam)]
  exact sub_eq_zero.mp (norm_eq_zero.mp hnorm_zero)

/-- **Gram-Metric Invariance:**
Two row families `r : Fin K → E` and `r' : Fin K → E'` in possibly different inner-product spaces
with identical Gram matrices share the exact same KKT certificates and optimal squared norms. -/
theorem kkt_gram_metric_invariance {E' : Type*} [NormedAddCommGroup E'] [InnerProductSpace ℝ E']
    {K : ℕ} (r : Fin K → E) (r' : Fin K → E') (h lam : Fin K → ℝ)
    (hG : gramMatrix r = gramMatrix r') :
    (IsKKTCertificate r h lam ↔ IsKKTCertificate r' h lam) ∧
      ‖gramSynthesize r lam‖ ^ 2 = ‖gramSynthesize r' lam‖ ^ 2 := by
  constructor
  · constructor <;> intro hc
    · exact ⟨hc.dualNonneg, hG ▸ hc.primalFeasible, hG ▸ hc.compSlack⟩
    · exact ⟨hc.dualNonneg, hG.symm ▸ hc.primalFeasible, hG.symm ▸ hc.compSlack⟩
  · rw [norm_sq_gramSynthesize_eq_quad, norm_sq_gramSynthesize_eq_quad, hG]

/-- Corollary: any linear isometry `U : E →ₗᵢ[ℝ] E'` preserves Gram matrices, KKT certificates,
and optimal edit norms. -/
theorem kkt_linearIsometry_invariant {E' : Type*} [NormedAddCommGroup E'] [InnerProductSpace ℝ E']
    {K : ℕ} (U : E →ₗᵢ[ℝ] E') (r : Fin K → E) (h lam : Fin K → ℝ) :
    gramMatrix (fun k => U (r k)) = gramMatrix r ∧
      (IsKKTCertificate (fun k => U (r k)) h lam ↔ IsKKTCertificate r h lam) ∧
      ‖gramSynthesize (fun k => U (r k)) lam‖ ^ 2 = ‖gramSynthesize r lam‖ ^ 2 := by
  have hG : gramMatrix (fun k => U (r k)) = gramMatrix r := by
    ext i j
    exact U.inner_map_map (r i) (r j)
  exact ⟨hG, kkt_gram_metric_invariance (fun k => U (r k)) r h lam hG⟩

end GramKKT

/-! ## Section 2: Null-Space Zero-Leakage Feasibility vs. Farkas Conflict Dichotomy (`AlphaEdit` / `AlphaEdit+`) -/

section NullSpaceDichotomy

/-- Zero-leakage null-space edit feasibility (`AlphaEdit`): an edit `w ∈ ker(K₀)` satisfying
all target margin inequalities `A w ≥ τ`. -/
def NullSpaceFeasible {m p d : ℕ}
    (K₀ : Matrix (Fin m) (Fin d) ℝ) (A : Matrix (Fin p) (Fin d) ℝ) (τ : Fin p → ℝ) : Prop :=
  ∃ w : Fin d → ℝ, K₀.mulVec w = 0 ∧ ∀ j : Fin p, τ j ≤ A.mulVec w j

/-- **Exact Null-Space Farkas Infeasibility Certificate (Direct Bridge to `FarkasReduced.farkas_rect`):**
If dual multipliers `lam ≥ 0` on target rows `A` and unrestricted multipliers `mu` on preserved
rows `K₀` satisfy `lamᵀ A + muᵀ K₀ = 0` and `lam · τ > 0`, then NO zero-leakage edit
`w ∈ ker(K₀)` can meet all target margins `A w ≥ τ`. -/
theorem nullSpace_farkas_infeasible {m p d : ℕ}
    (K₀ : Matrix (Fin m) (Fin d) ℝ) (A : Matrix (Fin p) (Fin d) ℝ) (τ lam : Fin p → ℝ)
    (mu : Fin m → ℝ)
    (hpos : ∀ j : Fin p, 0 ≤ lam j)
    (hker : Matrix.vecMul lam A + Matrix.vecMul mu K₀ = 0)
    (hstrict : 0 < lam ⬝ᵥ τ) :
    ¬ NullSpaceFeasible K₀ A τ := by
  let muPos : Fin m → ℝ := fun i => max (mu i) 0
  let muNeg : Fin m → ℝ := fun i => max (-mu i) 0
  have hmu_split : ∀ i : Fin m, muPos i - muNeg i = mu i := by
    intro i
    dsimp only [muPos, muNeg]
    rcases le_total (mu i) 0 with hle | hge
    · rw [max_eq_right hle, max_eq_left (by linarith)]
      ring
    · rw [max_eq_left hge, max_eq_right (by linarith)]
      ring
  let G₁ : Matrix (Fin (p + m)) (Fin d) ℝ := Fin.addCases A K₀
  let G : Matrix (Fin (p + m + m)) (Fin d) ℝ := Fin.addCases G₁ (-K₀)
  let b : Fin (p + m + m) → ℝ := Fin.addCases (Fin.addCases (-τ) (0 : Fin m → ℝ)) (0 : Fin m → ℝ)
  let lamFull : Fin (p + m + m) → ℝ := Fin.addCases (Fin.addCases lam muPos) muNeg
  have hlamPos : ∀ i : Fin (p + m + m), 0 ≤ lamFull i := by
    intro i
    refine Fin.addCases ?_ ?_ i
    · intro i₁
      refine Fin.addCases ?_ ?_ i₁
      · intro j; simpa [lamFull] using hpos j
      · intro k; simp [lamFull, muPos]
    · intro k; simp [lamFull, muNeg]
  have hlamKer : Matrix.vecMul lamFull G = 0 := by
    ext j
    simp only [Matrix.vecMul, dotProduct, Pi.zero_apply]
    rw [Fin.sum_univ_add, Fin.sum_univ_add]
    have h1 : (∑ i : Fin p, lamFull (Fin.castAdd m (Fin.castAdd m i)) *
        G (Fin.castAdd m (Fin.castAdd m i)) j) = Matrix.vecMul lam A j := by
      simp [lamFull, G, G₁, Matrix.vecMul, dotProduct]
    have h2 : (∑ i : Fin m, lamFull (Fin.castAdd m (Fin.natAdd p i)) *
        G (Fin.castAdd m (Fin.natAdd p i)) j) = Matrix.vecMul muPos K₀ j := by
      simp [lamFull, G, G₁, Matrix.vecMul, dotProduct]
    have h3 : (∑ i : Fin m, lamFull (Fin.natAdd (p + m) i) *
        G (Fin.natAdd (p + m) i) j) = -(Matrix.vecMul muNeg K₀ j) := by
      simp [lamFull, G, Matrix.vecMul, dotProduct, Finset.sum_neg_distrib]
    rw [h1, h2, h3]
    have hmu : Matrix.vecMul muPos K₀ j + -(Matrix.vecMul muNeg K₀ j) = Matrix.vecMul mu K₀ j := by
      simp only [Matrix.vecMul, dotProduct]
      rw [← sub_eq_add_neg, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl ?_
      intro i _
      rw [← sub_mul, hmu_split i]
    have hker_j := congrFun hker j
    simp only [Pi.add_apply, Pi.zero_apply] at hker_j
    linarith
  have hlamNeg : lamFull ⬝ᵥ b < 0 := by
    simp only [dotProduct]
    rw [Fin.sum_univ_add, Fin.sum_univ_add]
    have h1 : (∑ i : Fin p, lamFull (Fin.castAdd m (Fin.castAdd m i)) *
        b (Fin.castAdd m (Fin.castAdd m i))) = -(lam ⬝ᵥ τ) := by
      simp [lamFull, b, dotProduct, Finset.sum_neg_distrib]
    have h2 : (∑ i : Fin m, lamFull (Fin.castAdd m (Fin.natAdd p i)) *
        b (Fin.castAdd m (Fin.natAdd p i))) = 0 := by
      simp [b]
    have h3 : (∑ i : Fin m, lamFull (Fin.natAdd (p + m) i) *
        b (Fin.natAdd (p + m) i)) = 0 := by
      simp [b]
    rw [h1, h2, h3]
    linarith
  have hno := farkas_rect (p + m + m) d G b lamFull hlamPos hlamKer hlamNeg
  rintro ⟨w, hKw, hAw⟩
  apply hno
  refine ⟨w, ?_⟩
  intro i
  refine Fin.addCases ?_ ?_ i
  · intro i₁
    refine Fin.addCases ?_ ?_ i₁
    · intro j
      have hj := hAw j
      have heq : G.mulVec w (Fin.castAdd m (Fin.castAdd m j)) = A.mulVec w j := by
        simp [G, G₁, Matrix.mulVec, dotProduct]
      have hb : b (Fin.castAdd m (Fin.castAdd m j)) = -τ j := by simp [b]
      rw [heq, hb]
      linarith
    · intro k
      have hk := congrFun hKw k
      have heq : G.mulVec w (Fin.castAdd m (Fin.natAdd p k)) = K₀.mulVec w k := by
        simp [G, G₁, Matrix.mulVec, dotProduct]
      have hb : b (Fin.castAdd m (Fin.natAdd p k)) = 0 := by simp [b]
      rw [heq, hb, hk]
      simp
  · intro k
    have hk := congrFun hKw k
    have heq : G.mulVec w (Fin.natAdd (p + m) k) = -(K₀.mulVec w k) := by
      simp [G, Matrix.mulVec, dotProduct, Finset.sum_neg_distrib]
    have hb : b (Fin.natAdd (p + m) k) = 0 := by simp [b]
    rw [heq, hb, hk]
    simp

/-- **Projected Null-Space Farkas Conflict Certificate (`AlphaEdit` Projector Form):**
Given a projector `P` fixing `ker K₀` (`K₀ w = 0 → P w = w`), any nonnegative `lam` satisfying
`lamᵀ (A P) = 0` and `lam · τ > 0` certifies `¬ NullSpaceFeasible K₀ A τ` directly via
`FarkasReduced.farkas_rect`. -/
theorem projected_nullSpace_farkas_infeasible {m p d : ℕ}
    (K₀ : Matrix (Fin m) (Fin d) ℝ) (A : Matrix (Fin p) (Fin d) ℝ)
    (P : Matrix (Fin d) (Fin d) ℝ) (τ lam : Fin p → ℝ)
    (hPfix : ∀ w : Fin d → ℝ, K₀.mulVec w = 0 → P.mulVec w = w)
    (hpos : ∀ j : Fin p, 0 ≤ lam j)
    (hker : Matrix.vecMul lam (A * P) = 0)
    (hstrict : 0 < lam ⬝ᵥ τ) :
    ¬ NullSpaceFeasible K₀ A τ := by
  have hneg : lam ⬝ᵥ (-τ) < 0 := by
    rw [dotProduct_neg]
    linarith
  have hno := farkas_rect p d (A * P) (-τ) lam hpos hker hneg
  rintro ⟨w, hKw, hAw⟩
  apply hno
  refine ⟨w, fun j => ?_⟩
  rw [← Matrix.mulVec_mulVec, hPfix w hKw, Pi.neg_apply]
  linarith [hAw j]

/-- Helper converting a coordinate vector `v : Fin d → ℝ` to `EuclideanSpace ℝ (Fin d)`. -/
abbrev toEuclid {d : ℕ} (v : Fin d → ℝ) : EuclideanSpace ℝ (Fin d) :=
  WithLp.toLp 2 v

theorem inner_toEuclid {d : ℕ} (u v : Fin d → ℝ) :
    inner ℝ (toEuclid u) (toEuclid v) = u ⬝ᵥ v := by
  rw [PiLp.inner_apply]
  simp only [RCLike.inner_apply, conj_trivial, dotProduct]
  refine Finset.sum_congr rfl ?_
  intro i _
  change v i * u i = u i * v i
  ring

/-- **Null-Space KKT Optimal Zero-Leakage Edit (`AlphaEdit` Exact Form):**
Given an orthogonal projector `P` onto `ker K₀` (`Pᵀ = P`, `K₀ * P = 0`, `K₀ w = 0 → P w = w`)
and a KKT certificate `lam` for the projected rows `r_j = toEuclid ((A * P) j)`:
1. The synthesized edit `w* = (A * P)ᵀ *ᵥ lam` lies strictly in `ker K₀` (`K₀ *ᵥ w* = 0`),
2. `w*` satisfies every target margin `τ j ≤ A.mulVec w* j`,
3. `‖toEuclid w*‖² = lam ⬝ᵥ τ`, and
4. `w*` is the UNIQUE minimum-Euclidean-norm zero-leakage edit among all `w ∈ ker K₀` meeting
   `A w ≥ τ`. -/
theorem nullSpace_kkt_optimal {m p d : ℕ}
    (K₀ : Matrix (Fin m) (Fin d) ℝ) (A : Matrix (Fin p) (Fin d) ℝ)
    (P : Matrix (Fin d) (Fin d) ℝ) (τ lam : Fin p → ℝ)
    (hPsym : P.transpose = P)
    (hK₀P : K₀ * P = 0)
    (hPfix : ∀ w : Fin d → ℝ, K₀.mulVec w = 0 → P.mulVec w = w)
    (hcert : IsKKTCertificate (fun j : Fin p => toEuclid ((A * P) j)) τ lam) :
    let wStar : Fin d → ℝ := Matrix.vecMul lam (A * P)
    K₀.mulVec wStar = 0 ∧
      (∀ j : Fin p, τ j ≤ A.mulVec wStar j) ∧
      ‖toEuclid wStar‖ ^ 2 = lam ⬝ᵥ τ ∧
      (∀ w : Fin d → ℝ, K₀.mulVec w = 0 → (∀ j : Fin p, τ j ≤ A.mulVec w j) →
        ‖toEuclid wStar‖ ^ 2 ≤ ‖toEuclid w‖ ^ 2 ∧
          (‖toEuclid w‖ ^ 2 = ‖toEuclid wStar‖ ^ 2 → w = wStar)) := by
  intro wStar
  let r : Fin p → EuclideanSpace ℝ (Fin d) := fun j => toEuclid ((A * P) j)
  have hw_eq : toEuclid wStar = gramSynthesize r lam := by
    ext i
    simp only [toEuclid, gramSynthesize, r, wStar, WithLp.ofLp_sum, WithLp.ofLp_smul,
      Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Matrix.vecMul, dotProduct]
  have hw_mul : wStar = P.mulVec (Matrix.vecMul lam A) := by
    ext i
    simp only [wStar, Matrix.vecMul, Matrix.mulVec, dotProduct, Matrix.mul_apply]
    have hPsym_i : ∀ k : Fin d, P i k = P k i := fun k => by
      have := congrFun (congrFun hPsym k) i
      simpa [Matrix.transpose_apply] using this
    calc
      ∑ j : Fin p, lam j * ∑ k : Fin d, A j k * P k i
        = ∑ j : Fin p, ∑ k : Fin d, lam j * (A j k * P k i) := by
          refine Finset.sum_congr rfl fun j _ => Finset.mul_sum _ _ _
      _ = ∑ k : Fin d, ∑ j : Fin p, lam j * (A j k * P k i) := Finset.sum_comm
      _ = ∑ k : Fin d, P i k * ∑ j : Fin p, lam j * A j k := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [hPsym_i k]; ring
  have hK₀wStar : K₀.mulVec wStar = 0 := by
    rw [hw_mul, Matrix.mulVec_mulVec, hK₀P, Matrix.zero_mulVec]
  have hopt := kkt_global_optimality hcert
  have hAwStar : ∀ j : Fin p, τ j ≤ A.mulVec wStar j := by
    intro j
    have hj := hopt.1 j
    rw [← hw_eq, inner_toEuclid] at hj
    have hrow : (A * P) j ⬝ᵥ wStar = A.mulVec wStar j := by
      have h1 : (A * P).mulVec wStar j = (A * P) j ⬝ᵥ wStar := rfl
      rw [← h1, ← Matrix.mulVec_mulVec, hPfix wStar hK₀wStar]
    rwa [hrow] at hj
  have hval : ‖toEuclid wStar‖ ^ 2 = lam ⬝ᵥ τ := by
    rw [hw_eq]
    exact (kkt_value_identity r τ lam hcert.compSlack).1
  refine ⟨hK₀wStar, hAwStar, hval, ?_⟩
  intro w hKw hAw
  have hfeas_w : IsFeasible r τ (toEuclid w) := by
    intro j
    rw [inner_toEuclid]
    have h1 : (A * P) j ⬝ᵥ w = (A * P).mulVec w j := rfl
    rw [h1, ← Matrix.mulVec_mulVec, hPfix w hKw]
    exact hAw j
  have hle : ‖toEuclid wStar‖ ^ 2 ≤ ‖toEuclid w‖ ^ 2 := by
    rw [hw_eq]
    exact (hopt.2 (toEuclid w) hfeas_w).1
  refine ⟨hle, ?_⟩
  intro heq
  have heuclid : toEuclid w = gramSynthesize r lam :=
    kkt_strict_uniqueness hcert hfeas_w (hw_eq ▸ heq)
  rw [← hw_eq] at heuclid
  exact WithLp.toLp_injective 2 heuclid

/-- **Mutual Exclusivity of Projected KKT Certificates and Farkas Conflict Rays:**
A projected-null-space KKT certificate and a Farkas conflict ray can NEVER coexist. -/
theorem nullSpace_kkt_vs_farkas_exclusive {m p d : ℕ}
    (K₀ : Matrix (Fin m) (Fin d) ℝ) (A : Matrix (Fin p) (Fin d) ℝ)
    (P : Matrix (Fin d) (Fin d) ℝ) (τ lam_kkt lam_farkas : Fin p → ℝ)
    (hPsym : P.transpose = P)
    (hK₀P : K₀ * P = 0)
    (hPfix : ∀ w : Fin d → ℝ, K₀.mulVec w = 0 → P.mulVec w = w)
    (hcert : IsKKTCertificate (fun j : Fin p => toEuclid ((A * P) j)) τ lam_kkt)
    (hpos : ∀ j : Fin p, 0 ≤ lam_farkas j)
    (hker : Matrix.vecMul lam_farkas (A * P) = 0)
    (hstrict : 0 < lam_farkas ⬝ᵥ τ) :
    False := by
  have hopt := nullSpace_kkt_optimal K₀ A P τ lam_kkt hPsym hK₀P hPfix hcert
  have hfeas : NullSpaceFeasible K₀ A τ := ⟨Matrix.vecMul lam_kkt (A * P), hopt.1, hopt.2.1⟩
  exact projected_nullSpace_farkas_infeasible K₀ A P τ lam_farkas hPfix hpos hker hstrict hfeas

/-- **Quantitative `AlphaEdit+` Minimum Preservation-Sacrifice Theorem:**
Whenever `(lam, mu)` is a Farkas conflict certificate (`lam ≥ 0`, `lamᵀ A + muᵀ K₀ = 0`), ANY
relaxed edit `w` meeting all target margins (`∀ j, τ j ≤ A.mulVec w j`) MUST pay preservation
leakage satisfying:
1. `lam ⬝ᵥ τ ≤ -(mu ⬝ᵥ K₀.mulVec w)`,
2. `lam ⬝ᵥ τ ≤ √(∑ i, (mu i)²) * √(∑ i, (K₀.mulVec w i)²)` (exact Cauchy–Schwarz `L²` floor), and
3. when `0 < lam ⬝ᵥ τ`, `0 < √(∑ i, (mu i)²)` and `(lam ⬝ᵥ τ) / √(∑ i, (mu i)²) ≤ √(∑ i, (K₀.mulVec w i)²)`
   (proving strictly positive irreducible preservation sacrifice!). -/
theorem alphaEditPlus_preservation_sacrifice_lower_bound {m p d : ℕ}
    (K₀ : Matrix (Fin m) (Fin d) ℝ) (A : Matrix (Fin p) (Fin d) ℝ)
    (τ lam : Fin p → ℝ) (mu : Fin m → ℝ) (w : Fin d → ℝ)
    (hpos : ∀ j : Fin p, 0 ≤ lam j)
    (hker : Matrix.vecMul lam A + Matrix.vecMul mu K₀ = 0)
    (hfeas : ∀ j : Fin p, τ j ≤ A.mulVec w j) :
    lam ⬝ᵥ τ ≤ -(mu ⬝ᵥ K₀.mulVec w) ∧
      lam ⬝ᵥ τ ≤
        Real.sqrt (∑ i : Fin m, (mu i) ^ 2) * Real.sqrt (∑ i : Fin m, (K₀.mulVec w i) ^ 2) ∧
      (0 < lam ⬝ᵥ τ →
        0 < Real.sqrt (∑ i : Fin m, (mu i) ^ 2) ∧
          (lam ⬝ᵥ τ) / Real.sqrt (∑ i : Fin m, (mu i) ^ 2) ≤
            Real.sqrt (∑ i : Fin m, (K₀.mulVec w i) ^ 2)) := by
  have h1 : lam ⬝ᵥ τ ≤ lam ⬝ᵥ A.mulVec w := by
    simp only [dotProduct]
    exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hfeas j) (hpos j)
  have h2 : lam ⬝ᵥ A.mulVec w + mu ⬝ᵥ K₀.mulVec w = 0 := by
    rw [Matrix.dotProduct_mulVec, Matrix.dotProduct_mulVec, ← add_dotProduct, hker, zero_dotProduct]
  have hneg_le : lam ⬝ᵥ τ ≤ -(mu ⬝ᵥ K₀.mulVec w) := by linarith
  have hcs_sq : (mu ⬝ᵥ K₀.mulVec w) ^ 2 ≤
      (∑ i : Fin m, (mu i) ^ 2) * (∑ i : Fin m, (K₀.mulVec w i) ^ 2) := by
    simpa [dotProduct] using
      Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin m)) mu (K₀.mulVec w)
  have hcs : |mu ⬝ᵥ K₀.mulVec w| ≤
      Real.sqrt (∑ i : Fin m, (mu i) ^ 2) * Real.sqrt (∑ i : Fin m, (K₀.mulVec w i) ^ 2) := by
    rw [← Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt hcs_sq
  have hL2 : lam ⬝ᵥ τ ≤
      Real.sqrt (∑ i : Fin m, (mu i) ^ 2) * Real.sqrt (∑ i : Fin m, (K₀.mulVec w i) ^ 2) :=
    le_trans hneg_le (le_trans (neg_le_abs _) hcs)
  refine ⟨hneg_le, hL2, ?_⟩
  intro hstrict
  have hmu_pos : 0 < Real.sqrt (∑ i : Fin m, (mu i) ^ 2) := by
    by_contra hnot
    have hzero : Real.sqrt (∑ i : Fin m, (mu i) ^ 2) = 0 :=
      le_antisymm (le_of_not_gt hnot) (Real.sqrt_nonneg _)
    rw [hzero, zero_mul] at hL2
    linarith
  refine ⟨hmu_pos, ?_⟩
  rw [div_le_iff₀ hmu_pos]
  linarith

end NullSpaceDichotomy

/-! ## Section 3: Truncated-SVD Leakage Bound (`BetaEdit` `2605.09285` Exact Form) -/

section TruncatedSVDLeakage

variable {E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- Squared norm of a linear combination of orthonormal vectors equals the sum of squared
coefficients. -/
theorem orthonormal_sum_norm_sq {ι : Type*} {u : ι → F} (hu : Orthonormal ℝ u)
    (S : Finset ι) (c : ι → ℝ) :
    ‖∑ i ∈ S, c i • u i‖ ^ 2 = ∑ i ∈ S, (c i) ^ 2 := by
  classical
  rw [← real_inner_self_eq_norm_sq, sum_inner]
  refine Finset.sum_congr rfl ?_
  intro i hi
  rw [inner_sum]
  have hterm : ∀ j ∈ S, inner ℝ (c i • u i) (c j • u j) = if i = j then (c i) ^ 2 else 0 := by
    intro j _
    rw [real_inner_smul_left, real_inner_smul_right, orthonormal_iff_ite.mp hu i j]
    split_ifs with hij
    · subst hij; ring
    · simp
  rw [Finset.sum_congr rfl hterm, Finset.sum_ite_eq S i]
  simp [hi]

/-- Bessel's inequality for any finite subset of an orthonormal family. -/
theorem orthonormal_bessel_le {ι : Type*} {v : ι → E} (hv : Orthonormal ℝ v)
    (S : Finset ι) (w : E) :
    ∑ i ∈ S, (inner ℝ (v i) w) ^ 2 ≤ ‖w‖ ^ 2 := by
  let p : E := ∑ i ∈ S, (inner ℝ (v i) w) • v i
  have hp_sq : ‖p‖ ^ 2 = ∑ i ∈ S, (inner ℝ (v i) w) ^ 2 :=
    orthonormal_sum_norm_sq hv S (fun i => inner ℝ (v i) w)
  have hinner_wp : inner ℝ w p = ∑ i ∈ S, (inner ℝ (v i) w) ^ 2 := by
    unfold p
    rw [inner_sum]
    refine Finset.sum_congr rfl ?_
    intro i _
    rw [real_inner_smul_right, real_inner_comm]
    ring
  have hsub : 0 ≤ ‖w - p‖ ^ 2 := sq_nonneg _
  rw [norm_sub_sq_real, hinner_wp, hp_sq] at hsub
  linarith

/-- SVD linear operator `K₀ᵀ w = ∑ i, (σ_i ⟨v_i, w⟩) u_i`. -/
noncomputable def svdOp {r : ℕ} (v : Fin r → E) (u : Fin r → F) (σ : Fin r → ℝ) (w : E) : F :=
  ∑ i : Fin r, (σ i * inner ℝ (v i) w) • u i

/-- Orthogonal projection `P̃_S w = ∑_{i ∈ S} ⟨v_i, w⟩ v_i` onto the truncated-SVD subspace `S`. -/
noncomputable def truncProj {r : ℕ} (v : Fin r → E) (S : Finset (Fin r)) (w : E) : E :=
  ∑ i ∈ S, (inner ℝ (v i) w) • v i

/-- Exact action of `svdOp` after `truncProj S`: only singular modes `i ∈ S` survive. -/
theorem svdOp_truncProj_eq {r : ℕ} {v : Fin r → E} (hv : Orthonormal ℝ v)
    (u : Fin r → F) (σ : Fin r → ℝ) (S : Finset (Fin r)) (w : E) :
    svdOp v u σ (truncProj v S w) = ∑ i ∈ S, (σ i * inner ℝ (v i) w) • u i := by
  unfold svdOp truncProj
  have hcoeff : ∀ i : Fin r,
      inner ℝ (v i) (∑ j ∈ S, (inner ℝ (v j) w) • v j) = if i ∈ S then inner ℝ (v i) w else 0 := by
    intro i
    rw [inner_sum]
    have hterm : ∀ j ∈ S,
        inner ℝ (v i) ((inner ℝ (v j) w) • v j) = if i = j then inner ℝ (v i) w else 0 := by
      intro j _
      rw [real_inner_smul_right, orthonormal_iff_ite.mp hv i j]
      split_ifs with hij
      · subst hij; simp
      · simp
    rw [Finset.sum_congr rfl hterm, Finset.sum_ite_eq S i]
  calc
    ∑ i : Fin r, (σ i * inner ℝ (v i) (∑ j ∈ S, (inner ℝ (v j) w) • v j)) • u i
      = ∑ i : Fin r, (if i ∈ S then (σ i * inner ℝ (v i) w) • u i else 0) := by
          refine Finset.sum_congr rfl ?_
          intro i _
          rw [hcoeff i]
          split_ifs <;> simp
    _ = ∑ i ∈ S, (σ i * inner ℝ (v i) w) • u i := by
          rw [Finset.sum_ite_mem, Finset.univ_inter]

/-- **Sharp Truncated-SVD Leakage Bound (`BetaEdit` `2605.09285` Exact Form):**
If `S` keeps singular modes with `0 ≤ σ i ≤ σ_cut`, then every projected edit `P̃_S Δw` satisfies
`‖K₀ᵀ (P̃_S Δw)‖ ≤ σ_cut ‖Δw‖`. -/
theorem truncated_svd_leakage_bound {r : ℕ}
    (v : Fin r → E) (u : Fin r → F) (σ : Fin r → ℝ) (σ_cut : ℝ)
    (hv : Orthonormal ℝ v) (hu : Orthonormal ℝ u)
    (hσ : ∀ i : Fin r, 0 ≤ σ i) (hcut : 0 ≤ σ_cut)
    (S : Finset (Fin r)) (hS : ∀ i ∈ S, σ i ≤ σ_cut) (w : E) :
    ‖svdOp v u σ (truncProj v S w)‖ ≤ σ_cut * ‖w‖ := by
  rw [svdOp_truncProj_eq hv u σ S w]
  have hsq : ‖∑ i ∈ S, (σ i * inner ℝ (v i) w) • u i‖ ^ 2 ≤ (σ_cut * ‖w‖) ^ 2 := by
    rw [orthonormal_sum_norm_sq hu S (fun i => σ i * inner ℝ (v i) w)]
    calc
      ∑ i ∈ S, (σ i * inner ℝ (v i) w) ^ 2
        ≤ ∑ i ∈ S, σ_cut ^ 2 * (inner ℝ (v i) w) ^ 2 := by
          refine Finset.sum_le_sum fun i hi => ?_
          rw [mul_pow]
          have hσsq : (σ i) ^ 2 ≤ σ_cut ^ 2 := by
            nlinarith [hσ i, hS i hi, hcut]
          exact mul_le_mul_of_nonneg_right hσsq (sq_nonneg _)
      _ = σ_cut ^ 2 * ∑ i ∈ S, (inner ℝ (v i) w) ^ 2 := by rw [← Finset.mul_sum]
      _ ≤ σ_cut ^ 2 * ‖w‖ ^ 2 :=
          mul_le_mul_of_nonneg_left (orthonormal_bessel_le hv S w) (sq_nonneg _)
      _ = (σ_cut * ‖w‖) ^ 2 := by ring
  nlinarith [norm_nonneg (∑ i ∈ S, (σ i * inner ℝ (v i) w) • u i),
    mul_nonneg hcut (norm_nonneg w)]

/-- **Tightness of the Truncated-SVD Leakage Bound:**
Whenever a retained mode `i₀ ∈ S` attains `σ i₀ = σ_cut`, the unit singular vector `w = v i₀`
attains exact equality `‖K₀ᵀ (P̃_S (v i₀))‖ = σ_cut * ‖v i₀‖ = σ_cut`. -/
theorem truncated_svd_leakage_tight {r : ℕ}
    (v : Fin r → E) (u : Fin r → F) (σ : Fin r → ℝ) (σ_cut : ℝ)
    (hv : Orthonormal ℝ v) (hu : Orthonormal ℝ u) (hcut : 0 ≤ σ_cut)
    (S : Finset (Fin r)) {i₀ : Fin r} (hi₀ : i₀ ∈ S) (hσ₀ : σ i₀ = σ_cut) :
    ‖svdOp v u σ (truncProj v S (v i₀))‖ = σ_cut * ‖v i₀‖ ∧
      ‖svdOp v u σ (truncProj v S (v i₀))‖ = σ_cut := by
  have hval : ‖svdOp v u σ (truncProj v S (v i₀))‖ = σ_cut := by
    rw [svdOp_truncProj_eq hv u σ S (v i₀)]
    have hterm : ∀ i ∈ S, (σ i * inner ℝ (v i) (v i₀)) • u i = if i = i₀ then σ_cut • u i₀ else 0 := by
      intro i _
      rw [orthonormal_iff_ite.mp hv i i₀]
      split_ifs with h
      · subst h; simp [hσ₀]
      · simp
    rw [Finset.sum_congr rfl hterm, Finset.sum_ite_eq' S i₀]
    simp only [hi₀, ↓reduceIte, norm_smul, Real.norm_of_nonneg hcut, hu.1 i₀, mul_one]
  exact ⟨by rw [hval, hv.1 i₀, mul_one], hval⟩

/-- **Sequential `T`-Edit Cumulative Leakage Bound (`BetaEdit` Multi-Edit Horizon):**
Over `T` sequential truncated-SVD edits `Δw : Fin T → E`, cumulative leakage is bounded by
`σ_cut * ∑_t ‖Δw t‖`. -/
theorem betaEdit_sequential_leakage_bound {r T : ℕ}
    (v : Fin r → E) (u : Fin r → F) (σ : Fin r → ℝ) (σ_cut : ℝ)
    (hv : Orthonormal ℝ v) (hu : Orthonormal ℝ u)
    (hσ : ∀ i : Fin r, 0 ≤ σ i) (hcut : 0 ≤ σ_cut)
    (S : Finset (Fin r)) (hS : ∀ i ∈ S, σ i ≤ σ_cut)
    (Δw : Fin T → E) :
    ‖∑ t : Fin T, svdOp v u σ (truncProj v S (Δw t))‖ ≤ σ_cut * ∑ t : Fin T, ‖Δw t‖ := by
  calc
    ‖∑ t : Fin T, svdOp v u σ (truncProj v S (Δw t))‖
      ≤ ∑ t : Fin T, ‖svdOp v u σ (truncProj v S (Δw t))‖ := norm_sum_le _ _
    _ ≤ ∑ t : Fin T, σ_cut * ‖Δw t‖ :=
        Finset.sum_le_sum fun t _ => truncated_svd_leakage_bound v u σ σ_cut hv hu hσ hcut S hS (Δw t)
    _ = σ_cut * ∑ t : Fin T, ‖Δw t‖ := by rw [← Finset.mul_sum]

end TruncatedSVDLeakage

/-! ## Section 4: `[311]/[312]` SGD Retention, IVT Absorption, Gauge Sensitivity & `CommitmentKinematics` Bridge -/

section SGDRetentionAndBridge

/-- **1-Step Rank-1 SGD Output-Margin Change (`[311]`/`[312]`):**
Under `W' = W - η (g xᵀ)`, the margin change along `(v_out, k_target)` equals
`-η (v_out · g) (x · k_target)`. -/
theorem sgd_one_step_margin_change {d_out d_in : ℕ}
    (W : Matrix (Fin d_out) (Fin d_in) ℝ)
    (g v_out : Fin d_out → ℝ) (x k_target : Fin d_in → ℝ) (η : ℝ) :
    v_out ⬝ᵥ ((W - η • Matrix.vecMulVec g x).mulVec k_target) - v_out ⬝ᵥ (W.mulVec k_target) =
      -(η * (v_out ⬝ᵥ g) * (x ⬝ᵥ k_target)) := by
  rw [Matrix.sub_mulVec, Matrix.smul_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul]
  have houter : v_out ⬝ᵥ (Matrix.vecMulVec g x).mulVec k_target =
      (v_out ⬝ᵥ g) * (x ⬝ᵥ k_target) := by
    simp only [Matrix.mulVec, Matrix.vecMulVec_apply, dotProduct]
    calc
      ∑ i : Fin d_out, v_out i * ∑ j : Fin d_in, g i * x j * k_target j
        = ∑ i : Fin d_out, (v_out i * g i) * ∑ j : Fin d_in, x j * k_target j := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => by ring
      _ = (∑ i : Fin d_out, v_out i * g i) * ∑ j : Fin d_in, x j * k_target j := by
          rw [← Finset.sum_mul]
  rw [houter]
  ring

/-- **1-Step SGD Frobenius Edit-Overlap Identity:**
The Frobenius inner product `tr(ΔWᵀ (-η g xᵀ))` between an edit `ΔW` and a 1-step rank-1 SGD
update `-η g xᵀ` equals `-η (g · (ΔW x))`. -/
theorem sgd_edit_frobenius_overlap {d_out d_in : ℕ}
    (ΔW : Matrix (Fin d_out) (Fin d_in) ℝ)
    (g : Fin d_out → ℝ) (x : Fin d_in → ℝ) (η : ℝ) :
    (ΔW.transpose * (-(η • Matrix.vecMulVec g x))).trace = -(η * (g ⬝ᵥ ΔW.mulVec x)) := by
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply,
    Matrix.neg_apply, Matrix.smul_apply, Matrix.vecMulVec_apply, smul_eq_mul,
    Matrix.mulVec, dotProduct]
  calc
    ∑ j : Fin d_in, ∑ i : Fin d_out, ΔW i j * -(η * (g i * x j))
      = ∑ i : Fin d_out, ∑ j : Fin d_in, -(η * (g i * (ΔW i j * x j))) := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    _ = -(η * ∑ i : Fin d_out, g i * ∑ j : Fin d_in, ΔW i j * x j) := by
        rw [Finset.mul_sum, ← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_neg_distrib]

/-- **Exact Gram-Orthogonality Retention Characterization (Rank-1 Edit):**
For a rank-1 edit `ΔW = d_edit k_editᵀ` and nonzero step `η ≠ 0`, the Frobenius overlap with
SGD update `-η g xᵀ` vanishes **if and only if** `d_edit · g = 0 ∨ k_edit · x = 0`
(exact Gram orthogonality). -/
theorem sgd_rank1_zero_overlap_iff {d_out d_in : ℕ}
    (d_edit g : Fin d_out → ℝ) (k_edit x : Fin d_in → ℝ) {η : ℝ} (hη : η ≠ 0) :
    ((Matrix.vecMulVec d_edit k_edit).transpose * (-(η • Matrix.vecMulVec g x))).trace = 0 ↔
      d_edit ⬝ᵥ g = 0 ∨ k_edit ⬝ᵥ x = 0 := by
  rw [sgd_edit_frobenius_overlap]
  have hprod : g ⬝ᵥ (Matrix.vecMulVec d_edit k_edit).mulVec x =
      (d_edit ⬝ᵥ g) * (k_edit ⬝ᵥ x) := by
    simp only [Matrix.mulVec, Matrix.vecMulVec_apply, dotProduct]
    calc
      ∑ i : Fin d_out, g i * ∑ j : Fin d_in, d_edit i * k_edit j * x j
        = ∑ i : Fin d_out, (d_edit i * g i) * ∑ j : Fin d_in, k_edit j * x j := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => by ring
      _ = (∑ i : Fin d_out, d_edit i * g i) * ∑ j : Fin d_in, k_edit j * x j := by
          rw [← Finset.sum_mul]
  rw [hprod, neg_eq_zero, mul_eq_zero, mul_eq_zero]
  simp [hη]

/-- **`[311]/[312]` IVT Interior Absorption Equilibrium:**
For any continuous on-ray exposure-gradient projection `D : ℝ → ℝ` on `[0, g_edit]` (`0 < g_edit`),
if `D 0 > 0` (Stage-1 forceable) and `D g_edit < 0` (Stage-2 overshoot sign reversal), then there
exists an interior equilibrium `g* ∈ (0, g_edit)` with `D g* = 0`. -/
theorem absorption_equilibrium_exists (D : ℝ → ℝ) (g_edit : ℝ)
    (hg : 0 < g_edit)
    (hcont : ContinuousOn D (Set.Icc 0 g_edit))
    (h0 : 0 < D 0) (h1 : D g_edit < 0) :
    ∃ g_star ∈ Set.Ioo 0 g_edit, D g_star = 0 := by
  have hmem : (0 : ℝ) ∈ Set.Icc (D g_edit) (D 0) := ⟨le_of_lt h1, le_of_lt h0⟩
  have hivt := intermediate_value_Icc' (le_of_lt hg) hcont hmem
  rcases hivt with ⟨g_star, hg_icc, hDg⟩
  have hpos : 0 < g_star := by
    rcases eq_or_lt_of_le hg_icc.1 with hzero | hlt
    · rw [← hzero] at hDg; linarith
    · exact hlt
  have hlt_edit : g_star < g_edit := by
    rcases eq_or_lt_of_le hg_icc.2 with heq | hlt
    · rw [heq] at hDg; linarith
    · exact hlt
  exact ⟨g_star, ⟨hpos, hlt_edit⟩, hDg⟩

/-- **Uniqueness & Strict Monotone Contraction of Small-Step Projected SGD to `g*`:**
If `D` is continuous, strictly antitone on `[0, g_edit]`, and `L_D`-Lipschitz on `[0, g_edit]`,
then:
1. the interior absorption equilibrium `g* ∈ (0, g_edit)` is UNIQUE in `[0, g_edit]`, and
2. for every step size `0 < η` with `η * L_D < 1`, the 1-D SGD map `S(g) = g + η * D(g)` leaves
   `[0, g_edit]` invariant and strictly contracts every `g ≠ g*` toward `g*` without overshooting. -/
theorem absorption_equilibrium_unique_and_attracting (D : ℝ → ℝ) (g_edit L_D η : ℝ)
    (hg : 0 < g_edit) (hη : 0 < η) (hstep : η * L_D < 1)
    (hcont : ContinuousOn D (Set.Icc 0 g_edit))
    (hanti : StrictAntiOn D (Set.Icc 0 g_edit))
    (hlip : ∀ a ∈ Set.Icc 0 g_edit, ∀ b ∈ Set.Icc 0 g_edit, |D a - D b| ≤ L_D * |a - b|)
    (h0 : 0 < D 0) (h1 : D g_edit < 0) :
    ∃ g_star ∈ Set.Ioo 0 g_edit,
      D g_star = 0 ∧
      (∀ g ∈ Set.Icc 0 g_edit, D g = 0 → g = g_star) ∧
      (∀ g ∈ Set.Icc 0 g_edit,
        g + η * D g ∈ Set.Icc 0 g_edit ∧
          (g ≠ g_star → |g + η * D g - g_star| < |g - g_star|)) := by
  rcases absorption_equilibrium_exists D g_edit hg hcont h0 h1 with ⟨g_star, hg_ioo, hDg⟩
  have hg_icc : g_star ∈ Set.Icc 0 g_edit := ⟨le_of_lt hg_ioo.1, le_of_lt hg_ioo.2⟩
  refine ⟨g_star, hg_ioo, hDg, ?_, ?_⟩
  · intro g hg_mem hD0
    rcases lt_trichotomy g g_star with hlt | heq | hgt
    · have := hanti hg_mem hg_icc hlt; linarith
    · exact heq
    · have := hanti hg_icc hg_mem hgt; linarith
  · intro g hg_mem
    rcases lt_trichotomy g g_star with hlt | rfl | hgt
    · have hDpos : 0 < D g := by
        have := hanti hg_mem hg_icc hlt; linarith
      have hlip_g := hlip g hg_mem g_star hg_icc
      rw [hDg, sub_zero, abs_of_pos hDpos, abs_of_neg (sub_neg.mpr hlt)] at hlip_g
      have hS_gt : g < g + η * D g := by nlinarith
      have hS_lt : g + η * D g < g_star := by nlinarith
      refine ⟨⟨by linarith [hg_mem.1], by linarith [hg_ioo.2]⟩, fun _ => ?_⟩
      rw [abs_of_neg (by linarith), abs_of_neg (by linarith)]
      linarith
    · refine ⟨by simpa [hDg] using hg_icc, fun hne => absurd rfl hne⟩
    · have hDneg : D g < 0 := by
        have := hanti hg_icc hg_mem hgt; linarith
      have hlip_g := hlip g hg_mem g_star hg_icc
      rw [hDg, sub_zero, abs_of_neg hDneg, abs_of_pos (sub_pos.mpr hgt)] at hlip_g
      have hS_lt : g + η * D g < g := by nlinarith
      have hS_gt : g_star < g + η * D g := by nlinarith
      refine ⟨⟨by linarith [hg_ioo.1], by linarith [hg_mem.2]⟩, fun _ => ?_⟩
      rw [abs_of_pos (by linarith), abs_of_pos (by linarith)]
      linarith

/-- **Bare-SGD `c²` / `c⁻²` Gauge Sensitivity vs. `EditGauge` & `CouplingGauge` Invariance:**
Under the gated-unit rescaling `(u, d) ↦ (c • u, c⁻¹ • d)` (`c ≠ 0`):
1. the forward gated write is strictly invariant (`EditGauge.glu_gauge_invariant`),
2. the edge product `(c a)((c⁻¹ d) r)` is strictly invariant (`CouplingGauge.edge_term_gauge`),
3. the parameter-space squared norm of a fixed functional edit `Δd ↦ c⁻¹ • Δd` scales by `(c²)⁻¹`,
4. the functional write change produced by bare SGD on `d` scales by `c²` (and the gauge-invariant
   cost product `‖c • u‖ * ‖c⁻¹ • Δd‖ = ‖u‖ * ‖Δd‖` stays invariant via `EditGauge.gauge_costs`). -/
theorem bare_sgd_gauge_sensitivity_vs_gram_invariance
    {U D : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup D] [NormedSpace ℝ D]
    (act : ℝ → ℝ) (w u x : U) (d Δd g_out : D) (c η ax ax' r_val : ℝ) (hc : c ≠ 0) :
    gluWrite act w (c • u) (c⁻¹ • d) x = gluWrite act w u d x ∧
      (c * ax) * ((c⁻¹ * ax') * r_val) = ax * (ax' * r_val) ∧
      ‖c • u‖ * ‖c⁻¹ • Δd‖ = ‖u‖ * ‖Δd‖ ∧
      ‖c⁻¹ • Δd‖ ^ 2 = (c ^ 2)⁻¹ * ‖Δd‖ ^ 2 ∧
      (c * ax') • (-η • ((c * ax) • g_out)) = (c ^ 2) • (ax' • (-η • (ax • g_out))) := by
  refine ⟨glu_gauge_invariant act w u c hc d x,
    edge_term_gauge c ax ax' r_val hc,
    (gauge_costs c hc u d Δd).1, ?_, ?_⟩
  · rw [norm_smul, Real.norm_eq_abs, abs_inv, mul_pow, inv_pow, sq_abs]
  · simp only [smul_smul]
    congr 1
    ring

/-- **Bridge 1 to `CommitmentKinematics` (`first_divergence_is_pure_term2`):**
For ungrafted vs. grafted SGD trajectories sharing update rule `F` and initialization `z' 0 = z 0`,
any divergence `z' T ≠ z T` localizes to an exact earliest step `t < T` where `term3 = 0`,
`b' t ≠ b t`, and `z' (t + 1) - z (t + 1) = term2 ≠ 0`. -/
theorem grafted_sgd_first_divergence_is_pure_term2
    {Z B : Type*} [AddCommGroup Z]
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z) (T : ℕ)
    (hz : ∀ t < T, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F t (b' t) (z' t))
    (h0 : z' 0 = z 0) (hne : z' T ≠ z T) :
    ∃ t < T,
      (∀ s ≤ t, z' s = z s) ∧
      b' t ≠ b t ∧
      term3 F b z z' t = 0 ∧
      z' (t + 1) - z (t + 1) = term2 F b b' z' t ∧
      term2 F b b' z' t ≠ 0 :=
  first_divergence_is_pure_term2 F b b' z z' T hz hz' h0 hne

/-- **Bridge 2 to `CommitmentKinematics` (`no_basin_flip_of_lipschitz_clearance`):**
When an edited SGD trajectory `z'` starts from a Gram-KKT-certified least-Euclidean initial edit
`z' 0 - z 0 = gramSynthesize r lam` (so `‖z' 0 - z 0‖ = √(lam · h)` by `kkt_value_identity`),
and shares recipe `F` and configuration `b` across `[0, T)` with `L`-Lipschitz dynamics and
`K`-Lipschitz observable `m`, Gram-computed clearance
`∀ t ≤ T, K * L^t * √(lam · h) < |m (z t) - θ|` certifies ZERO threshold/basin flips relative to
`z` across `[0, T]` (and transfers `NoEventOnWindow` to `z'`). -/
theorem edited_sgd_no_basin_flip_certified
    {E B : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {K_rows : ℕ}
    (r : Fin K_rows → E) (h lam : Fin K_rows → ℝ)
    (hcert : IsKKTCertificate r h lam)
    (F : ℕ → B → E → E) (b b' : ℕ → B) (z z' : ℕ → E)
    (m : E → ℝ) (L K θ : ℝ) (T : ℕ)
    (hL : 0 ≤ L) (hK : 0 ≤ K)
    (hinit : z' 0 - z 0 = gramSynthesize r lam)
    (hz : ∀ t < T, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F t (b' t) (z' t))
    (hcfg : ∀ t < T, b' t = b t)
    (hFlip : ∀ t < T, ∀ u v : E, ‖F t (b t) u - F t (b t) v‖ ≤ L * ‖u - v‖)
    (hmlip : ∀ u v : E, |m u - m v| ≤ K * ‖u - v‖)
    (hclear : ∀ t ≤ T, K * L ^ t * Real.sqrt (lam ⬝ᵥ h) < |m (z t) - θ|) :
    (∀ t ≤ T, (θ ≤ m (z' t) ↔ θ ≤ m (z t))) ∧
      (NoEventOnWindow (fun t => m (z t)) θ 0 (T + 1) →
        NoEventOnWindow (fun t => m (z' t)) θ 0 (T + 1)) := by
  have hnorm0 : ‖z' 0 - z 0‖ = Real.sqrt (lam ⬝ᵥ h) := by
    rw [hinit, ← (kkt_value_identity r h lam hcert.compSlack).1,
      Real.sqrt_sq (norm_nonneg _)]
  have hclear' : ∀ t ≤ T, K * L ^ t * ‖z' 0 - z 0‖ < |m (z t) - θ| := by
    intro t ht
    rw [hnorm0]
    exact hclear t ht
  exact ⟨no_basin_flip_of_lipschitz_clearance F b b' z z' m L K θ T hL hK hz hz' hcfg hFlip
      hmlip hclear',
    no_event_window_of_lipschitz_clearance F b b' z z' m L K θ T hL hK hz hz' hcfg hFlip
      hmlip hclear'⟩

end SGDRetentionAndBridge

end SequenceOptim.Foundations.ExactGramEditDichotomy
