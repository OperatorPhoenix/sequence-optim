import SequenceOptim.Foundations.SuperpositionWelchInterference
import SequenceOptim.Training.InfoNCEAlignmentUniformity.SimplexETFOptimality

/-!
# Representation Collapse Penalty & Oversubscribed `K > d + 1` Welch Floor

Establishes the exact representation collapse loss (`Real.log K`), its strict gap above the
Simplex-ETF optimum, the `K > finrank ℝ E + 1` impossibility obstruction for Simplex ETFs, strict
oversubscribed excess above the ETF floor, and the Welch coherence bridge for `K > d`.
-/

namespace SequenceOptim.Training.InfoNCEAlignmentUniformity

set_option autoImplicit false

open scoped BigOperators
open Finset
open SequenceOptim.Foundations.NeuralCollapseGeometry
open SequenceOptim.Foundations.SuperpositionWelchInterference

/-! ## Section 4: Representation Collapse Penalty & Oversubscribed `K > d + 1` Welch Floor -/

section CollapseAndWelchFloor

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- **Representation Collapse Loss (`infonce_collapse_eq_log_card`):**
When all embeddings collapse to a single unit vector `e₀`, InfoNCE equals `Real.log K`
identically (completely independent of inverse temperature `β`). -/
theorem infonce_collapse_eq_log_card {K : ℕ} (hK : 1 ≤ K) (β : ℝ) {e₀ : E} (he₀ : ‖e₀‖ = 1) :
    infoNCELoss β (fun _ : Fin K => e₀) (fun _ : Fin K => e₀) = Real.log (K : ℝ) := by
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (by omega)
  have hanchor : ∀ i : Fin K, infoNCEAnchor β (fun _ : Fin K => e₀) (fun _ : Fin K => e₀) i =
      Real.log (K : ℝ) := fun i => by
    rw [infoNCEAnchor_eq hK, real_inner_self_eq_norm_sq, he₀]
    simp only [one_pow, mul_one, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [Real.log_mul hKpos.ne' (Real.exp_pos β).ne', Real.log_exp]; ring
  unfold infoNCELoss
  simp_rw [hanchor, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hKpos.ne']

/-- **Exact Collapse-vs-Simplex-ETF Strict Gap (`infonce_collapse_strictly_worse_than_etf`):**
For every `K ≥ 2` and `β > 0`, representation collapse is strictly worse than the Simplex-ETF
optimum: `infoNCEETFFloor K β < Real.log K`. -/
theorem infonce_collapse_strictly_worse_than_etf {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β)
    {e₀ : E} (he₀ : ‖e₀‖ = 1) :
    infoNCEETFFloor K β < infoNCELoss β (fun _ : Fin K => e₀) (fun _ : Fin K => e₀) := by
  rw [infonce_collapse_eq_log_card (by omega) β he₀]
  unfold infoNCEETFFloor
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (by omega)
  have hK1pos : (0 : ℝ) < (K : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
    linarith
  have hexp_lt1 : Real.exp (-β * ((K : ℝ) / ((K : ℝ) - 1))) < 1 :=
    Real.exp_lt_one_iff.mpr (by nlinarith [mul_pos hβ (div_pos hKpos hK1pos)])
  exact Real.log_lt_log (by positivity) (by nlinarith)

/-- **Dimension Obstruction for Simplex ETFs (`oversubscribed_simplexETF_impossible`):**
In ANY finite-dimensional real inner-product space `E` with `finrank ℝ E + 1 < K`, NO `K`-element
Simplex ETF can exist (`K - 1` vectors of a Simplex ETF are linearly independent!). -/
theorem oversubscribed_simplexETF_impossible [FiniteDimensional ℝ E] {K : ℕ} (hK : 2 ≤ K)
    (hover : Module.finrank ℝ E + 1 < K) (v : Fin K → E) :
    ¬ IsSimplexETF v := by
  intro hetf
  let w : Fin (K - 1) → E := fun a => v ⟨a.val, by omega⟩
  have hlin : LinearIndependent ℝ w := by
    rw [Fintype.linearIndependent_iff]
    intro c hc
    have hK1pos : (0 : ℝ) < (K : ℝ) - 1 := by
      have : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
      linarith
    have hnorm0 : ‖∑ a : Fin (K - 1), c a • w a‖ ^ 2 = 0 := by
      rw [hc, norm_zero, zero_pow two_ne_zero]
    have hexpand : ‖∑ a : Fin (K - 1), c a • w a‖ ^ 2 =
        ((K : ℝ) / ((K : ℝ) - 1)) * (∑ a : Fin (K - 1), (c a) ^ 2) -
          (1 / ((K : ℝ) - 1)) * (∑ a : Fin (K - 1), c a) ^ 2 := by
      rw [← real_inner_self_eq_norm_sq, sum_inner]
      have hrow : ∀ a : Fin (K - 1),
          inner ℝ (c a • w a) (∑ b : Fin (K - 1), c b • w b) =
            ((K : ℝ) / ((K : ℝ) - 1)) * (c a) ^ 2 -
              (1 / ((K : ℝ) - 1)) * (c a * ∑ b : Fin (K - 1), c b) := fun a => by
        rw [inner_sum, ← Finset.add_sum_erase Finset.univ
          (fun b => inner ℝ (c a • w a) (c b • w b)) (Finset.mem_univ a)]
        have hdiag : inner ℝ (c a • w a) (c a • w a) = (c a) ^ 2 := by
          rw [real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq,
            hetf.1 ⟨a.val, by omega⟩]; ring
        have hoff : ∀ b ∈ Finset.univ.erase a,
            inner ℝ (c a • w a) (c b • w b) = -(1 / ((K : ℝ) - 1)) * (c a * c b) := fun b hb => by
          have hne : (⟨a.val, by omega⟩ : Fin K) ≠ ⟨b.val, by omega⟩ := fun heq =>
            (Finset.mem_erase.mp hb).1 (Fin.ext (Fin.mk.inj heq).symm)
          rw [real_inner_smul_left, real_inner_smul_right, hetf.2 _ _ hne]
          unfold simplexCoherence; ring
        have hsum_er : ∑ b ∈ Finset.univ.erase a, c b = (∑ b : Fin (K - 1), c b) - c a := by
          linarith [Finset.add_sum_erase Finset.univ c (Finset.mem_univ a)]
        rw [hdiag, Finset.sum_congr rfl hoff, ← Finset.mul_sum, ← Finset.mul_sum, hsum_er]
        field_simp [hK1pos.ne']; ring
      simp_rw [hrow, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.sum_mul, sq]
    have hcs := sq_sum_le_card_mul_sum_sq (s := (Finset.univ : Finset (Fin (K - 1)))) (f := c)
    rw [Finset.card_univ, Fintype.card_fin, Nat.cast_sub (by omega), Nat.cast_one] at hcs
    have hclean : (K : ℝ) * (∑ a : Fin (K - 1), (c a) ^ 2) - (∑ a : Fin (K - 1), c a) ^ 2 = 0 := by
      have hmul := congrArg (· * ((K : ℝ) - 1)) (hexpand.symm.trans hnorm0)
      have hrew : (((K : ℝ) / ((K : ℝ) - 1)) * (∑ a : Fin (K - 1), (c a) ^ 2) -
          (1 / ((K : ℝ) - 1)) * (∑ a : Fin (K - 1), c a) ^ 2) * ((K : ℝ) - 1) =
          (K : ℝ) * (∑ a : Fin (K - 1), (c a) ^ 2) - (∑ a : Fin (K - 1), c a) ^ 2 := by
        field_simp [hK1pos.ne']
      linarith
    have hsum_sq_zero : ∑ a : Fin (K - 1), (c a) ^ 2 = 0 :=
      le_antisymm (by nlinarith) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hall := (Finset.sum_eq_zero_iff_of_nonneg fun a _ => sq_nonneg (c a)).mp hsum_sq_zero
    intro a; exact sq_eq_zero_iff.mp (hall a (Finset.mem_univ a))
  have hle := hlin.fintype_card_le_finrank
  rw [Fintype.card_fin] at hle; omega

/-- **Oversubscribed InfoNCE Strict Excess Above Simplex-ETF Floor:**
Whenever `finrank ℝ E + 1 < K`, NO pair of unit embeddings `(u, v)` in `E` can attain the
Simplex-ETF InfoNCE lower bound: `infoNCEETFFloor K β < infoNCELoss β u v` strictly! -/
theorem infonce_oversubscribed_strictly_above_etf_floor [FiniteDimensional ℝ E]
    {K : ℕ} (hK : 2 ≤ K) (hover : Module.finrank ℝ E + 1 < K)
    {β : ℝ} (hβ : 0 < β) {u v : Fin K → E} (hu : IsUnitFamily u) (hv : IsUnitFamily v) :
    infoNCEETFFloor K β < infoNCELoss β u v := by
  refine lt_of_le_of_ne (infonce_global_lower_bound hK hβ hu hv) fun heq => ?_
  exact oversubscribed_simplexETF_impossible hK hover v
    ((infonce_global_min_iff_aligned_simplexETF hK hβ hu hv).mp heq.symm).2

/-- Convert a `d × K` matrix `F` of column embeddings into `Fin K → EuclideanSpace ℝ (Fin d)`. -/
noncomputable def matColsToEuclidean {d K : ℕ} (F : Matrix (Fin d) (Fin K) ℝ) :
    Fin K → EuclideanSpace ℝ (Fin d) :=
  fun j => WithLp.toLp 2 (fun a => F a j)

theorem inner_matColsToEuclidean {d K : ℕ} (F : Matrix (Fin d) (Fin K) ℝ) (i j : Fin K) :
    inner ℝ (matColsToEuclidean F i) (matColsToEuclidean F j) = gram F i j := by
  rw [EuclideanSpace.inner_eq_star_dotProduct]
  simp only [matColsToEuclidean, gram, Matrix.mul_apply, Matrix.transpose_apply,
    star_trivial, dotProduct]
  exact Finset.sum_congr rfl fun a _ => mul_comm _ _

theorem isUnitFamily_matColsToEuclidean {d K : ℕ} {F : Matrix (Fin d) (Fin K) ℝ}
    (hunit : IsUnitDictionary F) :
    IsUnitFamily (matColsToEuclidean F) := fun j => by
  have hsq : ‖matColsToEuclidean F j‖ ^ 2 = 1 := by
    rw [← real_inner_self_eq_norm_sq, inner_matColsToEuclidean, hunit j]
  nlinarith [norm_nonneg (matColsToEuclidean F j)]

/-- **Oversubscribed `K > d` Welch Coherence Floor (`SuperpositionWelchInterference` bridge):**
For any oversubscribed unit embedding matrix `F : Matrix (Fin d) (Fin K) ℝ` (`0 < d < K`),
there exists a distinct pair `i ≠ j` with `welchBound d K ≤ |⟨v_i, v_j⟩|`. -/
theorem infonce_oversubscribed_welch_coherence_floor {d K : ℕ} (hd : 0 < d) (hK : d < K)
    {F : Matrix (Fin d) (Fin K) ℝ} (hunit : IsUnitDictionary F) :
    ∃ i j : Fin K, i ≠ j ∧
      welchBound d K ≤ |inner ℝ (matColsToEuclidean F i) (matColsToEuclidean F j)| := by
  obtain ⟨i, j, hij, hwb⟩ := welch_coherence_abs_floor hd hK F hunit
  exact ⟨i, j, hij, by simpa only [inner_matColsToEuclidean] using hwb⟩

/-- **Nonnegative-Cone Oversubscribed Anchor Floor:**
For any oversubscribed unit dictionary `F` in the nonnegative orthant (`∀ i j, 0 ≤ ⟨v_i, v_j⟩`,
e.g. ReLU-gated embeddings) with `0 < d < K` and `β > 0`, Welch interference forces a distinct
pair `i ≠ j` with `welchBound d K ≤ ⟨v_i, v_j⟩`, bounding anchor `i`'s aligned InfoNCE loss from
below by `log (1 + exp (-β * (1 - welchBound d K)))`! -/
theorem infonce_nonneg_oversubscribed_anchor_floor {d K : ℕ} (hd : 0 < d) (hK : d < K)
    {β : ℝ} (hβ : 0 < β) {F : Matrix (Fin d) (Fin K) ℝ} (hunit : IsUnitDictionary F)
    (hnn : ∀ i j : Fin K, 0 ≤ inner ℝ (matColsToEuclidean F i) (matColsToEuclidean F j)) :
    ∃ i : Fin K,
      Real.log (1 + Real.exp (-β * (1 - welchBound d K))) ≤
        infoNCEAnchor β (matColsToEuclidean F) (matColsToEuclidean F) i := by
  obtain ⟨i, j, hij, hwb⟩ := infonce_oversubscribed_welch_coherence_floor hd hK hunit
  have hge : welchBound d K ≤ inner ℝ (matColsToEuclidean F i) (matColsToEuclidean F j) := by
    rwa [abs_of_nonneg (hnn i j)] at hwb
  refine ⟨i, ?_⟩
  rw [infoNCEAnchor_eq_log_one_add (by omega)]
  have h1 : inner ℝ (matColsToEuclidean F i) (matColsToEuclidean F i) = 1 := by
    rw [inner_matColsToEuclidean, hunit i]
  have hsingle : Real.exp (β * (inner ℝ (matColsToEuclidean F i) (matColsToEuclidean F j) - 1)) ≤
      ∑ k ∈ Finset.univ.erase i,
        Real.exp (β * (inner ℝ (matColsToEuclidean F i) (matColsToEuclidean F k) -
          inner ℝ (matColsToEuclidean F i) (matColsToEuclidean F i))) := by
    rw [h1]
    exact Finset.single_le_sum
      (f := fun k => Real.exp (β * (inner ℝ (matColsToEuclidean F i) (matColsToEuclidean F k) - 1)))
      (fun _ _ => (Real.exp_pos _).le)
      (Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩)
  have hexp_mono : Real.exp (-β * (1 - welchBound d K)) ≤
      Real.exp (β * (inner ℝ (matColsToEuclidean F i) (matColsToEuclidean F j) - 1)) :=
    Real.exp_le_exp.mpr (by nlinarith)
  exact Real.log_le_log (by positivity) (by linarith)

end CollapseAndWelchFloor

end SequenceOptim.Training.InfoNCEAlignmentUniformity
