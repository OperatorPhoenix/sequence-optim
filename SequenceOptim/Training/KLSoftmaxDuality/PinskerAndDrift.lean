import Mathlib
import SequenceOptim.Training.KLSoftmaxDuality.GibbsAndRLHF

/-!
# Elementary Pinsker's Inequality, Sharpness of Constant `2` and KL-Constrained RLHF Drift

Proves the elementary binary Pinsker inequality (`binary_kl_ge_two_sq`), binary data processing
(`klDiv_ge_binary_kl`), full finite Pinsker's inequality (`pinsker_inequality`,
`tvDist_le_sqrt_half_klDiv`, `l1_le_sqrt_two_klDiv`), KL-constrained RLHF vector and scalar
output-drift ceilings (`kl_rlhf_output_drift_ceiling`, `kl_rlhf_budget_drift_ceiling`,
`kl_rlhf_scalar_readout_drift_ceiling`), and exact unimprovability of constant `2`
(`pinsker_constant_sharp`).
-/

namespace SequenceOptim.Training.KLSoftmaxDuality

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction

noncomputable section

section PinskerAndDrift

/-- Boundary case `a = 0` of binary Pinsker: `2 b² ≤ -log (1 - b)` for `b ∈ [0, 1)`. -/
private theorem binary_kl_zero_ge_two_sq {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) :
    2 * b ^ 2 ≤ -Real.log (1 - b) := by
  let g : ℝ → ℝ := fun t => -Real.log (1 - t) - 2 * t ^ 2
  have hderiv : ∀ t ∈ Set.Icc (0 : ℝ) b, HasDerivAt g ((1 - 2 * t) ^ 2 / (1 - t)) t := fun t ht => by
    have h1t : 0 < 1 - t := by linarith [ht.2, hb1]
    exact ((((hasDerivAt_id t).const_sub (1 : ℝ)).log h1t.ne').neg.sub
      ((hasDerivAt_pow 2 t).const_mul (2 : ℝ))).congr_deriv (by simp; field_simp [h1t.ne']; ring)
  have hmono : MonotoneOn g (Set.Icc 0 b) := monotoneOn_of_deriv_nonneg (convex_Icc 0 b)
    (fun t ht => (hderiv t ht).continuousAt.continuousWithinAt)
    (fun t ht => (hderiv t (interior_subset ht)).differentiableAt.differentiableWithinAt)
    (fun t ht => by
      have ht_icc := interior_subset ht
      rw [(hderiv t ht_icc).deriv]; exact div_nonneg (sq_nonneg _) (by linarith [ht_icc.2, hb1]))
  have h0b := hmono ⟨le_rfl, hb0⟩ ⟨hb0, le_rfl⟩ hb0
  have hg0 : g 0 = 0 := by simp [g]
  dsimp only [g] at h0b; linarith

/-- **Elementary Binary Pinsker Inequality:**
For all `a ∈ [0, 1]` and `b ∈ (0, 1)`,
`2 (a - b)² ≤ a log (a / b) + (1 - a) log ((1 - a) / (1 - b))`. -/
theorem binary_kl_ge_two_sq {a b : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1) (hb0 : 0 < b) (hb1 : b < 1) :
    2 * (a - b) ^ 2 ≤ a * Real.log (a / b) + (1 - a) * Real.log ((1 - a) / (1 - b)) := by
  rcases eq_or_lt_of_le ha0 with rfl | ha_pos
  · simpa [Real.log_inv] using binary_kl_zero_ge_two_sq hb0.le hb1
  rcases eq_or_lt_of_le ha1 with rfl | ha_lt1
  · have h := binary_kl_zero_ge_two_sq (sub_nonneg.mpr hb1.le) (by linarith : 1 - b < 1)
    rw [show 1 - (1 - b) = b by ring] at h; simpa [Real.log_inv] using h
  · let g : ℝ → ℝ := fun t =>
      a * Real.log a - a * Real.log t + (1 - a) * Real.log (1 - a) - (1 - a) * Real.log (1 - t) -
        2 * (a - t) ^ 2
    have hg_eq : ∀ t : ℝ, 0 < t → t < 1 →
        g t = a * Real.log (a / t) + (1 - a) * Real.log ((1 - a) / (1 - t)) - 2 * (a - t) ^ 2 :=
      fun t ht0 ht1 => by
        dsimp only [g]; rw [Real.log_div ha_pos.ne' ht0.ne', Real.log_div (sub_pos.mpr ha_lt1).ne' (sub_pos.mpr ht1).ne']; ring
    have hderiv : ∀ t : ℝ, 0 < t → t < 1 → HasDerivAt g ((t - a) * (1 - 2 * t) ^ 2 / (t * (1 - t))) t :=
      fun t ht0 ht1 => by
        have h1t : 0 < 1 - t := sub_pos.mpr ht1
        have hcomb := ((((hasDerivAt_const t (a * Real.log a)).sub ((Real.hasDerivAt_log ht0.ne').const_mul a)).add
          (hasDerivAt_const t ((1 - a) * Real.log (1 - a)))).sub
          ((((hasDerivAt_id t).const_sub (1 : ℝ)).log h1t.ne').const_mul (1 - a))).sub
          ((((hasDerivAt_id t).const_sub a).pow 2).const_mul (2 : ℝ))
        exact hcomb.congr_deriv (by simp; field_simp [ht0.ne', h1t.ne']; ring)
    have hga : g a = 0 := by
      rw [hg_eq a ha_pos ha_lt1, div_self ha_pos.ne', div_self (sub_pos.mpr ha_lt1).ne', Real.log_one]; ring
    have hgb_nonneg : 0 ≤ g b := by
      rcases le_total b a with hba | hab
      · have hanti : AntitoneOn g (Set.Icc b a) := antitoneOn_of_deriv_nonpos (convex_Icc b a)
          (fun t ht => (hderiv t (lt_of_lt_of_le hb0 ht.1) (lt_of_le_of_lt ht.2 ha_lt1)).continuousAt.continuousWithinAt)
          (fun t ht => (hderiv t (lt_of_lt_of_le hb0 (interior_subset ht).1)
            (lt_of_le_of_lt (interior_subset ht).2 ha_lt1)).differentiableAt.differentiableWithinAt)
          (fun t ht => by
            have ht_icc := interior_subset ht
            have ht0 := lt_of_lt_of_le hb0 ht_icc.1; have ht1 := lt_of_le_of_lt ht_icc.2 ha_lt1
            rw [(hderiv t ht0 ht1).deriv]
            exact div_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr ht_icc.2) (sq_nonneg _))
              (mul_pos ht0 (sub_pos.mpr ht1)).le)
        linarith [hanti ⟨le_rfl, hba⟩ ⟨hba, le_rfl⟩ hba]
      · have hmono : MonotoneOn g (Set.Icc a b) := monotoneOn_of_deriv_nonneg (convex_Icc a b)
          (fun t ht => (hderiv t (lt_of_lt_of_le ha_pos ht.1) (lt_of_le_of_lt ht.2 hb1)).continuousAt.continuousWithinAt)
          (fun t ht => (hderiv t (lt_of_lt_of_le ha_pos (interior_subset ht).1)
            (lt_of_le_of_lt (interior_subset ht).2 hb1)).differentiableAt.differentiableWithinAt)
          (fun t ht => by
            have ht_icc := interior_subset ht
            have ht0 := lt_of_lt_of_le ha_pos ht_icc.1; have ht1 := lt_of_le_of_lt ht_icc.2 hb1
            rw [(hderiv t ht0 ht1).deriv]
            exact div_nonneg (mul_nonneg (sub_nonneg.mpr ht_icc.1) (sq_nonneg _)) (mul_pos ht0 (sub_pos.mpr ht1)).le)
        linarith [hmono ⟨le_rfl, hab⟩ ⟨hab, le_rfl⟩ hab]
    rw [hg_eq b hb0 hb1] at hgb_nonneg; linarith

/-- **Binary Event Data-Processing Inequality (`D_KL(p ‖ q) ≥ d_KL(P(A) ‖ Q(A))`):**
Coarse-graining onto any proper event `A` cannot increase KL divergence. -/
theorem klDiv_ge_binary_kl {ι : Type*} [Fintype ι] [DecidableEq ι]
    {p q : ι → ℝ} (hp : IsProbVec p) (hq : IsStrictProbVec q)
    (A : Finset ι) (hA : A.Nonempty) (hAc : Aᶜ.Nonempty) :
    let P_A := ∑ i ∈ A, p i
    let Q_A := ∑ i ∈ A, q i
    P_A * Real.log (P_A / Q_A) + (1 - P_A) * Real.log ((1 - P_A) / (1 - Q_A)) ≤ klDiv p q := by
  intro P_A Q_A
  have hPAc : ∑ i ∈ Aᶜ, p i = 1 - P_A := by linarith [(Finset.sum_add_sum_compl A p).trans hp.2]
  have hQAc : ∑ i ∈ Aᶜ, q i = 1 - Q_A := by linarith [(Finset.sum_add_sum_compl A q).trans hq.2]
  have h1 := log_sum_inequality A p q (fun i _ => hp.1 i) (fun i _ => hq.1 i) (Finset.sum_pos (fun i _ => hq.1 i) hA)
  have h2 := log_sum_inequality Aᶜ p q (fun i _ => hp.1 i) (fun i _ => hq.1 i) (Finset.sum_pos (fun i _ => hq.1 i) hAc)
  rw [hPAc, hQAc] at h2
  have hkl_split : klDiv p q = (∑ i ∈ A, p i * Real.log (p i / q i)) + ∑ i ∈ Aᶜ, p i * Real.log (p i / q i) :=
    (Finset.sum_add_sum_compl A (fun i => p i * Real.log (p i / q i))).symm
  linarith

/-- **Pinsker's Inequality (`Pinsker 1964`, `Csiszár 1967`, `Kullback 1967` — Theorem 2a):**
For any finite probability vector `p` and strictly positive probability vector `q`,
`2 * (tvDist p q)² ≤ klDiv p q`. -/
theorem pinsker_inequality {ι : Type*} [Fintype ι] {p q : ι → ℝ}
    (hp : IsProbVec p) (hq : IsStrictProbVec q) :
    2 * (tvDist p q) ^ 2 ≤ klDiv p q := by
  classical
  let A : Finset ι := Finset.univ.filter (fun i => q i ≤ p i)
  have htv_eq : tvDist p q = (∑ i ∈ A, p i) - ∑ i ∈ A, q i := by
    have hsplit : ∑ i : ι, |p i - q i| = (∑ i ∈ A, (p i - q i)) + ∑ i ∈ Aᶜ, (q i - p i) := by
      rw [← Finset.sum_add_sum_compl A (fun i => |p i - q i|)]
      refine congrArg₂ (· + ·)
        (Finset.sum_congr rfl fun i hi => abs_of_nonneg (sub_nonneg.mpr (Finset.mem_filter.mp hi).2))
        (Finset.sum_congr rfl fun i hi => by
          have hlt : p i < q i := lt_of_not_ge fun h => Finset.mem_compl.mp hi (Finset.mem_filter.mpr ⟨Finset.mem_univ i, h⟩)
          rw [abs_of_neg (sub_neg.mpr hlt)]; ring)
    have hzero : (∑ i ∈ A, (p i - q i)) + ∑ i ∈ Aᶜ, (p i - q i) = 0 := by
      rw [Finset.sum_add_sum_compl, Finset.sum_sub_distrib, hp.2, hq.2, sub_self]
    have hneg : ∑ i ∈ Aᶜ, (q i - p i) = -∑ i ∈ Aᶜ, (p i - q i) := by
      rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun _ _ => by ring
    unfold tvDist; rw [hsplit, show ∑ i ∈ Aᶜ, (q i - p i) = ∑ i ∈ A, (p i - q i) by linarith, Finset.sum_sub_distrib]; ring
  by_cases hA : A.Nonempty
  · by_cases hAc : Aᶜ.Nonempty
    · have hPA1 : ∑ i ∈ A, p i ≤ 1 := (Finset.sum_le_univ_sum_of_nonneg hp.1).trans_eq hp.2
      have hQA1 : ∑ i ∈ A, q i < 1 := by
        linarith [Finset.sum_pos (fun i _ => hq.1 i) hAc, (Finset.sum_add_sum_compl A q).trans hq.2]
      rw [htv_eq]
      exact (binary_kl_ge_two_sq (Finset.sum_nonneg fun i _ => hp.1 i) hPA1
        (Finset.sum_pos (fun i _ => hq.1 i) hA) hQA1).trans (klDiv_ge_binary_kl hp hq A hA hAc)
    · have hA_univ : A = Finset.univ := Finset.eq_univ_iff_forall.mpr fun i => by_contra fun hi =>
        Finset.notMem_empty i ((Finset.not_nonempty_iff_eq_empty.mp hAc) ▸ Finset.mem_compl.mpr hi)
      rw [htv_eq, hA_univ, hp.2, hq.2, sub_self]; nlinarith [klDiv_nonneg hp hq]
  · rw [htv_eq, Finset.not_nonempty_iff_eq_empty.mp hA, Finset.sum_empty, Finset.sum_empty, sub_self]
    nlinarith [klDiv_nonneg hp hq]

/-- Square-root TV form of Pinsker's inequality: `tvDist p q ≤ √(klDiv p q / 2)`. -/
theorem tvDist_le_sqrt_half_klDiv {ι : Type*} [Fintype ι] {p q : ι → ℝ}
    (hp : IsProbVec p) (hq : IsStrictProbVec q) :
    tvDist p q ≤ Real.sqrt (klDiv p q / 2) := by
  have htv_nn : 0 ≤ tvDist p q := mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ => abs_nonneg _)
  rw [← Real.sqrt_sq htv_nn]; exact Real.sqrt_le_sqrt (by linarith [pinsker_inequality hp hq])

/-- `ℓ₁` form of Pinsker's inequality: `∑_i |p_i - q_i| ≤ √(2 * klDiv p q)`. -/
theorem l1_le_sqrt_two_klDiv {ι : Type*} [Fintype ι] {p q : ι → ℝ}
    (hp : IsProbVec p) (hq : IsStrictProbVec q) :
    ∑ i : ι, |p i - q i| ≤ Real.sqrt (2 * klDiv p q) := by
  have hsq : 2 * Real.sqrt (klDiv p q / 2) = Real.sqrt (2 * klDiv p q) := by
    rw [show (2 : ℝ) = Real.sqrt 4 by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)],
      ← Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4)]; congr 1; ring
  rw [show ∑ i : ι, |p i - q i| = 2 * tvDist p q by unfold tvDist; ring]
  linarith [tvDist_le_sqrt_half_klDiv hp hq]

/-- **KL-Constrained RLHF Vector Output-Drift Ceiling (Theorem 2b):**
`‖E_p[V] - E_q[V]‖ ≤ √(D_KL(p ‖ q) / 2) * D` for any readout `V : ι → E` of diameter `≤ D`. -/
theorem kl_rlhf_output_drift_ceiling {ι E : Type*} [Fintype ι]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p q : ι → ℝ} (hp : IsProbVec p) (hq : IsStrictProbVec q)
    (V : ι → E) {D : ℝ} (hD0 : 0 ≤ D) (hD : ∀ j k : ι, ‖V j - V k‖ ≤ D) :
    ‖∑ i : ι, p i • V i - ∑ i : ι, q i • V i‖ ≤ Real.sqrt (klDiv p q / 2) * D :=
  (prob_diff_norm_le_tvDist_mul_diam hp.2 hq.2 V hD).trans
    (mul_le_mul_of_nonneg_right (tvDist_le_sqrt_half_klDiv hp hq) hD0)

/-- Budgeted KL-constraint corollary: `D_KL(p ‖ q) ≤ B → ‖E_p[V] - E_q[V]‖ ≤ √(B / 2) * D`. -/
theorem kl_rlhf_budget_drift_ceiling {ι E : Type*} [Fintype ι]
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    {p q : ι → ℝ} (hp : IsProbVec p) (hq : IsStrictProbVec q)
    {B : ℝ} (hB : klDiv p q ≤ B)
    (V : ι → E) {D : ℝ} (hD0 : 0 ≤ D) (hD : ∀ j k : ι, ‖V j - V k‖ ≤ D) :
    ‖∑ i : ι, p i • V i - ∑ i : ι, q i • V i‖ ≤ Real.sqrt (B / 2) * D :=
  (kl_rlhf_output_drift_ceiling hp hq V hD0 hD).trans
    (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (by linarith)) hD0)

/-- Bounded scalar reward / logit readout drift ceiling:
if `∀ i, |f i| ≤ M`, then `|E_p[f] - E_q[f]| ≤ √(2 * D_KL(p ‖ q)) * M`. -/
theorem kl_rlhf_scalar_readout_drift_ceiling {ι : Type*} [Fintype ι]
    {p q : ι → ℝ} (hp : IsProbVec p) (hq : IsStrictProbVec q)
    (f : ι → ℝ) {M : ℝ} (hM : 0 ≤ M) (hf : ∀ i : ι, |f i| ≤ M) :
    |(∑ i : ι, p i * f i) - ∑ i : ι, q i * f i| ≤ Real.sqrt (2 * klDiv p q) * M := by
  have hvec := kl_rlhf_output_drift_ceiling hp hq f (by linarith : 0 ≤ 2 * M) fun j k => by
    rw [Real.norm_eq_abs]; linarith [abs_sub (f j) (f k), hf j, hf k]
  simp only [smul_eq_mul, Real.norm_eq_abs] at hvec
  have hsq : Real.sqrt (klDiv p q / 2) * (2 * M) = Real.sqrt (2 * klDiv p q) * M := by
    have h2 : (2 : ℝ) = Real.sqrt 4 := by
      rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 2)]
    calc Real.sqrt (klDiv p q / 2) * (2 * M) = (Real.sqrt 4 * Real.sqrt (klDiv p q / 2)) * M := by rw [← h2]; ring
      _ = Real.sqrt (4 * (klDiv p q / 2)) * M := by rw [← Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4)]
      _ = Real.sqrt (2 * klDiv p q) * M := by congr 2; ring
  linarith

private lemma binary_uniform_kl_sub_quad_neg {c : ℝ} (hc : 2 < c) :
    let t0 : ℝ := Real.sqrt (1 - 2 / c) / 2
    0 < t0 ∧ t0 < 1 ∧
      ((1 + t0) / 2) * Real.log (1 + t0) + ((1 - t0) / 2) * Real.log (1 - t0) - c * (t0 / 2) ^ 2 < 0 := by
  have hc_pos : 0 < c := by linarith
  have hgap_pos : 0 < 1 - 2 / c := by rw [sub_pos, div_lt_one hc_pos]; exact hc
  set t0 : ℝ := Real.sqrt (1 - 2 / c) / 2
  have ht0_pos : 0 < t0 := div_pos (Real.sqrt_pos.mpr hgap_pos) (by norm_num)
  have ht0_sq : t0 ^ 2 = (1 - 2 / c) / 4 := by dsimp only [t0]; rw [div_pow, Real.sq_sqrt hgap_pos.le]; norm_num
  have ht0_lt1 : t0 < 1 := by
    have hlt : Real.sqrt (1 - 2 / c) < 1 := by
      rw [Real.sqrt_lt' (by norm_num : (0 : ℝ) < 1)]; linarith [div_pos (by norm_num : (0 : ℝ) < 2) hc_pos]
    dsimp only [t0]; linarith
  let h : ℝ → ℝ := fun t => ((1 + t) / 2) * Real.log (1 + t) + ((1 - t) / 2) * Real.log (1 - t) - c * (t / 2) ^ 2
  let h' : ℝ → ℝ := fun t => (1 / 2) * (Real.log (1 + t) - Real.log (1 - t)) - (c / 2) * t
  have hh_deriv : ∀ t ∈ Set.Icc (0 : ℝ) t0, HasDerivAt h (h' t) t := fun t ht => by
    have h1p : 0 < 1 + t := by linarith [ht.1]
    have h1m : 0 < 1 - t := by linarith [ht.2, ht0_lt1]
    have hd1 := (((hasDerivAt_id t).const_add (1 : ℝ)).div_const (2 : ℝ)).mul
      (((hasDerivAt_id t).const_add (1 : ℝ)).log h1p.ne')
    have hd2 := (((hasDerivAt_id t).const_sub (1 : ℝ)).div_const (2 : ℝ)).mul
      (((hasDerivAt_id t).const_sub (1 : ℝ)).log h1m.ne')
    have hd3 := (((hasDerivAt_id t).div_const (2 : ℝ)).pow 2).const_mul c
    exact ((hd1.add hd2).sub hd3).congr_deriv (by dsimp only [h']; simp; field_simp [h1p.ne', h1m.ne']; ring)
  have hh'_deriv : ∀ t ∈ Set.Icc (0 : ℝ) t0, HasDerivAt h' (1 / (1 - t ^ 2) - c / 2) t := fun t ht => by
    have h1p : 0 < 1 + t := by linarith [ht.1]
    have h1m : 0 < 1 - t := by linarith [ht.2, ht0_lt1]
    have h1sq : 1 - t ^ 2 ≠ 0 := by nlinarith
    exact ((((((hasDerivAt_id t).const_add (1 : ℝ)).log h1p.ne').sub
      (((hasDerivAt_id t).const_sub (1 : ℝ)).log h1m.ne')).const_mul (1 / 2 : ℝ)).sub
      ((hasDerivAt_id t).const_mul (c / 2))).congr_deriv (by dsimp only [id]; field_simp [h1p.ne', h1m.ne', h1sq]; ring)
  have hh'_strictAnti : StrictAntiOn h' (Set.Icc 0 t0) := strictAntiOn_of_deriv_neg (convex_Icc 0 t0)
    (fun t ht => (hh'_deriv t ht).continuousAt.continuousWithinAt) fun t ht => by
      have ht_icc := interior_subset ht
      rw [(hh'_deriv t ht_icc).deriv]
      have h1mt2_gt : 2 / c < 1 - t ^ 2 := by nlinarith [ht_icc.1, ht_icc.2, ht0_sq, hgap_pos]
      have h1mt2_pos := lt_trans (div_pos (by norm_num) hc_pos) h1mt2_gt
      have hinv : 1 / (1 - t ^ 2) < c / 2 := by
        rw [div_lt_div_iff₀ h1mt2_pos (by norm_num : (0 : ℝ) < 2)]
        have hmul := mul_lt_mul_of_pos_left h1mt2_gt hc_pos
        rw [show c * (2 / c) = 2 by field_simp [hc_pos.ne']] at hmul; linarith
      linarith
  have hh_strictAnti : StrictAntiOn h (Set.Icc 0 t0) := strictAntiOn_of_deriv_neg (convex_Icc 0 t0)
    (fun t ht => (hh_deriv t ht).continuousAt.continuousWithinAt) fun t ht => by
      have ht_icc := interior_subset ht; rw [interior_Icc] at ht
      rw [(hh_deriv t ht_icc).deriv]
      have h0 : h' 0 = 0 := by simp [h']
      linarith [hh'_strictAnti ⟨le_rfl, ht0_pos.le⟩ ht_icc ht.1]
  have h0 : h 0 = 0 := by simp [h]
  have hlt := hh_strictAnti ⟨le_rfl, ht0_pos.le⟩ ⟨ht0_pos.le, le_rfl⟩ ht0_pos
  rw [h0] at hlt
  exact ⟨ht0_pos, ht0_lt1, hlt⟩

/-- **Exact Sharpness of Pinsker's Constant `2`:**
For every `c > 2`, there exist finite probability vectors `p, q : Fin 2 → ℝ` strictly violating
`c * (tvDist p q)² ≤ klDiv p q`. -/
theorem pinsker_constant_sharp {c : ℝ} (hc : 2 < c) :
    ∃ p q : Fin 2 → ℝ, IsProbVec p ∧ IsStrictProbVec q ∧ klDiv p q < c * (tvDist p q) ^ 2 := by
  let t0 : ℝ := Real.sqrt (1 - 2 / c) / 2
  obtain ⟨ht0_pos, ht0_lt1, hneg⟩ := binary_uniform_kl_sub_quad_neg hc
  change 0 < t0 at ht0_pos
  change t0 < 1 at ht0_lt1
  change ((1 + t0) / 2) * Real.log (1 + t0) + ((1 - t0) / 2) * Real.log (1 - t0) - c * (t0 / 2) ^ 2 < 0 at hneg
  let p : Fin 2 → ℝ := fun i => if i = 0 then (1 + t0) / 2 else (1 - t0) / 2
  let q : Fin 2 → ℝ := fun _ => 1 / 2
  refine ⟨p, q, ⟨fun i => by fin_cases i <;> dsimp [p] <;> linarith, by rw [Fin.sum_univ_two]; dsimp [p]; ring⟩,
    ⟨fun _ => by dsimp [q]; norm_num, by rw [Fin.sum_univ_two]; dsimp [q]; norm_num⟩, ?_⟩
  have hkl_eq : klDiv p q = ((1 + t0) / 2) * Real.log (1 + t0) + ((1 - t0) / 2) * Real.log (1 - t0) := by
    unfold klDiv; rw [Fin.sum_univ_two]; dsimp [p, q]
    rw [show ((1 + t0) / 2) / (1 / 2) = 1 + t0 by ring, show ((1 - t0) / 2) / (1 / 2) = 1 - t0 by ring]
  have htv_eq : tvDist p q = t0 / 2 := by
    unfold tvDist; rw [Fin.sum_univ_two]; dsimp [p, q]
    rw [show (1 + t0) / 2 - 1 / 2 = t0 / 2 by ring, show (1 - t0) / 2 - 1 / 2 = -(t0 / 2) by ring,
      abs_neg, abs_of_pos (by linarith : 0 < t0 / 2)]; ring
  rw [hkl_eq, htv_eq]; linarith

end PinskerAndDrift

end

end SequenceOptim.Training.KLSoftmaxDuality
