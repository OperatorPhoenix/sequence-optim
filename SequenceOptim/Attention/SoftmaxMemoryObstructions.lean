import SequenceOptim.Attention.SoftmaxQueryRank
import Mathlib.Topology.MetricSpace.HausdorffDimension
import Mathlib.Analysis.Normed.Module.Connected

/-!
# Nonlinear summaries for delayed softmax queries

For distinct scalar keys and queries, the exact response is an invertible linear
operator on the values. Its inverse norm controls how accurately a decoder can
answer after two value vectors have been assigned the same summary.
-/

namespace SequenceOptim.Attention.SoftmaxMemoryObstructions

open scoped Topology
open SequenceOptim.Attention.SoftmaxQueryRank

noncomputable section

/-- One value coordinate per public key; the Pi norm measures maximum absolute error. -/
abbrev Values (n : ℕ) := Fin n → ℝ

/-- The simultaneous softmax answers form a continuous linear equivalence of value space. -/
def responseEquiv {n : ℕ} (q k : Fin n → ℝ) (hq : Function.Injective q) (hk : Function.Injective k) :
    Values n ≃L[ℝ] Values n :=
  let A := (weights q k).mulVecLin
  let hi : Function.Injective A := distinct_queries_faithful q k hq hk
  (LinearEquiv.ofBijective A ⟨hi, LinearMap.injective_iff_surjective.mp hi⟩).toContinuousLinearEquiv

theorem responseEquiv_apply {n : ℕ} (q k : Fin n → ℝ) (hq : Function.Injective q)
    (hk : Function.Injective k) (v : Values n) (i : Fin n) :
    responseEquiv q k hq hk v i = answer k v (q i) := rfl

private theorem inverse_estimate {n : ℕ} (e : Values n ≃L[ℝ] Values n) (v : Values n) :
    ‖v‖ ≤ ‖e.symm.toContinuousLinearMap‖ * ‖e v‖ := by
  simpa using e.symm.toContinuousLinearMap.le_opNorm (e v)

private theorem scalar_antipodes {n : ℕ} (hn : 2 ≤ n) (S : Values n → ℝ)
    (hS : ContinuousOn S (Metric.sphere 0 1)) :
    ∃ v : Values n, ‖v‖ = 1 ∧ S v = S (-v) := by
  letI : Nonempty (Fin n) := ⟨⟨0, by omega⟩⟩
  let sphere := Metric.sphere (0 : Values n) 1
  have hrank : 1 < Module.rank ℝ (Values n) := by
    change 1 < Module.rank ℝ (Fin n → ℝ)
    rw [rank_fin_fun]
    exact_mod_cast (show 1 < n by omega)
  have hc := isPreconnected_sphere hrank (0 : Values n) 1
  have neg_mem {v : Values n} (hv : v ∈ sphere) : -v ∈ sphere := by
    simpa [sphere, Metric.mem_sphere, dist_zero_right] using hv
  have hneg : ContinuousOn (fun v => S (-v)) sphere :=
    hS.comp continuous_neg.continuousOn (fun _ hv => neg_mem hv)
  have hone : (1 : Values n) ∈ sphere := by simp [sphere]
  have get (a : Values n) (ha : a ∈ sphere) (hle : S a ≤ S (-a)) :
      ∃ v : Values n, ‖v‖ = 1 ∧ S v = S (-v) := by
    obtain ⟨v, hv, he⟩ := hc.intermediate_value₂ ha (neg_mem ha) hS hneg hle (by simpa using hle)
    exact ⟨v, by simpa [sphere, Metric.mem_sphere] using hv, he⟩
  rcases le_total (S 1) (S (-1)) with h | h
  · exact get 1 hone h
  · exact get (-1) (neg_mem hone) (by simpa using h)

/-- A continuous one-number summary on the unit sphere identifies two antipodes.
At least one produces sup-error at least the reciprocal inverse response norm, for any decoder. -/
theorem scalar_encoder_error {n : ℕ} (hn : 2 ≤ n) (e : Values n ≃L[ℝ] Values n)
    (S : Values n → ℝ) (hS : ContinuousOn S (Metric.sphere 0 1)) (D : ℝ → Values n) :
    ∃ v : Values n, ‖v‖ = 1 ∧ 1 ≤ ‖e.symm.toContinuousLinearMap‖ * ‖D (S v) - e v‖ := by
  obtain ⟨v, hv, he⟩ := scalar_antipodes hn S hS
  have hb : 2 * ‖e v‖ ≤ ‖D (S v) - e v‖ + ‖D (S (-v)) - e (-v)‖ := by
    calc
      2 * ‖e v‖ = ‖e v - e (-v)‖ := by
        rw [map_neg, sub_neg_eq_add, ← two_smul ℝ, norm_smul]
        norm_num
      _ ≤ ‖e v - D (S v)‖ + ‖D (S v) - e (-v)‖ := norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ = _ := by rw [norm_sub_rev (e v), ← he]
  have hinv := inverse_estimate e v
  rw [hv] at hinv
  by_cases h : ‖e v‖ ≤ ‖D (S v) - e v‖
  · exact ⟨v, hv, hinv.trans (mul_le_mul_of_nonneg_left h (norm_nonneg _))⟩
  · exact ⟨-v, by simpa using hv, hinv.trans (mul_le_mul_of_nonneg_left (by linarith) (norm_nonneg _))⟩

/-- The reconstruction map from a locally Lipschitz decoder cannot cover an
invertible response space of higher dimension, even for an unrestricted encoder. -/
theorem locally_lipschitz_decoder_width {n m : ℕ} (e : Values n ≃L[ℝ] Values n)
    (S : Values n → Values m) (D : Values m → Values n)
    (hD : ∀ z, ∃ K : NNReal, ∃ s ∈ 𝓝 z, LipschitzOnWith K D s) (h : ∀ v, D (S v) = e v) :
    n ≤ m := by
  have hs : Function.Surjective D := fun z => ⟨S (e.symm z), (h _).trans (e.apply_symm_apply z)⟩
  have hd := dimH_range_le_of_locally_lipschitzOn hD
  rw [hs.range_eq, Real.dimH_univ_eq_finrank, Real.dimH_univ_eq_finrank] at hd
  simpa [Values] using hd

/-- The finite lattice of value vectors with coordinate spacing δ. -/
def grid {n L : ℕ} (δ : ℝ) (u : Fin n → Fin L) : Values n := fun i => δ * (u i).val

private theorem grid_separated {n L : ℕ} {u w : Fin n → Fin L} (h : u ≠ w) (δ : ℝ) (hδ : 0 < δ) :
    δ ≤ ‖grid δ u - grid δ w‖ := by
  obtain ⟨i, hi⟩ : ∃ i, u i ≠ w i := Function.ne_iff.mp h
  have hgap : 1 ≤ |((u i).val : ℝ) - ((w i).val : ℝ)| := by
    rcases lt_or_gt_of_ne (show (u i).val ≠ (w i).val from fun he => hi (Fin.ext he)) with ht|ht
    · have hnat : (u i).val + 1 ≤ (w i).val := ht
      have hh : ((u i).val : ℝ) + 1 ≤ ((w i).val : ℝ) := by exact_mod_cast hnat
      rw [abs_of_nonpos (by linarith)]
      linarith
    · have hnat : (w i).val + 1 ≤ (u i).val := ht
      have hh : ((w i).val : ℝ) + 1 ≤ ((u i).val : ℝ) := by exact_mod_cast hnat
      rw [abs_of_nonneg (by linarith)]
      linarith
  calc
    δ = δ * 1 := (mul_one δ).symm
    _ ≤ δ * |((u i).val : ℝ) - ((w i).val : ℝ)| := mul_le_mul_of_nonneg_left hgap hδ.le
    _ = ‖(grid δ u - grid δ w) i‖ := by simp [grid, ← mul_sub, abs_of_pos hδ]
    _ ≤ _ := norm_le_pi_norm _ i

/-- For sufficiently small output error, every point of the value grid needs its own
codeword. There is no linearity, continuity, or computational restriction on either map. -/
theorem finite_memory_code_count {n L : ℕ} {C : Type} [Fintype C]
    (e : Values n ≃L[ℝ] Values n) (S : Values n → C) (D : C → Values n)
    (δ ε : ℝ) (hδ : 0 < δ) (hm : 2 * ‖e.symm.toContinuousLinearMap‖ * ε ≤ δ)
    (h : ∀ u : Fin n → Fin L, ‖D (S (grid δ u)) - e (grid δ u)‖ < ε) : L ^ n ≤ Fintype.card C := by
  have hi : Function.Injective (fun u : Fin n → Fin L => S (grid δ u)) := by
    intro u w he
    change S (grid δ u) = S (grid δ w) at he
    by_contra hne
    have hsep := grid_separated hne δ hδ
    have hi := inverse_estimate e (grid δ u - grid δ w)
    rw [map_sub] at hi
    have hd : ‖e (grid δ u) - e (grid δ w)‖ < 2*ε := by
      calc
        _ ≤ ‖e (grid δ u) - D (S (grid δ u))‖ + ‖D (S (grid δ u)) - e (grid δ w)‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
        _ < ε + ε := by
          rw [norm_sub_rev (e (grid δ u))]
          exact add_lt_add (h u) (he.symm ▸ h w)
        _ = _ := (two_mul ε).symm
    have hpos : 0 < ‖e.symm.toContinuousLinearMap‖ := by
      by_contra! hh
      have heq := le_antisymm hh (norm_nonneg _)
      rw [heq, zero_mul] at hi
      linarith
    nlinarith [mul_lt_mul_of_pos_left hd hpos]
  simpa using Fintype.card_le_of_injective _ hi

/-- Direct softmax specialization of the continuous-scalar obstruction, expressed in
the actual scalar head answers at the chosen distinct query locations. -/
theorem softmax_scalar_encoder_error {n : ℕ} (hn : 2 ≤ n) (q k : Fin n → ℝ)
    (hq : Function.Injective q) (hk : Function.Injective k)
    (S : Values n → ℝ) (hS : ContinuousOn S (Metric.sphere 0 1)) (D : ℝ → Values n) :
    ∃ v : Values n, ‖v‖ = 1 ∧
      1 ≤ ‖(responseEquiv q k hq hk).symm.toContinuousLinearMap‖ *
        ‖D (S v) - fun i => answer k v (q i)‖ :=
  scalar_encoder_error hn (responseEquiv q k hq hk) S hS D

end
end SequenceOptim.Attention.SoftmaxMemoryObstructions
