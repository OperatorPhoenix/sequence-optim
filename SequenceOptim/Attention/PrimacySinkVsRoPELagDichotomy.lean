import Mathlib
import SequenceOptim.Attention.RoPEGaugeCommutant
import SequenceOptim.Foundations.AttentionIntrinsicGauge
import SequenceOptim.Attention.LongContextAttentionDilution
import SequenceOptim.Attention.EndogenousContextBudgetLockIn
import SequenceOptim.Foundations.CascadedMultiHeadResilience

/-!
# BOS Attention-Sink Primacy vs. RoPE Half-Angle Lag Dichotomy

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent, zero bundled top-level `A ∧ B` conjunctions) formalization separating
the two mechanisms of long-context retrieval degradation in RoPE Transformers — **BOS attention-sink
primacy** (`b₀`) and **RoPE half-angle positional lag** (`δ = ropeLagPenalty ω q (p_q - p_k)`) —
wired directly to `RoPEGaugeCommutant`, `AttentionIntrinsicGauge`, `LongContextAttentionDilution`,
`EndogenousContextBudgetLockIn`, and `CascadedMultiHeadResilience`:

1. **Section 1 — Exact RoPE Half-Angle Lag Penalty & Self-Dot Geometry (`RoPEGaugeCommutant` bridge):**
   - `planeNormSq q a := q(a, 0)² + q(a, 1)²` and
     `ropeLagPenalty ω q τ := 2 * ∑ a, sin(τ * ω_a / 2)² * planeNormSq q a`.
   - `ropeMatrix_self_dot_eq_sub_lagPenalty`: exact identity
     `⟨R(p_q) q, R(p_k) q⟩ = ‖q‖² - ropeLagPenalty ω q (p_q - p_k)`.
   - `ropeLagPenalty_nonneg`, `ropeLagPenalty_le_two_dotProduct`, `ropeMatrix_self_dot_le_self`,
     `ropeMatrix_self_dot_ge_neg_self`: exact two-sided envelope `0 ≤ δ ≤ 2 ‖q‖²`
     (`-‖q‖² ≤ ⟨R(p_q) q, R(p_k) q⟩ ≤ ‖q‖²`).
   - `ropeLagPenalty_eq_zero_iff` & `ropeLagPenalty_pos_iff` & `ropeMatrix_self_dot_eq_self_iff`:
     exact vanishing criterion `δ = 0 ↔ ∀ a, planeNormSq q a = 0 ∨ sin(τ ω_a / 2) = 0`.
2. **Section 2 — BOS Attention-Sink Primacy vs. RoPE Lag Dichotomy (`AttentionIntrinsicGauge` ×
   `LongContextAttentionDilution` × `CascadedMultiHeadResilience`):**
   - `sinkRopeCascadedBudget β Δ δ s ρ T := 1 / (1 + s + (∏ ρ_i) * (T - 1) * exp(-(β * (Δ - δ))))`
     and `sinkRopeCascadedHorizon β Δ δ s ρ b_thr := 1 + ((1 - b_thr) / b_thr - s) * exp(β (Δ - δ)) * ∏ ρ_i⁻¹`.
   - **Exact Sink Invariance of Conditional Retrieval & Binary PoE:**
     `primacy_sink_conditional_needle_eq_contextBudget` (`p_cond = contextBudget β (Δ - δ) T`) and
     `primacy_sink_conditional_poe_eq_postSoftmaxPoEBudget`
     (`p_cond^K / (p_cond^K + (1 - p_cond)^K) = postSoftmaxPoEBudget K β (Δ - δ) T`), both
     identically independent of the BOS sink logit `b₀`, alongside
     `primacy_sink_needle_distractor_log_odds_eq` (`log((T - 1) A_needle / A_dist) = β (Δ - δ)`).
   - **Strict RoPE-Lag Degradation:**
     `postSoftmaxPoEBudget_strictAnti_ropeLag` and `sinkRopeCascadedBudget_strictAnti_ropeLag`
     certify strict monotonic loss in both conditional PoE and raw cascaded needle mass as `δ` grows.
   - **Exact Hard Sink Ceiling vs. Cascaded Horizon Threshold:**
     `primacy_sink_needle_mass_eq_sinkRopeCascadedBudget` ties the concrete softmax needle weight
     `A (some i₀)` to `sinkRopeCascadedBudget` at `n = 0`; `primacy_sink_to_needle_ratio_eq` proves
     `A_sink / A_needle = exp(b₀ - β (z₀ - δ))`; `sinkRopeCascadedBudget_gt_iff_lt_horizon` (with
     `lt`/`le` duals) gives the exact `↔` threshold law for `b_thr < (1 + s)⁻¹`; and
     `sinkRopeCascadedBudget_lt_of_ge_ceiling` proves the **un-filterable hard ceiling**
     `(1 + s)⁻¹ ≤ b_thr → sinkRopeCascadedBudget < b_thr` for every `T ≥ 2` and every cascade `ρ`.
3. **Section 3 — Direct RoPE-Rotated Softmax Bridge & Factorized Horizon Tax:**
   - Plugs `z₀ = ‖q‖²` and `δ = ropeLagPenalty ω q (p_q - p_k)` directly into the softmax with BOS
     sink (`rope_primacy_sink_conditional_poe_eq`, `rope_primacy_sink_needle_distractor_log_odds_eq`,
     `rope_primacy_sink_log_odds_undiminished_iff`, `rope_primacy_sink_ratio_eq`), showing that RoPE
     lag simultaneously degrades conditional log-odds by `β δ` and inflates `A_sink / A_needle` by
     `exp(β δ)`.
   - `sinkRopeCascadedHorizon_factorization`: exact multiplicative decomposition separating the
     BOS-sink algebraic ceiling factor `(1 - s * b_thr / (1 - b_thr))` from the RoPE exponential
     horizon tax `exp(-(β * δ))` relative to `cascadedHorizon β Δ ρ b_thr - 1`.

Extent: pure `NO DATA` / `law` (arbitrary rotary plane counts `m`, cascade depths `n`, PoE head
counts `K`, context lengths `T`, frequencies `ω`, query vectors `q`, inverse temperatures `β`,
margins `Δ`, sink logits `b₀`, and thresholds `b_thr`; zero stored weights or empirical fixtures).
-/

set_option autoImplicit false

namespace SequenceOptim.Attention.PrimacySinkVsRoPELagDichotomy

open scoped BigOperators Matrix
open Finset
open SequenceOptim.Attention.RoPEGaugeCommutant
open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Attention.LongContextAttentionDilution
open SequenceOptim.Attention.EndogenousContextBudgetLockIn
open SequenceOptim.Foundations.CascadedMultiHeadResilience

/-! ## Section 1: Exact RoPE Half-Angle Lag Penalty & Self-Dot Geometry -/

section RoPEHalfAngleLag

/-- Squared Euclidean norm of the 2-D rotary plane `a` of `q : Fin m × Fin 2 → ℝ`. -/
def planeNormSq {m : ℕ} (q : Fin m × Fin 2 → ℝ) (a : Fin m) : ℝ :=
  (q (a, 0)) ^ 2 + (q (a, 1)) ^ 2

/-- Exact RoPE half-angle self-dot lag penalty at relative offset `τ : ℤ`:
`2 * ∑ a, sin(τ * ω_a / 2)² * (q_{a,0}² + q_{a,1}²)`. -/
noncomputable def ropeLagPenalty {m : ℕ} (ω : Fin m → ℝ) (q : Fin m × Fin 2 → ℝ) (τ : ℤ) : ℝ :=
  2 * ∑ a : Fin m, (Real.sin ((τ : ℝ) * ω a / 2)) ^ 2 * planeNormSq q a

theorem planeNormSq_nonneg {m : ℕ} (q : Fin m × Fin 2 → ℝ) (a : Fin m) :
    0 ≤ planeNormSq q a := by
  unfold planeNormSq
  positivity

theorem sum_planeNormSq_eq_dotProduct {m : ℕ} (q : Fin m × Fin 2 → ℝ) :
    ∑ a : Fin m, planeNormSq q a = dotProduct q q := by
  unfold dotProduct planeNormSq
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Fin.sum_univ_two]
  ring

private theorem one_sub_cos_eq_two_sin_sq_half (θ : ℝ) :
    1 - Real.cos θ = 2 * (Real.sin (θ / 2)) ^ 2 := by
  have h1 : Real.cos θ = Real.cos (2 * (θ / 2)) := by ring_nf
  have h2 := Real.cos_two_mul (θ / 2)
  have h3 := Real.sin_sq_add_cos_sq (θ / 2)
  linarith

private theorem dotProduct_self_ropeMatrix {m : ℕ} (θ : Fin m → ℝ) (q : Fin m × Fin 2 → ℝ) :
    dotProduct q (ropeMatrix θ *ᵥ q) = ∑ a : Fin m, Real.cos (θ a) * planeNormSq q a := by
  unfold dotProduct planeNormSq
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Fin.sum_univ_two]
  have h0 : (ropeMatrix θ *ᵥ q) (a, 0) =
      Real.cos (θ a) * q (a, 0) - Real.sin (θ a) * q (a, 1) := by
    rw [Matrix.mulVec, dotProduct, Fintype.sum_prod_type, Finset.sum_eq_single a]
    · rw [Fin.sum_univ_two]
      simp [ropeMatrix, rot2]
      ring
    · intro b _ hba
      have hab : a ≠ b := Ne.symm hba
      simp [ropeMatrix, hab]
    · intro h
      exact absurd (Finset.mem_univ a) h
  have h1 : (ropeMatrix θ *ᵥ q) (a, 1) =
      Real.sin (θ a) * q (a, 0) + Real.cos (θ a) * q (a, 1) := by
    rw [Matrix.mulVec, dotProduct, Fintype.sum_prod_type, Finset.sum_eq_single a]
    · rw [Fin.sum_univ_two]
      simp [ropeMatrix, rot2]
    · intro b _ hba
      have hab : a ≠ b := Ne.symm hba
      simp [ropeMatrix, hab]
    · intro h
      exact absurd (Finset.mem_univ a) h
  rw [h0, h1]
  ring

/-- Cosine form of the RoPE half-angle lag penalty:
`ropeLagPenalty ω q τ = ∑ a, (1 - cos(τ * ω_a)) * planeNormSq q a`. -/
theorem ropeLagPenalty_eq_sub_cos {m : ℕ} (ω : Fin m → ℝ) (q : Fin m × Fin 2 → ℝ) (τ : ℤ) :
    ropeLagPenalty ω q τ = ∑ a : Fin m, (1 - Real.cos ((τ : ℝ) * ω a)) * planeNormSq q a := by
  unfold ropeLagPenalty
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [one_sub_cos_eq_two_sin_sq_half ((τ : ℝ) * ω a)]
  ring

/-- **Exact RoPE Self-Dot Lag Identity:** for arbitrary rotary frequencies `ω`, query/key vector
`q`, and integer positions `p_q, p_k`,
`⟨R(p_q) q, R(p_k) q⟩ = ‖q‖² - ropeLagPenalty ω q (p_q - p_k)`. -/
theorem ropeMatrix_self_dot_eq_sub_lagPenalty {m : ℕ} (ω : Fin m → ℝ)
    (q : Fin m × Fin 2 → ℝ) (p_q p_k : ℤ) :
    let R : ℤ → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
      fun t => ropeMatrix (fun a => (t : ℝ) * ω a)
    dotProduct (R p_q *ᵥ q) (R p_k *ᵥ q) = dotProduct q q - ropeLagPenalty ω q (p_q - p_k) := by
  intro R
  have hrel := (ropeMatrix_relative_offset ω p_q p_k q q).2
  change dotProduct (R p_q *ᵥ q) (R p_k *ᵥ q) = dotProduct q (R (p_k - p_q) *ᵥ q) at hrel
  rw [hrel]
  dsimp only [R]
  rw [dotProduct_self_ropeMatrix, ropeLagPenalty_eq_sub_cos, ← sum_planeNormSq_eq_dotProduct,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun a _ => ?_
  have hcos : Real.cos (((p_k - p_q : ℤ) : ℝ) * ω a) = Real.cos (((p_q - p_k : ℤ) : ℝ) * ω a) := by
    have hneg : (((p_k - p_q : ℤ) : ℝ) * ω a) = -(((p_q - p_k : ℤ) : ℝ) * ω a) := by
      push_cast
      ring
    rw [hneg, Real.cos_neg]
  rw [hcos]
  ring

/-- Nonnegativity of the RoPE half-angle lag penalty (`0 ≤ ropeLagPenalty ω q τ`). -/
theorem ropeLagPenalty_nonneg {m : ℕ} (ω : Fin m → ℝ) (q : Fin m × Fin 2 → ℝ) (τ : ℤ) :
    0 ≤ ropeLagPenalty ω q τ := by
  unfold ropeLagPenalty
  exact mul_nonneg (by norm_num)
    (Finset.sum_nonneg fun a _ => mul_nonneg (sq_nonneg _) (planeNormSq_nonneg q a))

/-- Sharp upper envelope of the RoPE lag penalty (`ropeLagPenalty ω q τ ≤ 2 ‖q‖²`, attained when
every active plane sits at a half-turn `τ ω_a ∈ (2ℤ + 1) π`). -/
theorem ropeLagPenalty_le_two_dotProduct {m : ℕ} (ω : Fin m → ℝ)
    (q : Fin m × Fin 2 → ℝ) (τ : ℤ) :
    ropeLagPenalty ω q τ ≤ 2 * dotProduct q q := by
  unfold ropeLagPenalty
  rw [← sum_planeNormSq_eq_dotProduct]
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  refine Finset.sum_le_sum fun a _ => ?_
  have hsin : (Real.sin ((τ : ℝ) * ω a / 2)) ^ 2 ≤ 1 := Real.sin_sq_le_one _
  calc (Real.sin ((τ : ℝ) * ω a / 2)) ^ 2 * planeNormSq q a
      ≤ 1 * planeNormSq q a := mul_le_mul_of_nonneg_right hsin (planeNormSq_nonneg q a)
    _ = planeNormSq q a := one_mul _

/-- **Exact Vanishing Criterion for RoPE Lag:** `ropeLagPenalty ω q τ = 0` iff every rotary plane
either has zero query norm or aligns on a full-period harmonic `sin(τ ω_a / 2) = 0`. -/
theorem ropeLagPenalty_eq_zero_iff {m : ℕ} (ω : Fin m → ℝ)
    (q : Fin m × Fin 2 → ℝ) (τ : ℤ) :
    ropeLagPenalty ω q τ = 0 ↔
      ∀ a : Fin m, planeNormSq q a = 0 ∨ Real.sin ((τ : ℝ) * ω a / 2) = 0 := by
  unfold ropeLagPenalty
  rw [mul_eq_zero]
  have h2 : (2 : ℝ) ≠ 0 := by norm_num
  simp only [h2, false_or]
  rw [Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
    mul_nonneg (sq_nonneg _) (planeNormSq_nonneg q a)]
  constructor
  · intro h a
    have ha := h a (Finset.mem_univ a)
    rcases mul_eq_zero.mp ha with hsin | hq
    · exact Or.inr (sq_eq_zero_iff.mp hsin)
    · exact Or.inl hq
  · intro h a _
    rcases h a with hq | hsin
    · simp [hq]
    · simp [hsin]

/-- Exact strict-positivity criterion: `0 < ropeLagPenalty ω q τ` iff at least one rotary plane
has nonzero norm and non-harmonic half-angle `sin(τ ω_a / 2) ≠ 0`. -/
theorem ropeLagPenalty_pos_iff {m : ℕ} (ω : Fin m → ℝ)
    (q : Fin m × Fin 2 → ℝ) (τ : ℤ) :
    0 < ropeLagPenalty ω q τ ↔
      ∃ a : Fin m, planeNormSq q a ≠ 0 ∧ Real.sin ((τ : ℝ) * ω a / 2) ≠ 0 := by
  have hnn : 0 ≤ ropeLagPenalty ω q τ := ropeLagPenalty_nonneg ω q τ
  have hpos : 0 < ropeLagPenalty ω q τ ↔ ropeLagPenalty ω q τ ≠ 0 :=
    ⟨fun h => h.ne', fun h => lt_of_le_of_ne hnn h.symm⟩
  rw [hpos, ne_eq, ropeLagPenalty_eq_zero_iff]
  push Not
  rfl

theorem ropeLagPenalty_zero {m : ℕ} (ω : Fin m → ℝ) (q : Fin m × Fin 2 → ℝ) :
    ropeLagPenalty ω q 0 = 0 := by
  unfold ropeLagPenalty
  simp

theorem ropeLagPenalty_neg {m : ℕ} (ω : Fin m → ℝ) (q : Fin m × Fin 2 → ℝ) (τ : ℤ) :
    ropeLagPenalty ω q (-τ) = ropeLagPenalty ω q τ := by
  unfold ropeLagPenalty
  congr 1
  refine Finset.sum_congr rfl fun a _ => ?_
  have harg : ((-τ : ℤ) : ℝ) * ω a / 2 = -((τ : ℝ) * ω a / 2) := by
    push_cast
    ring
  rw [harg, Real.sin_neg, neg_sq]

theorem ropeMatrix_self_dot_le_self {m : ℕ} (ω : Fin m → ℝ)
    (q : Fin m × Fin 2 → ℝ) (p_q p_k : ℤ) :
    let R : ℤ → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
      fun t => ropeMatrix (fun a => (t : ℝ) * ω a)
    dotProduct (R p_q *ᵥ q) (R p_k *ᵥ q) ≤ dotProduct q q := by
  intro R
  rw [ropeMatrix_self_dot_eq_sub_lagPenalty ω q p_q p_k]
  linarith [ropeLagPenalty_nonneg ω q (p_q - p_k)]

theorem ropeMatrix_self_dot_ge_neg_self {m : ℕ} (ω : Fin m → ℝ)
    (q : Fin m × Fin 2 → ℝ) (p_q p_k : ℤ) :
    let R : ℤ → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
      fun t => ropeMatrix (fun a => (t : ℝ) * ω a)
    (-dotProduct q q) ≤ dotProduct (R p_q *ᵥ q) (R p_k *ᵥ q) := by
  intro R
  rw [ropeMatrix_self_dot_eq_sub_lagPenalty ω q p_q p_k]
  linarith [ropeLagPenalty_le_two_dotProduct ω q (p_q - p_k)]

theorem ropeMatrix_self_dot_eq_self_iff {m : ℕ} (ω : Fin m → ℝ)
    (q : Fin m × Fin 2 → ℝ) (p_q p_k : ℤ) :
    let R : ℤ → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
      fun t => ropeMatrix (fun a => (t : ℝ) * ω a)
    dotProduct (R p_q *ᵥ q) (R p_k *ᵥ q) = dotProduct q q ↔
      ∀ a : Fin m, planeNormSq q a = 0 ∨ Real.sin (((p_q - p_k : ℤ) : ℝ) * ω a / 2) = 0 := by
  intro R
  rw [ropeMatrix_self_dot_eq_sub_lagPenalty ω q p_q p_k, sub_eq_self]
  exact ropeLagPenalty_eq_zero_iff ω q (p_q - p_k)

end RoPEHalfAngleLag

/-! ## Section 2: BOS Attention-Sink Primacy vs. RoPE Lag Dichotomy -/

section PrimacySinkVsRoPEDichotomy

/-- Cascaded raw needle attention budget under BOS sink-to-needle ratio `s`, RoPE lag penalty `δ`,
and `n` upstream distractor-filtering stages `ρ : Fin n → ℝ`:
`1 / (1 + s + (∏ i, ρ_i) * (T - 1) * exp(-(β * (Δ - δ))))`. -/
noncomputable def sinkRopeCascadedBudget {n : ℕ} (β Δ δ s : ℝ) (ρ : Fin n → ℝ) (T : ℕ) : ℝ :=
  1 / (1 + s + (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ))))

/-- Exact continuous critical context horizon where `sinkRopeCascadedBudget β Δ δ s ρ T = b_thr`
(for `0 < b_thr < (1 + s)⁻¹`):
`1 + ((1 - b_thr) / b_thr - s) * exp(β * (Δ - δ)) * ∏ i, (ρ_i)⁻¹`. -/
noncomputable def sinkRopeCascadedHorizon {n : ℕ} (β Δ δ s : ℝ) (ρ : Fin n → ℝ)
    (b_thr : ℝ) : ℝ :=
  1 + ((1 - b_thr) / b_thr - s) * Real.exp (β * (Δ - δ)) * ∏ i : Fin n, (ρ i)⁻¹

private theorem sink_needle_denom_eq {T : ℕ} (β z₀ Δ δ b₀ : ℝ) (i₀ : Fin T) :
    let ℓ : Fin T → ℝ := fun j => if j = i₀ then β * (z₀ - δ) else β * (z₀ - Δ)
    ∑ o : Option (Fin T), Real.exp (sinkLogits ℓ b₀ o) =
      Real.exp b₀ + Real.exp (β * (z₀ - δ)) + ((T : ℝ) - 1) * Real.exp (β * (z₀ - Δ)) := by
  intro ℓ
  rw [Fintype.sum_option]
  simp only [sinkLogits]
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
  simp only [ℓ, ↓reduceIte]
  have hcard : ((Finset.univ.erase i₀).card : ℝ) = (T : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i₀), Finset.card_univ, Fintype.card_fin,
      Nat.cast_sub (Nat.succ_le_of_lt (Fin.pos i₀)), Nat.cast_one]
  have hrest :
      ∑ j ∈ Finset.univ.erase i₀, Real.exp (if j = i₀ then β * (z₀ - δ) else β * (z₀ - Δ)) =
        ((T : ℝ) - 1) * Real.exp (β * (z₀ - Δ)) := by
    have hconst :
        ∑ j ∈ Finset.univ.erase i₀, Real.exp (if j = i₀ then β * (z₀ - δ) else β * (z₀ - Δ)) =
          ∑ _j ∈ Finset.univ.erase i₀, Real.exp (β * (z₀ - Δ)) := by
      refine Finset.sum_congr rfl fun j hj => ?_
      have hne : j ≠ i₀ := (Finset.mem_erase.mp hj).1
      simp [hne]
    rw [hconst, Finset.sum_const, nsmul_eq_mul, hcard]
  rw [hrest]
  ring

/-- **Exact Conditional Needle Mass Invariance under BOS Attention Sink:**
conditioning the softmax weights on non-sink tokens (`p_cond = A_needle / (1 - A_sink)`) cancels
the BOS sink logit `b₀` identically and recovers `contextBudget β (Δ - δ) T`. -/
theorem primacy_sink_conditional_needle_eq_contextBudget {T : ℕ}
    (β z₀ Δ δ b₀ : ℝ) (i₀ : Fin T) :
    let ℓ : Fin T → ℝ := fun j => if j = i₀ then β * (z₀ - δ) else β * (z₀ - Δ)
    let A := softmaxVec (sinkLogits ℓ b₀)
    A (some i₀) / (1 - A none) = contextBudget β (Δ - δ) T := by
  intro ℓ A
  haveI : Nonempty (Fin T) := ⟨i₀⟩
  have hrem : 0 < 1 - A none := sink_remaining_mass_pos ℓ b₀
  have hscale : A (some i₀) = (1 - A none) * softmaxVec ℓ i₀ :=
    sink_real_weight_scaled ℓ b₀ i₀
  rw [hscale, mul_div_cancel_left₀ _ hrem.ne']
  have hsm : softmaxVec ℓ i₀ =
      AlgebraicInference.Foundations.LogSumExpAndMass.softmax β
        (fun j : Fin T => if j = i₀ then z₀ - δ else (z₀ - δ) - (Δ - δ)) i₀ := by
    unfold softmaxVec AlgebraicInference.Foundations.LogSumExpAndMass.softmax
    have harg : ∀ j : Fin T,
        ℓ j = β * (if j = i₀ then z₀ - δ else (z₀ - δ) - (Δ - δ)) := by
      intro j
      dsimp only [ℓ]
      split_ifs <;> ring
    simp_rw [harg]
  rw [hsm, needle_mass_uniform_eq β (z₀ - δ) (Δ - δ) i₀, Fintype.card_fin]
  rfl

/-- **Exact Post-Softmax Conditional PoE Invariance under BOS Attention Sink:**
the `K`-head binary Product-of-Experts of the non-sink conditional probability
`p_cond = A_needle / (1 - A_sink)` equals `postSoftmaxPoEBudget K β (Δ - δ) T`, identically
invariant to the BOS sink logit `b₀` and degraded solely by the RoPE lag `δ`. -/
theorem primacy_sink_conditional_poe_eq_postSoftmaxPoEBudget {K T : ℕ}
    (β z₀ Δ δ b₀ : ℝ) (i₀ : Fin T) :
    let ℓ : Fin T → ℝ := fun j => if j = i₀ then β * (z₀ - δ) else β * (z₀ - Δ)
    let A := softmaxVec (sinkLogits ℓ b₀)
    let p_cond := A (some i₀) / (1 - A none)
    p_cond ^ K / (p_cond ^ K + (1 - p_cond) ^ K) = postSoftmaxPoEBudget K β (Δ - δ) T := by
  intro ℓ A p_cond
  have hp : p_cond = contextBudget β (Δ - δ) T :=
    primacy_sink_conditional_needle_eq_contextBudget β z₀ Δ δ b₀ i₀
  rw [hp]
  exact (postSoftmaxPoEBudget_eq_odds_product K β (Δ - δ) (Nat.succ_le_of_lt (Fin.pos i₀))).symm

/-- **Strict Monotonicity of Post-Softmax PoE Budget in RoPE Lag (`δ < δ'`):**
for every `K ≥ 1`, `T ≥ 2`, and `β > 0`, strictly larger RoPE lag `δ'` strictly lowers
`postSoftmaxPoEBudget K β (Δ - δ) T`. -/
theorem postSoftmaxPoEBudget_strictAnti_ropeLag {K T : ℕ} (hK : 1 ≤ K) (hT : 2 ≤ T)
    {β Δ δ δ' : ℝ} (hβ : 0 < β) (hδ : δ < δ') :
    postSoftmaxPoEBudget K β (Δ - δ') T < postSoftmaxPoEBudget K β (Δ - δ) T := by
  unfold postSoftmaxPoEBudget
  have hT1 : (0 : ℝ) < (T : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (T : ℝ) := Nat.ofNat_le_cast.mpr hT
    linarith
  have hexp : Real.exp (-(β * (Δ - δ))) < Real.exp (-(β * (Δ - δ'))) :=
    Real.exp_lt_exp.mpr (by nlinarith)
  have hbase_pos : 0 < ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ))) :=
    mul_pos hT1 (Real.exp_pos _)
  have hbase_lt : ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ))) <
      ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ'))) :=
    mul_lt_mul_of_pos_left hexp hT1
  have hpow_lt : (((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ)))) ^ K <
      (((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ')))) ^ K :=
    pow_lt_pow_left₀ hbase_lt hbase_pos.le (by omega)
  have hd_pos : 0 < 1 + (((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ)))) ^ K := by
    linarith [pow_pos hbase_pos K]
  exact inv_strictAnti₀ hd_pos (by linarith)

/-- Strict decay of `sinkRopeCascadedBudget` with increasing RoPE lag `δ < δ'` at fixed sink
ratio `s` (`1 + s > 0`, `T ≥ 2`, `β > 0`, `ρ_i > 0`). -/
theorem sinkRopeCascadedBudget_strictAnti_ropeLag {n T : ℕ} (hT : 2 ≤ T)
    {β Δ δ δ' s : ℝ} {ρ : Fin n → ℝ} (hβ : 0 < β) (hρ0 : ∀ i : Fin n, 0 < ρ i)
    (hs : 0 < 1 + s) (hδ : δ < δ') :
    sinkRopeCascadedBudget β Δ δ' s ρ T < sinkRopeCascadedBudget β Δ δ s ρ T := by
  unfold sinkRopeCascadedBudget
  have hT1 : (0 : ℝ) < (T : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (T : ℝ) := Nat.ofNat_le_cast.mpr hT
    linarith
  have hprod : 0 < ∏ i : Fin n, ρ i := Finset.prod_pos fun i _ => hρ0 i
  have hexp : Real.exp (-(β * (Δ - δ))) < Real.exp (-(β * (Δ - δ'))) :=
    Real.exp_lt_exp.mpr (by nlinarith)
  have hload_pos : 0 < (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ))) :=
    mul_pos (mul_pos hprod hT1) (Real.exp_pos _)
  have hload_lt : (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ))) <
      (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ'))) :=
    mul_lt_mul_of_pos_left hexp (mul_pos hprod hT1)
  exact one_div_lt_one_div_of_lt (by linarith) (by linarith)

/-- **Concrete Softmax Realization of `sinkRopeCascadedBudget` (`n = 0`):**
the raw needle attention weight `A (some i₀)` with BOS sink logit `b₀` and RoPE lag `δ` equals
`sinkRopeCascadedBudget β Δ δ (exp(b₀ - β (z₀ - δ))) Fin.elim0 T` identically. -/
theorem primacy_sink_needle_mass_eq_sinkRopeCascadedBudget {T : ℕ}
    (β z₀ Δ δ b₀ : ℝ) (i₀ : Fin T) :
    let ℓ : Fin T → ℝ := fun j => if j = i₀ then β * (z₀ - δ) else β * (z₀ - Δ)
    let s := Real.exp (b₀ - β * (z₀ - δ))
    softmaxVec (sinkLogits ℓ b₀) (some i₀) =
      sinkRopeCascadedBudget β Δ δ s Fin.elim0 T := by
  intro ℓ s
  unfold softmaxVec sinkRopeCascadedBudget
  rw [sink_needle_denom_eq β z₀ Δ δ b₀ i₀]
  simp only [sinkLogits, ℓ, ↓reduceIte, Finset.univ_eq_empty, Finset.prod_empty, one_mul]
  have he : Real.exp (β * (z₀ - δ)) ≠ 0 := Real.exp_ne_zero _
  have hs_mul : Real.exp (β * (z₀ - δ)) * s = Real.exp b₀ := by
    dsimp only [s]
    rw [← Real.exp_add]
    congr 1
    ring
  have hd_mul : Real.exp (β * (z₀ - δ)) * Real.exp (-(β * (Δ - δ))) = Real.exp (β * (z₀ - Δ)) := by
    rw [← Real.exp_add]
    congr 1
    ring
  have hden_fac :
      Real.exp b₀ + Real.exp (β * (z₀ - δ)) + ((T : ℝ) - 1) * Real.exp (β * (z₀ - Δ)) =
        Real.exp (β * (z₀ - δ)) * (1 + s + ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ)))) := by
    rw [← hs_mul, ← hd_mul]
    ring
  rw [hden_fac]
  have h1 : (0 : ℝ) ≤ (T : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (T : ℝ) := Nat.one_le_cast.mpr (Nat.succ_le_of_lt (Fin.pos i₀))
    linarith
  have hpos_rhs : 0 < 1 + s + ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ))) := by
    have hs_pos : 0 < s := Real.exp_pos _
    have hnn : 0 ≤ ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ))) :=
      mul_nonneg h1 (Real.exp_pos _).le
    linarith
  field_simp [he, hpos_rhs.ne']

/-- **Exact Sub-Ceiling Cascaded Horizon Equivalence (`b_thr < budget ↔ T < T_crit`):**
for any threshold `0 < b_thr < (1 + s)⁻¹` strictly below the BOS sink ceiling, the cascaded
sink+RoPE needle budget strictly exceeds `b_thr` iff `T < sinkRopeCascadedHorizon β Δ δ s ρ b_thr`. -/
theorem sinkRopeCascadedBudget_gt_iff_lt_horizon {n T : ℕ} (hT : 1 ≤ T)
    {β Δ δ s b_thr : ℝ} {ρ : Fin n → ℝ}
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hb0 : 0 < b_thr) (hthr : b_thr < (1 + s)⁻¹) :
    b_thr < sinkRopeCascadedBudget β Δ δ s ρ T ↔
      (T : ℝ) < sinkRopeCascadedHorizon β Δ δ s ρ b_thr := by
  unfold sinkRopeCascadedBudget sinkRopeCascadedHorizon
  have h1s_pos : 0 < 1 + s := inv_pos.mp (lt_trans hb0 hthr)
  have hprod_pos : 0 < ∏ i : Fin n, ρ i := Finset.prod_pos fun i _ => hρ0 i
  have hinv_eq : (∏ i : Fin n, (ρ i)⁻¹) = (∏ i : Fin n, ρ i)⁻¹ :=
    Finset.prod_inv_distrib ρ
  have hprod_cancel : (∏ i : Fin n, ρ i) * (∏ i : Fin n, (ρ i)⁻¹) = 1 := by
    rw [hinv_eq, mul_inv_cancel₀ hprod_pos.ne']
  have hT1 : (0 : ℝ) ≤ (T : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (T : ℝ) := Nat.one_le_cast.mpr hT
    linarith
  have hexp_neg : 0 < Real.exp (-(β * (Δ - δ))) := Real.exp_pos _
  have hexp_pos : 0 < Real.exp (β * (Δ - δ)) := Real.exp_pos _
  have hinv_pos : 0 < ∏ i : Fin n, (ρ i)⁻¹ := Finset.prod_pos fun i _ => inv_pos.mpr (hρ0 i)
  have hden : 0 < 1 + s + (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ))) := by
    have hnn : 0 ≤ (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ))) :=
      mul_nonneg (mul_nonneg hprod_pos.le hT1) hexp_neg.le
    linarith
  rw [lt_div_iff₀ hden]
  have hprod_exp : Real.exp (β * (Δ - δ)) * Real.exp (-(β * (Δ - δ))) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  have hcoef : ((1 - b_thr) / b_thr - s) = (1 - b_thr * (1 + s)) / b_thr := by
    field_simp [hb0.ne']
    ring
  have hmul_iff :
      b_thr * (1 + s + (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ)))) < 1 ↔
        (T : ℝ) - 1 < ((1 - b_thr) / b_thr - s) * Real.exp (β * (Δ - δ)) * ∏ i : Fin n, (ρ i)⁻¹ := by
    rw [hcoef, div_mul_eq_mul_div, div_mul_eq_mul_div, lt_div_iff₀ hb0]
    constructor
    · intro h
      have hsub : b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ)))) <
          1 - b_thr * (1 + s) := by linarith
      have hm := mul_lt_mul_of_pos_right hsub (mul_pos hexp_pos hinv_pos)
      have hl : b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ)))) *
            (Real.exp (β * (Δ - δ)) * (∏ i : Fin n, (ρ i)⁻¹)) = ((T : ℝ) - 1) * b_thr := by
        calc b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ)))) *
              (Real.exp (β * (Δ - δ)) * (∏ i : Fin n, (ρ i)⁻¹))
            = ((T : ℝ) - 1) * b_thr * (Real.exp (β * (Δ - δ)) * Real.exp (-(β * (Δ - δ)))) *
              ((∏ i : Fin n, ρ i) * (∏ i : Fin n, (ρ i)⁻¹)) := by ring
          _ = ((T : ℝ) - 1) * b_thr := by rw [hprod_exp, hprod_cancel, mul_one, mul_one]
      have hr : (1 - b_thr * (1 + s)) * (Real.exp (β * (Δ - δ)) * (∏ i : Fin n, (ρ i)⁻¹)) =
          (1 - b_thr * (1 + s)) * Real.exp (β * (Δ - δ)) * (∏ i : Fin n, (ρ i)⁻¹) := by ring
      linarith
    · intro h
      have hm := mul_lt_mul_of_pos_right h (mul_pos hexp_neg hprod_pos)
      have hr : (1 - b_thr * (1 + s)) * Real.exp (β * (Δ - δ)) * (∏ i : Fin n, (ρ i)⁻¹) *
            (Real.exp (-(β * (Δ - δ))) * (∏ i : Fin n, ρ i)) = 1 - b_thr * (1 + s) := by
        calc (1 - b_thr * (1 + s)) * Real.exp (β * (Δ - δ)) * (∏ i : Fin n, (ρ i)⁻¹) *
              (Real.exp (-(β * (Δ - δ))) * (∏ i : Fin n, ρ i))
            = (1 - b_thr * (1 + s)) * (Real.exp (β * (Δ - δ)) * Real.exp (-(β * (Δ - δ)))) *
              ((∏ i : Fin n, ρ i) * (∏ i : Fin n, (ρ i)⁻¹)) := by ring
          _ = 1 - b_thr * (1 + s) := by rw [hprod_exp, hprod_cancel, mul_one, mul_one]
      have hl : ((T : ℝ) - 1) * b_thr * (Real.exp (-(β * (Δ - δ))) * (∏ i : Fin n, ρ i)) =
          b_thr * ((∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ)))) := by ring
      linarith
  rw [hmul_iff]
  constructor <;> intro h <;> linarith

/-- Dual non-strict horizon equivalence (`sinkRopeCascadedBudget ≤ b_thr ↔ T_crit ≤ T`). -/
theorem sinkRopeCascadedBudget_le_iff_ge_horizon {n T : ℕ} (hT : 1 ≤ T)
    {β Δ δ s b_thr : ℝ} {ρ : Fin n → ℝ}
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hb0 : 0 < b_thr) (hthr : b_thr < (1 + s)⁻¹) :
    sinkRopeCascadedBudget β Δ δ s ρ T ≤ b_thr ↔
      sinkRopeCascadedHorizon β Δ δ s ρ b_thr ≤ (T : ℝ) := by
  rw [← not_lt, ← not_lt]
  exact not_congr (sinkRopeCascadedBudget_gt_iff_lt_horizon hT hρ0 hb0 hthr)

/-- **Hard BOS-Sink Attention Ceiling (`budget < (1 + s)⁻¹`):**
for every `T ≥ 2`, `1 + s > 0`, and arbitrary positive cascade factors `ρ`, raw cascaded needle
attention mass stays strictly below `(1 + s)⁻¹`. -/
theorem sinkRopeCascadedBudget_lt_ceiling {n T : ℕ} (hT : 2 ≤ T)
    {β Δ δ s : ℝ} {ρ : Fin n → ℝ}
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hs : 0 < 1 + s) :
    sinkRopeCascadedBudget β Δ δ s ρ T < (1 + s)⁻¹ := by
  unfold sinkRopeCascadedBudget
  have hT1 : (0 : ℝ) < (T : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (T : ℝ) := Nat.ofNat_le_cast.mpr hT
    linarith
  have hprod : 0 < ∏ i : Fin n, ρ i := Finset.prod_pos fun i _ => hρ0 i
  have hload : 0 < (∏ i : Fin n, ρ i) * ((T : ℝ) - 1) * Real.exp (-(β * (Δ - δ))) :=
    mul_pos (mul_pos hprod hT1) (Real.exp_pos _)
  rw [one_div]
  exact inv_strictAnti₀ hs (by linarith)

/-- **Impossible-Ceiling Wall (`(1 + s)⁻¹ ≤ b_thr → budget < b_thr`):**
whenever the target threshold `b_thr` meets or exceeds the BOS sink ceiling `(1 + s)⁻¹`, NO
finite distractor-filtering cascade `ρ` can achieve `b_thr` at any context length `T ≥ 2`. -/
theorem sinkRopeCascadedBudget_lt_of_ge_ceiling {n T : ℕ} (hT : 2 ≤ T)
    {β Δ δ s b_thr : ℝ} {ρ : Fin n → ℝ}
    (hρ0 : ∀ i : Fin n, 0 < ρ i) (hs : 0 < 1 + s) (hceil : (1 + s)⁻¹ ≤ b_thr) :
    sinkRopeCascadedBudget β Δ δ s ρ T < b_thr :=
  lt_of_lt_of_le (sinkRopeCascadedBudget_lt_ceiling hT hρ0 hs) hceil

/-- **Exact Sink-to-Needle Attention Ratio (`A_sink / A_needle = exp(b₀ - β (z₀ - δ))`):** -/
theorem primacy_sink_to_needle_ratio_eq {T : ℕ} (β z₀ Δ δ b₀ : ℝ) (i₀ : Fin T) :
    let ℓ : Fin T → ℝ := fun j => if j = i₀ then β * (z₀ - δ) else β * (z₀ - Δ)
    let A := softmaxVec (sinkLogits ℓ b₀)
    A none / A (some i₀) = Real.exp (b₀ - β * (z₀ - δ)) := by
  intro ℓ A
  have hZ : 0 < ∑ o : Option (Fin T), Real.exp (sinkLogits ℓ b₀ o) :=
    Finset.sum_pos (fun o _ => Real.exp_pos _) ⟨none, Finset.mem_univ none⟩
  dsimp only [A]
  unfold softmaxVec
  change (Real.exp b₀ / ∑ o : Option (Fin T), Real.exp (sinkLogits ℓ b₀ o)) /
      (Real.exp (if i₀ = i₀ then β * (z₀ - δ) else β * (z₀ - Δ)) /
        ∑ o : Option (Fin T), Real.exp (sinkLogits ℓ b₀ o)) = Real.exp (b₀ - β * (z₀ - δ))
  simp only [↓reduceIte]
  rw [div_div_div_cancel_right₀ hZ.ne', Real.exp_sub]

/-- **Exact Needle-vs-Distractor Log-Odds (`log((T - 1) A_needle / A_dist) = β (Δ - δ)`):**
identically invariant to the BOS sink logit `b₀`, and degraded purely by RoPE lag `δ`. -/
theorem primacy_sink_needle_distractor_log_odds_eq {T : ℕ} (hT : 2 ≤ T)
    (β z₀ Δ δ b₀ : ℝ) (i₀ : Fin T) :
    let ℓ : Fin T → ℝ := fun j => if j = i₀ then β * (z₀ - δ) else β * (z₀ - Δ)
    let A := softmaxVec (sinkLogits ℓ b₀)
    let A_dist := ∑ j ∈ Finset.univ.erase i₀, A (some j)
    Real.log (((T : ℝ) - 1) * A (some i₀) / A_dist) = β * (Δ - δ) := by
  intro ℓ A A_dist
  have hZ : 0 < ∑ o : Option (Fin T), Real.exp (sinkLogits ℓ b₀ o) :=
    Finset.sum_pos (fun o _ => Real.exp_pos _) ⟨none, Finset.mem_univ none⟩
  have hT1 : (0 : ℝ) < (T : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (T : ℝ) := Nat.ofNat_le_cast.mpr hT
    linarith
  have hcard : ((Finset.univ.erase i₀).card : ℝ) = (T : ℝ) - 1 := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i₀), Finset.card_univ, Fintype.card_fin,
      Nat.cast_sub (by omega : 1 ≤ T), Nat.cast_one]
  have hdist : A_dist = ((T : ℝ) - 1) * (Real.exp (β * (z₀ - Δ)) /
      ∑ o : Option (Fin T), Real.exp (sinkLogits ℓ b₀ o)) := by
    dsimp only [A_dist, A]
    unfold softmaxVec
    have hconst :
        ∑ j ∈ Finset.univ.erase i₀,
            Real.exp (sinkLogits ℓ b₀ (some j)) /
              ∑ o : Option (Fin T), Real.exp (sinkLogits ℓ b₀ o) =
          ∑ _j ∈ Finset.univ.erase i₀,
            Real.exp (β * (z₀ - Δ)) /
              ∑ o : Option (Fin T), Real.exp (sinkLogits ℓ b₀ o) := by
      refine Finset.sum_congr rfl fun j hj => ?_
      have hne : j ≠ i₀ := (Finset.mem_erase.mp hj).1
      simp [sinkLogits, ℓ, hne]
    rw [hconst, Finset.sum_const, nsmul_eq_mul, hcard]
  have hneedle : A (some i₀) = Real.exp (β * (z₀ - δ)) /
      ∑ o : Option (Fin T), Real.exp (sinkLogits ℓ b₀ o) := by
    dsimp only [A]
    unfold softmaxVec
    simp [sinkLogits, ℓ]
  rw [hdist, hneedle, mul_div_mul_left _ _ hT1.ne', div_div_div_cancel_right₀ hZ.ne',
    ← Real.exp_sub, Real.log_exp]
  ring

end PrimacySinkVsRoPEDichotomy

/-! ## Section 3: Direct RoPE-Rotated Softmax Bridge & Factorized Horizon Tax -/

section RoPESinkBridge

/-- **Direct RoPE-Rotated Conditional PoE Law:**
for a concrete `2m`-dim RoPE self-match needle at relative offset `p_q - p_k` against uniform
distractors at score `‖q‖² - Δ` and an arbitrary BOS attention sink `b₀`, the conditional
`K`-head binary PoE equals `postSoftmaxPoEBudget K β (Δ - ropeLagPenalty ω q (p_q - p_k)) T`. -/
theorem rope_primacy_sink_conditional_poe_eq {m K T : ℕ}
    (ω : Fin m → ℝ) (q : Fin m × Fin 2 → ℝ) (p_q p_k : ℤ)
    (β Δ b₀ : ℝ) (i₀ : Fin T) :
    let R : ℤ → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
      fun t => ropeMatrix (fun a => (t : ℝ) * ω a)
    let ℓ : Fin T → ℝ := fun j =>
      if j = i₀ then β * dotProduct (R p_q *ᵥ q) (R p_k *ᵥ q)
      else β * (dotProduct q q - Δ)
    let A := softmaxVec (sinkLogits ℓ b₀)
    let p_cond := A (some i₀) / (1 - A none)
    p_cond ^ K / (p_cond ^ K + (1 - p_cond) ^ K) =
      postSoftmaxPoEBudget K β (Δ - ropeLagPenalty ω q (p_q - p_k)) T := by
  intro R ℓ A p_cond
  have hℓ : ℓ = fun j =>
      if j = i₀ then β * (dotProduct q q - ropeLagPenalty ω q (p_q - p_k))
      else β * (dotProduct q q - Δ) := by
    funext j
    dsimp only [ℓ]
    rw [ropeMatrix_self_dot_eq_sub_lagPenalty ω q p_q p_k]
  dsimp only [p_cond, A]
  rw [hℓ]
  exact primacy_sink_conditional_poe_eq_postSoftmaxPoEBudget
    β (dotProduct q q) Δ (ropeLagPenalty ω q (p_q - p_k)) b₀ i₀

/-- **Direct RoPE-Rotated Needle-vs-Distractor Log-Odds:**
equals `β * (Δ - ropeLagPenalty ω q (p_q - p_k))`, independent of `b₀`. -/
theorem rope_primacy_sink_needle_distractor_log_odds_eq {m T : ℕ} (hT : 2 ≤ T)
    (ω : Fin m → ℝ) (q : Fin m × Fin 2 → ℝ) (p_q p_k : ℤ)
    (β Δ b₀ : ℝ) (i₀ : Fin T) :
    let R : ℤ → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
      fun t => ropeMatrix (fun a => (t : ℝ) * ω a)
    let ℓ : Fin T → ℝ := fun j =>
      if j = i₀ then β * dotProduct (R p_q *ᵥ q) (R p_k *ᵥ q)
      else β * (dotProduct q q - Δ)
    let A := softmaxVec (sinkLogits ℓ b₀)
    let A_dist := ∑ j ∈ Finset.univ.erase i₀, A (some j)
    Real.log (((T : ℝ) - 1) * A (some i₀) / A_dist) =
      β * (Δ - ropeLagPenalty ω q (p_q - p_k)) := by
  intro R ℓ A A_dist
  have hℓ : ℓ = fun j =>
      if j = i₀ then β * (dotProduct q q - ropeLagPenalty ω q (p_q - p_k))
      else β * (dotProduct q q - Δ) := by
    funext j
    dsimp only [ℓ]
    rw [ropeMatrix_self_dot_eq_sub_lagPenalty ω q p_q p_k]
  dsimp only [A_dist, A]
  rw [hℓ]
  exact primacy_sink_needle_distractor_log_odds_eq hT
    β (dotProduct q q) Δ (ropeLagPenalty ω q (p_q - p_k)) b₀ i₀

/-- **Exact Undiminished Log-Odds Criterion:** for `β > 0`, the RoPE-rotated needle-vs-distractor
log-odds avoids degradation (`= β * Δ`) iff every active rotary plane aligns on a full-period
harmonic `sin((p_q - p_k) ω_a / 2) = 0`. -/
theorem rope_primacy_sink_log_odds_undiminished_iff {m T : ℕ} (hT : 2 ≤ T)
    (ω : Fin m → ℝ) (q : Fin m × Fin 2 → ℝ) (p_q p_k : ℤ)
    {β : ℝ} (hβ : 0 < β) (Δ b₀ : ℝ) (i₀ : Fin T) :
    let R : ℤ → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
      fun t => ropeMatrix (fun a => (t : ℝ) * ω a)
    let ℓ : Fin T → ℝ := fun j =>
      if j = i₀ then β * dotProduct (R p_q *ᵥ q) (R p_k *ᵥ q)
      else β * (dotProduct q q - Δ)
    let A := softmaxVec (sinkLogits ℓ b₀)
    let A_dist := ∑ j ∈ Finset.univ.erase i₀, A (some j)
    Real.log (((T : ℝ) - 1) * A (some i₀) / A_dist) = β * Δ ↔
      ∀ a : Fin m, planeNormSq q a = 0 ∨ Real.sin (((p_q - p_k : ℤ) : ℝ) * ω a / 2) = 0 := by
  intro R ℓ A A_dist
  rw [rope_primacy_sink_needle_distractor_log_odds_eq hT ω q p_q p_k β Δ b₀ i₀]
  have hmul : β * (Δ - ropeLagPenalty ω q (p_q - p_k)) = β * Δ ↔
      ropeLagPenalty ω q (p_q - p_k) = 0 := by
    constructor
    · intro h
      have hsub : β * ropeLagPenalty ω q (p_q - p_k) = 0 := by linarith
      exact (mul_eq_zero.mp hsub).resolve_left hβ.ne'
    · intro h
      rw [h, sub_zero]
  rw [hmul]
  exact ropeLagPenalty_eq_zero_iff ω q (p_q - p_k)

/-- **Exponential Amplification of BOS Sink Dominance by RoPE Lag:**
under RoPE self-match at offset `p_q - p_k`, the BOS sink-to-needle ratio factorizes as
`exp(b₀ - β ‖q‖²) * exp(β * ropeLagPenalty ω q (p_q - p_k))`. -/
theorem rope_primacy_sink_ratio_eq {m T : ℕ}
    (ω : Fin m → ℝ) (q : Fin m × Fin 2 → ℝ) (p_q p_k : ℤ)
    (β Δ b₀ : ℝ) (i₀ : Fin T) :
    let R : ℤ → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
      fun t => ropeMatrix (fun a => (t : ℝ) * ω a)
    let ℓ : Fin T → ℝ := fun j =>
      if j = i₀ then β * dotProduct (R p_q *ᵥ q) (R p_k *ᵥ q)
      else β * (dotProduct q q - Δ)
    let A := softmaxVec (sinkLogits ℓ b₀)
    A none / A (some i₀) =
      Real.exp (b₀ - β * dotProduct q q) * Real.exp (β * ropeLagPenalty ω q (p_q - p_k)) := by
  intro R ℓ A
  have hℓ : ℓ = fun j =>
      if j = i₀ then β * (dotProduct q q - ropeLagPenalty ω q (p_q - p_k))
      else β * (dotProduct q q - Δ) := by
    funext j
    dsimp only [ℓ]
    rw [ropeMatrix_self_dot_eq_sub_lagPenalty ω q p_q p_k]
  dsimp only [A]
  rw [hℓ, primacy_sink_to_needle_ratio_eq β (dotProduct q q) Δ (ropeLagPenalty ω q (p_q - p_k)) b₀ i₀,
    ← Real.exp_add]
  congr 1
  ring

/-- **Exact Multiplicative Horizon Factorization (Sink Ceiling × RoPE Exponential Tax):**
for any `b_thr ∈ (0, 1)`, distractor capacity `sinkRopeCascadedHorizon - 1` factors cleanly into
the BOS-sink algebraic ceiling factor `(1 - s * b_thr / (1 - b_thr))` times the RoPE exponential
tax `exp(-(β * δ))` times the sinkless zero-lag cascaded capacity `cascadedHorizon β Δ ρ b_thr - 1`. -/
theorem sinkRopeCascadedHorizon_factorization {n : ℕ}
    (β Δ δ s : ℝ) (ρ : Fin n → ℝ) {b_thr : ℝ} (hb0 : 0 < b_thr) (hb1 : b_thr < 1) :
    sinkRopeCascadedHorizon β Δ δ s ρ b_thr - 1 =
      (1 - s * b_thr / (1 - b_thr)) * Real.exp (-(β * δ)) *
        (cascadedHorizon β Δ ρ b_thr - 1) := by
  unfold sinkRopeCascadedHorizon cascadedHorizon
  have h1b : 1 - b_thr ≠ 0 := (sub_pos.mpr hb1).ne'
  have hexp : Real.exp (β * (Δ - δ)) = Real.exp (-(β * δ)) * Real.exp (β * Δ) := by
    rw [← Real.exp_add]
    congr 1
    ring
  rw [hexp]
  field_simp [hb0.ne', h1b]
  ring

end RoPESinkBridge

end SequenceOptim.Attention.PrimacySinkVsRoPELagDichotomy
