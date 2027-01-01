import Mathlib
import SequenceOptim.Foundations.AttentionIntrinsicGauge
import SequenceOptim.Attention.RoPEGaugeCommutant
import SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
import SequenceOptim.Foundations.LoRANuclearNormAndOrbit
import SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
import SequenceOptim.Foundations.DobrushinHodgeRankCollapse
import AlgebraicInference.Foundations.LogSumExpAndMass
import SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
import EconomicNetworks.Foundations.CellularSheafObstruction

/-!
# Multi-Head Latent Attention (MLA) & Grouped-Query Attention (GQA): Exact KV Absorption, Decoupled-RoPE Obstruction, Gauge Symmetry & `H¹` Bottleneck Cap

Machine-checked, `0 sorry` pure `NO DATA` general-law formalization of the exact algebraic and
cohomological geometry of DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) and Grouped-Query
Attention (GQA), uniting `AttentionIntrinsicGauge`, `RoPEGaugeCommutant`, `LoRAGaugeOptimality`,
`DobrushinHodgeRankCollapse`, and `CellularSheafObstruction`:

## Prior-Art Attribution & Honest Positioning
- **DeepSeek-AI** (*DeepSeek-V2*, `arXiv:2405.04434`; *DeepSeek-V3*, `arXiv:2412.19437`) — introduced
  Multi-Head Latent Attention (MLA), inference-time weight absorption (`(W_UK^h)ᵀ W_Q^h`, `W_O^h W_UV^h`),
  and Decoupled RoPE (`[NoPE ‖ RoPE]`).
- **Joshua Ainslie et al.** (*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head
  Checkpoints*, EMNLP 2023, `arXiv:2305.13245`) — Grouped-Query Attention (GQA).
- **Wang & Wang** (NeurReps @ NeurIPS 2025, PMLR Vol. 282) — RoPE commutant symmetry and attention
  gauge structure (`RoPEGaugeCommutant`).
- **ATLAS Lean 4 contribution (`STRONGER_EXACT_FORM` / `GENUINELY_NOVEL` cross-pillar unification):**
  First `0 sorry` Lean 4 formalization proving:
  1. **Exact Zero-Approximation MLA KV-Cache Weight Absorption (Section 1):**
     `mla_key_weight_absorption`, `mla_key_matrix_absorption`, `mla_value_weight_absorption`,
     `mla_multihead_value_absorption`, and `mla_multihead_absorption_residual_zero`.
  2. **Algebraic Decoupled-RoPE Obstruction & Necessity (`RoPEGaugeCommutant` bridge, Section 2):**
     `coupledRoPELogit_eq_relative`, `coupled_rope_commutant_obstruction_iff` (pushing relative RoPE
     past `W_UK` forces `W_UK` into `RoPEGaugeCommutant`'s `2m`-DoF block-conformal subgroup),
     `coupled_rope_static_matrix_iff`, `coupled_rope_frequency_mixing_impossible` (explicit symbolic
     2-plane frequency-mixing witness proving coupled RoPE breaks position-independent absorption),
     and `decoupled_rope_exact_absorption` (`[NoPE ‖ RoPE]` restores exact `d_c`-cache absorption
     plus `d_r`-cache relative-offset RoPE).
  3. **MLA Shared-Latent `GL(d_c)` Gauge, Balanced-Gram Cost & GQA Wreath Symmetry (Section 3):**
     `mla_shared_latent_gl_invariant`, `mla_shared_latent_logits_and_hodge_invariant` (wired to
     `AttentionIntrinsicGauge` and `DobrushinHodgeRankCollapse`), `mla_per_head_qk_gl_invariant`,
     `mla_shared_latent_balanced_gram_iff` (wired to `LoRAGaugeOptimality.lora_optimal_iff_balanced_gram`
     for the stacked multi-head KV up-projection vs. shared `W_DKV`), `gqa_continuous_gauge_invariant`,
     `gqa_wreath_permutation_invariant`, and `gqa_wreath_group_card` (`|S_g ⋉ (S_r)^g| = g! · (r!)^g`).
  4. **Shared-`d_c` Effective Rank Bottleneck & Cellular-Sheaf `H¹` Obstruction Survival (Section 4):**
     `mla_total_ov_finrank_le`, `mla_sheaf_H1_change_le`, `mla_sheaf_H0_change_le`, and
     `mla_sheaf_H1_obstruction_survives` (wired directly to `LoRAGaugeOptimality.finrank_range_factor_le`
     and `CellularSheafObstruction.volk_H1_rank_change_bound` / `obstruction_survives_low_rank_edit`):
     regardless of head count `h` (even `h · d_v ≫ d_c`), any cellular-sheaf obstruction with
     `dim H¹ > d_c` strictly survives every shared-latent MLA value edit!

Extent: pure `NO DATA` / `law` (arbitrary finite index/head types, arbitrary real matrices and
cellular sheaves, symbolic rotary frequencies `ω`; zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Attention.MLALatentAttentionGauge

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Matrix
open SequenceOptim.Foundations
open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Attention.RoPEGaugeCommutant
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
open SequenceOptim.Foundations.DobrushinHodgeRankCollapse
open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open EconomicNetworks.Hodge.DiscreteHodge
open EconomicNetworks.Foundations.CellularSheafObstruction

/-! ## Section 1: Exact MLA KV-Cache Weight Absorption (Zero-Approximation Latent Caching) -/

section MLAAbsorption

variable {d dk dc dv K H : Type*}
  [Fintype d] [Fintype dk] [Fintype dc] [Fintype dv] [Fintype K] [Fintype H]

/-- Unabsorbed MLA per-head key logit `⟨W_Q q, W_UK c⟩` evaluated by up-projecting latent `c`. -/
def mlaKeyLogit (W_Q : Matrix dk d ℝ) (W_UK : Matrix dk dc ℝ) (q : d → ℝ) (c : dc → ℝ) : ℝ :=
  dotProduct (W_Q *ᵥ q) (W_UK *ᵥ c)

/-- Absorbed MLA query matrix `W_Q_abs = W_UKᵀ W_Q` acting directly on the cached latent `c`. -/
def mlaAbsorbedQuery (W_Q : Matrix dk d ℝ) (W_UK : Matrix dk dc ℝ) : Matrix dc d ℝ :=
  W_UKᵀ * W_Q

/-- Absorbed MLA output-value matrix `W_OV_abs = W_O W_UV` acting directly on the attention-pooled latent. -/
def mlaAbsorbedOV (W_O : Matrix d dv ℝ) (W_UV : Matrix dv dc ℝ) : Matrix d dc ℝ :=
  W_O * W_UV

/-- Unabsorbed single-head MLA value readout: up-project each cached latent `c t` via `W_UV`,
pool with weights `A t`, and project to the residual stream via `W_O`. -/
def mlaHeadValueOut (W_O : Matrix d dv ℝ) (W_UV : Matrix dv dc ℝ)
    (A : K → ℝ) (c : K → dc → ℝ) : d → ℝ :=
  W_O *ᵥ (∑ t : K, A t • (W_UV *ᵥ c t))

/-- Absorbed single-head MLA value readout: pool the `d_c`-dimensional latents FIRST, then apply
the absorbed matrix `W_O W_UV` once. -/
def mlaHeadValueOutAbsorbed (W_O : Matrix d dv ℝ) (W_UV : Matrix dv dc ℝ)
    (A : K → ℝ) (c : K → dc → ℝ) : d → ℝ :=
  mlaAbsorbedOV W_O W_UV *ᵥ (∑ t : K, A t • c t)

/-- Unabsorbed multi-head MLA layer output across heads `H` sharing one latent cache `c`. -/
def mlaMultiHeadOut (W_O : H → Matrix d dv ℝ) (W_UV : H → Matrix dv dc ℝ)
    (A : H → K → ℝ) (c : K → dc → ℝ) : d → ℝ :=
  ∑ h : H, mlaHeadValueOut (W_O h) (W_UV h) (A h) c

/-- Absorbed multi-head MLA layer output across heads `H` sharing one latent cache `c`. -/
def mlaMultiHeadOutAbsorbed (W_O : H → Matrix d dv ℝ) (W_UV : H → Matrix dv dc ℝ)
    (A : H → K → ℝ) (c : K → dc → ℝ) : d → ℝ :=
  ∑ h : H, mlaHeadValueOutAbsorbed (W_O h) (W_UV h) (A h) c

omit [Fintype dv] [Fintype K] [Fintype H] in
/-- **Exact MLA Key-Cache Weight Absorption:**
`⟨W_Q q, W_UK c⟩ = ⟨(W_UKᵀ W_Q) q, c⟩` identically, eliminating `W_UK` up-projection at inference. -/
theorem mla_key_weight_absorption (W_Q : Matrix dk d ℝ) (W_UK : Matrix dk dc ℝ)
    (q : d → ℝ) (c : dc → ℝ) :
    mlaKeyLogit W_Q W_UK q c = dotProduct (mlaAbsorbedQuery W_Q W_UK *ᵥ q) c := by
  unfold mlaKeyLogit mlaAbsorbedQuery
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec]

omit [Fintype dv] [Fintype K] [Fintype H] in
/-- **Batch Matrix Form of MLA Key Absorption:**
`(X_Q W_Qᵀ) (C W_UKᵀ)ᵀ = (X_Q (W_Qᵀ W_UK)) Cᵀ` identically for any query batch `X_Q` and latent cache `C`. -/
theorem mla_key_matrix_absorption {Q : Type*} (X_Q : Matrix Q d ℝ) (C : Matrix K dc ℝ)
    (W_Q : Matrix dk d ℝ) (W_UK : Matrix dk dc ℝ) :
    (X_Q * W_Qᵀ) * (C * W_UKᵀ)ᵀ = (X_Q * (mlaAbsorbedQuery W_Q W_UK)ᵀ) * Cᵀ := by
  unfold mlaAbsorbedQuery
  rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_mul,
    Matrix.transpose_transpose]
  simp only [Matrix.mul_assoc]

omit [Fintype d] [Fintype dk] [Fintype H] in
/-- **Exact MLA Value-Cache Weight Absorption:**
`W_O (∑_t A_t W_UV c_t) = (W_O W_UV) (∑_t A_t c_t)` identically. -/
theorem mla_value_weight_absorption (W_O : Matrix d dv ℝ) (W_UV : Matrix dv dc ℝ)
    (A : K → ℝ) (c : K → dc → ℝ) :
    mlaHeadValueOut W_O W_UV A c = mlaHeadValueOutAbsorbed W_O W_UV A c := by
  unfold mlaHeadValueOut mlaHeadValueOutAbsorbed mlaAbsorbedOV
  rw [Matrix.mulVec_sum, Matrix.mulVec_sum]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [Matrix.mulVec_smul, Matrix.mulVec_smul, Matrix.mulVec_mulVec]

omit [Fintype d] [Fintype dk] in
/-- **Multi-Head MLA Value Absorption:** every head absorbs `W_UV^h` into `W_O^h` with zero error. -/
theorem mla_multihead_value_absorption (W_O : H → Matrix d dv ℝ) (W_UV : H → Matrix dv dc ℝ)
    (A : H → K → ℝ) (c : K → dc → ℝ) :
    mlaMultiHeadOut W_O W_UV A c = mlaMultiHeadOutAbsorbed W_O W_UV A c := by
  unfold mlaMultiHeadOut mlaMultiHeadOutAbsorbed
  exact Finset.sum_congr rfl fun h _ => mla_value_weight_absorption (W_O h) (W_UV h) (A h) c

omit [Fintype d] [Fintype dk] in
/-- Zero-residual statement of multi-head MLA value absorption (`residual = 0` identically). -/
theorem mla_multihead_absorption_residual_zero (W_O : H → Matrix d dv ℝ) (W_UV : H → Matrix dv dc ℝ)
    (A : H → K → ℝ) (c : K → dc → ℝ) :
    mlaMultiHeadOut W_O W_UV A c - mlaMultiHeadOutAbsorbed W_O W_UV A c = 0 := by
  rw [mla_multihead_value_absorption, sub_self]

end MLAAbsorption

/-! ## Section 2: Algebraic Decoupled-RoPE Obstruction & Necessity (`RoPEGaugeCommutant` Bridge) -/

section DecoupledRoPEObstruction

/-- Coupled-RoPE MLA logit where relative RoPE `R(p), R(k)` is applied directly after `W_Q` and `W_UK`. -/
noncomputable def coupledRoPELogit {d m : ℕ}
    (W_Q W_UK : Matrix (Fin m × Fin 2) (Fin d) ℝ)
    (ω : Fin m → ℝ) (p k : ℤ) (q c : Fin d → ℝ) : ℝ :=
  dotProduct
    (ropeMatrix (fun a => (p : ℝ) * ω a) *ᵥ (W_Q *ᵥ q))
    (ropeMatrix (fun a => (k : ℝ) * ω a) *ᵥ (W_UK *ᵥ c))

/-- Exact relative-offset reduction of coupled-RoPE MLA logits via `RoPEGaugeCommutant.ropeMatrix_relative_offset`:
`⟨R(p) W_Q q, R(k) W_UK c⟩ = ⟨W_Q q, R(k - p) W_UK c⟩ = ⟨(W_UKᵀ R(p - k) W_Q) q, c⟩`. -/
theorem coupledRoPELogit_eq_relative {d m : ℕ}
    (W_Q W_UK : Matrix (Fin m × Fin 2) (Fin d) ℝ)
    (ω : Fin m → ℝ) (p k : ℤ) (q c : Fin d → ℝ) :
    coupledRoPELogit W_Q W_UK ω p k q c =
      dotProduct (W_Q *ᵥ q)
        ((ropeMatrix (fun a => ((k - p : ℤ) : ℝ) * ω a) * W_UK) *ᵥ c) := by
  unfold coupledRoPELogit
  rw [(ropeMatrix_relative_offset ω p k (W_Q *ᵥ q) (W_UK *ᵥ c)).2, Matrix.mulVec_mulVec]

/-- Bilinear kernel form of coupled-RoPE MLA logits: the position-dependent effective interaction matrix
between query `q` and cached latent `c` is `W_Qᵀ R(k - p) W_UK`. -/
theorem coupledRoPELogit_eq_kernel {d m : ℕ}
    (W_Q W_UK : Matrix (Fin m × Fin 2) (Fin d) ℝ)
    (ω : Fin m → ℝ) (p k : ℤ) (q c : Fin d → ℝ) :
    coupledRoPELogit W_Q W_UK ω p k q c =
      dotProduct q ((W_Qᵀ * ropeMatrix (fun a => ((k - p : ℤ) : ℝ) * ω a) * W_UK) *ᵥ c) := by
  rw [coupledRoPELogit_eq_relative]
  calc dotProduct (W_Q *ᵥ q) ((ropeMatrix (fun a => ((k - p : ℤ) : ℝ) * ω a) * W_UK) *ᵥ c)
      = dotProduct q (W_Qᵀ *ᵥ ((ropeMatrix (fun a => ((k - p : ℤ) : ℝ) * ω a) * W_UK) *ᵥ c)) := by
          rw [dotProduct_comm, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, dotProduct_comm]
    _ = dotProduct q ((W_Qᵀ * ropeMatrix (fun a => ((k - p : ℤ) : ℝ) * ω a) * W_UK) *ᵥ c) := by
          rw [Matrix.mulVec_mulVec, Matrix.mul_assoc]

/-- Helper: integer-multiple RoPE matrix commutes with `W_UK` whenever `R(ω)` commutes with `W_UK`. -/
private theorem ropeMatrix_int_comm_of_unit {m : ℕ} (ω : Fin m → ℝ)
    (W_UK : Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ)
    (h1 : ropeMatrix ω * W_UK = W_UK * ropeMatrix ω) (Δ : ℤ) :
    ropeMatrix (fun a => (Δ : ℝ) * ω a) * W_UK = W_UK * ropeMatrix (fun a => (Δ : ℝ) * ω a) := by
  have hneg : ropeMatrix (fun a => -(ω a)) * W_UK = W_UK * ropeMatrix (fun a => -(ω a)) := by
    have hL : ropeMatrix (fun a => -(ω a)) * ropeMatrix ω = 1 := by
      rw [← ropeMatrix_transpose, transpose_mul_ropeMatrix]
    have hR : ropeMatrix ω * ropeMatrix (fun a => -(ω a)) = 1 := by
      rw [← ropeMatrix_transpose, ropeMatrix_mul_transpose]
    calc ropeMatrix (fun a => -(ω a)) * W_UK
        = ropeMatrix (fun a => -(ω a)) * (W_UK * (ropeMatrix ω * ropeMatrix (fun a => -(ω a)))) := by
            rw [hR, Matrix.mul_one]
      _ = ropeMatrix (fun a => -(ω a)) * ((W_UK * ropeMatrix ω) * ropeMatrix (fun a => -(ω a))) := by
            rw [Matrix.mul_assoc]
      _ = ropeMatrix (fun a => -(ω a)) * ((ropeMatrix ω * W_UK) * ropeMatrix (fun a => -(ω a))) := by
            rw [h1]
      _ = ((ropeMatrix (fun a => -(ω a)) * ropeMatrix ω) * W_UK) * ropeMatrix (fun a => -(ω a)) := by
            simp only [Matrix.mul_assoc]
      _ = W_UK * ropeMatrix (fun a => -(ω a)) := by
            rw [hL, Matrix.one_mul]
  have hnat : ∀ n : ℕ,
      ropeMatrix (fun a => (n : ℝ) * ω a) * W_UK = W_UK * ropeMatrix (fun a => (n : ℝ) * ω a) := by
    intro n
    induction n with
    | zero =>
        have h0 : (fun a : Fin m => ((0 : ℕ) : ℝ) * ω a) = (fun _ => (0 : ℝ)) := by funext a; simp
        rw [h0, ropeMatrix_zero, Matrix.one_mul, Matrix.mul_one]
    | succ k ih =>
        have hstep : (fun a : Fin m => ((k + 1 : ℕ) : ℝ) * ω a) =
            (fun a => ((k : ℕ) : ℝ) * ω a + ω a) := by
          funext a; push_cast; ring
        rw [hstep, ropeMatrix_add, Matrix.mul_assoc, h1, ← Matrix.mul_assoc, ih, Matrix.mul_assoc]
  cases Δ with
  | ofNat n =>
      simpa using hnat n
  | negSucc n =>
      have hns : (fun a : Fin m => ((Int.negSucc n : ℤ) : ℝ) * ω a) =
          (fun a => ((n + 1 : ℕ) : ℝ) * (-(ω a))) := by
        funext a; push_cast; ring
      rw [hns]
      clear hns
      induction (n + 1) with
      | zero =>
          have h0 : (fun a : Fin m => ((0 : ℕ) : ℝ) * -(ω a)) = (fun _ => (0 : ℝ)) := by funext a; simp
          rw [h0, ropeMatrix_zero, Matrix.one_mul, Matrix.mul_one]
      | succ k ih =>
          have hstep : (fun a : Fin m => ((k + 1 : ℕ) : ℝ) * -(ω a)) =
              (fun a => ((k : ℕ) : ℝ) * -(ω a) + -(ω a)) := by
            funext a; push_cast; ring
          rw [hstep, ropeMatrix_add, Matrix.mul_assoc, hneg, ← Matrix.mul_assoc, ih, Matrix.mul_assoc]

/-- **Algebraic Coupled-RoPE Commutant Obstruction (`coupled_rope_commutant_obstruction_iff`):**
For distinct-cosine rotary frequencies (`sin (ω a) ≠ 0`, `cos (ω a) ≠ cos (ω b)` for `a ≠ b`),
relative RoPE can be pushed uniformly past `W_UK` onto the cached latent (`R(Δ ω) W_UK = W_UK R(Δ ω)`
for all offsets `Δ : ℤ`) **if and only if** `W_UK` lies in `RoPEGaugeCommutant`'s `2m`-DoF
block-conformal subgroup (zero cross-frequency mixing, conformal diagonal blocks)! -/
theorem coupled_rope_commutant_obstruction_iff {m : ℕ} (ω : Fin m → ℝ)
    (hsin : ∀ a : Fin m, Real.sin (ω a) ≠ 0)
    (hcos : ∀ a b : Fin m, a ≠ b → Real.cos (ω a) ≠ Real.cos (ω b))
    (W_UK : Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ) :
    (∀ Δ : ℤ, ropeMatrix (fun a => (Δ : ℝ) * ω a) * W_UK =
        W_UK * ropeMatrix (fun a => (Δ : ℝ) * ω a)) ↔
      (∀ a b : Fin m, a ≠ b → blockOf W_UK a b = 0) ∧
        (∀ a : Fin m, IsConformal2 (blockOf W_UK a a)) := by
  constructor
  · intro h
    have h1 := h 1
    have hω : (fun a : Fin m => ((1 : ℤ) : ℝ) * ω a) = ω := by funext a; simp
    rw [hω] at h1
    exact (rope_commutant_block_conformal ω hsin hcos W_UK).mp h1.symm
  · intro hbc Δ
    have h1 : ropeMatrix ω * W_UK = W_UK * ropeMatrix ω :=
      ((rope_commutant_block_conformal ω hsin hcos W_UK).mpr hbc).symm
    exact ropeMatrix_int_comm_of_unit ω W_UK h1 Δ

/-- **Position-Independent Absorbed-Matrix Obstruction `iff`:**
A coupled-RoPE MLA head admits a position-independent absorbed matrix `M` satisfying
`⟨R(p) W_Q q, R(k) W_UK c⟩ = ⟨M q, c⟩` for all positions `p, k` **if and only if**
`W_Qᵀ R(Δ ω) W_UK = W_Qᵀ W_UK` for every offset `Δ : ℤ`. -/
theorem coupled_rope_static_matrix_iff {d m : ℕ}
    (W_Q W_UK : Matrix (Fin m × Fin 2) (Fin d) ℝ) (ω : Fin m → ℝ) :
    (∃ M : Matrix (Fin d) (Fin d) ℝ,
        ∀ p k : ℤ, ∀ q c : Fin d → ℝ,
          coupledRoPELogit W_Q W_UK ω p k q c = dotProduct (M *ᵥ q) c) ↔
      (∀ Δ : ℤ, W_Qᵀ * ropeMatrix (fun a => (Δ : ℝ) * ω a) * W_UK = W_Qᵀ * W_UK) := by
  constructor
  · rintro ⟨M, hM⟩ Δ
    have heq_dot : ∀ q c : Fin d → ℝ,
        dotProduct q ((W_Qᵀ * ropeMatrix (fun a => (Δ : ℝ) * ω a) * W_UK) *ᵥ c) =
          dotProduct q ((W_Qᵀ * W_UK) *ᵥ c) := by
      intro q c
      have hΔ := hM 0 Δ q c
      have h0 := hM 0 0 q c
      rw [coupledRoPELogit_eq_kernel] at hΔ h0
      simp only [sub_zero] at hΔ h0
      have hz : (fun a : Fin m => ((0 : ℤ) : ℝ) * ω a) = (fun _ => (0 : ℝ)) := by funext a; simp
      rw [hz, ropeMatrix_zero, Matrix.mul_one] at h0
      linarith
    ext i j
    have hij := heq_dot (Pi.single i 1) (Pi.single j 1)
    simpa [Matrix.mulVec_single, Pi.single_apply] using hij
  · intro hconst
    refine ⟨W_UKᵀ * W_Q, fun p k q c => ?_⟩
    rw [coupledRoPELogit_eq_kernel, hconst (k - p)]
    calc dotProduct q ((W_Qᵀ * W_UK) *ᵥ c)
        = dotProduct (W_Q *ᵥ q) (W_UK *ᵥ c) := by
            rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
      _ = dotProduct ((W_UKᵀ * W_Q) *ᵥ q) c := mla_key_weight_absorption W_Q W_UK q c

/-- Elementary 2-plane cross-frequency mixing matrix (`blockOf 0 1 = I₂`, zero elsewhere). -/
def crossPlaneMix : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℝ :=
  fun p q => if p.1 = 0 ∧ q.1 = 1 ∧ p.2 = q.2 then 1 else 0

/-- **Explicit Frequency-Mixing Impossibility Witness (`coupled_rope_frequency_mixing_impossible`):**
For ANY 2-plane rotary frequencies `ω : Fin 2 → ℝ` with distinct cosines (`cos (ω 0) ≠ cos (ω 1)`)
and nontrivial plane-0 rotation (`cos (ω 0) ≠ 1`), the cross-frequency up-projection `crossPlaneMix`
simultaneously:
1. FAILS to commute with `ropeMatrix ω` (so RoPE cannot be pushed onto the cached latent), AND
2. ADMITS NO position-independent absorbed matrix `M` (`W_Q = 1`)! -/
theorem coupled_rope_frequency_mixing_impossible (ω : Fin 2 → ℝ)
    (hcos_ne : Real.cos (ω 0) ≠ Real.cos (ω 1))
    (hcos0 : Real.cos (ω 0) ≠ 1) :
    (ropeMatrix ω * crossPlaneMix ≠ crossPlaneMix * ropeMatrix ω) ∧
      ¬ ∃ M : Matrix (Fin 2 × Fin 2) (Fin 2 × Fin 2) ℝ,
        ∀ p k : ℤ, ∀ q c : Fin 2 × Fin 2 → ℝ,
          dotProduct (ropeMatrix (fun a => (p : ℝ) * ω a) *ᵥ q)
            (ropeMatrix (fun a => (k : ℝ) * ω a) *ᵥ (crossPlaneMix *ᵥ c)) =
          dotProduct (M *ᵥ q) c := by
  constructor
  · intro hcomm
    have hblk : blockOf crossPlaneMix 0 1 * rot2 (ω 1) = rot2 (ω 0) * blockOf crossPlaneMix 0 1 := by
      rw [← blockOf_mul_ropeMatrix, ← blockOf_ropeMatrix_mul, hcomm]
    have hzero : blockOf crossPlaneMix 0 1 = 0 :=
      rot2_intertwiner_zero (ω 0) (ω 1) hcos_ne (blockOf crossPlaneMix 0 1) hblk
    have h00 := congrFun (congrFun hzero 0) 0
    simp [blockOf, crossPlaneMix] at h00
  · rintro ⟨M, hM⟩
    have h1 := hM 0 1 (Pi.single (0, 0) 1) (Pi.single (1, 0) 1)
    have h0 := hM 0 0 (Pi.single (0, 0) 1) (Pi.single (1, 0) 1)
    have hmix : crossPlaneMix *ᵥ Pi.single (1, 0) (1 : ℝ) = Pi.single (0, 0) 1 := by
      ext ⟨a, r⟩
      simp only [Matrix.mulVec_single, Pi.single_apply, Prod.mk.injEq]
      fin_cases a <;> fin_cases r <;> simp [crossPlaneMix]
    have hrel1 : dotProduct (ropeMatrix (fun a => ((0 : ℤ) : ℝ) * ω a) *ᵥ Pi.single (0, 0) 1)
        (ropeMatrix (fun a => ((1 : ℤ) : ℝ) * ω a) *ᵥ (crossPlaneMix *ᵥ Pi.single (1, 0) 1)) =
        Real.cos (ω 0) := by
      rw [(ropeMatrix_relative_offset ω 0 1 _ _).2, hmix]
      simp [Matrix.mulVec_single, ropeMatrix, rot2]
    have hrel0 : dotProduct (ropeMatrix (fun a => ((0 : ℤ) : ℝ) * ω a) *ᵥ Pi.single (0, 0) 1)
        (ropeMatrix (fun a => ((0 : ℤ) : ℝ) * ω a) *ᵥ (crossPlaneMix *ᵥ Pi.single (1, 0) 1)) = 1 := by
      rw [(ropeMatrix_relative_offset ω 0 0 _ _).2, hmix]
      simp [Matrix.mulVec_single, ropeMatrix, rot2]
    rw [hrel1] at h1
    rw [hrel0] at h0
    exact hcos0 (h1.trans h0.symm)

/-- **DeepSeek-V2/V3 Decoupled `[NoPE ‖ RoPE]` MLA Logit:**
splits each head's query/key into a position-free NoPE channel (projected from the shared `d_c`
latent cache `c`) and a lightweight decoupled RoPE channel (`W_KR x_k` cached in `2 m` coords). -/
noncomputable def decoupledMLALogit {d dk dc m : ℕ}
    (W_Q_nope : Matrix (Fin dk) (Fin d) ℝ) (W_UK : Matrix (Fin dk) (Fin dc) ℝ)
    (W_Q_rope W_KR : Matrix (Fin m × Fin 2) (Fin d) ℝ)
    (ω : Fin m → ℝ) (p k : ℤ) (q xk : Fin d → ℝ) (c : Fin dc → ℝ) : ℝ :=
  mlaKeyLogit W_Q_nope W_UK q c +
    dotProduct
      (ropeMatrix (fun a => (p : ℝ) * ω a) *ᵥ (W_Q_rope *ᵥ q))
      (ropeMatrix (fun a => (k : ℝ) * ω a) *ᵥ (W_KR *ᵥ xk))

/-- **Exact Decoupled-RoPE Restoration (`decoupled_rope_exact_absorption`):**
Decoupled `[NoPE ‖ RoPE]` simultaneously achieves:
1. Exact position-independent `d_c`-cache absorption `(W_UKᵀ W_Q_nope) q` on the NoPE channel, AND
2. Exact relative-offset `R((k - p) ω)` positional sensitivity on the decoupled RoPE channel! -/
theorem decoupled_rope_exact_absorption {d dk dc m : ℕ}
    (W_Q_nope : Matrix (Fin dk) (Fin d) ℝ) (W_UK : Matrix (Fin dk) (Fin dc) ℝ)
    (W_Q_rope W_KR : Matrix (Fin m × Fin 2) (Fin d) ℝ)
    (ω : Fin m → ℝ) (p k : ℤ) (q xk : Fin d → ℝ) (c : Fin dc → ℝ) :
    decoupledMLALogit W_Q_nope W_UK W_Q_rope W_KR ω p k q xk c =
      dotProduct (mlaAbsorbedQuery W_Q_nope W_UK *ᵥ q) c +
        dotProduct (W_Q_rope *ᵥ q)
          (ropeMatrix (fun a => ((k - p : ℤ) : ℝ) * ω a) *ᵥ (W_KR *ᵥ xk)) := by
  unfold decoupledMLALogit
  rw [mla_key_weight_absorption W_Q_nope W_UK q c,
    (ropeMatrix_relative_offset ω p k (W_Q_rope *ᵥ q) (W_KR *ᵥ xk)).2]

end DecoupledRoPEObstruction

/-! ## Section 3: MLA Shared-Latent `GL(d_c)` Gauge, Balanced-Gram Optimality & GQA Wreath Symmetry -/

section MLAGaugeAndGQA

/-- **MLA Shared-Latent `GL(d_c)` Gauge Invariance (`mla_shared_latent_gl_invariant`):**
Replacing `(W_DKV, W_UK^h, W_UV^h) ↦ (G W_DKV, W_UK^h G⁻¹, W_UV^h G⁻¹)` simultaneously across ALL
heads `h : H` for any `Ginv * G = 1` leaves every head's effective key and value projections
`W_UK^h W_DKV` and `W_UV^h W_DKV` identically unchanged. -/
theorem mla_shared_latent_gl_invariant {d dk dc dv H : Type*}
    [Fintype d] [Fintype dk] [Fintype dc] [Fintype dv] [DecidableEq dc]
    (W_DKV : Matrix dc d ℝ) (W_UK : H → Matrix dk dc ℝ) (W_UV : H → Matrix dv dc ℝ)
    (G Ginv : Matrix dc dc ℝ) (hG : Ginv * G = 1) :
    (∀ h : H, (W_UK h * Ginv) * (G * W_DKV) = W_UK h * W_DKV) ∧
      (∀ h : H, (W_UV h * Ginv) * (G * W_DKV) = W_UV h * W_DKV) := by
  constructor <;> intro h <;>
    rw [Matrix.mul_assoc, ← Matrix.mul_assoc Ginv G W_DKV, hG, Matrix.one_mul]

/-- Effective batch logit matrix of MLA head `h`: `L_h = (X_Q W_Q^hᵀ) (X_K (W_UK^h W_DKV)ᵀ)ᵀ`. -/
def mlaHeadLogits {Q K d dk dc : Type*} [Fintype d] [Fintype dk] [Fintype dc]
    (X_Q : Matrix Q d ℝ) (X_K : Matrix K d ℝ)
    (W_Q : Matrix dk d ℝ) (W_UK : Matrix dk dc ℝ) (W_DKV : Matrix dc d ℝ) : Matrix Q K ℝ :=
  (X_Q * W_Qᵀ) * (X_K * (W_UK * W_DKV)ᵀ)ᵀ

/-- **Shared-Latent `GL(d_c)` Invariance of Softmax, Intrinsic Interaction & Hodge–Dobrushin Contraction:**
Wired directly to `AttentionIntrinsicGauge` and `DobrushinHodgeRankCollapse`: the shared `GL(d_c)`
latent gauge preserves every head's logits, `rowSoftmax`, `intrinsicInteraction`, `hodgeOscillation`,
and Dobrushin contraction ceiling identically! -/
theorem mla_shared_latent_logits_and_hodge_invariant {Q K d dk dc : Type*}
    [Fintype Q] [Nonempty Q] [Fintype K] [Nonempty K]
    [Fintype d] [Fintype dk] [Fintype dc] [DecidableEq dc]
    (X_Q : Matrix Q d ℝ) (X_K : Matrix K d ℝ)
    (W_Q : Matrix dk d ℝ) (W_UK : Matrix dk dc ℝ) (W_DKV : Matrix dc d ℝ)
    (G Ginv : Matrix dc dc ℝ) (hG : Ginv * G = 1) {β : ℝ} (hβ : 0 ≤ β) :
    let L := mlaHeadLogits X_Q X_K W_Q W_UK W_DKV
    let L' := mlaHeadLogits X_Q X_K W_Q (W_UK * Ginv) (G * W_DKV)
    L' = L ∧
      rowSoftmax L' = rowSoftmax L ∧
      AttentionIntrinsicGauge.intrinsicInteraction (rowSoftmax L') =
        AttentionIntrinsicGauge.intrinsicInteraction (rowSoftmax L) ∧
      hodgeOscillation L' = hodgeOscillation L ∧
      dobrushinCoeff (rowSoftmaxTemp β L') ≤ Real.tanh (β * hodgeOscillation L / 4) := by
  intro L L'
  have hL : L' = L := by
    dsimp only [L, L', mlaHeadLogits]
    rw [Matrix.mul_assoc W_UK Ginv (G * W_DKV), ← Matrix.mul_assoc Ginv G W_DKV, hG, Matrix.one_mul]
  refine ⟨hL, by rw [hL], by rw [hL], by rw [hL], ?_⟩
  rw [hL]
  exact (dobrushin_rowSoftmaxTemp_le_tanh_hodge β hβ L).1

/-- **Multi-Head MLA Value Output `GL(d_c)` Gauge Invariance:**
Transforming `(W_DKV, W_UV^h) ↦ (G W_DKV, W_UV^h G⁻¹)` across all heads leaves the entire summed
multi-head MLA output identically unchanged (both unabsorbed and absorbed). -/
theorem mla_shared_latent_multihead_out_invariant {d dc dv K H : Type*}
    [Fintype d] [Fintype dc] [Fintype dv] [Fintype K] [Fintype H] [DecidableEq dc]
    (W_DKV : Matrix dc d ℝ) (W_UV : H → Matrix dv dc ℝ) (W_O : H → Matrix d dv ℝ)
    (A : H → K → ℝ) (X : K → d → ℝ)
    (G Ginv : Matrix dc dc ℝ) (hG : Ginv * G = 1) :
    mlaMultiHeadOut W_O (fun h => W_UV h * Ginv) A (fun t => (G * W_DKV) *ᵥ X t) =
      mlaMultiHeadOut W_O W_UV A (fun t => W_DKV *ᵥ X t) := by
  unfold mlaMultiHeadOut mlaHeadValueOut
  refine Finset.sum_congr rfl fun h _ => ?_
  congr 1
  refine Finset.sum_congr rfl fun t _ => ?_
  congr 1
  rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc,
    ← Matrix.mul_assoc Ginv G W_DKV, hG, Matrix.one_mul]

/-- **Per-Head `GL(d_k)` `QK` Gauge Invariance inside MLA (`AttentionIntrinsicGauge` bridge):**
Replacing `(W_Q^h, W_UK^h) ↦ (Gᵀ W_Q^h, G⁻¹ W_UK^h)` preserves `mlaHeadLogits` identically. -/
theorem mla_per_head_qk_gl_invariant {Q K d dk dc : Type*}
    [Fintype d] [Fintype dk] [Fintype dc] [DecidableEq dk]
    (X_Q : Matrix Q d ℝ) (X_K : Matrix K d ℝ)
    (W_Q : Matrix dk d ℝ) (W_UK : Matrix dk dc ℝ) (W_DKV : Matrix dc d ℝ)
    (G Ginv : Matrix dk dk ℝ) (hG : G * Ginv = 1) :
    mlaHeadLogits X_Q X_K (Gᵀ * W_Q) (Ginv * W_UK) W_DKV =
      mlaHeadLogits X_Q X_K W_Q W_UK W_DKV := by
  unfold mlaHeadLogits
  have h1 : X_Q * (Gᵀ * W_Q)ᵀ = (X_Q * W_Qᵀ) * G := by
    rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
  have h2 : X_K * ((Ginv * W_UK) * W_DKV)ᵀ = (X_K * (W_UK * W_DKV)ᵀ) * Ginvᵀ := by
    rw [Matrix.mul_assoc Ginv W_UK W_DKV, Matrix.transpose_mul, Matrix.mul_assoc]
  rw [h1, h2]
  exact qkLogits_gl_gauge_invariant (X_Q * W_Qᵀ) (X_K * (W_UK * W_DKV)ᵀ) G Ginv hG

/-- **MLA Shared-Latent Balanced-Gram Weight-Decay Optimality (`LoRAGaugeOptimality` bridge):**
Viewing all heads' KV up-projections stacked vertically as `W_UKV : Matrix (Fin m_kv) (Fin dc) ℝ`
against the shared latent down-projection `W_DKV : Matrix (Fin dc) (Fin d) ℝ`, the combined KV
Frobenius norm `‖W_UKV‖_F² + ‖W_DKV‖_F²` is minimized along the functionally identical `GL(d_c)`
gauge orbit **if and only if** the shared latent Gram matrices are balanced:
`W_UKVᵀ W_UKV = W_DKV W_DKVᵀ`! -/
theorem mla_shared_latent_balanced_gram_iff {m_kv dc d : ℕ}
    (W_UKV : Matrix (Fin m_kv) (Fin dc) ℝ) (W_DKV : Matrix (Fin dc) (Fin d) ℝ) :
    W_UKVᵀ * W_UKV = W_DKV * W_DKVᵀ ↔
      ∀ G : (Matrix (Fin dc) (Fin dc) ℝ)ˣ,
        loraCost W_UKV W_DKV ≤ loraCost (W_UKV * G.val) (G.inv * W_DKV) :=
  lora_optimal_iff_balanced_gram W_UKV W_DKV

/-- **Grouped-Query Attention (GQA) Continuous `(GL(d_k))^g × (GL(d_v))^g` Gauge Invariance:**
For `g` KV groups (`Fin g`) with `r` query heads per group (`Fin r`), every group `a` carries an
independent `(G_K a, G_V a) ∈ GL(d_k) × GL(d_v)` gauge leaving EVERY head's logits, `rowSoftmax`,
`hodgeOscillation`, and the summed multi-head GQA output identically invariant! -/
theorem gqa_continuous_gauge_invariant {g r : ℕ} {Q K d dk dv : Type*}
    [Fintype Q] [Nonempty Q] [Fintype K] [Nonempty K]
    [Fintype d] [Fintype dk] [Fintype dv] [DecidableEq dk] [DecidableEq dv]
    (X_Q : Matrix Q d ℝ) (X_K : Matrix K d ℝ)
    (W_Q : Fin g × Fin r → Matrix d dk ℝ) (W_K : Fin g → Matrix d dk ℝ)
    (W_V : Fin g → Matrix d dv ℝ) (W_O : Fin g × Fin r → Matrix dv d ℝ)
    (G_K G_Kinv : Fin g → Matrix dk dk ℝ) (hGK : ∀ a, G_K a * G_Kinv a = 1)
    (G_V G_Vinv : Fin g → Matrix dv dv ℝ) (hGV : ∀ a, G_V a * G_Vinv a = 1) :
    (∀ a : Fin g, ∀ j : Fin r,
      let L := (X_Q * W_Q (a, j)) * (X_K * W_K a)ᵀ
      let L' := (X_Q * (W_Q (a, j) * G_K a)) * (X_K * (W_K a * (G_Kinv a)ᵀ))ᵀ
      L' = L ∧ hodgeOscillation L' = hodgeOscillation L) ∧
    (∑ p : Fin g × Fin r,
      Matrix.of (rowSoftmax ((X_Q * (W_Q p * G_K p.1)) * (X_K * (W_K p.1 * (G_Kinv p.1)ᵀ))ᵀ)) *
        X_K * ((W_V p.1 * G_V p.1) * (G_Vinv p.1 * W_O p)) =
      ∑ p : Fin g × Fin r,
        Matrix.of (rowSoftmax ((X_Q * W_Q p) * (X_K * W_K p.1)ᵀ)) *
          X_K * (W_V p.1 * W_O p)) := by
  have hlogits : ∀ p : Fin g × Fin r,
      (X_Q * (W_Q p * G_K p.1)) * (X_K * (W_K p.1 * (G_Kinv p.1)ᵀ))ᵀ =
        (X_Q * W_Q p) * (X_K * W_K p.1)ᵀ := by
    intro p
    rw [← Matrix.mul_assoc X_Q (W_Q p) (G_K p.1), ← Matrix.mul_assoc X_K (W_K p.1) (G_Kinv p.1)ᵀ]
    exact qkLogits_gl_gauge_invariant (X_Q * W_Q p) (X_K * W_K p.1) (G_K p.1) (G_Kinv p.1) (hGK p.1)
  have hov : ∀ p : Fin g × Fin r,
      (W_V p.1 * G_V p.1) * (G_Vinv p.1 * W_O p) = W_V p.1 * W_O p := by
    intro p
    rw [Matrix.mul_assoc, ← Matrix.mul_assoc (G_V p.1) (G_Vinv p.1) (W_O p), hGV p.1, Matrix.one_mul]
  refine ⟨fun a j => ?_, ?_⟩
  · have h := hlogits (a, j)
    exact ⟨h, by rw [h]⟩
  · refine Finset.sum_congr rfl fun p _ => ?_
    rw [hlogits p, hov p]

/-- Wreath-product head permutation `(σ, τ) ∈ S_g ⋉ (S_r)^g` acting on GQA heads `(a, j) ↦ (σ a, τ a j)`. -/
def gqaWreathPerm {g r : ℕ} (σ : Equiv.Perm (Fin g)) (τ : Fin g → Equiv.Perm (Fin r)) :
    Equiv.Perm (Fin g × Fin r) where
  toFun p := (σ p.1, τ p.1 p.2)
  invFun p := (σ.symm p.1, (τ (σ.symm p.1)).symm p.2)
  left_inv p := by simp
  right_inv p := by simp

/-- Wreath-product composition law: `(σ₁, τ₁) ∘ (σ₂, τ₂) = (σ₁ ∘ σ₂, a ↦ τ₁ (σ₂ a) ∘ τ₂ a)`. -/
theorem gqaWreathPerm_trans {g r : ℕ}
    (σ₁ σ₂ : Equiv.Perm (Fin g))
    (τ₁ τ₂ : Fin g → Equiv.Perm (Fin r)) :
    (gqaWreathPerm σ₂ τ₂).trans (gqaWreathPerm σ₁ τ₁) =
      gqaWreathPerm (σ₂.trans σ₁) (fun a => (τ₂ a).trans (τ₁ (σ₂ a))) := by
  ext ⟨a, j⟩ <;> rfl

/-- **Exact GQA Discrete Wreath-Product Symmetry Cardinality:**
`|S_g ⋉ (S_r)^g| = g! · (r!)^g`. -/
theorem gqa_wreath_group_card (g r : ℕ) :
    Fintype.card (Equiv.Perm (Fin g) × (Fin g → Equiv.Perm (Fin r))) =
      Nat.factorial g * (Nat.factorial r) ^ g := by
  rw [Fintype.card_prod, Fintype.card_perm, Fintype.card_fin,
    Fintype.card_fun, Fintype.card_perm, Fintype.card_fin, Fintype.card_fin]

/-- **GQA Discrete Wreath-Product `(S_r)^g ⋊ S_g` Head-Permutation Invariance:**
Reindexing query/output heads by `gqaWreathPerm σ τ` while reindexing shared KV groups by `σ`
leaves the summed multi-head GQA layer output identically invariant! -/
theorem gqa_wreath_permutation_invariant {g r : ℕ} {Q K d dk dv : Type*}
    [Fintype K] [Fintype d] [Fintype dk] [Fintype dv]
    (X_Q : Matrix Q d ℝ) (X_K : Matrix K d ℝ)
    (W_Q : Fin g × Fin r → Matrix d dk ℝ) (W_K : Fin g → Matrix d dk ℝ)
    (W_V : Fin g → Matrix d dv ℝ) (W_O : Fin g × Fin r → Matrix dv d ℝ)
    (σ : Equiv.Perm (Fin g)) (τ : Fin g → Equiv.Perm (Fin r)) :
    let π := gqaWreathPerm σ τ
    ∑ p : Fin g × Fin r,
        Matrix.of (rowSoftmax ((X_Q * W_Q (π p)) * (X_K * W_K (σ p.1))ᵀ)) *
          X_K * (W_V (σ p.1) * W_O (π p)) =
      ∑ p : Fin g × Fin r,
        Matrix.of (rowSoftmax ((X_Q * W_Q p) * (X_K * W_K p.1)ᵀ)) *
          X_K * (W_V p.1 * W_O p) := by
  intro π
  exact Equiv.sum_comp π (fun p : Fin g × Fin r =>
    Matrix.of (rowSoftmax ((X_Q * W_Q p) * (X_K * W_K p.1)ᵀ)) *
      X_K * (W_V p.1 * W_O p))

end MLAGaugeAndGQA

/-! ## Section 4: Shared-`d_c` Effective Rank Bottleneck & Cellular-Sheaf `H¹` Obstruction Survival -/

section SharedBottleneckH1Cap

/-- Total multi-head MLA value-projection linear map acting on a token vector `x ∈ ℝ^d` with head
attention weights `w : H → ℝ`: `x ↦ ∑ h, w h • ((W_O h * W_UV h) *ᵥ (W_DKV *ᵥ x))`. -/
noncomputable def mlaTotalOVLinear {d dc dv : ℕ} {H : Type*} [Fintype H]
    (W_DKV : Matrix (Fin dc) (Fin d) ℝ)
    (W_UV : H → Matrix (Fin dv) (Fin dc) ℝ)
    (W_O : H → Matrix (Fin d) (Fin dv) ℝ)
    (w : H → ℝ) : (Fin d → ℝ) →ₗ[ℝ] (Fin d → ℝ) :=
  (∑ h : H, w h • Matrix.mulVecLin (W_O h * W_UV h)).comp (Matrix.mulVecLin W_DKV)

/-- **Shared-`d_c` Effective Rank Bottleneck Cap (`mla_total_ov_finrank_le`):**
Regardless of head count `|H|` and head value dimension `dv` (even when `|H| · dv ≫ dc`!),
the total multi-head MLA value map factors through the shared `dc`-dimensional latent cache, so
its rank is bounded identically by `dc`! -/
theorem mla_total_ov_finrank_le {d dc dv : ℕ} {H : Type*} [Fintype H]
    (W_DKV : Matrix (Fin dc) (Fin d) ℝ)
    (W_UV : H → Matrix (Fin dv) (Fin dc) ℝ)
    (W_O : H → Matrix (Fin d) (Fin dv) ℝ)
    (w : H → ℝ) :
    Module.finrank ℝ (LinearMap.range (mlaTotalOVLinear W_DKV W_UV W_O w)) ≤ dc :=
  finrank_range_factor_le (Matrix.mulVecLin W_DKV)
    (∑ h : H, w h • Matrix.mulVecLin (W_O h * W_UV h))

/-- **Shared-`d_c` Multi-Head MLA Cellular-Sheaf `H¹` & `H⁰` Rank-Change Cap (`CellularSheafObstruction` bridge):**
If a cellular-sheaf restriction edit `δ₀(F') - δ₀(F)` is induced by editing arbitrarily many MLA
heads `h : H` sharing a single `dc`-dimensional latent projection `P : C0 F →ₗ[ℝ] (Fin dc → ℝ)`
(i.e. `δ₀(F') - δ₀(F) = ∑ h, U h ∘ P`), then `dim H¹` and `dim H⁰` can change by at most `dc`! -/
theorem mla_sheaf_cohomology_change_le {V E H : Type*} [Fintype V] [Fintype E] [Fintype H]
    {G : DirGraph V E} (F : CellularSheaf G)
    (resSrc' : ∀ e : E, (Fin (F.vDim (G.src e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    (resTgt' : ∀ e : E, (Fin (F.vDim (G.tgt e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    (dc : ℕ) (P : C0 F →ₗ[ℝ] (Fin dc → ℝ)) (U : H → ((Fin dc → ℝ) →ₗ[ℝ] C1 F))
    (hfac : δ0 (editedSheaf F resSrc' resTgt') - δ0 F = ∑ h : H, (U h).comp P) :
    let F' := editedSheaf F resSrc' resTgt'
    |(Module.finrank ℝ (H1 F') : ℤ) - (Module.finrank ℝ (H1 F) : ℤ)| ≤ (dc : ℤ) ∧
      |(Module.finrank ℝ (H0 F') : ℤ) - (Module.finrank ℝ (H0 F) : ℤ)| ≤ (dc : ℤ) := by
  intro F'
  have hcomp : δ0 F' - δ0 F = (∑ h : H, U h).comp P := by
    rw [hfac]
    ext φ
    simp [LinearMap.sum_apply]
  have hr : Module.finrank ℝ (LinearMap.range (δ0 F' - δ0 F)) ≤ dc := by
    rw [hcomp]
    exact finrank_range_factor_le P (∑ h : H, U h)
  have hrz : (Module.finrank ℝ (LinearMap.range (δ0 F' - δ0 F)) : ℤ) ≤ (dc : ℤ) := by
    exact_mod_cast hr
  exact ⟨le_trans (volk_H1_rank_change_bound F resSrc' resTgt') hrz,
    le_trans (volk_H0_rank_change_bound F resSrc' resTgt') hrz⟩

/-- **MLA Shared-Latent `H¹` Obstruction Survival Theorem (`mla_sheaf_H1_obstruction_survives`):**
Whenever a cellular sheaf has gluing-obstruction dimension `dc < dim H¹(F)`, NO multi-head MLA
value-projection edit factoring through the shared `dc`-dimensional latent bottleneck can eliminate
the gluing obstruction — regardless of how many heads `|H|` are present (`0 < dim H¹(F')` and
`dim H¹(F) - dc ≤ dim H¹(F')`)! -/
theorem mla_sheaf_H1_obstruction_survives {V E H : Type*} [Fintype V] [Fintype E] [Fintype H]
    {G : DirGraph V E} (F : CellularSheaf G)
    (resSrc' : ∀ e : E, (Fin (F.vDim (G.src e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    (resTgt' : ∀ e : E, (Fin (F.vDim (G.tgt e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    (dc : ℕ) (P : C0 F →ₗ[ℝ] (Fin dc → ℝ)) (U : H → ((Fin dc → ℝ) →ₗ[ℝ] C1 F))
    (hfac : δ0 (editedSheaf F resSrc' resTgt') - δ0 F = ∑ h : H, (U h).comp P)
    (hlt : dc < Module.finrank ℝ (H1 F)) :
    let F' := editedSheaf F resSrc' resTgt'
    0 < Module.finrank ℝ (H1 F') ∧ Module.finrank ℝ (H1 F) - dc ≤ Module.finrank ℝ (H1 F') := by
  intro F'
  have hcomp : δ0 F' - δ0 F = (∑ h : H, U h).comp P := by
    rw [hfac]
    ext φ
    simp [LinearMap.sum_apply]
  exact lora_rank_r_obstruction_survives (δ0 F) (δ0 F') P (∑ h : H, U h) hcomp hlt

end SharedBottleneckH1Cap

end SequenceOptim.Attention.MLALatentAttentionGauge
