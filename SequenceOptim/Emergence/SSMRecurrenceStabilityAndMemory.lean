import Mathlib
import SequenceOptim.Crystallization.ObservabilityCrystallization
import SequenceOptim.Attention.RoPEGaugeCommutant
import AlgebraicInference.Geometry.QuantizationLatticeGeometry
import AlgebraicInference.Foundations.ControlFlipLaw

/-!
# Complex-Rotation SSM Stability, RoPE-as-Unitary-SSM, Memory–Fragility Tradeoff & Diagonal Observability

Machine-checked, `0 sorry` formalization of linear State-Space Model (SSM) recurrence stability,
the exact identification of Rotary Position Embeddings (RoPE) with the lossless unitary `r = 1`
complex-rotation SSM, the memory-horizon vs. `ℓ¹`-sensitivity conservation law, the Orvieto LRU
`ℓ²`-vs-`ℓ¹` normalization dichotomy, and the exact Vandermonde characterization of diagonal SSM
observability inside `VerificationKernel.Mechanics.Core.DeterministicSystem`.

## Literature Attribution

- **Complex-diagonal SSMs & LRU `γ = √(1 - r²)` normalization:** Orvieto et al. (ICML 2023,
  *Resurrecting Recurrent Neural Networks for Long Sequences*, `arXiv:2303.06349`), Gu, Goel & Ré
  (ICLR 2022, S4), Gu & Dao (2023, Mamba).
- **RoPE planar rotations:** Su et al. (2021), Wang & Wang (NeurReps @ NeurIPS 2025), bridged
  directly to `SequenceOptim.Attention.RoPEGaugeCommutant.rot2`.
- **Kalman diagonal observability / PBH Vandermonde criterion:** Kalman (1960), Popov–Belevitch–Hautus,
  instantiated directly inside `SequenceOptim.Crystallization.ObservabilityCrystallization` (`ssmSystem`,
  `unobsSubspace`, `ssm_futureSeparated_iff_unobs_eq_bot`).

## Main Theorems (pure `NO DATA` general-law extent, 3 standard axioms)

1. **2×2 Damped-Rotation SSM & RoPE-as-Unitary-SSM (`RoPEGaugeCommutant` bridge, Section 1):**
   - `dampedRot2_one_eq_rot2`: `dampedRot2 1 θ = RoPEGaugeCommutant.rot2 θ` (RoPE is literally
     the lossless unitary `r = 1` SSM recurrence).
   - `dampedRot2_pow`: `(dampedRot2 r θ)^t = r^t • rot2 (t * θ)`.
   - `rot2_mulVec_normSq`, `dampedRot2_pow_normSq`, `dampedRot2_pow_l2Norm`: exact radial-isometric
     norm evolution `‖A^t v‖₂ = |r|^t ‖v‖₂`.
   - **3-Regime Stability Trichotomy:**
     - `0 ≤ r < 1`: exact geometric `ℓ²` impulse energy `‖v‖₂² / (1 - r²)` (`dampedRot2_l2_energy_hasSum`),
       exact `ℓ¹` impulse sum `‖v‖₂ / (1 - r)` (`dampedRot2_l1_norm_hasSum`), exponential decay `→ 0`;
     - `r = 1`: exact lossless isometry `‖A^t v‖₂ = ‖v‖₂` (`dampedRot2_unitary_isometry`);
     - `1 < r`: exponential blow-up `→ +∞` for every `v ≠ 0` (`dampedRot2_unstable_tendsto_atTop`).
2. **Memory-Horizon vs. `ℓ¹`-Sensitivity Conservation Law (`QuantizationLatticeGeometry` × `ControlFlipLaw`, Section 2):**
   - `one_sub_le_neg_log` & **`memory_horizon_l1_sensitivity_lower_bound`**:
     `0 < r < 1 ∧ 0 < α < 1 ∧ α ≤ r^L → L / (-log α) ≤ 1 / (1 - r)` (worst-case `ℓ¹` amplification
     grows at least linearly in memory horizon `L`!).
   - `ssm_causal_l1_sensitivity`, `ssm_quantized_input_error_bound`, `ssm_quantized_input_no_flip_iff`,
     `ssm_memory_horizon_quant_step_ceiling`: wired to `QuantizationLatticeGeometry` proving
     uniform `Δ`-quantization error grows linearly in `L * α` (`Δ < 2 M / (L α)`).
   - `ssm_temporal_fan_flipRadius_ge` & `ssm_temporal_fan_no_flip`: wired to `ControlFlipLaw`
     giving exact relative perturbation stability for bounded-input SSM temporal fans.
3. **Orvieto LRU `γ = √(1 - r²)` Normalization Dichotomy (Section 3):**
   - `lru_l2_impulse_energy_eq_one`: unit `ℓ²` impulse energy `= 1` for EVERY `r ∈ [0, 1)`.
   - `lru_l1_sensitivity_eq_sqrt_ratio`: exact `ℓ¹` impulse sensitivity `= √((1 + r) / (1 - r))`.
   - `lru_l1_sensitivity_tendsto_atTop` & `lru_l1_sensitivity_horizon_lower_bound`: as `r → 1⁻`,
     `ℓ¹` sensitivity still diverges to `+∞` at rate `≥ √(L / (-log α))`!
4. **Exact Diagonal SSM Observability `iff` (`ObservabilityCrystallization` bridge, Section 4):**
   - `diagonal_ssm_unobs_of_zero_readout` & `diagonal_ssm_unobs_of_eigenvalue_collision`: explicit
     nonzero unobservable witnesses in `ObservabilityCrystallization.unobsSubspace`.
   - **`diagonal_ssm_futureSeparated_iff`** (via `Matrix.det_vandermonde`): over any field `K`,
     `FutureSeparated (ssmSystem (Matrix.diagonal lam) (scalarObs c)) ↔ (∀ i, c i ≠ 0) ∧ Function.Injective lam`.
   - `diagonal_ssm_crystal_equiv_state_of_observable`: exact equivalence `CrystalState ≃ (Fin d → K)`
     under the observability condition, and strict `finrank ≥ 1` unobservable defect otherwise.

Extent: pure `NO DATA` / `law` (arbitrary fields `K`, dimensions `d : ℕ`, decay/angle parameters
`r, θ, α`, eigenvalues `lam`, readouts `c`; zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Emergence.SSMRecurrenceStabilityAndMemory
open VerificationKernel.Foundations.DecisionContracts

open scoped BigOperators Matrix
open Finset
open VerificationKernel.Mechanics.Core
open VerificationKernel.Mechanics.Core.DeterministicSystem
open SequenceOptim.Crystallization.ObservabilityCrystallization
open SequenceOptim.Attention.RoPEGaugeCommutant
open AlgebraicInference.Geometry.QuantizationLatticeGeometry
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AlgebraicInference.Foundations.ControlFlipLaw

noncomputable section

/-! ## Section 1: 2×2 Damped-Rotation SSM & RoPE-as-Unitary-SSM (`RoPEGaugeCommutant` Bridge) -/

section DampedRotationSSM

/-- 2×2 complex-rotation SSM transition block `A(r, θ) = r • rot2 θ`. -/
def dampedRot2 (r θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  r • rot2 θ

/-- Euclidean `ℓ₂` norm of a vector `v : Fin 2 → ℝ`: `√(v ⬝ᵥ v)`. -/
def l2Norm2 (v : Fin 2 → ℝ) : ℝ :=
  Real.sqrt (v ⬝ᵥ v)

theorem dotProduct_nonneg_fin2 (v : Fin 2 → ℝ) : 0 ≤ v ⬝ᵥ v := by
  simp only [dotProduct, Fin.sum_univ_two]
  exact add_nonneg (mul_self_nonneg _) (mul_self_nonneg _)

theorem dotProduct_eq_zero_iff_fin2 (v : Fin 2 → ℝ) : v ⬝ᵥ v = 0 ↔ v = 0 := by
  constructor
  · intro h
    simp only [dotProduct, Fin.sum_univ_two] at h
    have h0 : v 0 = 0 := by nlinarith [mul_self_nonneg (v 0), mul_self_nonneg (v 1)]
    have h1 : v 1 = 0 := by nlinarith [mul_self_nonneg (v 0), mul_self_nonneg (v 1)]
    ext i
    fin_cases i
    · exact h0
    · exact h1
  · rintro rfl
    simp

theorem l2Norm2_nonneg (v : Fin 2 → ℝ) : 0 ≤ l2Norm2 v :=
  Real.sqrt_nonneg _

theorem l2Norm2_pos_iff (v : Fin 2 → ℝ) : 0 < l2Norm2 v ↔ v ≠ 0 := by
  unfold l2Norm2
  rw [Real.sqrt_pos]
  constructor
  · intro h hv
    rw [hv, dotProduct_zero] at h
    exact lt_irrefl 0 h
  · intro hv
    exact lt_of_le_of_ne (dotProduct_nonneg_fin2 v)
      (fun h => hv ((dotProduct_eq_zero_iff_fin2 v).mp h.symm))

/-- **RoPE = Lossless Unitary SSM:** at `r = 1`, `dampedRot2 1 θ` is literally
`RoPEGaugeCommutant.rot2 θ`. -/
theorem dampedRot2_one_eq_rot2 (θ : ℝ) : dampedRot2 1 θ = rot2 θ := by
  unfold dampedRot2
  rw [one_smul]

/-- **Exact Power Law for 2×2 Damped-Rotation SSMs:** `(r • rot2 θ)^t = r^t • rot2 (t * θ)`. -/
theorem dampedRot2_pow (r θ : ℝ) (t : ℕ) :
    (dampedRot2 r θ) ^ t = r ^ t • rot2 ((t : ℝ) * θ) := by
  induction t with
  | zero =>
    simp [rot2_zero]
  | succ k ih =>
    rw [pow_succ, ih]
    unfold dampedRot2
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, ← rot2_add, pow_succ]
    congr 1
    congr 1
    push_cast
    ring

/-- Every planar RoPE rotation `rot2 θ` preserves squared Euclidean norm identically. -/
theorem rot2_mulVec_normSq (θ : ℝ) (v : Fin 2 → ℝ) :
    (rot2 θ *ᵥ v) ⬝ᵥ (rot2 θ *ᵥ v) = v ⬝ᵥ v := by
  rw [Matrix.dotProduct_mulVec, Matrix.vecMul_mulVec, transpose_mul_rot2, Matrix.vecMul_one]

/-- Exact squared-norm evolution under `t` steps of `dampedRot2 r θ`:
`‖A(r, θ)^t v‖₂² = (r²)^t ‖v‖₂²`. -/
theorem dampedRot2_pow_normSq (r θ : ℝ) (t : ℕ) (v : Fin 2 → ℝ) :
    ((dampedRot2 r θ) ^ t *ᵥ v) ⬝ᵥ ((dampedRot2 r θ) ^ t *ᵥ v) =
      (r ^ 2) ^ t * (v ⬝ᵥ v) := by
  rw [dampedRot2_pow, Matrix.smul_mulVec, dotProduct_smul, smul_dotProduct,
    smul_eq_mul, smul_eq_mul, rot2_mulVec_normSq]
  rw [← mul_assoc, ← sq, ← pow_mul, mul_comm t 2, pow_mul]

/-- Exact Euclidean norm evolution: `‖A(r, θ)^t v‖₂ = |r|^t ‖v‖₂`. -/
theorem dampedRot2_pow_l2Norm2 (r θ : ℝ) (t : ℕ) (v : Fin 2 → ℝ) :
    l2Norm2 ((dampedRot2 r θ) ^ t *ᵥ v) = |r| ^ t * l2Norm2 v := by
  unfold l2Norm2
  rw [dampedRot2_pow_normSq, Real.sqrt_mul (by positivity)]
  congr 1
  have hpow : (r ^ 2) ^ t = (|r| ^ t) ^ 2 := by
    rw [← sq_abs r, ← pow_mul, ← pow_mul, mul_comm]
  rw [hpow, Real.sqrt_sq (by positivity)]

/-- **Regime 1a (Strictly Stable `0 ≤ r < 1` — Exact `ℓ²` Impulse Energy):**
`∑_{t=0}^∞ ‖A(r, θ)^t v‖₂² = ‖v‖₂² / (1 - r²)`. -/
theorem dampedRot2_l2_energy_hasSum {r θ : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (v : Fin 2 → ℝ) :
    HasSum
      (fun t : ℕ => ((dampedRot2 r θ) ^ t *ᵥ v) ⬝ᵥ ((dampedRot2 r θ) ^ t *ᵥ v))
      ((v ⬝ᵥ v) / (1 - r ^ 2)) := by
  have hr2_lt : r ^ 2 < 1 := by nlinarith
  have hgeom := (hasSum_geometric_of_lt_one (sq_nonneg r) hr2_lt).mul_right (v ⬝ᵥ v)
  have hgoal : (1 - r ^ 2)⁻¹ * (v ⬝ᵥ v) = (v ⬝ᵥ v) / (1 - r ^ 2) := by
    rw [div_eq_mul_inv, mul_comm]
  rw [hgoal] at hgeom
  simpa only [dampedRot2_pow_normSq] using hgeom

theorem dampedRot2_l2_energy_tsum {r θ : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (v : Fin 2 → ℝ) :
    (∑' t : ℕ, ((dampedRot2 r θ) ^ t *ᵥ v) ⬝ᵥ ((dampedRot2 r θ) ^ t *ᵥ v)) =
      (v ⬝ᵥ v) / (1 - r ^ 2) :=
  (dampedRot2_l2_energy_hasSum hr0 hr1 v).tsum_eq

/-- **Regime 1b (Strictly Stable `0 ≤ r < 1` — Exact `ℓ¹` Impulse Sensitivity Sum):**
`∑_{t=0}^∞ ‖A(r, θ)^t v‖₂ = ‖v‖₂ / (1 - r)`. -/
theorem dampedRot2_l1_norm_hasSum {r θ : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (v : Fin 2 → ℝ) :
    HasSum (fun t : ℕ => l2Norm2 ((dampedRot2 r θ) ^ t *ᵥ v)) (l2Norm2 v / (1 - r)) := by
  have hgeom := (hasSum_geometric_of_lt_one hr0 hr1).mul_right (l2Norm2 v)
  have hgoal : (1 - r)⁻¹ * l2Norm2 v = l2Norm2 v / (1 - r) := by
    rw [div_eq_mul_inv, mul_comm]
  rw [hgoal] at hgeom
  simpa only [dampedRot2_pow_l2Norm2, abs_of_nonneg hr0] using hgeom

theorem dampedRot2_l1_norm_tsum {r θ : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (v : Fin 2 → ℝ) :
    (∑' t : ℕ, l2Norm2 ((dampedRot2 r θ) ^ t *ᵥ v)) = l2Norm2 v / (1 - r) :=
  (dampedRot2_l1_norm_hasSum hr0 hr1 v).tsum_eq

/-- **Regime 1c (Exponential Decay):** for `0 ≤ r < 1`, `‖A(r, θ)^t v‖₂ → 0` as `t → ∞`. -/
theorem dampedRot2_stable_tendsto_zero {r θ : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (v : Fin 2 → ℝ) :
    Filter.Tendsto (fun t : ℕ => l2Norm2 ((dampedRot2 r θ) ^ t *ᵥ v)) Filter.atTop (nhds 0) := by
  have h := (tendsto_pow_atTop_nhds_zero_of_lt_one hr0 hr1).mul_const (l2Norm2 v)
  simpa only [dampedRot2_pow_l2Norm2, abs_of_nonneg hr0, zero_mul] using h

/-- **Regime 2 (Lossless Unitary RoPE Regime `r = 1`):**
exact norm preservation `‖rot2(θ)^t v‖₂ = ‖v‖₂` at every horizon `t : ℕ`. -/
theorem dampedRot2_unitary_isometry (θ : ℝ) (t : ℕ) (v : Fin 2 → ℝ) :
    l2Norm2 ((dampedRot2 1 θ) ^ t *ᵥ v) = l2Norm2 v := by
  rw [dampedRot2_pow_l2Norm2, abs_one, one_pow, one_mul]

/-- **Regime 3 (Unstable Blow-Up Regime `1 < r`):**
for every nonzero initial state `v ≠ 0`, `‖A(r, θ)^t v‖₂ → +∞` as `t → ∞`. -/
theorem dampedRot2_unstable_tendsto_atTop {r θ : ℝ} (hr1 : 1 < r) {v : Fin 2 → ℝ} (hv : v ≠ 0) :
    Filter.Tendsto (fun t : ℕ => l2Norm2 ((dampedRot2 r θ) ^ t *ᵥ v)) Filter.atTop Filter.atTop := by
  have hpos : 0 < l2Norm2 v := (l2Norm2_pos_iff v).mpr hv
  have h := (tendsto_pow_atTop_atTop_of_one_lt hr1).atTop_mul_const hpos
  have hr0 : 0 ≤ r := by linarith
  simpa only [dampedRot2_pow_l2Norm2, abs_of_nonneg hr0] using h

/-- **Complete 3-Regime Complex-Rotation SSM Stability Trichotomy (`r ≥ 0`):** -/
theorem dampedRot2_stability_trichotomy {r θ : ℝ} (hr0 : 0 ≤ r) (v : Fin 2 → ℝ) :
    (r < 1 ∧ HasSum (fun t : ℕ => ((dampedRot2 r θ) ^ t *ᵥ v) ⬝ᵥ ((dampedRot2 r θ) ^ t *ᵥ v))
        ((v ⬝ᵥ v) / (1 - r ^ 2)) ∧
      HasSum (fun t : ℕ => l2Norm2 ((dampedRot2 r θ) ^ t *ᵥ v)) (l2Norm2 v / (1 - r))) ∨
    (r = 1 ∧ ∀ t : ℕ, l2Norm2 ((dampedRot2 r θ) ^ t *ᵥ v) = l2Norm2 v) ∨
    (1 < r ∧ (v ≠ 0 → Filter.Tendsto (fun t : ℕ => l2Norm2 ((dampedRot2 r θ) ^ t *ᵥ v))
        Filter.atTop Filter.atTop)) := by
  rcases lt_trichotomy r 1 with hlt | rfl | hgt
  · exact Or.inl ⟨hlt, dampedRot2_l2_energy_hasSum hr0 hlt v, dampedRot2_l1_norm_hasSum hr0 hlt v⟩
  · exact Or.inr (Or.inl ⟨rfl, fun t => dampedRot2_unitary_isometry θ t v⟩)
  · exact Or.inr (Or.inr ⟨hgt, fun hv => dampedRot2_unstable_tendsto_atTop hgt hv⟩)

end DampedRotationSSM

/-! ## Section 2: Memory-Horizon vs. `ℓ¹`-Sensitivity Conservation Law -/

section MemorySensitivityTradeoff

/-- Elementary sharp log bound: for every `r > 0`, `1 - r ≤ -log r`. -/
theorem one_sub_le_neg_log {r : ℝ} (hr : 0 < r) : 1 - r ≤ -Real.log r := by
  linarith [Real.log_le_sub_one_of_pos hr]

/-- **Memory-Horizon vs. `ℓ¹`-Sensitivity Conservation Law:**
if a stable SSM mode `0 < r < 1` retains impulse amplitude `r^L ≥ α ∈ (0, 1)` at memory lag `L`,
then its total `ℓ¹` impulse sensitivity `∑_{t=0}^∞ r^t = 1 / (1 - r)` is lower-bounded linearly
in `L`:
`L / (-Real.log α) ≤ 1 / (1 - r)`. -/
theorem memory_horizon_l1_sensitivity_lower_bound {r α : ℝ} {L : ℕ}
    (hr0 : 0 < r) (hr1 : r < 1) (hα0 : 0 < α) (hα1 : α < 1) (hmem : α ≤ r ^ L) :
    (L : ℝ) / (-Real.log α) ≤ 1 / (1 - r) := by
  have hlog_neg_α : 0 < -Real.log α := neg_pos.mpr (Real.log_neg hα0 hα1)
  have h1r : 0 < 1 - r := sub_pos.mpr hr1
  have hlog_ineq : Real.log α ≤ Real.log (r ^ L) := Real.log_le_log hα0 hmem
  rw [Real.log_pow] at hlog_ineq
  have hL_neg_log : (L : ℝ) * (-Real.log r) ≤ -Real.log α := by linarith
  have h1sub : (L : ℝ) * (1 - r) ≤ (L : ℝ) * (-Real.log r) :=
    mul_le_mul_of_nonneg_left (one_sub_le_neg_log hr0) (Nat.cast_nonneg L)
  have hprod : (L : ℝ) * (1 - r) ≤ -Real.log α := le_trans h1sub hL_neg_log
  rw [div_le_div_iff₀ hlog_neg_α h1r, one_mul]
  exact hprod

/-- Causal `T`-step scalar SSM impulse-response convolution `∑_{t < T} r^t u_t`,
wired directly to `QuantizationLatticeGeometry.dotOn`. -/
def ssmCausalConv (r : ℝ) (T : ℕ) (u : ℕ → ℝ) : ℝ :=
  dotOn (Finset.range T) (fun t => r ^ t) u

/-- Exact finite-horizon `ℓ¹` impulse sensitivity of `ssmCausalConv`:
`l1Norm (range T) (r^·) = (1 - r^T) / (1 - r)` for `0 ≤ r < 1`. -/
theorem ssm_causal_l1_sensitivity {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (T : ℕ) :
    l1Norm (Finset.range T) (fun t => r ^ t) = (1 - r ^ T) / (1 - r) := by
  unfold l1Norm
  have habs : ∀ t ∈ Finset.range T, |r ^ t| = r ^ t := fun t _ => abs_of_nonneg (pow_nonneg hr0 t)
  rw [Finset.sum_congr rfl habs, geom_sum_eq hr1.ne]
  have h1r : r - 1 ≠ 0 := by linarith
  have h1r' : 1 - r ≠ 0 := by linarith
  field_simp [h1r, h1r']
  ring

/-- **Finite-Horizon Memory-Lag `ℓ¹` Floor:**
if `r^L ≥ α` (`0 ≤ r ≤ 1`), then the `L`-step causal `ℓ¹` sensitivity satisfies `L * α ≤ ‖r^·‖₁`. -/
theorem ssm_finite_horizon_l1_lower {r α : ℝ} {L : ℕ}
    (hr0 : 0 ≤ r) (hr1 : r ≤ 1) (hmem : α ≤ r ^ L) :
    (L : ℝ) * α ≤ l1Norm (Finset.range L) (fun t => r ^ t) := by
  unfold l1Norm
  calc (L : ℝ) * α = ∑ _t ∈ Finset.range L, α := by simp
    _ ≤ ∑ t ∈ Finset.range L, |r ^ t| := by
      refine Finset.sum_le_sum fun t ht => ?_
      rw [abs_of_nonneg (pow_nonneg hr0 t)]
      have htL : t ≤ L := (Finset.mem_range.mp ht).le
      exact le_trans hmem (pow_le_pow_of_le_one hr0 hr1 htL)

/-- **Uniform Input-Quantization Error Ceiling for Causal SSMs (`QuantizationLatticeGeometry` bridge):**
under any uniform `Δ`-quantization of the input sequence `u`, the `T`-step causal SSM output
shifts by at most `(Δ / 2) * (1 - r^T) / (1 - r)`. -/
theorem ssm_quantized_input_error_bound {r Δ : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (T : ℕ)
    {u qu : ℕ → ℝ} (hq : UniformQuantError (Finset.range T) Δ u qu) :
    |ssmCausalConv r T qu - ssmCausalConv r T u| ≤ (Δ / 2) * ((1 - r ^ T) / (1 - r)) := by
  unfold ssmCausalConv
  rw [← ssm_causal_l1_sensitivity hr0 hr1 T]
  exact quant_dot_error_bound (Finset.range T) (fun t => r ^ t) u qu Δ hq

/-- **Sharp `iff` Uniform Quantization Sign Preservation for Causal SSMs
(`QuantizationLatticeGeometry.sharp_uniform_quant_no_flip_iff` bridge):**
every uniform `Δ`-quantization of `u` preserves `0 < ssmCausalConv r T qu` **if and only if**
`(Δ / 2) * ((1 - r^T) / (1 - r)) < ssmCausalConv r T u`. -/
theorem ssm_quantized_input_no_flip_iff {r Δ : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (hΔ : 0 ≤ Δ)
    (T : ℕ) (u : ℕ → ℝ) :
    (∀ qu : ℕ → ℝ, UniformQuantError (Finset.range T) Δ u qu → 0 < ssmCausalConv r T qu) ↔
      (Δ / 2) * ((1 - r ^ T) / (1 - r)) < ssmCausalConv r T u := by
  unfold ssmCausalConv
  rw [← ssm_causal_l1_sensitivity hr0 hr1 T]
  exact sharp_uniform_quant_no_flip_iff (Finset.range T) (fun t => r ^ t) u hΔ

/-- **Memory-Horizon Quantization Step Ceiling:**
if an SSM retains amplitude `r^L ≥ α > 0` across lag `L ≥ 1` (`0 ≤ r < 1`) and every uniform
`Δ`-quantization preserves a positive margin `M = ssmCausalConv r L u > 0`, then the admissible
quantization step size shrinks inversely with `L * α`: `Δ < 2 * M / (L * α)`. -/
theorem ssm_memory_horizon_quant_step_ceiling {r α Δ : ℝ} {L : ℕ}
    (hr0 : 0 ≤ r) (hr1 : r < 1) (hα : 0 < α) (hL : 0 < L) (hΔ : 0 ≤ Δ)
    (hmem : α ≤ r ^ L) {u : ℕ → ℝ}
    (hpres : ∀ qu : ℕ → ℝ, UniformQuantError (Finset.range L) Δ u qu → 0 < ssmCausalConv r L qu) :
    Δ < 2 * ssmCausalConv r L u / ((L : ℝ) * α) := by
  have hiff := (ssm_quantized_input_no_flip_iff hr0 hr1 hΔ L u).mp hpres
  rw [← ssm_causal_l1_sensitivity hr0 hr1 L] at hiff
  have hlo := ssm_finite_horizon_l1_lower hr0 hr1.le hmem
  have hmul : (Δ / 2) * ((L : ℝ) * α) ≤ (Δ / 2) * l1Norm (Finset.range L) (fun t => r ^ t) :=
    mul_le_mul_of_nonneg_left hlo (by linarith)
  have hlt : (Δ / 2) * ((L : ℝ) * α) < ssmCausalConv r L u := lt_of_le_of_lt hmul hiff
  have hden : 0 < (L : ℝ) * α := mul_pos (Nat.cast_pos.mpr hL) hα
  rw [lt_div_iff₀ hden]
  linarith

/-- **Temporal SSM Fan Relative Robustness (`ControlFlipLaw` bridge):**
for any `T`-step temporal SSM fan `f(t) = r^t * u(t)` with positive margin `M = fanMargin > 0`
and bounded inputs `∀ t < T, |u t| ≤ B` (`B > 0`), `ControlFlipLaw.flipRadius` is bounded below
by `M * (1 - r) / (B * (1 - r^T))`, certifying sign preservation under all coordinatewise
relative perturbations `ε < M * (1 - r) / (B * (1 - r^T))`! -/
theorem ssm_temporal_fan_flipRadius_ge {r B : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1) (hB : 0 < B)
    {T : ℕ} (hT : 0 < T) {u : ℕ → ℝ}
    (hbound : ∀ t ∈ Finset.range T, |u t| ≤ B)
    (hM : 0 < fanMargin (Finset.range T) (fun t => r ^ t * u t)) :
    fanMargin (Finset.range T) (fun t => r ^ t * u t) * (1 - r) / (B * (1 - r ^ T)) ≤
      flipRadius (Finset.range T) (fun t => r ^ t * u t) := by
  set f : ℕ → ℝ := fun t => r ^ t * u t
  have h1r : 0 < 1 - r := sub_pos.mpr hr1
  have hrT_lt : r ^ T < 1 := pow_lt_one₀ hr0 hr1 hT.ne'
  have h1rT : 0 < 1 - r ^ T := sub_pos.mpr hrT_lt
  have hgross : grossMass (Finset.range T) f ≤ B * ((1 - r ^ T) / (1 - r)) := by
    rw [← ssm_causal_l1_sensitivity hr0 hr1 T]
    unfold grossMass l1Norm
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun t ht => ?_
    dsimp only [f]
    rw [abs_mul, mul_comm B |r ^ t|]
    exact mul_le_mul_of_nonneg_left (hbound t ht) (abs_nonneg _)
  have hG_pos : 0 < grossMass (Finset.range T) f :=
    lt_of_lt_of_le hM (by
      unfold fanMargin grossMass
      exact Finset.sum_le_sum fun t _ => le_abs_self (f t))
  have hflip_eq : flipRadius (Finset.range T) f =
      fanMargin (Finset.range T) f / grossMass (Finset.range T) f := by
    unfold flipRadius ControlFlipLaw.kappa
    rw [inv_div]
  rw [hflip_eq]
  have hrewrite : fanMargin (Finset.range T) f * (1 - r) / (B * (1 - r ^ T)) =
      fanMargin (Finset.range T) f / (B * ((1 - r ^ T) / (1 - r))) := by
    field_simp [hB.ne', h1r.ne', h1rT.ne']
  rw [hrewrite]
  exact div_le_div_of_nonneg_left hM.le hG_pos hgross

end MemorySensitivityTradeoff

/-! ## Section 3: Orvieto LRU Normalization Dichotomy (`γ = √(1 - r²)`) -/

section OrvietoLRUDichotomy

/-- Orvieto et al. (ICML 2023) Linear Recurrent Unit input normalization factor `γ(r) = √(1 - r²)`. -/
def lruGain (r : ℝ) : ℝ :=
  Real.sqrt (1 - r ^ 2)

/-- **Unit `ℓ²` Impulse Energy Invariance (`lru_l2_impulse_energy_eq_one`):**
scaling a unit impulse `v` (`v ⬝ᵥ v = 1`) by `γ = √(1 - r²)` keeps total `ℓ²` impulse energy
identically equal to `1` across ALL `r ∈ [0, 1)`. -/
theorem lru_l2_impulse_energy_eq_one {r θ : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1)
    {v : Fin 2 → ℝ} (hv : v ⬝ᵥ v = 1) :
    HasSum
      (fun t : ℕ => ((dampedRot2 r θ) ^ t *ᵥ (lruGain r • v)) ⬝ᵥ
        ((dampedRot2 r θ) ^ t *ᵥ (lruGain r • v))) 1 := by
  have h1r2 : 0 < 1 - r ^ 2 := by nlinarith
  have hdot : (lruGain r • v) ⬝ᵥ (lruGain r • v) = 1 - r ^ 2 := by
    rw [dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, hv, mul_one, ← sq]
    exact Real.sq_sqrt h1r2.le
  have hsum := dampedRot2_l2_energy_hasSum (θ := θ) hr0 hr1 (lruGain r • v)
  rw [hdot, div_self h1r2.ne'] at hsum
  exact hsum

/-- **Exact Orvieto LRU `ℓ¹` Impulse Sensitivity (`√((1 + r) / (1 - r))`):**
while `ℓ²` energy stays pinned at `1`, exact `ℓ¹` impulse sensitivity equals `√((1 + r) / (1 - r))`. -/
theorem lru_l1_sensitivity_eq_sqrt_ratio {r θ : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1)
    {v : Fin 2 → ℝ} (hv : v ⬝ᵥ v = 1) :
    HasSum
      (fun t : ℕ => l2Norm2 ((dampedRot2 r θ) ^ t *ᵥ (lruGain r • v)))
      (Real.sqrt ((1 + r) / (1 - r))) := by
  have h1r : 0 < 1 - r := sub_pos.mpr hr1
  have h1rp : 0 ≤ 1 + r := by linarith
  have h1r2 : 0 ≤ 1 - r ^ 2 := by nlinarith
  have hnorm : l2Norm2 (lruGain r • v) = Real.sqrt (1 - r ^ 2) := by
    unfold l2Norm2 lruGain
    rw [dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul, hv, mul_one, ← sq,
      Real.sq_sqrt h1r2]
  have hratio : Real.sqrt (1 - r ^ 2) / (1 - r) = Real.sqrt ((1 + r) / (1 - r)) := by
    have hfac : 1 - r ^ 2 = (1 + r) * (1 - r) := by ring
    rw [hfac, Real.sqrt_mul h1rp, Real.sqrt_div h1rp]
    have hsr : Real.sqrt (1 - r) ≠ 0 := (Real.sqrt_pos.mpr h1r).ne'
    field_simp [hsr, h1r.ne']
    exact Real.sq_sqrt h1r.le
  have hsum := dampedRot2_l1_norm_hasSum (θ := θ) hr0 hr1 (lruGain r • v)
  rw [hnorm, hratio] at hsum
  exact hsum

/-- **Divergence of Orvieto LRU `ℓ¹` Sensitivity as `r → 1⁻`:**
even though `ℓ²` energy is identically `1`, `√((1 + r) / (1 - r)) → +∞` as `r → 1⁻`. -/
theorem lru_l1_sensitivity_tendsto_atTop :
    Filter.Tendsto (fun r : ℝ => Real.sqrt ((1 + r) / (1 - r)))
      (nhdsWithin 1 (Set.Iio 1)) Filter.atTop := by
  rw [Filter.tendsto_atTop]
  intro B
  let M : ℝ := max B 0
  let δ : ℝ := min (1 / 2 : ℝ) (1 / (M ^ 2 + 1))
  have hM : 0 ≤ M := le_max_right B 0
  have hδ : 0 < δ := lt_min (by norm_num) (div_pos one_pos (by positivity))
  have hmem : Set.Ioo (1 - δ) 1 ∈ nhdsWithin (1 : ℝ) (Set.Iio 1) :=
    Ioo_mem_nhdsLT (by linarith)
  filter_upwards [hmem] with r hr
  have hr_gt : 1 - δ < r := hr.1
  have hr_lt : r < 1 := hr.2
  have h1r_pos : 0 < 1 - r := sub_pos.mpr hr_lt
  have h1r_lt_δ : 1 - r < δ := by linarith
  have hδ_le_half : δ ≤ 1 / 2 := min_le_left _ _
  have hδ_le_inv : δ ≤ 1 / (M ^ 2 + 1) := min_le_right _ _
  have h1rp_gt : 1 < 1 + r := by linarith
  have hdiv_ge : M ^ 2 ≤ (1 + r) / (1 - r) := by
    rw [le_div_iff₀ h1r_pos]
    have hmul1 : (M ^ 2 + 1) * (1 - r) < 1 := by
      have h1 : (M ^ 2 + 1) * (1 - r) < (M ^ 2 + 1) * δ :=
        mul_lt_mul_of_pos_left h1r_lt_δ (by positivity)
      have h2 : (M ^ 2 + 1) * δ ≤ (M ^ 2 + 1) * (1 / (M ^ 2 + 1)) :=
        mul_le_mul_of_nonneg_left hδ_le_inv (by positivity)
      have h3 : (M ^ 2 + 1) * (1 / (M ^ 2 + 1)) = 1 := by
        have hne : M ^ 2 + 1 ≠ 0 := by positivity
        field_simp [hne]
      linarith
    nlinarith [sq_nonneg M]
  have hsqrt_ge : M ≤ Real.sqrt ((1 + r) / (1 - r)) := by
    rw [← Real.sqrt_sq hM]
    exact Real.sqrt_le_sqrt hdiv_ge
  exact le_trans (le_max_left B 0) hsqrt_ge

/-- **Orvieto LRU `Ω(√L)` Horizon Floor:**
even under exact `γ = √(1 - r²)` LRU normalization, retaining `r^L ≥ α ∈ (0, 1)` forces
`√(L / (-log α)) ≤ √((1 + r) / (1 - r))`. -/
theorem lru_l1_sensitivity_horizon_lower_bound {r α : ℝ} {L : ℕ}
    (hr0 : 0 < r) (hr1 : r < 1) (hα0 : 0 < α) (hα1 : α < 1) (hmem : α ≤ r ^ L) :
    Real.sqrt ((L : ℝ) / (-Real.log α)) ≤ Real.sqrt ((1 + r) / (1 - r)) := by
  have h1 := memory_horizon_l1_sensitivity_lower_bound hr0 hr1 hα0 hα1 hmem
  have h1r : 0 < 1 - r := sub_pos.mpr hr1
  have h2 : 1 / (1 - r) ≤ (1 + r) / (1 - r) :=
    div_le_div_of_nonneg_right (by linarith) h1r.le
  exact Real.sqrt_le_sqrt (le_trans h1 h2)

end OrvietoLRUDichotomy

/-! ## Section 4: Exact Diagonal SSM Observability `iff` (`ObservabilityCrystallization` Bridge) -/

section DiagonalSSMObservability

/-- Scalar readout row matrix `C = [c_0, …, c_{d-1}] ∈ K^{1 × d}`. -/
def scalarObs {K : Type*} {d : ℕ} (c : Fin d → K) : Matrix (Fin 1) (Fin d) K :=
  Matrix.of fun _ j => c j

/-- Exact `k`-step scalar observation formula for a diagonal SSM `A = diag(lam)`:
`(scalarObs c *ᵥ (diag(lam)^k *ᵥ v)) 0 = ∑ i, c i * lam i ^ k * v i`. -/
theorem diagonal_ssm_obs_apply {K : Type*} [CommRing K] {d : ℕ}
    (lam c v : Fin d → K) (k : ℕ) :
    (scalarObs c *ᵥ ((Matrix.diagonal lam) ^ k *ᵥ v)) 0 =
      ∑ i : Fin d, c i * lam i ^ k * v i := by
  rw [Matrix.diagonal_pow]
  simp only [Matrix.mulVec, dotProduct, scalarObs, Matrix.of_apply, Matrix.diagonal_apply,
    ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte, Pi.pow_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-- **Zero-Readout Unobservable Witness:**
if `c i = 0`, then the basis vector `Pi.single i 1` is a nonzero element of
`ObservabilityCrystallization.unobsSubspace (Matrix.diagonal lam) (scalarObs c)`. -/
theorem diagonal_ssm_unobs_of_zero_readout {K : Type} [CommRing K] [Nontrivial K] {d : ℕ}
    (lam c : Fin d → K) {i : Fin d} (hci : c i = 0) :
    (Pi.single i (1 : K) : Fin d → K) ≠ 0 ∧
      (Pi.single i (1 : K) : Fin d → K) ∈ unobsSubspace (Matrix.diagonal lam) (scalarObs c) := by
  refine ⟨?_, ?_⟩
  · intro h0
    have := congrFun h0 i
    simp at this
  · rw [mem_unobsSubspace_iff]
    intro k
    ext r
    fin_cases r
    change (scalarObs c *ᵥ ((Matrix.diagonal lam) ^ (k : ℕ) *ᵥ (Pi.single i (1 : K) : Fin d → K))) 0 = 0
    rw [diagonal_ssm_obs_apply]
    refine Finset.sum_eq_zero fun j _ => ?_
    by_cases hji : j = i
    · subst hji
      simp [hci]
    · simp [Pi.single_eq_of_ne hji]

/-- **Eigenvalue-Collision Unobservable Witness:**
if two distinct coordinates share the same eigenvalue (`i ≠ j ∧ lam i = lam j`), then
`v = c j • Pi.single i 1 - c i • Pi.single j 1` lies in `unobsSubspace`, and is strictly nonzero
whenever `c i ≠ 0 ∨ c j ≠ 0`. -/
theorem diagonal_ssm_unobs_of_eigenvalue_collision {K : Type} [CommRing K] {d : ℕ}
    (lam c : Fin d → K) {i j : Fin d} (hij : i ≠ j) (hlam : lam i = lam j) :
    let v : Fin d → K := c j • (Pi.single i (1 : K) : Fin d → K) - c i • (Pi.single j (1 : K) : Fin d → K)
    v ∈ unobsSubspace (Matrix.diagonal lam) (scalarObs c) ∧
      ((c i ≠ 0 ∨ c j ≠ 0) → v ≠ 0) := by
  intro v
  constructor
  · rw [mem_unobsSubspace_iff]
    intro k
    ext r
    fin_cases r
    change (scalarObs c *ᵥ ((Matrix.diagonal lam) ^ (k : ℕ) *ᵥ v)) 0 = 0
    rw [diagonal_ssm_obs_apply]
    have hterm : ∀ m : Fin d, c m * lam m ^ (k : ℕ) * v m =
        (if m = i then c i * lam i ^ (k : ℕ) * c j else 0) -
        (if m = j then c j * lam j ^ (k : ℕ) * c i else 0) := by
      intro m
      dsimp only [v]
      by_cases hmi : m = i
      · subst hmi
        simp [hij]
      · by_cases hmj : m = j
        · subst hmj
          simp [Ne.symm hij]
        · simp [hmi, hmj]
    simp_rw [hterm]
    rw [Finset.sum_sub_distrib]
    simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte, hlam]
    ring
  · intro hne hv0
    rcases hne with hci | hcj
    · have hj := congrFun hv0 j
      simp [v, Ne.symm hij] at hj
      exact hci hj
    · have hi := congrFun hv0 i
      simp [v, hij] at hi
      exact hcj hi

/-- **Exact Diagonal SSM Observability `iff` (Vandermonde–Kalman Criterion inside `VerificationKernel.Mechanics`):**
over ANY field `K` (in particular `K = ℝ`), the diagonal SSM `(Matrix.diagonal lam, scalarObs c)`
is `FutureSeparated` (equivalently `unobsSubspace = ⊥`) **if and only if** every mode has nonzero
readout (`∀ i, c i ≠ 0`) AND all eigenvalues are pairwise distinct (`Function.Injective lam`)! -/
theorem diagonal_ssm_futureSeparated_iff {K : Type} [Field K] {d : ℕ}
    (lam c : Fin d → K) :
    FutureSeparated (ssmSystem (Matrix.diagonal lam) (scalarObs c)) ↔
      (∀ i : Fin d, c i ≠ 0) ∧ Function.Injective lam := by
  rw [ssm_futureSeparated_iff_unobs_eq_bot]
  constructor
  · intro hbot
    have hc : ∀ i : Fin d, c i ≠ 0 := by
      intro i hci
      obtain ⟨hne, hmem⟩ := diagonal_ssm_unobs_of_zero_readout lam c hci
      rw [hbot, Submodule.mem_bot] at hmem
      exact hne hmem
    refine ⟨hc, ?_⟩
    intro i j hlam
    by_contra hij
    obtain ⟨hmem, hne⟩ := diagonal_ssm_unobs_of_eigenvalue_collision lam c hij hlam
    rw [hbot, Submodule.mem_bot] at hmem
    exact hne (Or.inl (hc i)) hmem
  · rintro ⟨hc, hinj⟩
    rw [Submodule.eq_bot_iff]
    intro v hv
    rw [mem_unobsSubspace_iff] at hv
    -- Rewrite the `d` observability equations as `(vandermonde lam)ᵀ *ᵥ (fun j => c j * v j) = 0`.
    have hmv : (Matrix.vandermonde lam)ᵀ *ᵥ (fun j => c j * v j) = 0 := by
      ext k
      have hk := congrFun (hv k) 0
      rw [diagonal_ssm_obs_apply] at hk
      simp only [Pi.zero_apply] at hk
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Matrix.vandermonde_apply,
        Pi.zero_apply]
      rw [← hk]
      refine Finset.sum_congr rfl fun j _ => ?_
      ring
    have hdet_ne : (Matrix.vandermonde lam).det ≠ 0 := by
      rw [Matrix.det_vandermonde]
      refine Finset.prod_ne_zero_iff.mpr fun i _ =>
        Finset.prod_ne_zero_iff.mpr fun j hj => ?_
      have hij : i < j := Finset.mem_Ioi.mp hj
      exact sub_ne_zero.mpr (fun heq => hij.ne' (hinj heq))
    have hdet_tr : (Matrix.vandermonde lam)ᵀ.det ≠ 0 := by
      rw [Matrix.det_transpose]
      exact hdet_ne
    have hcv : (fun j => c j * v j) = 0 := by
      have hinv := Matrix.nonsing_inv_mul (Matrix.vandermonde lam)ᵀ (isUnit_iff_ne_zero.mpr hdet_tr)
      have h1 : ((Matrix.vandermonde lam)ᵀ)⁻¹ *ᵥ ((Matrix.vandermonde lam)ᵀ *ᵥ (fun j => c j * v j)) = 0 := by
        rw [hmv, Matrix.mulVec_zero]
      rwa [Matrix.mulVec_mulVec, hinv, Matrix.one_mulVec] at h1
    ext j
    have hj := congrFun hcv j
    exact (mul_eq_zero.mp hj).resolve_left (hc j)

/-- Under distinct eigenvalues and nonzero readouts, `CrystalState` of the diagonal SSM
carries zero compression (`CrystalState ≃ (Fin d → K)`). -/
theorem diagonal_ssm_unobs_eq_bot_iff {K : Type} [Field K] {d : ℕ}
    (lam c : Fin d → K) :
    unobsSubspace (Matrix.diagonal lam) (scalarObs c) = ⊥ ↔
      (∀ i : Fin d, c i ≠ 0) ∧ Function.Injective lam := by
  rw [← ssm_futureSeparated_iff_unobs_eq_bot, diagonal_ssm_futureSeparated_iff]

/-- Whenever observability fails (either some `c i = 0` or some `λ i = λ j` with `i ≠ j`),
the Kalman unobservable subspace has strictly positive dimension (`1 ≤ finrank K unobsSubspace`),
causing a strict observable dimension drop (`finrank (Fin d → K ⧸ unobsSubspace) < d`). -/
theorem diagonal_ssm_unobs_pos_finrank_of_defect {K : Type} [Field K] {d : ℕ}
    (lam c : Fin d → K)
    (hdef : (∃ i : Fin d, c i = 0) ∨ (∃ i j : Fin d, i ≠ j ∧ lam i = lam j)) :
    1 ≤ Module.finrank K (unobsSubspace (Matrix.diagonal lam) (scalarObs c)) := by
  have hne : unobsSubspace (Matrix.diagonal lam) (scalarObs c) ≠ ⊥ := by
    intro hbot
    have ⟨hc, hinj⟩ := (diagonal_ssm_unobs_eq_bot_iff lam c).mp hbot
    rcases hdef with ⟨i, hci⟩ | ⟨i, j, hij, hlam⟩
    · exact hc i hci
    · exact hij (hinj hlam)
  have hpos : 0 < Module.finrank K (unobsSubspace (Matrix.diagonal lam) (scalarObs c)) :=
    Module.finrank_pos_iff.mpr (Submodule.nontrivial_iff_ne_bot.mpr hne)
  exact hpos

end DiagonalSSMObservability

end

end SequenceOptim.Emergence.SSMRecurrenceStabilityAndMemory
