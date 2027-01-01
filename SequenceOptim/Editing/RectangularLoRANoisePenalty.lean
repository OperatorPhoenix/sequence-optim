import Mathlib
import SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
import SequenceOptim.Foundations.LoRANuclearNormAndOrbit
import SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
import SequenceOptim.Training.NeuralNoetherConservation
import AlgebraicInference.Foundations.UnitSumGates
import AlgebraicInference.Foundations.ParityCollapseAndMatrix
import AlgebraicInference.Foundations.GaugeOptimality
import SequenceOptim.Foundations.NonBilinearityObstruction

/-!
# Rectangular Aspect-Ratio LoRA Nuclear-Norm Overhead & Weight-Decay Interpolation

Machine-checked, `0 sorry` formalization of the exact quantitative Frobenius / nuclear-norm
overhead paid by rectangular factorizations (`m × r` times `r × n`) at isotropic-noise
equilibrium (`n • Bᵀ B = m • A Aᵀ`), together with the exact `(λ, η, σ², m, n)` weight-decay
interpolation law and rank-1 `SwiGLUEvenBilinear.gaugeEditCost` specialization.

## Prior-Art Attribution (`#344`, `#361`)

- **Rectangular isotropic-noise equilibrium (`n Bᵀ B = m A Aᵀ`):** Explicitly credits
  Ziyin, Wang, Li, & Wu (NeurIPS 2024, *Parameter Symmetry and Noise Equilibrium of SGD*,
  `arXiv:2402.07193`, Theorem 4.1) for the dimensional noise equilibrium of factorized layers,
  and Srebro (2004) / Wang & Zhang (`PRISM`, `arXiv:2606.00944`) for the balanced-Gram
  variational nuclear-norm floor (`LoRAGaugeOptimality`).
- **ATLAS Lean 4 `GENUINELY_NOVEL` Quantitative Corollary:**
  1. Exact aspect-ratio rescaling `s = (√(√κ))⁻¹` mapping any ratio-`κ` equilibrium
     `Bᵀ B = κ • (A Aᵀ)` onto `LoRAGaugeOptimality`'s globally optimal balanced-Gram manifold
     while preserving `B * A`, yielding the closed-form nuclear-norm excess
     `loraCost B A - 2 ‖ΔW‖_* = ((√m - √n)² / √(m n)) ‖ΔW‖_*` (`> 0 ↔ m ≠ n`, exact **`+25%`**
     relative overhead on every `4 : 1` Transformer FFN `m = 4 n`!).
  2. Exact finite-step stationary balance ratio
     `κ_stat(λ, η, σ², m, n) = (2 λ - η λ² + η σ² m) / (2 λ - η λ² + η σ² n)` under simultaneous
     weight decay `λ` and isotropic noise `σ²`, proving strict monotonic penalty reduction in `λ`
     across `(0, 1 / η]` and exact limits `κ_stat → m / n` (`λ → 0⁺`) and `κ_stat → 1` (`σ² → 0⁺`).
  3. Direct rank-1 instantiation onto `SwiGLUEvenBilinear.gaugeEditCost`.

Extent: pure `NO DATA` / `law` (arbitrary matrix dimensions `m, r, n`, arbitrary real normed
spaces `U, D`, symbolic parameters `κ, λ, η, σ²`; zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Editing.RectangularLoRANoisePenalty

open scoped BigOperators Matrix
open Finset Filter Topology
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
open SequenceOptim.Training.NeuralNoetherConservation
open AlgebraicInference.Foundations.UnitSumGates
open AlgebraicInference.Foundations.ParityCollapseAndMatrix
open AlgebraicInference.Foundations.GaugeOptimality
open SequenceOptim.Foundations.NonBilinearityObstruction

noncomputable section

/-! ## Section 1: Universal Aspect-Ratio Overhead Function & Ratio-`κ` Gauge Rescaling -/

section RatioRescaling

/-- Relative Frobenius / nuclear-norm overhead at Gram-balance ratio `κ > 0`:
`aspectOverhead κ = (√κ - 1)² / (2 √κ) = (κ + 1) / (2 √κ) - 1`. -/
def aspectOverhead (κ : ℝ) : ℝ :=
  (Real.sqrt κ - 1) ^ 2 / (2 * Real.sqrt κ)

theorem aspectOverhead_nonneg (κ : ℝ) : 0 ≤ aspectOverhead κ := by
  unfold aspectOverhead
  exact div_nonneg (sq_nonneg _) (mul_nonneg (by norm_num) (Real.sqrt_nonneg κ))

theorem aspectOverhead_eq_half_sum_sub_one {κ : ℝ} (hκ : 0 < κ) :
    aspectOverhead κ = (κ + 1) / (2 * Real.sqrt κ) - 1 := by
  unfold aspectOverhead
  have hsq : Real.sqrt κ ^ 2 = κ := Real.sq_sqrt hκ.le
  have hne : Real.sqrt κ ≠ 0 := (Real.sqrt_pos.mpr hκ).ne'
  field_simp [hne]
  nlinarith [hsq]

/-- Exact zero characterization: `aspectOverhead κ = 0 ↔ κ = 1` (for `κ > 0`). -/
theorem aspectOverhead_eq_zero_iff {κ : ℝ} (hκ : 0 < κ) :
    aspectOverhead κ = 0 ↔ κ = 1 := by
  unfold aspectOverhead
  have hden : 2 * Real.sqrt κ ≠ 0 := by positivity
  rw [div_eq_zero_iff]
  constructor
  · intro h
    have hsq0 : Real.sqrt κ - 1 = 0 := sq_eq_zero_iff.mp (h.resolve_right hden)
    have hs1 : Real.sqrt κ = 1 := sub_eq_zero.mp hsq0
    have := congrArg (fun x => x ^ 2) hs1
    rwa [Real.sq_sqrt hκ.le, one_pow] at this
  · rintro rfl
    left
    simp

theorem aspectOverhead_pos_iff {κ : ℝ} (hκ : 0 < κ) :
    0 < aspectOverhead κ ↔ κ ≠ 1 := by
  constructor
  · intro hpos h1
    exact hpos.ne' ((aspectOverhead_eq_zero_iff hκ).mpr h1)
  · intro hne
    exact lt_of_le_of_ne (aspectOverhead_nonneg κ)
      (Ne.symm (mt (aspectOverhead_eq_zero_iff hκ).mp hne))

/-- Transpose symmetry: `aspectOverhead (κ⁻¹) = aspectOverhead κ` (same penalty for `m : n`
and `n : m` projections). -/
theorem aspectOverhead_inv {κ : ℝ} (hκ : 0 < κ) :
    aspectOverhead κ⁻¹ = aspectOverhead κ := by
  unfold aspectOverhead
  have hne : Real.sqrt κ ≠ 0 := (Real.sqrt_pos.mpr hκ).ne'
  rw [Real.sqrt_inv]
  field_simp [hne]
  ring

/-- Exact closed-form evaluation at ratio `m / n`:
`aspectOverhead (m / n) = (√m - √n)² / (2 √(m * n))`. -/
theorem aspectOverhead_div {m n : ℝ} (hm : 0 < m) (hn : 0 < n) :
    aspectOverhead (m / n) = (Real.sqrt m - Real.sqrt n) ^ 2 / (2 * Real.sqrt (m * n)) := by
  unfold aspectOverhead
  rw [Real.sqrt_div hm.le, Real.sqrt_mul hm.le]
  have hsm : Real.sqrt m ≠ 0 := (Real.sqrt_pos.mpr hm).ne'
  have hsn : Real.sqrt n ≠ 0 := (Real.sqrt_pos.mpr hn).ne'
  field_simp [hsm, hsn]

/-- **Exact `4 : 1` Transformer FFN Penalty (`+25%`):**
at `κ = 4` (or `κ = 1 / 4`), `aspectOverhead 4 = 1 / 4`. -/
theorem aspectOverhead_four : aspectOverhead 4 = 1 / 4 := by
  unfold aspectOverhead
  have h4 : Real.sqrt 4 = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  rw [h4]
  norm_num

/-- Strict monotonicity above 1: `1 ≤ κ₁ < κ₂ → aspectOverhead κ₁ < aspectOverhead κ₂`. -/
theorem aspectOverhead_strictMono_ge_one {κ₁ κ₂ : ℝ} (h1 : 1 ≤ κ₁) (hlt : κ₁ < κ₂) :
    aspectOverhead κ₁ < aspectOverhead κ₂ := by
  have hκ1 : 0 < κ₁ := by linarith
  have hκ2 : 0 < κ₂ := lt_trans hκ1 hlt
  set s₁ := Real.sqrt κ₁
  set s₂ := Real.sqrt κ₂
  have hs1_ge : 1 ≤ s₁ := by
    rw [← Real.sqrt_one]
    exact Real.sqrt_le_sqrt h1
  have hs_lt : s₁ < s₂ := Real.sqrt_lt_sqrt hκ1.le hlt
  have hs1_pos : 0 < s₁ := by linarith
  have hs2_pos : 0 < s₂ := lt_trans hs1_pos hs_lt
  unfold aspectOverhead
  show (s₁ - 1) ^ 2 / (2 * s₁) < (s₂ - 1) ^ 2 / (2 * s₂)
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  have hdiff : (s₂ - 1) ^ 2 * (2 * s₁) - (s₁ - 1) ^ 2 * (2 * s₂) =
      2 * (s₂ - s₁) * (s₁ * s₂ - 1) := by ring
  have hprod : 1 < s₁ * s₂ := by nlinarith
  nlinarith [sub_pos.mpr hs_lt]

/-- Strict anti-monotonicity below 1: `0 < κ₁ < κ₂ ≤ 1 → aspectOverhead κ₂ < aspectOverhead κ₁`. -/
theorem aspectOverhead_strictAnti_le_one {κ₁ κ₂ : ℝ} (hκ1 : 0 < κ₁) (hlt : κ₁ < κ₂) (h2 : κ₂ ≤ 1) :
    aspectOverhead κ₂ < aspectOverhead κ₁ := by
  have hκ2 : 0 < κ₂ := lt_trans hκ1 hlt
  rw [← aspectOverhead_inv hκ1, ← aspectOverhead_inv hκ2]
  have hge1 : 1 ≤ κ₂⁻¹ := one_le_inv₀ hκ2 |>.mpr h2
  have hinv_lt : κ₂⁻¹ < κ₁⁻¹ := inv_strictAnti₀ hκ1 hlt
  exact aspectOverhead_strictMono_ge_one hge1 hinv_lt

theorem frobSq_smul {p q : ℕ} (s : ℝ) (M : Matrix (Fin p) (Fin q) ℝ) :
    frobSq (s • M) = s ^ 2 * frobSq M := by
  unfold frobSq
  simp only [Matrix.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]

/-- **Universal Ratio-`κ` Gauge Rescaling & Exact Frobenius Excess Theorem:**
for ANY `κ > 0` and ANY factorization `(B, A)` satisfying `Bᵀ * B = κ • (A * Aᵀ)`,
rescaling by `s = (√(√κ))⁻¹` produces an exact functionally identical (`(s • B)(s⁻¹ • A) = B * A`)
and balanced (`(s • B)ᵀ(s • B) = (s⁻¹ • A)(s⁻¹ • A)ᵀ`) factorization whose global-minimum cost
`C_opt = loraCost (s • B) (s⁻¹ • A)` satisfies:
1. `loraCost B A = ((κ + 1) / (2 √κ)) * C_opt`,
2. `loraCost B A - C_opt = aspectOverhead κ * C_opt`,
3. `gramImbalance B A = (κ - 1) • (A * Aᵀ)` (wired to `NeuralNoetherConservation.gramImbalance`). -/
theorem ratio_equilibrium_rescale_and_excess {m r n : ℕ} {κ : ℝ} (hκ : 0 < κ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (heq : Bᵀ * B = κ • (A * Aᵀ)) :
    let s := (Real.sqrt (Real.sqrt κ))⁻¹
    (s • B) * (s⁻¹ • A) = B * A ∧
      (s • B)ᵀ * (s • B) = (s⁻¹ • A) * (s⁻¹ • A)ᵀ ∧
      loraCost B A = ((κ + 1) / (2 * Real.sqrt κ)) * loraCost (s • B) (s⁻¹ • A) ∧
      loraCost B A - loraCost (s • B) (s⁻¹ • A) =
        aspectOverhead κ * loraCost (s • B) (s⁻¹ • A) ∧
      gramImbalance B A = (κ - 1) • (A * Aᵀ) := by
  intro s
  have hsk_pos : 0 < Real.sqrt κ := Real.sqrt_pos.mpr hκ
  have hssk_pos : 0 < Real.sqrt (Real.sqrt κ) := Real.sqrt_pos.mpr hsk_pos
  have hs_ne : s ≠ 0 := inv_ne_zero hssk_pos.ne'
  have hs2 : s ^ 2 = (Real.sqrt κ)⁻¹ := by
    dsimp only [s]
    rw [inv_pow, Real.sq_sqrt hsk_pos.le]
  have hsinv2 : (s⁻¹) ^ 2 = Real.sqrt κ := by
    dsimp only [s]
    rw [inv_inv, Real.sq_sqrt hsk_pos.le]
  have hprod : (s • B) * (s⁻¹ • A) = B * A := by
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hs_ne, one_smul]
  have hbal : (s • B)ᵀ * (s • B) = (s⁻¹ • A) * (s⁻¹ • A)ᵀ := by
    rw [Matrix.transpose_smul, Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul,
      Matrix.smul_mul, Matrix.mul_smul, smul_smul, smul_smul, ← sq, ← sq, hs2, hsinv2,
      heq, smul_smul]
    congr 1
    have hsq : Real.sqrt κ ^ 2 = κ := Real.sq_sqrt hκ.le
    field_simp [hsk_pos.ne']
    exact hsq.symm
  have hfB : frobSq B = κ * frobSq A := by
    rw [frobSq_eq_trace_transpose_mul B, frobSq_eq_trace_mul_transpose A, heq,
      Matrix.trace_smul, smul_eq_mul]
  have hcost_orig : loraCost B A = (κ + 1) * frobSq A := by
    unfold loraCost
    rw [hfB]
    ring
  have hcost_bal : loraCost (s • B) (s⁻¹ • A) = (2 * Real.sqrt κ) * frobSq A := by
    unfold loraCost
    rw [frobSq_smul, frobSq_smul, hs2, hsinv2, hfB]
    have hsq : Real.sqrt κ ^ 2 = κ := Real.sq_sqrt hκ.le
    have hmul : (Real.sqrt κ)⁻¹ * (κ * frobSq A) = Real.sqrt κ * frobSq A := by
      field_simp [hsk_pos.ne']
      rw [hsq]
    rw [hmul]
    ring
  have hratio : loraCost B A = ((κ + 1) / (2 * Real.sqrt κ)) * loraCost (s • B) (s⁻¹ • A) := by
    rw [hcost_orig, hcost_bal]
    field_simp [hsk_pos.ne']
  have hexcess : loraCost B A - loraCost (s • B) (s⁻¹ • A) =
      aspectOverhead κ * loraCost (s • B) (s⁻¹ • A) := by
    rw [hratio, aspectOverhead_eq_half_sum_sub_one hκ]
    ring
  have himb : gramImbalance B A = (κ - 1) • (A * Aᵀ) := by
    unfold gramImbalance
    rw [heq, sub_smul, one_smul]
  exact ⟨hprod, hbal, hratio, hexcess, himb⟩

/-- Every ratio-`κ` equilibrium (`Bᵀ B = κ • (A Aᵀ)`) is rescaled onto the global minimum
of `loraCost` across the entire `GL(r)` orbit (`LoRAGaugeOptimality.balanced_gram_global_min`). -/
theorem ratio_equilibrium_rescaled_is_global_min {m r n : ℕ} {κ : ℝ} (hκ : 0 < κ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (heq : Bᵀ * B = κ • (A * Aᵀ)) :
    let s := (Real.sqrt (Real.sqrt κ))⁻¹
    ∀ G : (Matrix (Fin r) (Fin r) ℝ)ˣ,
      loraCost (s • B) (s⁻¹ • A) ≤ loraCost ((s • B) * G.val) (G.inv * (s⁻¹ • A)) := by
  intro s G
  have hbal := (ratio_equilibrium_rescale_and_excess hκ B A heq).2.1
  exact balanced_gram_global_min (s • B) (s⁻¹ • A) hbal G

/-! ### Rectangular Isotropic-Noise Equilibrium (`n • Bᵀ B = m • A Aᵀ`) -/

/-- **Exact Closed-Form Rectangular Nuclear-Norm Overhead (SVD Attainment Form):**
for ANY rectangular dimensions `m, n > 0`, semi-orthogonal `U, V`, and singular values `σ ≥ 0`,
scaling the balanced SVD factorization (`LoRAGaugeOptimality.lora_nuclear_norm_attained`) to the
rectangular isotropic-noise equilibrium `n • (Bᵀ B) = m • (A Aᵀ)` preserves `B * A = U diag(σ) Vᵀ`
and pays the EXACT Frobenius / nuclear-norm overhead
`loraCost B A - 2 (∑ σ_i) = ((√m - √n)² / √(m n)) * (∑ σ_i)`! -/
theorem rectangular_equilibrium_exact_nuclear_excess {m r n : ℕ} (hm : 0 < m) (hn : 0 < n)
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1)
    (σ : Fin r → ℝ) (hσ : ∀ i, 0 ≤ σ i) :
    let s := Real.sqrt (Real.sqrt ((m : ℝ) / (n : ℝ)))
    let B := s • (U * Matrix.diagonal (fun i => Real.sqrt (σ i)))
    let A := s⁻¹ • (Matrix.diagonal (fun i => Real.sqrt (σ i)) * Vᵀ)
    B * A = U * Matrix.diagonal σ * Vᵀ ∧
      (n : ℝ) • (Bᵀ * B) = (m : ℝ) • (A * Aᵀ) ∧
      loraCost B A - 2 * (∑ i : Fin r, σ i) =
        ((Real.sqrt (m : ℝ) - Real.sqrt (n : ℝ)) ^ 2 / Real.sqrt ((m : ℝ) * (n : ℝ))) *
          (∑ i : Fin r, σ i) := by
  intro s B A
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hn_pos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hκ_pos : 0 < (m : ℝ) / (n : ℝ) := div_pos hm_pos hn_pos
  have hsk_pos : 0 < Real.sqrt ((m : ℝ) / (n : ℝ)) := Real.sqrt_pos.mpr hκ_pos
  have hs_pos : 0 < s := Real.sqrt_pos.mpr hsk_pos
  have hs2 : s ^ 2 = Real.sqrt ((m : ℝ) / (n : ℝ)) := Real.sq_sqrt hsk_pos.le
  have hsinv2 : (s⁻¹) ^ 2 = (Real.sqrt ((m : ℝ) / (n : ℝ)))⁻¹ := by
    rw [inv_pow, hs2]
  obtain ⟨hprod0, hBtB0, hAAt0, hcost0⟩ := lora_nuclear_norm_attained U V hU hV σ hσ
  set B0 := U * Matrix.diagonal (fun i => Real.sqrt (σ i))
  set A0 := Matrix.diagonal (fun i => Real.sqrt (σ i)) * Vᵀ
  have hprod : B * A = U * Matrix.diagonal σ * Vᵀ := by
    dsimp only [B, A]
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hs_pos.ne', one_smul]
    exact hprod0
  have hBtB : Bᵀ * B = Real.sqrt ((m : ℝ) / (n : ℝ)) • Matrix.diagonal σ := by
    dsimp only [B]
    rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, ← sq, hs2]
    exact congrArg (Real.sqrt ((m : ℝ) / (n : ℝ)) • ·) hBtB0
  have hAAt : A * Aᵀ = (Real.sqrt ((m : ℝ) / (n : ℝ)))⁻¹ • Matrix.diagonal σ := by
    dsimp only [A]
    rw [Matrix.transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, ← sq, hsinv2]
    exact congrArg ((Real.sqrt ((m : ℝ) / (n : ℝ)))⁻¹ • ·) hAAt0
  have hrect : (n : ℝ) • (Bᵀ * B) = (m : ℝ) • (A * Aᵀ) := by
    rw [hBtB, hAAt, smul_smul, smul_smul]
    congr 1
    have hsq : Real.sqrt ((m : ℝ) / (n : ℝ)) ^ 2 = (m : ℝ) / (n : ℝ) := Real.sq_sqrt hκ_pos.le
    field_simp [hsk_pos.ne', hn_pos.ne']
    rw [hsq]
    field_simp [hn_pos.ne']
  have heq_ratio : Bᵀ * B = ((m : ℝ) / (n : ℝ)) • (A * Aᵀ) := by
    have h1 := congrArg ((n : ℝ)⁻¹ • ·) hrect
    simp only [smul_smul, inv_mul_cancel₀ hn_pos.ne', one_smul] at h1
    rw [h1, div_eq_inv_mul]
  have hres := ratio_equilibrium_rescale_and_excess hκ_pos B A heq_ratio
  have hBbal : (s⁻¹ • B) = B0 := by
    dsimp only [B]
    rw [smul_smul, inv_mul_cancel₀ hs_pos.ne', one_smul]
  have hAbal : ((s⁻¹)⁻¹ • A) = A0 := by
    dsimp only [A]
    rw [inv_inv, smul_smul, mul_inv_cancel₀ hs_pos.ne', one_smul]
  have hex := hres.2.2.2.1
  change loraCost B A - loraCost (s⁻¹ • B) ((s⁻¹)⁻¹ • A) =
    aspectOverhead ((m : ℝ) / (n : ℝ)) * loraCost (s⁻¹ • B) ((s⁻¹)⁻¹ • A) at hex
  rw [hBbal, hAbal, hcost0.2, aspectOverhead_div hm_pos hn_pos] at hex
  refine ⟨hprod, hrect, ?_⟩
  rw [hex]
  have hden : Real.sqrt ((m : ℝ) * (n : ℝ)) ≠ 0 := (Real.sqrt_pos.mpr (mul_pos hm_pos hn_pos)).ne'
  field_simp [hden]

/-- **Exact `4 : 1` FFN Penalty (`+25%` Relative Overhead):**
for any `4 : 1` rectangular FFN layer (`m = 4 n`) at isotropic-noise equilibrium
`n • (Bᵀ B) = m • (A Aᵀ)`, the Frobenius factor cost is identically `5 / 4` times the optimal
balanced nuclear-norm cost (`+25%` relative excess, `+0.5 ‖ΔW‖_*`!). -/
theorem ffn_4to1_exact_quarter_overhead {m r n : ℕ} (hn : 0 < n) (h4 : (m : ℝ) = 4 * (n : ℝ))
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (heq : (n : ℝ) • (Bᵀ * B) = (m : ℝ) • (A * Aᵀ)) :
    let s := (Real.sqrt 2)⁻¹
    (s • B) * (s⁻¹ • A) = B * A ∧
      (s • B)ᵀ * (s • B) = (s⁻¹ • A) * (s⁻¹ • A)ᵀ ∧
      loraCost B A = (5 / 4 : ℝ) * loraCost (s • B) (s⁻¹ • A) ∧
      loraCost B A - loraCost (s • B) (s⁻¹ • A) = (1 / 4 : ℝ) * loraCost (s • B) (s⁻¹ • A) := by
  intro s
  have hn_pos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have heq4 : Bᵀ * B = (4 : ℝ) • (A * Aᵀ) := by
    have h1 := congrArg ((n : ℝ)⁻¹ • ·) heq
    simp only [smul_smul, inv_mul_cancel₀ hn_pos.ne', one_smul] at h1
    rw [h1, h4]
    congr 1
    field_simp [hn_pos.ne']
  have hsqrt4 : Real.sqrt 4 = 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hres := ratio_equilibrium_rescale_and_excess (by norm_num : (0 : ℝ) < 4) B A heq4
  dsimp only at hres
  rw [hsqrt4, aspectOverhead_four] at hres
  have h54 : ((4 : ℝ) + 1) / (2 * 2) = 5 / 4 := by norm_num
  rw [h54] at hres
  exact ⟨hres.1, hres.2.1, hres.2.2.1, hres.2.2.2.1⟩

/-- **Strict Positivity `iff` Rectangular (`m ≠ n`):**
at rectangular isotropic-noise equilibrium `n • (Bᵀ B) = m • (A Aᵀ)` with `A ≠ 0`,
`loraCost B A` strictly exceeds the balanced minimum **if and only if** `m ≠ n`. -/
theorem rectangular_excess_pos_iff_ne {m r n : ℕ} (hm : 0 < m) (hn : 0 < n)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hA : A ≠ 0) (heq : (n : ℝ) • (Bᵀ * B) = (m : ℝ) • (A * Aᵀ)) :
    let s := (Real.sqrt (Real.sqrt ((m : ℝ) / (n : ℝ))))⁻¹
    loraCost (s • B) (s⁻¹ • A) < loraCost B A ↔ m ≠ n := by
  intro s
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hn_pos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hκ_pos : 0 < (m : ℝ) / (n : ℝ) := div_pos hm_pos hn_pos
  have heq_ratio : Bᵀ * B = ((m : ℝ) / (n : ℝ)) • (A * Aᵀ) := by
    have h1 := congrArg ((n : ℝ)⁻¹ • ·) heq
    simp only [smul_smul, inv_mul_cancel₀ hn_pos.ne', one_smul] at h1
    rw [h1, div_eq_inv_mul]
  have hres := ratio_equilibrium_rescale_and_excess hκ_pos B A heq_ratio
  have hex : loraCost B A - loraCost (s • B) (s⁻¹ • A) =
      aspectOverhead ((m : ℝ) / (n : ℝ)) * loraCost (s • B) (s⁻¹ • A) := hres.2.2.2.1
  have hcost_pos : 0 < loraCost (s • B) (s⁻¹ • A) := by
    unfold loraCost
    have hs_pos : 0 < s⁻¹ := by
      dsimp only [s]
      rw [inv_inv]
      exact Real.sqrt_pos.mpr (Real.sqrt_pos.mpr hκ_pos)
    have hA_pos : 0 < frobSq (s⁻¹ • A) := by
      rw [frobSq_smul]
      exact mul_pos (pow_pos hs_pos 2) (frobSq_pos_of_ne_zero hA)
    linarith [frobSq_nonneg (s • B)]
  rw [← sub_pos, hex, mul_pos_iff_of_pos_right hcost_pos, aspectOverhead_pos_iff hκ_pos]
  constructor
  · intro hne hmn
    subst hmn
    exact hne (div_self hm_pos.ne')
  · intro hmn hdiv
    have hcast : (m : ℝ) = (n : ℝ) := (div_eq_one_iff_eq hn_pos.ne').mp hdiv
    exact hmn (Nat.cast_injective hcast)

end RatioRescaling

/-! ## Section 2: General `(λ, η, σ², m, n)` Stationary Ratio & Weight-Decay Mitigation -/

section WeightDecayInterpolation

/-- Exact stationary Gram-balance ratio under simultaneous weight decay `λ`, step size `η`,
and isotropic entrywise gradient noise variance `σ²` on an `m × n` factorized layer:
`κ_stat(λ, η, σ², m, n) = (2 λ - η λ² + η σ² m) / (2 λ - η λ² + η σ² n)`. -/
def stationaryRatio (lam eta sigmaSq m n : ℝ) : ℝ :=
  (2 * lam - eta * lam ^ 2 + eta * sigmaSq * m) /
    (2 * lam - eta * lam ^ 2 + eta * sigmaSq * n)

/-- **Exact Expected Gram-Imbalance Fixed-Point `iff`:**
under weight decay `λ`, step size `η > 0`, and isotropic entrywise noise variance `σ²`,
the expected Gram-imbalance update
`(1 - η λ)² • gramImbalance B A + η² σ² • (m • (A Aᵀ) - n • (Bᵀ B))`
is stationary (`= gramImbalance B A`) **if and only if**
`(2 λ - η λ² + η σ² n) • (Bᵀ B) = (2 λ - η λ² + η σ² m) • (A Aᵀ)`! -/
theorem stationary_imbalance_drift_zero_iff {m r n : ℕ}
    {lam eta sigmaSq : ℝ} (heta : 0 < eta)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    (1 - eta * lam) ^ 2 • gramImbalance B A +
        (eta ^ 2 * sigmaSq) • ((m : ℝ) • (A * Aᵀ) - (n : ℝ) • (Bᵀ * B)) =
      gramImbalance B A ↔
    (2 * lam - eta * lam ^ 2 + eta * sigmaSq * (n : ℝ)) • (Bᵀ * B) =
      (2 * lam - eta * lam ^ 2 + eta * sigmaSq * (m : ℝ)) • (A * Aᵀ) := by
  unfold gramImbalance
  constructor
  · intro h
    ext i j
    have hij := congrFun (congrFun h i) j
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul] at hij ⊢
    have hfac : eta * ((2 * lam - eta * lam ^ 2 + eta * sigmaSq * (n : ℝ)) * (Bᵀ * B) i j -
        (2 * lam - eta * lam ^ 2 + eta * sigmaSq * (m : ℝ)) * (A * Aᵀ) i j) = 0 := by linarith
    have h0 := (mul_eq_zero.mp hfac).resolve_left heta.ne'
    linarith
  · intro h
    ext i j
    have hij := congrFun (congrFun h i) j
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul] at hij ⊢
    nlinarith [heta]

/-- On square layers (`m = n`), `stationaryRatio` is identically `1` (zero aspect-ratio skew). -/
theorem stationaryRatio_square {lam eta sigmaSq m : ℝ}
    (hden : 2 * lam - eta * lam ^ 2 + eta * sigmaSq * m ≠ 0) :
    stationaryRatio lam eta sigmaSq m m = 1 := by
  unfold stationaryRatio
  exact div_self hden

/-- Positivity of the effective decay factor `c(λ, η) = 2 λ - η λ² = λ (2 - η λ)` on `(0, 2 / η)`. -/
private theorem decay_coeff_pos {lam eta : ℝ} (hlam : 0 < lam) (hstab : lam < 2 / eta)
    (heta : 0 < eta) : 0 < 2 * lam - eta * lam ^ 2 := by
  have h1 : eta * lam < 2 := (lt_div_iff₀' heta).mp hstab
  nlinarith

/-- **Strict Interpolation Between `1` and `m / n`:**
for any `0 < λ < 2 / η`, `η > 0`, `σ² > 0`, and `m, n > 0`:
- if `n < m`, then `1 < stationaryRatio < m / n`;
- if `m < n`, then `m / n < stationaryRatio < 1`. -/
theorem stationaryRatio_strict_between_one_and_aspect {lam eta sigmaSq m n : ℝ}
    (heta : 0 < eta) (hsig : 0 < sigmaSq) (hn : 0 < n)
    (hlam : 0 < lam) (hstab : lam < 2 / eta) :
    (n < m → 1 < stationaryRatio lam eta sigmaSq m n ∧ stationaryRatio lam eta sigmaSq m n < m / n) ∧
    (m < n → m / n < stationaryRatio lam eta sigmaSq m n ∧ stationaryRatio lam eta sigmaSq m n < 1) := by
  have hc : 0 < 2 * lam - eta * lam ^ 2 := decay_coeff_pos hlam hstab heta
  set c := 2 * lam - eta * lam ^ 2
  have hes : 0 < eta * sigmaSq := mul_pos heta hsig
  have hden : 0 < c + eta * sigmaSq * n := by positivity
  unfold stationaryRatio
  constructor
  · intro hnm
    refine ⟨(one_lt_div hden).mpr (by nlinarith), (div_lt_div_iff₀ hden hn).mpr (by nlinarith)⟩
  · intro hmn
    refine ⟨(div_lt_div_iff₀ hn hden).mpr (by nlinarith), (div_lt_one hden).mpr (by nlinarith)⟩

/-- **Monotonic Weight-Decay Mitigation Theorem (`weight_decay_strictly_reduces_penalty`):**
on the stable regime `0 < λ₁ < λ₂ ≤ 1 / η` (where `2 λ - η λ²` increases strictly with `λ`),
stronger weight decay strictly pulls `κ_stat` closer to `1` and **strictly reduces** the
rectangular Frobenius / nuclear-norm penalty `aspectOverhead (κ_stat)` for EVERY non-square
layer `m ≠ n` (and both remain strictly below the zero-weight-decay penalty `aspectOverhead (m / n)`)! -/
theorem weight_decay_strictly_reduces_penalty {lam1 lam2 eta sigmaSq m n : ℝ}
    (heta : 0 < eta) (hsig : 0 < sigmaSq) (hm : 0 < m) (hn : 0 < n) (hmn : m ≠ n)
    (hlam1 : 0 < lam1) (hlt : lam1 < lam2) (hstab : lam2 ≤ 1 / eta) :
    aspectOverhead (stationaryRatio lam2 eta sigmaSq m n) <
        aspectOverhead (stationaryRatio lam1 eta sigmaSq m n) ∧
      aspectOverhead (stationaryRatio lam1 eta sigmaSq m n) <
        aspectOverhead (m / n) := by
  have hlam2 : 0 < lam2 := lt_trans hlam1 hlt
  have hstab1 : lam1 < 2 / eta := by
    have : 1 / eta < 2 / eta := div_lt_div_of_pos_right (by norm_num) heta
    linarith
  have hstab2 : lam2 < 2 / eta := by
    have : 1 / eta < 2 / eta := div_lt_div_of_pos_right (by norm_num) heta
    linarith
  set c₁ := 2 * lam1 - eta * lam1 ^ 2
  set c₂ := 2 * lam2 - eta * lam2 ^ 2
  have hc1 : 0 < c₁ := decay_coeff_pos hlam1 hstab1 heta
  have hc2 : 0 < c₂ := decay_coeff_pos hlam2 hstab2 heta
  have hc_lt : c₁ < c₂ := by
    have hsum : eta * (lam1 + lam2) < 2 := by
      have h2 : eta * lam2 ≤ 1 := (le_div_iff₀' heta).mp hstab
      have h1 : eta * lam1 < eta * lam2 := mul_lt_mul_of_pos_left hlt heta
      linarith
    have hdiff : c₂ - c₁ = (lam2 - lam1) * (2 - eta * (lam1 + lam2)) := by
      dsimp only [c₁, c₂]; ring
    nlinarith [sub_pos.mpr hlt]
  have hes : 0 < eta * sigmaSq := mul_pos heta hsig
  have hden1 : 0 < c₁ + eta * sigmaSq * n := by positivity
  have hden2 : 0 < c₂ + eta * sigmaSq * n := by positivity
  have hbet1 := stationaryRatio_strict_between_one_and_aspect (m := m) heta hsig hn hlam1 hstab1
  have hbet2 := stationaryRatio_strict_between_one_and_aspect (m := m) heta hsig hn hlam2 hstab2
  rcases lt_or_gt_of_ne hmn with hlt_mn | hgt_mn
  · -- Wide layer `m < n`: `m / n < κ(λ₁) < κ(λ₂) < 1`
    have hκ1 := hbet1.2 hlt_mn
    have hκ2 := hbet2.2 hlt_mn
    have hκ_lt : stationaryRatio lam1 eta sigmaSq m n < stationaryRatio lam2 eta sigmaSq m n := by
      change (c₁ + eta * sigmaSq * m) / (c₁ + eta * sigmaSq * n) <
        (c₂ + eta * sigmaSq * m) / (c₂ + eta * sigmaSq * n)
      rw [div_lt_div_iff₀ hden1 hden2]
      have hdiff : (c₂ + eta * sigmaSq * m) * (c₁ + eta * sigmaSq * n) -
          (c₁ + eta * sigmaSq * m) * (c₂ + eta * sigmaSq * n) =
          (c₂ - c₁) * (eta * sigmaSq) * (n - m) := by ring
      have hpos : 0 < (c₂ - c₁) * (eta * sigmaSq) * (n - m) :=
        mul_pos (mul_pos (sub_pos.mpr hc_lt) hes) (sub_pos.mpr hlt_mn)
      linarith
    have hκ1_pos : 0 < stationaryRatio lam1 eta sigmaSq m n := lt_trans (div_pos hm hn) hκ1.1
    exact ⟨aspectOverhead_strictAnti_le_one hκ1_pos hκ_lt hκ2.2.le,
      aspectOverhead_strictAnti_le_one (div_pos hm hn) hκ1.1 hκ1.2.le⟩
  · -- Tall layer `n < m`: `1 < κ(λ₂) < κ(λ₁) < m / n`
    have hκ1 := hbet1.1 hgt_mn
    have hκ2 := hbet2.1 hgt_mn
    have hκ_lt : stationaryRatio lam2 eta sigmaSq m n < stationaryRatio lam1 eta sigmaSq m n := by
      change (c₂ + eta * sigmaSq * m) / (c₂ + eta * sigmaSq * n) <
        (c₁ + eta * sigmaSq * m) / (c₁ + eta * sigmaSq * n)
      rw [div_lt_div_iff₀ hden2 hden1]
      have hdiff : (c₁ + eta * sigmaSq * m) * (c₂ + eta * sigmaSq * n) -
          (c₂ + eta * sigmaSq * m) * (c₁ + eta * sigmaSq * n) =
          (c₂ - c₁) * (eta * sigmaSq) * (m - n) := by ring
      have hpos : 0 < (c₂ - c₁) * (eta * sigmaSq) * (m - n) :=
        mul_pos (mul_pos (sub_pos.mpr hc_lt) hes) (sub_pos.mpr hgt_mn)
      linarith
    exact ⟨aspectOverhead_strictMono_ge_one hκ2.1.le hκ_lt,
      aspectOverhead_strictMono_ge_one hκ1.1.le hκ1.2⟩

/-- **Zero-Weight-Decay Limit (`λ → 0⁺`):**
as weight decay `λ → 0`, `stationaryRatio lam eta sigmaSq m n → m / n`, recovering the pure
rectangular isotropic-noise equilibrium `n Bᵀ B = m A Aᵀ` (Ziyin et al. `2402.07193`). -/
theorem stationaryRatio_tendsto_aspect_as_lam_zero {eta sigmaSq m n : ℝ}
    (heta : 0 < eta) (hsig : 0 < sigmaSq) (hn : 0 < n) :
    Filter.Tendsto (fun lam : ℝ => stationaryRatio lam eta sigmaSq m n)
      (nhds 0) (nhds (m / n)) := by
  have hnum : Filter.Tendsto (fun lam : ℝ => 2 * lam - eta * lam ^ 2 + eta * sigmaSq * m)
      (nhds 0) (nhds (eta * sigmaSq * m)) := by
    have hcont : Continuous (fun lam : ℝ => 2 * lam - eta * lam ^ 2 + eta * sigmaSq * m) := by
      fun_prop
    simpa using hcont.tendsto 0
  have hden : Filter.Tendsto (fun lam : ℝ => 2 * lam - eta * lam ^ 2 + eta * sigmaSq * n)
      (nhds 0) (nhds (eta * sigmaSq * n)) := by
    have hcont : Continuous (fun lam : ℝ => 2 * lam - eta * lam ^ 2 + eta * sigmaSq * n) := by
      fun_prop
    simpa using hcont.tendsto 0
  have hden_ne : eta * sigmaSq * n ≠ 0 := by positivity
  have hdiv := hnum.div hden hden_ne
  have hgoal : (eta * sigmaSq * m) / (eta * sigmaSq * n) = m / n := by
    field_simp [heta.ne', hsig.ne', hn.ne']
  rw [hgoal] at hdiv
  exact hdiv

/-- **Zero-Noise Limit (`σ² → 0⁺`):**
as isotropic noise variance `σ² → 0` (at fixed positive weight decay `0 < λ < 2 / η`),
`stationaryRatio lam eta sigmaSq m n → 1` and the Frobenius overhead vanishes (`→ 0`). -/
theorem stationaryRatio_tendsto_one_as_noise_zero {lam eta m n : ℝ}
    (heta : 0 < eta) (hlam : 0 < lam) (hstab : lam < 2 / eta) :
    Filter.Tendsto (fun sigmaSq : ℝ => stationaryRatio lam eta sigmaSq m n)
      (nhds 0) (nhds 1) := by
  have hc : 0 < 2 * lam - eta * lam ^ 2 := decay_coeff_pos hlam hstab heta
  have hnum : Filter.Tendsto (fun sigmaSq : ℝ => 2 * lam - eta * lam ^ 2 + eta * sigmaSq * m)
      (nhds 0) (nhds (2 * lam - eta * lam ^ 2)) := by
    have hcont : Continuous (fun sigmaSq : ℝ => 2 * lam - eta * lam ^ 2 + eta * sigmaSq * m) := by
      fun_prop
    simpa using hcont.tendsto 0
  have hden : Filter.Tendsto (fun sigmaSq : ℝ => 2 * lam - eta * lam ^ 2 + eta * sigmaSq * n)
      (nhds 0) (nhds (2 * lam - eta * lam ^ 2)) := by
    have hcont : Continuous (fun sigmaSq : ℝ => 2 * lam - eta * lam ^ 2 + eta * sigmaSq * n) := by
      fun_prop
    simpa using hcont.tendsto 0
  have hdiv := hnum.div hden hc.ne'
  rw [div_self hc.ne'] at hdiv
  exact hdiv

end WeightDecayInterpolation

/-! ## Section 3: Exact Rank-1 `SwiGLUEvenBilinear.gaugeEditCost` Specialization -/

section Rank1SwiGLUSpecialization

variable {U D : Type*} [NormedAddCommGroup U] [NormedSpace ℝ U]
variable [NormedAddCommGroup D] [NormedSpace ℝ D]

/-- **Rank-1 Rectangular Noise Overhead (`SwiGLUEvenBilinear.gaugeEditCost` bridge):**
for any rank-1 SwiGLU / LoRA pair `(u, d)` at rectangular equilibrium `n ‖u‖² = m ‖d‖²` (`m, n > 0`),
the unrescaled cost `gaugeEditCost 1 u d = ‖u‖² + ‖d‖²` exceeds the balanced AM-GM optimum
`2 ‖u‖ ‖d‖` (`SwiGLUEvenBilinear.balanced_gauge_edit_cost_min`) by the EXACT closed form
`((√m - √n)² / √(m n)) * (‖u‖ * ‖d‖)`! -/
theorem swiglu_rank1_rectangular_overhead {m n : ℝ} (hm : 0 < m) (hn : 0 < n)
    (u : U) (d : D) (heq : n * ‖u‖ ^ 2 = m * ‖d‖ ^ 2) :
    gaugeEditCost 1 u d - 2 * (‖u‖ * ‖d‖) =
      ((Real.sqrt m - Real.sqrt n) ^ 2 / Real.sqrt (m * n)) * (‖u‖ * ‖d‖) := by
  rw [gaugeEditCost_eq_sq_sum zero_lt_one, one_pow, inv_one, one_pow, one_mul, one_mul]
  have hsm : 0 < Real.sqrt m := Real.sqrt_pos.mpr hm
  have hsn : 0 < Real.sqrt n := Real.sqrt_pos.mpr hn
  have hrel : Real.sqrt n * ‖u‖ = Real.sqrt m * ‖d‖ := by
    have hsq : (Real.sqrt n * ‖u‖) ^ 2 = (Real.sqrt m * ‖d‖) ^ 2 := by
      rw [mul_pow, mul_pow, Real.sq_sqrt hn.le, Real.sq_sqrt hm.le]
      exact heq
    have hnn1 : 0 ≤ Real.sqrt n * ‖u‖ := mul_nonneg hsn.le (norm_nonneg u)
    have hnn2 : 0 ≤ Real.sqrt m * ‖d‖ := mul_nonneg hsm.le (norm_nonneg d)
    nlinarith [sq_nonneg (Real.sqrt n * ‖u‖ - Real.sqrt m * ‖d‖)]
  have hu_eq : ‖u‖ = (Real.sqrt m / Real.sqrt n) * ‖d‖ := by
    have := eq_div_of_mul_eq hsn.ne' (by linarith : ‖u‖ * Real.sqrt n = Real.sqrt m * ‖d‖)
    rw [this, div_mul_eq_mul_div, mul_div_assoc]
  rw [hu_eq, Real.sqrt_mul hm.le]
  have hsm2 : Real.sqrt m ^ 2 = m := Real.sq_sqrt hm.le
  have hsn2 : Real.sqrt n ^ 2 = n := Real.sq_sqrt hn.le
  field_simp [hsm.ne', hsn.ne']
  ring

/-- Exact `4 : 1` FFN rank-1 specialization (`m = 4 n`):
`gaugeEditCost 1 u d = (5 / 2) * (‖u‖ * ‖d‖) = (5 / 4) * (2 * ‖u‖ * ‖d‖)` (`+25%` excess). -/
theorem swiglu_rank1_ffn_4to1_overhead {n : ℝ} (hn : 0 < n)
    (u : U) (d : D) (heq : n * ‖u‖ ^ 2 = (4 * n) * ‖d‖ ^ 2) :
    gaugeEditCost 1 u d = (5 / 2 : ℝ) * (‖u‖ * ‖d‖) := by
  have h := swiglu_rank1_rectangular_overhead (mul_pos (by norm_num) hn) hn u d heq
  have hsqrt4n : Real.sqrt (4 * n) = 2 * Real.sqrt n := by
    rw [Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4),
      show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hsqrt4n2 : Real.sqrt (4 * n * n) = 2 * n := by
    rw [show 4 * n * n = (2 * n) ^ 2 by ring, Real.sqrt_sq (by positivity)]
  rw [hsqrt4n, hsqrt4n2] at h
  have hcoeff : (2 * Real.sqrt n - Real.sqrt n) ^ 2 / (2 * n) = 1 / 2 := by
    have h1 : (2 * Real.sqrt n - Real.sqrt n) ^ 2 = (Real.sqrt n) ^ 2 := by ring
    rw [h1, Real.sq_sqrt hn.le]
    field_simp [hn.ne']
  rw [hcoeff] at h
  linarith

end Rank1SwiGLUSpecialization

end

end SequenceOptim.Editing.RectangularLoRANoisePenalty
