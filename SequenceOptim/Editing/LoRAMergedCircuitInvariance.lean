import Mathlib
import SequenceOptim.Foundations.UnitDirAndRmsNormCore
import AlgebraicInference.Foundations.UnitSumGates
import AlgebraicInference.Foundations.ParityCollapseAndMatrix
import AlgebraicInference.Foundations.GaugeOptimality
import SequenceOptim.Foundations.NonBilinearityObstruction
import SequenceOptim.Editing.RectangularLoRANoisePenalty

/-!
# LoRA Merged Circuit Invariance, White-Box Pearce Firewall & Spectral-Gap Persistence

Machine-checked, `0 sorry` Round 4 Frontier #5 formalization (`#445`) uniting
`CircuitIdentifiabilityUniqueness`, `SwiGLUEvenBilinear`, `LoRAGaugeOptimality`, and
`RectangularLoRANoisePenalty` into the exact white-box algebra of LoRA adaptation, Pearce
bilinear shifts, interference-free multi-adapter merging, and spectral-gap eigenvector stability:

1. **Exact Rank-`r` Subspace Confinement, Zero-Overhead Merge & Aspect-Balanced Gauge Bridge:**
   - `loraDelta`, `loraMerged`, `loraMultiMerged`: exact fused-vs-unfused forward identity
     `loraMerged_mulVec_eq_add`, exact null-space preservation `loraMerged_preserves_kerA`,
     exact rank-`r` output confinement `loraDelta_mem_rangeB`, orthogonal readout annihilation
     `loraDelta_orth_readout_zero`, additive multi-adapter superposition
     `loraMultiMerged_mulVec_eq_add`, `GL(r)` invariance `loraDelta_gl_gauge_invariant`, and
     exact aspect-ratio rescaling invariance `loraMerged_aspect_rescale_invariant` bridging to
     `RectangularLoRANoisePenalty.aspectOverhead`.

2. **Exact Pearce Bilinear Operator Shift & White-Box LoRA Firewall (`CircuitIdentifiabilityUniqueness`):**
   - `pearceMatrix_loraWd_shift`: a rank-`r` LoRA `(B, A)` on `W_down` shifts the symmetric Pearce
     bilinear matrix by `α • pearceMatrix Wg Wu A (Bᵀ *ᵥ v)` — controlled solely by the `r`-dim
     projection `Bᵀ *ᵥ v`.
   - `pearceMatrix_loraWd_firewall`: whenever `v ∈ ker(Bᵀ)` (`v ⊥ range(B)`), `W_down` LoRA leaves
     `pearceMatrix Wg Wu Wd v`, the antipodal even-part readout for EVERY `UnitSumGate ψ`, AND the
     full GLU readout `v ⬝ᵥ gluMatrix ψ ... x` **identically unchanged**!
   - `pearceMatrix_add_Wg_Wu`, `pearceMatrix_loraWu_kerA_invariant`,
     `pearceMatrix_loraWg_kerA_invariant`: exact bilinear shift expansion under joint `W_gate`/`W_up`
     LoRA and exact `ker(A)` null-space quadratic firewall.
   - `pearceMatrix_lora_multiAdapter_Wd_superposition`: exact additive Pearce superposition across
     arbitrarily many `W_down` adapters with zero cross-terms.

3. **Interference-Free Orthogonal Adapter Composition (`O-LoRA` / Task Arithmetic):**
   - `sequential_lora_exact_expansion` & `sequential_lora_zero_cross_interference`: exact 4-term
     expansion of `(W₂ + ΔW₂)(W₁ + ΔW₁)`, whose bilinear cross-term vanishes identically iff
     `A₂ * B₁ = 0`.
   - `orthogonal_adapter_pythagorean_output_norm`: when `B₁ᵀ * B₂ = 0` (`range(B₁) ⊥ range(B₂)`),
     parallel adapters satisfy exact zero cross-inner-product, exact Pythagorean output-norm
     additivity, and exact readout disentanglement on `range(B₁)`.
   - `orthogonal_adapter_pearce_disentanglement`: when `B₂ᵀ * B₁ = 0`, adapter 2 has **exact zero**
     effect on adapter 1's Pearce bilinear circuit for every readout `v ∈ range(B₁)`.
   - `orthogonal_adapter_frob_pythagorean_of_B` & `orthogonal_adapter_frob_pythagorean_of_A`:
     exact Pythagorean Frobenius energy `frobSq (Δ₁ + Δ₂) = frobSq Δ₁ + frobSq Δ₂` under either
     output-orthogonality (`B₁ᵀ * B₂ = 0`) or input-orthogonality (`A₁ * A₂ᵀ = 0`).

4. **Spectral-Gap Persistence & Top-Eigenvector Stability (`CircuitIdentifiabilityUniqueness` Bridge):**
   - `lora_spectral_gap_eigenvector_stability`: wired directly to Landmark #5's
     `simple_top_eigenvalue_rayleigh_gap`, proving `1 - ⟨u₁, u'⟩² ≤ 2 ε / δ` for ANY perturbed
     Rayleigh maximizer `u'` under `|⟨x, ΔH x⟩| ≤ ε ‖x‖²`.
   - `lora_spectral_gap_persistence_half_gap`: whenever `ε < δ / 2`, proves strict non-orthogonality
     `⟨u₁, u'⟩ ≠ 0` (`⟨u₁, u'⟩² ≥ 1 - 2 ε / δ > 0`) AND sign-aligned Euclidean proximity
     `∃ s ∈ {1, -1}, ‖s • u' - u₁‖² ≤ 4 ε / δ`.
   - `lora_firewall_zero_eigenvector_drift`: under the LoRA firewall (`ΔH = 0`), proves exact
     zero drift `u' = u₁ ∨ u' = -u₁`.
   - `lora_perturbed_top_eigenvalue_gap_persists`: whenever `ε < δ / 2`, proves EVERY unit vector
     `z ⊥ u₁` stays strictly below `u₁`'s perturbed Rayleigh quotient by at least `δ - 2 ε > 0`.

## Literature Attribution (`#445`, `#446`)

- **LoRA & orthogonal/interference-free adapter merging:** Hu et al. (*LoRA*, ICLR 2022,
  `arXiv:2106.09685`), Ilharco et al. (*Editing Models with Task Arithmetic*, ICLR 2023,
  `arXiv:2212.04089`), Wang et al. (*Orthogonal Subspace Learning for Language Model Continual
  Learning / O-LoRA*, EMNLP 2023, `arXiv:2310.14152`).
- **Bilinear MLP interaction matrices & spectral perturbation:** Pearce et al. (ICLR 2025,
  `arXiv:2410.08417`), Davis–Kahan / Rayleigh-quotient spectral perturbation (`STANDARD_CLASSICAL`).
- **ATLAS Lean 4 Contribution (`STANDARD_CLASSICAL` / `CONVERGENT_PRIOR_ART` → `STRONGER_EXACT_FORM`):**
  Self-contained `0 sorry` Lean 4 algebraic unification bridging LoRA subspace confinement and
  orthogonal multi-adapter disentanglement directly to `CircuitIdentifiabilityUniqueness`'s
  Pearce bilinear firewall and Rayleigh spectral-gap eigenvector stability.

Extent: pure `NO DATA` / `law` (arbitrary matrix dimensions `m, n, p, q, r`, arbitrary finite
adapter index sets, arbitrary real finite-dimensional inner-product spaces `E`, and symbolic
weights/scales; zero stored weights or empirical fixtures).
-/

set_option autoImplicit false

namespace SequenceOptim.Editing.LoRAMergedCircuitInvariance

open scoped BigOperators
open Finset Matrix
open AlgebraicInference.Foundations.UnitSumGates
open AlgebraicInference.Foundations.ParityCollapseAndMatrix
open AlgebraicInference.Foundations.GaugeOptimality
open SequenceOptim.Foundations.NonBilinearityObstruction
open SequenceOptim.Foundations.UnitDirAndRmsNormCore
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
open SequenceOptim.Editing.RectangularLoRANoisePenalty

noncomputable section

/-! ## Section 1: Exact Rank-`r` LoRA Subspace Confinement & Zero-Overhead Merge -/

section LoRASubspaceConfinement

/-- Rank-`≤ r` scaled LoRA weight update `ΔW = scale • (B * A)`. -/
def loraDelta {p r n : ℕ} (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ)
    (A : Matrix (Fin r) (Fin n) ℝ) : Matrix (Fin p) (Fin n) ℝ :=
  scale • (B * A)

/-- Zero-overhead merged weight matrix `W' = W + scale • (B * A)`. -/
def loraMerged {p r n : ℕ} (W : Matrix (Fin p) (Fin n) ℝ) (scale : ℝ)
    (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) : Matrix (Fin p) (Fin n) ℝ :=
  W + loraDelta scale B A

/-- Multi-adapter additive LoRA merge `W + ∑_{k ∈ s} scale_k • (B_k * A_k)`. -/
def loraMultiMerged {K : Type*} {p r n : ℕ} (s : Finset K)
    (W : Matrix (Fin p) (Fin n) ℝ) (scale : K → ℝ)
    (B : K → Matrix (Fin p) (Fin r) ℝ) (A : K → Matrix (Fin r) (Fin n) ℝ) :
    Matrix (Fin p) (Fin n) ℝ :=
  W + ∑ k ∈ s, loraDelta (scale k) (B k) (A k)

/-- Exact transpose adjoint identity for finite real dot products:
`v ⬝ᵥ (B *ᵥ y) = (Bᵀ *ᵥ v) ⬝ᵥ y`. -/
theorem dotProduct_mulVec_eq_transpose {p r : ℕ}
    (B : Matrix (Fin p) (Fin r) ℝ) (v : Fin p → ℝ) (y : Fin r → ℝ) :
    dotProduct v (B.mulVec y) = dotProduct (Bᵀ.mulVec v) y := by
  simp only [dotProduct, Matrix.mulVec, Matrix.transpose_apply]
  calc
    ∑ i : Fin p, v i * ∑ j : Fin r, B i j * y j
      = ∑ i : Fin p, ∑ j : Fin r, v i * (B i j * y j) :=
        Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
    _ = ∑ j : Fin r, ∑ i : Fin p, B i j * v i * y j := by
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
    _ = ∑ j : Fin r, (∑ i : Fin p, B i j * v i) * y j :=
        Finset.sum_congr rfl fun j _ => (Finset.sum_mul _ _ _).symm

/-- Exact forward evaluation of a LoRA delta: `(scale • (B * A)) *ᵥ x = scale • B *ᵥ (A *ᵥ x)`. -/
theorem loraDelta_mulVec {p r n : ℕ} (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ)
    (A : Matrix (Fin r) (Fin n) ℝ) (x : Fin n → ℝ) :
    (loraDelta scale B A).mulVec x = scale • B.mulVec (A.mulVec x) := by
  unfold loraDelta
  have h1 : (scale • (B * A)).mulVec x = scale • (B * A).mulVec x := by
    funext i
    simp [Matrix.mulVec, dotProduct, Finset.mul_sum, mul_assoc]
  rw [h1, Matrix.mulVec_mulVec]

/-- **Zero-Overhead Merge Identity:**
fusing `W' = W + scale • (B * A)` produces the exact same output as base + low-rank residual! -/
theorem loraMerged_mulVec_eq_add {p r n : ℕ} (W : Matrix (Fin p) (Fin n) ℝ) (scale : ℝ)
    (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) (x : Fin n → ℝ) :
    (loraMerged W scale B A).mulVec x = W.mulVec x + scale • B.mulVec (A.mulVec x) := by
  unfold loraMerged
  rw [Matrix.add_mulVec, loraDelta_mulVec]

/-- **Exact `ker(A)` Null-Space Preservation:**
any input `x` annihilated by `A` (`A *ᵥ x = 0`) experiences ZERO perturbation under `loraMerged`! -/
theorem loraMerged_preserves_kerA {p r n : ℕ} (W : Matrix (Fin p) (Fin n) ℝ) (scale : ℝ)
    (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) {x : Fin n → ℝ}
    (hker : A.mulVec x = 0) :
    (loraMerged W scale B A).mulVec x = W.mulVec x := by
  rw [loraMerged_mulVec_eq_add, hker, Matrix.mulVec_zero, smul_zero, add_zero]

/-- **Exact Rank-`r` Output Subspace Confinement:**
every output shift `(loraDelta scale B A) *ᵥ x` lies strictly inside `range(B)`. -/
theorem loraDelta_mem_rangeB {p r n : ℕ} (scale : ℝ) (B : Matrix (Fin p) (Fin r) ℝ)
    (A : Matrix (Fin r) (Fin n) ℝ) (x : Fin n → ℝ) :
    (loraDelta scale B A).mulVec x ∈ LinearMap.range (Matrix.toLin' B) := by
  refine ⟨scale • A.mulVec x, ?_⟩
  rw [Matrix.toLin'_apply, Matrix.mulVec_smul, loraDelta_mulVec]

/-- **Orthogonal Readout Annihilation (`v ∈ ker(Bᵀ)`):**
any readout direction `v ⊥ range(B)` (`Bᵀ *ᵥ v = 0`) sees EXACT ZERO linear shift under LoRA! -/
theorem loraDelta_orth_readout_zero {p r n : ℕ} (W : Matrix (Fin p) (Fin n) ℝ) (scale : ℝ)
    (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) {v : Fin p → ℝ}
    (hker : Bᵀ.mulVec v = 0) (x : Fin n → ℝ) :
    dotProduct v ((loraDelta scale B A).mulVec x) = 0 ∧
      dotProduct v ((loraMerged W scale B A).mulVec x) = dotProduct v (W.mulVec x) := by
  have h0 : dotProduct v ((loraDelta scale B A).mulVec x) = 0 := by
    rw [loraDelta_mulVec, dotProduct_smul, dotProduct_mulVec_eq_transpose, hker, zero_dotProduct,
      smul_zero]
  refine ⟨h0, ?_⟩
  unfold loraMerged
  rw [Matrix.add_mulVec, dotProduct_add, h0, add_zero]

/-- **Additive Multi-Adapter Superposition:**
merging a finite family of adapters superposes their rank-`r` residual outputs additively! -/
theorem loraMultiMerged_mulVec_eq_add {K : Type*} {p r n : ℕ} (s : Finset K)
    (W : Matrix (Fin p) (Fin n) ℝ) (scale : K → ℝ)
    (B : K → Matrix (Fin p) (Fin r) ℝ) (A : K → Matrix (Fin r) (Fin n) ℝ) (x : Fin n → ℝ) :
    (loraMultiMerged s W scale B A).mulVec x =
      W.mulVec x + ∑ k ∈ s, scale k • (B k).mulVec ((A k).mulVec x) := by
  unfold loraMultiMerged
  rw [Matrix.add_mulVec]
  congr 1
  funext i
  simp only [Matrix.mulVec, dotProduct, Matrix.sum_apply, Finset.sum_apply, Pi.smul_apply,
    smul_eq_mul]
  calc
    ∑ j : Fin n, (∑ k ∈ s, loraDelta (scale k) (B k) (A k) i j) * x j
      = ∑ j : Fin n, ∑ k ∈ s, loraDelta (scale k) (B k) (A k) i j * x j :=
        Finset.sum_congr rfl fun j _ => Finset.sum_mul _ _ _
    _ = ∑ k ∈ s, ∑ j : Fin n, loraDelta (scale k) (B k) (A k) i j * x j := Finset.sum_comm
    _ = ∑ k ∈ s, scale k * (B k).mulVec ((A k).mulVec x) i := by
        refine Finset.sum_congr rfl fun k _ => ?_
        change (loraDelta (scale k) (B k) (A k)).mulVec x i =
          (scale k • (B k).mulVec ((A k).mulVec x)) i
        rw [loraDelta_mulVec]

/-- **Common Null-Space Preservation Across Multi-Adapter Merges:**
if `x ∈ ⋂_{k ∈ s} ker(A_k)`, then the multi-adapter merged matrix leaves `W *ᵥ x` unchanged. -/
theorem loraMultiMerged_preserves_common_ker {K : Type*} {p r n : ℕ} (s : Finset K)
    (W : Matrix (Fin p) (Fin n) ℝ) (scale : K → ℝ)
    (B : K → Matrix (Fin p) (Fin r) ℝ) (A : K → Matrix (Fin r) (Fin n) ℝ) {x : Fin n → ℝ}
    (hker : ∀ k ∈ s, (A k).mulVec x = 0) :
    (loraMultiMerged s W scale B A).mulVec x = W.mulVec x := by
  rw [loraMultiMerged_mulVec_eq_add]
  have hsum : ∑ k ∈ s, scale k • (B k).mulVec ((A k).mulVec x) = 0 :=
    Finset.sum_eq_zero fun k hk => by rw [hker k hk, Matrix.mulVec_zero, smul_zero]
  rw [hsum, add_zero]

/-- **`GL(r)` Gauge Invariance of `loraDelta` & `loraMerged` (`LoRAGaugeOptimality` Bridge):** -/
theorem loraDelta_gl_gauge_invariant {p r n : ℕ} (W : Matrix (Fin p) (Fin n) ℝ) (scale : ℝ)
    (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (G : Matrix.GeneralLinearGroup (Fin r) ℝ) :
    loraDelta scale (B * (G : Matrix (Fin r) (Fin r) ℝ))
        ((↑G⁻¹ : Matrix (Fin r) (Fin r) ℝ) * A) = loraDelta scale B A ∧
      loraMerged W scale (B * (G : Matrix (Fin r) (Fin r) ℝ))
        ((↑G⁻¹ : Matrix (Fin r) (Fin r) ℝ) * A) = loraMerged W scale B A := by
  have hBA : (B * (G : Matrix (Fin r) (Fin r) ℝ)) * ((↑G⁻¹ : Matrix (Fin r) (Fin r) ℝ) * A) =
      B * A := lora_gl_gauge_invariant B A G
  constructor
  · unfold loraDelta; rw [hBA]
  · unfold loraMerged loraDelta; rw [hBA]

/-- **Aspect-Ratio Gauge Rescaling Bridge (`RectangularLoRANoisePenalty`):**
rescaling `(B, A) ↦ (s • B, s⁻¹ • A)` (`s ≠ 0`, e.g., `s = (√(√κ))⁻¹` mapping a `4 : 1` FFN
ratio-`κ` noise equilibrium onto the globally balanced-Gram manifold) leaves `loraDelta`,
`loraMerged`, and every `pearceMatrix` shift identically invariant! -/
theorem loraMerged_aspect_rescale_invariant {p r n : ℕ} (W : Matrix (Fin p) (Fin n) ℝ) (scale : ℝ)
    (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) {s : ℝ} (hs : s ≠ 0) :
    loraDelta scale (s • B) (s⁻¹ • A) = loraDelta scale B A ∧
      loraMerged W scale (s • B) (s⁻¹ • A) = loraMerged W scale B A := by
  have hBA : (s • B) * (s⁻¹ • A) = B * A := by
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hs, one_smul]
  exact ⟨by unfold loraDelta; rw [hBA], by unfold loraMerged loraDelta; rw [hBA]⟩

end LoRASubspaceConfinement

/-! ## Section 2: Exact Pearce Bilinear Operator Shift & White-Box LoRA Firewall -/

section PearceLoRAFirewall

/-- Linearity of `pearceMatrix` in `W_down`:
`H_v(W_g, W_u, W_d + ΔW_d) = H_v(W_g, W_u, W_d) + H_v(W_g, W_u, ΔW_d)`. -/
theorem pearceMatrix_add_Wd {m n p : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd ΔWd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) :
    pearceMatrix Wg Wu (Wd + ΔWd) v = pearceMatrix Wg Wu Wd v + pearceMatrix Wg Wu ΔWd v := by
  ext a b
  simp only [pearceMatrix, Matrix.of_apply, Matrix.add_apply]
  rw [← mul_add, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← add_mul, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun r _ => by ring

/-- **Exact Rank-`r` `W_down` LoRA Shift of the Symmetric Pearce Operator:**
adding `ΔW_d = scale • (B * A)` shifts `pearceMatrix Wg Wu Wd v` by exactly
`scale • pearceMatrix Wg Wu A (Bᵀ *ᵥ v)` — mediated strictly by the `r`-dimensional projection
`Bᵀ *ᵥ v`! -/
theorem pearceMatrix_loraWd_shift {m n p r : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (scale : ℝ)
    (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ) (v : Fin p → ℝ) :
    pearceMatrix Wg Wu (loraMerged Wd scale B A) v =
      pearceMatrix Wg Wu Wd v + scale • pearceMatrix Wg Wu A (Bᵀ.mulVec v) := by
  unfold loraMerged
  rw [pearceMatrix_add_Wd]
  congr 1
  ext a b
  simp only [pearceMatrix, loraDelta, Matrix.of_apply, Matrix.smul_apply, smul_eq_mul,
    Matrix.mul_apply, Matrix.mulVec, dotProduct, Matrix.transpose_apply]
  have hcoeff : ∀ i : Fin m,
      ∑ r' : Fin p, v r' * (scale * ∑ k : Fin r, B r' k * A k i) =
        scale * ∑ k : Fin r, (∑ r' : Fin p, B r' k * v r') * A k i := by
    intro i
    calc
      ∑ r' : Fin p, v r' * (scale * ∑ k : Fin r, B r' k * A k i)
        = ∑ r' : Fin p, ∑ k : Fin r, scale * (B r' k * v r' * A k i) := by
          refine Finset.sum_congr rfl fun r' _ => ?_
          rw [← mul_assoc, Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => by ring
      _ = ∑ k : Fin r, ∑ r' : Fin p, scale * (B r' k * v r' * A k i) := Finset.sum_comm
      _ = scale * ∑ k : Fin r, ∑ r' : Fin p, (B r' k * v r') * A k i := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => (Finset.mul_sum _ _ _).symm
      _ = scale * ∑ k : Fin r, (∑ r' : Fin p, B r' k * v r') * A k i := by
          congr 1
          refine Finset.sum_congr rfl fun k _ => (Finset.sum_mul _ _ _).symm
  simp_rw [hcoeff]
  calc
    (1 / 2 : ℝ) * ∑ i : Fin m,
        (scale * ∑ k : Fin r, (∑ r' : Fin p, B r' k * v r') * A k i) *
          (Wg i a * Wu i b + Wu i a * Wg i b)
      = (1 / 2 : ℝ) * (scale * ∑ i : Fin m,
          (∑ k : Fin r, (∑ r' : Fin p, B r' k * v r') * A k i) *
            (Wg i a * Wu i b + Wu i a * Wg i b)) := by
        congr 1
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
    _ = scale * ((1 / 2 : ℝ) * ∑ i : Fin m,
          (∑ k : Fin r, (∑ r' : Fin p, B r' k * v r') * A k i) *
            (Wg i a * Wu i b + Wu i a * Wg i b)) := by ring

/-- **White-Box LoRA Firewall Theorem (`v ∈ ker(Bᵀ)`):**
for ANY readout direction `v ⊥ range(B)` (`Bᵀ *ᵥ v = 0`), a rank-`r` `W_down` LoRA `(B, A)`:
1. Leaves the symmetric Pearce bilinear operator `pearceMatrix Wg Wu Wd v` **identically invariant**;
2. Leaves the antipodal even-part readout for EVERY `UnitSumGate ψ` identically invariant;
3. Leaves the FULL GLU readout `v ⬝ᵥ gluMatrix ψ ... x` (even + odd!) identically invariant! -/
theorem pearceMatrix_loraWd_firewall {m n p r : ℕ} (Wg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (scale : ℝ)
    (B : Matrix (Fin p) (Fin r) ℝ) (A : Matrix (Fin r) (Fin m) ℝ)
    {v : Fin p → ℝ} (hker : Bᵀ.mulVec v = 0) :
    pearceMatrix Wg Wu (loraMerged Wd scale B A) v = pearceMatrix Wg Wu Wd v ∧
      (∀ (ψ : ℝ → ℝ) (x : Fin n → ℝ),
        dotProduct v (gluMatrix ψ Wg Wu (loraMerged Wd scale B A) x) =
          dotProduct v (gluMatrix ψ Wg Wu Wd x)) ∧
      (∀ (ψ : ℝ → ℝ), UnitSumGate ψ → ∀ x : Fin n → ℝ,
        dotProduct v (gluMatrix ψ Wg Wu (loraMerged Wd scale B A) x +
            gluMatrix ψ Wg Wu (loraMerged Wd scale B A) (-x)) =
          dotProduct v (gluMatrix ψ Wg Wu Wd x + gluMatrix ψ Wg Wu Wd (-x))) := by
  have hzero_pearce : pearceMatrix Wg Wu A (0 : Fin r → ℝ) = 0 := by
    ext a b
    simp [pearceMatrix]
  have hpearce : pearceMatrix Wg Wu (loraMerged Wd scale B A) v = pearceMatrix Wg Wu Wd v := by
    rw [pearceMatrix_loraWd_shift, hker, hzero_pearce, smul_zero, add_zero]
  have hfull : ∀ (ψ : ℝ → ℝ) (x : Fin n → ℝ),
      dotProduct v (gluMatrix ψ Wg Wu (loraMerged Wd scale B A) x) =
        dotProduct v (gluMatrix ψ Wg Wu Wd x) := by
    intro ψ x
    unfold gluMatrix
    exact (loraDelta_orth_readout_zero Wd scale B A hker _).2
  refine ⟨hpearce, hfull, ?_⟩
  intro ψ hψ x
  rw [dotProduct_gluMatrix_even_eq_pearceMatrix hψ, dotProduct_gluMatrix_even_eq_pearceMatrix hψ,
    hpearce]

/-- **Multi-Adapter `W_down` Pearce Superposition:**
merging any finite set of `W_down` LoRA adapters shifts `pearceMatrix` purely additively with
zero cross-terms! -/
theorem pearceMatrix_lora_multiAdapter_Wd_superposition {K : Type*} {m n p r : ℕ}
    (s : Finset K) (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : K → ℝ) (B : K → Matrix (Fin p) (Fin r) ℝ) (A : K → Matrix (Fin r) (Fin m) ℝ)
    (v : Fin p → ℝ) :
    pearceMatrix Wg Wu (loraMultiMerged s Wd scale B A) v =
      pearceMatrix Wg Wu Wd v + ∑ k ∈ s, scale k • pearceMatrix Wg Wu (A k) ((B k)ᵀ.mulVec v) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp [loraMultiMerged]
  | @insert k s hks ih =>
    have hmerge :
        loraMultiMerged (insert k s) Wd scale B A =
          loraMerged (loraMultiMerged s Wd scale B A) (scale k) (B k) (A k) := by
      unfold loraMultiMerged loraMerged
      rw [Finset.sum_insert hks]
      abel
    rw [hmerge, pearceMatrix_loraWd_shift, ih, Finset.sum_insert hks]
    abel

/-- Linearity of `pearceMatrix` in `W_up`. -/
theorem pearceMatrix_add_Wu {m n p : ℕ} (Wg Wu ΔWu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) :
    pearceMatrix Wg (Wu + ΔWu) Wd v = pearceMatrix Wg Wu Wd v + pearceMatrix Wg ΔWu Wd v := by
  ext a b
  simp only [pearceMatrix, Matrix.of_apply, Matrix.add_apply]
  rw [← mul_add, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => by ring

/-- Linearity of `pearceMatrix` in `W_gate`. -/
theorem pearceMatrix_add_Wg {m n p : ℕ} (Wg ΔWg Wu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) :
    pearceMatrix (Wg + ΔWg) Wu Wd v = pearceMatrix Wg Wu Wd v + pearceMatrix ΔWg Wu Wd v := by
  ext a b
  simp only [pearceMatrix, Matrix.of_apply, Matrix.add_apply]
  rw [← mul_add, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => by ring

/-- **Joint Gate + Up LoRA Exact Bilinear Pearce Expansion:**
adapting BOTH `W_gate ↦ W_gate + ΔW_g` and `W_up ↦ W_up + ΔW_u` produces the exact 4-term
bilinear decomposition `H + ΔH_g + ΔH_u + ΔH_{gu}`! -/
theorem pearceMatrix_add_Wg_Wu {m n p : ℕ} (Wg ΔWg Wu ΔWu : Matrix (Fin m) (Fin n) ℝ)
    (Wd : Matrix (Fin p) (Fin m) ℝ) (v : Fin p → ℝ) :
    pearceMatrix (Wg + ΔWg) (Wu + ΔWu) Wd v =
      pearceMatrix Wg Wu Wd v + pearceMatrix ΔWg Wu Wd v +
        pearceMatrix Wg ΔWu Wd v + pearceMatrix ΔWg ΔWu Wd v := by
  rw [pearceMatrix_add_Wg, pearceMatrix_add_Wu, pearceMatrix_add_Wu]
  abel

/-- **`W_up` LoRA Null-Space Quadratic Firewall (`x ∈ ker(A)`):**
for ANY LoRA `(B, A)` on `W_up`, every input `x` with `A *ᵥ x = 0` experiences ZERO shift in the
Pearce bilinear quadratic form (and ZERO shift in full GLU output)! -/
theorem pearceMatrix_loraWu_kerA_invariant {m n p r : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (v : Fin p → ℝ) {x : Fin n → ℝ} (hker : A.mulVec x = 0) :
    dotProduct x ((pearceMatrix Wg (loraMerged Wu scale B A) Wd v).mulVec x) =
        dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec x) ∧
      ∀ ψ : ℝ → ℝ, gluMatrix ψ Wg (loraMerged Wu scale B A) Wd x = gluMatrix ψ Wg Wu Wd x := by
  have hWu : (loraMerged Wu scale B A).mulVec x = Wu.mulVec x :=
    loraMerged_preserves_kerA Wu scale B A hker
  constructor
  · rw [← dotProduct_bilinearMatrix_eq_pearceMatrix, ← dotProduct_bilinearMatrix_eq_pearceMatrix]
    unfold bilinearMatrix
    rw [hWu]
  · intro ψ
    unfold gluMatrix
    rw [hWu]

/-- **`W_gate` LoRA Null-Space Quadratic Firewall (`x ∈ ker(A)`):**
for ANY LoRA `(B, A)` on `W_gate`, every input `x` with `A *ᵥ x = 0` experiences ZERO shift in the
Pearce bilinear quadratic form (and ZERO shift in full GLU output)! -/
theorem pearceMatrix_loraWg_kerA_invariant {m n p r : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (scale : ℝ) (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (v : Fin p → ℝ) {x : Fin n → ℝ} (hker : A.mulVec x = 0) :
    dotProduct x ((pearceMatrix (loraMerged Wg scale B A) Wu Wd v).mulVec x) =
        dotProduct x ((pearceMatrix Wg Wu Wd v).mulVec x) ∧
      ∀ ψ : ℝ → ℝ, gluMatrix ψ (loraMerged Wg scale B A) Wu Wd x = gluMatrix ψ Wg Wu Wd x := by
  have hWg : (loraMerged Wg scale B A).mulVec x = Wg.mulVec x :=
    loraMerged_preserves_kerA Wg scale B A hker
  constructor
  · rw [← dotProduct_bilinearMatrix_eq_pearceMatrix, ← dotProduct_bilinearMatrix_eq_pearceMatrix]
    unfold bilinearMatrix
    rw [hWg]
  · intro ψ
    unfold gluMatrix
    rw [hWg]

end PearceLoRAFirewall

/-! ## Section 3: Interference-Free Orthogonal Multi-Adapter Composition (`O-LoRA`) -/

section OrthogonalAdapterComposition

/-- **Exact Sequential 2-Layer LoRA Composition Expansion:**
`(W₂ + α₂ B₂ A₂)(W₁ + α₁ B₁ A₁) = W₂ W₁ + α₂ B₂ A₂ W₁ + α₁ W₂ B₁ A₁ + (α₂ α₁) B₂ (A₂ B₁) A₁`. -/
theorem sequential_lora_exact_expansion {p q n r₁ r₂ : ℕ}
    (W₂ : Matrix (Fin p) (Fin q) ℝ) (W₁ : Matrix (Fin q) (Fin n) ℝ)
    (α₂ α₁ : ℝ) (B₂ : Matrix (Fin p) (Fin r₂) ℝ) (A₂ : Matrix (Fin r₂) (Fin q) ℝ)
    (B₁ : Matrix (Fin q) (Fin r₁) ℝ) (A₁ : Matrix (Fin r₁) (Fin n) ℝ) :
    loraMerged W₂ α₂ B₂ A₂ * loraMerged W₁ α₁ B₁ A₁ =
      W₂ * W₁ + loraDelta α₂ B₂ A₂ * W₁ + W₂ * loraDelta α₁ B₁ A₁ +
        (α₂ * α₁) • (B₂ * (A₂ * B₁) * A₁) := by
  unfold loraMerged loraDelta
  rw [Matrix.add_mul, Matrix.mul_add, Matrix.mul_add]
  simp only [Matrix.smul_mul, Matrix.mul_smul, smul_smul, Matrix.mul_assoc]
  rw [mul_comm α₁ α₂]
  abel

/-- **Zero Sequential Cross-Interference Under Subspace Orthogonality (`A₂ * B₁ = 0`):**
when Layer 1's write subspace `range(B₁)` lies in Layer 2's adapter kernel `ker(A₂)`, the
bilinear cross-interference term vanishes identically! -/
theorem sequential_lora_zero_cross_interference {p q n r₁ r₂ : ℕ}
    (W₂ : Matrix (Fin p) (Fin q) ℝ) (W₁ : Matrix (Fin q) (Fin n) ℝ)
    (α₂ α₁ : ℝ) (B₂ : Matrix (Fin p) (Fin r₂) ℝ) (A₂ : Matrix (Fin r₂) (Fin q) ℝ)
    (B₁ : Matrix (Fin q) (Fin r₁) ℝ) (A₁ : Matrix (Fin r₁) (Fin n) ℝ)
    (horth : A₂ * B₁ = 0) :
    loraMerged W₂ α₂ B₂ A₂ * loraMerged W₁ α₁ B₁ A₁ =
      W₂ * W₁ + loraDelta α₂ B₂ A₂ * W₁ + W₂ * loraDelta α₁ B₁ A₁ := by
  rw [sequential_lora_exact_expansion, horth, Matrix.mul_zero, Matrix.zero_mul, smul_zero,
    add_zero]

/-- **Parallel Orthogonal Adapter Pythagorean Output Energy & Readout Disentanglement (`B₁ᵀ * B₂ = 0`):**
when two parallel adapters write into orthogonal subspaces (`range(B₁) ⊥ range(B₂)`):
1. Their output perturbations are strictly orthogonal for every input `x`;
2. Total perturbation squared norm decomposes cleanly by Pythagoras (`‖Δ₁ x + Δ₂ x‖² = ‖Δ₁ x‖² + ‖Δ₂ x‖²`);
3. Any readout `v₁ = B₁ *ᵥ c ∈ range(B₁)` is 100% blind to adapter 2! -/
theorem orthogonal_adapter_pythagorean_output_norm {p n r₁ r₂ : ℕ}
    (W : Matrix (Fin p) (Fin n) ℝ) (α₁ α₂ : ℝ)
    (B₁ : Matrix (Fin p) (Fin r₁) ℝ) (A₁ : Matrix (Fin r₁) (Fin n) ℝ)
    (B₂ : Matrix (Fin p) (Fin r₂) ℝ) (A₂ : Matrix (Fin r₂) (Fin n) ℝ)
    (horth : B₁ᵀ * B₂ = 0) (x : Fin n → ℝ) :
    let d₁ := (loraDelta α₁ B₁ A₁).mulVec x
    let d₂ := (loraDelta α₂ B₂ A₂).mulVec x
    dotProduct d₁ d₂ = 0 ∧
      dotProduct (d₁ + d₂) (d₁ + d₂) = dotProduct d₁ d₁ + dotProduct d₂ d₂ ∧
      (∀ c : Fin r₁ → ℝ,
        dotProduct (B₁.mulVec c) ((W + loraDelta α₁ B₁ A₁ + loraDelta α₂ B₂ A₂).mulVec x) =
          dotProduct (B₁.mulVec c) ((W + loraDelta α₁ B₁ A₁).mulVec x)) := by
  intro d₁ d₂
  have horth_vec : ∀ y₁ : Fin r₁ → ℝ, ∀ y₂ : Fin r₂ → ℝ,
      dotProduct (B₁.mulVec y₁) (B₂.mulVec y₂) = 0 := by
    intro y₁ y₂
    rw [dotProduct_comm, dotProduct_mulVec_eq_transpose, Matrix.mulVec_mulVec, horth,
      Matrix.zero_mulVec, zero_dotProduct]
  have hd_orth : dotProduct d₁ d₂ = 0 := by
    dsimp only [d₁, d₂]
    rw [loraDelta_mulVec, loraDelta_mulVec, smul_dotProduct, dotProduct_smul,
      horth_vec, smul_zero, smul_zero]
  have hpyth : dotProduct (d₁ + d₂) (d₁ + d₂) = dotProduct d₁ d₁ + dotProduct d₂ d₂ := by
    rw [add_dotProduct, dotProduct_add, dotProduct_add, hd_orth, dotProduct_comm d₂ d₁, hd_orth]
    ring
  refine ⟨hd_orth, hpyth, ?_⟩
  intro c
  rw [Matrix.add_mulVec, dotProduct_add, loraDelta_mulVec, dotProduct_smul, horth_vec, smul_zero,
    add_zero]

/-- **Orthogonal Adapter Pearce Bilinear Circuit Disentanglement (`B₂ᵀ * B₁ = 0`):**
for two merged `W_down` adapters with `B₂ᵀ * B₁ = 0`, EVERY readout direction `v = B₁ *ᵥ c ∈ range(B₁)`
has the EXACT same Pearce bilinear operator with or without adapter 2! -/
theorem orthogonal_adapter_pearce_disentanglement {m n p r₁ r₂ : ℕ}
    (Wg Wu : Matrix (Fin m) (Fin n) ℝ) (Wd : Matrix (Fin p) (Fin m) ℝ)
    (α₁ α₂ : ℝ) (B₁ : Matrix (Fin p) (Fin r₁) ℝ) (A₁ : Matrix (Fin r₁) (Fin m) ℝ)
    (B₂ : Matrix (Fin p) (Fin r₂) ℝ) (A₂ : Matrix (Fin r₂) (Fin m) ℝ)
    (horth : B₂ᵀ * B₁ = 0) (c : Fin r₁ → ℝ) :
    pearceMatrix Wg Wu (Wd + loraDelta α₁ B₁ A₁ + loraDelta α₂ B₂ A₂) (B₁.mulVec c) =
      pearceMatrix Wg Wu (Wd + loraDelta α₁ B₁ A₁) (B₁.mulVec c) := by
  have hker : B₂ᵀ.mulVec (B₁.mulVec c) = 0 := by
    rw [Matrix.mulVec_mulVec, horth, Matrix.zero_mulVec]
  exact (pearceMatrix_loraWd_firewall Wg Wu (Wd + loraDelta α₁ B₁ A₁) α₂ B₂ A₂ hker).1

/-- Exact Frobenius squared-norm expansion for any sum of two matrices:
`frobSq (M₁ + M₂) = frobSq M₁ + 2 * (M₁ᵀ * M₂).trace + frobSq M₂`. -/
theorem frobSq_add_eq_trace {p n : ℕ} (M₁ M₂ : Matrix (Fin p) (Fin n) ℝ) :
    frobSq (M₁ + M₂) = frobSq M₁ + 2 * (M₁ᵀ * M₂).trace + frobSq M₂ := by
  unfold frobSq
  simp only [Matrix.add_apply, Matrix.trace, Matrix.diag_apply, Matrix.mul_apply,
    Matrix.transpose_apply]
  have hcross : ∑ i : Fin p, ∑ j : Fin n, 2 * (M₁ i j * M₂ i j) =
      2 * ∑ j : Fin n, ∑ i : Fin p, M₁ i j * M₂ i j := by
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => (Finset.mul_sum _ _ _).symm
  calc
    ∑ i : Fin p, ∑ j : Fin n, (M₁ i j + M₂ i j) ^ 2
      = ∑ i : Fin p, ∑ j : Fin n, (M₁ i j ^ 2 + 2 * (M₁ i j * M₂ i j) + M₂ i j ^ 2) := by
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    _ = (∑ i : Fin p, ∑ j : Fin n, M₁ i j ^ 2) +
          (∑ i : Fin p, ∑ j : Fin n, 2 * (M₁ i j * M₂ i j)) +
          (∑ i : Fin p, ∑ j : Fin n, M₂ i j ^ 2) := by
        simp only [Finset.sum_add_distrib]
    _ = (∑ i : Fin p, ∑ j : Fin n, M₁ i j ^ 2) +
          2 * (∑ j : Fin n, ∑ i : Fin p, M₁ i j * M₂ i j) +
          (∑ i : Fin p, ∑ j : Fin n, M₂ i j ^ 2) := by
        rw [hcross]

/-- **Pythagorean Frobenius Energy Under Output-Orthogonal LoRA Merging (`B₁ᵀ * B₂ = 0`):** -/
theorem orthogonal_adapter_frob_pythagorean_of_B {p n r₁ r₂ : ℕ}
    (α₁ α₂ : ℝ) (B₁ : Matrix (Fin p) (Fin r₁) ℝ) (A₁ : Matrix (Fin r₁) (Fin n) ℝ)
    (B₂ : Matrix (Fin p) (Fin r₂) ℝ) (A₂ : Matrix (Fin r₂) (Fin n) ℝ)
    (horth : B₁ᵀ * B₂ = 0) :
    frobSq (loraDelta α₁ B₁ A₁ + loraDelta α₂ B₂ A₂) =
      frobSq (loraDelta α₁ B₁ A₁) + frobSq (loraDelta α₂ B₂ A₂) := by
  rw [frobSq_add_eq_trace]
  have hprod : (loraDelta α₁ B₁ A₁)ᵀ * loraDelta α₂ B₂ A₂ = 0 := by
    unfold loraDelta
    rw [Matrix.transpose_smul, Matrix.transpose_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
    have hassoc : A₁ᵀ * B₁ᵀ * (B₂ * A₂) = A₁ᵀ * (B₁ᵀ * B₂) * A₂ := by
      simp only [Matrix.mul_assoc]
    rw [hassoc, horth, Matrix.mul_zero, Matrix.zero_mul, smul_zero]
  rw [hprod, Matrix.trace_zero, mul_zero, add_zero]

/-- **Pythagorean Frobenius Energy Under Input-Orthogonal LoRA Merging (`A₁ * A₂ᵀ = 0`):** -/
theorem orthogonal_adapter_frob_pythagorean_of_A {p n r₁ r₂ : ℕ}
    (α₁ α₂ : ℝ) (B₁ : Matrix (Fin p) (Fin r₁) ℝ) (A₁ : Matrix (Fin r₁) (Fin n) ℝ)
    (B₂ : Matrix (Fin p) (Fin r₂) ℝ) (A₂ : Matrix (Fin r₂) (Fin n) ℝ)
    (horth : A₁ * A₂ᵀ = 0) :
    frobSq (loraDelta α₁ B₁ A₁ + loraDelta α₂ B₂ A₂) =
      frobSq (loraDelta α₁ B₁ A₁) + frobSq (loraDelta α₂ B₂ A₂) := by
  rw [frobSq_add_eq_trace]
  have htr : ((loraDelta α₁ B₁ A₁)ᵀ * loraDelta α₂ B₂ A₂).trace = 0 := by
    rw [Matrix.trace_mul_comm]
    have hprod : loraDelta α₂ B₂ A₂ * (loraDelta α₁ B₁ A₁)ᵀ = 0 := by
      unfold loraDelta
      rw [Matrix.transpose_smul, Matrix.transpose_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
      have hA21 : A₂ * A₁ᵀ = 0 := by
        have := congrArg Matrix.transpose horth
        simpa [Matrix.transpose_mul] using this
      have hassoc : B₂ * A₂ * (A₁ᵀ * B₁ᵀ) = B₂ * (A₂ * A₁ᵀ) * B₁ᵀ := by
        simp only [Matrix.mul_assoc]
      rw [hassoc, hA21, Matrix.mul_zero, Matrix.zero_mul, smul_zero]
    rw [hprod, Matrix.trace_zero]
  rw [htr, mul_zero, add_zero]

end OrthogonalAdapterComposition

/-! ## Section 4: Spectral-Gap Persistence & Top-Eigenvector Stability Under LoRA Perturbation -/

section SpectralGapPersistence

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- **Rayleigh Spectral-Gap Top-Eigenvector Stability Under Bounded Perturbation (`ΔH`):**
wired directly to Landmark #5's `CircuitIdentifiabilityUniqueness.simple_top_eigenvalue_rayleigh_gap`!
For any symmetric base operator `H` with simple top eigenvalue `λ₁ = ev i₀` and strict spectral
gap `δ > 0` (`∀ i ≠ i₀, ev i ≤ λ₁ - δ`), and any perturbation `ΔH` with Rayleigh norm `≤ ε`
(`∀ x, |⟨x, ΔH x⟩| ≤ ε ‖x‖²`), EVERY unit vector `u'` attaining at least `u₁`'s perturbed Rayleigh
quotient satisfies **`1 - ⟨u₁, u'⟩² ≤ 2 ε / δ`**! -/
theorem lora_spectral_gap_eigenvector_stability
    {H ΔH : E →ₗ[ℝ] E} (hH : H.IsSymmetric) {n : ℕ} (hn : Module.finrank ℝ E = n)
    (i₀ : Fin n) {δ ε : ℝ} (hδ : 0 < δ)
    (hgap : ∀ i : Fin n, i ≠ i₀ → hH.eigenvalues hn i ≤ hH.eigenvalues hn i₀ - δ)
    (hΔ : ∀ x : E, |inner ℝ x (ΔH x)| ≤ ε * ‖x‖ ^ 2)
    {u' : E} (hu' : ‖u'‖ = 1)
    (hmax : inner ℝ (hH.eigenvectorBasis hn i₀) ((H + ΔH) (hH.eigenvectorBasis hn i₀)) ≤
      inner ℝ u' ((H + ΔH) u')) :
    let u₁ := hH.eigenvectorBasis hn i₀
    1 - (inner ℝ u₁ u') ^ 2 ≤ 2 * ε / δ := by
  intro u₁
  have hu₁_norm : ‖u₁‖ = 1 := (hH.eigenvectorBasis hn).orthonormal.1 i₀
  have hbase_ray : inner ℝ u₁ (H u₁) = hH.eigenvalues hn i₀ := by
    rw [hH.apply_eigenvectorBasis hn i₀, real_inner_smul_right, real_inner_self_eq_norm_sq,
      hu₁_norm]
    simp
  have hΔu₁ : -ε ≤ inner ℝ u₁ (ΔH u₁) := by
    have h := (abs_le.mp (hΔ u₁)).1
    rw [hu₁_norm, one_pow, mul_one] at h
    exact h
  have hΔu' : inner ℝ u' (ΔH u') ≤ ε := by
    have h := (abs_le.mp (hΔ u')).2
    rw [hu', one_pow, mul_one] at h
    exact h
  have hdrop : hH.eigenvalues hn i₀ - inner ℝ u' (H u') ≤ 2 * ε := by
    have h1 : inner ℝ u₁ ((H + ΔH) u₁) = inner ℝ u₁ (H u₁) + inner ℝ u₁ (ΔH u₁) := by
      simp [LinearMap.add_apply, inner_add_right]
    have h2 : inner ℝ u' ((H + ΔH) u') = inner ℝ u' (H u') + inner ℝ u' (ΔH u') := by
      simp [LinearMap.add_apply, inner_add_right]
    rw [h1, h2, hbase_ray] at hmax
    linarith
  have hray := (simple_top_eigenvalue_rayleigh_gap hH hn i₀ hδ hgap hu').1
  have hmul : δ * (1 - (inner ℝ u₁ u') ^ 2) ≤ 2 * ε := le_trans hray hdrop
  exact (le_div_iff₀' hδ).mpr hmul

/-- **Strict Top-Eigenvector Persistence Under Half-Gap LoRA Perturbation (`ε < δ / 2`):**
whenever `2 * ε < δ` (equivalently `ε < δ / 2`):
1. The perturbed top unit vector `u'` remains **strictly non-orthogonal** to `u₁`
   (`(inner ℝ u₁ u')² ≥ 1 - 2 ε / δ > 0`, hence `inner ℝ u₁ u' ≠ 0`);
2. Choosing the sign `s ∈ {1, -1}` aligning `u'` with `u₁`, its squared Euclidean rotation obeys
   **`‖s • u' - u₁‖² ≤ 4 ε / δ`**! -/
theorem lora_spectral_gap_persistence_half_gap
    {H ΔH : E →ₗ[ℝ] E} (hH : H.IsSymmetric) {n : ℕ} (hn : Module.finrank ℝ E = n)
    (i₀ : Fin n) {δ ε : ℝ} (hδ : 0 < δ) (hhalf : 2 * ε < δ)
    (hgap : ∀ i : Fin n, i ≠ i₀ → hH.eigenvalues hn i ≤ hH.eigenvalues hn i₀ - δ)
    (hΔ : ∀ x : E, |inner ℝ x (ΔH x)| ≤ ε * ‖x‖ ^ 2)
    {u' : E} (hu' : ‖u'‖ = 1)
    (hmax : inner ℝ (hH.eigenvectorBasis hn i₀) ((H + ΔH) (hH.eigenvectorBasis hn i₀)) ≤
      inner ℝ u' ((H + ΔH) u')) :
    let u₁ := hH.eigenvectorBasis hn i₀
    0 < 1 - 2 * ε / δ ∧
      1 - 2 * ε / δ ≤ (inner ℝ u₁ u') ^ 2 ∧
      inner ℝ u₁ u' ≠ 0 ∧
      ∃ s : ℝ, (s = 1 ∨ s = -1) ∧ ‖s • u' - u₁‖ ^ 2 ≤ 4 * ε / δ := by
  intro u₁
  have hstab := lora_spectral_gap_eigenvector_stability hH hn i₀ hδ hgap hΔ hu' hmax
  have hdiv_lt : 2 * ε / δ < 1 := (div_lt_one hδ).mpr hhalf
  have hpos : 0 < 1 - 2 * ε / δ := sub_pos.mpr hdiv_lt
  have hsq_ge : 1 - 2 * ε / δ ≤ (inner ℝ u₁ u') ^ 2 := by linarith
  have hne0 : inner ℝ u₁ u' ≠ 0 := by
    intro h0
    rw [h0, zero_pow two_ne_zero] at hsq_ge
    linarith
  have hu₁_norm : ‖u₁‖ = 1 := (hH.eigenvectorBasis hn).orthonormal.1 i₀
  have hcs : |inner ℝ u₁ u'| ≤ 1 := by
    have h := abs_real_inner_le_norm u₁ u'
    rwa [hu₁_norm, hu', mul_one] at h
  let s : ℝ := if 0 ≤ inner ℝ u₁ u' then 1 else -1
  have hs_cases : s = 1 ∨ s = -1 := by
    dsimp only [s]; split_ifs <;> simp
  have hs_abs : |s| = 1 := by
    rcases hs_cases with h | h <;> simp [h]
  have hs_inner : s * inner ℝ u₁ u' = |inner ℝ u₁ u'| := by
    dsimp only [s]
    split_ifs with h
    · rw [one_mul, abs_of_nonneg h]
    · rw [neg_one_mul, abs_of_neg (lt_of_not_ge h)]
  have hdist : ‖s • u' - u₁‖ ^ 2 ≤ 4 * ε / δ := by
    have heq : ‖s • u' - u₁‖ ^ 2 = 2 * (1 - |inner ℝ u₁ u'|) := by
      rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, hs_abs, hu', hu₁_norm,
        real_inner_smul_left, real_inner_comm u₁ u', hs_inner]
      ring
    have hineq : 1 - |inner ℝ u₁ u'| ≤ 1 - (inner ℝ u₁ u') ^ 2 := by
      have hnn : 0 ≤ |inner ℝ u₁ u'| := abs_nonneg _
      have hsq : |inner ℝ u₁ u'| ^ 2 = (inner ℝ u₁ u') ^ 2 := sq_abs _
      nlinarith
    rw [heq]
    have h4 : 2 * (2 * ε / δ) = 4 * ε / δ := by ring
    linarith
  exact ⟨hpos, hsq_ge, hne0, s, hs_cases, hdist⟩

/-- **Zero Eigenvector Drift Under the LoRA Firewall (`ΔH = 0`):**
when the perturbation vanishes (as certified by `pearceMatrix_loraWd_firewall`), any unit
Rayleigh maximizer `u'` equals `±u₁` identically! -/
theorem lora_firewall_zero_eigenvector_drift
    {H : E →ₗ[ℝ] E} (hH : H.IsSymmetric) {n : ℕ} (hn : Module.finrank ℝ E = n)
    (i₀ : Fin n) {δ : ℝ} (hδ : 0 < δ)
    (hgap : ∀ i : Fin n, i ≠ i₀ → hH.eigenvalues hn i ≤ hH.eigenvalues hn i₀ - δ)
    {u' : E} (hu' : ‖u'‖ = 1)
    (hmax : inner ℝ (hH.eigenvectorBasis hn i₀) (H (hH.eigenvectorBasis hn i₀)) ≤
      inner ℝ u' (H u')) :
    u' = hH.eigenvectorBasis hn i₀ ∨ u' = -(hH.eigenvectorBasis hn i₀) := by
  have hΔ : ∀ x : E, |inner ℝ x ((0 : E →ₗ[ℝ] E) x)| ≤ 0 * ‖x‖ ^ 2 := fun x => by simp
  have hmax' : inner ℝ (hH.eigenvectorBasis hn i₀) ((H + 0) (hH.eigenvectorBasis hn i₀)) ≤
      inner ℝ u' ((H + 0) u') := by simpa using hmax
  have hstab := lora_spectral_gap_eigenvector_stability hH hn i₀ hδ hgap hΔ hu' hmax'
  simp only [mul_zero, zero_div] at hstab
  have hray := (simple_top_eigenvalue_rayleigh_gap hH hn i₀ hδ hgap hu').2
  have htop : inner ℝ (hH.eigenvectorBasis hn i₀) (H (hH.eigenvectorBasis hn i₀)) =
      hH.eigenvalues hn i₀ := by
    rw [hH.apply_eigenvectorBasis hn i₀, real_inner_smul_right, real_inner_self_eq_norm_sq,
      (hH.eigenvectorBasis hn).orthonormal.1 i₀]
    simp
  have hle_top : inner ℝ u' (H u') ≤ hH.eigenvalues hn i₀ := by
    have h1 := (simple_top_eigenvalue_rayleigh_gap hH hn i₀ hδ hgap hu').1
    have hcs : |inner ℝ (hH.eigenvectorBasis hn i₀) u'| ≤ 1 := by
      have h := abs_real_inner_le_norm (hH.eigenvectorBasis hn i₀) u'
      rwa [(hH.eigenvectorBasis hn).orthonormal.1 i₀, hu', mul_one] at h
    have hsq_le : (inner ℝ (hH.eigenvectorBasis hn i₀) u') ^ 2 ≤ 1 := by
      have : |inner ℝ (hH.eigenvectorBasis hn i₀) u'| ^ 2 ≤ 1 ^ 2 :=
        sq_le_sq' (by linarith [abs_nonneg (inner ℝ (hH.eigenvectorBasis hn i₀) u')]) hcs
      simpa [sq_abs] using this
    nlinarith
  exact hray.mp (le_antisymm hle_top (by linarith))

/-- **Weyl-Style Perturbed Orthogonal Gap Persistence (`ε < δ / 2`):**
whenever `2 * ε < δ`, EVERY unit vector `z ⊥ u₁` stays strictly below `u₁`'s perturbed Rayleigh
quotient by at least `δ - 2 * ε > 0`! -/
theorem lora_perturbed_top_eigenvalue_gap_persists
    {H ΔH : E →ₗ[ℝ] E} (hH : H.IsSymmetric) {n : ℕ} (hn : Module.finrank ℝ E = n)
    (i₀ : Fin n) {δ ε : ℝ} (hδ : 0 < δ) (hhalf : 2 * ε < δ)
    (hgap : ∀ i : Fin n, i ≠ i₀ → hH.eigenvalues hn i ≤ hH.eigenvalues hn i₀ - δ)
    (hΔ : ∀ x : E, |inner ℝ x (ΔH x)| ≤ ε * ‖x‖ ^ 2)
    {z : E} (hz : ‖z‖ = 1) (horth : inner ℝ (hH.eigenvectorBasis hn i₀) z = 0) :
    let u₁ := hH.eigenvectorBasis hn i₀
    inner ℝ z ((H + ΔH) z) + (δ - 2 * ε) ≤ inner ℝ u₁ ((H + ΔH) u₁) ∧
      inner ℝ z ((H + ΔH) z) < inner ℝ u₁ ((H + ΔH) u₁) := by
  intro u₁
  have hu₁_norm : ‖u₁‖ = 1 := (hH.eigenvectorBasis hn).orthonormal.1 i₀
  have hbase_ray : inner ℝ u₁ (H u₁) = hH.eigenvalues hn i₀ := by
    rw [hH.apply_eigenvectorBasis hn i₀, real_inner_smul_right, real_inner_self_eq_norm_sq,
      hu₁_norm]
    simp
  have hz_ray := (simple_top_eigenvalue_rayleigh_gap hH hn i₀ hδ hgap hz).1
  rw [horth, zero_pow two_ne_zero, sub_zero, mul_one] at hz_ray
  have hΔu₁ : -ε ≤ inner ℝ u₁ (ΔH u₁) := by
    have h := (abs_le.mp (hΔ u₁)).1
    rw [hu₁_norm, one_pow, mul_one] at h
    exact h
  have hΔz : inner ℝ z (ΔH z) ≤ ε := by
    have h := (abs_le.mp (hΔ z)).2
    rw [hz, one_pow, mul_one] at h
    exact h
  have h1 : inner ℝ u₁ ((H + ΔH) u₁) = inner ℝ u₁ (H u₁) + inner ℝ u₁ (ΔH u₁) := by
    simp [LinearMap.add_apply, inner_add_right]
  have h2 : inner ℝ z ((H + ΔH) z) = inner ℝ z (H z) + inner ℝ z (ΔH z) := by
    simp [LinearMap.add_apply, inner_add_right]
  rw [h1, h2, hbase_ray]
  exact ⟨by linarith, by linarith⟩

end SpectralGapPersistence

end

end SequenceOptim.Editing.LoRAMergedCircuitInvariance
