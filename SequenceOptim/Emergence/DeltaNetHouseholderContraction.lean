import Mathlib
import AlgebraicInference.Foundations.ControlFlipLaw

/-!
# Gated DeltaNet & DeltaProduct Generalized Householder Contraction and Memory Laws

Machine-checked, `0 sorry` formalization of the exact 3-regime geometry, contraction boundary,
composition decay envelope, and associative-memory write/recall laws of Gated DeltaNet and
DeltaProduct state transitions (Yang et al. ICLR 2025 `arXiv:2412.06464`, Siems et al.
`DeltaProduct`, Gated DeltaNet-2 `arXiv:2605.22791`), bridged directly to
`AlgebraicInference.Foundations.ControlFlipLaw.eraseWrite`:

1. **Exact 3-Regime Generalized Householder Operator Law (`T_{α,β,k}(v) = α • (v - β ⟨k, v⟩ k)`):**
   - `deltaHouseholder_eq_eraseWrite`: literal identity with `ControlFlipLaw.eraseWrite v k β`.
   - `deltaHouseholder_self`, `deltaHouseholder_proj`, `deltaHouseholder_of_orth`,
     `deltaHouseholder_preserves_orth`, `deltaHouseholder_symmetric`: exact spectral decomposition
     (eigenvalue `1 - β` on `span{k}`, eigenvalue `+1` on `k⊥`) and self-adjointness.
   - `deltaHouseholder_norm_sq` & `gatedDeltaOp_norm_sq`:
     `‖T_{1,β,k}(v)‖² = ‖v‖² - β (2 - β) ⟨k, v⟩²`.
   - `deltaHouseholder_comp_same_key`: exact same-key semigroup law
     `T_{1,β₂,k} ∘ T_{1,β₁,k} = T_{1, β₁ + β₂ - β₁ β₂, k}`.
   - `deltaHouseholder_contractive_iff` & `deltaHouseholder_expands_outside_range`:
     `(∀ v, ‖T_{1,β,k}(v)‖ ≤ ‖v‖) ↔ 0 ≤ β ∧ β ≤ 2`, with explicit expansion witness `v = k`
     whenever `β < 0` or `β > 2`.
   - **Regime 1 (`β = 1`, Key-Erasure Projector):** `deltaHouseholder_one_idempotent`,
     `deltaHouseholder_one_annihilates`, `deltaHouseholder_one_proj_zero`,
     `deltaHouseholder_one_pythagorean`.
   - **Regime 2 (`β = 2`, Orthogonal Householder Reflection):** `deltaHouseholder_two_involutive`,
     `deltaHouseholder_two_isometry`, `deltaHouseholder_two_inner`, `deltaHouseholder_two_neg_key`,
     bundled `householderReflection : E ≃ₗᵢ[ℝ] E`, and `householder_parity_iter`
     (`T_{1,2,k}^[m] k = (-1)^m • k`, enabling state-tracking parity).
   - **Regime 3 (`0 < β < 2`, Strict Directional Contraction):** `deltaHouseholder_strict_contraction`
     (`⟨k, v⟩ ≠ 0 → ‖T_{1,β,k}(v)‖ < ‖v‖`) and `deltaHouseholder_span_norm`.

2. **Finite `DeltaProduct` Composition Contraction & Decay Envelope:**
   - `gatedDeltaOp_norm_le`: `‖T_{α,β,k}(v)‖ ≤ |α| * ‖v‖` for `‖k‖ = 1, 0 ≤ β ≤ 2`.
   - `deltaProduct_norm_le`: `‖(∏_{t=1}^m T_{α_t,β_t,k_t}) v‖ ≤ (∏ |α_t|) * ‖v‖`.
   - `deltaProduct_contractive`, `deltaProduct_isometric_of_householder`,
     `deltaProduct_orthogonal_invariant`.

3. **Exact Associative-Memory State Update & Write-and-Recall Laws:**
   - Linear operator form `deltaMemUpdate α β k val S`:
     `deltaMemUpdate_recall_key` (`S' k = (α (1 - β)) • S k + β • val`),
     `deltaMemUpdate_exact_overwrite` (`β = 1 → S' k = val`),
     `deltaMemUpdate_reflection_update` (`α = 1, β = 2 → S' k = 2 • val - S k`),
     `deltaMemUpdate_zero_crosstalk` (`⟨k, q⟩ = 0 → S' q = α • S q`),
     and `deltaMemMultiWrite_orthonormal_recall` (interference-free exact recall across arbitrary
     sequences of pairwise-orthogonal unit keys at `α = 1, β = 1`).
   - Explicit finite-dimensional matrix form `deltaMemMatrixUpdate`
     (`S' = α • S * (1 - β • k kᵀ) + β • val kᵀ`) with `deltaMemMatrixUpdate_mulVec_key`,
     `deltaMemMatrixUpdate_mulVec_overwrite`, and `deltaMemMatrixUpdate_mulVec_orth`.

Extent: pure `NO DATA` / `law` (arbitrary real inner-product spaces `E`, arbitrary normed vector
spaces `F`, arbitrary finite step sequences and matrix dimensions; zero stored weights or fixtures).
-/

namespace SequenceOptim.Emergence.DeltaNetHouseholderContraction

open scoped BigOperators Matrix
open VerificationKernel.Foundations.DecisionContracts.ControlFlipLaw
open AlgebraicInference.Foundations.ControlFlipLaw

/-! ### 1. Exact 3-Regime Generalized Householder / DeltaNet Operator Law -/

section HouseholderOperator

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Un-gated generalized Householder / DeltaNet transition operator `T_{1,β,k}(v) = v - β ⟨k, v⟩ k`. -/
noncomputable def deltaHouseholder (β : ℝ) (k v : E) : E :=
  v - (β * inner ℝ k v) • k

/-- Gated DeltaNet transition operator `T_{α,β,k}(v) = α • (v - β ⟨k, v⟩ k)`. -/
noncomputable def gatedDeltaOp (α β : ℝ) (k v : E) : E :=
  α • deltaHouseholder β k v

/-- Exact identification with `ControlFlipLaw.eraseWrite`: `T_{1,β,k}(v) = eraseWrite v k β`. -/
theorem deltaHouseholder_eq_eraseWrite (β : ℝ) (k v : E) :
    deltaHouseholder β k v = eraseWrite v k β :=
  rfl

/-- `deltaHouseholder β k` as a linear endomorphism `E →ₗ[ℝ] E`. -/
noncomputable def deltaHouseholderLM (β : ℝ) (k : E) : E →ₗ[ℝ] E where
  toFun := deltaHouseholder β k
  map_add' u v := by
    simp only [deltaHouseholder, inner_add_right, mul_add, add_smul]
    abel
  map_smul' c v := by
    simp only [deltaHouseholder, real_inner_smul_right, RingHom.id_apply, smul_sub]
    congr 1
    rw [smul_smul]
    congr 1
    ring

/-- `gatedDeltaOp α β k` as a linear endomorphism `E →ₗ[ℝ] E`. -/
noncomputable def gatedDeltaLM (α β : ℝ) (k : E) : E →ₗ[ℝ] E :=
  α • deltaHouseholderLM β k

@[simp]
theorem deltaHouseholder_zero (k v : E) : deltaHouseholder 0 k v = v := by
  simp [deltaHouseholder]

/-- Self-adjointness of `deltaHouseholder β k`. -/
theorem deltaHouseholder_symmetric (β : ℝ) (k u v : E) :
    inner ℝ u (deltaHouseholder β k v) = inner ℝ (deltaHouseholder β k u) v := by
  unfold deltaHouseholder
  rw [inner_sub_right, inner_sub_left, real_inner_smul_right, real_inner_smul_left,
    real_inner_comm u k]
  ring

/-- Eigenvalue `1 - β` along unit key `k`: `T_{1,β,k}(k) = (1 - β) • k`. -/
theorem deltaHouseholder_self (β : ℝ) {k : E} (hk : ‖k‖ = 1) :
    deltaHouseholder β k k = (1 - β) • k := by
  unfold deltaHouseholder
  rw [real_inner_self_eq_norm_sq, hk]
  simp only [one_pow, mul_one, sub_smul, one_smul]

/-- Key-direction projection scales by `1 - β` (bridged directly to `ControlFlipLaw.eraseWrite_proj`). -/
theorem deltaHouseholder_proj (β : ℝ) {k : E} (hk : ‖k‖ = 1) (v : E) :
    inner ℝ k (deltaHouseholder β k v) = (1 - β) * inner ℝ k v :=
  eraseWrite_proj v k β hk

/-- Eigenvalue `+1` on `k⊥`: every vector orthogonal to `k` is fixed identically. -/
theorem deltaHouseholder_of_orth (β : ℝ) {k v : E} (hv : inner ℝ k v = 0) :
    deltaHouseholder β k v = v := by
  simp [deltaHouseholder, hv]

/-- Preserves every `k`-orthogonal projection (bridged directly to `ControlFlipLaw.eraseWrite_preserves_orth`). -/
theorem deltaHouseholder_preserves_orth (β : ℝ) {k u : E} (hu : inner ℝ k u = 0) (v : E) :
    inner ℝ u (deltaHouseholder β k v) = inner ℝ u v :=
  eraseWrite_preserves_orth v k u β hu

/-- Exact same-key semigroup composition law:
`T_{1,β₂,k}(T_{1,β₁,k}(v)) = T_{1, β₁ + β₂ - β₁ * β₂, k}(v)`. -/
theorem deltaHouseholder_comp_same_key (β₁ β₂ : ℝ) {k : E} (hk : ‖k‖ = 1) (v : E) :
    deltaHouseholder β₂ k (deltaHouseholder β₁ k v) =
      deltaHouseholder (β₁ + β₂ - β₁ * β₂) k v := by
  unfold deltaHouseholder
  rw [show inner ℝ k (v - (β₁ * inner ℝ k v) • k) = (1 - β₁) * inner ℝ k v from
    deltaHouseholder_proj β₁ hk v]
  have hcomb :
      (β₁ * inner ℝ k v) • k + (β₂ * ((1 - β₁) * inner ℝ k v)) • k =
        ((β₁ + β₂ - β₁ * β₂) * inner ℝ k v) • k := by
    rw [← add_smul]
    congr 1
    ring
  rw [sub_sub, hcomb]

/-- **Exact Norm-Squared Identity:**
For `‖k‖ = 1`, `‖T_{1,β,k}(v)‖² = ‖v‖² - β (2 - β) ⟨k, v⟩²`. -/
theorem deltaHouseholder_norm_sq (β : ℝ) {k : E} (hk : ‖k‖ = 1) (v : E) :
    ‖deltaHouseholder β k v‖ ^ 2 = ‖v‖ ^ 2 - β * (2 - β) * (inner ℝ k v) ^ 2 := by
  unfold deltaHouseholder
  rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, hk, mul_one,
    real_inner_smul_right, real_inner_comm v k, sq_abs]
  ring

/-- Gated norm-squared identity:
`‖T_{α,β,k}(v)‖² = α² * (‖v‖² - β (2 - β) ⟨k, v⟩²)`. -/
theorem gatedDeltaOp_norm_sq (α β : ℝ) {k : E} (hk : ‖k‖ = 1) (v : E) :
    ‖gatedDeltaOp α β k v‖ ^ 2 = α ^ 2 * (‖v‖ ^ 2 - β * (2 - β) * (inner ℝ k v) ^ 2) := by
  unfold gatedDeltaOp
  rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, deltaHouseholder_norm_sq β hk v]

/-- **Sharp Contraction `iff` Law:**
For any unit key `k`, `T_{1,β,k}` is contractive (`∀ v, ‖T_{1,β,k}(v)‖ ≤ ‖v‖`)
**if and only if** `0 ≤ β ∧ β ≤ 2`. -/
theorem deltaHouseholder_contractive_iff (β : ℝ) {k : E} (hk : ‖k‖ = 1) :
    (∀ v : E, ‖deltaHouseholder β k v‖ ≤ ‖v‖) ↔ 0 ≤ β ∧ β ≤ 2 := by
  constructor
  · intro hcon
    have hk_le := hcon k
    rw [deltaHouseholder_self β hk, norm_smul, Real.norm_eq_abs, hk, mul_one] at hk_le
    rw [abs_le] at hk_le
    constructor <;> linarith
  · rintro ⟨h0, h2⟩ v
    have hsq : ‖deltaHouseholder β k v‖ ^ 2 ≤ ‖v‖ ^ 2 := by
      rw [deltaHouseholder_norm_sq β hk v]
      have hterm : 0 ≤ β * (2 - β) * (inner ℝ k v) ^ 2 :=
        mul_nonneg (mul_nonneg h0 (by linarith)) (sq_nonneg _)
      linarith
    have h1 := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at h1

/-- **Strict Expansion Outside `[0, 2]`:** Whenever `β < 0` or `2 < β`, `v = k` witnesses strict
norm expansion `‖k‖ < ‖T_{1,β,k}(k)‖`. -/
theorem deltaHouseholder_expands_outside_range (β : ℝ) {k : E} (hk : ‖k‖ = 1)
    (hout : β < 0 ∨ 2 < β) :
    ‖k‖ < ‖deltaHouseholder β k k‖ := by
  rw [deltaHouseholder_self β hk, norm_smul, Real.norm_eq_abs, hk, mul_one]
  rcases hout with hlt | hgt
  · rw [abs_of_pos (by linarith)]; linarith
  · rw [abs_of_neg (by linarith)]; linarith

/-! #### Regime 1 (`β = 1`): Exact Idempotent Key-Erasure Projector -/

theorem deltaHouseholder_one_idempotent {k : E} (hk : ‖k‖ = 1) (v : E) :
    deltaHouseholder 1 k (deltaHouseholder 1 k v) = deltaHouseholder 1 k v := by
  rw [deltaHouseholder_comp_same_key 1 1 hk v]
  norm_num

theorem deltaHouseholder_one_annihilates {k : E} (hk : ‖k‖ = 1) :
    deltaHouseholder 1 k k = 0 := by
  rw [deltaHouseholder_self 1 hk]
  simp

theorem deltaHouseholder_one_proj_zero {k : E} (hk : ‖k‖ = 1) (v : E) :
    inner ℝ k (deltaHouseholder 1 k v) = 0 :=
  eraseWrite_annihilates v k hk

theorem deltaHouseholder_one_pythagorean {k : E} (hk : ‖k‖ = 1) (v : E) :
    ‖v‖ ^ 2 = ‖deltaHouseholder 1 k v‖ ^ 2 + (inner ℝ k v) ^ 2 := by
  rw [deltaHouseholder_norm_sq 1 hk v]
  ring

/-! #### Regime 2 (`β = 2`): Exact Orthogonal Householder Reflection & Parity Tracking -/

theorem deltaHouseholder_two_involutive {k : E} (hk : ‖k‖ = 1) (v : E) :
    deltaHouseholder 2 k (deltaHouseholder 2 k v) = v := by
  rw [deltaHouseholder_comp_same_key 2 2 hk v]
  norm_num

theorem deltaHouseholder_two_isometry {k : E} (hk : ‖k‖ = 1) (v : E) :
    ‖deltaHouseholder 2 k v‖ = ‖v‖ := by
  have hsq : ‖deltaHouseholder 2 k v‖ ^ 2 = ‖v‖ ^ 2 := by
    rw [deltaHouseholder_norm_sq 2 hk v]; ring
  have h := congrArg Real.sqrt hsq
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at h

theorem deltaHouseholder_two_inner {k : E} (hk : ‖k‖ = 1) (u v : E) :
    inner ℝ (deltaHouseholder 2 k u) (deltaHouseholder 2 k v) = inner ℝ u v := by
  rw [← deltaHouseholder_symmetric 2 k u (deltaHouseholder 2 k v),
    deltaHouseholder_two_involutive hk v]

theorem deltaHouseholder_two_neg_key {k : E} (hk : ‖k‖ = 1) :
    deltaHouseholder 2 k k = -k := by
  rw [deltaHouseholder_self 2 hk]
  norm_num

/-- Bundled exact orthogonal Householder reflection `E ≃ₗᵢ[ℝ] E` at `β = 2`. -/
noncomputable def householderReflection (k : E) (hk : ‖k‖ = 1) : E ≃ₗᵢ[ℝ] E where
  toLinearEquiv :=
    { toFun := deltaHouseholder 2 k
      invFun := deltaHouseholder 2 k
      left_inv := deltaHouseholder_two_involutive hk
      right_inv := deltaHouseholder_two_involutive hk
      map_add' := (deltaHouseholderLM 2 k).map_add'
      map_smul' := (deltaHouseholderLM 2 k).map_smul' }
  norm_map' := deltaHouseholder_two_isometry hk

/-- **Parity State-Tracking Corollary:** Iterating the `β = 2` Householder reflection `m` times
along key `k` yields exact alternating parity `(-1)^m • k`. -/
theorem householder_parity_iter {k : E} (hk : ‖k‖ = 1) :
    ∀ m : ℕ, ((deltaHouseholder 2 k)^[m]) k = (-1 : ℝ) ^ m • k
  | 0 => by simp
  | m + 1 => by
      rw [Function.iterate_succ_apply', householder_parity_iter hk m]
      change deltaHouseholderLM 2 k ((-1 : ℝ) ^ m • k) = (-1 : ℝ) ^ (m + 1) • k
      rw [map_smul]
      change (-1 : ℝ) ^ m • deltaHouseholder 2 k k = (-1 : ℝ) ^ (m + 1) • k
      rw [deltaHouseholder_two_neg_key hk, smul_neg, ← neg_smul, pow_succ]
      congr 1
      ring

/-! #### Regime 3 (`0 < β < 2`): Strict Directional Contraction -/

/-- For `0 < β < 2`, every vector with nonzero projection along unit key `k` contracts strictly. -/
theorem deltaHouseholder_strict_contraction {β : ℝ} (hβ0 : 0 < β) (hβ2 : β < 2)
    {k v : E} (hk : ‖k‖ = 1) (hkv : inner ℝ k v ≠ 0) :
    ‖deltaHouseholder β k v‖ < ‖v‖ := by
  have hsq : ‖deltaHouseholder β k v‖ ^ 2 < ‖v‖ ^ 2 := by
    rw [deltaHouseholder_norm_sq β hk v]
    have hpos : 0 < β * (2 - β) * (inner ℝ k v) ^ 2 :=
      mul_pos (mul_pos hβ0 (by linarith)) (sq_pos_of_ne_zero hkv)
    linarith
  have hsqrt := Real.sqrt_lt_sqrt (sq_nonneg _) hsq
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at hsqrt

/-- Exact scaling factor `|1 - β|` on `span{k}` (with `|1 - β| < 1` whenever `0 < β < 2`). -/
theorem deltaHouseholder_span_norm (β c : ℝ) {k : E} (hk : ‖k‖ = 1) :
    ‖deltaHouseholder β k (c • k)‖ = |1 - β| * ‖c • k‖ := by
  change ‖deltaHouseholderLM β k (c • k)‖ = |1 - β| * ‖c • k‖
  rw [map_smul]
  change ‖c • deltaHouseholder β k k‖ = |1 - β| * ‖c • k‖
  rw [deltaHouseholder_self β hk, norm_smul, norm_smul, norm_smul, Real.norm_eq_abs,
    Real.norm_eq_abs, hk]
  ring

end HouseholderOperator

/-! ### 2. Finite `DeltaProduct` Composition Contraction & Decay Envelope -/

section DeltaProductComposition

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Single Gated DeltaNet transition step `(α, β, k)`. -/
structure DeltaStep (E : Type*) where
  alpha : ℝ
  beta : ℝ
  key : E

/-- Finite `DeltaProduct` composition `v ↦ (∏_{t=1}^m T_{α_t,β_t,k_t}) v` applied left-to-right. -/
noncomputable def deltaProduct (steps : List (DeltaStep E)) (v : E) : E :=
  steps.foldl (fun acc s => gatedDeltaOp s.alpha s.beta s.key acc) v

theorem gatedDeltaOp_norm_le {α β : ℝ} {k : E} (hk : ‖k‖ = 1)
    (hβ0 : 0 ≤ β) (hβ2 : β ≤ 2) (v : E) :
    ‖gatedDeltaOp α β k v‖ ≤ |α| * ‖v‖ := by
  unfold gatedDeltaOp
  rw [norm_smul, Real.norm_eq_abs]
  exact mul_le_mul_of_nonneg_left
    ((deltaHouseholder_contractive_iff β hk).mpr ⟨hβ0, hβ2⟩ v) (abs_nonneg α)

/-- **Finite `DeltaProduct` Decay Envelope:**
Whenever every step has unit key `‖k_t‖ = 1` and `0 ≤ β_t ≤ 2`,
`‖deltaProduct steps v‖ ≤ (∏ |α_t|) * ‖v‖`. -/
theorem deltaProduct_norm_le :
    ∀ (steps : List (DeltaStep E))
      (_hsteps : ∀ s ∈ steps, ‖s.key‖ = 1 ∧ 0 ≤ s.beta ∧ s.beta ≤ 2) (v : E),
      ‖deltaProduct steps v‖ ≤ (steps.map (fun s => |s.alpha|)).prod * ‖v‖
  | [], _, v => by simp [deltaProduct]
  | s :: tl, hsteps, v => by
      have hs := hsteps s (List.mem_cons_self ..)
      have htl : ∀ s' ∈ tl, ‖s'.key‖ = 1 ∧ 0 ≤ s'.beta ∧ s'.beta ≤ 2 :=
        fun s' hs' => hsteps s' (List.mem_cons_of_mem s hs')
      have hih := deltaProduct_norm_le tl htl (gatedDeltaOp s.alpha s.beta s.key v)
      have hstep := gatedDeltaOp_norm_le (α := s.alpha) hs.1 hs.2.1 hs.2.2 v
      have hprod_nonneg : 0 ≤ (tl.map (fun s' => |s'.alpha|)).prod :=
        List.prod_nonneg (fun x hx => by
          rcases List.mem_map.mp hx with ⟨s', _, rfl⟩
          exact abs_nonneg _)
      calc ‖deltaProduct (s :: tl) v‖
          = ‖deltaProduct tl (gatedDeltaOp s.alpha s.beta s.key v)‖ := rfl
        _ ≤ (tl.map (fun s' => |s'.alpha|)).prod * ‖gatedDeltaOp s.alpha s.beta s.key v‖ := hih
        _ ≤ (tl.map (fun s' => |s'.alpha|)).prod * (|s.alpha| * ‖v‖) :=
            mul_le_mul_of_nonneg_left hstep hprod_nonneg
        _ = ((s :: tl).map (fun s' => |s'.alpha|)).prod * ‖v‖ := by
            simp only [List.map_cons, List.prod_cons]
            ring

/-- **Contractive `DeltaProduct` Corollary:** If additionally `|α_t| ≤ 1` for every step, then
`‖deltaProduct steps v‖ ≤ ‖v‖`. -/
theorem deltaProduct_contractive (steps : List (DeltaStep E))
    (hsteps : ∀ s ∈ steps, ‖s.key‖ = 1 ∧ 0 ≤ s.beta ∧ s.beta ≤ 2 ∧ |s.alpha| ≤ 1) (v : E) :
    ‖deltaProduct steps v‖ ≤ ‖v‖ := by
  have hprod_le : (steps.map (fun s => |s.alpha|)).prod ≤ 1 := by
    induction steps with
    | nil => simp
    | cons s tl ih =>
        have hs := (hsteps s (List.mem_cons_self ..)).2.2.2
        have htl := ih (fun s' hs' => hsteps s' (List.mem_cons_of_mem s hs'))
        have htl_nonneg : 0 ≤ (tl.map (fun s' => |s'.alpha|)).prod :=
          List.prod_nonneg (fun x hx => by
            rcases List.mem_map.mp hx with ⟨s', _, rfl⟩
            exact abs_nonneg _)
        simp only [List.map_cons, List.prod_cons]
        nlinarith [abs_nonneg s.alpha]
  have h1 := deltaProduct_norm_le steps
    (fun s hs => ⟨(hsteps s hs).1, (hsteps s hs).2.1, (hsteps s hs).2.2.1⟩) v
  calc ‖deltaProduct steps v‖
      ≤ (steps.map (fun s => |s.alpha|)).prod * ‖v‖ := h1
    _ ≤ 1 * ‖v‖ := mul_le_mul_of_nonneg_right hprod_le (norm_nonneg v)
    _ = ‖v‖ := one_mul _

/-- **Isometric Householder `DeltaProduct`:** Any finite product of unit-gate `β = 2` Householder
reflections (`|α_t| = 1, β_t = 2`) is an exact Euclidean isometry (`‖P v‖ = ‖v‖`). -/
theorem deltaProduct_isometric_of_householder :
    ∀ (steps : List (DeltaStep E))
      (_hsteps : ∀ s ∈ steps, ‖s.key‖ = 1 ∧ |s.alpha| = 1 ∧ s.beta = 2) (v : E),
      ‖deltaProduct steps v‖ = ‖v‖
  | [], _, v => rfl
  | s :: tl, hsteps, v => by
      have hs := hsteps s (List.mem_cons_self ..)
      have htl : ∀ s' ∈ tl, ‖s'.key‖ = 1 ∧ |s'.alpha| = 1 ∧ s'.beta = 2 :=
        fun s' hs' => hsteps s' (List.mem_cons_of_mem s hs')
      have hih := deltaProduct_isometric_of_householder tl htl (gatedDeltaOp s.alpha s.beta s.key v)
      have hstep : ‖gatedDeltaOp s.alpha s.beta s.key v‖ = ‖v‖ := by
        unfold gatedDeltaOp
        rw [norm_smul, Real.norm_eq_abs, hs.2.1, one_mul, hs.2.2,
          deltaHouseholder_two_isometry hs.1 v]
      exact hih.trans hstep

/-- **Orthogonal-Subspace Preservation Across `DeltaProduct`:** Any vector `v` orthogonal to every
step's key scales purely by the cumulative gate `∏ α_t`. -/
theorem deltaProduct_orthogonal_invariant :
    ∀ (steps : List (DeltaStep E)) (v : E) (_horth : ∀ s ∈ steps, inner ℝ s.key v = 0),
      deltaProduct steps v = (steps.map (fun s => s.alpha)).prod • v
  | [], v, _ => by simp [deltaProduct]
  | s :: tl, v, horth => by
      have hs : inner ℝ s.key v = 0 := horth s (List.mem_cons_self ..)
      have hstep : gatedDeltaOp s.alpha s.beta s.key v = s.alpha • v := by
        rw [gatedDeltaOp, deltaHouseholder_of_orth s.beta hs]
      have htl_orth : ∀ s' ∈ tl, inner ℝ s'.key (s.alpha • v) = 0 := by
        intro s' hs'
        rw [real_inner_smul_right, horth s' (List.mem_cons_of_mem s hs'), mul_zero]
      calc deltaProduct (s :: tl) v
          = deltaProduct tl (s.alpha • v) := by rw [deltaProduct, List.foldl_cons, hstep]; rfl
        _ = (tl.map (fun s' => s'.alpha)).prod • (s.alpha • v) :=
            deltaProduct_orthogonal_invariant tl (s.alpha • v) htl_orth
        _ = ((s :: tl).map (fun s' => s'.alpha)).prod • v := by
            simp only [List.map_cons, List.prod_cons, smul_smul]
            congr 1
            ring

end DeltaProductComposition

/-! ### 3. Associative-Memory State Update, Write-and-Recall & Matrix Form -/

section AssociativeMemory

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Gated DeltaNet associative-memory state update `S' = S ∘ T_{α,β,k} + β ⟨k, ·⟩ • val`
(in matrix notation, `S' = S (α (I - β k kᵀ)) + β val kᵀ`). -/
noncomputable def deltaMemUpdate (α β : ℝ) (k : E) (val : F) (S : E →ₗ[ℝ] F) : E →ₗ[ℝ] F where
  toFun q := S (gatedDeltaOp α β k q) + (β * inner ℝ k q) • val
  map_add' q₁ q₂ := by
    have hlin : gatedDeltaOp α β k (q₁ + q₂) = gatedDeltaOp α β k q₁ + gatedDeltaOp α β k q₂ :=
      (gatedDeltaLM α β k).map_add q₁ q₂
    rw [hlin, map_add, inner_add_right, mul_add, add_smul]
    abel
  map_smul' c q := by
    have hlin : gatedDeltaOp α β k (c • q) = c • gatedDeltaOp α β k q :=
      (gatedDeltaLM α β k).map_smul c q
    rw [hlin, map_smul, real_inner_smul_right, RingHom.id_apply, smul_add, smul_smul]
    congr 2
    ring

/-- **Exact Write-and-Recall Identity:** Querying `S'` on the written unit key `k` yields
`S' k = (α * (1 - β)) • S k + β • val`. -/
theorem deltaMemUpdate_recall_key (α β : ℝ) {k : E} (hk : ‖k‖ = 1) (val : F) (S : E →ₗ[ℝ] F) :
    deltaMemUpdate α β k val S k = (α * (1 - β)) • S k + β • val := by
  change S (α • deltaHouseholder β k k) + (β * inner ℝ k k) • val =
    (α * (1 - β)) • S k + β • val
  rw [deltaHouseholder_self β hk, smul_smul, map_smul, real_inner_self_eq_norm_sq, hk]
  simp

/-- Un-gated (`α = 1`) write-and-recall convex/affine blend: `S' k = (1 - β) • S k + β • val`. -/
theorem deltaMemUpdate_recall_key_ungated (β : ℝ) {k : E} (hk : ‖k‖ = 1) (val : F) (S : E →ₗ[ℝ] F) :
    deltaMemUpdate 1 β k val S k = (1 - β) • S k + β • val := by
  rw [deltaMemUpdate_recall_key 1 β hk val S, one_mul]

/-- **Exact Single-Step Overwrite (`β = 1`):** `S' k = val` identically, completely erasing the
previous memory value `S k` for any decay `α`. -/
theorem deltaMemUpdate_exact_overwrite (α : ℝ) {k : E} (hk : ‖k‖ = 1) (val : F) (S : E →ₗ[ℝ] F) :
    deltaMemUpdate α 1 k val S k = val := by
  rw [deltaMemUpdate_recall_key α 1 hk val S]
  simp

/-- **Exact Reflection Update (`α = 1, β = 2`):** `S' k = 2 • val - S k` (Householder reflection
of `S k` across `val`). -/
theorem deltaMemUpdate_reflection_update {k : E} (hk : ‖k‖ = 1) (val : F) (S : E →ₗ[ℝ] F) :
    deltaMemUpdate 1 2 k val S k = (2 : ℝ) • val - S k := by
  rw [deltaMemUpdate_recall_key 1 2 hk val S]
  have h1 : (1 : ℝ) * (1 - 2) = -1 := by norm_num
  rw [h1, neg_one_smul]
  abel

/-- **Exact Zero Cross-Talk on Orthogonal Keys:** For any query `q ⊥ k`, the write to `k` adds
zero interference: `S' q = α • S q` (and `S' q = S q` at `α = 1`). -/
theorem deltaMemUpdate_zero_crosstalk (α β : ℝ) {k q : E} (hq : inner ℝ k q = 0)
    (val : F) (S : E →ₗ[ℝ] F) :
    deltaMemUpdate α β k val S q = α • S q := by
  change S (α • deltaHouseholder β k q) + (β * inner ℝ k q) • val = α • S q
  rw [deltaHouseholder_of_orth β hq, hq, mul_zero, zero_smul, add_zero, map_smul]

/-- Sequential un-gated `β = 1` exact-overwrite memory writes over a list of `(key, value)` pairs. -/
noncomputable def deltaMemMultiWrite (writes : List (E × F)) (S₀ : E →ₗ[ℝ] F) : E →ₗ[ℝ] F :=
  writes.foldl (fun S kv => deltaMemUpdate 1 1 kv.1 kv.2 S) S₀

/-- **Interference-Free Orthonormal Multi-Write Exact Recall:**
Writing any list of pairwise-orthogonal unit keys `(k_i, val_i)` at `α = 1, β = 1` achieves exact
zero-crosstalk recall `S_final (k_i) = val_i` for every written key! -/
theorem deltaMemMultiWrite_orthonormal_recall :
    ∀ (writes : List (E × F)) (S₀ : E →ₗ[ℝ] F)
      (_hunit : ∀ kv ∈ writes, ‖kv.1‖ = 1)
      (_horth : writes.Pairwise (fun a b => inner ℝ a.1 b.1 = 0))
      (kv : E × F) (_hmem : kv ∈ writes),
      deltaMemMultiWrite writes S₀ kv.1 = kv.2
  | [], _, _, _, _, hmem => by cases hmem
  | hd :: tl, S₀, hunit, horth, kv, hmem => by
      have hhd_unit : ‖hd.1‖ = 1 := hunit hd (List.mem_cons_self ..)
      have htl_unit : ∀ p ∈ tl, ‖p.1‖ = 1 := fun p hp => hunit p (List.mem_cons_of_mem hd hp)
      rw [List.pairwise_cons] at horth
      rcases List.mem_cons.mp hmem with rfl | htl_mem
      · have hpreserve : ∀ (ls : List (E × F)) (S : E →ₗ[ℝ] F),
            (∀ p ∈ ls, inner ℝ p.1 kv.1 = 0) →
            deltaMemMultiWrite ls S kv.1 = S kv.1 := by
          intro ls
          induction ls with
          | nil => intro S _; rfl
          | cons a as ih =>
              intro S hls
              have ha : inner ℝ a.1 kv.1 = 0 := hls a (List.mem_cons_self ..)
              have has : ∀ p ∈ as, inner ℝ p.1 kv.1 = 0 :=
                fun p hp => hls p (List.mem_cons_of_mem a hp)
              change deltaMemMultiWrite as (deltaMemUpdate 1 1 a.1 a.2 S) kv.1 = S kv.1
              rw [ih _ has, deltaMemUpdate_zero_crosstalk 1 1 ha a.2 S, one_smul]
        change deltaMemMultiWrite tl (deltaMemUpdate 1 1 kv.1 kv.2 S₀) kv.1 = kv.2
        rw [hpreserve tl _ (fun p hp => by rw [real_inner_comm]; exact horth.1 p hp),
          deltaMemUpdate_exact_overwrite 1 hhd_unit kv.2 S₀]
      · change deltaMemMultiWrite tl (deltaMemUpdate 1 1 hd.1 hd.2 S₀) kv.1 = kv.2
        exact deltaMemMultiWrite_orthonormal_recall tl (deltaMemUpdate 1 1 hd.1 hd.2 S₀)
          htl_unit horth.2 kv htl_mem

end AssociativeMemory

/-! ### 4. Explicit Finite-Dimensional Matrix Form (`S' = α S (I - β k kᵀ) + β val kᵀ`) -/

section MatrixForm

/-- Explicit matrix Gated DeltaNet state update
`S' = α • S * (1 - β • (k ⊗ k)) + β • (val ⊗ k)`. -/
def deltaMemMatrixUpdate {dv dk : ℕ} (α β : ℝ) (k : Fin dk → ℝ) (val : Fin dv → ℝ)
    (S : Matrix (Fin dv) (Fin dk) ℝ) : Matrix (Fin dv) (Fin dk) ℝ :=
  (α • S) * (1 - β • Matrix.vecMulVec k k) + β • Matrix.vecMulVec val k

private theorem vecMulVec_mulVec_eq {m n : ℕ} (u : Fin m → ℝ) (v q : Fin n → ℝ) :
    (Matrix.vecMulVec u v).mulVec q = (v ⬝ᵥ q) • u := by
  ext i
  simp only [Matrix.mulVec, dotProduct, Matrix.vecMulVec_apply, Pi.smul_apply, smul_eq_mul]
  calc ∑ j : Fin n, u i * v j * q j
      = ∑ j : Fin n, (v j * q j) * u i :=
        Finset.sum_congr rfl (fun j _ => by ring)
    _ = (∑ j : Fin n, v j * q j) * u i := (Finset.sum_mul _ _ _).symm

/-- Matrix write-and-recall identity on unit key `k` (`k ⬝ᵥ k = 1`):
`S' *ᵥ k = (α * (1 - β)) • (S *ᵥ k) + β • val`. -/
theorem deltaMemMatrixUpdate_mulVec_key {dv dk : ℕ} (α β : ℝ) (k : Fin dk → ℝ)
    (hk : k ⬝ᵥ k = 1) (val : Fin dv → ℝ) (S : Matrix (Fin dv) (Fin dk) ℝ) :
    (deltaMemMatrixUpdate α β k val S).mulVec k = (α * (1 - β)) • (S.mulVec k) + β • val := by
  unfold deltaMemMatrixUpdate
  rw [Matrix.add_mulVec, ← Matrix.mulVec_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec,
    Matrix.smul_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec,
    vecMulVec_mulVec_eq, vecMulVec_mulVec_eq, hk, one_smul]
  have hsub : k - β • k = (1 - β) • k := by rw [sub_smul, one_smul]
  rw [hsub, Matrix.mulVec_smul, smul_smul, one_smul]

/-- Matrix exact single-step overwrite at `β = 1`: `S' *ᵥ k = val`. -/
theorem deltaMemMatrixUpdate_mulVec_overwrite {dv dk : ℕ} (α : ℝ) (k : Fin dk → ℝ)
    (hk : k ⬝ᵥ k = 1) (val : Fin dv → ℝ) (S : Matrix (Fin dv) (Fin dk) ℝ) :
    (deltaMemMatrixUpdate α 1 k val S).mulVec k = val := by
  rw [deltaMemMatrixUpdate_mulVec_key α 1 k hk val S]
  simp

/-- Matrix zero cross-talk on orthogonal queries (`k ⬝ᵥ q = 0`): `S' *ᵥ q = α • (S *ᵥ q)`. -/
theorem deltaMemMatrixUpdate_mulVec_orth {dv dk : ℕ} (α β : ℝ) (k q : Fin dk → ℝ)
    (hq : k ⬝ᵥ q = 0) (val : Fin dv → ℝ) (S : Matrix (Fin dv) (Fin dk) ℝ) :
    (deltaMemMatrixUpdate α β k val S).mulVec q = α • (S.mulVec q) := by
  unfold deltaMemMatrixUpdate
  rw [Matrix.add_mulVec, ← Matrix.mulVec_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec,
    Matrix.smul_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec,
    vecMulVec_mulVec_eq, vecMulVec_mulVec_eq, hq]
  simp

end MatrixForm

end SequenceOptim.Emergence.DeltaNetHouseholderContraction
