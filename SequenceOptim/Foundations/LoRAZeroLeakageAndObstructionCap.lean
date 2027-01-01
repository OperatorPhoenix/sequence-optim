import Mathlib

/-!
# Full-Column-Rank LoRA Zero-Leakage Reduction & Rank-`r` Gluing Obstruction Cap

Proves full-column-rank null-space reduction (`B * A * K₀ = 0 ↔ A * K₀ = 0` and `GL(r)` invariance)
together with the rank-`r` `H¹`/`H⁰` change caps (`lora_rank_r_H1_change_le`,
`lora_rank_r_H0_change_le`, `lora_rank_r_obstruction_survives`, `lora_matrix_cokernel_cap`).
-/

namespace SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap

set_option autoImplicit false

open Matrix

section ZeroLeakageReduction

/-- **Full-Column-Rank LoRA Zero-Leakage Reduction:**
When `B : Matrix (Fin m) (Fin r) ℝ` has trivial kernel (full column rank `r`), the preserved-key
zero-leakage constraint `B * A * K₀ = 0` reduces **equivalently** to `A * K₀ = 0`! -/
theorem lora_zero_leakage_iff_A_zero_leakage {m r n p : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (K₀ : Matrix (Fin n) (Fin p) ℝ)
    (hinj : ∀ v : Fin r → ℝ, B.mulVec v = 0 → v = 0) :
    B * A * K₀ = 0 ↔ A * K₀ = 0 := by
  refine ⟨fun hzero => ?_, fun hA => by rw [Matrix.mul_assoc, hA, Matrix.mul_zero]⟩
  ext i j
  have hcol : B.mulVec (fun k => (A * K₀) k j) = 0 := by
    ext l
    have hl := congrFun (congrFun hzero l) j
    rw [Matrix.mul_assoc] at hl
    simpa [Matrix.mulVec, dotProduct, Matrix.mul_apply] using hl
  exact congrFun (hinj _ hcol) i

/-- Transpose / left-nullspace form (`K₀ᵀ * (B * A)ᵀ = 0 ↔ K₀ᵀ * Aᵀ = 0`), matching
`ExactGramEditDichotomy`'s `K₀ᵀ Δw = 0` convention. -/
theorem lora_left_nullspace_iff {m r n p : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (K₀ : Matrix (Fin n) (Fin p) ℝ)
    (hinj : ∀ v : Fin r → ℝ, B.mulVec v = 0 → v = 0) :
    K₀.transpose * (B * A).transpose = 0 ↔ K₀.transpose * A.transpose = 0 := by
  have ht_iff : ∀ {a b : ℕ} (M : Matrix (Fin a) (Fin b) ℝ), M.transpose = 0 ↔ M = 0 := fun M =>
    ⟨fun h => by simpa using congrArg Matrix.transpose h, fun h => by rw [h, Matrix.transpose_zero]⟩
  rw [← Matrix.transpose_mul, ← Matrix.transpose_mul, ht_iff, ht_iff]
  exact lora_zero_leakage_iff_A_zero_leakage B A K₀ hinj

/-- Zero-leakage on `A` is strictly `GL(r)` gauge-invariant: `(G⁻¹ * A) * K₀ = 0 ↔ A * K₀ = 0`. -/
theorem lora_zero_leakage_gauge_invariant {r n p : ℕ}
    (A : Matrix (Fin r) (Fin n) ℝ) (K₀ : Matrix (Fin n) (Fin p) ℝ)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ) :
    (G.inv * A) * K₀ = 0 ↔ A * K₀ = 0 := by
  refine ⟨fun h => ?_, fun h => by rw [Matrix.mul_assoc, h, Matrix.mul_zero]⟩
  calc A * K₀ = (G.val * G.inv) * (A * K₀) := by rw [G.val_inv, Matrix.one_mul]
    _ = G.val * ((G.inv * A) * K₀) := by simp only [Matrix.mul_assoc]
    _ = 0 := by rw [h, Matrix.mul_zero]

end ZeroLeakageReduction

section RankRObstructionCap

variable {E₀ E₁ : Type*}

/-- Any linear map factoring through `Fin r → ℝ` has rank at most `r`. -/
theorem finrank_range_factor_le
    [AddCommGroup E₀] [Module ℝ E₀] [AddCommGroup E₁] [Module ℝ E₁]
    {r : ℕ} (A : E₀ →ₗ[ℝ] (Fin r → ℝ)) (B : (Fin r → ℝ) →ₗ[ℝ] E₁) :
    Module.finrank ℝ (LinearMap.range (B.comp A)) ≤ r := by
  have hsub : LinearMap.range (B.comp A) ≤ LinearMap.range B := by rintro y ⟨x, rfl⟩; exact ⟨A x, rfl⟩
  have h1 := Submodule.finrank_mono hsub
  have h2 := LinearMap.finrank_range_le B
  have h3 : Module.finrank ℝ (Fin r → ℝ) = r := by simp
  omega

private theorem rank_add_le
    [AddCommGroup E₀] [Module ℝ E₀] [AddCommGroup E₁] [Module ℝ E₁] [FiniteDimensional ℝ E₁]
    (f g : E₀ →ₗ[ℝ] E₁) :
    Module.finrank ℝ (LinearMap.range (f + g)) ≤
      Module.finrank ℝ (LinearMap.range f) + Module.finrank ℝ (LinearMap.range g) := by
  have hsub : LinearMap.range (f + g) ≤ LinearMap.range f ⊔ LinearMap.range g := by
    rintro y ⟨x, rfl⟩; exact Submodule.add_mem_sup ⟨x, rfl⟩ ⟨x, rfl⟩
  have h1 := Submodule.finrank_mono hsub
  have h2 := Submodule.finrank_sup_add_finrank_inf_eq (LinearMap.range f) (LinearMap.range g)
  omega

private theorem range_diff_bounds
    [AddCommGroup E₀] [Module ℝ E₀] [AddCommGroup E₁] [Module ℝ E₁] [FiniteDimensional ℝ E₁]
    {r : ℕ} (δ δ' : E₀ →ₗ[ℝ] E₁)
    (A : E₀ →ₗ[ℝ] (Fin r → ℝ)) (B : (Fin r → ℝ) →ₗ[ℝ] E₁)
    (hfac : δ' - δ = B.comp A) :
    Module.finrank ℝ (LinearMap.range δ') ≤ Module.finrank ℝ (LinearMap.range δ) + r ∧
    Module.finrank ℝ (LinearMap.range δ) ≤ Module.finrank ℝ (LinearMap.range δ') + r := by
  have hr : Module.finrank ℝ (LinearMap.range (δ' - δ)) ≤ r := hfac ▸ finrank_range_factor_le A B
  have hneg : LinearMap.range (-(δ' - δ)) = LinearMap.range (δ' - δ) := by
    ext y; constructor <;> (rintro ⟨x, rfl⟩; exact ⟨-x, by simp; abel⟩)
  have h1 : Module.finrank ℝ (LinearMap.range δ') ≤
      Module.finrank ℝ (LinearMap.range δ) + Module.finrank ℝ (LinearMap.range (δ' - δ)) := by
    conv_lhs => rw [show δ' = δ + (δ' - δ) by abel]
    exact rank_add_le δ (δ' - δ)
  have h2 : Module.finrank ℝ (LinearMap.range δ) ≤
      Module.finrank ℝ (LinearMap.range δ') + Module.finrank ℝ (LinearMap.range (δ' - δ)) := by
    have hle := rank_add_le δ' (-(δ' - δ))
    rwa [show δ' + -(δ' - δ) = δ by abel, hneg] at hle
  omega

/-- **Rank-`r` LoRA Gluing Obstruction (`H¹`) Cap (aligned with `CellularSheafObstruction`):**
Any rank-`≤ r` LoRA edit `δ' - δ = B ∘ A` to a coboundary operator shifts `dim H¹ = dim (E₁ ⧸ im δ)`
by at most `r`! -/
theorem lora_rank_r_H1_change_le
    [AddCommGroup E₀] [Module ℝ E₀] [AddCommGroup E₁] [Module ℝ E₁] [FiniteDimensional ℝ E₁]
    {r : ℕ} (δ δ' : E₀ →ₗ[ℝ] E₁)
    (A : E₀ →ₗ[ℝ] (Fin r → ℝ)) (B : (Fin r → ℝ) →ₗ[ℝ] E₁)
    (hfac : δ' - δ = B.comp A) :
    |(Module.finrank ℝ (E₁ ⧸ LinearMap.range δ') : ℤ) -
        (Module.finrank ℝ (E₁ ⧸ LinearMap.range δ) : ℤ)| ≤ (r : ℤ) := by
  have ⟨h1, h2⟩ := range_diff_bounds δ δ' A B hfac
  have hq := Submodule.finrank_quotient_add_finrank (LinearMap.range δ)
  have hq' := Submodule.finrank_quotient_add_finrank (LinearMap.range δ')
  rw [abs_le]; omega

/-- **Rank-`r` LoRA Global-Section (`H⁰`) Cap:**
Any rank-`≤ r` LoRA edit `δ' - δ = B ∘ A` shifts `dim H⁰ = dim (ker δ)` by at most `r`. -/
theorem lora_rank_r_H0_change_le
    [AddCommGroup E₀] [Module ℝ E₀] [FiniteDimensional ℝ E₀]
    [AddCommGroup E₁] [Module ℝ E₁] [FiniteDimensional ℝ E₁]
    {r : ℕ} (δ δ' : E₀ →ₗ[ℝ] E₁)
    (A : E₀ →ₗ[ℝ] (Fin r → ℝ)) (B : (Fin r → ℝ) →ₗ[ℝ] E₁)
    (hfac : δ' - δ = B.comp A) :
    |(Module.finrank ℝ (LinearMap.ker δ') : ℤ) -
        (Module.finrank ℝ (LinearMap.ker δ) : ℤ)| ≤ (r : ℤ) := by
  have ⟨h1, h2⟩ := range_diff_bounds δ δ' A B hfac
  have hk := LinearMap.finrank_range_add_finrank_ker δ
  have hk' := LinearMap.finrank_range_add_finrank_ker δ'
  rw [abs_le]; omega

/-- **Rank-`r` LoRA Gluing Obstruction Survival Theorem:**
Whenever the pre-edit gluing obstruction dimension satisfies `dim H¹ > r`, **NO rank-`r` LoRA
edit** `δ' - δ = B ∘ A` can eliminate all gluing obstructions:
`0 < dim H¹(δ')` and `dim H¹(δ) - r ≤ dim H¹(δ')`! -/
theorem lora_rank_r_obstruction_survives
    [AddCommGroup E₀] [Module ℝ E₀] [AddCommGroup E₁] [Module ℝ E₁] [FiniteDimensional ℝ E₁]
    {r : ℕ} (δ δ' : E₀ →ₗ[ℝ] E₁)
    (A : E₀ →ₗ[ℝ] (Fin r → ℝ)) (B : (Fin r → ℝ) →ₗ[ℝ] E₁)
    (hfac : δ' - δ = B.comp A)
    (hgt : r < Module.finrank ℝ (E₁ ⧸ LinearMap.range δ)) :
    0 < Module.finrank ℝ (E₁ ⧸ LinearMap.range δ') ∧
      Module.finrank ℝ (E₁ ⧸ LinearMap.range δ) - r ≤
        Module.finrank ℝ (E₁ ⧸ LinearMap.range δ') := by
  have hcap := (abs_le.mp (lora_rank_r_H1_change_le δ δ' A B hfac)).1
  omega

/-- Concrete matrix instantiation: adding `B * A` (`B : m × r`, `A : r × n`) to any linear
operator `W : m × n` shifts cokernel dimension by at most `r`. -/
theorem lora_matrix_cokernel_cap {m r n : ℕ}
    (W : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    |(Module.finrank ℝ ((Fin m → ℝ) ⧸ LinearMap.range (Matrix.toLin' (W + B * A))) : ℤ) -
        (Module.finrank ℝ ((Fin m → ℝ) ⧸ LinearMap.range (Matrix.toLin' W)) : ℤ)| ≤ (r : ℤ) := by
  apply lora_rank_r_H1_change_le (Matrix.toLin' W) (Matrix.toLin' (W + B * A))
    (Matrix.toLin' A) (Matrix.toLin' B)
  rw [map_add, add_sub_cancel_left, Matrix.toLin'_mul]

end RankRObstructionCap

end SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
