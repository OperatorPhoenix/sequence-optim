import Mathlib

/-!
# RoPE Conformal Commutant Collapse (`G_RoPE ≅ (ℂˣ)^m`) & Multi-Axis `ComRoPE` Homomorphism

Machine-checked, `0 sorry` formalization of the exact algebraic symmetry group of Rotary Position
Embeddings (Wang & Wang NeurReps @ NeurIPS 2025, PMLR Vol. 282; van de Geijn et al. `2511.08368`)
and the relative-offset / multi-axis commutativity theorem of `ComRoPE` (Yu et al. CVPR 2025,
`2506.03737`):

1. **2×2 Rotation Commutant & Distinct-Cosine Intertwiner Vanishing:**
   - `rot2_sq`: exact Cayley–Hamilton identity `R(θ)² = (2 cos θ) • R(θ) - 1`.
   - `rot2_commutant_iff`: for `sin θ ≠ 0`, `M * R(θ) = R(θ) * M ↔ M` is conformal
     (`M 0 0 = M 1 1 ∧ M 0 1 = -M 1 0`).
   - `rot2_intertwiner_zero`: whenever `cos θ ≠ cos φ`, `B * R(φ) = R(θ) * B → B = 0`
     (proved directly from Cayley–Hamilton, without case splits on `sin`).
2. **Distinct-Frequency Block-Conformal Collapse (`4m² → 2m` DoFs, `G_RoPE ≅ (ℂˣ)^m`):**
   - `rope_commutant_block_conformal`: for `m` rotary planes with `sin (θ a) ≠ 0` and
     `cos (θ a) ≠ cos (θ b)` (`a ≠ b`), `G * R(θ) = R(θ) * G` iff all off-diagonal 2×2 blocks
     vanish and every diagonal 2×2 block is conformal.
   - `rope_commutant_iff_mem_range_blockConformal`: exact parametrization by `z : Fin m → ℂ`.
   - `ropeCommutantLinearEquiv` & `ropeCommutant_finrank`: exact `ℝ`-linear equivalence
     `(Fin m → ℂ) ≃ₗ[ℝ] ropeCommutant θ`, proving `finrank ℝ (ropeCommutant θ) = 2 * m`
     (down from `finrank ℝ (Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ) = 4 * m ^ 2`).
   - `ropeCommutantUnitsEquiv`: exact multiplicative group isomorphism
     `(Fin m → ℂˣ) ≃* ropeCommutantUnits θ` (`G_RoPE ≅ (ℂˣ)^m`).
3. **Relative-Offset Orthogonal Homomorphism & Multi-Axis `ComRoPE` Commutativity `iff`:**
   - `relative_offset_iff_mul_transpose`:
     `(∀ p k q x, ⟨R(p) q, R(k) x⟩ = ⟨q, R(k - p) x⟩) ↔ (∀ p k, R(p)ᵀ R(k) = R(k - p))`.
   - `relative_offset_iff_orth_hom`: for orthogonal `R : ℤ → Matrix d d ℝ` (`R(p) R(p)ᵀ = 1`),
     relative-offset invariance holds iff `R(0) = 1 ∧ (∀ p, R(p)ᵀ = R(-p)) ∧ (∀ p k, R(p+k) = R(p) R(k))`.
   - `comrope_two_axis_iff_commute`: for two orthogonal 1-axis relative-offset representations
     `R₁, R₂`, the 2-axis composite `R(p₁, p₂) = R₁(p₁) R₂(p₂)` is relative-offset invariant
     **if and only if** `R₁(a)` and `R₂(b)` commute for all `a, b : ℤ`.
   - `ropeMatrix_relative_offset`: standard multi-plane RoPE `p ↦ ropeMatrix (p • ω)` inhabits
     the exact relative-offset orthogonal homomorphism law.

Extent: pure `NO DATA` / `law` (arbitrary plane counts `m : ℕ`, arbitrary frequency vectors
`θ, ω : Fin m → ℝ`, arbitrary finite dimensions `d`; zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Attention.RoPEGaugeCommutant

open scoped BigOperators Matrix
open Finset

/-! ## 1. 2×2 Rotation & Conformal Matrix Algebra -/

section PlanarRot2

/-- Standard 2×2 planar rotation matrix `R(θ)`. -/
noncomputable def rot2 (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos θ, -Real.sin θ; Real.sin θ, Real.cos θ]

/-- 2×2 conformal (scaled-rotation / complex-number) matrix `![[a, -b], [b, a]]`. -/
def conformal2 (a b : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![a, -b; b, a]

/-- Predicate that a 2×2 real matrix is conformal (represents `a + bi ∈ ℂ`). -/
def IsConformal2 (M : Matrix (Fin 2) (Fin 2) ℝ) : Prop :=
  M 0 0 = M 1 1 ∧ M 0 1 = -M 1 0

theorem rot2_zero : rot2 0 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [rot2]

theorem rot2_add (θ φ : ℝ) : rot2 (θ + φ) = rot2 θ * rot2 φ := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [rot2, Matrix.mul_apply, Fin.sum_univ_two, Real.cos_add, Real.sin_add] <;> ring

theorem rot2_transpose (θ : ℝ) : (rot2 θ)ᵀ = rot2 (-θ) := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [rot2, Real.cos_neg, Real.sin_neg]

theorem rot2_mul_transpose (θ : ℝ) : rot2 θ * (rot2 θ)ᵀ = 1 := by
  rw [rot2_transpose, ← rot2_add, add_neg_cancel, rot2_zero]

theorem transpose_mul_rot2 (θ : ℝ) : (rot2 θ)ᵀ * rot2 θ = 1 := by
  rw [rot2_transpose, ← rot2_add, neg_add_cancel, rot2_zero]

/-- Exact Cayley–Hamilton polynomial of `rot2 θ`: `R(θ)² = (2 cos θ) • R(θ) - 1`. -/
theorem rot2_sq (θ : ℝ) : rot2 θ * rot2 θ = (2 * Real.cos θ) • rot2 θ - 1 := by
  ext i j
  have hsc := Real.sin_sq_add_cos_sq θ
  fin_cases i <;> fin_cases j <;>
    simp [rot2, Matrix.mul_apply, Fin.sum_univ_two] <;> nlinarith

theorem conformal2_zero : conformal2 0 0 = 0 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [conformal2]

theorem conformal2_one : conformal2 1 0 = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [conformal2]

theorem conformal2_add (a b c d : ℝ) :
    conformal2 a b + conformal2 c d = conformal2 (a + c) (b + d) := by
  ext i j; fin_cases i <;> fin_cases j <;> (simp [conformal2]; try ring)

theorem conformal2_smul (r a b : ℝ) :
    r • conformal2 a b = conformal2 (r * a) (r * b) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [conformal2]

theorem conformal2_mul (a b c d : ℝ) :
    conformal2 a b * conformal2 c d = conformal2 (a * c - b * d) (a * d + b * c) := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [conformal2, Matrix.mul_apply, Fin.sum_univ_two] <;> ring

theorem conformal2_det (a b : ℝ) : (conformal2 a b).det = a ^ 2 + b ^ 2 := by
  simp [conformal2, Matrix.det_fin_two]
  ring

theorem isConformal2_iff_exists (M : Matrix (Fin 2) (Fin 2) ℝ) :
    IsConformal2 M ↔ ∃ a b : ℝ, M = conformal2 a b := by
  constructor
  · rintro ⟨h00, h01⟩
    refine ⟨M 0 0, M 1 0, ?_⟩
    ext i j
    fin_cases i <;> fin_cases j <;> simp [conformal2, h00, h01]
  · rintro ⟨a, b, rfl⟩
    exact ⟨rfl, by simp [conformal2]⟩

/-- **2×2 Rotation Commutant Characterization (`rot2_commutant_iff`):**
whenever `sin θ ≠ 0`, a 2×2 real matrix `M` commutes with `rot2 θ` iff `M` is conformal. -/
theorem rot2_commutant_iff (θ : ℝ) (hsin : Real.sin θ ≠ 0) (M : Matrix (Fin 2) (Fin 2) ℝ) :
    M * rot2 θ = rot2 θ * M ↔ IsConformal2 M := by
  constructor
  · intro h
    have h00 := congrFun (congrFun h 0) 0
    have h01 := congrFun (congrFun h 0) 1
    simp only [Matrix.mul_apply, Fin.sum_univ_two, rot2, Matrix.of_apply,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one] at h00 h01
    have h1 : Real.sin θ * (M 0 1 + M 1 0) = 0 := by linarith
    have h2 : Real.sin θ * (M 1 1 - M 0 0) = 0 := by linarith
    have hsum := (mul_eq_zero.mp h1).resolve_left hsin
    have hdiff := (mul_eq_zero.mp h2).resolve_left hsin
    exact ⟨by linarith, by linarith⟩
  · rintro ⟨h00, h01⟩
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [Matrix.mul_apply, Fin.sum_univ_two, rot2, h00, h01] <;> ring

/-- **Distinct-Cosine Intertwiner Vanishing (`rot2_intertwiner_zero`):**
whenever `cos θ ≠ cos φ`, any 2×2 matrix `B` intertwining `rot2 φ` and `rot2 θ` (`B R(φ) = R(θ) B`)
must be identically zero. Proved directly via Cayley–Hamilton `rot2_sq`. -/
theorem rot2_intertwiner_zero (θ φ : ℝ) (hcos : Real.cos θ ≠ Real.cos φ)
    (B : Matrix (Fin 2) (Fin 2) ℝ) (h : B * rot2 φ = rot2 θ * B) :
    B = 0 := by
  have hsq : B * (rot2 φ * rot2 φ) = (rot2 θ * rot2 θ) * B := by
    calc B * (rot2 φ * rot2 φ) = (B * rot2 φ) * rot2 φ := by rw [Matrix.mul_assoc]
      _ = (rot2 θ * B) * rot2 φ := by rw [h]
      _ = rot2 θ * (B * rot2 φ) := by rw [Matrix.mul_assoc]
      _ = rot2 θ * (rot2 θ * B) := by rw [h]
      _ = (rot2 θ * rot2 θ) * B := by rw [← Matrix.mul_assoc]
  rw [rot2_sq φ, rot2_sq θ, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul,
    Matrix.mul_smul, Matrix.smul_mul, h] at hsq
  have hsmul : (2 * (Real.cos φ - Real.cos θ)) • (rot2 θ * B) = 0 := by
    have hsub : (2 * Real.cos φ) • (rot2 θ * B) - (2 * Real.cos θ) • (rot2 θ * B) = 0 := by
      have hcancel := sub_eq_zero.mpr (congrArg (· + B) hsq)
      simpa only [sub_add_cancel] using hcancel
    rw [← sub_smul] at hsub
    simpa only [mul_sub] using hsub
  have hne : 2 * (Real.cos φ - Real.cos θ) ≠ 0 := by
    intro hz
    exact hcos (by linarith)
  have hRB : rot2 θ * B = 0 := (smul_eq_zero.mp hsmul).resolve_left hne
  calc B = 1 * B := by rw [Matrix.one_mul]
    _ = ((rot2 θ)ᵀ * rot2 θ) * B := by rw [transpose_mul_rot2]
    _ = (rot2 θ)ᵀ * (rot2 θ * B) := by rw [Matrix.mul_assoc]
    _ = (rot2 θ)ᵀ * 0 := by rw [hRB]
    _ = 0 := Matrix.mul_zero _

end PlanarRot2

/-! ## 2. Distinct-Frequency RoPE Block-Conformal Collapse (`G_RoPE ≅ (ℂˣ)^m`, `4m² → 2m` DoFs) -/

section BlockRoPE

variable {m : ℕ}

/-- Block-diagonal RoPE matrix on `m` 2-D planes with angles `θ : Fin m → ℝ`. -/
noncomputable def ropeMatrix (θ : Fin m → ℝ) :
    Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
  fun p q => if p.1 = q.1 then rot2 (θ p.1) p.2 q.2 else 0

/-- Extract the `(a, b)` 2×2 block of a `(Fin m × Fin 2)` matrix `G`. -/
def blockOf (G : Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ) (a b : Fin m) :
    Matrix (Fin 2) (Fin 2) ℝ :=
  fun r c => G (a, r) (b, c)

/-- Block-diagonal conformal matrix parameterized by `z : Fin m → ℂ`. -/
def blockConformal (z : Fin m → ℂ) :
    Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
  fun p q => if p.1 = q.1 then conformal2 (z p.1).re (z p.1).im p.2 q.2 else 0

theorem ropeMatrix_zero : ropeMatrix (fun _ : Fin m => (0 : ℝ)) = 1 := by
  ext ⟨a, r⟩ ⟨b, c⟩
  by_cases hab : a = b
  · subst hab
    simp [ropeMatrix, rot2_zero, Matrix.one_apply]
  · simp [ropeMatrix, hab]

theorem ropeMatrix_add (θ φ : Fin m → ℝ) :
    ropeMatrix (fun a => θ a + φ a) = ropeMatrix θ * ropeMatrix φ := by
  ext ⟨a, r⟩ ⟨b, c⟩
  rw [Matrix.mul_apply, Fintype.sum_prod_type]
  simp only [ropeMatrix]
  rw [Finset.sum_eq_single a]
  · by_cases hab : a = b
    · subst hab
      simp only [↓reduceIte, rot2_add, Matrix.mul_apply]
    · simp [hab]
  · intro x _ hxa
    have hax : a ≠ x := Ne.symm hxa
    simp [hax]
  · intro h; exact absurd (Finset.mem_univ a) h

theorem ropeMatrix_transpose (θ : Fin m → ℝ) :
    (ropeMatrix θ)ᵀ = ropeMatrix (fun a => -θ a) := by
  ext ⟨a, r⟩ ⟨b, c⟩
  by_cases hab : a = b
  · subst hab
    simp only [Matrix.transpose_apply, ropeMatrix, ↓reduceIte]
    exact congrFun (congrFun (rot2_transpose (θ a)) r) c
  · have hba : b ≠ a := Ne.symm hab
    simp [Matrix.transpose_apply, ropeMatrix, hab, hba]

theorem ropeMatrix_mul_transpose (θ : Fin m → ℝ) :
    ropeMatrix θ * (ropeMatrix θ)ᵀ = 1 := by
  rw [ropeMatrix_transpose, ← ropeMatrix_add]
  have h0 : (fun a => θ a + -θ a) = (fun _ => (0 : ℝ)) := by funext a; ring
  rw [h0, ropeMatrix_zero]

theorem transpose_mul_ropeMatrix (θ : Fin m → ℝ) :
    (ropeMatrix θ)ᵀ * ropeMatrix θ = 1 := by
  rw [ropeMatrix_transpose, ← ropeMatrix_add]
  have h0 : (fun a => -θ a + θ a) = (fun _ => (0 : ℝ)) := by funext a; ring
  rw [h0, ropeMatrix_zero]

theorem blockOf_mul_ropeMatrix (G : Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ)
    (θ : Fin m → ℝ) (a b : Fin m) :
    blockOf (G * ropeMatrix θ) a b = blockOf G a b * rot2 (θ b) := by
  ext r c
  simp only [blockOf, Matrix.mul_apply, Fintype.sum_prod_type, ropeMatrix]
  rw [Finset.sum_eq_single b]
  · simp
  · intro x _ hxb
    simp [hxb]
  · intro h; exact absurd (Finset.mem_univ b) h

theorem blockOf_ropeMatrix_mul (G : Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ)
    (θ : Fin m → ℝ) (a b : Fin m) :
    blockOf (ropeMatrix θ * G) a b = rot2 (θ a) * blockOf G a b := by
  ext r c
  simp only [blockOf, Matrix.mul_apply, Fintype.sum_prod_type, ropeMatrix]
  rw [Finset.sum_eq_single a]
  · simp
  · intro x _ hxa
    have hax : a ≠ x := Ne.symm hxa
    simp [hax]
  · intro h; exact absurd (Finset.mem_univ a) h

/-- **Distinct-Frequency RoPE Block-Conformal Collapse (`rope_commutant_block_conformal`):**
for `m` rotary planes with `sin (θ a) ≠ 0` and distinct cosines `cos (θ a) ≠ cos (θ b)` (`a ≠ b`),
a matrix `G` commutes with `ropeMatrix θ` iff every off-diagonal 2×2 block is zero and every
diagonal 2×2 block is conformal. -/
theorem rope_commutant_block_conformal (θ : Fin m → ℝ)
    (hsin : ∀ a : Fin m, Real.sin (θ a) ≠ 0)
    (hcos : ∀ a b : Fin m, a ≠ b → Real.cos (θ a) ≠ Real.cos (θ b))
    (G : Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ) :
    G * ropeMatrix θ = ropeMatrix θ * G ↔
      (∀ a b : Fin m, a ≠ b → blockOf G a b = 0) ∧
        (∀ a : Fin m, IsConformal2 (blockOf G a a)) := by
  constructor
  · intro hcomm
    have hblk : ∀ a b : Fin m, blockOf G a b * rot2 (θ b) = rot2 (θ a) * blockOf G a b := by
      intro a b
      rw [← blockOf_mul_ropeMatrix, ← blockOf_ropeMatrix_mul, hcomm]
    refine ⟨fun a b hab => rot2_intertwiner_zero (θ a) (θ b) (hcos a b hab) (blockOf G a b) (hblk a b),
      fun a => (rot2_commutant_iff (θ a) (hsin a) (blockOf G a a)).mp (hblk a a)⟩
  · rintro ⟨hoff, hdiag⟩
    ext ⟨a, r⟩ ⟨b, c⟩
    have h1 := congrFun (congrFun (blockOf_mul_ropeMatrix G θ a b) r) c
    have h2 := congrFun (congrFun (blockOf_ropeMatrix_mul G θ a b) r) c
    dsimp [blockOf] at h1 h2
    rw [h1, h2]
    by_cases hab : a = b
    · subst hab
      have hcomm := (rot2_commutant_iff (θ a) (hsin a) (blockOf G a a)).mpr (hdiag a)
      exact congrFun (congrFun hcomm r) c
    · rw [hoff a b hab, Matrix.zero_mul, Matrix.mul_zero]

theorem blockConformal_zero : blockConformal (0 : Fin m → ℂ) = 0 := by
  ext ⟨a, r⟩ ⟨b, c⟩
  by_cases hab : a = b
  · subst hab
    simp [blockConformal, conformal2_zero]
  · simp [blockConformal, hab]

theorem blockConformal_one : blockConformal (1 : Fin m → ℂ) = 1 := by
  ext ⟨a, r⟩ ⟨b, c⟩
  by_cases hab : a = b
  · subst hab
    simp [blockConformal, conformal2_one, Matrix.one_apply]
  · simp [blockConformal, hab]

theorem blockConformal_add (z w : Fin m → ℂ) :
    blockConformal (z + w) = blockConformal z + blockConformal w := by
  ext ⟨a, r⟩ ⟨b, c⟩
  by_cases hab : a = b
  · subst hab
    simp only [blockConformal, ↓reduceIte, Pi.add_apply, Complex.add_re, Complex.add_im,
      Matrix.add_apply, ← conformal2_add]
  · simp [blockConformal, hab]

theorem blockConformal_smul (r : ℝ) (z : Fin m → ℂ) :
    blockConformal (r • z) = r • blockConformal z := by
  ext ⟨a, i⟩ ⟨b, j⟩
  by_cases hab : a = b
  · subst hab
    simp only [blockConformal, ↓reduceIte, Pi.smul_apply, Complex.real_smul, Complex.mul_re,
      Complex.ofReal_re, Complex.ofReal_im, zero_mul, sub_zero, Complex.mul_im, add_zero,
      Matrix.smul_apply, smul_eq_mul, ← conformal2_smul]
  · simp [blockConformal, hab]

theorem blockConformal_mul (z w : Fin m → ℂ) :
    blockConformal (z * w) = blockConformal z * blockConformal w := by
  ext ⟨a, r⟩ ⟨b, c⟩
  rw [Matrix.mul_apply, Fintype.sum_prod_type]
  simp only [blockConformal]
  rw [Finset.sum_eq_single a]
  · by_cases hab : a = b
    · subst hab
      simp only [↓reduceIte, Pi.mul_apply, Complex.mul_re, Complex.mul_im, ← conformal2_mul,
        Matrix.mul_apply]
    · simp [hab]
  · intro x _ hxa
    have hax : a ≠ x := Ne.symm hxa
    simp [hax]
  · intro h; exact absurd (Finset.mem_univ a) h

theorem blockConformal_injective : Function.Injective (blockConformal (m := m)) := by
  intro z w h
  funext a
  have hre : (blockConformal z) (a, 0) (a, 0) = (blockConformal w) (a, 0) (a, 0) :=
    congrFun (congrFun h (a, 0)) (a, 0)
  have him : (blockConformal z) (a, 1) (a, 0) = (blockConformal w) (a, 1) (a, 0) :=
    congrFun (congrFun h (a, 1)) (a, 0)
  simp only [blockConformal, ↓reduceIte, conformal2, Matrix.of_apply, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val_fin_one] at hre him
  exact Complex.ext hre him

/-- Exact `ℂ^m` parametrization of the distinct-frequency RoPE commutant. -/
theorem rope_commutant_iff_mem_range_blockConformal (θ : Fin m → ℝ)
    (hsin : ∀ a : Fin m, Real.sin (θ a) ≠ 0)
    (hcos : ∀ a b : Fin m, a ≠ b → Real.cos (θ a) ≠ Real.cos (θ b))
    (G : Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ) :
    G * ropeMatrix θ = ropeMatrix θ * G ↔ ∃ z : Fin m → ℂ, G = blockConformal z := by
  rw [rope_commutant_block_conformal θ hsin hcos G]
  constructor
  · rintro ⟨hoff, hdiag⟩
    refine ⟨fun a => ⟨G (a, 0) (a, 0), G (a, 1) (a, 0)⟩, ?_⟩
    ext ⟨a, r⟩ ⟨b, c⟩
    by_cases hab : a = b
    · subst hab
      rcases hdiag a with ⟨h00, h01⟩
      dsimp [blockOf] at h00 h01
      fin_cases r <;> fin_cases c <;> simp [blockConformal, conformal2, h00, h01]
    · have h0 := congrFun (congrFun (hoff a b hab) r) c
      simpa [blockOf, blockConformal, hab] using h0
  · rintro ⟨z, rfl⟩
    refine ⟨?_, ?_⟩
    · intro a b hab
      ext r c
      simp [blockOf, blockConformal, hab]
    · intro a
      refine ⟨by simp [blockOf, blockConformal, conformal2],
        by simp [blockOf, blockConformal, conformal2]⟩

/-- Real linear subspace of all `(2m × 2m)` matrices commuting with `ropeMatrix θ`. -/
def ropeCommutant (θ : Fin m → ℝ) :
    Submodule ℝ (Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ) where
  carrier := {G | G * ropeMatrix θ = ropeMatrix θ * G}
  add_mem' {A B} hA hB := by
    change (A + B) * ropeMatrix θ = ropeMatrix θ * (A + B)
    rw [Matrix.add_mul, Matrix.mul_add, hA, hB]
  zero_mem' := by
    change 0 * ropeMatrix θ = ropeMatrix θ * 0
    simp
  smul_mem' r {A} hA := by
    change (r • A) * ropeMatrix θ = ropeMatrix θ * (r • A)
    rw [Matrix.smul_mul, Matrix.mul_smul, hA]

/-- **`ℝ`-Linear Equivalence `(Fin m → ℂ) ≃ₗ[ℝ] ropeCommutant θ`** under distinct frequencies. -/
noncomputable def ropeCommutantLinearEquiv (θ : Fin m → ℝ)
    (hsin : ∀ a : Fin m, Real.sin (θ a) ≠ 0)
    (hcos : ∀ a b : Fin m, a ≠ b → Real.cos (θ a) ≠ Real.cos (θ b)) :
    (Fin m → ℂ) ≃ₗ[ℝ] ropeCommutant θ :=
  LinearEquiv.ofBijective
    ({ toFun := fun z => ⟨blockConformal z,
         (rope_commutant_iff_mem_range_blockConformal θ hsin hcos _).mpr ⟨z, rfl⟩⟩
       map_add' := fun z w => Subtype.ext (blockConformal_add z w)
       map_smul' := fun r z => Subtype.ext (blockConformal_smul r z) } :
      (Fin m → ℂ) →ₗ[ℝ] ropeCommutant θ)
    ⟨fun _ _ h => blockConformal_injective (congrArg Subtype.val h),
     fun ⟨G, hG⟩ => by
       obtain ⟨z, hz⟩ := (rope_commutant_iff_mem_range_blockConformal θ hsin hcos G).mp hG
       exact ⟨z, Subtype.ext hz.symm⟩⟩

/-- **Exact Dimension Collapse (`4m² → 2m` DoFs):**
the ambient `QK` matrix space has real dimension `4 * m ^ 2`, while the distinct-frequency RoPE
commutant has real dimension `2 * m`. -/
theorem matrix_finrank_eq :
    Module.finrank ℝ (Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ) = 4 * m ^ 2 := by
  rw [Module.finrank_matrix, Module.finrank_self, Fintype.card_prod, Fintype.card_fin,
    Fintype.card_fin]
  ring

theorem ropeCommutant_finrank (θ : Fin m → ℝ)
    (hsin : ∀ a : Fin m, Real.sin (θ a) ≠ 0)
    (hcos : ∀ a b : Fin m, a ≠ b → Real.cos (θ a) ≠ Real.cos (θ b)) :
    Module.finrank ℝ (ropeCommutant θ) = 2 * m := by
  rw [← (ropeCommutantLinearEquiv θ hsin hcos).finrank_eq, Module.finrank_pi_fintype,
    Complex.finrank_real_complex, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    smul_eq_mul]
  ring

/-- Subgroup `G_RoPE` of invertible `(2m × 2m)` matrices commuting with `ropeMatrix θ`. -/
def ropeCommutantUnits (θ : Fin m → ℝ) :
    Subgroup (Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ)ˣ where
  carrier := {G | (G : Matrix _ _ ℝ) * ropeMatrix θ = ropeMatrix θ * (G : Matrix _ _ ℝ)}
  mul_mem' {A B} hA hB := by
    change ((A : Matrix _ _ ℝ) * (B : Matrix _ _ ℝ)) * ropeMatrix θ =
      ropeMatrix θ * ((A : Matrix _ _ ℝ) * (B : Matrix _ _ ℝ))
    rw [Matrix.mul_assoc, hB, ← Matrix.mul_assoc, hA, Matrix.mul_assoc]
  one_mem' := by
    change (1 : Matrix _ _ ℝ) * ropeMatrix θ = ropeMatrix θ * 1
    simp
  inv_mem' {A} hA := by
    change (↑A⁻¹ : Matrix _ _ ℝ) * ropeMatrix θ = ropeMatrix θ * (↑A⁻¹ : Matrix _ _ ℝ)
    calc (↑A⁻¹ : Matrix _ _ ℝ) * ropeMatrix θ
        = (↑A⁻¹ : Matrix _ _ ℝ) * (ropeMatrix θ * 1) := by rw [Matrix.mul_one]
      _ = (↑A⁻¹ : Matrix _ _ ℝ) * (ropeMatrix θ * ((A : Matrix _ _ ℝ) * (↑A⁻¹ : Matrix _ _ ℝ))) := by
          rw [← Units.val_mul, mul_inv_cancel, Units.val_one]
      _ = (↑A⁻¹ : Matrix _ _ ℝ) * ((ropeMatrix θ * (A : Matrix _ _ ℝ)) * (↑A⁻¹ : Matrix _ _ ℝ)) := by
          rw [Matrix.mul_assoc]
      _ = (↑A⁻¹ : Matrix _ _ ℝ) * (((A : Matrix _ _ ℝ) * ropeMatrix θ) * (↑A⁻¹ : Matrix _ _ ℝ)) := by
          rw [hA]
      _ = ((↑A⁻¹ : Matrix _ _ ℝ) * (A : Matrix _ _ ℝ)) * (ropeMatrix θ * (↑A⁻¹ : Matrix _ _ ℝ)) := by
          simp only [Matrix.mul_assoc]
      _ = ropeMatrix θ * (↑A⁻¹ : Matrix _ _ ℝ) := by
          rw [← Units.val_mul, inv_mul_cancel, Units.val_one, Matrix.one_mul]

/-- **Exact Group Isomorphism `G_RoPE ≅ (ℂˣ)^m` (`ropeCommutantUnitsEquiv`):**
Wang & Wang's distinct-frequency RoPE gauge commutant is multiplicatively isomorphic to `(ℂˣ)^m`. -/
noncomputable def ropeCommutantUnitsEquiv (θ : Fin m → ℝ)
    (hsin : ∀ a : Fin m, Real.sin (θ a) ≠ 0)
    (hcos : ∀ a b : Fin m, a ≠ b → Real.cos (θ a) ≠ Real.cos (θ b)) :
    (Fin m → ℂˣ) ≃* ropeCommutantUnits θ :=
  MulEquiv.ofBijective
    ({ toFun := fun u =>
         ⟨⟨blockConformal (fun a => (u a : ℂ)),
           blockConformal (fun a => (↑(u a)⁻¹ : ℂ)),
           by rw [← blockConformal_mul]; convert blockConformal_one; ext a; simp,
           by rw [← blockConformal_mul]; convert blockConformal_one; ext a; simp⟩,
          (rope_commutant_iff_mem_range_blockConformal θ hsin hcos _).mpr
            ⟨fun a => (u a : ℂ), rfl⟩⟩
       map_one' := by
         apply Subtype.ext
         apply Units.ext
         change blockConformal (fun _ : Fin m => (1 : ℂ)) = 1
         exact blockConformal_one
       map_mul' := fun u v => by
         apply Subtype.ext
         apply Units.ext
         change blockConformal (fun a => (u a : ℂ) * (v a : ℂ)) =
           blockConformal (fun a => (u a : ℂ)) * blockConformal (fun a => (v a : ℂ))
         exact blockConformal_mul _ _ } :
      (Fin m → ℂˣ) →* ropeCommutantUnits θ)
    ⟨fun u v h => by
       have hval : blockConformal (fun a => (u a : ℂ)) = blockConformal (fun a => (v a : ℂ)) :=
         congrArg (fun x : ropeCommutantUnits θ => x.val.val) h
       have hfun := blockConformal_injective hval
       funext a
       exact Units.ext (congrFun hfun a),
     fun ⟨G, hG⟩ => by
       have hG_comm : (G : Matrix _ _ ℝ) * ropeMatrix θ = ropeMatrix θ * (G : Matrix _ _ ℝ) := hG
       have hGinv_comm :
           (↑G⁻¹ : Matrix _ _ ℝ) * ropeMatrix θ = ropeMatrix θ * (↑G⁻¹ : Matrix _ _ ℝ) :=
         (ropeCommutantUnits θ).inv_mem hG
       obtain ⟨z, hz⟩ :=
         (rope_commutant_iff_mem_range_blockConformal θ hsin hcos (G : Matrix _ _ ℝ)).mp hG_comm
       obtain ⟨w, hw⟩ :=
         (rope_commutant_iff_mem_range_blockConformal θ hsin hcos (↑G⁻¹ : Matrix _ _ ℝ)).mp hGinv_comm
       have hzw : z * w = 1 := blockConformal_injective (by
         rw [blockConformal_mul, ← hz, ← hw, ← Units.val_mul, mul_inv_cancel, Units.val_one,
           blockConformal_one])
       have hwz : w * z = 1 := blockConformal_injective (by
         rw [blockConformal_mul, ← hw, ← hz, ← Units.val_mul, inv_mul_cancel, Units.val_one,
           blockConformal_one])
       refine ⟨fun a => ⟨z a, w a, congrFun hzw a, congrFun hwz a⟩, ?_⟩
       apply Subtype.ext
       apply Units.ext
       exact hz.symm⟩

end BlockRoPE

/-! ## 3. Relative-Offset Orthogonal Homomorphism & Multi-Axis `ComRoPE` Commutativity `iff` -/

section RelativeOffsetAndComRoPE

variable {d : Type*} [Fintype d] [DecidableEq d]

private theorem dotProduct_mulVec_eq_iff (A B : Matrix d d ℝ) :
    (∀ q x : d → ℝ, dotProduct q (A *ᵥ x) = dotProduct q (B *ᵥ x)) ↔ A = B := by
  constructor
  · intro h
    ext i j
    have hij := h (Pi.single i 1) (Pi.single j 1)
    simpa [dotProduct, Matrix.mulVec, Pi.single_apply] using hij
  · intro h q x
    rw [h]

omit [DecidableEq d] in
private theorem dotProduct_left_mulVec (A B : Matrix d d ℝ) (q x : d → ℝ) :
    dotProduct (A *ᵥ q) (B *ᵥ x) = dotProduct q ((Aᵀ * B) *ᵥ x) := by
  rw [← Matrix.vecMul_transpose, Matrix.dotProduct_mulVec, Matrix.vecMul_vecMul,
    ← Matrix.dotProduct_mulVec]

/-- **Relative-Offset Matrix Equivalence (`relative_offset_iff_mul_transpose`):**
the positional bilinear score `⟨R(p) q, R(k) x⟩` equals `⟨q, R(k - p) x⟩` for all `q, x`
iff `R(p)ᵀ R(k) = R(k - p)` for all `p, k : ℤ`. -/
theorem relative_offset_iff_mul_transpose (R : ℤ → Matrix d d ℝ) :
    (∀ p k : ℤ, ∀ q x : d → ℝ,
      dotProduct (R p *ᵥ q) (R k *ᵥ x) = dotProduct q (R (k - p) *ᵥ x)) ↔
      (∀ p k : ℤ, (R p)ᵀ * R k = R (k - p)) := by
  constructor
  · intro h p k
    refine (dotProduct_mulVec_eq_iff ((R p)ᵀ * R k) (R (k - p))).mp ?_
    intro q x
    rw [← dotProduct_left_mulVec]
    exact h p k q x
  · intro h p k q x
    rw [dotProduct_left_mulVec, h p k]

/-- **Relative-Offset Orthogonal Homomorphism (`relative_offset_iff_orth_hom`):**
for orthogonal maps `R : ℤ → Matrix d d ℝ` (`R(p) R(p)ᵀ = 1`), relative-offset invariance holds
iff `R` is an orthogonal group homomorphism (`R(0) = 1`, `R(p)ᵀ = R(-p)`, `R(p + k) = R(p) R(k)`). -/
theorem relative_offset_iff_orth_hom (R : ℤ → Matrix d d ℝ)
    (horth : ∀ p : ℤ, R p * (R p)ᵀ = 1) :
    (∀ p k : ℤ, ∀ q x : d → ℝ,
      dotProduct (R p *ᵥ q) (R k *ᵥ x) = dotProduct q (R (k - p) *ᵥ x)) ↔
      (R 0 = 1 ∧ (∀ p : ℤ, (R p)ᵀ = R (-p)) ∧ (∀ p k : ℤ, R (p + k) = R p * R k)) := by
  rw [relative_offset_iff_mul_transpose]
  constructor
  · intro h
    have hR0_left : (R 0)ᵀ * R 0 = 1 := mul_eq_one_comm.mp (horth 0)
    have h0 : R 0 = 1 := by
      have := h 0 0
      rw [sub_self, hR0_left] at this
      exact this.symm
    have hinv : ∀ p : ℤ, (R p)ᵀ = R (-p) := by
      intro p
      have := h p 0
      rw [h0, Matrix.mul_one, zero_sub] at this
      exact this
    have hhom : ∀ p k : ℤ, R (p + k) = R p * R k := by
      intro p k
      have := h (-p) k
      rw [sub_neg_eq_add, add_comm k p, ← hinv p, Matrix.transpose_transpose] at this
      exact this.symm
    exact ⟨h0, hinv, hhom⟩
  · rintro ⟨_, hinv, hhom⟩ p k
    rw [hinv p, ← hhom (-p) k, neg_add_eq_sub]

/-- **Multi-Axis `ComRoPE` Commutativity `iff` (`2506.03737`):**
given two orthogonal 1-axis relative-offset representations `R₁, R₂ : ℤ → Matrix d d ℝ`, the
2-axis composite `R(p₁, p₂) = R₁(p₁) R₂(p₂)` satisfies 2-D relative-offset invariance
**if and only if** `R₁(a)` and `R₂(b)` commute for all `a, b : ℤ`. -/
theorem comrope_two_axis_iff_commute (R₁ R₂ : ℤ → Matrix d d ℝ)
    (h1o : ∀ p : ℤ, R₁ p * (R₁ p)ᵀ = 1)
    (h2o : ∀ p : ℤ, R₂ p * (R₂ p)ᵀ = 1)
    (h1r : ∀ p k : ℤ, (R₁ p)ᵀ * R₁ k = R₁ (k - p))
    (h2r : ∀ p k : ℤ, (R₂ p)ᵀ * R₂ k = R₂ (k - p)) :
    (∀ p₁ p₂ k₁ k₂ : ℤ, ∀ q x : d → ℝ,
      dotProduct ((R₁ p₁ * R₂ p₂) *ᵥ q) ((R₁ k₁ * R₂ k₂) *ᵥ x) =
        dotProduct q ((R₁ (k₁ - p₁) * R₂ (k₂ - p₂)) *ᵥ x)) ↔
      (∀ a b : ℤ, R₁ a * R₂ b = R₂ b * R₁ a) := by
  have h1hom := (relative_offset_iff_orth_hom R₁ h1o).mp
    ((relative_offset_iff_mul_transpose R₁).mpr h1r)
  have h2hom := (relative_offset_iff_orth_hom R₂ h2o).mp
    ((relative_offset_iff_mul_transpose R₂).mpr h2r)
  have hmat :
      (∀ p₁ p₂ k₁ k₂ : ℤ, ∀ q x : d → ℝ,
        dotProduct ((R₁ p₁ * R₂ p₂) *ᵥ q) ((R₁ k₁ * R₂ k₂) *ᵥ x) =
          dotProduct q ((R₁ (k₁ - p₁) * R₂ (k₂ - p₂)) *ᵥ x)) ↔
      (∀ p₁ p₂ k₁ k₂ : ℤ,
        (R₁ p₁ * R₂ p₂)ᵀ * (R₁ k₁ * R₂ k₂) = R₁ (k₁ - p₁) * R₂ (k₂ - p₂)) := by
    constructor
    · intro h p₁ p₂ k₁ k₂
      refine (dotProduct_mulVec_eq_iff _ _).mp fun q x => ?_
      rw [← dotProduct_left_mulVec]
      exact h p₁ p₂ k₁ k₂ q x
    · intro h p₁ p₂ k₁ k₂ q x
      rw [dotProduct_left_mulVec, h p₁ p₂ k₁ k₂]
  rw [hmat]
  constructor
  · intro h a b
    have hab := h 0 (-b) a 0
    rw [sub_zero, zero_sub, neg_neg, h1hom.1, Matrix.one_mul, h2hom.1, Matrix.mul_one,
      h2hom.2.1 (-b), neg_neg] at hab
    exact hab.symm
  · intro hcomm p₁ p₂ k₁ k₂
    calc (R₁ p₁ * R₂ p₂)ᵀ * (R₁ k₁ * R₂ k₂)
        = (R₂ p₂)ᵀ * (R₁ p₁)ᵀ * (R₁ k₁ * R₂ k₂) := by rw [Matrix.transpose_mul]
      _ = (R₂ p₂)ᵀ * (((R₁ p₁)ᵀ * R₁ k₁) * R₂ k₂) := by simp only [Matrix.mul_assoc]
      _ = (R₂ p₂)ᵀ * (R₁ (k₁ - p₁) * R₂ k₂) := by rw [h1r p₁ k₁]
      _ = (R₂ (-p₂) * R₁ (k₁ - p₁)) * R₂ k₂ := by rw [h2hom.2.1 p₂, Matrix.mul_assoc]
      _ = (R₁ (k₁ - p₁) * R₂ (-p₂)) * R₂ k₂ := by rw [hcomm (k₁ - p₁) (-p₂)]
      _ = R₁ (k₁ - p₁) * (R₂ (-p₂) * R₂ k₂) := by rw [Matrix.mul_assoc]
      _ = R₁ (k₁ - p₁) * R₂ (k₂ - p₂) := by
          rw [← h2hom.2.2 (-p₂) k₂, neg_add_eq_sub]

/-- **Standard Multi-Plane RoPE Inhabitant:** `p ↦ ropeMatrix (fun a => (p : ℝ) * ω a)`
satisfies the exact orthogonal relative-offset homomorphism law for every frequency vector `ω`. -/
theorem ropeMatrix_relative_offset {m : ℕ} (ω : Fin m → ℝ) (p k : ℤ)
    (q x : Fin m × Fin 2 → ℝ) :
    let R : ℤ → Matrix (Fin m × Fin 2) (Fin m × Fin 2) ℝ :=
      fun t => ropeMatrix (fun a => (t : ℝ) * ω a)
    (R p)ᵀ * R k = R (k - p) ∧
      dotProduct (R p *ᵥ q) (R k *ᵥ x) = dotProduct q (R (k - p) *ᵥ x) := by
  intro R
  have hmul : (R p)ᵀ * R k = R (k - p) := by
    dsimp [R]
    rw [ropeMatrix_transpose, ← ropeMatrix_add]
    congr 1
    funext a
    push_cast
    ring
  refine ⟨hmul, ?_⟩
  rw [dotProduct_left_mulVec, hmul]

end RelativeOffsetAndComRoPE

end SequenceOptim.Attention.RoPEGaugeCommutant
