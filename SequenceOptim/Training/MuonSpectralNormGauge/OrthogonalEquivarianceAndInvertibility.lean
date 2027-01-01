import Mathlib
import SequenceOptim.Foundations.UnitDirAndRmsNormCore
import SequenceOptim.Foundations.ResidualBiLipschitzInvertibility
import SequenceOptim.Training.MuonSpectralNormGauge.SpectralPolarSteepestDescent

/-!
# `O(m) × O(n)` Orthogonal-Gauge Equivariance & Deterministic Pre-Norm Invertibility Retention

Proves exact `O(m) × O(n)` equivariance of Muon polar updates, operator-norm invariance,
compatibility with `FullBlockGaugeDescent.rmsNormScalar_orthogonal_equivariant`, the explicit
`O(2)` breaking witness for coordinatewise `sign` / Adam, and deterministic Pre-Norm bijectivity
retention via `ResidualBiLipschitzInvertibility.prenorm_clm_comp_bijective`.
-/

namespace SequenceOptim.Training.MuonSpectralNormGauge

open scoped BigOperators
open Matrix Finset
open SequenceOptim.Foundations.UnitDirAndRmsNormCore
open SequenceOptim.Foundations.ResidualBiLipschitzInvertibility

noncomputable section

section OrthogonalEquivariance

/-- **Exact `O(m) × O(n)` Equivariance of SVD & Muon Polar Updates (Theorem 2a):**
Under left/right orthogonal rotations `Q₁ ∈ O(m), Q₂ ∈ O(n)`, the SVD frames transform as
`(Q₁ U, Q₂ V)` (remaining semi-orthogonal), the gradient transforms as `Q₁ G Q₂ᵀ`, and the
Muon polar factor transforms strictly equivariantly: `polarFactor (Q₁ U) (Q₂ V) = Q₁ P Q₂ᵀ`. -/
theorem muon_polar_orthogonal_equivariant {m n r : ℕ}
    (Q₁ : Matrix (Fin m) (Fin m) ℝ) (Q₂ : Matrix (Fin n) (Fin n) ℝ)
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ)
    (hQ₁ : Q₁.transpose * Q₁ = 1) (hQ₂ : Q₂.transpose * Q₂ = 1)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) :
    (Q₁ * U).transpose * (Q₁ * U) = 1 ∧
      (Q₂ * V).transpose * (Q₂ * V) = 1 ∧
      Q₁ * svdMatrix U σ V * Q₂.transpose = svdMatrix (Q₁ * U) σ (Q₂ * V) ∧
      polarFactor (Q₁ * U) (Q₂ * V) = Q₁ * polarFactor U V * Q₂.transpose := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [Matrix.transpose_mul]
    calc U.transpose * Q₁.transpose * (Q₁ * U) = U.transpose * (Q₁.transpose * Q₁) * U := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hQ₁, Matrix.mul_one, hU]
  · rw [Matrix.transpose_mul]
    calc V.transpose * Q₂.transpose * (Q₂ * V) = V.transpose * (Q₂.transpose * Q₂) * V := by simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hQ₂, Matrix.mul_one, hV]
  · unfold svdMatrix; rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]
  · unfold polarFactor; rw [Matrix.transpose_mul]; simp only [Matrix.mul_assoc]

/-- Exact `O(m) × O(n)` invariance of the spectral operator norm `‖Q₁ M Q₂ᵀ‖_op = ‖M‖_op`. -/
theorem matOpNorm_orthogonal_invariant {m n : ℕ}
    (Q₁ : Matrix (Fin m) (Fin m) ℝ) (Q₂ : Matrix (Fin n) (Fin n) ℝ)
    (hQ₁ : Q₁.transpose * Q₁ = 1) (hQ₂ : Q₂.transpose * Q₂ = 1) (hQ₂' : Q₂ * Q₂.transpose = 1)
    (M : Matrix (Fin m) (Fin n) ℝ) :
    ‖matToCLM (Q₁ * M * Q₂.transpose)‖ = ‖matToCLM M‖ := by
  have hle : ∀ (A : Matrix (Fin m) (Fin m) ℝ) (B : Matrix (Fin n) (Fin n) ℝ)
      (X : Matrix (Fin m) (Fin n) ℝ), A.transpose * A = 1 → B.transpose * B = 1 →
      ‖matToCLM (A * X * B.transpose)‖ ≤ ‖matToCLM X‖ := fun A B X hA hB => by
    rw [matOpNorm_le_iff_isOpNormLe _ (norm_nonneg _)]
    intro x
    have hX := (matOpNorm_le_iff_isOpNormLe X (norm_nonneg _)).mp le_rfl (B.transpose.mulVec x)
    rw [Matrix.mul_assoc, ← Matrix.mulVec_mulVec, mulVec_dot_eq_of_semiOrth A hA, ← Matrix.mulVec_mulVec]
    nlinarith [transpose_mulVec_dot_le_of_semiOrth B hB x, sq_nonneg ‖matToCLM X‖]
  refine le_antisymm (hle Q₁ Q₂ M hQ₁ hQ₂) ?_
  have hback : Q₁.transpose * (Q₁ * M * Q₂.transpose) * Q₂ = M := calc
    Q₁.transpose * (Q₁ * M * Q₂.transpose) * Q₂ = (Q₁.transpose * Q₁) * M * (Q₂.transpose * Q₂) := by simp only [Matrix.mul_assoc]
    _ = M := by rw [hQ₁, hQ₂, Matrix.one_mul, Matrix.mul_one]
  calc ‖matToCLM M‖ = ‖matToCLM (Q₁.transpose * (Q₁ * M * Q₂.transpose) * Q₂.transpose.transpose)‖ := by
        rw [Matrix.transpose_transpose, hback]
    _ ≤ ‖matToCLM (Q₁ * M * Q₂.transpose)‖ :=
        hle Q₁.transpose Q₂.transpose _ (by rw [Matrix.transpose_transpose]; exact mul_eq_one_comm.mp hQ₁)
          (by rw [Matrix.transpose_transpose]; exact hQ₂')

/-- **Direct Bridge to `FullBlockGaugeDescent`:**
Muon polar updates commute identically with `FullBlockGaugeDescent`'s `O(d)` scalar Pre-RMSNorm
residual-stream gauge: updating `W' = W - η • P` before or after orthogonal frame rotation
`Q ∈ O(d)` yields identical post-RMSNorm activations `Q *ᵥ (W' *ᵥ rmsNormScalar eps c x)`. -/
theorem muon_preserves_rmsNorm_orthogonal_gauge {d r : ℕ}
    (Q : Matrix (Fin d) (Fin d) ℝ) (hQ : Q.transpose * Q = 1)
    (W : Matrix (Fin d) (Fin d) ℝ) (U V : Matrix (Fin d) (Fin r) ℝ)
    (η eps c : ℝ) (x : Fin d → ℝ) :
    let W' := W - η • polarFactor U V
    let W_rot' := (Q * W * Q.transpose) - η • polarFactor (Q * U) (Q * V)
    W_rot'.mulVec (rmsNormScalar eps c (Q.mulVec x)) =
      Q.mulVec (W'.mulVec (rmsNormScalar eps c x)) := by
  intro W' W_rot'
  have hW_eq : W_rot' = Q * W' * Q.transpose := by
    dsimp only [W_rot', W', polarFactor]
    rw [Matrix.transpose_mul, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul]
    simp only [Matrix.mul_assoc]
  rw [hW_eq, rmsNormScalar_orthogonal_equivariant eps c Q hQ x, Matrix.mul_assoc,
    ← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.mulVec_mulVec _ Q.transpose Q,
    hQ, Matrix.one_mulVec]

/-- Elementwise sign update `sign(G)` (the idealized Adam / SignSGD direction). -/
def entrywiseSign {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) : Matrix (Fin m) (Fin n) ℝ :=
  fun i j => if 0 < M i j then 1 else if M i j < 0 then -1 else 0

/-- **Explicit `O(2)` Symmetry-Breaking Witness for Coordinatewise `sign` / Adam Updates (Theorem 2b):**
Under the 45° orthogonal rotation `Q = (1/√2) [[1, -1], [1, 1]] ∈ O(2)` and rank-1 gradient
`G = [[1, 0], [0, 0]]`, `entrywiseSign (Q G Qᵀ) ≠ Q (entrywiseSign G) Qᵀ` (entry `(0, 0)` is
`1` vs. `1/2`), proving coordinatewise sign/Adam breaks `O(2)` equivariance while Muon preserves
full `O(m) × O(n)`. -/
theorem signUpdate_breaks_O2_equivariance :
    ∃ (Q G : Matrix (Fin 2) (Fin 2) ℝ),
      Q.transpose * Q = 1 ∧ Q * Q.transpose = 1 ∧
        entrywiseSign (Q * G * Q.transpose) ≠ Q * entrywiseSign G * Q.transpose := by
  let s : ℝ := (Real.sqrt 2)⁻¹
  have hs_sq : s * s = 1 / 2 := by
    dsimp only [s]; rw [← mul_inv, Real.mul_self_sqrt (by norm_num : (0 : ℝ) ≤ 2)]; norm_num
  let Q : Matrix (Fin 2) (Fin 2) ℝ := ![![s, -s], ![s, s]]
  let G : Matrix (Fin 2) (Fin 2) ℝ := ![![1, 0], ![0, 0]]
  refine ⟨Q, G, ?_, ?_, ?_⟩
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [Q, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two] <;> linarith [hs_sq]
  · ext i j; fin_cases i <;> fin_cases j <;>
      simp [Q, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two] <;> linarith [hs_sq]
  · intro heq
    have h00 := congrFun (congrFun heq 0) 0
    have hG_sign : entrywiseSign G = G := by ext i j; fin_cases i <;> fin_cases j <;> simp [entrywiseSign, G]
    have hQGQ00 : (Q * G * Q.transpose) 0 0 = 1 / 2 := by
      simp [Q, G, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two]; linarith [hs_sq]
    have hlhs : entrywiseSign (Q * G * Q.transpose) 0 0 = 1 := by simp only [entrywiseSign, hQGQ00]; norm_num
    rw [hlhs, hG_sign, hQGQ00] at h00
    norm_num at h00

end OrthogonalEquivariance

section DeterministicInvertibilityRetention

/-- Every Muon step `-η • P` (`η ≥ 0`, `0 < r`) has EXACT operator norm `η`, completely
independent of gradient singular-value magnitudes! -/
theorem muon_step_opNorm_exact {m n r : ℕ} (hr : 0 < r) {η : ℝ} (hη : 0 ≤ η)
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) :
    ‖matToCLM (-(η • polarFactor U V))‖ = η := by
  have hmap : matToCLM (-(η • polarFactor U V)) = -(η • matToCLM (polarFactor U V)) := by
    ext v i; simp [matToCLM, Matrix.toLpLin_apply]
  rw [hmap, norm_neg, norm_smul, Real.norm_of_nonneg hη, polarFactor_opNorm_eq_one hr U V hU hV, mul_one]

/-- Gradient-norm-independent single-step operator-norm drift bound:
`‖W₀ - η • P‖_op ≤ ‖W₀‖_op + η` (for `η ≥ 0`). -/
theorem muon_weight_opNorm_drift_le {m n r : ℕ} {η : ℝ} (hη : 0 ≤ η)
    (W₀ : Matrix (Fin m) (Fin n) ℝ)
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) :
    ‖matToCLM (W₀ - η • polarFactor U V)‖ ≤ ‖matToCLM W₀‖ + η := by
  have hmap : matToCLM (W₀ - η • polarFactor U V) = matToCLM W₀ - η • matToCLM (polarFactor U V) := by
    ext v i; simp [matToCLM, Matrix.toLpLin_apply]
  rw [hmap]
  calc ‖matToCLM W₀ - η • matToCLM (polarFactor U V)‖
      ≤ ‖matToCLM W₀‖ + ‖η • matToCLM (polarFactor U V)‖ := norm_sub_le _ _
    _ = ‖matToCLM W₀‖ + η * ‖matToCLM (polarFactor U V)‖ := by rw [norm_smul, Real.norm_of_nonneg hη]
    _ ≤ ‖matToCLM W₀‖ + η * 1 := add_le_add_right (mul_le_mul_of_nonneg_left (polarFactor_opNorm_le_one U V hU hV) hη) _
    _ = ‖matToCLM W₀‖ + η := by ring

/-- Multi-step Muon trajectory `W_{t+1} = W_t - η_t • polarFactor (U_t) (V_t)`. -/
def muonWeightSeq {m n r : ℕ} (W₀ : Matrix (Fin m) (Fin n) ℝ) (η : ℕ → ℝ)
    (U : ℕ → Matrix (Fin m) (Fin r) ℝ) (V : ℕ → Matrix (Fin n) (Fin r) ℝ) :
    ℕ → Matrix (Fin m) (Fin n) ℝ
  | 0 => W₀
  | t + 1 => muonWeightSeq W₀ η U V t - η t • polarFactor (U t) (V t)

/-- Gradient-norm-independent `T`-step spectral norm envelope:
`‖W_T‖_op ≤ ‖W₀‖_op + ∑_{t < T} η_t`. -/
theorem muon_multiStep_opNorm_le {m n r : ℕ} (W₀ : Matrix (Fin m) (Fin n) ℝ)
    (η : ℕ → ℝ) (hη : ∀ t, 0 ≤ η t)
    (U : ℕ → Matrix (Fin m) (Fin r) ℝ) (V : ℕ → Matrix (Fin n) (Fin r) ℝ)
    (hU : ∀ t, (U t).transpose * U t = 1) (hV : ∀ t, (V t).transpose * V t = 1) (T : ℕ) :
    ‖matToCLM (muonWeightSeq W₀ η U V T)‖ ≤ ‖matToCLM W₀‖ + ∑ t ∈ Finset.range T, η t := by
  induction T with
  | zero => simp [muonWeightSeq]
  | succ T ih =>
    rw [muonWeightSeq, Finset.sum_range_succ]
    linarith [muon_weight_opNorm_drift_le (hη T) (muonWeightSeq W₀ η U V T) (U T) (V T) (hU T) (hV T)]

/-- **Deterministic Pre-Norm Residual Block Invertibility Retention Across Muon Updates (Theorem 4 — `ResidualBiLipschitzInvertibility` Bridge):**
For a Pre-Norm residual block `x ↦ x + W (g (normVec D eps x))` on `EuclideanSpace ℝ (Fin d)`
with `L_g`-Lipschitz branch `g`, if `(‖W₀‖_op + η) * L_g < √ε`, then after ANY Muon polar update
`W₁ = W₀ - η • U Vᵀ` (regardless of raw gradient norm!), the updated residual block is
**deterministically globally bijective** (wired directly to
`ResidualBiLipschitzInvertibility.prenorm_clm_comp_bijective`). -/
theorem muon_preserves_prenorm_bijectivity {d r : ℕ} {D eps L_g η : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hLg : 0 ≤ L_g) (hη : 0 ≤ η)
    (W₀ : Matrix (Fin d) (Fin d) ℝ)
    (U V : Matrix (Fin d) (Fin r) ℝ) (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (g : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (hgLip : ∀ x y, ‖g x - g y‖ ≤ L_g * ‖x - y‖)
    (hcrit : (‖matToCLM W₀‖ + η) * L_g < Real.sqrt eps) :
    Function.Bijective
      (prenormResBlock D eps (fun z => matToCLM (W₀ - η • polarFactor U V) (g z))) :=
  prenorm_clm_comp_bijective hD heps hLg (matToCLM (W₀ - η • polarFactor U V)) g hgLip
    (lt_of_le_of_lt (mul_le_mul_of_nonneg_right (muon_weight_opNorm_drift_le hη W₀ U V hU hV) hLg) hcrit)

/-- Multi-step Pre-Norm bijectivity retention across `T` Muon updates:
`(‖W₀‖_op + ∑_{t < T} η_t) * L_g < √ε` certifies global bijectivity at step `T`. -/
theorem muon_multiStep_preserves_prenorm_bijectivity {d r : ℕ} {D eps L_g : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hLg : 0 ≤ L_g)
    (W₀ : Matrix (Fin d) (Fin d) ℝ) (η : ℕ → ℝ) (hη : ∀ t, 0 ≤ η t)
    (U V : ℕ → Matrix (Fin d) (Fin r) ℝ)
    (hU : ∀ t, (U t).transpose * U t = 1) (hV : ∀ t, (V t).transpose * V t = 1)
    (g : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (hgLip : ∀ x y, ‖g x - g y‖ ≤ L_g * ‖x - y‖)
    (T : ℕ) (hcrit : (‖matToCLM W₀‖ + ∑ t ∈ Finset.range T, η t) * L_g < Real.sqrt eps) :
    Function.Bijective
      (prenormResBlock D eps (fun z => matToCLM (muonWeightSeq W₀ η U V T) (g z))) :=
  prenorm_clm_comp_bijective hD heps hLg (matToCLM (muonWeightSeq W₀ η U V T)) g hgLip
    (lt_of_le_of_lt (mul_le_mul_of_nonneg_right (muon_multiStep_opNorm_le W₀ η hη U V hU hV T) hLg) hcrit)

end DeterministicInvertibilityRetention

end

end SequenceOptim.Training.MuonSpectralNormGauge
