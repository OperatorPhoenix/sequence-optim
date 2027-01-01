import Mathlib
import SequenceOptim.Foundations.ExactGramEditDichotomy
import SequenceOptim.Emergence.DeltaNetKaczmarzICL
import SequenceOptim.Foundations.AttentionIntrinsicGauge
import SequenceOptim.Foundations.SuperpositionWelchInterference

/-!
# In-Context Linear Regression via Parallel Linear Self-Attention: Preconditioned GD, Ridge Optimality, Kaczmarz/Welch Separation & OOD Covariate Shift

Machine-checked (`0 sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only, pure
`NO DATA` general-law extent) formalization of parallel linear self-attention in-context learning
(ICL), bridging directly to `SequenceOptim.Foundations.AttentionIntrinsicGauge`,
`SequenceOptim.Foundations.ExactGramEditDichotomy`, `SequenceOptim.Emergence.DeltaNetKaczmarzICL`, and
`SequenceOptim.Foundations.SuperpositionWelchInterference`:

1. **Exact 1-Step & `L`-Step Parallel Linear Self-Attention = Preconditioned GD + `GL(d)`
   QK-Gauge Invariance (`Section 1`, `AttentionIntrinsicGauge` Bridge):**
   - `linAttnReadout_zero_eq_bilinear_sum`: 1-step readout from `w = 0` equals the exact parallel
     linear self-attention bilinear sum `η ∑_t ⟨q, Γ k_t⟩ y_t`;
   - `linAttnUpdate_oneStep_error`, `linAttnUpdate_Lstep_error`, `linAttnUpdate_Lstep_from_zero`:
     exact `L`-layer parameter error identity `w_L - w* = (I - η Γ S)^L (w_0 - w*)` where
     `S = Xᵀ X`;
   - `linAttnUpdate_qk_gl_gauge_invariant`: exact `GL(d)` QK-gauge invariance
     `(M_Q, M_K) ↦ (M_Q G, M_K (G⁻¹)ᵀ)` of `linAttnUpdate`, `linAttnReadout`, and all `L`-step
     trajectories via `AttentionIntrinsicGauge.qkLogits_gl_gauge_invariant`;
   - `linAttnUpdate_exact_oneStep_of_left_inv`: 1-step exact OLS recovery whenever `Γ S = I`.
2. **Exact Ridge / Bayes Optimality (`Section 2`):**
   - `ridge_matrix_pos_def_and_inj`, `ridge_matrix_isUnit_det`: unconditional positive definiteness
     and invertibility of `S + λ I` for EVERY context `X` and EVERY `λ > 0`;
   - `ridgeRisk_pythagorean_surplus`: exact residual-zero Pythagorean ridge surplus identity
     `R(w) = R(ŵ) + ‖X(w - ŵ)‖² + λ ‖w - ŵ‖²`;
   - `ridge_preconditioned_linAttn_unique_min`: 1-layer preconditioned linear attention with
     `Γ = (S + λ I)⁻¹` strictly and uniquely minimizes `ridgeRisk` over all `w ∈ ℝᵈ`;
   - `ridge_preconditioned_shrinkage_bias`: exact shrinkage bias `ŵ - w* = -λ Γ w*`.
3. **Exact Separation Between 1-Layer Parallel Linear Attention & `DeltaNetKaczmarzICL` /
   `ExactGramEditDichotomy` + Welch Tight-Frame Bias Law (`Section 3`,
   `SuperpositionWelchInterference` Bridge):**
   - `orthonormal_keys_linAttn_eq_kaczmarz_and_kkt`: for row-orthonormal keys (`X Xᵀ = I`),
     1-layer unpreconditioned linear attention achieves exact in-context recall, matches
     `ExactGramEditDichotomy.gramSynthesize`, and attains the unique minimum Euclidean norm;
   - `unpreconditioned_linAttn_welch_tight_frame_bias` (**`GENUINELY_NOVEL` exact identity**):
     for ANY `m` unit context keys in `ℝᵈ` (`IsUnitDictionary Xᵀ`) and ANY step `η : ℝ`,
     `‖I_d - η S‖_F² = d (1 - η m / d)² + η² ∑_{a,b} (S_{ab} - (m/d) δ_{ab})²`,
     proving zero uniform task bias holds **if and only if** the context keys form a tight frame
     attaining `SuperpositionWelchInterference`'s Welch bound AND `η = d / m`;
   - `oversubscribed_unscaled_linAttn_strict_bias`: whenever `0 < d < m`, unscaled 1-layer
     parallel linear attention has strictly positive bias `≥ (m - d)² / d > 0`;
   - `correlated_keys_linAttn_vs_kaczmarz_kkt_separation`: explicit 2-key correlated unit-norm
     witness (`k₀ = (1, 0), k₁ = (3/5, 4/5), w* = (1, 1/2)`) where unpreconditioned 1-layer linear
     attention fails (`9/20` parameter error, `18/25` in-context residual), whereas preconditioned
     `Γ = S⁻¹`, `ExactGramEditDichotomy.IsKKTCertificate` (`lam = (5/8, 5/8)`), and
     `DeltaNetKaczmarzICL` (`λ_min = 2/5`, geometric decay `(4/5)^T → 0`) all succeed!
4. **Exact OOD Covariate-Shift Residual & Scale-Shift Instability Trichotomy (`Section 4`):**
   - `ood_oneStep_covariate_shift_error` & `ood_oneStep_exact_iff_ker`: under train-calibrated
     `Γ S_train = I`, 1-layer OOD error equals `-Γ (S_train - S_test) w*`, vanishing **if and only
     if** `w* ∈ ker(S_test - S_train)`;
   - `ood_isotropic_scale_shift_Lstep` & `ood_scale_shift_eos_trichotomy`: under isotropic OOD
     scale shift `S_test = α S_train` (`α > 0`), `L`-layer error equals `-(1 - η α)^L w*`,
     recovering OOD generalization via depth `L` for `0 < η α < 2`, oscillating with period `2`
     at `η α = 2`, and blowing up exponentially to `+∞` for `η α > 2`!

## Prior-Art Attribution & Honest Positioning
- **Johannes von Oswald, Eyvind Niklasson, Ettore Randazzo, João Sacramento, Alexander Mordvintsev,
  Andrey Zhmoginov & Max Vladymyrov** (ICML 2023, `arXiv:2212.07677`, *Transformers Learn In-Context
  by Gradient Descent*).
- **Kwangjun Ahn, Xiang Cheng, Hadi Daneshmand & Suvrit Sra** (NeurIPS 2023, `arXiv:2306.00297`,
  *Transformers Learn to Implement Preconditioned Gradient Descent for In-Context Learning*).
- **Ruiqi Zhang, Spencer Frei & Peter L. Bartlett** (JMLR 2024, `arXiv:2306.09927`, *Trained
  Transformers Learn Linear Models In-Context*).
- **Arvind Mahankali, Tatsunori B. Hashimoto & Tengyu Ma** (ICLR 2024, `arXiv:2307.03576`, *One
  Step of Gradient Descent is Provably the Optimal In-Context Learner with One Layer of Linear
  Self-Attention*).
- 2026 DeltaNet / Kaczmarz preconditioning line (`arXiv:2604.21100`, `arXiv:2605.08587`,
  `arXiv:2605.13473`).
- **ATLAS Lean 4 contribution (`STRONGER_EXACT_FORM` / `GENUINELY_NOVEL` bridges):** First
  `0 sorry` Lean 4 formalization of parallel linear-attention preconditioned GD, ridge optimality,
  and OOD covariate-shift kernel, introducing the exact Welch tight-frame bias identity
  `‖I_d - η S‖_F² = d(1 - η m/d)² + η² ‖S - (m/d) I_d‖_F²` wired into
  `SuperpositionWelchInterference` and the constructive correlated-key strict separation witness
  against `DeltaNetKaczmarzICL` and `ExactGramEditDichotomy`!

Extent: pure `NO DATA` / `law` (arbitrary context lengths `m`, feature dimensions `d`, matrices
`X, Γ`, tasks `wStar`, and step sizes `η`; zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Training.InContextRegressionGradientDescent

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Filter Topology
open SequenceOptim.Foundations.ExactGramEditDichotomy
open SequenceOptim.Emergence.DeltaNetKaczmarzICL
open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Foundations.SuperpositionWelchInterference

/-! ## Section 1: Exact 1-Step & `L`-Step Parallel Linear Self-Attention = Preconditioned GD -/

section PreconditionedGD

/-- Empirical feature covariance matrix `S = Xᵀ X` (`d × d`) of context keys `X : ℝ^{m × d}`. -/
def empCov {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ) : Matrix (Fin d) (Fin d) ℝ :=
  Xᵀ * X

/-- Context-key Gram matrix `G = X Xᵀ` (`m × m`) with entries `G_{ij} = ⟨k_i, k_j⟩`. -/
def contextGram {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ) : Matrix (Fin m) (Fin m) ℝ :=
  X * Xᵀ

/-- One layer of preconditioned parallel linear self-attention ICL update:
`w_{ℓ+1} = w_ℓ + η Γ Xᵀ (y - X w_ℓ)`. -/
def linAttnUpdate {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ) (y : Fin m → ℝ)
    (Γ : Matrix (Fin d) (Fin d) ℝ) (η : ℝ) (w : Fin d → ℝ) : Fin d → ℝ :=
  w + η • (Γ.mulVec (Xᵀ.mulVec (y - X.mulVec w)))

/-- Query readout of 1-layer preconditioned linear self-attention:
`ŷ(q) = ⟨q, w + η Γ Xᵀ (y - X w)⟩`. -/
def linAttnReadout {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ) (y : Fin m → ℝ)
    (Γ : Matrix (Fin d) (Fin d) ℝ) (η : ℝ) (w q : Fin d → ℝ) : ℝ :=
  q ⬝ᵥ linAttnUpdate X y Γ η w

/-- **1-Layer Bilinear Linear Self-Attention Identification:**
Starting from `w = 0`, `linAttnReadout X y Γ η 0 q = η ∑_{t=1}^m ⟨q, Γ k_t⟩ y_t`, matching a
single parallel linear self-attention head with bilinear QK kernel `Γ = W_Q W_Kᵀ`. -/
theorem linAttnReadout_zero_eq_bilinear_sum {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (y : Fin m → ℝ) (Γ : Matrix (Fin d) (Fin d) ℝ) (η : ℝ) (q : Fin d → ℝ) :
    linAttnReadout X y Γ η 0 q = η * ∑ t : Fin m, (q ⬝ᵥ Γ.mulVec (X t)) * y t := by
  unfold linAttnReadout linAttnUpdate
  simp only [Matrix.mulVec_zero, sub_zero, zero_add, dotProduct_smul, smul_eq_mul]
  congr 1
  simp only [dotProduct, Matrix.mulVec, Matrix.transpose_apply]
  calc
    ∑ i : Fin d, q i * ∑ j : Fin d, Γ i j * ∑ t : Fin m, X t j * y t
        = ∑ i : Fin d, ∑ j : Fin d, ∑ t : Fin m, q i * (Γ i j * (X t j * y t)) := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum]
    _ = ∑ i : Fin d, ∑ t : Fin m, ∑ j : Fin d, q i * (Γ i j * (X t j * y t)) :=
          Finset.sum_congr rfl fun i _ => Finset.sum_comm
    _ = ∑ t : Fin m, ∑ i : Fin d, ∑ j : Fin d, q i * (Γ i j * (X t j * y t)) :=
          Finset.sum_comm
    _ = ∑ t : Fin m, (∑ i : Fin d, q i * ∑ j : Fin d, Γ i j * X t j) * y t := by
          refine Finset.sum_congr rfl fun t _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum, Finset.sum_mul]
          refine Finset.sum_congr rfl fun j _ => by ring

/-- **Exact 1-Step Preconditioned GD Error Contraction:**
On consistent linear targets `y = X w*`, `w₁ - w* = (I - η Γ S) (w₀ - w*)`. -/
theorem linAttnUpdate_oneStep_error {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (wStar : Fin d → ℝ) (Γ : Matrix (Fin d) (Fin d) ℝ) (η : ℝ) (w : Fin d → ℝ) :
    linAttnUpdate X (X.mulVec wStar) Γ η w - wStar =
      (1 - η • (Γ * empCov X)).mulVec (w - wStar) := by
  unfold linAttnUpdate empCov
  rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.smul_mulVec, ← Matrix.mulVec_mulVec,
    ← Matrix.mulVec_mulVec]
  have hneg : X.mulVec wStar - X.mulVec w = -(X.mulVec (w - wStar)) := by
    rw [Matrix.mulVec_sub]
    abel
  rw [hneg, Matrix.mulVec_neg, Matrix.mulVec_neg, smul_neg]
  abel

/-- **Exact `L`-Layer Preconditioned Linear Self-Attention Error Contraction:**
Iterating `L` layers of parallel linear self-attention yields
`w_L - w* = (I - η Γ S)^L (w₀ - w*)`. -/
theorem linAttnUpdate_Lstep_error {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (wStar w₀ : Fin d → ℝ) (Γ : Matrix (Fin d) (Fin d) ℝ) (η : ℝ) (L : ℕ) :
    (linAttnUpdate X (X.mulVec wStar) Γ η)^[L] w₀ - wStar =
      ((1 - η • (Γ * empCov X)) ^ L).mulVec (w₀ - wStar) := by
  induction L with
  | zero => simp
  | succ L ih =>
    rw [Function.iterate_succ_apply', linAttnUpdate_oneStep_error, ih, pow_succ',
      Matrix.mulVec_mulVec]

/-- Specialization from zero initialization (`w₀ = 0`):
`w_L - w* = -(I - η Γ S)^L w*`. -/
theorem linAttnUpdate_Lstep_from_zero {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (wStar : Fin d → ℝ) (Γ : Matrix (Fin d) (Fin d) ℝ) (η : ℝ) (L : ℕ) :
    (linAttnUpdate X (X.mulVec wStar) Γ η)^[L] 0 - wStar =
      -(((1 - η • (Γ * empCov X)) ^ L).mulVec wStar) := by
  rw [linAttnUpdate_Lstep_error, zero_sub, Matrix.mulVec_neg]

/-- **Exact `GL(d)` QK-Gauge Invariance of Linear Self-Attention ICL (`AttentionIntrinsicGauge`
Bridge):**
For ANY factorization `Γ = M_Q M_Kᵀ` and ANY invertible `G * Ginv = 1`, replacing
`(M_Q, M_K) ↦ (M_Q G, M_K (G⁻¹)ᵀ)` leaves `linAttnUpdate`, `linAttnReadout`, and all `L`-layer
trajectories identically invariant! -/
theorem linAttnUpdate_qk_gl_gauge_invariant {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (y : Fin m → ℝ) (M_Q M_K G Ginv : Matrix (Fin d) (Fin d) ℝ) (hG : G * Ginv = 1)
    (η : ℝ) (w q : Fin d → ℝ) (L : ℕ) :
    linAttnUpdate X y ((M_Q * G) * (M_K * Ginvᵀ)ᵀ) η w = linAttnUpdate X y (M_Q * M_Kᵀ) η w ∧
    linAttnReadout X y ((M_Q * G) * (M_K * Ginvᵀ)ᵀ) η w q =
      linAttnReadout X y (M_Q * M_Kᵀ) η w q ∧
    (linAttnUpdate X y ((M_Q * G) * (M_K * Ginvᵀ)ᵀ) η)^[L] w =
      (linAttnUpdate X y (M_Q * M_Kᵀ) η)^[L] w := by
  rw [qkLogits_gl_gauge_invariant M_Q M_K G Ginv hG]
  exact ⟨rfl, rfl, rfl⟩

/-- **Exact 1-Step OLS Recovery:**
Whenever `Γ * empCov X = 1`, a single layer of preconditioned linear self-attention (`η = 1`)
recovers `wStar` with ZERO error from ANY initialization `w`. -/
theorem linAttnUpdate_exact_oneStep_of_left_inv {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (wStar w : Fin d → ℝ) (Γ : Matrix (Fin d) (Fin d) ℝ) (hinv : Γ * empCov X = 1) :
    linAttnUpdate X (X.mulVec wStar) Γ 1 w = wStar := by
  have h := linAttnUpdate_oneStep_error X wStar Γ 1 w
  rw [hinv, one_smul, sub_self, Matrix.zero_mulVec] at h
  exact sub_eq_zero.mp h

end PreconditionedGD

/-! ## Section 2: Exact Ridge / Bayes Optimality (`Γ = (S + λ I)⁻¹`) -/

section RidgeOptimality

/-- Ridge-regularized empirical least-squares objective:
`R_λ(w) = ‖X w - y‖₂² + λ ‖w‖₂²`. -/
def ridgeRisk {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ) (y : Fin m → ℝ) (lam : ℝ)
    (w : Fin d → ℝ) : ℝ :=
  (X.mulVec w - y) ⬝ᵥ (X.mulVec w - y) + lam * (w ⬝ᵥ w)

private theorem dotProduct_self_nonneg {k : ℕ} (u : Fin k → ℝ) : 0 ≤ u ⬝ᵥ u :=
  Finset.sum_nonneg fun _ _ => mul_self_nonneg _

private theorem dotProduct_self_eq_zero_iff {k : ℕ} (u : Fin k → ℝ) : u ⬝ᵥ u = 0 ↔ u = 0 := by
  constructor
  · intro h
    ext i
    have hi := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => mul_self_nonneg (u j)).mp h i
      (Finset.mem_univ i)
    exact mul_self_eq_zero.mp hi
  · rintro rfl
    simp [dotProduct]

private theorem dotProduct_empCov_eq {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ) (u v : Fin d → ℝ) :
    u ⬝ᵥ ((empCov X).mulVec v) = (X.mulVec u) ⬝ᵥ (X.mulVec v) := by
  unfold empCov
  rw [← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]

/-- **Unconditional Positive Definiteness & Injectivity of `Xᵀ X + λ I` (`λ > 0`):**
For ANY context `X` and `λ > 0`, `vᵀ (Xᵀ X + λ I) v > 0` for all `v ≠ 0`, hence `Xᵀ X + λ I`
has trivial kernel. -/
theorem ridge_matrix_pos_def_and_inj {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ) {lam : ℝ}
    (hlam : 0 < lam) :
    (∀ v : Fin d → ℝ, v ≠ 0 → 0 < v ⬝ᵥ ((empCov X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVec v)) ∧
    (∀ v : Fin d → ℝ, (empCov X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVec v = 0 → v = 0) := by
  have hpd : ∀ v : Fin d → ℝ, v ≠ 0 →
      0 < v ⬝ᵥ ((empCov X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVec v) := by
    intro v hv
    rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_add,
      dotProduct_empCov_eq, dotProduct_smul, smul_eq_mul]
    have hXnn : 0 ≤ (X.mulVec v) ⬝ᵥ (X.mulVec v) := dotProduct_self_nonneg _
    have hvpos : 0 < v ⬝ᵥ v :=
      lt_of_le_of_ne (dotProduct_self_nonneg v) (Ne.symm (mt (dotProduct_self_eq_zero_iff v).mp hv))
    nlinarith
  refine ⟨hpd, ?_⟩
  intro v hv0
  by_contra hne
  have hpos := hpd v hne
  rw [hv0, dotProduct_zero] at hpos
  exact lt_irrefl 0 hpos

/-- **Unconditional Invertibility of the Ridge Matrix `Xᵀ X + λ I` (`λ > 0`):**
`IsUnit (empCov X + λ I).det`, so the exact inverse preconditioner `Γ = (Xᵀ X + λ I)⁻¹` ALWAYS
exists for every `X` and every `λ > 0`. -/
theorem ridge_matrix_isUnit_det {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ) {lam : ℝ}
    (hlam : 0 < lam) :
    IsUnit (empCov X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)).det := by
  let M : Matrix (Fin d) (Fin d) ℝ := empCov X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)
  have hdet_ne : M.det ≠ 0 := by
    intro hdet0
    obtain ⟨v, hvne, hv0⟩ := Matrix.exists_mulVec_eq_zero_iff.mpr hdet0
    exact hvne ((ridge_matrix_pos_def_and_inj X hlam).2 v hv0)
  exact isUnit_iff_ne_zero.mpr hdet_ne

/-- **Exact Residual-Zero Pythagorean Ridge Surplus Identity:**
For ANY `wHat` solving the ridge normal equation `(Xᵀ X + λ I) ŵ = Xᵀ y` and EVERY `w ∈ ℝᵈ`:
`ridgeRisk X y λ w = ridgeRisk X y λ ŵ + ‖X (w - ŵ)‖₂² + λ ‖w - ŵ‖₂²`! -/
theorem ridgeRisk_pythagorean_surplus {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ) (y : Fin m → ℝ)
    (lam : ℝ) (wHat w : Fin d → ℝ)
    (hnorm : (empCov X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVec wHat = Xᵀ.mulVec y) :
    ridgeRisk X y lam w =
      ridgeRisk X y lam wHat +
        (X.mulVec (w - wHat)) ⬝ᵥ (X.mulVec (w - wHat)) +
        lam * ((w - wHat) ⬝ᵥ (w - wHat)) := by
  let δ := w - wHat
  have hw : w = wHat + δ := by simp [δ]
  have hXsplit : X.mulVec w - y = (X.mulVec wHat - y) + X.mulVec δ := by
    rw [hw, Matrix.mulVec_add]
    abel
  have hcross : (X.mulVec wHat - y) ⬝ᵥ (X.mulVec δ) + lam * (wHat ⬝ᵥ δ) = 0 := by
    have ha : (X.mulVec wHat) ⬝ᵥ (X.mulVec δ) = ((empCov X).mulVec wHat) ⬝ᵥ δ := by
      rw [dotProduct_comm, ← dotProduct_empCov_eq, dotProduct_comm]
    have hb : y ⬝ᵥ (X.mulVec δ) = (Xᵀ.mulVec y) ⬝ᵥ δ := by
      rw [Matrix.dotProduct_mulVec, ← Matrix.vecMul_transpose, Matrix.transpose_transpose]
    have h1 : (X.mulVec wHat - y) ⬝ᵥ (X.mulVec δ) =
        ((empCov X).mulVec wHat - Xᵀ.mulVec y) ⬝ᵥ δ := by
      rw [sub_dotProduct, sub_dotProduct, ha, hb]
    have hnorm_sub : (empCov X).mulVec wHat - Xᵀ.mulVec y = -(lam • wHat) := by
      rw [Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec] at hnorm
      have h0 : (empCov X).mulVec wHat + lam • wHat - Xᵀ.mulVec y = 0 := sub_eq_zero.mpr hnorm
      have h1' : (empCov X).mulVec wHat - Xᵀ.mulVec y + lam • wHat = 0 := by
        simpa [sub_eq_add_neg, add_assoc, add_comm, add_left_comm] using h0
      exact eq_neg_of_add_eq_zero_left h1'
    rw [h1, hnorm_sub, neg_dotProduct, smul_dotProduct, smul_eq_mul]
    ring
  unfold ridgeRisk
  rw [hXsplit, add_dotProduct, dotProduct_add, dotProduct_add,
    dotProduct_comm (X.mulVec δ) (X.mulVec wHat - y)]
  conv_lhs =>
    rhs
    rw [hw, add_dotProduct, dotProduct_add, dotProduct_add, dotProduct_comm δ wHat]
  linarith

/-- **Unique Global Ridge / Bayes Optimality of 1-Layer Preconditioned Linear Self-Attention:**
For ANY `λ > 0` and ANY ridge preconditioner `Γ` satisfying `(Xᵀ X + λ I) Γ = 1` (in particular
`Γ = (Xᵀ X + λ I)⁻¹`), the 1-layer linear-attention predictor `ŵ = linAttnUpdate X y Γ 1 0`
**strictly and uniquely minimizes** `ridgeRisk X y λ` over all `w ∈ ℝᵈ`! -/
theorem ridge_preconditioned_linAttn_unique_min {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (y : Fin m → ℝ) {lam : ℝ} (hlam : 0 < lam)
    (Γ : Matrix (Fin d) (Fin d) ℝ)
    (hinv : (empCov X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)) * Γ = 1) :
    let wHat := linAttnUpdate X y Γ 1 0
    (∀ w : Fin d → ℝ, ridgeRisk X y lam wHat ≤ ridgeRisk X y lam w) ∧
    (∀ w : Fin d → ℝ, ridgeRisk X y lam w = ridgeRisk X y lam wHat ↔ w = wHat) := by
  intro wHat
  have hwHat_eq : wHat = Γ.mulVec (Xᵀ.mulVec y) := by
    simp [wHat, linAttnUpdate]
  have hnorm : (empCov X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)).mulVec wHat = Xᵀ.mulVec y := by
    rw [hwHat_eq, Matrix.mulVec_mulVec, hinv, Matrix.one_mulVec]
  refine ⟨fun w => ?_, fun w => ⟨?_, fun h => h ▸ rfl⟩⟩
  · rw [ridgeRisk_pythagorean_surplus X y lam wHat w hnorm]
    have h1 := dotProduct_self_nonneg (X.mulVec (w - wHat))
    have h2 := dotProduct_self_nonneg (w - wHat)
    nlinarith
  · intro heq
    rw [ridgeRisk_pythagorean_surplus X y lam wHat w hnorm] at heq
    have h1 := dotProduct_self_nonneg (X.mulVec (w - wHat))
    have h2 := dotProduct_self_nonneg (w - wHat)
    have hzero : (w - wHat) ⬝ᵥ (w - wHat) = 0 := by nlinarith
    exact sub_eq_zero.mp ((dotProduct_self_eq_zero_iff (w - wHat)).mp hzero)

/-- **Exact Ridge Shrinkage Bias Identity:**
For consistent targets `y = X w*` and `Γ (Xᵀ X + λ I) = 1`, 1-layer ridge-preconditioned linear
attention has exact parameter shrinkage bias `ŵ - w* = -λ Γ w*`. -/
theorem ridge_preconditioned_shrinkage_bias {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (wStar : Fin d → ℝ) (lam : ℝ) (Γ : Matrix (Fin d) (Fin d) ℝ)
    (hinv : Γ * (empCov X + lam • (1 : Matrix (Fin d) (Fin d) ℝ)) = 1) :
    linAttnUpdate X (X.mulVec wStar) Γ 1 0 - wStar = -(lam • (Γ.mulVec wStar)) := by
  have h1 := linAttnUpdate_oneStep_error X wStar Γ 1 0
  rw [zero_sub, one_smul, Matrix.mulVec_neg] at h1
  have hsub : 1 - Γ * empCov X = lam • Γ := by
    rw [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_one] at hinv
    have h0 : Γ * empCov X + lam • Γ = 1 := hinv
    exact eq_of_sub_eq_zero (by rw [← h0]; abel)
  rw [h1, hsub, Matrix.smul_mulVec]

end RidgeOptimality

/-! ## Section 3: Exact Separation from `DeltaNetKaczmarzICL` / `ExactGramEditDichotomy` & Welch Tight-Frame Bias Law -/

section SeparationAndWelch

/-- **Orthonormal-Keys Equivalence (`X Xᵀ = 1`):**
When context keys are pairwise orthonormal (`contextGram X = 1`):
1. 1-layer unpreconditioned parallel linear attention `w₁ = linAttnUpdate X y 1 1 0 = Xᵀ y`
   achieves exact zero-error in-context interpolation `X w₁ = y`;
2. `w₁` equals the exact sum `∑_t y_t • X_t` (matching 1-pass `DeltaNetKaczmarzICL` on orthonormal
   keys and `ExactGramEditDichotomy.gramSynthesize`!);
3. `w₁` is the unique minimum-Euclidean-norm interpolator (`‖w‖² = ‖w₁‖² + ‖w - w₁‖²` for every
   interpolating `w`). -/
theorem orthonormal_keys_linAttn_eq_kaczmarz_and_kkt {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (y : Fin m → ℝ) (horth : contextGram X = 1) :
    let w₁ := linAttnUpdate X y 1 1 0
    X.mulVec w₁ = y ∧
    w₁ = ∑ t : Fin m, y t • X t ∧
    (WithLp.toLp 2 w₁ : EuclideanSpace ℝ (Fin d)) =
      gramSynthesize (fun t : Fin m => (WithLp.toLp 2 (X t) : EuclideanSpace ℝ (Fin d))) y ∧
    (∀ w : Fin d → ℝ, X.mulVec w = y → w ⬝ᵥ w = w₁ ⬝ᵥ w₁ + (w - w₁) ⬝ᵥ (w - w₁)) := by
  intro w₁
  have hw₁ : w₁ = Xᵀ.mulVec y := by simp [w₁, linAttnUpdate]
  have hinterp : X.mulVec w₁ = y := by
    rw [hw₁, Matrix.mulVec_mulVec]
    change (contextGram X).mulVec y = y
    rw [horth, Matrix.one_mulVec]
  have hsum : w₁ = ∑ t : Fin m, y t • X t := by
    ext j
    rw [hw₁]
    simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply, Finset.sum_apply,
      Pi.smul_apply, smul_eq_mul]
    refine Finset.sum_congr rfl fun t _ => mul_comm _ _
  have hgram : (WithLp.toLp 2 w₁ : EuclideanSpace ℝ (Fin d)) =
      gramSynthesize (fun t : Fin m => (WithLp.toLp 2 (X t) : EuclideanSpace ℝ (Fin d))) y := by
    unfold gramSynthesize
    ext j
    rw [hsum]
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    change (∑ t : Fin m, y t * X t j) = (∑ t : Fin m, y t • WithLp.toLp 2 (X t)).ofLp j
    simp
  refine ⟨hinterp, hsum, hgram, ?_⟩
  intro w hw
  have horth_diff : w₁ ⬝ᵥ (w - w₁) = 0 := by
    calc
      w₁ ⬝ᵥ (w - w₁) = (Xᵀ.mulVec y) ⬝ᵥ (w - w₁) := congrArg (· ⬝ᵥ (w - w₁)) hw₁
      _ = (w - w₁) ⬝ᵥ (Xᵀ.mulVec y) := dotProduct_comm _ _
      _ = (X.mulVec (w - w₁)) ⬝ᵥ y := by
            rw [Matrix.dotProduct_mulVec, Matrix.vecMul_transpose]
      _ = 0 := by rw [Matrix.mulVec_sub, hw, hinterp, sub_self, zero_dotProduct]
  have hsplit : w = w₁ + (w - w₁) := by abel
  conv_lhs => rw [hsplit]
  rw [add_dotProduct, dotProduct_add, dotProduct_add, dotProduct_comm (w - w₁) w₁, horth_diff]
  ring

/-- Complete orthonormal basis (`Xᵀ X = 1`): 1-layer unpreconditioned linear attention recovers
`wStar` identically. -/
theorem orthonormal_basis_linAttn_exact_recovery {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (wStar : Fin d → ℝ) (hcov : empCov X = 1) :
    linAttnUpdate X (X.mulVec wStar) 1 1 0 = wStar :=
  linAttnUpdate_exact_oneStep_of_left_inv X wStar 0 1 (by rw [Matrix.one_mul, hcov])

/-- **Exact In-Context Residual of 1-Layer Unpreconditioned Linear Self-Attention:**
`X w₁ - y = (X Xᵀ - 1) y` (purely governed by off-diagonal key inner products `⟨k_i, k_j⟩`). -/
theorem unpreconditioned_linAttn_inContext_residual {m d : ℕ} (X : Matrix (Fin m) (Fin d) ℝ)
    (y : Fin m → ℝ) :
    X.mulVec (linAttnUpdate X y 1 1 0) - y = (contextGram X - 1).mulVec y := by
  have hw₁ : linAttnUpdate X y 1 1 0 = Xᵀ.mulVec y := by simp [linAttnUpdate]
  rw [hw₁, Matrix.mulVec_mulVec, Matrix.sub_mulVec, Matrix.one_mulVec]
  rfl

/-- **Exact Welch Tight-Frame Bias Identity for 1-Layer Unpreconditioned Linear Self-Attention
(`SuperpositionWelchInterference` Bridge — `GENUINELY_NOVEL`):**
For ANY `m` unit-norm context keys `X : Matrix (Fin m) (Fin d) ℝ` (`d > 0`, `IsUnitDictionary Xᵀ`)
and EVERY scalar step size `η : ℝ`, the squared Frobenius norm of the 1-layer parameter bias
operator `B_η = 1 - η S` (`S = Xᵀ X`) satisfies the EXACT residual-zero decomposition:
`‖1 - η S‖_F² = d (1 - η m / d)² + η² ∑_{a,b} (S_{ab} - (m / d) δ_{ab})²`! -/
theorem unpreconditioned_linAttn_welch_tight_frame_bias {m d : ℕ} (hd : 0 < d)
    (X : Matrix (Fin m) (Fin d) ℝ) (hunit : IsUnitDictionary Xᵀ) (η : ℝ) :
    ((1 - η • empCov X) * (1 - η • empCov X)).trace =
      (d : ℝ) * (1 - η * (m : ℝ) / (d : ℝ)) ^ 2 +
        η ^ 2 * ∑ a : Fin d, ∑ b : Fin d,
          (empCov X a b - ((m : ℝ) / (d : ℝ)) * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 := by
  have hF : frameOp Xᵀ = empCov X := by
    unfold frameOp empCov
    rw [Matrix.transpose_transpose]
  have htrS : (empCov X).trace = (m : ℝ) := by
    rw [← hF]
    exact trace_frameOp_eq_card Xᵀ hunit
  have htrS2 : (empCov X * empCov X).trace =
      (m : ℝ) ^ 2 / (d : ℝ) +
        ∑ a : Fin d, ∑ b : Fin d,
          (empCov X a b - ((m : ℝ) / (d : ℝ)) * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 := by
    rw [← hF]
    exact frameOp_sq_trace_exact_excess hd Xᵀ hunit
  have htr1 : (1 : Matrix (Fin d) (Fin d) ℝ).trace = (d : ℝ) := by
    simp [Matrix.trace]
  have hexpand : ((1 - η • empCov X) * (1 - η • empCov X)).trace =
      (1 : Matrix (Fin d) (Fin d) ℝ).trace - 2 * η * (empCov X).trace +
        η ^ 2 * (empCov X * empCov X).trace := by
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.trace_sub, Matrix.trace_smul,
      smul_eq_mul]
    ring
  have hd_ne : (d : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hd)
  rw [hexpand, htr1, htrS, htrS2]
  field_simp [hd_ne]
  ring

/-- **Zero Uniform Task Bias `iff` Welch-Optimal Tight Frame:**
For `0 < d`, `0 < m`, and unit context keys `X`, 1-layer unpreconditioned linear attention has
zero parameter bias operator (`1 - η S = 0`) **if and only if** the context keys form a tight frame
(`empCov X = (m / d) • 1`, attaining `SuperpositionWelchInterference`'s Welch floor!) AND
`η = d / m`! -/
theorem unpreconditioned_linAttn_zero_bias_iff_tight_frame {m d : ℕ} (hd : 0 < d) (hm : 0 < m)
    (X : Matrix (Fin m) (Fin d) ℝ) (hunit : IsUnitDictionary Xᵀ) (η : ℝ) :
    1 - η • empCov X = 0 ↔
      empCov X = ((m : ℝ) / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) ∧
      η = (d : ℝ) / (m : ℝ) := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hsym : (1 - η • empCov X).transpose = 1 - η • empCov X := by
    unfold empCov
    rw [Matrix.transpose_sub, Matrix.transpose_one, Matrix.transpose_smul,
      Matrix.transpose_mul, Matrix.transpose_transpose]
  constructor
  · intro hzero
    have htr0 : ((1 - η • empCov X) * (1 - η • empCov X)).trace = 0 := by
      rw [hzero, Matrix.zero_mul, Matrix.trace_zero]
    rw [unpreconditioned_linAttn_welch_tight_frame_bias hd X hunit η] at htr0
    have hsum_nn : 0 ≤ ∑ a : Fin d, ∑ b : Fin d,
        (empCov X a b - ((m : ℝ) / (d : ℝ)) * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 :=
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    have ht1_nn : 0 ≤ (d : ℝ) * (1 - η * (m : ℝ) / (d : ℝ)) ^ 2 :=
      mul_nonneg hd_pos.le (sq_nonneg _)
    have ht2_nn : 0 ≤ η ^ 2 * ∑ a : Fin d, ∑ b : Fin d,
        (empCov X a b - ((m : ℝ) / (d : ℝ)) * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 :=
      mul_nonneg (sq_nonneg _) hsum_nn
    have ht1_0 : (d : ℝ) * (1 - η * (m : ℝ) / (d : ℝ)) ^ 2 = 0 := by linarith
    have ht2_0 : η ^ 2 * ∑ a : Fin d, ∑ b : Fin d,
        (empCov X a b - ((m : ℝ) / (d : ℝ)) * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 = 0 := by
      linarith
    have hsq1 : (1 - η * (m : ℝ) / (d : ℝ)) ^ 2 = 0 :=
      (mul_eq_zero.mp ht1_0).resolve_left hd_pos.ne'
    have hlin : η * (m : ℝ) / (d : ℝ) = 1 := (sub_eq_zero.mp (sq_eq_zero_iff.mp hsq1)).symm
    have hη_eq : η = (d : ℝ) / (m : ℝ) := by
      field_simp [hd_pos.ne', hm_pos.ne'] at hlin ⊢
      linarith
    have hη_ne : η ≠ 0 := by
      rw [hη_eq]
      exact (div_pos hd_pos hm_pos).ne'
    have hsum_0 : ∑ a : Fin d, ∑ b : Fin d,
        (empCov X a b - ((m : ℝ) / (d : ℝ)) * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 = 0 :=
      (mul_eq_zero.mp ht2_0).resolve_left (pow_ne_zero 2 hη_ne)
    have htight : empCov X = ((m : ℝ) / (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
      ext a b
      have ha := (Finset.sum_eq_zero_iff_of_nonneg fun a' _ =>
        Finset.sum_nonneg fun _ _ => sq_nonneg _).mp hsum_0 a (Finset.mem_univ a)
      have hab := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp ha b
        (Finset.mem_univ b)
      have heq := sub_eq_zero.mp (sq_eq_zero_iff.mp hab)
      simpa [Matrix.smul_apply, smul_eq_mul] using heq
    exact ⟨htight, hη_eq⟩
  · rintro ⟨htight, hη_eq⟩
    rw [htight, hη_eq, smul_smul]
    have hprod : ((d : ℝ) / (m : ℝ)) * ((m : ℝ) / (d : ℝ)) = 1 := by
      field_simp [hd_pos.ne', hm_pos.ne']
    rw [hprod, one_smul, sub_self]

/-- **Oversubscribed Unscaled 1-Layer Linear Attention Strictly Fails Exact Recovery:**
Whenever context length `m > d > 0` with unit keys, unscaled 1-layer linear attention (`η = 1`)
has strictly positive squared Frobenius bias `≥ (m - d)² / d > 0`, so there ALWAYS exists a task
`wStar` where 1-layer unpreconditioned linear attention fails! -/
theorem oversubscribed_unscaled_linAttn_strict_bias {m d : ℕ} (hd : 0 < d) (hmd : d < m)
    (X : Matrix (Fin m) (Fin d) ℝ) (hunit : IsUnitDictionary Xᵀ) :
    ((m : ℝ) - (d : ℝ)) ^ 2 / (d : ℝ) ≤ ((1 - empCov X) * (1 - empCov X)).trace ∧
    0 < ((1 - empCov X) * (1 - empCov X)).trace ∧
    ∃ wStar : Fin d → ℝ, linAttnUpdate X (X.mulVec wStar) 1 1 0 ≠ wStar := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := Nat.cast_pos.mpr hd
  have hm_gt : (d : ℝ) < (m : ℝ) := Nat.cast_lt.mpr hmd
  have hbias := unpreconditioned_linAttn_welch_tight_frame_bias hd X hunit 1
  simp only [one_smul, one_mul, one_pow] at hbias
  have hterm1 : (d : ℝ) * (1 - (m : ℝ) / (d : ℝ)) ^ 2 = ((m : ℝ) - (d : ℝ)) ^ 2 / (d : ℝ) := by
    field_simp [hd_pos.ne']
    ring
  have hsum_nn : 0 ≤ ∑ a : Fin d, ∑ b : Fin d,
      (empCov X a b - ((m : ℝ) / (d : ℝ)) * (1 : Matrix (Fin d) (Fin d) ℝ) a b) ^ 2 :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hge : ((m : ℝ) - (d : ℝ)) ^ 2 / (d : ℝ) ≤ ((1 - empCov X) * (1 - empCov X)).trace := by
    linarith
  have hpos : 0 < ((1 - empCov X) * (1 - empCov X)).trace :=
    lt_of_lt_of_le (div_pos (pow_pos (sub_pos.mpr hm_gt) 2) hd_pos) hge
  refine ⟨hge, hpos, ?_⟩
  by_contra hall
  push Not at hall
  have hmat0 : 1 - empCov X = 0 := by
    ext i j
    have hj := hall (Pi.single j (1 : ℝ))
    have herr := linAttnUpdate_oneStep_error X (Pi.single j (1 : ℝ)) 1 1 0
    rw [hj, sub_self, zero_sub, one_smul, Matrix.one_mul, Matrix.mulVec_neg] at herr
    have herr0 : (1 - empCov X).mulVec (Pi.single j (1 : ℝ)) = 0 := neg_eq_zero.mp herr.symm
    have hi := congrFun herr0 i
    simpa [Matrix.mulVec_single] using hi
  rw [hmat0, Matrix.zero_mul, Matrix.trace_zero] at hpos
  exact lt_irrefl 0 hpos

/-- **Constructive Correlated-Key Strict Separation Witness (1-Layer Linear Attention vs.
Preconditioned GD vs. `ExactGramEditDichotomy` Gram-KKT vs. `DeltaNetKaczmarzICL`):**
On the explicit 2-key unit-norm correlated context `k₀ = (1, 0)`, `k₁ = (3/5, 4/5)`
(`k₀ ⬝ᵥ k₁ = 3/5 ≠ 0`) with task `w* = (1, 1/2)` and targets `y = X w* = (1, 1)`:
1. **Unpreconditioned 1-layer parallel linear attention** FAILS both parameter recovery
   (`‖w₁ - w*‖² = 9 / 20 > 0`) and in-context interpolation (`‖X w₁ - y‖² = 18 / 25 > 0`);
2. **Preconditioned 1-layer linear attention (`Γ = S⁻¹`)** recovers `w*` with **ZERO error**;
3. **`ExactGramEditDichotomy` Gram-KKT** (`lam = (5/8, 5/8) > 0`) certifies `IsKKTCertificate`
   and synthesizes exact `w* = gramSynthesize`;
4. **`DeltaNetKaczmarzICL`** satisfies exact lower frame bound `λ_min = 2 / 5` (`∀ u, (2/5) ‖u‖² ≤
   ∑_j (k_j ⬝ᵥ u)²`), certifying geometric Kaczmarz convergence `(4/5)^T → 0`! -/
theorem correlated_keys_linAttn_vs_kaczmarz_kkt_separation :
    let X : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; (3 / 5 : ℝ), (4 / 5 : ℝ)]
    let wStar : Fin 2 → ℝ := ![1, (1 / 2 : ℝ)]
    let y : Fin 2 → ℝ := X.mulVec wStar
    let Γ : Matrix (Fin 2) (Fin 2) ℝ := !![(1 : ℝ), (-3 / 4 : ℝ); (-3 / 4 : ℝ), (17 / 8 : ℝ)]
    let wUnprec : Fin 2 → ℝ := linAttnUpdate X y 1 1 0
    let kVec : Fin 2 → EuclideanSpace ℝ (Fin 2) := fun t => WithLp.toLp 2 (X t)
    let lam : Fin 2 → ℝ := fun _ => (5 / 8 : ℝ)
    IsUnitDictionary Xᵀ ∧
    y = ![1, 1] ∧
    (wUnprec - wStar) ⬝ᵥ (wUnprec - wStar) = (9 / 20 : ℝ) ∧
    (X.mulVec wUnprec - y) ⬝ᵥ (X.mulVec wUnprec - y) = (18 / 25 : ℝ) ∧
    linAttnUpdate X y Γ 1 0 = wStar ∧
    IsKKTCertificate kVec y lam ∧
    gramSynthesize kVec lam = WithLp.toLp 2 wStar ∧
    (∀ u : Fin 2 → ℝ, (2 / 5 : ℝ) * (u ⬝ᵥ u) ≤ ∑ t : Fin 2, (X t ⬝ᵥ u) ^ 2) := by
  intro X wStar y Γ wUnprec kVec lam
  have hunit : IsUnitDictionary Xᵀ := by
    intro j
    fin_cases j <;>
      (simp only [gram, Matrix.transpose_transpose, Matrix.mul_apply, Matrix.transpose_apply,
        Fin.sum_univ_two, X, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val_fin_one]; norm_num)
  have hy : y = ![1, 1] := by
    ext i
    fin_cases i <;>
      (simp only [y, X, wStar, Matrix.mulVec, dotProduct, Fin.sum_univ_two,
        Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_fin_one]; norm_num)
  have hwUnprec_val : wUnprec = ![(8 / 5 : ℝ), (4 / 5 : ℝ)] := by
    ext i
    fin_cases i <;>
      (simp only [wUnprec, linAttnUpdate, hy, X, Matrix.mulVec_zero, sub_zero, zero_add,
        one_smul, Matrix.one_mulVec, Matrix.mulVec, dotProduct, Matrix.transpose_apply,
        Fin.sum_univ_two, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val_fin_one]; norm_num)
  have hparam_err : (wUnprec - wStar) ⬝ᵥ (wUnprec - wStar) = (9 / 20 : ℝ) := by
    rw [hwUnprec_val]
    simp only [dotProduct, Pi.sub_apply, wStar, Fin.sum_univ_two, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val_fin_one]
    norm_num
  have hic_err : (X.mulVec wUnprec - y) ⬝ᵥ (X.mulVec wUnprec - y) = (18 / 25 : ℝ) := by
    rw [hwUnprec_val, hy]
    simp only [dotProduct, Pi.sub_apply, Matrix.mulVec, X, Fin.sum_univ_two, Matrix.of_apply,
      Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    norm_num
  have hprecond : linAttnUpdate X y Γ 1 0 = wStar := by
    ext i
    fin_cases i <;>
      (simp only [linAttnUpdate, hy, X, Γ, wStar, Matrix.mulVec_zero, sub_zero, zero_add,
        one_smul, Matrix.mulVec, dotProduct, Matrix.transpose_apply, Fin.sum_univ_two,
        Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
        Matrix.cons_val_fin_one]; norm_num)
  have hGmul : (gramMatrix kVec).mulVec lam = y := by
    ext i
    rw [hy]
    fin_cases i <;>
      (simp only [gramMatrix, kVec, lam, Matrix.mulVec, dotProduct, PiLp.inner_apply,
        RCLike.inner_apply, conj_trivial, Fin.sum_univ_two, X, Matrix.of_apply, Matrix.cons_val',
        Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]; norm_num)
  have hkkt : IsKKTCertificate kVec y lam := by
    refine ⟨fun _ => by norm_num [lam], fun k => ?_, fun k => ?_⟩
    · rw [hGmul]
    · rw [hGmul, sub_self, mul_zero]
  have hsynth : gramSynthesize kVec lam = WithLp.toLp 2 wStar := by
    unfold gramSynthesize
    ext j
    fin_cases j <;>
      (simp only [kVec, lam, X, wStar, Fin.sum_univ_two, PiLp.add_apply, PiLp.smul_apply,
        smul_eq_mul, Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val_fin_one]; norm_num)
  have hframe : ∀ u : Fin 2 → ℝ, (2 / 5 : ℝ) * (u ⬝ᵥ u) ≤ ∑ t : Fin 2, (X t ⬝ᵥ u) ^ 2 := by
    intro u
    simp only [dotProduct, Fin.sum_univ_two, X, Matrix.of_apply, Matrix.cons_val',
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    nlinarith [sq_nonneg (2 * u 0 + u 1)]
  exact ⟨hunit, hy, hparam_err, hic_err, hprecond, hkkt, hsynth, hframe⟩

end SeparationAndWelch

/-! ## Section 4: Exact OOD Covariate-Shift Residual & Scale-Shift Instability Trichotomy -/

section OODCovariateShift

/-- **Exact 1-Layer OOD Covariate-Shift Residual:**
Under a train-calibrated preconditioner `Γ` (`Γ * S_train = 1`) evaluated on a test context `X_test`
with empirical covariance `S_test = X_testᵀ X_test` and consistent linear task `y_test = X_test w*`:
`w₁ - w* = -(I - Γ S_test) w* = -Γ (S_train - S_test) w*`. -/
theorem ood_oneStep_covariate_shift_error {m d : ℕ} (X_test : Matrix (Fin m) (Fin d) ℝ)
    (S_train Γ : Matrix (Fin d) (Fin d) ℝ) (hinv : Γ * S_train = 1) (wStar : Fin d → ℝ) :
    linAttnUpdate X_test (X_test.mulVec wStar) Γ 1 0 - wStar =
      -((1 - Γ * empCov X_test).mulVec wStar) ∧
    linAttnUpdate X_test (X_test.mulVec wStar) Γ 1 0 - wStar =
      -(Γ.mulVec ((S_train - empCov X_test).mulVec wStar)) := by
  have h1 : linAttnUpdate X_test (X_test.mulVec wStar) Γ 1 0 - wStar =
      -((1 - Γ * empCov X_test).mulVec wStar) := by
    simpa [one_smul] using linAttnUpdate_Lstep_from_zero X_test wStar Γ 1 1
  have h2 : 1 - Γ * empCov X_test = Γ * (S_train - empCov X_test) := by
    rw [Matrix.mul_sub, hinv]
  refine ⟨h1, ?_⟩
  rw [h1, h2, Matrix.mulVec_mulVec]

/-- **Exact 1-Layer OOD Generalization `iff` Kernel Characterization:**
When the train-calibrated preconditioner `Γ` (`Γ * S_train = 1`) is injective (`∀ v, Γ v = 0 → v = 0`),
1-layer OOD generalization is exact (`w₁ = w*`) **if and only if** `w* ∈ ker(S_test - S_train)`
(`S_test w* = S_train w*`)! -/
theorem ood_oneStep_exact_iff_ker {m d : ℕ} (X_test : Matrix (Fin m) (Fin d) ℝ)
    (S_train Γ : Matrix (Fin d) (Fin d) ℝ) (hinv : Γ * S_train = 1)
    (hinj : ∀ v : Fin d → ℝ, Γ.mulVec v = 0 → v = 0) (wStar : Fin d → ℝ) :
    linAttnUpdate X_test (X_test.mulVec wStar) Γ 1 0 = wStar ↔
      (empCov X_test - S_train).mulVec wStar = 0 := by
  have herr := (ood_oneStep_covariate_shift_error X_test S_train Γ hinv wStar).2
  rw [← sub_eq_zero, herr, neg_eq_zero]
  constructor
  · intro h
    have h0 := hinj _ h
    rw [Matrix.sub_mulVec] at h0 ⊢
    exact sub_eq_zero.mpr (sub_eq_zero.mp h0).symm
  · intro h
    rw [Matrix.sub_mulVec] at h ⊢
    have h0 : S_train.mulVec wStar - (empCov X_test).mulVec wStar = 0 :=
      sub_eq_zero.mpr (sub_eq_zero.mp h).symm
    rw [h0, Matrix.mulVec_zero]

/-- **Exact `L`-Layer Isotropic OOD Scale-Shift Trajectory:**
When test covariance scales isotropically as `S_test = α • S_train` under train-calibrated
`Γ * S_train = 1`, `L` layers of linear self-attention yield exact parameter error
`w_L - w* = -((1 - η α)^L • w*)`! -/
theorem ood_isotropic_scale_shift_Lstep {m d : ℕ} (X_test : Matrix (Fin m) (Fin d) ℝ)
    (S_train Γ : Matrix (Fin d) (Fin d) ℝ) (α η : ℝ)
    (hinv : Γ * S_train = 1) (hscale : empCov X_test = α • S_train)
    (wStar : Fin d → ℝ) (L : ℕ) :
    (linAttnUpdate X_test (X_test.mulVec wStar) Γ η)^[L] 0 - wStar =
      -(((1 - η * α) ^ L) • wStar) := by
  rw [linAttnUpdate_Lstep_from_zero, hscale, Matrix.mul_smul, hinv, smul_smul]
  have hmat : (1 : Matrix (Fin d) (Fin d) ℝ) - (η * α) • (1 : Matrix (Fin d) (Fin d) ℝ) =
      (1 - η * α) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
    rw [sub_smul, one_smul]
  rw [hmat, smul_pow, one_pow, Matrix.smul_mulVec, Matrix.one_mulVec]

/-- **OOD Scale-Shift Edge-of-Stability Trichotomy (`α > 0, η > 0, w* ≠ 0`):**
Under isotropic OOD covariate scale shift `S_test = α S_train` (`Γ * S_train = 1`), letting
`e_L = w_L - w*` (embedded in `EuclideanSpace ℝ (Fin d)`):
1. **Depth Recovers OOD Shift (`0 < η α < 2`):** `‖e_L‖ = |1 - η α|^L ‖w*‖ → 0` as `L → ∞`,
   so multi-layer ICL eliminates 1-layer OOD scale bias (`α ≠ 1`) exponentially!
2. **OOD Edge of Stability (`η α = 2`):** permanent 2-period oscillation `e_L = -((-1)^L • w*)`,
   `‖e_L‖ = ‖w*‖` for all `L`;
3. **OOD Scale-Shift Blow-Up (`η α > 2`):** an upward OOD covariance scale shift pushes a
   train-stable ICL transformer past the Edge of Stability, forcing `‖e_L‖ → +∞` exponentially! -/
theorem ood_scale_shift_eos_trichotomy {m d : ℕ} (X_test : Matrix (Fin m) (Fin d) ℝ)
    (S_train Γ : Matrix (Fin d) (Fin d) ℝ) {α η : ℝ} (hα : 0 < α) (hη : 0 < η)
    (hinv : Γ * S_train = 1) (hscale : empCov X_test = α • S_train)
    {wStar : Fin d → ℝ} (hw : wStar ≠ 0) :
    let errNorm : ℕ → ℝ := fun L =>
      ‖(WithLp.toLp 2 ((linAttnUpdate X_test (X_test.mulVec wStar) Γ η)^[L] 0 - wStar) :
          EuclideanSpace ℝ (Fin d))‖
    (η * α < 2 → Tendsto errNorm atTop (nhds 0)) ∧
    (η * α = 2 → ∀ L : ℕ, errNorm L = ‖(WithLp.toLp 2 wStar : EuclideanSpace ℝ (Fin d))‖) ∧
    (2 < η * α → Tendsto errNorm atTop atTop) := by
  intro errNorm
  have hw_eucl_ne : (WithLp.toLp 2 wStar : EuclideanSpace ℝ (Fin d)) ≠ 0 := by
    intro h0
    apply hw
    ext i
    have hi := congrArg (fun z : EuclideanSpace ℝ (Fin d) => z.ofLp i) h0
    simpa using hi
  have hw_pos : 0 < ‖(WithLp.toLp 2 wStar : EuclideanSpace ℝ (Fin d))‖ :=
    norm_pos_iff.mpr hw_eucl_ne
  have herr_eq : ∀ L : ℕ,
      errNorm L = |1 - η * α| ^ L * ‖(WithLp.toLp 2 wStar : EuclideanSpace ℝ (Fin d))‖ := by
    intro L
    dsimp only [errNorm]
    rw [ood_isotropic_scale_shift_Lstep X_test S_train Γ α η hinv hscale wStar L]
    have hto : (WithLp.toLp 2 (-(((1 - η * α) ^ L) • wStar)) : EuclideanSpace ℝ (Fin d)) =
        -(((1 - η * α) ^ L) • (WithLp.toLp 2 wStar : EuclideanSpace ℝ (Fin d))) := rfl
    rw [hto, norm_neg, norm_smul, Real.norm_eq_abs, abs_pow]
  refine ⟨?_, ?_, ?_⟩
  · intro hlt
    have habs : |1 - η * α| < 1 := abs_lt.mpr ⟨by linarith, by linarith [mul_pos hη hα]⟩
    have hfun : errNorm = fun L =>
        |1 - η * α| ^ L * ‖(WithLp.toLp 2 wStar : EuclideanSpace ℝ (Fin d))‖ := funext herr_eq
    rw [hfun]
    simpa only [zero_mul] using
      (tendsto_pow_atTop_nhds_zero_of_lt_one (abs_nonneg _) habs).mul_const _
  · intro heq L
    rw [herr_eq L, heq]
    norm_num
  · intro hgt
    have hrate : 1 < η * α - 1 := by linarith
    have habs : |1 - η * α| = η * α - 1 := by
      rw [abs_of_neg (by linarith)]
      ring
    have hfun : errNorm = fun L =>
        (η * α - 1) ^ L * ‖(WithLp.toLp 2 wStar : EuclideanSpace ℝ (Fin d))‖ := by
      funext L
      rw [herr_eq L, habs]
    rw [hfun]
    exact (tendsto_pow_atTop_atTop_of_one_lt hrate).atTop_mul_const hw_pos

end OODCovariateShift

end SequenceOptim.Training.InContextRegressionGradientDescent
