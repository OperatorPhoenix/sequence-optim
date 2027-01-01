import Mathlib
import SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
import SequenceOptim.Foundations.LoRANuclearNormAndOrbit
import SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap

/-!
# Exact Rademacher Sign Orthogonality, Linear Empirical Rademacher Ceiling and Balanced-LoRA Capacity

Formalizes finite Rademacher sign orthogonality (`rademacher_cross_term_zero`,
`rademacher_sign_orthogonality`, `rademacher_cauchy_schwarz_norm_avg`), linear-ball empirical
Rademacher complexity (`empRademacher_linear_sup_attained`, `empRademacher_linear_ceiling`,
`empRademacher_linear_bounded_input`), Frobenius submultiplicativity (`frobSq_mul_le_mul`), and
`GL(r)`-invariant balanced-LoRA capacity optimality (`lora_frob_le_capacityProxy`,
`loraCapacityProxy_min_iff_balanced_gram`, `loraCapacityProxy_surplus_identity`,
`loraCapacityProxy_unique_orthogonal`, `loraCapacityProxy_ge_nuclear_and_attained`,
`empRademacher_lora_gauge_ceiling`).
-/

namespace SequenceOptim.Training.PACBayesRademacherBounds

set_option autoImplicit false

open scoped BigOperators
open Finset
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap

noncomputable section

section RademacherAndLoRA

/-- Rademacher sign `{false, true} → {-1, +1}`. -/
def rademacherSign (b : Bool) : ℝ :=
  if b then 1 else -1

/-- Signed Rademacher sum `∑_i σ_i x_i` in `EuclideanSpace ℝ (Fin d)`. -/
def rademacherSignedSum {n d : ℕ} (x : Fin n → EuclideanSpace ℝ (Fin d))
    (σ : Fin n → Bool) : EuclideanSpace ℝ (Fin d) :=
  ∑ i : Fin n, rademacherSign (σ i) • x i

/-- Empirical Rademacher complexity of the norm-`B` linear class `w ↦ ⟨w, x⟩` (`‖w‖ ≤ B`):
`R̂_n(B; x) = (n · 2^n)⁻¹ ∑_{σ ∈ {±1}^n} B ‖∑_i σ_i x_i‖`. -/
def empRademacherLinear {n d : ℕ} (B : ℝ) (x : Fin n → EuclideanSpace ℝ (Fin d)) : ℝ :=
  ((n : ℝ) * (2 : ℝ) ^ n)⁻¹ * ∑ σ : Fin n → Bool, B * ‖rademacherSignedSum x σ‖

/-- LoRA Frobenius-sum capacity proxy `(‖B‖_F² + ‖A‖_F²) / 2 = loraCost B A / 2`. -/
def loraCapacityProxy {m r n : ℕ} (B : Matrix (Fin m) (Fin r) ℝ)
    (A : Matrix (Fin r) (Fin n) ℝ) : ℝ :=
  loraCost B A / 2

theorem rademacherSign_sq (b : Bool) : rademacherSign b ^ 2 = 1 := by
  cases b <;> norm_num [rademacherSign]

theorem rademacherSign_mul_self (b : Bool) : rademacherSign b * rademacherSign b = 1 := by
  cases b <;> norm_num [rademacherSign]

theorem rademacherSign_not (b : Bool) : rademacherSign (!b) = -rademacherSign b := by
  cases b <;> norm_num [rademacherSign]

/-- **Exact Rademacher Cross-Term Cancellation (`i ≠ j`):**
`∑_{σ : Fin n → Bool} σ_i σ_j = 0`, proved via bit-flip involution on coordinate `i`. -/
theorem rademacher_cross_term_zero {n : ℕ} {i j : Fin n} (hij : i ≠ j) :
    ∑ σ : Fin n → Bool, rademacherSign (σ i) * rademacherSign (σ j) = 0 := by
  let flip : (Fin n → Bool) → (Fin n → Bool) := fun σ => Function.update σ i (!(σ i))
  have hinv : Function.Involutive flip := fun σ => funext fun k => by
    by_cases hk : k = i
    · subst hk; simp [flip]
    · simp [flip, hk]
  let e : (Fin n → Bool) ≃ (Fin n → Bool) := hinv.toPerm
  let f : (Fin n → Bool) → ℝ := fun σ => rademacherSign (σ i) * rademacherSign (σ j)
  have hreidx : ∑ σ : Fin n → Bool, f (e σ) = ∑ σ : Fin n → Bool, f σ := Equiv.sum_comp e f
  have hneg : ∀ σ : Fin n → Bool, f (e σ) = -f σ := fun σ => by
    dsimp only [f]; rw [show (e σ) i = !(σ i) by simp [e, flip],
      show (e σ) j = σ j by simp [e, flip, hij.symm], rademacherSign_not]; ring
  rw [Finset.sum_congr rfl fun σ _ => hneg σ, Finset.sum_neg_distrib] at hreidx; linarith

/-- **Exact Rademacher Sign Orthogonality (`𝔼_σ[‖∑ σ_i x_i‖²] = ∑ ‖x_i‖²`).** -/
theorem rademacher_sign_orthogonality {n d : ℕ} (x : Fin n → EuclideanSpace ℝ (Fin d)) :
    ((2 : ℝ) ^ n)⁻¹ * ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖ ^ 2 =
      ∑ i : Fin n, ‖x i‖ ^ 2 := by
  have h2n_pos : (0 : ℝ) < (2 : ℝ) ^ n := by positivity
  have hcoord : ∀ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖ ^ 2 =
      ∑ k : Fin d, ∑ i : Fin n, ∑ j : Fin n,
        (rademacherSign (σ i) * rademacherSign (σ j)) * (x i k * x j k) := fun σ => by
    rw [EuclideanSpace.norm_sq_eq]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hval : (rademacherSignedSum x σ) k = ∑ i : Fin n, rademacherSign (σ i) * x i k := by
      unfold rademacherSignedSum; simp [Finset.sum_apply, smul_eq_mul]
    rw [Real.norm_eq_abs, sq_abs, hval, sq, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
  have hsum : ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖ ^ 2 = (2 : ℝ) ^ n * ∑ i : Fin n, ‖x i‖ ^ 2 := by
    rw [Finset.sum_congr rfl fun σ _ => hcoord σ, Finset.sum_comm]
    have hinner : ∀ k : Fin d, ∑ σ : Fin n → Bool, ∑ i : Fin n, ∑ j : Fin n,
        (rademacherSign (σ i) * rademacherSign (σ j)) * (x i k * x j k) = (2 : ℝ) ^ n * ∑ i : Fin n, (x i k) ^ 2 :=
      fun k => by
        rw [Finset.sum_comm]
        have hterm : ∀ i : Fin n, ∑ σ : Fin n → Bool, ∑ j : Fin n,
            (rademacherSign (σ i) * rademacherSign (σ j)) * (x i k * x j k) = (2 : ℝ) ^ n * (x i k) ^ 2 := fun i => by
          rw [Finset.sum_comm, Finset.sum_eq_single i]
          · rw [← Finset.sum_mul, show ∑ σ : Fin n → Bool, rademacherSign (σ i) * rademacherSign (σ i) =
              (2 : ℝ) ^ n by simp [rademacherSign_mul_self]]; ring
          · intro j _ hji; rw [← Finset.sum_mul, rademacher_cross_term_zero hji.symm, zero_mul]
          · intro hi; exact absurd (Finset.mem_univ i) hi
        rw [Finset.sum_congr rfl fun i _ => hterm i, ← Finset.mul_sum]
    rw [Finset.sum_congr rfl fun k _ => hinner k, ← Finset.mul_sum, Finset.sum_comm]
    exact congrArg _ (Finset.sum_congr rfl fun i _ => by
      rw [EuclideanSpace.norm_sq_eq]; exact Finset.sum_congr rfl fun _ _ => by rw [Real.norm_eq_abs, sq_abs])
  rw [hsum, inv_mul_cancel_left₀ h2n_pos.ne']

/-- **Discrete Cauchy–Schwarz / Jensen Bound on Average Signed-Sum Norm:**
`𝔼_σ[‖∑ σ_i x_i‖] ≤ √(∑ ‖x_i‖²)`. -/
theorem rademacher_cauchy_schwarz_norm_avg {n d : ℕ} (x : Fin n → EuclideanSpace ℝ (Fin d)) :
    ((2 : ℝ) ^ n)⁻¹ * ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖ ≤
      Real.sqrt (∑ i : Fin n, ‖x i‖ ^ 2) := by
  set N : ℝ := (2 : ℝ) ^ n
  have hN_pos : 0 < N := by positivity
  set μ : ℝ := N⁻¹ * ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖
  have hμ_nn : 0 ≤ μ := mul_nonneg (inv_nonneg.mpr hN_pos.le) (Finset.sum_nonneg fun _ _ => norm_nonneg _)
  have hvar : 0 ≤ ∑ σ : Fin n → Bool, (‖rademacherSignedSum x σ‖ - μ) ^ 2 :=
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hexpand : ∑ σ : Fin n → Bool, (‖rademacherSignedSum x σ‖ - μ) ^ 2 =
      (∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖ ^ 2) - N * μ ^ 2 := by
    have hterm : ∀ σ : Fin n → Bool, (‖rademacherSignedSum x σ‖ - μ) ^ 2 =
        ‖rademacherSignedSum x σ‖ ^ 2 - 2 * μ * ‖rademacherSignedSum x σ‖ + μ ^ 2 := fun _ => by ring
    rw [Finset.sum_congr rfl fun σ _ => hterm σ, Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, show ∑ _σ : Fin n → Bool, μ ^ 2 = N * μ ^ 2 by simp [N],
      show ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖ = N * μ by dsimp only [μ]; field_simp [hN_pos.ne']]; ring
  have hμ_sq : μ ^ 2 ≤ N⁻¹ * ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖ ^ 2 := by
    calc μ ^ 2 = N⁻¹ * (N * μ ^ 2) := by field_simp [hN_pos.ne']
      _ ≤ N⁻¹ * ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖ ^ 2 :=
          mul_le_mul_of_nonneg_left (by linarith) (inv_nonneg.mpr hN_pos.le)
  rw [rademacher_sign_orthogonality] at hμ_sq
  have hsqrt := Real.sqrt_le_sqrt hμ_sq; rwa [Real.sqrt_sq hμ_nn] at hsqrt

/-- **Combined Rademacher Sign Orthogonality and Cauchy–Schwarz Norm Ceiling.** -/
theorem rademacher_sign_orthogonality_and_linear_ceiling {n d : ℕ}
    (x : Fin n → EuclideanSpace ℝ (Fin d)) :
    (((2 : ℝ) ^ n)⁻¹ * ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖ ^ 2 =
        ∑ i : Fin n, ‖x i‖ ^ 2) ∧
      (((2 : ℝ) ^ n)⁻¹ * ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖ ≤
        Real.sqrt (∑ i : Fin n, ‖x i‖ ^ 2)) :=
  ⟨rademacher_sign_orthogonality x, rademacher_cauchy_schwarz_norm_avg x⟩

/-- **Exact Linear-Ball Supremum Attainment (`sup_{‖w‖ ≤ B} ∑ σ_i ⟨w, x_i⟩ = B ‖∑ σ_i x_i‖`).** -/
theorem empRademacher_linear_sup_attained {n d : ℕ}
    (x : Fin n → EuclideanSpace ℝ (Fin d)) (σ : Fin n → Bool) {B : ℝ} (hB : 0 ≤ B) :
    (∀ w : EuclideanSpace ℝ (Fin d), ‖w‖ ≤ B →
        ∑ i : Fin n, rademacherSign (σ i) * inner ℝ w (x i) ≤
          B * ‖rademacherSignedSum x σ‖) ∧
      ∃ w : EuclideanSpace ℝ (Fin d), ‖w‖ ≤ B ∧
        ∑ i : Fin n, rademacherSign (σ i) * inner ℝ w (x i) =
          B * ‖rademacherSignedSum x σ‖ := by
  have hlin : ∀ w : EuclideanSpace ℝ (Fin d),
      ∑ i : Fin n, rademacherSign (σ i) * inner ℝ w (x i) = inner ℝ w (rademacherSignedSum x σ) := fun w => by
    unfold rademacherSignedSum; rw [inner_sum]; exact Finset.sum_congr rfl fun _ _ => (real_inner_smul_right _ _ _).symm
  refine ⟨fun w hw => (hlin w) ▸ (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right hw (norm_nonneg _)), ?_⟩
  set s := rademacherSignedSum x σ
  by_cases hs : s = 0
  · exact ⟨0, by simpa using hB, by rw [hlin, hs, inner_zero_right, norm_zero, mul_zero]⟩
  · have hs_pos : 0 < ‖s‖ := norm_pos_iff.mpr hs
    exact ⟨(B / ‖s‖) • s, by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg hB hs_pos.le),
        div_mul_cancel₀ _ hs_pos.ne'], by rw [hlin, real_inner_smul_left, real_inner_self_eq_norm_sq]; field_simp [hs_pos.ne']⟩

/-- **Bartlett–Mendelson Linear Empirical Rademacher Ceiling (`Bartlett & Mendelson 2002`).** -/
theorem empRademacher_linear_ceiling {n d : ℕ} (hn : 0 < n) {B : ℝ} (hB : 0 ≤ B)
    (x : Fin n → EuclideanSpace ℝ (Fin d)) :
    empRademacherLinear B x ≤ (B / (n : ℝ)) * Real.sqrt (∑ i : Fin n, ‖x i‖ ^ 2) := by
  unfold empRademacherLinear
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have h2n_pos : (0 : ℝ) < (2 : ℝ) ^ n := by positivity
  rw [← Finset.mul_sum, show ((n : ℝ) * (2 : ℝ) ^ n)⁻¹ * (B * ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖) =
      (B / (n : ℝ)) * (((2 : ℝ) ^ n)⁻¹ * ∑ σ : Fin n → Bool, ‖rademacherSignedSum x σ‖) by
    field_simp [hn_pos.ne', h2n_pos.ne']]
  exact mul_le_mul_of_nonneg_left (rademacher_cauchy_schwarz_norm_avg x) (div_nonneg hB hn_pos.le)

/-- **Bounded-Input `O(B R / √n)` Linear Rademacher Corollary.** -/
theorem empRademacher_linear_bounded_input {n d : ℕ} (hn : 0 < n) {B R : ℝ} (hB : 0 ≤ B)
    (hR : 0 ≤ R) (x : Fin n → EuclideanSpace ℝ (Fin d)) (hx : ∀ i : Fin n, ‖x i‖ ≤ R) :
    empRademacherLinear B x ≤ B * R / Real.sqrt (n : ℝ) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hsum : ∑ i : Fin n, ‖x i‖ ^ 2 ≤ (n : ℝ) * R ^ 2 :=
    (Finset.sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) (hx i) 2).trans_eq (by simp)
  have hsqrt : Real.sqrt (∑ i : Fin n, ‖x i‖ ^ 2) ≤ Real.sqrt (n : ℝ) * R :=
    (Real.sqrt_le_sqrt hsum).trans_eq (by rw [Real.sqrt_mul hn_pos.le, Real.sqrt_sq hR])
  have hmul := mul_le_mul_of_nonneg_left hsqrt (div_nonneg hB hn_pos.le)
  have hsimp : (B / (n : ℝ)) * (Real.sqrt (n : ℝ) * R) = B * R / Real.sqrt (n : ℝ) := by
    field_simp [hn_pos.ne', (Real.sqrt_pos.mpr hn_pos).ne']; rw [Real.sq_sqrt hn_pos.le]
  linarith [empRademacher_linear_ceiling hn hB x]

/-- **Frobenius Submultiplicativity (`‖B A‖_F² ≤ ‖B‖_F² ‖A‖_F²`).** -/
theorem frobSq_mul_le_mul {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    frobSq (B * A) ≤ frobSq B * frobSq A := by
  unfold frobSq
  calc ∑ i : Fin m, ∑ j : Fin n, ((B * A) i j) ^ 2
      ≤ ∑ i : Fin m, ∑ j : Fin n, (∑ k : Fin r, (B i k) ^ 2) * (∑ k : Fin r, (A k j) ^ 2) :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => by
          simpa [Matrix.mul_apply] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun k => B i k) (fun k => A k j)
    _ = (∑ i : Fin m, ∑ k : Fin r, (B i k) ^ 2) * (∑ j : Fin n, ∑ k : Fin r, (A k j) ^ 2) := by
        rw [Finset.sum_mul]
        exact Finset.sum_congr rfl fun _ _ => (Finset.mul_sum _ _ _).symm
    _ = (∑ i : Fin m, ∑ k : Fin r, (B i k) ^ 2) * (∑ k : Fin r, ∑ j : Fin n, (A k j) ^ 2) := by
        congr 1; exact Finset.sum_comm

/-- **LoRA Frobenius Norm Dominated by Capacity Proxy (`‖B A‖_F ≤ (‖B‖_F² + ‖A‖_F²) / 2`).** -/
theorem lora_frob_le_capacityProxy {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    Real.sqrt (frobSq (B * A)) ≤ loraCapacityProxy B A := by
  unfold loraCapacityProxy loraCost
  have hsq : frobSq (B * A) ≤ ((frobSq B + frobSq A) / 2) ^ 2 :=
    (frobSq_mul_le_mul B A).trans (by nlinarith [sq_nonneg (frobSq B - frobSq A)])
  exact (Real.sqrt_le_sqrt hsq).trans_eq (Real.sqrt_sq (by linarith [frobSq_nonneg B, frobSq_nonneg A]))

/-- **`GL(r)`-Invariant Balanced-Gram Minimality of LoRA Capacity Proxy (`LoRAGaugeOptimality` Bridge).** -/
theorem loraCapacityProxy_min_iff_balanced_gram {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    B.transpose * B = A * A.transpose ↔
      ∀ G : (Matrix (Fin r) (Fin r) ℝ)ˣ,
        loraCapacityProxy B A ≤ loraCapacityProxy (B * G.val) (G.inv * A) := by
  rw [lora_optimal_iff_balanced_gram B A]; unfold loraCapacityProxy
  exact ⟨fun h G => by linarith [h G], fun h G => by linarith [h G]⟩

/-- **Combined LoRA Frobenius-Floor and Balanced-Gram Capacity Optimality Theorem.** -/
theorem lora_balanced_gram_capacity_and_frob_floor {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    (Real.sqrt (frobSq (B * A)) ≤ loraCapacityProxy B A) ∧
      (B.transpose * B = A * A.transpose ↔
        ∀ G : (Matrix (Fin r) (Fin r) ℝ)ˣ,
          loraCapacityProxy B A ≤ loraCapacityProxy (B * G.val) (G.inv * A)) :=
  ⟨lora_frob_le_capacityProxy B A, loraCapacityProxy_min_iff_balanced_gram B A⟩

/-- **Exact `GL(r)` Capacity Surplus Identity at Balanced Gram.** -/
theorem loraCapacityProxy_surplus_identity {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hbal : B.transpose * B = A * A.transpose)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ) :
    loraCapacityProxy (B * G.val) (G.inv * A) =
      loraCapacityProxy B A + frobSq (B * (G.val - G.inv.transpose)) / 2 := by
  unfold loraCapacityProxy; rw [balanced_gram_surplus_identity B A hbal G]; ring

/-- **Strict Uniqueness of Minimum-Capacity LoRA Gauge Up to `O(r)`.** -/
theorem loraCapacityProxy_unique_orthogonal {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hbal : B.transpose * B = A * A.transpose)
    (hinj : ∀ v : Fin r → ℝ, B.mulVec v = 0 → v = 0)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ) :
    loraCapacityProxy (B * G.val) (G.inv * A) = loraCapacityProxy B A ↔
      G.val * G.val.transpose = 1 := by
  rw [← balanced_gram_unique_orthogonal_of_fullColRank B A hbal hinj G]; unfold loraCapacityProxy
  exact ⟨fun h => by linarith, fun h => by linarith⟩

/-- **Variational Nuclear-Norm Floor and Exact Attainment at Balanced SVD Factors.** -/
theorem loraCapacityProxy_ge_nuclear_and_attained {m r n : ℕ}
    (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (σ : Fin r → ℝ) (hσ : ∀ i, 0 ≤ σ i) :
    (∀ (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ),
        (U.transpose * (B * A) * V).trace ≤ loraCapacityProxy B A) ∧
      let B₀ := U * Matrix.diagonal (fun i => Real.sqrt (σ i))
      let A₀ := Matrix.diagonal (fun i => Real.sqrt (σ i)) * V.transpose
      B₀ * A₀ = U * Matrix.diagonal σ * V.transpose ∧
      B₀.transpose * B₀ = A₀ * A₀.transpose ∧
      loraCapacityProxy B₀ A₀ = ∑ i : Fin r, σ i := by
  have hatt := lora_nuclear_norm_attained U V hU hV σ hσ
  dsimp only at hatt ⊢
  exact ⟨fun B A => by unfold loraCapacityProxy; linarith [lora_nuclear_norm_variational_bound B A U V hU hV],
    hatt.1, hatt.2.2.2.1, by unfold loraCapacityProxy; linarith [hatt.2.2.2.2]⟩

/-- **Balanced-LoRA Empirical Rademacher Ceiling (`GL(r)` Gauge Tightening).** -/
theorem empRademacher_lora_gauge_ceiling {m r d n : ℕ} (hn : 0 < n)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin d) ℝ)
    (hbal : B.transpose * B = A * A.transpose)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ)
    (x : Fin n → EuclideanSpace ℝ (Fin d)) :
    (B * G.val) * (G.inv * A) = B * A ∧
      empRademacherLinear (Real.sqrt (frobSq (B * A))) x ≤
        (loraCapacityProxy B A / (n : ℝ)) * Real.sqrt (∑ i : Fin n, ‖x i‖ ^ 2) ∧
      (loraCapacityProxy B A / (n : ℝ)) * Real.sqrt (∑ i : Fin n, ‖x i‖ ^ 2) ≤
        (loraCapacityProxy (B * G.val) (G.inv * A) / (n : ℝ)) *
          Real.sqrt (∑ i : Fin n, ‖x i‖ ^ 2) := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hsqrt_nn : 0 ≤ Real.sqrt (∑ i : Fin n, ‖x i‖ ^ 2) := Real.sqrt_nonneg _
  exact ⟨lora_gl_gauge_invariant B A G,
    (empRademacher_linear_ceiling hn (Real.sqrt_nonneg (frobSq (B * A))) x).trans
      (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (lora_frob_le_capacityProxy B A) hn_pos.le) hsqrt_nn),
    mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right
      ((loraCapacityProxy_min_iff_balanced_gram B A).mp hbal G) hn_pos.le) hsqrt_nn⟩

end RademacherAndLoRA

end

end SequenceOptim.Training.PACBayesRademacherBounds
