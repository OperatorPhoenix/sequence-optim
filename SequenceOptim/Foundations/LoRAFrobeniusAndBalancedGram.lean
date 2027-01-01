import Mathlib
import VerificationKernel.Kernel.Algebra.CouplingGauge

/-!
# LoRA Frobenius Geometry, `GL(r)` Gauge Invariance & Balanced-Gram Optimality (`iff`)

Defines `frobSq` and `loraCost`, wires `frobSq (B * A) = tr((A Aᵀ)(Bᵀ B))` to
`VerificationKernel.Kernel.Algebra.CouplingGauge.coupling_fro`, proves exact `GL(r)` invariance and `O(r)` cost
invariance, proves the exact balanced-Gram quadratic surplus identity and uniqueness up to `O(r)`,
and establishes the elementary `iff` optimality characterization `Bᵀ B = A Aᵀ ↔ global min` via
diagonal and shear probes.
-/

namespace SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram

set_option autoImplicit false

open scoped BigOperators
open Matrix
open VerificationKernel.Mechanics.Recovered.CouplingGauge

section FrobeniusAndGauge

/-- Squared Frobenius norm of a real finite matrix: `‖M‖_F² = ∑ i, ∑ j, (M i j)²`. -/
def frobSq {p q : ℕ} (M : Matrix (Fin p) (Fin q) ℝ) : ℝ :=
  ∑ i : Fin p, ∑ j : Fin q, (M i j) ^ 2

/-- Combined LoRA Frobenius factor penalty `‖B‖_F² + ‖A‖_F²`. -/
def loraCost {m r n : ℕ} (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) : ℝ :=
  frobSq B + frobSq A

theorem frobSq_nonneg {p q : ℕ} (M : Matrix (Fin p) (Fin q) ℝ) : 0 ≤ frobSq M :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem frobSq_eq_zero_iff {p q : ℕ} (M : Matrix (Fin p) (Fin q) ℝ) :
    frobSq M = 0 ↔ M = 0 := by
  unfold frobSq
  constructor
  · intro hz
    have h1 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
      Finset.sum_nonneg fun j _ => sq_nonneg (M i j)).mp hz
    ext i j
    exact sq_eq_zero_iff.mp <| (Finset.sum_eq_zero_iff_of_nonneg fun k _ =>
      sq_nonneg (M i k)).mp (h1 i (Finset.mem_univ i)) j (Finset.mem_univ j)
  · rintro rfl; simp

theorem frobSq_pos_of_ne_zero {p q : ℕ} {M : Matrix (Fin p) (Fin q) ℝ} (hne : M ≠ 0) :
    0 < frobSq M :=
  lt_of_le_of_ne (frobSq_nonneg M) (Ne.symm (mt (frobSq_eq_zero_iff M).mp hne))

theorem frobSq_transpose {p q : ℕ} (M : Matrix (Fin p) (Fin q) ℝ) :
    frobSq M.transpose = frobSq M := by
  unfold frobSq; rw [Finset.sum_comm]; rfl

theorem frobSq_eq_trace_mul_transpose {p q : ℕ} (M : Matrix (Fin p) (Fin q) ℝ) :
    frobSq M = (M * M.transpose).trace := by
  unfold frobSq
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

theorem frobSq_eq_trace_transpose_mul {p q : ℕ} (M : Matrix (Fin p) (Fin q) ℝ) :
    frobSq M = (M.transpose * M).trace := by
  rw [frobSq_eq_trace_mul_transpose, Matrix.trace_mul_comm]

/-- **`CouplingGauge.coupling_fro` Bridge:**
The squared Frobenius norm of the LoRA product `B * A` depends exclusively on the two `r × r`
Gram matrices `G_A = A Aᵀ` and `G_B = Bᵀ B`: `‖B A‖_F² = tr((A Aᵀ)(Bᵀ B))`. -/
theorem frobSq_mul_eq_gram_trace {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    frobSq (B * A) = ((A * A.transpose) * (B.transpose * B)).trace := by
  rw [frobSq_eq_trace_mul_transpose]; exact coupling_fro n m r B A

/-- **`GL(r)` LoRA Gauge Invariance:**
For every invertible `r × r` matrix `G ∈ GL(r, ℝ)`, `(B * G) * (G⁻¹ * A) = B * A`. -/
theorem lora_gl_gauge_invariant {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ) :
    (B * G.val) * (G.inv * A) = B * A := by
  calc (B * G.val) * (G.inv * A) = B * ((G.val * G.inv) * A) := by simp only [Matrix.mul_assoc]
    _ = B * A := by rw [G.val_inv, Matrix.one_mul]

/-- Orthogonal right multiplication preserves Frobenius norm: `Q * Qᵀ = 1 → ‖B Q‖_F² = ‖B‖_F²`. -/
theorem frobSq_mul_orthogonal {m r : ℕ} (B : Matrix (Fin m) (Fin r) ℝ)
    (Q : Matrix (Fin r) (Fin r) ℝ) (hQ : Q * Q.transpose = 1) :
    frobSq (B * Q) = frobSq B := by
  rw [frobSq_eq_trace_mul_transpose, frobSq_eq_trace_mul_transpose, Matrix.transpose_mul]
  calc ((B * Q) * (Q.transpose * B.transpose)).trace
      = (B * (Q * Q.transpose) * B.transpose).trace := by simp only [Matrix.mul_assoc]
    _ = (B * B.transpose).trace := by rw [hQ, Matrix.mul_one]

/-- Orthogonal left multiplication preserves Frobenius norm: `Qᵀ * Q = 1 → ‖Q A‖_F² = ‖A‖_F²`. -/
theorem frobSq_orthogonal_mul {r n : ℕ} (Q : Matrix (Fin r) (Fin r) ℝ)
    (A : Matrix (Fin r) (Fin n) ℝ) (hQ : Q.transpose * Q = 1) :
    frobSq (Q * A) = frobSq A := by
  rw [← frobSq_transpose (Q * A), Matrix.transpose_mul, frobSq_mul_orthogonal, frobSq_transpose]
  simpa [Matrix.transpose_transpose] using hQ

/-- Exact `O(r)` invariance of `loraCost`: any orthogonal change of frame leaves `‖B‖_F² + ‖A‖_F²`
identically unchanged. -/
theorem loraCost_orthogonal_invariant {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (Q : Matrix (Fin r) (Fin r) ℝ) (hQ : Q * Q.transpose = 1) :
    loraCost (B * Q) (Q.transpose * A) = loraCost B A := by
  unfold loraCost
  rw [frobSq_mul_orthogonal B Q hQ, frobSq_orthogonal_mul Q.transpose A (by simpa using hQ)]

end FrobeniusAndGauge

section BalancedGramOptimality

private theorem frobSq_mul_right_trace {m r : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (M : Matrix (Fin r) (Fin r) ℝ) :
    frobSq (B * M) = ((B.transpose * B) * (M * M.transpose)).trace := by
  rw [frobSq_eq_trace_transpose_mul, Matrix.transpose_mul, Matrix.mul_assoc,
    Matrix.trace_mul_comm M.transpose]
  simp only [Matrix.mul_assoc]

/-- **Exact Balanced-Gram Surplus Identity (for ALL `G ∈ GL(r, ℝ)`):**
Whenever the two LoRA Gram matrices are balanced (`Bᵀ * B = A * Aᵀ`), EVERY invertible gauge
transformation `G ∈ GL(r, ℝ)` satisfies the exact quadratic surplus identity:
`loraCost (B * G) (G⁻¹ * A) = loraCost B A + frobSq (B * (G - (G⁻¹)ᵀ))`. -/
theorem balanced_gram_surplus_identity {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hbal : B.transpose * B = A * A.transpose)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ) :
    loraCost (B * G.val) (G.inv * A) =
      loraCost B A + frobSq (B * (G.val - G.inv.transpose)) := by
  have h1 := frobSq_mul_right_trace B G.val
  have h3 := frobSq_mul_right_trace B (G.val - G.inv.transpose)
  have h2 : frobSq (G.inv * A) = ((B.transpose * B) * (G.inv.transpose * G.inv)).trace := by
    rw [← frobSq_transpose (G.inv * A), Matrix.transpose_mul, frobSq_mul_right_trace,
      Matrix.transpose_transpose, Matrix.transpose_transpose, ← hbal]
  have hfac : (G.val - G.inv.transpose) * (G.val - G.inv.transpose).transpose =
      G.val * G.val.transpose + G.inv.transpose * G.inv - (1 + 1) := by
    have hgt : G.inv.transpose * G.val.transpose = 1 := by
      rw [← Matrix.transpose_mul, G.val_inv, Matrix.transpose_one]
    rw [Matrix.transpose_sub, Matrix.transpose_transpose, Matrix.sub_mul, Matrix.mul_sub,
      Matrix.mul_sub, G.val_inv, hgt]
    abel
  have htr : ((B.transpose * B) * (G.val * G.val.transpose + G.inv.transpose * G.inv - (1 + 1))).trace =
      ((B.transpose * B) * (G.val * G.val.transpose)).trace +
      ((B.transpose * B) * (G.inv.transpose * G.inv)).trace -
      ((B.transpose * B).trace + (B.transpose * B).trace) := by
    rw [Matrix.mul_sub, Matrix.mul_add, Matrix.mul_add, Matrix.mul_one,
      Matrix.trace_sub, Matrix.trace_add, Matrix.trace_add]
  have hcost : loraCost B A = (B.transpose * B).trace + (B.transpose * B).trace := by
    unfold loraCost; rw [frobSq_eq_trace_transpose_mul B, frobSq_eq_trace_mul_transpose A, ← hbal]
  unfold loraCost at hcost ⊢; rw [h1, h2, h3, hfac, htr]; linarith

/-- **Global Optimality of Balanced Gram (`Bᵀ B = A Aᵀ`):**
Every balanced LoRA factorization globally minimizes `‖B G‖_F² + ‖G⁻¹ A‖_F²` over ALL `G ∈ GL(r, ℝ)`. -/
theorem balanced_gram_global_min {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hbal : B.transpose * B = A * A.transpose)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ) :
    loraCost B A ≤ loraCost (B * G.val) (G.inv * A) := by
  rw [balanced_gram_surplus_identity B A hbal G]
  linarith [frobSq_nonneg (B * (G.val - G.inv.transpose))]

/-- **Exact Equality Characterization on a Balanced Orbit:**
Under `Bᵀ B = A Aᵀ`, `G ∈ GL(r, ℝ)` attains the minimum `loraCost` iff `B * (G - (G⁻¹)ᵀ) = 0`. -/
theorem balanced_gram_eq_iff {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hbal : B.transpose * B = A * A.transpose)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ) :
    loraCost (B * G.val) (G.inv * A) = loraCost B A ↔ B * (G.val - G.inv.transpose) = 0 := by
  rw [balanced_gram_surplus_identity B A hbal G, add_eq_left, frobSq_eq_zero_iff]

/-- **Strict Uniqueness Up to Orthogonal Group `O(r)`:**
When `B` has full column rank (`∀ v, B.mulVec v = 0 → v = 0`) and `Bᵀ B = A Aᵀ`, a gauge
`G ∈ GL(r, ℝ)` attains the global minimum `loraCost` **if and only if** `G` is orthogonal
(`G * Gᵀ = 1`). -/
theorem balanced_gram_unique_orthogonal_of_fullColRank {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (hbal : B.transpose * B = A * A.transpose)
    (hinj : ∀ v : Fin r → ℝ, B.mulVec v = 0 → v = 0)
    (G : (Matrix (Fin r) (Fin r) ℝ)ˣ) :
    loraCost (B * G.val) (G.inv * A) = loraCost B A ↔ G.val * G.val.transpose = 1 := by
  rw [balanced_gram_eq_iff B A hbal G]
  constructor
  · intro hzero
    have hdiff : G.val - G.inv.transpose = 0 := by
      ext i j
      have hcol : B.mulVec (fun k => (G.val - G.inv.transpose) k j) = 0 := by
        ext l; simpa [Matrix.mulVec, dotProduct, Matrix.mul_apply] using congrFun (congrFun hzero l) j
      exact congrFun (hinj _ hcol) i
    have hgeq : G.val = G.inv.transpose := sub_eq_zero.mp hdiff
    calc G.val * G.val.transpose = G.val * G.inv.transpose.transpose := by rw [← hgeq]
      _ = G.val * G.inv := by rw [Matrix.transpose_transpose]
      _ = 1 := G.val_inv
  · intro horth
    have h1 : G.val.transpose = G.inv := by
      calc G.val.transpose = (G.inv * G.val) * G.val.transpose := by rw [G.inv_val, Matrix.one_mul]
        _ = G.inv * (G.val * G.val.transpose) := by rw [Matrix.mul_assoc]
        _ = G.inv := by rw [horth, Matrix.mul_one]
    rw [show G.val = G.inv.transpose by rw [← h1, Matrix.transpose_transpose], sub_self, Matrix.mul_zero]

private theorem single_mul_single_eq_zero {r : ℕ} {i j : Fin r} (hij : i ≠ j) :
    Matrix.single i j (1 : ℝ) * Matrix.single i j (1 : ℝ) = 0 := by
  ext a b
  simp only [Matrix.mul_apply, Matrix.single, Matrix.of_apply, Matrix.zero_apply]
  refine Finset.sum_eq_zero fun k _ => ?_
  by_cases h1 : i = a ∧ j = k
  · have hk : i ≠ k := h1.2 ▸ hij
    simp [hk]
  · simp [h1]

/-- Elementary off-diagonal shear unit `I + t E_{ij}` with exact inverse `I - t E_{ij}` (`i ≠ j`). -/
def shearUnit {r : ℕ} {i j : Fin r} (hij : i ≠ j) (t : ℝ) :
    (Matrix (Fin r) (Fin r) ℝ)ˣ where
  val := 1 + t • Matrix.single i j (1 : ℝ)
  inv := 1 - t • Matrix.single i j (1 : ℝ)
  val_inv := by
    let E : Matrix (Fin r) (Fin r) ℝ := Matrix.single i j (1 : ℝ)
    have hsq : E * E = 0 := single_mul_single_eq_zero hij
    change (1 + t • E) * (1 - t • E) = 1
    simp only [Matrix.mul_sub, Matrix.add_mul, Matrix.one_mul, Matrix.mul_one,
      Matrix.smul_mul, Matrix.mul_smul, hsq, smul_zero, add_zero, add_sub_cancel_right]
  inv_val := by
    let E : Matrix (Fin r) (Fin r) ℝ := Matrix.single i j (1 : ℝ)
    have hsq : E * E = 0 := single_mul_single_eq_zero hij
    change (1 - t • E) * (1 + t • E) = 1
    simp only [Matrix.mul_add, Matrix.sub_mul, Matrix.one_mul, Matrix.mul_one,
      Matrix.smul_mul, Matrix.mul_smul, hsq, smul_zero, sub_zero, sub_add_cancel]

/-- Single-coordinate diagonal scaling unit `diag(1, …, c, …, 1)` (`c ≠ 0`). -/
noncomputable def diagScaleUnit {r : ℕ} (i : Fin r) (c : ℝ) (hc : c ≠ 0) :
    (Matrix (Fin r) (Fin r) ℝ)ˣ where
  val := Matrix.diagonal (fun k => if k = i then c else 1)
  inv := Matrix.diagonal (fun k => if k = i then c⁻¹ else 1)
  val_inv := by
    rw [Matrix.diagonal_mul_diagonal]
    have hfun : (fun k : Fin r => (if k = i then c else 1) * (if k = i then c⁻¹ else 1)) = fun _ => 1 :=
      funext fun k => by by_cases hk : k = i <;> simp [hk, mul_inv_cancel₀ hc]
    rw [hfun, Matrix.diagonal_one]
  inv_val := by
    rw [Matrix.diagonal_mul_diagonal]
    have hfun : (fun k : Fin r => (if k = i then c⁻¹ else 1) * (if k = i then c else 1)) = fun _ => 1 :=
      funext fun k => by by_cases hk : k = i <;> simp [hk, inv_mul_cancel₀ hc]
    rw [hfun, Matrix.diagonal_one]

private theorem linear_term_zero_of_quad_nonneg {α β : ℝ}
    (h : ∀ t : ℝ, 0 ≤ α * t ^ 2 + β * t) : β = 0 := by
  by_contra hne
  have hpos : 0 < |α| + 1 := by positivity
  have h1 := h (-(β / (2 * (|α| + 1))))
  have hbound : α * (-(β / (2 * (|α| + 1)))) ^ 2 ≤ (|α| + 1) * (β / (2 * (|α| + 1))) ^ 2 := by
    rw [show (-(β / (2 * (|α| + 1)))) ^ 2 = (β / (2 * (|α| + 1))) ^ 2 by ring]
    exact mul_le_mul_of_nonneg_right (by linarith [le_abs_self α]) (sq_nonneg _)
  have hcalc : (|α| + 1) * (β / (2 * (|α| + 1))) ^ 2 + β * -(β / (2 * (|α| + 1))) =
      -(β ^ 2) / (4 * (|α| + 1)) := by field_simp [hpos.ne']; ring
  have hlt : -(β ^ 2) / (4 * (|α| + 1)) < 0 :=
    div_neg_of_neg_of_pos (neg_lt_zero.mpr (sq_pos_of_ne_zero hne)) (by positivity)
  exact lt_irrefl 0 (lt_of_le_of_lt h1 (lt_of_le_of_lt (add_le_add hbound le_rfl) (hcalc ▸ hlt)))

private theorem frobSq_mul_diagScale_sub {m r : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (i : Fin r) (c : ℝ) :
    frobSq (B * Matrix.diagonal (fun k => if k = i then c else 1)) - frobSq B =
      (c ^ 2 - 1) * (B.transpose * B) i i := by
  rw [frobSq_mul_right_trace, frobSq_eq_trace_transpose_mul, Matrix.diagonal_transpose,
    Matrix.diagonal_mul_diagonal, ← Matrix.trace_sub]
  have hsub : (B.transpose * B) * Matrix.diagonal (fun k => (if k = i then c else 1) * (if k = i then c else 1)) -
      B.transpose * B = (B.transpose * B) * Matrix.diagonal (fun k => if k = i then c ^ 2 - 1 else 0) := by
    rw [show (B.transpose * B) * Matrix.diagonal (fun k => (if k = i then c else 1) * (if k = i then c else 1)) -
        B.transpose * B = (B.transpose * B) * (Matrix.diagonal (fun k => (if k = i then c else 1) * (if k = i then c else 1)) - 1) by
      rw [Matrix.mul_sub, Matrix.mul_one]]
    congr 1; ext a b
    by_cases hab : a = b
    · subst hab; by_cases hi : a = i <;> simp [hi, sq]
    · simp [hab]
  rw [hsub]
  simp only [Matrix.trace, Matrix.diag]
  rw [Finset.sum_eq_single i]
  · simp [Matrix.mul_diagonal, mul_comm]
  · intro k _ hki; simp [Matrix.mul_diagonal, hki]
  · intro hi; exact absurd (Finset.mem_univ i) hi

private theorem le_of_diag_probe {a b : ℝ} (ha : 0 ≤ a)
    (h : ∀ c : ℝ, c ≠ 0 → 0 ≤ (c ^ 2 - 1) * b + ((c⁻¹) ^ 2 - 1) * a) : b ≤ a := by
  by_contra hlt
  push Not at hlt
  have hb_pos : 0 < b := lt_of_le_of_lt ha hlt
  set u : ℝ := (b + a) / (2 * b)
  have hu_pos : 0 < u := div_pos (by linarith) (by linarith)
  have hu_lt1 : u < 1 := (div_lt_one (by linarith)).mpr (by linarith)
  let c : ℝ := Real.sqrt u
  have hc_pos : 0 < c := Real.sqrt_pos.mpr hu_pos
  have hc_sq : c ^ 2 = u := Real.sq_sqrt hu_pos.le
  have hmul : 0 ≤ c ^ 2 * ((c ^ 2 - 1) * b + ((c⁻¹) ^ 2 - 1) * a) :=
    mul_nonneg (sq_nonneg c) (h c hc_pos.ne')
  have hrew : c ^ 2 * ((c ^ 2 - 1) * b + ((c⁻¹) ^ 2 - 1) * a) = (c ^ 2 - 1) * (c ^ 2 * b - a) := by
    have hcsq_ne : c ^ 2 ≠ 0 := (sq_pos_of_pos hc_pos).ne'
    rw [inv_pow]; field_simp [hcsq_ne]; ring
  have hpos : 0 < u * b - a := by
    rw [show u * b - a = (b - a) / 2 by dsimp only [u]; field_simp [hb_pos.ne']; ring]
    linarith
  rw [hrew, hc_sq] at hmul; nlinarith only [hmul, hu_lt1, hpos]

private theorem frobSq_mul_shear_sub {m r : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (i j : Fin r) (t : ℝ) :
    frobSq (B * (1 + t • Matrix.single i j (1 : ℝ))) - frobSq B =
      (B.transpose * B) i i * t ^ 2 + 2 * (B.transpose * B) i j * t := by
  let E : Matrix (Fin r) (Fin r) ℝ := Matrix.single i j (1 : ℝ)
  have hEEt : E * E.transpose = Matrix.single i i (1 : ℝ) := by
    ext a b
    simp only [E, Matrix.mul_apply, Matrix.transpose_apply, Matrix.single, Matrix.of_apply]
    rw [Finset.sum_eq_single j]
    · by_cases hia : i = a <;> by_cases hib : i = b <;> simp [hia, hib]
    · intro k _ hkj; simp [Ne.symm hkj]
    · intro hj; exact absurd (Finset.mem_univ j) hj
  have htr_single : ∀ (M : Matrix (Fin r) (Fin r) ℝ) (p q : Fin r),
      (M * Matrix.single p q (1 : ℝ)).trace = M q p := fun M p q => by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.single, Matrix.of_apply]
    rw [Finset.sum_eq_single q]
    · rw [Finset.sum_eq_single p]
      · simp
      · intro k _ hkp; simp [Ne.symm hkp]
      · intro hp; exact absurd (Finset.mem_univ p) hp
    · intro k _ hkq; exact Finset.sum_eq_zero fun _ _ => by simp [Ne.symm hkq]
    · intro hq; exact absurd (Finset.mem_univ q) hq
  have hsym : (B.transpose * B) j i = (B.transpose * B) i j := by
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  have hEt : E.transpose = Matrix.single j i (1 : ℝ) := by
    ext a b; simp only [E, Matrix.transpose_apply, Matrix.single, Matrix.of_apply]
    by_cases h1 : i = b ∧ j = a <;> simp [h1, and_comm]
  rw [frobSq_mul_right_trace, frobSq_eq_trace_transpose_mul]
  have hexp : (1 + t • E) * (1 + t • E).transpose =
      1 + t • E + t • E.transpose + (t ^ 2) • (E * E.transpose) := by
    rw [Matrix.transpose_add, Matrix.transpose_one, Matrix.transpose_smul, Matrix.add_mul,
      Matrix.mul_add, Matrix.mul_add, Matrix.one_mul, Matrix.mul_one, Matrix.smul_mul,
      Matrix.mul_smul, Matrix.one_mul, Matrix.mul_smul, smul_smul, ← sq]
    abel
  rw [hexp, Matrix.mul_add, Matrix.mul_add, Matrix.mul_add, Matrix.mul_one,
    Matrix.mul_smul, Matrix.mul_smul, Matrix.mul_smul, Matrix.trace_add, Matrix.trace_add,
    Matrix.trace_add, Matrix.trace_smul, Matrix.trace_smul, Matrix.trace_smul, smul_eq_mul,
    smul_eq_mul, smul_eq_mul, hEEt, hEt, htr_single, htr_single, htr_single, hsym]
  ring

/-- **Full `iff` Characterization of LoRA Frobenius Optimality (`lora_optimal_iff_balanced_gram`):**
A LoRA factorization `(B, A)` globally minimizes `‖B G‖_F² + ‖G⁻¹ A‖_F²` over ALL `G ∈ GL(r, ℝ)`
**if and only if** its two Gram matrices are balanced (`Bᵀ * B = A * Aᵀ`). -/
theorem lora_optimal_iff_balanced_gram {m r n : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ) :
    B.transpose * B = A * A.transpose ↔
      ∀ G : (Matrix (Fin r) (Fin r) ℝ)ˣ, loraCost B A ≤ loraCost (B * G.val) (G.inv * A) := by
  refine ⟨fun hbal G => balanced_gram_global_min B A hbal G, fun hmin => ?_⟩
  ext i j
  by_cases hij : i = j
  · subst hij
    have hprobe : ∀ c : ℝ, c ≠ 0 →
        0 ≤ (c ^ 2 - 1) * (B.transpose * B) i i + ((c⁻¹) ^ 2 - 1) * (A * A.transpose) i i := fun c hc => by
      have hm := hmin (diagScaleUnit i c hc)
      have hB := frobSq_mul_diagScale_sub B i c
      have hA : frobSq ((diagScaleUnit i c hc).inv * A) - frobSq A =
          ((c⁻¹) ^ 2 - 1) * (A * A.transpose) i i := by
        rw [← frobSq_transpose ((diagScaleUnit i c hc).inv * A), ← frobSq_transpose A]
        dsimp only [diagScaleUnit]
        rw [Matrix.transpose_mul, Matrix.diagonal_transpose]
        simpa only [Matrix.transpose_transpose] using frobSq_mul_diagScale_sub A.transpose i c⁻¹
      have hdiff : loraCost (B * (diagScaleUnit i c hc).val) ((diagScaleUnit i c hc).inv * A) - loraCost B A =
          (c ^ 2 - 1) * (B.transpose * B) i i + ((c⁻¹) ^ 2 - 1) * (A * A.transpose) i i := by
        rw [← hB, ← hA]; unfold loraCost diagScaleUnit; ring
      exact hdiff ▸ sub_nonneg.mpr hm
    have hb_nn : 0 ≤ (B.transpose * B) i i := by
      simp only [Matrix.mul_apply, Matrix.transpose_apply]; exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
    have ha_nn : 0 ≤ (A * A.transpose) i i := by
      simp only [Matrix.mul_apply, Matrix.transpose_apply]; exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
    have hle1 := le_of_diag_probe ha_nn hprobe
    have hle2 := le_of_diag_probe hb_nn fun c hc => by
      have hp := hprobe c⁻¹ (inv_ne_zero hc); rwa [inv_inv, add_comm] at hp
    exact le_antisymm hle1 hle2
  · have hquad : ∀ t : ℝ,
        0 ≤ ((B.transpose * B) i i + (A * A.transpose) j j) * t ^ 2 +
          (2 * ((B.transpose * B) i j - (A * A.transpose) i j)) * t := fun t => by
      have hm := hmin (shearUnit hij t)
      have hB := frobSq_mul_shear_sub B i j t
      have hEt : (Matrix.single i j (1 : ℝ)).transpose = Matrix.single j i (1 : ℝ) := by
        ext a b; simp only [Matrix.transpose_apply, Matrix.single, Matrix.of_apply]
        by_cases h1 : i = b ∧ j = a <;> simp [h1, and_comm]
      have hA : frobSq ((shearUnit hij t).inv * A) - frobSq A =
          (A * A.transpose) j j * t ^ 2 - 2 * (A * A.transpose) i j * t := by
        have hstep := frobSq_mul_shear_sub A.transpose j i (-t)
        have hsymA : (A * A.transpose) j i = (A * A.transpose) i j := by
          simp only [Matrix.mul_apply, Matrix.transpose_apply]
          exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
        have hrew : ((shearUnit hij t).inv * A).transpose =
            A.transpose * (1 + (-t) • Matrix.single j i (1 : ℝ)) := by
          dsimp only [shearUnit]
          rw [Matrix.transpose_mul, Matrix.transpose_sub, Matrix.transpose_one,
            Matrix.transpose_smul, hEt, sub_eq_add_neg, neg_smul]
        rw [← frobSq_transpose ((shearUnit hij t).inv * A), ← frobSq_transpose A, hrew, hstep,
          Matrix.transpose_transpose, hsymA]
        ring
      unfold loraCost at hm; dsimp only [shearUnit] at hm hA; linarith
    linarith [linear_term_zero_of_quad_nonneg hquad]

end BalancedGramOptimality

end SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
