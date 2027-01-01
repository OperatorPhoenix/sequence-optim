import Mathlib
import VerificationKernel.Kernel.Source.FarkasReduced
import SequenceOptim.Emergence.DeltaNetKaczmarzICL.PythagoreanDescent

/-!
# Kaczmarz–DeltaNet ICL: Multi-Step / Cyclic Convergence, Frame Decay & Farkas Conflict Obstruction

Finite-horizon energy telescoping, residual square-summability and asymptotic vanishing for
`0 < β < 2` (including cyclic non-orthogonal contexts), greedy lower-frame-bound geometric
decay `(1 - β(2 - β) λ_min / m)^T`, and conflicting-context no-interpolator obstruction wired
to `FarkasReduced.farkas_rect` with a sharp positive irreducible residual floor.
-/

namespace SequenceOptim.Emergence.DeltaNetKaczmarzICL

open scoped BigOperators Matrix
open Matrix Finset
open VerificationKernel.Mechanics.Recovered.SourceConstraintSearch

section MultiStepAndFarkas

/-- Online Kaczmarz–DeltaNet state sequence `S_{t+1} = deltaKaczmarzStep (β t) (k t) (v t) S_t`. -/
def deltaKaczmarzSeq {dv dk : ℕ} (β : ℕ → ℝ) (k : ℕ → Fin dk → ℝ) (v : ℕ → Fin dv → ℝ)
    (S₀ : Matrix (Fin dv) (Fin dk) ℝ) : ℕ → Matrix (Fin dv) (Fin dk) ℝ
  | 0 => S₀
  | t + 1 => deltaKaczmarzStep (β t) (k t) (v t) (deltaKaczmarzSeq β k v S₀ t)

/-- **Exact Finite-Horizon Energy Telescope:**
`‖S_T - S*‖_F² + ∑_{t < T} β_t (2 - β_t) ‖S_t k_t - v_t‖₂² = ‖S₀ - S*‖_F²`. -/
theorem deltaKaczmarzSeq_energy_telescope {dv dk : ℕ} (β : ℕ → ℝ) (k : ℕ → Fin dk → ℝ)
    (v : ℕ → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ t, k t ⬝ᵥ k t = 1) (hstar : ∀ t, S_star.mulVec (k t) = v t) (T : ℕ) :
    frobNormSq (deltaKaczmarzSeq β k v S₀ T - S_star) +
        ∑ t ∈ Finset.range T,
          β t * (2 - β t) *
            (((deltaKaczmarzSeq β k v S₀ t).mulVec (k t) - v t) ⬝ᵥ
              ((deltaKaczmarzSeq β k v S₀ t).mulVec (k t) - v t)) =
      frobNormSq (S₀ - S_star) := by
  induction T with
  | zero => simp [deltaKaczmarzSeq]
  | succ T ih =>
      rw [Finset.sum_range_succ, deltaKaczmarzSeq]
      have hstep := deltaKaczmarzStep_pythagorean_descent_residual (β T) (k T) (v T)
        (deltaKaczmarzSeq β k v S₀ T) S_star (hk T) (hstar T)
      linarith

/-- Monotone non-increasing error along any schedule with `0 ≤ β_t ≤ 2`. -/
theorem deltaKaczmarzSeq_monotone_error {dv dk : ℕ} (β : ℕ → ℝ) (k : ℕ → Fin dk → ℝ)
    (v : ℕ → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hβ : ∀ t, 0 ≤ β t ∧ β t ≤ 2) (hk : ∀ t, k t ⬝ᵥ k t = 1)
    (hstar : ∀ t, S_star.mulVec (k t) = v t) (T : ℕ) :
    frobNormSq (deltaKaczmarzSeq β k v S₀ T - S_star) ≤ frobNormSq (S₀ - S_star) := by
  have htel := deltaKaczmarzSeq_energy_telescope β k v S₀ S_star hk hstar T
  have hsum : 0 ≤ ∑ t ∈ Finset.range T,
      β t * (2 - β t) *
        (((deltaKaczmarzSeq β k v S₀ t).mulVec (k t) - v t) ⬝ᵥ
          ((deltaKaczmarzSeq β k v S₀ t).mulVec (k t) - v t)) :=
    Finset.sum_nonneg fun t _ => mul_nonneg (mul_nonneg (hβ t).1 (sub_nonneg.mpr (hβ t).2))
      (Finset.sum_nonneg fun _ _ => mul_self_nonneg _)
  linarith

/-- **Finite-Horizon Residual Energy Bound (Uniform `0 < β < 2`):**
`∑_{t < T} ‖S_t k_t - v_t‖₂² ≤ ‖S₀ - S*‖_F² / (β (2 - β))`. -/
theorem deltaKaczmarzSeq_residual_sum_le {dv dk : ℕ} (β : ℝ) (hβ0 : 0 < β) (hβ2 : β < 2)
    (k : ℕ → Fin dk → ℝ) (v : ℕ → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ t, k t ⬝ᵥ k t = 1) (hstar : ∀ t, S_star.mulVec (k t) = v t) (T : ℕ) :
    (∑ t ∈ Finset.range T,
      ((deltaKaczmarzSeq (fun _ => β) k v S₀ t).mulVec (k t) - v t) ⬝ᵥ
        ((deltaKaczmarzSeq (fun _ => β) k v S₀ t).mulVec (k t) - v t)) ≤
      frobNormSq (S₀ - S_star) / (β * (2 - β)) := by
  have htel := deltaKaczmarzSeq_energy_telescope (fun _ => β) k v S₀ S_star hk hstar T
  have hnn := frobNormSq_nonneg (deltaKaczmarzSeq (fun _ => β) k v S₀ T - S_star)
  rw [← Finset.mul_sum] at htel
  rw [le_div_iff₀ (mul_pos hβ0 (sub_pos.mpr hβ2)), mul_comm]
  linarith

/-- **Square-Summability & Asymptotic Vanishing of Online Residuals (`0 < β < 2`):**
For ANY consistent stream of unit keys (including non-orthogonal cyclic passes), the squared
prediction residuals are summable and converge to `0`. -/
theorem deltaKaczmarzSeq_residual_summable_and_tendsto_zero {dv dk : ℕ} (β : ℝ)
    (hβ0 : 0 < β) (hβ2 : β < 2) (k : ℕ → Fin dk → ℝ) (v : ℕ → Fin dv → ℝ)
    (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ t, k t ⬝ᵥ k t = 1) (hstar : ∀ t, S_star.mulVec (k t) = v t) :
    Summable (fun t =>
      ((deltaKaczmarzSeq (fun _ => β) k v S₀ t).mulVec (k t) - v t) ⬝ᵥ
        ((deltaKaczmarzSeq (fun _ => β) k v S₀ t).mulVec (k t) - v t)) ∧
      Filter.Tendsto (fun t =>
        ((deltaKaczmarzSeq (fun _ => β) k v S₀ t).mulVec (k t) - v t) ⬝ᵥ
          ((deltaKaczmarzSeq (fun _ => β) k v S₀ t).mulVec (k t) - v t))
        Filter.atTop (nhds 0) := by
  have hsum : Summable (fun t =>
      ((deltaKaczmarzSeq (fun _ => β) k v S₀ t).mulVec (k t) - v t) ⬝ᵥ
        ((deltaKaczmarzSeq (fun _ => β) k v S₀ t).mulVec (k t) - v t)) :=
    summable_of_sum_range_le
      (fun _ => Finset.sum_nonneg fun _ _ => mul_self_nonneg _)
      (deltaKaczmarzSeq_residual_sum_le β hβ0 hβ2 k v S₀ S_star hk hstar)
  exact ⟨hsum, hsum.tendsto_atTop_zero⟩

/-- **Cyclic Non-Orthogonal Context Pass Convergence Corollary:**
Repeatedly cycling through a finite consistent non-orthogonal context `{(k_j, v_j)}_{j : Fin m}`
with `0 < β < 2` drives squared per-step recall residuals to `0`. -/
theorem deltaKaczmarzCyclic_residual_tendsto_zero {dv dk m : ℕ} (hm : 0 < m)
    (β : ℝ) (hβ0 : 0 < β) (hβ2 : β < 2) (k : Fin m → Fin dk → ℝ) (v : Fin m → Fin dv → ℝ)
    (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ j : Fin m, k j ⬝ᵥ k j = 1) (hstar : IsInterpolator k v S_star) :
    let cycK : ℕ → Fin dk → ℝ := fun t => k ⟨t % m, Nat.mod_lt t hm⟩
    let cycV : ℕ → Fin dv → ℝ := fun t => v ⟨t % m, Nat.mod_lt t hm⟩
    Filter.Tendsto (fun t =>
      ((deltaKaczmarzSeq (fun _ => β) cycK cycV S₀ t).mulVec (cycK t) - cycV t) ⬝ᵥ
        ((deltaKaczmarzSeq (fun _ => β) cycK cycV S₀ t).mulVec (cycK t) - cycV t))
      Filter.atTop (nhds 0) :=
  (deltaKaczmarzSeq_residual_summable_and_tendsto_zero β hβ0 hβ2
    (fun t => k ⟨t % m, Nat.mod_lt t hm⟩) (fun t => v ⟨t % m, Nat.mod_lt t hm⟩)
    S₀ S_star (fun _ => hk _) (fun _ => hstar _)).2

private lemma sum_mulVec_dot_eq_row_sum {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (E : Matrix (Fin dv) (Fin dk) ℝ) :
    ∑ t : Fin m, (E.mulVec (k t) ⬝ᵥ E.mulVec (k t)) =
      ∑ i : Fin dv, ∑ t : Fin m, (k t ⬝ᵥ E i) ^ 2 := by
  calc ∑ t : Fin m, (E.mulVec (k t) ⬝ᵥ E.mulVec (k t))
      = ∑ t : Fin m, ∑ i : Fin dv, (E i ⬝ᵥ k t) ^ 2 :=
        Finset.sum_congr rfl fun _ _ => by simp only [dotProduct, Matrix.mulVec, sq]
    _ = ∑ i : Fin dv, ∑ t : Fin m, (E i ⬝ᵥ k t) ^ 2 := Finset.sum_comm
    _ = ∑ i : Fin dv, ∑ t : Fin m, (k t ⬝ᵥ E i) ^ 2 :=
        Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by rw [dotProduct_comm]

/-- Lower frame bound lifts from vectors to Frobenius error matrices:
`λ_min * ‖E‖_F² ≤ ∑_{t : Fin m} ‖E *ᵥ k_t‖₂²`. -/
theorem frame_sum_residual_ge {dv dk m : ℕ} (lam : ℝ) (k : Fin m → Fin dk → ℝ)
    (hframe : ∀ u : Fin dk → ℝ, lam * (u ⬝ᵥ u) ≤ ∑ t : Fin m, (k t ⬝ᵥ u) ^ 2)
    (E : Matrix (Fin dv) (Fin dk) ℝ) :
    lam * frobNormSq E ≤ ∑ t : Fin m, (E.mulVec (k t) ⬝ᵥ E.mulVec (k t)) := by
  rw [frobNormSq_eq_sum_row_dot, Finset.mul_sum, sum_mulVec_dot_eq_row_sum]
  exact Finset.sum_le_sum fun i _ => hframe (E i)

private lemma greedy_frame_step_contraction {dv dk m : ℕ} (hm : 0 < m)
    (β lam : ℝ) (hβ0 : 0 ≤ β) (hβ2 : β ≤ 2) (k : Fin m → Fin dk → ℝ) (v : Fin m → Fin dv → ℝ)
    (S S_star : Matrix (Fin dv) (Fin dk) ℝ) (t0 : Fin m)
    (hk0 : k t0 ⬝ᵥ k t0 = 1) (hstar0 : S_star.mulVec (k t0) = v t0)
    (hframe : ∀ u : Fin dk → ℝ, lam * (u ⬝ᵥ u) ≤ ∑ t : Fin m, (k t ⬝ᵥ u) ^ 2)
    (hmax : ∀ t : Fin m,
      ((S - S_star).mulVec (k t) ⬝ᵥ (S - S_star).mulVec (k t)) ≤
        ((S - S_star).mulVec (k t0) ⬝ᵥ (S - S_star).mulVec (k t0))) :
    frobNormSq (deltaKaczmarzStep β (k t0) (v t0) S - S_star) ≤
      (1 - β * (2 - β) * lam / (m : ℝ)) * frobNormSq (S - S_star) := by
  set r0 := (S - S_star).mulVec (k t0) ⬝ᵥ (S - S_star).mulVec (k t0)
  have hsum_le : ∑ t : Fin m, ((S - S_star).mulVec (k t) ⬝ᵥ (S - S_star).mulVec (k t)) ≤
      (m : ℝ) * r0 := by
    calc ∑ t : Fin m, ((S - S_star).mulVec (k t) ⬝ᵥ (S - S_star).mulVec (k t))
        ≤ ∑ _t : Fin m, r0 := Finset.sum_le_sum fun t _ => hmax t
      _ = (m : ℝ) * r0 := by simp
  have hframeE := frame_sum_residual_ge lam k hframe (S - S_star)
  have hr0 : lam / (m : ℝ) * frobNormSq (S - S_star) ≤ r0 := by
    rw [div_mul_eq_mul_div, div_le_iff₀ (Nat.cast_pos.mpr hm), mul_comm]; linarith
  have hdrop := mul_le_mul_of_nonneg_left hr0 (mul_nonneg hβ0 (sub_nonneg.mpr hβ2))
  rw [deltaKaczmarzStep_pythagorean_descent β (k t0) (v t0) S S_star hk0 hstar0]
  have hring : frobNormSq (S - S_star) - β * (2 - β) * (lam / (m : ℝ) * frobNormSq (S - S_star)) =
      (1 - β * (2 - β) * lam / (m : ℝ)) * frobNormSq (S - S_star) := by ring
  linarith

/-- **Greedy Single-Step Frame Contraction:**
Under a lower frame bound `λ_min ≥ 0` on `m > 0` unit keys, there exists a context key `t* : Fin m`
achieving `‖S' - S*‖_F² ≤ (1 - β (2 - β) λ_min / m) ‖S - S*‖_F²`. -/
theorem deltaKaczmarz_frame_greedy_step {dv dk m : ℕ} (hm : 0 < m)
    (β lam : ℝ) (hβ0 : 0 ≤ β) (hβ2 : β ≤ 2) (k : Fin m → Fin dk → ℝ) (v : Fin m → Fin dv → ℝ)
    (S S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ t : Fin m, k t ⬝ᵥ k t = 1) (hstar : IsInterpolator k v S_star)
    (hframe : ∀ u : Fin dk → ℝ, lam * (u ⬝ᵥ u) ≤ ∑ t : Fin m, (k t ⬝ᵥ u) ^ 2) :
    ∃ t : Fin m,
      frobNormSq (deltaKaczmarzStep β (k t) (v t) S - S_star) ≤
        (1 - β * (2 - β) * lam / (m : ℝ)) * frobNormSq (S - S_star) := by
  haveI : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  obtain ⟨t0, _, ht0⟩ := Finset.exists_max_image Finset.univ
    (fun t : Fin m => (S - S_star).mulVec (k t) ⬝ᵥ (S - S_star).mulVec (k t)) Finset.univ_nonempty
  exact ⟨t0, greedy_frame_step_contraction hm β lam hβ0 hβ2 k v S S_star t0
    (hk t0) (hstar t0) hframe fun t => ht0 t (Finset.mem_univ t)⟩

/-- **Greedy Multi-Step Geometric Convergence Rate:**
Along any greedy (max-residual) key schedule `idx : ℕ → Fin m`, the squared Frobenius error decays
geometrically as `(1 - β (2 - β) λ_min / m)^T * ‖S₀ - S*‖_F²` (with `β = 1` minimizing the decay
factor to `(1 - λ_min / m)^T` and `β = 2` yielding factor `1`). -/
theorem deltaKaczmarz_frame_geometric_decay {dv dk m : ℕ} (hm : 0 < m)
    (β lam : ℝ) (hβ0 : 0 ≤ β) (hβ2 : β ≤ 2) (k : Fin m → Fin dk → ℝ) (v : Fin m → Fin dv → ℝ)
    (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ j : Fin m, k j ⬝ᵥ k j = 1) (hstar : IsInterpolator k v S_star)
    (hframe : ∀ u : Fin dk → ℝ, lam * (u ⬝ᵥ u) ≤ ∑ j : Fin m, (k j ⬝ᵥ u) ^ 2)
    (idx : ℕ → Fin m)
    (hgreedy : ∀ t : ℕ, ∀ j : Fin m,
      ((deltaKaczmarzSeq (fun _ => β) (fun s => k (idx s)) (fun s => v (idx s)) S₀ t - S_star).mulVec (k j) ⬝ᵥ
        (deltaKaczmarzSeq (fun _ => β) (fun s => k (idx s)) (fun s => v (idx s)) S₀ t - S_star).mulVec (k j)) ≤
      ((deltaKaczmarzSeq (fun _ => β) (fun s => k (idx s)) (fun s => v (idx s)) S₀ t - S_star).mulVec (k (idx t)) ⬝ᵥ
        (deltaKaczmarzSeq (fun _ => β) (fun s => k (idx s)) (fun s => v (idx s)) S₀ t - S_star).mulVec (k (idx t))))
    (T : ℕ) :
    frobNormSq (deltaKaczmarzSeq (fun _ => β) (fun s => k (idx s)) (fun s => v (idx s)) S₀ T - S_star) ≤
      (1 - β * (2 - β) * lam / (m : ℝ)) ^ T * frobNormSq (S₀ - S_star) := by
  let seq := deltaKaczmarzSeq (fun _ => β) (fun s => k (idx s)) (fun s => v (idx s)) S₀
  by_cases h0 : frobNormSq (S₀ - S_star) = 0
  · have hle := deltaKaczmarzSeq_monotone_error (fun _ => β)
      (fun s => k (idx s)) (fun s => v (idx s)) S₀ S_star
      (fun _ => ⟨hβ0, hβ2⟩) (fun s => hk (idx s)) (fun s => hstar (idx s)) T
    have hnn := frobNormSq_nonneg (seq T - S_star)
    change frobNormSq (seq T - S_star) ≤ _
    rw [h0, mul_zero]; linarith
  · have h0_pos : 0 < frobNormSq (S₀ - S_star) :=
      lt_of_le_of_ne (frobNormSq_nonneg _) (Ne.symm h0)
    have hlam_le : lam ≤ (m : ℝ) := by
      have hupper : ∑ j : Fin m, ((S₀ - S_star).mulVec (k j) ⬝ᵥ (S₀ - S_star).mulVec (k j)) ≤
          (m : ℝ) * frobNormSq (S₀ - S_star) := by
        rw [sum_mulVec_dot_eq_row_sum, frobNormSq_eq_sum_row_dot, Finset.mul_sum]
        refine Finset.sum_le_sum fun i _ => ?_
        calc ∑ j : Fin m, (k j ⬝ᵥ (S₀ - S_star) i) ^ 2
            ≤ ∑ _j : Fin m, ((S₀ - S_star) i ⬝ᵥ (S₀ - S_star) i) := by
              refine Finset.sum_le_sum fun j _ => ?_
              have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (k j) ((S₀ - S_star) i)
              have hkj : ∑ x : Fin dk, (k j x) ^ 2 = 1 := by simpa [dotProduct, sq] using hk j
              have hu : ∑ x : Fin dk, ((S₀ - S_star) i x) ^ 2 = (S₀ - S_star) i ⬝ᵥ (S₀ - S_star) i := by
                simp [dotProduct, sq]
              rw [hkj, hu, one_mul] at hcs; exact hcs
          _ = (m : ℝ) * ((S₀ - S_star) i ⬝ᵥ (S₀ - S_star) i) := by simp
      have hlower := frame_sum_residual_ge lam k hframe (S₀ - S_star)
      nlinarith
    have hfactor_nn : 0 ≤ 1 - β * (2 - β) * lam / (m : ℝ) := by
      have hβ_nn : 0 ≤ β * (2 - β) := mul_nonneg hβ0 (sub_nonneg.mpr hβ2)
      have hβ_le : β * (2 - β) ≤ 1 := by nlinarith [sq_nonneg (β - 1)]
      have hdiv : β * (2 - β) * lam / (m : ℝ) ≤ 1 := by
        rw [div_le_one (Nat.cast_pos.mpr hm)]; nlinarith
      linarith
    change frobNormSq (seq T - S_star) ≤ _
    induction T with
    | zero => simp [seq, deltaKaczmarzSeq]
    | succ T ih =>
        have hstep_le := greedy_frame_step_contraction hm β lam hβ0 hβ2 k v (seq T) S_star
          (idx T) (hk (idx T)) (hstar (idx T)) hframe (hgreedy T)
        calc frobNormSq (seq (T + 1) - S_star)
            ≤ (1 - β * (2 - β) * lam / (m : ℝ)) * frobNormSq (seq T - S_star) := hstep_le
          _ ≤ (1 - β * (2 - β) * lam / (m : ℝ)) *
                ((1 - β * (2 - β) * lam / (m : ℝ)) ^ T * frobNormSq (S₀ - S_star)) :=
              mul_le_mul_of_nonneg_left ih hfactor_nn
          _ = (1 - β * (2 - β) * lam / (m : ℝ)) ^ (T + 1) * frobNormSq (S₀ - S_star) := by
              rw [pow_succ']; ring

/-- **Row-Wise Conflicting-Context Farkas Certificate (Direct Bridge to `FarkasReduced.farkas_rect`):**
If `∑ α_t • k_t = 0` and `∑ α_t * y_t > 0`, splitting `α = α⁺ - α⁻` constructs an explicit
`2m`-row nonnegative dual witness for `VerificationKernel.Mechanics.Recovered.SourceConstraintSearch.farkas_rect`,
certifying that NO row vector `z` satisfies `∀ t, k_t ⬝ᵥ z = y_t`. -/
theorem conflicting_context_row_farkas_rect {dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (y α : Fin m → ℝ) (hker : ∑ t : Fin m, α t • k t = 0)
    (hpos : 0 < ∑ t : Fin m, α t * y t) :
    ¬ ∃ z : Fin dk → ℝ, ∀ t : Fin m, k t ⬝ᵥ z = y t := by
  let e : Fin m ⊕ Fin m ≃ Fin (m + m) := finSumFinEquiv
  let G : Matrix (Fin (m + m)) (Fin dk) ℝ := fun r j =>
    match e.symm r with | Sum.inl t => k t j | Sum.inr t => -k t j
  let b : Fin (m + m) → ℝ := fun r =>
    match e.symm r with | Sum.inl t => -y t | Sum.inr t => y t
  let lam : Fin (m + m) → ℝ := fun r =>
    match e.symm r with | Sum.inl t => max (α t) 0 | Sum.inr t => max (-α t) 0
  have hlam_nn : ∀ r : Fin (m + m), 0 ≤ lam r := fun r => by
    dsimp only [lam]; cases e.symm r <;> exact le_max_right _ _
  have hsplit : ∀ t : Fin m, max (α t) 0 - max (-α t) 0 = α t := fun t => by
    by_cases ht : 0 ≤ α t
    · rw [max_eq_left ht, max_eq_right (by linarith)]; ring
    · rw [max_eq_right (le_of_not_ge ht), max_eq_left (by linarith)]; ring
  have hker_G : Matrix.vecMul lam G = 0 := by
    ext j
    simp only [Matrix.vecMul, dotProduct, Pi.zero_apply]
    rw [← e.sum_comp, Fintype.sum_sum_type, ← Finset.sum_add_distrib]
    have hlhs : ∑ t : Fin m, (lam (e (Sum.inl t)) * G (e (Sum.inl t)) j +
          lam (e (Sum.inr t)) * G (e (Sum.inr t)) j) = ∑ t : Fin m, α t * k t j :=
      Finset.sum_congr rfl fun t _ => by
        simp only [lam, G, Equiv.symm_apply_apply]
        calc max (α t) 0 * k t j + max (-α t) 0 * -k t j
            = (max (α t) 0 - max (-α t) 0) * k t j := by ring
          _ = α t * k t j := by rw [hsplit t]
    rw [hlhs]
    simpa [Finset.sum_apply, Pi.smul_apply, smul_eq_mul] using congrFun hker j
  have hneg_b : lam ⬝ᵥ b < 0 := by
    simp only [dotProduct]
    rw [← e.sum_comp, Fintype.sum_sum_type, ← Finset.sum_add_distrib]
    have hlhs : ∑ t : Fin m, (lam (e (Sum.inl t)) * b (e (Sum.inl t)) +
          lam (e (Sum.inr t)) * b (e (Sum.inr t))) = -(∑ t : Fin m, α t * y t) := by
      rw [← Finset.sum_neg_distrib]
      refine Finset.sum_congr rfl fun t _ => ?_
      simp only [lam, b, Equiv.symm_apply_apply]
      calc max (α t) 0 * -y t + max (-α t) 0 * y t
          = -((max (α t) 0 - max (-α t) 0) * y t) := by ring
        _ = -(α t * y t) := by rw [hsplit t]
    rw [hlhs]; linarith
  have hno := farkas_rect (m + m) dk G b lam hlam_nn hker_G hneg_b
  rintro ⟨z, hz⟩
  refine hno ⟨z, fun r => ?_⟩
  dsimp only [G, b]
  cases hr : e.symm r with
  | inl t =>
      have hmv : G.mulVec z r = k t ⬝ᵥ z := by simp only [Matrix.mulVec, dotProduct, G, hr]
      rw [hmv, hz t]; linarith
  | inr t =>
      have hmv : G.mulVec z r = -(k t ⬝ᵥ z) := by
        simp only [Matrix.mulVec, dotProduct, G, hr, neg_mul, Finset.sum_neg_distrib]
      rw [hmv, hz t]; linarith

/-- **Conflicting-Context Farkas No-Fixed-Point Obstruction (Theorem 3a):**
If context keys admit a linear dependence `∑ α_t • k_t = 0` whose corresponding value combination
is nonzero `∑ α_t • v_t ≠ 0`, then NO associative-memory fixed point `S*` exists (certified
directly via `FarkasReduced.farkas_rect`). -/
theorem conflicting_context_no_interpolator {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (α : Fin m → ℝ)
    (hker : ∑ t : Fin m, α t • k t = 0) (hconf : ∑ t : Fin m, α t • v t ≠ 0) :
    ¬ ∃ S : Matrix (Fin dv) (Fin dk) ℝ, IsInterpolator k v S := by
  have hex : ∃ i : Fin dv, ∑ t : Fin m, α t * v t i ≠ 0 := by
    by_contra hall; push Not at hall
    exact hconf (funext fun i => by simpa [Finset.sum_apply, Pi.smul_apply, smul_eq_mul] using hall i)
  rcases hex with ⟨i0, hi0⟩
  rintro ⟨S, hS⟩
  have hrow : ∃ z : Fin dk → ℝ, ∀ t : Fin m, k t ⬝ᵥ z = v t i0 :=
    ⟨S i0, fun t => by rw [dotProduct_comm]; exact congrFun (hS t) i0⟩
  rcases lt_or_gt_of_ne hi0 with hlt | hgt
  · exact conflicting_context_row_farkas_rect k (fun t => v t i0) (fun t => -α t)
      (by simp only [neg_smul, Finset.sum_neg_distrib, hker, neg_zero])
      (by simp only [neg_mul, Finset.sum_neg_distrib]; linarith) hrow
  · exact conflicting_context_row_farkas_rect k (fun t => v t i0) α hker hgt hrow

/-- **Sharp Quantitative Irreducible ICL Conflict-Error Lower Bound (Theorem 3b):**
Whenever `∑ α_t • k_t = 0`, EVERY matrix `S : Matrix (Fin dv) (Fin dk) ℝ` obeys
`‖∑ α_t • v_t‖₂² ≤ (∑ α_t²) * ∑_t ‖S *ᵥ k_t - v_t‖₂²`. -/
theorem conflicting_context_residual_lower_bound {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (α : Fin m → ℝ)
    (hker : ∑ t : Fin m, α t • k t = 0) (S : Matrix (Fin dv) (Fin dk) ℝ) :
    ((∑ t : Fin m, α t • v t) ⬝ᵥ (∑ t : Fin m, α t • v t)) ≤
      (∑ t : Fin m, (α t) ^ 2) *
        (∑ t : Fin m, (S.mulVec (k t) - v t) ⬝ᵥ (S.mulVec (k t) - v t)) := by
  have hS_zero : ∀ i : Fin dv, ∑ t : Fin m, α t * (S.mulVec (k t) i) = 0 := fun i => by
    calc ∑ t : Fin m, α t * (S.mulVec (k t) i)
        = ∑ t : Fin m, ∑ j : Fin dk, S i j * (α t * k t j) :=
          Finset.sum_congr rfl fun t _ => by
            simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
            exact Finset.sum_congr rfl fun _ _ => by ring
      _ = ∑ j : Fin dk, ∑ t : Fin m, S i j * (α t * k t j) := Finset.sum_comm
      _ = ∑ j : Fin dk, S i j * (∑ t : Fin m, α t * k t j) :=
          Finset.sum_congr rfl fun _ _ => (Finset.mul_sum _ _ _).symm
      _ = 0 := Finset.sum_eq_zero fun j _ => by
          have hj := congrFun hker j
          simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hj
          rw [hj, mul_zero]
  have hlhs : ((∑ t : Fin m, α t • v t) ⬝ᵥ (∑ t : Fin m, α t • v t)) =
      ∑ i : Fin dv, (∑ t : Fin m, α t * v t i) ^ 2 := by
    simp only [dotProduct, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, sq]
  have hrhs : ∑ t : Fin m, (S.mulVec (k t) - v t) ⬝ᵥ (S.mulVec (k t) - v t) =
      ∑ i : Fin dv, ∑ t : Fin m, (S.mulVec (k t) i - v t i) ^ 2 := by
    calc ∑ t : Fin m, (S.mulVec (k t) - v t) ⬝ᵥ (S.mulVec (k t) - v t)
        = ∑ t : Fin m, ∑ i : Fin dv, (S.mulVec (k t) i - v t i) ^ 2 :=
          Finset.sum_congr rfl fun _ _ => by simp only [dotProduct, Pi.sub_apply, sq]
      _ = ∑ i : Fin dv, ∑ t : Fin m, (S.mulVec (k t) i - v t i) ^ 2 := Finset.sum_comm
  rw [hlhs, hrhs, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have heq : ∑ t : Fin m, α t * (S.mulVec (k t) i - v t i) = -(∑ t : Fin m, α t * v t i) := by
    have hsub : ∑ t : Fin m, α t * (S.mulVec (k t) i - v t i) =
        (∑ t : Fin m, α t * S.mulVec (k t) i) - ∑ t : Fin m, α t * v t i := by
      rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun _ _ => by ring
    rw [hsub, hS_zero i, zero_sub]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ α (fun t => S.mulVec (k t) i - v t i)
  rwa [heq, neg_sq] at hcs

/-- Strict positive uneliminable recall-error floor for every matrix `S` on conflicting context. -/
theorem conflicting_context_residual_floor_pos {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (α : Fin m → ℝ)
    (hker : ∑ t : Fin m, α t • k t = 0) (hconf : ∑ t : Fin m, α t • v t ≠ 0)
    (S : Matrix (Fin dv) (Fin dk) ℝ) :
    0 < ((∑ t : Fin m, α t • v t) ⬝ᵥ (∑ t : Fin m, α t • v t)) / (∑ t : Fin m, (α t) ^ 2) ∧
      ((∑ t : Fin m, α t • v t) ⬝ᵥ (∑ t : Fin m, α t • v t)) / (∑ t : Fin m, (α t) ^ 2) ≤
        ∑ t : Fin m, (S.mulVec (k t) - v t) ⬝ᵥ (S.mulVec (k t) - v t) := by
  have hα_pos : 0 < ∑ t : Fin m, (α t) ^ 2 :=
    lt_of_le_of_ne (Finset.sum_nonneg fun t _ => sq_nonneg (α t)) fun heq => hconf (by
      have hall : ∀ t : Fin m, α t = 0 := fun t => sq_eq_zero_iff.mp
        ((Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).mp heq.symm t (Finset.mem_univ t))
      simp [hall])
  have hnum_pos : 0 < (∑ t : Fin m, α t • v t) ⬝ᵥ (∑ t : Fin m, α t • v t) :=
    lt_of_le_of_ne (Finset.sum_nonneg fun (i : Fin dv) _ => mul_self_nonneg _) fun heq =>
      hconf (funext fun i => mul_self_eq_zero.mp
        ((Finset.sum_eq_zero_iff_of_nonneg fun (i' : Fin dv) _ =>
          mul_self_nonneg ((∑ t : Fin m, α t • v t) i')).mp heq.symm i (Finset.mem_univ i)))
  refine ⟨div_pos hnum_pos hα_pos, ?_⟩
  rw [div_le_iff₀ hα_pos, mul_comm]
  exact conflicting_context_residual_lower_bound k v α hker S

end MultiStepAndFarkas

end SequenceOptim.Emergence.DeltaNetKaczmarzICL
