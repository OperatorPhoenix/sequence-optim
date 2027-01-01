import Mathlib
import SequenceOptim.Emergence.DeltaNetKaczmarzICL.PythagoreanDescent
import SequenceOptim.Emergence.DeltaNetKaczmarzICL.OrthonormalGramKKT
import SequenceOptim.Emergence.DeltaNetKaczmarzICL.MultiStepAndFarkas
import SequenceOptim.Training.MuonSpectralNormGauge.NewtonSchulzConvergence

/-!
# DeltaNet 1-Pass Recency–Crosstalk Envelope & Doubly-Exponential Newton–Schulz Key Whitening

Bridges `DeltaNetKaczmarzICL.{PythagoreanDescent, OrthonormalGramKKT, MultiStepAndFarkas}` with
`MuonSpectralNormGauge.NewtonSchulzConvergence`:

1. **Exact 1-Pass Recency–Crosstalk Vector Identity:** For arbitrary unit key `k_t`
   (`k_t ⬝ᵥ k_t = 1`), telescoping the `β = 1` DeltaNet update from step `t + 1` (where
   `S_{t+1} k_t = v_t`, i.e., `E_{t+1} k_t = 0`) to `m` proves
   `(deltaKaczmarzPass k v S₀) *ᵥ k_t - v_t = - ∑_{s > t} (k_s ⬝ᵥ k_t) • (S_s *ᵥ k_s - v_s)`,
   immediately yielding exact `0` recall error on the final unit key `t = m - 1` (even under
   correlated or conflicting earlier keys).
2. **Recency-Graded Coherence Forgetting Envelope & Sharpness:** Combining Cauchy–Schwarz with
   `deltaKaczmarzSeq_energy_telescope` proves
   `‖(deltaKaczmarzPass k v S₀) k_t - v_t‖₂² ≤ (∑_{s > t} (k_s · k_t)²) (‖S₀ - S*‖_F² - ‖S_m - S*‖_F²) ≤ μ² (m - 1 - t) ‖S₀ - S*‖_F²`,
   immediately recovers `deltaKaczmarzPass_orthonormal_recall` at `μ = 0`, and exhibits an explicit
   `m = 2` sharpness witness attaining exact equality in the energy-crosstalk bound.
3. **Doubly-Exponential Newton–Schulz Key Whitening:** Proves the exact squared-singular-value
   defect identity `1 - (nsStep x)² = (1 - x²)² (1 - x² / 4)`, yielding unconditional
   doubly-exponential contraction `0 ≤ 1 - (nsStep^[n+1] x)² ≤ (1 - (nsStep x)²)^(2^n)` across the
   entire open basin `(0, √3)` with zero burn-in threshold. For `X_n = nsMatStep^[n] (svdMatrix U s V)`,
   proves doubly-exponential contraction of `‖G_{n+1} - I‖_F²`, raw and unit-normalized key coherence
   `μ_n ≤ ρ^(2^n) / (2 (1 - ρ^(2^n)))`, end-to-end 1-pass DeltaNet forgetting error, and multi-pass
   Kaczmarz lower frame bound `1 - ρ^(2^n)` feeding directly into `deltaKaczmarz_frame_geometric_decay`.
-/

namespace SequenceOptim.Emergence.DeltaNetKaczmarzICL

set_option autoImplicit false

open scoped BigOperators Matrix
open Matrix Finset
open SequenceOptim.Training.MuonSpectralNormGauge
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap

section RecencyCrosstalk

/-- Prefix state `S_n` after the first `n` steps of a 1-pass `β = 1` DeltaNet sweep over `(k, v)`
starting from `S₀`. For `n ≥ m`, the state remains frozen at `S_m = deltaKaczmarzPass k v S₀`. -/
def deltaKaczmarzPrefix {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ) (v : Fin m → Fin dv → ℝ)
    (S₀ : Matrix (Fin dv) (Fin dk) ℝ) : ℕ → Matrix (Fin dv) (Fin dk) ℝ
  | 0 => S₀
  | n + 1 =>
      if h : n < m then
        deltaKaczmarzStep 1 (k ⟨n, h⟩) (v ⟨n, h⟩) (deltaKaczmarzPrefix k v S₀ n)
      else
        deltaKaczmarzPrefix k v S₀ n

/-- Exact alignment between `deltaKaczmarzPrefix` and the `List.take`-prefix fold of
`List.finRange m`. -/
theorem deltaKaczmarzPrefix_eq_take_foldl {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ : Matrix (Fin dv) (Fin dk) ℝ) {n : ℕ} (hn : n ≤ m) :
    deltaKaczmarzPrefix k v S₀ n =
      ((List.finRange m).take n).foldl (fun S t => deltaKaczmarzStep 1 (k t) (v t) S) S₀ := by
  induction n with
  | zero => simp [deltaKaczmarzPrefix]
  | succ n ih =>
      have hlt : n < m := Nat.lt_of_succ_le hn
      have hlen : n < (List.finRange m).length := by simpa using hlt
      rw [deltaKaczmarzPrefix, dif_pos hlt, List.take_succ_eq_append_getElem hlen,
        List.foldl_append, List.foldl_cons, List.foldl_nil, ← ih (Nat.le_of_lt hlt)]
      simp

/-- At `n = m`, `deltaKaczmarzPrefix` coincides with `deltaKaczmarzPass`. -/
theorem deltaKaczmarzPrefix_full {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ : Matrix (Fin dv) (Fin dk) ℝ) :
    deltaKaczmarzPrefix k v S₀ m = deltaKaczmarzPass k v S₀ := by
  rw [deltaKaczmarzPrefix_eq_take_foldl k v S₀ le_rfl]
  unfold deltaKaczmarzPass
  rw [show (List.finRange m).take m = List.finRange m by
    simp]

/-- Action of a single `β = 1` DeltaNet step on an arbitrary query vector `q`:
`(deltaKaczmarzStep 1 k v S) *ᵥ q = S *ᵥ q - (k ⬝ᵥ q) • (S *ᵥ k - v)`. -/
theorem deltaKaczmarzStep_one_mulVec {dv dk : ℕ} (k q : Fin dk → ℝ) (v : Fin dv → ℝ)
    (S : Matrix (Fin dv) (Fin dk) ℝ) :
    (deltaKaczmarzStep 1 k v S).mulVec q = S.mulVec q - (k ⬝ᵥ q) • (S.mulVec k - v) := by
  ext i
  simp only [deltaKaczmarzStep, one_smul, Matrix.add_mulVec, vecMulVec_mulVec_eq,
    Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  ring

/-- On any unit key (`k ⬝ᵥ k = 1`), a single `β = 1` DeltaNet write produces exact immediate recall
`(deltaKaczmarzStep 1 k v S) *ᵥ k = v` regardless of `S`. -/
theorem deltaKaczmarzStep_unit_exact_write {dv dk : ℕ} (k : Fin dk → ℝ) (v : Fin dv → ℝ)
    (S : Matrix (Fin dv) (Fin dk) ℝ) (hk : k ⬝ᵥ k = 1) :
    (deltaKaczmarzStep 1 k v S).mulVec k = v := by
  rw [deltaKaczmarzStep_one_mulVec, hk, one_smul]
  ext i
  simp

/-- Error-matrix query recurrence via `deltaKaczmarzStep_error_recurrence`: for any consistent
target `S*` (`IsInterpolator k v S*`), step `s : Fin m` shifts the error on query `q` by
`-(k_s ⬝ᵥ q) • ((S_s - S*) *ᵥ k_s)`. -/
theorem deltaKaczmarzPrefix_step_error_action {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hstar : IsInterpolator k v S_star) (s : Fin m) (q : Fin dk → ℝ) :
    (deltaKaczmarzPrefix k v S₀ (s.val + 1) - S_star).mulVec q =
      (deltaKaczmarzPrefix k v S₀ s.val - S_star).mulVec q -
        (k s ⬝ᵥ q) • ((deltaKaczmarzPrefix k v S₀ s.val - S_star).mulVec (k s)) := by
  have hstep : deltaKaczmarzPrefix k v S₀ (s.val + 1) =
      deltaKaczmarzStep 1 (k s) (v s) (deltaKaczmarzPrefix k v S₀ s.val) := by
    rw [deltaKaczmarzPrefix, dif_pos s.isLt]
  rw [hstep, deltaKaczmarzStep_error_recurrence 1 (k s) (v s) _ S_star (hstar s),
    one_smul, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mulVec, ← Matrix.mulVec_mulVec,
    vecMulVec_mulVec_eq, Matrix.mulVec_smul]

private lemma filter_lt_succ_eq_insert {m n : ℕ} (hn : n < m) (t : Fin m) (ht : t.val < n) :
    Finset.univ.filter (fun s : Fin m => t < s ∧ s.val < n + 1) =
      insert ⟨n, hn⟩ (Finset.univ.filter (fun s : Fin m => t < s ∧ s.val < n)) := by
  ext s
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.lt_def]
  constructor
  · rintro ⟨hts, hsn⟩
    rcases Nat.lt_succ_iff_lt_or_eq.mp hsn with hlt | heq
    · exact Or.inr ⟨hts, hlt⟩
    · exact Or.inl (Fin.ext heq)
  · rintro (rfl | ⟨hts, hlt⟩)
    · exact ⟨ht, Nat.lt_succ_self n⟩
    · exact ⟨hts, Nat.lt_succ_of_lt hlt⟩

private lemma deltaKaczmarzPrefix_crosstalk_from {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ : Matrix (Fin dv) (Fin dk) ℝ) (t : Fin m)
    (hkt : k t ⬝ᵥ k t = 1) :
    ∀ n : ℕ, t.val + 1 ≤ n → n ≤ m →
      (deltaKaczmarzPrefix k v S₀ n).mulVec (k t) - v t =
        - ∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s ∧ s.val < n),
            (k s ⬝ᵥ k t) • ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) := by
  intro n hlow hhigh
  induction n with
  | zero => exact absurd hlow (Nat.not_succ_le_zero t.val)
  | succ n ih =>
      rcases Nat.eq_or_lt_of_le hlow with heq | hlt
      · have hnt : n = t.val := Nat.succ.inj heq.symm
        subst hnt
        have hstep : deltaKaczmarzPrefix k v S₀ (t.val + 1) =
            deltaKaczmarzStep 1 (k t) (v t) (deltaKaczmarzPrefix k v S₀ t.val) := by
          rw [deltaKaczmarzPrefix, dif_pos t.isLt]
        have hempty : Finset.univ.filter (fun s : Fin m => t < s ∧ s.val < t.val + 1) = ∅ := by
          ext s
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty,
            iff_false, Fin.lt_def]
          omega
        rw [hstep, deltaKaczmarzStep_unit_exact_write (k t) (v t) _ hkt, sub_self, hempty,
          Finset.sum_empty, neg_zero]
      · have hlow' : t.val + 1 ≤ n := Nat.lt_succ_iff.mp hlt
        have hn_lt : n < m := Nat.lt_of_succ_le hhigh
        have ht_lt : t.val < n := Nat.lt_of_succ_le hlow'
        have hstep : deltaKaczmarzPrefix k v S₀ (n + 1) =
            deltaKaczmarzStep 1 (k ⟨n, hn_lt⟩) (v ⟨n, hn_lt⟩) (deltaKaczmarzPrefix k v S₀ n) := by
          rw [deltaKaczmarzPrefix, dif_pos hn_lt]
        have hnotmem : (⟨n, hn_lt⟩ : Fin m) ∉
            Finset.univ.filter (fun s : Fin m => t < s ∧ s.val < n) := by
          simp
        rw [hstep, deltaKaczmarzStep_one_mulVec,
          show (deltaKaczmarzPrefix k v S₀ n).mulVec (k t) -
              (k ⟨n, hn_lt⟩ ⬝ᵥ k t) •
                ((deltaKaczmarzPrefix k v S₀ n).mulVec (k ⟨n, hn_lt⟩) - v ⟨n, hn_lt⟩) - v t =
            ((deltaKaczmarzPrefix k v S₀ n).mulVec (k t) - v t) -
              (k ⟨n, hn_lt⟩ ⬝ᵥ k t) •
                ((deltaKaczmarzPrefix k v S₀ n).mulVec (k ⟨n, hn_lt⟩) - v ⟨n, hn_lt⟩) by abel,
          ih hlow' (Nat.le_of_lt hn_lt), filter_lt_succ_eq_insert hn_lt t ht_lt,
          Finset.sum_insert hnotmem]
        abel

/-- **Exact 1-Pass Recency–Crosstalk Vector Identity (Unconditional on `S*`):**
For ANY context `(k, v)`, ANY initial state `S₀`, and ANY unit key `k_t` (`k_t ⬝ᵥ k_t = 1`),
the post-pass recall error on `k_t` equals the exact negated sum of future-key crosstalk terms:
`(deltaKaczmarzPass k v S₀) *ᵥ k_t - v_t = - ∑_{s > t} (k_s ⬝ᵥ k_t) • (S_s *ᵥ k_s - v_s)`. -/
theorem deltaKaczmarzPass_recency_crosstalk_identity {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ : Matrix (Fin dv) (Fin dk) ℝ) (t : Fin m)
    (hkt : k t ⬝ᵥ k t = 1) :
    (deltaKaczmarzPass k v S₀).mulVec (k t) - v t =
      - ∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s),
          (k s ⬝ᵥ k t) • ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) := by
  rw [← deltaKaczmarzPrefix_full k v S₀]
  have h := deltaKaczmarzPrefix_crosstalk_from k v S₀ t hkt m t.isLt le_rfl
  have hfilt : Finset.univ.filter (fun s : Fin m => t < s ∧ s.val < m) =
      Finset.univ.filter (fun s : Fin m => t < s) := by
    ext s
    simp
  rwa [hfilt] at h

/-- **Error-Matrix Form of the Exact 1-Pass Recency–Crosstalk Identity:**
For any consistent interpolator `S*` (`IsInterpolator k v S*`) and unit key `k_t`:
`(S_m - S*) *ᵥ k_t = - ∑_{s > t} (k_s ⬝ᵥ k_t) • ((S_s - S*) *ᵥ k_s)`. -/
theorem deltaKaczmarzPass_recency_crosstalk_error_identity {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hstar : IsInterpolator k v S_star) (t : Fin m) (hkt : k t ⬝ᵥ k t = 1) :
    (deltaKaczmarzPass k v S₀ - S_star).mulVec (k t) =
      - ∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s),
          (k s ⬝ᵥ k t) • ((deltaKaczmarzPrefix k v S₀ s.val - S_star).mulVec (k s)) := by
  have h := deltaKaczmarzPass_recency_crosstalk_identity k v S₀ t hkt
  rw [Matrix.sub_mulVec, hstar t, h]
  congr 1
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Matrix.sub_mulVec, hstar s]

/-- **Exact Final-Key Recall (`t = m - 1`):**
For ANY `m > 0`, ANY initial state `S₀`, and ANY context (even arbitrarily correlated or
conflicting earlier keys!), the final unit key `k_{m-1}` is recalled with exact `0` error after
1 pass at `β = 1`. -/
theorem deltaKaczmarzPass_final_key_exact_recall {dv dk m : ℕ} (hm : 0 < m)
    (k : Fin m → Fin dk → ℝ) (v : Fin m → Fin dv → ℝ) (S₀ : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : k ⟨m - 1, Nat.sub_lt hm Nat.one_pos⟩ ⬝ᵥ k ⟨m - 1, Nat.sub_lt hm Nat.one_pos⟩ = 1) :
    (deltaKaczmarzPass k v S₀).mulVec (k ⟨m - 1, Nat.sub_lt hm Nat.one_pos⟩) =
      v ⟨m - 1, Nat.sub_lt hm Nat.one_pos⟩ := by
  have h := deltaKaczmarzPass_recency_crosstalk_identity k v S₀
    ⟨m - 1, Nat.sub_lt hm Nat.one_pos⟩ hk
  have hempty : Finset.univ.filter (fun s : Fin m => (⟨m - 1, Nat.sub_lt hm Nat.one_pos⟩ : Fin m) < s) = ∅ := by
    ext s
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty,
      iff_false, Fin.lt_def]
    omega
  rw [hempty, Finset.sum_empty, neg_zero] at h
  exact sub_eq_zero.mp h

end RecencyCrosstalk

section CoherenceForgettingEnvelope

/-- **Prefix Energy Telescope (Wired Directly to `MultiStepAndFarkas.deltaKaczmarzSeq_energy_telescope`):**
For any consistent unit-key context and any prefix length `n ≤ m`:
`‖S_n - S*‖_F² + ∑_{s < n} ‖S_s *ᵥ k_s - v_s‖₂² = ‖S₀ - S*‖_F²`. -/
theorem deltaKaczmarzPrefix_energy_telescope {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ s : Fin m, k s ⬝ᵥ k s = 1) (hstar : IsInterpolator k v S_star)
    {n : ℕ} (hn : n ≤ m) :
    frobNormSq (deltaKaczmarzPrefix k v S₀ n - S_star) +
        ∑ s ∈ Finset.univ.filter (fun s : Fin m => s.val < n),
          ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) ⬝ᵥ
            ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) =
      frobNormSq (S₀ - S_star) := by
  rcases Nat.eq_zero_or_pos m with rfl | hm
  · have hn0 : n = 0 := Nat.eq_zero_of_le_zero hn
    subst hn0
    simp [deltaKaczmarzPrefix]
  · let t0 : Fin m := ⟨0, hm⟩
    let kExt : ℕ → Fin dk → ℝ := fun j => if h : j < m then k ⟨j, h⟩ else k t0
    let vExt : ℕ → Fin dv → ℝ := fun j => if h : j < m then v ⟨j, h⟩ else v t0
    have hkExt : ∀ j : ℕ, kExt j ⬝ᵥ kExt j = 1 := fun j => by
      dsimp only [kExt]; split_ifs with h
      · exact hk ⟨j, h⟩
      · exact hk t0
    have hstarExt : ∀ j : ℕ, S_star.mulVec (kExt j) = vExt j := fun j => by
      dsimp only [kExt, vExt]; split_ifs with h
      · exact hstar ⟨j, h⟩
      · exact hstar t0
    have hagree : ∀ j : ℕ, j ≤ m →
        deltaKaczmarzSeq (fun _ => 1) kExt vExt S₀ j = deltaKaczmarzPrefix k v S₀ j := by
      intro j hj
      induction j with
      | zero => rfl
      | succ j ih =>
          have hjlt : j < m := Nat.lt_of_succ_le hj
          rw [deltaKaczmarzSeq, deltaKaczmarzPrefix, dif_pos hjlt, ih (Nat.le_of_lt hjlt)]
          simp [kExt, vExt, hjlt]
    have htel := deltaKaczmarzSeq_energy_telescope (fun _ => 1) kExt vExt S₀ S_star hkExt hstarExt n
    rw [hagree n hn] at htel
    have hsum : (∑ j ∈ Finset.range n,
          (1 : ℝ) * (2 - 1) *
            (((deltaKaczmarzSeq (fun _ => 1) kExt vExt S₀ j).mulVec (kExt j) - vExt j) ⬝ᵥ
              ((deltaKaczmarzSeq (fun _ => 1) kExt vExt S₀ j).mulVec (kExt j) - vExt j))) =
        ∑ s ∈ Finset.univ.filter (fun s : Fin m => s.val < n),
          ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) ⬝ᵥ
            ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) := by
      refine Finset.sum_nbij'
        (fun j => if h : j < m then ⟨j, h⟩ else t0)
        (fun s => s.val)
        (fun j hj => by
          have hjlt : j < n := Finset.mem_range.mp hj
          have hjm : j < m := Nat.lt_of_lt_of_le hjlt hn
          simp [hjm, hjlt])
        (fun s hs => Finset.mem_range.mpr (Finset.mem_filter.mp hs).2)
        (fun j hj => by
          have hjm : j < m := Nat.lt_of_lt_of_le (Finset.mem_range.mp hj) hn
          simp [hjm])
        (fun s _ => by simp [s.isLt])
        (fun j hj => by
          have hjm : j < m := Nat.lt_of_lt_of_le (Finset.mem_range.mp hj) hn
          rw [hagree j (Nat.le_of_lt hjm)]
          simp only [kExt, vExt, dif_pos hjm]
          norm_num)
    rw [hsum] at htel
    exact htel

private lemma tail_residual_sum_eq_energy_drop {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ s : Fin m, k s ⬝ᵥ k s = 1) (hstar : IsInterpolator k v S_star) (t : Fin m) :
    (∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s),
        ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) ⬝ᵥ
          ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s)) =
      frobNormSq (deltaKaczmarzPrefix k v S₀ (t.val + 1) - S_star) -
        frobNormSq (deltaKaczmarzPass k v S₀ - S_star) := by
  have hfull := deltaKaczmarzPrefix_energy_telescope k v S₀ S_star hk hstar le_rfl
  have hpre := deltaKaczmarzPrefix_energy_telescope k v S₀ S_star hk hstar t.isLt
  rw [deltaKaczmarzPrefix_full] at hfull
  have hsplit : Finset.univ.filter (fun s : Fin m => s.val < m) =
      Finset.univ.filter (fun s : Fin m => s.val < t.val + 1) ∪
        Finset.univ.filter (fun s : Fin m => t < s) := by
    ext s
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_union, Fin.lt_def]
    have hs : s.val < m := s.isLt
    omega
  have hdisj : Disjoint
      (Finset.univ.filter (fun s : Fin m => s.val < t.val + 1))
      (Finset.univ.filter (fun s : Fin m => t < s)) := by
    rw [Finset.disjoint_left]
    intro s hs1 hs2
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Fin.lt_def] at hs1 hs2
    omega
  rw [hsplit, Finset.sum_union hdisj] at hfull
  linarith

/-- **Tight Tail-Energy Recency–Crosstalk Bound:**
For any unit-key consistent context, Cauchy–Schwarz combined with `deltaKaczmarzSeq_energy_telescope`
bounds the post-pass recall error on key `t` by the future-key Gram weight times the tail Frobenius
energy drop `‖S_{t+1} - S*‖_F² - ‖S_m - S*‖_F²`. -/
theorem deltaKaczmarzPass_tail_energy_envelope {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ s : Fin m, k s ⬝ᵥ k s = 1) (hstar : IsInterpolator k v S_star) (t : Fin m) :
    ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) ⬝ᵥ
        ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) ≤
      (∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s), (k s ⬝ᵥ k t) ^ 2) *
        (frobNormSq (deltaKaczmarzPrefix k v S₀ (t.val + 1) - S_star) -
          frobNormSq (deltaKaczmarzPass k v S₀ - S_star)) := by
  let Ft := Finset.univ.filter (fun s : Fin m => t < s)
  let r : Fin m → Fin dv → ℝ := fun s => (deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s
  have hid := deltaKaczmarzPass_recency_crosstalk_identity k v S₀ t (hk t)
  have hcoord : ∀ i : Fin dv,
      ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) i ^ 2 ≤
        (∑ s ∈ Ft, (k s ⬝ᵥ k t) ^ 2) * (∑ s ∈ Ft, (r s i) ^ 2) := fun i => by
    have hi : ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) i =
        - ∑ s ∈ Ft, (k s ⬝ᵥ k t) * r s i := by
      simpa [Ft, r, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] using congrFun hid i
    rw [hi, neg_sq]
    exact Finset.sum_mul_sq_le_sq_mul_sq Ft (fun s => k s ⬝ᵥ k t) (fun s => r s i)
  have hsum : ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) ⬝ᵥ
        ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) ≤
      (∑ s ∈ Ft, (k s ⬝ᵥ k t) ^ 2) * (∑ s ∈ Ft, r s ⬝ᵥ r s) := by
    calc ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) ⬝ᵥ
            ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t)
        = ∑ i : Fin dv, ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) i ^ 2 := by
            simp only [dotProduct, sq]
      _ ≤ ∑ i : Fin dv, (∑ s ∈ Ft, (k s ⬝ᵥ k t) ^ 2) * (∑ s ∈ Ft, (r s i) ^ 2) :=
            Finset.sum_le_sum fun i _ => hcoord i
      _ = (∑ s ∈ Ft, (k s ⬝ᵥ k t) ^ 2) * ∑ i : Fin dv, ∑ s ∈ Ft, (r s i) ^ 2 := by
            rw [← Finset.mul_sum]
      _ = (∑ s ∈ Ft, (k s ⬝ᵥ k t) ^ 2) * ∑ s ∈ Ft, r s ⬝ᵥ r s := by
            congr 1
            rw [Finset.sum_comm]
            exact Finset.sum_congr rfl fun s _ => by simp only [dotProduct, sq]
  rw [← tail_residual_sum_eq_energy_drop k v S₀ S_star hk hstar t]
  exact hsum

/-- **Pass-Energy Recency–Crosstalk Envelope:**
`‖(deltaKaczmarzPass k v S₀) k_t - v_t‖₂² ≤ (∑_{s > t} (k_s · k_t)²) (‖S₀ - S*‖_F² - ‖S_m - S*‖_F²)`. -/
theorem deltaKaczmarzPass_recency_crosstalk_energy_envelope {dv dk m : ℕ}
    (k : Fin m → Fin dk → ℝ) (v : Fin m → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ s : Fin m, k s ⬝ᵥ k s = 1) (hstar : IsInterpolator k v S_star) (t : Fin m) :
    ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) ⬝ᵥ
        ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) ≤
      (∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s), (k s ⬝ᵥ k t) ^ 2) *
        (frobNormSq (S₀ - S_star) - frobNormSq (deltaKaczmarzPass k v S₀ - S_star)) := by
  have htail := deltaKaczmarzPass_tail_energy_envelope k v S₀ S_star hk hstar t
  have hpre := deltaKaczmarzPrefix_energy_telescope k v S₀ S_star hk hstar t.isLt
  have hpre_nn : 0 ≤ ∑ s ∈ Finset.univ.filter (fun s : Fin m => s.val < t.val + 1),
      ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) ⬝ᵥ
        ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => mul_self_nonneg _
  have hmono : frobNormSq (deltaKaczmarzPrefix k v S₀ (t.val + 1) - S_star) ≤
      frobNormSq (S₀ - S_star) := by linarith
  have hw_nn : 0 ≤ ∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s), (k s ⬝ᵥ k t) ^ 2 :=
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  exact htail.trans (mul_le_mul_of_nonneg_left (by linarith) hw_nn)

private lemma filter_gt_card_cast {m : ℕ} (t : Fin m) :
    ((Finset.univ.filter (fun s : Fin m => t < s)).card : ℝ) = (m : ℝ) - 1 - (t.val : ℝ) := by
  have hcard : (Finset.univ.filter (fun s : Fin m => t < s)).card = m - 1 - t.val := by
    have hbij : (Finset.univ.filter (fun s : Fin m => t < s)).card =
        (Finset.Ico (t.val + 1) m).card := by
      refine Finset.card_nbij'
        (fun s => s.val)
        (fun j => if h : j < m then ⟨j, h⟩ else t)
        (fun s hs => by
          have hts : t.val < s.val := Fin.lt_def.mp (Finset.mem_filter.mp hs).2
          exact Finset.mem_Ico.mpr ⟨hts, s.isLt⟩)
        (fun j hj => by
          rcases Finset.mem_Ico.mp hj with ⟨h1, h2⟩
          dsimp only
          rw [dif_pos h2, Finset.mem_coe, Finset.mem_filter]
          exact ⟨Finset.mem_univ _, h1⟩)
        (fun s _ => by simp [s.isLt])
        (fun j hj => by
          have h2 : j < m := (Finset.mem_Ico.mp hj).2
          simp [h2])
    rw [hbij, Nat.card_Ico]
    omega
  rw [hcard]
  have hle : t.val + 1 ≤ m := t.isLt
  have hnat : m - 1 - t.val + (t.val + 1) = m := by omega
  have hcast : ((m - 1 - t.val : ℕ) : ℝ) + ((t.val : ℝ) + 1) = (m : ℝ) := by
    exact_mod_cast hnat
  linarith

/-- **Recency-Graded Coherence Forgetting Envelope:**
For unit keys with mutual coherence `∀ a ≠ b, |k_a ⬝ᵥ k_b| ≤ μ` and any consistent interpolator
`S*`, the 1-pass DeltaNet recall error at position `t : Fin m` obeys
`‖(deltaKaczmarzPass k v S₀) k_t - v_t‖₂² ≤ μ² * (m - 1 - t) * ‖S₀ - S*‖_F²`. -/
theorem deltaKaczmarzPass_coherence_forgetting_envelope {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ) (μ : ℝ)
    (hk : ∀ s : Fin m, k s ⬝ᵥ k s = 1)
    (hcoh : ∀ a b : Fin m, a ≠ b → |k a ⬝ᵥ k b| ≤ μ)
    (hstar : IsInterpolator k v S_star) (t : Fin m) :
    ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) ⬝ᵥ
        ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) ≤
      μ ^ 2 * ((m : ℝ) - 1 - (t.val : ℝ)) * frobNormSq (S₀ - S_star) := by
  have henv := deltaKaczmarzPass_recency_crosstalk_energy_envelope k v S₀ S_star hk hstar t
  have hgram_le : (∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s), (k s ⬝ᵥ k t) ^ 2) ≤
      μ ^ 2 * ((m : ℝ) - 1 - (t.val : ℝ)) := by
    calc (∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s), (k s ⬝ᵥ k t) ^ 2)
        ≤ ∑ _s ∈ Finset.univ.filter (fun s : Fin m => t < s), μ ^ 2 := by
            refine Finset.sum_le_sum fun s hs => ?_
            have hne : s ≠ t := ne_of_gt (Finset.mem_filter.mp hs).2
            have habs : |k s ⬝ᵥ k t| ≤ μ := hcoh s t hne
            have hsq := pow_le_pow_left₀ (abs_nonneg _) habs 2
            rwa [sq_abs] at hsq
      _ = ((Finset.univ.filter (fun s : Fin m => t < s)).card : ℝ) * μ ^ 2 := by
            simp [nsmul_eq_mul]
      _ = μ ^ 2 * ((m : ℝ) - 1 - (t.val : ℝ)) := by rw [filter_gt_card_cast t]; ring
  have hdrop_le : frobNormSq (S₀ - S_star) - frobNormSq (deltaKaczmarzPass k v S₀ - S_star) ≤
      frobNormSq (S₀ - S_star) := by
    linarith [frobNormSq_nonneg (deltaKaczmarzPass k v S₀ - S_star)]
  have hdrop_nn : 0 ≤ frobNormSq (S₀ - S_star) - frobNormSq (deltaKaczmarzPass k v S₀ - S_star) := by
    have hfull := deltaKaczmarzPrefix_energy_telescope k v S₀ S_star hk hstar le_rfl
    rw [deltaKaczmarzPrefix_full] at hfull
    have hsum_nn : 0 ≤ ∑ s ∈ Finset.univ.filter (fun s : Fin m => s.val < m),
        ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) ⬝ᵥ
          ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) :=
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => mul_self_nonneg _
    linarith
  have hcard_nn : 0 ≤ (m : ℝ) - 1 - (t.val : ℝ) := by
    rw [← filter_gt_card_cast t]
    exact Nat.cast_nonneg _
  calc ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t) ⬝ᵥ
          ((deltaKaczmarzPass k v S₀).mulVec (k t) - v t)
      ≤ (∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s), (k s ⬝ᵥ k t) ^ 2) *
          (frobNormSq (S₀ - S_star) - frobNormSq (deltaKaczmarzPass k v S₀ - S_star)) := henv
    _ ≤ (μ ^ 2 * ((m : ℝ) - 1 - (t.val : ℝ))) *
          (frobNormSq (S₀ - S_star) - frobNormSq (deltaKaczmarzPass k v S₀ - S_star)) :=
          mul_le_mul_of_nonneg_right hgram_le hdrop_nn
    _ ≤ (μ ^ 2 * ((m : ℝ) - 1 - (t.val : ℝ))) * frobNormSq (S₀ - S_star) :=
          mul_le_mul_of_nonneg_left hdrop_le (mul_nonneg (sq_nonneg μ) hcard_nn)

/-- **Zero-Coherence Recovery of `deltaKaczmarzPass_orthonormal_recall`:**
At `μ = 0` (pairwise orthonormal keys), the recency–crosstalk identity immediately recovers
exact 1-pass associative recall `IsInterpolator k v (deltaKaczmarzPass k v S₀)` from arbitrary `S₀`. -/
theorem deltaKaczmarzPass_zero_coherence_recall {dv dk m : ℕ} (k : Fin m → Fin dk → ℝ)
    (v : Fin m → Fin dv → ℝ) (S₀ : Matrix (Fin dv) (Fin dk) ℝ)
    (hk : ∀ s : Fin m, k s ⬝ᵥ k s = 1)
    (hcoh : ∀ a b : Fin m, a ≠ b → |k a ⬝ᵥ k b| ≤ 0) :
    IsInterpolator k v (deltaKaczmarzPass k v S₀) := by
  intro t
  have hid := deltaKaczmarzPass_recency_crosstalk_identity k v S₀ t (hk t)
  have hzero : ∑ s ∈ Finset.univ.filter (fun s : Fin m => t < s),
      (k s ⬝ᵥ k t) • ((deltaKaczmarzPrefix k v S₀ s.val).mulVec (k s) - v s) = 0 := by
    refine Finset.sum_eq_zero fun s hs => ?_
    have hne : s ≠ t := ne_of_gt (Finset.mem_filter.mp hs).2
    have hdot : k s ⬝ᵥ k t = 0 := abs_nonpos_iff.mp (hcoh s t hne)
    rw [hdot, zero_smul]
  rw [hzero, neg_zero] at hid
  exact sub_eq_zero.mp hid

/-- **Exact Sharpness Witness (`m = 2, dk = 2, dv = 1`):**
For unit keys `k₀ = (1, 0)` and `k₁ = (c, s)` (`c² + s² = 1`, `s ≠ 0`), values `v₀ = (0)`,
`v₁ = (1)`, `S₀ = 0`, and interpolator `S* = [[0, 1/s]]`, the energy-crosstalk envelope
`‖S₂ k₀ - v₀‖₂² ≤ (∑_{s > 0} (k_s · k₀)²) (‖S₀ - S*‖_F² - ‖S₂ - S*‖_F²)` is attained with
exact equality `c² = c² · 1`. -/
theorem deltaKaczmarzPass_crosstalk_envelope_sharp_two_keys (c s : ℝ)
    (hcs : c ^ 2 + s ^ 2 = 1) (hs : s ≠ 0) :
    let k : Fin 2 → Fin 2 → ℝ := fun t j =>
      if t = 0 then (if j = 0 then 1 else 0) else (if j = 0 then c else s)
    let v : Fin 2 → Fin 1 → ℝ := fun t _ => if t = 0 then 0 else 1
    let S_star : Matrix (Fin 1) (Fin 2) ℝ := fun _ j => if j = 0 then 0 else s⁻¹
    ((deltaKaczmarzPass k v 0).mulVec (k 0) - v 0) ⬝ᵥ
        ((deltaKaczmarzPass k v 0).mulVec (k 0) - v 0) =
      (∑ j ∈ Finset.univ.filter (fun j : Fin 2 => (0 : Fin 2) < j), (k j ⬝ᵥ k 0) ^ 2) *
        (frobNormSq (0 - S_star) - frobNormSq (deltaKaczmarzPass k v 0 - S_star)) := by
  intro k v S_star
  have hpass : deltaKaczmarzPass k v 0 = Matrix.vecMulVec (v 1) (k 1) := by
    unfold deltaKaczmarzPass
    have hfr : List.finRange 2 = [(0 : Fin 2), (1 : Fin 2)] := rfl
    rw [hfr, List.foldl_cons, List.foldl_cons, List.foldl_nil]
    have h0 : deltaKaczmarzStep 1 (k 0) (v 0) 0 = 0 := by
      ext i j; simp [deltaKaczmarzStep, v, Matrix.vecMulVec_apply]
    rw [h0]
    ext i j
    simp [deltaKaczmarzStep]
  have hdot10 : k 1 ⬝ᵥ k 0 = c := by
    simp [k, dotProduct]
  have hpass_k0 : (deltaKaczmarzPass k v 0).mulVec (k 0) - v 0 = fun _ => c := by
    rw [hpass, vecMulVec_mulVec_eq, hdot10]
    ext i; simp [v]
  have hlhs : ((deltaKaczmarzPass k v 0).mulVec (k 0) - v 0) ⬝ᵥ
      ((deltaKaczmarzPass k v 0).mulVec (k 0) - v 0) = c ^ 2 := by
    rw [hpass_k0]; simp [dotProduct, sq]
  have hfilt : Finset.univ.filter (fun j : Fin 2 => (0 : Fin 2) < j) = {(1 : Fin 2)} := by
    ext j; fin_cases j <;> simp
  have hf0 : frobNormSq (0 - S_star) = (s⁻¹) ^ 2 := by
    simp [frobNormSq, S_star, Fin.sum_univ_two]
  have hfm : frobNormSq (deltaKaczmarzPass k v 0 - S_star) = c ^ 2 + (s - s⁻¹) ^ 2 := by
    rw [hpass]
    simp [frobNormSq, S_star, k, v, Fin.sum_univ_two, Matrix.vecMulVec_apply]
  rw [hlhs, hfilt, Finset.sum_singleton, hdot10, hf0, hfm]
  have hdrop : (s⁻¹) ^ 2 - (c ^ 2 + (s - s⁻¹) ^ 2) = 1 := by
    have hinv : s * s⁻¹ = 1 := mul_inv_cancel₀ hs
    calc (s⁻¹) ^ 2 - (c ^ 2 + (s - s⁻¹) ^ 2)
        = 2 * (s * s⁻¹) - (c ^ 2 + s ^ 2) := by ring
      _ = 2 * 1 - 1 := by rw [hinv, hcs]
      _ = 1 := by ring
  rw [hdrop, mul_one]

end CoherenceForgettingEnvelope

section NewtonSchulzKeyWhitening

/-- **Exact Squared-Singular-Value Newton–Schulz Defect Identity:**
`1 - (nsStep x)² = (1 - x²)² (1 - x² / 4)` identically for all `x : ℝ`. -/
theorem nsStep_sq_one_sub (x : ℝ) :
    1 - (nsStep x) ^ 2 = (1 - x ^ 2) ^ 2 * (1 - x ^ 2 / 4) := by
  unfold nsStep
  ring

/-- After `n + 1 ≥ 1` Newton–Schulz steps from any `x ∈ (0, √3)`, `(nsStep^[n + 1] x)² ≤ 1`. -/
theorem nsStep_iter_sq_le_one {x : ℝ} (hx0 : 0 < x) (hx3 : x < Real.sqrt 3) (n : ℕ) :
    (nsStep^[n + 1] x) ^ 2 ≤ 1 := by
  have hy := nsStep_maps_Ioo_sqrt3_into_Ioc_one hx0 hx3
  rw [Function.iterate_succ_apply]
  have hmem := nsStep_iter_mem_Icc hy.1 hy.2 n
  have hpos : 0 ≤ nsStep^[n] (nsStep x) := le_of_lt (lt_of_lt_of_le hy.1 hmem.1)
  nlinarith [hmem.2]

/-- After `n + 1 ≥ 1` Newton–Schulz steps from any `x ∈ (0, √3)`, `0 < (nsStep^[n + 1] x)²`. -/
theorem nsStep_iter_sq_pos {x : ℝ} (hx0 : 0 < x) (hx3 : x < Real.sqrt 3) (n : ℕ) :
    0 < (nsStep^[n + 1] x) ^ 2 := by
  have hy := nsStep_maps_Ioo_sqrt3_into_Ioc_one hx0 hx3
  rw [Function.iterate_succ_apply]
  have hmem := nsStep_iter_mem_Icc hy.1 hy.2 n
  exact sq_pos_of_pos (lt_of_lt_of_le hy.1 hmem.1)

/-- **Unconditional Doubly-Exponential Gram-Eigenvalue Contraction Across `(0, √3)`:**
Because `1 - (nsStep z)² = (1 - z²)² (1 - z² / 4) ≤ (1 - z²)²` for all `z ∈ (0, 1]`, EVERY
singular value `x ∈ (0, √3)` satisfies
`1 - (nsStep^[n + 1] x)² ≤ (1 - (nsStep x)²)^(2^n)` with strict base `0 ≤ 1 - (nsStep x)² < 1`
and zero burn-in threshold! -/
theorem nsStep_iter_sq_doubly_exponential {x : ℝ} (hx0 : 0 < x) (hx3 : x < Real.sqrt 3) (n : ℕ) :
    1 - (nsStep^[n + 1] x) ^ 2 ≤ (1 - (nsStep x) ^ 2) ^ (2 ^ n) := by
  have hy := nsStep_maps_Ioo_sqrt3_into_Ioc_one hx0 hx3
  rw [Function.iterate_succ_apply]
  set y : ℝ := nsStep x
  induction n with
  | zero => simp
  | succ n ih =>
      rw [Function.iterate_succ_apply', show 2 ^ (n + 1) = 2 ^ n * 2 by rw [pow_succ], pow_mul]
      have hmem := nsStep_iter_mem_Icc hy.1 hy.2 n
      have hz_pos : 0 < nsStep^[n] y := lt_of_lt_of_le hy.1 hmem.1
      have hz_sq_le : (nsStep^[n] y) ^ 2 ≤ 1 := by nlinarith [hmem.2]
      have hz_sq_nn : 0 ≤ (nsStep^[n] y) ^ 2 := sq_nonneg _
      have hstep : 1 - (nsStep (nsStep^[n] y)) ^ 2 ≤ (1 - (nsStep^[n] y) ^ 2) ^ 2 := by
        rw [nsStep_sq_one_sub]
        have hfac : 1 - (nsStep^[n] y) ^ 2 / 4 ≤ 1 := by linarith
        nlinarith [sq_nonneg (1 - (nsStep^[n] y) ^ 2)]
      have hsq := pow_le_pow_left₀ (by linarith : 0 ≤ 1 - (nsStep^[n] y) ^ 2) ih 2
      exact hstep.trans (by simpa [pow_mul] using hsq)

/-- Column `t` of a key matrix `X : Matrix (Fin dk) (Fin m) ℝ`. -/
def nsWhitenedKey {dk m : ℕ} (X : Matrix (Fin dk) (Fin m) ℝ) (t : Fin m) : Fin dk → ℝ :=
  fun j => X j t

/-- Unit-normalized column `t` of a key matrix `X : Matrix (Fin dk) (Fin m) ℝ`. -/
noncomputable def nsUnitKey {dk m : ℕ} (X : Matrix (Fin dk) (Fin m) ℝ) (t : Fin m) : Fin dk → ℝ :=
  fun j => (Real.sqrt (nsWhitenedKey X t ⬝ᵥ nsWhitenedKey X t))⁻¹ * X j t

private lemma ortho_mul_transpose_eq_one {m : ℕ} (V : Matrix (Fin m) (Fin m) ℝ)
    (hV : V.transpose * V = 1) : V * V.transpose = 1 :=
  mul_eq_one_comm.mp hV

private lemma nsWhitenedKey_dot_eq_gram {dk m : ℕ} (X : Matrix (Fin dk) (Fin m) ℝ)
    (a b : Fin m) :
    nsWhitenedKey X a ⬝ᵥ nsWhitenedKey X b = (X.transpose * X) a b := by
  simp [nsWhitenedKey, dotProduct, Matrix.mul_apply]

/-- **Exact Gram Matrix of `n`-Step Newton–Schulz Whitened Keys:**
`X_nᵀ X_n = V diag(σ_n²) Vᵀ = svdMatrix V (fun i => (nsStep^[n] (s i))²) V`. -/
theorem nsWhitened_gram_eq_svd {dk m : ℕ} (U : Matrix (Fin dk) (Fin m) ℝ)
    (V : Matrix (Fin m) (Fin m) ℝ) (s : Fin m → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) (n : ℕ) :
    (nsMatStep^[n] (svdMatrix U s V)).transpose * (nsMatStep^[n] (svdMatrix U s V)) =
      svdMatrix V (fun i => (nsStep^[n] (s i)) ^ 2) V := by
  rw [nsMatStep_iter_svd_eq U V s hU hV n]
  unfold svdMatrix
  rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
    Matrix.diagonal_transpose]
  calc (V * (Matrix.diagonal (fun i => nsStep^[n] (s i)) * U.transpose)) *
          (U * Matrix.diagonal (fun i => nsStep^[n] (s i)) * V.transpose)
      = V * Matrix.diagonal (fun i => nsStep^[n] (s i)) * (U.transpose * U) *
          Matrix.diagonal (fun i => nsStep^[n] (s i)) * V.transpose := by
            simp only [Matrix.mul_assoc]
    _ = V * (Matrix.diagonal (fun i => nsStep^[n] (s i)) *
          Matrix.diagonal (fun i => nsStep^[n] (s i))) * V.transpose := by
            rw [hU, Matrix.mul_one]; simp only [Matrix.mul_assoc]
    _ = V * Matrix.diagonal (fun i => (nsStep^[n] (s i)) ^ 2) * V.transpose := by
            rw [Matrix.diagonal_mul_diagonal]
            congr 2
            ext i j
            by_cases h : i = j
            · subst h; simp [sq]
            · simp [h]

/-- **Exact Gram-Defect Frobenius Norm-Squared of Newton–Schulz Whitened Keys:**
`‖G_n - I_m‖_F² = ∑_{i : Fin m} ((nsStep^[n] (s i))² - 1)²`. -/
theorem nsWhitened_gram_frobNormSq_eq {dk m : ℕ} (U : Matrix (Fin dk) (Fin m) ℝ)
    (V : Matrix (Fin m) (Fin m) ℝ) (s : Fin m → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) (n : ℕ) :
    frobNormSq ((nsMatStep^[n] (svdMatrix U s V)).transpose *
        (nsMatStep^[n] (svdMatrix U s V)) - 1) =
      ∑ i : Fin m, ((nsStep^[n] (s i)) ^ 2 - 1) ^ 2 := by
  rw [nsWhitened_gram_eq_svd U V s hU hV n]
  have hVt : V * V.transpose = 1 := ortho_mul_transpose_eq_one V hV
  have hdiff : svdMatrix V (fun i => (nsStep^[n] (s i)) ^ 2) V - 1 =
      svdMatrix V (fun i => (nsStep^[n] (s i)) ^ 2 - 1) V := by
    unfold svdMatrix
    have hone : (1 : Matrix (Fin m) (Fin m) ℝ) =
        V * Matrix.diagonal (fun _ : Fin m => (1 : ℝ)) * V.transpose := by
      rw [Matrix.diagonal_one, Matrix.mul_one, hVt]
    rw [hone, ← Matrix.sub_mul, ← Matrix.mul_sub]
    congr 2
    ext i j
    by_cases h : i = j
    · subst h; simp
    · simp [h]
  rw [hdiff]
  exact svdMatrix_frobSq V V (fun i => (nsStep^[n] (s i)) ^ 2 - 1) hV hV

/-- **Doubly-Exponential Gram-Defect Contraction:**
For `Kᵀ = U diag(s) Vᵀ` with `s_i ∈ (0, √3)` and `∀ i, 1 - (nsStep (s i))² ≤ ρ` (`0 ≤ ρ`),
`‖G_{n+1} - I_m‖_F² ≤ m * ρ^(2^(n+1))`. -/
theorem nsWhitened_gram_frobNormSq_doubly_exponential {dk m : ℕ} (U : Matrix (Fin dk) (Fin m) ℝ)
    (V : Matrix (Fin m) (Fin m) ℝ) (s : Fin m → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin m, 0 < s i ∧ s i < Real.sqrt 3)
    (ρ : ℝ) (hρ : ∀ i : Fin m, 1 - (nsStep (s i)) ^ 2 ≤ ρ) (n : ℕ) :
    frobNormSq ((nsMatStep^[n + 1] (svdMatrix U s V)).transpose *
        (nsMatStep^[n + 1] (svdMatrix U s V)) - 1) ≤
      (m : ℝ) * ρ ^ (2 ^ (n + 1)) := by
  rw [nsWhitened_gram_frobNormSq_eq U V s hU hV (n + 1)]
  calc ∑ i : Fin m, ((nsStep^[n + 1] (s i)) ^ 2 - 1) ^ 2
      ≤ ∑ _i : Fin m, ρ ^ (2 ^ (n + 1)) := by
          refine Finset.sum_le_sum fun i _ => ?_
          have hle1 := nsStep_iter_sq_le_one (hs i).1 (hs i).2 n
          have hde := nsStep_iter_sq_doubly_exponential (hs i).1 (hs i).2 n
          have hy := nsStep_maps_Ioo_sqrt3_into_Ioc_one (hs i).1 (hs i).2
          have hy_nn : 0 ≤ 1 - (nsStep (s i)) ^ 2 := by nlinarith [hy.1, hy.2]
          have hbound : 1 - (nsStep^[n + 1] (s i)) ^ 2 ≤ ρ ^ (2 ^ n) :=
            hde.trans (pow_le_pow_left₀ hy_nn (hρ i) (2 ^ n))
          have hsq := pow_le_pow_left₀ (by linarith : 0 ≤ 1 - (nsStep^[n + 1] (s i)) ^ 2) hbound 2
          have hpow : (ρ ^ (2 ^ n)) ^ 2 = ρ ^ (2 ^ (n + 1)) := by
            rw [← pow_mul, pow_succ]
          have heq : ((nsStep^[n + 1] (s i)) ^ 2 - 1) ^ 2 =
              (1 - (nsStep^[n + 1] (s i)) ^ 2) ^ 2 := by ring
          rw [heq, ← hpow]
          exact hsq
    _ = (m : ℝ) * ρ ^ (2 ^ (n + 1)) := by simp [nsmul_eq_mul]

private lemma svd_gram_entry {m : ℕ} (V : Matrix (Fin m) (Fin m) ℝ) (d : Fin m → ℝ)
    (a b : Fin m) :
    svdMatrix V d V a b = ∑ i : Fin m, V a i * V b i * d i := by
  unfold svdMatrix
  rw [Matrix.mul_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Matrix.mul_diagonal, Matrix.transpose_apply]
  ring

private lemma ortho_row_sum_sq {m : ℕ} (V : Matrix (Fin m) (Fin m) ℝ)
    (hV : V.transpose * V = 1) (a : Fin m) :
    ∑ i : Fin m, (V a i) ^ 2 = 1 := by
  have hVt := ortho_mul_transpose_eq_one V hV
  have h := congrFun (congrFun hVt a) a
  simpa [Matrix.mul_apply, sq] using h

private lemma ortho_row_dot_offdiag {m : ℕ} (V : Matrix (Fin m) (Fin m) ℝ)
    (hV : V.transpose * V = 1) {a b : Fin m} (hab : a ≠ b) :
    ∑ i : Fin m, V a i * V b i = 0 := by
  have hVt := ortho_mul_transpose_eq_one V hV
  have h := congrFun (congrFun hVt a) b
  simpa [Matrix.mul_apply, hab] using h

/-- **Doubly-Exponential Lower Norm Bound on Whitened Keys:**
Every column `t` of `X_{n+1} = nsMatStep^[n+1] (svdMatrix U s V)` satisfies
`1 - ρ^(2^n) ≤ ‖k_{n+1, t}‖₂²`. -/
theorem nsWhitenedKey_norm_sq_lower {dk m : ℕ} (U : Matrix (Fin dk) (Fin m) ℝ)
    (V : Matrix (Fin m) (Fin m) ℝ) (s : Fin m → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin m, 0 < s i ∧ s i < Real.sqrt 3)
    (ρ : ℝ) (hρ : ∀ i : Fin m, 1 - (nsStep (s i)) ^ 2 ≤ ρ) (n : ℕ) (t : Fin m) :
    1 - ρ ^ (2 ^ n) ≤
      nsWhitenedKey (nsMatStep^[n + 1] (svdMatrix U s V)) t ⬝ᵥ
        nsWhitenedKey (nsMatStep^[n + 1] (svdMatrix U s V)) t := by
  rw [nsWhitenedKey_dot_eq_gram, nsWhitened_gram_eq_svd U V s hU hV (n + 1), svd_gram_entry]
  calc 1 - ρ ^ (2 ^ n)
      = (1 - ρ ^ (2 ^ n)) * ∑ i : Fin m, (V t i) ^ 2 := by rw [ortho_row_sum_sq V hV t, mul_one]
    _ = ∑ i : Fin m, (V t i) ^ 2 * (1 - ρ ^ (2 ^ n)) := by
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
    _ ≤ ∑ i : Fin m, V t i * V t i * (nsStep^[n + 1] (s i)) ^ 2 := by
          refine Finset.sum_le_sum fun i _ => ?_
          have hy := nsStep_maps_Ioo_sqrt3_into_Ioc_one (hs i).1 (hs i).2
          have hy_nn : 0 ≤ 1 - (nsStep (s i)) ^ 2 := by nlinarith [hy.1, hy.2]
          have hde := nsStep_iter_sq_doubly_exponential (hs i).1 (hs i).2 n
          have hbound : 1 - (nsStep^[n + 1] (s i)) ^ 2 ≤ ρ ^ (2 ^ n) :=
            hde.trans (pow_le_pow_left₀ hy_nn (hρ i) (2 ^ n))
          have hsq : V t i * V t i = (V t i) ^ 2 := (sq _).symm
          rw [hsq]
          exact mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)

/-- **Unit Upper Norm Bound on Whitened Keys:**
Every column `t` of `X_{n+1} = nsMatStep^[n+1] (svdMatrix U s V)` satisfies
`‖k_{n+1, t}‖₂² ≤ 1`. -/
theorem nsWhitenedKey_norm_sq_upper {dk m : ℕ} (U : Matrix (Fin dk) (Fin m) ℝ)
    (V : Matrix (Fin m) (Fin m) ℝ) (s : Fin m → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin m, 0 < s i ∧ s i < Real.sqrt 3) (n : ℕ) (t : Fin m) :
    nsWhitenedKey (nsMatStep^[n + 1] (svdMatrix U s V)) t ⬝ᵥ
        nsWhitenedKey (nsMatStep^[n + 1] (svdMatrix U s V)) t ≤ 1 := by
  rw [nsWhitenedKey_dot_eq_gram, nsWhitened_gram_eq_svd U V s hU hV (n + 1), svd_gram_entry]
  calc ∑ i : Fin m, V t i * V t i * (nsStep^[n + 1] (s i)) ^ 2
      ≤ ∑ i : Fin m, (V t i) ^ 2 := by
          refine Finset.sum_le_sum fun i _ => ?_
          have hle1 := nsStep_iter_sq_le_one (hs i).1 (hs i).2 n
          nlinarith [sq_nonneg (V t i)]
    _ = 1 := ortho_row_sum_sq V hV t

/-- **Dimension-Free Doubly-Exponential Raw-Key Coherence Contraction:**
For all `a ≠ b`, the off-diagonal inner product of `X_{n+1}` columns obeys
`|k_{n+1, a} ⬝ᵥ k_{n+1, b}| ≤ ρ^(2^n) / 2` (independent of `m` and `dk`!). -/
theorem nsWhitenedKey_coherence_doubly_exponential {dk m : ℕ} (U : Matrix (Fin dk) (Fin m) ℝ)
    (V : Matrix (Fin m) (Fin m) ℝ) (s : Fin m → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin m, 0 < s i ∧ s i < Real.sqrt 3)
    (ρ : ℝ) (hρ : ∀ i : Fin m, 1 - (nsStep (s i)) ^ 2 ≤ ρ) (n : ℕ)
    {a b : Fin m} (hab : a ≠ b) :
    |nsWhitenedKey (nsMatStep^[n + 1] (svdMatrix U s V)) a ⬝ᵥ
        nsWhitenedKey (nsMatStep^[n + 1] (svdMatrix U s V)) b| ≤ ρ ^ (2 ^ n) / 2 := by
  rw [nsWhitenedKey_dot_eq_gram, nsWhitened_gram_eq_svd U V s hU hV (n + 1), svd_gram_entry]
  set cMid : ℝ := 1 - ρ ^ (2 ^ n) / 2
  have hshift : ∑ i : Fin m, V a i * V b i * (nsStep^[n + 1] (s i)) ^ 2 =
      ∑ i : Fin m, V a i * V b i * ((nsStep^[n + 1] (s i)) ^ 2 - cMid) := by
    have hzero : cMid * ∑ i : Fin m, V a i * V b i = 0 := by
      rw [ortho_row_dot_offdiag V hV hab, mul_zero]
    have hdiff : (∑ i : Fin m, V a i * V b i * (nsStep^[n + 1] (s i)) ^ 2) -
        (∑ i : Fin m, V a i * V b i * ((nsStep^[n + 1] (s i)) ^ 2 - cMid)) =
        cMid * ∑ i : Fin m, V a i * V b i := by
      rw [← Finset.sum_sub_distrib, Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
    linarith
  have hcs : ∑ i : Fin m, |V a i| * |V b i| ≤ 1 := by
    have hsq := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => |V a i|) (fun i => |V b i|)
    have ha : ∑ i : Fin m, |V a i| ^ 2 = 1 := by
      simpa [sq_abs] using ortho_row_sum_sq V hV a
    have hb : ∑ i : Fin m, |V b i| ^ 2 = 1 := by
      simpa [sq_abs] using ortho_row_sum_sq V hV b
    rw [ha, hb, mul_one] at hsq
    have hnn : 0 ≤ ∑ i : Fin m, |V a i| * |V b i| :=
      Finset.sum_nonneg fun _ _ => mul_nonneg (abs_nonneg _) (abs_nonneg _)
    nlinarith
  have hρ_nn : 0 ≤ ρ := by
    have hy := nsStep_maps_Ioo_sqrt3_into_Ioc_one (hs a).1 (hs a).2
    have hy_nn : 0 ≤ 1 - (nsStep (s a)) ^ 2 := by nlinarith [hy.1, hy.2]
    exact hy_nn.trans (hρ a)
  rw [hshift]
  calc |∑ i : Fin m, V a i * V b i * ((nsStep^[n + 1] (s i)) ^ 2 - cMid)|
      ≤ ∑ i : Fin m, |V a i * V b i * ((nsStep^[n + 1] (s i)) ^ 2 - cMid)| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i : Fin m, |V a i| * |V b i| * (ρ ^ (2 ^ n) / 2) := by
          refine Finset.sum_le_sum fun i _ => ?_
          rw [abs_mul, abs_mul]
          have hle1 := nsStep_iter_sq_le_one (hs i).1 (hs i).2 n
          have hy := nsStep_maps_Ioo_sqrt3_into_Ioc_one (hs i).1 (hs i).2
          have hy_nn : 0 ≤ 1 - (nsStep (s i)) ^ 2 := by nlinarith [hy.1, hy.2]
          have hde := nsStep_iter_sq_doubly_exponential (hs i).1 (hs i).2 n
          have hbound : 1 - (nsStep^[n + 1] (s i)) ^ 2 ≤ ρ ^ (2 ^ n) :=
            hde.trans (pow_le_pow_left₀ hy_nn (hρ i) (2 ^ n))
          have habs : |(nsStep^[n + 1] (s i)) ^ 2 - cMid| ≤ ρ ^ (2 ^ n) / 2 :=
            abs_le.mpr ⟨by dsimp only [cMid]; linarith, by dsimp only [cMid]; linarith⟩
          exact mul_le_mul_of_nonneg_left habs (mul_nonneg (abs_nonneg _) (abs_nonneg _))
    _ = (ρ ^ (2 ^ n) / 2) * ∑ i : Fin m, |V a i| * |V b i| := by
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
    _ ≤ (ρ ^ (2 ^ n) / 2) * 1 :=
          mul_le_mul_of_nonneg_left hcs (by positivity)
    _ = ρ ^ (2 ^ n) / 2 := mul_one _

/-- **Unit Normalization of Newton–Schulz Whitened Keys:**
Whenever `ρ < 1`, every column of `X_{n+1}` has strictly positive norm, so `nsUnitKey X_{n+1} t`
is an exact unit vector (`k̂_t ⬝ᵥ k̂_t = 1`). -/
theorem nsUnitKey_dot_self {dk m : ℕ} (U : Matrix (Fin dk) (Fin m) ℝ)
    (V : Matrix (Fin m) (Fin m) ℝ) (s : Fin m → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin m, 0 < s i ∧ s i < Real.sqrt 3)
    (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hρ : ∀ i : Fin m, 1 - (nsStep (s i)) ^ 2 ≤ ρ)
    (n : ℕ) (t : Fin m) :
    nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) t ⬝ᵥ
        nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) t = 1 := by
  set X := nsMatStep^[n + 1] (svdMatrix U s V)
  set normSq := nsWhitenedKey X t ⬝ᵥ nsWhitenedKey X t
  have hpow_lt : ρ ^ (2 ^ n) < 1 := pow_lt_one₀ hρ0 hρ1 (by positivity)
  have hlow := nsWhitenedKey_norm_sq_lower U V s hU hV hs ρ hρ n t
  have hpos : 0 < normSq := lt_of_lt_of_le (by linarith) hlow
  have hne : normSq ≠ 0 := ne_of_gt hpos
  have hdot : nsUnitKey X t ⬝ᵥ nsUnitKey X t = ((Real.sqrt normSq)⁻¹ ^ 2) * normSq := by
    change (∑ j : Fin dk, ((Real.sqrt normSq)⁻¹ * X j t) * ((Real.sqrt normSq)⁻¹ * X j t)) =
      ((Real.sqrt normSq)⁻¹ ^ 2) * ∑ j : Fin dk, X j t * X j t
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hdot, inv_pow, Real.sq_sqrt hpos.le, inv_mul_cancel₀ hne]

/-- **Doubly-Exponential Unit-Key Coherence Bound:**
For unit-normalized Newton–Schulz whitened keys `k̂_{n+1}`, every off-diagonal pair `a ≠ b` obeys
`|k̂_{n+1, a} ⬝ᵥ k̂_{n+1, b}| ≤ ρ^(2^n) / (2 * (1 - ρ^(2^n)))`. -/
theorem nsUnitKey_coherence_doubly_exponential {dk m : ℕ} (U : Matrix (Fin dk) (Fin m) ℝ)
    (V : Matrix (Fin m) (Fin m) ℝ) (s : Fin m → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin m, 0 < s i ∧ s i < Real.sqrt 3)
    (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hρ : ∀ i : Fin m, 1 - (nsStep (s i)) ^ 2 ≤ ρ)
    (n : ℕ) {a b : Fin m} (hab : a ≠ b) :
    |nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) a ⬝ᵥ
        nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) b| ≤
      ρ ^ (2 ^ n) / (2 * (1 - ρ ^ (2 ^ n))) := by
  set X := nsMatStep^[n + 1] (svdMatrix U s V)
  set na := nsWhitenedKey X a ⬝ᵥ nsWhitenedKey X a
  set nb := nsWhitenedKey X b ⬝ᵥ nsWhitenedKey X b
  have hpow_lt : ρ ^ (2 ^ n) < 1 := pow_lt_one₀ hρ0 hρ1 (by positivity)
  have h1_pos : 0 < 1 - ρ ^ (2 ^ n) := by linarith
  have hna := nsWhitenedKey_norm_sq_lower U V s hU hV hs ρ hρ n a
  have hnb := nsWhitenedKey_norm_sq_lower U V s hU hV hs ρ hρ n b
  have hdenom_le : 1 - ρ ^ (2 ^ n) ≤ Real.sqrt na * Real.sqrt nb := by
    have hsq1 : Real.sqrt (1 - ρ ^ (2 ^ n)) ≤ Real.sqrt na := Real.sqrt_le_sqrt hna
    have hsq2 : Real.sqrt (1 - ρ ^ (2 ^ n)) ≤ Real.sqrt nb := Real.sqrt_le_sqrt hnb
    calc 1 - ρ ^ (2 ^ n)
        = Real.sqrt (1 - ρ ^ (2 ^ n)) * Real.sqrt (1 - ρ ^ (2 ^ n)) :=
            (Real.mul_self_sqrt h1_pos.le).symm
      _ ≤ Real.sqrt na * Real.sqrt nb :=
            mul_le_mul hsq1 hsq2 (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have hdenom_pos : 0 < Real.sqrt na * Real.sqrt nb := lt_of_lt_of_le h1_pos hdenom_le
  have hdot : nsUnitKey X a ⬝ᵥ nsUnitKey X b =
      (nsWhitenedKey X a ⬝ᵥ nsWhitenedKey X b) / (Real.sqrt na * Real.sqrt nb) := by
    change (∑ j : Fin dk, ((Real.sqrt na)⁻¹ * X j a) * ((Real.sqrt nb)⁻¹ * X j b)) =
      (∑ j : Fin dk, X j a * X j b) / (Real.sqrt na * Real.sqrt nb)
    rw [div_eq_mul_inv, mul_inv, Finset.sum_mul]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hdot, abs_div, abs_of_pos hdenom_pos]
  have hcoh := nsWhitenedKey_coherence_doubly_exponential U V s hU hV hs ρ hρ n hab
  calc |nsWhitenedKey X a ⬝ᵥ nsWhitenedKey X b| / (Real.sqrt na * Real.sqrt nb)
      ≤ (ρ ^ (2 ^ n) / 2) / (Real.sqrt na * Real.sqrt nb) :=
          div_le_div_of_nonneg_right hcoh hdenom_pos.le
    _ ≤ (ρ ^ (2 ^ n) / 2) / (1 - ρ ^ (2 ^ n)) :=
          div_le_div_of_nonneg_left (by positivity) h1_pos hdenom_le
    _ = ρ ^ (2 ^ n) / (2 * (1 - ρ ^ (2 ^ n))) := by rw [div_div]

/-- **End-to-End Doubly-Exponential 1-Pass DeltaNet Forgetting Envelope Under Newton–Schulz Key
Whitening:**
Preconditioning keys `Kᵀ = U diag(s) Vᵀ` (`s_i ∈ (0, √3)`) with `n + 1` Newton–Schulz steps and
unit normalization shrinks 1-pass DeltaNet recall error at position `t : Fin m` doubly-exponentially:
`‖(deltaKaczmarzPass k̂_{n+1} v S₀) k̂_{n+1, t} - v_t‖₂² ≤ (ρ^(2^n) / (2(1 - ρ^(2^n))))² (m - 1 - t) ‖S₀ - S*‖_F²`. -/
theorem deltaKaczmarzPass_nsWhitened_forgetting_doubly_exponential {dv dk m : ℕ}
    (U : Matrix (Fin dk) (Fin m) ℝ) (V : Matrix (Fin m) (Fin m) ℝ) (s : Fin m → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin m, 0 < s i ∧ s i < Real.sqrt 3)
    (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hρ : ∀ i : Fin m, 1 - (nsStep (s i)) ^ 2 ≤ ρ)
    (n : ℕ) (v : Fin m → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin dk) ℝ)
    (hstar : IsInterpolator (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V))) v S_star)
    (t : Fin m) :
    ((deltaKaczmarzPass (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V))) v S₀).mulVec
          (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) t) - v t) ⬝ᵥ
        ((deltaKaczmarzPass (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V))) v S₀).mulVec
          (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) t) - v t) ≤
      (ρ ^ (2 ^ n) / (2 * (1 - ρ ^ (2 ^ n)))) ^ 2 * ((m : ℝ) - 1 - (t.val : ℝ)) *
        frobNormSq (S₀ - S_star) :=
  deltaKaczmarzPass_coherence_forgetting_envelope
    (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V))) v S₀ S_star
    (ρ ^ (2 ^ n) / (2 * (1 - ρ ^ (2 ^ n))))
    (nsUnitKey_dot_self U V s hU hV hs ρ hρ0 hρ1 hρ n)
    (fun _ _ hab => nsUnitKey_coherence_doubly_exponential U V s hU hV hs ρ hρ0 hρ1 hρ n hab)
    hstar t

private lemma sum_nsWhitenedKey_dot_sq {dk m : ℕ} (X : Matrix (Fin dk) (Fin m) ℝ)
    (u : Fin dk → ℝ) :
    ∑ t : Fin m, (nsWhitenedKey X t ⬝ᵥ u) ^ 2 = (X.transpose.mulVec u) ⬝ᵥ (X.transpose.mulVec u) := by
  simp only [nsWhitenedKey, Matrix.mulVec, dotProduct, Matrix.transpose_apply, sq]

/-- **Key-Span Lower Frame Bound Under Newton–Schulz Whitening (Arbitrary `m, dk`):**
For every vector `U *ᵥ c` in the column span of `U`, the `n + 1`-step Newton–Schulz whitened keys
satisfy `(1 - ρ^(2^n)) ‖U *ᵥ c‖₂² ≤ ∑_t (k_{n+1, t} ⬝ᵥ (U *ᵥ c))²`. -/
theorem nsWhitenedKey_subspace_frame_lower_bound {dk m : ℕ} (U : Matrix (Fin dk) (Fin m) ℝ)
    (V : Matrix (Fin m) (Fin m) ℝ) (s : Fin m → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin m, 0 < s i ∧ s i < Real.sqrt 3)
    (ρ : ℝ) (hρ : ∀ i : Fin m, 1 - (nsStep (s i)) ^ 2 ≤ ρ)
    (n : ℕ) (c : Fin m → ℝ) :
    (1 - ρ ^ (2 ^ n)) * (U.mulVec c ⬝ᵥ U.mulVec c) ≤
      ∑ t : Fin m, (nsWhitenedKey (nsMatStep^[n + 1] (svdMatrix U s V)) t ⬝ᵥ U.mulVec c) ^ 2 := by
  rw [sum_nsWhitenedKey_dot_sq, nsMatStep_iter_svd_eq U V s hU hV (n + 1)]
  set σ : Fin m → ℝ := fun i => nsStep^[n + 1] (s i)
  have htr : (svdMatrix U σ V).transpose.mulVec (U.mulVec c) =
      V.mulVec ((Matrix.diagonal σ).mulVec c) := by
    unfold svdMatrix
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
      Matrix.diagonal_transpose, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]
    simp only [Matrix.mul_assoc, hU, Matrix.mul_one]
  rw [htr, mulVec_dot_eq_of_semiOrth V hV, mulVec_dot_eq_of_semiOrth U hU]
  simp only [dotProduct, Matrix.mulVec_diagonal, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have hy := nsStep_maps_Ioo_sqrt3_into_Ioc_one (hs i).1 (hs i).2
  have hy_nn : 0 ≤ 1 - (nsStep (s i)) ^ 2 := by nlinarith [hy.1, hy.2]
  have hde := nsStep_iter_sq_doubly_exponential (hs i).1 (hs i).2 n
  have hbound : 1 - ρ ^ (2 ^ n) ≤ (σ i) ^ 2 := by
    have := hde.trans (pow_le_pow_left₀ hy_nn (hρ i) (2 ^ n))
    dsimp only [σ]; linarith
  have hring : σ i * c i * (σ i * c i) = (σ i) ^ 2 * (c i * c i) := by ring
  rw [hring]
  exact mul_le_mul_of_nonneg_right hbound (mul_self_nonneg (c i))

/-- **Doubly-Exponential Multi-Pass Kaczmarz Lower Frame Bound (`m = d`, Unit-Normalized Keys):**
On a full-rank `d × d` key bank, `n + 1` Newton–Schulz steps + unit normalization certify the
global lower frame bound `λ_min = 1 - ρ^(2^n)` (closing the frame gap `1 - λ_min` to `0`
doubly-exponentially as `ρ^(2^n)`). -/
theorem nsUnitKey_frame_lower_bound {d : ℕ} (U V : Matrix (Fin d) (Fin d) ℝ) (s : Fin d → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin d, 0 < s i ∧ s i < Real.sqrt 3)
    (ρ : ℝ) (hρ : ∀ i : Fin d, 1 - (nsStep (s i)) ^ 2 ≤ ρ)
    (n : ℕ) (u : Fin d → ℝ) :
    (1 - ρ ^ (2 ^ n)) * (u ⬝ᵥ u) ≤
      ∑ t : Fin d, (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) t ⬝ᵥ u) ^ 2 := by
  set X := nsMatStep^[n + 1] (svdMatrix U s V)
  have hUt : U * U.transpose = 1 := ortho_mul_transpose_eq_one U hU
  have hu_eq : U.mulVec (U.transpose.mulVec u) = u := by
    rw [Matrix.mulVec_mulVec, hUt, Matrix.one_mulVec]
  have hraw := nsWhitenedKey_subspace_frame_lower_bound U V s hU hV hs ρ hρ n (U.transpose.mulVec u)
  rw [hu_eq] at hraw
  refine hraw.trans (Finset.sum_le_sum fun t _ => ?_)
  have hup := nsWhitenedKey_norm_sq_upper U V s hU hV hs n t
  set nt := nsWhitenedKey X t ⬝ᵥ nsWhitenedKey X t
  have hpos : 0 < nt := by
    rw [show nt = (X.transpose * X) t t from nsWhitenedKey_dot_eq_gram X t t,
      nsWhitened_gram_eq_svd U V s hU hV (n + 1), svd_gram_entry]
    have hsum_pos : 0 < ∑ i : Fin d, (V t i) ^ 2 := by
      rw [ortho_row_sum_sq V hV t]; exact zero_lt_one
    have hex : ∃ i : Fin d, (V t i) ^ 2 ≠ 0 := by
      by_contra hall
      push Not at hall
      have hz : ∑ i : Fin d, (V t i) ^ 2 = 0 := Finset.sum_eq_zero fun i _ => hall i
      linarith
    rcases hex with ⟨i0, hi0⟩
    have hterm_pos : 0 < V t i0 * V t i0 * (nsStep^[n + 1] (s i0)) ^ 2 := by
      have hsq_pos : 0 < V t i0 * V t i0 := by
        rw [← sq]; exact lt_of_le_of_ne (sq_nonneg _) (Ne.symm hi0)
      exact mul_pos hsq_pos (nsStep_iter_sq_pos (hs i0).1 (hs i0).2 n)
    exact Finset.sum_pos' (fun i _ => mul_nonneg (mul_self_nonneg _) (sq_nonneg _))
      ⟨i0, Finset.mem_univ i0, hterm_pos⟩
  have hdot : nsUnitKey X t ⬝ᵥ u = (Real.sqrt nt)⁻¹ * (nsWhitenedKey X t ⬝ᵥ u) := by
    change (∑ j : Fin d, ((Real.sqrt nt)⁻¹ * X j t) * u j) =
      (Real.sqrt nt)⁻¹ * ∑ j : Fin d, X j t * u j
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hdot, mul_pow, inv_pow, Real.sq_sqrt hpos.le]
  have hinv_ge : 1 ≤ nt⁻¹ := one_le_inv₀ hpos |>.mpr hup
  nlinarith [sq_nonneg (nsWhitenedKey X t ⬝ᵥ u)]

/-- **Multi-Pass Greedy Kaczmarz Geometric Decay Under Newton–Schulz Key Whitening:**
Plugs `nsUnitKey_frame_lower_bound` directly into `MultiStepAndFarkas.deltaKaczmarz_frame_geometric_decay`,
certifying `‖S_T - S*‖_F² ≤ (1 - β(2 - β)(1 - ρ^(2^n)) / d)^T ‖S₀ - S*‖_F²`. -/
theorem deltaKaczmarz_nsWhitened_greedy_geometric_decay {dv d : ℕ} (hd : 0 < d)
    (β : ℝ) (hβ0 : 0 ≤ β) (hβ2 : β ≤ 2)
    (U V : Matrix (Fin d) (Fin d) ℝ) (s : Fin d → ℝ)
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1)
    (hs : ∀ i : Fin d, 0 < s i ∧ s i < Real.sqrt 3)
    (ρ : ℝ) (hρ0 : 0 ≤ ρ) (hρ1 : ρ < 1) (hρ : ∀ i : Fin d, 1 - (nsStep (s i)) ^ 2 ≤ ρ)
    (n : ℕ) (v : Fin d → Fin dv → ℝ) (S₀ S_star : Matrix (Fin dv) (Fin d) ℝ)
    (hstar : IsInterpolator (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V))) v S_star)
    (idx : ℕ → Fin d)
    (hgreedy : ∀ t : ℕ, ∀ j : Fin d,
      ((deltaKaczmarzSeq (fun _ => β)
          (fun r => nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) (idx r))
          (fun r => v (idx r)) S₀ t - S_star).mulVec
            (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) j) ⬝ᵥ
        (deltaKaczmarzSeq (fun _ => β)
          (fun r => nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) (idx r))
          (fun r => v (idx r)) S₀ t - S_star).mulVec
            (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) j)) ≤
      ((deltaKaczmarzSeq (fun _ => β)
          (fun r => nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) (idx r))
          (fun r => v (idx r)) S₀ t - S_star).mulVec
            (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) (idx t)) ⬝ᵥ
        (deltaKaczmarzSeq (fun _ => β)
          (fun r => nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) (idx r))
          (fun r => v (idx r)) S₀ t - S_star).mulVec
            (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) (idx t))))
    (T : ℕ) :
    frobNormSq (deltaKaczmarzSeq (fun _ => β)
        (fun r => nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V)) (idx r))
        (fun r => v (idx r)) S₀ T - S_star) ≤
      (1 - β * (2 - β) * (1 - ρ ^ (2 ^ n)) / (d : ℝ)) ^ T * frobNormSq (S₀ - S_star) :=
  deltaKaczmarz_frame_geometric_decay hd β (1 - ρ ^ (2 ^ n)) hβ0 hβ2
    (nsUnitKey (nsMatStep^[n + 1] (svdMatrix U s V))) v S₀ S_star
    (nsUnitKey_dot_self U V s hU hV hs ρ hρ0 hρ1 hρ n) hstar
    (nsUnitKey_frame_lower_bound U V s hU hV hs ρ hρ n) idx hgreedy T

end NewtonSchulzKeyWhitening

end SequenceOptim.Emergence.DeltaNetKaczmarzICL
