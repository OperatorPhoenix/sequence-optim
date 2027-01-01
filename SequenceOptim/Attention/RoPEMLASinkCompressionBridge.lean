import Mathlib
import SequenceOptim.Attention.RoPEGaugeCommutant
import SequenceOptim.Attention.MLALatentAttentionGauge
import SequenceOptim.Attention.PrimacySinkVsRoPELagDichotomy

/-!
# RoPE Positional Transport × Decoupled MLA Latent Compression × Primacy-Sink Bridge

Machine-checked (`0 sorry`, 3 standard axioms `[propext, Classical.choice, Quot.sound]`, pure
`NO DATA` general-law extent, zero bundled top-level `A ∧ B` conjunctions) cross-family synthesis
uniting `RoPEGaugeCommutant`, `MLALatentAttentionGauge`, and `PrimacySinkVsRoPELagDichotomy`:

1. **Decoupled `1 + r_c` Sink-Anchor + MLA + RoPE Exact Compression:**
   `omega_zero_plane_position_invariant`, `sink_mla_rope_cache_dim_eq`,
   `sink_mla_rope_decoupled_compression_exact`, `sink_mla_rope_decoupled_residual_zero`, and
   `sink_mla_rope_self_match_lag_split` prove exact `0` approximation error under `(k_sink, c_t)`
   (`Option (Fin r_c)`, dim `1 + r_c`) with all RoPE lag isolated to `ω ≠ 0` planes.
2. **Pure Coupled RoPE Sink Impossibility (`Δ ∈ {0, 1, 2}` & All Offsets):**
   `rot2_three_point_recurrence`, `rot2_const_three_point_zero`, `uniform_rope_const_three_point_zero`,
   `self_dot_rope_const_two_point_zero`, and `coupled_rope_all_offsets_const_zero` prove pure coupled
   RoPE (`cos θ < 1`, no `ω = 0` subspace) cannot hold a non-zero position-independent sink.
3. **Explicit Finite Witness (`θ = π / 2`):**
   `pure_coupled_rope_witness_eval_zero/one/two` and `pure_coupled_rope_witness_no_nonzero_sink`.
-/

set_option autoImplicit false

namespace SequenceOptim.Attention.RoPEMLASinkCompressionBridge

open scoped BigOperators Matrix
open Finset
open SequenceOptim.Attention.RoPEGaugeCommutant
open SequenceOptim.Attention.MLALatentAttentionGauge
open SequenceOptim.Attention.PrimacySinkVsRoPELagDichotomy

/-! ## Section 1: Decoupled `1 + r_c` Sink-Anchor + MLA + RoPE Exact Compression -/

section DecoupledSinkMLACompression

/-- Uncompressed score decomposing into `ω = 0` sink anchor, `r_c`-dim MLA content, and RoPE planes. -/
noncomputable def fullSinkMLARoPEScore {d dk rc m : ℕ}
    (u_sink : Fin d → ℝ) (W_Q_nope : Matrix (Fin dk) (Fin d) ℝ)
    (W_UK : Matrix (Fin dk) (Fin rc) ℝ) (ω : Fin m → ℝ) (p k : ℤ)
    (q : Fin d → ℝ) (k_sink : ℝ) (c : Fin rc → ℝ) (q_r k_r : Fin m × Fin 2 → ℝ) : ℝ :=
  dotProduct u_sink q * k_sink + mlaKeyLogit W_Q_nope W_UK q c +
    dotProduct (ropeMatrix (fun a => (p : ℝ) * ω a) *ᵥ q_r)
      (ropeMatrix (fun a => (k : ℝ) * ω a) *ᵥ k_r)

/-- Augmented `1 + r_c` decoupled KV latent vector `(k_sink, c_t)` on `Option (Fin rc)`. -/
def augmentedSinkLatent {rc : ℕ} (k_sink : ℝ) (c : Fin rc → ℝ) : Option (Fin rc) → ℝ
  | none => k_sink
  | some i => c i

/-- Absorbed `1 + r_c` decoupled query `(u_sink · q, (W_UKᵀ W_Q_nope) q)`. -/
def augmentedAbsorbedQuery {d dk rc : ℕ}
    (u_sink : Fin d → ℝ) (W_Q_nope : Matrix (Fin dk) (Fin d) ℝ)
    (W_UK : Matrix (Fin dk) (Fin rc) ℝ) (q : Fin d → ℝ) : Option (Fin rc) → ℝ
  | none => dotProduct u_sink q
  | some i => (mlaAbsorbedQuery W_Q_nope W_UK *ᵥ q) i

/-- Compressed decoupled `1 + r_c` MLA + relative-offset RoPE attention logit. -/
noncomputable def compressedSinkMLARoPEScore {d dk rc m : ℕ}
    (u_sink : Fin d → ℝ) (W_Q_nope : Matrix (Fin dk) (Fin d) ℝ)
    (W_UK : Matrix (Fin dk) (Fin rc) ℝ) (ω : Fin m → ℝ) (p k : ℤ)
    (q : Fin d → ℝ) (k_sink : ℝ) (c : Fin rc → ℝ) (q_r k_r : Fin m × Fin 2 → ℝ) : ℝ :=
  dotProduct (augmentedAbsorbedQuery u_sink W_Q_nope W_UK q) (augmentedSinkLatent k_sink c) +
    dotProduct q_r (ropeMatrix (fun a => ((k - p : ℤ) : ℝ) * ω a) *ᵥ k_r)

/-- An `ω = 0` anchor plane is identically position-invariant across all `p, k : ℤ`. -/
theorem omega_zero_plane_position_invariant (p k : ℤ) (q_s k_s : Fin 2 → ℝ) :
    dotProduct (rot2 ((p : ℝ) * 0) *ᵥ q_s) (rot2 ((k : ℝ) * 0) *ᵥ k_s) = dotProduct q_s k_s := by
  simp only [mul_zero, rot2_zero, Matrix.one_mulVec]

/-- Exact cache dimension of the decoupled sink + MLA latent store `(k_sink, c_t)` is `1 + r_c`. -/
theorem sink_mla_rope_cache_dim_eq (rc : ℕ) : Fintype.card (Option (Fin rc)) = 1 + rc := by
  rw [Fintype.card_option, Fintype.card_fin]; omega

/-- Exact dot-product split of the `1 + r_c` absorbed query against `(k_sink, c_t)`. -/
theorem dotProduct_augmentedSinkLatent {d dk rc : ℕ}
    (u_sink : Fin d → ℝ) (W_Q_nope : Matrix (Fin dk) (Fin d) ℝ)
    (W_UK : Matrix (Fin dk) (Fin rc) ℝ) (q : Fin d → ℝ) (k_sink : ℝ) (c : Fin rc → ℝ) :
    dotProduct (augmentedAbsorbedQuery u_sink W_Q_nope W_UK q) (augmentedSinkLatent k_sink c) =
      dotProduct u_sink q * k_sink + dotProduct (mlaAbsorbedQuery W_Q_nope W_UK *ᵥ q) c := by
  unfold dotProduct; rw [Fintype.sum_option]; rfl

/-- **Exact Decoupled `1 + r_c` Compression:** full score equals compressed score identically. -/
theorem sink_mla_rope_decoupled_compression_exact {d dk rc m : ℕ}
    (u_sink : Fin d → ℝ) (W_Q_nope : Matrix (Fin dk) (Fin d) ℝ)
    (W_UK : Matrix (Fin dk) (Fin rc) ℝ) (ω : Fin m → ℝ) (p k : ℤ)
    (q : Fin d → ℝ) (k_sink : ℝ) (c : Fin rc → ℝ) (q_r k_r : Fin m × Fin 2 → ℝ) :
    fullSinkMLARoPEScore u_sink W_Q_nope W_UK ω p k q k_sink c q_r k_r =
      compressedSinkMLARoPEScore u_sink W_Q_nope W_UK ω p k q k_sink c q_r k_r := by
  unfold fullSinkMLARoPEScore compressedSinkMLARoPEScore
  rw [dotProduct_augmentedSinkLatent, mla_key_weight_absorption W_Q_nope W_UK q c,
    (ropeMatrix_relative_offset ω p k q_r k_r).2]

/-- Zero-residual formulation of decoupled `1 + r_c` Sink + MLA + RoPE compression. -/
theorem sink_mla_rope_decoupled_residual_zero {d dk rc m : ℕ}
    (u_sink : Fin d → ℝ) (W_Q_nope : Matrix (Fin dk) (Fin d) ℝ)
    (W_UK : Matrix (Fin dk) (Fin rc) ℝ) (ω : Fin m → ℝ) (p k : ℤ)
    (q : Fin d → ℝ) (k_sink : ℝ) (c : Fin rc → ℝ) (q_r k_r : Fin m × Fin 2 → ℝ) :
    fullSinkMLARoPEScore u_sink W_Q_nope W_UK ω p k q k_sink c q_r k_r -
      compressedSinkMLARoPEScore u_sink W_Q_nope W_UK ω p k q k_sink c q_r k_r = 0 := by
  rw [sink_mla_rope_decoupled_compression_exact, sub_self]

/-- **Self-Match RoPE Lag Isolation (`PrimacySinkVsRoPELagDichotomy` Bridge):**
sink anchor and MLA latent channels pay `0` positional lag; only rotating RoPE planes pay
`ropeLagPenalty ω q_r (p - k)`. -/
theorem sink_mla_rope_self_match_lag_split {d dk rc m : ℕ}
    (u_sink : Fin d → ℝ) (W_Q_nope : Matrix (Fin dk) (Fin d) ℝ)
    (W_UK : Matrix (Fin dk) (Fin rc) ℝ) (ω : Fin m → ℝ) (p k : ℤ)
    (q : Fin d → ℝ) (k_sink : ℝ) (c : Fin rc → ℝ) (q_r : Fin m × Fin 2 → ℝ) :
    fullSinkMLARoPEScore u_sink W_Q_nope W_UK ω p k q k_sink c q_r q_r =
      dotProduct (augmentedAbsorbedQuery u_sink W_Q_nope W_UK q) (augmentedSinkLatent k_sink c) +
        (dotProduct q_r q_r - ropeLagPenalty ω q_r (p - k)) := by
  unfold fullSinkMLARoPEScore
  rw [dotProduct_augmentedSinkLatent, mla_key_weight_absorption W_Q_nope W_UK q c,
    ropeMatrix_self_dot_eq_sub_lagPenalty ω q_r p k]

end DecoupledSinkMLACompression

/-! ## Section 2: Pure Coupled RoPE Sink Impossibility (`Δ ∈ {0, 1, 2}` & All Offsets) -/

section PureCoupledRoPEObstruction

/-- Single-plane RoPE bilinear score at integer offset `Δ : ℤ`. -/
noncomputable def planeRoPEScore (θ : ℝ) (q k : Fin 2 → ℝ) (Δ : ℤ) : ℝ :=
  dotProduct q (rot2 ((Δ : ℝ) * θ) *ᵥ k)

/-- **Exact 3-Point Cayley–Hamilton Recurrence (`Δ ∈ {0, 1, 2}`):**
`f(2) + f(0) = (2 * cos θ) * f(1)` for EVERY `q, k : Fin 2 → ℝ`. -/
theorem rot2_three_point_recurrence (θ : ℝ) (q k : Fin 2 → ℝ) :
    planeRoPEScore θ q k 2 + planeRoPEScore θ q k 0 =
      (2 * Real.cos θ) * planeRoPEScore θ q k 1 := by
  unfold planeRoPEScore
  have h2 : rot2 (((2 : ℤ) : ℝ) * θ) = (2 * Real.cos θ) • rot2 θ - 1 := by
    have hadd : (((2 : ℤ) : ℝ) * θ) = θ + θ := by norm_num; ring
    rw [hadd, rot2_add, rot2_sq]
  have h0 : rot2 (((0 : ℤ) : ℝ) * θ) = 1 := by rw [Int.cast_zero, zero_mul, rot2_zero]
  have h1 : rot2 (((1 : ℤ) : ℝ) * θ) = rot2 θ := by rw [Int.cast_one, one_mul]
  rw [h2, h0, h1, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec, dotProduct_sub,
    dotProduct_smul, smul_eq_mul]
  ring

/-- **3-Point Pure-RoPE Sink Impossibility (`Δ ∈ {0, 1, 2}`, `cos θ < 1`):**
constancy across `{0, 1, 2}` forces `s = 0`. -/
theorem rot2_const_three_point_zero {θ s : ℝ} (hcos : Real.cos θ < 1) (q k : Fin 2 → ℝ)
    (h0 : planeRoPEScore θ q k 0 = s) (h1 : planeRoPEScore θ q k 1 = s)
    (h2 : planeRoPEScore θ q k 2 = s) : s = 0 := by
  have hrec := rot2_three_point_recurrence θ q k
  rw [h0, h1, h2] at hrec
  exact (mul_eq_zero.mp (show (1 - Real.cos θ) * s = 0 by linarith)).resolve_left
    (sub_pos.mpr hcos).ne'

/-- Multi-plane RoPE bilinear score at integer offset `Δ : ℤ`. -/
noncomputable def multiPlaneRoPEScore {m : ℕ} (ω : Fin m → ℝ)
    (q k : Fin m × Fin 2 → ℝ) (Δ : ℤ) : ℝ :=
  dotProduct q (ropeMatrix (fun a => (Δ : ℝ) * ω a) *ᵥ k)

theorem multiPlaneRoPEScore_eq_sum {m : ℕ} (ω : Fin m → ℝ) (q k : Fin m × Fin 2 → ℝ) (Δ : ℤ) :
    multiPlaneRoPEScore ω q k Δ =
      ∑ a : Fin m, planeRoPEScore (ω a) (fun r => q (a, r)) (fun r => k (a, r)) Δ := by
  unfold multiPlaneRoPEScore planeRoPEScore dotProduct
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun r _ => ?_
  congr 1
  rw [Matrix.mulVec, dotProduct, Fintype.sum_prod_type, Finset.sum_eq_single a]
  · simp [Matrix.mulVec, dotProduct, ropeMatrix]
  · intro b _ hba; simp [ropeMatrix, Ne.symm hba]
  · intro h; exact absurd (Finset.mem_univ a) h

/-- **Uniform-Frequency `m`-Plane 3-Point Impossibility (`Δ ∈ {0, 1, 2}`, `cos θ < 1`):** -/
theorem uniform_rope_const_three_point_zero {m : ℕ} {θ s : ℝ} (hcos : Real.cos θ < 1)
    (q k : Fin m × Fin 2 → ℝ)
    (h0 : multiPlaneRoPEScore (fun _ => θ) q k 0 = s)
    (h1 : multiPlaneRoPEScore (fun _ => θ) q k 1 = s)
    (h2 : multiPlaneRoPEScore (fun _ => θ) q k 2 = s) : s = 0 := by
  have hrec : multiPlaneRoPEScore (fun _ => θ) q k 2 + multiPlaneRoPEScore (fun _ => θ) q k 0 =
      (2 * Real.cos θ) * multiPlaneRoPEScore (fun _ => θ) q k 1 := by
    rw [multiPlaneRoPEScore_eq_sum, multiPlaneRoPEScore_eq_sum, multiPlaneRoPEScore_eq_sum,
      ← Finset.sum_add_distrib, Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ =>
      rot2_three_point_recurrence θ (fun r => q (a, r)) (fun r => k (a, r))
  rw [h0, h1, h2] at hrec
  exact (mul_eq_zero.mp (show (1 - Real.cos θ) * s = 0 by linarith)).resolve_left
    (sub_pos.mpr hcos).ne'

/-- **Arbitrary-Frequency Self-Match 2-Point Impossibility (`Δ ∈ {0, 1}`):**
with `∀ a, cos (ω a) < 1`, self-aligned `q = k` constancy across `{0, 1}` forces `s = 0`. -/
theorem self_dot_rope_const_two_point_zero {m : ℕ} {ω : Fin m → ℝ}
    (hcos : ∀ a : Fin m, Real.cos (ω a) < 1) (q : Fin m × Fin 2 → ℝ) {s : ℝ}
    (h0 : multiPlaneRoPEScore ω q q 0 = s) (h1 : multiPlaneRoPEScore ω q q 1 = s) : s = 0 := by
  have hq0 : multiPlaneRoPEScore ω q q 0 = dotProduct q q := by
    unfold multiPlaneRoPEScore
    have hz : (fun a : Fin m => ((0 : ℤ) : ℝ) * ω a) = (fun _ => (0 : ℝ)) := by funext a; simp
    rw [hz, ropeMatrix_zero, Matrix.one_mulVec]
  have hq1 : multiPlaneRoPEScore ω q q 1 = dotProduct q q - ropeLagPenalty ω q 1 := by
    have h01 := ropeMatrix_self_dot_eq_sub_lagPenalty ω q 0 1
    have hr01 := (ropeMatrix_relative_offset ω 0 1 q q).2
    dsimp only at h01 hr01
    rw [hr01, sub_zero] at h01
    change multiPlaneRoPEScore ω q q 1 = dotProduct q q - ropeLagPenalty ω q (-1) at h01
    rwa [ropeLagPenalty_neg ω q 1] at h01
  have hall := (ropeLagPenalty_eq_zero_iff ω q 1).mp (by linarith)
  have hqzero : dotProduct q q = 0 := by
    rw [← sum_planeNormSq_eq_dotProduct]
    refine Finset.sum_eq_zero fun a _ => ?_
    rcases hall a with hpa | hsin
    · exact hpa
    · exfalso
      have h1sub : 1 - Real.cos (ω a) = 2 * (Real.sin (ω a / 2)) ^ 2 := by
        have hc := Real.cos_two_mul (ω a / 2)
        have hsc := Real.sin_sq_add_cos_sq (ω a / 2)
        rw [show 2 * (ω a / 2) = ω a by ring] at hc
        linarith
      simp only [Int.cast_one, one_mul] at hsin
      rw [hsin] at h1sub
      linarith [hcos a]
  linarith

private lemma one_sub_rot2_norm_sq (θ : ℝ) (v : Fin 2 → ℝ) :
    dotProduct ((1 - rot2 θ) *ᵥ v) ((1 - rot2 θ) *ᵥ v) =
      2 * (1 - Real.cos θ) * dotProduct v v := by
  have hsc := Real.sin_sq_add_cos_sq θ
  simp [dotProduct, Matrix.mulVec, Fin.sum_univ_two, rot2]; nlinarith

private lemma rot2_preserve_dot_self (θ : ℝ) (v : Fin 2 → ℝ) :
    dotProduct (rot2 θ *ᵥ v) (rot2 θ *ᵥ v) = dotProduct v v := by
  have hsc := Real.sin_sq_add_cos_sq θ
  simp [dotProduct, Matrix.mulVec, Fin.sum_univ_two, rot2]; nlinarith

private lemma plane_telescoping_vec (θ : ℝ) (k : Fin 2 → ℝ) (N : ℕ) :
    (1 - rot2 θ) *ᵥ (∑ t ∈ Finset.range N, rot2 ((t : ℝ) * θ) *ᵥ k) =
      k - rot2 ((N : ℝ) * θ) *ᵥ k := by
  induction N with
  | zero => simp [rot2_zero]
  | succ n ih =>
      rw [Finset.sum_range_succ, Matrix.mulVec_add, ih]
      have hstep : (1 - rot2 θ) *ᵥ (rot2 ((n : ℝ) * θ) *ᵥ k) =
          rot2 ((n : ℝ) * θ) *ᵥ k - rot2 (((n + 1 : ℕ) : ℝ) * θ) *ᵥ k := by
        rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_mulVec, ← rot2_add]
        congr 2; congr 1; push_cast; ring
      rw [hstep]; abel

private lemma plane_partial_sum_sq_bound {θ : ℝ} (hcos : Real.cos θ < 1)
    (q k : Fin 2 → ℝ) (N : ℕ) :
    (∑ t ∈ Finset.range N, planeRoPEScore θ q k t) ^ 2 ≤
      (2 / (1 - Real.cos θ)) * dotProduct q q * dotProduct k k := by
  set S : Fin 2 → ℝ := ∑ t ∈ Finset.range N, rot2 ((t : ℝ) * θ) *ᵥ k
  have hsum_eq : ∑ t ∈ Finset.range N, planeRoPEScore θ q k t = dotProduct q S := by
    dsimp only [S]; unfold planeRoPEScore
    have hlin : ∀ (s : Finset ℕ) (f : ℕ → Fin 2 → ℝ),
        dotProduct q (∑ t ∈ s, f t) = ∑ t ∈ s, dotProduct q (f t) := by
      intro s f; classical
      induction s using Finset.induction_on with
      | empty => simp
      | @insert a s ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, dotProduct_add, ih]
    rw [hlin]
    exact Finset.sum_congr rfl fun t _ => by simp
  have hcs : (dotProduct q S) ^ 2 ≤ dotProduct q q * dotProduct S S := by
    simp only [dotProduct, Fin.sum_univ_two]; nlinarith [sq_nonneg (q 0 * S 1 - q 1 * S 0)]
  have hdiff_sq : dotProduct (k - rot2 ((N : ℝ) * θ) *ᵥ k) (k - rot2 ((N : ℝ) * θ) *ᵥ k) ≤
      4 * dotProduct k k := by
    have hnorm := rot2_preserve_dot_self ((N : ℝ) * θ) k
    have h2 : ∀ (u v : Fin 2 → ℝ), dotProduct (u - v) (u - v) ≤ 2 * (dotProduct u u + dotProduct v v) := by
      intro u v; simp only [dotProduct, Fin.sum_univ_two, Pi.sub_apply]
      nlinarith [sq_nonneg (u 0 + v 0), sq_nonneg (u 1 + v 1)]
    linarith [h2 k (rot2 ((N : ℝ) * θ) *ᵥ k)]
  have htele : 2 * (1 - Real.cos θ) * dotProduct S S ≤ 4 * dotProduct k k := by
    rw [← one_sub_rot2_norm_sq θ S, plane_telescoping_vec θ k N]; exact hdiff_sq
  have hS_le : dotProduct S S ≤ (2 / (1 - Real.cos θ)) * dotProduct k k := by
    rw [div_mul_eq_mul_div, le_div_iff₀ (sub_pos.mpr hcos)]; linarith
  have hqq : 0 ≤ dotProduct q q := by
    simp only [dotProduct, Fin.sum_univ_two]
    nlinarith [sq_nonneg (q 0), sq_nonneg (q 1)]
  rw [hsum_eq]
  calc (dotProduct q S) ^ 2 ≤ dotProduct q q * dotProduct S S := hcs
    _ ≤ dotProduct q q * ((2 / (1 - Real.cos θ)) * dotProduct k k) := mul_le_mul_of_nonneg_left hS_le hqq
    _ = (2 / (1 - Real.cos θ)) * dotProduct q q * dotProduct k k := by ring

/-- **General Arbitrary-`m`, Arbitrary-`(q, k)` Pure Coupled RoPE Sink Impossibility:**
with `∀ a, cos (ω a) < 1` (no `ω = 0` subspace), constancy across all `Δ : ℕ` forces `s = 0`. -/
theorem coupled_rope_all_offsets_const_zero {m : ℕ} {ω : Fin m → ℝ}
    (hcos : ∀ a : Fin m, Real.cos (ω a) < 1) (q k : Fin m × Fin 2 → ℝ) {s : ℝ}
    (hconst : ∀ Δ : ℕ, multiPlaneRoPEScore ω q k Δ = s) : s = 0 := by
  let C : ℝ := ∑ a : Fin m, Real.sqrt ((2 / (1 - Real.cos (ω a))) *
    dotProduct (fun r => q (a, r)) (fun r => q (a, r)) *
    dotProduct (fun r => k (a, r)) (fun r => k (a, r)))
  have hbound : ∀ N : ℕ, (N : ℝ) * |s| ≤ C := by
    intro N
    have hsum_const : ∑ t ∈ Finset.range N, multiPlaneRoPEScore ω q k t = (N : ℝ) * s := by
      calc ∑ t ∈ Finset.range N, multiPlaneRoPEScore ω q k t
          = ∑ _t ∈ Finset.range N, s := Finset.sum_congr rfl fun t _ => hconst t
        _ = (N : ℝ) * s := by rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    rw [show (N : ℝ) * |s| = |∑ t ∈ Finset.range N, multiPlaneRoPEScore ω q k t| by
      rw [hsum_const, abs_mul, abs_of_nonneg (Nat.cast_nonneg (α := ℝ) N)]]
    have hswap : ∑ t ∈ Finset.range N, multiPlaneRoPEScore ω q k t =
        ∑ a : Fin m, ∑ t ∈ Finset.range N,
          planeRoPEScore (ω a) (fun r => q (a, r)) (fun r => k (a, r)) t := by
      simp_rw [multiPlaneRoPEScore_eq_sum]; exact Finset.sum_comm
    rw [hswap]
    refine le_trans (Finset.abs_sum_le_sum_abs _ _) (Finset.sum_le_sum fun a _ => ?_)
    have hle := Real.sqrt_le_sqrt
      (plane_partial_sum_sq_bound (hcos a) (fun r => q (a, r)) (fun r => k (a, r)) N)
    rwa [Real.sqrt_sq_eq_abs] at hle
  by_contra hs
  obtain ⟨N, hN⟩ := exists_nat_gt (C / |s|)
  linarith [hbound N, (div_lt_iff₀ (abs_pos.mpr hs)).mp hN]

end PureCoupledRoPEObstruction

/-! ## Section 3: Explicit Finite Witness (`θ = π / 2`) -/

section ExplicitFiniteWitness

/-- Concrete unit query/key basis vector `e₀ = ![1, 0]` in `ℝ²`. -/
def unitE0 : Fin 2 → ℝ := ![1, 0]

theorem pure_coupled_rope_witness_eval_zero :
    planeRoPEScore (Real.pi / 2) unitE0 unitE0 0 = 1 := by
  unfold planeRoPEScore unitE0; simp [dotProduct, Matrix.mulVec, Fin.sum_univ_two, rot2]

theorem pure_coupled_rope_witness_eval_one :
    planeRoPEScore (Real.pi / 2) unitE0 unitE0 1 = 0 := by
  unfold planeRoPEScore unitE0
  simp [dotProduct, Matrix.mulVec, Fin.sum_univ_two, rot2, Real.cos_pi_div_two]

theorem pure_coupled_rope_witness_eval_two :
    planeRoPEScore (Real.pi / 2) unitE0 unitE0 2 = -1 := by
  unfold planeRoPEScore unitE0
  have hpi : (2 : ℝ) * (Real.pi / 2) = Real.pi := by ring
  simp [dotProduct, Matrix.mulVec, Fin.sum_univ_two, rot2, hpi, Real.cos_pi]

theorem pure_coupled_rope_witness_no_nonzero_sink :
    ¬ ∃ (s : ℝ), s ≠ 0 ∧
      planeRoPEScore (Real.pi / 2) unitE0 unitE0 0 = s ∧
      planeRoPEScore (Real.pi / 2) unitE0 unitE0 1 = s ∧
      planeRoPEScore (Real.pi / 2) unitE0 unitE0 2 = s := by
  rintro ⟨s, hs, h0, h1, h2⟩
  exact hs (rot2_const_three_point_zero (by rw [Real.cos_pi_div_two]; norm_num) unitE0 unitE0 h0 h1 h2)

end ExplicitFiniteWitness

end SequenceOptim.Attention.RoPEMLASinkCompressionBridge
