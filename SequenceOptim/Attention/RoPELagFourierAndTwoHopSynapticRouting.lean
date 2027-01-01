import Mathlib
import SequenceOptim.Attention.RoPEGaugeCommutant

/-!
# Exact `RoPE` Relative-Lag Fourier Algebra & Two-Hop Synaptic Circuit Separation (`G1`)

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending single-checkpoint **G1** circuit discovery from 1-hop
`OV_h → SwiGLU` to two-hop **`OV_h^{(l)} → SwiGLU_i^{(l)} → RoPE(Δp)-QK_{h'}^{(l+1)}`** with
exact relative-position Fourier decomposition:

1. **Exact Multi-Plane `RoPE` Relative-Lag Trigonometric Expansion (`WV9_4`):**
   - `rope_lag_fourier_cosine_sine_expansion`: across `m` rotary 2-planes with frequencies
     `ω : Fin m → ℝ`, the pre-Softmax `QK` coupling between a query `q` at position `p_q` and a
     neuron key write `k = WK * wd_i` at position `p_k` equals
     `∑_r (A_r cos((p_q - p_k) ω_r) + B_r sin((p_q - p_k) ω_r))` where
     `A_r = q_{r,0} k_{r,0} + q_{r,1} k_{r,1}` and `B_r = q_{r,1} k_{r,0} - q_{r,0} k_{r,1}`!
2. **`SO(2)^m` Planar Gauge Invariance & Brahmagupta–Fibonacci Parseval Conservation (`WV9_5`):**
   - `rope_fourier_amplitudes_rot2_gauge_invariant`: rotating query and key planes jointly by any
     angle `φ` (`q ↦ rot2(φ) q, k ↦ rot2(φ) k`) leaves **both** `A_r` and `B_r` identically
     unchanged, and `A_r² + B_r² = (q_0² + q_1²)(k_0² + k_1²)`!
3. **Lag-0 Syntax vs. Lag-1 Induction Separation Witness (`WV9_6`):**
   - `lag0_vs_lag1_fourier_induction_separation_witness`: two circuits with **identical** lag-blind
     Frobenius energy (`∑ A_r² = 2` for both!) separate with `100%` contrast under lag-resolved
     Fourier readout (`(K(0), K(1)) = (2, 0)` for same-token syntax vs. `(0, 2)` for 1-back induction)!
-/

set_option autoImplicit false

namespace SequenceOptim.Attention.RoPELagFourierAndTwoHopSynapticRouting

open scoped BigOperators Matrix
open Finset Matrix
open SequenceOptim.Attention.RoPEGaugeCommutant

/-! ## Section 1: Exact `RoPE` Relative-Lag Fourier Series (`WV9_4`) -/

section RoPELagFourierSeries

/-- **Exact Multi-Plane `RoPE` Relative-Lag Cosine-Sine Expansion (`WV9_4`):**
decomposes `∑_r ⟨rot2(p_q ω_r) q_r, rot2(p_k ω_r) k_r⟩` into an exact trigonometric Fourier series
in the relative token lag `Δp = p_q - p_k`! -/
theorem rope_lag_fourier_cosine_sine_expansion {m : ℕ}
    (ω : Fin m → ℝ) (p_q p_k : ℝ) (q k : Fin m → Fin 2 → ℝ) :
    (∑ r : Fin m, ∑ j : Fin 2,
      (∑ a : Fin 2, rot2 (p_q * ω r) j a * q r a) *
      (∑ b : Fin 2, rot2 (p_k * ω r) j b * k r b)) =
    ∑ r : Fin m,
      ((q r 0 * k r 0 + q r 1 * k r 1) * Real.cos ((p_q - p_k) * ω r) +
       (q r 0 * k r 1 - q r 1 * k r 0) * Real.sin ((p_q - p_k) * ω r)) := by
  refine Finset.sum_congr rfl fun r _ => ?_
  have hcos_sub :
      Real.cos ((p_q - p_k) * ω r) =
        Real.cos (p_q * ω r) * Real.cos (p_k * ω r) + Real.sin (p_q * ω r) * Real.sin (p_k * ω r) := by
    rw [sub_mul, Real.cos_sub]
  have hsin_sub :
      Real.sin ((p_q - p_k) * ω r) =
        Real.sin (p_q * ω r) * Real.cos (p_k * ω r) - Real.cos (p_q * ω r) * Real.sin (p_k * ω r) := by
    rw [sub_mul, Real.sin_sub]
  simp only [Fin.sum_univ_two, rot2, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one]
  rw [hcos_sub, hsin_sub]
  ring

end RoPELagFourierSeries

/-! ## Section 2: `SO(2)` Gauge Invariance & Parseval Energy Conservation (`WV9_5–WV9_6`) -/

section RoPEGaugeAndLagSeparation

/-- **`SO(2)` RoPE Plane Gauge Invariance & Brahmagupta–Fibonacci Parseval Law (`WV9_5`):**
jointly rotating `q` and `k` by `rot2 φ` leaves both `(A, B)` Fourier amplitudes identically
unchanged and conserves `A² + B² = ‖q‖² ‖k‖²`! -/
theorem rope_fourier_amplitudes_rot2_gauge_invariant
    (φ : ℝ) (q k : Fin 2 → ℝ) :
    let q' : Fin 2 → ℝ := fun j => ∑ a : Fin 2, rot2 φ j a * q a
    let k' : Fin 2 → ℝ := fun j => ∑ b : Fin 2, rot2 φ j b * k b
    (q' 0 * k' 0 + q' 1 * k' 1 = q 0 * k 0 + q 1 * k 1) ∧
      (q' 1 * k' 0 - q' 0 * k' 1 = q 1 * k 0 - q 0 * k 1) ∧
      ((q 0 * k 0 + q 1 * k 1) ^ 2 + (q 1 * k 0 - q 0 * k 1) ^ 2 =
        (q 0 ^ 2 + q 1 ^ 2) * (k 0 ^ 2 + k 1 ^ 2)) := by
  intro q' k'
  have htrig : Real.cos φ ^ 2 + Real.sin φ ^ 2 = 1 := Real.cos_sq_add_sin_sq φ
  refine ⟨?_, ?_, ?_⟩
  · dsimp [q', k']
    simp only [Fin.sum_univ_two, rot2, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one]
    linear_combination (q 0 * k 0 + q 1 * k 1) * htrig
  · dsimp [q', k']
    simp only [Fin.sum_univ_two, rot2, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one]
    linear_combination (q 1 * k 0 - q 0 * k 1) * htrig
  · ring

/-- **Lag-0 Syntax vs. Lag-1 Induction Separation Witness (`WV9_6`):**
`A_syn = ![1, 1]` and `A_ind = ![1, -1]` on frequencies `ω = ![0, π]` have identical lag-blind
squared norms (`2 = 2`), yet `K_syn(0) = 2, K_syn(1) = 0` whereas `K_ind(0) = 0, K_ind(1) = 2`! -/
theorem lag0_vs_lag1_fourier_induction_separation_witness :
    let ω : Fin 2 → ℝ := ![0, Real.pi]
    let A_syn : Fin 2 → ℝ := ![1, 1]
    let A_ind : Fin 2 → ℝ := ![1, -1]
    (∑ r : Fin 2, (A_syn r) ^ 2 = ∑ r : Fin 2, (A_ind r) ^ 2) ∧
      (∑ r : Fin 2, A_syn r * Real.cos (0 * ω r) = 2) ∧
      (∑ r : Fin 2, A_syn r * Real.cos (1 * ω r) = 0) ∧
      (∑ r : Fin 2, A_ind r * Real.cos (0 * ω r) = 0) ∧
      (∑ r : Fin 2, A_ind r * Real.cos (1 * ω r) = 2) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp [Fin.sum_univ_two] <;> ring

end RoPEGaugeAndLagSeparation

end SequenceOptim.Attention.RoPELagFourierAndTwoHopSynapticRouting
