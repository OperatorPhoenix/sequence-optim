import Mathlib
import SequenceOptim.Attention.RoPEGaugeCommutant
import SequenceOptim.Attention.RoPELagFourierAndTwoHopSynapticRouting

/-!
# `RoPE` Context-Extension (`YaRN` / `Llama-3.1` vs. `PI`) Distortion Law & Signed Two-Hop `G1`

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) extending Wave 9's `RoPE` lag-Fourier series (`WV9_4–WV9_6`) to
**zero-prompt context-extension analysis** (`8k → 128k` rotary frequency rescaling) and **signed
two-hop lag-contrast `G1` biclustering**:

1. **Sharp Zero-Prompt `RoPE` Frequency-Warp Logit Distortion Bound (`WV10_4`):**
   - `rope_frequency_warp_lag_logit_distortion_bound`: combines `WV9_4` (`rope_lag_fourier_cosine_sine_expansion`),
     Brahmagupta–Fibonacci `A² + B² = ‖q‖² ‖k‖²`, and exact trigonometric chord geometry
     `(cos α - cos β)² + (sin α - sin β)² = 4 sin²((α - β)/2)` (`≤ min(2, |α - β|)²` with unit
     constant `1`!) to bound attention `QK` logit drift under ANY frequency warp `ω ↦ ω̃` at lag
     `Δp = p_q - p_k`:
     `|K_{ω̃}(Δp) - K_ω(Δp)| ≤ ∑_r ‖q_r‖₂ ‖k_r‖₂ · min(2, |Δp| · |ω̃_r - ω_r|)`.
2. **Why `YaRN` / `Llama-3.1` Piecewise Ramp Strictly Beats Uniform `PI` (`WV10_5`):**
   - `yarn_high_freq_planes_exact_lag_invariance` & `pi_destroys_lag1_induction_plane_witness`:
     piecewise frequency scaling that preserves high-frequency rotary planes (`ω̃_r = ω_r` on
     `S_high`) achieves **identically `0` local induction logit distortion** at every lag `Δp`,
     whereas uniform Position Interpolation (`ω_pi = ω / 2` on `ω₀ = π`) collapses a `Δp = 1`
     induction plane from `+1` down to **`0`** (`100%` induction signal loss)!
3. **Signed Two-Hop Lag-Contrast `G1` Biclustering (`WV10_6`):**
   - `signed_two_hop_lag_contrast_biclustering_exact`: proves that on block-routed syntax (`Δp = 0`)
     vs. induction (`Δp = 1`) subcircuits, `T_diff(h, h') = ∑_i S_up(h, i) (|K_1(i, h')| - |K_0(i, h')|)`
     is strictly negative on `H_syn × H'_syn`, strictly positive on `H_ind × H'_ind`, and `0` on
     cross-blocks!
-/

set_option autoImplicit false

namespace SequenceOptim.Attention.RoPEContextScalingDistortionAndSpectralG1

open scoped BigOperators
open Finset
open SequenceOptim.Attention.RoPEGaugeCommutant
open SequenceOptim.Attention.RoPELagFourierAndTwoHopSynapticRouting

/-! ## Section 1: Exact `RoPE` Frequency-Warp Chord Distortion Bound (`WV10_4`) -/

section RoPEFrequencyWarpDistortion

/-- Exact trigonometric chord identity `(cos α - cos β)² + (sin α - sin β)² = (2 * sin((α - β)/2))²`. -/
private theorem cos_sub_sq_add_sin_sub_sq (α β : ℝ) :
    (Real.cos α - Real.cos β) ^ 2 + (Real.sin α - Real.sin β) ^ 2 =
      (2 * Real.sin ((α - β) / 2)) ^ 2 := by
  let θ : ℝ := (α - β) / 2
  have hαβ : α - β = 2 * θ := by dsimp [θ]; ring
  have h1 := Real.cos_sq_add_sin_sq α
  have h2 := Real.cos_sq_add_sin_sq β
  have h3 := Real.cos_sub α β
  have h4 := Real.cos_two_mul θ
  have h5 := Real.cos_sq_add_sin_sq θ
  rw [hαβ] at h3
  have hexp_lhs :
      (Real.cos α - Real.cos β) ^ 2 + (Real.sin α - Real.sin β) ^ 2 =
        (Real.cos α ^ 2 + Real.sin α ^ 2) + (Real.cos β ^ 2 + Real.sin β ^ 2) -
          2 * (Real.cos α * Real.cos β + Real.sin α * Real.sin β) := by ring
  have hexp_rhs : (2 * Real.sin θ) ^ 2 = 4 * Real.sin θ ^ 2 := by ring
  change (Real.cos α - Real.cos β) ^ 2 + (Real.sin α - Real.sin β) ^ 2 = (2 * Real.sin θ) ^ 2
  linarith

/-- Single-plane sharp chord bound `|A Δc + B Δs| ≤ √((q₀² + q₁²)(k₀² + k₁²)) * min 2 |α - β|`. -/
private theorem plane_fourier_chord_bound
    (q₀ q₁ k₀ k₁ α β : ℝ) :
    let A := q₀ * k₀ + q₁ * k₁
    let B := q₀ * k₁ - q₁ * k₀
    |A * (Real.cos α - Real.cos β) + B * (Real.sin α - Real.sin β)| ≤
      Real.sqrt ((q₀ ^ 2 + q₁ ^ 2) * (k₀ ^ 2 + k₁ ^ 2)) * min 2 |α - β| := by
  intro A B
  let Δc : ℝ := Real.cos α - Real.cos β
  let Δs : ℝ := Real.sin α - Real.sin β
  let R_qk : ℝ := (q₀ ^ 2 + q₁ ^ 2) * (k₀ ^ 2 + k₁ ^ 2)
  let M : ℝ := min 2 |α - β|
  have hR_nn : 0 ≤ R_qk := mul_nonneg (by positivity) (by positivity)
  have hM_nn : 0 ≤ M := le_min (by norm_num) (abs_nonneg _)
  have hchord_le : 2 * |Real.sin ((α - β) / 2)| ≤ M := by
    refine le_min ?_ ?_
    · have hs1 := Real.abs_sin_le_one ((α - β) / 2)
      linarith
    · have hsa : |Real.sin ((α - β) / 2)| ≤ |(α - β) / 2| := Real.abs_sin_le_abs
      have habs_div : |(α - β) / 2| = |α - β| / 2 := by
        rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      rw [habs_div] at hsa
      linarith
  have hchord_sq : Δc ^ 2 + Δs ^ 2 ≤ M ^ 2 := by
    have htrig := cos_sub_sq_add_sin_sub_sq α β
    have habs_sin : (2 * Real.sin ((α - β) / 2)) ^ 2 = (2 * |Real.sin ((α - β) / 2)|) ^ 2 := by
      rw [mul_pow, mul_pow, sq_abs]
    calc Δc ^ 2 + Δs ^ 2
        = (2 * |Real.sin ((α - β) / 2)|) ^ 2 := by dsimp [Δc, Δs]; rw [htrig, habs_sin]
      _ ≤ M ^ 2 := pow_le_pow_left₀ (by positivity) hchord_le 2
  have hbf :
      (A * Δc + B * Δs) ^ 2 ≤ R_qk * (Δc ^ 2 + Δs ^ 2) := by
    have hid :
        R_qk * (Δc ^ 2 + Δs ^ 2) - (A * Δc + B * Δs) ^ 2 = (A * Δs - B * Δc) ^ 2 := by
      dsimp [R_qk, A, B]
      ring
    have hnn : 0 ≤ (A * Δs - B * Δc) ^ 2 := sq_nonneg _
    linarith
  have hsq_final : (A * Δc + B * Δs) ^ 2 ≤ R_qk * M ^ 2 :=
    hbf.trans (mul_le_mul_of_nonneg_left hchord_sq hR_nn)
  have hsqrt := Real.sqrt_le_sqrt hsq_final
  rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul hR_nn, Real.sqrt_sq hM_nn] at hsqrt
  exact hsqrt

/-- **Sharp Zero-Prompt `RoPE` Frequency-Warp Logit Distortion Bound (`WV10_4`):**
bounds attention `QK` logit drift under ANY frequency warp `ω ↦ ω_tilde` at lag `Δp = p_q - p_k`! -/
theorem rope_frequency_warp_lag_logit_distortion_bound {m : ℕ}
    (ω ω_tilde : Fin m → ℝ) (p_q p_k : ℝ) (q k : Fin m → Fin 2 → ℝ) :
    |(∑ r : Fin m, ∑ j : Fin 2,
        (∑ a : Fin 2, rot2 (p_q * ω_tilde r) j a * q r a) *
        (∑ b : Fin 2, rot2 (p_k * ω_tilde r) j b * k r b)) -
      (∑ r : Fin m, ∑ j : Fin 2,
        (∑ a : Fin 2, rot2 (p_q * ω r) j a * q r a) *
        (∑ b : Fin 2, rot2 (p_k * ω r) j b * k r b))| ≤
      ∑ r : Fin m,
        Real.sqrt ((q r 0 ^ 2 + q r 1 ^ 2) * (k r 0 ^ 2 + k r 1 ^ 2)) *
          min 2 (|p_q - p_k| * |ω_tilde r - ω r|) := by
  rw [rope_lag_fourier_cosine_sine_expansion ω_tilde p_q p_k q k,
    rope_lag_fourier_cosine_sine_expansion ω p_q p_k q k,
    ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  refine Finset.sum_le_sum fun r _ => ?_
  have hrew :
      ((q r 0 * k r 0 + q r 1 * k r 1) * Real.cos ((p_q - p_k) * ω_tilde r) +
        (q r 0 * k r 1 - q r 1 * k r 0) * Real.sin ((p_q - p_k) * ω_tilde r)) -
      ((q r 0 * k r 0 + q r 1 * k r 1) * Real.cos ((p_q - p_k) * ω r) +
        (q r 0 * k r 1 - q r 1 * k r 0) * Real.sin ((p_q - p_k) * ω r)) =
      (q r 0 * k r 0 + q r 1 * k r 1) *
        (Real.cos ((p_q - p_k) * ω_tilde r) - Real.cos ((p_q - p_k) * ω r)) +
      (q r 0 * k r 1 - q r 1 * k r 0) *
        (Real.sin ((p_q - p_k) * ω_tilde r) - Real.sin ((p_q - p_k) * ω r)) := by ring
  rw [hrew]
  have hp := plane_fourier_chord_bound (q r 0) (q r 1) (k r 0) (k r 1)
    ((p_q - p_k) * ω_tilde r) ((p_q - p_k) * ω r)
  have hdiff_abs : |(p_q - p_k) * ω_tilde r - (p_q - p_k) * ω r| =
      |p_q - p_k| * |ω_tilde r - ω r| := by
    rw [← mul_sub, abs_mul]
  rwa [hdiff_abs] at hp

end RoPEFrequencyWarpDistortion

/-! ## Section 2: `YaRN` / `Llama-3.1` Ramp vs. Uniform `PI` & Signed `G1` Biclustering (`WV10_5–6`) -/

section YaRNVsPIAndSignedG1

/-- **`YaRN` / `Llama-3.1` High-Frequency Invariance Law:**
if `ω_yarn r = ω r` on every active high-frequency plane `r ∈ S_high` (and `q r = 0` outside
`S_high`), then `RoPE` `QK` logits are **identically unchanged (`= 0` distortion)** at every lag! -/
theorem yarn_high_freq_planes_exact_lag_invariance {m : ℕ}
    (S_high : Finset (Fin m)) (ω ω_yarn : Fin m → ℝ)
    (hyarn : ∀ r ∈ S_high, ω_yarn r = ω r)
    (p_q p_k : ℝ) (q k : Fin m → Fin 2 → ℝ)
    (hq_supp : ∀ r ∉ S_high, q r = 0) :
    (∑ r : Fin m, ∑ j : Fin 2,
      (∑ a : Fin 2, rot2 (p_q * ω_yarn r) j a * q r a) *
      (∑ b : Fin 2, rot2 (p_k * ω_yarn r) j b * k r b)) =
    ∑ r : Fin m, ∑ j : Fin 2,
      (∑ a : Fin 2, rot2 (p_q * ω r) j a * q r a) *
      (∑ b : Fin 2, rot2 (p_k * ω r) j b * k r b) := by
  refine Finset.sum_congr rfl fun r _ => ?_
  by_cases hr : r ∈ S_high
  · rw [hyarn r hr]
  · rw [hq_supp r hr]
    simp

/-- **Position Interpolation (`PI`) Lag-1 Induction Destruction Witness (`WV10_5`):**
at `ω₀ = π`, `Δp = 1` (`p_q = 1, p_k = 0`), `q = ![1, 0], k = ![-1, 0]` achieves aligned induction
score `+1`, whereas `2×` uniform Position Interpolation `ω_pi = π / 2` collapses the `Δp = 1`
induction score to **`0`**! -/
theorem pi_destroys_lag1_induction_plane_witness :
    let ω₀ : ℝ := Real.pi
    let ω_pi : ℝ := Real.pi / 2
    let q : Fin 2 → ℝ := ![1, 0]
    let k : Fin 2 → ℝ := ![-1, 0]
    (∑ j : Fin 2, (∑ a : Fin 2, rot2 (1 * ω₀) j a * q a) * (∑ b : Fin 2, rot2 (0 * ω₀) j b * k b) = 1) ∧
      (∑ j : Fin 2, (∑ a : Fin 2, rot2 (1 * ω_pi) j a * q a) * (∑ b : Fin 2, rot2 (0 * ω_pi) j b * k b) = 0) := by
  intro ω₀ ω_pi q k
  dsimp [ω₀, ω_pi, q, k]
  refine ⟨?_, ?_⟩ <;>
    simp [Fin.sum_univ_two, rot2, Matrix.of_apply, Matrix.cons_val_zero, Matrix.cons_val_one]

/-- **Signed Two-Hop Lag-Contrast `G1` Biclustering (`WV10_6`):**
separates `H_syn × H'_syn` (`< 0`), `H_ind × H'_ind` (`> 0`), and cross-blocks (`= 0`) via
`T_diff(h, h') = ∑_i S_up(h, i) * (|K1(i, h')| - |K0(i, h')|)`! -/
theorem signed_two_hop_lag_contrast_biclustering_exact
    {H N : ℕ}
    (H_syn H_ind H'_syn H'_ind : Finset (Fin H))
    (N_syn N_ind : Finset (Fin N))
    (_hN_disj : Disjoint N_syn N_ind)
    (S_up : Fin H → Fin N → ℝ)
    (K0 K1 : Fin N → Fin H → ℝ)
    (hS_nn : ∀ h i, 0 ≤ S_up h i)
    (hS_syn_supp : ∀ h ∈ H_syn, ∀ i ∉ N_syn, S_up h i = 0)
    (hS_ind_supp : ∀ h ∈ H_ind, ∀ i ∉ N_ind, S_up h i = 0)
    (hK_syn_cross : ∀ i ∈ N_syn, ∀ h' ∈ H'_ind, K0 i h' = 0 ∧ K1 i h' = 0)
    (hK_ind_cross : ∀ i ∈ N_ind, ∀ h' ∈ H'_syn, K0 i h' = 0 ∧ K1 i h' = 0)
    (hK_syn_dom : ∀ h ∈ H_syn, ∀ h' ∈ H'_syn, ∃ i ∈ N_syn, 0 < S_up h i ∧ |K1 i h'| < |K0 i h'|)
    (hK_syn_le : ∀ i ∈ N_syn, ∀ h' ∈ H'_syn, |K1 i h'| ≤ |K0 i h'|)
    (hK_ind_dom : ∀ h ∈ H_ind, ∀ h' ∈ H'_ind, ∃ i ∈ N_ind, 0 < S_up h i ∧ |K0 i h'| < |K1 i h'|)
    (hK_ind_le : ∀ i ∈ N_ind, ∀ h' ∈ H'_ind, |K0 i h'| ≤ |K1 i h'|) :
    let T_diff : Fin H → Fin H → ℝ := fun h h' => ∑ i : Fin N, S_up h i * (|K1 i h'| - |K0 i h'|)
    (∀ h ∈ H_syn, ∀ h' ∈ H'_syn, T_diff h h' < 0) ∧
      (∀ h ∈ H_ind, ∀ h' ∈ H'_ind, 0 < T_diff h h') ∧
      (∀ h ∈ H_syn, ∀ h' ∈ H'_ind, T_diff h h' = 0) ∧
      (∀ h ∈ H_ind, ∀ h' ∈ H'_syn, T_diff h h' = 0) := by
  intro T_diff
  have hrestrict_syn : ∀ h ∈ H_syn, ∀ h' : Fin H,
      T_diff h h' = ∑ i ∈ N_syn, S_up h i * (|K1 i h'| - |K0 i h'|) := by
    intro h hh h'
    dsimp [T_diff]
    symm
    refine Finset.sum_subset (Finset.subset_univ N_syn) fun i _ hi => ?_
    rw [hS_syn_supp h hh i hi, zero_mul]
  have hrestrict_ind : ∀ h ∈ H_ind, ∀ h' : Fin H,
      T_diff h h' = ∑ i ∈ N_ind, S_up h i * (|K1 i h'| - |K0 i h'|) := by
    intro h hh h'
    dsimp [T_diff]
    symm
    refine Finset.sum_subset (Finset.subset_univ N_ind) fun i _ hi => ?_
    rw [hS_ind_supp h hh i hi, zero_mul]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro h hh h' hh'
    rw [hrestrict_syn h hh h']
    rcases hK_syn_dom h hh h' hh' with ⟨i₀, hi₀, hS₀, hlt₀⟩
    have hsplit := Finset.add_sum_erase N_syn (fun i => S_up h i * (|K1 i h'| - |K0 i h'|)) hi₀
    rw [← hsplit]
    have hterm_neg : S_up h i₀ * (|K1 i₀ h'| - |K0 i₀ h'|) < 0 :=
      mul_neg_of_pos_of_neg hS₀ (by linarith)
    have hrest_np : ∑ i ∈ N_syn.erase i₀, S_up h i * (|K1 i h'| - |K0 i h'|) ≤ 0 := by
      refine Finset.sum_nonpos fun i hi => ?_
      have hi_in : i ∈ N_syn := Finset.mem_of_mem_erase hi
      exact mul_nonpos_of_nonneg_of_nonpos (hS_nn h i) (by linarith [hK_syn_le i hi_in h' hh'])
    linarith
  · intro h hh h' hh'
    rw [hrestrict_ind h hh h']
    rcases hK_ind_dom h hh h' hh' with ⟨i₀, hi₀, hS₀, hlt₀⟩
    have hsplit_ind := Finset.add_sum_erase N_ind (fun i => S_up h i * (|K1 i h'| - |K0 i h'|)) hi₀
    rw [← hsplit_ind]
    have hterm_pos : 0 < S_up h i₀ * (|K1 i₀ h'| - |K0 i₀ h'|) :=
      mul_pos hS₀ (by linarith)
    have hrest_nn : 0 ≤ ∑ i ∈ N_ind.erase i₀, S_up h i * (|K1 i h'| - |K0 i h'|) := by
      refine Finset.sum_nonneg fun i hi => ?_
      have hi_in : i ∈ N_ind := Finset.mem_of_mem_erase hi
      exact mul_nonneg (hS_nn h i) (by linarith [hK_ind_le i hi_in h' hh'])
    linarith
  · intro h hh h' hh'
    rw [hrestrict_syn h hh h']
    refine Finset.sum_eq_zero fun i hi => ?_
    rcases hK_syn_cross i hi h' hh' with ⟨h0, h1⟩
    simp [h0, h1]
  · intro h hh h' hh'
    rw [hrestrict_ind h hh h']
    refine Finset.sum_eq_zero fun i hi => ?_
    rcases hK_ind_cross i hi h' hh' with ⟨h0, h1⟩
    simp [h0, h1]

end YaRNVsPIAndSignedG1

end SequenceOptim.Attention.RoPEContextScalingDistortionAndSpectralG1
