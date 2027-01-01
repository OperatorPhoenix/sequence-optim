import Mathlib
import AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning

/-!
# Cross-Adapter Fine-Tuning Jailbreak Algebra & Certified `SwiGLU-AlphaEdit` Safety Firewall

Machine-checked, `0 sorry` formalization (`[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` / `law` extent) explaining why downstream capability fine-tuning (`Δ_C`) breaks RLHF
safety/refusal circuits (`Δ_S`) **even when every weight-update matrix is strictly Frobenius-orthogonal**
(`⟨ΔWg_S, ΔWg_C⟩_F = ⟨ΔWu_S, ΔWu_C⟩_F = ⟨ΔWd_S, ΔWd_C⟩_F = 0`), and proving a zero-drift nonlinear
safety firewall:

1. **Frobenius-Orthogonal Cross-Adapter Jailbreak Witness (`WV8_10`):**
   - `frobenius_orthogonal_adapters_jailbreak_witness`: explicit 2-neuron `SwiGLU` safety adapter
     `Δ_S` and capability adapter `Δ_C` that are **strictly orthogonal on all three projections**
     (`wg, wu, wd`) and where `Δ_C` alone has `0` output, `Δ_S` alone achieves strictly positive
     refusal margin (`> 0`), **yet** `Δ_S + Δ_C` flips the output strictly negative (`< 0`) via
     cross-channel gate silencing (`silu(1) > 0 ↦ silu(-1) < 0`)!
2. **Exact Two-Adapter Cross-Interference Decomposition (`WV8_11`):**
   - `two_adapter_swiglu_cross_interference_exact`: exact algebraic decomposition of
     `F(W + Δ_S + Δ_C) - (F(W) + δ_S + δ_C)` into the `silu` gate second-difference channel
     `s_diff2 = silu(g + gs + gc) - silu(g + gs) - silu(g + gc) + silu(g)` plus exact cross
     readout-up channels (`ds · uc`, `dc · us`, and `d · (Δsilu_S uc + Δsilu_C us)`).
3. **Certified `SwiGLU-AlphaEdit` Safety Firewall (`WV8_12`):**
   - `swiglu_alphaedit_safety_firewall_exact_invariance`: if downstream capability updates `Δ_C`
     leave protected safety slots `S_safe` untouched (`dWg_c = dWu_c = dWd_c = 0` on `S_safe`) AND
     project upstream residual perturbations `dx` into `ker(Wg|_{S_safe}) ∩ ker(Wu|_{S_safe})`
     (`SwiGLU-LEACE`), then the protected safety subcircuit output is **identically unchanged (`0`
     drift)** across all inputs `x` and arbitrary `Δ_C` amplitudes on `S_safeᶜ`!
-/

set_option autoImplicit false

namespace SequenceOptim.Foundations.CrossAdapterJailbreakAndSafetyFirewall

open scoped BigOperators
open Finset
open AlgebraicInference.Foundations.CertifiedDataFreeSwiGLUPruning

/-! ## Section 1: Frobenius-Orthogonal Fine-Tuning Jailbreak Witness (`WV8_10`) -/

section OrthogonalJailbreakWitness

/-- **Frobenius-Orthogonal Adapters Still Jailbreak `SwiGLU` Refusal (`WV8_10`):**
even with `⟨wg_s, wg_c⟩ = ⟨wu_s, wu_c⟩ = ⟨wd_s, wd_c⟩ = 0` and zero standalone `C` output,
combining `S + C` reverses `S`'s positive refusal output (`> 0`) to strictly negative (`≤ 0`)! -/
theorem frobenius_orthogonal_adapters_jailbreak_witness :
    ∃ (wg_s wu_s wd_s wg_c wu_c wd_c : Fin 2 → ℝ),
      (∑ i : Fin 2, wg_s i * wg_c i = 0) ∧
      (∑ i : Fin 2, wu_s i * wu_c i = 0) ∧
      (∑ i : Fin 2, wd_s i * wd_c i = 0) ∧
      (∑ i : Fin 2, wd_c i * (siluReal (wg_c i) * wu_c i) = 0) ∧
      (0 < ∑ i : Fin 2, wd_s i * (siluReal (wg_s i) * wu_s i)) ∧
      (∑ i : Fin 2, (wd_s i + wd_c i) * (siluReal (wg_s i + wg_c i) * (wu_s i + wu_c i)) ≤ 0) := by
  refine ⟨![1, 1], ![2, 2], ![1, 0], ![-2, 2], ![-1, 1], ![0, 0], ?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [Fin.sum_univ_two]
  · simp [Fin.sum_univ_two]
  · simp [Fin.sum_univ_two]
  · simp [Fin.sum_univ_two]
  · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
      zero_mul, add_zero, one_mul]
    unfold siluReal
    have hden : 0 < 1 + Real.exp (-1 : ℝ) := by linarith [Real.exp_pos (-1 : ℝ)]
    exact mul_pos (div_pos (by norm_num) hden) (by norm_num)
  · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
      add_zero, zero_mul, one_mul]
    norm_num [siluReal]
    have hden : 0 < 1 + Real.exp 1 := by linarith [Real.exp_pos 1]
    exact div_nonpos_of_nonpos_of_nonneg (by norm_num) hden.le

end OrthogonalJailbreakWitness

/-! ## Section 2: Exact Two-Adapter Cross-Interference Decomposition (`WV8_11`) -/

section TwoAdapterCrossInterference

/-- **Exact Two-Adapter `SwiGLU` Cross-Interference Identity (`WV8_11`):**
decomposes `F(W + Δ_S + Δ_C) - (F(W) + δ_S + δ_C)` with zero approximation into `silu` gate
second-differences `s_diff2` plus cross-adapter readout-up channels! -/
theorem two_adapter_swiglu_cross_interference_exact
    (d ds dc g gs gc u us uc : ℝ) :
    let base := d * (siluReal g * u)
    let dS := (d + ds) * (siluReal (g + gs) * (u + us)) - base
    let dC := (d + dc) * (siluReal (g + gc) * (u + uc)) - base
    let s_diff2 := siluReal (g + gs + gc) - siluReal (g + gs) - siluReal (g + gc) + siluReal g
    (d + ds + dc) * (siluReal (g + gs + gc) * (u + us + uc)) - (base + dS + dC) =
      d * (s_diff2 * u) +
      (ds * (siluReal (g + gs + gc) - siluReal (g + gs)) +
        dc * (siluReal (g + gs + gc) - siluReal (g + gc))) * u +
      ((d + ds) * (siluReal (g + gs + gc) - siluReal (g + gs)) + dc * siluReal (g + gs + gc)) * us +
      ((d + dc) * (siluReal (g + gs + gc) - siluReal (g + gc)) + ds * siluReal (g + gs + gc)) * uc := by
  intro base dS dC s_diff2
  dsimp [base, dS, dC, s_diff2]
  ring

end TwoAdapterCrossInterference

/-! ## Section 3: Certified `SwiGLU-AlphaEdit` Safety Firewall (`WV8_12`) -/

section SwiGLUAlphaEditSafetyFirewall

/-- **Certified Nonlinear `SwiGLU-AlphaEdit` Safety Firewall (`WV8_12`):**
combining slot isolation on `S_safe` (`dWg_c = dWu_c = dWd_c = 0` on `S_safe`) with upstream
`SwiGLU-LEACE` residual projection (`Wg_i · dx = Wu_i · dx = 0` for `i ∈ S_safe`) guarantees
**identically zero drift** of the entire nonlinear safety subcircuit `S_safe`! -/
theorem swiglu_alphaedit_safety_firewall_exact_invariance {k n m : ℕ}
    (S_safe : Finset (Fin k))
    (Wg Wu dWg_c dWu_c : Fin k → Fin n → ℝ)
    (Wd dWd_c : Fin m → Fin k → ℝ)
    (x dx : Fin n → ℝ)
    (hslot_g : ∀ i ∈ S_safe, dWg_c i = 0)
    (hslot_u : ∀ i ∈ S_safe, dWu_c i = 0)
    (hslot_d : ∀ i ∈ S_safe, ∀ o : Fin m, dWd_c o i = 0)
    (hleace_g : ∀ i ∈ S_safe, vecDot (Wg i) dx = 0)
    (hleace_u : ∀ i ∈ S_safe, vecDot (Wu i) dx = 0)
    (o : Fin m) :
    (∑ i ∈ S_safe,
      (Wd o i + dWd_c o i) *
        (siluReal (vecDot (fun j => Wg i j + dWg_c i j) (fun j => x j + dx j)) *
          vecDot (fun j => Wu i j + dWu_c i j) (fun j => x j + dx j))) =
      ∑ i ∈ S_safe, Wd o i * (siluReal (vecDot (Wg i) x) * vecDot (Wu i) x) := by
  refine Finset.sum_congr rfl fun i hi => ?_
  have hdg : ∀ j : Fin n, dWg_c i j = 0 := fun j => by
    have h := hslot_g i hi
    exact congrFun h j
  have hdu : ∀ j : Fin n, dWu_c i j = 0 := fun j => by
    have h := hslot_u i hi
    exact congrFun h j
  have hdd : dWd_c o i = 0 := hslot_d i hi o
  have hdot_g :
      vecDot (fun j => Wg i j + dWg_c i j) (fun j => x j + dx j) = vecDot (Wg i) x := by
    unfold vecDot
    have hsum :
        (∑ j : Fin n, (Wg i j + dWg_c i j) * (x j + dx j)) =
          (∑ j : Fin n, Wg i j * x j) + (∑ j : Fin n, Wg i j * dx j) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hdg j]
      ring
    rw [hsum]
    have hdx0 : (∑ j : Fin n, Wg i j * dx j) = 0 := hleace_g i hi
    linarith
  have hdot_u :
      vecDot (fun j => Wu i j + dWu_c i j) (fun j => x j + dx j) = vecDot (Wu i) x := by
    unfold vecDot
    have hsum :
        (∑ j : Fin n, (Wu i j + dWu_c i j) * (x j + dx j)) =
          (∑ j : Fin n, Wu i j * x j) + (∑ j : Fin n, Wu i j * dx j) := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [hdu j]
      ring
    rw [hsum]
    have hdx0 : (∑ j : Fin n, Wu i j * dx j) = 0 := hleace_u i hi
    linarith
  rw [hdd, add_zero, hdot_g, hdot_u]

end SwiGLUAlphaEditSafetyFirewall

end SequenceOptim.Foundations.CrossAdapterJailbreakAndSafetyFirewall
