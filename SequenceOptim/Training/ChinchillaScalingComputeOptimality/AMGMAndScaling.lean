import Mathlib

/-!
# Weighted AM-GM and Chinchilla Compute-Optimal Scaling Laws

Self-contained weighted AM-GM / Young inequality with exact equality `iff` (`weighted_amgm_two`)
and exact Chinchilla compute-optimal scaling laws (`Hoffmann et al. 2022`, `arXiv:2203.15556`):
unique closed-form minimizers `(chinchillaOptN, chinchillaOptD)`, marginal balance `iff`, exact
power-law compute scaling, and symmetric square-root scaling.
-/

namespace SequenceOptim.Training.ChinchillaScalingComputeOptimality

set_option autoImplicit false

noncomputable section

section WeightedAMGM

/-- **Weighted AM-GM / Young Inequality with Exact Equality `iff`:**
For all `x, y, p, q > 0` with `p + q = 1`, `x ^ p * y ^ q ≤ p * x + q * y`, with equality
**if and only if** `x = y`. -/
theorem weighted_amgm_two {x y p q : ℝ} (hx : 0 < x) (hy : 0 < y) (hp : 0 < p) (hq : 0 < q)
    (hpq : p + q = 1) :
    x ^ p * y ^ q ≤ p * x + q * y ∧ (x ^ p * y ^ q = p * x + q * y ↔ x = y) := by
  set s : ℝ := p * x + q * y
  have hs : 0 < s := by positivity
  have hxs : 0 < x / s := div_pos hx hs
  have hys : 0 < y / s := div_pos hy hs
  have hprod : 0 < x ^ p * y ^ q := mul_pos (Real.rpow_pos_of_pos hx p) (Real.rpow_pos_of_pos hy q)
  have hlog : Real.log (x ^ p * y ^ q / s) = p * Real.log (x / s) + q * Real.log (y / s) := by
    rw [Real.log_div hprod.ne' hs.ne', Real.log_mul (Real.rpow_pos_of_pos hx p).ne'
      (Real.rpow_pos_of_pos hy q).ne', Real.log_rpow hx, Real.log_rpow hy,
      Real.log_div hx.ne' hs.ne', Real.log_div hy.ne' hs.ne']
    have : (p + q) * Real.log s = Real.log s := by rw [hpq, one_mul]
    linarith
  have hlin : p * (x / s - 1) + q * (y / s - 1) = 0 := by
    have : p * (x / s) + q * (y / s) = s / s := by dsimp [s]; ring
    rw [div_self hs.ne'] at this; linarith
  have h1 := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos hxs) hp.le
  have h2 := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos hys) hq.le
  have hle : x ^ p * y ^ q ≤ s := (div_le_one hs).mp <| by
    have hexp := Real.exp_le_exp.mpr (show Real.log (x ^ p * y ^ q / s) ≤ 0 by linarith)
    rwa [Real.exp_log (div_pos hprod hs), Real.exp_zero] at hexp
  refine ⟨hle, fun heq => by_contra fun hne => ?_, fun h => by
    subst h; rw [← Real.rpow_add hx, hpq, Real.rpow_one]; dsimp [s]; rw [← add_mul, hpq, one_mul]⟩
  have hxs_ne : x / s ≠ 1 := fun h1 => hne <| by
    have hxs_eq : x = s := (div_eq_one_iff_eq hs.ne').mp h1
    dsimp [s] at hxs_eq
    exact sub_eq_zero.mp ((mul_eq_zero.mp (show q * (x - y) = 0 by nlinarith)).resolve_left hq.ne')
  have hlt1 := mul_lt_mul_of_pos_left (Real.log_lt_sub_one_of_pos hxs hxs_ne) hp
  have hlt_log : Real.log (x ^ p * y ^ q / s) < 0 := by linarith
  rw [heq, div_self hs.ne', Real.log_one] at hlt_log
  exact lt_irrefl 0 hlt_log

end WeightedAMGM

section ChinchillaScaling

/-- Reducible neural scaling loss `L_red(N, D) = A N^{-α} + B D^{-β}`. -/
def chinchillaReducibleLoss (A B α β N D : ℝ) : ℝ :=
  A * N ^ (-α) + B * D ^ (-β)

/-- Full Chinchilla parametric loss `L(N, D) = E + A N^{-α} + B D^{-β}`. -/
def chinchillaLoss (E A B α β N D : ℝ) : ℝ :=
  E + chinchillaReducibleLoss A B α β N D

/-- Exact minimum achievable reducible loss under compute budget `κ N D = C`. -/
def chinchillaMinReducible (A B α β κ C : ℝ) : ℝ :=
  ((α + β) / (α ^ (α / (α + β)) * β ^ (β / (α + β)))) *
    (A ^ β * B ^ α * (κ / C) ^ (α * β)) ^ (1 / (α + β))

/-- Closed-form Chinchilla compute-optimal parameter count `N*(C)`. -/
def chinchillaOptN (A B α β κ C : ℝ) : ℝ :=
  ((α * A) / (β * B)) ^ (1 / (α + β)) * (C / κ) ^ (β / (α + β))

/-- Closed-form Chinchilla compute-optimal training token count `D*(C)`. -/
def chinchillaOptD (A B α β κ C : ℝ) : ℝ :=
  ((β * B) / (α * A)) ^ (1 / (α + β)) * (C / κ) ^ (α / (α + β))

theorem chinchillaOptN_pos {A B α β κ C : ℝ} (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β)
    (hκ : 0 < κ) (hC : 0 < C) : 0 < chinchillaOptN A B α β κ C :=
  mul_pos (Real.rpow_pos_of_pos (div_pos (mul_pos hα hA) (mul_pos hβ hB)) _)
    (Real.rpow_pos_of_pos (div_pos hC hκ) _)

theorem chinchillaOptD_pos {A B α β κ C : ℝ} (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β)
    (hκ : 0 < κ) (hC : 0 < C) : 0 < chinchillaOptD A B α β κ C :=
  mul_pos (Real.rpow_pos_of_pos (div_pos (mul_pos hβ hB) (mul_pos hα hA)) _)
    (Real.rpow_pos_of_pos (div_pos hC hκ) _)

theorem chinchillaMinReducible_pos {A B α β κ C : ℝ} (hA : 0 < A) (hB : 0 < B) (hα : 0 < α)
    (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C) : 0 < chinchillaMinReducible A B α β κ C :=
  mul_pos (div_pos (by linarith) (mul_pos (Real.rpow_pos_of_pos hα _) (Real.rpow_pos_of_pos hβ _)))
    (Real.rpow_pos_of_pos (mul_pos (mul_pos (Real.rpow_pos_of_pos hA _) (Real.rpow_pos_of_pos hB _))
      (Real.rpow_pos_of_pos (div_pos hκ hC) _)) _)

private lemma log_chinchillaOptN {A B α β κ C : ℝ} (hA : 0 < A) (hB : 0 < B) (hα : 0 < α)
    (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C) :
    Real.log (chinchillaOptN A B α β κ C) =
      (1 / (α + β)) * (Real.log α + Real.log A - (Real.log β + Real.log B)) +
      (β / (α + β)) * (Real.log C - Real.log κ) := by
  have h1 : 0 < α * A := mul_pos hα hA
  have h2 : 0 < β * B := mul_pos hβ hB
  have hCk : 0 < C / κ := div_pos hC hκ
  unfold chinchillaOptN
  rw [Real.log_mul (Real.rpow_pos_of_pos (div_pos h1 h2) _).ne' (Real.rpow_pos_of_pos hCk _).ne',
    Real.log_rpow (div_pos h1 h2), Real.log_rpow hCk,
    Real.log_div h1.ne' h2.ne', Real.log_mul hα.ne' hA.ne', Real.log_mul hβ.ne' hB.ne',
    Real.log_div hC.ne' hκ.ne']

private lemma log_chinchillaOptD {A B α β κ C : ℝ} (hA : 0 < A) (hB : 0 < B) (hα : 0 < α)
    (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C) :
    Real.log (chinchillaOptD A B α β κ C) =
      (1 / (α + β)) * (Real.log β + Real.log B - (Real.log α + Real.log A)) +
      (α / (α + β)) * (Real.log C - Real.log κ) := by
  have h1 : 0 < α * A := mul_pos hα hA
  have h2 : 0 < β * B := mul_pos hβ hB
  have hCk : 0 < C / κ := div_pos hC hκ
  unfold chinchillaOptD
  rw [Real.log_mul (Real.rpow_pos_of_pos (div_pos h2 h1) _).ne' (Real.rpow_pos_of_pos hCk _).ne',
    Real.log_rpow (div_pos h2 h1), Real.log_rpow hCk,
    Real.log_div h2.ne' h1.ne', Real.log_mul hα.ne' hA.ne', Real.log_mul hβ.ne' hB.ne',
    Real.log_div hC.ne' hκ.ne']

private lemma log_chinchillaMinReducible {A B α β κ C : ℝ} (hA : 0 < A) (hB : 0 < B) (hα : 0 < α)
    (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C) :
    Real.log (chinchillaMinReducible A B α β κ C) =
      Real.log (α + β) - (α / (α + β)) * Real.log α - (β / (α + β)) * Real.log β +
      (1 / (α + β)) * (β * Real.log A + α * Real.log B + α * β * (Real.log κ - Real.log C)) := by
  have hαβ : 0 < α + β := by linarith
  have hden : 0 < α ^ (α / (α + β)) * β ^ (β / (α + β)) :=
    mul_pos (Real.rpow_pos_of_pos hα _) (Real.rpow_pos_of_pos hβ _)
  have hAB : 0 < A ^ β * B ^ α := mul_pos (Real.rpow_pos_of_pos hA _) (Real.rpow_pos_of_pos hB _)
  have h3 : 0 < A ^ β * B ^ α * (κ / C) ^ (α * β) :=
    mul_pos hAB (Real.rpow_pos_of_pos (div_pos hκ hC) _)
  unfold chinchillaMinReducible
  rw [Real.log_mul (div_pos hαβ hden).ne' (Real.rpow_pos_of_pos h3 _).ne',
    Real.log_div hαβ.ne' hden.ne',
    Real.log_mul (Real.rpow_pos_of_pos hα _).ne' (Real.rpow_pos_of_pos hβ _).ne',
    Real.log_rpow hα, Real.log_rpow hβ, Real.log_rpow h3,
    Real.log_mul hAB.ne' (Real.rpow_pos_of_pos (div_pos hκ hC) _).ne',
    Real.log_mul (Real.rpow_pos_of_pos hA _).ne' (Real.rpow_pos_of_pos hB _).ne',
    Real.log_rpow hA, Real.log_rpow hB, Real.log_rpow (div_pos hκ hC), Real.log_div hκ.ne' hC.ne']
  ring

/-- `(chinchillaOptN, chinchillaOptD)` satisfies the exact compute budget `κ N* D* = C`. -/
theorem chinchillaOpt_budget {A B α β κ C : ℝ} (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β)
    (hκ : 0 < κ) (hC : 0 < C) :
    κ * chinchillaOptN A B α β κ C * chinchillaOptD A B α β κ C = C := by
  have hN := chinchillaOptN_pos hA hB hα hβ hκ hC
  have hD := chinchillaOptD_pos hA hB hα hβ hκ hC
  apply Real.log_injOn_pos (mul_pos (mul_pos hκ hN) hD) hC
  rw [Real.log_mul (mul_pos hκ hN).ne' hD.ne', Real.log_mul hκ.ne' hN.ne',
    log_chinchillaOptN hA hB hα hβ hκ hC, log_chinchillaOptD hA hB hα hβ hκ hC]
  have hαβ : α + β ≠ 0 := by linarith
  field_simp [hαβ]; ring

/-- `(chinchillaOptN, chinchillaOptD)` satisfies exact Chinchilla marginal balance
`α A (N*)^{-α} = β B (D*)^{-β}`. -/
theorem chinchillaOpt_balance {A B α β κ C : ℝ} (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β)
    (hκ : 0 < κ) (hC : 0 < C) :
    α * A * (chinchillaOptN A B α β κ C) ^ (-α) =
      β * B * (chinchillaOptD A B α β κ C) ^ (-β) := by
  have hN := chinchillaOptN_pos hA hB hα hβ hκ hC
  have hD := chinchillaOptD_pos hA hB hα hβ hκ hC
  apply Real.log_injOn_pos (mul_pos (mul_pos hα hA) (Real.rpow_pos_of_pos hN _))
    (mul_pos (mul_pos hβ hB) (Real.rpow_pos_of_pos hD _))
  rw [Real.log_mul (mul_pos hα hA).ne' (Real.rpow_pos_of_pos hN _).ne',
    Real.log_mul (mul_pos hβ hB).ne' (Real.rpow_pos_of_pos hD _).ne',
    Real.log_mul hα.ne' hA.ne', Real.log_mul hβ.ne' hB.ne',
    Real.log_rpow hN, Real.log_rpow hD,
    log_chinchillaOptN hA hB hα hβ hκ hC, log_chinchillaOptD hA hB hα hβ hκ hC]
  have hαβ : α + β ≠ 0 := by linarith
  field_simp [hαβ]; ring

/-- **MAIN THEOREM — Weighted AM-GM Chinchilla Global Lower Bound & Balance `iff`:**
Under compute budget `κ N D = C`, `chinchillaMinReducible ≤ A N^{-α} + B D^{-β}`, with equality
**if and only if** `α A N^{-α} = β B D^{-β}`. -/
theorem chinchilla_reducible_ge_min_and_iff {A B α β κ C N D : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C)
    (hN : 0 < N) (hD : 0 < D) (hbud : κ * N * D = C) :
    chinchillaMinReducible A B α β κ C ≤ chinchillaReducibleLoss A B α β N D ∧
      (chinchillaReducibleLoss A B α β N D = chinchillaMinReducible A B α β κ C ↔
        α * A * N ^ (-α) = β * B * D ^ (-β)) := by
  have hαβ : 0 < α + β := by linarith
  let p : ℝ := β / (α + β)
  let q : ℝ := α / (α + β)
  have hp : 0 < p := div_pos hβ hαβ
  have hq : 0 < q := div_pos hα hαβ
  have hpq : p + q = 1 := by dsimp [p, q]; field_simp [hαβ.ne']; ring
  let x : ℝ := A * N ^ (-α) / p
  let y : ℝ := B * D ^ (-β) / q
  have hx : 0 < x := div_pos (mul_pos hA (Real.rpow_pos_of_pos hN _)) hp
  have hy : 0 < y := div_pos (mul_pos hB (Real.rpow_pos_of_pos hD _)) hq
  have ham := weighted_amgm_two hx hy hp hq hpq
  have hrhs : p * x + q * y = chinchillaReducibleLoss A B α β N D := by
    unfold chinchillaReducibleLoss; dsimp [x, y]
    rw [mul_div_cancel₀ _ hp.ne', mul_div_cancel₀ _ hq.ne']
  have hlhs : x ^ p * y ^ q = chinchillaMinReducible A B α β κ C := by
    apply Real.log_injOn_pos (mul_pos (Real.rpow_pos_of_pos hx p) (Real.rpow_pos_of_pos hy q))
      (chinchillaMinReducible_pos hA hB hα hβ hκ hC)
    have hlogC : Real.log C = Real.log κ + Real.log N + Real.log D := by
      rw [← hbud, Real.log_mul (mul_pos hκ hN).ne' hD.ne', Real.log_mul hκ.ne' hN.ne']
    rw [Real.log_mul (Real.rpow_pos_of_pos hx p).ne' (Real.rpow_pos_of_pos hy q).ne',
      Real.log_rpow hx, Real.log_rpow hy, log_chinchillaMinReducible hA hB hα hβ hκ hC, hlogC]
    dsimp [x, y, p, q]
    rw [Real.log_div (mul_pos hA (Real.rpow_pos_of_pos hN _)).ne' hp.ne',
      Real.log_div (mul_pos hB (Real.rpow_pos_of_pos hD _)).ne' hq.ne',
      Real.log_mul hA.ne' (Real.rpow_pos_of_pos hN _).ne',
      Real.log_mul hB.ne' (Real.rpow_pos_of_pos hD _).ne',
      Real.log_rpow hN, Real.log_rpow hD,
      Real.log_div hβ.ne' hαβ.ne', Real.log_div hα.ne' hαβ.ne']
    field_simp [hαβ.ne']; ring
  rw [hlhs, hrhs] at ham
  refine ⟨ham.1, ?_⟩
  rw [eq_comm, ham.2]
  dsimp [x, y, p, q]
  rw [div_div_eq_mul_div, div_div_eq_mul_div, div_eq_div_iff hβ.ne' hα.ne']
  exact ⟨fun h => by nlinarith, fun h => by nlinarith⟩

theorem chinchilla_reducible_ge_min {A B α β κ C N D : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C)
    (hN : 0 < N) (hD : 0 < D) (hbud : κ * N * D = C) :
    chinchillaMinReducible A B α β κ C ≤ chinchillaReducibleLoss A B α β N D :=
  (chinchilla_reducible_ge_min_and_iff hA hB hα hβ hκ hC hN hD hbud).1

theorem chinchillaOpt_attains_min {A B α β κ C : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C) :
    chinchillaReducibleLoss A B α β (chinchillaOptN A B α β κ C) (chinchillaOptD A B α β κ C) =
      chinchillaMinReducible A B α β κ C :=
  (chinchilla_reducible_ge_min_and_iff hA hB hα hβ hκ hC
    (chinchillaOptN_pos hA hB hα hβ hκ hC) (chinchillaOptD_pos hA hB hα hβ hκ hC)
    (chinchillaOpt_budget hA hB hα hβ hκ hC)).2.mpr (chinchillaOpt_balance hA hB hα hβ hκ hC)

/-- **Uniqueness of the Chinchilla Global Minimizer `(N*, D*)`.** -/
theorem chinchilla_optimality_iff_unique_opt {A B α β κ C N D : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C)
    (hN : 0 < N) (hD : 0 < D) (hbud : κ * N * D = C) :
    chinchillaReducibleLoss A B α β N D = chinchillaMinReducible A B α β κ C ↔
      N = chinchillaOptN A B α β κ C ∧ D = chinchillaOptD A B α β κ C := by
  rw [(chinchilla_reducible_ge_min_and_iff hA hB hα hβ hκ hC hN hD hbud).2]
  refine ⟨fun hbal => ?_, fun ⟨h1, h2⟩ => h1 ▸ h2 ▸ chinchillaOpt_balance hA hB hα hβ hκ hC⟩
  have hNopt := chinchillaOptN_pos hA hB hα hβ hκ hC
  have hDopt := chinchillaOptD_pos hA hB hα hβ hκ hC
  have hbud_opt := chinchillaOpt_budget hA hB hα hβ hκ hC
  have hN_eq : N = chinchillaOptN A B α β κ C := by
    apply Real.log_injOn_pos hN hNopt
    have h1 := congrArg Real.log hbal
    have h2 := congrArg Real.log (chinchillaOpt_balance hA hB hα hβ hκ hC)
    have hlog_ND : Real.log N + Real.log D =
        Real.log (chinchillaOptN A B α β κ C) + Real.log (chinchillaOptD A B α β κ C) := by
      rw [← Real.log_mul hN.ne' hD.ne', ← Real.log_mul hNopt.ne' hDopt.ne']
      exact congrArg Real.log (mul_left_cancel₀ hκ.ne' (by linarith))
    rw [Real.log_mul (mul_pos hα hA).ne' (Real.rpow_pos_of_pos hN _).ne',
      Real.log_mul (mul_pos hβ hB).ne' (Real.rpow_pos_of_pos hD _).ne',
      Real.log_rpow hN, Real.log_rpow hD] at h1
    rw [Real.log_mul (mul_pos hα hA).ne' (Real.rpow_pos_of_pos hNopt _).ne',
      Real.log_mul (mul_pos hβ hB).ne' (Real.rpow_pos_of_pos hDopt _).ne',
      Real.log_rpow hNopt, Real.log_rpow hDopt] at h2
    have hαβ : 0 < α + β := by linarith
    nlinarith
  exact ⟨hN_eq, mul_left_cancel₀ (mul_pos hκ hNopt).ne' (by rw [hN_eq] at hbud; linarith)⟩

/-- Full parametric loss optimality including irreducible entropy floor `E`. -/
theorem chinchilla_full_loss_optimality_iff {E A B α β κ C N D : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C)
    (hN : 0 < N) (hD : 0 < D) (hbud : κ * N * D = C) :
    E + chinchillaMinReducible A B α β κ C ≤ chinchillaLoss E A B α β N D ∧
      (chinchillaLoss E A B α β N D = E + chinchillaMinReducible A B α β κ C ↔
        N = chinchillaOptN A B α β κ C ∧ D = chinchillaOptD A B α β κ C) := by
  have h := chinchilla_reducible_ge_min hA hB hα hβ hκ hC hN hD hbud
  have hiff := chinchilla_optimality_iff_unique_opt hA hB hα hβ hκ hC hN hD hbud
  unfold chinchillaLoss
  exact ⟨by linarith, ⟨fun heq => hiff.mp (by linarith), fun hopt => by rw [hiff.mpr hopt]⟩⟩

/-- **Exact Chinchilla Power-Law Compute Scaling:**
Multiplying compute budget `C ↦ s * C` (`s > 0`) scales `N*` by `s^{β/(α+β)}`, `D*` by
`s^{α/(α+β)}`, and minimum reducible loss by `s^{-(αβ)/(α+β)}`. -/
theorem chinchilla_power_law_scaling {A B α β κ C s : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < C) (hs : 0 < s) :
    chinchillaOptN A B α β κ (s * C) = s ^ (β / (α + β)) * chinchillaOptN A B α β κ C ∧
      chinchillaOptD A B α β κ (s * C) = s ^ (α / (α + β)) * chinchillaOptD A B α β κ C ∧
      chinchillaMinReducible A B α β κ (s * C) =
        s ^ (-(α * β) / (α + β)) * chinchillaMinReducible A B α β κ C := by
  have hαβ : α + β ≠ 0 := by linarith
  have hSC : 0 < s * C := mul_pos hs hC
  refine ⟨?_, ?_, ?_⟩
  · apply Real.log_injOn_pos (chinchillaOptN_pos hA hB hα hβ hκ hSC)
      (mul_pos (Real.rpow_pos_of_pos hs _) (chinchillaOptN_pos hA hB hα hβ hκ hC))
    rw [Real.log_mul (Real.rpow_pos_of_pos hs _).ne' (chinchillaOptN_pos hA hB hα hβ hκ hC).ne',
      Real.log_rpow hs, log_chinchillaOptN hA hB hα hβ hκ hSC,
      log_chinchillaOptN hA hB hα hβ hκ hC, Real.log_mul hs.ne' hC.ne']; ring
  · apply Real.log_injOn_pos (chinchillaOptD_pos hA hB hα hβ hκ hSC)
      (mul_pos (Real.rpow_pos_of_pos hs _) (chinchillaOptD_pos hA hB hα hβ hκ hC))
    rw [Real.log_mul (Real.rpow_pos_of_pos hs _).ne' (chinchillaOptD_pos hA hB hα hβ hκ hC).ne',
      Real.log_rpow hs, log_chinchillaOptD hA hB hα hβ hκ hSC,
      log_chinchillaOptD hA hB hα hβ hκ hC, Real.log_mul hs.ne' hC.ne']; ring
  · apply Real.log_injOn_pos (chinchillaMinReducible_pos hA hB hα hβ hκ hSC)
      (mul_pos (Real.rpow_pos_of_pos hs _) (chinchillaMinReducible_pos hA hB hα hβ hκ hC))
    rw [Real.log_mul (Real.rpow_pos_of_pos hs _).ne'
        (chinchillaMinReducible_pos hA hB hα hβ hκ hC).ne',
      Real.log_rpow hs, log_chinchillaMinReducible hA hB hα hβ hκ hSC,
      log_chinchillaMinReducible hA hB hα hβ hκ hC, Real.log_mul hs.ne' hC.ne']
    field_simp [hαβ]; ring

/-- **Symmetric Square-Root Scaling (`α = β`):** Both `N*` and `D*` scale as `√s`, and the
optimal token-to-parameter ratio equals `(B / A)^{1 / α}` independently of `C`. -/
theorem chinchilla_symmetric_sqrt_scaling {A B α κ C s : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hκ : 0 < κ) (hC : 0 < C) (hs : 0 < s) :
    chinchillaOptN A B α α κ (s * C) = Real.sqrt s * chinchillaOptN A B α α κ C ∧
      chinchillaOptD A B α α κ (s * C) = Real.sqrt s * chinchillaOptD A B α α κ C ∧
      chinchillaOptD A B α α κ C / chinchillaOptN A B α α κ C = (B / A) ^ (1 / α) := by
  have hsc := chinchilla_power_law_scaling hA hB hα hα hκ hC hs
  have hhalf : α / (α + α) = (1 : ℝ) / 2 := by field_simp [hα.ne']; ring
  refine ⟨by rw [hsc.1, hhalf, ← Real.sqrt_eq_rpow], by rw [hsc.2.1, hhalf, ← Real.sqrt_eq_rpow], ?_⟩
  have hN := chinchillaOptN_pos hA hB hα hα hκ hC
  have hD := chinchillaOptD_pos hA hB hα hα hκ hC
  apply Real.log_injOn_pos (div_pos hD hN) (Real.rpow_pos_of_pos (div_pos hB hA) _)
  rw [Real.log_div hD.ne' hN.ne', log_chinchillaOptD hA hB hα hα hκ hC,
    log_chinchillaOptN hA hB hα hα hκ hC, Real.log_rpow (div_pos hB hA), Real.log_div hB.ne' hA.ne']
  field_simp [hα.ne']; ring

end ChinchillaScaling

end

end SequenceOptim.Training.ChinchillaScalingComputeOptimality
