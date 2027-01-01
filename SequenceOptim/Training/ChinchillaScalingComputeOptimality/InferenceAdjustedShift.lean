import SequenceOptim.Training.ChinchillaScalingComputeOptimality.OverTrainingExcess

/-!
# Inference-Adjusted Lifecycle Compute Shift (`Sardana et al. 2024`)

Complete calculus and Intermediate-Value-Theorem analysis of lifecycle compute
`C_tot = κ N D + c_inf N T_inf` (`arXiv:2401.00448`): exact scaled-slope identity, strict
monotonicity in both `N` and `T_inf`, existence and uniqueness of the global minimizer `N*(T_inf)`,
and strict monotone downward shift `N*(T_inf) < N*(0)` for every `T_inf > 0`.
-/

namespace SequenceOptim.Training.ChinchillaScalingComputeOptimality

set_option autoImplicit false

noncomputable section

section InferenceAdjustedShift

/-- Available training tokens `D(N)` under fixed total lifecycle compute
`C_tot = κ N D + c_inf N T_inf`. -/
def inferenceTokens (κ Ctot cinf Tinf N : ℝ) : ℝ :=
  (Ctot - cinf * N * Tinf) / (κ * N)

/-- Reducible loss as a function of model size `N` under fixed lifecycle compute `C_tot` and
inference token demand `T_inf`. -/
def inferenceLoss (A B α β κ Ctot cinf Tinf N : ℝ) : ℝ :=
  A * N ^ (-α) + B * (inferenceTokens κ Ctot cinf Tinf N) ^ (-β)

/-- Exact derivative `d/dN inferenceLoss` on the feasible domain `0 < N`, `c_inf N T_inf < C_tot`. -/
def inferenceSlope (A B α β κ Ctot cinf Tinf N : ℝ) : ℝ :=
  -α * A * N ^ (-α - 1) +
    β * B * (Ctot / κ) * N ^ (-(2 : ℝ)) * (inferenceTokens κ Ctot cinf Tinf N) ^ (-β - 1)

/-- Scaled first-order stationarity function `N * L'_inf(N)`, strictly increasing in both `N` and
`T_inf` on the entire feasible domain. -/
def inferenceScaledSlope (A B α β κ Ctot cinf Tinf N : ℝ) : ℝ :=
  -α * A * N ^ (-α) +
    β * B * (inferenceTokens κ Ctot cinf Tinf N) ^ (-β) +
    β * B * (cinf * Tinf / κ) * (inferenceTokens κ Ctot cinf Tinf N) ^ (-(β + 1))

private lemma rpow_neg_strictAnti {a b γ : ℝ} (ha : 0 < a) (hab : a < b) (hγ : 0 < γ) :
    b ^ (-γ) < a ^ (-γ) := by
  rw [Real.rpow_neg ha.le, Real.rpow_neg (lt_trans ha hab).le]
  exact inv_strictAnti₀ (Real.rpow_pos_of_pos ha γ) (Real.rpow_lt_rpow ha.le hab hγ)

private lemma mul_rpow_sub_one {x p : ℝ} (hx : 0 < x) : x * x ^ (p - 1) = x ^ p := by
  calc x * x ^ (p - 1) = x ^ (1 : ℝ) * x ^ (p - 1) := by rw [Real.rpow_one]
    _ = x ^ ((1 : ℝ) + (p - 1)) := (Real.rpow_add hx _ _).symm
    _ = x ^ p := by congr 1; ring

private lemma feasible_of_le {Ctot cinf Tinf x y : ℝ} (hc : 0 < cinf) (hT : 0 ≤ Tinf)
    (hxy : x ≤ y) (hfeas : cinf * y * Tinf < Ctot) : cinf * x * Tinf < Ctot :=
  lt_of_le_of_lt (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hxy hc.le) hT) hfeas

theorem inferenceTokens_eq_sub {κ Ctot cinf Tinf N : ℝ} (hκ : κ ≠ 0) (hN : N ≠ 0) :
    inferenceTokens κ Ctot cinf Tinf N = Ctot / (κ * N) - cinf * Tinf / κ := by
  unfold inferenceTokens; field_simp [hκ, hN]

theorem inferenceTokens_pos {κ Ctot cinf Tinf N : ℝ} (hκ : 0 < κ) (hN : 0 < N)
    (hfeas : cinf * N * Tinf < Ctot) :
    0 < inferenceTokens κ Ctot cinf Tinf N :=
  div_pos (sub_pos.mpr hfeas) (mul_pos hκ hN)

/-- Training tokens `D(N)` strictly decrease as inference demand `T_inf` increases. -/
theorem inferenceTokens_strictAnti_Tinf {κ Ctot cinf N T₁ T₂ : ℝ}
    (hκ : 0 < κ) (hc : 0 < cinf) (hN : 0 < N) (hT : T₁ < T₂) :
    inferenceTokens κ Ctot cinf T₂ N < inferenceTokens κ Ctot cinf T₁ N :=
  div_lt_div_of_pos_right (by nlinarith [mul_pos hc hN]) (mul_pos hκ hN)

/-- Training tokens `D(N)` strictly decrease as model size `N` increases. -/
theorem inferenceTokens_strictAnti_N {κ Ctot cinf Tinf N₁ N₂ : ℝ}
    (hκ : 0 < κ) (hC : 0 < Ctot) (hN₁ : 0 < N₁) (hlt : N₁ < N₂) :
    inferenceTokens κ Ctot cinf Tinf N₂ < inferenceTokens κ Ctot cinf Tinf N₁ := by
  rw [inferenceTokens_eq_sub hκ.ne' hN₁.ne', inferenceTokens_eq_sub hκ.ne' (lt_trans hN₁ hlt).ne']
  linarith [div_lt_div_of_pos_left hC (mul_pos hκ hN₁) (mul_lt_mul_of_pos_left hlt hκ)]

/-- Exact calculus derivative of `inferenceLoss` on the feasible domain. -/
theorem inferenceLoss_hasDerivAt {A B α β κ Ctot cinf Tinf N : ℝ}
    (hκ : 0 < κ) (hN : 0 < N) (hfeas : cinf * N * Tinf < Ctot) :
    HasDerivAt (inferenceLoss A B α β κ Ctot cinf Tinf)
      (inferenceSlope A B α β κ Ctot cinf Tinf N) N := by
  have hD : 0 < inferenceTokens κ Ctot cinf Tinf N := inferenceTokens_pos hκ hN hfeas
  have hterm1 : HasDerivAt (fun x : ℝ => A * x ^ (-α)) (-α * A * N ^ (-α - 1)) N := by
    simpa [mul_comm, mul_left_comm, mul_assoc] using
      ((hasDerivAt_id N).rpow_const (p := -α) (Or.inl hN.ne')).const_mul A
  have hD_deriv : HasDerivAt (inferenceTokens κ Ctot cinf Tinf)
      (-(Ctot / κ) * N ^ (-(2 : ℝ))) N := by
    have hev : inferenceTokens κ Ctot cinf Tinf =ᶠ[nhds N]
        fun x => (Ctot / κ) * x ^ (-(1 : ℝ)) - cinf * Tinf / κ := by
      filter_upwards [eventually_gt_nhds hN] with x hx
      rw [inferenceTokens_eq_sub hκ.ne' hx.ne', Real.rpow_neg_one]; ring
    have hpow := ((hasDerivAt_id N).rpow_const (p := -(1 : ℝ)) (Or.inl hN.ne')).const_mul (Ctot / κ)
    exact (hpow.sub_const (cinf * Tinf / κ)).congr_deriv
      (by dsimp only [id]; rw [show (-(1 : ℝ) - 1) = -(2 : ℝ) by norm_num]; ring) |>.congr_of_eventuallyEq hev
  have hterm2 := ((hD_deriv.rpow_const (p := -β) (Or.inl hD.ne')).const_mul B).congr_deriv
    (by ring : _ = β * B * (Ctot / κ) * N ^ (-(2 : ℝ)) * (inferenceTokens κ Ctot cinf Tinf N) ^ (-β - 1))
  exact hterm1.add hterm2

/-- **Exact Scaled-Slope Identity:**
`N * inferenceSlope(N) = -α A N^{-α} + β B D(N)^{-β} + β B (c_inf T_inf / κ) D(N)^{-(β + 1)}`. -/
theorem inferenceScaledSlope_eq_mul_slope {A B α β κ Ctot cinf Tinf N : ℝ}
    (hκ : 0 < κ) (hN : 0 < N) (hfeas : cinf * N * Tinf < Ctot) :
    N * inferenceSlope A B α β κ Ctot cinf Tinf N =
      inferenceScaledSlope A B α β κ Ctot cinf Tinf N := by
  unfold inferenceSlope inferenceScaledSlope
  have hD := inferenceTokens_pos hκ hN hfeas
  have hN1 : N * N ^ (-α - 1) = N ^ (-α) := mul_rpow_sub_one hN
  have hN2 : N * N ^ (-(2 : ℝ)) = N⁻¹ := by
    rw [show -(2 : ℝ) = -(1 : ℝ) - 1 by norm_num, mul_rpow_sub_one hN, Real.rpow_neg_one]
  have hD1 := mul_rpow_sub_one (p := -β) hD
  have hCsplit : (Ctot / κ) * N⁻¹ = inferenceTokens κ Ctot cinf Tinf N + cinf * Tinf / κ := by
    rw [inferenceTokens_eq_sub hκ.ne' hN.ne']; field_simp [hκ.ne', hN.ne']; ring
  have hexp : -β - 1 = -(β + 1) := by ring
  calc N * (-α * A * N ^ (-α - 1) +
        β * B * (Ctot / κ) * N ^ (-(2 : ℝ)) * (inferenceTokens κ Ctot cinf Tinf N) ^ (-β - 1))
      = -α * A * (N * N ^ (-α - 1)) +
        β * B * ((Ctot / κ) * (N * N ^ (-(2 : ℝ)))) *
          (inferenceTokens κ Ctot cinf Tinf N) ^ (-β - 1) := by ring
    _ = -α * A * N ^ (-α) +
        β * B * (inferenceTokens κ Ctot cinf Tinf N *
          (inferenceTokens κ Ctot cinf Tinf N) ^ (-β - 1)) +
        β * B * (cinf * Tinf / κ) * (inferenceTokens κ Ctot cinf Tinf N) ^ (-(β + 1)) := by
          rw [hN1, hN2, hCsplit, ← hexp]; ring
    _ = _ := by rw [hD1]

/-- `N ↦ inferenceScaledSlope(N)` is strictly increasing on the entire feasible domain (`T_inf ≥ 0`). -/
theorem inferenceScaledSlope_strictMono_N {A B α β κ Ctot cinf Tinf N₁ N₂ : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < Ctot)
    (hc : 0 < cinf) (hT : 0 ≤ Tinf) (hN₁ : 0 < N₁) (hlt : N₁ < N₂)
    (hfeas₂ : cinf * N₂ * Tinf < Ctot) :
    inferenceScaledSlope A B α β κ Ctot cinf Tinf N₁ <
      inferenceScaledSlope A B α β κ Ctot cinf Tinf N₂ := by
  have hD₂ := inferenceTokens_pos hκ (lt_trans hN₁ hlt) hfeas₂
  have hDlt := inferenceTokens_strictAnti_N (cinf := cinf) (Tinf := Tinf) hκ hC hN₁ hlt
  have hm1 := mul_lt_mul_of_pos_left (rpow_neg_strictAnti hN₁ hlt hα) (mul_pos hα hA)
  have hm2 := mul_lt_mul_of_pos_left (rpow_neg_strictAnti hD₂ hDlt hβ) (mul_pos hβ hB)
  have hm3 : β * B * (cinf * Tinf / κ) * (inferenceTokens κ Ctot cinf Tinf N₁) ^ (-(β + 1)) ≤
      β * B * (cinf * Tinf / κ) * (inferenceTokens κ Ctot cinf Tinf N₂) ^ (-(β + 1)) :=
    mul_le_mul_of_nonneg_left (rpow_neg_strictAnti hD₂ hDlt (by linarith)).le (by positivity)
  unfold inferenceScaledSlope; linarith

/-- For fixed feasible `N > 0`, `T_inf ↦ inferenceScaledSlope(T_inf, N)` is strictly increasing. -/
theorem inferenceScaledSlope_strictMono_Tinf {A B α β κ Ctot cinf N T₁ T₂ : ℝ}
    (hB : 0 < B) (hβ : 0 < β) (hκ : 0 < κ) (hc : 0 < cinf) (hN : 0 < N)
    (hT₁ : 0 ≤ T₁) (hTlt : T₁ < T₂) (hfeas₂ : cinf * N * T₂ < Ctot) :
    inferenceScaledSlope A B α β κ Ctot cinf T₁ N <
      inferenceScaledSlope A B α β κ Ctot cinf T₂ N := by
  have hfeas₁ : cinf * N * T₁ < Ctot := by nlinarith [mul_pos hc hN]
  have hD₁ := inferenceTokens_pos hκ hN hfeas₁
  have hD₂ := inferenceTokens_pos hκ hN hfeas₂
  have hDlt := inferenceTokens_strictAnti_Tinf (Ctot := Ctot) hκ hc hN hTlt
  have hm2 := mul_lt_mul_of_pos_left (rpow_neg_strictAnti hD₂ hDlt hβ) (mul_pos hβ hB)
  have hcoef : cinf * T₁ / κ < cinf * T₂ / κ :=
    div_lt_div_of_pos_right (mul_lt_mul_of_pos_left hTlt hc) hκ
  have ha : (cinf * T₁ / κ) * (inferenceTokens κ Ctot cinf T₁ N) ^ (-(β + 1)) <
      (cinf * T₂ / κ) * (inferenceTokens κ Ctot cinf T₂ N) ^ (-(β + 1)) :=
    lt_trans (mul_lt_mul_of_pos_right hcoef (Real.rpow_pos_of_pos hD₁ _))
      (mul_lt_mul_of_pos_left (rpow_neg_strictAnti hD₂ hDlt (by linarith))
        (div_pos (mul_pos hc (lt_of_le_of_lt hT₁ hTlt)) hκ))
  have hm3 := mul_lt_mul_of_pos_left ha (mul_pos hβ hB)
  unfold inferenceScaledSlope; linarith

/-- At `T_inf = 0`, `inferenceScaledSlope = 0` holds iff `N = chinchillaOptN`. -/
theorem inferenceScaledSlope_zero_iff_chinchillaOptN {A B α β κ Ctot cinf N : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < Ctot) (hN : 0 < N) :
    inferenceScaledSlope A B α β κ Ctot cinf 0 N = 0 ↔
      N = chinchillaOptN A B α β κ Ctot := by
  have hD_eq : inferenceTokens κ Ctot cinf 0 N = Ctot / (κ * N) := by unfold inferenceTokens; ring
  have hD_pos : 0 < Ctot / (κ * N) := div_pos hC (mul_pos hκ hN)
  have hbud : κ * N * (Ctot / (κ * N)) = Ctot := by field_simp [hκ.ne', hN.ne']
  unfold inferenceScaledSlope
  rw [hD_eq]; simp only [mul_zero, zero_div, zero_mul, add_zero]
  rw [show (-α * A * N ^ (-α) + β * B * (Ctot / (κ * N)) ^ (-β) = 0 ↔
      α * A * N ^ (-α) = β * B * (Ctot / (κ * N)) ^ (-β)) from ⟨fun h => by linarith, fun h => by linarith⟩,
    ← (chinchilla_reducible_ge_min_and_iff hA hB hα hβ hκ hC hN hD_pos hbud).2,
    chinchilla_optimality_iff_unique_opt hA hB hα hβ hκ hC hN hD_pos hbud]
  refine ⟨And.left, fun hNeq => ⟨hNeq, ?_⟩⟩
  subst hNeq
  have hbud_opt := chinchillaOpt_budget hA hB hα hβ hκ hC
  field_simp [hκ.ne', (chinchillaOptN_pos hA hB hα hβ hκ hC).ne']; linarith

/-- **First-Order Inference-Adjusted Optimality Shift (`Sardana et al. 2024`):**
Every feasible stationary point at `T_inf > 0` satisfies `N < chinchillaOptN`. -/
theorem inference_stationary_strictly_lt_chinchillaOptN {A B α β κ Ctot cinf Tinf N : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < Ctot)
    (hc : 0 < cinf) (hT : 0 < Tinf) (hN : 0 < N) (hfeas : cinf * N * Tinf < Ctot)
    (hstat : inferenceScaledSlope A B α β κ Ctot cinf Tinf N = 0) :
    N < chinchillaOptN A B α β κ Ctot := by
  have hlt0 := inferenceScaledSlope_strictMono_Tinf (A := A) (α := α) hB hβ hκ hc hN le_rfl hT hfeas
  have hNopt := chinchillaOptN_pos hA hB hα hβ hκ hC
  have hzero := (inferenceScaledSlope_zero_iff_chinchillaOptN (cinf := cinf) hA hB hα hβ hκ hC hNopt).mpr rfl
  by_contra hnot
  rcases eq_or_lt_of_le (not_lt.mp hnot) with hEq | hgt
  · rw [hEq] at hzero; linarith
  · linarith [inferenceScaledSlope_strictMono_N hA hB hα hβ hκ hC hc le_rfl hNopt hgt (by simp [hC])]

/-- **Strict Monotonicity in Inference Demand:** `0 ≤ T₁ < T₂` forces `N₂ < N₁`. -/
theorem inference_stationary_strictly_decreasing_in_Tinf
    {A B α β κ Ctot cinf T₁ T₂ N₁ N₂ : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < Ctot)
    (hc : 0 < cinf) (hT₁ : 0 ≤ T₁) (hTlt : T₁ < T₂)
    (hN₁ : 0 < N₁) (hN₂ : 0 < N₂) (hfeas₂ : cinf * N₂ * T₂ < Ctot)
    (hstat₁ : inferenceScaledSlope A B α β κ Ctot cinf T₁ N₁ = 0)
    (hstat₂ : inferenceScaledSlope A B α β κ Ctot cinf T₂ N₂ = 0) :
    N₂ < N₁ := by
  by_contra hnot
  rcases eq_or_lt_of_le (not_lt.mp hnot) with rfl | hgt
  · linarith [inferenceScaledSlope_strictMono_Tinf (A := A) (α := α) hB hβ hκ hc hN₁ hT₁ hTlt hfeas₂]
  · have hstep1 := inferenceScaledSlope_strictMono_N hA hB hα hβ hκ hC hc hT₁ hN₁ hgt
      (by nlinarith [mul_pos hc hN₂])
    have hstep2 := inferenceScaledSlope_strictMono_Tinf (A := A) (α := α) hB hβ hκ hc hN₂ hT₁ hTlt hfeas₂
    linarith

/-- **Unique Strict Global Minimality of Any Feasible Stationary Point.** -/
theorem inference_stationary_is_unique_global_min {A B α β κ Ctot cinf Tinf Nstar N : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < Ctot)
    (hc : 0 < cinf) (hT : 0 ≤ Tinf)
    (hNstar : 0 < Nstar) (hfeasStar : cinf * Nstar * Tinf < Ctot)
    (hstat : inferenceScaledSlope A B α β κ Ctot cinf Tinf Nstar = 0)
    (hN : 0 < N) (hfeas : cinf * N * Tinf < Ctot) (hne : N ≠ Nstar) :
    inferenceLoss A B α β κ Ctot cinf Tinf Nstar < inferenceLoss A B α β κ Ctot cinf Tinf N := by
  have hcont_seg : ∀ {a b : ℝ}, 0 < a → cinf * b * Tinf < Ctot →
      ContinuousOn (inferenceLoss A B α β κ Ctot cinf Tinf) (Set.Icc a b) := fun ha hb x hx =>
    (inferenceLoss_hasDerivAt hκ (lt_of_lt_of_le ha hx.1) (feasible_of_le hc hT hx.2 hb)).continuousAt.continuousWithinAt
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · refine strictAntiOn_of_deriv_neg (convex_Icc N Nstar) (hcont_seg hN hfeasStar) (fun x hx => ?_)
      (Set.left_mem_Icc.mpr hlt.le) (Set.right_mem_Icc.mpr hlt.le) hlt
    rw [interior_Icc] at hx
    have hxpos : 0 < x := lt_trans hN hx.1
    have hxfeas := feasible_of_le hc hT hx.2.le hfeasStar
    rw [(inferenceLoss_hasDerivAt hκ hxpos hxfeas).deriv]
    have hsc := inferenceScaledSlope_strictMono_N hA hB hα hβ hκ hC hc hT hxpos hx.2 hfeasStar
    rw [hstat, ← inferenceScaledSlope_eq_mul_slope hκ hxpos hxfeas] at hsc
    exact (mul_neg_iff.mp hsc).resolve_right (fun h => not_lt_of_ge h.1.le hxpos) |>.2
  · refine strictMonoOn_of_deriv_pos (convex_Icc Nstar N) (hcont_seg hNstar hfeas) (fun x hx => ?_)
      (Set.left_mem_Icc.mpr hgt.le) (Set.right_mem_Icc.mpr hgt.le) hgt
    rw [interior_Icc] at hx
    have hxpos : 0 < x := lt_trans hNstar hx.1
    have hxfeas := feasible_of_le hc hT hx.2.le hfeas
    rw [(inferenceLoss_hasDerivAt hκ hxpos hxfeas).deriv]
    have hsc := inferenceScaledSlope_strictMono_N hA hB hα hβ hκ hC hc hT hNstar hx.1 hxfeas
    rw [hstat, ← inferenceScaledSlope_eq_mul_slope hκ hxpos hxfeas] at hsc
    exact (mul_pos_iff.mp hsc).resolve_right (fun h => not_lt_of_ge h.1.le hxpos) |>.2

/-- **Direct Fermat Shift Corollary:** Any feasible global minimizer at `T_inf > 0` satisfies
`N < chinchillaOptN`. -/
theorem inference_min_strictly_lt_chinchillaOptN {A B α β κ Ctot cinf Tinf N : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < Ctot)
    (hc : 0 < cinf) (hT : 0 < Tinf) (hN : 0 < N) (hfeas : cinf * N * Tinf < Ctot)
    (hmin : ∀ M : ℝ, 0 < M → cinf * M * Tinf < Ctot →
      inferenceLoss A B α β κ Ctot cinf Tinf N ≤ inferenceLoss A B α β κ Ctot cinf Tinf M) :
    N < chinchillaOptN A B α β κ Ctot := by
  have hopen : IsOpen {M : ℝ | 0 < M ∧ cinf * M * Tinf < Ctot} :=
    (isOpen_lt continuous_const continuous_id).inter
      (isOpen_lt ((continuous_const.mul continuous_id).mul continuous_const) continuous_const)
  have hloc : IsLocalMin (inferenceLoss A B α β κ Ctot cinf Tinf) N := by
    rw [IsLocalMin]; filter_upwards [hopen.mem_nhds ⟨hN, hfeas⟩] with M hM; exact hmin M hM.1 hM.2
  have hstat : inferenceScaledSlope A B α β κ Ctot cinf Tinf N = 0 := by
    rw [← inferenceScaledSlope_eq_mul_slope hκ hN hfeas,
      hloc.hasDerivAt_eq_zero (inferenceLoss_hasDerivAt hκ hN hfeas), mul_zero]
  exact inference_stationary_strictly_lt_chinchillaOptN hA hB hα hβ hκ hC hc hT hN hfeas hstat

private lemma exists_inferenceScaledSlope_bracket {A B α β κ Ctot cinf Tinf : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < Ctot)
    (hc : 0 < cinf) (hT : 0 < Tinf) :
    ∃ Nlo Nhi : ℝ, 0 < Nlo ∧ Nlo < Nhi ∧ cinf * Nhi * Tinf < Ctot ∧
      inferenceScaledSlope A B α β κ Ctot cinf Tinf Nlo < 0 ∧
      0 < inferenceScaledSlope A B α β κ Ctot cinf Tinf Nhi := by
  let U : ℝ := Ctot / (cinf * Tinf)
  have hD_half_pos : 0 < cinf * Tinf / κ := div_pos (mul_pos hc hT) hκ
  let M : ℝ := β * B * (cinf * Tinf / κ) ^ (-β) +
    β * B * (cinf * Tinf / κ) * (cinf * Tinf / κ) ^ (-(β + 1))
  have hM : 0 < M := add_pos (mul_pos (mul_pos hβ hB) (Real.rpow_pos_of_pos hD_half_pos _))
    (mul_pos (mul_pos (mul_pos hβ hB) hD_half_pos) (Real.rpow_pos_of_pos hD_half_pos _))
  let Nlo : ℝ := min (U / 2) ((α * A / (2 * M)) ^ (1 / α))
  have hNlo_pos : 0 < Nlo := lt_min (half_pos (div_pos hC (mul_pos hc hT)))
    (Real.rpow_pos_of_pos (div_pos (mul_pos hα hA) (mul_pos two_pos hM)) _)
  have hNlo_feas : cinf * Nlo * Tinf < Ctot :=
    feasible_of_le hc hT.le (min_le_left _ _) (by dsimp [U]; field_simp [hc.ne', hT.ne']; linarith)
  have hD_Nlo_ge : cinf * Tinf / κ ≤ inferenceTokens κ Ctot cinf Tinf Nlo := by
    have hD_half : inferenceTokens κ Ctot cinf Tinf (U / 2) = cinf * Tinf / κ := by
      unfold inferenceTokens; dsimp [U]; field_simp [hκ.ne', hc.ne', hT.ne']; ring
    rw [← hD_half]
    rcases eq_or_lt_of_le (show Nlo ≤ U / 2 from min_le_left _ _) with hEq | hlt
    · rw [hEq]
    · exact (inferenceTokens_strictAnti_N hκ hC hNlo_pos hlt).le
  have hslope_lo : inferenceScaledSlope A B α β κ Ctot cinf Tinf Nlo < 0 := by
    have hD_Nlo_pos := inferenceTokens_pos hκ hNlo_pos hNlo_feas
    have hpow_le : ∀ {γ : ℝ}, 0 < γ → (inferenceTokens κ Ctot cinf Tinf Nlo) ^ (-γ) ≤
        (cinf * Tinf / κ) ^ (-γ) := fun hγ => by
      rw [Real.rpow_neg hD_Nlo_pos.le, Real.rpow_neg hD_half_pos.le]
      exact inv_anti₀ (Real.rpow_pos_of_pos hD_half_pos _) (Real.rpow_le_rpow hD_half_pos.le hD_Nlo_ge hγ.le)
    have hNlo_pow : Nlo ^ α ≤ α * A / (2 * M) := by
      have h1 := Real.rpow_le_rpow hNlo_pos.le (min_le_right _ _) hα.le
      rwa [← Real.rpow_mul (by positivity), one_div_mul_cancel hα.ne', Real.rpow_one] at h1
    have hneg_term : 2 * M ≤ α * A * Nlo ^ (-α) := by
      rw [Real.rpow_neg hNlo_pos.le, ← div_eq_mul_inv, le_div_iff₀ (Real.rpow_pos_of_pos hNlo_pos α)]
      linarith [(le_div_iff₀ (mul_pos two_pos hM)).mp hNlo_pow]
    have hpos_sum :
        β * B * (inferenceTokens κ Ctot cinf Tinf Nlo) ^ (-β) +
          β * B * (cinf * Tinf / κ) * (inferenceTokens κ Ctot cinf Tinf Nlo) ^ (-(β + 1)) ≤ M :=
      add_le_add (mul_le_mul_of_nonneg_left (hpow_le hβ) (by positivity))
        (mul_le_mul_of_nonneg_left (hpow_le (by linarith)) (by positivity))
    unfold inferenceScaledSlope; linarith
  let R : ℝ := α * A * Nlo ^ (-α)
  have hR : 0 < R := mul_pos (mul_pos hα hA) (Real.rpow_pos_of_pos hNlo_pos _)
  let dhi : ℝ := min (inferenceTokens κ Ctot cinf Tinf Nlo / 2) ((β * B / (2 * R)) ^ (1 / β))
  have hdhi_pos : 0 < dhi := lt_min (half_pos (inferenceTokens_pos hκ hNlo_pos hNlo_feas))
    (Real.rpow_pos_of_pos (div_pos (mul_pos hβ hB) (mul_pos two_pos hR)) _)
  let Nhi : ℝ := Ctot / (κ * dhi + cinf * Tinf)
  have hden : 0 < κ * dhi + cinf * Tinf := add_pos (mul_pos hκ hdhi_pos) (mul_pos hc hT)
  have hNhi_pos : 0 < Nhi := div_pos hC hden
  have hNhi_feas : cinf * Nhi * Tinf < Ctot := by
    have hfrac : (cinf * Tinf) / (κ * dhi + cinf * Tinf) < 1 :=
      (div_lt_one hden).mpr (by linarith [mul_pos hκ hdhi_pos])
    have : cinf * Nhi * Tinf = Ctot * ((cinf * Tinf) / (κ * dhi + cinf * Tinf)) := by dsimp [Nhi]; ring
    nlinarith
  have hD_Nhi : inferenceTokens κ Ctot cinf Tinf Nhi = dhi := by
    rw [inferenceTokens_eq_sub hκ.ne' hNhi_pos.ne']; dsimp [Nhi]; field_simp [hκ.ne', hC.ne', hden.ne']; ring
  have hNlo_lt_Nhi : Nlo < Nhi := by
    have hDlt : inferenceTokens κ Ctot cinf Tinf Nhi < inferenceTokens κ Ctot cinf Tinf Nlo := by
      rw [hD_Nhi]; exact lt_of_le_of_lt (min_le_left _ _) (half_lt_self (inferenceTokens_pos hκ hNlo_pos hNlo_feas))
    by_contra hnot
    rcases eq_or_lt_of_le (not_lt.mp hnot) with hEq | hgt
    · rw [hEq] at hDlt; exact lt_irrefl _ hDlt
    · exact not_lt_of_gt hDlt (inferenceTokens_strictAnti_N hκ hC hNhi_pos hgt)
  have hslope_hi : 0 < inferenceScaledSlope A B α β κ Ctot cinf Tinf Nhi := by
    have hdhi_pow : dhi ^ β ≤ β * B / (2 * R) := by
      have h1 := Real.rpow_le_rpow hdhi_pos.le (min_le_right _ _) hβ.le
      rwa [← Real.rpow_mul (by positivity), one_div_mul_cancel hβ.ne', Real.rpow_one] at h1
    have hpos_term : 2 * R ≤ β * B * dhi ^ (-β) := by
      rw [Real.rpow_neg hdhi_pos.le, ← div_eq_mul_inv, le_div_iff₀ (Real.rpow_pos_of_pos hdhi_pos β)]
      linarith [(le_div_iff₀ (mul_pos two_pos hR)).mp hdhi_pow]
    have hneg_lt : α * A * Nhi ^ (-α) < R :=
      mul_lt_mul_of_pos_left (rpow_neg_strictAnti hNlo_pos hNlo_lt_Nhi hα) (mul_pos hα hA)
    have h3_nn : 0 ≤ β * B * (cinf * Tinf / κ) * dhi ^ (-(β + 1)) :=
      mul_nonneg (by positivity) (Real.rpow_pos_of_pos hdhi_pos _).le
    unfold inferenceScaledSlope; rw [hD_Nhi]; linarith
  exact ⟨Nlo, Nhi, hNlo_pos, hNlo_lt_Nhi, hNhi_feas, hslope_lo, hslope_hi⟩

/-- **Existence & Uniqueness of the Inference-Adjusted Global Minimizer (via IVT):**
For ALL `A, B, α, β, κ, C_tot, c_inf, T_inf > 0`, there exists a unique feasible model size
`N* ∈ (0, C_tot / (c_inf T_inf))` minimizing `inferenceLoss` globally, and `N* < chinchillaOptN`. -/
theorem inference_exists_unique_global_min_lt_chinchillaOptN {A B α β κ Ctot cinf Tinf : ℝ}
    (hA : 0 < A) (hB : 0 < B) (hα : 0 < α) (hβ : 0 < β) (hκ : 0 < κ) (hC : 0 < Ctot)
    (hc : 0 < cinf) (hT : 0 < Tinf) :
    ∃! Nstar : ℝ,
      0 < Nstar ∧ cinf * Nstar * Tinf < Ctot ∧
      Nstar < chinchillaOptN A B α β κ Ctot ∧
      ∀ N : ℝ, 0 < N → cinf * N * Tinf < Ctot → N ≠ Nstar →
        inferenceLoss A B α β κ Ctot cinf Tinf Nstar < inferenceLoss A B α β κ Ctot cinf Tinf N := by
  obtain ⟨Nlo, Nhi, hNlo_pos, hlt, hNhi_feas, hslope_lo, hslope_hi⟩ :=
    exists_inferenceScaledSlope_bracket hA hB hα hβ hκ hC hc hT
  have hcont : ContinuousOn (inferenceScaledSlope A B α β κ Ctot cinf Tinf) (Set.Icc Nlo Nhi) := fun x hx => by
    have hxpos : 0 < x := lt_of_lt_of_le hNlo_pos hx.1
    have hDx := inferenceTokens_pos hκ hxpos (feasible_of_le hc hT.le hx.2 hNhi_feas)
    have hD_cont : ContinuousAt (inferenceTokens κ Ctot cinf Tinf) x :=
      (ContinuousAt.sub continuousAt_const ((continuousAt_const.mul continuousAt_id).mul continuousAt_const)).div
        (continuousAt_const.mul continuousAt_id) (mul_pos hκ hxpos).ne'
    exact (((continuousAt_const.mul (continuousAt_id.rpow_const (Or.inl hxpos.ne'))).add
      (continuousAt_const.mul (hD_cont.rpow_const (Or.inl hDx.ne')))).add
      (continuousAt_const.mul (hD_cont.rpow_const (Or.inl hDx.ne')))).continuousWithinAt
  obtain ⟨Nstar, hmem, hstat⟩ := intermediate_value_Icc hlt.le hcont ⟨hslope_lo.le, hslope_hi.le⟩
  have hNstar_pos : 0 < Nstar := lt_of_lt_of_le hNlo_pos hmem.1
  have hNstar_feas := feasible_of_le hc hT.le hmem.2 hNhi_feas
  refine ⟨Nstar, ⟨hNstar_pos, hNstar_feas,
    inference_stationary_strictly_lt_chinchillaOptN hA hB hα hβ hκ hC hc hT hNstar_pos hNstar_feas hstat,
    fun N hN hfeas hne => inference_stationary_is_unique_global_min hA hB hα hβ hκ hC hc hT.le
      hNstar_pos hNstar_feas hstat hN hfeas hne⟩, fun N' ⟨hN'pos, hN'feas, _, hN'min⟩ => by_contra fun hne => ?_⟩
  linarith [inference_stationary_is_unique_global_min hA hB hα hβ hκ hC hc hT.le
      hNstar_pos hNstar_feas hstat hN'pos hN'feas hne,
    hN'min Nstar hNstar_pos hNstar_feas (Ne.symm hne)]

end InferenceAdjustedShift

end

end SequenceOptim.Training.ChinchillaScalingComputeOptimality
