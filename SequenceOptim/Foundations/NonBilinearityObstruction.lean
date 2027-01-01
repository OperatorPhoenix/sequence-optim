import AlgebraicInference.Foundations.GaugeOptimality

/-!
# Non-Bilinearity and Odd-Part Obstructions for Unit-Sum GLU Units

Proves that a nondegenerate bias-free unit-sum GLU neuron (`w ≠ 0, u ≠ 0, d ≠ 0`) has identically
vanishing odd part (equivalently equals `(1/2) • bilinearUnit`) if and only if `∀ z, ψ z = 1/2`,
extends this to multi-neuron MLPs with linearly independent write directions `{d_j}` and at least
one active neuron, and instantiates non-bilinearity witnesses for SwiGLU, ReGLU, and GeGLU.
-/

namespace SequenceOptim.Foundations.NonBilinearityObstruction
open AlgebraicInference.Foundations.UnitSumGates
open AlgebraicInference.Foundations.ParityCollapseAndMatrix
open AlgebraicInference.Foundations.GaugeOptimality

open scoped BigOperators
open Finset Matrix VerificationKernel.Mechanics.Recovered

noncomputable section

/-! ### 5. Sharp Non-Bilinearity / Odd-Part Obstruction -/

section NonBilinearityObstruction

variable {J U D : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
  [NormedAddCommGroup D] [NormedSpace ℝ D]

theorem oddGateFactor_eq_zero_iff (ψ : ℝ → ℝ) (z : ℝ) :
    oddGateFactor ψ z = 0 ↔ ψ z = 1 / 2 := by
  unfold oddGateFactor
  constructor <;> intro h <;> linarith

/-- Because `UnitSumGate ψ` forces `ψ 0 = 1 / 2`, vanishing of `z * (2 ψ z - 1)` for all `z`
is equivalent to `ψ ≡ 1 / 2` everywhere (including at `z = 0`). -/
theorem mul_oddGateFactor_forall_zero_iff {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ) :
    (∀ z : ℝ, z * oddGateFactor ψ z = 0) ↔ (∀ z : ℝ, ψ z = 1 / 2) := by
  constructor
  · intro h z
    by_cases hz : z = 0
    · rw [hz]
      exact unitSumGate_zero hψ
    · have hfac : oddGateFactor ψ z = 0 := (mul_eq_zero.mp (h z)).resolve_left hz
      exact (oddGateFactor_eq_zero_iff ψ z).mp hfac
  · intro h z
    rw [(oddGateFactor_eq_zero_iff ψ z).mpr (h z), mul_zero]

/-- In any real inner product space, for nonzero `w, u` and nonzero scalar `z`, there exists an
input `x` hitting `⟨w, x⟩ = z` while keeping the up-read `⟨u, x⟩ ≠ 0`. -/
theorem exists_inner_eq_and_ne_zero {w u : U} (hw : w ≠ 0) (hu : u ≠ 0) {z : ℝ} (hz : z ≠ 0) :
    ∃ x : U, inner ℝ w x = z ∧ inner ℝ u x ≠ 0 := by
  have hwn : ‖w‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hw)
  by_cases huw : inner ℝ u w = 0
  · refine ⟨(z / ‖w‖ ^ 2) • w + u, ?_, ?_⟩
    · rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
        real_inner_comm u w, huw, add_zero, div_mul_cancel₀ _ hwn]
    · rw [inner_add_right, real_inner_smul_right, huw, mul_zero, zero_add,
        real_inner_self_eq_norm_sq]
      exact pow_ne_zero 2 (norm_ne_zero_iff.mpr hu)
  · refine ⟨(z / ‖w‖ ^ 2) • w, ?_, ?_⟩
    · rw [real_inner_smul_right, real_inner_self_eq_norm_sq, div_mul_cancel₀ _ hwn]
    · rw [real_inner_smul_right]
      exact mul_ne_zero (div_ne_zero hz hwn) huw

/-- **Sharp Odd-Part Obstruction (`gluWrite_odd_eq_zero_iff`):**
for any nondegenerate unit-sum GLU neuron (`w ≠ 0, u ≠ 0, d ≠ 0`), its odd part vanishes
identically over `U` **if and only if** `ψ ≡ 1 / 2` (pure bilinear gate). -/
theorem gluWrite_odd_eq_zero_iff {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    {w u : U} {d : D} (hw : w ≠ 0) (hu : u ≠ 0) (hd : d ≠ 0) :
    (∀ x : U, EditGauge.gluWrite (gatedAct ψ) w u d x -
        EditGauge.gluWrite (gatedAct ψ) w u d (-x) = 0) ↔
      (∀ z : ℝ, ψ z = 1 / 2) := by
  constructor
  · intro h z
    by_cases hz : z = 0
    · rw [hz]
      exact unitSumGate_zero hψ
    · obtain ⟨x, hwx, hux⟩ := exists_inner_eq_and_ne_zero hw hu hz
      have hx := h x
      rw [gluWrite_odd_eq hψ] at hx
      unfold gluOddWrite at hx
      have hsc : (inner ℝ w x * inner ℝ u x) * oddGateFactor ψ (inner ℝ w x) = 0 :=
        (smul_eq_zero.mp hx).resolve_right hd
      rw [hwx] at hsc
      have hfac : oddGateFactor ψ z = 0 :=
        (mul_eq_zero.mp hsc).resolve_left (mul_ne_zero hz hux)
      exact (oddGateFactor_eq_zero_iff ψ z).mp hfac
  · intro h x
    rw [gluWrite_odd_eq hψ]
    unfold gluOddWrite
    rw [(oddGateFactor_eq_zero_iff ψ (inner ℝ w x)).mpr (h (inner ℝ w x)), mul_zero, zero_smul]

/-- **Sharp Non-Bilinearity Equivalence (`gluWrite_eq_half_bilinear_iff`):**
a nondegenerate unit-sum GLU neuron equals its pure bilinear half `(1 / 2) • bilinearUnit`
identically **if and only if** `ψ ≡ 1 / 2`. -/
theorem gluWrite_eq_half_bilinear_iff {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    {w u : U} {d : D} (hw : w ≠ 0) (hu : u ≠ 0) (hd : d ≠ 0) :
    (∀ x : U, EditGauge.gluWrite (gatedAct ψ) w u d x = (1 / 2 : ℝ) • bilinearUnit w u d x) ↔
      (∀ z : ℝ, ψ z = 1 / 2) := by
  rw [← gluWrite_odd_eq_zero_iff hψ hw hu hd]
  constructor
  · intro h x
    have h1 := h x
    have h2 := h (-x)
    have heven : bilinearUnit w u d (-x) = bilinearUnit w u d x := by
      unfold bilinearUnit
      rw [inner_neg_right, inner_neg_right, neg_mul_neg]
    rw [h1, h2, heven, sub_self]
  · intro h x
    have hsub := sub_eq_zero.mp (h x)
    have hadd := gluWrite_even_eq_bilinear hψ w u d x
    rw [← hsub] at hadd
    have htwo : (2 : ℝ) • EditGauge.gluWrite (gatedAct ψ) w u d x = bilinearUnit w u d x := by
      rw [two_smul]
      exact hadd
    have hhalf := congrArg (fun v : D => (1 / 2 : ℝ) • v) htwo
    rw [smul_smul] at hhalf
    norm_num at hhalf
    exact hhalf

/-- A nondegenerate unit-sum GLU neuron is an even function iff `ψ ≡ 1 / 2`. -/
theorem gluWrite_even_iff_half {ψ : ℝ → ℝ} (hψ : UnitSumGate ψ)
    {w u : U} {d : D} (hw : w ≠ 0) (hu : u ≠ 0) (hd : d ≠ 0) :
    (∀ x : U, EditGauge.gluWrite (gatedAct ψ) w u d (-x) =
        EditGauge.gluWrite (gatedAct ψ) w u d x) ↔
      (∀ z : ℝ, ψ z = 1 / 2) := by
  rw [← gluWrite_odd_eq_zero_iff hψ hw hu hd]
  exact ⟨fun h x => by rw [h x, sub_self], fun h x => (sub_eq_zero.mp (h x)).symm⟩

/-- **Multi-neuron odd-part obstruction:** when write directions `{d_j | j ∈ s}` are linearly
independent and at least one neuron in `s` has `w_j ≠ 0, u_j ≠ 0`, the MLP's odd part vanishes
identically **iff** `ψ ≡ 1 / 2`. (Compare `antipodal_twin_eq_bilinear`, which shows that without
linear independence two twin neurons `(w, u, d)` and `(-w, -u, d)` cancel their odd parts for
every unit-sum gate `ψ`.) -/
theorem gluMLP_odd_eq_zero_iff_of_linearIndependent (s : Finset J) {ψ : ℝ → ℝ}
    (hψ : UnitSumGate ψ) (w u : J → U) (d : J → D)
    (hli : LinearIndependent ℝ (fun j : s => d j))
    (hact : ∃ j ∈ s, w j ≠ 0 ∧ u j ≠ 0) :
    (∀ x : U, gluMLP s (gatedAct ψ) w u d x - gluMLP s (gatedAct ψ) w u d (-x) = 0) ↔
      (∀ z : ℝ, ψ z = 1 / 2) := by
  constructor
  · intro h
    obtain ⟨j₀, hj₀, hw₀, hu₀⟩ := hact
    have hd₀ : d j₀ ≠ 0 := hli.ne_zero ⟨j₀, hj₀⟩
    refine (gluWrite_odd_eq_zero_iff hψ hw₀ hu₀ hd₀).mp ?_
    intro x
    have hx := h x
    rw [glu_odd_eq s hψ] at hx
    unfold gluOddMLP gluOddWrite at hx
    have hsum :
        ∑ j : s, ((inner ℝ (w j) x * inner ℝ (u j) x) *
          oddGateFactor ψ (inner ℝ (w j) x)) • d j = 0 := by
      rw [Finset.sum_coe_sort s (fun j =>
        ((inner ℝ (w j) x * inner ℝ (u j) x) *
          oddGateFactor ψ (inner ℝ (w j) x)) • d j)]
      exact hx
    have hcoeff := Fintype.linearIndependent_iff.mp hli
      (fun j : s => (inner ℝ (w j) x * inner ℝ (u j) x) * oddGateFactor ψ (inner ℝ (w j) x))
      hsum ⟨j₀, hj₀⟩
    rw [gluWrite_odd_eq hψ]
    unfold gluOddWrite
    rw [hcoeff, zero_smul]
  · intro h x
    rw [glu_odd_eq s hψ]
    unfold gluOddMLP gluOddWrite
    refine Finset.sum_eq_zero fun j _ => ?_
    rw [(oddGateFactor_eq_zero_iff ψ (inner ℝ (w j) x)).mpr (h (inner ℝ (w j) x)),
      mul_zero, zero_smul]

/-! #### Concrete Non-Bilinearity Witnesses for SwiGLU, GeGLU, and ReGLU -/

theorem sigmoid_one_ne_half : sigmoid 1 ≠ 1 / 2 := by
  unfold sigmoid
  intro h
  have h1 : 1 + Real.exp (-1) ≠ 0 := by positivity
  have heq : Real.exp (-1) = 1 := by
    have hmul := congrArg (fun t => t * (1 + Real.exp (-1))) h
    rw [inv_mul_cancel₀ h1] at hmul
    linarith
  have hzero : (-1 : ℝ) = 0 := Real.exp_injective (heq.trans Real.exp_zero.symm)
  norm_num at hzero

/-- Every nondegenerate SwiGLU neuron is strictly non-bilinear (nonzero odd part). -/
theorem swigluWrite_not_pure_bilinear {w u : U} {d : D} (hw : w ≠ 0) (hu : u ≠ 0) (hd : d ≠ 0) :
    ¬ ∀ x : U, EditGauge.swigluWrite w u d x = (1 / 2 : ℝ) • bilinearUnit w u d x := by
  intro h
  have h' : ∀ x : U, EditGauge.gluWrite (gatedAct sigmoid) w u d x =
      (1 / 2 : ℝ) • bilinearUnit w u d x := by
    simpa only [gatedAct_sigmoid_eq_silu, EditGauge.swigluWrite] using h
  exact sigmoid_one_ne_half ((gluWrite_eq_half_bilinear_iff unitSumGate_sigmoid hw hu hd).mp h' 1)

theorem symStep_one_ne_half : symStep 1 ≠ 1 / 2 := by
  unfold symStep
  norm_num

/-- Every nondegenerate ReGLU neuron is strictly non-bilinear (nonzero odd part). -/
theorem regluWrite_not_pure_bilinear {w u : U} {d : D} (hw : w ≠ 0) (hu : u ≠ 0) (hd : d ≠ 0) :
    ¬ ∀ x : U, EditGauge.gluWrite (fun z => max z 0) w u d x =
        (1 / 2 : ℝ) • bilinearUnit w u d x := by
  intro h
  have hact : gatedAct symStep = fun z => max z 0 := funext gatedAct_symStep_eq_relu
  have h' : ∀ x : U, EditGauge.gluWrite (gatedAct symStep) w u d x =
      (1 / 2 : ℝ) • bilinearUnit w u d x := by
    simpa only [hact] using h
  exact symStep_one_ne_half ((gluWrite_eq_half_bilinear_iff unitSumGate_symStep hw hu hd).mp h' 1)

theorem gaussianCDF_one_gt_half : 1 / 2 < gaussianCDF 1 := by
  unfold gaussianCDF symIntegralCDF
  have hcont : Continuous gaussianDensity := by
    unfold gaussianDensity
    fun_prop
  have hpos : ∀ t : ℝ, 0 < gaussianDensity t := by
    intro t
    unfold gaussianDensity
    have hpi : 0 < 2 * Real.pi := by positivity
    exact mul_pos (inv_pos.mpr (Real.sqrt_pos.mpr hpi)) (Real.exp_pos _)
  have hint : 0 < ∫ t in (0 : ℝ)..1, gaussianDensity t :=
    intervalIntegral.integral_pos (by norm_num) hcont.continuousOn
      (fun t _ => le_of_lt (hpos t)) ⟨0, ⟨le_rfl, by norm_num⟩, hpos 0⟩
  linarith

/-- Every nondegenerate GeGLU neuron (exact Gaussian CDF) is strictly non-bilinear. -/
theorem gegluWrite_not_pure_bilinear {w u : U} {d : D} (hw : w ≠ 0) (hu : u ≠ 0) (hd : d ≠ 0) :
    ¬ ∀ x : U, EditGauge.gluWrite gelu w u d x = (1 / 2 : ℝ) • bilinearUnit w u d x := by
  intro h
  have hhalf := (gluWrite_eq_half_bilinear_iff unitSumGate_gaussianCDF hw hu hd).mp h 1
  linarith [gaussianCDF_one_gt_half]

end NonBilinearityObstruction

end

end SequenceOptim.Foundations.NonBilinearityObstruction
