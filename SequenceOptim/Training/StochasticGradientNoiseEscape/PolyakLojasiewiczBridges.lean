import Mathlib
import SequenceOptim.Emergence.DeltaNetKaczmarzICL
import EconomicNetworks.Hodge.SpectralGraphExpansionHodge
import SequenceOptim.Training.StochasticGradientNoiseEscape.EdgeOfStability

/-!
# Polyak–Łojasiewicz (PL) Linear Convergence & Frame / Sheaf Unification

Exact PL 1-step contraction, automatic `μ ≤ L` compatibility, geometric convergence at rate
`(1 - μ / L)^t`, and unified PL bridges to both `DeltaNetKaczmarzICL` key frames and
`SpectralGraphExpansionHodge` forced sheaf energies (with nontrivial `H⁰` and `H¹`).
-/

namespace SequenceOptim.Training.StochasticGradientNoiseEscape

set_option autoImplicit false

open scoped BigOperators
open Finset Filter Topology
open SequenceOptim.Emergence.DeltaNetKaczmarzICL
open EconomicNetworks.Hodge.DiscreteHodge
open EconomicNetworks.Foundations.CellularSheafObstruction
open EconomicNetworks.Hodge.SpectralGraphExpansionHodge

section PolyakLojasiewicz

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Polyak–Łojasiewicz (PL) gradient-dominance inequality with floor `fStar` and constant `μ`:
`μ * (f x - fStar) ≤ (1 / 2) * ‖g x‖²` for all `x : E`. -/
def SatisfiesPL (f : E → ℝ) (g : E → E) (fStar μ : ℝ) : Prop :=
  ∀ x : E, μ * (f x - fStar) ≤ (1 / 2 : ℝ) * ‖g x‖ ^ 2

/-- **Exact PL 1-Step Contraction (Full `(0, 2 / L]` Step Range):**
Under `IsLSmooth f g L` and `SatisfiesPL f g fStar μ`, for ANY `η` with `0 ≤ η * (1 - η * L / 2)`:
`f(w - η g(w)) - f* ≤ (1 - 2 μ η (1 - η L / 2)) * (f(w) - f*)`. -/
theorem pl_one_step_contraction_exact {f : E → ℝ} {g : E → E} {fStar μ L η : ℝ}
    (hsmooth : IsLSmooth f g L) (hpl : SatisfiesPL f g fStar μ)
    (hcoef : 0 ≤ η * (1 - η * L / 2)) (w : E) :
    f (gdStep g η w) - fStar ≤
      (1 - 2 * μ * η * (1 - η * L / 2)) * (f w - fStar) := by
  have hdesc := lsmooth_descent_lemma hsmooth η w
  have hmul := mul_le_mul_of_nonneg_left (show 2 * μ * (f w - fStar) ≤ ‖g w‖ ^ 2 by linarith [hpl w]) hcoef
  nlinarith

/-- **Standard PL 1-Step Contraction (`0 ≤ η ≤ 1 / L`):**
For `0 < L`, `0 ≤ η ≤ 1 / L`, and `fStar ≤ f w`, `1 - η L / 2 ≥ 1 / 2` yields the clean linear
contraction `f(w - η g(w)) - f* ≤ (1 - μ η) * (f(w) - f*)`. -/
theorem pl_one_step_contraction_standard {f : E → ℝ} {g : E → E} {fStar μ L η : ℝ}
    (hsmooth : IsLSmooth f g L) (hpl : SatisfiesPL f g fStar μ)
    (hμ0 : 0 ≤ μ) (hL : 0 < L) (hη0 : 0 ≤ η) (hηL : η ≤ 1 / L)
    {w : E} (hw : fStar ≤ f w) :
    f (gdStep g η w) - fStar ≤ (1 - μ * η) * (f w - fStar) := by
  have hηL_le1 : η * L ≤ 1 := (le_div_iff₀ hL).mp hηL
  have hex := pl_one_step_contraction_exact hsmooth hpl (mul_nonneg hη0 (by linarith)) w
  have h1 : μ * η ≤ 2 * μ * η * (1 - η * L / 2) := by nlinarith [mul_nonneg hμ0 hη0]
  nlinarith

/-- **Automatic PL–Smoothness Compatibility (`μ ≤ L`):**
Whenever `f` is `L`-smooth (`L > 0`), `μ`-PL with lower bound `fStar ≤ f`, and non-constant
(`∃ x, fStar < f x`), necessarily `μ ≤ L`! -/
theorem pl_mu_le_L {f : E → ℝ} {g : E → E} {fStar μ L : ℝ}
    (hsmooth : IsLSmooth f g L) (hpl : SatisfiesPL f g fStar μ)
    (hmin : ∀ x, fStar ≤ f x) (hL : 0 < L)
    (hnonconst : ∃ x, fStar < f x) :
    μ ≤ L := by
  rcases hnonconst with ⟨x, hx⟩
  have h1 : (1 / (2 * L)) * ‖g x‖ ^ 2 ≤ f x - fStar := by
    linarith [(lsmooth_optimal_step_descent hsmooth hL x).1, hmin (gdStep g (1 / L) x)]
  have h2 : (1 / L) * (μ * (f x - fStar)) ≤ (1 / (2 * L)) * ‖g x‖ ^ 2 := by
    rw [show (1 / (2 * L)) * ‖g x‖ ^ 2 = (1 / L) * ((1 / 2 : ℝ) * ‖g x‖ ^ 2) by ring]
    exact mul_le_mul_of_nonneg_left (hpl x) (div_pos one_pos hL).le
  have h3 : μ / L * (f x - fStar) ≤ f x - fStar := by
    have : (1 / L) * (μ * (f x - fStar)) = μ / L * (f x - fStar) := by ring
    linarith
  exact (div_le_one hL).mp (by nlinarith [sub_pos.mpr hx])

/-- **Polyak–Łojasiewicz Global Geometric Convergence (`0 < η ≤ 1 / L`):**
Under `IsLSmooth f g L` (`L > 0`), `SatisfiesPL f g fStar μ` (`μ > 0`), and `∀ x, fStar ≤ f x`:
1. for EVERY `t : ℕ`, `f(w_t) - f* ≤ (1 - μ η)^t * (f(w_0) - f*)`;
2. for `0 < η`, `f(w_t) → f*` as `t → ∞`! -/
theorem pl_geometric_convergence {f : E → ℝ} {g : E → E} {fStar μ L η : ℝ}
    (hsmooth : IsLSmooth f g L) (hpl : SatisfiesPL f g fStar μ)
    (hmin : ∀ x, fStar ≤ f x)
    (hμ : 0 < μ) (hL : 0 < L) (hη0 : 0 ≤ η) (hηL : η ≤ 1 / L) (w₀ : E) :
    (∀ t : ℕ, f ((gdStep g η)^[t] w₀) - fStar ≤ (1 - μ * η) ^ t * (f w₀ - fStar)) ∧
    (0 < η → Tendsto (fun t => f ((gdStep g η)^[t] w₀)) atTop (nhds fStar)) := by
  by_cases hconst : ∀ x, f x = fStar
  · exact ⟨fun t => by rw [hconst, hconst, sub_self, mul_zero],
      fun _ => by rw [show (fun t => f ((gdStep g η)^[t] w₀)) = fun _ => fStar from funext fun _ => hconst _]; exact tendsto_const_nhds⟩
  · push Not at hconst
    rcases hconst with ⟨x0, hx0⟩
    have hμL : μ ≤ L := pl_mu_le_L hsmooth hpl hmin hL ⟨x0, lt_of_le_of_ne (hmin x0) (Ne.symm hx0)⟩
    have hηL_le1 : η * L ≤ 1 := (le_div_iff₀ hL).mp hηL
    have hrate_nn : 0 ≤ 1 - μ * η := by nlinarith
    have hdecay : ∀ t : ℕ, f ((gdStep g η)^[t] w₀) - fStar ≤ (1 - μ * η) ^ t * (f w₀ - fStar) := fun t => by
      induction t with
      | zero => simp
      | succ t ih =>
        rw [Function.iterate_succ_apply']
        calc f (gdStep g η ((gdStep g η)^[t] w₀)) - fStar
            ≤ (1 - μ * η) * (f ((gdStep g η)^[t] w₀) - fStar) :=
              pl_one_step_contraction_standard hsmooth hpl hμ.le hL hη0 hηL (hmin _)
          _ ≤ (1 - μ * η) * ((1 - μ * η) ^ t * (f w₀ - fStar)) := mul_le_mul_of_nonneg_left ih hrate_nn
          _ = (1 - μ * η) ^ (t + 1) * (f w₀ - fStar) := by rw [pow_succ']; ring
    refine ⟨hdecay, fun hηpos => ?_⟩
    have hpow : Tendsto (fun t : ℕ => (1 - μ * η) ^ t * (f w₀ - fStar)) atTop (nhds 0) := by
      simpa only [zero_mul] using
        (tendsto_pow_atTop_nhds_zero_of_lt_one hrate_nn (by nlinarith [mul_pos hμ hηpos])).mul_const (f w₀ - fStar)
    simpa [sub_add_cancel] using (squeeze_zero (fun t => sub_nonneg.mpr (hmin _)) hdecay hpow).add_const fStar

/-- **Optimal-Step PL Condition-Number Rate (`η = 1 / L`):**
At `η = 1 / L`, `f(w_t) - f* ≤ (1 - μ / L)^t * (f(w_0) - f*)` and `f(w_t) → f*`. -/
theorem pl_optimal_step_geometric_convergence {f : E → ℝ} {g : E → E} {fStar μ L : ℝ}
    (hsmooth : IsLSmooth f g L) (hpl : SatisfiesPL f g fStar μ)
    (hmin : ∀ x, fStar ≤ f x) (hμ : 0 < μ) (hL : 0 < L) (w₀ : E) :
    (∀ t : ℕ, f ((gdStep g (1 / L))^[t] w₀) - fStar ≤ (1 - μ / L) ^ t * (f w₀ - fStar)) ∧
    Tendsto (fun t => f ((gdStep g (1 / L))^[t] w₀)) atTop (nhds fStar) := by
  have h := pl_geometric_convergence hsmooth hpl hmin hμ hL (div_nonneg zero_le_one hL.le) le_rfl w₀
  rw [show μ * (1 / L) = μ / L by ring] at h
  exact ⟨h.1, h.2 (div_pos one_pos hL)⟩

/-! ### Bridge 3A: `DeltaNetKaczmarzICL` Full-Rank Key Frame → Exact PL + Smoothness -/

/-- Least-squares associative-memory loss `F(w) = (1/2) ∑_j (⟨k_j, w⟩ - y_j)²`. -/
noncomputable def kaczmarzLoss {dk m : ℕ} (k : Fin m → EuclideanSpace ℝ (Fin dk)) (y : Fin m → ℝ)
    (w : EuclideanSpace ℝ (Fin dk)) : ℝ :=
  (1 / 2 : ℝ) * ∑ j : Fin m, (inner ℝ (k j) w - y j) ^ 2

/-- Exact Euclidean gradient `∇F(w) = ∑_j (⟨k_j, w⟩ - y_j) • k_j` of `kaczmarzLoss`. -/
noncomputable def kaczmarzGrad {dk m : ℕ} (k : Fin m → EuclideanSpace ℝ (Fin dk)) (y : Fin m → ℝ)
    (w : EuclideanSpace ℝ (Fin dk)) : EuclideanSpace ℝ (Fin dk) :=
  ∑ j : Fin m, (inner ℝ (k j) w - y j) • k j

/-- Exact equivalence between `DeltaNetKaczmarzICL`'s `Fin dk → ℝ` lower frame condition and the
`EuclideanSpace ℝ (Fin dk)` lower frame condition. -/
theorem kaczmarz_frame_iff_euclidean {dk m : ℕ} (k : Fin m → Fin dk → ℝ) (cmin : ℝ) :
    (∀ u : Fin dk → ℝ, cmin * (u ⬝ᵥ u) ≤ ∑ j : Fin m, (k j ⬝ᵥ u) ^ 2) ↔
    (∀ u : EuclideanSpace ℝ (Fin dk),
      cmin * ‖u‖ ^ 2 ≤ ∑ j : Fin m, (inner ℝ (WithLp.toLp 2 (k j)) u) ^ 2) := by
  have hnorm : ∀ u : EuclideanSpace ℝ (Fin dk), ‖u‖ ^ 2 = u.ofLp ⬝ᵥ u.ofLp := fun u => by
    rw [EuclideanSpace.norm_sq_eq]; simp only [Real.norm_eq_abs, sq_abs]; simp only [dotProduct, sq]
  have hinner : ∀ (j : Fin m) (u : EuclideanSpace ℝ (Fin dk)),
      inner ℝ (WithLp.toLp 2 (k j)) u = k j ⬝ᵥ u.ofLp := fun j u => by
    rw [PiLp.inner_apply]; simp only [RCLike.inner_apply, conj_trivial, dotProduct]
    exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  exact ⟨fun h u => by rw [hnorm u]; simpa only [hinner] using h u.ofLp,
    fun h u => by have hu := h (WithLp.toLp 2 u); rw [hnorm] at hu; simpa only [hinner] using hu⟩

/-- **Exact Quadratic Taylor Identity for Associative-Memory Least-Squares Loss:**
`F(z) = F(w) + ⟨∇F(w), z - w⟩ + (1/2) ∑_j ⟨k_j, z - w⟩²`. -/
theorem kaczmarzLoss_taylor_exact {dk m : ℕ} (k : Fin m → EuclideanSpace ℝ (Fin dk))
    (y : Fin m → ℝ) (w z : EuclideanSpace ℝ (Fin dk)) :
    kaczmarzLoss k y z = kaczmarzLoss k y w + inner ℝ (kaczmarzGrad k y w) (z - w) +
      (1 / 2 : ℝ) * ∑ j : Fin m, (inner ℝ (k j) (z - w)) ^ 2 := by
  unfold kaczmarzLoss kaczmarzGrad
  rw [sum_inner, Finset.sum_congr rfl fun j _ => real_inner_smul_left _ _ _]
  have hterm : ∀ j : Fin m, (inner ℝ (k j) z - y j) ^ 2 =
      (inner ℝ (k j) w - y j) ^ 2 + 2 * ((inner ℝ (k j) w - y j) * inner ℝ (k j) (z - w)) +
        (inner ℝ (k j) (z - w)) ^ 2 := fun j => by
    rw [show inner ℝ (k j) z - y j = (inner ℝ (k j) w - y j) + inner ℝ (k j) (z - w) by rw [inner_sub_right]; ring]
    ring
  rw [Finset.sum_congr rfl fun j _ => hterm j, Finset.sum_add_distrib, Finset.sum_add_distrib,
    ← Finset.mul_sum]
  ring

/-- **Full-Rank Key Frame Implies Exact Polyak–Łojasiewicz Inequality (`DeltaNetKaczmarzICL` Bridge):**
For any consistent targets `y_j = ⟨k_j, w*⟩`, a lower frame bound `c_min ‖u‖² ≤ ∑_j ⟨k_j, u⟩²`
implies exact `SatisfiesPL (kaczmarzLoss k y) (kaczmarzGrad k y) 0 c_min`! -/
theorem kaczmarz_frame_satisfies_pl {dk m : ℕ} (k : Fin m → EuclideanSpace ℝ (Fin dk))
    (wStar : EuclideanSpace ℝ (Fin dk)) {cmin : ℝ}
    (hframe : ∀ u : EuclideanSpace ℝ (Fin dk),
      cmin * ‖u‖ ^ 2 ≤ ∑ j : Fin m, (inner ℝ (k j) u) ^ 2) :
    SatisfiesPL (kaczmarzLoss k (fun j => inner ℝ (k j) wStar))
      (kaczmarzGrad k (fun j => inner ℝ (k j) wStar)) 0 cmin := fun w => by
  let y : Fin m → ℝ := fun j => inner ℝ (k j) wStar
  let S : ℝ := ∑ j : Fin m, (inner ℝ (k j) w - y j) ^ 2
  have hS_nn : 0 ≤ S := Finset.sum_nonneg fun _ _ => sq_nonneg _
  change cmin * ((1 / 2 : ℝ) * S - 0) ≤ (1 / 2 : ℝ) * ‖kaczmarzGrad k y w‖ ^ 2
  rw [sub_zero]
  by_cases hc : cmin ≤ 0
  · nlinarith [sq_nonneg ‖kaczmarzGrad k y w‖]
  · push Not at hc
    have hinner_grad : inner ℝ (kaczmarzGrad k y w) (w - wStar) = S := by
      unfold kaczmarzGrad; rw [sum_inner]
      exact Finset.sum_congr rfl fun j _ => by rw [real_inner_smul_left, inner_sub_right]; dsimp only [y]; ring
    have hcs_sq : S ^ 2 ≤ ‖kaczmarzGrad k y w‖ ^ 2 * ‖w - wStar‖ ^ 2 := by
      have := mul_self_le_mul_self hS_nn (hinner_grad ▸ real_inner_le_norm (kaczmarzGrad k y w) (w - wStar))
      linarith
    have hfr : cmin * ‖w - wStar‖ ^ 2 ≤ S := by
      rw [show S = ∑ j : Fin m, (inner ℝ (k j) (w - wStar)) ^ 2 from
        Finset.sum_congr rfl fun j _ => by rw [inner_sub_right]]
      exact hframe (w - wStar)
    have hprod : cmin * S ^ 2 ≤ ‖kaczmarzGrad k y w‖ ^ 2 * S := calc
      cmin * S ^ 2 ≤ cmin * (‖kaczmarzGrad k y w‖ ^ 2 * ‖w - wStar‖ ^ 2) := mul_le_mul_of_nonneg_left hcs_sq hc.le
      _ = ‖kaczmarzGrad k y w‖ ^ 2 * (cmin * ‖w - wStar‖ ^ 2) := by ring
      _ ≤ ‖kaczmarzGrad k y w‖ ^ 2 * S := mul_le_mul_of_nonneg_left hfr (sq_nonneg _)
    by_cases hS0 : S = 0
    · rw [hS0]; nlinarith [sq_nonneg ‖kaczmarzGrad k y w‖]
    · have hS_pos : 0 < S := lt_of_le_of_ne hS_nn (Ne.symm hS0)
      nlinarith

/-- **Frame–Kaczmarz Global PL Geometric Convergence (`DeltaNetKaczmarzICL` Bridge):**
For ANY consistent associative-memory key frame with frame bounds `0 < c_min` and `0 < c_max`:
1. `IsLSmooth (kaczmarzLoss k y) (kaczmarzGrad k y) c_max`;
2. `SatisfiesPL (kaczmarzLoss k y) (kaczmarzGrad k y) 0 c_min`;
3. optimal batch GD (`η = 1 / c_max`) converges globally at exact condition-number rate
   `(1 - c_min / c_max)^t * F(w_0)` → `0`! -/
theorem kaczmarz_frame_pl_geometric_convergence {dk m : ℕ}
    (k : Fin m → EuclideanSpace ℝ (Fin dk)) (wStar : EuclideanSpace ℝ (Fin dk))
    {cmin cmax : ℝ} (hcmin : 0 < cmin) (hcmax : 0 < cmax)
    (hlo : ∀ u : EuclideanSpace ℝ (Fin dk), cmin * ‖u‖ ^ 2 ≤ ∑ j : Fin m, (inner ℝ (k j) u) ^ 2)
    (hhi : ∀ u : EuclideanSpace ℝ (Fin dk), ∑ j : Fin m, (inner ℝ (k j) u) ^ 2 ≤ cmax * ‖u‖ ^ 2)
    (w₀ : EuclideanSpace ℝ (Fin dk)) :
    let y : Fin m → ℝ := fun j => inner ℝ (k j) wStar
    IsLSmooth (kaczmarzLoss k y) (kaczmarzGrad k y) cmax ∧
    SatisfiesPL (kaczmarzLoss k y) (kaczmarzGrad k y) 0 cmin ∧
    (∀ t : ℕ, kaczmarzLoss k y ((gdStep (kaczmarzGrad k y) (1 / cmax))^[t] w₀) ≤
      (1 - cmin / cmax) ^ t * kaczmarzLoss k y w₀) ∧
    Tendsto (fun t => kaczmarzLoss k y ((gdStep (kaczmarzGrad k y) (1 / cmax))^[t] w₀))
      atTop (nhds 0) := by
  intro y
  have hsmooth : IsLSmooth (kaczmarzLoss k y) (kaczmarzGrad k y) cmax := fun w z => by
    rw [kaczmarzLoss_taylor_exact k y w z]; linarith [hhi (z - w)]
  have hpl := kaczmarz_frame_satisfies_pl k wStar hlo
  have hmin : ∀ w, (0 : ℝ) ≤ kaczmarzLoss k y w := fun _ =>
    mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hconv := pl_optimal_step_geometric_convergence hsmooth hpl hmin hcmin hcmax w₀
  exact ⟨hsmooth, hpl, fun t => by simpa only [sub_zero] using hconv.1 t, hconv.2⟩

/-! ### Bridge 3B: `SpectralGraphExpansionHodge` Forced Sheaf Energy → Exact PL with Nonzero `H⁰` & `H¹` -/

/-- Forced cellular-sheaf disagreement energy `E_ω(φ) = (1/2) ‖δ₀ φ - ω‖²`. -/
noncomputable def sheafForcedEnergy {V E_g : Type*} [Fintype V] [Fintype E_g] {G : DirGraph V E_g}
    (F : CellularSheaf G) (ω : C1 F) (φ : C0 F) : ℝ :=
  (1 / 2 : ℝ) * ‖δ0 F φ - ω‖ ^ 2

/-- Exact gradient `∇E_ω(φ) = L_F φ - δ₀ᵀ ω` of the forced sheaf disagreement energy. -/
noncomputable def sheafForcedGrad {V E_g : Type*} [Fintype V] [Fintype E_g] {G : DirGraph V E_g}
    (F : CellularSheaf G) (ω : C1 F) (φ : C0 F) : C0 F :=
  sheafLaplacian F φ - δ0Adjoint F ω

/-- **Forced Sheaf Energy Satisfies Exact Smoothness & Polyak–Łojasiewicz Globally (Even with
Nonzero Gauge Kernel `H⁰ ≠ 0` and Nonzero Cohomology Floor `H¹ ≠ 0`!):**
For ANY cellular sheaf `F` with spectral gap `0 < λ₁ ≤ λ_max` on `(H⁰ F)ᗮ` and ANY Hodge-decomposed
target `ω = δ₀ φ* + h` (`h ∈ Harmonic1 F`):
1. `IsLSmooth (sheafForcedEnergy F ω) (sheafForcedGrad F ω) lmax`;
2. `SatisfiesPL (sheafForcedEnergy F ω) (sheafForcedGrad F ω) ((1 / 2) * ‖h‖ ^ 2) lmin`;
3. `forcedSheafStep F ω (1 / lmax)` converges geometrically at PL rate
   `(1 - lmin / lmax)^t` directly to the `CellularSheafObstruction` harmonic floor `(1/2) ‖h‖²`! -/
theorem sheaf_forced_energy_pl_unification {V E_g : Type*} [Fintype V] [Fintype E_g]
    {G : DirGraph V E_g} (F : CellularSheaf G) {lmin lmax : ℝ}
    (hl1 : 0 < lmin) (hle : lmin ≤ lmax)
    (hgap : ∀ ψ ∈ (H0 F)ᗮ,
      lmin * ‖ψ‖ ^ 2 ≤ inner ℝ ψ (sheafLaplacian F ψ) ∧
      inner ℝ ψ (sheafLaplacian F ψ) ≤ lmax * ‖ψ‖ ^ 2)
    {ω : C1 F} {φstar : C0 F} {h : C1 F}
    (hdecomp : ω = δ0 F φstar + h) (hh : h ∈ Harmonic1 F) (φ₀ : C0 F) :
    IsLSmooth (sheafForcedEnergy F ω) (sheafForcedGrad F ω) lmax ∧
    SatisfiesPL (sheafForcedEnergy F ω) (sheafForcedGrad F ω) ((1 / 2 : ℝ) * ‖h‖ ^ 2) lmin ∧
    (∀ t : ℕ, sheafForcedEnergy F ω ((forcedSheafStep F ω (1 / lmax))^[t] φ₀) -
        (1 / 2 : ℝ) * ‖h‖ ^ 2 ≤
      (1 - lmin / lmax) ^ t * (sheafForcedEnergy F ω φ₀ - (1 / 2 : ℝ) * ‖h‖ ^ 2)) ∧
    Tendsto (fun t => sheafForcedEnergy F ω ((forcedSheafStep F ω (1 / lmax))^[t] φ₀))
      atTop (nhds ((1 / 2 : ℝ) * ‖h‖ ^ 2)) := by
  have hlmax : 0 < lmax := lt_of_lt_of_le hl1 hle
  have hgrad_sub : ∀ φ : C0 F, sheafForcedGrad F ω φ = sheafLaplacian F (φ - φstar) := fun φ => by
    have hadj : δ0Adjoint F ω = sheafLaplacian F φstar := by
      rw [hdecomp, map_add, LinearMap.mem_ker.mp hh, add_zero]; rfl
    unfold sheafForcedGrad; rw [hadj, map_sub]
  have hsmooth : IsLSmooth (sheafForcedEnergy F ω) (sheafForcedGrad F ω) lmax := fun φ ψ => by
    unfold sheafForcedEnergy
    rw [show δ0 F ψ - ω = (δ0 F φ - ω) + δ0 F (ψ - φ) by rw [map_sub]; abel, norm_add_sq_real]
    have hinner : inner ℝ (δ0 F φ - ω) (δ0 F (ψ - φ)) = inner ℝ (sheafForcedGrad F ω φ) (ψ - φ) := by
      unfold sheafForcedGrad
      rw [real_inner_comm, ← LinearMap.adjoint_inner_right (δ0 F) (ψ - φ) (δ0 F φ - ω), real_inner_comm]
      change inner ℝ (δ0Adjoint F (δ0 F φ - ω)) (ψ - φ) = _; rw [map_sub]; rfl
    have hub : ‖δ0 F (ψ - φ)‖ ^ 2 ≤ lmax * ‖ψ - φ‖ ^ 2 := by
      rw [← (sheafLaplacian_psd F (ψ - φ)).1, inner_sheafLaplacian_eq_sum_eigenbasis,
        norm_sq_eq_sum_eigenbasis F (ψ - φ), Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      by_cases hμ : sheafEigenvalues F i = 0
      · rw [hμ, zero_mul]; exact mul_nonneg hlmax.le (sq_nonneg _)
      · exact mul_le_mul_of_nonneg_right (sheafEigenvalues_bounds_of_spectral_gap F hgap hμ).2 (sq_nonneg _)
    linarith
  have hpl : SatisfiesPL (sheafForcedEnergy F ω) (sheafForcedGrad F ω) ((1 / 2 : ℝ) * ‖h‖ ^ 2) lmin := fun φ => by
    unfold sheafForcedEnergy
    have hdiff_e : (1 / 2 : ℝ) * ‖δ0 F φ - ω‖ ^ 2 - (1 / 2 : ℝ) * ‖h‖ ^ 2 = (1 / 2 : ℝ) * ‖δ0 F (φ - φstar)‖ ^ 2 := by
      rw [norm_sub_rev (δ0 F φ) ω, (sheaf_hodge_min_l2 F hdecomp hh φ).1,
        show ‖δ0 F (φstar - φ)‖ = ‖δ0 F (φ - φstar)‖ by rw [show φstar - φ = -(φ - φstar) by abel, map_neg, norm_neg]]
      ring
    rw [hdiff_e, hgrad_sub φ, ← (sheafLaplacian_psd F (φ - φstar)).1, inner_sheafLaplacian_eq_sum_eigenbasis,
      norm_sq_eq_sum_eigenbasis F (sheafLaplacian F (φ - φstar))]
    have hsum_le : lmin * (∑ i : Fin (Module.finrank ℝ (C0 F)),
          sheafEigenvalues F i * ((sheafEigenbasis F).repr (φ - φstar) i) ^ 2) ≤
        ∑ i : Fin (Module.finrank ℝ (C0 F)), ((sheafEigenbasis F).repr (sheafLaplacian F (φ - φstar)) i) ^ 2 := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      rw [sheafLaplacian_repr_eigenbasis, mul_pow]
      by_cases hμ : sheafEigenvalues F i = 0
      · simp [hμ]
      · have hb := sheafEigenvalues_bounds_of_spectral_gap F hgap hμ
        have hsq : lmin * sheafEigenvalues F i ≤ (sheafEigenvalues F i) ^ 2 := by
          nlinarith [sheafEigenvalues_nonneg F i]
        linarith [mul_le_mul_of_nonneg_right hsq (sq_nonneg ((sheafEigenbasis F).repr (φ - φstar) i))]
    linarith
  have hmin : ∀ φ : C0 F, (1 / 2 : ℝ) * ‖h‖ ^ 2 ≤ sheafForcedEnergy F ω φ := fun φ => by
    unfold sheafForcedEnergy; rw [norm_sub_rev, (sheaf_hodge_min_l2 F hdecomp hh φ).1]
    linarith [sq_nonneg ‖δ0 F (φstar - φ)‖]
  have hconv := pl_optimal_step_geometric_convergence hsmooth hpl hmin hl1 hlmax φ₀
  exact ⟨hsmooth, hpl, hconv.1, hconv.2⟩

end PolyakLojasiewicz

end SequenceOptim.Training.StochasticGradientNoiseEscape
