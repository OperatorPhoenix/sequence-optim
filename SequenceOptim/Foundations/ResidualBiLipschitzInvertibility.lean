import Mathlib
import SequenceOptim.Foundations.ReadoutConvexityLinear
import SequenceOptim.Foundations.ReadoutConvexityPreNorm
import SequenceOptim.Foundations.ReadoutConvexityShell
import SequenceOptim.Foundations.ReadoutConvexityBiased
import SequenceOptim.Foundations.AttentionIntrinsicGauge

/-!
# Residual Block Bi-Lipschitz Invertibility, Pre-Norm Certificates & Zero-Collision Quantization

Machine-checked, `0 sorry` formalization of Banach bi-Lipschitz residual invertibility,
deterministic Pre-Norm Transformer weight-norm and exterior-shell invertibility certificates,
attention-sink radial Lipschitz damping, and exact zero-collision thresholds for quantized
deep hidden states.

## Literature Attribution & Exact Edge (`#270`)

- **Banach i-ResNet / Bi-Lipschitz residual blocks (classical foundation):**
  Behrmann et al. (ICML 2019, *Invertible Residual Networks*) and Wang et al.
  (`arXiv:2402.01344`, *BiLipNet*) establish the `Lip(f) < 1` Banach contraction invertibility
  criterion for residual blocks `B(x) = x + f(x)` and bi-Lipschitz envelopes. Section 1–2 give
  the first `0 sorry` Lean 4 formalization on arbitrary normed / Banach spaces, including
  explicit fixed-point convergence rates, heterogeneous depth-`d` conditioning cones, and exact
  sharpness collapse at `L = 1`.
- **Deterministic Pre-Norm Transformer Invertibility (`ReadoutConvexity` × `AttentionIntrinsicGauge`):**
  Nikolaou et al. (`arXiv:2510.15511`, *Language Models are Injective and Hence Invertible*)
  prove almost-sure injectivity on discrete prompts, while *Lipschitz Continuous Transformers*
  (`arXiv:2602.15503`) studies continuous Lipschitz control. Section 3 bridges directly to
  `SequenceOptim.DecisionContracts.ReadoutConvexity` (`normVec_global_lipschitz`, `normVec_two_point_lipschitz`)
  and `SequenceOptim.Foundations.AttentionIntrinsicGauge` (`sink_output_radial_scaling`,
  `qkLogits_gl_gauge_invariant`) to obtain:
  1. a **zero-exception deterministic global invertibility certificate** `M < √ε`;
  2. a strictly stronger **exterior-shell injectivity certificate** `M < √(ε + R² / D)` on
     `{x | R ≤ ‖x‖}` (active even when `M ≥ √ε` near the origin);
  3. **attention-sink radial Lipschitz damping** (`(1 - A_sink) * M_v < √ε`) and `GL(d_k)`
     `QK`-gauge invariance of residual block bi-Lipschitz constants.
- **Zero-Collision Quantized Hidden States (Section 4):**
  Proves the exact Euclidean separation threshold `‖x - y‖ > Δ √n / ∏_ℓ (1 - L_ℓ)` guaranteeing
  zero hidden-state collisions under any coordinatewise `Δ`-quantizer, together with an explicit
  **zero-slack sharpness witness** showing collision occurs identically at `‖x - y‖ = Δ √n / (1 - L)^d`.

Extent: pure `NO DATA` / `law` (arbitrary normed / Banach / inner-product spaces `E`, arbitrary
finite index types `K, Q, D`, arbitrary dimension `n : ℕ`, symbolic parameters `D, ε, L, M, R, Δ`;
zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Foundations.ResidualBiLipschitzInvertibility

open scoped BigOperators Matrix
open Finset
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity
open SequenceOptim.Foundations.ReadoutConvexityLinear
open SequenceOptim.Foundations.ReadoutConvexityPreNorm
open SequenceOptim.Foundations.ReadoutConvexityShell
open SequenceOptim.Foundations.ReadoutConvexityBiased
open SequenceOptim.Foundations.AttentionIntrinsicGauge

/-! ## Section 1: Banach Single-Block Bi-Lipschitz Homeomorphism & `L = 1` Sharpness -/

section SingleBlock

variable {E : Type*} [NormedAddCommGroup E]

/-- Residual block `B(x) = x + f(x)`. -/
def resBlock (f : E → E) (x : E) : E :=
  x + f x

/-- **Two-Sided Bi-Lipschitz Residual Envelope (Behrmann 2019 / BiLipNet `2402.01344`):**
for ANY `L`-Lipschitz residual branch `f : E → E`,
`(1 - L) * ‖x - y‖ ≤ ‖B(x) - B(y)‖ ≤ (1 + L) * ‖x - y‖`. -/
theorem resBlock_bilipschitz {f : E → E} {L : ℝ}
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ L * ‖x - y‖) (x y : E) :
    (1 - L) * ‖x - y‖ ≤ ‖resBlock f x - resBlock f y‖ ∧
      ‖resBlock f x - resBlock f y‖ ≤ (1 + L) * ‖x - y‖ := by
  have hdiff : resBlock f x - resBlock f y = (x - y) + (f x - f y) := by
    unfold resBlock
    abel
  rw [hdiff]
  have hf := hLip x y
  constructor
  · have htri : ‖x - y‖ - ‖f x - f y‖ ≤ ‖(x - y) + (f x - f y)‖ := by
      have h := norm_sub_norm_le (x - y) (-(f x - f y))
      rw [sub_neg_eq_add, norm_neg] at h
      exact h
    linarith
  · have htri : ‖(x - y) + (f x - f y)‖ ≤ ‖x - y‖ + ‖f x - f y‖ := norm_add_le _ _
    linarith

/-- **Global Injectivity of Contractive Residual Blocks (`L < 1`):**
works on EVERY normed additive group `E` (no completeness required). -/
theorem resBlock_injective {f : E → E} {L : ℝ} (hL1 : L < 1)
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ L * ‖x - y‖) :
    Function.Injective (resBlock f) := by
  intro x y hxy
  have hlo := (resBlock_bilipschitz hLip x y).1
  rw [hxy, sub_self, norm_zero] at hlo
  have hpos : 0 < 1 - L := sub_pos.mpr hL1
  have hnorm0 : ‖x - y‖ ≤ 0 := nonpos_of_mul_nonpos_right hlo hpos
  exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm hnorm0 (norm_nonneg _)))

/-- **Inverse Bi-Lipschitz Bounds (Relational Form):**
for any `x, y : E` and `L < 1`, `‖x - y‖ ≤ (1 - L)⁻¹ * ‖B(x) - B(y)‖` and
`(1 + L)⁻¹ * ‖B(x) - B(y)‖ ≤ ‖x - y‖` (when `0 ≤ L`). -/
theorem resBlock_inv_bounds {f : E → E} {L : ℝ} (hL0 : 0 ≤ L) (hL1 : L < 1)
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ L * ‖x - y‖) (x y : E) :
    (1 + L)⁻¹ * ‖resBlock f x - resBlock f y‖ ≤ ‖x - y‖ ∧
      ‖x - y‖ ≤ (1 - L)⁻¹ * ‖resBlock f x - resBlock f y‖ := by
  obtain ⟨hlo, hhi⟩ := resBlock_bilipschitz hLip x y
  have hpos_lo : 0 < 1 - L := sub_pos.mpr hL1
  have hpos_hi : 0 < 1 + L := by linarith
  constructor
  · rw [inv_mul_le_iff₀ hpos_hi]
    exact hhi
  · rw [le_inv_mul_iff₀ hpos_lo]
    exact hlo

/-- **Banach Fixed-Point Bijectivity (i-ResNet Theorem, Behrmann et al. ICML 2019):**
on any complete normed space (`CompleteSpace E`), `0 ≤ L < 1` guarantees `B(x) = x + f(x)` is
globally **bijective** (exact inverse exists everywhere via `ContractingWith`). -/
theorem resBlock_bijective_of_complete [CompleteSpace E] {f : E → E} {L : ℝ}
    (hL0 : 0 ≤ L) (hL1 : L < 1)
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ L * ‖x - y‖) :
    Function.Bijective (resBlock f) := by
  refine ⟨resBlock_injective hL1 hLip, ?_⟩
  intro y
  let g : E → E := fun x => y - f x
  have hLip_g : LipschitzWith ⟨L, hL0⟩ g := by
    refine LipschitzWith.of_dist_le_mul fun a b => ?_
    rw [dist_eq_norm, dist_eq_norm]
    show ‖(y - f a) - (y - f b)‖ ≤ L * ‖a - b‖
    have hsub : (y - f a) - (y - f b) = -(f a - f b) := by abel
    rw [hsub, norm_neg]
    exact hLip a b
  have hContr : ContractingWith ⟨L, hL0⟩ g := ⟨hL1, hLip_g⟩
  obtain ⟨x, hx_fix, _, _⟩ := hContr.exists_fixedPoint y (edist_ne_top y (g y))
  refine ⟨x, ?_⟩
  have hgx : y - f x = x := hx_fix
  unfold resBlock
  exact (sub_eq_iff_eq_add.mp hgx).symm

/-- **Global Bi-Lipschitz Inverse Existence on Banach Spaces:**
there exists an exact two-sided inverse `B⁻¹ : E → E` satisfying
`(1 + L)⁻¹ * ‖y₁ - y₂‖ ≤ ‖B⁻¹(y₁) - B⁻¹(y₂)‖ ≤ (1 - L)⁻¹ * ‖y₁ - y₂‖`. -/
theorem resBlock_bilipschitz_inverse [CompleteSpace E] {f : E → E} {L : ℝ}
    (hL0 : 0 ≤ L) (hL1 : L < 1)
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ L * ‖x - y‖) :
    ∃ inv : E → E,
      (∀ x : E, inv (resBlock f x) = x) ∧
      (∀ y : E, resBlock f (inv y) = y) ∧
      (∀ y₁ y₂ : E, (1 + L)⁻¹ * ‖y₁ - y₂‖ ≤ ‖inv y₁ - inv y₂‖ ∧
        ‖inv y₁ - inv y₂‖ ≤ (1 - L)⁻¹ * ‖y₁ - y₂‖) := by
  have hbij := resBlock_bijective_of_complete hL0 hL1 hLip
  let e := Equiv.ofBijective (resBlock f) hbij
  refine ⟨e.symm, fun x => e.symm_apply_apply x, fun y => e.apply_symm_apply y, ?_⟩
  intro y₁ y₂
  have h := resBlock_inv_bounds hL0 hL1 hLip (e.symm y₁) (e.symm y₂)
  have h1 : resBlock f (e.symm y₁) = y₁ := e.apply_symm_apply y₁
  have h2 : resBlock f (e.symm y₂) = y₂ := e.apply_symm_apply y₂
  rwa [h1, h2] at h

/-- **Geometric Convergence Rate of i-ResNet Fixed-Point Inversion:**
iterating `x_{n+1} = y - f(x_n)` from any seed `x₀` converges to the true preimage `x*`
(`B(x*) = y`) at exact geometric rate `‖x_n - x*‖ ≤ L^n * ‖x₀ - x*‖`. -/
theorem resBlock_fixed_point_error_bound {f : E → E} {L : ℝ} (hL0 : 0 ≤ L)
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ L * ‖x - y‖)
    {xStar y : E} (hfix : resBlock f xStar = y) (x₀ : E) (n : ℕ) :
    ‖(fun z => y - f z)^[n] x₀ - xStar‖ ≤ L ^ n * ‖x₀ - xStar‖ := by
  have hstep : ∀ z : E, (y - f z) - xStar = -(f z - f xStar) := by
    intro z
    rw [← hfix]
    unfold resBlock
    abel
  induction n with
  | zero =>
    simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', hstep, norm_neg, pow_succ', mul_assoc]
    exact le_trans (hLip _ xStar) (mul_le_mul_of_nonneg_left ih hL0)

/-- **Sharp Optimality at `L = 1` (Complete Rank-0 Collapse Witness):**
at the critical threshold `L = 1`, `f(x) = -x` is `1`-Lipschitz yet `B(x) = x + (-x) = 0`
collapses the entire space to `0` and fails injectivity on every nontrivial normed space. -/
theorem resBlock_sharp_collapse_at_one {v : E} (hv : v ≠ 0) :
    (∀ x y : E, ‖(-x) - (-y)‖ ≤ (1 : ℝ) * ‖x - y‖) ∧
      (∀ x : E, resBlock (fun z => -z) x = 0) ∧
      ¬ Function.Injective (resBlock (fun z : E => -z)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro x y
    have h : (-x) - (-y) = -(x - y) := by abel
    rw [h, norm_neg, one_mul]
  · intro x
    exact add_neg_cancel x
  · intro hinj
    have h0 : resBlock (fun z : E => -z) v = resBlock (fun z : E => -z) 0 := by
      simp [resBlock]
    exact hv (hinj h0)

end SingleBlock

/-! ## Section 2: Depth-`d` Homogeneous & Heterogeneous Residual Stack Conditioning Cone -/

section DepthCone

variable {E : Type*} [NormedAddCommGroup E]

/-- Sequential composition of a list of residual blocks `[f₁, …, f_d]` (`x ↦ B_d(⋯ B_1(x) ⋯)`). -/
def evalResStack : List (E → E) → E → E
  | [], x => x
  | f :: fs, x => evalResStack fs (resBlock f x)

/-- Lower bi-Lipschitz product `∏_ℓ (1 - L_ℓ)` across a heterogeneous depth-`d` stack. -/
def prodLower (Ls : List ℝ) : ℝ :=
  (Ls.map (fun L => 1 - L)).prod

/-- Upper bi-Lipschitz product `∏_ℓ (1 + L_ℓ)` across a heterogeneous depth-`d` stack. -/
def prodUpper (Ls : List ℝ) : ℝ :=
  (Ls.map (fun L => 1 + L)).prod

theorem prodLower_nonneg : ∀ {Ls : List ℝ}, (∀ L ∈ Ls, L ≤ 1) → 0 ≤ prodLower Ls
  | [], _ => by simp [prodLower]
  | L :: Ls, h => by
    simp only [prodLower, List.map_cons, List.prod_cons]
    have h1 : 0 ≤ 1 - L := sub_nonneg.mpr (h L (List.mem_cons_self ..))
    have h2 : 0 ≤ prodLower Ls := prodLower_nonneg (fun a ha => h a (List.mem_cons_of_mem L ha))
    exact mul_nonneg h1 h2

theorem prodLower_pos : ∀ {Ls : List ℝ}, (∀ L ∈ Ls, L < 1) → 0 < prodLower Ls
  | [], _ => by simp [prodLower]
  | L :: Ls, h => by
    simp only [prodLower, List.map_cons, List.prod_cons]
    have h1 : 0 < 1 - L := sub_pos.mpr (h L (List.mem_cons_self ..))
    have h2 : 0 < prodLower Ls := prodLower_pos (fun a ha => h a (List.mem_cons_of_mem L ha))
    exact mul_pos h1 h2

theorem prodUpper_nonneg : ∀ {Ls : List ℝ}, (∀ L ∈ Ls, 0 ≤ L) → 0 ≤ prodUpper Ls
  | [], _ => by simp [prodUpper]
  | L :: Ls, h => by
    simp only [prodUpper, List.map_cons, List.prod_cons]
    have h1 : 0 ≤ 1 + L := by linarith [h L (List.mem_cons_self ..)]
    have h2 : 0 ≤ prodUpper Ls := prodUpper_nonneg (fun a ha => h a (List.mem_cons_of_mem L ha))
    exact mul_nonneg h1 h2

/-- **Homogeneous Depth-`d` Bi-Lipschitz Conditioning Cone:**
for `0 ≤ L ≤ 1` and any `d : ℕ`,
`(1 - L)^d * ‖x - y‖ ≤ ‖B^d(x) - B^d(y)‖ ≤ (1 + L)^d * ‖x - y‖`. -/
theorem resBlock_iterate_bilipschitz {f : E → E} {L : ℝ}
    (hL0 : 0 ≤ L) (hL1 : L ≤ 1)
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ L * ‖x - y‖) (d : ℕ) (x y : E) :
    (1 - L) ^ d * ‖x - y‖ ≤ ‖(resBlock f)^[d] x - (resBlock f)^[d] y‖ ∧
      ‖(resBlock f)^[d] x - (resBlock f)^[d] y‖ ≤ (1 + L) ^ d * ‖x - y‖ := by
  induction d with
  | zero =>
    simp
  | succ k ih =>
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
    obtain ⟨hlo, hhi⟩ := resBlock_bilipschitz hLip ((resBlock f)^[k] x) ((resBlock f)^[k] y)
    have h1L : 0 ≤ 1 - L := sub_nonneg.mpr hL1
    have h1Lp : 0 ≤ 1 + L := by linarith
    constructor
    · calc (1 - L) ^ (k + 1) * ‖x - y‖
          = (1 - L) * ((1 - L) ^ k * ‖x - y‖) := by rw [pow_succ', mul_assoc]
        _ ≤ (1 - L) * ‖(resBlock f)^[k] x - (resBlock f)^[k] y‖ :=
            mul_le_mul_of_nonneg_left ih.1 h1L
        _ ≤ ‖resBlock f ((resBlock f)^[k] x) - resBlock f ((resBlock f)^[k] y)‖ := hlo
    · calc ‖resBlock f ((resBlock f)^[k] x) - resBlock f ((resBlock f)^[k] y)‖
          ≤ (1 + L) * ‖(resBlock f)^[k] x - (resBlock f)^[k] y‖ := hhi
        _ ≤ (1 + L) * ((1 + L) ^ k * ‖x - y‖) :=
            mul_le_mul_of_nonneg_left ih.2 h1Lp
        _ = (1 + L) ^ (k + 1) * ‖x - y‖ := by rw [pow_succ', mul_assoc]

/-- Homogeneous depth-`d` Banach bijectivity on complete spaces (`0 ≤ L < 1`). -/
theorem resBlock_iterate_bijective [CompleteSpace E] {f : E → E} {L : ℝ}
    (hL0 : 0 ≤ L) (hL1 : L < 1)
    (hLip : ∀ x y : E, ‖f x - f y‖ ≤ L * ‖x - y‖) (d : ℕ) :
    Function.Bijective ((resBlock f)^[d]) := by
  have hbij := resBlock_bijective_of_complete hL0 hL1 hLip
  induction d with
  | zero => exact Function.bijective_id
  | succ k ih =>
    rw [Function.iterate_succ']
    exact hbij.comp ih

/-- **Heterogeneous Depth-`d` Bi-Lipschitz Conditioning Cone:**
for any sequence of blocks `(f_ℓ, L_ℓ)` with `0 ≤ L_ℓ ≤ 1`,
`(∏_ℓ (1 - L_ℓ)) * ‖x - y‖ ≤ ‖evalResStack fs x - evalResStack fs y‖ ≤ (∏_ℓ (1 + L_ℓ)) * ‖x - y‖`. -/
theorem evalResStack_heterogeneous_bilipschitz :
    ∀ (blocks : List ((E → E) × ℝ)),
      (∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 ≤ 1 ∧ ∀ x y : E, ‖p.1 x - p.1 y‖ ≤ p.2 * ‖x - y‖) →
      ∀ x y : E,
        prodLower (blocks.map Prod.snd) * ‖x - y‖ ≤
          ‖evalResStack (blocks.map Prod.fst) x - evalResStack (blocks.map Prod.fst) y‖ ∧
        ‖evalResStack (blocks.map Prod.fst) x - evalResStack (blocks.map Prod.fst) y‖ ≤
          prodUpper (blocks.map Prod.snd) * ‖x - y‖
  | [], _, x, y => by
    simp [evalResStack, prodLower, prodUpper]
  | (f, L) :: rest, hblocks, x, y => by
    have hhead := hblocks (f, L) (List.mem_cons_self ..)
    have hrest : ∀ p ∈ rest, 0 ≤ p.2 ∧ p.2 ≤ 1 ∧ ∀ a b : E, ‖p.1 a - p.1 b‖ ≤ p.2 * ‖a - b‖ :=
      fun p hp => hblocks p (List.mem_cons_of_mem (f, L) hp)
    obtain ⟨hstep_lo, hstep_hi⟩ := resBlock_bilipschitz hhead.2.2 x y
    obtain ⟨hih_lo, hih_hi⟩ :=
      evalResStack_heterogeneous_bilipschitz rest hrest (resBlock f x) (resBlock f y)
    have hlo_nn : 0 ≤ prodLower (rest.map Prod.snd) :=
      prodLower_nonneg (by
        intro a ha
        rcases List.mem_map.mp ha with ⟨p, hp, rfl⟩
        exact (hrest p hp).2.1)
    have hhi_nn : 0 ≤ prodUpper (rest.map Prod.snd) :=
      prodUpper_nonneg (by
        intro a ha
        rcases List.mem_map.mp ha with ⟨p, hp, rfl⟩
        exact (hrest p hp).1)
    simp only [List.map_cons, evalResStack, prodLower, prodUpper, List.prod_cons]
    constructor
    · calc (1 - L) * prodLower (rest.map Prod.snd) * ‖x - y‖
          = prodLower (rest.map Prod.snd) * ((1 - L) * ‖x - y‖) := by ring
        _ ≤ prodLower (rest.map Prod.snd) * ‖resBlock f x - resBlock f y‖ :=
            mul_le_mul_of_nonneg_left hstep_lo hlo_nn
        _ ≤ ‖evalResStack (rest.map Prod.fst) (resBlock f x) -
              evalResStack (rest.map Prod.fst) (resBlock f y)‖ := hih_lo
    · calc ‖evalResStack (rest.map Prod.fst) (resBlock f x) -
              evalResStack (rest.map Prod.fst) (resBlock f y)‖
          ≤ prodUpper (rest.map Prod.snd) * ‖resBlock f x - resBlock f y‖ := hih_hi
        _ ≤ prodUpper (rest.map Prod.snd) * ((1 + L) * ‖x - y‖) :=
            mul_le_mul_of_nonneg_left hstep_hi hhi_nn
        _ = (1 + L) * prodUpper (rest.map Prod.snd) * ‖x - y‖ := by ring

/-- **Heterogeneous Depth-`d` Global Injectivity (`∀ ℓ, L_ℓ < 1`):**
works on EVERY normed space `E` without completeness. -/
theorem evalResStack_heterogeneous_injective (blocks : List ((E → E) × ℝ))
    (hblocks : ∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 < 1 ∧ ∀ x y : E, ‖p.1 x - p.1 y‖ ≤ p.2 * ‖x - y‖) :
    Function.Injective (evalResStack (blocks.map Prod.fst)) := by
  intro x y hxy
  have hle : ∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 ≤ 1 ∧ ∀ a b : E, ‖p.1 a - p.1 b‖ ≤ p.2 * ‖a - b‖ :=
    fun p hp => ⟨(hblocks p hp).1, (hblocks p hp).2.1.le, (hblocks p hp).2.2⟩
  have hlo := (evalResStack_heterogeneous_bilipschitz blocks hle x y).1
  rw [hxy, sub_self, norm_zero] at hlo
  have hpos : 0 < prodLower (blocks.map Prod.snd) :=
    prodLower_pos (by
      intro a ha
      rcases List.mem_map.mp ha with ⟨p, hp, rfl⟩
      exact (hblocks p hp).2.1)
  have hnorm0 : ‖x - y‖ ≤ 0 := nonpos_of_mul_nonpos_right hlo hpos
  exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm hnorm0 (norm_nonneg _)))

/-- **Heterogeneous Depth-`d` Banach Bijectivity on Complete Spaces (`∀ ℓ, 0 ≤ L_ℓ < 1`).** -/
theorem evalResStack_heterogeneous_bijective [CompleteSpace E] :
    ∀ (blocks : List ((E → E) × ℝ)),
      (∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 < 1 ∧ ∀ x y : E, ‖p.1 x - p.1 y‖ ≤ p.2 * ‖x - y‖) →
      Function.Bijective (evalResStack (blocks.map Prod.fst))
  | [], _ => Function.bijective_id
  | (f, L) :: rest, hblocks => by
    have hhead := hblocks (f, L) (List.mem_cons_self ..)
    have hrest : ∀ p ∈ rest, 0 ≤ p.2 ∧ p.2 < 1 ∧ ∀ a b : E, ‖p.1 a - p.1 b‖ ≤ p.2 * ‖a - b‖ :=
      fun p hp => hblocks p (List.mem_cons_of_mem (f, L) hp)
    have hf := resBlock_bijective_of_complete hhead.1 hhead.2.1 hhead.2.2
    have hfs := evalResStack_heterogeneous_bijective rest hrest
    exact hfs.comp hf

/-- **Depth-`d` Conditioning Ratio Bound:**
for any two distinct pairs `(x₁, y₁)` and `(x₂, y₂)` with `‖x₁ - y₁‖ = ‖x₂ - y₂‖ > 0`,
a heterogeneous residual stack distorts their separation ratio by at most
`prodUpper / prodLower = ∏_ℓ ((1 + L_ℓ) / (1 - L_ℓ))`. -/
theorem evalResStack_condition_ratio_le (blocks : List ((E → E) × ℝ))
    (hblocks : ∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 < 1 ∧ ∀ x y : E, ‖p.1 x - p.1 y‖ ≤ p.2 * ‖x - y‖)
    {x₁ y₁ x₂ y₂ : E} (heq : ‖x₁ - y₁‖ = ‖x₂ - y₂‖) :
    prodLower (blocks.map Prod.snd) *
        ‖evalResStack (blocks.map Prod.fst) x₁ - evalResStack (blocks.map Prod.fst) y₁‖ ≤
      prodUpper (blocks.map Prod.snd) *
        ‖evalResStack (blocks.map Prod.fst) x₂ - evalResStack (blocks.map Prod.fst) y₂‖ := by
  have hle : ∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 ≤ 1 ∧ ∀ a b : E, ‖p.1 a - p.1 b‖ ≤ p.2 * ‖a - b‖ :=
    fun p hp => ⟨(hblocks p hp).1, (hblocks p hp).2.1.le, (hblocks p hp).2.2⟩
  have h1 := (evalResStack_heterogeneous_bilipschitz blocks hle x₁ y₁).2
  have h2 := (evalResStack_heterogeneous_bilipschitz blocks hle x₂ y₂).1
  have hlo_nn : 0 ≤ prodLower (blocks.map Prod.snd) :=
    prodLower_nonneg (by
      intro a ha
      rcases List.mem_map.mp ha with ⟨p, hp, rfl⟩
      exact (hle p hp).2.1)
  have hhi_nn : 0 ≤ prodUpper (blocks.map Prod.snd) :=
    prodUpper_nonneg (by
      intro a ha
      rcases List.mem_map.mp ha with ⟨p, hp, rfl⟩
      exact (hle p hp).1)
  calc prodLower (blocks.map Prod.snd) *
          ‖evalResStack (blocks.map Prod.fst) x₁ - evalResStack (blocks.map Prod.fst) y₁‖
      ≤ prodLower (blocks.map Prod.snd) * (prodUpper (blocks.map Prod.snd) * ‖x₁ - y₁‖) :=
        mul_le_mul_of_nonneg_left h1 hlo_nn
    _ = prodUpper (blocks.map Prod.snd) * (prodLower (blocks.map Prod.snd) * ‖x₂ - y₂‖) := by
        rw [heq]; ring
    _ ≤ prodUpper (blocks.map Prod.snd) *
          ‖evalResStack (blocks.map Prod.fst) x₂ - evalResStack (blocks.map Prod.fst) y₂‖ :=
        mul_le_mul_of_nonneg_left h2 hhi_nn

end DepthCone

/-! ## Section 3: Deterministic Pre-Norm Transformer Invertibility Certificates -/

section PreNormCertificates

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Pre-Norm residual block `B(x) = x + h(normVec D eps x)` wired to `ReadoutConvexity.normVec`. -/
noncomputable def prenormResBlock (D eps : ℝ) (h : E → E) (x : E) : E :=
  resBlock (fun z => h (normVec D eps z)) x

/-- The normalized activation `normVec D eps z` always lands inside the closed ball of radius
`√D` (`‖normVec D eps z‖ ≤ √D`) for `D > 0` and `eps > 0`. -/
theorem norm_normVec_le_sqrt {D eps : ℝ} (hD : 0 < D) (heps : 0 < eps) (z : E) :
    ‖normVec D eps z‖ ≤ Real.sqrt D := by
  have hlt := normVec_norm_sq_lt_D hD heps z
  have hsq : ‖normVec D eps z‖ ^ 2 ≤ (Real.sqrt D) ^ 2 := by
    rw [Real.sq_sqrt hD.le]
    exact hlt.le
  nlinarith [norm_nonneg (normVec D eps z), Real.sqrt_nonneg D]

/-- Global Lipschitz constant `M / √ε` of a Pre-Norm sublayer `h ∘ normVec D eps`, requiring `h`
to be `M`-Lipschitz only on the closed ball `{a : E | ‖a‖ ≤ √D}` (the image bound of `normVec`). -/
theorem prenorm_sublayer_global_lipschitz_of_ball_lip {D eps M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M)
    (hLip : ∀ a b : E, ‖a‖ ≤ Real.sqrt D → ‖b‖ ≤ Real.sqrt D → ‖h a - h b‖ ≤ M * ‖a - b‖)
    (x y : E) :
    ‖h (normVec D eps x) - h (normVec D eps y)‖ ≤ (M / Real.sqrt eps) * ‖x - y‖ := by
  calc ‖h (normVec D eps x) - h (normVec D eps y)‖
      ≤ M * ‖normVec D eps x - normVec D eps y‖ :=
        hLip _ _ (norm_normVec_le_sqrt hD heps x) (norm_normVec_le_sqrt hD heps y)
    _ ≤ M * (‖x - y‖ / Real.sqrt eps) :=
        mul_le_mul_of_nonneg_left (normVec_global_lipschitz hD heps x y) hM0
    _ = (M / Real.sqrt eps) * ‖x - y‖ := by ring

/-- Global Lipschitz constant of a Pre-Norm sublayer `h ∘ normVec D eps`: `M / √ε`. -/
theorem prenorm_sublayer_global_lipschitz {D eps M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M)
    (hLip : ∀ x y : E, ‖h x - h y‖ ≤ M * ‖x - y‖) (x y : E) :
    ‖h (normVec D eps x) - h (normVec D eps y)‖ ≤ (M / Real.sqrt eps) * ‖x - y‖ :=
  prenorm_sublayer_global_lipschitz_of_ball_lip hD heps hM0 (fun a b _ _ => hLip a b) x y

/-- Global Pre-Norm residual bi-Lipschitz envelope assuming `h` is `M`-Lipschitz only on the
closed ball `{a : E | ‖a‖ ≤ √D}`. -/
theorem prenormResBlock_global_bilipschitz_of_ball_lip {D eps M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M)
    (hLip : ∀ a b : E, ‖a‖ ≤ Real.sqrt D → ‖b‖ ≤ Real.sqrt D → ‖h a - h b‖ ≤ M * ‖a - b‖)
    (x y : E) :
    (1 - M / Real.sqrt eps) * ‖x - y‖ ≤
        ‖prenormResBlock D eps h x - prenormResBlock D eps h y‖ ∧
      ‖prenormResBlock D eps h x - prenormResBlock D eps h y‖ ≤
        (1 + M / Real.sqrt eps) * ‖x - y‖ :=
  resBlock_bilipschitz (prenorm_sublayer_global_lipschitz_of_ball_lip hD heps hM0 hLip) x y

/-- **Global Pre-Norm Residual Bi-Lipschitz Envelope (`ReadoutConvexity` bridge):**
`(1 - M / √ε) * ‖x - y‖ ≤ ‖B(x) - B(y)‖ ≤ (1 + M / √ε) * ‖x - y‖`. -/
theorem prenormResBlock_global_bilipschitz {D eps M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M)
    (hLip : ∀ x y : E, ‖h x - h y‖ ≤ M * ‖x - y‖) (x y : E) :
    (1 - M / Real.sqrt eps) * ‖x - y‖ ≤
        ‖prenormResBlock D eps h x - prenormResBlock D eps h y‖ ∧
      ‖prenormResBlock D eps h x - prenormResBlock D eps h y‖ ≤
        (1 + M / Real.sqrt eps) * ‖x - y‖ :=
  resBlock_bilipschitz (prenorm_sublayer_global_lipschitz hD heps hM0 hLip) x y

/-- **Deterministic Global Pre-Norm Invertibility Certificate (Injective Form):**
whenever `M < √ε`, `x ↦ x + h(normVec D eps x)` is **globally injective** on every inner-product
space `E` (zero-exception deterministic upgrade of almost-sure injectivity `2510.15511`). -/
theorem prenormResBlock_global_injective {D eps M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M) (hM : M < Real.sqrt eps)
    (hLip : ∀ x y : E, ‖h x - h y‖ ≤ M * ‖x - y‖) :
    Function.Injective (prenormResBlock D eps h) := by
  have hlt : M / Real.sqrt eps < 1 := (div_lt_one (Real.sqrt_pos.mpr heps)).mpr hM
  exact resBlock_injective hlt (prenorm_sublayer_global_lipschitz hD heps hM0 hLip)

/-- Deterministic global Pre-Norm bijectivity certificate assuming `h` is `M`-Lipschitz (`M < √ε`)
only on the closed ball `{a : E | ‖a‖ ≤ √D}`. -/
theorem prenormResBlock_global_bijective_of_ball_lip [CompleteSpace E] {D eps M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M) (hM : M < Real.sqrt eps)
    (hLip : ∀ a b : E, ‖a‖ ≤ Real.sqrt D → ‖b‖ ≤ Real.sqrt D → ‖h a - h b‖ ≤ M * ‖a - b‖) :
    Function.Bijective (prenormResBlock D eps h) := by
  have hnn : 0 ≤ M / Real.sqrt eps := div_nonneg hM0 (Real.sqrt_nonneg eps)
  have hlt : M / Real.sqrt eps < 1 := (div_lt_one (Real.sqrt_pos.mpr heps)).mpr hM
  exact resBlock_bijective_of_complete hnn hlt
    (prenorm_sublayer_global_lipschitz_of_ball_lip hD heps hM0 hLip)

/-- **Deterministic Global Pre-Norm Bijectivity Certificate (Hilbert Space Form):**
on any complete inner-product space (`CompleteSpace E`), `M < √ε` guarantees global bijectivity
with exact Lipschitz inverse (`Lip(B⁻¹) ≤ (1 - M / √ε)⁻¹`). -/
theorem prenormResBlock_global_bijective [CompleteSpace E] {D eps M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M) (hM : M < Real.sqrt eps)
    (hLip : ∀ x y : E, ‖h x - h y‖ ≤ M * ‖x - y‖) :
    Function.Bijective (prenormResBlock D eps h) :=
  prenormResBlock_global_bijective_of_ball_lip hD heps hM0 hM (fun a b _ _ => hLip a b)

/-- **Deterministic Exterior-Shell Pre-Norm Bi-Lipschitz Law (`ReadoutConvexity.normVec_two_point_lipschitz`):**
on the large-norm shell `{x : E | R ≤ ‖x‖}` (where transformers typically operate with `R ≈ √D`),
the local normalization Lipschitz constant tightens from `1 / √ε` down to `1 / √(ε + R² / D)`,
giving the strictly wider bi-Lipschitz envelope
`(1 - M / √(ε + R² / D)) * ‖x - y‖ ≤ ‖B(x) - B(y)‖ ≤ (1 + M / √(ε + R² / D)) * ‖x - y‖`. -/
theorem prenormResBlock_shell_bilipschitz {D eps R M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hR : 0 ≤ R) (hM0 : 0 ≤ M)
    (hLip : ∀ x y : E, ‖h x - h y‖ ≤ M * ‖x - y‖)
    {x y : E} (hx : R ≤ ‖x‖) (hy : R ≤ ‖y‖) :
    (1 - M / Real.sqrt (eps + R ^ 2 / D)) * ‖x - y‖ ≤
        ‖prenormResBlock D eps h x - prenormResBlock D eps h y‖ ∧
      ‖prenormResBlock D eps h x - prenormResBlock D eps h y‖ ≤
        (1 + M / Real.sqrt (eps + R ^ 2 / D)) * ‖x - y‖ := by
  have hrad : 0 < eps + R ^ 2 / D := by positivity
  have hsqrt_pos : 0 < Real.sqrt (eps + R ^ 2 / D) := Real.sqrt_pos.mpr hrad
  have hmin : Real.sqrt (eps + R ^ 2 / D) ≤ min (normScale D eps x) (normScale D eps y) := by
    apply le_min
    · unfold normScale
      exact Real.sqrt_le_sqrt (add_le_add_right
        (div_le_div_of_nonneg_right (pow_le_pow_left₀ hR hx 2) hD.le) eps)
    · unfold normScale
      exact Real.sqrt_le_sqrt (add_le_add_right
        (div_le_div_of_nonneg_right (pow_le_pow_left₀ hR hy 2) hD.le) eps)
  have hnv : ‖normVec D eps x - normVec D eps y‖ ≤ ‖x - y‖ / Real.sqrt (eps + R ^ 2 / D) :=
    le_trans (normVec_two_point_lipschitz hD heps x y)
      (div_le_div_of_nonneg_left (norm_nonneg _) hsqrt_pos hmin)
  have hbr : ‖h (normVec D eps x) - h (normVec D eps y)‖ ≤
      (M / Real.sqrt (eps + R ^ 2 / D)) * ‖x - y‖ := by
    calc ‖h (normVec D eps x) - h (normVec D eps y)‖
        ≤ M * ‖normVec D eps x - normVec D eps y‖ := hLip _ _
      _ ≤ M * (‖x - y‖ / Real.sqrt (eps + R ^ 2 / D)) := mul_le_mul_of_nonneg_left hnv hM0
      _ = (M / Real.sqrt (eps + R ^ 2 / D)) * ‖x - y‖ := by ring
  have hdiff : prenormResBlock D eps h x - prenormResBlock D eps h y =
      (x - y) + (h (normVec D eps x) - h (normVec D eps y)) := by
    unfold prenormResBlock resBlock
    abel
  rw [hdiff]
  constructor
  · have htri : ‖x - y‖ - ‖h (normVec D eps x) - h (normVec D eps y)‖ ≤
        ‖(x - y) + (h (normVec D eps x) - h (normVec D eps y))‖ := by
      have h' := norm_sub_norm_le (x - y) (-(h (normVec D eps x) - h (normVec D eps y)))
      rw [sub_neg_eq_add, norm_neg] at h'
      exact h'
    linarith
  · have htri : ‖(x - y) + (h (normVec D eps x) - h (normVec D eps y))‖ ≤
        ‖x - y‖ + ‖h (normVec D eps x) - h (normVec D eps y)‖ := norm_add_le _ _
    linarith

/-- **Deterministic Exterior-Shell Injectivity Certificate (`M < √(ε + R² / D)`):**
certifies zero collisions on `{x : E | R ≤ ‖x‖}` even when `√ε ≤ M < √(ε + R² / D)`! -/
theorem prenormResBlock_shell_injective {D eps R M : ℝ} {h : E → E}
    (hD : 0 < D) (heps : 0 < eps) (hR : 0 ≤ R) (hM0 : 0 ≤ M)
    (hM : M < Real.sqrt (eps + R ^ 2 / D))
    (hLip : ∀ x y : E, ‖h x - h y‖ ≤ M * ‖x - y‖)
    {x y : E} (hx : R ≤ ‖x‖) (hy : R ≤ ‖y‖)
    (heq : prenormResBlock D eps h x = prenormResBlock D eps h y) :
    x = y := by
  have hlo := (prenormResBlock_shell_bilipschitz hD heps hR hM0 hLip hx hy).1
  rw [heq, sub_self, norm_zero] at hlo
  have hsqrt_pos : 0 < Real.sqrt (eps + R ^ 2 / D) := Real.sqrt_pos.mpr (by positivity)
  have hpos : 0 < 1 - M / Real.sqrt (eps + R ^ 2 / D) :=
    sub_pos.mpr ((div_lt_one hsqrt_pos).mpr hM)
  have hnorm0 : ‖x - y‖ ≤ 0 := nonpos_of_mul_nonpos_right hlo hpos
  exact sub_eq_zero.mp (norm_eq_zero.mp (le_antisymm hnorm0 (norm_nonneg _)))

/-- **Explicit Weight-Norm Certificate for Linear Output Projection (`h = W ∘ g`):**
for any bounded linear output projection `W : E →L[ℝ] E` and `L_g`-Lipschitz activation/head `g`,
`‖W‖ * L_g < √ε` certifies global bijectivity of `x ↦ x + W (g (normVec D eps x))`. -/
theorem prenorm_clm_comp_bijective [CompleteSpace E] {D eps L_g : ℝ}
    (hD : 0 < D) (heps : 0 < eps) (hLg : 0 ≤ L_g)
    (W : E →L[ℝ] E) (g : E → E)
    (hgLip : ∀ x y : E, ‖g x - g y‖ ≤ L_g * ‖x - y‖)
    (hW : ‖W‖ * L_g < Real.sqrt eps) :
    Function.Bijective (prenormResBlock D eps (fun z => W (g z))) := by
  have hLip : ∀ x y : E, ‖W (g x) - W (g y)‖ ≤ (‖W‖ * L_g) * ‖x - y‖ := by
    intro x y
    rw [← map_sub]
    calc ‖W (g x - g y)‖ ≤ ‖W‖ * ‖g x - g y‖ := W.le_opNorm _
      _ ≤ ‖W‖ * (L_g * ‖x - y‖) := mul_le_mul_of_nonneg_left (hgLip x y) (norm_nonneg W)
      _ = (‖W‖ * L_g) * ‖x - y‖ := by ring
  exact prenormResBlock_global_bijective hD heps (mul_nonneg (norm_nonneg W) hLg) hW hLip

/-- **Attention-Sink Radial Damping Tightens Invertibility (`AttentionIntrinsicGauge` bridge):**
for any fixed real-key logits `ℓ : K → ℝ`, sink logit `b₀ : ℝ`, and `M_v`-Lipschitz value
maps `v : K → E → E`, appending a zero-value attention sink (`v(none) = 0`) scales the head's
Lipschitz constant strictly by `(1 - A_sink) ∈ (0, 1)`, widening the deterministic Pre-Norm
bijectivity criterion from `M_v < √ε` to `(1 - A_sink) * M_v < √ε`. -/
theorem prenorm_sink_damped_attn_bijective [CompleteSpace E] {K : Type*} [Fintype K] [Nonempty K]
    {D eps M_v : ℝ} (hD : 0 < D) (heps : 0 < eps) (hMv : 0 ≤ M_v)
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E → E)
    (hvLip : ∀ k : K, ∀ x y : E, ‖v k x - v k y‖ ≤ M_v * ‖x - y‖)
    (hcrit : (1 - softmaxVec (sinkLogits ℓ b₀) none) * M_v < Real.sqrt eps) :
    Function.Bijective
      (prenormResBlock D eps
        (fun z => attnOutput (sinkLogits ℓ b₀) (sinkValues (fun k => v k z)))) := by
  have hsink := sink_mass_in_open_unit ℓ b₀
  have h1s : 0 ≤ 1 - softmaxVec (sinkLogits ℓ b₀) none := sub_nonneg.mpr hsink.2.le
  have hsm_nn : ∀ k : K, 0 ≤ softmaxVec ℓ k := fun k => by
    unfold softmaxVec
    exact div_nonneg (Real.exp_pos _).le
      (Finset.sum_pos (fun j _ => Real.exp_pos (ℓ j)) Finset.univ_nonempty).le
  have hsm_sum : ∑ k : K, softmaxVec ℓ k = 1 := by
    unfold softmaxVec
    rw [← Finset.sum_div]
    exact div_self (Finset.sum_pos (fun j _ => Real.exp_pos (ℓ j)) Finset.univ_nonempty).ne'
  have hLip : ∀ x y : E,
      ‖attnOutput (sinkLogits ℓ b₀) (sinkValues (fun k => v k x)) -
          attnOutput (sinkLogits ℓ b₀) (sinkValues (fun k => v k y))‖ ≤
        ((1 - softmaxVec (sinkLogits ℓ b₀) none) * M_v) * ‖x - y‖ := by
    intro x y
    rw [sink_output_radial_scaling, sink_output_radial_scaling, ← smul_sub, norm_smul,
      Real.norm_eq_abs, abs_of_nonneg h1s, mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ h1s
    unfold attnOutput
    rw [← Finset.sum_sub_distrib]
    calc ‖∑ k : K, (softmaxVec ℓ k • v k x - softmaxVec ℓ k • v k y)‖
        ≤ ∑ k : K, ‖softmaxVec ℓ k • v k x - softmaxVec ℓ k • v k y‖ := norm_sum_le _ _
      _ = ∑ k : K, softmaxVec ℓ k * ‖v k x - v k y‖ := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_nonneg (hsm_nn k)]
      _ ≤ ∑ k : K, softmaxVec ℓ k * (M_v * ‖x - y‖) :=
          Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hvLip k x y) (hsm_nn k)
      _ = (∑ k : K, softmaxVec ℓ k) * (M_v * ‖x - y‖) := by rw [← Finset.sum_mul]
      _ = M_v * ‖x - y‖ := by rw [hsm_sum, one_mul]
  exact prenormResBlock_global_bijective hD heps (mul_nonneg h1s hMv) hcrit hLip

/-- **`GL(d_k)` `QK`-Gauge Invariance of Pre-Norm Attention Residual Blocks
(`AttentionIntrinsicGauge.qkLogits_gl_gauge_invariant` bridge):**
replacing `(M_Q, M_K)` by `(M_Q G, M_K (G⁻¹)ᵀ)` for any `G * Ginv = 1` leaves every
attention-weighted Pre-Norm residual block — and hence its bi-Lipschitz cone and invertibility —
identically unchanged. -/
theorem prenorm_qk_gauge_preserves_resBlock {Q K Dk : Type*} [Fintype Dk] [DecidableEq Dk]
    (D eps : ℝ) (M_Q : Matrix Q Dk ℝ) (M_K : Matrix K Dk ℝ)
    (G Ginv : Matrix Dk Dk ℝ) (hG : G * Ginv = 1)
    (head : (Q → K → ℝ) → E → E) :
    prenormResBlock D eps (head (fun i j => (M_Q * G * (M_K * Ginvᵀ)ᵀ) i j)) =
      prenormResBlock D eps (head (fun i j => (M_Q * M_Kᵀ) i j)) := by
  have hlg : (fun i j => (M_Q * G * (M_K * Ginvᵀ)ᵀ) i j) =
      (fun i j => (M_Q * M_Kᵀ) i j) := by
    funext i j
    exact congrFun (congrFun (qkLogits_gl_gauge_invariant M_Q M_K G Ginv hG) i) j
  rw [hlg]

end PreNormCertificates

/-! ## Section 4: Zero-Collision Quantized Hidden States & Exact Sharpness -/

section QuantizedZeroCollision

/-- Coordinatewise uniform `Δ`-quantizer on `EuclideanSpace ℝ (Fin n)`:
every coordinate rounds within half-step `|q(z)_j - z_j| ≤ Δ / 2`. -/
def IsCoordQuantizer {n : ℕ} (Δ : ℝ)
    (q : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n)) : Prop :=
  ∀ z : EuclideanSpace ℝ (Fin n), ∀ j : Fin n, |q z j - z j| ≤ Δ / 2

/-- Euclidean `ℓ₂` quantization error ceiling: `‖q(z) - z‖ ≤ (Δ / 2) * √n`. -/
theorem coord_quantizer_l2_error_le {n : ℕ} {Δ : ℝ} (hΔ : 0 ≤ Δ)
    {q : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n)} (hq : IsCoordQuantizer Δ q)
    (z : EuclideanSpace ℝ (Fin n)) :
    ‖q z - z‖ ≤ (Δ / 2) * Real.sqrt (n : ℝ) := by
  have hsq : ‖q z - z‖ ^ 2 ≤ ((Δ / 2) * Real.sqrt (n : ℝ)) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
    calc ∑ j : Fin n, ‖(q z - z) j‖ ^ 2
        = ∑ j : Fin n, |q z j - z j| ^ 2 := by
          refine Finset.sum_congr rfl fun j _ => ?_
          simp [Real.norm_eq_abs]
      _ ≤ ∑ _j : Fin n, (Δ / 2) ^ 2 :=
          Finset.sum_le_sum fun j _ => pow_le_pow_left₀ (abs_nonneg _) (hq z j) 2
      _ = (n : ℝ) * (Δ / 2) ^ 2 := by
          simp [Finset.sum_const, nsmul_eq_mul]
      _ = (Δ / 2) ^ 2 * (n : ℝ) := by ring
  have hrhs : 0 ≤ (Δ / 2) * Real.sqrt (n : ℝ) := by positivity
  nlinarith [norm_nonneg (q z - z), sq_nonneg ((Δ / 2) * Real.sqrt (n : ℝ) - ‖q z - z‖)]

/-- Exact Euclidean separation lower bound after coordinatewise `Δ`-quantization:
`‖z₁ - z₂‖ - Δ * √n ≤ ‖q(z₁) - q(z₂)‖`. -/
theorem quantized_separation_lower_bound {n : ℕ} {Δ : ℝ} (hΔ : 0 ≤ Δ)
    {q : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n)} (hq : IsCoordQuantizer Δ q)
    (z₁ z₂ : EuclideanSpace ℝ (Fin n)) :
    ‖z₁ - z₂‖ - Δ * Real.sqrt (n : ℝ) ≤ ‖q z₁ - q z₂‖ := by
  have hsplit : z₁ - z₂ = (z₁ - q z₁) + (q z₁ - q z₂) + (q z₂ - z₂) := by abel
  have htri : ‖z₁ - z₂‖ ≤ ‖z₁ - q z₁‖ + ‖q z₁ - q z₂‖ + ‖q z₂ - z₂‖ := by
    rw [hsplit]
    exact le_trans (norm_add_le _ _) (add_le_add (norm_add_le _ _) le_rfl)
  have he1 : ‖z₁ - q z₁‖ ≤ (Δ / 2) * Real.sqrt (n : ℝ) := by
    rw [norm_sub_rev]
    exact coord_quantizer_l2_error_le hΔ hq z₁
  have he2 : ‖q z₂ - z₂‖ ≤ (Δ / 2) * Real.sqrt (n : ℝ) :=
    coord_quantizer_l2_error_le hΔ hq z₂
  linarith

/-- **Zero-Collision Quantized Hidden States (Heterogeneous Depth-`d` Residual Stack):**
under ANY coordinatewise `Δ`-quantizer `q`, whenever two inputs satisfy
`‖x - y‖ > Δ * √n / ∏_ℓ (1 - L_ℓ)`, their quantized depth-`d` hidden representations are
strictly separated (`prodLower * ‖x - y‖ - Δ √n ≤ ‖q(B(x)) - q(B(y))‖`) and **NEVER COLLIDE**! -/
theorem quantized_resStack_separation_lower_bound {n : ℕ} {Δ : ℝ} (hΔ : 0 ≤ Δ)
    (blocks : List ((EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n)) × ℝ))
    (hblocks : ∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 ≤ 1 ∧
      ∀ a b : EuclideanSpace ℝ (Fin n), ‖p.1 a - p.1 b‖ ≤ p.2 * ‖a - b‖)
    {q : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n)} (hq : IsCoordQuantizer Δ q)
    (x y : EuclideanSpace ℝ (Fin n)) :
    prodLower (blocks.map Prod.snd) * ‖x - y‖ - Δ * Real.sqrt (n : ℝ) ≤
      ‖q (evalResStack (blocks.map Prod.fst) x) - q (evalResStack (blocks.map Prod.fst) y)‖ := by
  have hlo := (evalResStack_heterogeneous_bilipschitz blocks hblocks x y).1
  have hqsep := quantized_separation_lower_bound hΔ hq
    (evalResStack (blocks.map Prod.fst) x) (evalResStack (blocks.map Prod.fst) y)
  linarith

theorem quantized_resStack_zero_collision {n : ℕ} {Δ : ℝ} (hΔ : 0 ≤ Δ)
    (blocks : List ((EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n)) × ℝ))
    (hblocks : ∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 < 1 ∧
      ∀ a b : EuclideanSpace ℝ (Fin n), ‖p.1 a - p.1 b‖ ≤ p.2 * ‖a - b‖)
    {q : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n)} (hq : IsCoordQuantizer Δ q)
    {x y : EuclideanSpace ℝ (Fin n)}
    (hsep : Δ * Real.sqrt (n : ℝ) / prodLower (blocks.map Prod.snd) < ‖x - y‖) :
    q (evalResStack (blocks.map Prod.fst) x) ≠ q (evalResStack (blocks.map Prod.fst) y) := by
  have hle : ∀ p ∈ blocks, 0 ≤ p.2 ∧ p.2 ≤ 1 ∧
      ∀ a b : EuclideanSpace ℝ (Fin n), ‖p.1 a - p.1 b‖ ≤ p.2 * ‖a - b‖ :=
    fun p hp => ⟨(hblocks p hp).1, (hblocks p hp).2.1.le, (hblocks p hp).2.2⟩
  have hpos : 0 < prodLower (blocks.map Prod.snd) :=
    prodLower_pos (by
      intro a ha
      rcases List.mem_map.mp ha with ⟨p, hp, rfl⟩
      exact (hblocks p hp).2.1)
  have hmul : Δ * Real.sqrt (n : ℝ) < prodLower (blocks.map Prod.snd) * ‖x - y‖ := by
    have := (div_lt_iff₀ hpos).mp hsep
    linarith
  have hlb := quantized_resStack_separation_lower_bound hΔ blocks hle hq x y
  intro heq
  rw [heq, sub_self, norm_zero] at hlb
  linarith

/-- **Zero-Collision Quantized Hidden States (Homogeneous Depth-`d` Residual Stack):**
whenever `‖x - y‖ > Δ * √n / (1 - L)^d`, `q(B^d(x)) ≠ q(B^d(y))`. -/
theorem quantized_resBlock_iterate_zero_collision {n : ℕ} {Δ L : ℝ} (d : ℕ)
    (hΔ : 0 ≤ Δ) (hL0 : 0 ≤ L) (hL1 : L < 1)
    {f q : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n)}
    (hLip : ∀ a b : EuclideanSpace ℝ (Fin n), ‖f a - f b‖ ≤ L * ‖a - b‖)
    (hq : IsCoordQuantizer Δ q)
    {x y : EuclideanSpace ℝ (Fin n)}
    (hsep : Δ * Real.sqrt (n : ℝ) / (1 - L) ^ d < ‖x - y‖) :
    q ((resBlock f)^[d] x) ≠ q ((resBlock f)^[d] y) := by
  have hpos : 0 < (1 - L) ^ d := pow_pos (sub_pos.mpr hL1) d
  have hmul : Δ * Real.sqrt (n : ℝ) < (1 - L) ^ d * ‖x - y‖ := by
    have := (div_lt_iff₀ hpos).mp hsep
    linarith
  have hlo := (resBlock_iterate_bilipschitz hL0 hL1.le hLip d x y).1
  have hqsep := quantized_separation_lower_bound hΔ hq ((resBlock f)^[d] x) ((resBlock f)^[d] y)
  intro heq
  rw [heq, sub_self, norm_zero] at hqsep
  linarith

/-- End-to-end Pre-Norm Transformer zero-collision quantization certificate assuming `h` is
`M`-Lipschitz (`M < √ε`) only on the closed ball `{a | ‖a‖ ≤ √D}`. -/
theorem quantized_prenormResBlock_iterate_zero_collision_of_ball_lip {n : ℕ} {D eps M Δ : ℝ} (d : ℕ)
    (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M) (hM : M < Real.sqrt eps) (hΔ : 0 ≤ Δ)
    {h q : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n)}
    (hLip : ∀ a b : EuclideanSpace ℝ (Fin n),
      ‖a‖ ≤ Real.sqrt D → ‖b‖ ≤ Real.sqrt D → ‖h a - h b‖ ≤ M * ‖a - b‖)
    (hq : IsCoordQuantizer Δ q)
    {x y : EuclideanSpace ℝ (Fin n)}
    (hsep : Δ * Real.sqrt (n : ℝ) / (1 - M / Real.sqrt eps) ^ d < ‖x - y‖) :
    q ((prenormResBlock D eps h)^[d] x) ≠ q ((prenormResBlock D eps h)^[d] y) := by
  have hL0 : 0 ≤ M / Real.sqrt eps := div_nonneg hM0 (Real.sqrt_nonneg eps)
  have hL1 : M / Real.sqrt eps < 1 := (div_lt_one (Real.sqrt_pos.mpr heps)).mpr hM
  exact quantized_resBlock_iterate_zero_collision d hΔ hL0 hL1
    (prenorm_sublayer_global_lipschitz_of_ball_lip hD heps hM0 hLip) hq hsep

/-- **End-to-End Pre-Norm Transformer Zero-Collision Quantization Certificate:**
for `d` Pre-Norm residual blocks with `M < √ε`, any two inputs separated by
`‖x - y‖ > Δ * √n / (1 - M / √ε)^d` remain **guaranteed distinct** after depth-`d` forward
propagation followed by coordinatewise `Δ`-quantization! -/
theorem quantized_prenormResBlock_iterate_zero_collision {n : ℕ} {D eps M Δ : ℝ} (d : ℕ)
    (hD : 0 < D) (heps : 0 < eps) (hM0 : 0 ≤ M) (hM : M < Real.sqrt eps) (hΔ : 0 ≤ Δ)
    {h q : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n)}
    (hLip : ∀ a b : EuclideanSpace ℝ (Fin n), ‖h a - h b‖ ≤ M * ‖a - b‖)
    (hq : IsCoordQuantizer Δ q)
    {x y : EuclideanSpace ℝ (Fin n)}
    (hsep : Δ * Real.sqrt (n : ℝ) / (1 - M / Real.sqrt eps) ^ d < ‖x - y‖) :
    q ((prenormResBlock D eps h)^[d] x) ≠ q ((prenormResBlock D eps h)^[d] y) :=
  quantized_prenormResBlock_iterate_zero_collision_of_ball_lip d hD heps hM0 hM hΔ
    (fun a b _ _ => hLip a b) hq hsep

/-- **Zero-Slack Sharpness of the Quantized Separation Threshold (`‖x - y‖ = Δ √n / (1 - L)^d`):**
for ANY dimension `n ≥ 1`, ANY quantization step `Δ > 0`, ANY `0 ≤ L < 1`, and ANY depth `d : ℕ`,
there exist an `L`-Lipschitz residual branch `f`, a coordinatewise `Δ`-quantizer `q`, and two
inputs `x, y` at EXACT boundary distance `‖x - y‖ = Δ * √n / (1 - L)^d` whose quantized depth-`d`
hidden states **COLLIDE IDENTICALLY** (`q(B^d(x)) = q(B^d(y))`)! -/
theorem quantized_collision_sharp_at_threshold {n : ℕ} (hn : 0 < n) {Δ L : ℝ} (d : ℕ)
    (hΔ : 0 < Δ) (hL0 : 0 ≤ L) (hL1 : L < 1) :
    ∃ (f q : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n))
      (x y : EuclideanSpace ℝ (Fin n)),
      (∀ a b : EuclideanSpace ℝ (Fin n), ‖f a - f b‖ ≤ L * ‖a - b‖) ∧
      IsCoordQuantizer Δ q ∧
      x ≠ y ∧
      ‖x - y‖ = Δ * Real.sqrt (n : ℝ) / (1 - L) ^ d ∧
      q ((resBlock f)^[d] x) = q ((resBlock f)^[d] y) := by
  classical
  let f : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n) := fun z => (-L) • z
  let q : EuclideanSpace ℝ (Fin n) → EuclideanSpace ℝ (Fin n) :=
    fun z => WithLp.equiv 2 (Fin n → ℝ) |>.symm
      (fun j => if |z j| ≤ Δ / 2 then 0 else z j)
  let ones : EuclideanSpace ℝ (Fin n) := (WithLp.equiv 2 (Fin n → ℝ)).symm (fun _ => (1 : ℝ))
  have h1L_pos : 0 < 1 - L := sub_pos.mpr hL1
  have hpow_pos : 0 < (1 - L) ^ d := pow_pos h1L_pos d
  let c : ℝ := (Δ / 2) / (1 - L) ^ d
  let x : EuclideanSpace ℝ (Fin n) := c • ones
  let y : EuclideanSpace ℝ (Fin n) := (-c) • ones
  have hLip : ∀ a b : EuclideanSpace ℝ (Fin n), ‖f a - f b‖ ≤ L * ‖a - b‖ := by
    intro a b
    dsimp only [f]
    rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_nonneg hL0]
  have hq : IsCoordQuantizer Δ q := by
    intro z j
    change |(if |z j| ≤ Δ / 2 then (0 : ℝ) else z j) - z j| ≤ Δ / 2
    split_ifs with h
    · simpa [zero_sub, abs_neg] using h
    · rw [sub_self, abs_zero]
      positivity
  have hones_norm : ‖ones‖ = Real.sqrt (n : ℝ) := by
    have hsq : ‖ones‖ ^ 2 = (n : ℝ) := by
      rw [EuclideanSpace.norm_sq_eq]
      have h1 : ∀ j : Fin n, ones j = 1 := fun _ => rfl
      simp [h1]
    rw [← Real.sqrt_sq (norm_nonneg ones), hsq]
  have hdist : ‖x - y‖ = Δ * Real.sqrt (n : ℝ) / (1 - L) ^ d := by
    have hxy : x - y = (2 * c) • ones := by
      dsimp only [x, y]
      rw [neg_smul, sub_neg_eq_add, ← add_smul, two_mul]
    rw [hxy, norm_smul, Real.norm_eq_abs, hones_norm]
    have h2c : 2 * c = Δ / (1 - L) ^ d := by
      dsimp only [c]
      ring
    rw [h2c, abs_of_pos (div_pos hΔ hpow_pos), div_mul_eq_mul_div]
  have hiter : ∀ (k : ℕ) (z : EuclideanSpace ℝ (Fin n)),
      (resBlock f)^[k] z = ((1 - L) ^ k) • z := by
    intro k
    induction k with
    | zero => intro z; simp
    | succ m ih =>
      intro z
      rw [Function.iterate_succ_apply', ih z]
      unfold resBlock
      dsimp only [f]
      rw [smul_smul, ← add_smul, pow_succ']
      congr 1
      ring
  have hqx : q ((resBlock f)^[d] x) = 0 := by
    ext j
    rw [hiter d x]
    change (if |(((1 - L) ^ d • (c • ones)) j)| ≤ Δ / 2 then (0 : ℝ)
      else (((1 - L) ^ d • (c • ones)) j)) = 0
    have hval : (((1 - L) ^ d • (c • ones)) j) = Δ / 2 := by
      rw [smul_smul]
      have hmul : (1 - L) ^ d * c = Δ / 2 := by
        dsimp only [c]
        field_simp [hpow_pos.ne']
      rw [hmul]
      change (Δ / 2) * (1 : ℝ) = Δ / 2
      ring
    rw [hval, abs_of_nonneg (by linarith : (0 : ℝ) ≤ Δ / 2)]
    simp
  have hqy : q ((resBlock f)^[d] y) = 0 := by
    ext j
    rw [hiter d y]
    change (if |(((1 - L) ^ d • ((-c) • ones)) j)| ≤ Δ / 2 then (0 : ℝ)
      else (((1 - L) ^ d • ((-c) • ones)) j)) = 0
    have hval : (((1 - L) ^ d • ((-c) • ones)) j) = -(Δ / 2) := by
      rw [smul_smul]
      have hmul : (1 - L) ^ d * (-c) = -(Δ / 2) := by
        dsimp only [c]
        field_simp [hpow_pos.ne']
      rw [hmul]
      change (-(Δ / 2)) * (1 : ℝ) = -(Δ / 2)
      ring
    rw [hval, abs_neg, abs_of_nonneg (by linarith : (0 : ℝ) ≤ Δ / 2)]
    simp
  have hne : x ≠ y := by
    intro hxy
    have h0 : ‖x - y‖ = 0 := by rw [hxy, sub_self, norm_zero]
    have hpos : 0 < Δ * Real.sqrt (n : ℝ) / (1 - L) ^ d :=
      div_pos (mul_pos hΔ (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))) hpow_pos
    linarith
  exact ⟨f, q, x, y, hLip, hq, hne, hdist, hqx.trans hqy.symm⟩

end QuantizedZeroCollision

end SequenceOptim.Foundations.ResidualBiLipschitzInvertibility
