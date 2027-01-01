import Mathlib
import SequenceOptim.Foundations.AttentionCircuitCompositionAlgebra
import AlgebraicInference.Foundations.SoftmaxJacobian
import AlgebraicInference.Foundations.SoftmaxLipschitz
import AlgebraicInference.Foundations.DobrushinContraction
import SequenceOptim.Foundations.DobrushinHodgeRankCollapse

/-!
# Multi-Layer Transformer Path Algebra: Arbitrary-Depth `2^L`-Path Expansion, Depth-`L` Virtual-Head Dobrushin–Hodge Contraction & Skip-Connection Anti-Collapse Floor

Machine-checked, `0 sorry` general-law formalization of the exact path algebra and token-diversity
geometry of an arbitrary-depth `L`-layer residual attention stack
`X_{ℓ+1} = X_ℓ + A_ℓ * X_ℓ * OV_ℓ`, extending `AttentionCircuitCompositionAlgebra` from `L = 2` to
arbitrary `L : ℕ` and unifying it with `AttentionSoftmaxPolytopeGeometry` and
`DobrushinHodgeRankCollapse`.

## Prior-Art Positioning (Honest Attribution)
- **Multi-Layer Path Decomposition & Skip-Connection Anti-Collapse (`CONVERGENT_PRIOR_ART`):**
  Dong, Cordonnier & Loukas (ICML 2021, `arXiv:2103.03404`, *Attention is Not All You Need: Pure
  Attention Loses Rank Doubly Exponentially with Depth*), Elhage et al. (Dec 2021,
  *A Mathematical Framework for Transformer Circuits*,
  `https://transformer-circuits.pub/2021/framework/index.html`), Xinyi Wu et al. (NeurIPS 2024,
  `arXiv:2405.18781`), and Biccari, Geshkovski & Zuazua (Jul 2026, `arXiv:2607.22367`).
- **ATLAS Lean 4 Contribution (`STRONGER_EXACT_FORM` / `GENUINELY_NOVEL` Lean 4 unification):**
  Pure `NO DATA`, `0 sorry` Lean 4 formalization establishing:
  1. Exact arbitrary-depth `2^L`-path residual expansion (`transformer_L_layer_path_expansion`)
     recovering `AttentionCircuitCompositionAlgebra`'s 4-term identity at `L = 2` plus layer-wise
     `GL(d_v)` OV gauge invariance across all `L` layers simultaneously.
  2. Exact per-path Dobrushin–Hodge contraction
     `τ(pathAttn A S) ≤ ∏_{ℓ ∈ S} tanh(β_ℓ Ω(L_ℓ) / 4)` (`virtualPath_dobrushin_hodge_bound`),
     exponential decay `ρ^{|S|}` in path length `|S|`, and immediate rank-1 collapse whenever ANY
     layer `ℓ ∈ S` is Hodge-flat (`Ω(L_ℓ) = 0`).
  3. Exact reverse-triangle skip-connection anti-collapse floor (`skip_path_prevents_rank_collapse`),
     closed-form Hodge-gain anti-collapse theorem
     `(2 - ∏_ℓ (1 + tanh(β_ℓ Ω(L_ℓ) / 4) · g_ℓ)) · diam(X₀) ≤ diam(X_L)`, and depth-uniform
     anti-collapse `(2 - exp c) · diam(X₀) ≤ diam(X_L)` under `c / L` residual scaling (`c < log 2`),
     sharply contrasting skip-free exponential collapse against skip-connection diversity retention.

## Theorem Roster
1. **Arbitrary-Depth `2^L`-Path Residual Expansion, `L = 2` Recovery & `GL(d_v)` Invariance:**
   - `restrictInit`, `liftInit`, `liftInitWithLast`, `sum_finset_fin_succ`
   - `stackOut`, `pathAttn`, `pathOV`
   - `pathAttn_empty`, `pathOV_empty`, `pathAttn_isRowStochastic`, `path_count_eq_two_pow`
   - `transformer_L_layer_path_expansion`: `stackOut A OV X₀ = ∑ S : Finset (Fin L), pathAttn A S * X₀ * pathOV OV S`
   - `transformer_L_layer_residual_zero`, `transformer_L_layer_skip_split`
   - `pathAttn_two_univ_eq_virtualHead`, `pathOV_two_univ_eq_virtualHeadOV`,
     `stackOut_two_eq_four_term` (exact recovery of `AttentionCircuitCompositionAlgebra` at `L = 2`)
   - `pathOV_gl_dv_gauge_invariant`, `stackOut_gl_dv_gauge_invariant`
2. **Depth-`L` Virtual-Head Dobrushin–Hodge Contraction & Row-Spread Bounds:**
   - `pathAttn_dobrushin_le_prod`
   - `virtualPath_dobrushin_hodge_bound`, `virtualPath_dobrushinCoeff_hodge_bound`
   - `virtualPath_dobrushin_exp_decay_in_length`, `virtualPath_rankOne_of_any_flat_layer`
   - `toRowVec`, `matRowDiam`, `matRowDiam_nonneg`, `toRowVec_mul_eq_matApply`,
     `matRowDiam_mul_left_le`, `pathOV_diam_le_prod`
   - `virtualPath_diam_hodge_bound`, `virtualPath_diam_hodge_gain_bound`
3. **Exact Skip-Connection Anti-Collapse Floor:**
   - `vecDiam_add_sum_ge`: universal reverse-triangle lower bound in any real normed space `E`
   - `skip_path_prevents_rank_collapse`, `skip_path_strict_diversity_retained`
   - `sum_prod_subsets_eq_prod_one_add`, `sum_prod_nonempty_subsets_eq_prod_one_add_sub_one`
   - `skip_hodge_gain_anti_collapse_floor`:
     `(2 - ∏ ℓ, (1 + tanh(β_ℓ Ω(L_ℓ) / 4) * g_ℓ)) * matRowDiam X₀ ≤ matRowDiam (stackOut A OV X₀)`
   - `skip_anti_collapse_pos_of_prod_lt_two`
   - `skip_residual_scaling_uniform_anti_collapse`: depth-uniform `(2 - exp c) * diam(X₀) ≤ diam(X_L)`
     for `g_ℓ ≤ c / L`, `0 ≤ c < log 2`, contrasted against skip-free exponential decay `ρ^L * diam(X₀)`.

Extent: pure `NO DATA` / `law` (arbitrary depth `L : ℕ`, arbitrary finite token/dimension types `N, d`,
arbitrary logit/OV matrices and temperatures `β`; zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Foundations.MultiLayerTransformerPathAlgebra

set_option autoImplicit false

open scoped BigOperators Matrix
open Finset Matrix
open SequenceOptim.Foundations.AttentionCircuitCompositionAlgebra
open AlgebraicInference.Foundations.SoftmaxJacobian
open AlgebraicInference.Foundations.SoftmaxLipschitz
open AlgebraicInference.Foundations.DobrushinContraction
open SequenceOptim.Foundations.DobrushinHodgeRankCollapse
open AlgebraicInference.Foundations.LogSumExpAndMass
open SequenceOptim.Foundations.TropicalIntrinsicTemperatureScaling
open SequenceOptim.Foundations.TropicalUniformBallConvergence

/-! ## 1. Subset Splitting & Arbitrary-Depth `2^L`-Path Residual Expansion -/

section SubsetHelpers

/-- Restrict a subset `S ⊆ Fin (L + 1)` to its initial indices `Fin L`. -/
def restrictInit {L : ℕ} (S : Finset (Fin (L + 1))) : Finset (Fin L) :=
  Finset.univ.filter (fun i : Fin L => i.castSucc ∈ S)

/-- Embed a subset `S' ⊆ Fin L` into `Fin (L + 1)` without `Fin.last L`. -/
def liftInit {L : ℕ} (S' : Finset (Fin L)) : Finset (Fin (L + 1)) :=
  S'.map Fin.castSuccEmb

/-- Embed a subset `S' ⊆ Fin L` into `Fin (L + 1)` together with `Fin.last L`. -/
def liftInitWithLast {L : ℕ} (S' : Finset (Fin L)) : Finset (Fin (L + 1)) :=
  insert (Fin.last L) (liftInit S')

theorem mem_restrictInit_iff {L : ℕ} (S : Finset (Fin (L + 1))) (i : Fin L) :
    i ∈ restrictInit S ↔ i.castSucc ∈ S := by
  simp [restrictInit]

theorem last_notMem_liftInit {L : ℕ} (S' : Finset (Fin L)) :
    Fin.last L ∉ liftInit S' := by
  simp only [liftInit, Finset.mem_map, Fin.castSuccEmb_apply, not_exists, not_and]
  intro i _
  exact Fin.castSucc_ne_last i

theorem last_mem_liftInitWithLast {L : ℕ} (S' : Finset (Fin L)) :
    Fin.last L ∈ liftInitWithLast S' :=
  Finset.mem_insert_self _ _

theorem restrictInit_liftInit {L : ℕ} (S' : Finset (Fin L)) :
    restrictInit (liftInit S') = S' := by
  ext i
  simp [restrictInit, liftInit]

theorem restrictInit_liftInitWithLast {L : ℕ} (S' : Finset (Fin L)) :
    restrictInit (liftInitWithLast S') = S' := by
  ext i
  simp [restrictInit, liftInitWithLast, liftInit, Fin.castSucc_ne_last]

theorem liftInit_restrictInit_of_notMem {L : ℕ} {S : Finset (Fin (L + 1))}
    (hnot : Fin.last L ∉ S) :
    liftInit (restrictInit S) = S := by
  ext j
  refine Fin.lastCases ?_ (fun i => ?_) j
  · simp [last_notMem_liftInit, hnot]
  · simp [liftInit, restrictInit]

theorem liftInitWithLast_restrictInit_of_mem {L : ℕ} {S : Finset (Fin (L + 1))}
    (hmem : Fin.last L ∈ S) :
    liftInitWithLast (restrictInit S) = S := by
  ext j
  refine Fin.lastCases ?_ (fun i => ?_) j
  · simp [liftInitWithLast, hmem]
  · simp [liftInitWithLast, liftInit, restrictInit, Fin.castSucc_ne_last]

/-- Exact splitting of a sum over all `2^(L + 1)` subsets of `Fin (L + 1)` into those omitting
`Fin.last L` and those containing `Fin.last L`. -/
theorem sum_finset_fin_succ {M : Type*} [AddCommMonoid M] {L : ℕ}
    (f : Finset (Fin (L + 1)) → M) :
    ∑ S : Finset (Fin (L + 1)), f S =
      (∑ S' : Finset (Fin L), f (liftInit S')) +
        ∑ S' : Finset (Fin L), f (liftInitWithLast S') := by
  rw [← Finset.sum_filter_add_sum_filter_not (Finset.univ : Finset (Finset (Fin (L + 1))))
    (fun S => Fin.last L ∈ S), add_comm]
  congr 1
  · symm
    refine Finset.sum_bij (fun S' _ => liftInit S') ?_ ?_ ?_ (fun _ _ => rfl)
    · intro S' _
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, last_notMem_liftInit S'⟩
    · intro S₁ _ S₂ _ hEq
      have := congrArg restrictInit hEq
      simpa [restrictInit_liftInit] using this
    · intro S hS
      exact ⟨restrictInit S, Finset.mem_univ _,
        liftInit_restrictInit_of_notMem (Finset.mem_filter.mp hS).2⟩
  · symm
    refine Finset.sum_bij (fun S' _ => liftInitWithLast S') ?_ ?_ ?_ (fun _ _ => rfl)
    · intro S' _
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, last_mem_liftInitWithLast S'⟩
    · intro S₁ _ S₂ _ hEq
      have := congrArg restrictInit hEq
      simpa [restrictInit_liftInitWithLast] using this
    · intro S hS
      exact ⟨restrictInit S, Finset.mem_univ _,
        liftInitWithLast_restrictInit_of_mem (Finset.mem_filter.mp hS).2⟩

theorem prod_fin_succ_of_notMem {L : ℕ} (f : Fin (L + 1) → ℝ) {S : Finset (Fin (L + 1))}
    (hnot : Fin.last L ∉ S) :
    ∏ ℓ ∈ S, f ℓ = ∏ i ∈ restrictInit S, f i.castSucc := by
  conv_lhs => rw [← liftInit_restrictInit_of_notMem hnot]
  unfold liftInit
  rw [Finset.prod_map]
  rfl

theorem prod_fin_succ_of_mem {L : ℕ} (f : Fin (L + 1) → ℝ) {S : Finset (Fin (L + 1))}
    (hmem : Fin.last L ∈ S) :
    ∏ ℓ ∈ S, f ℓ = f (Fin.last L) * ∏ i ∈ restrictInit S, f i.castSucc := by
  conv_lhs => rw [← liftInitWithLast_restrictInit_of_mem hmem]
  unfold liftInitWithLast
  rw [Finset.prod_insert (last_notMem_liftInit _)]
  unfold liftInit
  rw [Finset.prod_map]
  rfl

end SubsetHelpers

section PathExpansion

variable {N d : Type*} [Fintype N] [DecidableEq N] [Fintype d] [DecidableEq d]

/-- Depth-`L` residual attention stack:
`X_0 = X₀`, `X_{ℓ+1} = X_ℓ + A_ℓ * X_ℓ * OV_ℓ` (`ℓ = 0, ..., L - 1`). -/
def stackOut :
    ∀ {L : ℕ}, (Fin L → Matrix N N ℝ) → (Fin L → Matrix d d ℝ) → Matrix N d ℝ → Matrix N d ℝ
  | 0, _, _, X₀ => X₀
  | L + 1, A, OV, X₀ =>
      let Xprev := stackOut (fun i : Fin L => A i.castSucc) (fun i : Fin L => OV i.castSucc) X₀
      Xprev + A (Fin.last L) * Xprev * OV (Fin.last L)

/-- Virtual attention pattern along active layer subset `S : Finset (Fin L)`:
multiplies `A_ℓ` in descending layer order (`A_{ℓ_k} * ... * A_{ℓ_1}` for `ℓ_1 < ... < ℓ_k ∈ S`),
and `1` for `S = ∅`. -/
def pathAttn :
    ∀ {L : ℕ}, (Fin L → Matrix N N ℝ) → Finset (Fin L) → Matrix N N ℝ
  | 0, _, _ => 1
  | L + 1, A, S =>
      let prev := pathAttn (fun i : Fin L => A i.castSucc) (restrictInit S)
      if Fin.last L ∈ S then A (Fin.last L) * prev else prev

/-- Virtual OV circuit along active layer subset `S : Finset (Fin L)`:
multiplies `OV_ℓ` in ascending layer order (`OV_{ℓ_1} * ... * OV_{ℓ_k}` for `ℓ_1 < ... < ℓ_k ∈ S`),
and `1` for `S = ∅`. -/
def pathOV :
    ∀ {L : ℕ}, (Fin L → Matrix d d ℝ) → Finset (Fin L) → Matrix d d ℝ
  | 0, _, _ => 1
  | L + 1, OV, S =>
      let prev := pathOV (fun i : Fin L => OV i.castSucc) (restrictInit S)
      if Fin.last L ∈ S then prev * OV (Fin.last L) else prev

theorem pathAttn_empty : ∀ {L : ℕ} (A : Fin L → Matrix N N ℝ), pathAttn A ∅ = 1
  | 0, _ => rfl
  | L + 1, A => by
    simp only [pathAttn, Finset.notMem_empty, ↓reduceIte]
    have hrem : restrictInit (∅ : Finset (Fin (L + 1))) = ∅ := by
      ext i; simp [restrictInit]
    rw [hrem]
    exact pathAttn_empty (fun i : Fin L => A i.castSucc)

theorem pathOV_empty : ∀ {L : ℕ} (OV : Fin L → Matrix d d ℝ), pathOV OV ∅ = 1
  | 0, _ => rfl
  | L + 1, OV => by
    simp only [pathOV, Finset.notMem_empty, ↓reduceIte]
    have hrem : restrictInit (∅ : Finset (Fin (L + 1))) = ∅ := by
      ext i; simp [restrictInit]
    rw [hrem]
    exact pathOV_empty (fun i : Fin L => OV i.castSucc)

theorem pathAttn_isRowStochastic :
    ∀ {L : ℕ} {A : Fin L → Matrix N N ℝ}, (∀ ℓ, IsRowStochastic (A ℓ)) →
      ∀ S : Finset (Fin L), IsRowStochastic (pathAttn A S)
  | 0, _, _, _ => isRowStochastic_one
  | L + 1, A, hA, S => by
    unfold pathAttn
    have ih := pathAttn_isRowStochastic (fun i : Fin L => hA i.castSucc) (restrictInit S)
    split_ifs
    · exact isRowStochastic_mul (hA (Fin.last L)) ih
    · exact ih

/-- Number of residual attention paths in a depth-`L` stack is identically `2^L`. -/
theorem path_count_eq_two_pow (L : ℕ) :
    (Finset.univ : Finset (Finset (Fin L))).card = 2 ^ L := by
  simp

/-- **MAIN THEOREM 1 — Exact Arbitrary-Depth `2^L`-Path Residual Expansion:**
For EVERY depth `L : ℕ`, EVERY sequence of attention patterns `A_ℓ` and OV matrices `OV_ℓ`, and
EVERY input representation `X₀`, the depth-`L` residual stack expands with zero residual into the
sum over all `2^L` active-layer subsets `S : Finset (Fin L)`:
`stackOut A OV X₀ = ∑ S : Finset (Fin L), pathAttn A S * X₀ * pathOV OV S`. -/
theorem transformer_L_layer_path_expansion :
    ∀ {L : ℕ} (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ) (X₀ : Matrix N d ℝ),
      stackOut A OV X₀ = ∑ S : Finset (Fin L), pathAttn A S * X₀ * pathOV OV S
  | 0, A, OV, X₀ => by
    have huniv : (Finset.univ : Finset (Finset (Fin 0))) = {∅} := by
      ext S
      simp [Finset.eq_empty_of_isEmpty]
    rw [huniv, Finset.sum_singleton]
    simp [stackOut, pathAttn, pathOV]
  | L + 1, A, OV, X₀ => by
    let A' : Fin L → Matrix N N ℝ := fun i => A i.castSucc
    let OV' : Fin L → Matrix d d ℝ := fun i => OV i.castSucc
    have ih := transformer_L_layer_path_expansion A' OV' X₀
    change stackOut A' OV' X₀ + A (Fin.last L) * stackOut A' OV' X₀ * OV (Fin.last L) = _
    rw [sum_finset_fin_succ]
    have h1 :
        ∑ S' : Finset (Fin L),
            pathAttn A (liftInit S') * X₀ * pathOV OV (liftInit S') =
          stackOut A' OV' X₀ := by
      rw [ih]
      refine Finset.sum_congr rfl fun S' _ => ?_
      simp only [pathAttn, pathOV, last_notMem_liftInit, ↓reduceIte, restrictInit_liftInit, A', OV']
    have h2 :
        ∑ S' : Finset (Fin L),
            pathAttn A (liftInitWithLast S') * X₀ * pathOV OV (liftInitWithLast S') =
          A (Fin.last L) * stackOut A' OV' X₀ * OV (Fin.last L) := by
      rw [ih, Matrix.mul_sum, Matrix.sum_mul]
      refine Finset.sum_congr rfl fun S' _ => ?_
      simp only [pathAttn, pathOV, last_mem_liftInitWithLast, ↓reduceIte,
        restrictInit_liftInitWithLast, A', OV', Matrix.mul_assoc]
    rw [h1, h2]

/-- Zero-residual formulation of the depth-`L` path expansion. -/
theorem transformer_L_layer_residual_zero {L : ℕ}
    (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ) (X₀ : Matrix N d ℝ) :
    stackOut A OV X₀ - ∑ S : Finset (Fin L), pathAttn A S * X₀ * pathOV OV S = 0 := by
  rw [transformer_L_layer_path_expansion, sub_self]

/-- **Exact Skip-vs-Active Split:** Separates the `S = ∅` identity skip path `X₀` from all
`2^L - 1` active attention paths (`S ≠ ∅`). -/
theorem transformer_L_layer_skip_split {L : ℕ}
    (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ) (X₀ : Matrix N d ℝ) :
    stackOut A OV X₀ =
      X₀ + ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
        pathAttn A S * X₀ * pathOV OV S := by
  rw [transformer_L_layer_path_expansion,
    ← Finset.add_sum_erase Finset.univ (fun S => pathAttn A S * X₀ * pathOV OV S)
      (Finset.mem_univ ∅),
    pathAttn_empty, pathOV_empty, Matrix.one_mul, Matrix.mul_one]

/-- Exact recovery of `AttentionCircuitCompositionAlgebra.virtualHeadPattern` at `L = 2`. -/
theorem pathAttn_two_univ_eq_virtualHead (A : Fin 2 → Matrix N N ℝ) :
    pathAttn A Finset.univ = virtualHeadPattern (A 1) (A 0) := by
  have h1 : restrictInit (Finset.univ : Finset (Fin 2)) = Finset.univ := by
    ext i; simp [restrictInit]
  simp only [pathAttn, Finset.mem_univ, ↓reduceIte, h1, Matrix.mul_one]
  rfl

/-- Exact recovery of `AttentionCircuitCompositionAlgebra.virtualHeadOV` at `L = 2`. -/
theorem pathOV_two_univ_eq_virtualHeadOV (OV : Fin 2 → Matrix d d ℝ) :
    pathOV OV Finset.univ = virtualHeadOV (OV 0) (OV 1) := by
  have h1 : restrictInit (Finset.univ : Finset (Fin 2)) = Finset.univ := by
    ext i; simp [restrictInit]
  simp only [pathOV, Finset.mem_univ, ↓reduceIte, h1, Matrix.one_mul]
  rfl

omit [DecidableEq N] [DecidableEq d] in
/-- At `L = 2`, `stackOut` recovers the exact 4-term expansion of `AttentionCircuitCompositionAlgebra`. -/
theorem stackOut_two_eq_four_term (A : Fin 2 → Matrix N N ℝ) (OV : Fin 2 → Matrix d d ℝ)
    (X₀ : Matrix N d ℝ) :
    stackOut A OV X₀ =
      X₀ + A 0 * X₀ * OV 0 + A 1 * X₀ * OV 1 +
        virtualHeadPattern (A 1) (A 0) * X₀ * virtualHeadOV (OV 0) (OV 1) := by
  change (X₀ + A 0 * X₀ * OV 0) + A 1 * (X₀ + A 0 * X₀ * OV 0) * OV 1 = _
  unfold virtualHeadPattern virtualHeadOV
  rw [Matrix.mul_add, Matrix.add_mul]
  simp only [Matrix.mul_assoc, add_assoc]

/-- **Layer-Wise `GL(d_v)` OV Gauge Invariance Across All `2^L` Virtual Paths:** -/
theorem pathOV_gl_dv_gauge_invariant {dv : Type*} [Fintype dv] [DecidableEq dv] {L : ℕ}
    (W_V : Fin L → Matrix d dv ℝ) (W_O : Fin L → Matrix dv d ℝ)
    (G Ginv : Fin L → Matrix dv dv ℝ) (hG : ∀ ℓ, G ℓ * Ginv ℓ = 1) (S : Finset (Fin L)) :
    pathOV (fun ℓ => ovCircuit (W_V ℓ * G ℓ) (Ginv ℓ * W_O ℓ)) S =
      pathOV (fun ℓ => ovCircuit (W_V ℓ) (W_O ℓ)) S := by
  have heq : (fun ℓ => ovCircuit (W_V ℓ * G ℓ) (Ginv ℓ * W_O ℓ)) =
      fun ℓ => ovCircuit (W_V ℓ) (W_O ℓ) := by
    funext ℓ
    exact ov_gl_gauge_invariant (W_V ℓ) (W_O ℓ) (G ℓ) (Ginv ℓ) (hG ℓ)
  rw [heq]

omit [DecidableEq N] [DecidableEq d] in
/-- Every depth-`L` residual stack is identically invariant under independent per-layer `GL(d_v)`
OV gauge transformations. -/
theorem stackOut_gl_dv_gauge_invariant {dv : Type*} [Fintype dv] [DecidableEq dv] {L : ℕ}
    (A : Fin L → Matrix N N ℝ)
    (W_V : Fin L → Matrix d dv ℝ) (W_O : Fin L → Matrix dv d ℝ)
    (G Ginv : Fin L → Matrix dv dv ℝ) (hG : ∀ ℓ, G ℓ * Ginv ℓ = 1) (X₀ : Matrix N d ℝ) :
    stackOut A (fun ℓ => ovCircuit (W_V ℓ * G ℓ) (Ginv ℓ * W_O ℓ)) X₀ =
      stackOut A (fun ℓ => ovCircuit (W_V ℓ) (W_O ℓ)) X₀ := by
  have heq : (fun ℓ => ovCircuit (W_V ℓ * G ℓ) (Ginv ℓ * W_O ℓ)) =
      fun ℓ => ovCircuit (W_V ℓ) (W_O ℓ) := by
    funext ℓ
    exact ov_gl_gauge_invariant (W_V ℓ) (W_O ℓ) (G ℓ) (Ginv ℓ) (hG ℓ)
  rw [heq]

end PathExpansion

/-! ## 2. Depth-`L` Virtual-Head Dobrushin–Hodge Contraction & Row-Spread Bounds -/

section VirtualPathContraction

variable {N d : Type*} [Fintype N] [Nonempty N] [DecidableEq N] [Fintype d] [DecidableEq d]

/-- **Multi-Layer Dobrushin Submultiplicativity on Every Virtual Path `S`:**
For any row-stochastic attention layers `A_ℓ`, `τ(pathAttn A S) ≤ ∏_{ℓ ∈ S} τ(A_ℓ)`. -/
theorem pathAttn_dobrushin_le_prod :
    ∀ {L : ℕ} {A : Fin L → Matrix N N ℝ}, (∀ ℓ, IsRowStochastic (A ℓ)) →
      ∀ S : Finset (Fin L), dobrushin (pathAttn A S) ≤ ∏ ℓ ∈ S, dobrushin (A ℓ)
  | 0, A, _, S => by
    have hS : S = ∅ := Finset.eq_empty_of_isEmpty S
    subst hS
    simp only [pathAttn, Finset.prod_empty]
    exact dobrushin_le_one isRowStochastic_one
  | L + 1, A, hA, S => by
    unfold pathAttn
    have ih := pathAttn_dobrushin_le_prod (fun i : Fin L => hA i.castSucc) (restrictInit S)
    split_ifs with hmem
    · rw [prod_fin_succ_of_mem (fun ℓ => dobrushin (A ℓ)) hmem]
      have hmul := dobrushin_mul_le (hA (Fin.last L))
        (pathAttn (fun i : Fin L => A i.castSucc) (restrictInit S))
      exact le_trans hmul (mul_le_mul_of_nonneg_left ih (dobrushin_nonneg _))
    · rw [prod_fin_succ_of_notMem (fun ℓ => dobrushin (A ℓ)) hmem]
      exact ih

/-- **MAIN THEOREM 2 — Depth-`L` Virtual-Head Dobrushin–Hodge Contraction:**
For row-softmax layers `A_ℓ = rowSoftmaxTemp (β ℓ) (Lmat ℓ)` (`0 ≤ β ℓ`), every virtual attention
path `S : Finset (Fin L)` satisfies
`τ(pathAttn A S) ≤ ∏_{ℓ ∈ S} tanh(β_ℓ * Ω(L_ℓ) / 4)`. -/
theorem virtualPath_dobrushin_hodge_bound {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ) (S : Finset (Fin L)) :
    dobrushin (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S) ≤
      ∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) := by
  have hstoch : ∀ ℓ : Fin L, IsRowStochastic (rowSoftmaxTemp (β ℓ) (Lmat ℓ)) :=
    fun ℓ => rowSoftmaxTemp_isRowStochastic (β ℓ) (Lmat ℓ)
  have h1 := pathAttn_dobrushin_le_prod hstoch S
  refine le_trans h1 (Finset.prod_le_prod (fun ℓ _ => dobrushin_nonneg _) fun ℓ _ => ?_)
  rw [dobrushin_eq_dobrushinCoeff]
  exact (dobrushin_rowSoftmaxTemp_le_tanh_hodge (β ℓ) (hβ ℓ) (Lmat ℓ)).1

/-- Equivalent `SequenceOptim.Foundations.DobrushinHodgeRankCollapse.dobrushinCoeff` phrasing of `virtualPath_dobrushin_hodge_bound`. -/
theorem virtualPath_dobrushinCoeff_hodge_bound {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ) (S : Finset (Fin L)) :
    dobrushinCoeff (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S) ≤
      ∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) := by
  rw [← dobrushin_eq_dobrushinCoeff]
  exact virtualPath_dobrushin_hodge_bound β hβ Lmat S

/-- **Exponential Contraction in Virtual Path Length `|S|`:**
Whenever every active layer `ℓ ∈ S` satisfies `tanh(β_ℓ Ω(L_ℓ) / 4) ≤ ρ`,
`τ(pathAttn A S) ≤ ρ ^ S.card` (decaying exponentially in path depth `|S|` for `ρ < 1`). -/
theorem virtualPath_dobrushin_exp_decay_in_length {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (S : Finset (Fin L)) {ρ : ℝ}
    (hρ : ∀ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) ≤ ρ) :
    dobrushin (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S) ≤ ρ ^ S.card := by
  have hbd := virtualPath_dobrushin_hodge_bound β hβ Lmat S
  have hprod_le : ∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) ≤ ∏ _ℓ ∈ S, ρ := by
    refine Finset.prod_le_prod (fun ℓ _ => ?_) hρ
    have hnn : 0 ≤ dobrushinCoeff (rowSoftmaxTemp (β ℓ) (Lmat ℓ)) := dobrushinCoeff_nonneg _
    exact le_trans hnn (dobrushin_rowSoftmaxTemp_le_tanh_hodge (β ℓ) (hβ ℓ) (Lmat ℓ)).1
  rw [Finset.prod_const] at hprod_le
  exact le_trans hbd hprod_le

/-- If ANY active layer `ℓ₀ ∈ S` has zero 4-cycle Hodge oscillation (`Ω(L_{ℓ₀}) = 0`), the entire
depth-`|S|` virtual path collapses identically to rank 1 (`∀ i i' j, P i j = P i' j`). -/
theorem virtualPath_rankOne_of_any_flat_layer {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (S : Finset (Fin L)) {ℓ₀ : Fin L} (hmem : ℓ₀ ∈ S) (hflat : hodgeOscillation (Lmat ℓ₀) = 0) :
    ∀ i i' j : N,
      pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S i j =
        pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S i' j := by
  rw [← AlgebraicInference.Foundations.DobrushinContraction.dobrushin_eq_zero_iff]
  apply le_antisymm _ (dobrushin_nonneg _)
  have hbd := virtualPath_dobrushin_hodge_bound β hβ Lmat S
  have hzero : ∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) = 0 :=
    Finset.prod_eq_zero hmem (by rw [hflat, mul_zero, zero_div, Real.tanh_zero])
  linarith

/-- View row `i` of a token matrix `X : Matrix N d ℝ` as a Euclidean vector in `EuclideanSpace ℝ d`. -/
def toRowVec (X : Matrix N d ℝ) (i : N) : EuclideanSpace ℝ d :=
  WithLp.toLp 2 (X i)

/-- Euclidean token-spread convex-hull diameter `max_{i, j} ‖X_i - X_j‖₂`. -/
noncomputable def matRowDiam (X : Matrix N d ℝ) : ℝ :=
  AlgebraicInference.Foundations.DobrushinContraction.vecDiam (toRowVec X)

omit [DecidableEq N] [DecidableEq d] in
theorem matRowDiam_nonneg (X : Matrix N d ℝ) : 0 ≤ matRowDiam X :=
  AlgebraicInference.Foundations.DobrushinContraction.vecDiam_nonneg (toRowVec X)

omit [Fintype N] [Nonempty N] [DecidableEq N] [Fintype d] [DecidableEq d] in
theorem toRowVec_add (X Y : Matrix N d ℝ) (i : N) :
    toRowVec (X + Y) i = toRowVec X i + toRowVec Y i := by
  ext c
  rfl

omit [Fintype N] [Nonempty N] [DecidableEq N] [Fintype d] [DecidableEq d] in
theorem toRowVec_sum {ι : Type*} (T : Finset ι) (F : ι → Matrix N d ℝ) (i : N) :
    toRowVec (∑ s ∈ T, F s) i = ∑ s ∈ T, toRowVec (F s) i := by
  ext c
  simp [toRowVec, Matrix.sum_apply]

omit [Nonempty N] [DecidableEq N] [Fintype d] [DecidableEq d] in
theorem toRowVec_mul_eq_matApply (A : Matrix N N ℝ) (X : Matrix N d ℝ) :
    toRowVec (A * X) = matApply A (toRowVec X) := by
  funext i
  ext c
  simp [toRowVec, matApply, Matrix.mul_apply]

omit [DecidableEq N] [DecidableEq d] in
/-- Left-multiplication by any row-stochastic attention pattern `A` contracts Euclidean token
diameter by at most `dobrushin A`. -/
theorem matRowDiam_mul_left_le {A : Matrix N N ℝ} (hA : IsRowStochastic A) (X : Matrix N d ℝ) :
    matRowDiam (A * X) ≤ dobrushin A * matRowDiam X := by
  unfold matRowDiam
  rw [toRowVec_mul_eq_matApply]
  exact dobrushin_diam_contraction hA (toRowVec X)

/-- Every virtual attention path `S` contracts the Euclidean token spread of `X₀ * pathOV OV S` by
at most `∏_{ℓ ∈ S} tanh(β_ℓ Ω(L_ℓ) / 4)`. -/
theorem virtualPath_diam_hodge_bound {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (X₀ : Matrix N d ℝ) (S : Finset (Fin L)) :
    matRowDiam (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S * X₀ * pathOV OV S) ≤
      (∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4)) *
        matRowDiam (X₀ * pathOV OV S) := by
  have hstoch : IsRowStochastic (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S) :=
    pathAttn_isRowStochastic (fun ℓ => rowSoftmaxTemp_isRowStochastic (β ℓ) (Lmat ℓ)) S
  rw [Matrix.mul_assoc]
  have h1 := matRowDiam_mul_left_le hstoch (X₀ * pathOV OV S)
  exact le_trans h1
    (mul_le_mul_of_nonneg_right (virtualPath_dobrushin_hodge_bound β hβ Lmat S)
      (matRowDiam_nonneg _))

omit [DecidableEq N] in
/-- Layer-wise OV Lipschitz-gain composition along any active path `S : Finset (Fin L)`. -/
theorem pathOV_diam_le_prod :
    ∀ {L : ℕ} {OV : Fin L → Matrix d d ℝ} {g : Fin L → ℝ},
      (∀ ℓ, 0 ≤ g ℓ) →
      (∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X) →
      ∀ (S : Finset (Fin L)) (X₀ : Matrix N d ℝ),
        matRowDiam (X₀ * pathOV OV S) ≤ (∏ ℓ ∈ S, g ℓ) * matRowDiam X₀
  | 0, _, _, _, _, S, X₀ => by
    have hS : S = ∅ := Finset.eq_empty_of_isEmpty S
    subst hS
    simp [pathOV]
  | L + 1, OV, g, hg, hOV, S, X₀ => by
    unfold pathOV
    have ih := pathOV_diam_le_prod (fun i : Fin L => hg i.castSucc)
      (fun i X => hOV i.castSucc X) (restrictInit S) X₀
    split_ifs with hmem
    · rw [prod_fin_succ_of_mem g hmem, ← Matrix.mul_assoc]
      have hlast := hOV (Fin.last L)
        (X₀ * pathOV (fun i : Fin L => OV i.castSucc) (restrictInit S))
      calc matRowDiam (X₀ * pathOV (fun i : Fin L => OV i.castSucc) (restrictInit S) * OV (Fin.last L))
          ≤ g (Fin.last L) *
              matRowDiam (X₀ * pathOV (fun i : Fin L => OV i.castSucc) (restrictInit S)) := hlast
        _ ≤ g (Fin.last L) * ((∏ i ∈ restrictInit S, g i.castSucc) * matRowDiam X₀) :=
              mul_le_mul_of_nonneg_left ih (hg (Fin.last L))
        _ = g (Fin.last L) * (∏ i ∈ restrictInit S, g i.castSucc) * matRowDiam X₀ := by ring
    · rw [prod_fin_succ_of_notMem g hmem]
      exact ih

/-- Combined Hodge-contraction × OV-gain diameter ceiling for every virtual path `S`. -/
theorem virtualPath_diam_hodge_gain_bound {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (g : Fin L → ℝ) (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X)
    (X₀ : Matrix N d ℝ) (S : Finset (Fin L)) :
    matRowDiam (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S * X₀ * pathOV OV S) ≤
      (∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) * matRowDiam X₀ := by
  have h1 := virtualPath_diam_hodge_bound β hβ Lmat OV X₀ S
  have h2 := pathOV_diam_le_prod hg hOV S X₀
  have hprod_nn : 0 ≤ ∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) := by
    refine Finset.prod_nonneg fun ℓ _ => ?_
    exact le_trans (dobrushinCoeff_nonneg _)
      (dobrushin_rowSoftmaxTemp_le_tanh_hodge (β ℓ) (hβ ℓ) (Lmat ℓ)).1
  calc matRowDiam (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S * X₀ * pathOV OV S)
      ≤ (∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4)) *
          matRowDiam (X₀ * pathOV OV S) := h1
    _ ≤ (∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4)) *
          ((∏ ℓ ∈ S, g ℓ) * matRowDiam X₀) := mul_le_mul_of_nonneg_left h2 hprod_nn
    _ = (∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) * matRowDiam X₀ := by
          rw [← mul_assoc, Finset.prod_mul_distrib]

end VirtualPathContraction

/-! ## 3. Exact Skip-Connection Anti-Collapse Floor -/

section SkipAntiCollapse

/-- **Universal Reverse-Triangle Diameter Lower Bound (Any Real Normed Space `E`):**
`vecDiam X₀ - ∑_{s ∈ T} vecDiam (P s) ≤ vecDiam (X₀ + ∑_{s ∈ T} P s)`. -/
theorem vecDiam_add_sum_ge {N ι : Type*} [Fintype N] [Nonempty N]
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (X₀ : N → E) (P : ι → N → E) (T : Finset ι) :
    AlgebraicInference.Foundations.DobrushinContraction.vecDiam X₀ -
        ∑ s ∈ T, AlgebraicInference.Foundations.DobrushinContraction.vecDiam (P s) ≤
      AlgebraicInference.Foundations.DobrushinContraction.vecDiam (fun i => X₀ i + ∑ s ∈ T, P s i) := by
  obtain ⟨pq, _, hpq⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty :
    (Finset.univ : Finset (N × N)).Nonempty) (fun pq : N × N => ‖X₀ pq.1 - X₀ pq.2‖)
  have hbase : ‖X₀ pq.1 - X₀ pq.2‖ = AlgebraicInference.Foundations.DobrushinContraction.vecDiam X₀ := hpq.symm
  have hle_out :
      ‖(X₀ pq.1 + ∑ s ∈ T, P s pq.1) - (X₀ pq.2 + ∑ s ∈ T, P s pq.2)‖ ≤
        AlgebraicInference.Foundations.DobrushinContraction.vecDiam (fun i => X₀ i + ∑ s ∈ T, P s i) :=
    Finset.le_sup' (fun ab : N × N => ‖(X₀ ab.1 + ∑ s ∈ T, P s ab.1) -
      (X₀ ab.2 + ∑ s ∈ T, P s ab.2)‖) (Finset.mem_univ pq)
  have hsplit :
      X₀ pq.1 - X₀ pq.2 =
        ((X₀ pq.1 + ∑ s ∈ T, P s pq.1) - (X₀ pq.2 + ∑ s ∈ T, P s pq.2)) -
          ∑ s ∈ T, (P s pq.1 - P s pq.2) := by
    rw [Finset.sum_sub_distrib]
    abel
  have htri :
      ‖X₀ pq.1 - X₀ pq.2‖ ≤
        ‖(X₀ pq.1 + ∑ s ∈ T, P s pq.1) - (X₀ pq.2 + ∑ s ∈ T, P s pq.2)‖ +
          ‖∑ s ∈ T, (P s pq.1 - P s pq.2)‖ := by
    conv_lhs => rw [hsplit]
    exact norm_sub_le _ _
  have hsum_norm :
      ‖∑ s ∈ T, (P s pq.1 - P s pq.2)‖ ≤
        ∑ s ∈ T, AlgebraicInference.Foundations.DobrushinContraction.vecDiam (P s) := by
    refine le_trans (norm_sum_le _ _) (Finset.sum_le_sum fun s _ => ?_)
    exact Finset.le_sup' (fun ab : N × N => ‖P s ab.1 - P s ab.2‖) (Finset.mem_univ pq)
  linarith

variable {N d : Type*} [Fintype N] [Nonempty N] [DecidableEq N] [Fintype d] [DecidableEq d]

/-- **MAIN THEOREM 3 — Exact Skip-Connection Anti-Collapse Floor:**
Separating the `S = ∅` identity skip path `X₀` from all `2^L - 1` active attention paths proves
`matRowDiam X₀ - ∑_{S ≠ ∅} matRowDiam (pathAttn A S * X₀ * pathOV OV S) ≤ matRowDiam (stackOut A OV X₀)`. -/
theorem skip_path_prevents_rank_collapse {L : ℕ}
    (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ) (X₀ : Matrix N d ℝ) :
    matRowDiam X₀ -
        ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
          matRowDiam (pathAttn A S * X₀ * pathOV OV S) ≤
      matRowDiam (stackOut A OV X₀) := by
  have hrow : toRowVec (stackOut A OV X₀) =
      fun i => toRowVec X₀ i +
        ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
          toRowVec (pathAttn A S * X₀ * pathOV OV S) i := by
    funext i
    rw [transformer_L_layer_skip_split, toRowVec_add, toRowVec_sum]
  unfold matRowDiam
  rw [hrow]
  exact vecDiam_add_sum_ge (toRowVec X₀)
    (fun S => toRowVec (pathAttn A S * X₀ * pathOV OV S))
    ((Finset.univ : Finset (Finset (Fin L))).erase ∅)

/-- Strict positive diversity retention whenever active attention paths contribute strictly less
total spread than `matRowDiam X₀`. -/
theorem skip_path_strict_diversity_retained {L : ℕ}
    (A : Fin L → Matrix N N ℝ) (OV : Fin L → Matrix d d ℝ) (X₀ : Matrix N d ℝ)
    (hlt : ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
        matRowDiam (pathAttn A S * X₀ * pathOV OV S) < matRowDiam X₀) :
    0 < matRowDiam (stackOut A OV X₀) := by
  linarith [skip_path_prevents_rank_collapse A OV X₀]

/-- Exact multilinear expansion `∑_{S ⊆ Fin L} ∏_{ℓ ∈ S} c_ℓ = ∏_{ℓ : Fin L} (1 + c_ℓ)`. -/
theorem sum_prod_subsets_eq_prod_one_add :
    ∀ {L : ℕ} (c : Fin L → ℝ),
      ∑ S : Finset (Fin L), ∏ ℓ ∈ S, c ℓ = ∏ ℓ : Fin L, (1 + c ℓ)
  | 0, c => by
    have huniv : (Finset.univ : Finset (Finset (Fin 0))) = {∅} := by
      ext S; simp [Finset.eq_empty_of_isEmpty]
    rw [huniv, Finset.sum_singleton]
    simp
  | L + 1, c => by
    rw [sum_finset_fin_succ, Fin.prod_univ_castSucc]
    have h1 :
        ∑ S' : Finset (Fin L), ∏ ℓ ∈ liftInit S', c ℓ =
          ∏ i : Fin L, (1 + c i.castSucc) := by
      rw [← sum_prod_subsets_eq_prod_one_add (fun i : Fin L => c i.castSucc)]
      refine Finset.sum_congr rfl fun S' _ => ?_
      rw [prod_fin_succ_of_notMem c (last_notMem_liftInit S'), restrictInit_liftInit]
    have h2 :
        ∑ S' : Finset (Fin L), ∏ ℓ ∈ liftInitWithLast S', c ℓ =
          c (Fin.last L) * ∏ i : Fin L, (1 + c i.castSucc) := by
      rw [← sum_prod_subsets_eq_prod_one_add (fun i : Fin L => c i.castSucc), Finset.mul_sum]
      refine Finset.sum_congr rfl fun S' _ => ?_
      rw [prod_fin_succ_of_mem c (last_mem_liftInitWithLast S'), restrictInit_liftInitWithLast]
    rw [h1, h2]
    ring

/-- Sum of nonempty subset products equals `(∏_ℓ (1 + c_ℓ)) - 1`. -/
theorem sum_prod_nonempty_subsets_eq_prod_one_add_sub_one {L : ℕ} (c : Fin L → ℝ) :
    ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅, ∏ ℓ ∈ S, c ℓ =
      (∏ ℓ : Fin L, (1 + c ℓ)) - 1 := by
  have hsplit :
      (∏ ℓ ∈ (∅ : Finset (Fin L)), c ℓ) +
        ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅, ∏ ℓ ∈ S, c ℓ =
        ∑ S : Finset (Fin L), ∏ ℓ ∈ S, c ℓ :=
    Finset.add_sum_erase Finset.univ (fun S => ∏ ℓ ∈ S, c ℓ) (Finset.mem_univ ∅)
  rw [Finset.prod_empty, sum_prod_subsets_eq_prod_one_add] at hsplit
  linarith

/-- **Closed-Form Hodge-Gain Skip-Connection Anti-Collapse Theorem:**
Summing `virtualPath_diam_hodge_gain_bound` across all `2^L - 1` active paths yields the exact
closed-form floor:
`(2 - ∏_{ℓ : Fin L} (1 + tanh(β_ℓ Ω(L_ℓ) / 4) * g_ℓ)) * matRowDiam X₀ ≤ matRowDiam (stackOut A OV X₀)`. -/
theorem skip_hodge_gain_anti_collapse_floor {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (g : Fin L → ℝ) (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X)
    (X₀ : Matrix N d ℝ) :
    (2 - ∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ)) *
        matRowDiam X₀ ≤
      matRowDiam (stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀) := by
  have hfloor := skip_path_prevents_rank_collapse
    (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀
  have hsum_le :
      ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
          matRowDiam (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S * X₀ * pathOV OV S) ≤
        ((∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ)) - 1) *
          matRowDiam X₀ := by
    calc ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
            matRowDiam (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) S * X₀ * pathOV OV S)
        ≤ ∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
            (∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) * matRowDiam X₀ :=
          Finset.sum_le_sum fun S _ =>
            virtualPath_diam_hodge_gain_bound β hβ Lmat OV g hg hOV X₀ S
      _ = (∑ S ∈ (Finset.univ : Finset (Finset (Fin L))).erase ∅,
            ∏ ℓ ∈ S, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) * matRowDiam X₀ :=
          (Finset.sum_mul _ _ _).symm
      _ = ((∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ)) - 1) *
            matRowDiam X₀ := by
          rw [sum_prod_nonempty_subsets_eq_prod_one_add_sub_one]
  linarith

/-- Whenever `∏_ℓ (1 + tanh(β_ℓ Ω(L_ℓ) / 4) * g_ℓ) < 2` and `0 < matRowDiam X₀`, the residual
transformer strictly avoids rank collapse (`0 < matRowDiam X_L`). -/
theorem skip_anti_collapse_pos_of_prod_lt_two {L : ℕ}
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (g : Fin L → ℝ) (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X)
    (X₀ : Matrix N d ℝ) (hX₀ : 0 < matRowDiam X₀)
    (hprod : ∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) < 2) :
    0 < matRowDiam (stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀) := by
  have hfloor := skip_hodge_gain_anti_collapse_floor β hβ Lmat OV g hg hOV X₀
  have hpos : 0 < (2 - ∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ)) *
      matRowDiam X₀ := mul_pos (by linarith) hX₀
  linarith

/-- **Depth-Uniform Anti-Collapse Under `c / L` Residual Scaling vs. Skip-Free Exponential Collapse:**
Under `1 / L` residual scaling `g_ℓ ≤ c / L` (`0 ≤ c < log 2`, `1 ≤ L`), the depth-`L` residual
transformer retains at least `(2 - exp c) * matRowDiam X₀ > 0` token diversity for **ALL depths
`L ≥ 1` uniformly**, whereas the pure skip-free attention product `pathAttn A univ * X₀` collapses
exponentially as `ρ^L * matRowDiam X₀`. -/
theorem skip_residual_scaling_uniform_anti_collapse {L : ℕ} (hL : 1 ≤ L)
    (β : Fin L → ℝ) (hβ : ∀ ℓ, 0 ≤ β ℓ) (Lmat : Fin L → Matrix N N ℝ)
    (OV : Fin L → Matrix d d ℝ) (g : Fin L → ℝ) (hg : ∀ ℓ, 0 ≤ g ℓ)
    (hOV : ∀ (ℓ : Fin L) (X : Matrix N d ℝ), matRowDiam (X * OV ℓ) ≤ g ℓ * matRowDiam X)
    {c ρ : ℝ} (hc_lt : c < Real.log 2)
    (hg_scale : ∀ ℓ : Fin L, g ℓ ≤ c / (L : ℝ))
    (hρ : ∀ ℓ : Fin L, Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) ≤ ρ)
    (X₀ : Matrix N d ℝ) :
    0 < 2 - Real.exp c ∧
      (2 - Real.exp c) * matRowDiam X₀ ≤
        matRowDiam (stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀) ∧
      matRowDiam (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) Finset.univ * X₀) ≤
        ρ ^ L * matRowDiam X₀ := by
  have hLpos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr (by omega)
  have hexp_lt2 : Real.exp c < 2 := by
    have h := Real.exp_lt_exp.mpr hc_lt
    rwa [Real.exp_log two_pos] at h
  have hprod_le_exp :
      ∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ) ≤ Real.exp c := by
    have hterm : ∀ ℓ : Fin L,
        1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ ≤ Real.exp (c / (L : ℝ)) := by
      intro ℓ
      have htanh_lt1 : Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) < 1 := by
        rw [Real.tanh_eq_sinh_div_cosh, div_lt_one (Real.cosh_pos _)]
        have hsub : Real.cosh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) -
            Real.sinh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) =
            Real.exp (-(β ℓ * hodgeOscillation (Lmat ℓ) / 4)) := by
          rw [Real.cosh_eq, Real.sinh_eq]; ring
        linarith [Real.exp_pos (-(β ℓ * hodgeOscillation (Lmat ℓ) / 4))]
      have hprod_term : Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ ≤ c / (L : ℝ) := by
        calc Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ
            ≤ 1 * g ℓ := mul_le_mul_of_nonneg_right htanh_lt1.le (hg ℓ)
          _ = g ℓ := one_mul _
          _ ≤ c / (L : ℝ) := hg_scale ℓ
      have hexp1 : 1 + c / (L : ℝ) ≤ Real.exp (c / (L : ℝ)) := by
        linarith [Real.add_one_le_exp (c / (L : ℝ))]
      linarith
    have hterm_nn : ∀ ℓ : Fin L,
        0 ≤ 1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ := by
      intro ℓ
      have ht_nn : 0 ≤ Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) :=
        le_trans (dobrushinCoeff_nonneg _)
          (dobrushin_rowSoftmaxTemp_le_tanh_hodge (β ℓ) (hβ ℓ) (Lmat ℓ)).1
      linarith [mul_nonneg ht_nn (hg ℓ)]
    calc ∏ ℓ : Fin L, (1 + Real.tanh (β ℓ * hodgeOscillation (Lmat ℓ) / 4) * g ℓ)
        ≤ ∏ _ℓ : Fin L, Real.exp (c / (L : ℝ)) :=
          Finset.prod_le_prod (fun ℓ _ => hterm_nn ℓ) (fun ℓ _ => hterm ℓ)
      _ = (Real.exp (c / (L : ℝ))) ^ L := by simp [Finset.prod_const]
      _ = Real.exp ((L : ℝ) * (c / (L : ℝ))) := (Real.exp_nat_mul _ L).symm
      _ = Real.exp c := by rw [mul_div_cancel₀ c hLpos.ne']
  have hfloor := skip_hodge_gain_anti_collapse_floor β hβ Lmat OV g hg hOV X₀
  have hskip_bound :
      (2 - Real.exp c) * matRowDiam X₀ ≤
        matRowDiam (stackOut (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) OV X₀) :=
    le_trans (mul_le_mul_of_nonneg_right (by linarith) (matRowDiam_nonneg X₀)) hfloor
  have hpure_bound :
      matRowDiam (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) Finset.univ * X₀) ≤
        ρ ^ L * matRowDiam X₀ := by
    have hstoch : IsRowStochastic (pathAttn (fun ℓ => rowSoftmaxTemp (β ℓ) (Lmat ℓ)) Finset.univ) :=
      pathAttn_isRowStochastic (fun ℓ => rowSoftmaxTemp_isRowStochastic (β ℓ) (Lmat ℓ)) Finset.univ
    have h1 := matRowDiam_mul_left_le hstoch X₀
    have h2 := virtualPath_dobrushin_exp_decay_in_length β hβ Lmat Finset.univ (fun ℓ _ => hρ ℓ)
    rw [Finset.card_univ, Fintype.card_fin] at h2
    exact le_trans h1 (mul_le_mul_of_nonneg_right h2 (matRowDiam_nonneg X₀))
  exact ⟨by linarith, hskip_bound, hpure_bound⟩

end SkipAntiCollapse

end SequenceOptim.Foundations.MultiLayerTransformerPathAlgebra
