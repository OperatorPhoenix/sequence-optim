import Mathlib
import VerificationKernel.Kernel.Decisions.NormalizedFlipRadius

/-!
# Normalized Linear Readout Cells and `T10` `RT5` / `RT6` Routing Obstructions

Convexity of closed, strict, and lowest-index tie-broken greedy cells (`closedGreedyCell_convex`,
`strictGreedyCell_convex`, `tieBrokenGreedyCell_convex`), convexity of the `D1` open image ball
(`normImageBall_convex`), `RT6` triple and topological adjacency routing obstructions
(`rt6_triple_obstruction`, `rt6_adjacency_obstruction`), and `RT5` destination invariance
(`rt5_routing_sound`).
-/

namespace SequenceOptim.Foundations.ReadoutConvexityLinear
open VerificationKernel.Foundations.DecisionContracts.ReadoutConvexity

open scoped BigOperators
open Finset

section LinearReadout

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable {K : Type*}

/-- Closed greedy cell `C̄_k`: states where `k` achieves maximal logit (ties allowed). -/
def ClosedGreedyCell (a : K → E) (c : K → ℝ) (k : K) : Set E :=
  {ν : E | ∀ j : K, logit a c j ν ≤ logit a c k ν}

/-- Strict greedy cell `G_k`: states where `k` strictly beats every rival `j ≠ k`. -/
def StrictGreedyCell (a : K → E) (c : K → ℝ) (k : K) : Set E :=
  {ν : E | ∀ j : K, j ≠ k → logit a c j ν < logit a c k ν}

/-- FM.100 / FM.101 lowest-index tie-broken greedy cell `C_k`. -/
def TieBrokenGreedyCell [LinearOrder K] (a : K → E) (c : K → ℝ) (k : K) : Set E :=
  {ν : E | (∀ j : K, logit a c j ν ≤ logit a c k ν) ∧
    (∀ j : K, j < k → logit a c j ν < logit a c k ν)}

/-- The `T10` `D1` open normalized image ball `{ν : E | ‖ν‖² < D}`. -/
def normImageBall (D : ℝ) : Set E :=
  {ν : E | ‖ν‖ ^ 2 < D}

private lemma convex_comb_lt {α β u₁ u₂ v₁ v₂ : ℝ} (hα : 0 ≤ α) (hβ : 0 ≤ β) (hαβ : α + β = 1)
    (h1 : u₁ < v₁) (h2 : u₂ < v₂) : α * u₁ + β * u₂ < α * v₁ + β * v₂ := by
  rcases eq_or_lt_of_le hα with rfl | hαpos
  · have hβ1 : β = 1 := by linarith
    subst hβ1; simpa using h2
  · exact add_lt_add_of_lt_of_le (mul_lt_mul_of_pos_left h1 hαpos) (mul_le_mul_of_nonneg_left h2.le hβ)

theorem logit_convex_comb (a : K → E) (c : K → ℝ) (k : K) {x y : E} {α β : ℝ}
    (hαβ : α + β = 1) :
    logit a c k (α • x + β • y) = α * logit a c k x + β * logit a c k y := by
  unfold logit
  rw [inner_add_right, real_inner_smul_right, real_inner_smul_right]
  have hc : c k = (α + β) * c k := by rw [hαβ, one_mul]
  linarith

theorem margin_sub_eq_inner (a : K → E) (c : K → ℝ) (s j : K) (x y : E) :
    margin a c s j x - margin a c s j y = inner ℝ (a s - a j) (x - y) := by
  unfold margin logit; rw [inner_sub_left, inner_sub_right, inner_sub_right]; ring

/-- Every closed greedy cell on normalized coordinates `ν` is convex. -/
theorem closedGreedyCell_convex (a : K → E) (c : K → ℝ) (k : K) :
    Convex ℝ (ClosedGreedyCell a c k) := fun _ hx _ hy _ _ hα hβ hαβ j => by
  rw [logit_convex_comb a c j hαβ, logit_convex_comb a c k hαβ]
  exact add_le_add (mul_le_mul_of_nonneg_left (hx j) hα) (mul_le_mul_of_nonneg_left (hy j) hβ)

/-- Every strict greedy cell on normalized coordinates `ν` is convex. -/
theorem strictGreedyCell_convex (a : K → E) (c : K → ℝ) (k : K) :
    Convex ℝ (StrictGreedyCell a c k) := fun _ hx _ hy _ _ hα hβ hαβ j hjk => by
  rw [logit_convex_comb a c j hαβ, logit_convex_comb a c k hαβ]
  exact convex_comb_lt hα hβ hαβ (hx j hjk) (hy j hjk)

/-- Every FM.101 lowest-index tie-broken greedy cell `C_k` is convex. -/
theorem tieBrokenGreedyCell_convex [LinearOrder K] (a : K → E) (c : K → ℝ) (k : K) :
    Convex ℝ (TieBrokenGreedyCell a c k) := fun _ hx _ hy _ _ hα hβ hαβ =>
  ⟨closedGreedyCell_convex a c k hx.1 hy.1 hα hβ hαβ, fun j hjk => by
    rw [logit_convex_comb a c j hαβ, logit_convex_comb a c k hαβ]
    exact convex_comb_lt hα hβ hαβ (hx.2 j hjk) (hy.2 j hjk)⟩

/-- Every closed greedy cell is topologically closed in `E`. -/
theorem closedGreedyCell_isClosed (a : K → E) (c : K → ℝ) (k : K) :
    IsClosed (ClosedGreedyCell a c k) := by
  have hset : ClosedGreedyCell a c k = ⋂ j : K, {ν : E | logit a c j ν ≤ logit a c k ν} := by
    ext ν; simp [ClosedGreedyCell]
  rw [hset]
  exact isClosed_iInter fun j => isClosed_le
    ((continuous_const.inner continuous_id).add continuous_const)
    ((continuous_const.inner continuous_id).add continuous_const)

/-- Distinct FM.101 tie-broken greedy cells are pairwise disjoint. -/
theorem tieBrokenGreedyCell_disjoint [LinearOrder K] (a : K → E) (c : K → ℝ) {k₁ k₂ : K}
    (hne : k₁ ≠ k₂) :
    Disjoint (TieBrokenGreedyCell a c k₁) (TieBrokenGreedyCell a c k₂) :=
  Set.disjoint_left.mpr fun _ h1 h2 =>
    (lt_or_gt_of_ne hne).elim (fun hlt => not_lt_of_ge (h1.1 k₂) (h2.2 k₁ hlt))
      (fun hgt => not_lt_of_ge (h2.1 k₁) (h1.2 k₂ hgt))

/-- Existence of the unique FM.101 lowest-index greedy winner on every finite nonempty vocabulary. -/
theorem exists_tieBrokenGreedyCell [LinearOrder K] [Fintype K] [Nonempty K]
    (a : K → E) (c : K → ℝ) (ν : E) :
    ∃ k : K, ν ∈ TieBrokenGreedyCell a c k := by
  classical
  obtain ⟨m, _, hm⟩ := Finset.exists_max_image Finset.univ (fun j => logit a c j ν) Finset.univ_nonempty
  let M : Finset K := Finset.univ.filter (fun j => logit a c j ν = logit a c m ν)
  have hMne : M.Nonempty := ⟨m, Finset.mem_filter.mpr ⟨Finset.mem_univ m, rfl⟩⟩
  let k := M.min' hMne
  have hkeq : logit a c k ν = logit a c m ν := (Finset.mem_filter.mp (Finset.min'_mem M hMne)).2
  refine ⟨k, fun j => hkeq ▸ hm j (Finset.mem_univ j), fun j hjk =>
    lt_of_le_of_ne (hkeq ▸ hm j (Finset.mem_univ j)) fun hjeq =>
      not_lt_of_ge (Finset.min'_le M j (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hjeq.trans hkeq⟩)) hjk⟩

/-- The `D1` open image ball `{ν : E | ‖ν‖² < D}` is convex. -/
theorem normImageBall_convex (D : ℝ) : Convex ℝ (normImageBall (E := E) D) := fun x hx y hy α β hα hβ hαβ => by
  change ‖α • x + β • y‖ ^ 2 < D
  have htri : ‖α • x + β • y‖ ≤ α * ‖x‖ + β * ‖y‖ := by
    simpa [norm_smul, Real.norm_eq_abs, abs_of_nonneg hα, abs_of_nonneg hβ] using norm_add_le (α • x) (β • y)
  have hsq : ‖α • x + β • y‖ ^ 2 ≤ (α * ‖x‖ + β * ‖y‖) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) htri 2
  have hquad : (α * ‖x‖ + β * ‖y‖) ^ 2 ≤ α * ‖x‖ ^ 2 + β * ‖y‖ ^ 2 := by
    have h1 : α * ‖x‖ ^ 2 + β * ‖y‖ ^ 2 - (α * ‖x‖ + β * ‖y‖) ^ 2 = α * β * (‖x‖ - ‖y‖) ^ 2 := by
      have := congrArg (· * (α * ‖x‖ ^ 2 + β * ‖y‖ ^ 2)) hαβ; nlinarith
    nlinarith [mul_nonneg hα hβ, sq_nonneg (‖x‖ - ‖y‖)]
  have hstrict : α * ‖x‖ ^ 2 + β * ‖y‖ ^ 2 < D := by
    have := convex_comb_lt hα hβ hαβ hx hy
    rwa [← add_mul, hαβ, one_mul] at this
  linarith

/-- **`T10` `RT6` Triple Routing Obstruction (`readout.py:routing_obstruction`):**
if a linear readout `(a', c')` serves `s` at `x` and strictly serves a distinct token `j ≠ s` at
an interior convex combination `p = (1 - t) • x + t • z` (`t ∈ [0, 1]`), then `(a', c')` cannot
serve `s` at `z`. -/
theorem rt6_triple_obstruction (a' : K → E) (c' : K → ℝ) {s j : K} (hjs : j ≠ s)
    {x z : E} {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hx : x ∈ ClosedGreedyCell a' c' s)
    (hp : (1 - t) • x + t • z ∈ StrictGreedyCell a' c' j) :
    z ∉ ClosedGreedyCell a' c' s := fun hz =>
  not_lt_of_ge (closedGreedyCell_convex a' c' s hx hz (sub_nonneg.mpr ht1) ht0 (by ring) j) (hp s hjs.symm)

/-- **`T10` `RT6` Adjacency Exclusion Obstruction (`readout.py:adjacency_exclusion`):**
if `ClosedGreedyCell a c s` and `ClosedGreedyCell a c h` are disjoint, no linear readout edit
`(a', c')` preserving every lowest-index decision outside `TieBrokenGreedyCell a c h` can route
a point `z ∈ C_h` into `s` when `C_s` is nonempty. -/
theorem rt6_adjacency_obstruction [LinearOrder K] [Fintype K] [Nonempty K]
    (a a' : K → E) (c c' : K → ℝ) {s h : K} {x z : E}
    (hdisj : Disjoint (ClosedGreedyCell a c s) (ClosedGreedyCell a c h))
    (hx : x ∈ TieBrokenGreedyCell a c s)
    (hz : z ∈ TieBrokenGreedyCell a c h)
    (hpres : ∀ ν : E, ∀ k : K, k ≠ h →
      ν ∈ TieBrokenGreedyCell a c k → ν ∈ TieBrokenGreedyCell a' c' k) :
    z ∉ TieBrokenGreedyCell a' c' s := by
  intro hz'
  have hsh : s ≠ h := fun heq => Set.disjoint_left.mp hdisj hx.1 (heq ▸ hx.1)
  have hx' : x ∈ TieBrokenGreedyCell a' c' s := hpres x s hsh hx
  let γ : ℝ → E := fun t => (1 - t) • x + t • z
  have hγ_cont : Continuous γ :=
    ((continuous_const.sub continuous_id).smul continuous_const).add (continuous_id.smul continuous_const)
  let U : Set ℝ := γ ⁻¹' ClosedGreedyCell a c s
  let V : Set ℝ := γ ⁻¹' ClosedGreedyCell a c h
  have hsub : Set.Icc (0 : ℝ) 1 ⊆ U ∪ V := fun t ht => by
    have hseg : γ t ∈ TieBrokenGreedyCell a' c' s :=
      tieBrokenGreedyCell_convex a' c' s hx' hz' (sub_nonneg.mpr ht.2) ht.1 (by ring)
    obtain ⟨k, hk⟩ := exists_tieBrokenGreedyCell a c (γ t)
    by_cases hkh : k = h
    · subst hkh; exact Or.inr hk.1
    · have hks : k = s := by_contra fun hne =>
        Set.disjoint_left.mp (tieBrokenGreedyCell_disjoint a' c' hne) (hpres (γ t) k hkh hk) hseg
      subst hks; exact Or.inl hk.1
  have hdisj_UV : Set.Icc (0 : ℝ) 1 ∩ (U ∩ V) = ∅ := by
    ext t; simp only [Set.mem_inter_iff, Set.mem_empty_iff_false, iff_false, not_and]
    exact fun _ htU htV => Set.disjoint_left.mp hdisj htU htV
  have h0U : (0 : ℝ) ∈ U := by
    show (1 - (0 : ℝ)) • x + (0 : ℝ) • z ∈ ClosedGreedyCell a c s
    rw [sub_zero, one_smul, zero_smul, add_zero]; exact hx.1
  have h1V : (1 : ℝ) ∈ V := by
    show (1 - (1 : ℝ)) • x + (1 : ℝ) • z ∈ ClosedGreedyCell a c h
    rw [sub_self, zero_smul, one_smul, zero_add]; exact hz.1
  rcases isPreconnected_iff_subset_of_disjoint_closed.mp (isPreconnected_Icc (a := (0 : ℝ)) (b := 1))
      U V ((closedGreedyCell_isClosed a c s).preimage hγ_cont)
      ((closedGreedyCell_isClosed a c h).preimage hγ_cont) hsub hdisj_UV with hIccU | hIccV
  · exact Set.disjoint_left.mp hdisj (hIccU ⟨zero_le_one, le_rfl⟩) h1V
  · exact Set.disjoint_left.mp hdisj h0U (hIccV ⟨le_rfl, zero_le_one⟩)

/-- **`T10` `RT5` Destination Invariance (`readout.py:routing_check`):**
an edit `(a', c')` keeping every row outside hazard set `H` unchanged, strictly eliminating every
`h ∈ H` at `ν`, and leaving every `k ∉ H ∪ S` strictly beaten by some `s ∈ S` under `(a, c)`
routes every edited greedy winner at `ν` into `S`. -/
theorem rt5_routing_sound (a a' : K → E) (c c' : K → ℝ) (H S : Set K) (ν : E)
    (hkeep : ∀ k ∉ H, a' k = a k ∧ c' k = c k)
    (helim : ∀ h ∈ H, ∃ k ∉ H, logit a' c' h ν < logit a' c' k ν)
    (hexcl : ∀ k, k ∉ H → k ∉ S → ∃ s ∈ S, s ∉ H ∧ logit a c k ν < logit a c s ν)
    {w : K} (hw : ν ∈ ClosedGreedyCell a' c' w) :
    w ∈ S := by
  have hw_not_H : w ∉ H := fun hwH => let ⟨k, _, hlt⟩ := helim w hwH; not_lt_of_ge (hw k) hlt
  by_contra hw_not_S
  obtain ⟨s, _, hs_not_H, hlt⟩ := hexcl w hw_not_H hw_not_S
  have heq : ∀ k ∉ H, logit a' c' k ν = logit a c k ν := fun k hk => by
    unfold logit; rw [(hkeep k hk).1, (hkeep k hk).2]
  linarith [hw s, heq w hw_not_H, heq s hs_not_H]

end LinearReadout

end SequenceOptim.Foundations.ReadoutConvexityLinear
