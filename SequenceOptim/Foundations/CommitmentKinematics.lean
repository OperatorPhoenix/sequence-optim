import Mathlib

/-!
# Commitment Kinematics (`FM.765` Training-Axis Hybrid Calculus)

Machine-checked (`0 sorry`, standard axioms only, pure general-law extent) formalization of
`tools/atlas_tools/commitment/{calculus.py,trainer.py}` and `TRAINING_HYBRID_CALCULUS.md` /
`COMMITMENT_TIME_DERIVATION_S44.md`:

1. **Exact Three-Term Hybrid Decomposition (`FM.765`, `three_term_decomposition`,
   `two_term_decomposition_same_recipe`, `first_divergence_is_pure_term2`):**
   For ANY additive commutative group state space `Z` (`[AddCommGroup Z]`) and configuration-label
   type `B`, any two trajectories `z_{t+1} = F_t^{b_t}(z_t)` and `z'_{t+1} = F'_t^{b'_t}(z'_t)`
   satisfy the exact residual-zero telescope
   `z'_{t+1} - z_{t+1} = term1 + term2 + term3`.
   Under a shared recipe (`F' = F`), `term1 = 0`; from a shared initialization (`z'_0 = z_0`),
   identical configs force identical trajectories, and at the earliest divergence step `t`,
   `term3 = 0` and the entire divergence is pure `term2` with `b'_t ≠ b_t`.
2. **Per-Row Term-2 Support Localization (`factored_term2E_eq`,
   `factored_term2E_zero_off_support`):**
   In the factored bilinear update `E ← E - η (G Uᵀ)` with `G = invV * (P(E, U) - target(b))`,
   the probability matrix `P(E, U)` cancels identically in `term2`, so every unswitched target row
   has identically zero `term2` update on `E`.
3. **Gauge Invariance & Exceedance (`margin_gauge_invariant`, `margin_same_key_zero`,
   `exceedance_gauge_invariant`):**
   Proves `FM.246` row-centering gauge invariance of signed margins and direction-free exceedances,
   plus `FM.384` same-key degeneracy (`margin Z x a a = 0`).
4. **Exact `tau_commit` Onset Characterization & Status Trichotomy (`exists_durable_iff_last`,
   `isTauCommit_iff_durable_and_pred_lt`, `classifyCommitment`, `monotone_no_flicker`,
   `certifyCommitment_constant_config_refuses`):**
   Proves that a finite knot schedule `Fin (n + 1)` has a durable crossing iff `θ ≤ exc (Fin.last n)`,
   characterizes the unique earliest durable onset `τ_commit` as `IsDurableFrom ∧ (τ > 0 → exc (τ - 1) < θ)`
   (proving the `(last < θ, τ)` bracket is always adjacent whenever `τ > 0`), establishes the exact
   3-way trichotomy `{realized, flicker, rightCensored}`, proves monotone trajectories never flicker,
   and formalizes the `§9(b)` refusal certifying constant-config crossings as `smoothCrossing`.
5. **No-Event Certificate (`noEventOnWindow_iff_no_adjacent_flip`,
   `no_threshold_flip_of_total_variation`, `no_basin_flip_of_total_variation`,
   `divergence_exceeds_envelope_implies_event`, `no_basin_flip_of_lipschitz_clearance`):**
   Proves both the discrete knot-window constancy equivalence and exact algebraic conditions
   (total-variation margin/exceedance budgets and Lipschitz Term-3 propagation clearance)
   guaranteeing ZERO threshold or basin sign flips across `[0, T]`.
-/

namespace SequenceOptim.Foundations.CommitmentKinematics

open scoped BigOperators

/-! ## Section 1: Exact Three-Term Hybrid Decomposition (`FM.765`) -/

section ThreeTermDecomposition

variable {Z B : Type*} [AddCommGroup Z]

/-- **Term 1 (`FM.765`):** persistent update-rule / data difference within the primed configuration. -/
def term1 (F F' : ℕ → B → Z → Z) (b' : ℕ → B) (z' : ℕ → Z) (t : ℕ) : Z :=
  F' t (b' t) (z' t) - F t (b' t) (z' t)

/-- **Term 2 (`FM.765`):** discrete configuration-change event value evaluated at the primed state. -/
def term2 (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z' : ℕ → Z) (t : ℕ) : Z :=
  F t (b' t) (z' t) - F t (b t) (z' t)

/-- **Term 3 (`FM.765`):** smooth state propagation within the base configuration. -/
def term3 (F : ℕ → B → Z → Z) (b : ℕ → B) (z z' : ℕ → Z) (t : ℕ) : Z :=
  F t (b t) (z' t) - F t (b t) (z t)

/-- **Exact Three-Term Hybrid Identity (`FM.765`):**
`z'_{t+1} - z_{t+1} = term1 + term2 + term3` with zero algebraic residual. -/
theorem three_term_decomposition
    (F F' : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z) (t : ℕ)
    (hz : z (t + 1) = F t (b t) (z t))
    (hz' : z' (t + 1) = F' t (b' t) (z' t)) :
    z' (t + 1) - z (t + 1) =
      term1 F F' b' z' t + term2 F b b' z' t + term3 F b z z' t := by
  rw [hz, hz']
  unfold term1 term2 term3
  abel

/-- Residual-zero form of `FM.765`. -/
theorem three_term_residual_zero
    (F F' : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z) (t : ℕ)
    (hz : z (t + 1) = F t (b t) (z t))
    (hz' : z' (t + 1) = F' t (b' t) (z' t)) :
    (z' (t + 1) - z (t + 1)) -
      (term1 F F' b' z' t + term2 F b b' z' t + term3 F b z z' t) = 0 := by
  rw [three_term_decomposition F F' b b' z z' t hz hz', sub_self]

/-- Under a shared update rule (`F' = F`), Term 1 vanishes identically. -/
@[simp] theorem term1_eq_zero_same_recipe
    (F : ℕ → B → Z → Z) (b' : ℕ → B) (z' : ℕ → Z) (t : ℕ) :
    term1 F F b' z' t = 0 :=
  sub_self _

/-- Under a shared update rule (`F' = F`), the trajectory difference is exact `term2 + term3`. -/
theorem two_term_decomposition_same_recipe
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z) (t : ℕ)
    (hz : z (t + 1) = F t (b t) (z t))
    (hz' : z' (t + 1) = F t (b' t) (z' t)) :
    z' (t + 1) - z (t + 1) = term2 F b b' z' t + term3 F b z z' t := by
  have h := three_term_decomposition F F b b' z z' t hz hz'
  simpa using h

/-- Whenever the configuration labels agree at step `t`, Term 2 vanishes identically. -/
theorem term2_eq_zero_of_same_config
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z' : ℕ → Z) (t : ℕ)
    (hb : b' t = b t) :
    term2 F b b' z' t = 0 := by
  unfold term2
  rw [hb, sub_self]

/-- Whenever the states agree at step `t`, Term 3 vanishes identically. -/
theorem term3_eq_zero_of_same_state
    (F : ℕ → B → Z → Z) (b : ℕ → B) (z z' : ℕ → Z) (t : ℕ)
    (hz : z' t = z t) :
    term3 F b z z' t = 0 := by
  unfold term3
  rw [hz, sub_self]

omit [AddCommGroup Z] in
/-- **Counterfactual Twin Identity:** under a shared recipe and shared initialization, matching
configuration schedules across `[0, T)` force bit-identical trajectories across `[0, T]`. -/
theorem trajectory_eq_of_same_init_and_configs
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z) (T : ℕ)
    (hz : ∀ t < T, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F t (b' t) (z' t))
    (h0 : z' 0 = z 0)
    (hcfg : ∀ t < T, b' t = b t) :
    ∀ t ≤ T, z' t = z t := by
  intro t
  induction t with
  | zero =>
      intro _
      exact h0
  | succ t ih =>
      intro ht
      have hlt : t < T := Nat.lt_of_succ_le ht
      rw [hz' t hlt, hz t hlt, hcfg t hlt, ih (Nat.le_of_lt hlt)]

/-- **Exact Event-Localization Principle (`first_divergence_is_pure_term2`):**
Under a shared recipe (`F' = F`) and shared initialization (`z' 0 = z 0`), if two trajectories
differ at step `T`, then at the earliest divergence step `t < T`:
1. the trajectories agree through step `t` (`∀ s ≤ t, z' s = z s`),
2. a configuration switch occurred at `t` (`b' t ≠ b t`),
3. Term 3 vanishes (`term3 = 0`), and
4. the entire divergence `z' (t + 1) - z (t + 1)` equals the nonzero configuration-event value
   `term2 F b b' z' t`. -/
theorem first_divergence_is_pure_term2
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z) (T : ℕ)
    (hz : ∀ t < T, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F t (b' t) (z' t))
    (h0 : z' 0 = z 0)
    (hne : z' T ≠ z T) :
    ∃ t < T,
      (∀ s ≤ t, z' s = z s) ∧
      b' t ≠ b t ∧
      term3 F b z z' t = 0 ∧
      z' (t + 1) - z (t + 1) = term2 F b b' z' t ∧
      term2 F b b' z' t ≠ 0 := by
  classical
  have hex : ∃ s, s ≤ T ∧ z' s ≠ z s := ⟨T, le_rfl, hne⟩
  let s₀ := Nat.find hex
  have hs₀ : s₀ ≤ T ∧ z' s₀ ≠ z s₀ := Nat.find_spec hex
  have hs₀_pos : 0 < s₀ := by
    by_contra hzero
    have : s₀ = 0 := Nat.eq_zero_of_not_pos hzero
    rw [this] at hs₀
    exact hs₀.2 h0
  let t := s₀ - 1
  have ht_succ : t + 1 = s₀ := Nat.sub_add_cancel hs₀_pos
  have ht_lt : t < T := by omega
  have hagree : ∀ s ≤ t, z' s = z s := by
    intro s hs
    have hslt : s < s₀ := by omega
    by_contra hdiff
    exact Nat.find_min hex hslt ⟨by omega, hdiff⟩
  have hzt : z' t = z t := hagree t le_rfl
  have ht3 : term3 F b z z' t = 0 := term3_eq_zero_of_same_state F b z z' t hzt
  have hdecomp : z' (t + 1) - z (t + 1) = term2 F b b' z' t := by
    rw [two_term_decomposition_same_recipe F b b' z z' t (hz t ht_lt) (hz' t ht_lt), ht3,
      add_zero]
  have ht2_ne : term2 F b b' z' t ≠ 0 := by
    rw [← hdecomp, ht_succ]
    exact sub_ne_zero.mpr hs₀.2
  have hb_ne : b' t ≠ b t := by
    intro hbeq
    exact ht2_ne (term2_eq_zero_of_same_config F b b' z' t hbeq)
  exact ⟨t, ht_lt, hagree, hb_ne, ht3, hdecomp, ht2_ne⟩

end ThreeTermDecomposition

/-! ## Section 2: Per-Row Term-2 Support Localization for Factored Bilinear Trainers -/

section FactoredRowSupport

/-- One factored `E`-matrix gradient step `E ← E - η (G Uᵀ)` where
`G = invV * (P(E, U) - target)`, abstracting `trainer.py`'s `step_map` over arbitrary
dimensions `V, d` and arbitrary row-probability map `P` (e.g. `softmax_rows (E @ U)`). -/
def factoredStepE {V d : ℕ}
    (P : (Fin V → Fin d → ℝ) → (Fin d → Fin V → ℝ) → Fin V → Fin V → ℝ)
    (η invV : ℝ) (target : Fin V → Fin V → ℝ)
    (E : Fin V → Fin d → ℝ) (U : Fin d → Fin V → ℝ) :
    Fin V → Fin d → ℝ :=
  fun r j => E r j - η * ∑ k : Fin V, (invV * (P E U r k - target r k)) * U j k

/-- **Exact Term-2 Cancellation Identity on Factored `E`-Updates:**
Because Term 2 evaluates both configurations at the same `(E, U)`, the nonlinear probability
matrix `P(E, U)` cancels identically, leaving only `η * invV * ((target' - target) @ Uᵀ)`. -/
theorem factored_term2E_eq {V d : ℕ}
    (P : (Fin V → Fin d → ℝ) → (Fin d → Fin V → ℝ) → Fin V → Fin V → ℝ)
    (η invV : ℝ) (target target' : Fin V → Fin V → ℝ)
    (E : Fin V → Fin d → ℝ) (U : Fin d → Fin V → ℝ)
    (r : Fin V) (j : Fin d) :
    factoredStepE P η invV target' E U r j - factoredStepE P η invV target E U r j =
      η * invV * ∑ k : Fin V, (target' r k - target r k) * U j k := by
  unfold factoredStepE
  have hdiff :
      (∑ k : Fin V, (invV * (P E U r k - target r k)) * U j k) -
        (∑ k : Fin V, (invV * (P E U r k - target' r k)) * U j k) =
      invV * ∑ k : Fin V, (target' r k - target r k) * U j k := by
    rw [← Finset.sum_sub_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro k _
    ring
  calc
    (E r j - η * ∑ k : Fin V, (invV * (P E U r k - target' r k)) * U j k) -
        (E r j - η * ∑ k : Fin V, (invV * (P E U r k - target r k)) * U j k)
      = η * ((∑ k : Fin V, (invV * (P E U r k - target r k)) * U j k) -
          (∑ k : Fin V, (invV * (P E U r k - target' r k)) * U j k)) := by ring
    _ = η * (invV * ∑ k : Fin V, (target' r k - target r k) * U j k) := by rw [hdiff]
    _ = η * invV * ∑ k : Fin V, (target' r k - target r k) * U j k := by ring

/-- **Row-Support Localization (`calculus.py` lines 13–15, 70–74):**
Any row `r` whose target distribution is unchanged (`target' r = target r`) has identically zero
Term-2 update on `E` across all embedding coordinates `j`. -/
theorem factored_term2E_zero_off_support {V d : ℕ}
    (P : (Fin V → Fin d → ℝ) → (Fin d → Fin V → ℝ) → Fin V → Fin V → ℝ)
    (η invV : ℝ) (target target' : Fin V → Fin V → ℝ)
    (E : Fin V → Fin d → ℝ) (U : Fin d → Fin V → ℝ)
    (r : Fin V) (hrow : ∀ k : Fin V, target' r k = target r k) (j : Fin d) :
    factoredStepE P η invV target' E U r j - factoredStepE P η invV target E U r j = 0 := by
  rw [factored_term2E_eq]
  have hsum : (∑ k : Fin V, (target' r k - target r k) * U j k) = 0 := by
    apply Finset.sum_eq_zero
    intro k _
    rw [hrow k, sub_self, zero_mul]
  rw [hsum, mul_zero]

end FactoredRowSupport

/-! ## Section 3: Margin Gauge Invariance & Direction-Free Exceedance (`FM.246`, `FM.384`) -/

section MarginAndExceedance

/-- Signed logit margin `m_{xab} = Z[x, a] - Z[x, b]` (`FM.384`). -/
def margin {V : ℕ} (Z : Fin V → Fin V → ℝ) (x a b : Fin V) : ℝ :=
  Z x a - Z x b

/-- Per-row additive gauge shift `(rowShift Z κ)[r, k] = Z[r, k] + κ[r]` (`FM.246`). -/
def rowShift {V : ℕ} (Z : Fin V → Fin V → ℝ) (κ : Fin V → ℝ) : Fin V → Fin V → ℝ :=
  fun r k => Z r k + κ r

/-- **`FM.246` Gauge Invariance:** signed margins are invariant under arbitrary per-row shifts. -/
theorem margin_gauge_invariant {V : ℕ} (Z : Fin V → Fin V → ℝ) (κ : Fin V → ℝ)
    (x a b : Fin V) :
    margin (rowShift Z κ) x a b = margin Z x a b := by
  unfold margin rowShift
  ring

/-- **`FM.384` Same-Key Degeneracy:** equal keys produce identically zero margin (VOID domain
boundary). -/
@[simp] theorem margin_same_key_zero {V : ℕ} (Z : Fin V → Fin V → ℝ) (x a : Fin V) :
    margin Z x a a = 0 :=
  sub_self _

/-- Direction-free exceedance `exc = |m| / band` (`COMMITMENT_TIME_DERIVATION_S44.md` §3.2). -/
noncomputable def exceedance (m band : ℝ) : ℝ :=
  |m| / band

theorem exceedance_nonneg (m : ℝ) {band : ℝ} (hb : 0 < band) :
    0 ≤ exceedance m band :=
  div_nonneg (abs_nonneg m) (le_of_lt hb)

theorem exceedance_ge_one_iff (m : ℝ) {band : ℝ} (hb : 0 < band) :
    1 ≤ exceedance m band ↔ band ≤ |m| := by
  unfold exceedance
  rw [one_le_div hb]

theorem exceedance_ge_half_iff (m : ℝ) {band : ℝ} (hb : 0 < band) :
    (1 / 2 : ℝ) ≤ exceedance m band ↔ band / 2 ≤ |m| := by
  unfold exceedance
  rw [div_le_div_iff₀ (by norm_num : (0 : ℝ) < 2) hb]
  constructor <;> intro h <;> linarith

/-- Direction-free exceedance is invariant under `FM.246` per-row gauge shifts. -/
theorem exceedance_gauge_invariant {V : ℕ} (Z : Fin V → Fin V → ℝ) (κ : Fin V → ℝ)
    (x a b : Fin V) (band : ℝ) :
    exceedance (margin (rowShift Z κ) x a b) band = exceedance (margin Z x a b) band := by
  rw [margin_gauge_invariant]

end MarginAndExceedance

/-! ## Section 4: Exact `tau_commit` Onset Characterization & Status Trichotomy -/

section TauCommit

/-- Durability predicate on a finite knot schedule `Fin (n + 1)`: `exc` remains `≥ θ` from knot `i`
through the end of the schedule (`calculus.py` line 121). -/
def IsDurableFrom {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ) (i : Fin (n + 1)) : Prop :=
  ∀ j : Fin (n + 1), i ≤ j → θ ≤ exc j

/-- Exact specification of `τ_commit`: the earliest knot from which `exc` stays durably `≥ θ`. -/
def IsTauCommit {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ) (τ : Fin (n + 1)) : Prop :=
  IsDurableFrom exc θ τ ∧ ∀ i : Fin (n + 1), IsDurableFrom exc θ i → τ ≤ i

/-- **Endpoint Criterion for Durability:**
On any nonempty finite schedule `Fin (n + 1)`, a durable crossing exists **if and only if** the
final knot satisfies `θ ≤ exc (Fin.last n)`. -/
theorem exists_durable_iff_last {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ) :
    (∃ i : Fin (n + 1), IsDurableFrom exc θ i) ↔ θ ≤ exc (Fin.last n) := by
  constructor
  · rintro ⟨i, hi⟩
    exact hi (Fin.last n) (Fin.le_last i)
  · intro hlast
    refine ⟨Fin.last n, ?_⟩
    intro j hj
    have heq : j = Fin.last n := le_antisymm (Fin.le_last j) hj
    simpa [heq] using hlast

/-- Uniqueness of `τ_commit`. -/
theorem isTauCommit_unique {n : ℕ} {exc : Fin (n + 1) → ℝ} {θ : ℝ} {τ₁ τ₂ : Fin (n + 1)}
    (h1 : IsTauCommit exc θ τ₁) (h2 : IsTauCommit exc θ τ₂) :
    τ₁ = τ₂ :=
  le_antisymm (h1.2 τ₂ h2.1) (h2.2 τ₁ h1.1)

/-- **Sharp Adjacent-Bracket Onset Characterization (`isTauCommit_iff_durable_and_pred_lt`):**
A knot `τ` is `τ_commit` **if and only if** `exc` is durably `≥ θ` from `τ` onward AND, whenever
`τ > 0`, the immediately preceding knot satisfies `exc (τ - 1) < θ`.
In particular, the `BRACKETED` interval `(last < θ, τ)` in `calculus.py` line 131 is ALWAYS tight
(adjacent knots `(τ - 1, τ)`) whenever `τ > 0`. -/
theorem isTauCommit_iff_durable_and_pred_lt {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ)
    (τ : Fin (n + 1)) :
    IsTauCommit exc θ τ ↔
      IsDurableFrom exc θ τ ∧ ∀ h : 0 < τ.val, exc ⟨τ.val - 1, by omega⟩ < θ := by
  constructor
  · rintro ⟨hdur, hmin⟩
    refine ⟨hdur, ?_⟩
    intro hpos
    let p : Fin (n + 1) := ⟨τ.val - 1, by omega⟩
    by_contra hge
    push Not at hge
    have hpdur : IsDurableFrom exc θ p := by
      intro j hj
      by_cases hjp : j = p
      · simpa [hjp] using hge
      · have hτj : τ ≤ j := by
          change τ.val ≤ j.val
          have hpj : p.val ≤ j.val := hj
          have hne : j.val ≠ p.val := fun hval => hjp (Fin.ext hval)
          change τ.val - 1 ≤ j.val at hpj
          change j.val ≠ τ.val - 1 at hne
          omega
        exact hdur j hτj
    have hτle : τ ≤ p := hmin p hpdur
    change τ.val ≤ τ.val - 1 at hτle
    omega
  · rintro ⟨hdur, hpred⟩
    refine ⟨hdur, ?_⟩
    intro i hidur
    by_contra hnot
    have hilt : i.val < τ.val := Nat.lt_of_not_ge hnot
    have hpos : 0 < τ.val := by omega
    have hile : i ≤ ⟨τ.val - 1, by omega⟩ := by
      change i.val ≤ τ.val - 1
      omega
    have hge : θ ≤ exc ⟨τ.val - 1, by omega⟩ := hidur ⟨τ.val - 1, by omega⟩ hile
    exact not_lt_of_ge hge (hpred hpos)

/-- `τ_commit = 0` iff `exc` is `≥ θ` at every knot of the schedule. -/
theorem isTauCommit_zero_iff {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ) :
    IsTauCommit exc θ 0 ↔ ∀ j : Fin (n + 1), θ ≤ exc j := by
  rw [isTauCommit_iff_durable_and_pred_lt]
  constructor
  · rintro ⟨hdur, _⟩ j
    exact hdur j (Fin.zero_le j)
  · intro hall
    refine ⟨fun j _ => hall j, fun h => by simp at h⟩

/-- Whenever `θ ≤ exc (Fin.last n)`, there exists a unique `τ_commit : Fin (n + 1)`. -/
theorem exists_unique_tauCommit_of_last {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ)
    (hlast : θ ≤ exc (Fin.last n)) :
    ∃! τ : Fin (n + 1), IsTauCommit exc θ τ := by
  classical
  let S : Finset (Fin (n + 1)) := Finset.univ.filter (fun i => IsDurableFrom exc θ i)
  have hne : S.Nonempty := by
    refine ⟨Fin.last n, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩⟩
    intro j hj
    have heq : j = Fin.last n := le_antisymm (Fin.le_last j) hj
    simpa [heq] using hlast
  let τ := S.min' hne
  have hτ_mem : τ ∈ S := Finset.min'_mem S hne
  have hτ_spec : IsTauCommit exc θ τ := by
    refine ⟨(Finset.mem_filter.mp hτ_mem).2, ?_⟩
    intro i hi
    exact Finset.min'_le S i (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩)
  exact ⟨τ, hτ_spec, fun τ' hτ' => isTauCommit_unique hτ' hτ_spec⟩

/-- The three exhaustive commitment statuses of `calculus.py` (`REALIZED`, `FLICKER`, `RIGHT_CENSORED`). -/
inductive CommitmentStatus (n : ℕ) where
  | realized (τ : Fin (n + 1))
  | flicker
  | rightCensored
  deriving DecidableEq

/-- Canonical classification of a finite exceedance schedule into `realized τ`, `flicker`, or
`rightCensored` (`calculus.py` lines 112–131). -/
noncomputable def classifyCommitment {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ) :
    CommitmentStatus n := by
  classical
  exact
    if hlast : θ ≤ exc (Fin.last n) then
      .realized (Classical.choose (exists_unique_tauCommit_of_last exc θ hlast))
    else if _ : ∃ i : Fin (n + 1), θ ≤ exc i then
      .flicker
    else
      .rightCensored

theorem classifyCommitment_eq_realized_iff {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ)
    (τ : Fin (n + 1)) :
    classifyCommitment exc θ = .realized τ ↔ IsTauCommit exc θ τ := by
  classical
  unfold classifyCommitment
  split_ifs with hlast hcross
  · constructor
    · intro h
      injection h with hEq
      subst hEq
      exact (Classical.choose_spec (exists_unique_tauCommit_of_last exc θ hlast)).1
    · intro hτ
      congr 1
      exact isTauCommit_unique
        (Classical.choose_spec (exists_unique_tauCommit_of_last exc θ hlast)).1 hτ
  · constructor
    · intro h; cases h
    · intro hτ
      exact absurd (hτ.1 (Fin.last n) (Fin.le_last τ)) hlast
  · constructor
    · intro h; cases h
    · intro hτ
      exact absurd (hτ.1 (Fin.last n) (Fin.le_last τ)) hlast

theorem classifyCommitment_eq_flicker_iff {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ) :
    classifyCommitment exc θ = .flicker ↔
      exc (Fin.last n) < θ ∧ ∃ i : Fin (n + 1), θ ≤ exc i := by
  classical
  unfold classifyCommitment
  split_ifs with hlast hcross
  · constructor
    · intro h; cases h
    · rintro ⟨hlt, _⟩; exact absurd hlast (not_le_of_gt hlt)
  · exact ⟨fun _ => ⟨lt_of_not_ge hlast, hcross⟩, fun _ => rfl⟩
  · constructor
    · intro h; cases h
    · rintro ⟨_, hex⟩; exact absurd hex hcross

theorem classifyCommitment_eq_rightCensored_iff {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ) :
    classifyCommitment exc θ = .rightCensored ↔ ∀ i : Fin (n + 1), exc i < θ := by
  classical
  unfold classifyCommitment
  split_ifs with hlast hcross
  · constructor
    · intro h; cases h
    · intro hall; exact absurd hlast (not_le_of_gt (hall (Fin.last n)))
  · constructor
    · intro h; cases h
    · intro hall
      rcases hcross with ⟨i, hi⟩
      exact absurd hi (not_le_of_gt (hall i))
  · constructor
    · intro _ i
      by_contra hge
      push Not at hge
      exact hcross ⟨i, hge⟩
    · intro _; rfl

/-- **Monotone Durability:** a monotone exceedance trajectory can never `flicker`. -/
theorem monotone_no_flicker {n : ℕ} {exc : Fin (n + 1) → ℝ} (hmono : Monotone exc) (θ : ℝ) :
    classifyCommitment exc θ ≠ .flicker := by
  intro hf
  rw [classifyCommitment_eq_flicker_iff] at hf
  rcases hf with ⟨hlt, i, hi⟩
  exact not_lt_of_ge (le_trans hi (hmono (Fin.le_last i))) hlt

/-- On a monotone exceedance trajectory, `τ_commit` coincides with the first crossing knot. -/
theorem monotone_isTauCommit_iff_first_crossing {n : ℕ} {exc : Fin (n + 1) → ℝ}
    (hmono : Monotone exc) (θ : ℝ) (τ : Fin (n + 1)) :
    IsTauCommit exc θ τ ↔ θ ≤ exc τ ∧ ∀ i < τ, exc i < θ := by
  rw [isTauCommit_iff_durable_and_pred_lt]
  constructor
  · rintro ⟨hdur, hpred⟩
    refine ⟨hdur τ le_rfl, ?_⟩
    intro i hilt
    have hpos : 0 < τ.val := by
      have : i.val < τ.val := hilt
      omega
    have hile : i ≤ ⟨τ.val - 1, by omega⟩ := by
      change i.val ≤ τ.val - 1
      have : i.val < τ.val := hilt
      omega
    exact lt_of_le_of_lt (hmono hile) (hpred hpos)
  · rintro ⟨hτ, hlt⟩
    refine ⟨fun j hj => le_trans hτ (hmono hj), ?_⟩
    intro hpos
    exact hlt ⟨τ.val - 1, by omega⟩ (by change τ.val - 1 < τ.val; omega)

/-- The three §9(b) commitment certificates of `calculus.py` (`certify_commitment`). -/
inductive CommitmentCertificate where
  | term2Event
  | smoothCrossing
  | noEventToCertify
  deriving DecidableEq

/-- §9(b) commitment certificate given the knot schedule `knot : Fin (n + 1) → ℕ` and an exact
Term-2 support predicate `term2Active : ℕ → Prop` on the watched row (`calculus.py` lines 134–152). -/
noncomputable def certifyCommitment {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ)
    (knot : Fin (n + 1) → ℕ) (term2Active : ℕ → Prop) : CommitmentCertificate := by
  classical
  exact
    match classifyCommitment exc θ with
    | .realized τ =>
        if ∃ t ≤ knot τ, term2Active t then .term2Event else .smoothCrossing
    | .flicker => .noEventToCertify
    | .rightCensored => .noEventToCertify

theorem certifyCommitment_eq_term2Event_iff {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ)
    (knot : Fin (n + 1) → ℕ) (term2Active : ℕ → Prop) :
    certifyCommitment exc θ knot term2Active = .term2Event ↔
      ∃ τ : Fin (n + 1), IsTauCommit exc θ τ ∧ ∃ t ≤ knot τ, term2Active t := by
  classical
  unfold certifyCommitment
  cases h : classifyCommitment exc θ with
  | realized τ =>
      have hτ : IsTauCommit exc θ τ := (classifyCommitment_eq_realized_iff exc θ τ).mp h
      dsimp only
      split_ifs with hact
      · exact ⟨fun _ => ⟨τ, hτ, hact⟩, fun _ => rfl⟩
      · constructor
        · intro heq; cases heq
        · rintro ⟨τ', hτ', hex⟩
          have heq : τ' = τ := isTauCommit_unique hτ' hτ
          subst heq
          exact absurd hex hact
  | flicker =>
      constructor
      · intro heq; cases heq
      · rintro ⟨τ, hτ, _⟩
        rw [(classifyCommitment_eq_realized_iff exc θ τ).mpr hτ] at h
        cases h
  | rightCensored =>
      constructor
      · intro heq; cases heq
      · rintro ⟨τ, hτ, _⟩
        rw [(classifyCommitment_eq_realized_iff exc θ τ).mpr hτ] at h
        cases h

theorem certifyCommitment_eq_noEventToCertify_iff {n : ℕ} (exc : Fin (n + 1) → ℝ) (θ : ℝ)
    (knot : Fin (n + 1) → ℕ) (term2Active : ℕ → Prop) :
    certifyCommitment exc θ knot term2Active = .noEventToCertify ↔ exc (Fin.last n) < θ := by
  classical
  unfold certifyCommitment
  cases h : classifyCommitment exc θ with
  | realized τ =>
      have hτ := (classifyCommitment_eq_realized_iff exc θ τ).mp h
      have hlast : θ ≤ exc (Fin.last n) := hτ.1 (Fin.last n) (Fin.le_last τ)
      dsimp only
      split_ifs <;> constructor <;> intro heq
      · cases heq
      · exact absurd hlast (not_le_of_gt heq)
      · cases heq
      · exact absurd hlast (not_le_of_gt heq)
  | flicker =>
      have hf := (classifyCommitment_eq_flicker_iff exc θ).mp h
      exact ⟨fun _ => hf.1, fun _ => rfl⟩
  | rightCensored =>
      have hrc := (classifyCommitment_eq_rightCensored_iff exc θ).mp h
      exact ⟨fun _ => hrc (Fin.last n), fun _ => rfl⟩

/-- **§9(b) Impostor / Smooth-Crossing Refusal Theorem:**
If a trajectory has a constant configuration (`b' t = b t` through `knot τ`), then Term 2 vanishes
through `knot τ`, so any realized crossing is certified `smoothCrossing` (REFUSED `term2Event`
commitment status). -/
theorem certifyCommitment_constant_config_refuses
    {Z B : Type*} [AddCommGroup Z] {n : ℕ}
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z' : ℕ → Z)
    (exc : Fin (n + 1) → ℝ) (θ : ℝ) (knot : Fin (n + 1) → ℕ)
    {τ : Fin (n + 1)} (hτ : IsTauCommit exc θ τ)
    (hcfg : ∀ t ≤ knot τ, b' t = b t) :
    certifyCommitment exc θ knot (fun t => term2 F b b' z' t ≠ 0) = .smoothCrossing := by
  classical
  unfold certifyCommitment
  rw [(classifyCommitment_eq_realized_iff exc θ τ).mpr hτ]
  have hno : ¬ ∃ t ≤ knot τ, term2 F b b' z' t ≠ 0 := by
    rintro ⟨t, ht, hne⟩
    exact hne (term2_eq_zero_of_same_config F b b' z' t (hcfg t ht))
  simp [hno]

/-- **§9(b) Counterfactual-Twin Positive Certification:**
If a trajectory `z'` shares recipe and initialization with its counterfactual twin `z`, reaches a
realized crossing at `τ`, and has diverged from `z` by `knot τ` (`z' (knot τ) ≠ z (knot τ)`), then
`first_divergence_is_pure_term2` supplies an exact Term-2 onset `t < knot τ`, certifying
`term2Event`. -/
theorem certifyCommitment_diverged_twin_is_term2Event
    {Z B : Type*} [AddCommGroup Z] {n : ℕ}
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z)
    (exc : Fin (n + 1) → ℝ) (θ : ℝ) (knot : Fin (n + 1) → ℕ)
    {τ : Fin (n + 1)} (hτ : IsTauCommit exc θ τ)
    (hz : ∀ t < knot τ, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < knot τ, z' (t + 1) = F t (b' t) (z' t))
    (h0 : z' 0 = z 0)
    (hne : z' (knot τ) ≠ z (knot τ)) :
    certifyCommitment exc θ knot (fun t => term2 F b b' z' t ≠ 0) = .term2Event := by
  rw [certifyCommitment_eq_term2Event_iff]
  rcases first_divergence_is_pure_term2 F b b' z z' (knot τ) hz hz' h0 hne with
    ⟨t, ht_lt, _, _, _, _, ht2_ne⟩
  exact ⟨τ, hτ, t, Nat.le_of_lt ht_lt, ht2_ne⟩

end TauCommit

/-! ## Section 5: The No-Event Certificate (Discrete Window & Algebraic Zero-Flip Guarantees) -/

section NoEventCertificate

/-- Binary threshold label (`b2` proxy in `calculus.py` line 101 when `θ = 1 / 2`). -/
noncomputable def b2Label (exc : ℕ → ℝ) (θ : ℝ) (t : ℕ) : Bool :=
  letI := Classical.propDecidable (θ ≤ exc t)
  decide (θ ≤ exc t)

/-- `no_event_certificate` constancy predicate on the half-open window `[lo, hi)` (`calculus.py`
lines 155–162). -/
def NoEventOnWindow (exc : ℕ → ℝ) (θ : ℝ) (lo hi : ℕ) : Prop :=
  ∀ i j, lo ≤ i → i < hi → lo ≤ j → j < hi → b2Label exc θ i = b2Label exc θ j

/-- **Discrete Window Connectivity (`noEventOnWindow_iff_no_adjacent_flip`):**
`b2` is constant on `[lo, hi)` iff there are zero adjacent flips `(t, t + 1)` inside `[lo, hi)`. -/
theorem noEventOnWindow_iff_no_adjacent_flip (exc : ℕ → ℝ) (θ : ℝ) (lo hi : ℕ) :
    NoEventOnWindow exc θ lo hi ↔
      ∀ t, lo ≤ t → t + 1 < hi → b2Label exc θ t = b2Label exc θ (t + 1) := by
  constructor
  · intro h t hlo hlt
    exact h t (t + 1) hlo (by omega) (by omega) hlt
  · intro hadj
    have hle_eq : ∀ i j, lo ≤ i → i ≤ j → j < hi → b2Label exc θ i = b2Label exc θ j := by
      intro i j hlo hij hjhi
      obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hij
      induction d with
      | zero => rfl
      | succ d ih =>
          have h1 := ih (by omega) (by omega)
          have h2 := hadj (i + d) (by omega) (by omega)
          exact h1.trans h2
    intro i j hloi hihi hloj hjhi
    rcases le_total i j with hij | hji
    · exact hle_eq i j hloi hij hjhi
    · exact (hle_eq j i hloj hji hihi).symm

/-- Exact telescope upper bound: displacement from `0` to `t` is bounded by the total variation
sum over `[0, t)`. -/
theorem abs_sub_le_sum_steps (f : ℕ → ℝ) (t : ℕ) :
    |f t - f 0| ≤ ∑ s ∈ Finset.range t, |f (s + 1) - f s| := by
  induction t with
  | zero =>
      simp
  | succ t ih =>
      rw [Finset.sum_range_succ]
      calc
        |f (t + 1) - f 0| = |(f (t + 1) - f t) + (f t - f 0)| := by ring_nf
        _ ≤ |f (t + 1) - f t| + |f t - f 0| := abs_add_le _ _
        _ ≤ |f (t + 1) - f t| + ∑ s ∈ Finset.range t, |f (s + 1) - f s| := by linarith
        _ = (∑ s ∈ Finset.range t, |f (s + 1) - f s|) + |f (t + 1) - f t| := add_comm _ _

/-- Monotonicity of the total-variation sum over `t ≤ T`. -/
theorem abs_sub_le_sum_steps_of_le (f : ℕ → ℝ) {t T : ℕ} (ht : t ≤ T) :
    |f t - f 0| ≤ ∑ s ∈ Finset.range T, |f (s + 1) - f s| := by
  refine le_trans (abs_sub_le_sum_steps f t) ?_
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono ht)
    (fun _ _ _ => abs_nonneg _)

/-- **Algebraic Zero-Threshold-Flip Certificate (`no_threshold_flip_of_total_variation`):**
If the cumulative step variation over `[0, T)` is strictly less than the initial clearance
`|exc 0 - θ|`, then `exc` NEVER crosses `θ` across `[0, T]`, certifying `NoEventOnWindow` on
`[0, T + 1)`. -/
theorem no_threshold_flip_of_total_variation (exc : ℕ → ℝ) (θ : ℝ) (T : ℕ)
    (hbudget : (∑ s ∈ Finset.range T, |exc (s + 1) - exc s|) < |exc 0 - θ|) :
    (∀ t ≤ T, (θ ≤ exc t ↔ θ ≤ exc 0)) ∧ NoEventOnWindow exc θ 0 (T + 1) := by
  have hiff : ∀ t ≤ T, (θ ≤ exc t ↔ θ ≤ exc 0) := by
    intro t ht
    have hdisp : |exc t - exc 0| < |exc 0 - θ| :=
      lt_of_le_of_lt (abs_sub_le_sum_steps_of_le exc ht) hbudget
    rcases le_or_gt θ (exc 0) with hge | hlt
    · have habs : |exc 0 - θ| = exc 0 - θ := abs_of_nonneg (by linarith)
      rw [habs, abs_lt] at hdisp
      have hgt : θ < exc t := by linarith
      exact ⟨fun _ => hge, fun _ => le_of_lt hgt⟩
    · have habs : |exc 0 - θ| = θ - exc 0 := by
        rw [abs_of_neg (by linarith)]
        ring
      rw [habs, abs_lt] at hdisp
      have htlt : exc t < θ := by linarith
      exact ⟨fun h => absurd h (not_le_of_gt htlt), fun h => absurd h (not_le_of_gt hlt)⟩
  refine ⟨hiff, ?_⟩
  intro i j _ hi _ hj
  classical
  have hi' : i ≤ T := by omega
  have hj' : j ≤ T := by omega
  unfold b2Label
  simp only [decide_eq_decide]
  exact (hiff i hi').trans (hiff j hj').symm

/-- **Algebraic Zero-Basin-Flip Certificate (`no_basin_flip_of_total_variation`):**
If a signed margin trajectory `m : ℕ → ℝ` has cumulative step variation strictly below its initial
margin magnitude `|m 0|`, then `0 < m 0 * m t` at every `t ≤ T` — guaranteeing **ZERO basin sign
flips** across `[0, T]`. -/
theorem no_basin_flip_of_total_variation (m : ℕ → ℝ) (T : ℕ)
    (hbudget : (∑ s ∈ Finset.range T, |m (s + 1) - m s|) < |m 0|) :
    ∀ t ≤ T, 0 < m 0 * m t := by
  intro t ht
  have hdisp : |m t - m 0| < |m 0| :=
    lt_of_le_of_lt (abs_sub_le_sum_steps_of_le m ht) hbudget
  rcases lt_trichotomy (m 0) 0 with hneg | hzero | hpos
  · have habs : |m 0| = -(m 0) := abs_of_neg hneg
    rw [habs, abs_lt] at hdisp
    have hmt : m t < 0 := by linarith
    exact mul_pos_of_neg_of_neg hneg hmt
  · rw [hzero, abs_zero] at hdisp
    exact absurd hdisp (not_lt_of_ge (abs_nonneg _))
  · have habs : |m 0| = m 0 := abs_of_pos hpos
    rw [habs, abs_lt] at hdisp
    have hmt : 0 < m t := by linarith
    exact mul_pos hpos hmt

/-- Uniform per-step bound corollary: if every step moves `m` by at most `M` and `T * M < |m 0|`,
then ZERO basin flips occur across `[0, T]`. -/
theorem no_basin_flip_of_step_bound (m : ℕ → ℝ) (M : ℝ) (T : ℕ)
    (hstep : ∀ s < T, |m (s + 1) - m s| ≤ M)
    (hbudget : (T : ℝ) * M < |m 0|) :
    ∀ t ≤ T, 0 < m 0 * m t := by
  apply no_basin_flip_of_total_variation m T
  have hsum : (∑ s ∈ Finset.range T, |m (s + 1) - m s|) ≤ (T : ℝ) * M := by
    calc
      (∑ s ∈ Finset.range T, |m (s + 1) - m s|)
        ≤ ∑ _s ∈ Finset.range T, M :=
          Finset.sum_le_sum (fun s hs => hstep s (Finset.mem_range.mp hs))
      _ = (T : ℝ) * M := by simp
  exact lt_of_le_of_lt hsum hbudget

/-! ### Lipschitz Term-3 Propagation Envelope & Event Detection (`TRAINING_HYBRID_CALCULUS` §4.5) -/

section LipschitzEnvelope

variable {Z B : Type*} [SeminormedAddCommGroup Z]

/-- **Lipschitz Term-3 Propagation Envelope (Zero-Term-2 Form):**
Whenever Term 2 vanishes across `[0, T)` under a shared recipe `F`, `L`-Lipschitzness of
`F t (b t)` bounds trajectory separation exponentially by `L^t * ‖z' 0 - z 0‖`. -/
theorem norm_sub_le_pow_of_term2_zero
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z) (L : ℝ) (T : ℕ)
    (hL : 0 ≤ L)
    (hz : ∀ t < T, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F t (b' t) (z' t))
    (ht2 : ∀ t < T, term2 F b b' z' t = 0)
    (hFlip : ∀ t < T, ∀ u v : Z, ‖F t (b t) u - F t (b t) v‖ ≤ L * ‖u - v‖) :
    ∀ t ≤ T, ‖z' t - z t‖ ≤ L ^ t * ‖z' 0 - z 0‖ := by
  intro t
  induction t with
  | zero =>
      intro _
      simp
  | succ t ih =>
      intro ht
      have hlt : t < T := Nat.lt_of_succ_le ht
      have hdecomp := two_term_decomposition_same_recipe F b b' z z' t (hz t hlt) (hz' t hlt)
      rw [ht2 t hlt, zero_add] at hdecomp
      rw [hdecomp]
      unfold term3
      calc
        ‖F t (b t) (z' t) - F t (b t) (z t)‖
          ≤ L * ‖z' t - z t‖ := hFlip t hlt (z' t) (z t)
        _ ≤ L * (L ^ t * ‖z' 0 - z 0‖) :=
            mul_le_mul_of_nonneg_left (ih (Nat.le_of_lt hlt)) hL
        _ = L ^ (t + 1) * ‖z' 0 - z 0‖ := by rw [pow_succ']; ring

/-- **Lipschitz Term-3 Propagation Envelope (Constant-Config Form):**
On any constant-configuration window `[0, T)` under a shared recipe `F`, `L`-Lipschitzness of
`F t (b t)` bounds trajectory separation exponentially by `L^t * ‖z' 0 - z 0‖`. -/
theorem norm_sub_le_pow_of_constant_config
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z) (L : ℝ) (T : ℕ)
    (hL : 0 ≤ L)
    (hz : ∀ t < T, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F t (b' t) (z' t))
    (hcfg : ∀ t < T, b' t = b t)
    (hFlip : ∀ t < T, ∀ u v : Z, ‖F t (b t) u - F t (b t) v‖ ≤ L * ‖u - v‖) :
    ∀ t ≤ T, ‖z' t - z t‖ ≤ L ^ t * ‖z' 0 - z 0‖ :=
  norm_sub_le_pow_of_term2_zero F b b' z z' L T hL hz hz'
    (fun t ht => term2_eq_zero_of_same_config F b b' z' t (hcfg t ht)) hFlip

/-- **Across-Init Divergence Discriminator (`TRAINING_HYBRID_CALCULUS.md` §4.5):**
Under a shared recipe `F` with `L`-Lipschitz base branches, if observed divergence `‖z' T - z T‖`
strictly exceeds the Term-3 envelope `L^T * ‖z' 0 - z 0‖`, then a discrete configuration-change
event (`b' t ≠ b t` AND `term2 F b b' z' t ≠ 0`) MUST have occurred at some `t < T`. -/
theorem divergence_exceeds_envelope_implies_event
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z) (L : ℝ) (T : ℕ)
    (hL : 0 ≤ L)
    (hz : ∀ t < T, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F t (b' t) (z' t))
    (hFlip : ∀ t < T, ∀ u v : Z, ‖F t (b t) u - F t (b t) v‖ ≤ L * ‖u - v‖)
    (hexceed : L ^ T * ‖z' 0 - z 0‖ < ‖z' T - z T‖) :
    ∃ t < T, b' t ≠ b t ∧ term2 F b b' z' t ≠ 0 := by
  by_contra hno
  push Not at hno
  have ht2 : ∀ t < T, term2 F b b' z' t = 0 := by
    intro t ht
    by_cases hb : b' t = b t
    · exact term2_eq_zero_of_same_config F b b' z' t hb
    · exact hno t ht hb
  have hle := norm_sub_le_pow_of_term2_zero F b b' z z' L T hL hz hz' ht2 hFlip T le_rfl
  exact not_lt_of_ge hle hexceed

/-- **Joint `FM.765` + Lipschitz No-Basin-Flip Certificate (`no_basin_flip_of_lipschitz_clearance`):**
Under a shared recipe `F` with constant configuration across `[0, T)`, `L`-Lipschitz dynamics,
and `K`-Lipschitz margin observable `m : Z → ℝ`, whenever the propagated error stays strictly inside
the base trajectory's threshold clearance `|m (z t) - θ|` at every `t ≤ T`, the perturbed
trajectory `z'` has identically the same threshold/basin label as `z` at every `t ≤ T` (and
therefore undergoes zero flips whenever `z` does). -/
theorem no_basin_flip_of_lipschitz_clearance
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z)
    (m : Z → ℝ) (L K θ : ℝ) (T : ℕ)
    (hL : 0 ≤ L) (hK : 0 ≤ K)
    (hz : ∀ t < T, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F t (b' t) (z' t))
    (hcfg : ∀ t < T, b' t = b t)
    (hFlip : ∀ t < T, ∀ u v : Z, ‖F t (b t) u - F t (b t) v‖ ≤ L * ‖u - v‖)
    (hmlip : ∀ u v : Z, |m u - m v| ≤ K * ‖u - v‖)
    (hclear : ∀ t ≤ T, K * L ^ t * ‖z' 0 - z 0‖ < |m (z t) - θ|) :
    ∀ t ≤ T, (θ ≤ m (z' t) ↔ θ ≤ m (z t)) := by
  intro t ht
  have hnorm := norm_sub_le_pow_of_constant_config F b b' z z' L T hL hz hz' hcfg hFlip t ht
  have hmdiff : |m (z' t) - m (z t)| < |m (z t) - θ| := by
    calc
      |m (z' t) - m (z t)|
        ≤ K * ‖z' t - z t‖ := hmlip (z' t) (z t)
      _ ≤ K * (L ^ t * ‖z' 0 - z 0‖) := mul_le_mul_of_nonneg_left hnorm hK
      _ = K * L ^ t * ‖z' 0 - z 0‖ := by ring
      _ < |m (z t) - θ| := hclear t ht
  rcases le_or_gt θ (m (z t)) with hge | hlt
  · have habs : |m (z t) - θ| = m (z t) - θ := abs_of_nonneg (by linarith)
    rw [habs, abs_lt] at hmdiff
    exact ⟨fun _ => hge, fun _ => by linarith⟩
  · have habs : |m (z t) - θ| = θ - m (z t) := by
      rw [abs_of_neg (by linarith)]
      ring
    rw [habs, abs_lt] at hmdiff
    have hlt' : m (z' t) < θ := by linarith
    exact ⟨fun h => absurd h (not_le_of_gt hlt'), fun h => absurd h (not_le_of_gt hlt)⟩

/-- Corollary: if the base trajectory `z` satisfies `NoEventOnWindow` across `[0, T + 1)` and
Lipschitz clearance holds, then the perturbed trajectory `z'` also undergoes ZERO flips across
`[0, T]` (`NoEventOnWindow (fun t => m (z' t)) θ 0 (T + 1)`). -/
theorem no_event_window_of_lipschitz_clearance
    (F : ℕ → B → Z → Z) (b b' : ℕ → B) (z z' : ℕ → Z)
    (m : Z → ℝ) (L K θ : ℝ) (T : ℕ)
    (hL : 0 ≤ L) (hK : 0 ≤ K)
    (hz : ∀ t < T, z (t + 1) = F t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = F t (b' t) (z' t))
    (hcfg : ∀ t < T, b' t = b t)
    (hFlip : ∀ t < T, ∀ u v : Z, ‖F t (b t) u - F t (b t) v‖ ≤ L * ‖u - v‖)
    (hmlip : ∀ u v : Z, |m u - m v| ≤ K * ‖u - v‖)
    (hclear : ∀ t ≤ T, K * L ^ t * ‖z' 0 - z 0‖ < |m (z t) - θ|)
    (hbase : NoEventOnWindow (fun t => m (z t)) θ 0 (T + 1)) :
    NoEventOnWindow (fun t => m (z' t)) θ 0 (T + 1) := by
  have hiff := no_basin_flip_of_lipschitz_clearance F b b' z z' m L K θ T hL hK hz hz' hcfg hFlip
    hmlip hclear
  intro i j _ hi _ hj
  classical
  have hi' : i ≤ T := by omega
  have hj' : j ≤ T := by omega
  have hbase_ij := hbase i j (Nat.zero_le i) hi (Nat.zero_le j) hj
  unfold b2Label at hbase_ij ⊢
  simp only [decide_eq_decide] at hbase_ij ⊢
  exact (hiff i hi').trans (hbase_ij.trans (hiff j hj').symm)

end LipschitzEnvelope

end NoEventCertificate

end SequenceOptim.Foundations.CommitmentKinematics
