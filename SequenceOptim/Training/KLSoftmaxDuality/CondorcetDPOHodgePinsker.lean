import Mathlib
import SequenceOptim.Training.KLSoftmaxDuality.DPOHodge
import SequenceOptim.Training.KLSoftmaxDuality.PinskerAndDrift
import EconomicNetworks.Hodge.MonotoneCycleCertificate
import EconomicNetworks.Foundations.CycleGraphH1Core
import EconomicNetworks.Hodge.ConductanceWeightedCRNHodge
import EconomicNetworks.Hodge.CostHolonomyAndArbitrage
import EconomicNetworks.Hodge.ConservativeDissipativeHodge
import EconomicNetworks.Foundations.GluingObstructionSpine

/-!
# Non-Transitive Condorcet Preference Holonomy in DPO / RLHF:
Onsager Housekeeping Decomposition, Uniform Pinsker Excess-Risk Floor & Held-Out Pair False Equilibrium

Machine-checked (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only, pure
`NO DATA` general-law extent) synthesis bridging `DPOHodge`, `PinskerAndDrift`,
`ConductanceWeightedCRNHodge` (`OnsagerMetricAndHodge`, `CutsetAndCycleAmplification`),
`CostHolonomyAndArbitrage`, `ConservativeDissipativeHodge`, and `GluingObstructionSpine`:

1. **Section 1 — Within-Prompt DPO Edge Logits, Onsager Housekeeping Identity & Kolmogorov Odds-Product Cycle Criterion:**
   - Connects `dpo_log_ratio_eq` / `dpo_partition_cancellation` on any finite within-prompt
     pairwise response graph `G : DirGraph K E` (`dpoEdgeLogit_rowTiltedSoftmax_eq_d0`) to
     `ConductanceWeightedCRNHodge.housekeepingEPR` (`dpoLogOddsMSE_eq_housekeepingEPR`), proving
     the exact Pythagorean decomposition
     `dpoLogOddsMSE G W P β r = ‖h_W‖²_W + ‖d₀ G (φ_W - β • r)‖²_W`
     (`dpo_onsager_housekeeping_pythagorean`, `dpo_onsager_housekeeping_floor`,
     `dpo_onsager_housekeeping_attains_iff`, `dpo_policy_onsager_housekeeping_pythagorean`).
   - Proves exact log-product transfer `walkSum (prefLogOdds P) γ = log (walkOddsProd P γ)`
     (`walkSum_prefLogOdds_eq_log_walkOddsProd`) and the exact Kolmogorov odds-product cycle
     criterion: weighted DPO log-odds MSE vanishes iff `∏_{s ∈ γ} odds(P, s) = 1` on every closed
     oriented walk `γ` (`dpo_logOddsMSE_zero_iff_kolmogorov_odds_cycle`,
     `dpo_logOddsMSE_zero_fixed_beta_iff_kolmogorov_odds_cycle`), bridged via
     `CostHolonomyAndArbitrage.kolmogorov_reversibility_iff_detailed_balance` to strictly positive
     Bradley–Terry preference scores `P e = s (dst e) / (s (src e) + s (dst e))`
     (`dpo_kolmogorov_odds_cycle_iff_bradley_terry_scores`).

2. **Section 2 — Uniform `(r, β)`-Independent Pinsker Excess-Risk Floor on Binary Cross-Entropy DPO:**
   - Proves `dpoExcessRisk G W P β r = ∑ e, W e * binaryKL (P e) (logisticSigmoid (d0 G (β • r) e))`
     (`dpoExcessRisk_eq_weighted_binaryKL`) and exact zero-risk iff Kolmogorov odds-cycle condition
     (`dpoExcessRisk_zero_iff_kolmogorov_odds_cycle`).
   - Combines `GluingObstructionSpine.cycle_residue_linf_lower`, strict monotonicity of
     `logisticSigmoid`, and `PinskerAndDrift.binary_kl_ge_two_sq` to prove that any Condorcet
     cycle `γ` with `H_γ = walkSum (prefLogOdds P) γ ≠ 0` forces:
     - a hotspot edge `e* ∈ γ` with `|H_γ| / |γ| ≤ |ω_P e* - d₀ G (β • r) e*|`
       (`condorcet_cycle_hotspot_logit_gap`) and pointwise Pinsker lower bound
       `2 W_{e*} (sigmoidProbGap (P e*) (|H_γ| / |γ|))² > 0` (`condorcet_cycle_edge_pinsker_floor`);
     - a strictly positive constant floor `condorcetPinskerFloor W P γ hne > 0`
       (`condorcetPinskerFloor_pos`) depending ONLY on `(W, P, γ)` — holding **uniformly** over
       ALL scalar rewards `r : K → ℝ` and ALL `β ∈ ℝ` (`condorcet_uniform_pinsker_excess_risk_floor`),
       ALL `rowTiltedSoftmax q β r` policies (`condorcet_policy_uniform_pinsker_excess_risk_floor`),
       and ALL strictly positive DPO policies `π` (`condorcet_arbitrary_policy_uniform_pinsker_excess_risk_floor`).

3. **Section 3 — Held-Out Pair False Equilibrium on Condorcet `m`-Cycles & Concrete Rock-Paper-Scissors 3-Cycle Witness:**
   - On `cycleGraph m hm` (`m ≥ 1`), deleting any single pair `eStar` lets DPO with
     `heldOutFalseEqReward hm P eStar β` achieve **exact `0` excess KL risk** on all `m - 1`
     training pairs (`heldOut_false_eq_train_excess_risk_zero`) while concentrating `100%` of the
     cycle holonomy `H = ∑ e, ω_P e` onto `eStar` (`heldOut_false_eq_concentrates_full_holonomy`).
   - Proves uniqueness: ANY `(β, r)` achieving `0` training excess KL risk on `univ.erase eStar`
     is forced to concentrate `100%` of `H` onto `eStar` (`heldOut_zero_train_risk_forces_full_holonomy`),
     incurring exact `(W eStar * R_tot)×` weighted (`m×` unit-weight) all-pair `L²` logit energy
     amplification (`heldOut_zero_train_risk_weighted_energy_amplification`,
     `heldOut_zero_train_risk_m_times_l2_concentration`,
     `heldOut_zero_train_risk_strict_l2_blowup`) and held-out Pinsker floor
     `2 W_{e*} (sigmoidProbGap (P e*) |H|)²` (`heldOut_zero_train_risk_heldOut_pinsker_floor`).
   - Concrete Rock-Paper-Scissors 3-cycle witness (`P ≡ 2/3`, odds `= 2`, cycle odds product `= 8`,
     `H = 3 log 2`): proves the exact rational uniform floor `8 / 225 ≤ dpoExcessRisk` for ALL
     `(β, r)` (`rps_uniform_pinsker_floor_exact`), while held-out training achieves `0` training
     KL risk (`rps_heldOut_train_risk_zero`), reverses the held-out preference prediction from
     `2 / 3` down to `1 / 5` (`rps_heldOut_predicted_prob_reversal`), pays `3×` all-pair `L²`
     logit energy (`rps_heldOut_all_pair_l2_three_times`), and incurs held-out excess KL risk
     `≥ 98 / 225` (`rps_heldOut_excess_risk_ge_98_over_225`).
-/

set_option autoImplicit false

namespace SequenceOptim.Training.KLSoftmaxDuality

open scoped BigOperators
open Finset
open EconomicNetworks.Hodge.DiscreteHodge
open EconomicNetworks.Hodge.MonotoneCycleCertificate
open EconomicNetworks.Hodge.ConductanceWeightedCRNHodge
open EconomicNetworks.Hodge.CostHolonomyAndArbitrage
open EconomicNetworks.Hodge.ConservativeDissipativeHodge
open EconomicNetworks.Foundations.CycleGraphH1Core

noncomputable section

/-! ## Section 1: Within-Prompt DPO Edge Logits, Onsager Housekeeping Identity & Kolmogorov Odds-Product Cycle Criterion -/

section OnsagerHousekeepingAndKolmogorov

/-- Empirical within-prompt preference log-odds 1-cochain `ω_P(e) = log (P e / (1 - P e))`,
where `P e ∈ (0, 1)` is the probability that `G.tgt e` is preferred over `G.src e`. -/
def prefLogOdds {E : Type*} (P : E → ℝ) (e : E) : ℝ :=
  Real.log (P e / (1 - P e))

/-- Oriented multiplicative odds factor along an edge step `s = (e, dir)`:
`P e / (1 - P e)` forward (`true`) and `(1 - P e) / P e` backward (`false`). -/
def stepOdds {E : Type*} (P : E → ℝ) (s : E × Bool) : ℝ :=
  if s.2 then P s.1 / (1 - P s.1) else (1 - P s.1) / P s.1

/-- Multiplicative odds product around an oriented walk `γ`: `∏_{s ∈ γ} stepOdds P s`. -/
def walkOddsProd {E : Type*} (P : E → ℝ) (γ : List (E × Bool)) : ℝ :=
  (γ.map (stepOdds P)).prod

/-- Within-prompt DPO implicit-reward edge logit difference
`log (π(x, tgt e) / q(x, tgt e)) - log (π(x, src e) / q(x, src e))`. -/
def dpoEdgeLogit {Q K E : Type*} (G : DirGraph K E) (π q : Q → K → ℝ) (x : Q) (e : E) : ℝ :=
  dpoLogRatio π q x (G.tgt e) - dpoLogRatio π q x (G.src e)

/-- Weighted within-prompt DPO log-odds MSE for scalar reward `r : K → ℝ` and temperature `β : ℝ`:
`∑ e, W e * (ω_P e - d₀ G (β • r) e)²`. -/
def dpoLogOddsMSE {K E : Type*} [Fintype E] (G : DirGraph K E) (W P : E → ℝ) (β : ℝ)
    (r : K → ℝ) : ℝ :=
  ∑ e : E, W e * (prefLogOdds P e - d0 G (β • r) e) ^ 2

/-- Policy-level weighted within-prompt DPO log-odds MSE for policy `π` and reference `q` at prompt `x`. -/
def dpoPolicyLogOddsMSE {Q K E : Type*} [Fintype E] (G : DirGraph K E) (W P : E → ℝ)
    (π q : Q → K → ℝ) (x : Q) : ℝ :=
  ∑ e : E, W e * (prefLogOdds P e - dpoEdgeLogit G π q x e) ^ 2

/-- **Within-Prompt DPO Edge-Logit Partition Cancellation:**
for any prompt `x`, reference `q > 0`, reward `r`, and temperature `β ∈ ℝ`, the partition function
`log Z(x)` cancels along every response-comparison edge `e` of `G`, leaving the exact coboundary
`d0 G (β • r x)`. -/
theorem dpoEdgeLogit_rowTiltedSoftmax_eq_d0 {Q K E : Type*} [Fintype K] [Nonempty K]
    (G : DirGraph K E) (q r : Q → K → ℝ) (β : ℝ) (hq : ∀ x y, 0 < q x y) (x : Q) :
    dpoEdgeLogit G (rowTiltedSoftmax q β r) q x = d0 G (β • r x) := by
  funext e
  unfold dpoEdgeLogit d0
  rw [dpo_log_ratio_eq q r β hq x (G.tgt e), dpo_log_ratio_eq q r β hq x (G.src e)]
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

/-- **Exact Identification of Weighted DPO Log-Odds MSE with Onsager Housekeeping EPR:**
`dpoLogOddsMSE G W P β r = ConductanceWeightedCRNHodge.housekeepingEPR G W (prefLogOdds P) (β • r)`. -/
theorem dpoLogOddsMSE_eq_housekeepingEPR {K E : Type*} [Fintype E] (G : DirGraph K E)
    (W P : E → ℝ) (β : ℝ) (r : K → ℝ) :
    dpoLogOddsMSE G W P β r = housekeepingEPR G W (prefLogOdds P) (β • r) := by
  unfold dpoLogOddsMSE housekeepingEPR onsagerNormSq
  exact Finset.sum_congr rfl fun e _ => by simp only [Pi.sub_apply]

/-- Policy-level weighted DPO log-odds MSE for `rowTiltedSoftmax q β r` equals `dpoLogOddsMSE`
(independent of the reference policy `q` and partition function `Z(x)`). -/
theorem dpoPolicyLogOddsMSE_rowTiltedSoftmax_eq {Q K E : Type*} [Fintype K] [Nonempty K]
    [Fintype E] (G : DirGraph K E) (W P : E → ℝ) (q r : Q → K → ℝ) (β : ℝ)
    (hq : ∀ x y, 0 < q x y) (x : Q) :
    dpoPolicyLogOddsMSE G W P (rowTiltedSoftmax q β r) q x = dpoLogOddsMSE G W P β (r x) := by
  unfold dpoPolicyLogOddsMSE dpoLogOddsMSE
  have hlogit := dpoEdgeLogit_rowTiltedSoftmax_eq_d0 G q r β hq x
  exact Finset.sum_congr rfl fun e _ => by rw [hlogit]

/-- **Exact Onsager Housekeeping Pythagorean Decomposition for Within-Prompt DPO:**
given the `W`-weighted Hodge decomposition `ω_P = d₀ φ_W + h_W` (`IsHarmonic G W h_W`), every
scalar reward `r : K → ℝ` and temperature `β ∈ ℝ` obeys
`dpoLogOddsMSE G W P β r = ‖h_W‖²_W + ‖d₀ G (φ_W - β • r)‖²_W`. -/
theorem dpo_onsager_housekeeping_pythagorean {K E : Type*} [DecidableEq K] [Fintype K] [Fintype E]
    (G : DirGraph K E) (W P : E → ℝ) {φ_W : K → ℝ} {h_W : E → ℝ}
    (hdecomp : prefLogOdds P = d0 G φ_W + h_W) (hh : IsHarmonic G W h_W)
    (β : ℝ) (r : K → ℝ) :
    dpoLogOddsMSE G W P β r =
      onsagerNormSq W h_W + onsagerNormSq W (d0 G (φ_W - β • r)) := by
  rw [dpoLogOddsMSE_eq_housekeepingEPR]
  exact weighted_hodge_pythagorean G W hdecomp hh (β • r)

/-- **Policy-Level Onsager Housekeeping Pythagorean Identity (`rowTiltedSoftmax`):** -/
theorem dpo_policy_onsager_housekeeping_pythagorean {Q K E : Type*} [DecidableEq K] [Fintype K]
    [Nonempty K] [Fintype E] (G : DirGraph K E) (W P : E → ℝ) {φ_W : K → ℝ} {h_W : E → ℝ}
    (hdecomp : prefLogOdds P = d0 G φ_W + h_W) (hh : IsHarmonic G W h_W)
    (q r : Q → K → ℝ) (β : ℝ) (hq : ∀ x y, 0 < q x y) (x : Q) :
    dpoPolicyLogOddsMSE G W P (rowTiltedSoftmax q β r) q x =
      onsagerNormSq W h_W + onsagerNormSq W (d0 G (φ_W - β • r x)) := by
  rw [dpoPolicyLogOddsMSE_rowTiltedSoftmax_eq G W P q r β hq x]
  exact dpo_onsager_housekeeping_pythagorean G W P hdecomp hh β (r x)

/-- **Irreducible Harmonic Floor on Within-Prompt DPO Log-Odds MSE:** -/
theorem dpo_onsager_housekeeping_floor {K E : Type*} [DecidableEq K] [Fintype K] [Fintype E]
    (G : DirGraph K E) {W : E → ℝ} (hW : ∀ e, 0 < W e) (P : E → ℝ)
    {φ_W : K → ℝ} {h_W : E → ℝ} (hdecomp : prefLogOdds P = d0 G φ_W + h_W)
    (hh : IsHarmonic G W h_W) (β : ℝ) (r : K → ℝ) :
    onsagerNormSq W h_W ≤ dpoLogOddsMSE G W P β r := by
  rw [dpoLogOddsMSE_eq_housekeepingEPR]
  exact (weighted_hodge_min_epr G hW hdecomp hh (β • r)).2.1

/-- **Sharp Attainment Characterization for the DPO Onsager Housekeeping Floor:** -/
theorem dpo_onsager_housekeeping_attains_iff {K E : Type*} [DecidableEq K] [Fintype K] [Fintype E]
    (G : DirGraph K E) {W : E → ℝ} (hW : ∀ e, 0 < W e) (P : E → ℝ)
    {φ_W : K → ℝ} {h_W : E → ℝ} (hdecomp : prefLogOdds P = d0 G φ_W + h_W)
    (hh : IsHarmonic G W h_W) (β : ℝ) (r : K → ℝ) :
    dpoLogOddsMSE G W P β r = onsagerNormSq W h_W ↔ d0 G (β • r) = d0 G φ_W := by
  rw [dpoLogOddsMSE_eq_housekeepingEPR]
  exact (weighted_hodge_min_epr G hW hdecomp hh (β • r)).2.2

/-- Strict positivity of the oriented walk odds product for interior preference probabilities. -/
theorem walkOddsProd_pos {E : Type*} {P : E → ℝ} (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) :
    ∀ γ : List (E × Bool), 0 < walkOddsProd P γ
  | [] => by simp [walkOddsProd]
  | s :: ws => by
      have hs : 0 < stepOdds P s := by
        unfold stepOdds
        split_ifs
        · exact div_pos (hP0 s.1) (sub_pos.mpr (hP1 s.1))
        · exact div_pos (sub_pos.mpr (hP1 s.1)) (hP0 s.1)
      have hws := walkOddsProd_pos hP0 hP1 ws
      unfold walkOddsProd at hws ⊢
      rw [List.map_cons, List.prod_cons]
      exact mul_pos hs hws

/-- **Exact Log–Product Transfer Along Any Oriented Walk:**
`walkSum (prefLogOdds P) γ = Real.log (walkOddsProd P γ)`. -/
theorem walkSum_prefLogOdds_eq_log_walkOddsProd {E : Type*} {P : E → ℝ}
    (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) :
    ∀ γ : List (E × Bool), walkSum (prefLogOdds P) γ = Real.log (walkOddsProd P γ)
  | [] => by simp [walkSum, walkOddsProd]
  | s :: ws => by
      have hws_pos : 0 < walkOddsProd P ws := walkOddsProd_pos hP0 hP1 ws
      have hih := walkSum_prefLogOdds_eq_log_walkOddsProd hP0 hP1 ws
      have hstep : stepEval (prefLogOdds P) s = Real.log (stepOdds P s) := by
        unfold stepEval prefLogOdds stepOdds
        cases hdir : s.2
        · simp only [Bool.false_eq_true, ↓reduceIte]
          rw [← Real.log_inv, inv_div]
        · simp only [↓reduceIte]
      have hs_pos : 0 < stepOdds P s := by
        unfold stepOdds
        split_ifs
        · exact div_pos (hP0 s.1) (sub_pos.mpr (hP1 s.1))
        · exact div_pos (sub_pos.mpr (hP1 s.1)) (hP0 s.1)
      calc walkSum (prefLogOdds P) (s :: ws)
          = stepEval (prefLogOdds P) s + walkSum (prefLogOdds P) ws := rfl
        _ = Real.log (stepOdds P s) + Real.log (walkOddsProd P ws) := by rw [hstep, hih]
        _ = Real.log (stepOdds P s * walkOddsProd P ws) :=
              (Real.log_mul hs_pos.ne' hws_pos.ne').symm
        _ = Real.log (walkOddsProd P (s :: ws)) := by
              unfold walkOddsProd; rw [List.map_cons, List.prod_cons]

/-- Zero walk log-odds holonomy is equivalent to unit Kolmogorov odds product `walkOddsProd P γ = 1`. -/
theorem walkSum_prefLogOdds_eq_zero_iff_oddsProd_eq_one {E : Type*} {P : E → ℝ}
    (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) (γ : List (E × Bool)) :
    walkSum (prefLogOdds P) γ = 0 ↔ walkOddsProd P γ = 1 := by
  have hpos := walkOddsProd_pos hP0 hP1 γ
  rw [walkSum_prefLogOdds_eq_log_walkOddsProd hP0 hP1 γ]
  constructor
  · intro hlog
    exact (Real.log_eq_zero.mp hlog).resolve_left hpos.ne' |>
      fun h => h.resolve_right (by linarith)
  · intro h1
    rw [h1, Real.log_one]

/-- **Kolmogorov Odds-Product Cycle Criterion for Exact DPO Log-Odds Realizability:**
on any finite directed preference graph `G` with positive pair weights `W > 0` and interior
preferences `P ∈ (0, 1)`, there exist `(β, r)` achieving zero weighted DPO log-odds MSE
**if and only if** Kolmogorov's odds-product condition `∏_{s ∈ γ} odds(P, s) = 1` holds on
every closed oriented walk `γ`. -/
theorem dpo_logOddsMSE_zero_iff_kolmogorov_odds_cycle {K E : Type*} [DecidableEq K] [Fintype K]
    [Fintype E] (G : DirGraph K E) {W P : E → ℝ} (hW : ∀ e, 0 < W e)
    (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) :
    (∃ (β : ℝ) (r : K → ℝ), dpoLogOddsMSE G W P β r = 0) ↔
      ∀ (u : K) (γ : List (E × Bool)), IsWalk G u u γ → walkOddsProd P γ = 1 := by
  have hdb := detailed_balance_iff_harmonic_zero G hW (prefLogOdds P)
  have h1 : (∃ (β : ℝ) (r : K → ℝ), dpoLogOddsMSE G W P β r = 0) ↔
      ∃ φ : K → ℝ, housekeepingEPR G W (prefLogOdds P) φ = 0 := by
    constructor
    · rintro ⟨β, r, h0⟩
      exact ⟨β • r, by rwa [← dpoLogOddsMSE_eq_housekeepingEPR]⟩
    · rintro ⟨φ, h0⟩
      refine ⟨1, φ, ?_⟩
      rw [dpoLogOddsMSE_eq_housekeepingEPR, one_smul]
      exact h0
  rw [h1, hdb.1, hdb.2.1]
  constructor
  · intro hall u γ hwalk
    exact (walkSum_prefLogOdds_eq_zero_iff_oddsProd_eq_one hP0 hP1 γ).mp (hall u γ hwalk)
  · intro hall u γ hwalk
    exact (walkSum_prefLogOdds_eq_zero_iff_oddsProd_eq_one hP0 hP1 γ).mpr (hall u γ hwalk)

/-- Fixed-temperature (`β ≠ 0`) variant of the Kolmogorov odds-product cycle criterion. -/
theorem dpo_logOddsMSE_zero_fixed_beta_iff_kolmogorov_odds_cycle {K E : Type*} [DecidableEq K]
    [Fintype K] [Fintype E] (G : DirGraph K E) {W P : E → ℝ} (hW : ∀ e, 0 < W e)
    (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) {β : ℝ} (hβ : β ≠ 0) :
    (∃ r : K → ℝ, dpoLogOddsMSE G W P β r = 0) ↔
      ∀ (u : K) (γ : List (E × Bool)), IsWalk G u u γ → walkOddsProd P γ = 1 := by
  rw [← dpo_logOddsMSE_zero_iff_kolmogorov_odds_cycle G hW hP0 hP1]
  constructor
  · rintro ⟨r, h0⟩
    exact ⟨β, r, h0⟩
  · rintro ⟨β', r', h0⟩
    refine ⟨(β⁻¹ * β') • r', ?_⟩
    have hsmul : β • ((β⁻¹ * β') • r') = β' • r' := by
      ext y
      simp only [Pi.smul_apply, smul_eq_mul]
      field_simp [hβ]
    unfold dpoLogOddsMSE at h0 ⊢
    rw [hsmul]
    exact h0

/-- **Kolmogorov Odds-Product Condition `↔` Strictly Positive Bradley–Terry Scores (`CostHolonomyAndArbitrage` Bridge):**
instantiates `CostHolonomyAndArbitrage.kolmogorov_reversibility_iff_detailed_balance` with
`w_fwd = P` and `w_bwd = 1 - P`, proving unit odds product on all cycles is equivalent to
exact Bradley–Terry representation `P e = s (dst e) / (s (src e) + s (dst e))` with `s > 0`. -/
theorem dpo_kolmogorov_odds_cycle_iff_bradley_terry_scores {n K : ℕ}
    (src dst : Fin K → Fin n) {P : Fin K → ℝ} (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) :
    (∀ (u : Fin n) (γ : List (Fin K × Bool)),
        IsWalk (diffGraph src dst) u u γ → walkOddsProd P γ = 1) ↔
      ∃ s : Fin n → ℝ, (∀ v : Fin n, 0 < s v) ∧
        ∀ e : Fin K, P e = s (dst e) / (s (src e) + s (dst e)) := by
  have hkol := kolmogorov_reversibility_iff_detailed_balance src dst hP0 (fun e => sub_pos.mpr (hP1 e))
  have hlhs : (∀ (u : Fin n) (γ : List (Fin K × Bool)),
        IsWalk (diffGraph src dst) u u γ → walkOddsProd P γ = 1) ↔
      (∀ (u : Fin n) (γ : List (Fin K × Bool)),
        IsWalk (diffGraph src dst) u u γ → walkSum (fun e => Real.log (P e / (1 - P e))) γ = 0) := by
    constructor
    · intro h u γ hw
      exact (walkSum_prefLogOdds_eq_zero_iff_oddsProd_eq_one hP0 hP1 γ).mpr (h u γ hw)
    · intro h u γ hw
      exact (walkSum_prefLogOdds_eq_zero_iff_oddsProd_eq_one hP0 hP1 γ).mp (h u γ hw)
  rw [hlhs, hkol]
  constructor
  · rintro ⟨s, hs, hdb⟩
    refine ⟨s, hs, fun e => ?_⟩
    have hden : 0 < s (src e) + s (dst e) := add_pos (hs (src e)) (hs (dst e))
    rw [eq_div_iff hden.ne']
    linarith [hdb e]
  · rintro ⟨s, hs, hbt⟩
    refine ⟨s, hs, fun e => ?_⟩
    have hden : 0 < s (src e) + s (dst e) := add_pos (hs (src e)) (hs (dst e))
    have hmul : P e * (s (src e) + s (dst e)) = s (dst e) := by
      rw [hbt e, div_mul_cancel₀ _ hden.ne']
    linarith

end OnsagerHousekeepingAndKolmogorov

/-! ## Section 2: Uniform `(r, β)`-Independent Pinsker Excess-Risk Floor on Binary Cross-Entropy DPO -/

section UniformPinskerFloor

/-- Binary cross-entropy `H(p, q) = -(p log q + (1 - p) log (1 - q))`. -/
def binaryCrossEntropy (p q : ℝ) : ℝ :=
  -(p * Real.log q + (1 - p) * Real.log (1 - q))

/-- Binary Shannon entropy `H(p) = -(p log p + (1 - p) log (1 - p))`. -/
def binaryEntropy (p : ℝ) : ℝ :=
  -(p * Real.log p + (1 - p) * Real.log (1 - p))

/-- Binary Kullback–Leibler divergence `d_KL(p ‖ q) = p log (p / q) + (1 - p) log ((1 - p) / (1 - q))`. -/
def binaryKL (p q : ℝ) : ℝ :=
  p * Real.log (p / q) + (1 - p) * Real.log ((1 - p) / (1 - q))

/-- Weighted population DPO binary cross-entropy risk for scalar reward `r` and temperature `β`. -/
def dpoCrossEntropyRisk {K E : Type*} [Fintype E] (G : DirGraph K E) (W P : E → ℝ) (β : ℝ)
    (r : K → ℝ) : ℝ :=
  ∑ e : E, W e * binaryCrossEntropy (P e) (logisticSigmoid (d0 G (β • r) e))

/-- Bayes-optimal weighted binary cross-entropy risk `∑ e, W e * H(P e)`. -/
def bayesCrossEntropyRisk {E : Type*} [Fintype E] (W P : E → ℝ) : ℝ :=
  ∑ e : E, W e * binaryEntropy (P e)

/-- Population DPO binary cross-entropy excess risk `R_DPO(β, r) - R*`. -/
def dpoExcessRisk {K E : Type*} [Fintype E] (G : DirGraph K E) (W P : E → ℝ) (β : ℝ)
    (r : K → ℝ) : ℝ :=
  dpoCrossEntropyRisk G W P β r - bayesCrossEntropyRisk W P

/-- Policy-level weighted population DPO binary cross-entropy risk at prompt `x`. -/
def dpoPolicyCrossEntropyRisk {Q K E : Type*} [Fintype E] (G : DirGraph K E) (W P : E → ℝ)
    (π q : Q → K → ℝ) (x : Q) : ℝ :=
  ∑ e : E, W e * binaryCrossEntropy (P e) (logisticSigmoid (dpoEdgeLogit G π q x e))

/-- Weighted binary KL excess risk summed over a subset of edges `S : Finset E`. -/
def dpoSubsetExcessRisk {K E : Type*} (G : DirGraph K E) (W P : E → ℝ) (S : Finset E)
    (β : ℝ) (r : K → ℝ) : ℝ :=
  ∑ e ∈ S, W e * binaryKL (P e) (logisticSigmoid (d0 G (β • r) e))

/-- Two-sided probability displacement forced by a logit mismatch of magnitude `≥ δ` around
true preference probability `p ∈ (0, 1)`:
`min (σ(ω_p + δ) - p, p - σ(ω_p - δ))`. -/
def sigmoidProbGap (p δ : ℝ) : ℝ :=
  min (logisticSigmoid (Real.log (p / (1 - p)) + δ) - p)
      (p - logisticSigmoid (Real.log (p / (1 - p)) - δ))

/-- Uniform `(r, β)`-independent Condorcet Pinsker excess-risk floor associated with a nonempty
closed walk `γ`: minimum over all edges `e` visited by `γ` of
`2 W e * (sigmoidProbGap (P e) (|H_γ| / |γ|))²`. -/
def condorcetPinskerFloor {E : Type*} [DecidableEq E] (W P : E → ℝ) (γ : List (E × Bool))
    (hne : γ ≠ []) : ℝ :=
  ((γ.map Prod.fst).toFinset).inf'
    (by
      cases γ with
      | nil => exact absurd rfl hne
      | cons s ws =>
          refine ⟨s.1, List.mem_toFinset.mpr ?_⟩
          simp)
    (fun e => 2 * W e * (sigmoidProbGap (P e) (|walkSum (prefLogOdds P) γ| / (γ.length : ℝ))) ^ 2)

theorem logisticSigmoid_pos (t : ℝ) : 0 < logisticSigmoid t := by
  unfold logisticSigmoid
  exact inv_pos.mpr (by linarith [Real.exp_pos (-t)])

theorem logisticSigmoid_lt_one (t : ℝ) : logisticSigmoid t < 1 := by
  unfold logisticSigmoid
  rw [inv_lt_one_iff₀]
  exact Or.inr (by linarith [Real.exp_pos (-t)])

theorem logisticSigmoid_strictMono : StrictMono logisticSigmoid := by
  intro a b hab
  unfold logisticSigmoid
  have h1 : 0 < 1 + Real.exp (-b) := by linarith [Real.exp_pos (-b)]
  have hlt : 1 + Real.exp (-b) < 1 + Real.exp (-a) := by
    linarith [Real.exp_lt_exp.mpr (show -b < -a by linarith)]
  exact inv_strictAnti₀ h1 hlt

/-- Exact inverse identity `σ(log (p / (1 - p))) = p` for `p ∈ (0, 1)`. -/
theorem logisticSigmoid_prefLogOdds {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) :
    logisticSigmoid (Real.log (p / (1 - p))) = p := by
  unfold logisticSigmoid
  have h1p : 0 < 1 - p := sub_pos.mpr hp1
  rw [← Real.log_inv, inv_div, Real.exp_log (div_pos h1p hp0)]
  field_simp [hp0.ne']
  ring

/-- Exact logit inversion `log (σ(t) / (1 - σ(t))) = t`. -/
theorem prefLogOdds_logisticSigmoid (t : ℝ) :
    Real.log (logisticSigmoid t / (1 - logisticSigmoid t)) = t := by
  unfold logisticSigmoid
  have hexp : 0 < Real.exp (-t) := Real.exp_pos (-t)
  have hden : 0 < 1 + Real.exp (-t) := by linarith
  have hratio : (1 + Real.exp (-t))⁻¹ / (1 - (1 + Real.exp (-t))⁻¹) = Real.exp t := by
    rw [Real.exp_neg]
    have hpos : 0 < Real.exp t := Real.exp_pos t
    field_simp [hpos.ne', hden.ne']
    ring
  rw [hratio, Real.log_exp]

/-- Exact excess-risk identity for binary cross-entropy: `H(p, q) - H(p) = d_KL(p ‖ q)`. -/
theorem binaryCrossEntropy_sub_entropy_eq_kl {p q : ℝ} (hp0 : 0 < p) (hp1 : p < 1)
    (hq0 : 0 < q) (hq1 : q < 1) :
    binaryCrossEntropy p q - binaryEntropy p = binaryKL p q := by
  unfold binaryCrossEntropy binaryEntropy binaryKL
  rw [Real.log_div hp0.ne' hq0.ne',
    Real.log_div (sub_pos.mpr hp1).ne' (sub_pos.mpr hq1).ne']
  ring

/-- **Exact Weighted Binary-KL Form of Population DPO Excess Risk:** -/
theorem dpoExcessRisk_eq_weighted_binaryKL {K E : Type*} [Fintype E] (G : DirGraph K E)
    (W : E → ℝ) {P : E → ℝ} (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) (β : ℝ) (r : K → ℝ) :
    dpoExcessRisk G W P β r =
      ∑ e : E, W e * binaryKL (P e) (logisticSigmoid (d0 G (β • r) e)) := by
  unfold dpoExcessRisk dpoCrossEntropyRisk bayesCrossEntropyRisk
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun e _ => ?_
  rw [← mul_sub,
    binaryCrossEntropy_sub_entropy_eq_kl (hP0 e) (hP1 e) (logisticSigmoid_pos _)
      (logisticSigmoid_lt_one _)]

/-- Policy-level cross-entropy risk of `rowTiltedSoftmax q β r` equals `dpoCrossEntropyRisk`
(partition-function invariant). -/
theorem dpoPolicyCrossEntropyRisk_rowTiltedSoftmax_eq {Q K E : Type*} [Fintype K] [Nonempty K]
    [Fintype E] (G : DirGraph K E) (W P : E → ℝ) (q r : Q → K → ℝ) (β : ℝ)
    (hq : ∀ x y, 0 < q x y) (x : Q) :
    dpoPolicyCrossEntropyRisk G W P (rowTiltedSoftmax q β r) q x =
      dpoCrossEntropyRisk G W P β (r x) := by
  unfold dpoPolicyCrossEntropyRisk dpoCrossEntropyRisk
  have hlogit := dpoEdgeLogit_rowTiltedSoftmax_eq_d0 G q r β hq x
  exact Finset.sum_congr rfl fun e _ => by rw [hlogit]

/-- Nonnegativity of population DPO excess risk (via `binary_kl_ge_two_sq`). -/
theorem dpoExcessRisk_nonneg {K E : Type*} [Fintype E] (G : DirGraph K E)
    {W P : E → ℝ} (hW : ∀ e, 0 ≤ W e) (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    (β : ℝ) (r : K → ℝ) :
    0 ≤ dpoExcessRisk G W P β r := by
  rw [dpoExcessRisk_eq_weighted_binaryKL G W hP0 hP1 β r]
  refine Finset.sum_nonneg fun e _ => mul_nonneg (hW e) ?_
  have hpin := binary_kl_ge_two_sq (hP0 e).le (hP1 e).le (logisticSigmoid_pos (d0 G (β • r) e))
    (logisticSigmoid_lt_one (d0 G (β • r) e))
  unfold binaryKL
  nlinarith [sq_nonneg (P e - logisticSigmoid (d0 G (β • r) e))]

/-- Pointwise binary KL vanishes iff probabilities coincide (`0 < p < 1`, `0 < q < 1`). -/
theorem binaryKL_eq_zero_iff {p q : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (hq0 : 0 < q) (hq1 : q < 1) :
    binaryKL p q = 0 ↔ p = q := by
  constructor
  · intro h0
    have hpin := binary_kl_ge_two_sq hp0.le hp1.le hq0 hq1
    unfold binaryKL at h0
    have hsq : (p - q) ^ 2 = 0 := by nlinarith [sq_nonneg (p - q)]
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)
  · rintro rfl
    unfold binaryKL
    rw [div_self hp0.ne', div_self (sub_pos.mpr hp1).ne', Real.log_one]
    ring

/-- Population DPO excess risk vanishes iff every edge logit matches `prefLogOdds P`. -/
theorem dpoExcessRisk_eq_zero_iff_exact {K E : Type*} [Fintype E] (G : DirGraph K E)
    {W P : E → ℝ} (hW : ∀ e, 0 < W e) (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    (β : ℝ) (r : K → ℝ) :
    dpoExcessRisk G W P β r = 0 ↔ ∀ e : E, d0 G (β • r) e = prefLogOdds P e := by
  rw [dpoExcessRisk_eq_weighted_binaryKL G W hP0 hP1 β r]
  have hterm_nn : ∀ e : E, 0 ≤ W e * binaryKL (P e) (logisticSigmoid (d0 G (β • r) e)) := fun e => by
    refine mul_nonneg (hW e).le ?_
    have hpin := binary_kl_ge_two_sq (hP0 e).le (hP1 e).le
      (logisticSigmoid_pos (d0 G (β • r) e)) (logisticSigmoid_lt_one (d0 G (β • r) e))
    unfold binaryKL
    nlinarith [sq_nonneg (P e - logisticSigmoid (d0 G (β • r) e))]
  rw [Finset.sum_eq_zero_iff_of_nonneg fun e _ => hterm_nn e]
  constructor
  · intro hall e
    have hmul0 := hall e (Finset.mem_univ e)
    have hkl0 : binaryKL (P e) (logisticSigmoid (d0 G (β • r) e)) = 0 :=
      (mul_eq_zero.mp hmul0).resolve_left (hW e).ne'
    have hp_eq := (binaryKL_eq_zero_iff (hP0 e) (hP1 e) (logisticSigmoid_pos _) (logisticSigmoid_lt_one _)).mp hkl0
    rw [← logisticSigmoid_prefLogOdds (hP0 e) (hP1 e)] at hp_eq
    exact (logisticSigmoid_strictMono.injective hp_eq).symm
  · intro hex e _
    rw [hex e, prefLogOdds, logisticSigmoid_prefLogOdds (hP0 e) (hP1 e),
      (binaryKL_eq_zero_iff (hP0 e) (hP1 e) (hP0 e) (hP1 e)).mpr rfl, mul_zero]

/-- **Exact Zero Cross-Entropy Excess Risk `↔` Kolmogorov Odds-Product Cycle Condition:** -/
theorem dpoExcessRisk_zero_iff_kolmogorov_odds_cycle {K E : Type*} [DecidableEq K] [Fintype K]
    [Fintype E] (G : DirGraph K E) {W P : E → ℝ} (hW : ∀ e, 0 < W e)
    (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) :
    (∃ (β : ℝ) (r : K → ℝ), dpoExcessRisk G W P β r = 0) ↔
      ∀ (u : K) (γ : List (E × Bool)), IsWalk G u u γ → walkOddsProd P γ = 1 := by
  rw [← dpo_logOddsMSE_zero_iff_kolmogorov_odds_cycle G hW hP0 hP1]
  constructor
  · rintro ⟨β, r, h0⟩
    have hex := (dpoExcessRisk_eq_zero_iff_exact G hW hP0 hP1 β r).mp h0
    refine ⟨β, r, ?_⟩
    unfold dpoLogOddsMSE
    exact Finset.sum_eq_zero fun e _ => by rw [hex e, sub_self, zero_pow two_ne_zero, mul_zero]
  · rintro ⟨β, r, h0⟩
    rw [dpoLogOddsMSE_eq_housekeepingEPR] at h0
    have hdiff0 : prefLogOdds P - d0 G (β • r) = 0 := (onsagerNormSq_eq_zero_iff hW _).mp h0
    refine ⟨β, r, (dpoExcessRisk_eq_zero_iff_exact G hW hP0 hP1 β r).mpr fun e => ?_⟩
    have he := congrFun hdiff0 e
    simp only [Pi.sub_apply, Pi.zero_apply] at he
    linarith

/-- **Condorcet Cycle Hotspot Logit-Gap Theorem (`GluingObstructionSpine` Bridge):**
any closed oriented walk `γ` with nonzero preference holonomy `H_γ = walkSum (prefLogOdds P) γ ≠ 0`
forces an edge `e* ∈ γ.map Prod.fst` with logit mismatch `|ω_P e* - d₀ G (β • r) e*| ≥ |H_γ| / |γ|`,
for EVERY scalar reward `r : K → ℝ` and EVERY `β ∈ ℝ`. -/
theorem condorcet_cycle_hotspot_logit_gap {K E : Type*} (G : DirGraph K E) (P : E → ℝ)
    {u : K} {γ : List (E × Bool)} (hwalk : IsWalk G u u γ)
    (hH : walkSum (prefLogOdds P) γ ≠ 0) (β : ℝ) (r : K → ℝ) :
    ∃ e ∈ γ.map Prod.fst,
      |walkSum (prefLogOdds P) γ| / (γ.length : ℝ) ≤ |prefLogOdds P e - d0 G (β • r) e| := by
  have hne : γ ≠ [] := by
    intro hemp
    rw [hemp, walkSum] at hH
    exact hH rfl
  obtain ⟨s, hs, hbound⟩ :=
    EconomicNetworks.Foundations.GluingObstructionSpine.cycle_residue_linf_lower G (prefLogOdds P) (β • r)
      hwalk hne
  exact ⟨s.1, List.mem_map.mpr ⟨s, hs, rfl⟩, hbound⟩

/-- Strict positivity of `sigmoidProbGap p δ` for `p ∈ (0, 1)` and `δ > 0`. -/
theorem sigmoidProbGap_pos {p δ : ℝ} (hp0 : 0 < p) (hp1 : p < 1) (hδ : 0 < δ) :
    0 < sigmoidProbGap p δ := by
  unfold sigmoidProbGap
  have hinv := logisticSigmoid_prefLogOdds hp0 hp1
  refine lt_min ?_ ?_
  · have hlt := logisticSigmoid_strictMono (show Real.log (p / (1 - p)) < Real.log (p / (1 - p)) + δ by linarith)
    linarith
  · have hlt := logisticSigmoid_strictMono (show Real.log (p / (1 - p)) - δ < Real.log (p / (1 - p)) by linarith)
    linarith

/-- **Two-Sided Monotone Sigmoid Probability-Gap Lower Bound:**
whenever `|ω_p - t| ≥ δ > 0`, the probability error `|p - σ(t)|` is at least `sigmoidProbGap p δ`. -/
theorem sigmoidProbGap_le_abs_prob_err {p δ t : ℝ} (hp0 : 0 < p) (hp1 : p < 1)
    (hδ : δ ≤ |Real.log (p / (1 - p)) - t|) :
    sigmoidProbGap p δ ≤ |p - logisticSigmoid t| := by
  set ω : ℝ := Real.log (p / (1 - p))
  have hinv : logisticSigmoid ω = p := logisticSigmoid_prefLogOdds hp0 hp1
  rcases le_or_gt ω t with hle | hgt
  · have hstep : ω + δ ≤ t := by
      have habs : |ω - t| = t - ω := by
        rw [abs_of_nonpos (sub_nonpos.mpr hle)]; ring
      linarith
    have hsig : logisticSigmoid (ω + δ) ≤ logisticSigmoid t :=
      logisticSigmoid_strictMono.monotone hstep
    have hpsig : p ≤ logisticSigmoid t := by
      rw [← hinv]; exact logisticSigmoid_strictMono.monotone hle
    have habs_p : |p - logisticSigmoid t| = logisticSigmoid t - p := by
      rw [abs_of_nonpos (sub_nonpos.mpr hpsig)]; ring
    rw [habs_p]
    exact (min_le_left _ _).trans (by linarith)
  · have hstep : t ≤ ω - δ := by
      have habs : |ω - t| = ω - t := abs_of_pos (sub_pos.mpr hgt)
      linarith
    have hsig : logisticSigmoid t ≤ logisticSigmoid (ω - δ) :=
      logisticSigmoid_strictMono.monotone hstep
    have hpsig : logisticSigmoid t ≤ p := by
      rw [← hinv]; exact logisticSigmoid_strictMono.monotone hgt.le
    have habs_p : |p - logisticSigmoid t| = p - logisticSigmoid t :=
      abs_of_nonneg (sub_nonneg.mpr hpsig)
    rw [habs_p]
    exact (min_le_right _ _).trans (by linarith)

/-- **Edge-Witness Uniform Pinsker Excess-Risk Floor on Any Condorcet Cycle:**
for any Condorcet cycle `γ` (`walkSum (prefLogOdds P) γ ≠ 0`), EVERY scalar reward `r : K → ℝ`
and EVERY `β ∈ ℝ` encounter a cycle edge `e* ∈ γ` whose single-edge Pinsker contribution bounds
the entire population DPO excess risk strictly above zero:
`0 < 2 W_{e*} (sigmoidProbGap (P e*) (|H_γ| / |γ|))² ≤ dpoExcessRisk G W P β r`. -/
theorem condorcet_cycle_edge_pinsker_floor {K E : Type*} [Fintype E] (G : DirGraph K E)
    {W P : E → ℝ} (hW : ∀ e, 0 < W e) (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    {u : K} {γ : List (E × Bool)} (hwalk : IsWalk G u u γ)
    (hH : walkSum (prefLogOdds P) γ ≠ 0) (β : ℝ) (r : K → ℝ) :
    ∃ e ∈ γ.map Prod.fst,
      0 < 2 * W e * (sigmoidProbGap (P e) (|walkSum (prefLogOdds P) γ| / (γ.length : ℝ))) ^ 2 ∧
      2 * W e * (sigmoidProbGap (P e) (|walkSum (prefLogOdds P) γ| / (γ.length : ℝ))) ^ 2 ≤
        dpoExcessRisk G W P β r := by
  classical
  have hne : γ ≠ [] := fun hemp => hH (by rw [hemp]; rfl)
  have hlen_pos : (0 : ℝ) < (γ.length : ℝ) := Nat.cast_pos.mpr (List.length_pos_of_ne_nil hne)
  set δ : ℝ := |walkSum (prefLogOdds P) γ| / (γ.length : ℝ)
  have hδ_pos : 0 < δ := div_pos (abs_pos.mpr hH) hlen_pos
  obtain ⟨e, he_mem, hlogit⟩ := condorcet_cycle_hotspot_logit_gap G P hwalk hH β r
  have hgap_pos : 0 < sigmoidProbGap (P e) δ := sigmoidProbGap_pos (hP0 e) (hP1 e) hδ_pos
  have hgap_le : sigmoidProbGap (P e) δ ≤ |P e - logisticSigmoid (d0 G (β • r) e)| :=
    sigmoidProbGap_le_abs_prob_err (hP0 e) (hP1 e) hlogit
  have hsq_le : (sigmoidProbGap (P e) δ) ^ 2 ≤ (P e - logisticSigmoid (d0 G (β • r) e)) ^ 2 := by
    rw [← sq_abs (P e - logisticSigmoid (d0 G (β • r) e))]
    exact pow_le_pow_left₀ hgap_pos.le hgap_le 2
  have hpin := binary_kl_ge_two_sq (hP0 e).le (hP1 e).le
    (logisticSigmoid_pos (d0 G (β • r) e)) (logisticSigmoid_lt_one (d0 G (β • r) e))
  have hsingle : 2 * W e * (sigmoidProbGap (P e) δ) ^ 2 ≤
      W e * binaryKL (P e) (logisticSigmoid (d0 G (β • r) e)) := by
    unfold binaryKL
    have h1 : 2 * (sigmoidProbGap (P e) δ) ^ 2 ≤
        P e * Real.log (P e / logisticSigmoid (d0 G (β • r) e)) +
          (1 - P e) * Real.log ((1 - P e) / (1 - logisticSigmoid (d0 G (β • r) e))) := by
      linarith
    have h2 := mul_le_mul_of_nonneg_left h1 (hW e).le
    linarith
  have hterm_nn : ∀ e' : E, 0 ≤ W e' * binaryKL (P e') (logisticSigmoid (d0 G (β • r) e')) := fun e' => by
    refine mul_nonneg (hW e').le ?_
    have hp' := binary_kl_ge_two_sq (hP0 e').le (hP1 e').le
      (logisticSigmoid_pos (d0 G (β • r) e')) (logisticSigmoid_lt_one (d0 G (β • r) e'))
    unfold binaryKL
    nlinarith [sq_nonneg (P e' - logisticSigmoid (d0 G (β • r) e'))]
  have hle_sum : W e * binaryKL (P e) (logisticSigmoid (d0 G (β • r) e)) ≤
      dpoExcessRisk G W P β r := by
    rw [dpoExcessRisk_eq_weighted_binaryKL G W hP0 hP1 β r]
    exact Finset.single_le_sum (fun e' _ => hterm_nn e') (Finset.mem_univ e)
  exact ⟨e, he_mem, mul_pos (mul_pos (by norm_num) (hW e)) (sq_pos_of_pos hgap_pos),
    hsingle.trans hle_sum⟩

/-- Strict positivity of the `(r, β)`-independent cycle floor `condorcetPinskerFloor W P γ hne`. -/
theorem condorcetPinskerFloor_pos {E : Type*} [DecidableEq E] {W P : E → ℝ}
    (hW : ∀ e, 0 < W e) (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    {γ : List (E × Bool)} (hne : γ ≠ []) (hH : walkSum (prefLogOdds P) γ ≠ 0) :
    0 < condorcetPinskerFloor W P γ hne := by
  unfold condorcetPinskerFloor
  rw [Finset.lt_inf'_iff]
  intro e _
  have hlen_pos : (0 : ℝ) < (γ.length : ℝ) := Nat.cast_pos.mpr (List.length_pos_of_ne_nil hne)
  have hδ_pos : 0 < |walkSum (prefLogOdds P) γ| / (γ.length : ℝ) :=
    div_pos (abs_pos.mpr hH) hlen_pos
  have hgap_pos := sigmoidProbGap_pos (hP0 e) (hP1 e) hδ_pos
  exact mul_pos (mul_pos (by norm_num) (hW e)) (sq_pos_of_pos hgap_pos)

/-- **Uniform `(r, β)`-Independent Condorcet Pinsker Excess-Risk Floor:**
the single constant `condorcetPinskerFloor W P γ hne > 0` (independent of both `r` and `β`,
even as `β ‖r‖ → ∞`) bounds `dpoExcessRisk G W P β r` from below for ALL `β ∈ ℝ` and ALL `r : K → ℝ`. -/
theorem condorcet_uniform_pinsker_excess_risk_floor {K E : Type*} [DecidableEq E] [Fintype E]
    (G : DirGraph K E) {W P : E → ℝ} (hW : ∀ e, 0 < W e) (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    {u : K} {γ : List (E × Bool)} (hwalk : IsWalk G u u γ) (hne : γ ≠ [])
    (hH : walkSum (prefLogOdds P) γ ≠ 0) (β : ℝ) (r : K → ℝ) :
    condorcetPinskerFloor W P γ hne ≤ dpoExcessRisk G W P β r := by
  obtain ⟨e, he_mem, _, hle⟩ := condorcet_cycle_edge_pinsker_floor G hW hP0 hP1 hwalk hH β r
  have hinf : condorcetPinskerFloor W P γ hne ≤
      2 * W e * (sigmoidProbGap (P e) (|walkSum (prefLogOdds P) γ| / (γ.length : ℝ))) ^ 2 :=
    Finset.inf'_le _ (List.mem_toFinset.mpr he_mem)
  exact hinf.trans hle

/-- **Policy-Level Uniform Pinsker Floor for `rowTiltedSoftmax q β r`:** -/
theorem condorcet_policy_uniform_pinsker_excess_risk_floor {Q K E : Type*} [Fintype K] [Nonempty K]
    [DecidableEq E] [Fintype E] (G : DirGraph K E) {W P : E → ℝ} (hW : ∀ e, 0 < W e)
    (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) {u : K} {γ : List (E × Bool)}
    (hwalk : IsWalk G u u γ) (hne : γ ≠ []) (hH : walkSum (prefLogOdds P) γ ≠ 0)
    (q r : Q → K → ℝ) (β : ℝ) (hq : ∀ x y, 0 < q x y) (x : Q) :
    condorcetPinskerFloor W P γ hne ≤
      dpoPolicyCrossEntropyRisk G W P (rowTiltedSoftmax q β r) q x - bayesCrossEntropyRisk W P := by
  rw [dpoPolicyCrossEntropyRisk_rowTiltedSoftmax_eq G W P q r β hq x]
  exact condorcet_uniform_pinsker_excess_risk_floor G hW hP0 hP1 hwalk hne hH β (r x)

/-- **Arbitrary-Policy Uniform Pinsker Floor:**
for ANY policy `π : Q → K → ℝ` and ANY reference `q : Q → K → ℝ` (without assuming `π` comes
from `rowTiltedSoftmax`), `dpoEdgeLogit G π q x = d0 G (1 • dpoLogRatio π q x)` is still an
exact coboundary, so the exact same uniform floor `condorcetPinskerFloor W P γ hne > 0` holds! -/
theorem condorcet_arbitrary_policy_uniform_pinsker_excess_risk_floor {Q K E : Type*}
    [DecidableEq E] [Fintype E] (G : DirGraph K E) {W P : E → ℝ} (hW : ∀ e, 0 < W e)
    (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) {u : K} {γ : List (E × Bool)}
    (hwalk : IsWalk G u u γ) (hne : γ ≠ []) (hH : walkSum (prefLogOdds P) γ ≠ 0)
    (π q : Q → K → ℝ) (x : Q) :
    condorcetPinskerFloor W P γ hne ≤
      dpoPolicyCrossEntropyRisk G W P π q x - bayesCrossEntropyRisk W P := by
  have hpol : dpoPolicyCrossEntropyRisk G W P π q x - bayesCrossEntropyRisk W P =
      dpoExcessRisk G W P 1 (dpoLogRatio π q x) := by
    unfold dpoExcessRisk dpoPolicyCrossEntropyRisk dpoCrossEntropyRisk dpoEdgeLogit d0
    simp only [one_smul]
  rw [hpol]
  exact condorcet_uniform_pinsker_excess_risk_floor G hW hP0 hP1 hwalk hne hH 1 (dpoLogRatio π q x)

end UniformPinskerFloor

/-! ## Section 3: Held-Out Pair False Equilibrium on Condorcet `m`-Cycles & Concrete Rock-Paper-Scissors 3-Cycle Witness -/

section HeldOutFalseEquilibrium

/-- Constructive false-equilibrium scalar reward on the directed `m`-cycle `cycleGraph m hm`
after holding out edge `eStar : Fin m`, scaled for any inverse temperature `β ≠ 0`. -/
def heldOutFalseEqReward {m : ℕ} (hm : 0 < m) (P : Fin m → ℝ) (eStar : Fin m) (β : ℝ) :
    Fin m → ℝ :=
  β⁻¹ • cycleSuppressedReactionPotential hm (prefLogOdds P) eStar

/-- On `cycleGraph m hm`, `heldOutFalseEqReward` matches `prefLogOdds P` identically on every
training pair `e ≠ eStar`. -/
theorem heldOut_false_eq_train_logit_exact {m : ℕ} (hm : 0 < m) (P : Fin m → ℝ)
    (eStar : Fin m) {β : ℝ} (hβ : β ≠ 0) {e : Fin m} (hne : e ≠ eStar) :
    d0 (cycleGraph m hm) (β • heldOutFalseEqReward hm P eStar β) e = prefLogOdds P e := by
  have hsmul : β • heldOutFalseEqReward hm P eStar β =
      cycleSuppressedReactionPotential hm (prefLogOdds P) eStar := by
    unfold heldOutFalseEqReward
    ext v
    simp only [Pi.smul_apply, smul_eq_mul]
    field_simp [hβ]
  rw [hsmul]
  have hfe := (weighted_single_edge_suppressed_reaction_false_equilibrium hm
    (fun _ : Fin m => zero_lt_one) (prefLogOdds P) eStar).1 e hne
  simp only [Pi.sub_apply] at hfe
  linarith

/-- **Held-Out Pair False Equilibrium — Exact Zero Training Excess KL Risk:**
deleting any single edge `eStar` from a Condorcet `m`-cycle lets DPO achieve **exact `0` excess
binary KL risk** on all `m - 1` training pairs (`Finset.univ.erase eStar`). -/
theorem heldOut_false_eq_train_excess_risk_zero {m : ℕ} (hm : 0 < m) (W : Fin m → ℝ)
    {P : Fin m → ℝ} (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1) (eStar : Fin m)
    {β : ℝ} (hβ : β ≠ 0) :
    dpoSubsetExcessRisk (cycleGraph m hm) W P (Finset.univ.erase eStar) β
      (heldOutFalseEqReward hm P eStar β) = 0 := by
  unfold dpoSubsetExcessRisk
  refine Finset.sum_eq_zero fun e he => ?_
  have hne : e ≠ eStar := Finset.ne_of_mem_erase he
  rw [heldOut_false_eq_train_logit_exact hm P eStar hβ hne, prefLogOdds,
    logisticSigmoid_prefLogOdds (hP0 e) (hP1 e),
    (binaryKL_eq_zero_iff (hP0 e) (hP1 e) (hP0 e) (hP1 e)).mpr rfl, mul_zero]

/-- **100% Holonomy Concentration onto the Held-Out Pair `eStar`:**
`heldOutFalseEqReward` concentrates the entire cycle holonomy `∑ e, prefLogOdds P e` onto `eStar`. -/
theorem heldOut_false_eq_concentrates_full_holonomy {m : ℕ} (hm : 0 < m) (P : Fin m → ℝ)
    (eStar : Fin m) {β : ℝ} (hβ : β ≠ 0) :
    prefLogOdds P eStar -
        d0 (cycleGraph m hm) (β • heldOutFalseEqReward hm P eStar β) eStar =
      ∑ e : Fin m, prefLogOdds P e := by
  have hsmul : β • heldOutFalseEqReward hm P eStar β =
      cycleSuppressedReactionPotential hm (prefLogOdds P) eStar := by
    unfold heldOutFalseEqReward
    ext v
    simp only [Pi.smul_apply, smul_eq_mul]
    field_simp [hβ]
  rw [hsmul]
  exact (weighted_single_edge_suppressed_reaction_false_equilibrium hm
    (fun _ : Fin m => zero_lt_one) (prefLogOdds P) eStar).2.1

/-- Helper: zero training excess KL risk on `univ.erase eStar` implies exact logit match on all `e ≠ eStar`. -/
private lemma zero_train_kl_implies_exact_train_logits {m : ℕ} (hm : 0 < m)
    {W P : Fin m → ℝ} (hW : ∀ e, 0 < W e) (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    (eStar : Fin m) {β : ℝ} {r : Fin m → ℝ}
    (htrain : dpoSubsetExcessRisk (cycleGraph m hm) W P (Finset.univ.erase eStar) β r = 0) :
    ∀ e : Fin m, e ≠ eStar → (prefLogOdds P - d0 (cycleGraph m hm) (β • r)) e = 0 := by
  have hnn : ∀ e ∈ Finset.univ.erase eStar,
      0 ≤ W e * binaryKL (P e) (logisticSigmoid (d0 (cycleGraph m hm) (β • r) e)) := fun e _ => by
    refine mul_nonneg (hW e).le ?_
    have hpin := binary_kl_ge_two_sq (hP0 e).le (hP1 e).le
      (logisticSigmoid_pos (d0 (cycleGraph m hm) (β • r) e))
      (logisticSigmoid_lt_one (d0 (cycleGraph m hm) (β • r) e))
    unfold binaryKL
    nlinarith [sq_nonneg (P e - logisticSigmoid (d0 (cycleGraph m hm) (β • r) e))]
  have hall := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp htrain
  intro e hne
  have hmem : e ∈ Finset.univ.erase eStar := Finset.mem_erase.mpr ⟨hne, Finset.mem_univ e⟩
  have hkl0 : binaryKL (P e) (logisticSigmoid (d0 (cycleGraph m hm) (β • r) e)) = 0 :=
    (mul_eq_zero.mp (hall e hmem)).resolve_left (hW e).ne'
  have hp_eq := (binaryKL_eq_zero_iff (hP0 e) (hP1 e) (logisticSigmoid_pos _) (logisticSigmoid_lt_one _)).mp hkl0
  rw [← logisticSigmoid_prefLogOdds (hP0 e) (hP1 e)] at hp_eq
  have hlog_eq := logisticSigmoid_strictMono.injective hp_eq
  simp only [Pi.sub_apply]
  exact sub_eq_zero.mpr hlog_eq

/-- **Uniqueness of Forced 100% Holonomy Concentration Under Zero Training Excess Risk:**
ANY `(β, r)` achieving `0` training excess KL risk on all `m - 1` training pairs (`e ≠ eStar`)
MUST concentrate `100%` of the cycle holonomy `∑ e, prefLogOdds P e` onto the held-out pair `eStar`! -/
theorem heldOut_zero_train_risk_forces_full_holonomy {m : ℕ} (hm : 0 < m)
    {W P : Fin m → ℝ} (hW : ∀ e, 0 < W e) (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    (eStar : Fin m) {β : ℝ} {r : Fin m → ℝ}
    (htrain : dpoSubsetExcessRisk (cycleGraph m hm) W P (Finset.univ.erase eStar) β r = 0) :
    prefLogOdds P eStar - d0 (cycleGraph m hm) (β • r) eStar = ∑ e : Fin m, prefLogOdds P e := by
  have hobs := zero_train_kl_implies_exact_train_logits hm hW hP0 hP1 eStar htrain
  exact ((weighted_single_edge_suppressed_reaction_false_equilibrium hm hW (prefLogOdds P) eStar).2.2.2.2.2.2.2.1
    (β • r) hobs).1

/-- **Exact Conductance-Weighted Energy Amplification Under Held-Out False Equilibrium:**
ANY `(β, r)` with `0` training excess KL risk on `univ.erase eStar` amplifies all-pair weighted
log-odds MSE by exact factor `W eStar * cycleTotalResistance W` over the all-pair Onsager harmonic floor! -/
theorem heldOut_zero_train_risk_weighted_energy_amplification {m : ℕ} (hm : 0 < m)
    {W P : Fin m → ℝ} (hW : ∀ e, 0 < W e) (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    (eStar : Fin m) {β : ℝ} {r : Fin m → ℝ}
    (htrain : dpoSubsetExcessRisk (cycleGraph m hm) W P (Finset.univ.erase eStar) β r = 0) :
    dpoLogOddsMSE (cycleGraph m hm) W P β r =
      (W eStar * cycleTotalResistance W) *
        onsagerNormSq W (cycleWeightedHarmonic W (prefLogOdds P)) := by
  have hobs := zero_train_kl_implies_exact_train_logits hm hW hP0 hP1 eStar htrain
  rw [dpoLogOddsMSE_eq_housekeepingEPR]
  exact ((weighted_single_edge_suppressed_reaction_false_equilibrium hm hW (prefLogOdds P) eStar).2.2.2.2.2.2.2.1
    (β • r) hobs).2.2

/-- **Exact `m×` All-Pair `L²` Logit Energy Concentration Under Uniform Weights:**
under unit weights `W ≡ 1`, ANY `(β, r)` achieving `0` training excess KL risk on `univ.erase eStar`
pays exact `m×` the minimum all-pair Hodge `L²` logit energy `(∑ e, ω_P e)² / m`. -/
theorem heldOut_zero_train_risk_m_times_l2_concentration {m : ℕ} (hm : 0 < m)
    {P : Fin m → ℝ} (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    (eStar : Fin m) {β : ℝ} {r : Fin m → ℝ}
    (htrain : dpoSubsetExcessRisk (cycleGraph m hm) (fun _ => 1) P (Finset.univ.erase eStar) β r = 0) :
    dpoLogOddsMSE (cycleGraph m hm) (fun _ => 1) P β r =
      (m : ℝ) * ((∑ e : Fin m, prefLogOdds P e) ^ 2 / (m : ℝ)) := by
  have hfull := heldOut_zero_train_risk_weighted_energy_amplification hm (fun _ => zero_lt_one) hP0 hP1 eStar htrain
  have hfac : (1 : ℝ) * cycleTotalResistance (fun _ : Fin m => (1 : ℝ)) = (m : ℝ) :=
    cycle_weighted_amplification_factor_const zero_lt_one (fun _ => rfl) eStar
  have hnorm : onsagerNormSq (fun _ : Fin m => (1 : ℝ))
      (cycleWeightedHarmonic (fun _ : Fin m => (1 : ℝ)) (prefLogOdds P)) =
      (∑ e : Fin m, prefLogOdds P e) ^ 2 / (m : ℝ) := by
    rw [cycle_weighted_harmonic_normSq hm (fun _ => zero_lt_one) (prefLogOdds P)]
    have hR : cycleTotalResistance (fun _ : Fin m => (1 : ℝ)) = (m : ℝ) := by simpa using hfac
    rw [hR]
  rw [hfull, hfac, hnorm]

/-- Strict `L²` blowup of held-out false equilibrium over the all-pair Hodge floor whenever
`m ≥ 2` and cycle holonomy is nonzero. -/
theorem heldOut_zero_train_risk_strict_l2_blowup {m : ℕ} (hm : 2 ≤ m)
    {P : Fin m → ℝ} (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    (hH : ∑ e : Fin m, prefLogOdds P e ≠ 0) (eStar : Fin m) {β : ℝ} {r : Fin m → ℝ}
    (htrain : dpoSubsetExcessRisk (cycleGraph m (by omega)) (fun _ => 1) P (Finset.univ.erase eStar) β r = 0) :
    (∑ e : Fin m, prefLogOdds P e) ^ 2 / (m : ℝ) <
      dpoLogOddsMSE (cycleGraph m (by omega)) (fun _ => 1) P β r := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 0 < m)
  have hm_gt1 : (1 : ℝ) < (m : ℝ) := by exact_mod_cast (by omega : 1 < m)
  rw [heldOut_zero_train_risk_m_times_l2_concentration (by omega) hP0 hP1 eStar htrain]
  have hbase_pos : 0 < (∑ e : Fin m, prefLogOdds P e) ^ 2 / (m : ℝ) :=
    div_pos (sq_pos_of_ne_zero hH) hm_pos
  nlinarith

/-- **Held-Out Pair Concentrated Pinsker Excess-Risk Floor:**
ANY `(β, r)` achieving `0` training excess KL risk on `univ.erase eStar` suffers excess KL risk
concentrated solely on `eStar` at least `2 W_{e*} (sigmoidProbGap (P e*) |H|)²` (bearing the
FULL cycle holonomy `|H|` rather than `|H| / m`!). -/
theorem heldOut_zero_train_risk_heldOut_pinsker_floor {m : ℕ} (hm : 0 < m)
    {W P : Fin m → ℝ} (hW : ∀ e, 0 < W e) (hP0 : ∀ e, 0 < P e) (hP1 : ∀ e, P e < 1)
    (eStar : Fin m) {β : ℝ} {r : Fin m → ℝ}
    (htrain : dpoSubsetExcessRisk (cycleGraph m hm) W P (Finset.univ.erase eStar) β r = 0) :
    2 * W eStar * (sigmoidProbGap (P eStar) |∑ e : Fin m, prefLogOdds P e|) ^ 2 ≤
      dpoExcessRisk (cycleGraph m hm) W P β r := by
  have hfull := heldOut_zero_train_risk_forces_full_holonomy hm hW hP0 hP1 eStar htrain
  have hlogit : |∑ e : Fin m, prefLogOdds P e| ≤
      |Real.log (P eStar / (1 - P eStar)) - d0 (cycleGraph m hm) (β • r) eStar| := by
    change |∑ e : Fin m, prefLogOdds P e| ≤ |prefLogOdds P eStar - d0 (cycleGraph m hm) (β • r) eStar|
    rw [hfull]
  have hgap := sigmoidProbGap_le_abs_prob_err (hP0 eStar) (hP1 eStar) hlogit
  have hgap_nn : 0 ≤ sigmoidProbGap (P eStar) |∑ e : Fin m, prefLogOdds P e| := by
    by_cases hH : ∑ e : Fin m, prefLogOdds P e = 0
    · rw [hH, abs_zero]
      unfold sigmoidProbGap
      rw [add_zero, sub_zero, logisticSigmoid_prefLogOdds (hP0 eStar) (hP1 eStar), sub_self, min_self]
    · exact (sigmoidProbGap_pos (hP0 eStar) (hP1 eStar) (abs_pos.mpr hH)).le
  have hsq : (sigmoidProbGap (P eStar) |∑ e : Fin m, prefLogOdds P e|) ^ 2 ≤
      (P eStar - logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar)) ^ 2 := by
    rw [← sq_abs (P eStar - logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar))]
    exact pow_le_pow_left₀ hgap_nn hgap 2
  have hpin := binary_kl_ge_two_sq (hP0 eStar).le (hP1 eStar).le
    (logisticSigmoid_pos (d0 (cycleGraph m hm) (β • r) eStar))
    (logisticSigmoid_lt_one (d0 (cycleGraph m hm) (β • r) eStar))
  have hsingle : 2 * W eStar * (sigmoidProbGap (P eStar) |∑ e : Fin m, prefLogOdds P e|) ^ 2 ≤
      W eStar * binaryKL (P eStar) (logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar)) := by
    unfold binaryKL
    have h1 : 2 * (sigmoidProbGap (P eStar) |∑ e : Fin m, prefLogOdds P e|) ^ 2 ≤
        P eStar * Real.log (P eStar / logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar)) +
          (1 - P eStar) * Real.log ((1 - P eStar) / (1 - logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar))) := by
      linarith
    have h2 := mul_le_mul_of_nonneg_left h1 (hW eStar).le
    linarith
  have hsplit := Finset.add_sum_erase Finset.univ
    (fun e : Fin m => W e * binaryKL (P e) (logisticSigmoid (d0 (cycleGraph m hm) (β • r) e)))
    (Finset.mem_univ eStar)
  rw [dpoExcessRisk_eq_weighted_binaryKL (cycleGraph m hm) W hP0 hP1 β r, ← hsplit]
  have htr : ∑ e ∈ Finset.univ.erase eStar,
      W e * binaryKL (P e) (logisticSigmoid (d0 (cycleGraph m hm) (β • r) e)) = 0 := htrain
  linarith

/-! ### Concrete Rock-Paper-Scissors (`m = 3`, `P ≡ 2/3`) Condorcet Witness -/

/-- Rock-Paper-Scissors symmetric Condorcet preference probabilities `P ≡ 2 / 3` on `C_3`
(odds `2 : 1` on each cyclic edge `0 → 1 → 2 → 0`). -/
def rpsPrefs : Fin 3 → ℝ :=
  fun _ => (2 : ℝ) / 3

/-- Canonical forward 3-cycle walk `0 → 1 → 2 → 0` on `cycleGraph 3`. -/
def rpsCycle : List (Fin 3 × Bool) :=
  [(0, true), (1, true), (2, true)]

theorem rpsCycle_isWalk : IsWalk (cycleGraph 3 (by norm_num)) 0 0 rpsCycle := by
  refine ⟨rfl, rfl, rfl, rfl⟩

/-- Exact odds product on the Rock-Paper-Scissors 3-cycle: `∏ odds = 2³ = 8 ≠ 1`. -/
theorem rps_odds_product_eq_eight : walkOddsProd rpsPrefs rpsCycle = 8 := by
  unfold walkOddsProd rpsCycle stepOdds rpsPrefs
  norm_num

/-- Exact preference log-odds holonomy on the Rock-Paper-Scissors 3-cycle: `H = 3 log 2`. -/
theorem rps_holonomy_eq_three_log_two :
    walkSum (prefLogOdds rpsPrefs) rpsCycle = 3 * Real.log 2 := by
  have hP0 : ∀ e : Fin 3, 0 < rpsPrefs e := fun _ => by unfold rpsPrefs; norm_num
  have hP1 : ∀ e : Fin 3, rpsPrefs e < 1 := fun _ => by unfold rpsPrefs; norm_num
  rw [walkSum_prefLogOdds_eq_log_walkOddsProd hP0 hP1 rpsCycle, rps_odds_product_eq_eight,
    show (8 : ℝ) = (2 : ℝ) ^ (3 : ℕ) by norm_num, Real.log_pow]
  norm_num

/-- **Exact Rational Uniform Pinsker Floor on Rock-Paper-Scissors (`8 / 225`):**
for EVERY scalar reward `r : Fin 3 → ℝ` and EVERY inverse temperature `β ∈ ℝ`, population DPO
binary cross-entropy excess risk on the unit-weighted RPS 3-cycle is at least `8 / 225 > 0`. -/
theorem rps_uniform_pinsker_floor_exact (β : ℝ) (r : Fin 3 → ℝ) :
    (8 : ℝ) / 225 ≤
      dpoExcessRisk (cycleGraph 3 (by norm_num)) (fun _ => 1) rpsPrefs β r := by
  have hP0 : ∀ e : Fin 3, 0 < rpsPrefs e := fun _ => by unfold rpsPrefs; norm_num
  have hP1 : ∀ e : Fin 3, rpsPrefs e < 1 := fun _ => by unfold rpsPrefs; norm_num
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hH_ne : walkSum (prefLogOdds rpsPrefs) rpsCycle ≠ 0 := by
    rw [rps_holonomy_eq_three_log_two]; linarith
  have hne : rpsCycle ≠ [] := by decide
  have hfloor := condorcet_uniform_pinsker_excess_risk_floor (cycleGraph 3 (by norm_num))
    (fun _ => zero_lt_one) hP0 hP1 rpsCycle_isWalk hne hH_ne β r
  have hval : condorcetPinskerFloor (fun _ => 1) rpsPrefs rpsCycle hne = (8 : ℝ) / 225 := by
    have hδ : |walkSum (prefLogOdds rpsPrefs) rpsCycle| / (rpsCycle.length : ℝ) = Real.log 2 := by
      rw [rps_holonomy_eq_three_log_two, abs_of_pos (by linarith : 0 < 3 * Real.log 2)]
      simp only [rpsCycle, List.length_cons, List.length_nil]
      norm_num
    have hgap : ∀ e : Fin 3, sigmoidProbGap (rpsPrefs e) (Real.log 2) = (2 : ℝ) / 15 := fun _ => by
      unfold sigmoidProbGap rpsPrefs logisticSigmoid
      rw [show (2 : ℝ) / 3 / (1 - 2 / 3) = 2 by norm_num]
      have hplus : (1 + Real.exp (-(Real.log 2 + Real.log 2)))⁻¹ = (4 : ℝ) / 5 := by
        rw [show -(Real.log 2 + Real.log 2) = Real.log ((1 : ℝ) / 4) by
          rw [show (1 : ℝ) / 4 = ((2 : ℝ) ^ (2 : ℕ))⁻¹ by norm_num, Real.log_inv, Real.log_pow]
          push_cast; ring, Real.exp_log (by norm_num)]
        norm_num
      have hminus : (1 + Real.exp (-(Real.log 2 - Real.log 2)))⁻¹ = (1 : ℝ) / 2 := by
        simp [sub_self]; norm_num
      rw [hplus, hminus]
      norm_num
    unfold condorcetPinskerFloor
    rw [hδ]
    apply le_antisymm
    · have h0 : (0 : Fin 3) ∈ (rpsCycle.map Prod.fst).toFinset := by
        simp [rpsCycle]
      have hle := Finset.inf'_le (f := fun e : Fin 3 => 2 * (1 : ℝ) * (sigmoidProbGap (rpsPrefs e) (Real.log 2)) ^ 2) h0
      rw [hgap 0] at hle
      linarith
    · rw [Finset.le_inf'_iff]
      intro e _
      rw [hgap e]
      norm_num
  linarith

/-- Held-out pair training on RPS achieves exact `0` excess KL risk on the 2 observed pairs. -/
theorem rps_heldOut_train_risk_zero {β : ℝ} (hβ : β ≠ 0) (eStar : Fin 3) :
    dpoSubsetExcessRisk (cycleGraph 3 (by norm_num)) (fun _ => 1) rpsPrefs
      (Finset.univ.erase eStar) β (heldOutFalseEqReward (by norm_num) rpsPrefs eStar β) = 0 :=
  heldOut_false_eq_train_excess_risk_zero (by norm_num) (fun _ => 1)
    (fun _ => by unfold rpsPrefs; norm_num) (fun _ => by unfold rpsPrefs; norm_num) eStar hβ

/-- **Condorcet Reversal on the Held-Out RPS Pair (`2 / 3` → `1 / 5`):**
training DPO to `0` excess KL risk on 2 pairs of Rock-Paper-Scissors forces the predicted
preference probability on the held-out pair `eStar` to invert from `2 / 3` (`66.7%`) down to
exact `1 / 5` (`20.0%`)! -/
theorem rps_heldOut_predicted_prob_reversal {β : ℝ} (hβ : β ≠ 0) (eStar : Fin 3) :
    logisticSigmoid (d0 (cycleGraph 3 (by norm_num))
      (β • heldOutFalseEqReward (by norm_num) rpsPrefs eStar β) eStar) = (1 : ℝ) / 5 := by
  have hfull := heldOut_false_eq_concentrates_full_holonomy (by norm_num) rpsPrefs eStar hβ
  have hlog : ∀ e : Fin 3, prefLogOdds rpsPrefs e = Real.log 2 := fun _ => by
    unfold prefLogOdds rpsPrefs
    norm_num
  have hsum : ∑ e : Fin 3, prefLogOdds rpsPrefs e = 3 * Real.log 2 := by
    simp [hlog]
  have hd0 : d0 (cycleGraph 3 (by norm_num))
      (β • heldOutFalseEqReward (by norm_num) rpsPrefs eStar β) eStar = -(2 * Real.log 2) := by
    rw [hlog eStar, hsum] at hfull
    linarith
  rw [hd0]
  unfold logisticSigmoid
  rw [show - -(2 * Real.log 2) = Real.log 4 by
    rw [show (4 : ℝ) = (2 : ℝ) ^ (2 : ℕ) by norm_num, Real.log_pow]; push_cast; ring,
    Real.exp_log (by norm_num)]
  norm_num

/-- Exact `3×` all-pair `L²` logit energy blowup on the held-out RPS 3-cycle:
`9 (log 2)² = 3 * (3 (log 2)²)`. -/
theorem rps_heldOut_all_pair_l2_three_times {β : ℝ} (hβ : β ≠ 0) (eStar : Fin 3) :
    dpoLogOddsMSE (cycleGraph 3 (by norm_num)) (fun _ => 1) rpsPrefs β
      (heldOutFalseEqReward (by norm_num) rpsPrefs eStar β) =
      3 * (3 * (Real.log 2) ^ 2) := by
  have htr := rps_heldOut_train_risk_zero hβ eStar
  have hm := heldOut_zero_train_risk_m_times_l2_concentration (by norm_num)
    (fun _ => by unfold rpsPrefs; norm_num) (fun _ => by unfold rpsPrefs; norm_num) eStar htr
  have hlog : ∀ e : Fin 3, prefLogOdds rpsPrefs e = Real.log 2 := fun _ => by
    unfold prefLogOdds rpsPrefs; norm_num
  have hsum : ∑ e : Fin 3, prefLogOdds rpsPrefs e = 3 * Real.log 2 := by
    simp [hlog]
  rw [hm, hsum]
  norm_num
  ring

/-- **Held-Out RPS Excess KL Risk Exceeds `98 / 225` (`> 12×` the Uniform Floor `8 / 225`):** -/
theorem rps_heldOut_excess_risk_ge_98_over_225 {β : ℝ} (hβ : β ≠ 0) (eStar : Fin 3) :
    (98 : ℝ) / 225 ≤
      dpoExcessRisk (cycleGraph 3 (by norm_num)) (fun _ => 1) rpsPrefs β
        (heldOutFalseEqReward (by norm_num) rpsPrefs eStar β) := by
  have hP0 : ∀ e : Fin 3, 0 < rpsPrefs e := fun _ => by unfold rpsPrefs; norm_num
  have hP1 : ∀ e : Fin 3, rpsPrefs e < 1 := fun _ => by unfold rpsPrefs; norm_num
  have htr := rps_heldOut_train_risk_zero hβ eStar
  have hrev := rps_heldOut_predicted_prob_reversal hβ eStar
  rw [dpoExcessRisk_eq_weighted_binaryKL (cycleGraph 3 (by norm_num)) (fun _ => 1) hP0 hP1]
  have hsplit := Finset.add_sum_erase Finset.univ
    (fun e : Fin 3 => (1 : ℝ) * binaryKL (rpsPrefs e)
      (logisticSigmoid (d0 (cycleGraph 3 (by norm_num))
        (β • heldOutFalseEqReward (by norm_num) rpsPrefs eStar β) e)))
    (Finset.mem_univ eStar)
  rw [← hsplit]
  have herase : ∑ e ∈ Finset.univ.erase eStar, (1 : ℝ) * binaryKL (rpsPrefs e)
      (logisticSigmoid (d0 (cycleGraph 3 (by norm_num))
        (β • heldOutFalseEqReward (by norm_num) rpsPrefs eStar β) e)) = 0 := htr
  rw [herase, add_zero, one_mul, hrev]
  have hpin := binary_kl_ge_two_sq (hP0 eStar).le (hP1 eStar).le (by norm_num : (0 : ℝ) < 1 / 5)
    (by norm_num : (1 : ℝ) / 5 < 1)
  unfold binaryKL rpsPrefs at hpin ⊢
  linarith

/-! ### Directed-Cycle Zero-Sum Sign Obstruction & Sharper `1 / 18` RPS Specialization -/

/-- **Directed-Cycle Coboundary Sum Zero:**
Around the directed `m`-cycle `cycleGraph m hm`, every scalar coboundary `d0 φ` sums to `0`. -/
theorem directed_cycle_coboundary_sum_zero {m : ℕ} (hm : 0 < m) (φ : Fin m → ℝ) :
    ∑ e : Fin m, d0 (cycleGraph m hm) φ e = 0 := by
  unfold d0 cycleGraph
  simp only [id_eq]
  rw [Finset.sum_sub_distrib]
  have hbij : Function.Bijective (cycNext hm) :=
    Finite.injective_iff_bijective.mp (cycNext_injective hm)
  have hshift : ∑ e : Fin m, φ (cycNext hm e) = ∑ e : Fin m, φ e :=
    Fintype.sum_equiv (Equiv.ofBijective (cycNext hm) hbij) _ _ (fun _ => rfl)
  rw [hshift, sub_self]

/-- **Directed-Cycle Nonpositive Coboundary Edge Existence:**
Because `∑ e, d0 (cycleGraph m hm) φ e = 0` on `m > 0` edges, at least one edge `eStar` has
`d0 φ eStar ≤ 0` (preventing all cyclic preferences `P e > 1/2` from matching in sign). -/
theorem directed_cycle_exists_nonpos_coboundary_edge {m : ℕ} (hm : 0 < m) (φ : Fin m → ℝ) :
    ∃ eStar : Fin m, d0 (cycleGraph m hm) φ eStar ≤ 0 := by
  by_contra hall
  push Not at hall
  have hpos : 0 < ∑ e : Fin m, d0 (cycleGraph m hm) φ e :=
    Finset.sum_pos (fun e _ => hall e) ⟨⟨0, hm⟩, Finset.mem_univ _⟩
  linarith [directed_cycle_coboundary_sum_zero hm φ]

/-- **Directed-Cycle Nonpositive-Edge One-Sided Pinsker Excess-Risk Floor:**
On `cycleGraph m hm` with nonnegative weights `W ≥ 0` and all majority preferences `1/2 ≤ P e < 1`,
every `(β, r)` encounters an edge `eStar` with `d0 (β • r) eStar ≤ 0`, hence
`σ(d0 (β • r) eStar) ≤ 1/2 ≤ P eStar`, yielding `2 W_{e*} (P e* - 1/2)² ≤ dpoExcessRisk`. -/
theorem directed_cycle_nonpos_edge_pinsker_floor {m : ℕ} (hm : 0 < m) {W P : Fin m → ℝ}
    (hW : ∀ e : Fin m, 0 ≤ W e) (hP_half : ∀ e : Fin m, (1 : ℝ) / 2 ≤ P e)
    (hP1 : ∀ e : Fin m, P e < 1) (β : ℝ) (r : Fin m → ℝ) :
    ∃ eStar : Fin m,
      d0 (cycleGraph m hm) (β • r) eStar ≤ 0 ∧
      2 * W eStar * (P eStar - 1 / 2) ^ 2 ≤ dpoExcessRisk (cycleGraph m hm) W P β r := by
  have hP0 : ∀ e : Fin m, 0 < P e := fun e => by linarith [hP_half e]
  obtain ⟨eStar, hle0⟩ := directed_cycle_exists_nonpos_coboundary_edge hm (β • r)
  have hsig_le : logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar) ≤ (1 : ℝ) / 2 := by
    have h0 : logisticSigmoid 0 = (1 : ℝ) / 2 := by unfold logisticSigmoid; norm_num
    rw [← h0]
    exact logisticSigmoid_strictMono.monotone hle0
  have hdiff_le : P eStar - 1 / 2 ≤ P eStar - logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar) := by
    linarith
  have hsq : (P eStar - 1 / 2) ^ 2 ≤
      (P eStar - logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar)) ^ 2 :=
    pow_le_pow_left₀ (by linarith [hP_half eStar]) hdiff_le 2
  have hpin := binary_kl_ge_two_sq (hP0 eStar).le (hP1 eStar).le
    (logisticSigmoid_pos (d0 (cycleGraph m hm) (β • r) eStar))
    (logisticSigmoid_lt_one (d0 (cycleGraph m hm) (β • r) eStar))
  have hsingle : 2 * W eStar * (P eStar - 1 / 2) ^ 2 ≤
      W eStar * binaryKL (P eStar) (logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar)) := by
    unfold binaryKL
    have h1 : 2 * (P eStar - 1 / 2) ^ 2 ≤
        P eStar * Real.log (P eStar / logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar)) +
          (1 - P eStar) *
            Real.log ((1 - P eStar) / (1 - logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar))) := by
      linarith
    have h2 := mul_le_mul_of_nonneg_left h1 (hW eStar)
    linarith
  have hterm_nn : ∀ e' : Fin m,
      0 ≤ W e' * binaryKL (P e') (logisticSigmoid (d0 (cycleGraph m hm) (β • r) e')) := fun e' => by
    refine mul_nonneg (hW e') ?_
    have hp' := binary_kl_ge_two_sq (hP0 e').le (hP1 e').le
      (logisticSigmoid_pos (d0 (cycleGraph m hm) (β • r) e'))
      (logisticSigmoid_lt_one (d0 (cycleGraph m hm) (β • r) e'))
    unfold binaryKL
    nlinarith [sq_nonneg (P e' - logisticSigmoid (d0 (cycleGraph m hm) (β • r) e'))]
  have hle_sum : W eStar * binaryKL (P eStar) (logisticSigmoid (d0 (cycleGraph m hm) (β • r) eStar)) ≤
      dpoExcessRisk (cycleGraph m hm) W P β r := by
    rw [dpoExcessRisk_eq_weighted_binaryKL (cycleGraph m hm) W hP0 hP1 β r]
    exact Finset.single_le_sum (fun e' _ => hterm_nn e') (Finset.mem_univ eStar)
  exact ⟨eStar, hle0, hsingle.trans hle_sum⟩

/-- **Sharper Exact Rational Uniform Pinsker Floor on Rock-Paper-Scissors (`1 / 18 > 8 / 225`):**
Because `d0 (β • r)` sums to `0` around `cycleGraph 3`, at least one edge has predicted probability
`≤ 1 / 2`, yielding the exact one-sided Pinsker lower bound `2 * (2 / 3 - 1 / 2)² = 1 / 18` for
ALL `(β, r)`. -/
theorem rps_directed_cycle_pinsker_floor_one_eighteenth (β : ℝ) (r : Fin 3 → ℝ) :
    (1 : ℝ) / 18 ≤
      dpoExcessRisk (cycleGraph 3 (by norm_num)) (fun _ => 1) rpsPrefs β r := by
  obtain ⟨eStar, _, hle⟩ := directed_cycle_nonpos_edge_pinsker_floor (by norm_num : 0 < 3)
    (W := fun _ => (1 : ℝ)) (P := rpsPrefs)
    (fun _ => by norm_num)
    (fun _ => by unfold rpsPrefs; norm_num)
    (fun _ => by unfold rpsPrefs; norm_num) β r
  have hconst : (1 : ℝ) / 18 = 2 * (1 : ℝ) * (rpsPrefs eStar - 1 / 2) ^ 2 := by
    unfold rpsPrefs
    norm_num
  linarith

end HeldOutFalseEquilibrium

end

end SequenceOptim.Training.KLSoftmaxDuality
