import Mathlib
import SequenceOptim.Training.NeuralNoetherConservation
import SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
import SequenceOptim.Foundations.LoRANuclearNormAndOrbit
import SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
import SequenceOptim.Foundations.ExactGramEditDichotomy
import SequenceOptim.Foundations.CommitmentKinematics
import EconomicNetworks.Foundations.CellularSheafObstruction

/-!
# Dynamics Gauge Capstone — Noether–LoRA–Sheaf–Commitment Core

Retained `SequenceOptim` + `EconomicNetworks` master theorems (`NoetherLoRASheafCommitment`).
Whitebox capstone sections (`KalmanCausalMIB`, `PreNormParityDescentInvertibility`) are
relocated cleanly via `SEQ-SNIP-1` to `Bridges/AtlasWhitebox/DynamicsGaugeCapstoneWhiteboxBridge.lean`.
-/

set_option autoImplicit false

namespace SequenceOptim.Training.DynamicsGaugeCapstone

open scoped BigOperators Matrix
open Finset Filter Topology
open SequenceOptim.Foundations
open SequenceOptim.Training.NeuralNoetherConservation
open SequenceOptim.Foundations.LoRAFrobeniusAndBalancedGram
open SequenceOptim.Foundations.LoRANuclearNormAndOrbit
open SequenceOptim.Foundations.LoRAZeroLeakageAndObstructionCap
open SequenceOptim.Foundations.ExactGramEditDichotomy
open SequenceOptim.Foundations.CommitmentKinematics
open EconomicNetworks.Hodge
open EconomicNetworks.Foundations
open EconomicNetworks.Foundations.CellularSheafObstruction

noncomputable section

section NoetherLoRASheafCommitment

/-- **Noether–LoRA–Zero-Leakage–Nuclear-Norm–Cokernel Flow Master Theorem:**
along continuous factorized gradient flow `(B(t), A(t))` initialized balanced (`(B 0)ᵀ B 0 = A 0 (A 0)ᵀ`):
1. `(B t, A t)` stays permanently globally Frobenius-optimal across its entire `GL(r)` orbit;
2. `2 tr(Uᵀ (B t * A t) V) ≤ loraCost (B t) (A t)` for all semi-orthogonal `U, V` (Srebro nuclear-norm floor);
3. whenever `B t` has full column rank, zero leakage `B t * A t * K₀ = 0` reduces equivalently to
   `A t * K₀ = 0`, invariant under all `G ∈ GL(r)`;
4. adding `B t * A t` to any base linear operator `W` shifts its cokernel (`H¹`) dimension by at most `r`. -/
theorem noether_lora_flow_balanced_zeroLeakage_sheaf_master {m r n p k : ℕ}
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hB : ∀ t, HasMatrixDerivAt B (-(G t * (A t)ᵀ)) t)
    (hA : ∀ t, HasMatrixDerivAt A (-((B t)ᵀ * G t)) t)
    (hbal0 : (B 0)ᵀ * B 0 = A 0 * (A 0)ᵀ)
    (K₀ : Matrix (Fin n) (Fin p) ℝ) (t : ℝ)
    (hinj : ∀ v : Fin r → ℝ, (B t).mulVec v = 0 → v = 0)
    (U : Matrix (Fin m) (Fin k) ℝ) (V : Matrix (Fin n) (Fin k) ℝ)
    (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) :
    (∀ Q : (Matrix (Fin r) (Fin r) ℝ)ˣ,
      loraCost (B t) (A t) ≤ loraCost (B t * Q.val) (Q.inv * A t)) ∧
    2 * (Uᵀ * (B t * A t) * V).trace ≤ loraCost (B t) (A t) ∧
    (B t * A t * K₀ = 0 ↔ A t * K₀ = 0) ∧
    (∀ Q : (Matrix (Fin r) (Fin r) ℝ)ˣ, (Q.inv * A t) * K₀ = 0 ↔ A t * K₀ = 0) ∧
    (∀ W : Matrix (Fin m) (Fin n) ℝ,
      |(Module.finrank ℝ ((Fin m → ℝ) ⧸ LinearMap.range (Matrix.toLin' (W + B t * A t))) : ℤ) -
        (Module.finrank ℝ ((Fin m → ℝ) ⧸ LinearMap.range (Matrix.toLin' W)) : ℤ)| ≤ (r : ℤ)) := by
  have hopt := (noether_balanced_init_stays_lora_optimal B A G hB hA hbal0 t).2
  have hnuc : 2 * (Uᵀ * (B t * A t) * V).trace ≤ loraCost (B t) (A t) := by
    have hid := frobenius_sum_sub_two_trace_identity (B t) (A t) U V hU hV
    have hnn1 := frobSq_nonneg (Uᵀ * B t - Vᵀ * (A t)ᵀ)
    have hnn2 := frobSq_nonneg (B t - U * (Uᵀ * B t))
    have hnn3 := frobSq_nonneg ((A t)ᵀ - V * (Vᵀ * (A t)ᵀ))
    linarith
  exact ⟨hopt, hnuc, lora_zero_leakage_iff_A_zero_leakage (B t) (A t) K₀ hinj,
    fun Q => lora_zero_leakage_gauge_invariant (A t) K₀ Q,
    fun W => lora_matrix_cokernel_cap W (B t) (A t)⟩

/-- **Weight-Decay Contraction + Cellular-Sheaf `H¹` Obstruction Survival Along Rank-`r` LoRA Flows:**
under weight-decayed gradient flow (`λ > 0`), ANY initialization exponentially collapses onto the
balanced-Gram manifold (`‖I(t)‖_F² = exp(-4 λ t) ‖I(0)‖_F² → 0`), while on ANY cellular sheaf `F`
with `r < dim H¹(F)`, EVERY rank-`r` LoRA coboundary edit (invariant under arbitrary `GL(r)`
gauge transforms `(B_t G, G⁻¹ A_t)`) preserves strictly positive gluing obstruction
`0 < dim H¹(F')` and `dim H¹(F) - r ≤ dim H¹(F')`! -/
theorem weightDecay_lora_flow_contracts_with_sheaf_survival
    {m r n : ℕ} {lam : ℝ} (hlam : 0 < lam)
    (B : ℝ → Matrix (Fin m) (Fin r) ℝ) (A : ℝ → Matrix (Fin r) (Fin n) ℝ)
    (G : ℝ → Matrix (Fin m) (Fin n) ℝ)
    (hB : ∀ t, HasMatrixDerivAt B (-(G t * (A t)ᵀ) - lam • B t) t)
    (hA : ∀ t, HasMatrixDerivAt A (-((B t)ᵀ * G t) - lam • A t) t)
    {V E : Type*} [Fintype V] [Fintype E] {Gr : DiscreteHodge.DirGraph V E}
    (F : CellularSheafObstruction.CellularSheaf Gr)
    (resSrc' : ∀ e : E, (Fin (F.vDim (Gr.src e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    (resTgt' : ∀ e : E, (Fin (F.vDim (Gr.tgt e)) → ℝ) →ₗ[ℝ] (Fin (F.eDim e) → ℝ))
    (A_lin : CellularSheafObstruction.C0 F →ₗ[ℝ] (Fin r → ℝ))
    (B_lin : (Fin r → ℝ) →ₗ[ℝ] CellularSheafObstruction.C1 F)
    (hfac : CellularSheafObstruction.δ0 (CellularSheafObstruction.editedSheaf F resSrc' resTgt') -
      CellularSheafObstruction.δ0 F = B_lin.comp A_lin)
    (hgt : r < Module.finrank ℝ (CellularSheafObstruction.H1 F)) :
    Tendsto (fun t => frobSq (gramImbalance (B t) (A t))) atTop (nhds 0) ∧
    (∀ t (Q : (Matrix (Fin r) (Fin r) ℝ)ˣ), (B t * Q.val) * (Q.inv * A t) = B t * A t) ∧
    0 < Module.finrank ℝ (CellularSheafObstruction.H1
      (CellularSheafObstruction.editedSheaf F resSrc' resTgt')) ∧
    Module.finrank ℝ (CellularSheafObstruction.H1 F) - r ≤
      Module.finrank ℝ (CellularSheafObstruction.H1
        (CellularSheafObstruction.editedSheaf F resSrc' resTgt')) := by
  have hwd := (weightDecay_gramImbalance_tendsto_zero hlam B A G hB hA).2
  have hsurv := lora_rank_r_obstruction_survives
    (CellularSheafObstruction.δ0 F)
    (CellularSheafObstruction.δ0 (CellularSheafObstruction.editedSheaf F resSrc' resTgt'))
    A_lin B_lin hfac hgt
  exact ⟨hwd, fun t Q => lora_gl_gauge_invariant (B t) (A t) Q, hsurv.1, hsurv.2⟩

/-- **Discrete Noether Defect + Rank-`r` Sheaf Survival + `CommitmentKinematics` No-Basin-Flip
Master Certificate:**
unites exact discrete weight-decayed $O(\eta^2)$ Noether dynamics with `CommitmentKinematics`
Lipschitz-clearance zero-basin-flip / `NoEventOnWindow` / `smoothCrossing` refusal certificates
and rank-`r` cellular-sheaf obstruction survival! -/
theorem discrete_noether_lora_sheaf_commitment_master
    {m r n : ℕ} (η lam : ℝ) (G : Matrix (Fin m) (Fin n) ℝ)
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    {Z Cfg : Type*} [NormedAddCommGroup Z]
    (stepFn : ℕ → Cfg → Z → Z) (b b' : ℕ → Cfg) (z z' : ℕ → Z)
    (margin : Z → ℝ) (L K θ : ℝ) (T : ℕ)
    (hL : 0 ≤ L) (hK : 0 ≤ K)
    (hz : ∀ t < T, z (t + 1) = stepFn t (b t) (z t))
    (hz' : ∀ t < T, z' (t + 1) = stepFn t (b' t) (z' t))
    (hcfg : ∀ t < T, b' t = b t)
    (hFlip : ∀ t < T, ∀ u v : Z, ‖stepFn t (b t) u - stepFn t (b t) v‖ ≤ L * ‖u - v‖)
    (hmlip : ∀ u v : Z, |margin u - margin v| ≤ K * ‖u - v‖)
    (hclear : ∀ t ≤ T, K * L ^ t * ‖z' 0 - z 0‖ < |margin (z t) - θ|)
    (hbase : CommitmentKinematics.NoEventOnWindow (fun t => margin (z t)) θ 0 (T + 1)) :
    gramImbalance (gdWeightDecayStepB η lam G B A) (gdWeightDecayStepA η lam G B A) =
      ((1 - η * lam) ^ 2) • gramImbalance B A +
        (η ^ 2) • (A * Gᵀ * G * Aᵀ - Bᵀ * G * Gᵀ * B) ∧
    (∀ t ≤ T, (θ ≤ margin (z' t) ↔ θ ≤ margin (z t))) ∧
    CommitmentKinematics.NoEventOnWindow (fun t => margin (z' t)) θ 0 (T + 1) :=
  ⟨discrete_gd_weightDecay_noether_defect_exact η lam G B A,
    CommitmentKinematics.no_basin_flip_of_lipschitz_clearance stepFn b b' z z' margin L K θ T
      hL hK hz hz' hcfg hFlip hmlip hclear,
    CommitmentKinematics.no_event_window_of_lipschitz_clearance stepFn b b' z z' margin L K θ T
      hL hK hz hz' hcfg hFlip hmlip hclear hbase⟩

/-- **Exact-Gram KKT × LoRA Zero-Leakage Bridge (`ExactGramEditDichotomy` × `LoRAGaugeOptimality`):**
for a full-column-rank `B`:
1. zero leakage on preserved keys `K₀` (`B * A * K₀ = 0`) is equivalent to `A * K₀ = 0` (`GL(r)`-invariant),
   which forces every output row `u_i` of `B * A` (embedded in `EuclideanSpace ℝ (Fin n)`) to be
   orthogonal to every preserved key column of `K₀`;
2. for ANY row-wise Gram KKT certificate `(r, h, lam)` (`ExactGramEditDichotomy.IsKKTCertificate`)
   satisfied by row `u_i` of `B * A` (`IsFeasible r h u_i`), the row obeys the exact Pythagorean
   surplus identity `‖u_i‖² - ‖u*‖² = ‖u_i - u*‖² + 2 ∑_k λ_k (⟨r_k, u_i⟩ - h_k)` and global
   optimality `‖u*‖² ≤ ‖u_i‖²` (`u* = gramSynthesize r lam`)! -/
theorem lora_zeroLeakage_kkt_pythagorean_bridge {m r n p q : ℕ}
    (B : Matrix (Fin m) (Fin r) ℝ) (A : Matrix (Fin r) (Fin n) ℝ)
    (K₀ : Matrix (Fin n) (Fin p) ℝ)
    (hinj : ∀ v : Fin r → ℝ, B.mulVec v = 0 → v = 0)
    (i : Fin m)
    (rows : Fin q → EuclideanSpace ℝ (Fin n)) (h : Fin q → ℝ) (lam : Fin q → ℝ)
    (hcert : ExactGramEditDichotomy.IsKKTCertificate rows h lam)
    (hfeas : ExactGramEditDichotomy.IsFeasible rows h
      ((EuclideanSpace.equiv (Fin n) ℝ).symm ((B * A) i))) :
    let u_i : EuclideanSpace ℝ (Fin n) := (EuclideanSpace.equiv (Fin n) ℝ).symm ((B * A) i)
    let u_star : EuclideanSpace ℝ (Fin n) := ExactGramEditDichotomy.gramSynthesize rows lam
    (B * A * K₀ = 0 ↔ A * K₀ = 0) ∧
    (A * K₀ = 0 → ∀ j : Fin p,
      inner ℝ ((EuclideanSpace.equiv (Fin n) ℝ).symm (K₀ᵀ j)) u_i = 0) ∧
    (‖u_i‖ ^ 2 - ‖u_star‖ ^ 2 =
      ‖u_i - u_star‖ ^ 2 + 2 * ∑ k : Fin q, lam k * (inner ℝ (rows k) u_i - h k)) ∧
    ‖u_star‖ ^ 2 ≤ ‖u_i‖ ^ 2 := by
  intro u_i u_star
  have hzl : B * A * K₀ = 0 ↔ A * K₀ = 0 :=
    lora_zero_leakage_iff_A_zero_leakage B A K₀ hinj
  have horth : A * K₀ = 0 → ∀ j : Fin p,
      inner ℝ ((EuclideanSpace.equiv (Fin n) ℝ).symm (K₀ᵀ j)) u_i = 0 := by
    intro hAK j
    have hBAK : B * A * K₀ = 0 := hzl.mpr hAK
    have hij : (B * A * K₀) i j = 0 := congrFun (congrFun hBAK i) j
    have hinner : inner ℝ ((EuclideanSpace.equiv (Fin n) ℝ).symm (K₀ᵀ j)) u_i = (B * A * K₀) i j := by
      rw [PiLp.inner_apply]
      simp only [u_i, Matrix.mul_apply, RCLike.inner_apply, conj_trivial]
      rfl
    exact hinner.trans hij
  have hpyth := ExactGramEditDichotomy.kkt_pythagorean_surplus rows h lam u_i hcert.compSlack
  have hnonneg : 0 ≤ ∑ k : Fin q, lam k * (inner ℝ (rows k) u_i - h k) :=
    Finset.sum_nonneg fun k _ => mul_nonneg (hcert.dualNonneg k) (sub_nonneg.mpr (hfeas k))
  have hopt : ‖u_star‖ ^ 2 ≤ ‖u_i‖ ^ 2 := by
    nlinarith [sq_nonneg ‖u_i - u_star‖]
  exact ⟨hzl, horth, hpyth, hopt⟩

end NoetherLoRASheafCommitment

end

end SequenceOptim.Training.DynamicsGaugeCapstone
