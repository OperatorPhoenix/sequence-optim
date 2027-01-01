import SequenceOptim.Training.InfoNCEAlignmentUniformity.AlignmentUniformityAndJensen

/-!
# Simplex-ETF Global Minimizer `iff` for Asymmetric & Symmetric CLIP InfoNCE

Proves the universal InfoNCE lower bound `infoNCEETFFloor K β ≤ infoNCELoss β u v` for arbitrary
unit pairs `(u, v)` (`K ≥ 2`, `β > 0`), characterizes equality as `(∀ i, u i = v i) ∧ IsSimplexETF v`
for both asymmetric and symmetric CLIP InfoNCE, and certifies attainment via `canonicalSimplexETF`.
-/

namespace SequenceOptim.Training.InfoNCEAlignmentUniformity

set_option autoImplicit false

open scoped BigOperators
open Finset
open SequenceOptim.Foundations.NeuralCollapseGeometry

/-! ## Section 3: Simplex-ETF Global Minimizer `iff` for Asymmetric & Symmetric CLIP InfoNCE -/

section SimplexETFOptimality

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private noncomputable def offDiagAvg {K : ℕ} (u v : Fin K → E) (i : Fin K) : ℝ :=
  (∑ j ∈ Finset.univ.erase i, (inner ℝ (u i) (v j) - inner ℝ (u i) (v i))) / ((K : ℝ) - 1)

private theorem erase_univ_nonempty {K : ℕ} (hK : 2 ≤ K) (i : Fin K) :
    (Finset.univ.erase i : Finset (Fin K)).Nonempty :=
  Finset.card_pos.mp (by
    rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]; omega)

private theorem erase_univ_card_real {K : ℕ} (hK : 2 ≤ K) (i : Fin K) :
    ((Finset.univ.erase i : Finset (Fin K)).card : ℝ) = (K : ℝ) - 1 := by
  rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin,
    Nat.cast_sub (by omega), Nat.cast_one]

private theorem anchor_jensen_step {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β)
    (u v : Fin K → E) (i : Fin K) :
    Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * offDiagAvg u v i)) ≤ infoNCEAnchor β u v i ∧
      (Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * offDiagAvg u v i)) = infoNCEAnchor β u v i →
        ∀ j ∈ Finset.univ.erase i,
          inner ℝ (u i) (v j) - inner ℝ (u i) (v i) = offDiagAvg u v i) := by
  have hK1pos : (0 : ℝ) < (K : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
    linarith
  have hj := sum_exp_ge_card_mul_exp_avg (Finset.univ.erase i) (erase_univ_nonempty hK i) hβ
    (fun j => inner ℝ (u i) (v j) - inner ℝ (u i) (v i))
  rw [erase_univ_card_real hK i] at hj
  rw [infoNCEAnchor_eq_log_one_add (by omega)]
  have hpos_lhs : (0 : ℝ) < 1 + ((K : ℝ) - 1) * Real.exp (β * offDiagAvg u v i) := by positivity
  have hpos_rhs : 0 < 1 + ∑ j ∈ Finset.univ.erase i,
      Real.exp (β * (inner ℝ (u i) (v j) - inner ℝ (u i) (v i))) :=
    add_pos_of_pos_of_nonneg zero_lt_one (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
  unfold offDiagAvg at hpos_lhs ⊢
  refine ⟨Real.log_le_log hpos_lhs (by linarith [hj.1]), fun heq => ?_⟩
  have hinj := Real.log_injOn_pos hpos_lhs hpos_rhs heq
  exact hj.2.mp (by linarith)

private theorem anchor_tangent_step {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β) (t : ℝ) :
    let t₀ : ℝ := -((K : ℝ) / ((K : ℝ) - 1))
    let a : ℝ := ((K : ℝ) - 1) * Real.exp (β * t₀)
    let p : ℝ := a / (1 + a)
    infoNCEETFFloor K β + β * p * (t - t₀) ≤
      Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * t)) ∧
      (infoNCEETFFloor K β + β * p * (t - t₀) =
        Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * t)) ↔ t = t₀) := by
  have hK1pos : (0 : ℝ) < (K : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
    linarith
  intro t₀ a p
  have hfloor : Real.log (1 + ((K : ℝ) - 1) * Real.exp (β * t₀)) = infoNCEETFFloor K β := by
    unfold infoNCEETFFloor
    rw [show β * t₀ = -β * ((K : ℝ) / ((K : ℝ) - 1)) by dsimp only [t₀]; ring]
  simpa only [hfloor] using logOneAddExp_strict_tangent hK1pos hβ t₀ t

private theorem sum_offDiagAvg_ge_and_eq_iff {K : ℕ} (hK : 2 ≤ K) {u v : Fin K → E}
    (hu : IsUnitFamily u) (hv : IsUnitFamily v) :
    (K : ℝ) * -((K : ℝ) / ((K : ℝ) - 1)) ≤ ∑ i : Fin K, offDiagAvg u v i ∧
      (∑ i : Fin K, offDiagAvg u v i = (K : ℝ) * -((K : ℝ) / ((K : ℝ) - 1)) ↔
        (∀ i : Fin K, u i = v i) ∧ ∑ j : Fin K, v j = 0) := by
  have hK1pos : (0 : ℝ) < (K : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
    linarith
  have hgram := paired_gram_sum_ge_and_eq_iff hK hu hv
  have hsum_eq : ∑ i : Fin K, offDiagAvg u v i =
      (∑ i : Fin K, ∑ j ∈ Finset.univ.erase i, (inner ℝ (u i) (v j) - inner ℝ (u i) (v i))) /
        ((K : ℝ) - 1) := by
    unfold offDiagAvg; rw [← Finset.sum_div]
  have hrhs : (K : ℝ) * -((K : ℝ) / ((K : ℝ) - 1)) = -((K : ℝ) ^ 2) / ((K : ℝ) - 1) := by ring
  rw [hsum_eq, hrhs]
  refine ⟨div_le_div_of_nonneg_right hgram.1 hK1pos.le, ?_⟩
  rw [div_left_inj' hK1pos.ne', hgram.2]

/-- **Universal InfoNCE Global Lower Bound (`infonce_global_lower_bound`):**
For ANY two unit families `u, v : Fin K → E` (`K ≥ 2`, `β > 0`),
`infoNCEETFFloor K β ≤ infoNCELoss β u v`. -/
theorem infonce_global_lower_bound {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β)
    {u v : Fin K → E} (hu : IsUnitFamily u) (hv : IsUnitFamily v) :
    infoNCEETFFloor K β ≤ infoNCELoss β u v := by
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (by omega)
  have hK1pos : (0 : ℝ) < (K : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
    linarith
  set t₀ : ℝ := -((K : ℝ) / ((K : ℝ) - 1))
  set a : ℝ := ((K : ℝ) - 1) * Real.exp (β * t₀)
  set p : ℝ := a / (1 + a)
  have hp_pos : 0 < p := div_pos (mul_pos hK1pos (Real.exp_pos _)) (by positivity)
  have hsum_le : ∑ i : Fin K, (infoNCEETFFloor K β + β * p * (offDiagAvg u v i - t₀)) ≤
      ∑ i : Fin K, infoNCEAnchor β u v i :=
    Finset.sum_le_sum fun i _ =>
      le_trans (anchor_tangent_step hK hβ (offDiagAvg u v i)).1 (anchor_jensen_step hK hβ u v i).1
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul] at hsum_le
  have hnn : 0 ≤ β * p * ((∑ i : Fin K, offDiagAvg u v i) - (K : ℝ) * t₀) :=
    mul_nonneg (mul_nonneg hβ.le hp_pos.le)
      (sub_nonneg.mpr (sum_offDiagAvg_ge_and_eq_iff hK hu hv).1)
  unfold infoNCELoss
  calc infoNCEETFFloor K β = (1 / (K : ℝ)) * ((K : ℝ) * infoNCEETFFloor K β) := by
        field_simp [hKpos.ne']
    _ ≤ (1 / (K : ℝ)) * ∑ i : Fin K, infoNCEAnchor β u v i :=
        mul_le_mul_of_nonneg_left (by linarith) (by positivity)

/-- **MAIN THEOREM — Simplex-ETF Global Minimizer `iff` (`infonce_global_min_iff_aligned_simplexETF`):**
Over ALL pairs of unit families `u, v : Fin K → E` (`K ≥ 2`, `β > 0`), InfoNCE attains its
universal lower bound `log (1 + (K - 1) exp (-β K / (K - 1)))` **if and only if** the two views
are perfectly aligned (`∀ i, u i = v i`) AND form a Simplex Equiangular Tight Frame
(`NeuralCollapseGeometry.IsSimplexETF v`)! -/
theorem infonce_global_min_iff_aligned_simplexETF {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β)
    {u v : Fin K → E} (hu : IsUnitFamily u) (hv : IsUnitFamily v) :
    infoNCELoss β u v = infoNCEETFFloor K β ↔ (∀ i : Fin K, u i = v i) ∧ IsSimplexETF v := by
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (by omega)
  have hK1pos : (0 : ℝ) < (K : ℝ) - 1 := by
    have : (2 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
    linarith
  constructor
  · intro heq
    set t₀ : ℝ := -((K : ℝ) / ((K : ℝ) - 1))
    set a : ℝ := ((K : ℝ) - 1) * Real.exp (β * t₀)
    set p : ℝ := a / (1 + a)
    have hp_pos : 0 < p := div_pos (mul_pos hK1pos (Real.exp_pos _)) (by positivity)
    have hstep1 := fun i => anchor_jensen_step hK hβ u v i
    have hstep2 := fun i => anchor_tangent_step hK hβ (offDiagAvg u v i)
    have hsum_anchor : ∑ i : Fin K, infoNCEAnchor β u v i = (K : ℝ) * infoNCEETFFloor K β := by
      unfold infoNCELoss at heq; field_simp [hKpos.ne'] at heq; linarith
    have hsum_tan_eq : ∑ i : Fin K, (infoNCEETFFloor K β + β * p * (offDiagAvg u v i - t₀)) =
        (K : ℝ) * infoNCEETFFloor K β +
          β * p * ((∑ i : Fin K, offDiagAvg u v i) - (K : ℝ) * t₀) := by
      rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, ← Finset.mul_sum, Finset.sum_sub_distrib, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hsum_le : ∑ i : Fin K, (infoNCEETFFloor K β + β * p * (offDiagAvg u v i - t₀)) ≤
        ∑ i : Fin K, infoNCEAnchor β u v i :=
      Finset.sum_le_sum fun i _ => le_trans (hstep2 i).1 (hstep1 i).1
    have hdbar_eq : ∑ i : Fin K, offDiagAvg u v i = (K : ℝ) * t₀ := by
      have hsub_le := nonpos_of_mul_nonpos_right
        (show β * p * ((∑ i : Fin K, offDiagAvg u v i) - (K : ℝ) * t₀) ≤ 0 by linarith)
        (mul_pos hβ hp_pos)
      linarith [(sum_offDiagAvg_ge_and_eq_iff hK hu hv).1]
    have ⟨huv, _⟩ := (sum_offDiagAvg_ge_and_eq_iff hK hu hv).2.mp hdbar_eq
    have hall_eq := (Finset.sum_eq_sum_iff_of_le (fun i _ => le_trans (hstep2 i).1 (hstep1 i).1)).mp
      (by rw [hsum_tan_eq, hdbar_eq, sub_self, mul_zero, add_zero, hsum_anchor])
    refine ⟨huv, hv, fun i j hij => ?_⟩
    have hi_eq := hall_eq i (Finset.mem_univ i)
    have hdbar_i : offDiagAvg u v i = t₀ :=
      (hstep2 i).2.mp (le_antisymm (hstep2 i).1 (by linarith [(hstep1 i).1]))
    have hdiff_ij := (hstep1 i).2 (le_antisymm (hstep1 i).1 (by linarith [(hstep2 i).1]))
      j (Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩)
    rw [hdbar_i, huv i, real_inner_self_eq_norm_sq, hv i] at hdiff_ij
    unfold simplexCoherence; dsimp only [t₀] at hdiff_ij
    rw [show inner ℝ (v i) (v j) = 1 - (K : ℝ) / ((K : ℝ) - 1) by linarith]
    field_simp [hK1pos.ne']; ring
  · rintro ⟨huv, hetf⟩
    have hanchor : ∀ i : Fin K, infoNCEAnchor β u v i = infoNCEETFFloor K β := fun i => by
      rw [infoNCEAnchor_eq_log_one_add (by omega)]; unfold infoNCEETFFloor; congr 1
      have hterm : ∀ j ∈ Finset.univ.erase i,
          Real.exp (β * (inner ℝ (u i) (v j) - inner ℝ (u i) (v i))) =
            Real.exp (-β * ((K : ℝ) / ((K : ℝ) - 1))) := fun j hj => by
        rw [huv i, hetf.2 i j (Finset.mem_erase.mp hj).1.symm, real_inner_self_eq_norm_sq, hv i]
        unfold simplexCoherence; congr 1; field_simp [hK1pos.ne']; ring
      rw [Finset.sum_congr rfl hterm, Finset.sum_const, nsmul_eq_mul, erase_univ_card_real hK i]
    unfold infoNCELoss
    simp_rw [hanchor, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hKpos.ne']

/-- **Symmetric CLIP InfoNCE Global Minimizer `iff`:**
`symInfoNCELoss β u v ≥ infoNCEETFFloor K β`, with equality **if and only if**
`(∀ i, u i = v i) ∧ IsSimplexETF v`. -/
theorem symInfoNCELoss_global_min_iff_aligned_simplexETF {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β)
    {u v : Fin K → E} (hu : IsUnitFamily u) (hv : IsUnitFamily v) :
    infoNCEETFFloor K β ≤ symInfoNCELoss β u v ∧
      (symInfoNCELoss β u v = infoNCEETFFloor K β ↔ (∀ i : Fin K, u i = v i) ∧ IsSimplexETF v) := by
  have h1 := infonce_global_lower_bound hK hβ hu hv
  have h2 := infonce_global_lower_bound hK hβ hv hu
  unfold symInfoNCELoss
  refine ⟨by linarith, fun heq => ?_, ?_⟩
  · exact (infonce_global_min_iff_aligned_simplexETF hK hβ hu hv).mp (by linarith)
  · rintro ⟨huv, hetf⟩
    obtain rfl : u = v := funext huv
    have h1eq := (infonce_global_min_iff_aligned_simplexETF hK hβ hu hu).mpr ⟨fun _ => rfl, hetf⟩
    linarith

/-- **Non-Vacuous Attainment via `NeuralCollapseGeometry.canonicalSimplexETF`:**
For every `K ≥ 2` and `β > 0`, `canonicalSimplexETF K` attains `infoNCEETFFloor K β` identically. -/
theorem infonce_etf_attained {K : ℕ} (hK : 2 ≤ K) {β : ℝ} (hβ : 0 < β) :
    infoNCELoss β (canonicalSimplexETF K) (canonicalSimplexETF K) = infoNCEETFFloor K β := by
  have hetf := canonicalSimplexETF_isSimplexETF hK
  exact (infonce_global_min_iff_aligned_simplexETF hK hβ hetf.1 hetf.1).mpr ⟨fun _ => rfl, hetf⟩

end SimplexETFOptimality

end SequenceOptim.Training.InfoNCEAlignmentUniformity
