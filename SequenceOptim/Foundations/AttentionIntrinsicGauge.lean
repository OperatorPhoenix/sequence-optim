import Mathlib
import VerificationKernel.Kernel.Algebra.Interaction
import VerificationKernel.Kernel.Consumer.SoftmaxIdentity
import EconomicNetworks.Hodge.DiscreteHodge

/-!
# Attention Intrinsic Interaction, `GL(d_k)` Gauge, 4-Cycle Collapse & Sink Ray Invariance

Machine-checked, `0 sorry` formalization of the exact algebraic and geometric invariants of
softmax attention (Sui–Zhang–Tang `2608.28150`, Park–Nief–Choe–Veitch `2602.15293`, Wang & Wang
PMLR v282), bridged directly to `VerificationKernel.Kernel.Algebra.Interaction.four_corner_sub_additive`,
`VerificationKernel.Kernel.Consumer.SoftmaxIdentity` (`SoftmaxShare.singleton_real_key_mass`), and
`EconomicNetworks.Hodge.DiscreteHodge` (`squareCycle`, `square_additive_iff_exact_iff_zero_residue`,
`squareCochain_min_l2_lower`):

1. **Exact Row-Softmax Shift Equivalence:**
   - `rowSoftmax_eq_iff`: `rowSoftmax L = rowSoftmax L' ↔ ∃ r, ∀ i j, L' i j = L i j + r i`.
   - `rowSoftmax_eq_iff_rowCenter_eq`: `rowSoftmax L = rowSoftmax L' ↔ rowCenter L = rowCenter L'`.
2. **Doubly-Centered Intrinsic Interaction & `GL(d_k)` `QK` Gauge Invariance:**
   - `intrinsicInteraction_eq_centered_logits`: `P_Q (log A) P_K = P_Q L P_K` identically.
   - `intrinsicInteraction_shift_invariant`: strict invariance under arbitrary query row-shifts `r_i`
     AND arbitrary key/sink column-shifts `b_j`.
   - `qkLogits_gl_gauge_invariant`, `intrinsicInteraction_qk_gl_gauge_invariant`: exact invariance
     under `(M_Q, M_K) ↦ (M_Q G, M_K (G⁻¹)ᵀ)` for every `G * Ginv = 1` (`G ∈ GL(d_k, ℝ)`).
3. **2×2 Log-Attention 4-Cycle = `DiscreteHodge.squareCycle` = Rank-1 Collapse Equivalence:**
   - `log_rowSoftmax_fourCorner_eq`: `log A_{i₁ j₁} - log A_{i₁ j₂} - log A_{i₂ j₁} + log A_{i₂ j₂}
     = L_{i₁ j₁} - L_{i₁ j₂} - L_{i₂ j₁} + L_{i₂ j₂}` (via `four_corner_sub_additive`).
   - `log_rowSoftmax_squareCycle_eq`, `log_rowSoftmax_square_exact_iff`,
     `log_rowSoftmax_square_l2_lower`: direct bridge to `DiscreteHodge.squareCycle`, exactness,
     and the tight `L²` additive-approximation floor `(fourCorner L)² / 4`.
   - `rankOne_collapse_tfae`: complete 5-way equivalence between rank-1 attention collapse
     (`HasIdenticalRows (rowSoftmax L)`), logit additivity (`IsAdditive L`), vanishing of all 2×2
     log-attention 4-cycles, exactness of all 2×2 `DiscreteHodge.squareCochain`s, and vanishing
     of the intrinsic interaction (`intrinsicInteraction (rowSoftmax L) = 0`).
4. **Zero-Value Attention-Sink Radial Ray Preservation & Log-Ratio Invariance:**
   - `sink_mass_in_open_unit`, `sink_real_weight_scaled`: `A_{i,0} ∈ (0, 1)` and every real key
     weight scales uniformly by `(1 - A_{i,0}) ∈ (0, 1)`.
   - `sink_log_ratio_invariant`: real-key log-attention ratios `log (A_{ij} / A_{ik}) = ℓ_j - ℓ_k`
     are identically invariant to the sink logit `b₀`.
   - `sink_output_radial_scaling` & `sink_linear_readout_sign_iff`: appending a zero-value sink key
     scales the attention output strictly radially by `(1 - A_{i,0}) ∈ (0, 1)`, preserving exact
     ray direction and the sign of every homogeneous linear readout.
   - `sink_singleton_matches_kernel`: specialization to `K = Unit` matching
     `SoftmaxShare.singleton_real_key_mass`.

Extent: pure `NO DATA` / `law` (arbitrary finite nonempty query/key types `Q, K`, arbitrary real
vector spaces `E`, arbitrary logit matrices `L`; zero stored weights or empirical fixtures).
-/

namespace SequenceOptim.Foundations.AttentionIntrinsicGauge

open scoped BigOperators Matrix
open Finset
open EconomicNetworks.Hodge.DiscreteHodge

/-! ## 1. Row-Softmax, Centering & Intrinsic Interaction Definitions -/

section Definitions

variable {Q K : Type*}

/-- Row-wise softmax `A_{ij} = exp(L_{ij}) / ∑_k exp(L_{ik})`. -/
noncomputable def rowSoftmax [Fintype K] (L : Q → K → ℝ) (i : Q) (j : K) : ℝ :=
  Real.exp (L i j) / ∑ k : K, Real.exp (L i k)

/-- Row-centering operator `(M P_K)_{ij} = M_{ij} - (1/|K|) ∑_k M_{ik}`. -/
noncomputable def rowCenter [Fintype K] (M : Q → K → ℝ) (i : Q) (j : K) : ℝ :=
  M i j - (∑ k : K, M i k) / (Fintype.card K : ℝ)

/-- Column-centering operator `(P_Q M)_{ij} = M_{ij} - (1/|Q|) ∑_q M_{qj}`. -/
noncomputable def colCenter [Fintype Q] (M : Q → K → ℝ) (i : Q) (j : K) : ℝ :=
  M i j - (∑ q : Q, M q j) / (Fintype.card Q : ℝ)

/-- Double-centering operator `(P_Q M P_K)_{ij} = colCenter (rowCenter M) i j`. -/
noncomputable def doubleCenter [Fintype Q] [Fintype K] (M : Q → K → ℝ) (i : Q) (j : K) : ℝ :=
  colCenter (rowCenter M) i j

/-- Doubly-centered log-attention intrinsic interaction `C(A) = P_Q (log A) P_K` (`2608.28150`). -/
noncomputable def intrinsicInteraction [Fintype Q] [Fintype K] (A : Q → K → ℝ) : Q → K → ℝ :=
  doubleCenter (fun i j => Real.log (A i j))

/-- Alternating 2×2 four-corner interaction (discrete 4-cycle) of a matrix `M`. -/
def fourCorner (M : Q → K → ℝ) (i₁ i₂ : Q) (j₁ j₂ : K) : ℝ :=
  M i₁ j₁ - M i₁ j₂ - M i₂ j₁ + M i₂ j₂

/-- Restriction of `M` to the 2×2 sub-block indexed by `(i₁, i₂) × (j₁, j₂)`. -/
def subSquare (M : Q → K → ℝ) (i₁ i₂ : Q) (j₁ j₂ : K) : Fin 2 → Fin 2 → ℝ :=
  fun a b => M (if a = 0 then i₁ else i₂) (if b = 0 then j₁ else j₂)

/-- Additivity (separability) of a matrix: `M i j = r i + c j`. -/
def IsAdditive (M : Q → K → ℝ) : Prop :=
  ∃ (r : Q → ℝ) (c : K → ℝ), ∀ i j, M i j = r i + c j

/-- Rank-1 row-collapse of a row-stochastic matrix: every pair of query rows is identical. -/
def HasIdenticalRows (A : Q → K → ℝ) : Prop :=
  ∀ i₁ i₂ : Q, ∀ j : K, A i₁ j = A i₂ j

end Definitions

/-! ## 2. Exact Row-Softmax Shift Equivalence (`rowSoftmax_eq_iff`) -/

section RowSoftmax

variable {Q K : Type*} [Fintype K] [Nonempty K]

theorem rowSoftmax_denom_pos (L : Q → K → ℝ) (i : Q) :
    0 < ∑ k : K, Real.exp (L i k) :=
  Finset.sum_pos (fun k _ => Real.exp_pos (L i k)) Finset.univ_nonempty

theorem rowSoftmax_pos (L : Q → K → ℝ) (i : Q) (j : K) :
    0 < rowSoftmax L i j :=
  div_pos (Real.exp_pos (L i j)) (rowSoftmax_denom_pos L i)

theorem rowSoftmax_sum_one (L : Q → K → ℝ) (i : Q) :
    ∑ j : K, rowSoftmax L i j = 1 := by
  unfold rowSoftmax
  rw [← Finset.sum_div]
  exact div_self (rowSoftmax_denom_pos L i).ne'

theorem log_rowSoftmax (L : Q → K → ℝ) (i : Q) (j : K) :
    Real.log (rowSoftmax L i j) = L i j - Real.log (∑ k : K, Real.exp (L i k)) := by
  unfold rowSoftmax
  rw [Real.log_div (Real.exp_pos _).ne' (rowSoftmax_denom_pos L i).ne', Real.log_exp]

/-- **Exact Softmax Row-Shift Equivalence (`rowSoftmax_eq_iff`):**
two real logit matrices yield identical row-softmax attention matrices iff they differ by a
query-dependent row shift `r : Q → ℝ`. -/
theorem rowSoftmax_eq_iff (L L' : Q → K → ℝ) :
    rowSoftmax L = rowSoftmax L' ↔ ∃ r : Q → ℝ, ∀ i j, L' i j = L i j + r i := by
  constructor
  · intro heq
    refine ⟨fun i => Real.log (∑ k : K, Real.exp (L' i k)) - Real.log (∑ k : K, Real.exp (L i k)), ?_⟩
    intro i j
    have hij : rowSoftmax L i j = rowSoftmax L' i j := congrFun (congrFun heq i) j
    have hlog : Real.log (rowSoftmax L i j) = Real.log (rowSoftmax L' i j) := congrArg Real.log hij
    rw [log_rowSoftmax, log_rowSoftmax] at hlog
    linarith
  · rintro ⟨r, hr⟩
    funext i j
    unfold rowSoftmax
    simp_rw [hr, Real.exp_add, ← Finset.sum_mul]
    rw [mul_div_mul_right _ _ (Real.exp_pos (r i)).ne']

/-- Row-centering cancels arbitrary row shifts. -/
theorem rowCenter_add_row (M : Q → K → ℝ) (r : Q → ℝ) :
    rowCenter (fun i j => M i j + r i) = rowCenter M := by
  have hK : (Fintype.card K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  funext i j
  unfold rowCenter
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, add_div,
    mul_div_cancel_left₀ _ hK]
  ring

/-- Equivalent projection form: `rowSoftmax L = rowSoftmax L' ↔ L P_K = L' P_K`. -/
theorem rowSoftmax_eq_iff_rowCenter_eq (L L' : Q → K → ℝ) :
    rowSoftmax L = rowSoftmax L' ↔ rowCenter L = rowCenter L' := by
  rw [rowSoftmax_eq_iff]
  constructor
  · rintro ⟨r, hr⟩
    have hL' : L' = fun i j => L i j + r i := by funext i j; exact hr i j
    rw [hL', rowCenter_add_row]
  · intro hrc
    refine ⟨fun i => (∑ k : K, L' i k) / (Fintype.card K : ℝ) -
        (∑ k : K, L i k) / (Fintype.card K : ℝ), ?_⟩
    intro i j
    have hij := congrFun (congrFun hrc i) j
    unfold rowCenter at hij
    linarith

end RowSoftmax

/-! ## 3. Doubly-Centered Intrinsic Interaction & `GL(d_k)` `QK` Gauge Invariance -/

section IntrinsicInteraction

variable {Q K : Type*} [Fintype Q] [Nonempty Q] [Fintype K] [Nonempty K]

omit [Nonempty Q] [Nonempty K] in
/-- Closed-form expansion of double-centering: `M_{ij} - rowMean_i - colMean_j + grandMean`. -/
theorem doubleCenter_eq (M : Q → K → ℝ) (i : Q) (j : K) :
    doubleCenter M i j =
      M i j - (∑ k : K, M i k) / (Fintype.card K : ℝ) -
        (∑ q : Q, M q j) / (Fintype.card Q : ℝ) +
        (∑ q : Q, ∑ k : K, M q k) / ((Fintype.card Q : ℝ) * (Fintype.card K : ℝ)) := by
  unfold doubleCenter colCenter rowCenter
  rw [Finset.sum_sub_distrib, ← Finset.sum_div, sub_div, div_div,
    mul_comm (Fintype.card K : ℝ) (Fintype.card Q : ℝ)]
  ring

omit [Nonempty Q] [Nonempty K] in
/-- Row-centering and column-centering commute: `colCenter (rowCenter M) = rowCenter (colCenter M)`. -/
theorem doubleCenter_comm (M : Q → K → ℝ) :
    colCenter (rowCenter M) = rowCenter (colCenter M) := by
  funext i j
  change doubleCenter M i j = rowCenter (colCenter M) i j
  rw [doubleCenter_eq]
  unfold rowCenter colCenter
  rw [Finset.sum_sub_distrib, ← Finset.sum_div, sub_div, div_div, Finset.sum_comm]
  ring

/-- **Exact 4-cycle average identity:** `(P_Q M P_K)_{ij}` is the uniform average of all 2×2
four-corner interactions anchored at `(i, j)`. -/
theorem doubleCenter_eq_avg_fourCorner (M : Q → K → ℝ) (i : Q) (j : K) :
    doubleCenter M i j =
      (∑ q : Q, ∑ k : K, fourCorner M i q j k) /
        ((Fintype.card Q : ℝ) * (Fintype.card K : ℝ)) := by
  have hQ : (Fintype.card Q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hK : (Fintype.card K : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  rw [doubleCenter_eq]
  have hsum : ∑ q : Q, ∑ k : K, fourCorner M i q j k =
      (Fintype.card Q : ℝ) * (Fintype.card K : ℝ) * M i j -
        (Fintype.card Q : ℝ) * (∑ k : K, M i k) -
        (Fintype.card K : ℝ) * (∑ q : Q, M q j) +
        (∑ q : Q, ∑ k : K, M q k) := by
    unfold fourCorner
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const,
      Finset.card_univ, nsmul_eq_mul, ← Finset.mul_sum]
    ring
  rw [hsum]
  field_simp [hQ, hK]

/-- Double-centering annihilates arbitrary row shifts `r_i` AND arbitrary column shifts `c_j`. -/
theorem doubleCenter_add_row_col (M : Q → K → ℝ) (r : Q → ℝ) (c : K → ℝ) :
    doubleCenter (fun i j => M i j + r i + c j) = doubleCenter M := by
  funext i j
  rw [doubleCenter_eq_avg_fourCorner, doubleCenter_eq_avg_fourCorner]
  congr 1
  refine Finset.sum_congr rfl fun q _ => Finset.sum_congr rfl fun k _ => ?_
  unfold fourCorner
  ring

/-- **Main Identity (`intrinsicInteraction_eq_centered_logits`):**
the doubly-centered log-attention matrix `C(A) = P_Q (log A) P_K` equals the doubly-centered
logit matrix `P_Q L P_K` identically. -/
theorem intrinsicInteraction_eq_centered_logits (L : Q → K → ℝ) :
    intrinsicInteraction (rowSoftmax L) = doubleCenter L := by
  unfold intrinsicInteraction
  have hlog : (fun i j => Real.log (rowSoftmax L i j)) =
      (fun i j => L i j + (-Real.log (∑ k : K, Real.exp (L i k))) + 0) := by
    funext i j
    rw [log_rowSoftmax]
    ring
  rw [hlog, doubleCenter_add_row_col]

/-- **Shift & Sink-Bias Invariance:** `C(rowSoftmax L)` is strictly invariant under both arbitrary
query row-shifts `r_i` and arbitrary key/sink column-shifts `b_j`. -/
theorem intrinsicInteraction_shift_invariant (L : Q → K → ℝ) (r : Q → ℝ) (b : K → ℝ) :
    intrinsicInteraction (rowSoftmax (fun i j => L i j + r i + b j)) =
      intrinsicInteraction (rowSoftmax L) := by
  rw [intrinsicInteraction_eq_centered_logits, intrinsicInteraction_eq_centered_logits,
    doubleCenter_add_row_col]

end IntrinsicInteraction

section QKGauge

variable {Q K D : Type*} [Fintype D] [DecidableEq D]

/-- **`GL(d_k)` `QK` Gauge Invariance:** replacing `(M_Q, M_K)` by `(M_Q G, M_K (G⁻¹)ᵀ)` for any
`G * Ginv = 1` leaves the attention logit matrix `M_Q M_Kᵀ` identically unchanged. -/
theorem qkLogits_gl_gauge_invariant (M_Q : Matrix Q D ℝ) (M_K : Matrix K D ℝ)
    (G Ginv : Matrix D D ℝ) (hG : G * Ginv = 1) :
    (M_Q * G) * (M_K * Ginvᵀ)ᵀ = M_Q * M_Kᵀ := by
  rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc,
    ← Matrix.mul_assoc G Ginv M_Kᵀ, hG, Matrix.one_mul]

/-- Consequence: both `rowSoftmax` and `intrinsicInteraction` are strictly `GL(d_k)`-invariant. -/
theorem intrinsicInteraction_qk_gl_gauge_invariant [Fintype Q] [Nonempty Q] [Fintype K] [Nonempty K]
    (M_Q : Matrix Q D ℝ) (M_K : Matrix K D ℝ)
    (G Ginv : Matrix D D ℝ) (hG : G * Ginv = 1) :
    rowSoftmax ((M_Q * G) * (M_K * Ginvᵀ)ᵀ) = rowSoftmax (M_Q * M_Kᵀ) ∧
      intrinsicInteraction (rowSoftmax ((M_Q * G) * (M_K * Ginvᵀ)ᵀ)) =
        intrinsicInteraction (rowSoftmax (M_Q * M_Kᵀ)) := by
  rw [qkLogits_gl_gauge_invariant M_Q M_K G Ginv hG]
  exact ⟨rfl, rfl⟩

end QKGauge

/-! ## 4. 2×2 Log-Attention 4-Cycle, `DiscreteHodge` Bridge & Rank-1 Collapse Equivalence -/

section FourCycleAndCollapse

variable {Q K : Type*}

/-- **Bridge to `DiscreteHodge.squareCycle`:** the alternating 4-cycle residue of `subSquare M`
on `DiscreteHodge.squareGraph` is identically `fourCorner M i₁ i₂ j₁ j₂`. -/
theorem subSquare_residue_eq_fourCorner (M : Q → K → ℝ) (i₁ i₂ : Q) (j₁ j₂ : K) :
    walkSum (squareCochain (subSquare M i₁ i₂ j₁ j₂)) squareCycle =
      fourCorner M i₁ i₂ j₁ j₂ := by
  rw [squareCycle_residue_eq_four_corner]
  simp only [subSquare, fourCorner, ↓reduceIte, Fin.one_eq_zero_iff, Nat.reduceEqDiff]
  ring

/-- **2×2 Log-Attention Cross-Ratio = Logit 4-Cycle (via `four_corner_sub_additive`):**
row-normalizers cancel identically around every 2×2 square. -/
theorem log_rowSoftmax_fourCorner_eq [Fintype K] [Nonempty K]
    (L : Q → K → ℝ) (i₁ i₂ : Q) (j₁ j₂ : K) :
    fourCorner (fun i j => Real.log (rowSoftmax L i j)) i₁ i₂ j₁ j₂ =
      fourCorner L i₁ i₂ j₁ j₂ := by
  unfold fourCorner
  simp_rw [log_rowSoftmax]
  let z₁ := Real.log (∑ k : K, Real.exp (L i₁ k))
  let z₂ := Real.log (∑ k : K, Real.exp (L i₂ k))
  have h := VerificationKernel.Mechanics.Recovered.Deciding.four_corner_sub_additive
    (L i₂ j₂) (L i₁ j₂) (L i₂ j₁) (L i₁ j₁) z₂ z₁ (0 : ℝ) (0 : ℝ)
  simp only [add_zero] at h
  linarith

/-- **`DiscreteHodge` 4-Cycle Identity for Log-Attention:** the 4-cycle residue of `log A`
on `squareGraph` equals `fourCorner L i₁ i₂ j₁ j₂`. -/
theorem log_rowSoftmax_squareCycle_eq [Fintype K] [Nonempty K]
    (L : Q → K → ℝ) (i₁ i₂ : Q) (j₁ j₂ : K) :
    walkSum (squareCochain (subSquare (fun i j => Real.log (rowSoftmax L i j)) i₁ i₂ j₁ j₂))
        squareCycle =
      fourCorner L i₁ i₂ j₁ j₂ := by
  rw [subSquare_residue_eq_fourCorner, log_rowSoftmax_fourCorner_eq]

/-- **Exactness on `squareGraph`:** the 2×2 log-attention cochain is exact in `DiscreteHodge`
iff the 2×2 logit four-corner interaction vanishes. -/
theorem log_rowSoftmax_square_exact_iff [Fintype K] [Nonempty K]
    (L : Q → K → ℝ) (i₁ i₂ : Q) (j₁ j₂ : K) :
    IsExact squareGraph
        (squareCochain (subSquare (fun i j => Real.log (rowSoftmax L i j)) i₁ i₂ j₁ j₂)) ↔
      fourCorner L i₁ i₂ j₁ j₂ = 0 := by
  rw [(square_additive_iff_exact_iff_zero_residue _).2,
    ← squareCycle_residue_eq_four_corner, log_rowSoftmax_squareCycle_eq]

/-- **Quantitative Hodge `L²` Obstruction for 2×2 Log-Attention:** any additive approximation
`l a + r b` to the 2×2 log-attention sub-block pays squared error at least
`(fourCorner L i₁ i₂ j₁ j₂)² / 4`. -/
theorem log_rowSoftmax_square_l2_lower [Fintype K] [Nonempty K]
    (L : Q → K → ℝ) (i₁ i₂ : Q) (j₁ j₂ : K) (l r : Fin 2 → ℝ) :
    let h := subSquare (fun i j => Real.log (rowSoftmax L i j)) i₁ i₂ j₁ j₂
    (fourCorner L i₁ i₂ j₁ j₂) ^ 2 / 4 ≤
      (h 0 0 - (l 0 + r 0)) ^ 2 + (h 0 1 - (l 0 + r 1)) ^ 2 +
      (h 1 0 - (l 1 + r 0)) ^ 2 + (h 1 1 - (l 1 + r 1)) ^ 2 := by
  intro h
  have hlow := squareCochain_min_l2_lower h l r
  have hres : h 1 1 - h 0 1 - h 1 0 + h 0 0 = fourCorner L i₁ i₂ j₁ j₂ := by
    rw [← squareCycle_residue_eq_four_corner h]
    exact log_rowSoftmax_squareCycle_eq L i₁ i₂ j₁ j₂
  rwa [hres] at hlow

/-- **Complete 5-Way Rank-1 Attention Collapse Equivalence (`rankOne_collapse_tfae`):**
for any logit matrix `L : Q → K → ℝ` on finite nonempty `Q, K`, the following are equivalent:
1. Rank-1 collapse: all query rows of `rowSoftmax L` are identical (`HasIdenticalRows`);
2. Logit additivity: `∃ r c, ∀ i j, L i j = r i + c j` (`IsAdditive L`);
3. Zero 2×2 log-attention 4-cycles: `∀ i₁ i₂ j₁ j₂, fourCorner (log A) i₁ i₂ j₁ j₂ = 0`;
4. Exactness in `DiscreteHodge`: every 2×2 `squareCochain (subSquare (log A))` is exact;
5. Zero intrinsic interaction: `intrinsicInteraction (rowSoftmax L) = 0`. -/
theorem rankOne_collapse_tfae [Fintype Q] [Nonempty Q] [Fintype K] [Nonempty K]
    (L : Q → K → ℝ) :
    List.TFAE
      [ HasIdenticalRows (rowSoftmax L),
        IsAdditive L,
        ∀ i₁ i₂ j₁ j₂, fourCorner (fun i j => Real.log (rowSoftmax L i j)) i₁ i₂ j₁ j₂ = 0,
        ∀ i₁ i₂ j₁ j₂, IsExact squareGraph
          (squareCochain (subSquare (fun i j => Real.log (rowSoftmax L i j)) i₁ i₂ j₁ j₂)),
        intrinsicInteraction (rowSoftmax L) = 0 ] := by
  tfae_have 1 → 2 := by
    intro hrows
    obtain ⟨i₀⟩ := ‹Nonempty Q›
    let L₀ : Q → K → ℝ := fun _ j => L i₀ j
    have hsm : rowSoftmax L₀ = rowSoftmax L := by
      funext i j
      exact hrows i₀ i j
    obtain ⟨r, hr⟩ := (rowSoftmax_eq_iff L₀ L).mp hsm
    exact ⟨r, fun j => L i₀ j, fun i j => by rw [hr i j]; dsimp [L₀]; ring⟩
  tfae_have 2 → 3 := by
    rintro ⟨r, c, hrc⟩ i₁ i₂ j₁ j₂
    rw [log_rowSoftmax_fourCorner_eq]
    unfold fourCorner
    simp only [hrc]
    ring
  tfae_have 3 → 4 := by
    intro h4 i₁ i₂ j₁ j₂
    rw [log_rowSoftmax_square_exact_iff, ← log_rowSoftmax_fourCorner_eq]
    exact h4 i₁ i₂ j₁ j₂
  tfae_have 4 → 5 := by
    intro hex
    rw [intrinsicInteraction_eq_centered_logits]
    funext i j
    rw [doubleCenter_eq_avg_fourCorner]
    have hzero : ∀ q k, fourCorner L i q j k = 0 := fun q k =>
      (log_rowSoftmax_square_exact_iff L i q j k).mp (hex i q j k)
    simp [hzero]
  tfae_have 5 → 2 := by
    intro hC
    rw [intrinsicInteraction_eq_centered_logits] at hC
    refine ⟨fun i => (∑ k : K, L i k) / (Fintype.card K : ℝ),
      fun j => (∑ q : Q, L q j) / (Fintype.card Q : ℝ) -
        (∑ q : Q, ∑ k : K, L q k) / ((Fintype.card Q : ℝ) * (Fintype.card K : ℝ)), ?_⟩
    intro i j
    have hij : doubleCenter L i j = 0 := congrFun (congrFun hC i) j
    rw [doubleCenter_eq] at hij
    linarith
  tfae_have 2 → 1 := by
    rintro ⟨r, c, hrc⟩ i₁ i₂ j
    have hconst : ∀ i : Q, rowSoftmax L i j =
        Real.exp (c j) / ∑ k : K, Real.exp (c k) := by
      intro i
      unfold rowSoftmax
      simp_rw [hrc, Real.exp_add, ← Finset.mul_sum]
      rw [mul_div_mul_left _ _ (Real.exp_pos (r i)).ne']
    rw [hconst i₁, hconst i₂]
  tfae_finish

/-- Direct `iff` extraction: rank-1 attention collapse iff vanishing intrinsic interaction. -/
theorem rankOne_collapse_iff_intrinsicInteraction_zero
    [Fintype Q] [Nonempty Q] [Fintype K] [Nonempty K] (L : Q → K → ℝ) :
    HasIdenticalRows (rowSoftmax L) ↔ intrinsicInteraction (rowSoftmax L) = 0 :=
  (rankOne_collapse_tfae L).out 0 4

end FourCycleAndCollapse

/-! ## 5. Zero-Value Attention-Sink Radial Ray Preservation & Log-Ratio Invariance -/

section AttentionSink

variable {K E : Type*} [Fintype K] [Nonempty K]

/-- Single-row softmax over an index type `I`. -/
noncomputable def softmaxVec {I : Type*} [Fintype I] (s : I → ℝ) (j : I) : ℝ :=
  Real.exp (s j) / ∑ k : I, Real.exp (s k)

/-- Attention value blend `∑_k softmax(s)_k • v_k`. -/
noncomputable def attnOutput {I : Type*} [Fintype I] [AddCommGroup E] [Module ℝ E]
    (s : I → ℝ) (v : I → E) : E :=
  ∑ k : I, softmaxVec s k • v k

/-- Augmenting real keys `K` with a sink key `Option.none` carrying logit `b₀`. -/
def sinkLogits (ℓ : K → ℝ) (b₀ : ℝ) : Option K → ℝ
  | none => b₀
  | some k => ℓ k

/-- Augmenting real values `v : K → E` with a zero-value sink `v(none) = 0`. -/
def sinkValues [Zero E] (v : K → E) : Option K → E
  | none => 0
  | some k => v k

private theorem exp_sum_pos (ℓ : K → ℝ) : 0 < ∑ k : K, Real.exp (ℓ k) :=
  Finset.sum_pos (fun k _ => Real.exp_pos (ℓ k)) Finset.univ_nonempty

omit [Nonempty K] in
private theorem sink_denom_eq (ℓ : K → ℝ) (b₀ : ℝ) :
    ∑ o : Option K, Real.exp (sinkLogits ℓ b₀ o) = Real.exp b₀ + ∑ k : K, Real.exp (ℓ k) := by
  rw [Fintype.sum_option]
  rfl

/-- **Sink mass lies strictly in `(0, 1)`:** `0 < A_{sink} < 1` for every finite sink logit `b₀`
and nonempty real key set `K`. -/
theorem sink_mass_in_open_unit (ℓ : K → ℝ) (b₀ : ℝ) :
    0 < softmaxVec (sinkLogits ℓ b₀) none ∧ softmaxVec (sinkLogits ℓ b₀) none < 1 := by
  unfold softmaxVec
  rw [sink_denom_eq]
  have hZ : 0 < ∑ k : K, Real.exp (ℓ k) := exp_sum_pos ℓ
  have hb : 0 < Real.exp b₀ := Real.exp_pos b₀
  change 0 < Real.exp b₀ / (Real.exp b₀ + ∑ k : K, Real.exp (ℓ k)) ∧
    Real.exp b₀ / (Real.exp b₀ + ∑ k : K, Real.exp (ℓ k)) < 1
  refine ⟨div_pos hb (by linarith), (div_lt_one (by linarith)).mpr (by linarith)⟩

/-- **Uniform real-key weight scaling:** every real key weight scales identically by
`(1 - A_{sink}) ∈ (0, 1)`. -/
theorem sink_real_weight_scaled (ℓ : K → ℝ) (b₀ : ℝ) (k : K) :
    softmaxVec (sinkLogits ℓ b₀) (some k) =
      (1 - softmaxVec (sinkLogits ℓ b₀) none) * softmaxVec ℓ k := by
  unfold softmaxVec
  rw [sink_denom_eq]
  have hZ : 0 < ∑ j : K, Real.exp (ℓ j) := exp_sum_pos ℓ
  have hb : 0 < Real.exp b₀ := Real.exp_pos b₀
  have hZs : Real.exp b₀ + ∑ j : K, Real.exp (ℓ j) ≠ 0 := by linarith
  change Real.exp (ℓ k) / (Real.exp b₀ + ∑ j : K, Real.exp (ℓ j)) =
    (1 - Real.exp b₀ / (Real.exp b₀ + ∑ j : K, Real.exp (ℓ j))) *
      (Real.exp (ℓ k) / ∑ j : K, Real.exp (ℓ j))
  field_simp [hZ.ne', hZs]
  ring

/-- **Real-Key Log-Ratio Invariance:** adding a sink key with arbitrary logit `b₀` leaves every
real-key log-attention ratio `log (A_j / A_k) = ℓ_j - ℓ_k` identically unchanged. -/
theorem sink_log_ratio_invariant (ℓ : K → ℝ) (b₀ : ℝ) (j k : K) :
    Real.log (softmaxVec (sinkLogits ℓ b₀) (some j) / softmaxVec (sinkLogits ℓ b₀) (some k)) =
      ℓ j - ℓ k ∧
    Real.log (softmaxVec (sinkLogits ℓ b₀) (some j) / softmaxVec (sinkLogits ℓ b₀) (some k)) =
      Real.log (softmaxVec ℓ j / softmaxVec ℓ k) := by
  have hZ : 0 < ∑ m : K, Real.exp (ℓ m) := exp_sum_pos ℓ
  have hZs : 0 < Real.exp b₀ + ∑ m : K, Real.exp (ℓ m) := add_pos (Real.exp_pos b₀) hZ
  have hratio_sink :
      softmaxVec (sinkLogits ℓ b₀) (some j) / softmaxVec (sinkLogits ℓ b₀) (some k) =
        Real.exp (ℓ j - ℓ k) := by
    unfold softmaxVec
    rw [sink_denom_eq]
    change (Real.exp (ℓ j) / (Real.exp b₀ + ∑ m : K, Real.exp (ℓ m))) /
        (Real.exp (ℓ k) / (Real.exp b₀ + ∑ m : K, Real.exp (ℓ m))) = Real.exp (ℓ j - ℓ k)
    rw [div_div_div_cancel_right₀ hZs.ne', Real.exp_sub]
  have hratio_real : softmaxVec ℓ j / softmaxVec ℓ k = Real.exp (ℓ j - ℓ k) := by
    unfold softmaxVec
    rw [div_div_div_cancel_right₀ hZ.ne', Real.exp_sub]
  rw [hratio_sink, hratio_real, Real.log_exp]
  exact ⟨rfl, rfl⟩

/-- **Zero-Value Attention-Sink Radial Ray Preservation:**
appending a zero-value sink key (`v_0 = 0`, arbitrary logit `b₀`) scales the attention output
vector strictly radially by `(1 - A_{sink}) ∈ (0, 1)`. -/
theorem sink_output_radial_scaling [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) :
    attnOutput (sinkLogits ℓ b₀) (sinkValues v) =
      (1 - softmaxVec (sinkLogits ℓ b₀) none) • attnOutput ℓ v := by
  unfold attnOutput
  rw [Fintype.sum_option, sinkValues, smul_zero, zero_add, Finset.smul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [sinkValues, sink_real_weight_scaled ℓ b₀ k, mul_smul]

/-- Consequence: every homogeneous linear readout `φ : E →ₗ[ℝ] ℝ` has strictly identical sign
with or without a zero-value attention sink. -/
theorem sink_linear_readout_sign_iff [AddCommGroup E] [Module ℝ E]
    (ℓ : K → ℝ) (b₀ : ℝ) (v : K → E) (φ : E →ₗ[ℝ] ℝ) :
    0 < φ (attnOutput (sinkLogits ℓ b₀) (sinkValues v)) ↔ 0 < φ (attnOutput ℓ v) := by
  rw [sink_output_radial_scaling, map_smul, smul_eq_mul]
  have hpos : 0 < 1 - softmaxVec (sinkLogits ℓ b₀) none :=
    sub_pos.mpr (sink_mass_in_open_unit ℓ b₀).2
  exact mul_pos_iff_of_pos_left hpos

/-- **Kernel Bridge (`SoftmaxShare.singleton_real_key_mass`):**
for a single real key `K = Unit` with logit `s` competing against a sink of logit `b₀`, the
remaining real-key radial factor `1 - A_{sink}` equals `1 / (1 + exp(b₀ - s))`. -/
theorem sink_singleton_matches_kernel (s b₀ : ℝ) :
    1 - softmaxVec (sinkLogits (fun _ : Unit => s) b₀) none =
      1 / (1 + Real.exp (b₀ - s)) := by
  have h1 := sink_real_weight_scaled (fun _ : Unit => s) b₀ ()
  have hsm : softmaxVec (fun _ : Unit => s) () = 1 := by
    unfold softmaxVec
    simp [(Real.exp_pos s).ne']
  rw [hsm, mul_one] at h1
  rw [← h1]
  unfold softmaxVec
  rw [sink_denom_eq]
  simp only [sinkLogits, Finset.univ_unique, PUnit.default_eq_unit, Finset.sum_singleton]
  rw [add_comm (Real.exp b₀) (Real.exp s)]
  exact VerificationKernel.Mechanics.Recovered.SoftmaxShare.singleton_real_key_mass s b₀

end AttentionSink

end SequenceOptim.Foundations.AttentionIntrinsicGauge
