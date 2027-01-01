import SequenceOptim.Foundations.AttentionIntrinsicGauge
import VerificationKernel.Kernel.Discovery.QueriedMemory.ExponentialAndAccessibleMemory

/-!
# Multi-query softmax identifies all scalar values at distinct scalar keys

The keys are fixed. A query arrives after a value vector has been compressed.
For an exact encoder linear in the values, its width must cover every independent
value coordinate, even if the answering function is arbitrary.
-/

namespace SequenceOptim.Attention.SoftmaxQueryRank

open SequenceOptim.Foundations.AttentionIntrinsicGauge
open VerificationKernel.Mechanics.Recovered
open scoped BigOperators

noncomputable section

/-- Normalized scalar attention weights, with query labels indexing rows. -/
def weights {n : ℕ} (q k : Fin n → ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => rowSoftmax (fun i j => q i * k j) i j

/-- The scalar response to a supplied real query with known keys and arbitrary values. -/
def answer {n : ℕ} (k v : Fin n → ℝ) (t : ℝ) : ℝ :=
  ∑ j, rowSoftmax (fun (u : ℝ) j => u * k j) t j * v j

private theorem scaled_faithful {n : ℕ} (q k : Fin n → ℝ)
    (h : QueryMemoryFeatures.Faithful (fun i j => Real.exp (q i * k j))) :
    QueryMemoryFeatures.Faithful (weights q k) := by
  let norm (i : Fin n) := ∑ j, Real.exp (q i * k j)
  have hn (i : Fin n) : (norm i)⁻¹ ≠ 0 := by
    letI : Nonempty (Fin n) := ⟨i⟩
    exact inv_ne_zero (Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty).ne'
  have he : weights q k = fun i j => (norm i)⁻¹ * Real.exp (q i * k j) := by
    funext i j
    simp [weights, rowSoftmax, norm, div_eq_inv_mul]
  rw [he]
  exact ExponentialMemory.row_scale_faithful _ _ hn h

private theorem det_of_faithful {n : ℕ} {M : Matrix (Fin n) (Fin n) ℝ}
    (h : QueryMemoryFeatures.Faithful M) : M.det ≠ 0 :=
  isUnit_iff_ne_zero.mp ((Matrix.isUnit_iff_isUnit_det _).mp
    (Matrix.linearIndependent_cols_iff_isUnit.mp (Matrix.mulVec_injective_iff.mp h)))

/-- Integer query coordinates give the owned exponential Vandermonde read, followed
by invertible row normalization. -/
theorem integer_queries_faithful {n : ℕ} (k : Fin n → ℝ) (hk : Function.Injective k) :
    QueryMemoryFeatures.Faithful (weights (fun i : Fin n => (i.val : ℝ)) k) := by
  apply scaled_faithful
  have hv := ExponentialMemory.powers_faithful (fun j => Real.exp (k j)) (fun _ => 1)
    (Real.exp_injective.comp hk) (fun _ => one_ne_zero)
  simpa only [one_mul, Real.exp_nat_mul] using hv

theorem integer_queries_det_ne_zero {n : ℕ} (k : Fin n → ℝ) (hk : Function.Injective k) :
    (weights (fun i : Fin n => (i.val : ℝ)) k).det ≠ 0 :=
  det_of_faithful (integer_queries_faithful k hk)

private theorem width_of_faithful {n m : ℕ} (q k : Fin n → ℝ)
    (hf : QueryMemoryFeatures.Faithful (weights q k))
    (S : (Fin n → ℝ) →ₗ[ℝ] (Fin m → ℝ)) (D : (Fin m → ℝ) → Fin n → ℝ)
    (h : ∀ v i, D (S v) i = answer k v (q i)) : n ≤ m := by
  have hinj : Function.Injective S := by
    intro v w he
    apply hf
    funext i
    change answer k v (q i) = answer k w (q i)
    rw [← h, ← h, he]
  simpa using LinearMap.finrank_le_finrank_of_injective hinj

/-- With arbitrary delayed queries the least encoder width is exactly the number of
distinct keys for this fixed roster. The attaining encoder stores the input values. -/
theorem least_width_all_queries {n : ℕ} (k : Fin n → ℝ) (hk : Function.Injective k) :
    IsLeast {m : ℕ | ∃ (S : (Fin n → ℝ) →ₗ[ℝ] (Fin m → ℝ)) (D : (Fin m → ℝ) → ℝ → ℝ),
      ∀ v t, D (S v) t = answer k v t} n := by
  refine ⟨⟨LinearMap.id, answer k, fun _ _ => rfl⟩, ?_⟩
  rintro m ⟨S, D, h⟩
  exact width_of_faithful _ k (integer_queries_faithful k hk) S
    (fun z i => D z (i.val : ℝ)) (fun v i => h v (i.val : ℝ))

/-- Exponentials of distinct real rates form a Chebyshev system on the real line.
Divide by one exponential and use Rolle between neighboring sample points, reducing
the number of active exponents by one. -/
theorem exponential_coefficients_zero {n : ℕ} (q k c : Fin n → ℝ)
    (hq : StrictMono q) (hk : Function.Injective k)
    (hz : ∀ i, ∑ j, c j * Real.exp (k j * q i) = 0) : ∀ j, c j = 0 := by
  induction n with
  | zero => intro j; exact Fin.elim0 j
  | succ n ih =>
    let rate (j : Fin (n+1)) := k j - k 0
    let g (t : ℝ) := ∑ j, c j * Real.exp (rate j * t)
    let dg (t : ℝ) := ∑ j : Fin n, (c j.succ * rate j.succ) * Real.exp (rate j.succ * t)
    have hg (i : Fin (n+1)) : g (q i) = 0 := by
      calc
        _ = (∑ j, c j * Real.exp (k j * q i)) * Real.exp (-(k 0 * q i)) := by
          rw [Finset.sum_mul]
          apply Finset.sum_congr rfl
          intro j _
          rw [mul_assoc, ← Real.exp_add]
          congr 2
          dsimp [rate]
          ring
        _ = 0 := by rw [hz, zero_mul]
    have hd (t : ℝ) : HasDerivAt g (dg t) t := by
      have ht (j : Fin (n+1)) : HasDerivAt (fun z => c j * Real.exp (rate j * z))
          ((c j * rate j) * Real.exp (rate j * t)) t := by
        simpa only [mul_assoc, mul_left_comm, mul_comm] using
          (HasDerivAt.const_mul (c j) (hasDerivAt_const_mul (x := t) (rate j)).exp)
      have hd' := HasDerivAt.fun_sum (u := Finset.univ) (fun j _ => ht j)
      simpa only [g, dg, Fin.sum_univ_succ (f := fun j => c j * rate j * Real.exp (rate j * t)),
        rate, sub_self, mul_zero, zero_mul, zero_add] using hd'
    have hr (i : Fin n) : ∃ t ∈ Set.Ioo (q i.castSucc) (q i.succ), dg t = 0 :=
      exists_hasDerivAt_eq_zero (hq (show i.castSucc < i.succ from Fin.castSucc_lt_succ))
        (continuous_iff_continuousAt.mpr (fun t => (hd t).continuousAt)).continuousOn
        ((hg _).trans (hg _).symm) (fun t _ => hd t)
    choose t hbetween hroots using hr
    have hmono : StrictMono t := by
      intro i j hij
      have hle : i.succ ≤ j.castSucc := by change i.val + 1 ≤ j.val; exact hij
      exact (hbetween i).2.trans_le (hq.monotone hle) |>.trans (hbetween j).1
    have hdistinct : Function.Injective (fun j : Fin n => rate j.succ) := by
      intro i j he
      exact Fin.succ_injective _ (hk (sub_left_inj.mp he))
    have hrest := ih t (fun j => rate j.succ) (fun j => c j.succ * rate j.succ)
      hmono hdistinct hroots
    have hcz (j : Fin n) : c j.succ = 0 :=
      (mul_eq_zero.mp (hrest j)).resolve_right
        (sub_ne_zero.mpr (fun he => Fin.succ_ne_zero j (hk he)))
    rw [Fin.forall_fin_succ]
    refine ⟨?_, hcz⟩
    simpa [Fin.sum_univ_succ, hcz, Real.exp_ne_zero] using hz 0

/-- Any set of distinct real query locations identifies the value vector. No grid
or spacing assumption is needed on either the query or the key coordinates. -/
theorem distinct_queries_faithful {n : ℕ} (q k : Fin n → ℝ)
    (hq : Function.Injective q) (hk : Function.Injective k) :
    QueryMemoryFeatures.Faithful (weights q k) := by
  classical
  apply scaled_faithful
  intro v w h
  let points := Finset.univ.image q
  have hcard : points.card = n := by simp [points, Finset.card_image_of_injective _ hq]
  let ordered := points.orderEmbOfFin hcard
  have hz (i : Fin n) : ∑ j, (v j - w j) * Real.exp (k j * ordered i) = 0 := by
    obtain ⟨t, _, ht⟩ := Finset.mem_image.mp (points.orderEmbOfFin_mem hcard i)
    have hh := congrFun h t
    change (∑ j, Real.exp (q t * k j) * v j) = ∑ j, Real.exp (q t * k j) * w j at hh
    calc
      _ = (∑ j, Real.exp (q t * k j) * v j) - ∑ j, Real.exp (q t * k j) * w j := by
        rw [← Finset.sum_sub_distrib]
        apply Finset.sum_congr rfl
        intro j _
        change (v j - w j) * Real.exp (k j * points.orderEmbOfFin hcard i) = _
        rw [← ht, mul_comm (k j) (q t)]
        ring
      _ = 0 := sub_eq_zero.mpr hh
  have hc := exponential_coefficients_zero ordered k (fun j => v j - w j)
    ordered.strictMono hk hz
  funext j
  exact sub_eq_zero.mp (hc j)

theorem distinct_queries_det_ne_zero {n : ℕ} (q k : Fin n → ℝ)
    (hq : Function.Injective q) (hk : Function.Injective k) : (weights q k).det ≠ 0 :=
  det_of_faithful (distinct_queries_faithful q k hq hk)

/-- Even an arbitrary, query-indexed decoder of a shared linear value summary requires
at least n real coordinates for the n distinct queries. -/
theorem distinct_queries_sketch_width {n m : ℕ} (q k : Fin n → ℝ)
    (hq : Function.Injective q) (hk : Function.Injective k)
    (S : (Fin n → ℝ) →ₗ[ℝ] (Fin m → ℝ)) (D : (Fin m → ℝ) → Fin n → ℝ)
    (h : ∀ v i, D (S v) i = answer k v (q i)) : n ≤ m :=
  width_of_faithful q k (distinct_queries_faithful q k hq hk) S D h

end
end SequenceOptim.Attention.SoftmaxQueryRank
