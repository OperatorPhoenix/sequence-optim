import SequenceOptim.Attention.SoftmaxAllWidths
import Mathlib.LinearAlgebra.Vandermonde
import Mathlib.Topology.TietzeExtension

/-!
# Continuous value memory with width independent of the number of tokens

Soft thresholding on the Euclidean unit ball leaves at most k coordinates. Their
first 2k moments determine them, and compactness and Tietze extension give a
continuous decoder on the entire real code space.
-/

namespace SequenceOptim.Attention.SoftmaxSparseMemory

open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Attention.SoftmaxQueryWidth
open scoped BigOperators
open Set Topology

noncomputable section

private abbrev V (n : ℕ) := EuclideanSpace ℝ (Fin n)

/-- Consecutive ordinary moments of a vector on the public token indices. -/
def moments {n : ℕ} (m : ℕ) (x : Fin n → ℝ) (j : Fin m) : ℝ :=
  ∑ i, x i*(i.val:ℝ)^j.val

/-- Indices of the nonzero token values. -/
def tokenSupport {n : ℕ} (x : Fin n → ℝ) := Finset.univ.filter (fun i => x i ≠ 0)

/-- Two blocks of k consecutive moments identify every real k-sparse vector. -/
theorem moments_injective_on_sparse {n k : ℕ} (x y : Fin n → ℝ)
    (hx : (tokenSupport x).card ≤ k) (hy : (tokenSupport y).card ≤ k)
    (he : moments (2*k) x = moments (2*k) y) : x = y := by
  classical
  let A := tokenSupport x ∪ tokenSupport y
  have ha : A.card ≤ 2*k := (Finset.card_union_le _ _).trans (by omega)
  let e := (A.equivFinOfCardEq rfl).symm
  let nodes (j : Fin A.card) : ℝ := (e j).val.val
  let delta (j : Fin A.card) := x (e j) - y (e j)
  have hn : Function.Injective nodes := by
    intro i j h
    apply e.injective
    apply Subtype.ext
    apply Fin.ext
    dsimp [nodes] at h
    exact_mod_cast h
  have hoff (i : Fin n) (hi : i ∉ A) : x i = 0 ∧ y i = 0 := by
    simpa [A,tokenSupport] using hi
  have hz : delta = 0 := by
    apply Matrix.eq_zero_of_forall_pow_sum_mul_pow_eq_zero hn
    intro j
    let r : Fin (2*k) := ⟨j.val,j.isLt.trans_le ha⟩
    have hh := congrFun he r
    change ∑ i, x i*(i.val:ℝ)^j.val = ∑ i, y i*(i.val:ℝ)^j.val at hh
    let D (i : Fin n) := (x i-y i)*(i.val:ℝ)^j.val
    calc
      _ = ∑ u : ↥A, D u.val := e.sum_comp (fun u => D u.val)
      _ = ∑ i ∈ A, D i := Finset.sum_coe_sort A _
      _ = ∑ i, D i := Finset.sum_subset (Finset.subset_univ _) (fun i _ hi => by simp [D,(hoff i hi).1,(hoff i hi).2])
      _ = _ := by simp only [D,sub_mul,Finset.sum_sub_distrib,hh,sub_self]
  funext i
  by_cases hi : i ∈ A
  · obtain ⟨j,hj⟩ := e.surjective ⟨i,hi⟩
    have h := congrFun hz j
    change x (e j).val - y (e j).val = 0 at h
    simpa only [hj,sub_eq_zero] using h
  · exact (hoff i hi).1.trans (hoff i hi).2.symm

/-- Uniform error guarantee from 2k real measurements. -/
def sparseError (k : ℕ) := 1 / Real.sqrt ((k : ℝ)+1)

/-- Continuous coordinate shrinkage at a fixed nonnegative threshold. -/
def soft (t x : ℝ) := max 0 (x-t) - max 0 (-x-t)

private theorem soft_error {t : ℝ} (ht : 0 ≤ t) (x : ℝ) : |soft t x-x| ≤ t := by
  unfold soft
  simp only [max_def,abs_le]
  split_ifs <;> constructor <;> linarith

private theorem soft_large {t x : ℝ} (h : soft t x ≠ 0) : t < |x| := by
  by_contra! hh
  obtain ⟨h1,h2⟩ := abs_le.mp hh
  exact h (by simp [soft,max_eq_left (by linarith : x-t≤0),max_eq_left (by linarith : -x-t≤0)])

private def shrink {n : ℕ} (k : ℕ) (v : V n) (i : Fin n) := soft (sparseError k) (v i)

private theorem continuous_shrink {n : ℕ} (k : ℕ) : Continuous (@shrink n k) := by
  unfold shrink soft
  fun_prop

private theorem shrink_sparse {n k : ℕ} (v : V n) (hv : ‖v‖ ≤ 1) : (tokenSupport (shrink k v)).card ≤ k := by
  let A := tokenSupport (shrink k v)
  let t := sparseError k
  have hk : 0 < (k:ℝ)+1 := by positivity
  have ht : 0 < t := one_div_pos.mpr (Real.sqrt_pos.mpr hk)
  have hs : ((k:ℝ)+1)*t^2 = 1 := by
    dsimp [t,sparseError]
    rw [div_pow,Real.sq_sqrt hk.le,one_pow]
    field_simp
  by_contra! h
  have hcard : k+1 ≤ A.card := h
  have hne := Finset.card_pos.mp (by omega : 0 < A.card)
  have hlt : (∑ _ ∈ A, t^2) < ∑ i ∈ A, (v i)^2 := by
    apply Finset.sum_lt_sum_of_nonempty hne
    intro i hi
    have hb : t < |v i| := soft_large (Finset.mem_filter.mp hi).2
    nlinarith [sq_abs (v i),sq_nonneg (|v i|-t)]
  have hub : (∑ i ∈ A, (v i)^2) ≤ 1 := by
    apply (Finset.sum_le_univ_sum_of_nonneg (s := A) (fun i => sq_nonneg (v i))).trans
    rw [← EuclideanSpace.real_norm_sq_eq]
    nlinarith [norm_nonneg v]
  have hc : (k:ℝ)+1 ≤ A.card := by exact_mod_cast hcard
  have hm := mul_le_mul_of_nonneg_right hc (sq_nonneg t)
  simp only [Finset.sum_const,nsmul_eq_mul] at hlt
  linarith

/-- A globally continuous encoder and a globally continuous token reconstruction
achieve the stated coordinate error on the Euclidean unit ball for every n. -/
theorem continuous_sparse_recovery (n k : ℕ) :
    ∃ (S : V n → (Fin (2*k) → ℝ)) (R : (Fin (2*k) → ℝ) → (Fin n → ℝ)),
      Continuous S ∧ Continuous R ∧ ∀ v, ‖v‖ ≤ 1 → ∀ i, |R (S v) i - v i| ≤ sparseError k := by
  let X := shrink k '' Metric.closedBall (0 : V n) 1
  have hX : IsCompact X := (isCompact_closedBall _ _).image (continuous_shrink k)
  letI : CompactSpace ↥X := isCompact_iff_compactSpace.mp hX
  let M := @moments n (2*k)
  have hM : Continuous M := by unfold M moments; fun_prop
  let enc (x : ↥X) := M x.val
  have henc : Continuous enc := hM.comp continuous_subtype_val
  have hsp (x : ↥X) : (tokenSupport x.val).card ≤ k := by
    obtain ⟨v,hv,heq⟩ := x.property
    rw [← heq]
    apply shrink_sparse v
    simpa using hv
  have inj : Function.Injective enc := fun x y h => Subtype.ext
    (moments_injective_on_sparse x.val y.val (hsp x) (hsp y) h)
  obtain ⟨R,hR⟩ := (⟨Subtype.val,continuous_subtype_val⟩ : C(↥X,Fin n → ℝ)).exists_extension' (henc.isClosedEmbedding inj)
  refine ⟨M ∘ shrink k,R,hM.comp (continuous_shrink k),R.continuous,fun v hv i => ?_⟩
  let x : ↥X := ⟨shrink k v,⟨v,by simpa using hv,rfl⟩⟩
  have he := congrFun hR x
  change R (M (shrink k v)) = shrink k v at he
  change |R (M (shrink k v)) i - v i| ≤ _
  rw [he]
  exact soft_error (by unfold sparseError; positivity) _

/-- A globally continuous decoder in both the real memory and the actual free
logits attains error 1/√(k+1) with 2k measurements, independently of token count. -/
theorem continuous_sparse_softmax (n k : ℕ) :
    ∃ (S : V n → (Fin (2*k) → ℝ)) (D : ((Fin (2*k) → ℝ) × (Fin n → ℝ)) → ℝ),
      Continuous S ∧ Continuous D ∧ ∀ v, ‖v‖ ≤ 1 → ∀ q,
        |D (S v,q) - ∑ i, rowSoftmax (fun (x : Fin n → ℝ) j => x j) q i*v i| ≤ sparseError k := by
  obtain ⟨S,R,hS,hR,herr⟩ := continuous_sparse_recovery n k
  by_cases hn : n=0
  · subst n
    exact ⟨S,0,hS,continuous_zero,by simp [sparseError]⟩
  letI : Nonempty (Fin n) := ⟨⟨0,Nat.pos_of_ne_zero hn⟩⟩
  let p (q : Fin n → ℝ) (i : Fin n) := rowSoftmax (fun (x : Fin n → ℝ) j => x j) q i
  have hp (q i) : 0 < p q i := rowSoftmax_pos _ q i
  have hs (q) : ∑ i, p q i = 1 := rowSoftmax_sum_one _ q
  let D (z : (Fin (2*k) → ℝ) × (Fin n → ℝ)) := ∑ i, p z.2 i * R z.1 i
  have hD : Continuous D := by
    unfold D p rowSoftmax
    have hden (z : (Fin (2*k) → ℝ) × (Fin n → ℝ)) : (∑ j, Real.exp (z.2 j)) ≠ 0 :=
      (Finset.sum_pos (fun j _ => Real.exp_pos _) Finset.univ_nonempty).ne'
    fun_prop (disch := exact hden)
  refine ⟨S,D,hS,hD,fun v hv q => ?_⟩
  change |(∑ i, p q i*R (S v) i) - ∑ i, p q i*v i| ≤ _
  rw [← Finset.sum_sub_distrib]
  calc
    _ ≤ ∑ i, |p q i*R (S v) i - p q i*v i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, p q i*sparseError k := Finset.sum_le_sum (fun i _ => by
      rw [← mul_sub,abs_mul,abs_of_pos (hp q i)]
      exact mul_le_mul_of_nonneg_left (herr v hv i) (hp q i).le)
    _ = _ := by rw [← Finset.sum_mul,hs,one_mul]

/-- For sufficiently many tokens the uniform continuous guarantee strictly
beats the optimum of every value-linear encoder with the same memory width. -/
theorem sparse_strict_linear_gap {n k : ℕ} (hk : 0 < k) (hn : 2*(k+1) < n) {ε : ℝ}
    (h : ε ∈ rowAchievable (freeRows n) (2*k)) : sparseError k < ε := by
  have hn' : 0 < (n:ℝ) := by exact_mod_cast (by omega : 0 < n)
  have hk' : 0 < (k:ℝ) := by exact_mod_cast hk
  have hkn : 2*((k:ℝ)+1) < n := by exact_mod_cast hn
  have hden : 0 < (k:ℝ)+1 := by linarith
  have hs : (sparseError k)^2 = 1/((k:ℝ)+1) := by
    rw [sparseError,div_pow,Real.sq_sqrt hden.le,one_pow]
  have hcomp : 1/((k:ℝ)+1) < 1-2*k/n := by
    rw [lt_sub_iff_add_lt,div_add_div _ _ hden.ne' hn'.ne',div_lt_one (mul_pos hden hn')]
    nlinarith [mul_pos hk' (sub_pos.mpr hkn)]
  have hrad : 0 ≤ 1-2*(k:ℝ)/n := (by positivity : (0:ℝ) ≤ 1/(k+1)).trans hcomp.le
  have hh := Real.sq_sqrt hrad
  have hr := freeRows_trace_floor (by omega : 0<n) h
  simp only [Nat.cast_mul,Nat.cast_ofNat] at hr
  have hlt : sparseError k < Real.sqrt (1-2*(k:ℝ)/n) := by
    nlinarith [Real.sqrt_nonneg (1-2*(k:ℝ)/n),show 0 ≤ sparseError k by unfold sparseError; positivity]
  exact hlt.trans_le hr

end
end SequenceOptim.Attention.SoftmaxSparseMemory

