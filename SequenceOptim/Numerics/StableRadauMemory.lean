import SequenceOptim.Numerics.SharpHilbertMemoryRadius
import Mathlib.LinearAlgebra.Lagrange
import Mathlib.Algebra.Polynomial.OfFn

/-!
# Positive stable memory at the sharp reciprocal-response radius

Christoffel quadrature with one prescribed exterior node, specialized to the uniform
measure on [0,1]. The exterior node is −1. Its weight is the sharp Hankel error radius.
-/
namespace SequenceOptim.Numerics.StableRadauMemory

open Polynomial Finset Set MeasureTheory
open scoped BigOperators Interval
noncomputable section

def moment : ℝ[X] →ₗ[ℝ] ℝ where
  toFun p := ∫ t : ℝ in 0..1, p.eval t
  map_add' p q := by
    simp only [eval_add]
    exact intervalIntegral.integral_add (p.continuous.intervalIntegrable _ _) (q.continuous.intervalIntegrable _ _)
  map_smul' a p := by simp [Polynomial.eval_smul, intervalIntegral.integral_const_mul]

private theorem moment_pow (k : ℕ) : moment (X^k) = 1/((k:ℝ)+1) := by
  simp [moment, integral_pow]

private theorem moment_pos {p : ℝ[X]} (hp : p ≠ 0)
    (hn : ∀ x ∈ Ioo (0:ℝ) 1, 0 ≤ p.eval x) : 0 < moment p := by
  have hex : ∃ x ∈ Ioo (0:ℝ) 1, p.eval x ≠ 0 := by
    by_contra! h
    exact hp (p.eq_zero_of_infinite_isRoot ((Set.Ioo_infinite (by norm_num : (0:ℝ)<1)).mono h))
  obtain ⟨c,hc,hcn⟩ := hex
  have hclos (x : ℝ) (hx : x ∈ Icc (0:ℝ) 1) : 0 ≤ p.eval x := by
    apply le_on_closure hn continuousOn_const p.continuous.continuousOn
    rwa [closure_Ioo (by norm_num : (0:ℝ) ≠ 1)]
  have h := intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
    (by norm_num : (0:ℝ)<1) continuousOn_const p.continuous.continuousOn
    (fun x hx => hclos x ⟨hx.1.le,hx.2⟩) ⟨c, ⟨hc.1.le,hc.2.le⟩, lt_of_le_of_ne (hn c hc) hcn.symm⟩
  simpa [moment] using h

/-- An orthogonal polynomial of degree n has n distinct zeros strictly inside [0,1].
The polynomial weight can vanish at finitely many interior points. -/
theorem interior_roots_of_orthogonal (n : ℕ) (W P : ℝ[X]) (hW : W ≠ 0) (hP : P ≠ 0)
    (hnW : ∀ x ∈ Ioo (0:ℝ) 1, 0 ≤ W.eval x) (hdeg : P.natDegree = n)
    (horth : ∀ b : ℝ[X], b.natDegree < n → moment (W*P*b) = 0) :
    ∃ q : Fin n → ℝ, Function.Injective q ∧ ∀ i, q i ∈ Ioo (0:ℝ) 1 ∧ P.eval (q i) = 0 := by
  classical
  induction n generalizing W P with
  | zero => exact ⟨Fin.elim0, Function.injective_of_subsingleton _, fun i => i.elim0⟩
  | succ n ih =>
    have hzero : moment (W*P) = 0 := by simpa using horth 1 (by simp)
    have hneg : ∃ x ∈ Ioo (0:ℝ) 1, P.eval x < 0 := by
      by_contra! h
      have hpos := moment_pos (mul_ne_zero hW hP)
        (fun x hx => by rw [eval_mul]; exact mul_nonneg (hnW x hx) (h x hx))
      linarith
    have hpos : ∃ x ∈ Ioo (0:ℝ) 1, 0 < P.eval x := by
      by_contra! h
      have hp := moment_pos (neg_ne_zero.mpr (mul_ne_zero hW hP))
        (fun x hx => by simpa using neg_nonneg.mpr (mul_nonpos_of_nonneg_of_nonpos (hnW x hx) (h x hx)))
      rw [map_neg, hzero, neg_zero] at hp
      exact lt_irrefl _ hp
    obtain ⟨a,ha,ha'⟩ := hneg
    obtain ⟨b,hb,hb'⟩ := hpos
    obtain ⟨r,hr,hroot⟩ := isPreconnected_Ioo.intermediate_value ha hb P.continuous.continuousOn
      (show (0:ℝ) ∈ Icc (P.eval a) (P.eval b) from ⟨ha'.le,hb'.le⟩)
    obtain ⟨Q,hQ⟩ := dvd_iff_isRoot.mpr hroot
    let L : ℝ[X] := X-C r
    have hL : L ≠ 0 := X_sub_C_ne_zero r
    have hQ0 : Q ≠ 0 := by intro hz; simp [hz] at hQ; exact hP hQ
    have hdQ : Q.natDegree = n := by
      rw [hQ, natDegree_mul hL hQ0, natDegree_X_sub_C] at hdeg
      omega
    have Qorth (b : ℝ[X]) (hb : b.natDegree < n) : moment ((W*L^2)*Q*b) = 0 := by
      have hd : (L*b).natDegree < n+1 := by
        have := natDegree_mul_le (p := L) (q := b)
        change (X-C r).natDegree + b.natDegree ≥ _ at this
        rw [natDegree_X_sub_C] at this
        omega
      have he : (W*L^2)*Q*b = W*P*(L*b) := by rw [hQ]; dsimp [L]; ring
      rw [he, horth _ hd]
    obtain ⟨q,hqi,hqr⟩ := ih (W*L^2) Q (mul_ne_zero hW (pow_ne_zero _ hL)) hQ0
      (fun x hx => by simp only [eval_mul,eval_pow]; exact mul_nonneg (hnW x hx) (sq_nonneg _)) hdQ Qorth
    have distinct : r ∉ Set.range q := by
      rintro ⟨i,hi⟩
      have hqr0 : Q.eval r = 0 := hi ▸ (hqr i).2
      obtain ⟨V,hV⟩ := dvd_iff_isRoot.mpr hqr0
      have hv : V ≠ 0 := by intro hz; simp [hz] at hV; exact hQ0 hV
      have hd : V.natDegree < n+1 := by
        rw [hV, natDegree_mul hL hv, natDegree_X_sub_C] at hdQ
        omega
      have hstrict := moment_pos (p := W*L^2*V^2)
        (mul_ne_zero (mul_ne_zero hW (pow_ne_zero _ hL)) (pow_ne_zero _ hv))
        (fun x hx => by simp only [eval_mul,eval_pow]; positivity [hnW x hx])
      have he : W*L^2*V^2 = W*P*V := by rw [hQ,hV]; dsimp [L]; ring
      rw [he,horth _ hd] at hstrict
      exact lt_irrefl _ hstrict
    refine ⟨Fin.cons r q, Fin.cons_injective_iff.mpr ⟨distinct,hqi⟩, ?_⟩
    intro i
    refine Fin.cases ⟨hr,hroot⟩ (fun j => ?_) i
    simp only [Fin.cons_succ]
    exact ⟨(hqr j).1, by rw [hQ, eval_mul, (hqr j).2, mul_zero]⟩


private theorem agree_of_powers {n : ℕ} (F G : ℝ[X] →ₗ[ℝ] ℝ)
    (h : ∀ k ≤ n, F (X^k) = G (X^k)) (p : ℝ[X]) (hp : p.natDegree ≤ n) : F p = G p := by
  have he := p.as_sum_range_C_mul_X_pow
  conv_lhs => rw [he]
  conv_rhs => rw [he]
  simp only [← smul_eq_C_mul, map_sum, map_smul, smul_eq_mul]
  apply Finset.sum_congr rfl
  intro j hj
  rw [h j (by have := Finset.mem_range.mp hj; omega)]

private theorem basis_eval {m : ℕ} (q : Fin m → ℝ) (hd : Function.Injective q)
    (i j : Fin m) : (Lagrange.basis univ q i).eval (q j) = if i=j then 1 else 0 := by
  by_cases h : i=j
  · subst j
    simp [Lagrange.eval_basis_self hd.injOn]
  · simp [h,Lagrange.eval_basis_of_ne h (mem_univ _)]

/-- A degree-2m exterior-node quadrature has strictly positive internal coefficients. -/
theorem positive_weights_of_radau_moments {m : ℕ} (q : Fin m → ℝ)
    (hq : ∀ i, 0 < q i ∧ q i < 1) (hd : Function.Injective q) (w : Fin m → ℝ) (d : ℝ)
    (h : ∀ k ≤ 2*m, 1/((k:ℝ)+1) = d*(-1)^k + ∑ i, w i*q i^k) : ∀ i, 0 < w i := by
  classical
  let Q : ℝ[X] →ₗ[ℝ] ℝ := d • leval (-1) + ∑ i, w i • leval (q i)
  have exactQ (p : ℝ[X]) (hp : p.natDegree ≤ 2*m) : moment p = Q p := by
    apply agree_of_powers _ _ _ p hp
    intro k hk
    simpa [Q, moment_pow, leval, LinearMap.sum_apply] using h k hk
  intro i
  let L := Lagrange.basis univ q i
  let W : ℝ[X] := X+C 1
  have hw : W ≠ 0 := by simpa only [W] using X_add_C_ne_zero (1:ℝ)
  have hL := Lagrange.basis_ne_zero hd.injOn (mem_univ i)
  have hpos := moment_pos (p := W*L^2) (mul_ne_zero hw (pow_ne_zero _ hL))
    (fun x hx => by simp only [W,eval_mul,eval_pow,eval_add,eval_X,eval_C]; positivity [hx.1])
  have hdeg : (W*L^2).natDegree ≤ 2*m := by
    have h1 := natDegree_mul_le (p := W) (q := L^2)
    rw [show W.natDegree=1 from natDegree_X_add_C _, natDegree_pow,
      show L.natDegree=m-1 by simpa [L] using Lagrange.natDegree_basis hd.injOn (mem_univ i)] at h1
    have := i.isLt
    omega
  rw [exactQ _ hdeg] at hpos
  simp [Q, W, L, leval, LinearMap.sum_apply, basis_eval q hd, Finset.sum_ite_eq] at hpos
  exact (mul_pos_iff_of_pos_right (by linarith [(hq i).1] : 0 < q i + 1)).mp hpos

private theorem quadrature_of_reproducer (m : ℕ) (hm : 0 < m) (K : ℝ[X]) (hK : K ≠ 0)
    (hdeg : K.natDegree = m) (hs : K.eval (-1) ≠ 0)
    (hrep : ∀ p : ℝ[X], p.natDegree ≤ m → moment (K*p) = p.eval (-1)) :
    ∃ w q : Fin m → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ Function.Injective q ∧
      ∀ k ≤ 2*m, ∑ i, w i*q i^k = 1/((k:ℝ)+1) - (-1:ℝ)^k / K.eval (-1) := by
  classical
  let W : ℝ[X] := X+C 1
  have hw : W ≠ 0 := X_add_C_ne_zero _
  have horth (p : ℝ[X]) (hp : p.natDegree < m) : moment (W*K*p) = 0 := by
    rw [mul_comm W K, mul_assoc, hrep]
    · simp [W]
    · have := natDegree_mul_le (p := W) (q := p)
      rw [show W.natDegree=1 from natDegree_X_add_C _] at this
      omega
  obtain ⟨q,hd,hq⟩ := interior_roots_of_orthogonal m W K hw hK
    (fun x hx => by simp only [W,eval_add,eval_X,eval_C]; linarith [hx.1]) hdeg horth
  let F : ℝ[X] →ₗ[ℝ] ℝ := moment - (K.eval (-1))⁻¹ • leval (-1)
  let w (i : Fin m) := F (Lagrange.basis univ q i)
  have quadr (p : ℝ[X]) (hp : p.natDegree ≤ 2*m) : F p = ∑ i, w i * p.eval (q i) := by
    let b := p%K
    let a := p/K
    have split : K*a+b=p := EuclideanDomain.div_add_mod p K
    have hb : b.natDegree < m := hdeg ▸ natDegree_mod_lt p (by omega : K.natDegree ≠ 0)
    have ha : a.natDegree ≤ m := by
      by_cases haz : a=0
      · simp [haz]
      have hl : K*a = p-b := by rw [← split]; ring
      have h := natDegree_sub_le p b
      rw [← hl, natDegree_mul hK haz, hdeg] at h
      omega
    have vanish : F (K*a) = 0 := by
      change moment (K*a) - (K.eval (-1))⁻¹ * (K*a).eval (-1) = 0
      rw [hrep _ ha, eval_mul]
      field_simp
      ring
    have interp := Lagrange.eq_interpolate (f := b) (s := univ) hd.injOn
      (by simpa using (degree_le_natDegree (p := b)).trans_lt (by exact_mod_cast hb))
    have fb : F b = ∑ i, w i*b.eval (q i) := by
      conv_lhs => rw [interp]
      simp only [Lagrange.interpolate_apply, ← smul_eq_C_mul, map_sum, map_smul, smul_eq_mul, w]
      exact Finset.sum_congr rfl fun _ _ => mul_comm ..
    rw [← split, map_add, vanish, zero_add, fb]
    apply Finset.sum_congr rfl
    intro i _
    simp [(hq i).2]
  have fit (k : ℕ) (hk : k ≤ 2*m) :
      ∑ i, w i * q i^k = 1/((k:ℝ)+1) - (-1:ℝ)^k/K.eval (-1) := by
    have h := quadr (X^k) (by simpa using hk)
    simpa [F, leval, moment_pow, div_eq_mul_inv, mul_comm] using h.symm
  have weight := positive_weights_of_radau_moments q (fun i => (hq i).1) hd w (K.eval (-1))⁻¹
    (fun k hk => by rw [fit k hk]; ring)
  exact ⟨w,q,fun i => ⟨weight i,(hq i).1⟩,hd,fit⟩


open SequenceOptim.Attention.UniformAttentionHankel
open SequenceOptim.Numerics.SharpHilbertMemoryRadius
open Matrix
open scoped Matrix

/-- The minimax error among arbitrary width-m stationary linear machines is attained with
m distinct decay rates strictly inside (0,1) and strictly positive output weights. -/
theorem positive_stable_endpoint (m : ℕ) (β : ℝ) :
    ∃ w q : Fin m → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ Function.Injective q ∧
      ∀ k ≤ 2*m, ∑ i, w i*q i^k = needleOutput β k - (-1:ℝ)^k / inverseMass m := by
  classical
  by_cases hm : 0 < m
  · let H := hilbert (m+1) 1
    let R := H⁻¹
    let s (i : Fin (m+1)) := (-1:ℝ)^i.val
    let u := R *ᵥ s
    let K := ofFn (m+1) u
    have hHu : H *ᵥ u = s := by
      dsimp only [u,R]
      rw [Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv _
        (isUnit_iff_ne_zero.mpr (hilbert_det_ne_zero _ 1 zero_lt_one)), Matrix.one_mulVec]
    have hsg (i j : Fin (m+1)) : s i * R i j * s j = |R i j| := by
      change (-1:ℝ)^i.val * (hilbert (m+1) 1)⁻¹ i j * (-1:ℝ)^j.val = _
      rw [← abs_of_pos (hilbert_inverse_checkerboard _ i j)]
      simp [abs_mul, R, H]
    have hsu (i : Fin (m+1)) : s i * u i = ∑ j, |R i j| := by
      change s i * (∑ j, R i j * s j) = _
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by simpa only [mul_assoc] using hsg i j
    have hu : u (Fin.last m) ≠ 0 := by
      have hpos : 0 < s (Fin.last m) * u (Fin.last m) := by
        rw [hsu]
        apply Finset.sum_pos _ Finset.univ_nonempty
        intro j _
        rw [← hsg]
        exact hilbert_inverse_checkerboard _ _ _
      exact (mul_ne_zero_iff.mp hpos.ne').2
    have hcoeff : K.coeff m ≠ 0 := by
      rw [show K.coeff m = u (Fin.last m) from ofFn_coeff_eq_val_of_lt u (Nat.lt_succ_self m)]
      exact hu
    have hK : K ≠ 0 := by intro h; simp [h] at hcoeff
    have hdeg : K.natDegree=m :=
      le_antisymm (Nat.le_of_lt_succ (ofFn_natDegree_lt (by omega) u)) (le_natDegree_of_ne_zero hcoeff)
    have heval : K.eval (-1) = inverseMass m := by
      simp only [K,ofFn_eq_sum_monomial,eval_finsetSum,eval_monomial]
      change (∑ i, u i * s i) = ∑ i, ∑ j, |R i j|
      exact Finset.sum_congr rfl fun i _ => (mul_comm ..).trans (hsu i)
    have hrep (p : ℝ[X]) (hp : p.natDegree ≤ m) : moment (K*p) = p.eval (-1) := by
      change (moment.comp (LinearMap.mulLeft ℝ K)) p = (leval (-1)) p
      apply agree_of_powers _ _ _ p hp
      intro k hk
      let i : Fin (m+1) := ⟨k,by omega⟩
      change moment (K*X^k) = (X^k).eval (-1)
      simp only [K,ofFn_eq_sum_monomial,Finset.sum_mul,map_sum,
        ← C_mul_X_pow_eq_monomial, smul_mul_assoc, ← pow_add, ← smul_eq_C_mul, map_smul, smul_eq_mul,
        moment_pow, eval_pow, eval_X]
      calc
        _ = (H *ᵥ u) i := by
          apply Finset.sum_congr rfl
          intro j _
          change u j * (1/(((j.val+k:ℕ):ℝ)+1)) = 1/((k:ℝ)+(1+(j.val:ℝ)))*u j
          push_cast
          ring
        _ = _ := congrFun hHu i
    obtain ⟨w,q,hpos,hd,hfit⟩ := quadrature_of_reproducer m hm K hK hdeg
      (heval ▸ (inverseMass_pos m).ne') hrep
    exact ⟨w,q,hpos,hd,fun k hk => by simpa only [heval,needleOutput_eq] using hfit k hk⟩
  · have hm0 : m=0 := by omega
    subst m
    refine ⟨Fin.elim0,Fin.elim0,fun i => i.elim0,Function.injective_of_subsingleton _,fun k hk => ?_⟩
    have hk0 : k=0 := by omega
    subst k
    have h : hilbert 1 1 = 1 := by ext i j; fin_cases i; fin_cases j; norm_num [hilbert]
    simp [inverseMass,h,needleOutput_eq]


/-- The full exterior-node formula integrates every polynomial through degree 2m exactly. -/
theorem positive_exterior_rule (m : ℕ) :
    ∃ w q : Fin m → ℝ, (∀ i, 0 < w i ∧ 0 < q i ∧ q i < 1) ∧ Function.Injective q ∧
      ∀ p : ℝ[X], p.natDegree ≤ 2*m →
        moment p = (inverseMass m)⁻¹*p.eval (-1) + ∑ i, w i*p.eval (q i) := by
  obtain ⟨w,q,hpos,hinj,hfit⟩ := positive_stable_endpoint m 0
  refine ⟨w,q,hpos,hinj,fun p hp => ?_⟩
  let F : ℝ[X] →ₗ[ℝ] ℝ := (inverseMass m)⁻¹ • leval (-1) + ∑ i, w i • leval (q i)
  suffices h : moment p = F p by simpa [F, leval, LinearMap.sum_apply] using h
  apply agree_of_powers _ _ _ p hp
  intro k hk
  simp only [F, LinearMap.add_apply, LinearMap.smul_apply, LinearMap.sum_apply, smul_eq_mul,
    leval, LinearMap.coe_mk, AddHom.coe_mk, eval_pow, eval_X, moment_pow]
  rw [hfit k hk, needleOutput_eq]
  ring

end
end SequenceOptim.Numerics.StableRadauMemory
