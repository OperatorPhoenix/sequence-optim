import SequenceOptim.Attention.FiniteStateUniformAttention
import SequenceOptim.Numerics.StableRadauMemory

/-! # Finite-state exact expected output of the binary running mean -/
namespace SequenceOptim.Attention.StochasticMeanStateBudget
open Matrix FiniteStateUniformAttention
open SequenceOptim.Crystallization.SwitchedHankelRealization
open SequenceOptim.Attention.UniformAttentionHankel
open scoped BigOperators
noncomputable section

structure Machine (A : Type) [Fintype A] where
  P : Bool → Matrix A A ℝ
  init : A → ℝ
  read : A → ℝ
  nonneg : ∀ b i j, 0 ≤ P b i j
  total : ∀ b i, ∑ j, P b i j = 1
  initNonneg : ∀ i, 0 ≤ init i
  initTotal : ∑ i, init i = 1

variable {A : Type} [Fintype A] (M : Machine A)

def dist (w : List Bool) : A → ℝ := w.foldl (fun q b => vecMul q (M.P b)) M.init
def Fits (H : ℕ) := ∀ w : List Bool, w ≠ [] → w.length ≤ H →
  dotProduct (dist M w) M.read = mean w

def Reaches (H K : ℕ) := ∃ M : Machine (Fin K), Fits M H
def BoundedReaches (H K : ℕ) := ∃ M : Machine (Fin K),
  (∀ i, 0 ≤ M.read i ∧ M.read i ≤ 1) ∧ Fits M H

private theorem total_dist (w : List Bool) : ∑ i, dist M w i = 1 := by
  induction w using List.reverseRecOn with
  | nil => exact M.initTotal
  | append_singleton w b ih =>
    change ∑ i, (w++[b]).foldl (fun q c => vecMul q (M.P c)) M.init i = 1
    simp only [List.foldl_append,List.foldl_cons,List.foldl_nil,vecMul,dotProduct]
    rw [Finset.sum_comm]
    simp only [←Finset.mul_sum,M.total,mul_one]
    exact ih

private def observe (w : List Bool) : (A → ℝ) →ₗ[ℝ] ℝ :=
  ((dotProductBilin ℝ ℝ).flip M.read).comp (wordMap (fun b => (M.P b).vecMulLinear) w)

private theorem obs (u w : List Bool) : observe M w (dist M u) = dotProduct (dist M (u++w)) M.read := by
  change dotProduct (wordMap (fun b => (M.P b).vecMulLinear) w (dist M u)) M.read = _
  simp [dist,wordMap_apply,List.foldl_append]

private theorem hilbert_null {n : ℕ} {a : ℝ} (ha : 0 < a) (c : Fin n → ℝ)
    (h : ∀ j : Fin n, ∑ i, c i / ((i.val:ℝ)+a+j.val) = 0) : ∀ i, c i=0 := by
  have eqv : (hilbert n a).mulVec c = 0 := by
    funext j
    simpa [mulVec,dotProduct,hilbert,div_eq_mul_inv,mul_comm,add_comm,add_left_comm,add_assoc] using h j
  have hinj := Matrix.mulVec_injective_iff.mpr (Matrix.linearIndependent_cols_of_det_ne_zero
    (hilbert_det_ne_zero n a ha))
  have cz : c=0 := hinj (eqv.trans (Matrix.mulVec_zero _).symm)
  simp [cz]

private theorem cauchy_const_null {m : ℕ} (u : ℕ) (c : Fin (m+1) → ℝ)
    (hs : ∑ i, c i=0) (hh : ∀ j : Fin m, ∑ i, c i/((i.val:ℝ)+u+1+j.val)=0) :
    ∀ i, c i=0 := by
  let C (i : Fin (m+1)) := c i*((i.val:ℝ)+u+1+m)
  have hc : ∀ i, C i=0 := by
    apply hilbert_null (a := (u:ℝ)+1) (by positivity)
    intro j
    by_cases h : j.val=m
    · rw [← hs]
      apply Finset.sum_congr rfl
      intro i _
      dsimp [C]
      rw [h]
      field_simp
      ring
    · let z : Fin m := ⟨j.val,by have := j.isLt; omega⟩
      calc ∑ i, C i/((i.val:ℝ)+(u+1)+j.val) =
          ∑ i, (c i + ((m:ℝ)-z.val)*(c i/((i.val:ℝ)+u+1+z.val))) := by
            apply Finset.sum_congr rfl
            intro i _
            dsimp [C,z]
            field_simp
            ring
          _ = 0 := by rw [Finset.sum_add_distrib,←Finset.mul_sum,hs,hh z]; ring
  intro i
  exact (mul_eq_zero.mp (hc i)).resolve_right (by positivity)

private def zeros (n : ℕ) := List.replicate n false
private def single (n : ℕ) := true :: zeros n
@[simp] private theorem zeros_len (n : ℕ) : (zeros n).length=n := by simp [zeros]
@[simp] private theorem single_len (n : ℕ) : (single n).length=n+1 := by simp [single]
@[simp] private theorem zeros_count (n : ℕ) : (zeros n).count true=0 := by simp [zeros,List.count_replicate]
@[simp] private theorem single_count (n : ℕ) : (single n).count true=1 := by simp [single]

private theorem normalized_lower (m u : ℕ) (hu : u ≤ 1) (good : Fits M (2*m+u)) :
    2*m+u+1 ≤ Fintype.card A := by
  classical
  let X (i : Fin (m+1)) := dist M (zeros (i.val+u))
  let Y (i : Fin (m+u)) := dist M (single i.val) - dist M (zeros (i.val+1))
  let V : Fin (m+1) ⊕ Fin (m+u) → (A → ℝ) := Sum.elim X Y
  have answer (v w : List Bool) (lo : 0 < v.length+w.length) (hi : v.length+w.length ≤ 2*m+u) :
      observe M w (dist M v) = ((v.count true:ℝ)+w.count true)/(v.length+w.length) := by
    rw [obs,good _ (List.length_pos_iff.mp (by simpa using lo)) (by simpa using hi)]
    simp [mean]
  have independent : LinearIndependent ℝ V := by
    rw [Fintype.linearIndependent_iff]
    intro c hc i
    have test (L : (A→ℝ) →ₗ[ℝ] ℝ) :
        (∑ k, c (.inl k)*L (X k)) + ∑ k, c (.inr k)*L (Y k) = 0 := by
      have := congrArg L hc
      simpa [Fintype.sum_sum_type,V] using this
    have hsum : ∑ k : Fin (m+1), c (.inl k) = 0 := by
      let L : (A→ℝ) →ₗ[ℝ] ℝ := ∑ i : A, LinearMap.proj i
      have lm (v : A→ℝ) : L v=∑ i, v i := by simp [L,LinearMap.sum_apply]
      have lx (k) : L (X k) = 1 := (lm _).trans (total_dist M _)
      have ly (k) : L (Y k) = 0 := by simp [Y,lm,total_dist]
      simpa [lx,ly] using test L
    have corr (j : Fin m) : ∑ k : Fin (m+1), c (.inl k)/((k.val:ℝ)+u+1+j.val) = 0 := by
      let L := observe M (single j.val) - observe M (zeros (j.val+1))
      have lx (k : Fin (m+1)) : L (X k) = 1/((k.val:ℝ)+u+1+j.val) := by
        have hk := k.isLt; have hj := j.isLt
        simp only [L,X,LinearMap.sub_apply]
        rw [answer _ _ (by simp) (by simp; omega),answer _ _ (by simp) (by simp; omega)]
        simp
        ring_nf
      have ly (k : Fin (m+u)) : L (Y k) = 0 := by
        have hk := k.isLt; have hj := j.isLt
        simp only [L,Y,LinearMap.sub_apply,map_sub]
        repeat rw [answer _ _ (by simp) (by simp; omega)]
        simp
        ring
      simpa [lx,ly,div_eq_mul_inv] using test L
    have c₀ := cauchy_const_null u (fun k => c (.inl k)) hsum corr
    have c₁ : ∀ k : Fin (m+u), c (.inr k)=0 := by
      apply hilbert_null (a := (1:ℝ)+((1-u:ℕ):ℝ)) (by positivity)
      intro j
      let L := observe M (zeros (j.val+(1-u)))
      have ly (k : Fin (m+u)) : L (Y k) = 1/((k.val:ℝ)+(1+((1-u:ℕ):ℝ))+j.val) := by
        have hk := k.isLt; have hj := j.isLt
        simp only [L,Y,map_sub]
        rw [answer _ _ (by simp) (by simp; omega),answer _ _ (by simp) (by simp; omega)]
        simp
        ring_nf
      simpa [c₀,ly,div_eq_mul_inv] using test L
    cases i with
    | inl i => exact c₀ i
    | inr i => exact c₁ i
  have dim := independent.fintype_card_le_finrank
  change Fintype.card (Fin (m+1) ⊕ Fin (m+u)) ≤ Module.finrank ℝ (A→ℝ) at dim
  simp at dim
  omega

/-- Stochastic normalization supplies one of the independent observations. -/
theorem states_ge_horizon_add_one (H K : ℕ) (good : Reaches H K) : H+1 ≤ K := by
  obtain ⟨M,hm⟩ := good
  have he : 2*(H/2)+H%2=H := by omega
  have h := normalized_lower M (H/2) (H%2) (by omega) (by rwa [he])
  simpa [he] using h

private def rename {B : Type} [Fintype B] (e : B ≃ A) : Machine B where
  P b i j := M.P b (e i) (e j)
  init i := M.init (e i)
  read i := M.read (e i)
  nonneg b i j := M.nonneg b (e i) (e j)
  total b i := (e.sum_comp _).trans (M.total b (e i))
  initNonneg i := M.initNonneg (e i)
  initTotal := (e.sum_comp _).trans M.initTotal

private theorem rename_fit {B : Type} [Fintype B] (e : B ≃ A) {H : ℕ} (good : Fits M H) :
    Fits (rename M e) H := by
  have renamed (w : List Bool) : dist (rename M e) w = (dist M w) ∘ e := by
    induction w using List.reverseRecOn with
    | nil => rfl
    | append_singleton w b ih =>
      have hstep {D : Type} [Fintype D] (N : Machine D) :
          dist N (w++[b]) = vecMul (dist N w) (N.P b) := by simp [dist,List.foldl_append]
      rw [hstep,hstep,ih]
      funext j
      exact e.sum_comp (fun i => dist M w i * M.P b i (e j))
  intro w hn ht
  rw [renamed]
  change dotProduct ((dist M w) ∘ e) (M.read ∘ e) = _
  simpa using good w hn ht

private def atom {C : Type} [DecidableEq C] (s : C) : C → ℝ := Pi.single s 1

private def mix {C : Type} [DecidableEq C] (s t : C) (p : ℝ) : C → ℝ :=
  (1-p) • atom s + p • atom t

private theorem mix_total {C : Type} [Fintype C] [DecidableEq C] (s t : C) (p : ℝ) :
    ∑ i, mix s t p i = 1 := by
  simp [mix,atom,Pi.single_apply,Finset.sum_add_distrib]

private theorem mix_nonnegative {C : Type} [DecidableEq C] (s t : C) {p : ℝ} (hp : 0 ≤ p) (hq : p ≤ 1)
    (j : C) : 0 ≤ mix s t p j := by
  simp only [mix,Pi.add_apply,Pi.smul_apply,smul_eq_mul,atom,Pi.single_apply]
  split_ifs <;> nlinarith

private theorem mix_twice {C : Type} [DecidableEq C] (s t : C) (p x y : ℝ) :
    (1-p) • mix s t x + p • mix s t y = mix s t ((1-p)*x+p*y) := by
  ext j
  simp only [mix,Pi.add_apply,Pi.smul_apply,smul_eq_mul]
  ring

private def bit (b : Bool) : ℝ := if b then 1 else 0

private def chance (n : ℕ) (old b : Bool) : ℝ := ((n:ℝ)*bit old+bit b)/(n+1)

private theorem chance_range (n : ℕ) (old b : Bool) : 0 ≤ chance n old b ∧ chance n old b ≤ 1 := by
  constructor
  · cases old <;> cases b <;> simp [chance,bit] <;> positivity
  · apply (div_le_one (by positivity)).mpr
    cases old <;> cases b <;> simp [bit] ; positivity

private def tag {H : ℕ} (hH : 0 < H) (n : ℕ) (b : Bool) : Fin H × Bool :=
  (⟨n%H,Nat.mod_lt _ hH⟩, b)

private def reservoir {H : ℕ} (hH : 0 < H) : Machine (Fin H × Bool) where
  P b s := mix (tag hH (s.1.val+1) false) (tag hH (s.1.val+1) true) (chance s.1.val s.2 b)
  init := atom (tag hH 0 false)
  read s := bit s.2
  nonneg b s := mix_nonnegative _ _ (chance_range _ _ _).1 (chance_range _ _ _).2
  total b s := mix_total _ _ _
  initNonneg i := by simp [atom,Pi.single_apply]; split_ifs <;> norm_num
  initTotal := by simp [atom,Pi.single_apply]

private theorem reservoir_dist {H : ℕ} (hH : 0 < H) (w : List Bool) (ht : w.length ≤ H) :
    dist (reservoir hH) w = mix (tag hH w.length false) (tag hH w.length true) (mean w) := by
  induction w using List.reverseRecOn with
  | nil => simp [dist,reservoir,mix,mean]
  | append_singleton w b ih =>
    have hn : w.length < H := by simpa using ht
    have st : dist (reservoir hH) (w++[b]) =
        vecMul (dist (reservoir hH) w) ((reservoir hH).P b) := by simp [dist,List.foldl_append]
    rw [st,ih hn.le]
    simp only [mix,atom,add_vecMul,smul_vecMul,Matrix.single_one_vecMul]
    change (1-mean w) • mix _ _ (chance (w.length%H) false b) +
        mean w • mix _ _ (chance (w.length%H) true b) = _
    simp only [Nat.mod_eq_of_lt hn,List.length_append,List.length_singleton]
    have tagtime (c : Bool) : (tag hH w.length c).1.val=w.length := Nat.mod_eq_of_lt hn
    simp only [tagtime]
    rw [mix_twice]
    change mix _ _ _ = mix _ _ _
    congr 1
    cases b <;> simp [mean,chance,bit]
    all_goals by_cases hz : w.length=0
    all_goals try {have : w=[] := List.length_eq_zero_iff.mp hz; simp [this]}
    all_goals field_simp <;> ring

/-- An internal time counter and a single sampled bit give a zero-one readout
with exact expectation at all stopping lengths up to H. -/
theorem bounded_reservoir (H : ℕ) (hH : 0 < H) : BoundedReaches H (2*H) := by
  classical
  let e : Fin (2*H) ≃ Fin H × Bool := (Fintype.equivFinOfCardEq (by simp [Nat.mul_comm])).symm
  refine ⟨rename (reservoir hH) e,?_,rename_fit _ e ?_⟩
  · intro i
    change 0 ≤ bit (e i).2 ∧ bit (e i).2 ≤ 1
    cases (e i).2 <;> simp [bit]
  · intro w _ ht
    rw [reservoir_dist hH w ht]
    simp [mix,atom,add_dotProduct,smul_dotProduct,reservoir,bit,tag]

open Polynomial Finset
open SequenceOptim.Numerics.StableRadauMemory

private theorem mono_moment (k : ℕ) : moment (X^k) = 1/((k:ℝ)+1) := by
  simp [moment,integral_pow]

/-- Gaussian quadrature for uniform measure on [0,1] through degree 2m-1.
The orthogonal polynomial roots belong to the open interval. -/
theorem gaussian_moments (m : ℕ) (hm : 0 < m) :
    ∃ w q : Fin m → ℝ, (∀ i, 0 ≤ w i ∧ 0 < q i ∧ q i < 1) ∧
      ∀ k < 2*m, ∑ i, w i*q i^k = 1/((k:ℝ)+1) := by
  classical
  let H := hilbert m 1
  let y (i : Fin m) := 1/((m:ℝ)+i.val+1)
  let u := H⁻¹ *ᵥ y
  let U := ofFn m u
  let P := (X:ℝ[X])^m-U
  have hU : U.natDegree < m := ofFn_natDegree_lt hm u
  have hdeg : P.natDegree=m := by
    apply le_antisymm
    · exact (natDegree_sub_le ..).trans (by simp [hU.le])
    · apply le_natDegree_of_ne_zero
      simp [P,coeff_eq_zero_of_natDegree_lt hU]
  have hP : P ≠ 0 := by intro e; simp [e] at hdeg; omega
  have solve : H *ᵥ u = y := by
    dsimp only [u]
    rw [mulVec_mulVec,mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr (hilbert_det_ne_zero _ 1 zero_lt_one)),one_mulVec]
  have orth (k : ℕ) (hk : k < m) : moment (P*X^k) = 0 := by
    let i : Fin m := ⟨k,hk⟩
    have evalU : moment (U*X^k) = (H *ᵥ u) i := by
      simp only [U,ofFn_eq_sum_monomial,Finset.sum_mul,map_sum,←C_mul_X_pow_eq_monomial,
        smul_mul_assoc,←pow_add,←smul_eq_C_mul,map_smul,smul_eq_mul,mono_moment]
      apply Finset.sum_congr rfl
      intro j _
      change u j * (1/(((j.val+k:ℕ):ℝ)+1)) = 1/((k:ℝ)+(1+(j.val:ℝ)))*u j
      push_cast; ring
    rw [show P*X^k=X^(m+k)-U*X^k by dsimp [P]; rw [pow_add]; ring,map_sub,evalU,solve,mono_moment]
    simp [y,i]
  have zero (b : ℝ[X]) (hb : b.natDegree < m) : moment (P*b)=0 := by
    let L := moment.comp (LinearMap.mulLeft ℝ P)
    change L b=0
    rw [b.as_sum_range_C_mul_X_pow]
    simp only [←smul_eq_C_mul,map_sum,map_smul,smul_eq_mul]
    apply Finset.sum_eq_zero
    intro k hk
    have h : L (X^k)=0 := orth k (by have := Finset.mem_range.mp hk; omega)
    rw [h,mul_zero]
  obtain ⟨q,hi,hq⟩ := interior_roots_of_orthogonal m 1 P one_ne_zero hP (by simp)
    hdeg (fun b hb => by simpa using zero b hb)
  let w (i : Fin m) := moment (Lagrange.basis univ q i)
  have quad (p : ℝ[X]) (hp : p.natDegree < 2*m) : moment p = ∑ i, w i*p.eval (q i) := by
    let b := p%P
    let a := p/P
    have sp : P*a+b=p := EuclideanDomain.div_add_mod p P
    have hb : b.natDegree < m := hdeg ▸ natDegree_mod_lt p (by omega : P.natDegree ≠ 0)
    have ha : a.natDegree < m := by
      by_cases he : a=0
      · simpa [he] using hm
      have hl : P*a=p-b := by rw [←sp]; ring
      have h := natDegree_sub_le p b
      rw [←hl,natDegree_mul hP he,hdeg] at h
      omega
    have interp := Lagrange.eq_interpolate (f := b) (s := univ) hi.injOn
      (by simpa using (degree_le_natDegree (p := b)).trans_lt (by exact_mod_cast hb))
    have fb : moment b=∑ i,w i*b.eval (q i) := by
      conv_lhs => rw [interp]
      simp only [Lagrange.interpolate_apply,←smul_eq_C_mul,map_sum,map_smul,smul_eq_mul,w]
      exact Finset.sum_congr rfl fun _ _ => mul_comm ..
    rw [←sp,map_add,zero _ ha,zero_add,fb]
    exact Finset.sum_congr rfl fun i _ => by simp [(hq i).2]
  have pos (i : Fin m) : 0 ≤ w i := by
    let L := Lagrange.basis univ q i
    have hL : L.natDegree=m-1 := by simpa [L] using Lagrange.natDegree_basis hi.injOn (mem_univ i)
    have hr : 0 ≤ moment (L^2) := by
      apply intervalIntegral.integral_nonneg (by norm_num : (0:ℝ) ≤ 1)
      intro x _; simpa using sq_nonneg (L.eval x)
    rw [quad (L^2) (by rw [natDegree_pow,hL]; omega)] at hr
    have les (j : Fin m) : L.eval (q j) = if j=i then 1 else 0 := by
      by_cases e : j=i
      · subst j; simp [L,Lagrange.eval_basis_self hi.injOn]
      · simp [L,e,Lagrange.eval_basis_of_ne (Ne.symm e) (mem_univ _)]
    simpa [eval_pow,les,apply_ite,Finset.sum_ite_eq'] using hr
  exact ⟨w,q,fun i => ⟨pos i,(hq i).1⟩,fun k hk => by
    simpa [mono_moment] using (quad (X^k) (by simpa using hk)).symm⟩

private abbrev Phase (m : ℕ) := Fin m ⊕ (Fin m ⊕ Unit)
private abbrev src {m : ℕ} (i : Fin m) : Phase m := .inl i
private abbrev flag {m : ℕ} (i : Fin m) : Phase m := .inr (.inl i)
private abbrev sink (m : ℕ) : Phase m := .inr (.inr ())

private def phaseRow {m : ℕ} (q : Fin m → ℝ) (b : Bool) : Phase m → Phase m → ℝ
  | .inl i => mix (if b then flag i else sink m) (src i) (q i)
  | .inr (.inl i) => mix (sink m) (flag i) (q i)
  | .inr (.inr _) => atom (sink m)

private def phaseRead {m : ℕ} (q : Fin m → ℝ) : Phase m → ℝ
  | .inr (.inl i) => 1/(1-q i)
  | _ => 0

private def phaseMachine {m : ℕ} (w q : Fin m → ℝ) (h : ∀ i, 0 ≤ w i ∧ 0 < q i ∧ q i < 1)
    (hw : ∑ i, w i=1) : Machine (Phase m) where
  P := phaseRow q
  init := Sum.elim w (fun _ => 0)
  read := phaseRead q
  nonneg b s j := by
    rcases s with i|i|s
    · exact mix_nonnegative _ _ (h i).2.1.le (h i).2.2.le j
    · exact mix_nonnegative _ _ (h i).2.1.le (h i).2.2.le j
    · simp [phaseRow,atom,Pi.single_apply]; split_ifs <;> norm_num
  total b s := by
    rcases s with i|i|s
    · exact mix_total _ _ _
    · exact mix_total _ _ _
    · simp [phaseRow,atom,Pi.single_apply]
  initNonneg s := by rcases s with i|s; exact (h i).1; exact le_rfl
  initTotal := by simpa [Fintype.sum_sum_type] using hw

private theorem phase_src {m : ℕ} (q : Fin m → ℝ) (b : Bool) (v : Phase m → ℝ) (i : Fin m) :
    vecMul v (phaseRow q b) (src i) = v (src i)*q i := by
  cases b <;> simp [vecMul,dotProduct,Fintype.sum_sum_type,phaseRow,mix,atom,Pi.single_apply,
    mul_ite]

private theorem phase_flag {m : ℕ} (q : Fin m → ℝ) (b : Bool) (v : Phase m → ℝ) (i : Fin m) :
    vecMul v (phaseRow q b) (flag i) = v (flag i)*q i + v (src i)*(1-q i)*bit b := by
  cases b <;> simp [vecMul,dotProduct,Fintype.sum_sum_type,phaseRow,mix,atom,Pi.single_apply,
    mul_ite,eq_comm,bit,add_comm]

/-- The positive phase realization has its flagged readout strictly above one. -/
theorem phase_fit {m : ℕ} (hm : 0 < m) (w q : Fin m → ℝ)
    (h : ∀ i, 0 ≤ w i ∧ 0 < q i ∧ q i < 1)
    (mom : ∀ k < 2*m, ∑ i, w i*q i^k = 1/((k:ℝ)+1)) :
    ∃ M : Machine (Fin m ⊕ (Fin m ⊕ Unit)), Fits M (2*m) ∧
      ∀ i : Fin m, 1 < M.read (.inr (.inl i)) := by
  have hw : ∑ i, w i=1 := by simpa using mom 0 (by omega)
  let M := phaseMachine w q h hw
  refine ⟨M,?_,?_⟩
  · have law (v : List Bool) (i : Fin m) :
        dist M v (src i)=w i*q i^v.length ∧ dist M v (flag i)*q i=
          w i*(1-q i)*(v.count true:ℝ)*q i^v.length := by
      induction v using List.reverseRecOn with
      | nil => simp [dist,M,phaseMachine]
      | append_singleton v b ih =>
        have st : dist M (v++[b]) = vecMul (dist M v) (phaseRow q b) := by
          simp [M,phaseMachine,dist,List.foldl_append]
        rw [st,phase_src,phase_flag,ih.1]
        simp only [List.length_append,List.length_singleton,pow_succ,List.count_append,Nat.cast_add]
        constructor
        · ring
        · cases b <;> simp [bit,ih.2] <;> ring
    intro v hv ht
    have hn : 0 < v.length := List.length_pos_iff.mpr hv
    let k := v.length-1
    have hvk : v.length=k+1 := by dsimp [k]; omega
    have hpart (i : Fin m) : dist M v (flag i)*(1/(1-q i)) =
        (v.count true:ℝ)*(w i*q i^k) := by
      have hq := (h i).2
      have eq := (law v i).2
      rw [hvk,pow_succ] at eq
      have hq0 : 1-q i ≠ 0 := by linarith
      field_simp
      apply (mul_right_cancel₀ hq.1.ne' (b := q i))
      nlinarith
    change (∑ s, dist M v s * phaseRead q s) = mean v
    simp only [Fintype.sum_sum_type,phaseRead,mul_zero,Finset.sum_const_zero,add_zero,zero_add]
    change (∑ i, dist M v (flag i)*(1/(1-q i))) = _
    simp_rw [hpart]
    rw [←Finset.mul_sum,mom k (by omega)]
    simp [mean,hvk,div_eq_mul_inv]
  · intro i
    change 1 < 1/(1-q i)
    exact one_lt_one_div (by linarith [(h i).2.2]) (by linarith [(h i).2.1])

/-- Arbitrary real readouts attain the H+1 lower bound at every even
horizon H=2m. The marked states in the positive realization have readout >1. -/
theorem even_horizon_attained (m : ℕ) (hm : 0 < m) : Reaches (2*m) (2*m+1) := by
  obtain ⟨w,q,h,mom⟩ := gaussian_moments m hm
  obtain ⟨M,hfit,_⟩ := phase_fit hm w q h mom
  let e : Fin (2*m+1) ≃ Phase m := (Fintype.equivFinOfCardEq (by simp [Phase]; omega)).symm
  exact ⟨rename M e,rename_fit M e hfit⟩

/-- Odd horizons admit an upper bound one state above the rank lower bound. -/
theorem odd_horizon_upper (m : ℕ) : Reaches (2*m+1) (2*m+3) := by
  have h := even_horizon_attained (m+1) (by omega)
  rw [show 2*(m+1)+1=2*m+3 by ring] at h
  obtain ⟨M,hm⟩ := h
  exact ⟨M,fun w hn ht => hm w hn (by omega)⟩

/-- The lower bound and the positive realization determine the exact minimum
for every nonempty even horizon, with arbitrary real readouts. -/
theorem even_least_states (m : ℕ) (hm : 0 < m) :
    IsLeast {K : ℕ | Reaches (2*m) K} (2*m+1) :=
  ⟨even_horizon_attained m hm,fun K h => states_ge_horizon_add_one _ K h⟩

/-- At horizon one the bounded reservoir also meets the lower bound. -/
theorem one_least_states : IsLeast {K : ℕ | Reaches 1 K} 2 := by
  obtain ⟨M,_,fit⟩ := bounded_reservoir 1 (by omega)
  exact ⟨⟨M,fit⟩,fun K h => states_ge_horizon_add_one 1 K h⟩

end
end SequenceOptim.Attention.StochasticMeanStateBudget

