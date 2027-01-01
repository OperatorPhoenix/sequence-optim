import SequenceOptim.Attention.StochasticMeanStateBudget

/-! # Sharp odd-horizon stochastic memory through interior simplex coordinates -/
namespace SequenceOptim.Attention.OddStochasticMeanBudget
open StochasticMeanStateBudget FiniteStateUniformAttention
open SequenceOptim.Numerics.StableRadauMemory
open scoped BigOperators Interval
open Polynomial Finset Set Matrix MeasureTheory
noncomputable section

private theorem power_moment (k : ℕ) : moment (X^k) = 1/((k:ℝ)+1) := by
  simp [moment,integral_pow]

private theorem positive_moment {p : ℝ[X]} (hp : p ≠ 0)
    (hn : ∀ x ∈ Ioo (0:ℝ) 1, 0 ≤ p.eval x) : 0 < moment p := by
  have hex : ∃ x ∈ Ioo (0:ℝ) 1, p.eval x ≠ 0 := by
    by_contra! h
    exact hp (p.eq_zero_of_infinite_isRoot ((Set.Ioo_infinite (by norm_num : (0:ℝ)<1)).mono h))
  obtain ⟨c,hc,hcn⟩ := hex
  have hclos (x : ℝ) (hx : x ∈ Icc (0:ℝ) 1) : 0 ≤ p.eval x := by
    apply le_on_closure hn continuousOn_const p.continuous.continuousOn
    rwa [closure_Ioo (by norm_num : (0:ℝ) ≠ 1)]
  have he := intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt
    (by norm_num : (0:ℝ)<1) continuousOn_const p.continuous.continuousOn
    (fun x hx => hclos x ⟨hx.1.le,hx.2⟩) ⟨c,⟨hc.1.le,hc.2.le⟩,lt_of_le_of_ne (hn c hc) hcn.symm⟩
  simpa [moment] using he

private theorem moment_ofFn {m : ℕ} (a : ℝ[X]) (c : Fin m → ℝ) :
    moment (a*ofFn m c) = ∑ i, c i*moment (a*X^i.val) := by
  let F := moment.comp (LinearMap.mulLeft ℝ a)
  change F (ofFn m c) = _
  simp only [ofFn_eq_sum_monomial,←C_mul_X_pow_eq_monomial,←smul_eq_C_mul,map_sum,
    map_smul,smul_eq_mul]
  rfl

/-- Interior roots for quadrature with a prescribed endpoint at 1. -/
theorem endpoint_nodes (m : ℕ) (hm : 0 < m) : ∃ (q : Fin m → ℝ) (P : ℝ[X]),
    Function.Injective q ∧ (∀ i, 0 < q i ∧ q i < 1 ∧ P.eval (q i) = 0) ∧
    P.natDegree=m ∧ ∀ b : ℝ[X], b.natDegree < m → moment ((1-X)*P*b)=0 := by
  classical
  let W : ℝ[X] := 1-X
  have hw : W ≠ 0 := by intro he; have := congrArg (Polynomial.eval 0) he; simp [W] at this
  let G : Matrix (Fin m) (Fin m) ℝ := Matrix.of (fun i j => moment ((W*X^i.val)*X^j.val))
  have pair (i : Fin m) (c : Fin m → ℝ) :
      moment ((W*X^i.val)*ofFn m c) = (G *ᵥ c) i := by
    rw [moment_ofFn]
    exact Finset.sum_congr rfl fun j _ => mul_comm ..
  have invert : IsUnit G := by
    apply Matrix.linearIndependent_cols_iff_isUnit.mp
    apply Matrix.mulVec_injective_iff.mp
    change Function.Injective G.mulVecLin
    apply LinearMap.ker_eq_bot.mp
    rw [Matrix.ker_mulVecLin_eq_bot_iff]
    intro c hc
    let U := ofFn m c
    have zero (i : Fin m) : moment ((W*U)*X^i.val)=0 := by
      rw [show (W*U)*X^i.val=(W*X^i.val)*ofFn m c by dsimp [U];ring,pair,hc]; rfl
    have z : moment ((W*U)*U)=0 := by
      change moment ((W*U)*ofFn m c)=0
      rw [moment_ofFn]
      simp [zero]
    have u0 : U=0 := by
      by_contra hu
      have hp := positive_moment (mul_ne_zero (mul_ne_zero hw hu) hu)
        (fun x hx => by simp only [W,eval_mul,eval_sub,eval_one,eval_X]; nlinarith [mul_nonneg (sub_nonneg.mpr hx.2.le) (sq_nonneg (U.eval x))])
      linarith
    funext i
    have h := congrArg (fun p : ℝ[X] => p.coeff i.val) u0
    simpa [U,ofFn_coeff_eq_val_of_lt c i.isLt] using h
  let y (i : Fin m) := moment ((W*X^i.val)*X^m)
  let c := G⁻¹ *ᵥ y
  let U := ofFn m c
  let P := X^m-U
  have hU : U.natDegree < m := ofFn_natDegree_lt hm c
  have deg : P.natDegree=m := by
    apply le_antisymm ((natDegree_sub_le ..).trans (by simp [hU.le]))
    apply le_natDegree_of_ne_zero
    simp [coeff_eq_zero_of_natDegree_lt hU]
  have hP : P≠0 := by intro h; simp [h] at deg; omega
  have solved : G *ᵥ c=y := by
    dsimp only [c]; rw [mulVec_mulVec,mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).mp invert),one_mulVec]
  have ortho (b : ℝ[X]) (hb : b.natDegree < m) : moment (W*P*b)=0 := by
    let F := moment.comp (LinearMap.mulLeft ℝ (W*P))
    change F b=0
    rw [b.as_sum_range_C_mul_X_pow]
    simp only [←smul_eq_C_mul,map_sum,map_smul,smul_eq_mul]
    apply Finset.sum_eq_zero
    intro k hk
    let i : Fin m := ⟨k,by have := Finset.mem_range.mp hk; omega⟩
    have h : F (X^k)=0 := by
      change moment (W*P*X^k)=0
      rw [show W*P*X^k=(W*X^i.val)*X^m-(W*X^i.val)*ofFn m c by dsimp [i,P,U]; ring,map_sub,pair,solved,sub_self]
    rw [h,mul_zero]
  obtain ⟨q,hq,r⟩ := interior_roots_of_orthogonal m W P hw hP
    (fun x hx => by simp only [W,eval_sub,eval_one,eval_X]; linarith [hx.2]) deg ortho
  exact ⟨q,P,hq,fun i => ⟨(r i).1.1,(r i).1.2,(r i).2⟩,deg,ortho⟩

private theorem quadrature_polys {N : ℕ} (w q : Fin N → ℝ)
    (mom : ∀ k < 2*N, ∑ i, w i*q i^k = 1/((k:ℝ)+1))
    (p : ℝ[X]) (hp : p.natDegree < 2*N) : moment p = ∑ i, w i*p.eval (q i) := by
  let F : ℝ[X] →ₗ[ℝ] ℝ := ∑ i, w i • leval (q i)
  have eqv : moment p=F p := by
    rw [p.as_sum_range_C_mul_X_pow]
    simp only [←smul_eq_C_mul,map_sum,map_smul,smul_eq_mul]
    apply Finset.sum_congr rfl
    intro k hk
    have h := mom k (by have := Finset.mem_range.mp hk; omega)
    simp [F,LinearMap.sum_apply,leval,power_moment,← h]
  simpa [F,LinearMap.sum_apply,leval] using eqv

/-- Separate interpolation coordinates before and after a selected input one.
The constant source mode is outside the displayed summation over source nodes. -/
theorem insertion_modes (m : ℕ) (hm : 0 < m) :
    ∃ (s : Fin m → ℝ) (q d : Fin (m+1) → ℝ) (C : Fin m → Fin (m+1) → ℝ),
      (∀ i, 0 < s i ∧ s i < 1) ∧ (∀ j, 0 < q j ∧ q j < 1) ∧
      ∀ a b : ℕ, a+b ≤ 2*m →
        ∑ j, (d j + ∑ i, C i j*s i^a)*q j^b=1/((a:ℝ)+b+1) := by
  classical
  obtain ⟨s,P,hs,hsP,deg,orth⟩ := endpoint_nodes m hm
  obtain ⟨w,q,hq,fit⟩ := gaussian_moments (m+1) (by omega)
  let S : Fin (m+1) → ℝ := Fin.cons (1:ℝ) s
  have hS : Function.Injective S := Fin.cons_injective_iff.mpr
    ⟨fun ⟨i,hi⟩ => (hsP i).2.1.ne hi,hs⟩
  let W : ℝ[X] := 1-X
  let V := W*P
  have dW : W.natDegree=1 := by
    change (1-(X:ℝ[X])).natDegree=1
    rw [natDegree_sub_eq_right_of_natDegree_lt (by simp)]; simp
  have wne : W ≠ 0 := by intro e; simp [e] at dW
  have pne : P ≠ 0 := by intro e; simp [e] at deg; omega
  have dV : V.natDegree=m+1 := by dsimp only [V]; rw [natDegree_mul wne pne,dW,deg]; omega
  have van (i : Fin (m+1)) : V.eval (S i)=0 := by
    refine Fin.cases ?_ (fun j => ?_) i
    · simp [V,W,S]
    · simp [V,S,(hsP j).2.2]
  let basis (i : Fin (m+1)) := Lagrange.basis univ S i
  let d (j : Fin (m+1)) := w j*(basis 0).eval (q j)
  let C (i : Fin m) (j : Fin (m+1)) := w j*(basis i.succ).eval (q j)
  refine ⟨s,q,d,C,fun i => ⟨(hsP i).1,(hsP i).2.1⟩,fun j => (hq j).2,?_⟩
  intro a b hab
  let R := X^a % V
  let A := X^a / V
  have sp : V*A+R=X^a := EuclideanDomain.div_add_mod _ _
  have dr : R.natDegree < m+1 := dV ▸ natDegree_mod_lt _ (by omega : V.natDegree ≠ 0)
  have hdeg (ha : A ≠ 0) : m+1+A.natDegree ≤ a := by
    have he : V*A=X^a-R := by rw [←sp];ring
    have h := natDegree_sub_le ((X:ℝ[X])^a) R
    rw [←he,natDegree_mul (mul_ne_zero wne pne) ha,dV,natDegree_X_pow] at h
    omega
  have rle : R.natDegree ≤ a := by
    by_cases ha : A=0
    · have h : R=X^a := by simpa [ha] using sp
      simp [h]
    · have := hdeg ha; omega
  have orthR : moment (V*A*X^b)=0 := by
    by_cases ha : A=0
    · simp [ha]
    · rw [mul_assoc]
      apply orth
      have := natDegree_mul_le (p := A) (q := (X:ℝ[X])^b)
      rw [natDegree_X_pow] at this
      have := hdeg ha
      omega
  have integ : moment (R*X^b)=1/((a:ℝ)+b+1) := by
    have h := power_moment (a+b)
    rw [pow_add,←sp,add_mul,map_add,orthR,zero_add] at h
    simpa using h
  have rnode (i : Fin (m+1)) : R.eval (S i)=S i^a := by
    have h := congrArg (Polynomial.eval (S i)) sp
    simpa [van] using h
  have intR := Lagrange.eq_interpolate (f := R) (s := univ) hS.injOn
    (by simpa using (degree_le_natDegree (p := R)).trans_lt (by exact_mod_cast dr))
  have evalR (j : Fin (m+1)) : w j*R.eval (q j) = d j + ∑ i,C i j*s i^a := by
    conv_lhs => rw [intR]
    simp only [Lagrange.interpolate_apply,eval_finsetSum,eval_mul,eval_C,rnode]
    rw [Fin.sum_univ_succ,mul_add,Finset.mul_sum]
    simp only [S,Fin.cons_zero,Fin.cons_succ,one_pow,one_mul,d,C,basis]
    congr 1
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [←integ,quadrature_polys w q fit _ (by have := natDegree_mul_le (p := R) (q := (X:ℝ[X])^b); rw [natDegree_X_pow] at this; omega)]
  apply Finset.sum_congr rfl
  intro j _
  rw [←evalR,eval_mul,eval_pow,eval_X,mul_assoc]

private abbrev Ax (m : ℕ) := Fin m ⊕ Fin (m+1)
private abbrev States (m : ℕ) := Option (Ax m)

private def complete {I : Type} [Fintype I] (v : I → ℝ) : Option I → ℝ
  | none => 1-∑ i,v i
  | some i => v i

private theorem sum_complete {I : Type} [Fintype I] (v : I → ℝ) : ∑ s, complete v s=1 := by
  rw [Fintype.sum_option]; dsimp [complete]; ring

private theorem positive_scale {T : Type} [Fintype T] (p z : T → ℝ) (hp : ∀ t, 0 < p t) :
    ∃ ε : ℝ, 0 < ε ∧ ∀ t, 0 < p t + ε*z t := by
  classical
  let L := ∑ t, |z t|/p t
  have hl : 0 ≤ L := Finset.sum_nonneg (fun t _ => by positivity [hp t])
  let ε := 1/(L+1)
  have he : 0 < ε := by dsimp [ε]; positivity
  refine ⟨ε,he,fun t => ?_⟩
  have single : |z t|/p t ≤ L := Finset.single_le_sum (f := fun t => |z t|/p t) (fun t _ => by positivity [hp t]) (mem_univ t)
  have ratio := (div_le_iff₀ (hp t)).mp single
  have strict : ε*|z t| < p t := by
    change 1/(L+1)*|z t| < p t
    rw [one_div_mul_eq_div]
    apply (div_lt_iff₀ (by positivity)).mpr
    nlinarith [hp t]
  have hz := mul_le_mul_of_nonneg_left (neg_abs_le (z t)) he.le
  linarith

private def ones {I : Type} : I → ℝ := fun _ => 1

private def indicator {I : Type} [DecidableEq I] (i : I) : I → ℝ := Pi.single i 1

private def bit (b : Bool) : ℝ := if b then 1 else 0

private def coupled {m : ℕ} (β : ℝ) (d : Fin (m+1) → ℝ) (C : Fin m → Fin (m+1) → ℝ)
    (j : Fin (m+1)) : States m → ℝ :=
  d j • ones + ∑ i, (C i j/β) • (indicator (some (.inl i)) - β • ones)

private def deltaCol {m : ℕ} (β : ℝ) (d : Fin (m+1) → ℝ) (C : Fin m → Fin (m+1) → ℝ)
    (b : Bool) : Ax m → States m → ℝ
  | .inl _ => 0
  | .inr j => bit b • coupled β d C j

private def baseCol {I : Type} [DecidableEq I] (decay : I → ℝ) (β : ℝ) (i : I) : Option I → ℝ :=
  ((1-decay i)*β) • ones + decay i • indicator (some i)

private def zeroRow {I : Type} [Fintype I] [DecidableEq I] (decay : I → ℝ) (β : ℝ)
    (s : Option I) := complete (fun i => baseCol decay β i s)

private def deltaRow {m : ℕ} (β : ℝ) (d : Fin (m+1) → ℝ) (C : Fin m → Fin (m+1) → ℝ)
    (b : Bool) (s : States m) : States m → ℝ
  | some i => deltaCol β d C b i s
  | none => -∑ i,deltaCol β d C b i s

private def seed {m : ℕ} (β : ℝ) : States m → ℝ := complete (Sum.elim (fun _ => 2*β) (fun _ => β))

private theorem base_exists {m : ℕ} (decay : Ax m → ℝ) (hn : ∀ i, 0 ≤ decay i ∧ decay i < 1) :
    ∃ β : ℝ, 0 < β ∧ (∀ s t, 0 < zeroRow decay β s t) ∧ ∀ s, 0 ≤ seed (m := m) β s := by
  classical
  let n := Fintype.card (Ax m)
  obtain ⟨b,hb,small⟩ := positive_scale (fun i : Ax m => 1-decay i) (fun _ => -(2*((n:ℝ)+1)))
    (fun i => sub_pos.mpr (hn i).2)
  have shrink (i : Ax m) : decay i+2*((n:ℝ)+1)*b < 1 := by linarith [small i]
  have unit : 2*((n:ℝ)+1)*b < 1 := by
    let i : Ax m := .inr 0
    linarith [shrink i,(hn i).1]
  refine ⟨b,hb,?_,?_⟩
  · intro s t
    cases t with
    | some j =>
      change 0 < (1-decay j)*b*1 + decay j*indicator (some j) s
      have hi : 0 ≤ indicator (some j) s := by simp [indicator,Pi.single_apply]; split_ifs <;> norm_num
      nlinarith [mul_pos (sub_pos.mpr (hn j).2) hb,mul_nonneg (hn j).1 hi]
    | none =>
      change 0 < 1-∑ i,baseCol decay b i s
      have hsum : ∑ i,(1-decay i)*b ≤ n*b := by
        calc ∑ i,(1-decay i)*b ≤ ∑ _i : Ax m,b := Finset.sum_le_sum (fun i _ => by nlinarith [mul_nonneg (hn i).1 hb.le])
             _ = n*b := by simp [n]
      simp only [baseCol,Pi.add_apply,Pi.smul_apply,smul_eq_mul,ones,mul_one,Finset.sum_add_distrib]
      simp only [Fintype.sum_sum_type] at hsum
      cases s with
      | none => simp [indicator]; nlinarith [mul_nonneg (Nat.cast_nonneg n) hb.le]
      | some j => simp [indicator,Pi.single_apply]; nlinarith [shrink j,mul_nonneg (Nat.cast_nonneg n) hb.le]
  · intro s
    cases s with
    | none =>
      change 0 ≤ 1-∑ i : Ax m,Sum.elim (fun _ => 2*b) (fun _ => b) i
      have h : ∑ i : Ax m,Sum.elim (fun _ => 2*b) (fun _ => b) i ≤ ∑ _i : Ax m,2*b := by
        apply Finset.sum_le_sum
        intro i _; cases i <;> dsimp <;> linarith
      simp only [Finset.sum_const,Finset.card_univ,nsmul_eq_mul] at h
      change _ ≤ n*(2*b) at h
      nlinarith
    | some i => cases i <;> dsimp [seed,complete] <;> positivity

private def expected {I : Type} [Fintype I] (v : I → ℝ) : (I → ℝ) →ₗ[ℝ] ℝ :=
  dotProductBilin ℝ ℝ v

private theorem expect_one {I : Type} [Fintype I] {v : I → ℝ} (hv : ∑ i,v i=1) :
    expected v ones=1 := by simpa [expected,dotProduct,ones] using hv

private theorem expect_ind {I : Type} [Fintype I] [DecidableEq I] (v : I → ℝ) (s : I) :
    expected v (indicator s)=v s := by simp [expected,indicator]

private theorem total_dist {I : Type} [Fintype I] (M : Machine I) (w : List Bool) : ∑ i, StochasticMeanStateBudget.dist M w i=1 := by
  induction w using List.reverseRecOn with
  | nil => exact M.initTotal
  | append_singleton w b ih =>
    change ∑ i, (w++[b]).foldl (fun q c => vecMul q (M.P c)) M.init i = 1
    simp only [List.foldl_append,List.foldl_cons,List.foldl_nil,vecMul,dotProduct]
    rw [Finset.sum_comm]
    simp only [←Finset.mul_sum,M.total,mul_one]
    exact ih

private theorem realize_modes {m : ℕ} (s : Fin m → ℝ) (q d : Fin (m+1) → ℝ)
    (C : Fin m → Fin (m+1) → ℝ) (hs : ∀ i, 0 < s i ∧ s i < 1)
    (hq : ∀ j, 0 < q j ∧ q j < 1)
    (mom : ∀ a b : ℕ, a+b ≤ 2*m →
      ∑ j, (d j+∑ i,C i j*s i^a)*q j^b=1/((a:ℝ)+b+1)) :
    ∃ M : Machine (States m), Fits M (2*m+1) ∧ ∀ b i j, 0 < M.P b i j := by
  classical
  let decay := Sum.elim s q
  have decayBounds (i : Ax m) : 0 ≤ decay i ∧ decay i < 1 := by
    cases i with
    | inl i => exact ⟨(hs i).1.le,(hs i).2⟩
    | inr j => exact ⟨(hq j).1.le,(hq j).2⟩
  obtain ⟨β,hβ,hbase,hseed⟩ := base_exists decay decayBounds
  let Z := deltaRow β d C
  obtain ⟨ε,hε,positive⟩ := positive_scale
    (fun t : Bool × States m × States m => zeroRow decay β t.2.1 t.2.2)
    (fun t => Z t.1 t.2.1 t.2.2) (fun t => hbase _ _)
  let R : States m → ℝ := (1/ε) • (∑ j : Fin (m+1), (indicator (some (.inr j)) - β • ones))
  let M : Machine (States m) := {
    P := fun b i j => zeroRow decay β i j+ε*Z b i j
    init := seed β
    read := R
    nonneg := fun b i j => (positive (b,i,j)).le
    total := by
      intro b i
      have z : ∑ j,Z b i j=0 := by rw [Fintype.sum_option]; dsimp [Z,deltaRow]; ring
      rw [Finset.sum_add_distrib,←Finset.mul_sum,z,mul_zero,add_zero]
      exact sum_complete _
    initNonneg := hseed
    initTotal := sum_complete _ }
  refine ⟨M,?_,fun b i j => positive (b,i,j)⟩
  have upd (v : List Bool) (b : Bool) (i : Ax m) :
      StochasticMeanStateBudget.dist M (v++[b]) (some i) =
      (1-decay i)*β + decay i*StochasticMeanStateBudget.dist M v (some i) + ε*expected (StochasticMeanStateBudget.dist M v) (deltaCol β d C b i) := by
    have hv := total_dist M v
    change (v++[b]).foldl (fun z c => vecMul z (M.P c)) M.init (some i) = _
    simp only [List.foldl_append,List.foldl_cons,List.foldl_nil]
    change expected (StochasticMeanStateBudget.dist M v) (baseCol decay β i + ε • deltaCol β d C b i) = _
    simp [baseCol,map_add,map_smul,smul_eq_mul,expect_one hv,expect_ind]
  have pre (v : List Bool) (i : Fin m) : StochasticMeanStateBudget.dist M v (some (.inl i)) = β+β*s i^v.length := by
    induction v using List.reverseRecOn with
    | nil => simp [StochasticMeanStateBudget.dist,M,seed,complete,two_mul]
    | append_singleton v b ih =>
      rw [upd,ih]
      simp [deltaCol,decay,pow_succ]
      ring
  let F (v : List Bool) (j : Fin (m+1)) := (StochasticMeanStateBudget.dist M v (some (.inr j))-β)/ε
  have post (v : List Bool) (b : Bool) (j : Fin (m+1)) :
      F (v++[b]) j= q j*F v j + bit b*(d j + ∑ i,C i j*s i^v.length) := by
    have hv := total_dist M v
    have e : expected (StochasticMeanStateBudget.dist M v) (deltaCol β d C b (.inr j)) =
        bit b*(d j + ∑ i,C i j*s i^v.length) := by
      simp only [deltaCol,coupled,map_smul,map_add,map_sum,map_sub,expect_one hv,expect_ind,pre,
        smul_eq_mul,mul_one]
      congr 2
      apply Finset.sum_congr rfl
      intro i _
      field_simp
      ring
    dsimp only [F]
    rw [upd,e]
    change ((1-q j)*β + q j*StochasticMeanStateBudget.dist M v (some (.inr j)) + _ - β)/ε=_
    field_simp
    ring
  have future (v : List Bool) (t : ℕ) (ht : v.length+t ≤ 2*m+1) :
      ∑ j,F v j*q j^t = (v.count true:ℝ)/(v.length+t) := by
    induction v using List.reverseRecOn generalizing t with
    | nil => simp [F,StochasticMeanStateBudget.dist,M,seed,complete]
    | append_singleton v b ih =>
      have hh : v.length+t ≤ 2*m := by simp at ht; omega
      have old := ih (t+1) (by omega)
      have equal : (∑ j, F (v++[b]) j*q j^t) =
          (∑ j, F v j*q j^(t+1)) + bit b*(∑ j,(d j+∑ i,C i j*s i^v.length)*q j^t) := by
        rw [Finset.mul_sum,←Finset.sum_add_distrib]
        apply Finset.sum_congr rfl
        intro j _
        rw [post,pow_succ]
        ring
      rw [equal,old,mom _ _ hh]
      cases b <;> simp [bit] <;> ring_nf
  intro v _ ht
  have hx := future v 0 (by simpa using ht)
  change expected (StochasticMeanStateBudget.dist M v) R=mean v
  simp only [R,map_smul,map_sum,map_sub,expect_ind,expect_one (total_dist M v),smul_eq_mul,mul_one]
  rw [Finset.mul_sum]
  simpa [F,mean,div_eq_mul_inv,mul_comm] using hx

private theorem renumber {I : Type} [Fintype I] {K H : ℕ} (e : Fin K ≃ I) (M : Machine I)
    (h : Fits M H) (hpos : ∀ b i j, 0 < M.P b i j) :
    ∃ N : Machine (Fin K), Fits N H ∧ ∀ b i j, 0 < N.P b i j := by
  let N : Machine (Fin K) := {
    P b i j := M.P b (e i) (e j)
    init i := M.init (e i)
    read i := M.read (e i)
    nonneg b i j := M.nonneg b (e i) (e j)
    total b i := (e.sum_comp _).trans (M.total b (e i))
    initNonneg i := M.initNonneg (e i)
    initTotal := (e.sum_comp _).trans M.initTotal }
  have renamed (v : List Bool) : StochasticMeanStateBudget.dist N v = (StochasticMeanStateBudget.dist M v) ∘ e := by
    induction v using List.reverseRecOn with
    | nil => rfl
    | append_singleton v b ih =>
      have step {D : Type} [Fintype D] (L : Machine D) :
          StochasticMeanStateBudget.dist L (v++[b])=vecMul (StochasticMeanStateBudget.dist L v) (L.P b) := by simp [StochasticMeanStateBudget.dist,List.foldl_append]
      rw [step,step,ih]
      funext j
      exact e.sum_comp (fun i => StochasticMeanStateBudget.dist M v i*M.P b i (e j))
  refine ⟨N,fun w hw ht => ?_,fun b i j => hpos b (e i) (e j)⟩
  rw [renamed]
  change dotProduct ((StochasticMeanStateBudget.dist M w) ∘ e) (M.read ∘ e) = _
  simpa using h w hw ht

/-- At positive odd horizons above one, every transition can be strictly positive. -/
theorem odd_positive_attained (m : ℕ) (hm : 0 < m) :
    ∃ N : Machine (Fin (2*m+2)), Fits N (2*m+1) ∧ ∀ b i j, 0 < N.P b i j := by
  obtain ⟨s,q,d,C,hs,hq,fit⟩ := insertion_modes m hm
  obtain ⟨M,hM,hpos⟩ := realize_modes s q d C hs hq fit
  exact renumber (Fintype.equivFinOfCardEq (by simp [States,Ax];omega)).symm M hM hpos

/-- A normalized finite-state machine attains the lower bound at every odd horizon. -/
theorem odd_horizon_attained (m : ℕ) : Reaches (2*m+1) (2*m+2) := by
  by_cases hm : m=0
  · subst m; simpa using one_least_states.1
  obtain ⟨M,h,_⟩ := odd_positive_attained m (Nat.pos_of_ne_zero hm)
  exact ⟨M,h⟩

/-- At every positive design horizon H the exact minimum is H+1 states. -/
theorem least_states (H : ℕ) (hp : 0 < H) : IsLeast {K : ℕ | Reaches H K} (H+1) := by
  refine ⟨?_,fun K h => states_ge_horizon_add_one H K h⟩
  rcases Nat.mod_two_eq_zero_or_one H with hi|hi
  · have hH : H=2*(H/2) := by omega
    have h := even_horizon_attained (H/2) (by omega)
    rwa [←hH] at h
  · have hH : H=2*(H/2)+1 := by omega
    have h := odd_horizon_attained (H/2)
    rw [←hH,show 2*(H/2)+2=H+1 by omega] at h
    exact h

/-- A signed change starting at a zero off-diagonal entry leaves the
stochastic simplex for every positive scale. -/
theorem outward_zero_entry (ε : ℝ) (h : 0 < ε) : ¬ 0 ≤ (0:ℝ)+ε*(-1) := by linarith


private theorem has_negative {I : Type} [Fintype I] (p u r : I → ℝ) (hp : ∀ i, 0 < p i)
    (hu : ∀ i, 0 ≤ u i) (hz : ∑ i, p i*r i=0) (hpos : 0 < ∑ i,u i*r i) :
    ∃ i, r i < 0 := by
  by_contra! nonneg
  obtain ⟨j,_,hj⟩ := (Finset.sum_pos_iff_of_nonneg (s := Finset.univ)
    (f := fun i => u i*r i) (fun i _ => mul_nonneg (hu i) (nonneg i))).mp hpos
  have hr : 0 < r j := by by_contra! h; exact (not_lt_of_ge (mul_nonpos_of_nonneg_of_nonpos (hu j) h)) hj
  have he := Finset.single_le_sum (s := Finset.univ) (f := fun i => p i*r i)
    (fun i _ => mul_nonneg (hp i).le (nonneg i)) (mem_univ j)
  linarith [mul_pos (hp j) hr]

/-- Strictly positive transitions and exact expectations at the two singleton
words force outputs on both sides of the interval [0,1]. -/
theorem strict_rows_force_signed {I : Type} [Fintype I] (M : Machine I) (H : ℕ) (hH : 0 < H)
    (hp : ∀ b i j, 0 < M.P b i j) (fit : Fits M H) :
    (∃ i, M.read i < 0) ∧ ∃ j, 1 < M.read j := by
  classical
  let p (b : Bool) := StochasticMeanStateBudget.dist M [b]
  have ht (b : Bool) : ∑ i,p b i=1 := total_dist M _
  have pp (b : Bool) (j : I) : 0 < p b j := by
    obtain ⟨i,_,hi⟩ := (Finset.sum_pos_iff_of_nonneg (s := Finset.univ) (f := M.init)
      (fun k _ => M.initNonneg k)).mp (M.initTotal ▸ (by norm_num : (0:ℝ)<1))
    change 0 < ∑ k,M.init k*M.P b k j
    exact Finset.sum_pos' (fun k _ => mul_nonneg (M.initNonneg k) (hp _ _ _).le)
      ⟨i,mem_univ _,mul_pos hi (hp _ _ _)⟩
  have ez : ∑ i,p false i * M.read i=0 := by simpa [p,mean,dotProduct] using fit [false] (by simp) (by change 1 ≤ H; omega)
  have eo : ∑ i,p true i * M.read i=1 := by simpa [p,mean,dotProduct] using fit [true] (by simp) (by change 1 ≤ H; omega)
  refine ⟨has_negative _ _ _ (pp false) (fun i => (pp true i).le) ez (by rw [eo];norm_num),?_⟩
  obtain ⟨i,hi⟩ := has_negative (p true) (p false) (fun i => 1-M.read i)
    (pp true) (fun i => (pp false i).le)
    (by simp only [mul_sub,mul_one,Finset.sum_sub_distrib,ht,eo,sub_self])
    (by simp only [mul_sub,mul_one,Finset.sum_sub_distrib,ht,ez]; norm_num)
  exact ⟨i,by linarith⟩

end
end SequenceOptim.Attention.OddStochasticMeanBudget

