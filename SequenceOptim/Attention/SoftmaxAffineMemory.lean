import SequenceOptim.Attention.SoftmaxMidrangeMemory
import Mathlib.Analysis.Convex.Radon

/-!
# Sharp two-coordinate affine approximation for delayed softmax queries
-/

namespace SequenceOptim.Attention.SoftmaxAffineMemory

open SequenceOptim.Foundations.AttentionIntrinsicGauge
open SequenceOptim.Attention.SoftmaxQueryWidth
open SequenceOptim.Attention.SoftmaxAllWidths
open SequenceOptim.Attention.SoftmaxMidrangeMemory
open scoped BigOperators InnerProductSpace Topology
open Set

noncomputable section

private abbrev V (n : ℕ) := EuclideanSpace ℝ (Fin n)

private def loc {n : ℕ} (i : Fin n) : ℝ := i.val
private def edge (n : ℕ) : ℝ := 1 / ((n : ℝ)-1)

/-- Sharp uniform error for a decoder that reconstructs token i as a + i b. -/
def affineRadius (n : ℕ) : ℝ := Real.sqrt ((1-edge n*(1-edge n))/2)

/-- The affine reconstruction evaluated at a single token index. -/
def line {n : ℕ} (c : ℝ × ℝ) (i : Fin n) : ℝ := c.1 + loc i * c.2

private def contrast {n : ℕ} (i j k : Fin n) (w : ℝ) : V n :=
  w • vertex i - vertex j + (1-w) • vertex k

private theorem contrast_inner {n : ℕ} (i j k : Fin n) (w : ℝ) (v : V n) :
    inner ℝ (contrast i j k w) v = w*v i - v j + (1-w)*v k := by
  simp [contrast,inner_add_left,inner_sub_left,real_inner_smul_left,vertex,EuclideanSpace.inner_single_left]

private theorem contrast_norm {n : ℕ} {i j k : Fin n} (hij : i ≠ j) (hik : i ≠ k)
    (hjk : j ≠ k) (w : ℝ) : ‖contrast i j k w‖^2 = w^2+1+(1-w)^2 := by
  rw [← real_inner_self_eq_norm_sq,contrast_inner]
  simp [contrast,vertex,hij,Ne.symm hij,hik,Ne.symm hik,hjk,Ne.symm hjk]
  ring

private theorem grid_edge {n : ℕ} (hn : 3 ≤ n) :
    0 < edge n ∧ edge n ≤ 1/2 := by
  have h : (3:ℝ) ≤ n := by exact_mod_cast hn
  have hd : 0 < (n:ℝ)-1 := by linarith
  exact ⟨one_div_pos.mpr hd,(div_le_iff₀ hd).mpr (by linarith)⟩

private theorem radius_sq {n : ℕ} (hn : 3 ≤ n) :
    (affineRadius n)^2 = (1-edge n*(1-edge n))/2 := by
  have he := grid_edge hn
  exact Real.sq_sqrt (by nlinarith [sq_nonneg (edge n)])

private theorem loc_gap {n : ℕ} {i j : Fin n} (h : i < j) : 1 ≤ loc j-loc i := by
  have hh : i.val+1 ≤ j.val := h
  dsimp [loc]
  have hh' : (i.val:ℝ)+1 ≤ j.val := by exact_mod_cast hh
  linarith

private theorem chord_bounds {n : ℕ} (hn : 3 ≤ n) {i j k : Fin n}
    (hij : i < j) (hjk : j < k) :
    let w := (loc k-loc j)/(loc k-loc i)
    edge n ≤ w ∧ w ≤ 1-edge n := by
  have ha := loc_gap hij
  have hb := loc_gap hjk
  have hd : 0 < loc k-loc i := by linarith
  have hn' : (3:ℝ) ≤ n := by exact_mod_cast hn
  have hN : 0 < (n:ℝ)-1 := by linarith
  have hki : loc k-loc i ≤ (n:ℝ)-1 := by
    have h1 : k.val+1 ≤ n := k.isLt
    have h1' : (k.val:ℝ)+1 ≤ n := by exact_mod_cast h1
    dsimp [loc]; linarith [Nat.cast_nonneg (α:=ℝ) i.val]
  have hsmall : edge n ≤ 1 / (loc k-loc i) := one_div_le_one_div_of_le hd hki
  have hl : edge n ≤ (loc k-loc j)/(loc k-loc i) := hsmall.trans (div_le_div_of_nonneg_right hb hd.le)
  have hr : edge n ≤ (loc j-loc i)/(loc k-loc i) := hsmall.trans (div_le_div_of_nonneg_right ha hd.le)
  refine ⟨hl,?_⟩
  have hsplit : (loc k-loc j)/(loc k-loc i) + (loc j-loc i)/(loc k-loc i) = 1 := by field_simp; ring
  linarith

private theorem triple_fits {n : ℕ} (hn : 3 ≤ n) (v : V n) (hv : ‖v‖ ≤ 1)
    {i j k : Fin n} (hij : i < j) (hjk : j < k) :
    ∃ c : ℝ × ℝ, |line c i - v i| ≤ affineRadius n ∧ |line c j-v j| ≤ affineRadius n ∧
      |line c k-v k| ≤ affineRadius n := by
  let w := (loc k-loc j)/(loc k-loc i)
  have hw := chord_bounds hn hij hjk
  change edge n ≤ w ∧ w ≤ 1-edge n at hw
  let z := contrast i j k w
  have hz : ‖z‖ ≤ 2*affineRadius n := by
    apply le_of_sq_le_sq _ (mul_nonneg (by norm_num) (Real.sqrt_nonneg _))
    change ‖contrast i j k w‖^2 ≤ (2*affineRadius n)^2
    rw [mul_pow,radius_sq hn,contrast_norm hij.ne (hij.trans hjk).ne hjk.ne]
    nlinarith [mul_nonneg (sub_nonneg.mpr hw.1) (sub_nonneg.mpr hw.2)]
  let B := (v k-v i)/(loc k-loc i)
  let A := v i - loc i*B
  let R := w*v i-v j+(1-w)*v k
  have hR : |R| ≤ 2*affineRadius n := by
    change |w*v i-v j+(1-w)*v k| ≤ _
    rw [← contrast_inner]
    exact (abs_real_inner_le_norm z v).trans ((mul_le_mul_of_nonneg_left hv (norm_nonneg _)).trans (by simpa using hz))
  obtain ⟨hlo,hhi⟩ := abs_le.mp hR
  have hgap : loc k - loc i ≠ 0 := by linarith [loc_gap hij,loc_gap hjk]
  have heq : A + loc k*B = v k := by dsimp [A,B]; field_simp; ring
  have heq' : A + loc j*B = R + v j := by dsimp [A,B,R,w]; field_simp; ring
  refine ⟨(A-R/2,B),?_,?_,?_⟩ <;> dsimp [line] <;> apply abs_le.mpr <;> constructor <;> dsimp [A] at * <;> linarith

private def evaluation {n : ℕ} (i : Fin n) : (ℝ × ℝ) →ₗ[ℝ] ℝ :=
  LinearMap.fst ℝ ℝ ℝ + loc i • LinearMap.snd ℝ ℝ ℝ

private theorem feasible {n : ℕ} (hn : 3 ≤ n) (v : V n) (hv : ‖v‖ ≤ 1) :
    ∃ c : ℝ × ℝ, ∀ i, |line c i-v i| ≤ affineRadius n := by
  let F (i : Fin n) := (evaluation i) ⁻¹' Icc (v i-affineRadius n) (v i+affineRadius n)
  have hm (c : ℝ × ℝ) (i : Fin n) : c ∈ F i ↔ |line c i-v i| ≤ affineRadius n := by
    change (v i-affineRadius n ≤ line c i ∧ line c i ≤ v i+affineRadius n) ↔ _
    rw [abs_le]
    constructor <;> rintro ⟨h,h'⟩ <;> constructor <;> linarith
  have hcard : Module.finrank ℝ (ℝ × ℝ)+1 = 3 := by simp [Module.finrank_prod]
  have h : (⋂ i ∈ (Finset.univ : Finset (Fin n)), F i).Nonempty := by
    apply Convex.helly_theorem (𝕜 := ℝ) (by simpa only [hcard,Finset.card_univ,Fintype.card_fin] using hn)
      (fun i _ => (convex_Icc _ _).linear_preimage (evaluation i))
    intro J _ hJ
    rw [hcard] at hJ
    let f := J.orderIsoOfFin hJ
    obtain ⟨c,h0,h1,h2⟩ := triple_fits hn v hv (i := (f 0).val) (j := (f 1).val) (k := (f 2).val)
      (f.strictMono (by decide : (0 : Fin 3)<1)) (f.strictMono (by decide : (1 : Fin 3)<2))
    refine ⟨c,mem_iInter₂.mpr (fun i hi => ?_)⟩
    obtain ⟨t,ht⟩ := f.surjective (⟨i,hi⟩ : ↥J)
    have he : (f t).val = i := congrArg Subtype.val ht
    rw [← he,hm]
    fin_cases t <;> assumption
  obtain ⟨c,hc⟩ := h
  exact ⟨c,fun i => (hm c i).mp (mem_iInter₂.mp hc i (Finset.mem_univ i))⟩

private abbrev Pair (n : ℕ) := {p : Fin n × Fin n // p.1 < p.2}

private theorem pairNonempty {n : ℕ} (hn : 3 ≤ n) : Nonempty (Pair n) :=
  ⟨⟨(⟨0,by omega⟩,⟨1,by omega⟩),by change (0:ℕ)<1; decide⟩⟩

private def lowSlope {n : ℕ} (v : V n) (p : Pair n) :=
  (v p.val.2-v p.val.1-2*affineRadius n)/(loc p.val.2-loc p.val.1)

private def highSlope {n : ℕ} (v : V n) (p : Pair n) :=
  (v p.val.2-v p.val.1+2*affineRadius n)/(loc p.val.2-loc p.val.1)

private def slope {n : ℕ} (hn : 3 ≤ n) (v : V n) : ℝ :=
  Finset.univ.sup' (@Finset.univ_nonempty _ _ (pairNonempty hn)) (lowSlope v)

private def intercept {n : ℕ} (hn : 3 ≤ n) (v : V n) : ℝ :=
  Finset.univ.sup' ⟨⟨0,by omega⟩,Finset.mem_univ _⟩
    (fun i => v i - loc i * slope hn v - affineRadius n)

/-- Continuous coordinates encoding a best-guaranteed affine reconstruction. -/
def affineCode {n : ℕ} (hn : 3 ≤ n) (v : V n) : ℝ × ℝ := (intercept hn v,slope hn v)

private theorem continuous_slope {n : ℕ} (hn : 3 ≤ n) : Continuous (slope hn) := by
  apply Continuous.finset_sup'_apply
  intro i _
  unfold lowSlope
  fun_prop

theorem continuous_affineCode {n : ℕ} (hn : 3 ≤ n) : Continuous (affineCode hn) := by
  apply Continuous.prodMk _ (continuous_slope hn)
  apply Continuous.finset_sup'_apply
  intro i _
  have hs := continuous_slope hn
  fun_prop

private theorem slope_bounds {n : ℕ} (hn : 3 ≤ n) (v : V n) (hv : ‖v‖ ≤ 1) (p : Pair n) :
    lowSlope v p ≤ slope hn v ∧ slope hn v ≤ highSlope v p := by
  obtain ⟨c,hc⟩ := feasible hn v hv
  have hpair (u : Pair n) : lowSlope v u ≤ c.2 ∧ c.2 ≤ highSlope v u := by
    have hgap : 0 < loc u.val.2-loc u.val.1 := by linarith [loc_gap u.property]
    obtain ⟨ha,hb⟩ := abs_le.mp (hc u.val.1)
    obtain ⟨hd,he⟩ := abs_le.mp (hc u.val.2)
    dsimp [line] at ha hb hd he
    constructor
    · apply (div_le_iff₀ hgap).mpr
      linarith
    · apply (le_div_iff₀ hgap).mpr
      linarith
  exact ⟨Finset.le_sup' _ (Finset.mem_univ p),
    (Finset.sup'_le _ _ (fun u _ => (hpair u).1)).trans (hpair p).2⟩

/-- The two stored coordinates meet the uniform error at every token. -/
theorem affineCode_error {n : ℕ} (hn : 3 ≤ n) (v : V n) (hv : ‖v‖ ≤ 1) (i : Fin n) :
    |line (affineCode hn v) i - v i| ≤ affineRadius n := by
  let s := slope hn v
  have hcross (j : Fin n) : v j-loc j*s-affineRadius n ≤ v i-loc i*s+affineRadius n := by
    rcases lt_trichotomy j i with h | h | h
    · have hh := (slope_bounds hn v hv (⟨(j,i),h⟩ : Pair n)).2
      have hd : 0 < loc i-loc j := by linarith [loc_gap h]
      have hle := (le_div_iff₀ hd).mp hh
      dsimp [s,highSlope] at *
      linarith
    · subst j
      have hr : 0 ≤ affineRadius n := Real.sqrt_nonneg _
      linarith
    · have hh := (slope_bounds hn v hv (⟨(i,j),h⟩ : Pair n)).1
      have hd : 0 < loc j-loc i := by linarith [loc_gap h]
      have hle := (div_le_iff₀ hd).mp hh
      dsimp [s,lowSlope] at *
      linarith
  have hlo : v i-loc i*s-affineRadius n ≤ intercept hn v :=
    Finset.le_sup' (fun j => v j-loc j*s-affineRadius n) (Finset.mem_univ i)
  have hup : intercept hn v ≤ v i-loc i*s+affineRadius n := Finset.sup'_le _ _ (fun j _ => hcross j)
  change |intercept hn v+loc i*s-v i| ≤ _
  apply abs_le.mpr
  constructor <;> linarith


/-- Even unrestricted encoders cannot improve this error if their output is
decoded as an affine function of the token index. -/
theorem affine_decoder_floor {n : ℕ} (hn : 3 ≤ n) (S : V n → ℝ × ℝ) {ε : ℝ}
    (hS : ∀ v, ‖v‖ ≤ 1 → ∀ i, |line (S v) i-v i| ≤ ε) : affineRadius n ≤ ε := by
  let i : Fin n := ⟨0,by omega⟩
  let j : Fin n := ⟨n-2,by omega⟩
  let k : Fin n := ⟨n-1,by omega⟩
  have hij : i ≠ j := by intro h; have := congrArg Fin.val h; dsimp [i,j] at this; omega
  have hik : i ≠ k := by intro h; have := congrArg Fin.val h; dsimp [i,k] at this; omega
  have hjk : j ≠ k := by intro h; have := congrArg Fin.val h; dsimp [j,k] at this; omega
  have hn' : (3:ℝ) ≤ n := by exact_mod_cast hn
  let w := edge n
  have hw := grid_edge hn
  change 0<w ∧ w≤1/2 at hw
  let z := contrast i j k w
  have hzsq : ‖z‖^2 = w^2+1+(1-w)^2 := contrast_norm hij hik hjk w
  have hz : 0 < ‖z‖ := by nlinarith [norm_nonneg z,sq_nonneg w,sq_nonneg (1-w)]
  let v := ‖z‖⁻¹ • z
  have hv : ‖v‖ = 1 := by simp [v,norm_smul,hz.ne']
  have hiv : inner ℝ z v = ‖z‖ := by rw [real_inner_smul_right,real_inner_self_eq_norm_sq]; field_simp
  have hni : loc i = 0 := by simp [i,loc]
  have hnj : loc j = (n:ℝ)-2 := by simp [j,loc,Nat.cast_sub (by omega : 2 ≤ n)]
  have hnk : loc k = (n:ℝ)-1 := by simp [k,loc,Nat.cast_sub (by omega : 1 ≤ n)]
  have ha : w*line (S v) i-line (S v) j+(1-w)*line (S v) k = 0 := by
    simp only [line,hni,hnj,hnk,w,edge]
    have hh : (n:ℝ)-1 ≠ 0 := by linarith
    field_simp; ring
  let R (l : Fin n) := v l-line (S v) l
  have hR (l : Fin n) : |R l| ≤ ε := by simpa only [R,abs_sub_comm (v l)] using hS v hv.le l
  have heq : ‖z‖ = w*R i-R j+(1-w)*R k := by
    rw [← hiv,contrast_inner]
    dsimp [R]
    linarith
  have hbound : ‖z‖ ≤ 2*ε := by
    rw [heq]
    have hi := mul_le_mul_of_nonneg_left (abs_le.mp (hR i)).2 hw.1.le
    have hj := (abs_le.mp (hR j)).1
    have hk := mul_le_mul_of_nonneg_left (abs_le.mp (hR k)).2 (by linarith [hw.2] : 0≤1-w)
    linarith
  have hh := radius_sq hn
  change affineRadius n ^2 = (1 - w*(1-w))/2 at hh
  have hr : 0 ≤ affineRadius n := Real.sqrt_nonneg _
  have he : ‖z‖ = 2*affineRadius n := by
    apply (sq_eq_sq₀ (norm_nonneg z) (mul_nonneg (by norm_num) hr)).mp
    nlinarith only [hzsq,hh]
  linarith

/-- Exact minimax error for the affine decoder class. A globally continuous
encoder attains the same bound as an arbitrary encoder. -/
theorem affine_isLeast {n : ℕ} (hn : 3 ≤ n) :
    IsLeast {ε : ℝ | ∃ S : V n → ℝ × ℝ, Continuous S ∧
      ∀ v, ‖v‖ ≤ 1 → ∀ i, |line (S v) i-v i| ≤ ε} (affineRadius n) :=
  ⟨⟨affineCode hn,continuous_affineCode hn,affineCode_error hn⟩,
    fun _ ⟨S,_,hS⟩ => affine_decoder_floor hn S hS⟩

private def reconstructed {n : ℕ} (c : ℝ × ℝ) : V n := WithLp.toLp 2 (line c)

/-- Query-time decoding applies the true softmax row to the fitted line. -/
def affineAnswer {n : ℕ} (c : ℝ × ℝ) (q : Fin n → ℝ) : ℝ :=
  inner ℝ (freeRows n q) (reconstructed c)

private theorem affineAnswer_iff {n : ℕ} [Nonempty (Fin n)] (S : V n → ℝ × ℝ) (ε : ℝ) :
    (∀ v, ‖v‖ ≤ 1 → ∀ q, |affineAnswer (S v) q-inner ℝ (freeRows n q) v| ≤ ε) ↔
    (∀ v, ‖v‖ ≤ 1 → ∀ i, |line (S v) i-v i| ≤ ε) := by
  constructor
  · intro h v hv i
    have ht : IsClosed {p : V n | |inner ℝ p (reconstructed (S v)-v)| ≤ ε} :=
      isClosed_le (continuous_id.inner continuous_const).abs continuous_const
    have hsub : range (freeRows n) ⊆ {p : V n | |inner ℝ p (reconstructed (S v)-v)| ≤ ε} := by
      rintro _ ⟨q,rfl⟩
      simpa only [mem_setOf_eq,inner_sub_right,affineAnswer] using h v hv q
    have hh := closure_minimal hsub ht (free_vertex_in_closure i)
    change |inner ℝ (vertex i) (reconstructed (S v)-v)| ≤ ε at hh
    simpa [vertex,EuclideanSpace.inner_single_left,reconstructed] using hh
  · intro h v hv q
    let p (i : Fin n) := freeRows n q i
    have hp (i) : 0 ≤ p i := (rowSoftmax_pos (fun (x : Fin n → ℝ) j => x j) q i).le
    have hs : ∑ i, p i = 1 := rowSoftmax_sum_one (fun (x : Fin n → ℝ) j => x j) q
    have heq : affineAnswer (S v) q-inner ℝ (freeRows n q) v =
        ∑ i, p i*(line (S v) i-v i) := by
      simp only [affineAnswer,freeRows_inner,mul_sub,Finset.sum_sub_distrib]
      rfl
    rw [heq]
    calc
      _ ≤ ∑ i, |p i*(line (S v) i-v i)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, p i*ε := Finset.sum_le_sum (fun i _ => by rw [abs_mul,abs_of_nonneg (hp i)]; exact mul_le_mul_of_nonneg_left (h v hv i) (hp i))
      _ = _ := by rw [← Finset.sum_mul,hs,one_mul]

theorem free_affine_isLeast {n : ℕ} (hn : 3 ≤ n) :
    IsLeast {ε : ℝ | ∃ S : V n → ℝ × ℝ, Continuous S ∧ ∀ v, ‖v‖ ≤ 1 → ∀ q,
      |affineAnswer (S v) q-inner ℝ (freeRows n q) v| ≤ ε} (affineRadius n) := by
  letI : Nonempty (Fin n) := ⟨⟨0,by omega⟩⟩
  simpa only [affineAnswer_iff] using affine_isLeast hn

/-- Strict improvement over the exact continuous one-scalar optimum. -/
theorem affineRadius_lt_one_scalar {n : ℕ} (hn : 3 ≤ n) : affineRadius n < 1 / Real.sqrt 2 := by
  have he := grid_edge hn
  have hsq : (1 / Real.sqrt 2)^2 = (1:ℝ)/2 := by rw [div_pow,Real.sq_sqrt (by norm_num)]; norm_num
  have hp := mul_pos he.1 (by linarith [he.2] : 0 < 1-edge n)
  nlinarith [radius_sq hn,Real.sqrt_nonneg ((1-edge n*(1-edge n))/2),show 0≤1/Real.sqrt 2 by positivity]

/-- For n≥4 the exhibited nonlinear two-real encoder also beats every
two-linear-measurement encoder, even with unrestricted query-time decoding. -/
theorem affineRadius_lt_two_linear {n : ℕ} (hn : 4 ≤ n) {ε : ℝ} (h : ε ∈ rowAchievable (freeRows n) 2) :
    affineRadius n < ε := by
  have hd := (free_logits_isLeast (by omega : 0<n) 2).2 h
  have hn' : (4:ℝ) ≤ n := by exact_mod_cast hn
  have hfrac : (2:ℝ)/n ≤ 1/2 := (div_le_iff₀ (by linarith)).mpr (by linarith)
  have hsq : (1 / Real.sqrt 2)^2 = (1:ℝ)/2 := by rw [div_pow,Real.sq_sqrt (by norm_num)]; norm_num
  apply (affineRadius_lt_one_scalar (by omega : 3≤n)).trans_le
  apply le_trans _ hd
  simp only [Nat.cast_ofNat]
  apply Real.le_sqrt_of_sq_le
  linarith


end
end SequenceOptim.Attention.SoftmaxAffineMemory

