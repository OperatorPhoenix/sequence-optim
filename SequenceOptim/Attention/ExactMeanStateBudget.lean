import SequenceOptim.Attention.FiniteStateUniformAttention
import Mathlib.Data.Nat.Totient

/-! # The exact number of persistent states needed by the empirical binary mean

The initial state has no constrained readout before the first symbol. The
machine sees no external clock, and every nonempty prefix through H may stop.
-/
namespace SequenceOptim.Attention.ExactMeanStateBudget
open FiniteStateUniformAttention
open scoped BigOperators
noncomputable section

/-- Feasibility with K labeled states, including an initial state. -/
def Admits (H K : ℕ) (δ : ℝ) : Prop :=
  ∃ (f : Fin K → Bool → Fin K) (s : Fin K) (r : Fin K → ℝ),
    ∀ w : List Bool, w ≠ [] → w.length ≤ H → |r (w.foldl f s) - mean w| ≤ δ

/-- The count for H≥2. The exceptional horizons zero and one are treated separately. -/
def budget (H : ℕ) := H*(H+1)/2 + H.totient - 1

private abbrev Interior (H : ℕ) := (i : Fin (H-1)) × Fin (i.val+2)
private abbrev Primitive (H : ℕ) := ↥((Finset.range H).filter (Nat.Coprime H))
private abbrev Key (H : ℕ) := Interior H ⊕ Primitive H

private def interior {H : ℕ} (n k : ℕ) (hn : 0 < n) (hnH : n < H) (hk : k ≤ n) : Interior H :=
  ⟨⟨n-1,by omega⟩,⟨k,by change k < n-1+2; omega⟩⟩

private def dataOf {H : ℕ} : Key H → ℕ × ℕ
  | .inl p => (p.1.val+1,p.2.val)
  | .inr k => (H,k.val)

private def valOf {H : ℕ} (x : Key H) : ℝ := ((dataOf x).2 : ℝ)/(dataOf x).1

private theorem interior_data_inj {H : ℕ} {a b : Interior H}
    (h : (a.1.val+1,a.2.val) = (b.1.val+1,b.2.val)) : a = b := by
  obtain ⟨i,j⟩ := a
  obtain ⟨k,l⟩ := b
  have hi : i = k := by apply Fin.ext; have := congrArg Prod.fst h; simpa using this
  subst k
  have hj : j = l := by apply Fin.ext; exact congrArg Prod.snd h
  subst l; rfl

private theorem key_card (H : ℕ) (hH : 2 ≤ H) : Fintype.card (Key H) = budget H := by
  have hp : Fintype.card (Primitive H) = H.totient := by
    rw [Nat.totient_eq_card_coprime]; exact Fintype.card_coe _
  have hi : Fintype.card (Interior H) + 1 = H*(H+1)/2 := by
    obtain ⟨n,rfl⟩ := Nat.exists_eq_add_of_le hH
    simp only [Fintype.card_sigma, Fintype.card_fin]
    rw [Fin.sum_univ_eq_sum_range (fun i => i+2)]
    have gauss (z : ℕ) : ((∑ i ∈ Finset.range z, (i+2))+1)*2 = (z+1)*(z+2) := by
      induction z with
      | zero => simp
      | succ z ih => rw [Finset.sum_range_succ]; nlinarith
    rw [show 2+n-1=n+1 by omega]
    have eq := gauss (n+1)
    have he : ((∑ i ∈ Finset.range (n+1), (i+2))+1)*2 = (2+n)*(2+n+1) := by nlinarith
    omega
  rw [Fintype.card_sum,hp,budget]
  omega

private theorem new_fraction {H n k j : ℕ} (hn : 0 < n) (hlt : n < H)
    (cop : H.Coprime k) : (k:ℝ)/H ≠ (j:ℝ)/n := by
  intro e
  have hHp : (0:ℝ) < H := by exact_mod_cast (hn.trans hlt)
  have hnp : (0:ℝ) < n := by exact_mod_cast hn
  have hcross : k*n = j*H := by exact_mod_cast (div_eq_div_iff hHp.ne' hnp.ne').mp e
  have hd : H ∣ k*n := hcross ▸ Nat.dvd_mul_left H j
  have := Nat.le_of_dvd hn (cop.dvd_of_dvd_mul_left hd)
  omega

private def sample (n k : ℕ) := List.replicate (n-k) false ++ List.replicate k true

private theorem sample_len {n k : ℕ} (hk : k ≤ n) : (sample n k).length = n := by
  simp [sample]; omega

private theorem sample_count (n k : ℕ) : (sample n k).count true = k := by
  simp [sample,List.count_replicate]

private theorem key_limits {H : ℕ} (hH : 2 ≤ H) (x : Key H) :
    0 < (dataOf x).1 ∧ (dataOf x).1 ≤ H ∧ (dataOf x).2 ≤ (dataOf x).1 := by
  cases x with
  | inl p => have := p.1.isLt; have := p.2.isLt; dsimp [dataOf]; omega
  | inr k =>
    have := Finset.mem_range.mp (Finset.mem_filter.mp k.property).1
    dsimp [dataOf]; omega

private theorem key_lower {H K : ℕ} (hH : 2 ≤ H) (good : Admits H K 0) :
    budget H ≤ K := by
  obtain ⟨f,s,r,good⟩ := good
  have correct (w : List Bool) (hw : 0 < w.length) (ht : w.length ≤ H) :
      r (w.foldl f s) = mean w := by
    exact sub_eq_zero.mp (by simpa using good w (List.length_pos_iff.mp hw) ht)
  let word (x : Key H) := sample (dataOf x).1 (dataOf x).2
  have len (x : Key H) : (word x).length = (dataOf x).1 := sample_len (key_limits hH x).2.2
  have ones (x : Key H) : (word x).count true = (dataOf x).2 := sample_count _ _
  let state (x : Key H) := (word x).foldl f s
  have readKey (x : Key H) : r (state x) = valOf x := by
    rw [show r (state x) = mean (word x) from correct _ ((len x).symm ▸ (key_limits hH x).1)
      ((len x).symm ▸ (key_limits hH x).2.1)]
    simp [mean,valOf,ones,len]
  have inj : Function.Injective state := by
    intro x y hit
    have he : valOf x = valOf y := (readKey x).symm.trans ((congrArg r hit).trans (readKey y))
    cases x with
    | inl p =>
      cases y with
      | inl z =>
        have suffix (b : Bool) :
            ((p.2.val:ℝ)+(if b then 1 else 0))/(p.1.val+2) =
            ((z.2.val:ℝ)+(if b then 1 else 0))/(z.1.val+2) := by
          have forKey (a : Interior H) :
              r ((word (.inl a) ++ [b]).foldl f s) =
              ((a.2.val:ℝ)+(if b then 1 else 0))/(a.1.val+2) := by
            have ha := a.1.isLt
            rw [correct _ (by simp) (by simp [len,dataOf]; omega)]
            cases b <;> simp [mean,len,ones,dataOf] <;> ring_nf
          rw [←forKey p,←forKey z]
          simp only [List.foldl_append,List.foldl_cons,List.foldl_nil]
          exact congrArg (fun v => r (f v b)) hit
        have hz := suffix false
        have ho := suffix true
        simp only [Bool.false_eq_true,if_false,if_true,add_zero] at hz ho
        have hz' := (div_eq_div_iff (by positivity) (by positivity)).mp hz
        have ho' := (div_eq_div_iff (by positivity) (by positivity)).mp ho
        have hei : (p.1.val:ℝ) = z.1.val := by nlinarith
        have heiN : p.1.val=z.1.val := by exact_mod_cast hei
        rw [hei] at hz
        have hej : (p.2.val:ℝ) = z.2.val := (div_left_inj' (by positivity)).mp hz
        have hejN : p.2.val=z.2.val := by exact_mod_cast hej
        exact congrArg Sum.inl (interior_data_inj (by simp [heiN,hejN]))
      | inr z =>
        exfalso
        exact new_fraction (by omega : 0 < p.1.val+1) (by have := p.1.isLt; omega)
          (Finset.mem_filter.mp z.property).2 he.symm
    | inr z =>
      cases y with
      | inl p =>
        exfalso
        exact new_fraction (by omega : 0 < p.1.val+1) (by have := p.1.isLt; omega)
          (Finset.mem_filter.mp z.property).2 he
      | inr y =>
        change (z.val:ℝ)/H = (y.val:ℝ)/H at he
        have eqv := (div_left_inj' (by positivity : (H:ℝ) ≠ 0)).mp he
        exact congrArg Sum.inr (Subtype.ext (by exact_mod_cast eqv))
  simpa [key_card H hH] using Fintype.card_le_of_injective state inj

private def startKey {H : ℕ} (hH : 2 ≤ H) : Key H :=
  .inr ⟨1,Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega), by simp⟩⟩

private theorem terminal_exists {H : ℕ} (hH : 2 ≤ H) (k : ℕ) (hk : k ≤ H) :
    ∃ x : Key H, valOf x = (k:ℝ)/H := by
  by_cases cop : H.Coprime k
  · have hlt : k < H := by
      by_contra! h
      have he : k=H := by omega
      simp [he,Nat.Coprime] at cop
      omega
    exact ⟨.inr ⟨k,Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hlt,cop⟩⟩,rfl⟩
  · let d := H.gcd k
    have hd0 : 0 < d := Nat.gcd_pos_of_pos_left _ (by omega)
    have hd2 : 1 < d := by change d ≠ 1 at cop; omega
    have hdH : d ∣ H := Nat.gcd_dvd_left _ _
    have hdk : d ∣ k := Nat.gcd_dvd_right _ _
    have npos : 0 < H/d := Nat.div_pos (Nat.le_of_dvd (by omega) hdH) hd0
    have nlt : H/d < H := Nat.div_lt_self (by omega) hd2
    let p := interior (H/d) (k/d) npos nlt (Nat.div_le_div_right hk)
    refine ⟨.inl p,?_⟩
    have rn : p.1.val+1=H/d := by dsimp [p,interior]; omega
    change ((k/d:ℕ):ℝ)/((p.1.val+1:ℕ):ℝ)=(k:ℝ)/H
    rw [rn]
    apply (div_eq_div_iff (by exact_mod_cast npos.ne') (by positivity)).mpr
    exact_mod_cast (show k/d*H=k*(H/d) by
      calc k/d*H = k/d*((H/d)*d) := by rw [Nat.div_mul_cancel hdH]
           _ = (k/d*d)*(H/d) := by ring
           _ = k*(H/d) := by rw [Nat.div_mul_cancel hdk])

private def encode {H : ℕ} (hH : 2 ≤ H) (n k : ℕ) : Key H :=
  if h : 0 < n ∧ n < H ∧ k ≤ n then .inl (interior n k h.1 h.2.1 h.2.2)
  else if z : n = H ∧ k ≤ H then (terminal_exists hH k z.2).choose
  else startKey hH

private theorem encode_zero {H : ℕ} (hH : 2 ≤ H) : encode hH 0 0 = startKey hH := by
  simp [encode,show 0 ≠ H by omega]

private theorem pre_encode {H n k : ℕ} (hH : 2 ≤ H) (hn : 0 < n) (hlt : n < H) (hk : k ≤ n) :
    encode hH n k = .inl (interior n k hn hlt hk) := by simp [encode,hn,hlt,hk]

private theorem encode_read {H n k : ℕ} (hH : 2 ≤ H) (hn : 0 < n) (ht : n ≤ H) (hk : k ≤ n) :
    valOf (encode hH n k) = (k:ℝ)/n := by
  rcases lt_or_eq_of_le ht with ht|rfl
  · rw [pre_encode hH hn ht hk]
    change (k:ℝ)/((n-1+1:ℕ):ℝ) = _
    rw [show n-1+1=n by omega]
  · simpa [encode,hk] using (terminal_exists hH k hk).choose_spec

private abbrev Before (H : ℕ) := {p : ℕ × ℕ // p.1 < H ∧ p.2 ≤ p.1}

private theorem distinguish {H : ℕ} (hH : 2 ≤ H) :
    Function.Injective (fun p : Before H => encode hH p.val.1 p.val.2) := by
  intro p z e
  obtain ⟨⟨n,k⟩,hn,hk⟩ := p
  obtain ⟨⟨m,j⟩,hm,hj⟩ := z
  dsimp at hn hk hm hj e
  apply Subtype.ext; dsimp
  by_cases h₁ : n=0
  · subst n
    have := Nat.le_zero.mp hk; subst k
    rw [encode_zero] at e
    by_cases h₂ : m=0
    · subst m; have := Nat.le_zero.mp hj; subst j; rfl
    · rw [pre_encode hH (by omega) hm hj] at e; contradiction
  · rw [pre_encode hH (by omega) hn hk] at e
    by_cases h₂ : m=0
    · subst m; have := Nat.le_zero.mp hj; subst j
      rw [encode_zero] at e; contradiction
    · rw [pre_encode hH (by omega) hm hj] at e
      have eqv := congrArg dataOf e
      change (n-1+1,k)=(m-1+1,j) at eqv
      simpa [show n-1+1=n by omega,show m-1+1=m by omega] using eqv

private theorem from_codes {H K : ℕ} (hH : 0 < H) {A : Type*} [Fintype A] (nK : Fintype.card A ≤ K)
    (enc : ℕ → ℕ → A) (out : A → ℝ)
    (inj : Function.Injective (fun p : Before H => enc p.val.1 p.val.2)) {δ : ℝ}
    (read : ∀ n k : ℕ, 0 < n → n ≤ H → k ≤ n → |out (enc n k) - (k:ℝ)/n| ≤ δ) :
    Admits H K δ := by
  classical
  obtain ⟨e⟩ := Function.Embedding.nonempty_of_card_le (β := Fin K) (by simpa using nK)
  let idx := fun (p : Before H) => e (enc p.val.1 p.val.2)
  have hi : Function.Injective idx := e.injective.comp inj
  letI : Nonempty (Before H) := ⟨⟨(0,0),hH,by simp⟩⟩
  letI : Nonempty A := ⟨enc 0 0⟩
  let step := fun (s : Fin K) (b : Bool) =>
    let p := Function.invFun idx s
    e (enc (p.val.1+1) (p.val.2+(if b then 1 else 0)))
  let s := e (enc 0 0)
  have follows (w : List Bool) (ht : w.length ≤ H) :
      w.foldl step s = e (enc w.length (w.count true)) := by
    induction w using List.reverseRecOn with
    | nil => rfl
    | append_singleton w b ih =>
      have hlen : w.length < H := by simpa using ht
      let p : Before H := ⟨(w.length,w.count true),hlen,List.count_le_length⟩
      have hs : Function.invFun idx (e (enc w.length (w.count true))) = p :=
        Function.leftInverse_invFun hi p
      simp only [List.foldl_append,List.foldl_cons,List.foldl_nil,ih hlen.le]
      dsimp only [step]
      rw [hs]
      cases b <;> simp [p]
  refine ⟨step,s,fun z => out (Function.invFun e z),?_⟩
  intro w hw ht
  dsimp only
  rw [follows w ht,Function.leftInverse_invFun e.injective]
  exact read _ _ (List.length_pos_iff.mpr hw) ht List.count_le_length

/-- An exact finite-horizon machine exists precisely at this state budget. -/
theorem exact_budget_iff (H K : ℕ) (hH : 2 ≤ H) :
    Admits H K 0 ↔ budget H ≤ K := by
  refine ⟨key_lower hH,fun h => ?_⟩
  apply from_codes (by omega) ((key_card H hH).trans_le h) (encode hH) valOf (distinguish hH)
  intro n k hn ht hk
  simp [encode_read hH hn ht hk]

private theorem fraction_gap {H a b n m : ℕ} (hH : 2 ≤ H) (hn : 0 < n) (hm : 0 < m)
    (hnH : n ≤ H) (hmH : m ≤ H) (hlt : (a:ℝ)/n < (b:ℝ)/m) :
    1/((H:ℝ)*(H-1)) ≤ (b:ℝ)/m-(a:ℝ)/n := by
  have hrn : (0:ℝ)<n := by exact_mod_cast hn
  have hrm : (0:ℝ) < m := by exact_mod_cast hm
  have hrH : (2:ℝ)≤H := by exact_mod_cast hH
  by_cases he : n=m
  · subst m
    have hlt' : (a:ℝ)<b := (div_lt_div_iff_of_pos_right hrn).mp hlt
    have haN : a+1 ≤ b := by exact_mod_cast hlt'
    have ha : (a:ℝ)+1 ≤ b := by exact_mod_cast haN
    have hnr : (n:ℝ) ≤ H := by exact_mod_cast hnH
    calc 1/((H:ℝ)*(H-1)) ≤ 1/n := one_div_le_one_div_of_le hrn (by nlinarith)
         _ ≤ (b:ℝ)/n-a/n := by rw [← sub_div]; gcongr; linarith
  · have crossN : a*m+1 ≤ b*n := by exact_mod_cast (div_lt_div_iff₀ hrn hrm).mp hlt
    have cross : (a:ℝ)*m+1 ≤ b*n := by exact_mod_cast crossN
    have hdenN : m*n ≤ H*(H-1) := by
      rcases lt_or_gt_of_ne he with h|h
      · exact Nat.mul_le_mul hmH (by omega)
      · rw [Nat.mul_comm m n]; exact Nat.mul_le_mul hnH (by omega)
    have hden : (m:ℝ)*n ≤ H*(H-1) := by
      simpa [Nat.cast_sub (by omega : 1 ≤ H)] using
        (show ((m*n:ℕ):ℝ) ≤ ((H*(H-1):ℕ):ℝ) by exact_mod_cast hdenN)
    have hdiff : (b:ℝ)/m - a/n = (b*n-a*m)/(m*n) := by field_simp
    rw [hdiff]
    calc 1/((H:ℝ)*(H-1)) ≤ 1/(m*n) := one_div_le_one_div_of_le (by positivity) hden
         _ ≤ _ := by gcongr; linarith

/-- Every state still determines its exact fraction strictly below half the
minimum separation of the allowed output fractions. -/
theorem precision_plateau_iff (H K : ℕ) (hH : 2 ≤ H) {δ : ℝ} (hd : 0 ≤ δ)
    (hgap : 2*δ < 1/((H:ℝ)*(H-1))) : Admits H K δ ↔ budget H ≤ K := by
  classical
  refine ⟨?_,?_⟩
  · rintro ⟨f,s,r,good⟩
    let valid (t : Fin K) (w : List Bool) := w ≠ [] ∧ w.length ≤ H ∧ w.foldl f s=t
    have same {t : Fin K} {w v : List Bool} (hw : valid t w) (hv : valid t v) : mean w=mean v := by
      obtain ⟨wn,wt,wq⟩ := hw
      obtain ⟨vn,vt,vq⟩ := hv
      have cw := abs_le.mp (good w wn wt)
      have cv := abs_le.mp (good v vn vt)
      rw [wq] at cw
      rw [vq] at cv
      rcases lt_trichotomy (mean w) (mean v) with h|h|h
      · have hh := fraction_gap hH (List.length_pos_iff.mpr wn) (List.length_pos_iff.mpr vn) wt vt h
        change 1/((H:ℝ)*(H-1)) ≤ mean v-mean w at hh
        linarith
      · exact h
      · have hh := fraction_gap hH (List.length_pos_iff.mpr vn) (List.length_pos_iff.mpr wn) vt wt h
        change 1/((H:ℝ)*(H-1)) ≤ mean w-mean v at hh
        linarith
    apply (exact_budget_iff H K hH).mp
    refine ⟨f,s,fun t => if h : ∃ w, valid t w then mean h.choose else 0,?_⟩
    intro w wn wt
    have hw : valid (w.foldl f s) w := ⟨wn,wt,rfl⟩
    have ex : ∃ v, valid (w.foldl f s) v := ⟨w,hw⟩
    dsimp only
    rw [dif_pos ex,same ex.choose_spec hw]
    simp
  · intro h
    obtain ⟨f,s,r,good⟩ := (exact_budget_iff H K hH).mpr h
    exact ⟨f,s,r,fun w hw ht => (good w hw ht).trans hd⟩

/-- A start state is mandatory even when no nonempty word can be queried. -/
theorem zero_horizon_iff (K : ℕ) (δ : ℝ) : Admits 0 K δ ↔ 0 < K := by
  constructor
  · rintro ⟨_,s,_⟩; exact (Nat.zero_le s.val).trans_lt s.isLt
  · intro h
    refine ⟨fun s _ => s,⟨0,h⟩,fun _ => 0,?_⟩
    intro w hw ht
    have := List.length_pos_iff.mpr hw
    omega

/-- The two one-symbol outputs require two states, and these suffice. -/
theorem one_horizon_exact (K : ℕ) : Admits 1 K 0 ↔ 2 ≤ K := by
  constructor
  · rintro ⟨f,s,r,good⟩
    have hf := good [false] (by simp) (by simp)
    have ht := good [true] (by simp) (by simp)
    simp [mean] at hf ht
    by_contra! h
    have hs : f s false = f s true := by apply Fin.ext; have := (f s false).isLt; have := (f s true).isLt; omega
    rw [hs] at hf; linarith
  · intro h
    let z : Fin K := ⟨0,by omega⟩
    let o : Fin K := ⟨1,by omega⟩
    refine ⟨fun _ b => if b then o else z,z, fun i => i.val,?_⟩
    intro w hw ht
    rcases w with _|⟨b,w⟩
    · contradiction
    rcases w with _|⟨c,w⟩
    · cases b <;> norm_num [mean,z,o]
    · simp at ht

private theorem last_bit_two : Admits 2 2 (1/4) := by
  refine ⟨fun _ b => if b then 1 else 0,0,fun x => if x=0 then 1/4 else 3/4,?_⟩
  intro w hw ht
  rcases w with _|⟨b,w⟩
  · contradiction
  rcases w with _|⟨c,w⟩
  · cases b <;> norm_num [mean]
  rcases w with _|⟨d,w⟩
  · cases b <;> cases c <;> norm_num [mean]
  · simp at ht

private theorem merge_boundary {H : ℕ} (hH : 3 ≤ H) :
    Admits H (budget H-1) (1/(2*(H:ℝ)*(H-1))) := by
  classical
  have h₂ : 2 ≤ H := by omega
  let bad : Key H := .inr ⟨H-1,Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (by omega),
    (Nat.coprime_self_sub_right (by omega : 1 ≤ H)).mpr (by simp)⟩⟩
  let tgt : Key H := .inl (interior (H-1) (H-2) (by omega) (by omega) (by omega))
  have diff : tgt ≠ bad := by intro h; contradiction
  let keep := fun x : Key H => x ≠ bad
  let shrink (x : Key H) : {x // keep x} := if h : x=bad then ⟨tgt,diff⟩ else ⟨x,h⟩
  have keeps (x : Key H) (hx : x≠bad) : (shrink x).val=x := by simp [shrink,hx]
  have avoids (p : Before H) : encode h₂ p.val.1 p.val.2 ≠ bad := by
    obtain ⟨⟨n,k⟩,hn,hk⟩ := p
    dsimp at hn hk ⊢
    by_cases hz : n=0
    · subst n
      have := Nat.le_zero.mp hk; subst k
      rw [encode_zero]
      intro e
      have eqv := congrArg (fun x : Key H => (dataOf x).2) e
      change 1=H-1 at eqv
      omega
    · rw [pre_encode h₂ (by omega) hn hk]
      exact Sum.inl_ne_inr
  have inj : Function.Injective (fun p : Before H => shrink (encode h₂ p.val.1 p.val.2)) := by
    intro p z he
    apply distinguish h₂
    have eqv := congrArg Subtype.val he
    change (shrink _).val=(shrink _).val at eqv
    rwa [keeps _ (avoids p),keeps _ (avoids z)] at eqv
  have htNat : H-1-1+1=H-1 := by omega
  have hbr : valOf bad = ((H:ℝ)-1)/H := by simp [bad,valOf,dataOf,Nat.cast_sub (by omega : 1 ≤ H)]
  have htr : valOf tgt = ((H:ℝ)-2)/(H-1) := by
    change ((H-2:ℕ):ℝ)/((H-1-1+1:ℕ):ℝ) = _
    rw [htNat,Nat.cast_sub h₂,Nat.cast_sub (by omega : 1 ≤ H)]
    norm_num
  have hHr : (3:ℝ) ≤ H := by exact_mod_cast hH
  have hdist : valOf bad - valOf tgt = 2*(1/(2*(H:ℝ)*(H-1))) := by
    rw [hbr,htr]
    field_simp
    ring
  have hsub : 0 < (H:ℝ)-1 := by linarith
  have htol : 0 ≤ 1/(2*(H:ℝ)*(H-1)) := by positivity
  let out (x : {x // keep x}) := if x.val=tgt then (valOf bad + valOf tgt)/2 else valOf x.val
  have approx (x : Key H) : |out (shrink x) - valOf x| ≤ 1/(2*(H:ℝ)*(H-1)) := by
    by_cases hb : x=bad
    · subst x; simp only [out,shrink,dif_pos rfl,if_pos rfl]; exact abs_le.mpr ⟨by linarith,by linarith⟩
    · by_cases ht : x=tgt
      · subst x; simp only [out,shrink,dif_neg hb,if_pos rfl]; exact abs_le.mpr ⟨by linarith,by linarith⟩
      · simpa [out,shrink,hb,ht] using htol
  have hcard : Fintype.card {x // keep x} ≤ budget H-1 := by
    change Fintype.card {x : Key H // ¬x=bad} ≤ _
    rw [Fintype.card_subtype_compl,Fintype.card_subtype_eq,key_card H h₂]
  apply from_codes (by omega) hcard (fun n k => shrink (encode h₂ n k)) out inj
  intro n k hn ht hk
  rw [←encode_read h₂ hn ht hk]
  exact approx _

/-- At half the minimum fraction gap one state can already be saved. This
makes the precision threshold for preserving the exact budget sharp. -/
theorem first_budget_drop (H : ℕ) (hH : 2 ≤ H) :
    Admits H (budget H-1) (1/(2*(H:ℝ)*(H-1))) := by
  rcases eq_or_lt_of_le hH with he|hl
  · subst H
    have h : budget 2 - 1 = 2 := by decide
    rw [h]
    convert last_bit_two using 1; norm_num
  · exact merge_boundary hl

end
end SequenceOptim.Attention.ExactMeanStateBudget

