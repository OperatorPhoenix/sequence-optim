import SequenceOptim.Attention.FiniteStateUniformAttention

/-! # Finite-horizon state complexity of the binary running mean

A deterministic machine is queried at arbitrary stopping lengths up to a known
horizon. The potential argument is adapted from the rectangle method of
Yichuan Wang, *Tight Streaming Lower Bounds for Deterministic Approximate
Counting*, SODA 2025, §4. The common-suffix test here is for scalar proportions.
-/
namespace SequenceOptim.Attention.FiniteMeanStateComplexity
open FiniteStateUniformAttention
open scoped BigOperators
noncomputable section

variable {S : Type*} (step : S → Bool → S) (q : S)

private structure Witness (a b t h : ℕ) where
  longest : List Bool
  fewZeros : List Bool
  fewOnes : List Bool
  size : longest.length = h
  bound : h ≤ t
  zeroTime : fewZeros.length ≤ t
  oneTime : fewOnes.length ≤ t
  zeros : fewZeros.count false ≤ a
  ones : fewOnes.count true ≤ b
  zeroState : fewZeros.foldl step q = longest.foldl step q
  oneState : fewOnes.foldl step q = longest.foldl step q

private def height (a b t : ℕ) : ℕ := by
  classical
  exact Nat.findGreatest (fun h => Nonempty (Witness step q a b t h)) t

private def chosen (a b t : ℕ) : Witness step q a b t (height step q a b t) := by
  classical
  apply Classical.choice
  exact Nat.findGreatest_spec (P := fun h => Nonempty (Witness step q a b t h)) (Nat.zero_le t) (by
    exact ⟨⟨[], [], [], rfl, Nat.zero_le _, Nat.zero_le _, Nat.zero_le _,
      Nat.zero_le _, Nat.zero_le _, rfl, rfl⟩⟩)

private theorem witness_le {a b t h : ℕ} (v : Witness step q a b t h) :
    h ≤ height step q a b t := by
  classical
  exact Nat.le_findGreatest v.bound ⟨v⟩

private theorem height_mono (a b t : ℕ) :
    height step q a b t ≤ height step q a b (t+1) := by
  let v := chosen step q a b t
  exact witness_le step q {v with
    bound := v.bound.trans (by omega)
    zeroTime := v.zeroTime.trans (by omega)
    oneTime := v.oneTime.trans (by omega)}

private def activeState (a b t : ℕ) := (chosen step q a b t).longest.foldl step q

private theorem grow_zero {a b c d t : ℕ} (h : a < c)
    (hs : activeState step q a b t = activeState step q c d t) :
    height step q c d t < height step q c d (t+1) := by
  let u := chosen step q a b t
  let v := chosen step q c d t
  change u.longest.foldl step q = v.longest.foldl step q at hs
  apply witness_le step q
  refine ⟨v.longest ++ [false], u.fewZeros ++ [false], v.fewOnes ++ [false],
    by simp [v.size], Nat.succ_le_succ v.bound, by simpa using u.zeroTime,
    by simpa using v.oneTime, ?_, ?_, ?_, ?_⟩
  · simpa using (show u.fewZeros.count false + 1 ≤ c by have := u.zeros; omega)
  · simpa using v.ones
  · simp [List.foldl_append,u.zeroState,hs]
  · simp [List.foldl_append,v.oneState]

private theorem grow_one {a b c d t : ℕ} (h : b < d)
    (hs : activeState step q a b t = activeState step q c d t) :
    height step q c d t < height step q c d (t+1) := by
  let u := chosen step q a b t
  let v := chosen step q c d t
  change u.longest.foldl step q = v.longest.foldl step q at hs
  apply witness_le step q
  refine ⟨v.longest ++ [true], v.fewZeros ++ [true], u.fewOnes ++ [true],
    by simp [v.size], Nat.succ_le_succ v.bound, by simpa using v.zeroTime,
    by simpa using u.oneTime, ?_, ?_, ?_, ?_⟩
  · simpa using v.zeros
  · simpa using (show u.fewOnes.count true + 1 ≤ d by have := u.ones; omega)
  · simp [List.foldl_append,v.zeroState]
  · simp [List.foldl_append,u.oneState,hs]

private theorem growth [Fintype S] (m t : ℕ) :
    t*m^2 ≤ (∑ p : Fin m × Fin m, height step q p.1 p.2 t) + t*Fintype.card S := by
  classical
  induction t with
  | zero => simp
  | succ t ih =>
    let stalled (p : Fin m × Fin m) := height step q p.1 p.2 t = height step q p.1 p.2 (t+1)
    let cells := Finset.univ.filter stalled
    have hc : cells.card ≤ Fintype.card S := by
      change cells.card ≤ (Finset.univ : Finset S).card
      apply Finset.card_le_card_of_injOn (fun p : Fin m × Fin m => activeState step q p.1 p.2 t)
        (by simp [Set.MapsTo])
      intro p hp z hz he
      have hP : stalled p := (Finset.mem_filter.mp hp).2
      have hZ : stalled z := (Finset.mem_filter.mp hz).2
      dsimp [stalled] at hP hZ
      apply Prod.ext <;> apply Fin.ext
      · rcases lt_trichotomy p.1.val z.1.val with h|h|h
        · have := grow_zero step q h he; omega
        · exact h
        · have := grow_zero step q h he.symm; omega
      · rcases lt_trichotomy p.2.val z.2.val with h|h|h
        · have := grow_one step q h he; omega
        · exact h
        · have := grow_one step q h he.symm; omega
    have per (p : Fin m × Fin m) : height step q p.1 p.2 t + 1 ≤
        height step q p.1 p.2 (t+1) + (if stalled p then 1 else 0) := by
      have := height_mono step q p.1 p.2 t
      split_ifs with h <;> dsimp [stalled] at h <;> omega
    have tot := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin m × Fin m))) (fun p _ => per p)
    simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_prod, Fintype.card_fin, smul_eq_mul, mul_one] at tot
    have hits : (∑ p : Fin m × Fin m, if stalled p then 1 else 0) = cells.card := by
      exact (Finset.card_filter stalled Finset.univ).symm
    rw [hits] at tot
    rw [Nat.succ_mul,Nat.succ_mul]
    rw [pow_two] at ih ⊢
    omega

private theorem count_partition (w : List Bool) : w.count false + w.count true = w.length := by
  induction w with
  | nil => simp
  | cons b w ih => cases b <;> simp <;> omega

private def freq (c : Bool) (w : List Bool) : ℝ := (w.count c : ℝ)/w.length

private theorem freq_complement (w : List Bool) (hw : w ≠ []) :
    freq false w = 1 - mean w := by
  have hr : (0:ℝ) < w.length := by exact_mod_cast List.length_pos_iff.mpr hw
  have hp : (w.count false:ℝ) + w.count true = w.length := by exact_mod_cast count_partition w
  dsimp [freq,mean]
  field_simp
  linarith

private theorem common_gap {H : ℕ} {δ : ℝ} (r : S → ℝ)
    (good : ∀ w : List Bool, w ≠ [] → w.length ≤ H → |r (w.foldl step q) - mean w| ≤ δ)
    {u v : List Bool} (hu : u ≠ []) (hv : v ≠ []) (hut : u.length ≤ H)
    (hvt : v.length ≤ H) (hs : u.foldl step q = v.foldl step q) (c : Bool) :
    freq c u - freq c v ≤ 2*δ := by
  have h₁ := abs_le.mp (good u hu hut)
  have h₂ := abs_le.mp (good v hv hvt)
  rw [hs] at h₁
  cases c with
  | false => rw [freq_complement _ hu, freq_complement _ hv]; linarith
  | true => change mean u - mean v ≤ _; linarith

private theorem short_witness {P H : ℕ} (hPH : P ≤ H) (r : S → ℝ) {δ : ℝ}
    (good : ∀ w : List Bool, w ≠ [] → w.length ≤ H → |r (w.foldl step q) - mean w| ≤ δ)
    {m L a b h : ℕ} (hL : 3 ≤ L)
    (hδ : δ < ((L:ℝ)-2)/(4*(L+1))) (ha : a < m) (hb : b < m)
    (v : Witness step q a b P h) :
    ∃ u : List Bool, u.length ≤ L*m ∧ u.foldl step q = v.longest.foldl step q := by
  by_cases hz : v.fewZeros.length ≤ L*m
  · exact ⟨_, hz, v.zeroState⟩
  by_cases ho : v.fewOnes.length ≤ L*m
  · exact ⟨_, ho, v.oneState⟩
  exfalso
  have hz₀ : v.fewZeros ≠ [] := by intro he; simp [he] at hz
  have ho₀ : v.fewOnes ≠ [] := by intro he; simp [he] at ho
  have low (c : Bool) (w : List Bool) (hl : L*m < w.length) (hc : w.count c ≤ m) :
      freq c w ≤ 1/(L:ℝ) := by
    have hr : (0:ℝ) < w.length := by exact_mod_cast (show 0 < w.length by omega)
    have hLr : (0:ℝ) < L := by exact_mod_cast (show 0 < L by omega)
    apply (div_le_div_iff₀ hr hLr).mpr
    rw [one_mul,mul_comm]
    exact_mod_cast (Nat.mul_le_mul_left L hc).trans hl.le
  have z := low false v.fewZeros (by omega) (by have := v.zeros; omega)
  have o := low true v.fewOnes (by omega) (by have := v.ones; omega)
  rw [freq_complement _ hz₀] at z
  have g := common_gap step q r good hz₀ ho₀ (v.zeroTime.trans hPH) (v.oneTime.trans hPH)
    (v.zeroState.trans v.oneState.symm) true
  change mean v.fewZeros - mean v.fewOnes ≤ _ at g
  change mean v.fewOnes ≤ _ at o
  have l : (3:ℝ) ≤ L := by exact_mod_cast hL
  have he : ((L:ℝ)-2)/(4*(L+1)) ≤ ((L:ℝ)-2)/(2*L) := by
    apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
    nlinarith
  have he' : ((L:ℝ)-2)/(2*L) = (1-2*(1/(L:ℝ)))/2 := by field_simp
  rw [he'] at he
  linarith

private theorem majority (w : List Bool) : ∃ c : Bool, w.length ≤ 2*w.count c := by
  have hp := count_partition w
  by_cases h : w.length ≤ 2*w.count true
  · exact ⟨true,h⟩
  · exact ⟨false,by omega⟩

private theorem height_bound (r : S → ℝ) {m L : ℕ} (hm : 0 < m) (hL : 3 ≤ L)
    {δ : ℝ} (hδ : δ < ((L:ℝ)-2)/(4*(L+1)))
    (good : ∀ w : List Bool, w ≠ [] → w.length ≤ (2*L^3+L^2)*m →
      |r (w.foldl step q) - mean w| ≤ δ) (i j : Fin m) :
    height step q i j (2*(L^3*m)) ≤ L^3*m := by
  let P := 2*(L^3*m)
  let T := L^2*m
  let v := chosen step q i j P
  have hp : P+T = (2*L^3+L^2)*m := by dsimp [P,T]; ring
  obtain ⟨u,hu,hs⟩ := short_witness step q (show P ≤ (2*L^3+L^2)*m by omega)
    r good hL hδ i.isLt j.isLt v
  by_contra! hh
  have big : L^3*m ≤ v.longest.length := by change L^3*m < height step q i j P at hh; rw [v.size]; omega
  obtain ⟨c,hc⟩ := majority v.longest
  let extend := fun w : List Bool => w ++ List.replicate T (!c)
  have era (w : List Bool) : (extend w).count c = w.count c := by
    cases c <;> simp [extend,List.count_replicate]
  have time (w : List Bool) : (extend w).length = w.length + T := by simp [extend]
  have ht : 0 < T := by dsimp [T]; positivity
  have ne (w : List Bool) : extend w ≠ [] := by
    apply List.length_pos_iff.mp; rw [time]; omega
  have l3 : L*m ≤ P := by
    dsimp [P]
    have : 0 < L^2 := by positivity
    nlinarith [Nat.mul_le_mul_right (L*m) this]
  have g := common_gap step q r good (ne v.longest) (ne u)
    (by rw [time,←hp]; have := v.size; have := v.bound; omega)
    (by rw [time,←hp]; omega)
    (by simp [extend,List.foldl_append,hs]) c
  simp only [freq,era,time,Nat.cast_add] at g
  have lr : (3:ℝ) ≤ L := by exact_mod_cast hL
  have tr : (0:ℝ) < T := by exact_mod_cast ht
  have isShort : (u.length:ℝ)*L ≤ T := by
    exact_mod_cast (show u.length*L ≤ T by dsimp [T]; nlinarith [Nat.mul_le_mul_right L hu])
  have isLong : (T:ℝ)*L ≤ v.longest.length := by
    exact_mod_cast (show T*L ≤ v.longest.length by dsimp [T]; nlinarith)
  have maj : (v.longest.length:ℝ) ≤ 2*v.longest.count c := by exact_mod_cast hc
  have numer : (u.count c:ℝ) ≤ u.length := by exact_mod_cast List.count_le_length (a := c) (l := u)
  have low : (u.count c:ℝ)/(u.length+T) ≤ 1/((L:ℝ)+1) := by
    apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
    nlinarith [mul_le_mul_of_nonneg_right numer (by positivity : 0 ≤ (L:ℝ)+1)]
  have high : (L:ℝ)/(2*(L+1)) ≤ (v.longest.count c:ℝ)/(v.longest.length+T) := by
    apply (div_le_div_iff₀ (by positivity) (by positivity)).mpr
    nlinarith [mul_le_mul_of_nonneg_right maj (by positivity : 0 ≤ (L:ℝ)+1)]
  have sep : ((L:ℝ)-2)/(4*(L+1)) = ((L:ℝ)/(2*(L+1))-1/(L+1))/2 := by
    field_simp
    ring
  rw [sep] at hδ
  linarith

/-- Below error one quarter, the required number of states grows quadratically
in the stopping horizon. The integer L fixes the slack to the endpoint. -/
theorem quadratic_lower [Fintype S] (r : S → ℝ) (m L : ℕ) (hm : 0 < m) (hL : 3 ≤ L)
    {δ : ℝ} (hδ : δ < ((L:ℝ)-2)/(4*(L+1)))
    (good : ∀ w : List Bool, w ≠ [] → w.length ≤ (2*L^3+L^2)*m →
      |r (w.foldl step q) - mean w| ≤ δ) : m^2 ≤ 2*Fintype.card S := by
  let M := L^3*m
  have hM : 0 < M := by dsimp [M]; positivity
  have hb := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin m × Fin m)))
    (fun p _ => height_bound step q r hm hL hδ good p.1 p.2)
  have hg := growth step q m (2*M)
  change (∑ p : Fin m × Fin m, height step q p.1 p.2 (2*M)) ≤ _ at hb
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin,
    smul_eq_mul, ← sq] at hb
  change _ ≤ m^2*M at hb
  have ht : M*m^2 ≤ M*(2*Fintype.card S) := by nlinarith
  exact Nat.le_of_mul_le_mul_left ht hM

private def balanceStep (H : ℕ) (x : Fin (2*H+1)) (bit : Bool) : Fin (2*H+1) :=
  if bit then saturate (2*H) x else ⟨x.val-1,by have := x.isLt; omega⟩

private def center (H : ℕ) : Fin (2*H+1) := ⟨H,by omega⟩

private theorem balance_spec (H : ℕ) (w : List Bool) (hw : w.length ≤ H) :
    (w.foldl (balanceStep H) (center H)).val + w.count false = H + w.count true := by
  induction w using List.reverseRecOn with
  | nil => simp [center]
  | append_singleton w b ih =>
    have hlen : w.length < H := by simpa using hw
    have h := ih hlen.le
    have hz := List.count_le_length (a := false) (l := w)
    have ho := List.count_le_length (a := true) (l := w)
    cases b <;> simp [List.foldl_append,balanceStep,saturate] <;> omega

/-- A signed, saturating majority counter uses 2H+1 states and attains
one quarter additive error at every nonempty stopping word through H. -/
theorem quarter_upper (H : ℕ) :
    ∃ (f : Fin (2*H+1) → Bool → Fin (2*H+1)) (s : Fin (2*H+1)) (r : Fin (2*H+1) → ℝ),
      ∀ w : List Bool, w ≠ [] → w.length ≤ H → |r (w.foldl f s) - mean w| ≤ 1/4 := by
  refine ⟨balanceStep H, center H, fun x => if x.val < H then 1/4 else 3/4, ?_⟩
  intro w hw hlen
  have h := balance_spec H w hlen
  have hp := count_partition w
  have hpos : (0:ℝ) < w.length := by exact_mod_cast List.length_pos_iff.mpr hw
  have lower : 0 ≤ mean w := by dsimp [mean]; positivity
  have upper : mean w ≤ 1 := (div_le_one hpos).mpr (by exact_mod_cast List.count_le_length (a := true) (l := w))
  dsimp only
  split_ifs with hsgn
  · have hh : mean w ≤ 1/2 := (div_le_div_iff₀ hpos (by norm_num)).mpr
      (by rw [one_mul]; exact_mod_cast (show w.count true*2 ≤ w.length by omega))
    exact abs_le.mpr ⟨by linarith,by linarith⟩
  · have hh : 1/2 ≤ mean w := (div_le_div_iff₀ (by norm_num) hpos).mpr
      (by rw [one_mul]; exact_mod_cast (show w.length ≤ w.count true*2 by omega))
    exact abs_le.mpr ⟨by linarith,by linarith⟩

private def pairStep (H : ℕ) (s : Fin (H+1) × Fin (H+1)) (c : Bool) :=
  if c then (s.1, saturate H s.2) else (saturate H s.1, s.2)

private theorem pair_spec (H : ℕ) (w : List Bool) (hw : w.length ≤ H) :
    (w.foldl (pairStep H) (0,0)).1.val = w.count false ∧
    (w.foldl (pairStep H) (0,0)).2.val = w.count true := by
  induction w using List.reverseRecOn with
  | nil => simp
  | append_singleton w b ih =>
    have ht : w.length < H := by simpa using hw
    obtain ⟨hz,ho⟩ := ih ht.le
    have h₀ := List.count_le_length (a := false) (l := w)
    have h₁ := List.count_le_length (a := true) (l := w)
    cases b <;> simp [List.foldl_append,pairStep,saturate,hz,ho] <;> omega

/-- Recording the two exact counts through H uses at most (H+1)² states. -/
theorem exact_upper (H : ℕ) :
    ∃ (f : (Fin (H+1) × Fin (H+1)) → Bool → (Fin (H+1) × Fin (H+1)))
      (s : Fin (H+1) × Fin (H+1)) (r : (Fin (H+1) × Fin (H+1)) → ℝ),
      ∀ w : List Bool, w.length ≤ H → r (w.foldl f s) = mean w := by
  refine ⟨pairStep H, (0,0), fun x => (x.2.val : ℝ)/(x.1.val+x.2.val), ?_⟩
  intro w hw
  obtain ⟨hz,ho⟩ := pair_spec H w hw
  simp only [hz,ho,mean,← Nat.cast_add,count_partition]

/-- Every fixed tolerance below one quarter has a single integer coefficient B
for which accuracy through B*m forces at least m²/2 states for all m≥1. -/
theorem subquarter_scaling {δ : ℝ} (hd : δ < 1/4) :
    ∃ B : ℕ, 0 < B ∧ ∀ {S : Type*} [Fintype S] (step : S → Bool → S) (q : S) (r : S → ℝ)
      (m : ℕ), 0 < m → (∀ w : List Bool, w ≠ [] → w.length ≤ B*m →
      |r (w.foldl step q) - mean w| ≤ δ) → m^2 ≤ 2*Fintype.card S := by
  have hp : 0 < 1-4*δ := by linarith
  obtain ⟨l,hl⟩ := exists_nat_gt ((2+4*δ)/(1-4*δ))
  let L := l+3
  have hL : 3 ≤ L := by dsimp [L]; omega
  have hreal : (l:ℝ) ≤ L := by exact_mod_cast (show l ≤ L by dsimp [L]; omega)
  have hc := (div_lt_iff₀ hp).mp hl
  have hδ : δ < ((L:ℝ)-2)/(4*(L+1)) := by
    apply (lt_div_iff₀ (by positivity)).mpr
    nlinarith [mul_le_mul_of_nonneg_right hreal hp.le]
  refine ⟨2*L^3+L^2,by positivity,?_⟩
  intro S _ f s r m hm good
  exact quadratic_lower f s r m L hm hL hδ good

/-- Below one half, some linear multiple of the number of states always
exceeds the stopping horizon. Combined with quarter_upper it gives
matching linear growth on the closed-open interval [1/4,1/2). -/
theorem subhalf_scaling {δ : ℝ} (hd : δ < 1/2) :
    ∃ B : ℕ, 0 < B ∧ ∀ {S : Type*} [Fintype S] (step : S → Bool → S) (q : S) (r : S → ℝ)
      (H : ℕ), (∀ w : List Bool, w ≠ [] → w.length ≤ H →
      |r (w.foldl step q) - mean w| ≤ δ) → H < B*Fintype.card S := by
  have hp : 0 < 1-2*δ := by linarith
  obtain ⟨l,hl⟩ := exists_nat_gt ((1+2*δ)/(1-2*δ))
  let L := l+1
  have hL : 1 ≤ L := by dsimp [L]; omega
  have lr : (l:ℝ) ≤ L := by exact_mod_cast (show l ≤ L by dsimp [L]; omega)
  have hc := (div_lt_iff₀ hp).mp hl
  have hδ : δ < ((L:ℝ)-1)/(2*(L+1)) := by
    apply (lt_div_iff₀ (by positivity)).mpr
    nlinarith [mul_le_mul_of_nonneg_right lr hp.le]
  refine ⟨L^2+L+2,by positivity,?_⟩
  intro S _ f s r H good
  rw [Nat.mul_comm]
  exact horizon_requires_states f s r L H hL hδ good

end
end SequenceOptim.Attention.FiniteMeanStateComplexity

