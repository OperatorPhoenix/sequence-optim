import Mathlib

/-! # Sparse integer sampling for a Cauchy moment block

There are q integer nodes on each of L geometric scales. The product of the Cauchy
inverse factors at a node grows at most exponentially in q, uniformly in L. -/
namespace SequenceOptim.Numerics.RectangularCauchyNodes
open scoped BigOperators
variable {L : ℕ}

def node (q : ℕ) (i : Fin L × Fin q) : ℕ := 4^i.1.val * (q+i.2.val)

theorem node_pos (q : ℕ) (hq : 0 < q) (i : Fin L × Fin q) : 0 < node q i := by
  unfold node
  positivity

theorem node_le (q : ℕ) (_hq : 0 < q) (i : Fin L × Fin q) : node q i ≤ 4^L*(2*q) := by
  exact Nat.mul_le_mul (Nat.pow_le_pow_right (by decide) i.1.isLt.le) (by have := i.2.isLt; omega)

private theorem scale_lt (q : ℕ) (_hq : 0 < q) {i j : Fin L × Fin q} (h : i.1 < j.1) :
    node q i < node q j := by
  have hp : 4^(i.1.val+1) ≤ 4^j.1.val := Nat.pow_le_pow_right (by decide) h
  have hi := i.2.isLt
  calc node q i < 4^i.1.val * (4*q) := Nat.mul_lt_mul_of_pos_left (by omega) (by positivity)
       _ = 4^(i.1.val+1)*q := by rw [pow_succ]; ring
       _ ≤ node q j := Nat.mul_le_mul hp (by omega)

theorem node_injective (q : ℕ) (hq : 0 < q) : Function.Injective (node (L := L) q) := by
  rintro ⟨b,t⟩ ⟨c,u⟩ eq
  rcases lt_trichotomy b c with h | rfl | h
  · exact False.elim ((scale_lt q hq (i := (b,t)) (j := (c,u)) h).ne eq)
  · simp only [node, Nat.mul_right_inj (show (4:ℕ)^b.val ≠ 0 by positivity), Nat.add_right_inj] at eq
    exact Prod.ext rfl (Fin.ext eq)
  · exact False.elim ((scale_lt q hq (i := (c,u)) (j := (b,t)) h).ne eq.symm)

/-- A profile centered at t, indexed by positive gap minus one on each side. -/
private def profile (g : ℕ → ℝ) (t j : ℕ) : ℝ :=
  if j < t then g (t-1-j) else if t < j then g (j-1-t) else 1

private theorem profile_nonneg {g : ℕ → ℝ} (hg : ∀ k, 0 ≤ g k) (t j : ℕ) :
    0 ≤ profile g t j := by unfold profile; split_ifs <;> first | exact hg _ | norm_num

private theorem profile_prod {g : ℕ → ℝ} (hg : ∀ k, 0 ≤ g k) {q : ℕ} (t : Fin q) (M : ℝ)
    (hm : ∀ k ≤ q, (∏ j ∈ Finset.range k, g j) ≤ M) :
    (∏ j : Fin q, profile g t.val j.val) ≤ M^2 := by
  let k := q - (t.val + 1)
  have eq : t.val+1+k=q := by dsimp [k]; omega
  have left : (∏ j ∈ Finset.range t.val, profile g t.val j) = ∏ j ∈ Finset.range t.val, g j := by
    rw [← Finset.prod_range_reflect g t.val]
    exact Finset.prod_congr rfl (fun j hj => by simp [profile, Finset.mem_range.mp hj])
  have right : (∏ j ∈ Finset.range k, profile g t.val (t.val+1+j)) = ∏ j ∈ Finset.range k, g j := by
    apply Finset.prod_congr rfl
    intro j _
    simp [profile, show ¬ t.val+1+j<t.val by omega, show t.val<t.val+1+j by omega]
  rw [Fin.prod_univ_eq_prod_range (profile g t.val), ← congrArg Finset.range eq,
    Finset.prod_range_add, Finset.prod_range_succ,
    left, right, show profile g t.val t.val = 1 by simp [profile], mul_one, pow_two]
  exact mul_le_mul (hm _ t.isLt.le) (hm k (by omega))
    (Finset.prod_nonneg (fun i _ => hg i))
    (le_trans (Finset.prod_nonneg (fun i _ => hg i)) (hm t.val t.isLt.le))

private noncomputable def near (q k : ℕ) : ℝ := (4*q+k+1 : ℝ)/(k+1)

private theorem near_product (q k : ℕ) :
    (∏ j ∈ Finset.range k, near q j) = ((4*q+k).choose k : ℝ) := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Finset.prod_range_succ, ih, near, ← mul_div_assoc]
    apply (div_eq_iff (by positivity)).mpr
    have h := Nat.add_one_mul_choose_eq (4*q+k) k
    exact_mod_cast (by simpa [Nat.mul_comm] using h :
      (4*q+k).choose k * (4*q+k+1) = (4*q+k+1).choose (k+1) * (k+1))

private theorem near_side (q k : ℕ) (hk : k ≤ q) :
    (∏ j ∈ Finset.range k, near q j) ≤ (2:ℝ)^(5*q) := by
  rw [near_product]
  exact_mod_cast (Nat.choose_le_two_pow (4*q+k) k).trans (Nat.pow_le_pow_right (by decide) (by omega))

/-- F(u) = 1 − 2/4^(u+1). Consecutive ratios telescope. -/
private noncomputable def potential (k : ℕ) : ℝ := 1-2/(4:ℝ)^(k+1)
private noncomputable def far (k : ℕ) : ℝ := (potential (k+1)/potential k)^3

private theorem pow_four (k : ℕ) : 4 ≤ (4:ℝ)^(k+1) := by
  simpa using (pow_le_pow_right₀ (a := (4:ℝ)) (by norm_num) (show 1 ≤ k+1 by omega))

private theorem potential_pos (k : ℕ) : 0 < potential k := by
  have h := pow_four k
  unfold potential
  have := (div_lt_one (by positivity : (0:ℝ) < 4^(k+1))).mpr (by linarith : (2:ℝ) < 4^(k+1))
  linarith

private theorem far_side (k : ℕ) : (∏ j ∈ Finset.range k, far j) ≤ 8 := by
  have telescopes (l : ℕ) : (∏ j ∈ Finset.range l, far j) = (potential l / potential 0)^3 := by
    induction l with
    | zero => simp [(potential_pos 0).ne']
    | succ l ih =>
      rw [Finset.prod_range_succ, ih, far, ← mul_pow]
      field_simp [(potential_pos l).ne', (potential_pos 0).ne']
  rw [telescopes]
  have hp : potential k ≤ 1 := sub_le_self _ (by positivity)
  have hzero : potential 0 = 1/2 := by norm_num [potential]
  rw [hzero]
  calc (potential k / (1/2))^3 ≤ (2:ℝ)^3 := pow_le_pow_left₀ (by have := potential_pos k; positivity) (by linarith) 3
       _ = 8 := by norm_num



private noncomputable def ratio (q : ℕ) (i j : Fin L × Fin q) : ℝ :=
  ((node q i:ℝ)+(node q j:ℝ)) / |(node q i:ℝ)-(node q j:ℝ)|

private theorem ratio_comm (q : ℕ) (i j : Fin L × Fin q) : ratio q i j = ratio q j i := by
  unfold ratio
  rw [add_comm,abs_sub_comm]

private theorem same_scale_ratio (q : ℕ) (b : Fin L) (t u : Fin q) (h : t < u) :
    ratio q (b,t) (b,u) ≤ near q (u.val-1-t.val) := by
  let k := u.val-1-t.val
  have hu : (u.val:ℝ) = t.val + ((k:ℝ)+1) := by
    exact_mod_cast (show u.val = t.val + (k+1) by dsimp [k]; have := h; omega)
  have ht : (t.val:ℝ) ≤ q := by exact_mod_cast t.isLt.le
  have hA : 0 < (4:ℝ)^b.val := by positivity
  have hk : 0 < (k:ℝ)+1 := by positivity
  change ((node q (b,t):ℝ)+(node q (b,u):ℝ)) / |(node q (b,t):ℝ)-(node q (b,u):ℝ)| ≤ near q k
  simp only [node,Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat,Nat.cast_add,near]
  rw [hu, show (4:ℝ)^b.val*(q+t.val) - 4^b.val*(q+(t.val+(k+1))) =
    -(4^b.val*(k+1)) by ring, abs_neg, abs_of_pos (mul_pos hA hk)]
  apply (div_le_div_iff₀ (mul_pos hA hk) hk).mpr
  have hh : 2*((q:ℝ)+t.val) ≤ 4*q := by linarith
  have hmul := mul_le_mul_of_nonneg_left hh (mul_nonneg hA.le hk.le)
  linarith only [hmul]

private theorem far_scalar (k : ℕ) : let x := (4:ℝ)^(k+1); (x+2)/(x-2) ≤ far k := by
  let x := (4:ℝ)^(k+1)
  have hx : 4 ≤ x := pow_four k
  have hden : 0 < x-2 := by linarith
  let z := (3:ℝ)/(2*(x-2))
  have hz : 0 < z := by dsimp [z]; positivity
  have hpot : potential (k+1)/potential k = 1+z := by
    change (1-2/((4:ℝ)^((k+1)+1))) / (1-2/x) = 1+3/(2*(x-2))
    rw [pow_succ]
    change (1-2/(x*4))/(1-2/x) = _
    field_simp
    ring
  change (x+2)/(x-2) ≤ (potential (k+1)/potential k)^3
  rw [hpot]
  have three : (x+2)/(x-2) ≤ 1+3*z := by
    dsimp [z]
    field_simp
    linarith
  exact three.trans (by nlinarith [sq_nonneg z, pow_nonneg hz.le 3])

private theorem cross_scale_ratio (q : ℕ) (hq : 0 < q) (b c : Fin L) (t u : Fin q) (h : b < c) :
    ratio q (b,t) (c,u) ≤ far (c.val-1-b.val) := by
  let k := c.val-1-b.val
  let x := (4:ℝ)^(k+1)
  let small : ℝ := node q (b,t)
  let big : ℝ := node q (c,u)
  have hgap : b.val+(k+1) = c.val := by dsimp [k]; have := h; omega
  have hx : 4 ≤ x := pow_four k
  have hbig : small < big := by dsimp [small,big]; exact_mod_cast scale_lt q hq (i := (b,t)) (j := (c,u)) h
  have htwo : x*small ≤ 2*big := by
    change (4:ℝ)^(k+1)*(node q (b,t):ℝ) ≤ 2*(node q (c,u):ℝ)
    simp only [node,Nat.cast_mul,Nat.cast_pow,Nat.cast_ofNat,Nat.cast_add]
    rw [show (4:ℝ)^c.val = 4^b.val*4^(k+1) by rw [← hgap, pow_add]]
    have ht : (t.val:ℝ) ≤ q := by exact_mod_cast t.isLt.le
    have hu : (0:ℝ) ≤ u.val := by positivity
    have hmul := mul_le_mul_of_nonneg_left (by linarith : (q:ℝ)+t.val ≤ 2*(q+u.val))
      (show 0 ≤ (4:ℝ)^b.val*4^(k+1) by positivity)
    linarith only [hmul]
  apply le_trans _ (far_scalar k)
  change (small+big)/|small-big| ≤ (x+2)/(x-2)
  rw [abs_of_neg (sub_neg.mpr hbig)]
  apply (div_le_div_iff₀ (by linarith) (by linarith)).mpr
  linarith only [htwo]


/-- Uniform product control over any number of scales carrying q offsets each. -/
theorem node_ratio_product_le (q : ℕ) (hq : 0 < q) (i : Fin L × Fin q) :
    (∏ j ∈ Finset.univ.erase i, (((node q i:ℝ)+(node q j:ℝ)) /
      |(node q i:ℝ)-(node q j:ℝ)|)) ≤ (2:ℝ)^(18*q) := by
  classical
  rcases i with ⟨b,t⟩
  let within (j : Fin L × Fin q) := if j.1 = b then profile (near q) t.val j.2.val else 1
  let apart (j : Fin L × Fin q) := profile far b.val j.1.val
  have hn (k : ℕ) : 0 ≤ near q k := by unfold near; positivity
  have hf (k : ℕ) : 0 ≤ far k := by unfold far; have := potential_pos k; have := potential_pos (k+1); positivity
  have hA (j : Fin L × Fin q) : 0 ≤ apart j := profile_nonneg hf _ _
  have diag : within (b,t) * apart (b,t) = 1 := by simp [within,apart,profile]
  have entry (j : Fin L × Fin q) (hne : j ≠ (b,t)) : ratio q (b,t) j ≤ within j * apart j := by
    rcases j with ⟨c,u⟩
    rcases lt_trichotomy b c with h | rfl | h
    · simpa [within,apart,profile,h.ne',h,not_lt_of_ge h.le] using cross_scale_ratio q hq b c t u h
    · have htu : t ≠ u := by intro e; exact hne (by rw [e])
      rcases lt_or_gt_of_ne htu with h | h
      · simpa [within,apart,profile,h,not_lt_of_ge h.le] using same_scale_ratio q b t u h
      · rw [ratio_comm]
        simpa [within,apart,profile,h,not_lt_of_ge h.le] using same_scale_ratio q b u t h
    · rw [ratio_comm]
      simpa [within,apart,profile,h.ne,h,not_lt_of_ge h.le] using cross_scale_ratio q hq c b u t h
  have fullW : (∏ j : Fin L × Fin q, within j) ≤ ((2:ℝ)^(5*q))^2 := by
    rw [Fintype.prod_prod_type]
    have row (c : Fin L) : (∏ u : Fin q, within (c,u)) =
        if c=b then ∏ u : Fin q, profile (near q) t.val u.val else 1 := by
      by_cases h : c=b <;> simp [within,h]
    simp_rw [row]
    simpa using profile_prod hn t ((2:ℝ)^(5*q)) (fun k h => near_side q k h)
  have fullA : (∏ j : Fin L × Fin q, apart j) ≤ ((8:ℝ)^2)^q := by
    rw [Fintype.prod_prod_type]
    simp only [apart,Fin.prod_const,Finset.prod_pow]
    exact pow_le_pow_left₀ (Finset.prod_nonneg fun i _ => profile_nonneg hf _ _)
      (profile_prod hf b 8 (fun k _ => far_side k)) q
  change (∏ j ∈ Finset.univ.erase (b,t), ratio q (b,t) j) ≤ _
  calc
    _ ≤ ∏ j ∈ Finset.univ.erase (b,t), within j * apart j := by
      apply Finset.prod_le_prod
      · intro j _
        unfold ratio
        positivity
      · intro j hj
        exact entry j (Finset.mem_erase.mp hj).1
    _ = ∏ j : Fin L × Fin q, within j * apart j := by
      have h := Finset.prod_erase_mul (s := Finset.univ) (fun j => within j * apart j) (Finset.mem_univ (b,t))
      simpa only [diag,mul_one] using h
    _ = (∏ j : Fin L × Fin q, within j) * (∏ j : Fin L × Fin q, apart j) := Finset.prod_mul_distrib
    _ ≤ ((2:ℝ)^(5*q))^2 * ((8:ℝ)^2)^q := mul_le_mul fullW fullA (Finset.prod_nonneg fun j _ => hA j) (by positivity)
    _ ≤ (2:ℝ)^(18*q) := by
      rw [show (8:ℝ) = 2^3 by norm_num, ← pow_mul, ← pow_mul, ← pow_mul, ← pow_add]
      exact pow_le_pow_right₀ (by norm_num) (by omega)


end SequenceOptim.Numerics.RectangularCauchyNodes
