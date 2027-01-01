import Mathlib

/-! # Precision of a real interval seed for arbitrary finite response tables -/
namespace SequenceOptim.Attention.LipschitzIntervalMemory

private abbrev I := Set.Icc (0 : ℝ) 1

/-- Independent binary answers require a separated seed for every labeling. -/
theorem labeled_query_packing {ι : Type*} [Fintype ι] (F : ι → I → ℝ) (K : NNReal)
    (e : ℝ) (he : e < 1/2) (hlip : ∀ i, LipschitzWith K (F i))
    (hall : ∀ t : ι → Bool, ∃ x, ∀ i, |F i x - (if t i then 1 else 0)| ≤ e) :
    ((2 : ℝ)^(Fintype.card ι)-1)*(1-2*e) ≤ K := by
  classical
  choose seed hseed using hall
  have sep {t u : ι → Bool} (htu : t ≠ u) :
      1-2*e ≤ (K:ℝ) * dist (seed t) (seed u) := by
    obtain ⟨i,hi⟩ := Function.ne_iff.mp htu
    have ht := abs_le.mp (hseed t i)
    have hu := abs_le.mp (hseed u i)
    have hdiff := abs_le.mp (show |F i (seed t)-F i (seed u)| ≤ _ from
      (hlip i).dist_le_mul _ _)
    cases h₁ : t i <;> cases h₂ : u i <;> simp [h₁,h₂] at hi ht hu <;> linarith
  have inj : Function.Injective seed := by
    intro t u h
    by_contra hne
    have d := sep hne
    rw [h,dist_self,mul_zero] at d
    linarith
  let seeds := Finset.univ.image seed
  let N := 2^(Fintype.card ι)
  have hc : seeds.card = N := by simp [seeds, Finset.card_image_of_injective _ inj,N]
  let ordered := seeds.orderEmbOfFin hc
  have gap {i j : Fin N} (hij : i < j) :
      1-2*e ≤ (K:ℝ) * ((ordered j : ℝ)-(ordered i : ℝ)) := by
    have from_table (a : Fin N) : ∃ t, seed t = ordered a := by
      obtain ⟨t,_,ht⟩ := Finset.mem_image.mp (seeds.orderEmbOfFin_mem hc a)
      exact ⟨t,ht⟩
    obtain ⟨t,ht⟩ := from_table i
    obtain ⟨u,hu⟩ := from_table j
    have neq : t ≠ u := by
      intro eq
      exact (ordered.strictMono hij).ne (ht.symm.trans (eq ▸ hu))
    have bound := sep neq
    rw [ht,hu] at bound
    simpa [Subtype.dist_eq, Real.dist_eq, abs_of_nonpos (sub_nonpos.mpr
      (show (ordered i : ℝ) ≤ (ordered j : ℝ) from ordered.monotone hij.le)),
      neg_sub] using bound
  have partial_sum (i : ℕ) (hi : i < N) :
      (i:ℝ)*(1-2*e) ≤ (K:ℝ) * (ordered ⟨i,hi⟩ : ℝ) := by
    induction i with
    | zero => simpa using mul_nonneg K.property (ordered ⟨0,hi⟩).property.1
    | succ i ih =>
      have prev := ih (by omega)
      have next := @gap ⟨i,by omega⟩ ⟨i+1,hi⟩ (by exact Nat.lt_succ_self i)
      push_cast
      linarith
  have hN : 0 < N := pow_pos (by decide) _
  have top := partial_sum (N-1) (by omega)
  have last := (ordered ⟨N-1,by omega⟩).property.2
  have room := mul_le_mul_of_nonneg_left last K.property
  rw [Nat.cast_sub (by omega : 1 ≤ N), Nat.cast_one] at top
  simpa [N] using top.trans (by simpa using room)

/-- The depth-h roster contains all 2^h binary words. -/
theorem depth_lipschitz_cost (h : ℕ) (T : Bool → I → I) (r : I → ℝ)
    (L D : NNReal) (e : ℝ) (he : e < 1/2) (hT : ∀ b, LipschitzWith L (T b))
    (hr : LipschitzWith D r) (hall : ∀ t : (Fin h → Bool) → Bool, ∃ x, ∀ w,
      |r ((List.ofFn w).foldl (fun s b => T b s) x) - (if t w then 1 else 0)| ≤ e) :
    ((2:ℝ)^(2^h:ℕ)-1)*(1-2*e) ≤ (D:ℝ)*(L:ℝ)^h := by
  have run (w : List Bool) :
      LipschitzWith (L^w.length) (fun x => w.foldl (fun s b => T b s) x) := by
    induction w with
    | nil =>
      change LipschitzWith (L^0) (@id I)
      rw [pow_zero]
      exact LipschitzWith.id
    | cons b w ih => simpa [pow_succ,Function.comp_def] using ih.comp (hT b)
  have hw (w : Fin h → Bool) : LipschitzWith (D*L^h)
      (fun x => r ((List.ofFn w).foldl (fun s b => T b s) x)) := by
    simpa [Function.comp_def] using hr.comp (run (List.ofFn w))
  simpa using labeled_query_packing _ _ e he hw hall

private theorem large_depth (p q : ℕ) : ∃ h : ℕ, q+p*h < 2^h := by
  let k := 2*(p+q+1)
  refine ⟨k+k,?_⟩
  have hk := k.lt_two_pow_self
  have sq := Nat.mul_le_mul (Nat.succ_le_of_lt hk) (Nat.succ_le_of_lt hk)
  rw [pow_add]
  apply lt_of_lt_of_le _ sq
  dsimp [k]
  nlinarith

/-- Every fixed Lipschitz interval machine misses a binary table on some depth
at every prescribed uniform error strictly below one half. -/
theorem misses_binary_table (T : Bool → I → I) (r : I → ℝ) (L D : NNReal)
    (e : ℝ) (he : e < 1/2) (hT : ∀ b, LipschitzWith L (T b)) (hr : LipschitzWith D r) :
    ∃ h : ℕ, ∃ t : (Fin h → Bool) → Bool, ∀ x, ∃ w,
      e < |r ((List.ofFn w).foldl (fun s b => T b s) x) - (if t w then 1 else 0)| := by
  classical
  obtain ⟨p,hp⟩ := pow_unbounded_of_one_lt (L:ℝ) (by norm_num : (1:ℝ) < 2)
  let gap := 1-2*e
  have hg : 0 < gap := by dsimp [gap]; linarith
  obtain ⟨q,hq⟩ := pow_unbounded_of_one_lt ((D:ℝ)/gap+1) (by norm_num : (1:ℝ) < 2)
  obtain ⟨h,hh⟩ := large_depth p q
  by_contra! hall
  have lower := depth_lipschitz_cost h T r L D e he hT hr (hall h)
  have upper : (D:ℝ)*(L:ℝ)^h ≤ ((2:ℝ)^q-1)*gap*((2:ℝ)^p)^h := by
    have hD : (D:ℝ) ≤ ((2:ℝ)^q-1)*gap := (div_le_iff₀ hg).mp (by linarith)
    exact mul_le_mul hD (pow_le_pow_left₀ L.property hp.le _) (pow_nonneg L.property _)
      (le_trans D.property hD)
  have mult : 1 ≤ ((2:ℝ)^p)^h := one_le_pow₀ (one_le_pow₀ (by norm_num) ) 
  have combine : (2:ℝ)^q * ((2:ℝ)^p)^h < 2^(2^h:ℕ) := by
    rw [←pow_mul,←pow_add]
    exact pow_lt_pow_right₀ (by norm_num) hh
  have smaller := mul_lt_mul_of_pos_right combine hg
  have absorb := mul_le_mul_of_nonneg_right mult hg.le
  change ((2:ℝ)^(2^h:ℕ)-1)*gap ≤ _ at lower
  linarith only [lower, upper, smaller, absorb]

end SequenceOptim.Attention.LipschitzIntervalMemory
