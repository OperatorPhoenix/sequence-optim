import SequenceOptim.Attention.UnequalSoftmaxMemory

/-!
# Real projection diagonals and arbitrary-width delayed attention

A plane rotation of two Parseval frame vectors restores two target diagonal
entries after rounding one of them to an endpoint.
-/

namespace SequenceOptim.Attention.SoftmaxAllWidths

open SequenceOptim.Attention.SoftmaxQueryWidth
open scoped BigOperators InnerProductSpace
open Set

noncomputable section

private abbrev V (m : ℕ) := EuclideanSpace ℝ (Fin m)

private def Parseval {G : Type*} [Fintype G] {m : ℕ} (f : G → V m) : Prop :=
  ∀ z, ∑ i, (inner ℝ (f i) z)^2 = ‖z‖^2

private theorem pair_sum {G : Type*} [Fintype G] {i j : G} (hij : i ≠ j)
    (f g : G → ℝ) (hp : f i + f j = g i + g j)
    (ho : ∀ k, k ≠ i → k ≠ j → f k = g k) : ∑ k, f k = ∑ k, g k := by
  classical
  let A : Finset G := {i,j}
  rw [← Finset.sum_add_sum_compl A f, ← Finset.sum_add_sum_compl A g]
  congr 1
  · simpa [A,hij] using hp
  · apply Finset.sum_congr rfl
    intro k hk
    have h : k ≠ i ∧ k ≠ j := by simpa [A] using hk
    exact ho k h.1 h.2

private theorem zero_one_sum {G : Type*} [DecidableEq G] (A : Finset G) (d : G → ℝ)
    (h : ∀ i ∈ A, d i = 0 ∨ d i = 1) :
    ∑ i ∈ A, d i = ((A.filter fun i => d i = 1).card : ℝ) := by
  classical
  calc
    ∑ i ∈ A, d i = ∑ i ∈ A, (if d i = 1 then (1 : ℝ) else 0) := by
      apply Finset.sum_congr rfl
      intro i hi
      rcases h i hi with e | e <;> simp [e]
    _ = _ := by simp [Finset.sum_boole]

private theorem endpoint_frame {G : Type*} [Fintype G] {m : ℕ} (d : G → ℝ)
    (h : ∀ i, d i = 0 ∨ d i = 1) (hs : ∑ i, d i = m) :
    ∃ f : G → V m, Parseval f ∧ ∀ i, ‖f i‖^2 = d i := by
  classical
  let B := Finset.univ.filter fun i => d i = 1
  have hb : B.card = m := by
    exact_mod_cast (zero_one_sum Finset.univ d (fun i _ => h i)).symm.trans hs
  let b := B.equivFinOfCardEq hb
  let f (i : G) : V m := if hi : i ∈ B then EuclideanSpace.single (b ⟨i,hi⟩) 1 else 0
  refine ⟨f, fun z => ?_, fun i => ?_⟩
  · calc
      _ = ∑ j ∈ B, (inner ℝ (f j) z)^2 :=
        (Finset.sum_subset (Finset.subset_univ B) (fun i _ hi => by simp [f,hi])).symm
      _ = ∑ j : ↥B, (inner ℝ (f j.val) z)^2 := (Finset.sum_coe_sort B _).symm
      _ = ∑ j : ↥B, (z (b j))^2 := by
        apply Finset.sum_congr rfl
        intro j _
        simp [f,j.property,EuclideanSpace.inner_single_left]
      _ = ∑ j, (z j)^2 := b.sum_comp (fun j => (z j)^2)
      _ = _ := (EuclideanSpace.real_norm_sq_eq z).symm
  · by_cases hi : i ∈ B
    · have hd : d i = 1 := (Finset.mem_filter.mp hi).2
      simp [f,hi,hd,EuclideanSpace.single]
    · have hd : d i = 0 := (h i).resolve_right (fun e => hi (by simp [B,e]))
      simp [f,hi,hd]

private theorem fractional_partner {G : Type*} [Fintype G] {m : ℕ} (d : G → ℝ)
    (h0 : ∀ i, 0 ≤ d i) (h1 : ∀ i, d i ≤ 1) (hs : ∑ i, d i = m)
    (i : G) (hi : 0 < d i ∧ d i < 1) : ∃ j, j ≠ i ∧ 0 < d j ∧ d j < 1 := by
  classical
  by_contra! h
  let B := Finset.univ.erase i
  have he (j) (hj : j ∈ B) : d j = 0 ∨ d j = 1 := by
    have hji := (Finset.mem_erase.mp hj).1
    by_cases hp : 0 < d j
    · exact Or.inr (le_antisymm (h1 j) (h j hji hp))
    · exact Or.inl (le_antisymm (not_lt.mp hp) (h0 j))
  let k := (B.filter fun j => d j = 1).card
  have heq : (k : ℝ) + d i = m := by
    rw [show (k : ℝ) = ∑ j ∈ B, d j from (zero_one_sum B d he).symm]
    exact (Finset.sum_erase_add _ _ (Finset.mem_univ i)).trans hs
  have lo : (k : ℝ) < m := by linarith [hi.1]
  have up : (m : ℝ) < k + 1 := by linarith [hi.2]
  have hkm : k < m := by exact_mod_cast lo
  have hmk : m < k + 1 := by exact_mod_cast up
  omega

private theorem rotate_sq (a b c s : ℝ) (h : c^2+s^2=1) :
    (c*a+s*b)^2+(-s*a+c*b)^2 = a^2+b^2 := by
  calc
    _ = (c^2+s^2)*(a^2+b^2) := by ring
    _ = _ := by rw [h,one_mul]

private theorem rotate_norm {m : ℕ} (u v : V m) (c s : ℝ) (h : c^2+s^2=1) :
    ‖c • u + s • v‖^2 + ‖(-s) • u + c • v‖^2 = ‖u‖^2+‖v‖^2 := by
  simp only [EuclideanSpace.real_norm_sq_eq, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro k _
  exact rotate_sq (u k) (v k) c s h

private theorem restore_pair {G : Type*} [Fintype G] {m : ℕ} (f : G → V m) (hf : Parseval f)
    {i j : G} (hij : i ≠ j) (a b : ℝ)
    (hlo : ‖f i‖^2 ≤ a) (hhi : a ≤ ‖f j‖^2) (ht : a+b = ‖f i‖^2+‖f j‖^2) :
    ∃ g : G → V m, Parseval g ∧ ‖g i‖^2 = a ∧ ‖g j‖^2 = b ∧
      ∀ k, k ≠ i → k ≠ j → g k = f k := by
  classical
  let F (t : ℝ) := ‖Real.cos t • f i + Real.sin t • f j‖^2
  have hcont : Continuous F := by dsimp [F]; fun_prop
  have hmem : a ∈ Icc (F 0) (F (Real.pi/2)) := by simpa [F] using And.intro hlo hhi
  obtain ⟨t, _, ha⟩ := intermediate_value_Icc (by positivity : 0 ≤ Real.pi / 2) hcont.continuousOn hmem
  let c := Real.cos t
  let s := Real.sin t
  have hcs : c^2+s^2=1 := Real.cos_sq_add_sin_sq t
  let u := c • f i + s • f j
  let v := (-s) • f i + c • f j
  have hua : ‖u‖^2 = a := ha
  have hvb : ‖v‖^2 = b := by linarith [rotate_norm (f i) (f j) c s hcs]
  let g (k : G) := if k=i then u else if k=j then v else f k
  have gi : g i = u := by simp [g]
  have gj : g j = v := by simp [g,hij.symm]
  have go (k) (hki : k ≠ i) (hkj : k ≠ j) : g k = f k := by simp [g,hki,hkj]
  refine ⟨g, ?_, gi ▸ hua, gj ▸ hvb, go⟩
  intro z
  rw [← hf z]
  apply pair_sum hij
  · simp only [gi,gj,u,v,inner_add_left,real_inner_smul_left]
    exact rotate_sq _ _ c s hcs
  · intro k hki hkj
    rw [go k hki hkj]

private def frac {G : Type*} [Fintype G] (d : G → ℝ) : Finset G :=
  Finset.univ.filter (fun i => 0 < d i ∧ d i < 1)

private theorem frame_exists {G : Type*} [Fintype G] {m : ℕ} (d : G → ℝ)
    (h0 : ∀ i, 0 ≤ d i) (h1 : ∀ i, d i ≤ 1) (hs : ∑ i, d i = m) :
    ∃ f : G → V m, Parseval f ∧ ∀ i, ‖f i‖^2 = d i := by
  classical
  by_cases hb : ∀ i, d i = 0 ∨ d i = 1
  · exact endpoint_frame d hb hs
  push Not at hb
  obtain ⟨i, hi0, hi1⟩ := hb
  have hi : 0 < d i ∧ d i < 1 := ⟨lt_of_le_of_ne (h0 i) hi0.symm, lt_of_le_of_ne (h1 i) hi1⟩
  obtain ⟨j, hji, hj0,hj1⟩ := fractional_partner d h0 h1 hs i hi
  obtain ⟨l,r,hl0,hr1,hli,hir,hlr,hend⟩ :
      ∃ l r : ℝ, 0 ≤ l ∧ r ≤ 1 ∧ l ≤ d i ∧ d i ≤ r ∧ l+r=d i+d j ∧ (l=0 ∨ r=1) := by
    by_cases ht : d i+d j ≤ 1
    · exact ⟨0,d i+d j,le_rfl,ht,h0 i,by linarith,by ring,Or.inl rfl⟩
    · exact ⟨d i+d j-1,1,by linarith,le_rfl,by linarith,h1 i,by ring,Or.inr rfl⟩
  let d' (k : G) := if k=i then l else if k=j then r else d k
  have di : d' i = l := by simp [d']
  have dj : d' j = r := by simp [d',hji]
  have doff (k) (hki : k ≠ i) (hkj : k ≠ j) : d' k = d k := by simp [d',hki,hkj]
  have hbound (k) : 0 ≤ d' k ∧ d' k ≤ 1 := by
    by_cases hki : k=i
    · subst k; rw [di]; exact ⟨hl0,hli.trans (h1 i)⟩
    by_cases hkj : k=j
    · subst k; rw [dj]; exact ⟨(h0 i).trans hir,hr1⟩
    rw [doff k hki hkj]
    exact ⟨h0 k,h1 k⟩
  have hsum : ∑ k, d' k = m := (pair_sum hji.symm d' d (by rw [di,dj,hlr]) doff).trans hs
  have less : (frac d').card < (frac d).card := by
    apply Finset.card_lt_card
    apply Finset.ssubset_iff_subset_ne.mpr
    constructor
    · intro k hk
      simp only [frac,Finset.mem_filter,Finset.mem_univ,true_and] at hk ⊢
      by_cases ki : k=i
      · simpa [ki] using hi
      by_cases kj : k=j
      · simpa [kj] using And.intro hj0 hj1
      rwa [doff k ki kj] at hk
    · intro heq
      rcases hend with hl | hr
      · have hh : i ∈ frac d' := heq ▸ (by simpa [frac] using hi : i ∈ frac d)
        simp [frac,di,hl] at hh
      · have hh : j ∈ frac d' := heq ▸ (by simpa [frac] using And.intro hj0 hj1 : j ∈ frac d)
        simp [frac,dj,hr] at hh
  obtain ⟨f,hf,hd⟩ := frame_exists d' (fun k => (hbound k).1) (fun k => (hbound k).2) hsum
  obtain ⟨g,hg,gi,gj,go⟩ := restore_pair f hf hji.symm (d i) (d j)
    (by rw [hd,di]; exact hli) (by rw [hd,dj]; exact hir) (by rw [hd,hd,di,dj,hlr])
  refine ⟨g,hg,fun k => ?_⟩
  by_cases ki : k=i
  · simpa [ki] using gi
  by_cases kj : k=j
  · simpa [kj] using gj
  rw [go k ki kj,hd,doff k ki kj]
termination_by (frac d).card

/-- Every finite diagonal in the unit cube with integer sum is attained by a real
orthogonal projection of exactly that rank. This includes rank zero and full rank. -/
theorem prescribed_projection_diagonal {G : Type*} [Fintype G] [DecidableEq G] (m : ℕ) (d : G → ℝ)
    (h0 : ∀ i, 0 ≤ d i) (h1 : ∀ i, d i ≤ 1) (hs : ∑ i, d i = m) :
    ∃ W : Submodule ℝ (EuclideanSpace ℝ G), Module.finrank ℝ W = m ∧
      ∀ i, ‖W.starProjection (EuclideanSpace.single i 1)‖^2 = d i := by
  obtain ⟨f,hf,hd⟩ := frame_exists d h0 h1 hs
  let A : V m →ₗ[ℝ] EuclideanSpace ℝ G :=
    (WithLp.linearEquiv 2 ℝ _).symm.toLinearMap.comp (LinearMap.pi fun i => innerₛₗ ℝ (f i))
  have ha (z : V m) (i : G) : A z i = inner ℝ (f i) z := rfl
  have hn (z : V m) : ‖A z‖ = ‖z‖ := by
    have hx : ‖A z‖^2 = ‖z‖^2 := by rw [EuclideanSpace.real_norm_sq_eq]; simpa only [ha] using hf z
    nlinarith [norm_nonneg (A z),norm_nonneg z]
  let L : V m →ₗᵢ[ℝ] EuclideanSpace ℝ G := ⟨A,hn⟩
  refine ⟨LinearMap.range A, ?_, fun i => ?_⟩
  · rw [LinearMap.finrank_range_of_inj L.injective]
    simp [V]
  have hp : (LinearMap.range A).starProjection (EuclideanSpace.single i 1) = A (f i) := by
    apply Submodule.eq_starProjection_of_mem_of_inner_eq_zero (K := LinearMap.range A) (v := A (f i))
      (show A (f i) ∈ LinearMap.range A from ⟨f i,rfl⟩)
    rintro _ ⟨z,rfl⟩
    rw [inner_sub_left,EuclideanSpace.inner_single_left]
    change _ - inner ℝ (L (f i)) (L z) = 0
    simp [L.inner_map_map,ha]
  rw [hp,hn,hd]


private theorem complete_diagonal {G : Type*} [Fintype G] (m : ℕ) (a : G → ℝ)
    (h0 : ∀ i, 0 ≤ a i) (h1 : ∀ i, a i ≤ 1) (hb : ∑ i, a i ≤ (m : ℝ)) :
    ∃ d : G ⊕ Fin m → ℝ, (∀ i, 0 ≤ d i) ∧ (∀ i, d i ≤ 1) ∧
      (∑ i, d i = m) ∧ ∀ g, d (.inl g) = a g := by
  let A := ∑ i, a i
  have hA : 0 ≤ A := Finset.sum_nonneg (fun i _ => h0 i)
  let t := ((m : ℝ)-A)/m
  have ht0 : 0 ≤ t := div_nonneg (sub_nonneg.mpr hb) (Nat.cast_nonneg _)
  have ht1 : t ≤ 1 := by
    by_cases hm : m = 0
    · simp [t,hm]
    · exact (div_le_iff₀ (by exact_mod_cast Nat.pos_of_ne_zero hm : 0 < (m : ℝ))).mpr (by linarith)
  refine ⟨Sum.elim a (fun _ => t), fun i => ?_, fun i => ?_, ?_, fun _ => rfl⟩
  · cases i with | inl x => exact h0 x | inr _ => exact ht0
  · cases i with | inl x => exact h1 x | inr _ => exact ht1
  · simp only [Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr, Finset.sum_const,
      Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
    change A + m * (((m : ℝ)-A)/m) = m
    by_cases hm : m = 0
    · subst m
      have hz : A = 0 := le_antisymm (by simpa using hb) hA
      simp [hz]
    · field_simp
      ring

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- Exact absolute error budget for positively scaled orthonormal queries, using
any width of value-linear memory and any query-dependent decoder. -/
theorem orthogonal_width_iff {G : Type*} [Fintype G] [Nonempty G]
    (u : G → E) (hu : Orthonormal ℝ u) (s : G → ℝ) (hs : ∀ g, 0 < s g) (m : ℕ) (ε : ℝ) :
    ε ∈ rowAchievable (fun g => s g • u g) m ↔
      0 ≤ ε ∧ ∑ g, max 0 (1 - (ε / s g)^2) ≤ (m : ℝ) := by
  classical
  constructor
  · intro h
    obtain ⟨W, hd, hW⟩ := (rowAchievable_iff_subspace _ _ _).mp h
    have hres (g) : s g * ‖Wᗮ.starProjection (u g)‖ ≤ ε := by
      have hb := hW g
      rw [map_smul, ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (hs g)] at hb
      rwa [sub_eq_of_eq_add' (W.starProjection_add_starProjection_orthogonal _).symm] at hb
    let j : G := Classical.choice inferInstance
    have he := (mul_nonneg (hs j).le (norm_nonneg _)).trans (hres j)
    refine ⟨he, ?_⟩
    have hpoint (g) : max 0 (1 - (ε / s g)^2) ≤ ‖W.starProjection (u g)‖^2 := by
      apply max_le (sq_nonneg _)
      have hh : ‖Wᗮ.starProjection (u g)‖ ≤ ε / s g := (le_div_iff₀ (hs g)).mpr (by simpa [mul_comm] using hres g)
      have hp := W.norm_sq_eq_add_norm_sq_starProjection (u g)
      rw [hu.norm_eq_one] at hp
      have hsq := pow_le_pow_left₀ (norm_nonneg _) hh 2
      linarith
    exact (Finset.sum_le_sum (fun g _ => hpoint g)).trans
      ((UnequalSoftmaxMemory.projection_budget u hu W).trans (by exact_mod_cast hd))
  · rintro ⟨he,hb⟩
    let a (g : G) := max 0 (1 - (ε/s g)^2)
    obtain ⟨d,hd0,hd1,hdm,hda⟩ := complete_diagonal m a (fun g => le_max_left _ _)
      (fun g => max_le zero_le_one (by linarith [sq_nonneg (ε/s g)])) hb
    obtain ⟨W,hd,hdiag⟩ := prescribed_projection_diagonal m d hd0 hd1 hdm
    let e (g : G) : EuclideanSpace ℝ (G ⊕ Fin m) := EuclideanSpace.single (.inl g) 1
    have hg (g : G) : ‖e g - W.starProjection (e g)‖^2 ≤ (ε/s g)^2 := by
      have hh := W.norm_sq_eq_add_norm_sq_starProjection (e g)
      have heq : e g - W.starProjection (e g) = Wᗮ.starProjection (e g) :=
        sub_eq_of_eq_add' (W.starProjection_add_starProjection_orthogonal _).symm
      rw [heq]
      have hen : ‖e g‖=1 := by simp [e, EuclideanSpace.single]
      have hde : ‖W.starProjection (e g)‖^2 = a g := (hdiag (.inl g)).trans (hda g)
      rw [hen,hde] at hh
      linarith [le_max_right 0 (1-(ε/s g)^2)]
    obtain ⟨S,D,hD⟩ : ε ∈ rowAchievable (fun g => s g • e g) m := by
      apply (rowAchievable_iff_subspace _ _ _).mpr
      refine ⟨W, hd.le,fun g => ?_⟩
      rw [map_smul, ← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (hs g)]
      apply le_of_sq_le_sq _ he
      rw [mul_pow]
      calc
        _ ≤ (s g)^2*(ε/s g)^2 := mul_le_mul_of_nonneg_left (hg g) (sq_nonneg _)
        _ = _ := by field_simp [(hs g).ne']
    let T : E →ₗ[ℝ] EuclideanSpace ℝ (G ⊕ Fin m) :=
      (WithLp.linearEquiv 2 ℝ _).symm.toLinearMap.comp
        (LinearMap.pi (Sum.elim (fun g => innerₛₗ ℝ (u g)) (fun _ => 0)))
    have hTin (x : E) (g : G) : T x (.inl g) = inner ℝ (u g) x := rfl
    have hTout (x : E) (i : Fin m) : T x (.inr i) = 0 := rfl
    refine ⟨S.comp T,D,fun x hx g => ?_⟩
    have hn : ‖T x‖ ≤ ‖x‖ := by
      apply le_of_sq_le_sq _ (norm_nonneg _)
      rw [EuclideanSpace.real_norm_sq_eq,Fintype.sum_sum_type]
      simpa only [hTin,hTout,zero_pow (by decide : (2:ℕ) ≠ 0),Finset.sum_const_zero,
        add_zero,Real.norm_eq_abs,sq_abs] using hu.sum_inner_products_le x (s := Finset.univ)
    have hresp : inner ℝ (s g • e g) (T x) = inner ℝ (s g • u g) x := by
      simp [real_inner_smul_left,e,EuclideanSpace.inner_single_left,hTin]
    simpa only [LinearMap.comp_apply,← hresp] using hD (T x) (hn.trans hx) g

open SequenceOptim.Attention.UnequalSoftmaxMemory
open SequenceOptim.Attention.VectorSoftmaxHullWidth

/-- Exact all-width criterion for public key multisets consisting of hull vertices.
The independent per-token values vary over the Euclidean unit ball. -/
theorem all_vertex_width_iff {n : ℕ} [DecidableEq E] (hn : 0 < n) (k : Fin n → E)
    (hex : ∀ i, k i ∈ (keyHull k).extremePoints ℝ) (m : ℕ) (ε : ℝ) :
    ε ∈ rowAchievable (vectorRow k) m ↔ 0 ≤ ε ∧
      ∑ x ∈ sites k, max 0 (1 - ((keyFiber k x).card : ℝ) * ε^2) ≤ (m : ℝ) := by
  letI : Nonempty ↥(sites k) := ⟨⟨k ⟨0,hn⟩, Finset.mem_image.mpr ⟨_, Finset.mem_univ _, rfl⟩⟩⟩
  obtain ⟨s,u,hs,hu,hrows,heq⟩ := mean_rows_orthonormal_form k
  rw [all_vertex_iff_mean_rows hn k hex, ← hrows, orthogonal_width_iff _ hu s hs]
  simp only [heq]
  rw [Finset.sum_coe_sort (sites k) (fun x => max 0 (1 - ((keyFiber k x).card : ℝ)*ε^2))]


/-- A rational lower certificate for each subset of vertices: its excess size
over the storage width divided by its total multiplicity. -/
def subsetThresholdAt {X : Type*} (m : ℕ) (V : Finset X) (c : X → ℝ) : ℝ :=
  V.powerset.sup' ⟨∅, Finset.mem_powerset.mpr (Finset.empty_subset _)⟩
    (fun J => ((J.card - m : ℕ) : ℝ) / ∑ x ∈ J, c x)

private theorem threshold_iff {X : Type*} (m : ℕ) (V : Finset X) (c : X → ℝ)
    (hc : ∀ x ∈ V, 0 < c x) (t : ℝ) (ht : 0 ≤ t) :
    (∑ x ∈ V, max 0 (1 - c x*t)) ≤ (m : ℝ) ↔ subsetThresholdAt m V c ≤ t := by
  classical
  let f (x : X) := 1-c x*t
  have hs (J : Finset X) : ∑ x ∈ J, f x = (J.card : ℝ) - (∑ x ∈ J, c x)*t := by
    simp [f,Finset.sum_sub_distrib,Finset.sum_mul]
  have bound (J : Finset X) (hJ : J ⊆ V) :
      (∑ x ∈ J, f x) ≤ (m : ℝ) ↔ ((J.card - m : ℕ) : ℝ) / (∑ x ∈ J, c x) ≤ t := by
    rcases J.eq_empty_or_nonempty with rfl | hne
    · simp [ht]
    have hpos := Finset.sum_pos (fun x hx => hc x (hJ hx)) hne
    rw [div_le_iff₀ hpos,hs]
    by_cases hj : m ≤ J.card
    · rw [Nat.cast_sub hj]
      constructor <;> intro h <;> linarith
    · rw [Nat.sub_eq_zero_of_le (le_of_not_ge hj),Nat.cast_zero]
      have hj' : (J.card : ℝ) ≤ m := by exact_mod_cast (le_of_not_ge hj)
      have hp := mul_nonneg hpos.le ht
      constructor <;> intro h <;> nlinarith
  rw [subsetThresholdAt, Finset.sup'_le_iff]
  constructor
  · intro h J hJ
    have hsub := Finset.mem_powerset.mp hJ
    apply (bound J hsub).mp
    exact (Finset.sum_le_sum (fun x (_ : x ∈ J) => le_max_right 0 (f x))).trans
      ((Finset.sum_le_sum_of_subset_of_nonneg hsub (fun x _ _ => le_max_left 0 (f x))).trans h)
  · intro h
    let P := V.filter fun x => 0 ≤ f x
    have hh := (bound P (Finset.filter_subset _ _)).mpr (h P (Finset.mem_powerset.mpr (Finset.filter_subset _ _)))
    calc
      _ = ∑ x ∈ P, f x := by
        rw [Finset.sum_filter]
        apply Finset.sum_congr rfl
        intro x _
        change max 0 (f x) = _
        by_cases hx : 0 ≤ f x
        · simp [hx]
        · simp [hx,max_eq_left (le_of_not_ge hx)]
      _ ≤ _ := hh

/-- The exact optimal squared error is a finite maximum of rational numbers
that depend only on the multiplicities of the key locations. -/
theorem all_vertex_subset_isLeast {n : ℕ} [DecidableEq E] (hn : 0 < n) (k : Fin n → E)
    (hex : ∀ i, k i ∈ (keyHull k).extremePoints ℝ) (m : ℕ) :
    IsLeast (rowAchievable (vectorRow k) m)
      (Real.sqrt (subsetThresholdAt m (sites k) (fun x => ((keyFiber k x).card : ℝ)))) := by
  let c (x : E) : ℝ := (keyFiber k x).card
  let R := subsetThresholdAt m (sites k) c
  have hc (x) (hx : x ∈ sites k) : 0 < c x := by
    obtain ⟨i,_,hi⟩ := Finset.mem_image.mp hx
    have hmem : i ∈ keyFiber k x := by simpa [keyFiber] using hi
    dsimp [c]
    exact_mod_cast Finset.card_pos.mpr ⟨i,hmem⟩
  have hnonneg : 0 ≤ R := by
    have hm : (∅ : Finset E) ∈ (sites k).powerset := Finset.mem_powerset.mpr (Finset.empty_subset _)
    have hh := Finset.le_sup' (s := (sites k).powerset) (fun J => ((J.card-m : ℕ) : ℝ) / ∑ x ∈ J, c x) hm
    simpa [R, subsetThresholdAt] using hh
  constructor
  · apply (all_vertex_width_iff hn k hex m _).mpr
    refine ⟨Real.sqrt_nonneg _, ?_⟩
    change (∑ x ∈ sites k, max 0 (1 - c x * (Real.sqrt R)^2)) ≤ (m : ℝ)
    rw [Real.sq_sqrt hnonneg]
    exact (threshold_iff m (sites k) c hc R hnonneg).mpr le_rfl
  · intro ε hε
    obtain ⟨he,hb⟩ := (all_vertex_width_iff hn k hex m ε).mp hε
    exact Real.sqrt_le_iff.mpr ⟨he,(threshold_iff m (sites k) c hc (ε^2) (sq_nonneg ε)).mp hb⟩

/-- With all logits freely queryable, the trace lower bound is attained in every
dimension and at every width, even when width and token count are coprime. -/
theorem free_logits_isLeast {n : ℕ} (hn : 0 < n) (m : ℕ) :
    IsLeast (rowAchievable (freeRows n) m) (Real.sqrt (1 - (m : ℝ)/n)) := by
  letI : Nonempty (Fin n) := ⟨⟨0,hn⟩⟩
  refine ⟨(freeRows_iff_vertices hn _).mpr ?_, fun _ h => freeRows_trace_floor hn h⟩
  have hu : Orthonormal ℝ (@vertex n) := EuclideanSpace.orthonormal_single
  have hr := orthogonal_width_iff (@vertex n) hu (fun _ => 1) (fun _ => zero_lt_one) m
    (Real.sqrt (1 - (m : ℝ)/n))
  simp only [one_smul, div_one, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hr
  apply hr.mpr
  refine ⟨Real.sqrt_nonneg _,?_⟩
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  by_cases hmn : m ≤ n
  · have hq : (m : ℝ)/n ≤ 1 := (div_le_one hn').mpr (by exact_mod_cast hmn)
    rw [Real.sq_sqrt (by linarith), sub_sub_cancel, max_eq_right (by positivity)]
    field_simp
    exact le_rfl
  · have hh : (n : ℝ) ≤ m := by exact_mod_cast le_of_not_ge hmn
    have hq := (one_le_div hn').mpr hh
    simpa [Real.sqrt_eq_zero_of_nonpos (by linarith : 1-(m : ℝ)/n≤0)] using hh


end
end SequenceOptim.Attention.SoftmaxAllWidths

