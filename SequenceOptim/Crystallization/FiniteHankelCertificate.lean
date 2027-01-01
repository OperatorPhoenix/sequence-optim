import SequenceOptim.Crystallization.SwitchedHankelRealization

/-!
# Bounded Hankel witnesses and identification from one-letter shifts

For a width-`r` switched linear realization, prefix states and suffix observations factor
each Hankel block. A nonsingular square block and its one-letter shifts determine the
transitions up to a simultaneous change of basis among realizations of the same width.
-/

namespace SequenceOptim.Crystallization.FiniteHankelCertificate

open SequenceOptim.Crystallization.SwitchedHankelRealization

variable {K α : Type} [Field K] {r : ℕ}

/-- The coordinate space of a width-r linear machine. -/
abbrev State (K : Type) (r : ℕ) := Fin r → K

/-- Exact output from the initial state after processing the whole word. -/
def response (x : State K r) (T : α → State K r →ₗ[K] State K r) (o : State K r →ₗ[K] K) (w : List α) :=
  o (wordMap T w x)

/-- Rows correspond to selected suffixes and columns to selected prefixes. -/
def block (f : List α → K) (p s : Fin r → List α) : Matrix (Fin r) (Fin r) K :=
  Matrix.of fun i j => f (p j ++ s i)

private def observe {n : ℕ} (T : α → State K n →ₗ[K] State K n) (o : State K n →ₗ[K] K)
    (s : Fin r → List α) : State K n →ₗ[K] State K r :=
  LinearMap.pi fun i => o.comp (wordMap T (s i))

private theorem obs_column {n : ℕ} (x : State K n) (T : α → State K n →ₗ[K] State K n)
    (o : State K n →ₗ[K] K) (p s : Fin r → List α) (j : Fin r) :
    observe T o s (wordMap T (p j) x) = (block (response x T o) p s).col j := by
  funext i
  exact congrArg o (wordMap_append T (p j) (s i) x).symm

/-- An invertible finite response minor certifies a minimum hidden dimension for
every linear realization of its entries, including machines with redundant states. -/
theorem width_ge_of_invertible_block {n : ℕ} (x : State K n) (T : α → State K n →ₗ[K] State K n)
    (o : State K n →ₗ[K] K) (p s : Fin r → List α)
    (hd : (block (response x T o) p s).det ≠ 0) : r ≤ n := by
  have hstates : LinearIndependent K (fun i => wordMap T (p i) x) := by
    apply LinearIndependent.of_comp (observe T o s)
    simpa only [Function.comp_def, obs_column] using Matrix.linearIndependent_cols_of_det_ne_zero hd
  simpa [State] using hstates.fintype_card_le_finrank

private theorem basis_at_block (x : State K r) (T : α → State K r →ₗ[K] State K r)
    (o : State K r →ₗ[K] K) (p s : Fin r → List α)
    (hdet : (block (response x T o) p s).det ≠ 0) :
    (∃ b : Module.Basis (Fin r) K (State K r), ∀ i, b i = wordMap T (p i) x) ∧
      Function.Injective (observe T o s) := by
  have hcol := Matrix.linearIndependent_cols_of_det_ne_zero hdet
  have hstates : LinearIndependent K (fun i => wordMap T (p i) x) := by
    apply LinearIndependent.of_comp (observe T o s)
    simpa only [Function.comp_def, obs_column] using hcol
  have hdim : Fintype.card (Fin r) = Module.finrank K (State K r) := by simp [State]
  refine ⟨⟨basisOfLinearIndependentOfCardEqFinrank' _ hstates hdim, fun i => ?_⟩, ?_⟩
  · exact congrFun (coe_basisOfLinearIndependentOfCardEqFinrank' _ hstates hdim) i
  apply LinearMap.injective_iff_surjective.mpr
  apply LinearMap.range_eq_top.mp
  apply top_unique
  rw [← hcol.span_eq_top_of_card_eq_finrank' hdim]
  apply Submodule.span_le.mpr
  rintro _ ⟨i, rfl⟩
  exact ⟨wordMap T (p i) x, obs_column x T o p s i⟩

/-- The measured block, both boundary vectors and one shifted block per letter
recover an explicit change of state coordinates between two width-`r` machines. -/
theorem similarity_of_shifted_blocks
    (x y : State K r) (T U : α → State K r →ₗ[K] State K r) (o q : State K r →ₗ[K] K)
    (p s : Fin r → List α) (hd : (block (response x T o) p s).det ≠ 0)
    (hb : block (response x T o) p s = block (response y U q) p s)
    (hs : ∀ i j a, response x T o (p j ++ [a] ++ s i) = response y U q (p j ++ [a] ++ s i))
    (hp : ∀ i, response x T o (p i) = response y U q (p i))
    (hv : ∀ i, response x T o (s i) = response y U q (s i)) :
    ∃ e : State K r ≃ₗ[K] State K r, e x = y ∧
      (∀ a z, e (T a z) = U a (e z)) ∧ ∀ z, o z = q (e z) := by
  obtain ⟨⟨b, hb₁⟩, _⟩ := basis_at_block x T o p s hd
  obtain ⟨⟨c, hb₂⟩, hi⟩ := basis_at_block y U q p s (hb ▸ hd)
  let e := b.equiv c (Equiv.refl (Fin r))
  have he (i : Fin r) : e (b i) = c i := b.equiv_apply ..
  have heobs : (observe U q s).comp e.toLinearMap = observe T o s := by
    apply b.ext
    intro i
    change observe U q s (e (b i)) = observe T o s (b i)
    rw [he, hb₁, hb₂, obs_column, obs_column, hb]
  have hobs (z : State K r) : observe U q s (e z) = observe T o s z :=
    LinearMap.congr_fun heobs z
  refine ⟨e, hi ((hobs x).trans (funext hv)), ?_, ?_⟩
  · intro a
    suffices e.toLinearMap.comp (T a) = (U a).comp e.toLinearMap from
      fun z => LinearMap.congr_fun this z
    apply b.ext
    intro j
    apply hi
    change observe U q s (e (T a (b j))) = observe U q s (U a (e (b j)))
    rw [hobs, he, hb₁, hb₂]
    funext i
    change o (wordMap T (s i) (T a (wordMap T (p j) x))) = q (wordMap U (s i) (U a (wordMap U (p j) y)))
    simpa only [response, wordMap_append, wordMap, LinearMap.comp_apply, LinearMap.id_apply] using hs i j a
  · suffices o = q.comp e.toLinearMap from fun z => LinearMap.congr_fun this z
    apply b.ext
    intro i
    change o (b i) = q (e (b i))
    rw [he, hb₁, hb₂]
    exact hp i

/-- Under a common width promise, all continuation responses follow from the shifted
certificate, even on words longer than any of its probes. -/
theorem response_eq_of_shifted_blocks
    (x y : State K r) (T U : α → State K r →ₗ[K] State K r) (o q : State K r →ₗ[K] K)
    (p s : Fin r → List α) (hd : (block (response x T o) p s).det ≠ 0)
    (hb : block (response x T o) p s = block (response y U q) p s)
    (hs : ∀ i j a, response x T o (p j ++ [a] ++ s i) = response y U q (p j ++ [a] ++ s i))
    (hp : ∀ i, response x T o (p i) = response y U q (p i))
    (hv : ∀ i, response x T o (s i) = response y U q (s i)) :
    response x T o = response y U q := by
  obtain ⟨e, hxy, hstep, hout⟩ := similarity_of_shifted_blocks x y T U o q p s hd hb hs hp hv
  have hword (w : List α) (z : State K r) : e (wordMap T w z) = wordMap U w (e z) := by
    induction w generalizing z with
    | nil => rfl
    | cons a w ih => exact (ih (T a z)).trans (congrArg (wordMap U w) (hstep a z))
  funext w
  change o (wordMap T w x) = q (wordMap U w y)
  rw [hout, hword, hxy]

/-- Values of a word-indexed family at words of length below the state width. -/
private def shortValues {M : Type} (g : List α → M) (r : ℕ) : Set M :=
  {z | ∃ w, w.length < r ∧ g w = z}

private theorem select_basis {M : Type} [AddCommGroup M] [Module K M] [Module.Finite K M]
    (g : List α → M) (hdim : Module.finrank K M = r)
    (hspan : Submodule.span K (shortValues g r) = ⊤) :
    ∃ w : Fin r → List α, (∀ i, (w i).length < r) ∧
      LinearIndependent K (g ∘ w) ∧ Submodule.span K (Set.range (g ∘ w)) = ⊤ := by
  obtain ⟨b, hb, hs, hi⟩ : ∃ b : Fin r → M, (∀ i, b i ∈ shortValues g r) ∧
      Submodule.span K (Set.range b) = ⊤ ∧ LinearIndependent K b := by
    have hrank : Module.finrank K (Submodule.span K (shortValues g r)) = r := by
      rw [hspan, finrank_top, hdim]
    obtain ⟨b₀, hb₀, hs₀, hi₀⟩ := Submodule.exists_fun_fin_finrank_span_eq K (shortValues g r)
    let e := finCongr hrank.symm
    refine ⟨b₀ ∘ e, fun i => hb₀ (e i), ?_, hi₀.comp e e.injective⟩
    rw [Set.range_comp, e.surjective.range_eq, Set.image_univ, hs₀, hspan]
  choose w hw hval using hb
  have he : g ∘ w = b := funext hval
  exact ⟨w, hw, he ▸ hi, he ▸ hs⟩

private theorem short_prefix_span (x : State K r) (T : α → State K r →ₗ[K] State K r)
    (hr : Submodule.span K (Set.range (fun w => wordMap T w x)) = ⊤) :
    Submodule.span K (shortValues (fun w => wordMap T w x) r) = ⊤ := by
  classical
  let P := Submodule.span K (shortValues (fun w => wordMap T w x) r)
  change P = ⊤
  by_contra hn
  obtain ⟨φ, hφ, hkill⟩ := Submodule.exists_dual_map_eq_bot_of_lt_top (p := P)
    (lt_top_iff_ne_top.mpr hn) inferInstance
  have hall : ∃ w, φ (wordMap T w x) ≠ 0 := by
    by_contra! hzero
    apply hφ
    apply LinearMap.ker_eq_top.mp
    apply top_unique
    rw [← hr]
    exact Submodule.span_le.mpr (by rintro _ ⟨w, rfl⟩; exact hzero w)
  obtain ⟨w, hw, hval⟩ := exists_short_nonzero_word x T φ
    (by simpa only [wordMap_apply] using hall)
  have hmem : wordMap T w x ∈ P := Submodule.subset_span ⟨w, hw, rfl⟩
  have him : φ (wordMap T w x) ∈ P.map φ := Submodule.mem_map_of_mem hmem
  rw [hkill, Submodule.mem_bot] at him
  exact hval (by simpa only [wordMap_apply] using him)

private theorem short_suffix_span (T : α → State K r →ₗ[K] State K r) (o : State K r →ₗ[K] K)
    (ho : ∀ z, (∀ w, o (wordMap T w z) = 0) → z = 0) :
    Submodule.span K (shortValues (fun w => o.comp (wordMap T w)) r) = ⊤ := by
  apply Submodule.span_eq_top_of_ne_zero
  intro z hz
  have h : ∃ w, o (wordMap T w z) ≠ 0 := by
    by_contra! hzero
    exact hz (ho z hzero)
  obtain ⟨w, hw, hval⟩ := exists_short_nonzero_word z T o
    (by simpa only [wordMap_apply] using h)
  exact ⟨o.comp (wordMap T w), ⟨w, hw, rfl⟩,
    by simpa only [LinearMap.comp_apply, wordMap_apply] using hval⟩

/-- Every reachable, observable width-`r` machine has an invertible square response
minor using only prefixes and suffixes of length strictly below `r`. -/
theorem exists_short_invertible_block (x : State K r) (T : α → State K r →ₗ[K] State K r)
    (o : State K r →ₗ[K] K)
    (hr : Submodule.span K (Set.range (fun w => wordMap T w x)) = ⊤)
    (ho : ∀ z, (∀ w, o (wordMap T w z) = 0) → z = 0) :
    ∃ p s : Fin r → List α, (∀ i, (p i).length < r) ∧ (∀ i, (s i).length < r) ∧
      (block (response x T o) p s).det ≠ 0 := by
  obtain ⟨p, hp, hi, _⟩ := select_basis (fun w => wordMap T w x) (by simp [State])
    (short_prefix_span x T hr)
  obtain ⟨s, hs, _, hforms⟩ := select_basis (fun w => o.comp (wordMap T w))
    (by change Module.finrank K (Module.Dual K (State K r)) = r
        rw [Subspace.dual_finrank_eq, Module.finrank_fin_fun]) (short_suffix_span T o ho)
  refine ⟨p, s, hp, hs, ?_⟩
  have hker : LinearMap.ker (observe T o s) = ⊥ := by
    rw [Submodule.eq_bot_iff]
    intro z hz
    apply ho z
    intro w
    have h : Submodule.span K (Set.range ((fun w => o.comp (wordMap T w)) ∘ s)) ≤
        LinearMap.ker (Module.Dual.eval K (State K r) z) := by
      apply Submodule.span_le.mpr
      rintro _ ⟨i, rfl⟩
      exact congrFun (LinearMap.mem_ker.mp hz) i
    rw [hforms] at h
    exact h (show o.comp (wordMap T w) ∈ (⊤ : Submodule K (State K r →ₗ[K] K)) from trivial)
  have hcols : LinearIndependent K (block (response x T o) p s).col := by
    have heq : (block (response x T o) p s).col =
        (observe T o s) ∘ ((fun w => wordMap T w x) ∘ p) :=
      funext fun j => (obs_column x T o p s j).symm
    rw [heq]
    exact hi.map' (observe T o s) hker
  exact isUnit_iff_ne_zero.mp ((Matrix.isUnit_iff_isUnit_det _).mp
      (Matrix.linearIndependent_cols_iff_isUnit.mp hcols))

end SequenceOptim.Crystallization.FiniteHankelCertificate
