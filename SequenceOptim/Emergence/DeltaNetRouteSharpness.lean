import SequenceOptim.Emergence.DeltaNetHouseholderContraction

/-! # Matching shortest-future lower bounds for every width and positive query rank

Half-strength, half-decay DeltaNet writes on adjacent coordinate pairs move
the first nonzero coordinate by at most one place per update.
-/

namespace SequenceOptim.Emergence.DeltaNetRouteSharpness

open SequenceOptim.Emergence.DeltaNetHouseholderContraction

private abbrev Coord (n s : ℕ) := Fin (n+s+1)
private abbrev Space (n s : ℕ) := EuclideanSpace ℝ (Coord n s)

private def lo {n : ℕ} (s : ℕ) (a : Fin n) : Coord n s := ⟨a.val, by omega⟩
private def hi {n : ℕ} (s : ℕ) (a : Fin n) : Coord n s := ⟨a.val+1, by omega⟩
private def atPos {n : ℕ} (s p : ℕ) (hp : p ≤ n) : Coord n s := ⟨p,by omega⟩
private def tailPos (n : ℕ) {s : ℕ} (j : Fin (s+1)) : Coord n s := ⟨n+j.val,by omega⟩

private noncomputable def key {n : ℕ} (s : ℕ) (a : Fin n) : Space n s :=
  EuclideanSpace.single (lo s a) (1/2) + EuclideanSpace.single (hi s a) (1/2)

private noncomputable def step {n : ℕ} (s : ℕ) (x : Space n s) (a : Fin n) : Space n s :=
  gatedDeltaOp (1/2) (1/2) (key s a) x

private def Below {n s : ℕ} (p : ℕ) (x : Space n s) : Prop :=
  ∀ i : Coord n s, i.val < p → x i = 0

private theorem step_coord {n s : ℕ} (x : Space n s) (a : Fin n) (i : Coord n s) :
    step s x a i = (1/2) * (x i - (1/2) *
      ((1/2) * x (lo s a) + (1/2) * x (hi s a)) *
      ((if i = lo s a then 1/2 else 0) + (if i = hi s a then 1/2 else 0))) := by
  simp [step, gatedDeltaOp, deltaHouseholder, key, inner_add_left,
    EuclideanSpace.inner_single_left, PiLp.single_apply, smul_eq_mul]
  simp only [mul_add, mul_ite, mul_zero]

private theorem below_step {n s p : ℕ} (x : Space n s) (hx : Below (p+1) x) (a : Fin n) :
    Below p (step s x a) := by
  intro i hi'
  rw [step_coord, hx i (by omega)]
  by_cases ha : (a : ℕ) ≤ i.val
  · have hl := hx (lo s a) (by change a.val < p+1; omega)
    have hh := hx (hi s a) (by change a.val+1 < p+1; omega)
    simp [hl, hh]
  · have hl : i ≠ lo s a := fun h => ha (le_of_eq (congrArg Fin.val h).symm)
    have hh : i ≠ hi s a := by
      intro h
      have hv := congrArg Fin.val h
      change i.val = a.val+1 at hv
      omega
    simp [hl,hh]

private theorem below_word {n s : ℕ} (w : List (Fin n)) (p : ℕ) (x : Space n s)
    (hx : Below p x) : Below (p - w.length) (w.foldl (step s) x) := by
  induction w generalizing p x with
  | nil => simpa using hx
  | cons a w ih =>
    cases p with
    | zero => exact fun i hi' => by simp at hi'
    | succ p =>
      simpa using ih p (step s x a) (below_step x hx a)

private theorem witness {n s : ℕ} (p : ℕ) (hp : p ≤ n) (x : Space n s)
    (hx : Below p x) (hn : x (atPos s p hp) ≠ 0) :
    ∃ w : List (Fin n), w.length = p ∧ (w.foldl (step s) x) 0 ≠ 0 := by
  induction p generalizing x with
  | zero => exact ⟨[], rfl, hn⟩
  | succ p ih =>
    let a : Fin n := ⟨p,by omega⟩
    have hp' : p ≤ n := by omega
    have hnear : lo s a ≠ hi s a := by
      intro h
      have hv := congrArg Fin.val h
      change p = p+1 at hv
      omega
    have hz := hx (lo s a) (by change p < p+1; omega)
    have moved : step s x a (atPos s p hp') ≠ 0 := by
      change step s x a (lo s a) ≠ 0
      rw [step_coord, hz]
      simp only [ite_true, if_neg hnear, add_zero, mul_zero, zero_add, zero_sub]
      change x (hi s a) ≠ 0 at hn
      intro h
      apply hn
      linarith
    obtain ⟨w, hw, hh⟩ := ih hp' (step s x a) (below_step x hx a) moved
    exact ⟨a :: w, by simp [hw], hh⟩

private noncomputable def tailQuery (n : ℕ) {s : ℕ} (i : Fin (s+1)) : Space n s :=
  EuclideanSpace.single (tailPos n i) 1

private theorem tail_below (n : ℕ) {s : ℕ} (i : Fin (s+1)) :
    Below n (tailQuery n i) := by
  intro j hj
  have hne : j ≠ tailPos n i := by
    intro h
    have he := congrArg Fin.val h
    change j.val = n+i.val at he
    omega
  simp [tailQuery, hne]

/-- Every compatible pair (width, positive query rank) attains width minus query rank
as the first distinguishing depth for actual rank-one Gated DeltaNet operators. -/
theorem sharp_at_every_query_rank (n s : ℕ) :
    ∃ (keys : Fin n → EuclideanSpace ℝ (Fin (n+s+1)))
      (o : EuclideanSpace ℝ (Fin (n+s+1)) →ₗ[ℝ] ℝ)
      (Q : Set (EuclideanSpace ℝ (Fin (n+s+1)))),
      Module.finrank ℝ (Submodule.span ℝ Q) = s+1 ∧
      (∀ w : List (Fin n), w.length < n → ∀ q ∈ Q,
        o (w.foldl (fun v a => gatedDeltaOp (1/2) (1/2) (keys a) v) q) = 0) ∧
      ∃ w : List (Fin n), w.length = n ∧ ∃ q ∈ Q,
        o (w.foldl (fun v a => gatedDeltaOp (1/2) (1/2) (keys a) v) q) ≠ 0 := by
  let o : Space n s →ₗ[ℝ] ℝ := PiLp.projₗ 2 (fun _ : Coord n s => ℝ) 0
  refine ⟨key s, o, Set.range (tailQuery n), ?_, ?_, ?_⟩
  · have hinj : Function.Injective (tailPos n (s:=s)) := by
      intro i j h
      apply Fin.ext
      have he := congrArg Fin.val h
      change n+i.val = n+j.val at he
      omega
    have hlin : LinearIndependent ℝ (tailQuery n (s:=s)) :=
      (PiLp.linearIndependent_single_one 2 ℝ (ι:=Coord n s)).comp (tailPos n) hinj
    simpa using finrank_span_eq_card hlin
  · rintro w hw _ ⟨j,rfl⟩
    exact below_word w n _ (tail_below n j) 0 (by change 0 < n-w.length; omega)
  · let x := tailQuery n (0 : Fin (s+1))
    have hn : x (atPos s n le_rfl) ≠ 0 := by simp [x, tailQuery, atPos, tailPos]
    obtain ⟨w,hw,hx⟩ := witness n le_rfl x (tail_below n _) hn
    exact ⟨w,hw,x,⟨0,rfl⟩,hx⟩

end SequenceOptim.Emergence.DeltaNetRouteSharpness
