import Mathlib
import VerificationKernel.Kernel.Semantics.FiniteChannelScore

/-!
# Autoregressive Response-Pattern RDT — Telescoping Trajectory TV Coupling & Stability

Section 2 of `AutoregressiveResponseRDT`: finite probability distributions, total variation metric
properties, universal event stability (`|P(B) - Q(B)| ≤ TV(P, Q)`), finite-horizon autoregressive
policies `ARPolicy`, exact one-step and `T`-step telescoping TV bounds, uniform-step and
coarse-pattern stability corollaries, and exact sharpness attainment at any fork step `t₀ : Fin T`.
-/

set_option autoImplicit false

namespace SequenceOptim.Foundations.TrajectoryTVCoupling
open VerificationKernel.Foundations.Emergence.AutoregressiveResponseRDT

open scoped BigOperators
open Finset

section TrajectoryTVCoupling

theorem tvDist_self {α : Type*} [Fintype α] (p : α → ℝ) : tvDist p p = 0 := by simp [tvDist]

theorem tvDist_triangle {α : Type*} [Fintype α] (p q r : α → ℝ) :
    tvDist p r ≤ tvDist p q + tvDist q r := by
  unfold tvDist
  have hsum : ∑ a : α, |p a - r a| ≤ (∑ a : α, |p a - q a|) + (∑ a : α, |q a - r a|) := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_le_sum fun a _ => abs_sub_le (p a) (q a) (r a)
  linarith

theorem tvDist_le_one {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp : IsProbDist p) (hq : IsProbDist q) : tvDist p q ≤ 1 := by
  unfold tvDist
  have hsum : ∑ a : α, |p a - q a| ≤ (∑ a : α, p a) + (∑ a : α, q a) := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun a _ => abs_le.mpr ⟨by linarith [hp.1 a, hq.1 a], by linarith [hp.1 a, hq.1 a]⟩
  rw [hp.2, hq.2] at hsum; linarith

/-- **Universal Event / Coarse-Pattern Stability Law:** `|P(B) - Q(B)| ≤ TV(p, q)` for every event `B`. -/
theorem abs_event_prob_sub_le_tvDist {α : Type*} [Fintype α] [DecidableEq α]
    {p q : α → ℝ} (hp : IsProbDist p) (hq : IsProbDist q) (B : Finset α) :
    |(∑ a ∈ B, p a) - (∑ a ∈ B, q a)| ≤ tvDist p q := by
  have htot : (∑ a ∈ B, (p a - q a)) + (∑ a ∈ Bᶜ, (p a - q a)) = 0 := by
    rw [Finset.sum_add_sum_compl, Finset.sum_sub_distrib, hp.2, hq.2, sub_self]
  have h1 := Finset.abs_sum_le_sum_abs (fun a => p a - q a) B
  have h2 : |∑ a ∈ B, (p a - q a)| ≤ ∑ a ∈ Bᶜ, |p a - q a| := by
    rw [show (∑ a ∈ B, (p a - q a)) = -(∑ a ∈ Bᶜ, (p a - q a)) by linarith, abs_neg]
    exact Finset.abs_sum_le_sum_abs _ _
  have hall := Finset.sum_add_sum_compl B (fun a => |p a - q a|)
  rw [← Finset.sum_sub_distrib]; unfold tvDist; linarith

/-- Finite-horizon autoregressive next-token transition kernel over vocabulary `V`. -/
abbrev ARPolicy (V : Type*) := (t : ℕ) → (Fin t → V) → V → ℝ

/-- Validity predicate for an autoregressive policy: every conditional distribution is a probability vector. -/
def IsValidARPolicy {V : Type*} [Fintype V] (P : ARPolicy V) : Prop :=
  ∀ (t : ℕ) (h : Fin t → V), IsProbDist (P t h)

/-- Joint probability `P_{1:T}(y) = ∏_{t < T} P_t(y_t | y_{<t})` of a length-`T` trajectory `y`. -/
def trajProb {V : Type*} (P : ARPolicy V) : (T : ℕ) → (Fin T → V) → ℝ
  | 0, _ => 1
  | T + 1, y => trajProb P T (fun i => y i.castSucc) * P T (fun i => y i.castSucc) (y (Fin.last T))

/-- Canonical equivalence splitting a length-`(T + 1)` trajectory into `(prefix, last token)`. -/
def finSuccEquivProd (T : ℕ) (V : Type*) : (Fin (T + 1) → V) ≃ (Fin T → V) × V where
  toFun y := (fun i => y i.castSucc, y (Fin.last T))
  invFun p := Fin.snoc p.1 p.2
  left_inv y := funext fun i => Fin.lastCases (by simp [Fin.snoc]) (fun j => by simp [Fin.snoc]) i
  right_inv p := Prod.ext (funext fun j => by simp [Fin.snoc]) (by simp [Fin.snoc])

theorem trajProb_isProbDist {V : Type*} [Fintype V] {P : ARPolicy V}
    (hP : IsValidARPolicy P) : ∀ T : ℕ, IsProbDist (trajProb P T)
  | 0 => ⟨fun _ => by norm_num [trajProb], by simp [trajProb]⟩
  | T + 1 => by
    have ih := trajProb_isProbDist hP T
    refine ⟨fun y => mul_nonneg (ih.1 _) ((hP T _).1 _), ?_⟩
    rw [Fintype.sum_equiv (finSuccEquivProd T V) (trajProb P (T + 1))
        (fun p => trajProb P T p.1 * P T p.1 p.2) (fun _ => rfl), Fintype.sum_prod_type]
    have hinner : ∀ h : Fin T → V, ∑ v : V, trajProb P T h * P T h v = trajProb P T h := fun h => by
      rw [← Finset.mul_sum, (hP T h).2, mul_one]
    rw [Finset.sum_congr rfl (fun h _ => hinner h), ih.2]

/-- **One-Step Autoregressive TV Telescoping Lemma:**
Extending horizon `T` to `T + 1` increases trajectory TV by at most the `P`-expected step-`T`
conditional TV divergence. -/
theorem tvDist_trajProb_succ_le {V : Type*} [Fintype V] {P Q : ARPolicy V}
    (hP : IsValidARPolicy P) (hQ : IsValidARPolicy Q) (T : ℕ) :
    tvDist (trajProb P (T + 1)) (trajProb Q (T + 1)) ≤
      tvDist (trajProb P T) (trajProb Q T) +
      ∑ h : Fin T → V, trajProb P T h * tvDist (P T h) (Q T h) := by
  have hPdist := trajProb_isProbDist hP T
  unfold tvDist
  rw [Fintype.sum_equiv (finSuccEquivProd T V)
      (fun y => |trajProb P (T + 1) y - trajProb Q (T + 1) y|)
      (fun p => |trajProb P T p.1 * P T p.1 p.2 - trajProb Q T p.1 * Q T p.1 p.2|) (fun _ => rfl),
    Fintype.sum_prod_type]
  have hpt : ∀ (h : Fin T → V) (v : V),
      |trajProb P T h * P T h v - trajProb Q T h * Q T h v| ≤
        |trajProb P T h - trajProb Q T h| * Q T h v +
        trajProb P T h * |P T h v - Q T h v| := fun h v => by
    rw [show trajProb P T h * P T h v - trajProb Q T h * Q T h v =
        (trajProb P T h - trajProb Q T h) * Q T h v + trajProb P T h * (P T h v - Q T h v) by ring]
    exact (abs_add_le _ _).trans_eq (by
      rw [abs_mul, abs_mul, abs_of_nonneg ((hQ T h).1 v), abs_of_nonneg (hPdist.1 h)])
  have hsum_v : ∀ h : Fin T → V,
      ∑ v : V, |trajProb P T h * P T h v - trajProb Q T h * Q T h v| ≤
        |trajProb P T h - trajProb Q T h| + trajProb P T h * ∑ v : V, |P T h v - Q T h v| := fun h => by
    calc ∑ v : V, |trajProb P T h * P T h v - trajProb Q T h * Q T h v|
        ≤ ∑ v : V, (|trajProb P T h - trajProb Q T h| * Q T h v +
            trajProb P T h * |P T h v - Q T h v|) := Finset.sum_le_sum fun v _ => hpt h v
      _ = |trajProb P T h - trajProb Q T h| + trajProb P T h * ∑ v : V, |P T h v - Q T h v| := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, (hQ T h).2, mul_one]
  have hsum_all := (Finset.sum_le_sum fun h (_ : h ∈ Finset.univ) => hsum_v h).trans_eq Finset.sum_add_distrib
  have hfactor : ∑ h : Fin T → V, trajProb P T h * ((1 / 2 : ℝ) * ∑ v : V, |P T h v - Q T h v|) =
      (1 / 2 : ℝ) * ∑ h : Fin T → V, trajProb P T h * ∑ v : V, |P T h v - Q T h v| := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
  rw [hfactor]; linarith

/-- **Exact Telescoping Trajectory TV Coupling Bound:**
`TV(P_{1:T}, Q_{1:T}) ≤ ∑_{t < T} 𝔼_{h ~ P_t} [TV(P_t(·|h), Q_t(·|h))]`. -/
theorem autoregressive_tv_telescoping_bound {V : Type*} [Fintype V] {P Q : ARPolicy V}
    (hP : IsValidARPolicy P) (hQ : IsValidARPolicy Q) :
    ∀ T : ℕ,
      tvDist (trajProb P T) (trajProb Q T) ≤
        ∑ t : Fin T, ∑ h : Fin t.val → V,
          trajProb P t.val h * tvDist (P t.val h) (Q t.val h)
  | 0 => by rw [show trajProb P 0 = trajProb Q 0 from rfl, tvDist_self]; simp
  | T + 1 => by
    rw [Fin.sum_univ_castSucc]; simp only [Fin.val_castSucc, Fin.val_last]
    exact (tvDist_trajProb_succ_le hP hQ T).trans
      (add_le_add (autoregressive_tv_telescoping_bound hP hQ T) le_rfl)

/-- Uniform step-wise TV corollary: `TV(P_{1:T}, Q_{1:T}) ≤ T * ε`. -/
theorem autoregressive_tv_uniform_step_bound {V : Type*} [Fintype V] {P Q : ARPolicy V}
    (hP : IsValidARPolicy P) (hQ : IsValidARPolicy Q) {ε : ℝ}
    (hε : ∀ (t : ℕ) (h : Fin t → V), tvDist (P t h) (Q t h) ≤ ε) (T : ℕ) :
    tvDist (trajProb P T) (trajProb Q T) ≤ (T : ℝ) * ε := by
  have hterm : ∀ t : Fin T,
      ∑ h : Fin t.val → V, trajProb P t.val h * tvDist (P t.val h) (Q t.val h) ≤ ε := fun t => by
    have hd := trajProb_isProbDist hP t.val
    calc ∑ h : Fin t.val → V, trajProb P t.val h * tvDist (P t.val h) (Q t.val h)
        ≤ ∑ h : Fin t.val → V, trajProb P t.val h * ε :=
          Finset.sum_le_sum fun h _ => mul_le_mul_of_nonneg_left (hε t.val h) (hd.1 h)
      _ = ε := by rw [← Finset.sum_mul, hd.2, one_mul]
  exact (autoregressive_tv_telescoping_bound hP hQ T).trans
    ((Finset.sum_le_sum fun t _ => hterm t).trans_eq (by simp))

/-- **Universal Coarse-Pattern Stability Law:**
`|P(B) - Q(B)| ≤ ∑_{t < T} 𝔼_{h ~ P_t} [TV(P_t(·|h), Q_t(·|h))]`. -/
theorem coarse_pattern_prob_stability {V : Type*} [Fintype V] [DecidableEq V]
    {P Q : ARPolicy V} (hP : IsValidARPolicy P) (hQ : IsValidARPolicy Q)
    (T : ℕ) (B : Finset (Fin T → V)) :
    |(∑ y ∈ B, trajProb P T y) - (∑ y ∈ B, trajProb Q T y)| ≤
      ∑ t : Fin T, ∑ h : Fin t.val → V,
        trajProb P t.val h * tvDist (P t.val h) (Q t.val h) :=
  (abs_event_prob_sub_le_tvDist (trajProb_isProbDist hP T) (trajProb_isProbDist hQ T) B).trans
    (autoregressive_tv_telescoping_bound hP hQ T)

/-- Parametric single-step fork policy: emits `true` deterministically at all steps `t ≠ t₀`,
and emits `true` with probability `1 - ε` (`false` with `ε`) at step `t₀`. -/
private def forkPolicy (t₀ : ℕ) (ε : ℝ) : ARPolicy Bool :=
  fun t _ v => if t = t₀ then (if v then 1 - ε else ε) else (if v then 1 else 0)

private lemma forkPolicy_valid (t₀ : ℕ) {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε ≤ 1) :
    IsValidARPolicy (forkPolicy t₀ ε) := fun t _ =>
  ⟨fun v => by by_cases ht : t = t₀ <;> cases v <;> simp [forkPolicy, ht] <;> linarith,
   by by_cases ht : t = t₀ <;> simp [forkPolicy, ht]⟩

private lemma trajProb_forkPolicy (t₀ : ℕ) (ε : ℝ) : ∀ (k : ℕ) (y : Fin k → Bool),
    trajProb (forkPolicy t₀ ε) k y =
      if (∀ i : Fin k, i.val ≠ t₀ → y i = true) then
        (if hk : t₀ < k then (if y ⟨t₀, hk⟩ then 1 - ε else ε) else 1)
      else 0
  | 0, _ => by simp [trajProb]
  | k + 1, y => by
    unfold trajProb
    rw [trajProb_forkPolicy t₀ ε k (fun i => y i.castSucc)]
    by_cases hall : ∀ i : Fin (k + 1), i.val ≠ t₀ → y i = true
    · have hprev : ∀ i : Fin k, i.val ≠ t₀ → y i.castSucc = true := fun i hi => hall i.castSucc hi
      rw [if_pos hall, if_pos hprev]
      by_cases hk_eq : k = t₀
      · have hnotlt : ¬ t₀ < k := by omega
        have hlt : t₀ < k + 1 := by omega
        have hidx : (⟨t₀, hlt⟩ : Fin (k + 1)) = Fin.last k := Fin.ext (by simp [hk_eq])
        rw [dif_neg hnotlt, dif_pos hlt, one_mul]; simp only [forkPolicy, hk_eq, ↓reduceIte, hidx]
      · have hlast : y (Fin.last k) = true := hall (Fin.last k) (by simpa using hk_eq)
        by_cases hk_lt : t₀ < k
        · have hk_lt1 : t₀ < k + 1 := by omega
          rw [dif_pos hk_lt, dif_pos hk_lt1]; simp only [forkPolicy, hk_eq, ↓reduceIte, hlast, mul_one]; rfl
        · have hnotlt1 : ¬ t₀ < k + 1 := by omega
          rw [dif_neg hk_lt, dif_neg hnotlt1]; simp [forkPolicy, hk_eq, hlast]
    · rw [if_neg hall]
      by_cases hprev : ∀ i : Fin k, i.val ≠ t₀ → y i.castSucc = true
      · have hne : k ≠ t₀ ∧ y (Fin.last k) = false := by
          by_contra h; apply hall; intro i
          refine Fin.lastCases (fun hi => ?_) hprev i
          by_contra hf
          exact h ⟨by simpa using hi, by cases hv : y (Fin.last k) <;> simp_all⟩
        simp only [forkPolicy, hne.1, hne.2, ↓reduceIte, Bool.false_eq_true, mul_zero]
      · simp [hprev]

/-- **Exact Sharpness / Attainment of the Telescoping Trajectory TV Bound:**
For every horizon `T ≥ 1`, fork step `t₀ : Fin T`, and `ε ∈ [0, 1]`, valid binary policies `P, Q`
attain exact equality `TV(P_{1:T}, Q_{1:T}) = ε` in the telescoping bound. -/
theorem autoregressive_tv_telescoping_tight {T : ℕ} (t₀ : Fin T) {ε : ℝ}
    (hε0 : 0 ≤ ε) (hε1 : ε ≤ 1) :
    ∃ P Q : ARPolicy Bool,
      IsValidARPolicy P ∧
      IsValidARPolicy Q ∧
      tvDist (trajProb P T) (trajProb Q T) = ε ∧
      (∑ t : Fin T, ∑ h : Fin t.val → Bool,
        trajProb P t.val h * tvDist (P t.val h) (Q t.val h)) = ε := by
  let P := forkPolicy t₀.val 0
  let Q := forkPolicy t₀.val ε
  have hP := forkPolicy_valid t₀.val le_rfl zero_le_one
  have hQ := forkPolicy_valid t₀.val hε0 hε1
  let yTrue : Fin T → Bool := fun _ => true
  let yFlip : Fin T → Bool := fun i => decide (i.val ≠ t₀.val)
  have hne_y : yTrue ≠ yFlip := fun h => by have := congrFun h t₀; simp [yTrue, yFlip] at this
  have hother : ∀ y : Fin T → Bool, y ≠ yTrue → y ≠ yFlip →
      ¬ (∀ i : Fin T, i.val ≠ t₀.val → y i = true) := fun y hyT hyF hall => by
    cases hat : y t₀
    · exact hyF (funext fun i => by
        by_cases hi : i.val = t₀.val
        · have hEq : i = t₀ := Fin.ext hi; subst hEq; simp [yFlip, hat]
        · simp [yFlip, hi, hall i hi])
    · exact hyT (funext fun i => by
        by_cases hi : i.val = t₀.val
        · have hEq : i = t₀ := Fin.ext hi; subst hEq; exact hat
        · exact hall i hi)
  have htv_lhs : tvDist (trajProb P T) (trajProb Q T) = ε := by
    unfold tvDist
    rw [← Finset.sum_subset (Finset.subset_univ ({yTrue, yFlip} : Finset (Fin T → Bool))) (fun y _ hy => by
      simp only [mem_insert, mem_singleton, not_or] at hy
      simp [P, Q, trajProb_forkPolicy, hother y hy.1 hy.2])]
    rw [Finset.sum_pair hne_y]
    have hT_val : |trajProb P T yTrue - trajProb Q T yTrue| = ε := by
      simp only [P, Q, trajProb_forkPolicy, yTrue, t₀.isLt, ↓reduceIte, ↓reduceDIte, implies_true,
        sub_zero, sub_sub_cancel, abs_of_nonneg hε0]
    have hF_other : ∀ i : Fin T, i.val ≠ t₀.val → yFlip i = true := fun i hi => by simp [yFlip, hi]
    have hF_val : |trajProb P T yFlip - trajProb Q T yFlip| = ε := by
      have hat : yFlip t₀ = false := by simp [yFlip]
      simp only [P, Q, trajProb_forkPolicy, t₀.isLt, ↓reduceDIte, Fin.eta]
      rw [if_pos hF_other, if_pos hF_other, hat]
      simp [abs_of_nonneg hε0]
    rw [hT_val, hF_val]; ring
  have htv_rhs : (∑ t : Fin T, ∑ h : Fin t.val → Bool,
      trajProb P t.val h * tvDist (P t.val h) (Q t.val h)) = ε := by
    have hstep_tv : ∀ (t : Fin T) (h : Fin t.val → Bool),
        tvDist (P t.val h) (Q t.val h) = if t = t₀ then ε else 0 := fun t _ => by
      by_cases ht : t = t₀
      · subst ht; unfold tvDist
        simp only [P, Q, forkPolicy, Fintype.sum_bool, ↓reduceIte, Bool.false_eq_true,
          sub_zero, sub_sub_cancel, zero_sub, abs_neg, abs_of_nonneg hε0]; ring
      · have hne : t.val ≠ t₀.val := fun hv => ht (Fin.ext hv)
        unfold tvDist; simp [P, Q, forkPolicy, hne, ht]
    have hinner : ∀ t : Fin T, (∑ h : Fin t.val → Bool,
        trajProb P t.val h * tvDist (P t.val h) (Q t.val h)) = if t = t₀ then ε else 0 := fun t => by
      rw [Finset.sum_congr rfl (fun h _ => by rw [hstep_tv t h]), ← Finset.sum_mul,
        (trajProb_isProbDist hP t.val).2, one_mul]
    rw [Finset.sum_congr rfl (fun t _ => hinner t)]; simp
  exact ⟨P, Q, hP, hQ, htv_lhs, htv_rhs⟩

end TrajectoryTVCoupling

end SequenceOptim.Foundations.TrajectoryTVCoupling
