import Mathlib.Topology.Instances.CantorSet
import Mathlib.Topology.TietzeExtension
import Mathlib.Tactic

/-! # Fixed continuous interval maps realizing every bounded word response

Each seed carries the binary digits of a whole response table. The two updates
select child subtrees and the readout evaluates the empty-word entry. This is an
exact representability result with unrestricted real precision.
-/
namespace SequenceOptim.Attention.UniversalIntervalMemory
open Set Topology
noncomputable section

private abbrev I := Set.Icc (0:ℝ) 1
private abbrev Bits := ℕ → Bool
private abbrev Address := List Bool × ℕ

private def pack (table : List Bool → ℕ → Bool) (n : ℕ) : Bool :=
  match (Encodable.decode n : Option Address) with
  | none => false
  | some (w,j) => table w j

@[simp] private theorem pack_get (g : List Bool → ℕ → Bool) (w : List Bool) (j : ℕ) :
    pack g (Encodable.encode (w,j))=g w j := by simp [pack]

private def shift (b : Bool) : C(Bits,Bits) where
  toFun x := pack (fun w j => x (Encodable.encode (b::w,j)))
  continuous_toFun := by
    apply continuous_pi
    intro n
    cases h : (Encodable.decode n : Option Address) with
    | none => simpa [pack,h] using (continuous_const : Continuous (fun _ : Bits => false))
    | some p => simpa [pack,h] using continuous_apply (Encodable.encode (b::p.1,p.2))

private def digit (b : Bool) : Fin 2 := if b then 1 else 0
private def readBits : C(Bits,I) where
  toFun x := ⟨Real.ofDigits (fun j => digit (x (Encodable.encode (([] : List Bool),j)))),
    Real.ofDigits_nonneg _,Real.ofDigits_le_one _⟩
  continuous_toFun := by
    apply Continuous.subtype_mk
    apply Real.continuous_ofDigits.comp
    exact continuous_pi fun j => (continuous_of_discreteTopology : Continuous digit).comp
      (continuous_apply (Encodable.encode (([] : List Bool),j)))

private def outputBits (x : I) (j : ℕ) : Bool :=
  if (x:ℝ)=1 then true else decide ((Real.digits (x:ℝ) 2 j).val=1)

private theorem output_exact (x : I) : Real.ofDigits (fun j => digit (outputBits x j))=(x:ℝ) := by
  by_cases h : (x:ℝ)=1
  · simpa [outputBits,h,digit] using Real.ofDigits_const_last_eq_one' (b:=2) (by decide)
  · have hx : (x:ℝ) ∈ Ico 0 1 := ⟨x.property.1,lt_of_le_of_ne x.property.2 h⟩
    have hd (j : ℕ) : digit (outputBits x j) = Real.digits (x:ℝ) 2 j := by
      simp only [outputBits,h,if_false]
      generalize Real.digits (x:ℝ) 2 j = v
      fin_cases v <;> decide
    simp only [hd]
    exact Real.ofDigits_digits (by decide) hx

private def seed (g : List Bool → I) := pack (fun w => outputBits (g w))

private theorem shift_seed (g : List Bool → I) (b : Bool) :
    shift b (seed g) = seed (fun w => g (b::w)) := by
  funext n
  change pack _ n=pack _ n
  cases h : (Encodable.decode n : Option Address) with
  | none => simp [pack,h]
  | some pair => simp [pack,h,seed]

private theorem read_seed (g : List Bool → I) : readBits (seed g) = g [] := by
  apply Subtype.ext
  change Real.ofDigits (fun j => digit (pack _ (Encodable.encode (([] : List Bool),j)))) = _
  simpa only [pack_get] using output_exact (g [])

private theorem run_seed (w : List Bool) (g : List Bool → I) :
    readBits (w.foldl (fun s b => shift b s) (seed g)) = g w := by
  induction w generalizing g with
  | nil => exact read_seed g
  | cons b w ih => simpa only [List.foldl_cons,shift_seed] using ih (fun v => g (b::v))

private theorem lift_words {S T : Type*} (embed : S → T) (A : Bool → S → S) (B : Bool → T → T)
    (step : ∀ b x, embed (A b x)=B b (embed x)) (w : List Bool) (s : S) :
    embed (w.foldl (fun x b => A b x) s) = w.foldl (fun x b => B b x) (embed s) := by
  induction w generalizing s with
  | nil => rfl
  | cons b w ih => simpa only [List.foldl_cons,step] using ih (A b s)

/-- The symbol transitions and readout are fixed independently of the response
table. The initial point of the classical ternary Cantor set encodes that table. -/
theorem universal_cantor :
    ∃ (T : Bool → C(cantorSet,cantorSet)) (r : C(cantorSet,Set.Icc (0:ℝ) 1)),
    ∀ g : List Bool → Set.Icc (0:ℝ) 1, ∃ x : cantorSet, ∀ w : List Bool,
    r (w.foldl (fun s b => T b s) x) = g w := by
  let H := cantorSetHomeomorphNatToBool
  let home : C(cantorSet,Bits) := ⟨H,H.continuous⟩
  let inv : C(Bits,cantorSet) := ⟨H.symm,H.symm.continuous⟩
  let T (b : Bool) := inv.comp ((shift b).comp home)
  refine ⟨T,readBits.comp home,fun g => ⟨H.symm (seed g),fun w => ?_⟩⟩
  have transport := lift_words H.symm (fun b => shift b) (fun b => T b)
    (fun b x => by simp [T,home,inv]) w (seed g)
  rw [←transport]
  simpa [home] using run_seed w g

private def inclusion : cantorSet → I := Set.inclusion cantorSet_subset_unitInterval
private theorem closed_inclusion : IsClosedEmbedding inclusion :=
  .inclusion cantorSet_subset_unitInterval (isClosed_cantorSet.preimage continuous_subtype_val)

private theorem extend (g : C(cantorSet,I)) : ∃ G : C(I,I), ∀ x, G (inclusion x) = g x := by
  let g' : C(cantorSet,ℝ) := ⟨fun x => g x,continuous_subtype_val.comp g.continuous⟩
  obtain ⟨G,hG⟩ := g'.exists_extension' closed_inclusion
  let clip : C(ℝ,I) := ⟨fun t => ⟨max 0 (min 1 t),le_max_left ..,max_le (by norm_num) (min_le_left ..)⟩,
    by fun_prop⟩
  refine ⟨clip.comp G,fun x => ?_⟩
  apply Subtype.ext
  have hg : G (inclusion x) = (g x:ℝ) := congrFun hG x
  change max 0 (min 1 (G (inclusion x))) = _
  rw [hg,min_eq_right (g x).property.2,max_eq_right (g x).property.1]

/-- One fixed pair of continuous interval self-maps and one fixed continuous
interval readout realize every bounded binary-word response as the seed varies. -/
theorem universal_interval :
    ∃ (T : Bool → C(Set.Icc (0:ℝ) 1,Set.Icc (0:ℝ) 1)) (r : C(Set.Icc (0:ℝ) 1,Set.Icc (0:ℝ) 1)),
    ∀ g : List Bool → Set.Icc (0:ℝ) 1, ∃ x : Set.Icc (0:ℝ) 1, ∀ w : List Bool,
    r (w.foldl (fun s b => T b s) x) = g w := by
  obtain ⟨A,R,universality⟩ := universal_cantor
  let embed : C(cantorSet,I) := ⟨inclusion,closed_inclusion.continuous⟩
  choose B hB using fun b => extend (embed.comp (A b))
  obtain ⟨G,hG⟩ := extend R
  refine ⟨B,G,fun g => ?_⟩
  obtain ⟨s,hs⟩ := universality g
  refine ⟨inclusion s,fun w => ?_⟩
  rw [←lift_words inclusion (fun b => A b) (fun b => B b) (fun b x => (hB b x).symm) w s,hG,hs]

end
end SequenceOptim.Attention.UniversalIntervalMemory
