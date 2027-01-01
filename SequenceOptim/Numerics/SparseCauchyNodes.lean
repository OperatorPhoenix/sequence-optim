import SequenceOptim.Numerics.RectangularCauchyNodes

/-! # Square specialization of the sparse integer Cauchy grid -/
namespace SequenceOptim.Numerics.SparseCauchyNodes
open scoped BigOperators

def node (q : ℕ) (i : Fin q × Fin q) : ℕ := RectangularCauchyNodes.node q i

theorem node_pos (q : ℕ) (hq : 0 < q) (i : Fin q × Fin q) : 0 < node q i :=
  RectangularCauchyNodes.node_pos q hq i

theorem node_le (q : ℕ) (hq : 0 < q) (i : Fin q × Fin q) : node q i ≤ 4^q*(2*q) :=
  RectangularCauchyNodes.node_le q hq i

theorem node_injective (q : ℕ) (hq : 0 < q) : Function.Injective (node q) :=
  RectangularCauchyNodes.node_injective q hq

theorem node_ratio_product_le (q : ℕ) (hq : 0 < q) (i : Fin q × Fin q) :
    (∏ j ∈ Finset.univ.erase i, (((node q i:ℝ)+(node q j:ℝ)) /
      |(node q i:ℝ)-(node q j:ℝ)|)) ≤ (2:ℝ)^(18*q) :=
  RectangularCauchyNodes.node_ratio_product_le q hq i

end SequenceOptim.Numerics.SparseCauchyNodes
