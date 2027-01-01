# sequence-optim

**Exact rational audits for token-level RL credit, cyclic DPO preference floors, and sequence-layer stability.**

Post-training alignment and long-context training depend on identities that floating-point scripts can break without raising an error. A rollout-uniform KL penalty dilutes an early-token decision by `1/L`, and a `1e-12` tolerance certifies correlated increments that violate martingale orthogonality. On cyclic pairwise preferences, Direct Preference Optimization (DPO) hits a hard topological loss floor that no scalar reward can cross. `sequence-optim` pairs exact rational certifiers with Lean 4 proofs to audit credit assignment, preference floors, and sequence-layer stability. Any input that fails a theorem hypothesis is refused.

> Complete API signatures, formal boundaries, Lean 4 theorem tables, and extended scripts are in [REFERENCE.md](REFERENCE.md).

---

## Where Floating-Point Checks and Scalar Rewards Break

On a 4-outcome binary rollout with true total variance `1/2`, a single-entry drift of `2^-44` creates a variance gap of `3 / 2^91` (`~1.2e-27`), fifteen orders of magnitude below a `1e-12` float64 threshold:

| Audit case | Step-1 values | Exact variance gap | Float64 `1e-12` vs. `sequence-optim` |
| :--- | :--- | :--- | :--- |
| Exact prefix Doob martingale | `(1/2, 1/2, -1/2, -1/2)` | `0` | Passes / Certified exact |
| Adapted correlated non-martingale | `(1/4, 1/4, -1/4, -1/4)` | `1/8` (`25%` missed) | Fails / Refused |
| Single-entry `2^-44` drift | `(1/2 + 2^-44, 1/2, -1/2, -1/2)` | `3 / 2^91` (`~1.2e-27`) | **Passes / Refused** |

When a behavioral trait is decided at token `0` of an `L`-token rollout, uniform KL projection weakens the restoring slope by `1/L` and leaks `(L - 1)/L` into within-class noise. Decomposing along a refining prefix filtration recovers `100%` of the restoring force while catching sub-machine-epsilon filtration defects in exact rational arithmetic.

Cyclic preferences create a second unavoidable wall. Because scalar differences `(r_0 - r_1) + (r_1 - r_2) + (r_2 - r_0) = 0` sum to zero around any 3-cycle, at least one edge of a symmetric `2/3` Rock–Paper–Scissors cycle must predict win probability `<= 1/2`. Every scalar DPO model therefore faces a 3-edge KL floor (`8/225` two-sided, tightened `1.5625x` to `1/18` one-sided; exact convex infimum `ln(32/27) ≈ 0.1699`). Fitting any two cycle edges forces the held-out third edge to reverse from `2/3` down to `1/5`.

The package also checks stability boundaries for modern sequence layers and optimizers:

- DeltaNet associative memory: unit-key Householder updates contract if and only if step size `beta` lies in `[0, 2]`, paired with exact Frobenius descent identities.
- RoPE warping and Multi-Head Latent Attention (MLA): static cross-frequency absorption is impossible under coupled RoPE, while YaRN high-frequency preservation keeps lag-1 induction planes intact.
- Muon/LoRA and cubic Newton–Schulz: verifies aligned-SVD Muon/LoRA second-order Gram cancellation, the `(0, sqrt(3))` cubic Newton–Schulz convergence basin, non-commutative SFT/DPO order flips, and Chinchilla compute feasibility.

---

## Quickstart

```bash
pip install sequence-optim

# Run the built-in exact rational self-check and boundary summary
python -m sequence_optim self-check
python -m sequence_optim boundary
```

Audit a prefix Doob martingale against a `2^-44` single-entry drift and check the `1/18` Condorcet 3-cycle DPO floor:

```python
from fractions import Fraction
import sequence_optim as so

pi = [Fraction(1, 4)] * 4
filtration = [[0, 0, 0], [0, 0, 1], [0, 1, 2], [0, 1, 3]]
exact_m = [[0, Fraction(1, 2), 1], [0, Fraction(1, 2), 0], [0, Fraction(-1, 2), 0], [0, Fraction(-1, 2), -1]]
drifted_m = [[0, Fraction(1, 2) + Fraction(1, 2**44), 1], exact_m[1], exact_m[2], exact_m[3]]

ok = so.certify_doob_martingale_variance_exact(pi, exact_m, filtration)
drift = so.certify_doob_martingale_variance_exact(pi, drifted_m, filtration)
rps = so.certify_condorcet_dpo_rps_sharp_floor_exact(Fraction(1), [Fraction(1), Fraction(0), Fraction(-1)])
print("Exact Doob:", ok["holds"], "| 2^-44 drift caught:", not drift["holds"])
print("Condorcet 3-cycle KL floor:", rps["summary"]["lower_bound"], "| verified:", rps["holds"])
```

---

## Tiered Guarantees and Preconditions

The martingale auditor separates three nested tiers: arbitrary-weight algebraic second moments, centered probabilistic variance on probability simplices, and refining prefix-filtration Doob martingales. Receipts refuse whenever a weighted algebraic sum is passed off as probabilistic variance.

All Lean 4 theorems and rational certifiers prove finite-distribution algebraic, probabilistic, and cycle-holonomy laws, including GRPO Trait Selection Decomposition, `k_3` Bregman KL expectations, and the `8/225` and `1/18` Rock–Paper–Scissors floors below `ln(32/27)`. They do not claim empirical RLHF or GRPO convergence on arbitrary training runs.

Architectural guarantees carry clear preconditions. Muon/LoRA Gram balance holds on aligned SVD frames with equal initial singular values, not arbitrary unaligned LoRA matrices. DeltaNet unit-key contraction holds for `0 <= beta <= 2`, and cubic Newton–Schulz fails closed outside `(0, sqrt(3))`. Install `pip install "sequence-optim[torch]"` for the three optional PyTorch projection helpers; the core certifiers run with NumPy alone. Full theorem names and formal boundaries are listed in [REFERENCE.md](REFERENCE.md).

---

## Connections Across the Library

Forcing cyclic preferences onto a single scalar reward produces the same coboundary obstruction that governs cyclic frustration in `relic` and rational graph-flow decomposition in `economic-networks`. `sequence-optim` relies on `verification-kernel` for fail-closed rational receipts and pairs with `atlas-whitebox` and `algebraic-inference` for weight-level inspection and certified inference.

- Companion papers: `P04B` (*Martingale Attribution and Preference Obstructions*), `P04A` (*Sequence Architecture and Optimization*), and integrated `P04` in [`open-library`](https://github.com/OperatorPhoenix/open-library).
- Upstream foundation: [`verification-kernel`](https://github.com/OperatorPhoenix/verification-kernel).
- Neighboring repos: [`atlas-whitebox`](https://github.com/OperatorPhoenix/atlas-whitebox), [`algebraic-inference`](https://github.com/OperatorPhoenix/algebraic-inference), and [`economic-networks`](https://github.com/OperatorPhoenix/economic-networks).
- Complete technical spec in [REFERENCE.md](REFERENCE.md); licensed under `MITNC-1.1` (`LicenseRef-MITNC-1.1`; see `LICENSE` and `CITATION.cff`).
