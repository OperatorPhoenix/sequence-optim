# sequence-optim: Technical Reference

Specification for coding agents, alignment researchers, and verification engineers working with `sequence-optim`. For the concise overview, see [README.md](README.md).

---

## 1. Package and Build Coordinates

| Field | Value |
| :--- | :--- |
| GitHub Repository | `https://github.com/OperatorPhoenix/sequence-optim` |
| PyPI Distribution | `sequence-optim` (`v0.1.6`; optional extra `sequence-optim[torch]`) |
| Python Import | `import sequence_optim as so` |
| Python Runtime | Python `3.10–3.12` (`python -I -B -O` on 3.10; `python -I -P -B -O` on 3.11+); core zero `torch`, zero `scipy`, zero `sympy`, zero native DLLs |
| Python Dependencies | `numpy>=1.24`, `verification-kernel>=0.1.6,<0.2` (optional `[torch]`: `torch>=2.1` for 3 lazy-guarded helpers under `sequence_optim.optional_torch`) |
| Lean 4 Root & Toolchain | `«sequence-optim»` (`SequenceOptim`, `leanprover/lean4:v4.32.1`, `mathlib@v4.32.1`, `verification-kernel@0.1.6`) |
| Lean 4 Build Command | `lake build SequenceOptim --wfail` (`0 sorry`, `0` warnings, axioms `[Classical.choice, Quot.sound, propext]` only) |
| License & Citation | `MITNC-1.1` (`LicenseRef-MITNC-1.1`; see `LICENSE`); citation metadata in `CITATION.cff` |

```bash
pip install sequence-optim
# Optional PyTorch helpers (head_contrast_projection, positioned_emergence, signed_attention_source):
pip install "sequence-optim[torch]"
```

---

## 2. Public CLI and Python API Reference

### 2.1 Command-Line Interface

```bash
python -I -B -O -m sequence_optim self-check
python -I -B -O -m sequence_optim inspect
python -I -B -O -m sequence_optim boundary
```

### 2.2 Core Exact-Rational Certifiers and Auditors

Every certifier computes in exact `fractions.Fraction` arithmetic, emits a SHA-256-sealed receipt checked by `so.verify_seq_receipt_integrity(receipt)`, and fails closed (`holds = False`, `certificate_status = "bounded_incomplete"`) when premises fail.

Three-level Doob martingale and GRPO Trait Selection Decomposition (`TSD`):

- `certify_doob_martingale_variance_exact(probs, prefix_martingale, prefix_filtration=None)`: separates Level 1 (algebraic weighted second moments), Level 2 (centered `probVar` under simplex `IsProbVec` and zero-mean increments), and Level 3 (refining prefix filtration `hrefine`, adaptedness `hadapted`, and fiberwise conditional expectation `hmart`). Catches adapted correlated non-martingales (`var_total = 1/2` vs. `sum_step_var = 3/8`) and single-entry `2^-44` drift (`3 / 2^91 ≈ 1.21e-27` gap, invisible to `1e-12` float64 checks).
- `certify_grpo_tsd_sum_rule_exact(...)` and `audit_grpo_tsd_stream_resumable(steps, source_id=...)`: exact dyadic between-trait selection (`S_hat`) vs. orthogonal within-class drift (`W_hat`) with resumable streaming across extreme reward scales (`2^-54` to `2^54`).

Condorcet Rock–Paper–Scissors DPO holonomy floors:

- `certify_condorcet_dpo_rps_floor_exact(beta, r_vec)`: certifies the general two-sided Pinsker lower bound `8/225` (`≈ 0.0356`, gap `2/15`) on the unaveraged unit-weighted 3-edge directed-cycle excess KL sum `sum_{e in Fin 3} D_KL(2/3 || sigma(beta * d_0(r)(e)))`.
- `certify_condorcet_dpo_rps_sharp_floor_exact(beta, r_vec)`: certifies the `25/16 = 1.5625x` tighter one-sided directed-cycle floor `1/18` (`≈ 0.0556`, using the mandatory non-positive coboundary edge `sigma <= 1/2`, gap `>= 1/6`) on that 3-edge sum. Both bounds sit below the exact convex infimum `3 * D_KL(2/3 || 1/2) = ln(32/27) ≈ 0.1699`. Fitting two cycle edges at `beta != 0` forces held-out third-edge reversal `2/3 -> 1/5` with excess KL `>= 98/225 ≈ 0.4356` (exact `ln(5/3) ≈ 0.5108`).

Sequence architectures, optimizers, and compute budgets:

- `certify_deltanet_unit_write_exact(k_vec, v_vec, state_mat)`: unit-key rank-1 Householder contraction iff `beta in [0, 2]` and exact Frobenius Kaczmarz descent.
- `certify_rope_lag_penalty_exact(q_vec, k_vec)`: RoPE lag penalty and coupled-RoPE frequency-mixing obstruction (`YaRN` high-frequency preservation vs. uniform Position Interpolation distortion).
- `certify_newton_schulz_basin_exact(x)`: cubic Newton–Schulz `p(x) = (3/2)x - (1/2)x^3` basin `(0, sqrt(3))` (fails closed at `x = 2 > sqrt(3)` where `p(2) = -1`).
- `certify_muon_lora_second_order_cancel_exact(eta, U_B, R, V_A, W0)`: aligned-SVD Muon/LoRA second-order Gram cancellation and spectral-norm steepest descent.
- `certify_chinchilla_inference_feasibility_exact(...)`: exact rational lifecycle training and inference compute feasibility.
- `run_all_certificates()`: runs the full built-in certification suite and checks every receipt.

---

## 3. Formal Mathematical Boundaries (`SEQ-B01..SEQ-B04`)

- `SEQ-B01` (Exact Real/Rational Convergence Envelopes vs. Finite-Precision Training Trajectories): Lean 4 theorems prove exact algebraic, probabilistic, and filtrated laws for DeltaNet Kaczmarz ICL, Newton–Schulz `(0, sqrt(3))`, aligned-SVD Muon LoRA gauge, Chinchilla compute optimality, 3-level GRPO TSD / Doob-KL variance separation, and Condorcet DPO Hodge EPR (`rpsPrefs = 2/3` -> `8/225` general two-sided and `1/18` tighter one-sided directed-cycle floors, below the exact convex infimum `ln(32/27)`). Python auditors use exact `Fraction` accumulation and fail closed when premises fail. Finite-distribution identities do not assert empirical RLHF/GRPO optimization convergence on real LLM training runs, and aligned-SVD Muon invariance does not claim unconditional balance for unaligned LoRA matrices.
- `SEQ-B02` (Zero-Torch Core vs. Optional PyTorch Submodules): Core `sequence_optim` imports require only `numpy` and `verification-kernel`. The 3 `torch`-dependent modules (`head_contrast_projection`, `positioned_emergence`, `signed_attention_source`) live under `sequence_optim.optional_torch` behind the optional `[torch]` extra.
- `SEQ-B03` (Live Model-Checkpoint Test Suites Deferred to `atlas-whitebox`): Eight live-checkpoint test suites requiring Pythia/Qwen model weights or white-box harness modules are tracked in `seq_capability_and_file_accounting.json` as `deferred_to_atlas_whitebox`.
- `SEQ-B04` (Cross-Pillar White-Box Bridges Deferred to `atlas-whitebox`): Seventeen cross-pillar white-box bridge declarations across 3 Lean modules are documented in `SEQUENCE_OPTIM_CROSS_PILLAR_BRIDGES.md` and deferred so standalone `sequence-optim` has zero dependency on `atlas-whitebox` or `PHYSIS`.

---

## 4. Compiled Lean 4 Theorem Anchors and Manuscript Crosswalk

From `public_theorem_index.json` (`v0.1.6`): `2,438` compiled primary declarations (`1,848` explicit primary theorems = `1,793` `law` + `55` `point`, plus `455` compiler auxiliaries; `2,893` total entries across `131` modules; `0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]`).

| Domain | Compiled Lean 4 Declaration (`SequenceOptim.*`) |
| :--- | :--- |
| Doob Level-1 Algebraic | `SequenceOptim.Training.CertifiedTraitSelectionDynamics.doob_martingale_variance_pythagorean` |
| Doob Level-2 Centered | `SequenceOptim.Training.CertifiedTraitSelectionDynamics.probabilistic_centered_variance_pythagorean` |
| Doob Level-3 Filtration | `SequenceOptim.Training.CertifiedTraitSelectionDynamics.doob_filtration_martingale_variance_decomposition` |
| Uniform `1/L` Dilution | `SequenceOptim.Training.CertifiedTraitSelectionDynamics.apollo_uniform_kl_first_token_slope` |
| 100% Prefix KL Recovery | `SequenceOptim.Training.CertifiedTraitSelectionDynamics.doob_kl_selection_recovers_full_restoring_force` |
| Bregman `k_3` Forward KL | `SequenceOptim.Training.CertifiedTraitSelectionDynamics.k3_expectation_eq_forward_klDiv` |
| Condorcet `8/225` Floor | `SequenceOptim.Training.KLSoftmaxDuality.rps_uniform_pinsker_floor_exact` |
| Condorcet `1/18` Floor | `SequenceOptim.Training.KLSoftmaxDuality.rps_directed_cycle_pinsker_floor_one_eighteenth` |
| Held-Out Reversal `98/225` | `SequenceOptim.Training.KLSoftmaxDuality.rps_heldOut_excess_risk_ge_98_over_225` |
| DeltaNet Contraction | `SequenceOptim.Emergence.DeltaNetHouseholderContraction.deltaHouseholder_contractive_iff` |
| DeltaNet Kaczmarz Descent | `SequenceOptim.Emergence.DeltaNetKaczmarzICL.deltaKaczmarzStep_pythagorean_descent_general` |
| Coupled RoPE/MLA Wall | `SequenceOptim.Attention.MLALatentAttentionGauge.coupled_rope_commutant_obstruction_iff` |
| RoPE Frequency Mixing | `SequenceOptim.Attention.MLALatentAttentionGauge.coupled_rope_frequency_mixing_impossible` |
| Aligned-SVD Muon Gauge | `SequenceOptim.Training.MuonSpectralNormGauge.aligned_svd_muon_balanced_invariant` |
| SFT/DPO Non-Commutativity | `SequenceOptim.Training.NonCommutativePostTrainingAndDPORewardWarranty.sft_dpo_order_reversal_sign_flip_witness` |

Companion manuscripts: `P04B` (*Martingale Attribution and Preference Obstructions*), `P04A` (*Sequence Architecture and Optimization*), and integrated `P04` in `github.com/OperatorPhoenix/open-library`.

Provenance: Research questions, mathematical architecture, and adversarial falsification standards were directed by Phoenix. Lean 4 formalizations and executable verifiers were co-developed with AI research agents and checked independently by the Lean 4 kernel (`0 sorry`, standard axioms) and exact rational counterexample suites.




### Citation and External Literature

Cite this repository via [`CITATION.cff`](CITATION.cff) (or GitHub's *Cite this repository* sidebar) as `Phoenix (2027), sequence-optim, https://github.com/OperatorPhoenix/sequence-optim`. Primary external literature engaged across this package and companion manuscript P04A and P04B (and integrated P04) includes Bradley and Terry (1952, DOI `10.1093/biomet/39.3-4.324`), Jiang, Lim, Yao, and Ye (2011, DOI `10.1007/s10107-010-0419-x`), Hu et al. (2022, `arXiv:2106.09685`), Rafailov et al. (2023, `arXiv:2305.18290`), Azar et al. (2024, `arXiv:2310.12036`), Su et al. (2024, `arXiv:2104.09864`), Peng et al. (2024, `arXiv:2309.00071`), Xiao et al. (2024, `arXiv:2309.17453`), DeepSeek-AI (2024, `arXiv:2405.04434` and `arXiv:2412.19437`), Shao et al. (2024, `arXiv:2402.03300`), Yang et al. (2024, `arXiv:2406.06484`), Bernstein and Newhouse (2024, `arXiv:2409.20325`), Tang and Munos (2025, `arXiv:2506.09477`), and van der Weij et al. (2026, `arXiv:2612.04323`). Full bibliographic records and BibTeX templates live in [`open-library/REFERENCES.md`](https://github.com/OperatorPhoenix/open-library/blob/main/REFERENCES.md).

---

## 5. Extended Verification Recipes

### 5.1 DeltaNet Unit-Key Write and RoPE Lag Penalty Bounds

```python
from fractions import Fraction
import sequence_optim as so

r_dn = so.certify_deltanet_unit_write_exact(
    [Fraction(3, 5), Fraction(4, 5)],
    [Fraction(2), Fraction(-1)],
    [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
)
so.verify_seq_receipt_integrity(r_dn)
r_rope = so.certify_rope_lag_penalty_exact([Fraction(1), Fraction(2)], [Fraction(1, 2), Fraction(-1, 2)])
so.verify_seq_receipt_integrity(r_rope)
print(r_dn["holds"], r_dn["summary"]["measured_error"], r_rope["summary"]["penalty"])
```

### 5.2 Newton-Schulz `(0, sqrt(3))` Basin and Muon Semi-Orthogonal LoRA Gauge

```python
from fractions import Fraction
import sequence_optim as so

r_ns = so.certify_newton_schulz_basin_exact(Fraction(3, 2))
r_muon = so.certify_muon_lora_second_order_cancel_exact(
    Fraction(1, 4),
    [[Fraction(2), Fraction(1)], [Fraction(-1), Fraction(3)]],
    [[Fraction(3, 5), Fraction(-4, 5)], [Fraction(4, 5), Fraction(3, 5)]],
    [[Fraction(1), Fraction(-2)], [Fraction(3), Fraction(1)]],
    [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
)
so.verify_seq_receipt_integrity(r_ns)
so.verify_seq_receipt_integrity(r_muon)
print(r_ns["holds"], r_muon["holds"], r_muon["summary"]["measured_error"])
```

### 5.3 Exact Dyadic Resumable GRPO-TSD Stream and Chinchilla Feasibility

```python
from fractions import Fraction
import sequence_optim as so

steps = [
    {"z": [1, 0], "rewards": [1.0, 2.0 ** -54], "scores_tr": [[1.0, 0.0], [0.0, 1.0]], "grad_ro": [1.0, 1.0], "eta": 1.0, "grpo_scale": 1.0},
    {"z": [1, 0], "rewards": [2.0 ** 54, 1.0], "scores_tr": [[1.0, 0.0], [0.0, 1.0]], "grad_ro": [1.0, -1.0], "eta": 1.0, "grpo_scale": 1.0},
]
res = so.audit_grpo_tsd_stream_resumable(steps, source_id="readme-tsd")
r_ch = so.certify_chinchilla_inference_feasibility_exact(6, 1000, 2, 10, 5)
so.verify_seq_receipt_integrity(r_ch)
print(res["cum_sum_rule_err_exact"], r_ch["holds"], r_ch["summary"]["inference_tokens"])
```

### 5.4 Condorcet DPO `2/3` Floors (`8/225` and `1/18`) and Full Certificate Suite

```python
from fractions import Fraction
import sequence_optim as so

r_rps = so.certify_condorcet_dpo_rps_floor_exact(Fraction(1), [Fraction(1), Fraction(0), Fraction(-1)])
r_rps_sharp = so.certify_condorcet_dpo_rps_sharp_floor_exact(Fraction(1), [Fraction(1), Fraction(0), Fraction(-1)])
so.verify_seq_receipt_integrity(r_rps)
so.verify_seq_receipt_integrity(r_rps_sharp)
all_recs = so.run_all_certificates()
print(r_rps["summary"]["lower_bound"], r_rps_sharp["summary"]["lower_bound"], len(all_recs), all(r["holds"] for r in all_recs.values()))
```
