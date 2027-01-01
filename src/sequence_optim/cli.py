"""Command-line interface for `sequence-optim` (`python -m sequence_optim`)."""
from __future__ import annotations

import argparse
import json
from typing import Any

from .certificates import THEOREM_FQNS, run_all_certificates

VERSION = "0.1.0"
BOUNDARIES: list[dict[str, Any]] = [
  {
    "id": "SEQ-B01",
    "boundary_id": "SEQ-B01",
    "title": "Exact Real/Rational Convergence Envelopes vs. Finite-Precision Training Trajectories",
    "description": "Lean 4 theorems prove exact algebraic, probabilistic, and filtrated laws for DeltaNet Kaczmarz ICL, Newton-Schulz (0, sqrt(3)), Muon LoRA gauge, Chinchilla compute optimality, 3-level GRPO TSD / Doob-KL variance separation, and Condorcet DPO Hodge EPR (rpsPrefs = 2/3 -> 8/225 general and 1/18 sharp directed-cycle floors); Python auditors use exact Fraction accumulation and refuse fail-closed when premises fail.",
    "statement": "Lean 4 theorems prove exact algebraic, probabilistic, and filtrated laws for DeltaNet Kaczmarz ICL, Newton-Schulz (0, sqrt(3)), Muon LoRA gauge, Chinchilla compute optimality, 3-level GRPO TSD / Doob-KL variance separation, and Condorcet DPO Hodge EPR (rpsPrefs = 2/3 -> 8/225 general and 1/18 sharp directed-cycle floors); Python auditors use exact Fraction accumulation and refuse fail-closed when premises fail."
  },
  {
    "id": "SEQ-B02",
    "boundary_id": "SEQ-B02",
    "title": "Zero-Torch Core vs. Optional PyTorch Submodules",
    "description": "Core sequence_optim imports require only numpy and verification-kernel; the 3 torch-dependent modules (head_contrast_projection, positioned_emergence, signed_attention_source) are isolated under sequence_optim.optional_torch behind the optional [torch] extra.",
    "statement": "Core sequence_optim imports require only numpy and verification-kernel; the 3 torch-dependent modules (head_contrast_projection, positioned_emergence, signed_attention_source) are isolated under sequence_optim.optional_torch behind the optional [torch] extra."
  },
  {
    "id": "SEQ-B03",
    "boundary_id": "SEQ-B03",
    "title": "Whitebox Model-Checkpoint Test Suites Deferred to atlas-whitebox",
    "description": "Eight Arena #13 _check_* suites requiring live Pythia/Qwen model checkpoints or whitebox harness modules are accounted in seq_capability_and_file_accounting.json as deferred_to_atlas_whitebox with zero silent capability loss.",
    "statement": "Eight Arena #13 _check_* suites requiring live Pythia/Qwen model checkpoints or whitebox harness modules are accounted in seq_capability_and_file_accounting.json as deferred_to_atlas_whitebox with zero silent capability loss."
  },
  {
    "id": "SEQ-B04",
    "boundary_id": "SEQ-B04",
    "title": "Cross-Pillar Whitebox Capstone Bridges Deferred to atlas-whitebox",
    "description": "Seventeen cross-pillar whitebox bridge declarations (SEQ-SNIP-1..3) across 3 of 108 core Lean modules are documented in SEQUENCE_OPTIM_CROSS_PILLAR_BRIDGES.md and deferred so standalone sequence-optim has zero dependency on atlas-whitebox or PHYSIS.",
    "statement": "Seventeen cross-pillar whitebox bridge declarations (SEQ-SNIP-1..3) across 3 of 108 core Lean modules are documented in SEQUENCE_OPTIM_CROSS_PILLAR_BRIDGES.md and deferred so standalone sequence-optim has zero dependency on atlas-whitebox or PHYSIS."
  }
]


def run_self_check() -> dict[str, Any]:
    receipts = run_all_certificates()
    if not all(r["holds"] for r in receipts.values()):
        raise RuntimeError("One or more sequence-optim self-check certificates failed")
    return {
        "status": "PASS",
        "version": VERSION,
        "checks": {k: r["holds"] for k, r in receipts.items()},
        "receipts": receipts,
        "theorem_fqns_count": len(THEOREM_FQNS),
    }


def cmd_inspect() -> dict[str, Any]:
    return {
        "package": "sequence-optim",
        "import_name": "sequence_optim",
        "version": VERSION,
        "lean_root_namespace": "SequenceOptim",
        "lean_module_count": 108,
        "runtime_dependencies": ["numpy>=1.24", "verification-kernel>=0.1.0,<0.2"],
        "optional_extras": {"torch": ["torch>=2.1"]},
        "zero_torch_core": True,
        "zero_scipy_core": True,
        "zero_sympy_core": True,
        "theorem_fqns": THEOREM_FQNS,
        "boundary_ids": [b.get("boundary_id") or b.get("id") for b in BOUNDARIES],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sequence-optim", description="Sequence & optimization dynamics verifier CLI.")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("self-check", help="Run sequence-optim flagship certificates.")
    sub.add_parser("inspect", help="Report package metadata, dependencies, and Lean bindings.")
    sub.add_parser("boundary", help="Display formal mathematical boundaries (SEQ-B01..SEQ-B04).")
    args = ap.parse_args(argv)
    if args.command == "self-check":
        print(json.dumps(run_self_check(), indent=2, sort_keys=True))
        return 0
    if args.command == "inspect":
        print(json.dumps(cmd_inspect(), indent=2, sort_keys=True))
        return 0
    if args.command == "boundary":
        print(json.dumps({"version": VERSION, "boundaries": BOUNDARIES}, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
