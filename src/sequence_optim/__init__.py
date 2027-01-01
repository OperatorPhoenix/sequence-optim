"""`sequence-optim` (`v0.1.0`) — DeltaNet-RoPE Memory Geometry, Newton-Schulz & Muon LoRA Gauge,
Chinchilla Lifecycle Scaling, GRPO Trait Selection Dynamics & Condorcet DPO Hodge Obstructions.

Core runtime depends strictly on `numpy>=1.24` and `verification-kernel>=0.1.1,<0.2` (`0` torch in core).
"""
from __future__ import annotations

from . import _linear_packets_shim, attention, certificates, deltanet, optional_torch, resumable_tsd, training
from .training.certified_tsd_auditor import (
    audit_diversity_threshold_and_lora_subspace,
    audit_doob_martingale_tokenwise_kl,
    audit_neg_s_monitor_evasion_and_firewall,
    certify_grpo_tsd_and_quadratic_envelope,
    decompose_within_class_and_swiglu_diff,
)
from .resumable_tsd import (
    audit_grpo_tsd_stream_resumable,
    tsd_stream_model_digest,
    tsd_stream_result_digest,
)
from .certificates import (
    C14_CONTRACT_VERSION,
    SEQ_RECEIPT_SCHEMA,
    THEOREM_FQNS,
    THEOREM_SEMANTIC_CONTRACTS,
    SequenceOptimRefusal,
    certify_chinchilla_inference_feasibility_exact,
    certify_condorcet_dpo_rps_floor_exact,
    certify_condorcet_dpo_rps_sharp_floor_exact,
    certify_deltanet_unit_write_exact,
    certify_doob_martingale_variance_exact,
    certify_grpo_tsd_sum_rule_exact,
    certify_muon_lora_second_order_cancel_exact,
    certify_newton_schulz_basin_exact,
    certify_newton_schulz_contraction_exact,
    certify_probabilistic_variance_decomposition_exact,
    certify_rope_lag_penalty_exact,
    certify_weighted_pythagorean_identity_exact,
    resolve_theorem_fqns,
    run_all_certificates,
    verify_seq_receipt_integrity,
)

__version__ = "0.1.6"

__all__ = [
    "__version__",
    "C14_CONTRACT_VERSION",
    "SEQ_RECEIPT_SCHEMA",
    "THEOREM_FQNS",
    "THEOREM_SEMANTIC_CONTRACTS",
    "SequenceOptimRefusal",
    "attention",
    "deltanet",
    "training",
    "optional_torch",
    "resumable_tsd",
    "certificates",
    "certify_grpo_tsd_and_quadratic_envelope",
    "audit_doob_martingale_tokenwise_kl",
    "decompose_within_class_and_swiglu_diff",
    "audit_neg_s_monitor_evasion_and_firewall",
    "audit_diversity_threshold_and_lora_subspace",
    "tsd_stream_model_digest",
    "tsd_stream_result_digest",
    "audit_grpo_tsd_stream_resumable",
    "certify_deltanet_unit_write_exact",
    "certify_rope_lag_penalty_exact",
    "certify_newton_schulz_basin_exact",
    "certify_newton_schulz_contraction_exact",
    "certify_muon_lora_second_order_cancel_exact",
    "certify_chinchilla_inference_feasibility_exact",
    "certify_grpo_tsd_sum_rule_exact",
    "certify_weighted_pythagorean_identity_exact",
    "certify_probabilistic_variance_decomposition_exact",
    "certify_doob_martingale_variance_exact",
    "certify_condorcet_dpo_rps_floor_exact",
    "certify_condorcet_dpo_rps_sharp_floor_exact",
    "resolve_theorem_fqns",
    "run_all_certificates",
    "verify_seq_receipt_integrity",
]
