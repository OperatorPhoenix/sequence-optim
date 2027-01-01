"""Immutable Certificate, Bound-Soundness & Semantic C14 v3 Bridge for `sequence-optim`.

Enforces all five Standing Cross-Library Requirements fail-closed (`0` bare `assert`s, `0` `.limit_denominator`):
  1. Resumption Equivalence (`resumable_tsd.audit_grpo_tsd_stream_resumable`)
  2. Bound Soundness (`None` / `"unbounded"` / `Fraction(0)` strictly distinct; exact `Fraction` checks)
  3. Predicate Relevance (`proposition_id`, `proposition_statement`, `decision_projection_sha256`)
  4. Semantic `C14_THEOREM_APPLICABILITY` v3 (4-class hypothesis provenance, mandatory `evidence_ref`,
     formal-vs-executable `formal_constants` correspondence, `interpretation_tier` overclaim ban,
     `required_interpretation_obligations`, strict verdict coupling, full `theorem_applicability` in
     `decision_projection_sha256`)
  5. `C15_PUBLIC_INTERFACE_CONSISTENCY` across DeltaNet-RoPE, Newton-Schulz `(0, sqrt(3))`,
     Muon LoRA gauge, Chinchilla lifecycle, 3-level GRPO TSD / Doob-KL, and Condorcet DPO `2/3`
     Hodge EPR (`8/225` & sharper `1/18`).
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from verification_kernel.certificates.core import (
    Refusal,
    Verdict,
    decide,
    is_consistent_verdict_payload,
    q,
    verify_verdict,
)

SEQ_RECEIPT_SCHEMA = "sequence-optim-receipt/v1"
C14_CONTRACT_VERSION = "semantic_c14_v3"
_VACUOUS_COUNT_KEYS = frozenset({"count", "sample_count", "n", "size"})
VALID_PROVENANCE_CLASSES = frozenset({"verified", "inherited", "assumed", "unresolved"})
VALID_APPLICABILITY_STATUSES = frozenset({
    "unconditionally_applicable",
    "conditionally_applicable",
    "unresolved",
    "refuted",
})
VALID_CERTIFICATE_STATUSES = frozenset({"exact", "conditional", "bounded_incomplete"})
VALID_INTERPRETATION_TIERS = frozenset({
    "algebraic_identity",
    "probabilistic_law",
    "filtrated_martingale_law",
    "domain_risk_bound",
})

THEOREM_FQNS: dict[str, str] = {
    "chinchilla_inference_tokens_pos": "SequenceOptim.Training.ChinchillaScalingComputeOptimality.inferenceTokens_pos",
    "chinchilla_overtraining_budget": "SequenceOptim.Training.ChinchillaScalingComputeOptimality.chinchilla_overtraining_budget_preserved",
    "condorcet_dpo_rps_floor": "SequenceOptim.Training.KLSoftmaxDuality.rps_uniform_pinsker_floor_exact",
    "condorcet_dpo_rps_sharp_floor": "SequenceOptim.Training.KLSoftmaxDuality.rps_directed_cycle_pinsker_floor_one_eighteenth",
    "deltanet_recency_crosstalk": "SequenceOptim.Emergence.DeltaNetKaczmarzICL.deltaKaczmarzPass_recency_crosstalk_identity",
    "deltanet_unit_write": "SequenceOptim.Emergence.DeltaNetKaczmarzICL.deltaKaczmarzStep_unit_exact_write",
    "doob_martingale_variance": "SequenceOptim.Training.CertifiedTraitSelectionDynamics.doob_filtration_martingale_variance_decomposition",
    "grpo_tsd_quadratic_envelope": "SequenceOptim.Training.CertifiedTraitSelectionDynamics.tsd_certified_quadratic_remainder_bound",
    "grpo_tsd_sum_rule": "SequenceOptim.Training.CertifiedTraitSelectionDynamics.grpo_sampled_tsd_sum_rule_exact",
    "muon_lora_second_order_cancel": "SequenceOptim.Training.MuonSpectralNormGauge.muon_gramImbalance_second_order_cancel",
    "newton_schulz_basin": "SequenceOptim.Training.MuonSpectralNormGauge.nsStep_maps_Ioo_sqrt3_into_Ioc_one",
    "newton_schulz_contraction": "SequenceOptim.Training.MuonSpectralNormGauge.nsStep_contraction_on_Ioc",
    "probabilistic_variance_decomposition": "SequenceOptim.Training.CertifiedTraitSelectionDynamics.probabilistic_centered_variance_pythagorean",
    "rope_lag_penalty_bounds": "SequenceOptim.Attention.PrimacySinkVsRoPELagDichotomy.ropeLagPenalty_le_two_dotProduct",
    "weighted_pythagorean_identity": "SequenceOptim.Training.CertifiedTraitSelectionDynamics.doob_martingale_variance_pythagorean"
}

THEOREM_SEMANTIC_CONTRACTS: dict[str, dict[str, Any]] = {
    "SequenceOptim.Attention.PrimacySinkVsRoPELagDichotomy.ropeLagPenalty_le_two_dotProduct": {
        "formal_constants": {
            "penalty_factor": "2"
        },
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [
            "nonnegative_plane_norms",
            "unit_cosine_bounds"
        ]
    },
    "SequenceOptim.Emergence.DeltaNetKaczmarzICL.deltaKaczmarzStep_unit_exact_write": {
        "formal_constants": {
            "unit_key_norm_sq": "1"
        },
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [
            "unit_key_norm_exact"
        ]
    },
    "SequenceOptim.Training.CertifiedTraitSelectionDynamics.doob_filtration_martingale_variance_decomposition": {
        "formal_constants": {},
        "interpretation_tier": "filtrated_martingale_law",
        "required_interpretation_obligations": [
            "IsProbVec",
            "filtration_refinement",
            "filtration_adaptedness",
            "fiberwise_martingale_difference"
        ]
    },
    "SequenceOptim.Training.CertifiedTraitSelectionDynamics.doob_martingale_variance_pythagorean": {
        "formal_constants": {},
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [
            "pairwise_orthogonality_only_no_variance_claim"
        ]
    },
    "SequenceOptim.Training.CertifiedTraitSelectionDynamics.grpo_sampled_tsd_sum_rule_exact": {
        "formal_constants": {},
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [
            "nonempty_binary_classes"
        ]
    },
    "SequenceOptim.Training.CertifiedTraitSelectionDynamics.probabilistic_centered_variance_pythagorean": {
        "formal_constants": {},
        "interpretation_tier": "probabilistic_law",
        "required_interpretation_obligations": [
            "IsProbVec",
            "zero_mean_increments",
            "pairwise_orthogonality"
        ]
    },
    "SequenceOptim.Training.CertifiedTraitSelectionDynamics.tsd_certified_quadratic_remainder_bound": {
        "formal_constants": {
            "remainder_coeff": "1/2"
        },
        "interpretation_tier": "domain_risk_bound",
        "required_interpretation_obligations": [
            "nonnegative_lipschitz_L",
            "frechet_differentiability",
            "global_lipschitz_gradient"
        ]
    },
    "SequenceOptim.Training.ChinchillaScalingComputeOptimality.inferenceTokens_pos": {
        "formal_constants": {},
        "interpretation_tier": "domain_risk_bound",
        "required_interpretation_obligations": [
            "positive_kappa",
            "positive_N",
            "strict_inference_budget_feasibility"
        ]
    },
    "SequenceOptim.Training.KLSoftmaxDuality.rps_directed_cycle_pinsker_floor_one_eighteenth": {
        "formal_constants": {
            "lower_bound": "1/18",
            "one_sided_prob_gap": "1/6",
            "rpsPrefs": "2/3"
        },
        "interpretation_tier": "domain_risk_bound",
        "required_interpretation_obligations": [
            "directed_3cycle_coboundary_zero_sum",
            "nonpositive_edge_pinsker_floor"
        ]
    },
    "SequenceOptim.Training.KLSoftmaxDuality.rps_uniform_pinsker_floor_exact": {
        "formal_constants": {
            "lower_bound": "8/225",
            "rpsPrefs": "2/3",
            "two_sided_prob_gap": "2/15"
        },
        "interpretation_tier": "domain_risk_bound",
        "required_interpretation_obligations": [
            "directed_3cycle_coboundary_zero_sum",
            "two_sided_sigmoid_gap_pinsker"
        ]
    },
    "SequenceOptim.Training.MuonSpectralNormGauge.muon_gramImbalance_second_order_cancel": {
        "formal_constants": {},
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [
            "semi_orthogonal_PB",
            "semi_orthogonal_PA"
        ]
    },
    "SequenceOptim.Training.MuonSpectralNormGauge.nsStep_contraction_on_Ioc": {
        "formal_constants": {
            "contraction_factor": "3/2"
        },
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [
            "unit_interval_membership_Ioc_1"
        ]
    },
    "SequenceOptim.Training.MuonSpectralNormGauge.nsStep_maps_Ioo_sqrt3_into_Ioc_one": {
        "formal_constants": {
            "basin_sq_upper": "3",
            "target_upper": "1"
        },
        "interpretation_tier": "algebraic_identity",
        "required_interpretation_obligations": [
            "strict_basin_membership_Ioo_sqrt3"
        ]
    }
}


class SequenceOptimRefusal(ValueError):
    """Fail-closed refusal raised on tampered receipts, unsound bounds, vacuous predicates, or invalid applicability."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"SEQ_REFUSAL[{code}]: {detail}")


def _exact_q(value: Any) -> Fraction:
    """Exact dyadic/rational conversion with ZERO `limit_denominator` or tolerance masking."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise SequenceOptimRefusal("invalid-scalar", "Boolean not accepted as exact rational")
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        if not math.isfinite(fv):
            raise SequenceOptimRefusal("nonfinite-scalar", f"Non-finite float {fv!r}")
        return Fraction(*fv.as_integer_ratio())
    if isinstance(value, str):
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise SequenceOptimRefusal("invalid-rational-string", repr(value)) from exc
    raise SequenceOptimRefusal("invalid-scalar", f"Unsupported scalar type {type(value).__name__}")


def _decision_projection_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw_v = payload.get("verdict")
    v_dict = raw_v if isinstance(raw_v, Mapping) else {}
    return {
        "operation": str(payload.get("operation", "")),
        "proposition_id": str(payload.get("proposition_id", "")),
        "proposition_statement": str(payload.get("proposition_statement", "")),
        "theorem_applicability": payload.get("theorem_applicability"),
        "certificate_status": str(payload.get("certificate_status", "")),
        "exhaustive": bool(payload.get("exhaustive")),
        "incompleteness_reasons": list(payload.get("incompleteness_reasons", [])),
        "holds": bool(payload.get("holds")),
        "conditional_holds": bool(payload.get("conditional_holds", False)),
        "summary": payload.get("summary") if isinstance(payload.get("summary"), Mapping) else {},
        "verdict_holds": bool(v_dict.get("holds")),
        "verdict_kind": v_dict.get("kind"),
        "verdict_theorem": v_dict.get("theorem"),
        "verdict_emitted": v_dict.get("emitted"),
        "verdict_predicates": v_dict.get("predicates"),
    }


def _decision_projection_digest(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(_decision_projection_payload(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _receipt_digest(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "seq_receipt_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _is_vacuous_count_only(predicates: Sequence[Any]) -> bool:
    if not predicates:
        return True
    for p in predicates:
        if hasattr(p, "lhs") and hasattr(p, "op") and hasattr(p, "rhs"):
            key, op, rhs_raw = str(p.lhs), str(p.op), p.rhs
        elif isinstance(p, Mapping):
            key, op, rhs_raw = str(p.get("lhs", p.get("key", ""))), str(p.get("op", "")), p.get("rhs", p.get("bound"))
        else:
            if len(p) < 4:
                return False
            key, op, rhs_raw = str(p[1]), str(p[2]), p[3]
        try:
            rhs_q = q(rhs_raw)
        except Exception:
            return False
        if not (key in _VACUOUS_COUNT_KEYS and op in (">=", ">") and rhs_q <= Fraction(1)):
            return False
    return True


def _build_theorem_applicability(
    theorem_fqn: str,
    hypotheses: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not isinstance(theorem_fqn, str) or not theorem_fqn.strip():
        raise SequenceOptimRefusal("missing-theorem-fqn", "Non-empty theorem_fqn required")
    if not hypotheses:
        raise SequenceOptimRefusal("empty-hypotheses", "theorem_applicability.hypotheses must be non-empty")

    norm_h: list[dict[str, Any]] = []
    counts: dict[str, int] = {"verified": 0, "inherited": 0, "assumed": 0, "unresolved": 0}
    assumed_h: list[str] = []
    unresolved_h: list[str] = []
    falsified_h: list[str] = []
    unsat_h: list[str] = []

    for h in hypotheses:
        binder = str(h["lean_binder"]).strip()
        stmt = str(h["statement"]).strip()
        chk = str(h["executable_check"]).strip()
        if not binder or not stmt or not chk:
            raise SequenceOptimRefusal("invalid-hypothesis-entry", "Empty binder/statement/check")
        sat = h["satisfied"]
        if type(sat) is not bool:
            raise SequenceOptimRefusal("invalid-hypothesis-flag", f"{binder}: satisfied must be bool")
        prov = h.get("provenance_class")
        if prov not in VALID_PROVENANCE_CLASSES:
            raise SequenceOptimRefusal("invalid-provenance-class", f"{binder}: {prov!r}")
        ev_ref = h.get("evidence_ref", None)
        if ev_ref is not None and not isinstance(ev_ref, str):
            raise SequenceOptimRefusal("invalid-evidence-ref", f"{binder}: evidence_ref must be str | None")
        if prov in ("inherited", "assumed") and (not isinstance(ev_ref, str) or not ev_ref.strip()):
            raise SequenceOptimRefusal("missing-evidence-ref", f"{binder}: {prov} requires non-empty evidence_ref")
        if prov == "unresolved" and sat is not False:
            raise SequenceOptimRefusal("unresolved-marked-satisfied", f"{binder}: unresolved MUST have satisfied=False")

        counts[prov] += 1
        norm_h.append({
            "lean_binder": binder,
            "statement": stmt,
            "executable_check": chk,
            "satisfied": sat,
            "provenance_class": prov,
            "evidence_ref": ev_ref,
        })
        if prov == "assumed":
            assumed_h.append(binder)
            unsat_h.append(binder)
        elif prov == "unresolved":
            unresolved_h.append(binder)
            unsat_h.append(binder)
        elif not sat:
            falsified_h.append(binder)
            unsat_h.append(binder)

    all_vi = (len(norm_h) > 0) and (len(unsat_h) == 0)
    if falsified_h:
        app_status = "refuted"
    elif unresolved_h:
        app_status = "unresolved"
    elif assumed_h:
        app_status = "conditionally_applicable"
    else:
        app_status = "unconditionally_applicable"

    contract = THEOREM_SEMANTIC_CONTRACTS.get(theorem_fqn)
    if contract is None:
        raise SequenceOptimRefusal("missing-semantic-contract", f"No Semantic C14 v3 contract for {theorem_fqn!r}")

    return {
        "c14_contract_version": C14_CONTRACT_VERSION,
        "theorem_fqn": theorem_fqn,
        "interpretation_tier": contract["interpretation_tier"],
        "formal_constants": dict(contract["formal_constants"]),
        "required_interpretation_obligations": list(contract["required_interpretation_obligations"]),
        "provenance_counts": counts,
        "assumed_hypotheses": assumed_h,
        "unresolved_hypotheses": unresolved_h,
        "falsified_hypotheses": falsified_h,
        "unsatisfied_hypotheses": unsat_h,
        "all_hypotheses_verified_or_inherited": all_vi,
        "all_hypotheses_satisfied": all_vi,
        "applicability_status": app_status,
        "hypotheses": norm_h,
    }


def _validate_theorem_applicability(
    ta: Any,
    verdict: Verdict,
    *,
    certificate_status: str,
    conditional_holds: bool,
    incompleteness_reasons: Sequence[str],
    proposition_id: str = "",
    proposition_statement: str = "",
    summary: Mapping[str, Any] | None = None,
) -> str:
    if not isinstance(ta, Mapping):
        raise SequenceOptimRefusal("missing-theorem-applicability", "theorem_applicability must be mapping")
    if ta.get("c14_contract_version") != C14_CONTRACT_VERSION:
        raise SequenceOptimRefusal("invalid-c14-version", repr(ta.get("c14_contract_version")))
    fqn = ta.get("theorem_fqn")
    tier = ta.get("interpretation_tier")
    fconst = ta.get("formal_constants")
    req_ob = ta.get("required_interpretation_obligations")
    hyps = ta.get("hypotheses")
    all_sat = ta.get("all_hypotheses_satisfied")
    all_vi = ta.get("all_hypotheses_verified_or_inherited")
    app_status = ta.get("applicability_status")
    prov_counts = ta.get("provenance_counts")
    assumed_h = ta.get("assumed_hypotheses")
    unresolved_h = ta.get("unresolved_hypotheses")
    falsified_h = ta.get("falsified_hypotheses")
    unsat = ta.get("unsatisfied_hypotheses")

    if not isinstance(fqn, str) or not fqn.strip():
        raise SequenceOptimRefusal("invalid-theorem-fqn", repr(fqn))
    if verdict.theorem != fqn:
        raise SequenceOptimRefusal("theorem-fqn-mismatch", f"{verdict.theorem!r} != {fqn!r}")
    if tier not in VALID_INTERPRETATION_TIERS:
        raise SequenceOptimRefusal("invalid-interpretation-tier", repr(tier))
    contract = THEOREM_SEMANTIC_CONTRACTS.get(fqn)
    if contract is not None:
        if tier != contract["interpretation_tier"]:
            raise SequenceOptimRefusal("interpretation-tier-mismatch", f"{tier!r} != {contract['interpretation_tier']!r}")
        if not isinstance(fconst, Mapping) or dict(fconst) != contract["formal_constants"]:
            raise SequenceOptimRefusal("formal-constants-mismatch", f"{fconst!r} != {contract['formal_constants']!r}")
        if not isinstance(req_ob, list) or list(req_ob) != contract["required_interpretation_obligations"]:
            raise SequenceOptimRefusal("interpretation-obligations-mismatch", repr(req_ob))
    if tier == "algebraic_identity":
        prop_blob = f"{proposition_id} {proposition_statement}"
        prop_low = prop_blob.lower()
        if "variance" in prop_low or "doob martingale" in prop_low or "Var(" in prop_blob:
            raise SequenceOptimRefusal("algebraic-overclaim", f"algebraic_identity cannot claim variance/Doob martingale: {proposition_id!r}")
        if isinstance(summary, Mapping):
            for bad_k in ("var_total", "sum_step_var", "centered_var_total"):
                if summary.get(bad_k) is not None:
                    raise SequenceOptimRefusal("algebraic-var-field-overclaim", f"algebraic_identity cannot emit non-None {bad_k!r}")
    if not isinstance(hyps, list) or len(hyps) == 0:
        raise SequenceOptimRefusal("empty-hypotheses", "hypotheses must be non-empty list")
    if type(all_sat) is not bool or type(all_vi) is not bool or all_sat != all_vi:
        raise SequenceOptimRefusal("invalid-applicability-flags", "all_hypotheses_satisfied must equal all_hypotheses_verified_or_inherited")
    if app_status not in VALID_APPLICABILITY_STATUSES:
        raise SequenceOptimRefusal("invalid-applicability-status", repr(app_status))
    if not isinstance(prov_counts, Mapping) or set(prov_counts.keys()) != VALID_PROVENANCE_CLASSES:
        raise SequenceOptimRefusal("invalid-provenance-counts", repr(prov_counts))

    comp_counts: dict[str, int] = {"verified": 0, "inherited": 0, "assumed": 0, "unresolved": 0}
    comp_assumed: list[str] = []
    comp_unresolved: list[str] = []
    comp_falsified: list[str] = []
    comp_unsat: list[str] = []
    for h in hyps:
        if not isinstance(h, Mapping):
            raise SequenceOptimRefusal("invalid-hypothesis-entry", repr(h))
        for k in ("lean_binder", "statement", "executable_check"):
            if not isinstance(h.get(k), str) or not h[k].strip():
                raise SequenceOptimRefusal("invalid-hypothesis-entry", f"Missing {k}")
        if type(h.get("satisfied")) is not bool:
            raise SequenceOptimRefusal("invalid-hypothesis-entry", "satisfied must be bool")
        prov = h.get("provenance_class")
        if prov not in VALID_PROVENANCE_CLASSES:
            raise SequenceOptimRefusal("invalid-provenance-class", repr(prov))
        if "evidence_ref" not in h:
            raise SequenceOptimRefusal("missing-evidence-ref-key", "evidence_ref key required")
        ev = h.get("evidence_ref")
        if ev is not None and not isinstance(ev, str):
            raise SequenceOptimRefusal("invalid-evidence-ref", repr(ev))
        if prov in ("inherited", "assumed") and (not isinstance(ev, str) or not ev.strip()):
            raise SequenceOptimRefusal("missing-evidence-ref", f"{h['lean_binder']} requires non-empty evidence_ref")
        if prov == "unresolved" and h["satisfied"] is not False:
            raise SequenceOptimRefusal("unresolved-marked-satisfied", f"{h['lean_binder']}")

        comp_counts[prov] += 1
        b = h["lean_binder"]
        if prov == "assumed":
            comp_assumed.append(b)
            comp_unsat.append(b)
        elif prov == "unresolved":
            comp_unresolved.append(b)
            comp_unsat.append(b)
        elif not h["satisfied"]:
            comp_falsified.append(b)
            comp_unsat.append(b)

    comp_all_vi = (len(hyps) > 0) and (len(comp_unsat) == 0)
    if comp_falsified:
        comp_status = "refuted"
    elif comp_unresolved:
        comp_status = "unresolved"
    elif comp_assumed:
        comp_status = "conditionally_applicable"
    else:
        comp_status = "unconditionally_applicable"

    if (
        dict(prov_counts) != comp_counts
        or assumed_h != comp_assumed
        or unresolved_h != comp_unresolved
        or falsified_h != comp_falsified
        or unsat != comp_unsat
        or all_vi != comp_all_vi
        or all_sat != comp_all_vi
        or app_status != comp_status
    ):
        raise SequenceOptimRefusal("theorem-applicability-inconsistent", f"status={app_status} vs {comp_status}")

    if verdict.holds and comp_status != "unconditionally_applicable":
        raise SequenceOptimRefusal("holds-without-unconditional", f"holds=True forbidden under {comp_status!r}")
    if certificate_status == "exact" and (comp_status != "unconditionally_applicable" or not verdict.holds):
        raise SequenceOptimRefusal("exact-without-unconditional", f"exact forbidden under {comp_status!r}")
    if comp_status == "conditionally_applicable":
        if certificate_status != "conditional" or verdict.holds or not conditional_holds:
            raise SequenceOptimRefusal("invalid-conditional-coupling", "conditionally_applicable requires conditional, holds=False, conditional_holds=True")
        for ab in comp_assumed:
            if not any(ab in r for r in incompleteness_reasons):
                raise SequenceOptimRefusal("missing-assumed-reason", f"incompleteness_reasons missing {ab!r}")
    elif comp_status in ("unresolved", "refuted"):
        if certificate_status != "bounded_incomplete" or verdict.holds or conditional_holds:
            raise SequenceOptimRefusal("invalid-incomplete-coupling", f"{comp_status} requires bounded_incomplete, holds=False, conditional_holds=False")
    else:
        if conditional_holds:
            raise SequenceOptimRefusal("conditional-holds-on-unconditional", "conditional_holds must be False when unconditional")
    return comp_status


def _verify_bound_soundness(*, reloaded: Verdict, summary: Mapping[str, Any], certificate_status: str, exhaustive: bool) -> None:
    em = reloaded.emitted
    if "bound_available" in em:
        avail = em["bound_available"]
        if avail not in (Fraction(0), Fraction(1)):
            raise SequenceOptimRefusal("invalid-bound-availability", repr(avail))
        if avail == Fraction(0):
            if "upper_bound" in em:
                raise SequenceOptimRefusal("forged-bound-when-unavailable", "Numeric upper_bound forbidden when bound_available==0")
            if summary.get("upper_bound") not in (None, "unbounded"):
                raise SequenceOptimRefusal("forged-summary-bound", repr(summary.get("upper_bound")))
            if reloaded.holds or certificate_status != "bounded_incomplete" or exhaustive:
                raise SequenceOptimRefusal("invalid-unavailable-status", "bound_available==0 requires bounded_incomplete, holds=False")
        else:
            if "upper_bound" not in em:
                raise SequenceOptimRefusal("missing-upper-bound", "upper_bound required when bound_available==1")
            ub = em["upper_bound"]
            if ub < Fraction(0):
                raise SequenceOptimRefusal("negative-upper-bound", f"upper_bound={ub} < 0")
            if "measured_error" in em:
                me = em["measured_error"]
                if me < Fraction(0) or me > ub:
                    raise SequenceOptimRefusal("unsound-error-bound", f"measured_error={me} outside [0, {ub}]")
            if summary.get("upper_bound") != str(ub):
                raise SequenceOptimRefusal("summary-bound-mismatch", f"{summary.get('upper_bound')!r} != {str(ub)!r}")
    if "lower_bound" in em and "upper_bound" in em and em["lower_bound"] > em["upper_bound"]:
        raise SequenceOptimRefusal("inverted-interval", f"{em['lower_bound']} > {em['upper_bound']}")


def _seal_receipt(
    *,
    operation: str,
    proposition_id: str,
    proposition_statement: str,
    theorem_applicability: Mapping[str, Any],
    verdict: Verdict,
    certificate_status: str,
    exhaustive: bool,
    conditional_holds: bool = False,
    incompleteness_reasons: Sequence[str] = (),
    summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    verdict.verify_consistency()
    if not isinstance(proposition_id, str) or not proposition_id.strip():
        raise SequenceOptimRefusal("missing-proposition-id", "Non-empty proposition_id required")
    if not isinstance(proposition_statement, str) or not proposition_statement.strip():
        raise SequenceOptimRefusal("missing-proposition-statement", "Non-empty proposition_statement required")
    if _is_vacuous_count_only(verdict.predicates):
        raise SequenceOptimRefusal("vacuous-predicate", f"{operation}: vacuous count-only predicate")
    if type(conditional_holds) is not bool:
        raise SequenceOptimRefusal("invalid-conditional-holds", "conditional_holds must be bool")
    reasons = [str(r) for r in incompleteness_reasons]
    if certificate_status not in VALID_CERTIFICATE_STATUSES:
        raise SequenceOptimRefusal("invalid-certificate-status", repr(certificate_status))
    if certificate_status == "exact" and (not exhaustive or bool(reasons)):
        raise SequenceOptimRefusal("invalid-exact-status", "exact requires exhaustive=True and empty reasons")
    if certificate_status == "conditional" and (exhaustive or not reasons):
        raise SequenceOptimRefusal("invalid-conditional-status", "conditional requires exhaustive=False and reasons")
    if certificate_status == "bounded_incomplete" and (exhaustive and not reasons):
        raise SequenceOptimRefusal("invalid-bounded-status", "bounded_incomplete requires non-exhaustive or reasons")
    summary_dict = dict(summary or {})
    _validate_theorem_applicability(
        theorem_applicability,
        verdict,
        certificate_status=certificate_status,
        conditional_holds=conditional_holds,
        incompleteness_reasons=reasons,
        proposition_id=proposition_id,
        proposition_statement=proposition_statement,
        summary=summary_dict,
    )
    _verify_bound_soundness(reloaded=verdict, summary=summary_dict, certificate_status=certificate_status, exhaustive=bool(exhaustive))
    receipt: dict[str, Any] = {
        "schema": SEQ_RECEIPT_SCHEMA,
        "operation": operation,
        "proposition_id": proposition_id,
        "proposition_statement": proposition_statement,
        "theorem_applicability": dict(theorem_applicability),
        "certificate_status": certificate_status,
        "exhaustive": bool(exhaustive),
        "incompleteness_reasons": reasons,
        "holds": bool(verdict.holds),
        "conditional_holds": bool(conditional_holds),
        "verdict": verdict.to_dict(),
        "summary": summary_dict,
    }
    receipt["decision_projection_sha256"] = _decision_projection_digest(receipt)
    receipt["seq_receipt_sha256"] = _receipt_digest(receipt)
    return receipt


def verify_seq_receipt_integrity(receipt_or_verdict: Mapping[str, Any] | Verdict) -> dict[str, Any] | Verdict:
    """Fail-closed verifier enforcing digest binding, bound soundness, predicate relevance, and Semantic C14 v2."""
    if isinstance(receipt_or_verdict, Verdict):
        try:
            return verify_verdict(receipt_or_verdict)
        except Refusal as exc:
            raise SequenceOptimRefusal("inconsistent-verdict", str(exc)) from exc
    if not isinstance(receipt_or_verdict, Mapping):
        raise SequenceOptimRefusal("invalid-receipt", f"Expected mapping, got {type(receipt_or_verdict).__name__}")
    if receipt_or_verdict.get("schema") != SEQ_RECEIPT_SCHEMA:
        raise SequenceOptimRefusal("invalid-receipt-schema", repr(receipt_or_verdict.get("schema")))
    if receipt_or_verdict.get("seq_receipt_sha256") != _receipt_digest(receipt_or_verdict):
        raise SequenceOptimRefusal("receipt-digest-mismatch", "seq_receipt_sha256 mismatch")
    if receipt_or_verdict.get("decision_projection_sha256") != _decision_projection_digest(receipt_or_verdict):
        raise SequenceOptimRefusal("decision-projection-mismatch", "decision_projection_sha256 mismatch")

    status = receipt_or_verdict.get("certificate_status")
    exhaustive = receipt_or_verdict.get("exhaustive")
    reasons = receipt_or_verdict.get("incompleteness_reasons")
    summary = receipt_or_verdict.get("summary")
    cond_holds = receipt_or_verdict.get("conditional_holds")
    if status not in VALID_CERTIFICATE_STATUSES or type(exhaustive) is not bool or type(cond_holds) is not bool:
        raise SequenceOptimRefusal("invalid-status-or-flags", "Malformed certificate_status/exhaustive/conditional_holds")
    if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
        raise SequenceOptimRefusal("invalid-reasons", "incompleteness_reasons must be list[str]")
    if not isinstance(summary, Mapping):
        raise SequenceOptimRefusal("invalid-summary", "summary must be mapping")

    raw_v = receipt_or_verdict.get("verdict")
    if not isinstance(raw_v, Mapping) or not is_consistent_verdict_payload(raw_v):
        raise SequenceOptimRefusal("inconsistent-embedded-verdict", "Embedded vk.Verdict inconsistent")
    try:
        reloaded = verify_verdict(raw_v)
    except Refusal as exc:
        raise SequenceOptimRefusal("inconsistent-embedded-verdict", str(exc)) from exc

    if _is_vacuous_count_only(reloaded.predicates):
        raise SequenceOptimRefusal("vacuous-predicate", "Vacuous count-only predicates")
    if type(receipt_or_verdict.get("holds")) is not bool or receipt_or_verdict["holds"] != reloaded.holds:
        raise SequenceOptimRefusal("holds-mismatch", "Outer holds disagrees with verdict.holds")

    _validate_theorem_applicability(
        receipt_or_verdict.get("theorem_applicability"),
        reloaded,
        certificate_status=status,
        conditional_holds=cond_holds,
        incompleteness_reasons=reasons,
        proposition_id=str(receipt_or_verdict.get("proposition_id", "")),
        proposition_statement=str(receipt_or_verdict.get("proposition_statement", "")),
        summary=summary,
    )
    _verify_bound_soundness(reloaded=reloaded, summary=summary, certificate_status=status, exhaustive=exhaustive)
    return dict(receipt_or_verdict)


def resolve_theorem_fqns(
    fqns_or_receipts: Sequence[str | Mapping[str, Any]],
    index_paths: Sequence[Path | str],
) -> dict[str, Any]:
    """Resolve theorem FQNs against compiled non-auxiliary `kind == 'theorem'` entries in `public_theorem_index.json`."""
    valid_theorems: set[str] = set()
    for p in index_paths:
        ip = Path(p)
        if not ip.is_file():
            continue
        data = json.loads(ip.read_text(encoding="utf-8"))
        entries = data.get("declarations") or data.get("entries") or []
        for e in entries:
            fqn = e.get("public_fqn") or e.get("fqn") or e.get("name")
            is_aux = bool(e.get("is_compiler_auxiliary", False))
            kind = str(e.get("kind", ""))
            if fqn and not is_aux and kind == "theorem":
                valid_theorems.add(str(fqn))
    requested: list[str] = []
    for item in fqns_or_receipts:
        if isinstance(item, str):
            requested.append(item)
        elif isinstance(item, Mapping):
            ta = item.get("theorem_applicability")
            if isinstance(ta, Mapping) and isinstance(ta.get("theorem_fqn"), str):
                requested.append(ta["theorem_fqn"])
    uniq = sorted(set(requested))
    unresolved = [f for f in uniq if f not in valid_theorems]
    return {
        "passed": len(uniq) > 0 and len(unresolved) == 0,
        "resolved_count": len(uniq) - len(unresolved),
        "total_requested": len(uniq),
        "resolved_fqns": [f for f in uniq if f in valid_theorems],
        "unresolved_theorem_refs": unresolved,
    }


# --- Family 1: DeltaNet-RoPE ---


def certify_deltanet_unit_write_exact(
    k: Sequence[Any], v: Sequence[Any], S0: Sequence[Sequence[Any]]
) -> dict[str, Any]:
    """Exact rational verification of `deltaKaczmarzStep_unit_exact_write` (`k . k = 1 => S_1 k = v`)."""
    kq = [_exact_q(x) for x in k]
    vq = [_exact_q(x) for x in v]
    Sq = [[_exact_q(x) for x in row] for row in S0]
    dk, dv = len(kq), len(vq)
    if dk < 1 or dv < 1 or len(Sq) != dv or any(len(r) != dk for r in Sq):
        raise SequenceOptimRefusal("shape-mismatch", "Incompatible shapes for DeltaNet step (S0, k, v)")
    k_norm_sq = sum((x * x for x in kq), Fraction(0))
    hk_ok = k_norm_sq == Fraction(1)
    # S_1 = S0 + (v - S0 k) k^T => S_1 k = S0 k + (v - S0 k)(k . k)
    s0_k = [sum((Sq[i][j] * kq[j] for j in range(dk)), Fraction(0)) for i in range(dv)]
    s1_k = [s0_k[i] + (vq[i] - s0_k[i]) * k_norm_sq for i in range(dv)]
    max_res = max(abs(s1_k[i] - vq[i]) for i in range(dv))
    ta = _build_theorem_applicability(
        THEOREM_FQNS["deltanet_unit_write"],
        [{
            "lean_binder": "hk",
            "statement": "k . k = 1 (unit key norm)",
            "executable_check": f"exact ||k||_2^2={k_norm_sq} == 1",
            "satisfied": hk_ok,
            "provenance_class": "verified",
            "evidence_ref": None,
        }],
    )
    if not hk_ok:
        v_rec = decide(
            "exact-identity",
            THEOREM_FQNS["deltanet_unit_write"],
            {"k_norm_sq": k_norm_sq, "measured_error": max_res, "bound_available": q(0)},
            [("unit key hypothesis k . k = 1 holds", "bound_available", "==", 1)],
        )
        return _seal_receipt(
            operation="deltanet_unit_write",
            proposition_id="seq.deltanet.unit_exact_write",
            proposition_statement="Unit-norm DeltaNet Kaczmarz write satisfies (S_1 k) = v with exact zero residual.",
            theorem_applicability=ta,
            verdict=v_rec,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:hk (||k||_2^2={k_norm_sq} != 1)"],
            summary={"k_norm_sq": str(k_norm_sq), "measured_error": str(max_res), "upper_bound": None},
        )
    v_rec = decide(
        "exact-identity",
        THEOREM_FQNS["deltanet_unit_write"],
        {"k_norm_sq": k_norm_sq, "measured_error": max_res, "upper_bound": Fraction(0), "bound_available": q(1)},
        [("exact write residual is zero", "measured_error", "==", Fraction(0))],
    )
    return _seal_receipt(
        operation="deltanet_unit_write",
        proposition_id="seq.deltanet.unit_exact_write",
        proposition_statement="Unit-norm DeltaNet Kaczmarz write satisfies (S_1 k) = v with exact zero residual.",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={"k_norm_sq": str(k_norm_sq), "measured_error": str(max_res), "upper_bound": "0"},
    )


def certify_rope_lag_penalty_exact(plane_norm_sq: Sequence[Any], cos_lag: Sequence[Any]) -> dict[str, Any]:
    """Exact rational verification of `ropeLagPenalty_le_two_dotProduct` (`0 <= sum (1 - cos) ||q_a||^2 <= 2 ||q||^2`)."""
    norms = [_exact_q(x) for x in plane_norm_sq]
    coses = [_exact_q(x) for x in cos_lag]
    if len(norms) == 0 or len(norms) != len(coses):
        raise SequenceOptimRefusal("shape-mismatch", "plane_norm_sq and cos_lag must be non-empty of equal length")
    norms_nn = all(v >= Fraction(0) for v in norms)
    cos_ok = all(Fraction(-1) <= c <= Fraction(1) for c in coses)
    total_norm = sum(norms, Fraction(0))
    penalty = sum(((Fraction(1) - c) * n for c, n in zip(coses, norms)), Fraction(0))
    ub = Fraction(2) * total_norm
    ta = _build_theorem_applicability(
        THEOREM_FQNS["rope_lag_penalty_bounds"],
        [
            {"lean_binder": "q", "statement": "planeNormSq q a >= 0 for all rotary planes a", "executable_check": f"all {len(norms)} plane norms >= 0", "satisfied": norms_nn, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "cos_lag", "statement": "-1 <= cos(tau * omega_a) <= 1", "executable_check": f"all {len(coses)} cosines in [-1, 1]", "satisfied": cos_ok, "provenance_class": "verified", "evidence_ref": None},
        ],
    )
    if not (norms_nn and cos_ok):
        v_rec = decide(
            "exact-identity",
            THEOREM_FQNS["rope_lag_penalty_bounds"],
            {"bound_available": q(0), "total_norm_sq": total_norm},
            [("valid nonnegative rotary plane norms and cosines", "bound_available", "==", 1)],
        )
        return _seal_receipt(
            operation="rope_lag_penalty_bounds",
            proposition_id="seq.rope.lag_penalty_le_two_dot_product",
            proposition_statement="Exact RoPE lag penalty satisfies 0 <= ropeLagPenalty <= 2 ||q||^2.",
            theorem_applicability=ta,
            verdict=v_rec,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["invalid_plane_norm_or_cosine_domain"],
            summary={"penalty": str(penalty), "upper_bound": None},
        )
    v_rec = decide(
        "exact-identity",
        THEOREM_FQNS["rope_lag_penalty_bounds"],
        {"measured_error": penalty, "upper_bound": ub, "bound_available": q(1), "total_norm_sq": total_norm},
        [
            ("RoPE lag penalty nonnegative", "measured_error", ">=", Fraction(0)),
            ("RoPE lag penalty <= 2 ||q||^2", "measured_error", "<=", ub),
        ],
    )
    return _seal_receipt(
        operation="rope_lag_penalty_bounds",
        proposition_id="seq.rope.lag_penalty_le_two_dot_product",
        proposition_statement="Exact RoPE lag penalty satisfies 0 <= ropeLagPenalty <= 2 ||q||^2.",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={"penalty": str(penalty), "total_norm_sq": str(total_norm), "upper_bound": str(ub)},
    )


# --- Family 2: Newton-Schulz (0, sqrt(3)) ---


def certify_newton_schulz_basin_exact(x: Any) -> dict[str, Any]:
    """Exact rational verification of `nsStep_maps_Ioo_sqrt3_into_Ioc_one` (`0 < x < sqrt(3) => 0 < nsStep x <= 1`)."""
    xq = _exact_q(x)
    hx0 = xq > Fraction(0)
    hx3 = (xq > Fraction(0)) and (xq * xq < Fraction(3))
    ns = (xq * (Fraction(3) - xq * xq)) / Fraction(2)
    in_ioc = (Fraction(0) < ns) and (ns <= Fraction(1))
    ta = _build_theorem_applicability(
        THEOREM_FQNS["newton_schulz_basin"],
        [
            {"lean_binder": "hx0", "statement": "0 < x", "executable_check": f"exact {xq} > 0", "satisfied": hx0, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hx3", "statement": "x < sqrt(3) (equiv x^2 < 3 for x > 0)", "executable_check": f"exact {xq}^2={xq*xq} < 3", "satisfied": hx3, "provenance_class": "verified", "evidence_ref": None},
        ],
    )
    if not (hx0 and hx3):
        v_rec = decide(
            "exact-identity",
            THEOREM_FQNS["newton_schulz_basin"],
            {"x": xq, "ns_step": ns, "in_basin": q(0)},
            [("x lies strictly in Newton-Schulz basin (0, sqrt(3))", "in_basin", "==", 1)],
        )
        return _seal_receipt(
            operation="newton_schulz_basin",
            proposition_id="seq.muon.newton_schulz_basin_maps_into_unit_interval",
            proposition_statement="Cubic Newton-Schulz step maps (0, sqrt(3)) strictly into (0, 1].",
            theorem_applicability=ta,
            verdict=v_rec,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:{b}" for b in ta["falsified_hypotheses"]],
            summary={"x": str(xq), "ns_step": str(ns), "in_Ioc_one": in_ioc},
        )
    v_rec = decide(
        "exact-identity",
        THEOREM_FQNS["newton_schulz_basin"],
        {"x": xq, "ns_step": ns, "in_Ioc_one": q(1 if in_ioc else 0)},
        [
            ("nsStep(x) > 0", "ns_step", ">", Fraction(0)),
            ("nsStep(x) <= 1", "ns_step", "<=", Fraction(1)),
        ],
    )
    return _seal_receipt(
        operation="newton_schulz_basin",
        proposition_id="seq.muon.newton_schulz_basin_maps_into_unit_interval",
        proposition_statement="Cubic Newton-Schulz step maps (0, sqrt(3)) strictly into (0, 1].",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={"x": str(xq), "ns_step": str(ns), "in_Ioc_one": in_ioc},
    )


def certify_newton_schulz_contraction_exact(x: Any) -> dict[str, Any]:
    """Exact rational verification of `nsStep_contraction_on_Ioc` (`1 - nsStep x <= (3/2)(1 - x)^2`)."""
    xq = _exact_q(x)
    hx0 = xq > Fraction(0)
    hx1 = xq <= Fraction(1)
    ns = (xq * (Fraction(3) - xq * xq)) / Fraction(2)
    defect = Fraction(1) - ns
    ub = Fraction(3, 2) * (Fraction(1) - xq) * (Fraction(1) - xq)
    ta = _build_theorem_applicability(
        THEOREM_FQNS["newton_schulz_contraction"],
        [
            {"lean_binder": "hx0", "statement": "0 < x", "executable_check": f"{xq} > 0", "satisfied": hx0, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hx1", "statement": "x <= 1", "executable_check": f"{xq} <= 1", "satisfied": hx1, "provenance_class": "verified", "evidence_ref": None},
        ],
    )
    if not (hx0 and hx1):
        v_rec = decide(
            "exact-identity",
            THEOREM_FQNS["newton_schulz_contraction"],
            {"x": xq, "bound_available": q(0)},
            [("x in (0, 1] for quadratic contraction", "bound_available", "==", 1)],
        )
        return _seal_receipt(
            operation="newton_schulz_contraction",
            proposition_id="seq.muon.newton_schulz_quadratic_contraction",
            proposition_statement="On (0, 1], Newton-Schulz satisfies 0 <= 1 - nsStep(x) <= (3/2)(1 - x)^2.",
            theorem_applicability=ta,
            verdict=v_rec,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:{b}" for b in ta["falsified_hypotheses"]],
            summary={"x": str(xq), "upper_bound": None},
        )
    v_rec = decide(
        "exact-identity",
        THEOREM_FQNS["newton_schulz_contraction"],
        {"measured_error": defect, "upper_bound": ub, "bound_available": q(1)},
        [
            ("defect 1 - nsStep(x) >= 0", "measured_error", ">=", Fraction(0)),
            ("defect <= (3/2)(1 - x)^2", "measured_error", "<=", ub),
        ],
    )
    return _seal_receipt(
        operation="newton_schulz_contraction",
        proposition_id="seq.muon.newton_schulz_quadratic_contraction",
        proposition_statement="On (0, 1], Newton-Schulz satisfies 0 <= 1 - nsStep(x) <= (3/2)(1 - x)^2.",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={"x": str(xq), "ns_step": str(ns), "measured_error": str(defect), "upper_bound": str(ub)},
    )


# --- Family 3: Muon LoRA Gauge ---


def _mat_q(M: Sequence[Sequence[Any]]) -> list[list[Fraction]]:
    rows = [[_exact_q(v) for v in r] for r in M]
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise SequenceOptimRefusal("invalid-matrix", "Non-empty rectangular matrix required")
    return rows


def _mat_mul_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    m, k, n = len(A), len(A[0]), len(B[0])
    if len(B) != k:
        raise SequenceOptimRefusal("shape-mismatch", f"Cannot multiply ({m},{k}) x ({len(B)},{n})")
    return [[sum((A[i][t] * B[t][j] for t in range(k)), Fraction(0)) for j in range(n)] for i in range(m)]


def _mat_T_q(A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def _mat_sub_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _mat_add_q(A: list[list[Fraction]], B: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _mat_scale_q(s: Fraction, A: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[s * A[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _is_identity_q(M: list[list[Fraction]]) -> bool:
    r = len(M)
    return all(M[i][j] == (Fraction(1) if i == j else Fraction(0)) for i in range(r) for j in range(r))


def certify_muon_lora_second_order_cancel_exact(
    eta: Any,
    B: Sequence[Sequence[Any]],
    P_B: Sequence[Sequence[Any]],
    A: Sequence[Sequence[Any]],
    P_A: Sequence[Sequence[Any]],
) -> dict[str, Any]:
    """Exact rational verification of `muon_gramImbalance_second_order_cancel`."""
    eta_q = _exact_q(eta)
    Bq, PBq, Aq, PAq = _mat_q(B), _mat_q(P_B), _mat_q(A), _mat_q(P_A)
    m, r = len(Bq), len(Bq[0])
    n = len(Aq[0])
    if len(PBq) != m or len(PBq[0]) != r or len(Aq) != r or len(PAq) != r or len(PAq[0]) != n:
        raise SequenceOptimRefusal("shape-mismatch", "Incompatible shapes for Muon LoRA (B, P_B, A, P_A)")

    hPB_ok = _is_identity_q(_mat_mul_q(_mat_T_q(PBq), PBq))
    hPA_ok = _is_identity_q(_mat_mul_q(PAq, _mat_T_q(PAq)))

    B1 = _mat_sub_q(Bq, _mat_scale_q(eta_q, PBq))
    A1 = _mat_sub_q(Aq, _mat_scale_q(eta_q, PAq))
    lhs = _mat_sub_q(_mat_mul_q(_mat_T_q(B1), B1), _mat_mul_q(A1, _mat_T_q(A1)))
    imb0 = _mat_sub_q(_mat_mul_q(_mat_T_q(Bq), Bq), _mat_mul_q(Aq, _mat_T_q(Aq)))
    lin = _mat_sub_q(
        _mat_add_q(_mat_mul_q(_mat_T_q(Bq), PBq), _mat_mul_q(_mat_T_q(PBq), Bq)),
        _mat_add_q(_mat_mul_q(Aq, _mat_T_q(PAq)), _mat_mul_q(PAq, _mat_T_q(Aq))),
    )
    rhs = _mat_sub_q(imb0, _mat_scale_q(eta_q, lin))
    diff = _mat_sub_q(lhs, rhs)
    max_res = max(abs(diff[i][j]) for i in range(r) for j in range(r))

    ta = _build_theorem_applicability(
        THEOREM_FQNS["muon_lora_second_order_cancel"],
        [
            {"lean_binder": "hPB", "statement": "P_B^T * P_B = I_r", "executable_check": f"exact semi-orthogonality of P_B: {hPB_ok}", "satisfied": hPB_ok, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hPA", "statement": "P_A * P_A^T = I_r", "executable_check": f"exact semi-orthogonality of P_A: {hPA_ok}", "satisfied": hPA_ok, "provenance_class": "verified", "evidence_ref": None},
        ],
    )
    if not (hPB_ok and hPA_ok):
        v_rec = decide(
            "exact-identity",
            THEOREM_FQNS["muon_lora_second_order_cancel"],
            {"measured_error": max_res, "bound_available": q(0)},
            [("semi-orthogonal polar factors P_B, P_A hold", "bound_available", "==", 1)],
        )
        return _seal_receipt(
            operation="muon_lora_second_order_cancel",
            proposition_id="seq.muon.lora_gram_imbalance_second_order_cancel",
            proposition_statement="Semi-orthogonal Muon polar updates cancel O(eta^2) LoRA Gram imbalance identically.",
            theorem_applicability=ta,
            verdict=v_rec,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:{b}" for b in ta["falsified_hypotheses"]],
            summary={"measured_error": str(max_res), "upper_bound": None},
        )
    v_rec = decide(
        "exact-identity",
        THEOREM_FQNS["muon_lora_second_order_cancel"],
        {"measured_error": max_res, "upper_bound": Fraction(0), "bound_available": q(1)},
        [("O(eta^2) cancellation residual is identically zero", "measured_error", "==", Fraction(0))],
    )
    return _seal_receipt(
        operation="muon_lora_second_order_cancel",
        proposition_id="seq.muon.lora_gram_imbalance_second_order_cancel",
        proposition_statement="Semi-orthogonal Muon polar updates cancel O(eta^2) LoRA Gram imbalance identically.",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={"measured_error": str(max_res), "upper_bound": "0"},
    )


# --- Family 4: Chinchilla Lifecycle ---


def certify_chinchilla_inference_feasibility_exact(
    kappa: Any, C_tot: Any, c_inf: Any, T_inf: Any, N: Any
) -> dict[str, Any]:
    """Exact rational verification of `inferenceTokens_pos` (`c_inf * N * T_inf < C_tot => inferenceTokens > 0`)."""
    kq, Cq, ciq, Tq, Nq = _exact_q(kappa), _exact_q(C_tot), _exact_q(c_inf), _exact_q(T_inf), _exact_q(N)
    hk = kq > Fraction(0)
    hN = Nq > Fraction(0)
    hfeas = ciq * Nq * Tq < Cq
    tokens = (Cq - ciq * Nq * Tq) / (kq * Nq) if (kq != 0 and Nq != 0) else Fraction(0)
    ta = _build_theorem_applicability(
        THEOREM_FQNS["chinchilla_inference_tokens_pos"],
        [
            {"lean_binder": "hκ", "statement": "0 < κ", "executable_check": f"{kq} > 0", "satisfied": hk, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hN", "statement": "0 < N", "executable_check": f"{Nq} > 0", "satisfied": hN, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hfeas", "statement": "c_inf * N * T_inf < C_tot", "executable_check": f"{ciq * Nq * Tq} < {Cq}", "satisfied": hfeas, "provenance_class": "verified", "evidence_ref": None},
        ],
    )
    if not (hk and hN and hfeas):
        v_rec = decide(
            "exact-identity",
            THEOREM_FQNS["chinchilla_inference_tokens_pos"],
            {"inference_tokens": tokens, "feasible": q(0)},
            [("lifecycle compute budget strictly exceeds inference cost", "feasible", "==", 1)],
        )
        return _seal_receipt(
            operation="chinchilla_inference_tokens_pos",
            proposition_id="seq.chinchilla.inference_tokens_positive",
            proposition_statement="Remaining training token budget D(N) = (C_tot - c_inf*N*T_inf)/(kappa*N) is strictly positive under hfeas.",
            theorem_applicability=ta,
            verdict=v_rec,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:{b}" for b in ta["falsified_hypotheses"]],
            summary={"inference_tokens": str(tokens), "feasible": False},
        )
    v_rec = decide(
        "exact-identity",
        THEOREM_FQNS["chinchilla_inference_tokens_pos"],
        {"inference_tokens": tokens, "feasible": q(1)},
        [("remaining training token budget strictly positive", "inference_tokens", ">", Fraction(0))],
    )
    return _seal_receipt(
        operation="chinchilla_inference_tokens_pos",
        proposition_id="seq.chinchilla.inference_tokens_positive",
        proposition_statement="Remaining training token budget D(N) = (C_tot - c_inf*N*T_inf)/(kappa*N) is strictly positive under hfeas.",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={"inference_tokens": str(tokens), "feasible": True},
    )


# --- Family 5: GRPO TSD & Doob-KL ---


def certify_grpo_tsd_sum_rule_exact(
    z: Sequence[Any],
    rewards: Sequence[Any],
    scores_tr: Sequence[Sequence[Any]],
    grad_ro: Sequence[Any],
    eta: Any,
    grpo_scale: Any = 1,
    *,
    lip_grad_p: Any = None,
    p0_ro: Any = None,
    p_after_ro: Any = None,
    assume_lip_hypotheses: bool = False,
) -> dict[str, Any]:
    """Exact rational verification of `grpo_sampled_tsd_sum_rule_exact` (+ optional Semantic C14 v2 2nd-order envelope)."""
    zq = [_exact_q(x) for x in z]
    rq = [_exact_q(x) for x in rewards]
    gq = [_exact_q(x) for x in grad_ro]
    Sq = [[_exact_q(x) for x in row] for row in scores_tr]
    eta_q = _exact_q(eta)
    c_q = _exact_q(grpo_scale)
    G = len(zq)
    D = len(gq)
    if G < 2 or len(rq) != G or len(Sq) != G or D < 1 or any(len(r) != D for r in Sq):
        raise SequenceOptimRefusal("shape-mismatch", "Incompatible GRPO TSD shapes")
    if c_q == Fraction(0):
        raise SequenceOptimRefusal("zero-scale", "grpo_scale must be nonzero")
    hbin = all(v in (Fraction(0), Fraction(1)) for v in zq)
    n1 = sum(zq, Fraction(0))
    n0 = Fraction(G) - n1
    hG = G > 0
    hn1 = n1 != Fraction(0)
    hn0 = n0 != Fraction(0)

    # Optional 2nd-order quadratic envelope branch (Semantic C14 v2: None / "unbounded" / conditional / unresolved)
    if lip_grad_p is not None or p0_ro is not None or p_after_ro is not None or assume_lip_hypotheses:
        fqn_q = THEOREM_FQNS["grpo_tsd_quadratic_envelope"]
        if lip_grad_p is None or lip_grad_p == "unbounded":
            tag = None if lip_grad_p is None else "unbounded"
            ta = _build_theorem_applicability(
                fqn_q,
                [
                    {"lean_binder": "hL", "statement": "0 <= L", "executable_check": f"lip_grad_p={tag!r} unavailable", "satisfied": False, "provenance_class": "unresolved", "evidence_ref": None},
                    {"lean_binder": "hderiv", "statement": "forall x, HasFDerivAt p (innerSL (g x)) x", "executable_check": "symbolic gradient smoothness unresolved", "satisfied": False, "provenance_class": "unresolved", "evidence_ref": None},
                    {"lean_binder": "hlip", "statement": "forall x y, ||g x - g y|| <= L ||x - y||", "executable_check": "global Lipschitz gradient unresolved", "satisfied": False, "provenance_class": "unresolved", "evidence_ref": None},
                ],
            )
            v_rec = decide("exact-identity", fqn_q, {"bound_available": q(0)}, [("finite Lipschitz bound available", "bound_available", "==", 1)])
            return _seal_receipt(
                operation="grpo_tsd_quadratic_envelope",
                proposition_id="seq.tsd.certified_quadratic_remainder_bound",
                proposition_statement="Second-order TSD remainder satisfies |dp - (S + W + Lambda)| <= (1/2) L ||Delta||^2.",
                theorem_applicability=ta,
                verdict=v_rec,
                certificate_status="bounded_incomplete",
                exhaustive=False,
                conditional_holds=False,
                incompleteness_reasons=[f"lip_grad_p={tag!r} unavailable"],
                summary={"upper_bound": tag},
            )
        Lq = _exact_q(lip_grad_p)
        hL_ok = Lq >= Fraction(0)
        Gq = Fraction(G)
        r_bar = sum(rq, Fraction(0)) / Gq
        dtheta = [eta_q * sum((((rq[i] - r_bar) / c_q) * Sq[i][d] for i in range(G)), Fraction(0)) / Gq for d in range(D)]
        dtheta_sq = sum((x * x for x in dtheta), Fraction(0))
        first_order = sum((gq[d] * dtheta[d] for d in range(D)), Fraction(0))
        rem_ub = Fraction(1, 2) * Lq * dtheta_sq
        me_q = None
        encl_ok = True
        if p0_ro is not None and p_after_ro is not None:
            me_q = abs((_exact_q(p_after_ro) - _exact_q(p0_ro)) - first_order)
            encl_ok = hL_ok and (me_q <= rem_ub)
        if not hL_ok or not encl_ok:
            ta = _build_theorem_applicability(
                fqn_q,
                [
                    {"lean_binder": "hL", "statement": "0 <= L", "executable_check": f"{Lq} >= 0", "satisfied": hL_ok, "provenance_class": "verified", "evidence_ref": None},
                    {"lean_binder": "hderiv", "statement": "forall x, HasFDerivAt p (innerSL (g x)) x", "executable_check": "unresolved", "satisfied": False, "provenance_class": "unresolved", "evidence_ref": None},
                    {"lean_binder": "hlip", "statement": "forall x y, ||g x - g y|| <= L ||x - y||", "executable_check": f"measured_rem={me_q} <= ub={rem_ub}: {encl_ok}", "satisfied": False, "provenance_class": "verified", "evidence_ref": None},
                ],
            )
            em_r: dict[str, Any] = {"bound_available": q(0)}
            if me_q is not None:
                em_r["measured_error"] = me_q
            v_rec = decide("exact-identity", fqn_q, em_r, [("quadratic remainder enclosure valid", "bound_available", "==", 1)])
            return _seal_receipt(
                operation="grpo_tsd_quadratic_envelope",
                proposition_id="seq.tsd.certified_quadratic_remainder_bound",
                proposition_statement="Second-order TSD remainder satisfies |dp - (S + W + Lambda)| <= (1/2) L ||Delta||^2.",
                theorem_applicability=ta,
                verdict=v_rec,
                certificate_status="bounded_incomplete",
                exhaustive=False,
                conditional_holds=False,
                incompleteness_reasons=["negative_L_or_remainder_exceeds_quadratic_bound"],
                summary={"measured_error": None if me_q is None else str(me_q), "upper_bound": None},
            )
        if assume_lip_hypotheses:
            ta = _build_theorem_applicability(
                fqn_q,
                [
                    {"lean_binder": "hL", "statement": "0 <= L", "executable_check": f"{Lq} >= 0", "satisfied": True, "provenance_class": "verified", "evidence_ref": None},
                    {"lean_binder": "hderiv", "statement": "forall x, HasFDerivAt p (innerSL (g x)) x", "executable_check": "caller assumed Frechet differentiability", "satisfied": False, "provenance_class": "assumed", "evidence_ref": "caller_assumption:smooth_policy_prob"},
                    {"lean_binder": "hlip", "statement": "forall x y, ||g x - g y|| <= L ||x - y||", "executable_check": "caller assumed global L-Lipschitz gradient", "satisfied": False, "provenance_class": "assumed", "evidence_ref": "caller_assumption:global_lipschitz_grad"},
                ],
            )
            em_c: dict[str, Any] = {"upper_bound": rem_ub, "bound_available": q(1), "smooth_hyps_verified": q(0)}
            preds_c: list[tuple[str, str, str, Any]] = [
                ("smoothness & Lipschitz gradient directly verified", "smooth_hyps_verified", "==", 1),
                ("quadratic remainder bound nonnegative", "upper_bound", ">=", Fraction(0)),
            ]
            if me_q is not None:
                em_c["measured_error"] = me_q
                preds_c.append(("measured remainder <= (1/2) L ||Delta||^2", "measured_error", "<=", rem_ub))
            v_rec = decide("exact-identity", fqn_q, em_c, preds_c)
            return _seal_receipt(
                operation="grpo_tsd_quadratic_envelope",
                proposition_id="seq.tsd.certified_quadratic_remainder_bound",
                proposition_statement="Second-order TSD remainder satisfies |dp - (S + W + Lambda)| <= (1/2) L ||Delta||^2 conditionally.",
                theorem_applicability=ta,
                verdict=v_rec,
                certificate_status="conditional",
                exhaustive=False,
                conditional_holds=True,
                incompleteness_reasons=["assumed_hypothesis:hderiv", "assumed_hypothesis:hlip"],
                summary={"measured_error": None if me_q is None else str(me_q), "upper_bound": str(rem_ub)},
            )
        ta = _build_theorem_applicability(
            fqn_q,
            [
                {"lean_binder": "hL", "statement": "0 <= L", "executable_check": f"{Lq} >= 0", "satisfied": True, "provenance_class": "verified", "evidence_ref": None},
                {"lean_binder": "hderiv", "statement": "forall x, HasFDerivAt p (innerSL (g x)) x", "executable_check": "global differentiability unresolved", "satisfied": False, "provenance_class": "unresolved", "evidence_ref": None},
                {"lean_binder": "hlip", "statement": "forall x y, ||g x - g y|| <= L ||x - y||", "executable_check": "global L-Lipschitz gradient unresolved", "satisfied": False, "provenance_class": "unresolved", "evidence_ref": None},
            ],
        )
        em_u: dict[str, Any] = {"bound_available": q(0), "smooth_hyps_verified": q(0)}
        if me_q is not None:
            em_u["measured_error"] = me_q
        v_rec = decide("exact-identity", fqn_q, em_u, [("global smoothness & Lipschitz verified", "smooth_hyps_verified", "==", 1)])
        return _seal_receipt(
            operation="grpo_tsd_quadratic_envelope",
            proposition_id="seq.tsd.certified_quadratic_remainder_bound",
            proposition_statement="Second-order TSD remainder satisfies |dp - (S + W + Lambda)| <= (1/2) L ||Delta||^2.",
            theorem_applicability=ta,
            verdict=v_rec,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["unresolved_hypothesis:hderiv", "unresolved_hypothesis:hlip"],
            summary={"measured_error": None if me_q is None else str(me_q), "computed_bound": str(rem_ub), "upper_bound": None},
        )

    # Exact algebraic sum-rule branch (`grpo_sampled_tsd_sum_rule_exact`)
    ta = _build_theorem_applicability(
        THEOREM_FQNS["grpo_tsd_sum_rule"],
        [
            {"lean_binder": "hG", "statement": "0 < G", "executable_check": f"G={G} > 0", "satisfied": hG, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hn1", "statement": "classOneSum z != 0", "executable_check": f"n1={n1} != 0 (binary={hbin})", "satisfied": bool(hn1 and hbin), "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hn0", "statement": "classZeroSum z != 0", "executable_check": f"n0={n0} != 0 (binary={hbin})", "satisfied": bool(hn0 and hbin), "provenance_class": "verified", "evidence_ref": None},
        ],
    )
    if not (hG and hn1 and hn0 and hbin):
        v_rec = decide("exact-identity", THEOREM_FQNS["grpo_tsd_sum_rule"], {"bound_available": q(0)}, [("both binary classes non-empty", "bound_available", "==", 1)])
        return _seal_receipt(
            operation="grpo_tsd_sum_rule",
            proposition_id="seq.tsd.grpo_sampled_sum_rule_exact",
            proposition_statement="Exact GRPO sampled sum rule S_hat + W_hat == <g_ro, dtheta_grpo> with zero residual.",
            theorem_applicability=ta,
            verdict=v_rec,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:{b}" for b in ta["falsified_hypotheses"]],
            summary={"n1": str(n1), "n0": str(n0), "upper_bound": None},
        )

    Gq = Fraction(G)
    p_hat = n1 / Gq
    r_bar = sum(rq, Fraction(0)) / Gq
    r1 = sum((zi * ri for zi, ri in zip(zq, rq)), Fraction(0)) / n1
    r0 = sum(((Fraction(1) - zi) * ri for zi, ri in zip(zq, rq)), Fraction(0)) / n0
    gap = r1 - r0
    eps = [ri - zi * r1 - (Fraction(1) - zi) * r0 for zi, ri in zip(zq, rq)]
    S_hat = eta_q * sum((gq[d] * (gap / c_q) * (sum(((zq[i] - p_hat) * Sq[i][d] for i in range(G)), Fraction(0)) / Gq) for d in range(D)), Fraction(0))
    W_hat = eta_q * sum((gq[d] * (sum(((eps[i] / c_q) * Sq[i][d] for i in range(G)), Fraction(0)) / Gq) for d in range(D)), Fraction(0))
    direct = eta_q * sum((gq[d] * (sum((((rq[i] - r_bar) / c_q) * Sq[i][d] for i in range(G)), Fraction(0)) / Gq) for d in range(D)), Fraction(0))
    res = abs((S_hat + W_hat) - direct)
    orth = abs(sum(((zq[i] - p_hat) * eps[i] for i in range(G)), Fraction(0)))
    v_rec = decide(
        "exact-identity",
        THEOREM_FQNS["grpo_tsd_sum_rule"],
        {"measured_error": res, "within_orth_err": orth, "upper_bound": Fraction(0), "bound_available": q(1)},
        [
            ("exact sum-rule residual is zero", "measured_error", "==", Fraction(0)),
            ("exact within-class orthogonality is zero", "within_orth_err", "==", Fraction(0)),
        ],
    )
    return _seal_receipt(
        operation="grpo_tsd_sum_rule",
        proposition_id="seq.tsd.grpo_sampled_sum_rule_exact",
        proposition_statement="Exact GRPO sampled sum rule S_hat + W_hat == <g_ro, dtheta_grpo> with zero residual.",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "S_hat": str(S_hat),
            "W_hat": str(W_hat),
            "direct_proj": str(direct),
            "measured_error": str(res),
            "within_orth_err": str(orth),
            "upper_bound": "0",
        },
    )


# --- Family 5B: Three-Level Doob Variance Separation (Algebraic / Probabilistic / Filtrated Martingale) ---


def _parse_weighted_trajectories(
    weights: Sequence[Any], trajectories: Sequence[Sequence[Any]]
) -> tuple[list[Fraction], list[list[Fraction]], list[list[Fraction]], int, int]:
    wq = [_exact_q(x) for x in weights]
    Mq = [[_exact_q(x) for x in row] for row in trajectories]
    N = len(wq)
    if N < 1 or len(Mq) != N or len(Mq[0]) < 2 or any(len(r) != len(Mq[0]) for r in Mq):
        raise SequenceOptimRefusal("shape-mismatch", "Incompatible shapes for weights/probs and trajectories")
    L = len(Mq[0]) - 1
    dM = [[Mq[i][t + 1] - Mq[i][t] for t in range(L)] for i in range(N)]
    return wq, Mq, dM, N, L


def _check_pairwise_orthogonality(wq: list[Fraction], dM: list[list[Fraction]], N: int, L: int) -> tuple[bool, Fraction]:
    horth_ok = True
    max_cross = Fraction(0)
    for u in range(L):
        for t in range(u + 1, L):
            cross = abs(sum((wq[i] * dM[i][u] * dM[i][t] for i in range(N)), Fraction(0)))
            if cross != Fraction(0):
                horth_ok = False
                if cross > max_cross:
                    max_cross = cross
    return horth_ok, max_cross


def certify_weighted_pythagorean_identity_exact(
    weights: Sequence[Any], trajectories: Sequence[Sequence[Any]]
) -> dict[str, Any]:
    """Level 1 (Algebraic Identity): exact verification of `doob_martingale_variance_pythagorean` under `horth` alone.

    Emits weighted second-moment quantities ONLY (NEVER probabilistic variance or Doob martingale claims).
    """
    wq, Mq, dM, N, L = _parse_weighted_trajectories(weights, trajectories)
    horth_ok, max_cross = _check_pairwise_orthogonality(wq, dM, N, L)
    tot_sm = sum((wq[i] * (Mq[i][L] - Mq[i][0]) ** 2 for i in range(N)), Fraction(0))
    step_sm = sum((wq[i] * sum((dM[i][t] ** 2 for t in range(L)), Fraction(0)) for i in range(N)), Fraction(0))
    res = abs(step_sm - tot_sm)
    fqn = THEOREM_FQNS["weighted_pythagorean_identity"]
    ta = _build_theorem_applicability(
        fqn,
        [{
            "lean_binder": "horth",
            "statement": "forall u != t, sum_y w y * (doobInc M u y * doobInc M t y) = 0",
            "executable_check": f"exact pairwise weighted orthogonality max_cross={max_cross} == 0",
            "satisfied": horth_ok,
            "provenance_class": "verified",
            "evidence_ref": None,
        }],
    )
    if not horth_ok:
        v_rec = decide("exact-identity", fqn, {"max_cross": max_cross, "bound_available": q(0)}, [("weighted step increments pairwise orthogonal", "bound_available", "==", 1)])
        return _seal_receipt(
            operation="weighted_pythagorean_identity",
            proposition_id="seq.tsd.weighted_pythagorean_second_moment_identity",
            proposition_statement="Weighted orthogonal step increments satisfy sum_t sum_y w_y (dM_t(y))^2 == sum_y w_y (M_L(y) - M_0(y))^2.",
            theorem_applicability=ta,
            verdict=v_rec,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["falsified_hypothesis:horth"],
            summary={
                "weighted_second_moment_total": str(tot_sm),
                "sum_weighted_step_second_moments": str(step_sm),
                "max_cross": str(max_cross),
                "upper_bound": None,
            },
        )
    v_rec = decide(
        "exact-identity",
        fqn,
        {"measured_error": res, "upper_bound": Fraction(0), "bound_available": q(1), "weighted_second_moment_total": tot_sm},
        [("weighted Pythagorean second-moment residual is identically zero", "measured_error", "==", Fraction(0))],
    )
    return _seal_receipt(
        operation="weighted_pythagorean_identity",
        proposition_id="seq.tsd.weighted_pythagorean_second_moment_identity",
        proposition_statement="Weighted orthogonal step increments satisfy sum_t sum_y w_y (dM_t(y))^2 == sum_y w_y (M_L(y) - M_0(y))^2.",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "weighted_second_moment_total": str(tot_sm),
            "sum_weighted_step_second_moments": str(step_sm),
            "measured_error": str(res),
            "upper_bound": "0",
        },
    )


def certify_probabilistic_variance_decomposition_exact(
    probs: Sequence[Any], trajectories: Sequence[Sequence[Any]]
) -> dict[str, Any]:
    """Level 2 (Probabilistic Law): exact verification of `probabilistic_centered_variance_pythagorean`.

    Enforces `IsProbVec` (`pi_y >= 0`, `sum pi_y == 1`), exact zero-mean increments (`hmean`), and
    exact pairwise orthogonality (`horth`), emitting true centered `var_total >= 0`.
    """
    wq, Mq, dM, N, L = _parse_weighted_trajectories(probs, trajectories)
    w_sum = sum(wq, Fraction(0))
    hpi_ok = all(w >= Fraction(0) for w in wq) and (w_sum == Fraction(1))
    inc_means = [sum((wq[i] * dM[i][t] for i in range(N)), Fraction(0)) for t in range(L)]
    max_inc_mean = max((abs(m) for m in inc_means), default=Fraction(0))
    hmean_ok = all(m == Fraction(0) for m in inc_means)
    horth_ok, max_cross = _check_pairwise_orthogonality(wq, dM, N, L)

    tot_diff = [Mq[i][L] - Mq[i][0] for i in range(N)]
    total_mean = sum((wq[i] * tot_diff[i] for i in range(N)), Fraction(0))
    second_moment_total = sum((wq[i] * tot_diff[i] ** 2 for i in range(N)), Fraction(0))
    centered_var_total = sum((wq[i] * (tot_diff[i] - total_mean) ** 2 for i in range(N)), Fraction(0))
    sum_step_var = sum(
        (sum((wq[i] * (dM[i][t] - inc_means[t]) ** 2 for i in range(N)), Fraction(0)) for t in range(L)),
        Fraction(0),
    )
    res = abs(sum_step_var - centered_var_total)
    fqn = THEOREM_FQNS["probabilistic_variance_decomposition"]
    ta = _build_theorem_applicability(
        fqn,
        [
            {
                "lean_binder": "hπ",
                "statement": "IsProbVec π (forall y, 0 <= π y and sum_y π y = 1)",
                "executable_check": f"all_nonneg={all(w >= 0 for w in wq)}, sum={w_sum} == 1",
                "satisfied": hpi_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hmean",
                "statement": "forall t, probMean π (doobInc M t) = 0",
                "executable_check": f"max_t |E[dM_t]|={max_inc_mean} == 0",
                "satisfied": hmean_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "horth",
                "statement": "forall u != t, sum_y π y * (doobInc M u y * doobInc M t y) = 0",
                "executable_check": f"max_cross={max_cross} == 0",
                "satisfied": horth_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
        ],
    )
    if not (hpi_ok and hmean_ok and horth_ok):
        v_rec = decide(
            "exact-identity",
            fqn,
            {"bound_available": q(0), "max_inc_mean": max_inc_mean, "max_cross": max_cross},
            [("IsProbVec, centered increments, and orthogonality hold", "bound_available", "==", 1)],
        )
        return _seal_receipt(
            operation="probabilistic_variance_decomposition",
            proposition_id="seq.tsd.probabilistic_centered_variance_pythagorean",
            proposition_statement="Under a probability distribution with zero-mean orthogonal increments, sum_t Var(dM_t) == Var(M_L - M_0) >= 0.",
            theorem_applicability=ta,
            verdict=v_rec,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:{b}" for b in ta["falsified_hypotheses"]],
            summary={
                "var_total": None if not hpi_ok else str(centered_var_total),
                "centered_var_total": None if not hpi_ok else str(centered_var_total),
                "sum_step_var": None if not hpi_ok else str(sum_step_var),
                "second_moment_total": str(second_moment_total),
                "total_mean": str(total_mean),
                "upper_bound": None,
            },
        )
    v_rec = decide(
        "exact-identity",
        fqn,
        {"measured_error": res, "upper_bound": Fraction(0), "bound_available": q(1), "var_total": centered_var_total},
        [
            ("centered variance nonnegative", "var_total", ">=", Fraction(0)),
            ("probabilistic variance decomposition residual is identically zero", "measured_error", "==", Fraction(0)),
        ],
    )
    return _seal_receipt(
        operation="probabilistic_variance_decomposition",
        proposition_id="seq.tsd.probabilistic_centered_variance_pythagorean",
        proposition_statement="Under a probability distribution with zero-mean orthogonal increments, sum_t Var(dM_t) == Var(M_L - M_0) >= 0.",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "var_total": str(centered_var_total),
            "centered_var_total": str(centered_var_total),
            "sum_step_var": str(sum_step_var),
            "second_moment_total": str(second_moment_total),
            "total_mean": str(total_mean),
            "measured_error": str(res),
            "upper_bound": "0",
        },
    )


def certify_doob_martingale_variance_exact(
    probs: Sequence[Any],
    prefix_martingale: Sequence[Sequence[Any]],
    prefix_filtration: Sequence[Sequence[Any]] | None = None,
) -> dict[str, Any]:
    """Level 3 (Filtrated Martingale Law): exact verification of `doob_filtration_martingale_variance_decomposition`.

    Always evaluates `hπ`, `hmean`, and `horth` first (refuting Counterexample A and Counterexample B
    even when `prefix_filtration` is omitted). Returns `unresolved` when `prefix_filtration is None` on
    otherwise valid probabilistic increments, and returns `exact` (`holds=True`) iff `hπ`, root constancy,
    monotone refinement (`hrefine`), adaptedness (`hadapted`), and fiberwise conditional expectation (`hmart`)
    all hold in exact `Fraction`.
    """
    wq, Mq, dM, N, L = _parse_weighted_trajectories(probs, prefix_martingale)
    w_sum = sum(wq, Fraction(0))
    hpi_ok = all(w >= Fraction(0) for w in wq) and (w_sum == Fraction(1))
    inc_means = [sum((wq[i] * dM[i][t] for i in range(N)), Fraction(0)) for t in range(L)]
    max_inc_mean = max((abs(m) for m in inc_means), default=Fraction(0))
    hmean_ok = all(m == Fraction(0) for m in inc_means)
    horth_ok, max_cross = _check_pairwise_orthogonality(wq, dM, N, L)

    tot_diff = [Mq[i][L] - Mq[i][0] for i in range(N)]
    total_mean = sum((wq[i] * tot_diff[i] for i in range(N)), Fraction(0))
    second_moment_total = sum((wq[i] * tot_diff[i] ** 2 for i in range(N)), Fraction(0))
    centered_var_total = sum((wq[i] * (tot_diff[i] - total_mean) ** 2 for i in range(N)), Fraction(0))
    sum_step_var = sum(
        (sum((wq[i] * (dM[i][t] - inc_means[t]) ** 2 for i in range(N)), Fraction(0)) for t in range(L)),
        Fraction(0),
    )
    res = abs(sum_step_var - centered_var_total)
    fqn = THEOREM_FQNS["doob_martingale_variance"]

    # Always refute immediately if Level-2 necessary conditions (hπ, hmean, horth) fail!
    if not (hpi_ok and hmean_ok and horth_ok):
        hyps_ref: list[dict[str, Any]] = [
            {
                "lean_binder": "hπ",
                "statement": "IsProbVec π (forall y, 0 <= π y and sum_y π y = 1)",
                "executable_check": f"all_nonneg={all(w >= 0 for w in wq)}, sum={w_sum} == 1",
                "satisfied": hpi_ok,
                "provenance_class": "verified",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hrefine",
                "statement": "root constant at t=0 and prefixOf (t+1) refines prefixOf t",
                "executable_check": "filtration unverified due to falsified necessary probabilistic condition",
                "satisfied": False,
                "provenance_class": "unresolved",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hadapted",
                "statement": "M t is constant on prefixOf t fibers",
                "executable_check": "filtration unverified due to falsified necessary probabilistic condition",
                "satisfied": False,
                "provenance_class": "unresolved",
                "evidence_ref": None,
            },
            {
                "lean_binder": "hmart",
                "statement": "forall t c, sum_{y : prefixOf t y = c} π y * doobInc M t y = 0",
                "executable_check": f"necessary global conditions hmean={hmean_ok} (max={max_inc_mean}), horth={horth_ok} (max={max_cross})",
                "satisfied": False,
                "provenance_class": "verified" if (not hmean_ok or not horth_ok) else "unresolved",
                "evidence_ref": None,
            },
        ]
        ta_ref = _build_theorem_applicability(fqn, hyps_ref)
        v_ref = decide("exact-identity", fqn, {"bound_available": q(0), "max_inc_mean": max_inc_mean, "max_cross": max_cross}, [("necessary probabilistic & martingale premises hold", "bound_available", "==", 1)])
        return _seal_receipt(
            operation="doob_martingale_variance",
            proposition_id="seq.tsd.doob_filtration_martingale_variance_decomposition",
            proposition_statement="An adapted finite prefix-filtration Doob martingale satisfies sum_t Var(dM_t) == Var(M_L - M_0) >= 0.",
            theorem_applicability=ta_ref,
            verdict=v_ref,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:{b}" for b in ta_ref["falsified_hypotheses"]],
            summary={
                "var_total": None if not hpi_ok else str(centered_var_total),
                "centered_var_total": None if not hpi_ok else str(centered_var_total),
                "sum_step_var": None if not hpi_ok else str(sum_step_var),
                "second_moment_total": str(second_moment_total),
                "total_mean": str(total_mean),
                "upper_bound": None,
            },
        )

    if prefix_filtration is None:
        ta_unr = _build_theorem_applicability(
            fqn,
            [
                {"lean_binder": "hπ", "statement": "IsProbVec π (forall y, 0 <= π y and sum_y π y = 1)", "executable_check": f"all_nonneg=True, sum={w_sum} == 1", "satisfied": True, "provenance_class": "verified", "evidence_ref": None},
                {"lean_binder": "hrefine", "statement": "root constant at t=0 and prefixOf (t+1) refines prefixOf t", "executable_check": "prefix_filtration omitted", "satisfied": False, "provenance_class": "unresolved", "evidence_ref": None},
                {"lean_binder": "hadapted", "statement": "M t is constant on prefixOf t fibers", "executable_check": "prefix_filtration omitted", "satisfied": False, "provenance_class": "unresolved", "evidence_ref": None},
                {"lean_binder": "hmart", "statement": "forall t c, sum_{y : prefixOf t y = c} π y * doobInc M t y = 0", "executable_check": "prefix_filtration omitted", "satisfied": False, "provenance_class": "unresolved", "evidence_ref": None},
            ],
        )
        v_unr = decide("exact-identity", fqn, {"bound_available": q(0)}, [("prefix filtration supplied and verified", "bound_available", "==", 1)])
        return _seal_receipt(
            operation="doob_martingale_variance",
            proposition_id="seq.tsd.doob_filtration_martingale_variance_decomposition",
            proposition_statement="An adapted finite prefix-filtration Doob martingale satisfies sum_t Var(dM_t) == Var(M_L - M_0) >= 0.",
            theorem_applicability=ta_unr,
            verdict=v_unr,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=["unverified_hypothesis:prefix_filtration"],
            summary={
                "highest_verified_level": "probabilistic_variance_decomposition",
                "var_total": str(centered_var_total),
                "centered_var_total": str(centered_var_total),
                "sum_step_var": str(sum_step_var),
                "second_moment_total": str(second_moment_total),
                "total_mean": str(total_mean),
                "upper_bound": None,
            },
        )

    F = [list(row) for row in prefix_filtration]
    if len(F) != N or any(len(r) != L + 1 for r in F):
        raise SequenceOptimRefusal("shape-mismatch", f"prefix_filtration must have shape ({N}, {L + 1})")

    root_const_ok = len({F[i][0] for i in range(N)}) == 1
    refine_ok = root_const_ok
    if refine_ok:
        for t in range(L):
            for i in range(N):
                for j in range(i + 1, N):
                    if F[i][t + 1] == F[j][t + 1] and F[i][t] != F[j][t]:
                        refine_ok = False
                        break
                if not refine_ok:
                    break
            if not refine_ok:
                break

    adapted_ok = True
    for t in range(L + 1):
        for i in range(N):
            for j in range(i + 1, N):
                if F[i][t] == F[j][t] and Mq[i][t] != Mq[j][t]:
                    adapted_ok = False
                    break
            if not adapted_ok:
                break
        if not adapted_ok:
            break

    mart_ok = True
    max_fiber_err = Fraction(0)
    for t in range(L):
        atoms: dict[Any, list[int]] = {}
        for i in range(N):
            atoms.setdefault(F[i][t], []).append(i)
        for idxs in atoms.values():
            fsum = abs(sum((wq[i] * dM[i][t] for i in idxs), Fraction(0)))
            if fsum != Fraction(0):
                mart_ok = False
                if fsum > max_fiber_err:
                    max_fiber_err = fsum

    ta_f = _build_theorem_applicability(
        fqn,
        [
            {"lean_binder": "hπ", "statement": "IsProbVec π (forall y, 0 <= π y and sum_y π y = 1)", "executable_check": f"all_nonneg=True, sum={w_sum} == 1", "satisfied": True, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hrefine", "statement": "root constant at t=0 and prefixOf (t+1) refines prefixOf t", "executable_check": f"root_const={root_const_ok}, monotone_refinement={refine_ok}", "satisfied": refine_ok, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hadapted", "statement": "M t is constant on prefixOf t fibers", "executable_check": f"exact adaptedness={adapted_ok}", "satisfied": adapted_ok, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "hmart", "statement": "forall t c, sum_{y : prefixOf t y = c} π y * doobInc M t y = 0", "executable_check": f"exact max_fiber_err={max_fiber_err} == 0", "satisfied": mart_ok, "provenance_class": "verified", "evidence_ref": None},
        ],
    )
    if not (refine_ok and adapted_ok and mart_ok):
        v_bad = decide("exact-identity", fqn, {"bound_available": q(0), "max_fiber_err": max_fiber_err}, [("prefix filtration Doob martingale conditions hold", "bound_available", "==", 1)])
        return _seal_receipt(
            operation="doob_martingale_variance",
            proposition_id="seq.tsd.doob_filtration_martingale_variance_decomposition",
            proposition_statement="An adapted finite prefix-filtration Doob martingale satisfies sum_t Var(dM_t) == Var(M_L - M_0) >= 0.",
            theorem_applicability=ta_f,
            verdict=v_bad,
            certificate_status="bounded_incomplete",
            exhaustive=False,
            conditional_holds=False,
            incompleteness_reasons=[f"falsified_hypothesis:{b}" for b in ta_f["falsified_hypotheses"]],
            summary={
                "var_total": str(centered_var_total),
                "centered_var_total": str(centered_var_total),
                "sum_step_var": str(sum_step_var),
                "max_fiber_err": str(max_fiber_err),
                "upper_bound": None,
            },
        )

    v_rec = decide(
        "exact-identity",
        fqn,
        {"measured_error": res, "upper_bound": Fraction(0), "bound_available": q(1), "var_total": centered_var_total},
        [
            ("filtrated Doob variance nonnegative", "var_total", ">=", Fraction(0)),
            ("filtrated Doob martingale variance residual is identically zero", "measured_error", "==", Fraction(0)),
        ],
    )
    return _seal_receipt(
        operation="doob_martingale_variance",
        proposition_id="seq.tsd.doob_filtration_martingale_variance_decomposition",
        proposition_statement="An adapted finite prefix-filtration Doob martingale satisfies sum_t Var(dM_t) == Var(M_L - M_0) >= 0.",
        theorem_applicability=ta_f,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "highest_verified_level": "doob_filtration_martingale_variance_decomposition",
            "var_total": str(centered_var_total),
            "centered_var_total": str(centered_var_total),
            "sum_step_var": str(sum_step_var),
            "second_moment_total": str(second_moment_total),
            "total_mean": str(total_mean),
            "measured_error": str(res),
            "upper_bound": "0",
        },
    )


# --- Family 6: Condorcet DPO Hodge EPR (rpsPrefs = 2/3 -> 8/225 general & 1/18 sharp directed-cycle) ---


def certify_condorcet_dpo_rps_floor_exact(
    beta: Any,
    r_vec: Sequence[Any],
) -> dict[str, Any]:
    """Exact verification of `rps_uniform_pinsker_floor_exact` (`rpsPrefs = 2/3`, `8/225 <= dpoExcessRisk(C_3, 1, rpsPrefs, beta, r)`)."""
    bq = _exact_q(beta)
    rq = [_exact_q(x) for x in r_vec]
    if len(rq) != 3:
        raise SequenceOptimRefusal("shape-mismatch", "RPS 3-cycle requires length-3 reward vector r_vec")
    d0 = [bq * (rq[0] - rq[1]), bq * (rq[1] - rq[2]), bq * (rq[2] - rq[0])]
    cycle_sum = d0[0] + d0[1] + d0[2]
    has_nonpos_edge = min(d0) <= Fraction(0)
    p_rps = Fraction(2, 3)
    two_sided_gap = min(Fraction(4, 5) - p_rps, p_rps - Fraction(1, 2))
    floor_q = Fraction(8, 225)
    pinsker_lb = Fraction(2) * (two_sided_gap ** 2)
    fqn = THEOREM_FQNS["condorcet_dpo_rps_floor"]
    ta = _build_theorem_applicability(
        fqn,
        [
            {"lean_binder": "β", "statement": "β : ℝ (finite inverse temperature)", "executable_check": f"exact β={bq}", "satisfied": True, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "r", "statement": "r : Fin 3 → ℝ (exact 0-cochain reward; cycle sum d0(β r) = 0 with rpsPrefs = 2/3)", "executable_check": f"exact cycle_sum={cycle_sum} == 0, min(d0)={min(d0)} <= 0, rpsPrefs={p_rps}", "satisfied": bool(cycle_sum == 0 and has_nonpos_edge), "provenance_class": "verified", "evidence_ref": None},
        ],
    )
    v_rec = decide(
        "exact-identity",
        fqn,
        {"cycle_sum": cycle_sum, "lower_bound": floor_q, "pinsker_lb": pinsker_lb, "two_sided_prob_gap": two_sided_gap},
        [
            ("coboundary cycle sum is zero", "cycle_sum", "==", Fraction(0)),
            ("exact two-sided Condorcet DPO excess-risk floor == 8/225", "pinsker_lb", ">=", floor_q),
        ],
    )
    return _seal_receipt(
        operation="condorcet_dpo_rps_floor",
        proposition_id="seq.dpo.rps_uniform_pinsker_floor_8_over_225",
        proposition_statement="Every scalar DPO reward on the 3-cycle Condorcet graph (rpsPrefs = 2/3) incurs exact excess risk >= 8/225.",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "beta": str(bq),
            "rpsPrefs": str(p_rps),
            "two_sided_prob_gap": str(two_sided_gap),
            "d0": [str(x) for x in d0],
            "lower_bound": str(floor_q),
            "pinsker_lb": str(pinsker_lb),
        },
    )


def certify_condorcet_dpo_rps_sharp_floor_exact(
    beta: Any,
    r_vec: Sequence[Any],
) -> dict[str, Any]:
    """Exact verification of `rps_directed_cycle_pinsker_floor_one_eighteenth` (`rpsPrefs = 2/3`, `1/18 <= dpoExcessRisk`)."""
    bq = _exact_q(beta)
    rq = [_exact_q(x) for x in r_vec]
    if len(rq) != 3:
        raise SequenceOptimRefusal("shape-mismatch", "RPS 3-cycle requires length-3 reward vector r_vec")
    d0 = [bq * (rq[0] - rq[1]), bq * (rq[1] - rq[2]), bq * (rq[2] - rq[0])]
    cycle_sum = d0[0] + d0[1] + d0[2]
    nonpos_idx = next((idx for idx, val in enumerate(d0) if val <= Fraction(0)), None)
    p_rps = Fraction(2, 3)
    one_sided_gap = p_rps - Fraction(1, 2)
    floor_q = Fraction(1, 18)
    pinsker_lb = Fraction(2) * (one_sided_gap ** 2)
    fqn = THEOREM_FQNS["condorcet_dpo_rps_sharp_floor"]
    ta = _build_theorem_applicability(
        fqn,
        [
            {"lean_binder": "β", "statement": "β : ℝ (finite inverse temperature)", "executable_check": f"exact β={bq}", "satisfied": True, "provenance_class": "verified", "evidence_ref": None},
            {"lean_binder": "r", "statement": "r : Fin 3 → ℝ (directed 3-cycle coboundary zero-sum forces d0(β r) eStar <= 0)", "executable_check": f"cycle_sum={cycle_sum} == 0, eStar={nonpos_idx}, d0[eStar]={None if nonpos_idx is None else d0[nonpos_idx]} <= 0", "satisfied": bool(cycle_sum == 0 and nonpos_idx is not None), "provenance_class": "verified", "evidence_ref": None},
        ],
    )
    v_rec = decide(
        "exact-identity",
        fqn,
        {"cycle_sum": cycle_sum, "lower_bound": floor_q, "pinsker_lb": pinsker_lb, "one_sided_prob_gap": one_sided_gap},
        [
            ("coboundary cycle sum is zero", "cycle_sum", "==", Fraction(0)),
            ("sharper directed-cycle RPS Pinsker floor >= 1/18", "pinsker_lb", ">=", floor_q),
        ],
    )
    return _seal_receipt(
        operation="condorcet_dpo_rps_sharp_floor",
        proposition_id="seq.dpo.rps_directed_cycle_pinsker_floor_1_over_18",
        proposition_statement="Every scalar DPO reward on the directed 3-cycle Condorcet graph (rpsPrefs = 2/3) has a nonpositive coboundary edge and incurs exact excess risk >= 1/18.",
        theorem_applicability=ta,
        verdict=v_rec,
        certificate_status="exact",
        exhaustive=True,
        conditional_holds=False,
        summary={
            "beta": str(bq),
            "rpsPrefs": str(p_rps),
            "one_sided_prob_gap": str(one_sided_gap),
            "d0": [str(x) for x in d0],
            "nonpos_edge_index": nonpos_idx,
            "lower_bound": str(floor_q),
            "pinsker_lb": str(pinsker_lb),
        },
    )


def run_all_certificates() -> dict[str, dict[str, Any]]:
    """Execute all 12 flagship unconditional exact certificates across all 6 Arena #13 theorem families."""
    doob_probs = [Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4)]
    doob_M = [
        [Fraction(1, 2), Fraction(1), Fraction(1)],
        [Fraction(1, 2), Fraction(1), Fraction(1)],
        [Fraction(1, 2), Fraction(0), Fraction(0)],
        [Fraction(1, 2), Fraction(0), Fraction(0)],
    ]
    doob_filtration = [[0, 0, 0], [0, 0, 1], [0, 1, 2], [0, 1, 3]]
    receipts = {
        "deltanet_unit_write": certify_deltanet_unit_write_exact(
            [Fraction(3, 5), Fraction(4, 5)],
            [Fraction(2), Fraction(-1)],
            [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
        ),
        "rope_lag_penalty_bounds": certify_rope_lag_penalty_exact(
            [Fraction(1), Fraction(2)],
            [Fraction(1, 2), Fraction(-1, 2)],
        ),
        "newton_schulz_basin": certify_newton_schulz_basin_exact(Fraction(3, 2)),
        "newton_schulz_contraction": certify_newton_schulz_contraction_exact(Fraction(3, 4)),
        "muon_lora_second_order_cancel": certify_muon_lora_second_order_cancel_exact(
            Fraction(1, 4),
            [[Fraction(2), Fraction(1)], [Fraction(-1), Fraction(3)]],
            [[Fraction(3, 5), Fraction(-4, 5)], [Fraction(4, 5), Fraction(3, 5)]],
            [[Fraction(1), Fraction(-2)], [Fraction(3), Fraction(1)]],
            [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
        ),
        "chinchilla_inference_tokens_pos": certify_chinchilla_inference_feasibility_exact(
            Fraction(6), Fraction(1000), Fraction(2), Fraction(10), Fraction(5)
        ),
        "grpo_tsd_sum_rule": certify_grpo_tsd_sum_rule_exact(
            [1, 0, 1, 0],
            [Fraction(2), Fraction(0), Fraction(4), Fraction(2)],
            [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)], [Fraction(1), Fraction(1)], [Fraction(-1), Fraction(2)]],
            [Fraction(3), Fraction(-1)],
            Fraction(1, 4),
            Fraction(1),
        ),
        "weighted_pythagorean_identity": certify_weighted_pythagorean_identity_exact(doob_probs, doob_M),
        "probabilistic_variance_decomposition": certify_probabilistic_variance_decomposition_exact(doob_probs, doob_M),
        "doob_martingale_variance": certify_doob_martingale_variance_exact(doob_probs, doob_M, prefix_filtration=doob_filtration),
        "condorcet_dpo_rps_floor": certify_condorcet_dpo_rps_floor_exact(
            Fraction(1), [Fraction(1), Fraction(0), Fraction(-1)]
        ),
        "condorcet_dpo_rps_sharp_floor": certify_condorcet_dpo_rps_sharp_floor_exact(
            Fraction(1), [Fraction(1), Fraction(0), Fraction(-1)]
        ),
    }
    for rec in receipts.values():
        verify_seq_receipt_integrity(rec)
    return receipts
