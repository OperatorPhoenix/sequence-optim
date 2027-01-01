"""Cryptographically Bound Exact-Dyadic Resumable GRPO-TSD Stream Auditor (`Requirement #1`).

Accumulates every GRPO sampled Trait Selection Dynamics (`S_hat`, `W_hat`, `direct_proj`,
`sum_rule_err`, `within_orth`) in **exact dyadic `fractions.Fraction`** (zero float64 cancellation
or `1e308` overflow drift!), binds every step input via IEEE-754 `binary64` words + exact rational
strings (`model_sha256` & `checkpoint_sha256`), independently replays & re-verifies every resumed
step in exact `Fraction`, and refuses any mutated input, nonfinite scalar, or tampered checkpoint
fail-closed (`ValueError`).
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
import struct
import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

_DBL_MAX = Fraction(sys.float_info.max)


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _exact_q(val: Any) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, bool):
        raise ValueError("Boolean not accepted as rational scalar")
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        _need(math.isfinite(fv), f"Non-finite float forbidden: {fv!r}")
        return Fraction(*fv.as_integer_ratio())
    if isinstance(val, str):
        try:
            return Fraction(val)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"Invalid rational string: {val!r}") from exc
    raise ValueError(f"Unsupported scalar type: {type(val).__name__}")


def _safe_float(val: Fraction) -> tuple[float | None, bool]:
    if abs(val) > _DBL_MAX:
        return None, True
    return float(val), False


def _canon_step(step: Mapping[str, Any]) -> dict[str, Any]:
    _need(isinstance(step, Mapping), "Each TSD step must be a mapping")
    z_raw = step.get("z")
    r_raw = step.get("rewards")
    s_raw = step.get("scores_tr")
    g_raw = step.get("grad_ro")
    _need(z_raw is not None and r_raw is not None and s_raw is not None and g_raw is not None, "Missing required TSD step fields")
    z_q = [_exact_q(v) for v in z_raw]
    r_q = [_exact_q(v) for v in r_raw]
    g_q = [_exact_q(v) for v in g_raw]
    s_q = [[_exact_q(v) for v in row] for row in s_raw]
    G = len(z_q)
    D = len(g_q)
    _need(G >= 2 and len(r_q) == G and len(s_q) == G, "Inconsistent group size G across z, rewards, scores_tr")
    _need(D >= 1 and all(len(row) == D for row in s_q), "Inconsistent parameter dimension D across scores_tr, grad_ro")
    _need(all(zv in (Fraction(0), Fraction(1)) for zv in z_q), "Binary trait indicators z must be in {0, 1}")
    eta_q = _exact_q(step.get("eta", 1))
    scale_q = _exact_q(step.get("grpo_scale", 1))
    _need(scale_q != Fraction(0), "grpo_scale must be nonzero")
    p_raw = step.get("precond_diag")
    if p_raw is None:
        p_q = [Fraction(1) for _ in range(D)]
    else:
        p_q = [_exact_q(v) for v in p_raw]
        _need(len(p_q) == D and all(pv > Fraction(0) for pv in p_q), "precond_diag must have length D with strictly positive entries")
    return {
        "z": z_q,
        "rewards": r_q,
        "scores_tr": s_q,
        "grad_ro": g_q,
        "eta": eta_q,
        "grpo_scale": scale_q,
        "precond_diag": p_q,
    }


def _eval_step_exact(step: dict[str, Any]) -> dict[str, Any]:
    z = step["z"]
    r = step["rewards"]
    S = step["scores_tr"]
    g = step["grad_ro"]
    eta = step["eta"]
    c = step["grpo_scale"]
    P = step["precond_diag"]
    G = len(z)
    D = len(g)
    Gq = Fraction(G, 1)

    n1 = sum(z, Fraction(0))
    n0 = Gq - n1
    p_hat = n1 / Gq
    r_bar = sum(r, Fraction(0)) / Gq

    if n1 == 0 or n0 == 0:
        gap = Fraction(0)
        eps = [ri - r_bar for ri in r]
        d_sel = [Fraction(0) for _ in range(D)]
    else:
        r1 = sum((zi * ri for zi, ri in zip(z, r)), Fraction(0)) / n1
        r0 = sum(((Fraction(1) - zi) * ri for zi, ri in zip(z, r)), Fraction(0)) / n0
        gap = r1 - r0
        eps = [ri - zi * r1 - (Fraction(1) - zi) * r0 for zi, ri in zip(z, r)]
        d_sel = [
            (gap / c) * (sum(((zi - p_hat) * S[i][d] for i, zi in enumerate(z)), Fraction(0)) / Gq)
            for d in range(D)
        ]

    d_win = [
        sum(((eps[i] / c) * S[i][d] for i in range(G)), Fraction(0)) / Gq
        for d in range(D)
    ]
    d_tot = [
        sum((((r[i] - r_bar) / c) * S[i][d] for i in range(G)), Fraction(0)) / Gq
        for d in range(D)
    ]

    S_hat = eta * sum((g[d] * P[d] * d_sel[d] for d in range(D)), Fraction(0))
    W_hat = eta * sum((g[d] * P[d] * d_win[d] for d in range(D)), Fraction(0))
    direct_proj = eta * sum((g[d] * P[d] * d_tot[d] for d in range(D)), Fraction(0))
    sum_rule_err = abs((S_hat + W_hat) - direct_proj)
    within_orth = sum(((z[i] - p_hat) * eps[i] for i in range(G)), Fraction(0))
    _need(sum_rule_err == Fraction(0), f"Exact sum-rule residual nonzero: {sum_rule_err}")
    _need(within_orth == Fraction(0), f"Exact binary orthogonality residual nonzero: {within_orth}")

    return {
        "G": G,
        "has_both_classes": bool(n1 > 0 and n0 > 0),
        "reinforcement_gap_q": gap,
        "S_hat_q": S_hat,
        "W_hat_q": W_hat,
        "direct_proj_q": direct_proj,
        "sum_rule_err_q": sum_rule_err,
        "within_orth_q": within_orth,
    }


def tsd_stream_model_digest(steps: Sequence[Mapping[str, Any]], *, source_id: str = "tsd-stream") -> str:
    canon_steps = []
    for st in steps:
        cs = _canon_step(st)
        canon_steps.append({
            "z": [str(x) for x in cs["z"]],
            "rewards": [str(x) for x in cs["rewards"]],
            "scores_tr": [[str(x) for x in row] for row in cs["scores_tr"]],
            "grad_ro": [str(x) for x in cs["grad_ro"]],
            "eta": str(cs["eta"]),
            "grpo_scale": str(cs["grpo_scale"]),
            "precond_diag": [str(x) for x in cs["precond_diag"]],
        })
    raw = json.dumps({"source_id": str(source_id), "steps": canon_steps}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _checkpoint_digest(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "checkpoint_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def tsd_stream_result_digest(result: Mapping[str, Any]) -> str:
    body = {k: v for k, v in result.items() if k != "result_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def audit_grpo_tsd_stream_resumable(
    steps: Sequence[Mapping[str, Any]],
    *,
    source_id: str = "tsd-stream",
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
    resume: Mapping[str, Any] | None = None,
    stop_after_steps: int | None = None,
) -> dict[str, Any]:
    """Run exact dyadic-`Fraction` GRPO-TSD stream audit with fail-closed resumption equivalence."""
    _need(len(steps) >= 1, "steps must be non-empty")
    if stop_after_steps is not None:
        _need(type(stop_after_steps) is int and stop_after_steps >= 0, "Invalid stop_after_steps")

    canon_steps = [_canon_step(s) for s in steps]
    model_sha = tsd_stream_model_digest(steps, source_id=source_id)

    start_idx = 0
    cum_S = Fraction(0)
    cum_W = Fraction(0)
    cum_direct = Fraction(0)
    max_err = Fraction(0)
    trace: list[dict[str, Any]] = []

    if resume is not None:
        _need(isinstance(resume, Mapping), "Resume checkpoint must be a mapping")
        _need(resume.get("source_id") == source_id, "Resume source_id mismatch")
        _need(resume.get("model_sha256") == model_sha, "Resume model_sha256 mismatch")
        _need(
            isinstance(resume.get("checkpoint_sha256"), str)
            and resume.get("checkpoint_sha256") == _checkpoint_digest(resume),
            "Resume checkpoint_sha256 mismatch",
        )
        next_idx = resume.get("next_idx")
        r_trace = resume.get("trace")
        _need(type(next_idx) is int and 0 <= next_idx <= len(canon_steps), "Invalid resumed next_idx")
        _need(isinstance(r_trace, list) and len(r_trace) == next_idx, "Resumed trace length mismatch")

        # Independently replay & verify every resumed step in exact Fraction!
        for idx in range(next_idx):
            ev = _eval_step_exact(canon_steps[idx])
            cum_S += ev["S_hat_q"]
            cum_W += ev["W_hat_q"]
            cum_direct += ev["direct_proj_q"]
            if ev["sum_rule_err_q"] > max_err:
                max_err = ev["sum_rule_err_q"]
            expected_rec = {
                "step_idx": idx,
                "G": ev["G"],
                "has_both_classes": ev["has_both_classes"],
                "reinforcement_gap_exact": str(ev["reinforcement_gap_q"]),
                "S_hat_exact": str(ev["S_hat_q"]),
                "W_hat_exact": str(ev["W_hat_q"]),
                "direct_proj_exact": str(ev["direct_proj_q"]),
                "sum_rule_err_exact": str(ev["sum_rule_err_q"]),
                "within_orth_exact": str(ev["within_orth_q"]),
            }
            _need(r_trace[idx] == expected_rec, f"Resumed trace[{idx}] disagrees with exact replay")
        _need(resume.get("cum_S_hat_exact") == str(cum_S), "Resumed cum_S_hat_exact mismatch")
        _need(resume.get("cum_W_hat_exact") == str(cum_W), "Resumed cum_W_hat_exact mismatch")
        _need(resume.get("cum_direct_proj_exact") == str(cum_direct), "Resumed cum_direct_proj_exact mismatch")
        start_idx = next_idx
        trace = deepcopy(r_trace)

    processed = 0
    for idx in range(start_idx, len(canon_steps)):
        if stop_after_steps is not None and processed >= stop_after_steps:
            if checkpoint is not None:
                snap = {
                    "source_id": str(source_id),
                    "model_sha256": model_sha,
                    "next_idx": int(idx),
                    "status": "UNRESOLVED",
                    "cum_S_hat_exact": str(cum_S),
                    "cum_W_hat_exact": str(cum_W),
                    "cum_direct_proj_exact": str(cum_direct),
                    "max_sum_rule_err_exact": str(max_err),
                    "trace": deepcopy(trace),
                }
                snap["checkpoint_sha256"] = _checkpoint_digest(snap)
                checkpoint(snap)
            raise TimeoutError("Resumable TSD stream paused at stop_after_steps; no partial result returned")
        ev = _eval_step_exact(canon_steps[idx])
        cum_S += ev["S_hat_q"]
        cum_W += ev["W_hat_q"]
        cum_direct += ev["direct_proj_q"]
        if ev["sum_rule_err_q"] > max_err:
            max_err = ev["sum_rule_err_q"]
        trace.append({
            "step_idx": idx,
            "G": ev["G"],
            "has_both_classes": ev["has_both_classes"],
            "reinforcement_gap_exact": str(ev["reinforcement_gap_q"]),
            "S_hat_exact": str(ev["S_hat_q"]),
            "W_hat_exact": str(ev["W_hat_q"]),
            "direct_proj_exact": str(ev["direct_proj_q"]),
            "sum_rule_err_exact": str(ev["sum_rule_err_q"]),
            "within_orth_exact": str(ev["within_orth_q"]),
        })
        processed += 1

    cum_recon_err = abs((cum_S + cum_W) - cum_direct)
    _need(cum_recon_err == Fraction(0), f"Cumulative exact sum-rule residual nonzero: {cum_recon_err}")
    s_f, s_ov = _safe_float(cum_S)
    w_f, w_ov = _safe_float(cum_W)
    d_f, d_ov = _safe_float(cum_direct)

    res = {
        "source_id": str(source_id),
        "model_sha256": model_sha,
        "n_steps": len(canon_steps),
        "certificate_status": "exact",
        "cum_S_hat_exact": str(cum_S),
        "cum_W_hat_exact": str(cum_W),
        "cum_direct_proj_exact": str(cum_direct),
        "cum_sum_rule_err_exact": str(cum_recon_err),
        "max_step_sum_rule_err_exact": str(max_err),
        "cum_S_hat": s_f,
        "cum_W_hat": w_f,
        "cum_direct_proj": d_f,
        "float64_preview_overflow": bool(s_ov or w_ov or d_ov),
        "trace": trace,
    }
    res["result_sha256"] = tsd_stream_result_digest(res)
    return res
