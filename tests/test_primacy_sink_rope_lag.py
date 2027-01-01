"""Planted CPU ground-truth check for `PrimacySinkVsRoPELagDichotomy`
(`_check_primacy_sink_rope_lag.py`).

Pure Python stdlib + `numpy` ONLY (CPU-only, `ATLAS_NO_ORGANISM=1` clean, zero PyTorch,
zero downloads, `-O`-safe with zero bare `assert`s). Verifies 4 planted cells matching
`kernel/lean/AtlasTheory/Attention/PrimacySinkVsRoPELagDichotomy.lean` to `< 1e-12`:

  1. Cell 1 — Exact RoPE half-angle lag penalty `ropeLagPenalty`, self-dot identity
     `⟨R(p_q) q, R(p_k) q⟩ = ‖q‖² - ropeLagPenalty ω q (p_q - p_k)`, two-sided bounds
     `0 ≤ δ ≤ 2 ‖q‖²`, exact vanishing criterion (harmonic / zero-norm planes), and
     adversarial half-turn saturation (`δ = 2 ‖q‖²`) + single-plane non-harmonic positivity.
  2. Cell 2 — BOS attention-sink primacy invariance vs. RoPE lag strict degradation:
     sweeps BOS sink logit `b₀ ∈ [-12, +12]` (over `10^10` range in `A_sink / A_needle`,
     plus extreme `b₀ = +20` via `sum(a_real) = 1 - A_sink`) verifying exact invariance of
     `p_cond`, `K`-head binary PoE `postSoftmaxPoEBudget`, and
     `log((T - 1) A_needle / A_dist) = β (Δ - δ)` to `< 1e-12`, contrasted against strict
     degradation under increasing RoPE lag `δ < δ'`.
  3. Cell 3 — Exact sub-ceiling cascaded horizon `↔` boundary, exact multiplicative horizon
     factorization (BOS sink algebraic ceiling × RoPE exponential tax), exact rational
     (`Fraction`) verification, and adversarial un-filterable hard ceiling `(1 + s)⁻¹ ≤ b_thr`
     even at `T = 2` with `∏ ρ_i = 10⁻¹²`.
  4. Cell 4 — End-to-end concrete `2m`-dim RoPE-rotated query/key softmax with BOS sink:
     verifies `A_needle == sinkRopeCascadedBudget` (`n = 0`), exponential amplification
     `A_sink / A_needle == exp(b₀ - β ‖q‖²) * exp(β δ)`, exact conditional PoE, and exact
     needle-vs-distractor log-odds to `< 1e-12`.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
from typing import Any

import numpy as np

TOL = 1e-12


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _rope_matrix(omegas: np.ndarray, pos: int) -> np.ndarray:
    m = len(omegas)
    mat = np.zeros((2 * m, 2 * m), dtype=np.float64)
    for a in range(m):
        theta = float(pos) * float(omegas[a])
        c = math.cos(theta)
        s = math.sin(theta)
        mat[2 * a, 2 * a] = c
        mat[2 * a, 2 * a + 1] = -s
        mat[2 * a + 1, 2 * a] = s
        mat[2 * a + 1, 2 * a + 1] = c
    return mat


def _plane_norm_sq(q: np.ndarray) -> np.ndarray:
    pairs = q.reshape(-1, 2)
    return pairs[:, 0] ** 2 + pairs[:, 1] ** 2


def _rope_lag_penalty(omegas: np.ndarray, q: np.ndarray, tau: int) -> float:
    norms = _plane_norm_sq(q)
    half_angles = 0.5 * float(tau) * omegas
    return float(2.0 * np.sum((np.sin(half_angles) ** 2) * norms))


def _softmax_with_sink(logits: np.ndarray, b0: float) -> tuple[float, np.ndarray]:
    all_logits = np.concatenate(([b0], logits))
    shift = float(np.max(all_logits))
    exps = np.exp(all_logits - shift)
    probs = exps / float(np.sum(exps))
    return float(probs[0]), probs[1:]


def _context_budget(beta: float, margin: float, T: int) -> float:
    return 1.0 / (1.0 + float(T - 1) * math.exp(-(beta * margin)))


def _post_softmax_poe_budget(K: int, beta: float, margin: float, T: int) -> float:
    load = float(T - 1) * math.exp(-(beta * margin))
    return 1.0 / (1.0 + (load ** K))


def _sink_rope_cascaded_budget(
    beta: float, delta_gap: float, lag: float, s: float, rhos: list[float], T: int
) -> float:
    prod_rho = math.prod(rhos) if rhos else 1.0
    return 1.0 / (1.0 + s + prod_rho * float(T - 1) * math.exp(-(beta * (delta_gap - lag))))


def _sink_rope_cascaded_horizon(
    beta: float, delta_gap: float, lag: float, s: float, rhos: list[float], b_thr: float
) -> float:
    prod_inv_rho = math.prod(1.0 / r for r in rhos) if rhos else 1.0
    return 1.0 + ((1.0 - b_thr) / b_thr - s) * math.exp(beta * (delta_gap - lag)) * prod_inv_rho


def _cascaded_horizon(beta: float, delta_gap: float, rhos: list[float], b_thr: float) -> float:
    prod_inv_rho = math.prod(1.0 / r for r in rhos) if rhos else 1.0
    return 1.0 + ((1.0 - b_thr) / b_thr) * math.exp(beta * delta_gap) * prod_inv_rho


# ---------------------------------------------------------------------------
# Cell 1: RoPE half-angle lag penalty, self-dot identity & exact zero-iff
# ---------------------------------------------------------------------------

def _cell1_rope_half_angle_lag() -> dict[str, Any]:
    rng = np.random.default_rng(20261201)
    m = 5
    omegas = np.array([0.37, 1.13, 0.041, 2.71, 0.0083], dtype=np.float64)
    q = rng.normal(size=2 * m)
    q_norm_sq = float(np.dot(q, q))

    max_self_dot_err = 0.0
    max_cos_form_err = 0.0
    max_sym_err = 0.0
    for p_q, p_k in [(0, 0), (17, 5), (-12, 31), (1024, 13), (250, 251)]:
        tau = p_q - p_k
        rq = _rope_matrix(omegas, p_q) @ q
        rk = _rope_matrix(omegas, p_k) @ q
        dot_val = float(np.dot(rq, rk))
        pen = _rope_lag_penalty(omegas, q, tau)
        pen_neg = _rope_lag_penalty(omegas, q, -tau)
        cos_pen = float(np.sum((1.0 - np.cos(float(tau) * omegas)) * _plane_norm_sq(q)))

        max_self_dot_err = max(max_self_dot_err, abs(dot_val - (q_norm_sq - pen)))
        max_cos_form_err = max(max_cos_form_err, abs(pen - cos_pen))
        max_sym_err = max(max_sym_err, abs(pen - pen_neg))

        _require(pen >= -TOL, f"Negative RoPE lag penalty: {pen}")
        _require(pen <= 2.0 * q_norm_sq + TOL, f"RoPE lag exceeded 2||q||^2: {pen} vs {2*q_norm_sq}")
        _require(-q_norm_sq - TOL <= dot_val <= q_norm_sq + TOL, f"Self-dot out of [-||q||^2, ||q||^2]: {dot_val}")

    _require(max_self_dot_err < TOL, f"Self-dot lag identity error {max_self_dot_err}")
    _require(max_cos_form_err < TOL, f"Cosine lag identity error {max_cos_form_err}")
    _require(max_sym_err < TOL, f"Lag symmetry error {max_sym_err}")
    _require(abs(_rope_lag_penalty(omegas, q, 0)) < TOL, "Zero offset must give zero lag")

    # Adversarial boundary 1a: dead plane + full-period harmonic planes -> exact zero lag
    tau_h = 6
    omegas_h = np.array([0.777, 2.0 * math.pi / tau_h, 4.0 * math.pi / tau_h], dtype=np.float64)
    q_h = np.array([0.0, 0.0, 1.5, -0.8, 0.3, 2.1], dtype=np.float64)
    harmonic_pen = _rope_lag_penalty(omegas_h, q_h, tau_h)
    _require(harmonic_pen < TOL, f"Harmonic/dead-plane lag did not vanish: {harmonic_pen}")

    # Adversarial boundary 1b: half-turn saturation -> exact 2 * ||q||^2
    tau_half = 3
    omegas_half = np.array([math.pi / tau_half, 3.0 * math.pi / tau_half], dtype=np.float64)
    q_half = np.array([1.2, -0.9, 0.4, 1.7], dtype=np.float64)
    q_half_n2 = float(np.dot(q_half, q_half))
    half_turn_pen = _rope_lag_penalty(omegas_half, q_half, tau_half)
    half_turn_err = abs(half_turn_pen - 2.0 * q_half_n2)
    _require(half_turn_err < TOL, f"Half-turn failed to saturate 2||q||^2: err={half_turn_err}")

    # Adversarial boundary 1c: single active plane nudged off harmonic -> strict positivity
    omegas_pert = omegas_h.copy()
    omegas_pert[1] += 0.15
    pert_pen = _rope_lag_penalty(omegas_pert, q_h, tau_h)
    _require(pert_pen > 1e-2, f"Non-harmonic active plane failed strict positivity: {pert_pen}")

    return {
        "max_self_dot_err": max_self_dot_err,
        "max_cos_form_err": max_cos_form_err,
        "max_sym_err": max_sym_err,
        "harmonic_zero_lag": harmonic_pen,
        "half_turn_saturation_err": half_turn_err,
        "perturbed_strict_pos_lag": pert_pen,
        "pass": True,
    }


# ---------------------------------------------------------------------------
# Cell 2: BOS sink primacy invariance vs. RoPE lag strict degradation
# ---------------------------------------------------------------------------

def _cell2_sink_invariance_vs_rope_degradation() -> dict[str, Any]:
    T = 64
    i0 = 19
    K = 4
    beta = 1.7
    z0 = 4.2
    delta_gap = 3.5
    lag = 0.85

    logits = np.full(T, beta * (z0 - delta_gap), dtype=np.float64)
    logits[i0] = beta * (z0 - lag)

    expected_p_cond = _context_budget(beta, delta_gap - lag, T)
    expected_poe = _post_softmax_poe_budget(K, beta, delta_gap - lag, T)
    expected_log_odds = beta * (delta_gap - lag)

    max_p_cond_err = 0.0
    max_poe_err = 0.0
    max_log_odds_err = 0.0
    max_sink_ratio_rel_err = 0.0
    sink_ratios: list[float] = []

    for b0 in (-12.0, -2.0, 0.0, 4.0, 8.0, 12.0):
        a_sink, a_real = _softmax_with_sink(logits, b0)
        a_needle = float(a_real[i0])
        a_dist = float(np.sum(a_real) - a_needle)
        p_cond = a_needle / (1.0 - a_sink)
        poe_val = (p_cond ** K) / ((p_cond ** K) + ((1.0 - p_cond) ** K))
        log_odds = math.log(float(T - 1) * a_needle / a_dist)
        ratio = a_sink / a_needle
        expected_ratio = math.exp(b0 - beta * (z0 - lag))
        sink_ratios.append(ratio)

        max_p_cond_err = max(max_p_cond_err, abs(p_cond - expected_p_cond))
        max_poe_err = max(max_poe_err, abs(poe_val - expected_poe))
        max_log_odds_err = max(max_log_odds_err, abs(log_odds - expected_log_odds))
        max_sink_ratio_rel_err = max(
            max_sink_ratio_rel_err, abs(ratio - expected_ratio) / expected_ratio
        )

    # Extreme sink regime (b0 = 20.0 -> A_sink > 0.999999): check via sum(a_real) = 1 - A_sink
    # without float64 catastrophic cancellation in (1.0 - a_sink).
    a_sink_ext, a_real_ext = _softmax_with_sink(logits, 20.0)
    a_needle_ext = float(a_real_ext[i0])
    a_dist_ext = float(np.sum(a_real_ext) - a_needle_ext)
    p_cond_ext = a_needle_ext / float(np.sum(a_real_ext))
    poe_ext = (p_cond_ext ** K) / ((p_cond_ext ** K) + ((1.0 - p_cond_ext) ** K))
    log_odds_ext = math.log(float(T - 1) * a_needle_ext / a_dist_ext)
    max_p_cond_err = max(max_p_cond_err, abs(p_cond_ext - expected_p_cond))
    max_poe_err = max(max_poe_err, abs(poe_ext - expected_poe))
    max_log_odds_err = max(max_log_odds_err, abs(log_odds_ext - expected_log_odds))

    _require(max_p_cond_err < TOL, f"Conditional needle mass drift under BOS sink: {max_p_cond_err}")
    _require(max_poe_err < TOL, f"Conditional PoE drift under BOS sink: {max_poe_err}")
    _require(max_log_odds_err < TOL, f"Log-odds drift under BOS sink: {max_log_odds_err}")
    _require(max_sink_ratio_rel_err < TOL, f"Sink-to-needle ratio rel error: {max_sink_ratio_rel_err}")
    _require(sink_ratios[-1] / sink_ratios[0] > 1e10, "Sink ratio sweep did not span > 1e10 dynamic range")

    # Contrast: increasing RoPE lag strictly degrades PoE and log-odds while inflating sink ratio
    lags = [0.0, 0.85, 2.1]
    poes = [_post_softmax_poe_budget(K, beta, delta_gap - d, T) for d in lags]
    log_odds_list = [beta * (delta_gap - d) for d in lags]
    b0_fixed = 5.0
    ratios_by_lag = [math.exp(b0_fixed - beta * (z0 - d)) for d in lags]

    _require(poes[0] > poes[1] > poes[2], f"PoE failed strict anti-monotonicity in lag: {poes}")
    _require(
        log_odds_list[0] > log_odds_list[1] > log_odds_list[2],
        f"Log-odds failed strict anti-monotonicity in lag: {log_odds_list}",
    )
    _require(
        ratios_by_lag[0] < ratios_by_lag[1] < ratios_by_lag[2],
        f"Sink ratio failed strict exponential growth in lag: {ratios_by_lag}",
    )

    return {
        "max_p_cond_err": max_p_cond_err,
        "max_poe_err": max_poe_err,
        "max_log_odds_err": max_log_odds_err,
        "max_sink_ratio_rel_err": max_sink_ratio_rel_err,
        "sink_ratio_dynamic_range": sink_ratios[-1] / sink_ratios[0],
        "poe_by_lag": poes,
        "pass": True,
    }


# ---------------------------------------------------------------------------
# Cell 3: Sub-ceiling horizon iff, horizon factorization & hard sink ceiling
# ---------------------------------------------------------------------------

def _cell3_horizon_iff_and_impossible_ceiling() -> dict[str, Any]:
    beta = 1.2
    delta_gap = 5.0
    lag = 0.7
    s = 0.35
    rhos = [0.25, 0.4, 0.5]
    ceiling = 1.0 / (1.0 + s)

    # Sub-ceiling threshold: exact integer horizon crossing
    b_thr = 0.60
    _require(b_thr < ceiling - 1e-6, "Planted b_thr must sit strictly below ceiling")
    t_crit = _sink_rope_cascaded_horizon(beta, delta_gap, lag, s, rhos, b_thr)
    t_below = int(math.floor(t_crit))
    t_above = t_below + 1
    _require(float(t_below) < t_crit < float(t_above), f"Non-straddling t_crit={t_crit}")

    bud_below = _sink_rope_cascaded_budget(beta, delta_gap, lag, s, rhos, t_below)
    bud_above = _sink_rope_cascaded_budget(beta, delta_gap, lag, s, rhos, t_above)
    _require(bud_below > b_thr, f"Expected budget > b_thr at T={t_below}: {bud_below} <= {b_thr}")
    _require(bud_above < b_thr, f"Expected budget < b_thr at T={t_above}: {bud_above} >= {b_thr}")

    # Exact multiplicative horizon factorization
    base_h = _cascaded_horizon(beta, delta_gap, rhos, b_thr)
    lhs_cap = t_crit - 1.0
    rhs_cap = (1.0 - s * b_thr / (1.0 - b_thr)) * math.exp(-(beta * lag)) * (base_h - 1.0)
    fac_err = abs(lhs_cap - rhs_cap) / max(1.0, abs(lhs_cap))
    _require(fac_err < TOL, f"Horizon factorization relative error {fac_err}")

    # Exact rational (Fraction) verification of the algebraic horizon equivalence & ceiling wall
    s_q = Fraction(7, 20)
    b_q = Fraction(3, 5)
    e_q = Fraction(175, 1)      # exact stand-in for exp(β(Δ - δ))
    rho_q = Fraction(1, 20)     # exact stand-in for ∏ ρ_i
    t_crit_q = 1 + ((1 - b_q) / b_q - s_q) * e_q / rho_q
    for T_test in (int(t_crit_q) - 1, int(t_crit_q), int(t_crit_q) + 1):
        bud_q = Fraction(1, 1) / (1 + s_q + rho_q * (T_test - 1) / e_q)
        _require(
            (b_q < bud_q) == (Fraction(T_test) < t_crit_q),
            f"Exact rational horizon iff failed at T={T_test}",
        )

    # Adversarial hard ceiling: b_thr >= (1 + s)^{-1} is impossible even at T = 2 with prod(rho) = 1e-12
    extreme_rhos = [1e-2] * 6
    bud_extreme = _sink_rope_cascaded_budget(beta, delta_gap, lag, s, extreme_rhos, 2)
    _require(bud_extreme < ceiling, f"Hard ceiling breached: {bud_extreme} >= {ceiling}")
    _require(bud_extreme < ceiling + 0.05, "Super-ceiling threshold breached")

    # Rational hard ceiling check at exact boundary b_thr = 1 / (1 + s)
    b_ceil_q = Fraction(1, 1) / (1 + s_q)
    bud_ceil_q = Fraction(1, 1) / (1 + s_q + Fraction(1, 10 ** 12) * 1 / e_q)
    _require(bud_ceil_q < b_ceil_q, "Exact rational hard ceiling check failed")

    return {
        "ceiling": ceiling,
        "t_crit": t_crit,
        "budget_below_t_crit": bud_below,
        "budget_above_t_crit": bud_above,
        "horizon_factorization_rel_err": fac_err,
        "extreme_filter_T2_budget": bud_extreme,
        "ceiling_margin_at_T2": ceiling - bud_extreme,
        "exact_rational_pass": True,
        "pass": True,
    }


# ---------------------------------------------------------------------------
# Cell 4: End-to-end concrete 2m-dim RoPE-rotated softmax with BOS sink
# ---------------------------------------------------------------------------

def _cell4_end_to_end_rope_sink_softmax() -> dict[str, Any]:
    rng = np.random.default_rng(20261202)
    m = 6
    omegas = np.array([10000.0 ** (-a / float(m)) for a in range(m)], dtype=np.float64)
    q = rng.normal(size=2 * m)
    q_norm_sq = float(np.dot(q, q))

    p_q = 4096
    p_k = 137
    tau = p_q - p_k
    T = 32
    i0 = 11
    K = 3
    beta = 0.85
    delta_gap = 6.0
    b0 = 6.0

    rq = _rope_matrix(omegas, p_q) @ q
    rk = _rope_matrix(omegas, p_k) @ q
    needle_score = float(np.dot(rq, rk))
    lag = _rope_lag_penalty(omegas, q, tau)
    _require(abs(needle_score - (q_norm_sq - lag)) < TOL, "End-to-end RoPE self-dot mismatch")
    _require(lag > 1e-3, f"Expected nontrivial RoPE lag at tau={tau}, got {lag}")

    logits = np.full(T, beta * (q_norm_sq - delta_gap), dtype=np.float64)
    logits[i0] = beta * needle_score

    a_sink, a_real = _softmax_with_sink(logits, b0)
    a_needle = float(a_real[i0])
    a_dist = float(np.sum(a_real) - a_needle)

    s_expected = math.exp(b0 - beta * q_norm_sq) * math.exp(beta * lag)
    ratio_err = abs((a_sink / a_needle) - s_expected) / s_expected
    _require(ratio_err < TOL, f"End-to-end sink-to-needle amplification error {ratio_err}")

    bud_expected = _sink_rope_cascaded_budget(beta, delta_gap, lag, s_expected, [], T)
    needle_err = abs(a_needle - bud_expected)
    _require(needle_err < TOL, f"End-to-end A_needle vs sinkRopeCascadedBudget error {needle_err}")

    log_odds = math.log(float(T - 1) * a_needle / a_dist)
    log_odds_err = abs(log_odds - beta * (delta_gap - lag))
    _require(log_odds_err < TOL, f"End-to-end log-odds error {log_odds_err}")
    _require(log_odds < beta * delta_gap - 1e-4, "RoPE lag did not strictly lower log-odds")

    p_cond = a_needle / (1.0 - a_sink)
    poe_val = (p_cond ** K) / ((p_cond ** K) + ((1.0 - p_cond) ** K))
    poe_expected = _post_softmax_poe_budget(K, beta, delta_gap - lag, T)
    poe_err = abs(poe_val - poe_expected)
    _require(poe_err < TOL, f"End-to-end conditional PoE error {poe_err}")

    return {
        "tau": tau,
        "rope_lag_penalty": lag,
        "sink_amplification_factor": math.exp(beta * lag),
        "sink_ratio_rel_err": ratio_err,
        "needle_budget_err": needle_err,
        "log_odds_err": log_odds_err,
        "conditional_poe_err": poe_err,
        "pass": True,
    }


def check() -> dict[str, Any]:
    """Run all 4 planted CPU verification cells and return a structured report."""
    c1 = _cell1_rope_half_angle_lag()
    c2 = _cell2_sink_invariance_vs_rope_degradation()
    c3 = _cell3_horizon_iff_and_impossible_ceiling()
    c4 = _cell4_end_to_end_rope_sink_softmax()
    all_pass = bool(c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"])
    _require(all_pass, "One or more C2 verification cells failed")
    return {
        "gate": "primacy_sink_rope_lag",
        "pass": all_pass,
        "cell1_rope_half_angle_lag": c1,
        "cell2_sink_invariance_vs_rope_degradation": c2,
        "cell3_horizon_iff_and_impossible_ceiling": c3,
        "cell4_end_to_end_rope_sink_softmax": c4,
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))


import inspect as _inspect
import unittest as _unittest

class TestPrimacySinkRopeLag(_unittest.TestCase):
    def test_migrated_gate(self) -> None:
        for _name in ('run_check', 'main', 'check'):
            _fn = globals().get(_name)
            if not callable(_fn):
                continue
            _sig = _inspect.signature(_fn)
            if all(_p.default is not _inspect.Parameter.empty or _p.kind in (_p.VAR_POSITIONAL, _p.VAR_KEYWORD) for _p in _sig.parameters.values()):
                _res = _fn()
                if type(_res) is bool:
                    self.assertTrue(_res)
                elif type(_res) is int:
                    self.assertEqual(_res, 0)
                elif isinstance(_res, dict) and 'all_passed' in _res:
                    self.assertTrue(_res['all_passed'])
                elif isinstance(_res, dict) and 'ok' in _res:
                    self.assertTrue(_res['ok'])
                return
