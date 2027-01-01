"""Planted CPU ground-truth check for `DeltaNetRecencyCrosstalkWhitening`
(`_check_deltanet_crosstalk_whitening.py`).

Pure Python stdlib + `numpy` ONLY (CPU-only, `ATLAS_NO_ORGANISM=1` clean, zero PyTorch,
zero downloads, `-O`-safe with zero bare `assert`s). Verifies 5 planted cells matching
`kernel/lean/AtlasTheory/Emergence/DeltaNetKaczmarzICL/DeltaNetRecencyCrosstalkWhitening.lean`
to `< 1e-12`:
  1. Cell 1 — Exact 1-pass recency-crosstalk vector identity (arbitrary unit keys, consistent and
     conflicting contexts), exact final-key recall (`t = m - 1`), and non-unit key adversary.
  2. Cell 2 — Prefix energy telescope, tight tail-energy and pass-energy envelopes, recency-graded
     coherence envelope `mu^2 (m - 1 - t) ||S_0 - S_*||_F^2`, `m = 2` exact sharpness equality, and
     `mu = 0` orthonormal recall recovery.
  3. Cell 3 — Exact squared-singular-value Newton-Schulz defect identity
     `1 - (nsStep x)^2 = (1 - x^2)^2 (1 - x^2 / 4)`, full-basin `(0, sqrt(3))` doubly-exponential
     contraction `1 - (nsStep^[n+1] x)^2 <= (1 - (nsStep x)^2)^(2^n)`, and outside-basin escape.
  4. Cell 4 — Matrix Newton-Schulz key whitening: exact & doubly-exponential Gram defect
     `||G_{n+1} - I||_F^2 <= m * rho^(2^(n+1))`, raw & unit-normalized key coherence
     `<= rho^(2^n) / (2 (1 - rho^(2^n)))`, and end-to-end 1-pass DeltaNet forgetting collapse.
  5. Cell 5 — Full-rank `m = d` Newton-Schulz Kaczmarz lower frame bound `1 - rho^(2^n)`, greedy
     multi-pass geometric decay `(1 - beta(2 - beta)(1 - rho^(2^n)) / d)^T`, and rank-deficient
     (`s_min = 0`) adversary.
"""
from __future__ import annotations

import json
import math
import sys
from typing import Any

import numpy as np


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _delta_step(S: np.ndarray, k: np.ndarray, v: np.ndarray, beta: float = 1.0) -> np.ndarray:
    return S + beta * np.outer(v - S @ k, k)


def _delta_pass_trace(
    K: np.ndarray, V: np.ndarray, S0: np.ndarray
) -> list[np.ndarray]:
    """Return prefix states [S_0, S_1, ..., S_m] for 1-pass beta = 1 DeltaNet.
    K has shape (m, dk), V has shape (m, dv), S0 has shape (dv, dk).
    """
    states = [S0.copy()]
    S = S0.copy()
    for t in range(K.shape[0]):
        S = _delta_step(S, K[t], V[t], beta=1.0)
        states.append(S.copy())
    return states


def _frob_sq(A: np.ndarray) -> float:
    return float(np.sum(A * A))


def _ns_step_scalar(x: float) -> float:
    return 0.5 * x * (3.0 - x * x)


def _ns_mat_step(X: np.ndarray) -> np.ndarray:
    return 1.5 * X - 0.5 * (X @ X.T @ X)


def _random_orthonormal_cols(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    A = rng.standard_normal((rows, cols))
    Q, _ = np.linalg.qr(A, mode="reduced")
    return Q


def _cell_1_recency_crosstalk_and_final_key() -> dict[str, Any]:
    rng = np.random.default_rng(2026120601)
    m, dk, dv = 10, 12, 6
    K_raw = rng.standard_normal((m, dk))
    # Inject strong correlations so crosstalk is nontrivial
    K_raw = K_raw + 0.7 * K_raw[0:1, :]
    K = K_raw / np.linalg.norm(K_raw, axis=1, keepdims=True)
    S_star = rng.standard_normal((dv, dk))
    V_cons = (S_star @ K.T).T
    S0 = rng.standard_normal((dv, dk))

    # Consistent context: exact vector identity + error-matrix form + final key
    states = _delta_pass_trace(K, V_cons, S0)
    S_m = states[-1]
    max_vec_err = 0.0
    max_err_mat_err = 0.0
    for t in range(m):
        lhs = S_m @ K[t] - V_cons[t]
        rhs = np.zeros(dv, dtype=np.float64)
        rhs_err = np.zeros(dv, dtype=np.float64)
        for s in range(t + 1, m):
            dot_st = float(np.dot(K[s], K[t]))
            rhs -= dot_st * (states[s] @ K[s] - V_cons[s])
            rhs_err -= dot_st * ((states[s] - S_star) @ K[s])
        max_vec_err = max(max_vec_err, float(np.linalg.norm(lhs - rhs)))
        max_err_mat_err = max(
            max_err_mat_err,
            float(np.linalg.norm((S_m - S_star) @ K[t] - rhs_err)),
        )
    final_key_err = float(np.linalg.norm(S_m @ K[m - 1] - V_cons[m - 1]))
    _require(max_vec_err < 1e-13, f"Cell 1 consistent vector identity residual {max_vec_err}")
    _require(max_err_mat_err < 1e-13, f"Cell 1 error-matrix identity residual {max_err_mat_err}")
    _require(final_key_err < 1e-14, f"Cell 1 final-key error {final_key_err}")

    # Conflicting context (k_1 == k_0, v_1 != v_0; no S_* exists): identity & final-key recall STILL hold
    K_conf = K.copy()
    K_conf[1] = K_conf[0]
    V_conf = V_cons.copy()
    V_conf[1] = V_conf[0] + 2.5
    states_c = _delta_pass_trace(K_conf, V_conf, S0)
    S_mc = states_c[-1]
    max_conf_vec_err = 0.0
    for t in range(m):
        lhs = S_mc @ K_conf[t] - V_conf[t]
        rhs = np.zeros(dv, dtype=np.float64)
        for s in range(t + 1, m):
            rhs -= float(np.dot(K_conf[s], K_conf[t])) * (states_c[s] @ K_conf[s] - V_conf[s])
        max_conf_vec_err = max(max_conf_vec_err, float(np.linalg.norm(lhs - rhs)))
    conf_final_err = float(np.linalg.norm(S_mc @ K_conf[m - 1] - V_conf[m - 1]))
    _require(max_conf_vec_err < 1e-13, f"Cell 1 conflicting identity residual {max_conf_vec_err}")
    _require(conf_final_err < 1e-14, f"Cell 1 conflicting final-key error {conf_final_err}")

    # Planted fail/boundary case: non-unit key ||k_t|| = 1.5 breaks S_{t+1} k_t = v_t
    k_bad = 1.5 * K[0]
    S1_bad = _delta_step(S0, k_bad, V_cons[0], beta=1.0)
    bad_err = float(np.linalg.norm(S1_bad @ k_bad - V_cons[0]))
    expected_bad = abs(1.0 - float(np.dot(k_bad, k_bad))) * float(np.linalg.norm(S0 @ k_bad - V_cons[0]))
    _require(bad_err > 1e-2, f"Cell 1 non-unit adversary should fail exact write, got {bad_err}")
    _require(abs(bad_err - expected_bad) < 1e-12, "Cell 1 non-unit residual mismatch")

    return {
        "max_vec_err": max_vec_err,
        "max_err_mat_err": max_err_mat_err,
        "final_key_err": final_key_err,
        "max_conf_vec_err": max_conf_vec_err,
        "conf_final_err": conf_final_err,
        "non_unit_write_err": bad_err,
    }


def _cell_2_coherence_envelope_sharpness_and_orthonormal() -> dict[str, Any]:
    rng = np.random.default_rng(2026120602)
    m, dk, dv = 10, 12, 5
    K_raw = rng.standard_normal((m, dk)) + 0.5 * rng.standard_normal((1, dk))
    K = K_raw / np.linalg.norm(K_raw, axis=1, keepdims=True)
    S_star = rng.standard_normal((dv, dk))
    V = (S_star @ K.T).T
    S0 = rng.standard_normal((dv, dk))
    states = _delta_pass_trace(K, V, S0)
    S_m = states[-1]

    # Prefix energy telescope
    max_tel_err = 0.0
    e0 = _frob_sq(S0 - S_star)
    em = _frob_sq(S_m - S_star)
    for n in range(m + 1):
        res_sum = sum(_frob_sq(states[s] @ K[s] - V[s]) for s in range(n))
        lhs = _frob_sq(states[n] - S_star) + res_sum
        max_tel_err = max(max_tel_err, abs(lhs - e0))
    _require(max_tel_err < 1e-12, f"Cell 2 energy telescope err {max_tel_err}")

    # Mutual coherence mu
    G = K @ K.T
    mu = float(np.max(np.abs(G - np.diag(np.diag(G)))))
    _require(mu > 0.1, f"Cell 2 expected nontrivial coherence, got {mu}")

    for t in range(m):
        err_sq = float(np.sum((S_m @ K[t] - V[t]) ** 2))
        future_gram_sq = sum(float(np.dot(K[s], K[t])) ** 2 for s in range(t + 1, m))
        tail_drop = _frob_sq(states[t + 1] - S_star) - em
        pass_drop = e0 - em
        tail_bound = future_gram_sq * tail_drop
        pass_bound = future_gram_sq * pass_drop
        coh_bound = (mu ** 2) * (m - 1 - t) * e0
        _require(err_sq <= tail_bound + 1e-12, f"Cell 2 tail bound failed at t={t}")
        _require(tail_bound <= pass_bound + 1e-12, f"Cell 2 pass bound hierarchy failed at t={t}")
        _require(pass_bound <= coh_bound + 1e-12, f"Cell 2 coherence bound failed at t={t}")

    # Exact m = 2 sharpness witness (c = 0.6, s = 0.8)
    c, s = 0.6, 0.8
    K2 = np.array([[1.0, 0.0], [c, s]], dtype=np.float64)
    V2 = np.array([[0.0], [1.0]], dtype=np.float64)
    S2_0 = np.zeros((1, 2), dtype=np.float64)
    S2_star = np.array([[0.0, 1.0 / s]], dtype=np.float64)
    states2 = _delta_pass_trace(K2, V2, S2_0)
    S2_m = states2[-1]
    sharp_lhs = float(np.sum((S2_m @ K2[0] - V2[0]) ** 2))
    sharp_rhs = (float(np.dot(K2[1], K2[0])) ** 2) * (
        _frob_sq(S2_0 - S2_star) - _frob_sq(S2_m - S2_star)
    )
    sharp_gap = abs(sharp_lhs - sharp_rhs)
    _require(abs(sharp_lhs - c * c) < 1e-14, f"Cell 2 sharpness lhs {sharp_lhs} != {c*c}")
    _require(sharp_gap < 1e-14, f"Cell 2 sharpness equality gap {sharp_gap}")

    # mu = 0 orthonormal recovery
    Q = _random_orthonormal_cols(rng, dk, m).T  # shape (m, dk), orthonormal rows
    V_orth = (S_star @ Q.T).T
    S_orth = _delta_pass_trace(Q, V_orth, S0)[-1]
    orth_max_err = max(float(np.linalg.norm(S_orth @ Q[t] - V_orth[t])) for t in range(m))
    _require(orth_max_err < 1e-13, f"Cell 2 orthonormal mu=0 recovery err {orth_max_err}")

    return {
        "max_tel_err": max_tel_err,
        "mu": mu,
        "sharp_lhs": sharp_lhs,
        "sharp_gap": sharp_gap,
        "orth_max_err": orth_max_err,
    }


def _cell_3_ns_scalar_sq_defect_and_basin() -> dict[str, Any]:
    xs = [0.05, 0.2, 0.5, 0.9, 1.3, 1.72]
    max_id_err = 0.0
    max_final_defect = 0.0
    for x in xs:
        y = _ns_step_scalar(x)
        lhs = 1.0 - y * y
        rhs = ((1.0 - x * x) ** 2) * (1.0 - 0.25 * x * x)
        max_id_err = max(max_id_err, abs(lhs - rhs))
        _require(0.0 <= lhs < 1.0, f"Cell 3 base defect out of [0,1) for x={x}: {lhs}")

        z = y
        for n in range(7):
            defect = 1.0 - z * z
            bound = lhs ** (2 ** n)
            _require(0.0 <= defect <= bound + 1e-15, f"Cell 3 doubly-exp bound failed x={x}, n={n}")
            if n == 6:
                max_final_defect = max(max_final_defect, defect)
            z = _ns_step_scalar(z)

    _require(max_id_err < 1e-15, f"Cell 3 scalar squared defect identity err {max_id_err}")
    # Note x = 0.05 has lhs = 1 - nsStep(0.05)^2 ~= 0.99438, so (0.99438)^64 ~= 0.697 at n=6;
    # for moderate x = 0.5, lhs = 1 - (0.6875)^2 ~= 0.5273, so at n=6 bound <= 1e-17!
    z_mod = _ns_step_scalar(0.5)
    for _ in range(6):
        z_mod = _ns_step_scalar(z_mod)
    mod_defect = abs(1.0 - z_mod * z_mod)
    _require(mod_defect < 1e-14, f"Cell 3 x=0.5 defect at n=6 should be < 1e-14, got {mod_defect}")

    # Outside basin:
    # (a) x = 1.8 in (sqrt(3), sqrt(5)) flips sign to negative (approaching -1, violating +1 convergence)
    z1_flip = _ns_step_scalar(1.8)
    _require(z1_flip < 0.0, f"Cell 3 x=1.8 > sqrt(3) should flip negative, got {z1_flip}")
    # (b) x = 2.3 > sqrt(5) escapes to infinity
    z_div = 2.3
    for _ in range(5):
        z_div = _ns_step_scalar(z_div)
    _require(abs(z_div) > 10.0, f"Cell 3 x=2.3 > sqrt(5) should diverge, got {z_div}")

    return {
        "max_id_err": max_id_err,
        "x_0p5_n6_defect": mod_defect,
        "x_0p05_n6_defect": max_final_defect,
        "outside_basin_1p8_step1": z1_flip,
        "outside_basin_2p3_step5": z_div,
    }


def _cell_4_ns_key_whitening_gram_coherence_forgetting() -> dict[str, Any]:
    rng = np.random.default_rng(2026120604)
    dk, m, dv = 12, 8, 5
    U = _random_orthonormal_cols(rng, dk, m)
    V = _random_orthonormal_cols(rng, m, m)
    s = np.linspace(0.35, 1.65, m)  # strictly inside (0, sqrt(3))
    rho = float(np.max([1.0 - _ns_step_scalar(float(si)) ** 2 for si in s]))
    _require(0.0 < rho < 1.0, f"Cell 4 expected rho in (0, 1), got {rho}")

    X0 = U @ np.diag(s) @ V.T
    S0 = rng.standard_normal((dv, dk))
    S_star = rng.standard_normal((dv, dk))

    X = _ns_mat_step(X0)  # n = 0 corresponds to n + 1 = 1 NS step
    sigma = np.array([_ns_step_scalar(float(si)) for si in s])
    max_gram_id_err = 0.0
    final_gram_frob = 1.0
    final_unit_coh = 1.0
    final_forgetting_sq = 1.0

    for n in range(10):
        G = X.T @ X
        gram_frob_sq = _frob_sq(G - np.eye(m))
        exact_gram_sq = float(np.sum((sigma ** 2 - 1.0) ** 2))
        max_gram_id_err = max(max_gram_id_err, abs(gram_frob_sq - exact_gram_sq))

        rho_pow = rho ** (2 ** n)
        _require(
            gram_frob_sq <= m * (rho ** (2 ** (n + 1))) + 1e-13,
            f"Cell 4 Gram Frobenius bound failed at n={n}",
        )

        # Column norms and raw coherence
        col_norms_sq = np.diag(G)
        _require(
            bool(np.all(col_norms_sq >= 1.0 - rho_pow - 1e-13)),
            f"Cell 4 raw norm lower bound failed at n={n}",
        )
        _require(
            bool(np.all(col_norms_sq <= 1.0 + 1e-13)),
            f"Cell 4 raw norm upper bound failed at n={n}",
        )
        off_raw = G - np.diag(np.diag(G))
        max_raw_coh = float(np.max(np.abs(off_raw)))
        _require(
            max_raw_coh <= 0.5 * rho_pow + 1e-13,
            f"Cell 4 raw coherence bound failed at n={n}: {max_raw_coh} vs {0.5 * rho_pow}",
        )

        # Unit-normalized whitened keys K_hat (shape m x dk)
        K_hat = (X / np.sqrt(col_norms_sq)[None, :]).T
        G_hat = K_hat @ K_hat.T
        max_unit_coh = float(np.max(np.abs(G_hat - np.diag(np.diag(G_hat)))))
        mu_n = rho_pow / (2.0 * (1.0 - rho_pow))
        _require(
            max_unit_coh <= mu_n + 1e-13,
            f"Cell 4 unit coherence bound failed at n={n}: {max_unit_coh} vs {mu_n}",
        )

        # 1-pass DeltaNet forgetting envelope on unit-normalized whitened keys
        V_n = (S_star @ K_hat.T).T
        S_m = _delta_pass_trace(K_hat, V_n, S0)[-1]
        e0 = _frob_sq(S0 - S_star)
        worst_err_sq = 0.0
        for t in range(m):
            err_sq = float(np.sum((S_m @ K_hat[t] - V_n[t]) ** 2))
            worst_err_sq = max(worst_err_sq, err_sq)
            env_n = (mu_n ** 2) * (m - 1 - t) * e0
            _require(
                err_sq <= env_n + 1e-13,
                f"Cell 4 forgetting envelope failed at n={n}, t={t}",
            )

        if n == 9:
            final_gram_frob = math.sqrt(gram_frob_sq)
            final_unit_coh = max_unit_coh
            final_forgetting_sq = worst_err_sq

        X = _ns_mat_step(X)
        sigma = np.array([_ns_step_scalar(float(si)) for si in sigma])

    _require(max_gram_id_err < 1e-13, f"Cell 4 Gram exact identity err {max_gram_id_err}")
    _require(final_gram_frob < 1e-12, f"Cell 4 final Gram frob {final_gram_frob}")
    _require(final_unit_coh < 1e-12, f"Cell 4 final unit coherence {final_unit_coh}")
    _require(final_forgetting_sq < 1e-12, f"Cell 4 final 1-pass forgetting err^2 {final_forgetting_sq}")

    return {
        "rho": rho,
        "max_gram_id_err": max_gram_id_err,
        "n9_gram_frob": final_gram_frob,
        "n9_unit_coh": final_unit_coh,
        "n9_forgetting_sq": final_forgetting_sq,
    }


def _cell_5_ns_frame_bound_greedy_decay_and_rank_adversary() -> dict[str, Any]:
    rng = np.random.default_rng(2026120605)
    d, dv = 8, 4
    U = _random_orthonormal_cols(rng, d, d)
    V = _random_orthonormal_cols(rng, d, d)
    s = np.linspace(0.35, 1.65, d)
    rho = float(np.max([1.0 - _ns_step_scalar(float(si)) ** 2 for si in s]))

    X = _ns_mat_step(U @ np.diag(s) @ V.T)
    frame_gaps = []
    for n in range(10):
        col_norms = np.sqrt(np.sum(X * X, axis=0))
        K_hat = (X / col_norms[None, :]).T  # shape (d, d)
        # Frame operator sum_t k_t k_t^T = K_hat^T K_hat
        lam_min = float(np.min(np.linalg.eigvalsh(K_hat.T @ K_hat)))
        bound_lam = 1.0 - (rho ** (2 ** n))
        _require(
            lam_min >= bound_lam - 1e-12,
            f"Cell 5 frame lower bound failed at n={n}: {lam_min} vs {bound_lam}",
        )
        frame_gaps.append(max(0.0, 1.0 - lam_min))

        if n == 2:
            # Verify multi-pass greedy Kaczmarz geometric decay bound at beta = 0.8
            beta = 0.8
            S0 = rng.standard_normal((dv, d))
            S_star = rng.standard_normal((dv, d))
            V_tgt = (S_star @ K_hat.T).T
            S = S0.copy()
            e0 = _frob_sq(S0 - S_star)
            rate = 1.0 - beta * (2.0 - beta) * bound_lam / float(d)
            for T in range(16):
                _require(
                    _frob_sq(S - S_star) <= (rate ** T) * e0 + 1e-12,
                    f"Cell 5 greedy decay failed at T={T}",
                )
                residuals = [float(np.sum(((S - S_star) @ K_hat[j]) ** 2)) for j in range(d)]
                idx_t = int(np.argmax(residuals))
                S = _delta_step(S, K_hat[idx_t], V_tgt[idx_t], beta=beta)

        X = _ns_mat_step(X)

    _require(frame_gaps[-1] < 1e-12, f"Cell 5 n=9 frame gap {frame_gaps[-1]} not < 1e-12")

    # Planted adversary: rank-deficient s_min = 0 stays fixed at 0 forever
    s_deg = s.copy()
    s_deg[0] = 0.0
    X_deg = U @ np.diag(s_deg) @ V.T
    for _ in range(10):
        X_deg = _ns_mat_step(X_deg)
    lam_deg = float(np.min(np.linalg.eigvalsh(X_deg.T @ X_deg)))
    _require(abs(lam_deg) < 1e-14, f"Cell 5 rank-deficient adversary should stay at 0, got {lam_deg}")

    return {
        "n0_frame_gap": frame_gaps[0],
        "n9_frame_gap": frame_gaps[-1],
        "rank_deficient_lam_min": lam_deg,
    }


def main() -> int:
    report = {
        "check": "deltanet_crosstalk_whitening",
        "cell_1_recency_crosstalk": _cell_1_recency_crosstalk_and_final_key(),
        "cell_2_coherence_envelope": _cell_2_coherence_envelope_sharpness_and_orthonormal(),
        "cell_3_ns_scalar_sq_defect": _cell_3_ns_scalar_sq_defect_and_basin(),
        "cell_4_ns_key_whitening": _cell_4_ns_key_whitening_gram_coherence_forgetting(),
        "cell_5_ns_frame_and_greedy": _cell_5_ns_frame_bound_greedy_decay_and_rank_adversary(),
        "status": "PASS",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())


import inspect as _inspect
import unittest as _unittest

class TestDeltanetCrosstalkWhitening(_unittest.TestCase):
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
