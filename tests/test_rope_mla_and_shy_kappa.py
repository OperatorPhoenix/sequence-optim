"""Gated pure-CPU verification for Round-3 Bridge Modules 1 & 2:
1. Attention_RoPEMLASinkCompressionBridge:
   - Exact 0-error decoupled (1 + r_c) MLA + Sink + RoPE compression
   - Self-match RoPE lag isolation (PrimacySinkVsRoPELagDichotomy bridge)
   - 3-point Cayley-Hamilton recurrence f(2) + f(0) = 2 cos(theta) f(1) & Delta in {0,1,2} impossibility
   - General multi-plane O(1) Cesaro telescoping bound & theta = pi/2 explicit witness
2. Training_FastSlowSHYConsolidationKappaBound:
   - Exact additive readout preservation & fast-to-slow transfer invariance
   - SHY geometric downscaling & all-time sup/transient bound ||W_slow(t) - anchor||_inf <= (eta/lam) B
   - Explicit anchor = I row-L1, total-L1, and l_inf condition-number cap (1 + eps)/(1 - eps)
   - Strict linear divergence at lam_slp = 0 & directional eligibility sign-cancellation on +d/-d vs +d
"""

from __future__ import annotations

import math
import random
import time
from fractions import Fraction


def rot2_mul(theta: float, v: tuple[float, float]) -> tuple[float, float]:
    c, s = math.cos(theta), math.sin(theta)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def mat_vec(M: list[list[float]], x: list[float]) -> list[float]:
    return [dot(row, x) for row in M]


def transpose(M: list[list[float]]) -> list[list[float]]:
    return [list(col) for col in zip(*M)]


def mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    Bt = transpose(B)
    return [[dot(row, col) for col in Bt] for row in A]


def check_rope_mla_sink_bridge() -> dict[str, float]:
    rng = random.Random(20261201)
    d, dk, rc, m = 6, 5, 3, 4
    max_comp_err = 0.0
    max_lag_err = 0.0
    max_rec_err = 0.0

    for _ in range(40):
        u_sink = [rng.uniform(-2, 2) for _ in range(d)]
        W_Q_nope = [[rng.uniform(-1, 1) for _ in range(d)] for _ in range(dk)]
        W_UK = [[rng.uniform(-1, 1) for _ in range(rc)] for _ in range(dk)]
        omega = [rng.uniform(0.15, 2.8) for _ in range(m)]
        q = [rng.uniform(-2, 2) for _ in range(d)]
        k_sink = rng.uniform(-2, 2)
        c = [rng.uniform(-2, 2) for _ in range(rc)]
        q_r = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(m)]
        k_r = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(m)]
        p = rng.randint(-12, 12)
        k = rng.randint(-12, 12)

        # Uncompressed score
        mla_uncomp = dot(mat_vec(W_Q_nope, q), mat_vec(W_UK, c))
        rope_uncomp = sum(
            dot(list(rot2_mul(p * omega[a], q_r[a])), list(rot2_mul(k * omega[a], k_r[a])))
            for a in range(m)
        )
        full_score = dot(u_sink, q) * k_sink + mla_uncomp + rope_uncomp

        # Decoupled 1 + r_c compressed latent (k_sink, c) + absorbed query
        W_Q_abs = mat_mul(transpose(W_UK), W_Q_nope)
        aug_q = [dot(u_sink, q)] + mat_vec(W_Q_abs, q)
        aug_lat = [k_sink] + c
        if not (len(aug_lat) == 1 + rc):
            raise AssertionError('len(aug_lat) == 1 + rc')
        rope_rel = sum(
            dot(list(q_r[a]), list(rot2_mul((k - p) * omega[a], k_r[a])))
            for a in range(m)
        )
        comp_score = dot(aug_q, aug_lat) + rope_rel
        max_comp_err = max(max_comp_err, abs(full_score - comp_score))

        # Self-match lag isolation (k_r = q_r)
        full_self = dot(u_sink, q) * k_sink + mla_uncomp + sum(
            dot(list(rot2_mul(p * omega[a], q_r[a])), list(rot2_mul(k * omega[a], q_r[a])))
            for a in range(m)
        )
        lag_pen = 2.0 * sum(
            (math.sin((p - k) * omega[a] / 2.0) ** 2) * (q_r[a][0] ** 2 + q_r[a][1] ** 2)
            for a in range(m)
        )
        q_r_sq = sum(v[0] ** 2 + v[1] ** 2 for v in q_r)
        split_self = dot(aug_q, aug_lat) + (q_r_sq - lag_pen)
        max_lag_err = max(max_lag_err, abs(full_self - split_self))

        # 3-point Cayley-Hamilton recurrence f(2) + f(0) = 2 cos(theta) f(1)
        theta = omega[0]
        f0 = dot(list(q_r[0]), list(rot2_mul(0.0, k_r[0])))
        f1 = dot(list(q_r[0]), list(rot2_mul(theta, k_r[0])))
        f2 = dot(list(q_r[0]), list(rot2_mul(2.0 * theta, k_r[0])))
        max_rec_err = max(max_rec_err, abs((f2 + f0) - 2.0 * math.cos(theta) * f1))

        # Telescoping Cesaro bound on N = 200
        N = 200
        partial = sum(
            sum(dot(list(q_r[a]), list(rot2_mul(t * omega[a], k_r[a]))) for a in range(m))
            for t in range(N)
        )
        cap = sum(
            math.sqrt(
                (2.0 / (1.0 - math.cos(omega[a])))
                * (q_r[a][0] ** 2 + q_r[a][1] ** 2)
                * (k_r[a][0] ** 2 + k_r[a][1] ** 2)
            )
            for a in range(m)
        )
        if not (abs(partial) <= cap + 1e-09):
            raise AssertionError('abs(partial) <= cap + 1e-09')

    # Explicit theta = pi/2 witness
    e0 = (1.0, 0.0)
    w0 = dot(list(e0), list(rot2_mul(0.0, e0)))
    w1 = dot(list(e0), list(rot2_mul(math.pi / 2.0, e0)))
    w2 = dot(list(e0), list(rot2_mul(math.pi, e0)))
    if not (abs(w0 - 1.0) < 1e-12 and abs(w1 - 0.0) < 1e-12 and (abs(w2 - -1.0) < 1e-12)):
        raise AssertionError('abs(w0 - 1.0) < 1e-12 and abs(w1 - 0.0) < 1e-12 and (abs(w2 - -1.0) < 1e-12)')
    if not (max_comp_err < 1e-12 and max_lag_err < 1e-12 and (max_rec_err < 1e-12)):
        raise AssertionError('max_comp_err < 1e-12 and max_lag_err < 1e-12 and (max_rec_err < 1e-12)')
    return {
        "max_comp_err": max_comp_err,
        "max_lag_err": max_lag_err,
        "max_rec_err": max_rec_err,
    }


def linf(v: list[float]) -> float:
    return max(abs(x) for x in v)


def check_fast_slow_shy_kappa() -> dict[str, float]:
    rng = random.Random(20261202)
    n = 4
    lam_slp = 0.25
    eta_slp = 0.02
    B = 0.5
    gam_down = 0.3
    R = (eta_slp / lam_slp) * B  # 0.04
    eps = n * R  # 0.16 < 1
    kappa_cap = (1.0 + eps) / (1.0 - eps)

    # Anchor = I_n
    anchor = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    W_slow = [row[:] for row in anchor]
    W_fast = [[rng.uniform(-0.5, 0.5) for _ in range(n)] for _ in range(n)]

    # (a) Exact transfer invariance + additive readout preservation
    Delta = [[rng.uniform(-0.1, 0.1) for _ in range(n)] for _ in range(n)]
    x_probe = [rng.uniform(-2.0, 2.0) for _ in range(n)]
    W_eff_before = [[W_slow[i][j] + W_fast[i][j] for j in range(n)] for i in range(n)]
    W_eff_after = [[(W_slow[i][j] + Delta[i][j]) + (W_fast[i][j] - Delta[i][j]) for j in range(n)] for i in range(n)]
    transfer_err = max(abs(a - b) for a, b in zip(mat_vec(W_eff_before, x_probe), mat_vec(W_eff_after, x_probe)))
    if not (transfer_err < 1e-14):
        raise AssertionError('transfer_err < 1e-14')

    # (b) All-time sup bound, row-L1 cap, total-L1 cap, and condition-ratio cap
    max_sup_dev = 0.0
    max_cond_ratio = 0.0
    W_fast_cur = [row[:] for row in W_fast]
    for t in range(1, 80):
        mask = [[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(n)]
        delta = [[rng.uniform(-B, B) for _ in range(n)] for _ in range(n)]
        W_slow = [
            [
                anchor[i][j] + (1.0 - lam_slp) * (W_slow[i][j] - anchor[i][j]) + eta_slp * mask[i][j] * delta[i][j]
                for j in range(n)
            ]
            for i in range(n)
        ]
        W_fast_cur = [[(1.0 - gam_down) * W_fast_cur[i][j] for j in range(n)] for i in range(n)]
        sup_dev = max(abs(W_slow[i][j] - anchor[i][j]) for i in range(n) for j in range(n))
        max_sup_dev = max(max_sup_dev, sup_dev)
        if not (sup_dev <= R + 1e-12):
            raise AssertionError('sup_dev <= R + 1e-12')
        for i in range(n):
            if not (sum((abs(W_slow[i][j] - anchor[i][j]) for j in range(n))) <= eps + 1e-12):
                raise AssertionError('sum((abs(W_slow[i][j] - anchor[i][j]) for j in range(n))) <= eps + 1e-12')
        if not (sum((abs(W_slow[i][j] - anchor[i][j]) for i in range(n) for j in range(n))) <= n * eps + 1e-12):
            raise AssertionError('sum((abs(W_slow[i][j] - anchor[i][j]) for i in range(n) for j in range(n))) <= n * eps + 1e-12')

        # Check SHY exact geometric power
        for i in range(n):
            for j in range(n):
                if not (abs(W_fast_cur[i][j] - (1.0 - gam_down) ** t * W_fast[i][j]) < 1e-13):
                    raise AssertionError('abs(W_fast_cur[i][j] - (1.0 - gam_down) ** t * W_fast[i][j]) < 1e-13')

        # Check l_inf condition ratio cap on random nonzero vectors
        x = [rng.uniform(-2.0, 2.0) for _ in range(n)]
        y = [rng.uniform(-2.0, 2.0) for _ in range(n)]
        ratio = (linf(mat_vec(W_slow, x)) / linf(x)) / (linf(mat_vec(W_slow, y)) / linf(y))
        max_cond_ratio = max(max_cond_ratio, ratio)
        if not (ratio <= kappa_cap + 1e-12):
            raise AssertionError('ratio <= kappa_cap + 1e-12')

    # (c1) Exact linear divergence when lam_slp = 0 (exact Fraction arithmetic)
    eta_f, d_f = Fraction(1, 10), Fraction(3, 4)
    w_lin = Fraction(0)
    for t in range(1, 50):
        w_lin = w_lin + eta_f * d_f
        if not (w_lin == t * eta_f * d_f):
            raise AssertionError('w_lin == t * eta_f * d_f')

    # (c2) Directional eligibility sign-cancellation on alternating +d/-d vs persistent +d (exact Fraction)
    gamma_e = Fraction(7, 10)
    d_sig = Fraction(5, 3)
    wf_alt, e_alt = Fraction(0), Fraction(0)
    wf_per, e_per = Fraction(0), Fraction(0)
    for t in range(60):
        sig_alt = d_sig if t % 2 == 0 else -d_sig
        e_alt_next = gamma_e * e_alt + sig_alt
        if not (e_alt_next * wf_alt <= 0):
            raise AssertionError(f'Alternating gate leaked at t={t}')
        wf_alt = wf_alt + sig_alt
        e_alt = e_alt_next

        e_per_next = gamma_e * e_per + d_sig
        if t >= 1:
            if not (e_per_next * wf_per > 0):
                raise AssertionError(f'Persistent gate failed at t={t}')
        wf_per = wf_per + d_sig
        e_per = e_per_next

    return {
        "transfer_err": transfer_err,
        "max_sup_dev": max_sup_dev,
        "sup_cap": R,
        "max_cond_ratio": max_cond_ratio,
        "kappa_cap": kappa_cap,
    }


def check() -> dict:
    t0 = time.perf_counter()
    r1 = check_rope_mla_sink_bridge()
    r2 = check_fast_slow_shy_kappa()
    dt = time.perf_counter() - t0
    return {
        "gate": "rope_mla_shy_kappa",
        "status": "PASS",
        "pass": True,
        "elapsed_s": round(dt, 4),
        "rope_mla_sink_bridge": r1,
        "fast_slow_shy_kappa": r2,
    }


def main() -> None:
    res = check()
    r1 = res["rope_mla_sink_bridge"]
    r2 = res["fast_slow_shy_kappa"]
    dt = res["elapsed_s"]
    print(f"[PASS] RoPE-MLA-Sink Bridge: comp_err={r1['max_comp_err']:.2e}, lag_err={r1['max_lag_err']:.2e}, rec_err={r1['max_rec_err']:.2e}")
    print(
        f"[PASS] Fast-Slow SHY Kappa: transfer_err={r2['transfer_err']:.2e}, "
        f"sup={r2['max_sup_dev']:.4f}<={r2['sup_cap']:.4f}, "
        f"cond={r2['max_cond_ratio']:.4f}<={r2['kappa_cap']:.4f}, alt_gate=0/60, pers_gate=59/59"
    )
    print(f"[PASS] Total elapsed: {dt:.4f}s (pure CPU, 0 GPU)")


if __name__ == "__main__":
    main()


import inspect as _inspect
import unittest as _unittest

class TestRopeMlaAndShyKappa(_unittest.TestCase):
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
