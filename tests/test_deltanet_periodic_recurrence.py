"""Planted exact-rational gate for dimension-independent periodic DeltaNet recurrences.

Checks across ambient dimensions dv=6, dk=12 (72-dim state matrix) and periods P=1,2,3:
  1. Exact factorization M = prod_j (I - beta_j k_j k_j^T) == I - K C K^T (0 residual);
  2. Exact rational residual == 0 for ungated (alpha_bar = 1 -> order P + 1) and
     gated (arbitrary alpha_bar, including alpha_bar = 0 -> order P + 2) loops;
  3. Adversarial null: perturbing the annihilator produces strictly nonzero residual.
"""

from fractions import Fraction

if __package__:
    from sequence_optim.deltanet.deltanet_periodic_recurrence import (
        exact_deltanet_cycle_trace,
        max_recurrence_residual,
        periodic_deltanet_annihilator,
        periodic_householder_factor,
    )
else:
    from sequence_optim.deltanet.deltanet_periodic_recurrence import (
        exact_deltanet_cycle_trace,
        max_recurrence_residual,
        periodic_deltanet_annihilator,
        periodic_householder_factor,
    )


def _require(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _check_householder_factor(keys, strengths):
    dk = len(keys[0])
    p = len(keys)
    c, _, _ = periodic_householder_factor(keys, strengths)
    # Direct dk x dk Householder product M = prod_j (I - b_j k_j k_j^T)
    m = [[Fraction(1 if i == j else 0) for j in range(dk)] for i in range(dk)]
    for k, b in zip(keys, strengths, strict=True):
        # m <- m @ (I - b k k^T)
        mk = [sum((m[i][r] * k[r] for r in range(dk)), Fraction()) for i in range(dk)]
        m = [[m[i][j] - b * mk[i] * k[j] for j in range(dk)] for i in range(dk)]
    # Factored I - K C K^T
    for i in range(dk):
        for j in range(dk):
            kck = Fraction()
            for a in range(p):
                ka = keys[a][i]
                if ka:
                    for b_idx in range(p):
                        kb = keys[b_idx][j]
                        if kb and c[a][b_idx]:
                            kck += ka * c[a][b_idx] * kb
            expected = (Fraction(1) if i == j else Fraction()) - kck
            _require(m[i][j] == expected, f"Householder factorization mismatch at ({i},{j})")


def main():
    dv, dk = 6, 12
    s0 = [[Fraction((i * 7 + j * 3 - 11) % 13, 4) for j in range(dk)] for i in range(dv)]
    readout = [Fraction((i * 5 + 1) % 7 - 3, 2) for i in range(dv)]
    query = [Fraction((j * 3 + 2) % 9 - 4, 4) for j in range(dk)]

    cases = [
        (1, [Fraction(1)], 2, True),
        (1, [Fraction(3, 4)], 3, False),
        (2, [Fraction(2), Fraction(1, 2)], 3, True),
        (2, [Fraction(3, 4), Fraction(2, 3)], 4, False),
        (2, [Fraction(0), Fraction(1, 2)], 4, False),
        (3, [Fraction(1), Fraction(1), Fraction(1)], 4, True),
        (3, [Fraction(3, 4), Fraction(4, 5), Fraction(1, 2)], 5, False),
    ]
    for period, decays, expected_order, expected_collapsed in cases:
        ks = [[Fraction(((r + 1) * (j + 2) % 5) - 2, 4) for j in range(dk)] for r in range(period)]
        vs = [[Fraction(((r + 2) * (i + 1) % 7) - 3, 4) for i in range(dv)] for r in range(period)]
        bs = [Fraction(r + 1, 4) for r in range(period)]

        _check_householder_factor(ks, bs)
        res = periodic_deltanet_annihilator(ks, decays, bs)
        _require(res["order"] == expected_order, f"wrong order {res['order']} != {expected_order}")
        _require(res["ungated_collapsed"] == expected_collapsed, "wrong ungated collapse flag")

        trace = exact_deltanet_cycle_trace(s0, ks, vs, decays, bs, readout, query, expected_order + 4)
        err = max_recurrence_residual(res["annihilator"], trace)
        _require(err == 0, f"exact periodic recurrence residual nonzero: {err}")

        # Adversarial null: perturb constant coefficient -> must reject
        bad = list(res["annihilator"])
        bad[0] += Fraction(1, 16)
        bad_err = max_recurrence_residual(tuple(bad), trace)
        _require(bad_err > 0, "adversarial perturbed annihilator unexpectedly vanished")

    # Cell 8: Cartan-Dieudonne reflective DeltaNet (beta=2, unit keys k0.k1=3/5) == exact RoPE plane
    # X^2 - 2 cos(2 theta) X + 1 = X^2 + (14/25) X + 1 in arbitrary ambient dimension dk=12.
    k0 = [Fraction(1)] + [Fraction(0)] * (dk - 1)
    k1 = [Fraction(3, 5), Fraction(4, 5)] + [Fraction(0)] * (dk - 2)
    vs_rot = [[Fraction(i + 1, 4) for i in range(dv)], [Fraction(i - 2, 4) for i in range(dv)]]
    _check_householder_factor([k0, k1], [Fraction(2), Fraction(2)])
    rot_res = periodic_deltanet_annihilator([k0, k1], [Fraction(1), Fraction(1)], [Fraction(2), Fraction(2)])
    _require(rot_res["order"] == 3 and rot_res["ungated_collapsed"], "reflective P=2 order mismatch")
    _require(rot_res["reduced_charpoly"] == (Fraction(1), Fraction(14, 25), Fraction(1)),
             f"reflective P=2 failed exact RoPE charpoly identity: {rot_res['reduced_charpoly']}")
    rot_trace = exact_deltanet_cycle_trace(s0, [k0, k1], vs_rot, [Fraction(1), Fraction(1)],
                                           [Fraction(2), Fraction(2)], readout, query, 8)
    _require(max_recurrence_residual(rot_res["annihilator"], rot_trace) == 0,
             "reflective DeltaNet RoPE trace had nonzero residual")

    print(f"deltanet periodic recurrence: {len(cases) + 1}/{len(cases) + 1} exact-rational 72-dim cases PASS (incl. Cartan-Dieudonne reflective==RoPE, 0 residual)")
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)


import inspect as _inspect
import unittest as _unittest

class TestDeltanetPeriodicRecurrence(_unittest.TestCase):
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
