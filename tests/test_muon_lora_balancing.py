"""Planted CPU ground-truth check for `MuonLoRABalancingBridge` (`_check_muon_lora_balancing.py`).

Pure Python stdlib + `numpy` ONLY (CPU-only, `ATLAS_NO_ORGANISM=1` clean, zero PyTorch,
zero downloads, `-O`-safe with zero bare `assert`s). Verifies 5 planted cells matching
`kernel/lean/AtlasTheory/Training/MuonSpectralNormGauge/MuonLoRABalancingBridge.lean` to `< 1e-12`:
  1. Cell 1 — Deterministic & weight-decayed `O(eta^2)` cancellation on rectangular `4 : 1` FFN
     matrices (`m = 32, r = 4, n = 8`), plus planted rank-deficient polar boundary witness.
  2. Cell 2 — Mini-batch stochastic `O(eta^2)` cancellation & concrete `4 : 1` FFN witness
     (`m = 4, r = 1, n = 1`, 8-sample isotropic zero-mean batch): Muon `0` expected defect vs.
     Euclidean SGD exact `3 eta^2 != 0` breaking drift.
  3. Cell 3 — Aligned SVD factor-gradient polar optimality (`G A^T`, `B^T G`), exact all-orders
     closed form `I(B_1, A_1) = R diag((sigma_B - sigma_A)(sigma_B + sigma_A - 2 eta)) R^T`, and
     balanced-init `GL(r)` optimality invariance across arbitrary `eta in R`.
  4. Cell 4 — Exact zero-weight-decay Frobenius dissipation identity, strict contraction across
     `0 < eta < min_k (sigma_{B,k} + sigma_{A,k})`, and planted overshoot adversary for
     `eta > max_k (sigma_{B,k} + sigma_{A,k})`.
  5. Cell 5 — One-step exact balance attainment (`sigma_B + sigma_A = 2 eta`) and rescue of the
     concrete `4 : 1` FFN Euclidean SGD equilibrium (`aspectOverhead 4 = 1 / 4`, `+25%` cost)
     back to exact balance in 1 step at `eta = 3 / 2`.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _gram_imbalance(B: np.ndarray, A: np.ndarray) -> np.ndarray:
    return B.T @ B - A @ A.T


def _frob_sq(M: np.ndarray) -> float:
    return float(np.sum(M * M))


def _lora_cost(B: np.ndarray, A: np.ndarray) -> float:
    return _frob_sq(B) + _frob_sq(A)


def _polar_factor(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def _random_semi_orth(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((rows, cols)), mode="reduced")
    return Q


def _cell_1_deterministic_second_order_cancel() -> dict[str, Any]:
    rng = np.random.default_rng(202612021)
    m, r, n = 32, 4, 8  # exact 4:1 FFN aspect ratio
    B = rng.standard_normal((m, r))
    A = rng.standard_normal((r, n))
    U_B = _random_semi_orth(rng, m, r)
    V_B = _random_semi_orth(rng, r, r)
    U_A = _random_semi_orth(rng, r, r)
    V_A = _random_semi_orth(rng, n, r)
    P_B = U_B @ V_B.T
    P_A = U_A @ V_A.T

    pb_gram_err = float(np.linalg.norm(P_B.T @ P_B - np.eye(r), ord="fro"))
    pa_gram_err = float(np.linalg.norm(P_A @ P_A.T - np.eye(r), ord="fro"))
    _require(pb_gram_err < 1e-13, f"P_B^T P_B != I_r: err={pb_gram_err}")
    _require(pa_gram_err < 1e-13, f"P_A P_A^T != I_r: err={pa_gram_err}")

    linear_term = B.T @ P_B + P_B.T @ B - A @ P_A.T - P_A @ A.T
    max_det_err = 0.0
    for eta in (-0.7, 0.15, 2.3):
        lhs = _gram_imbalance(B - eta * P_B, A - eta * P_A)
        rhs = _gram_imbalance(B, A) - eta * linear_term
        err = float(np.linalg.norm(lhs - rhs, ord="fro"))
        max_det_err = max(max_det_err, err)
    _require(max_det_err < 1e-12, f"Deterministic O(eta^2) cancel err={max_det_err}")

    # Weight-decayed cancellation check
    eta_wd, lam_wd = 0.35, 0.05
    B_wd = (1.0 - eta_wd * lam_wd) * B - eta_wd * P_B
    A_wd = (1.0 - eta_wd * lam_wd) * A - eta_wd * P_A
    lhs_wd = _gram_imbalance(B_wd, A_wd)
    rhs_wd = ((1.0 - eta_wd * lam_wd) ** 2) * _gram_imbalance(B, A) - (
        eta_wd * (1.0 - eta_wd * lam_wd)
    ) * linear_term
    wd_err = float(np.linalg.norm(lhs_wd - rhs_wd, ord="fro"))
    _require(wd_err < 1e-12, f"Weight-decayed O(eta^2) cancel err={wd_err}")

    # Planted adversary: rank-deficient polar factor P_B = diag(1, 0) vs P_A = I_2
    P_B_def = np.diag([1.0, 0.0])
    P_A_def = np.eye(2)
    eta_adv = 0.6
    imb_def = _gram_imbalance(-eta_adv * P_B_def, -eta_adv * P_A_def)
    def_entry_err = abs(float(imb_def[1, 1]) - (-(eta_adv**2)))
    _require(def_entry_err < 1e-14, f"Rank-deficient entry (1,1) mismatch: {def_entry_err}")
    _require(abs(float(imb_def[1, 1])) > 0.1, "Rank-deficient adversary unexpectedly cancelled")

    return {
        "max_det_cancel_err": max_det_err,
        "weight_decay_cancel_err": wd_err,
        "rank_deficient_entry_11": float(imb_def[1, 1]),
        "rank_deficient_entry_err": def_entry_err,
    }


def _cell_2_minibatch_and_4to1_sgd_vs_muon() -> dict[str, Any]:
    # Concrete 4:1 FFN witness matching Lean Section 4 (m=4, r=1, n=1)
    B = np.full((4, 1), 0.5, dtype=np.float64)
    A = np.ones((1, 1), dtype=np.float64)
    _require(float(np.linalg.norm(_gram_imbalance(B, A), ord="fro")) < 1e-14, "Initial witness not balanced")

    batch_G: list[np.ndarray] = []
    batch_PB: list[np.ndarray] = []
    batch_PA: list[np.ndarray] = []
    for k in range(4):
        for sgn in (1.0, -1.0):
            g = np.zeros((4, 1), dtype=np.float64)
            g[k, 0] = 2.0 * sgn
            pb = np.zeros((4, 1), dtype=np.float64)
            pb[k, 0] = sgn
            pa = np.array([[sgn]], dtype=np.float64)
            # Verify polar factors match exact factor gradients G A^T and B^T G
            _require(float(np.linalg.norm(g @ A.T - 2.0 * pb, ord="fro")) < 1e-14, "G_B polar mismatch")
            _require(float(np.linalg.norm(B.T @ g - pa, ord="fro")) < 1e-14, "G_A polar mismatch")
            batch_G.append(g)
            batch_PB.append(pb)
            batch_PA.append(pa)

    p = 1.0 / 8.0
    Gbar = sum(p * g for g in batch_G)
    CovR = sum(p * ((g - Gbar).T @ (g - Gbar)) for g in batch_G)
    CovL = sum(p * ((g - Gbar) @ (g - Gbar).T) for g in batch_G)
    _require(float(np.linalg.norm(Gbar, ord="fro")) < 1e-14, "Mini-batch mean not zero")
    _require(float(np.linalg.norm(CovR - 4.0 * np.eye(1), ord="fro")) < 1e-14, "Cov_R != 4 I_1")
    _require(float(np.linalg.norm(CovL - np.eye(4), ord="fro")) < 1e-14, "Cov_L != I_4")

    max_muon_4to1_err = 0.0
    max_sgd_4to1_err = 0.0
    for eta in (0.1, 0.5, 1.7):
        exp_muon = sum(
            p * _gram_imbalance(B - eta * pb, A - eta * pa) for pb, pa in zip(batch_PB, batch_PA)
        )
        exp_sgd = sum(
            p * _gram_imbalance(B - eta * (g @ A.T), A - eta * (B.T @ g)) for g in batch_G
        )
        max_muon_4to1_err = max(max_muon_4to1_err, float(np.linalg.norm(exp_muon, ord="fro")))
        max_sgd_4to1_err = max(
            max_sgd_4to1_err, float(np.linalg.norm(exp_sgd - (3.0 * eta * eta) * np.eye(1), ord="fro"))
        )
        _require(float(exp_sgd[0, 0]) > 0.0, f"SGD failed to break balance at eta={eta}")
    _require(max_muon_4to1_err < 1e-14, f"Muon 4:1 expected imbalance err={max_muon_4to1_err}")
    _require(max_sgd_4to1_err < 1e-14, f"SGD 4:1 expected imbalance err={max_sgd_4to1_err}")

    # High-dimensional rectangular 32x4x8 mini-batch checks (general & zero-mean)
    rng = np.random.default_rng(202612022)
    m, r, n = 32, 4, 8
    B_hd = rng.standard_normal((m, r))
    A_hd = rng.standard_normal((r, n))
    K = 8
    probs = rng.dirichlet(np.ones(K))
    PBs = [_random_semi_orth(rng, m, r) @ _random_semi_orth(rng, r, r).T for _ in range(K)]
    PAs = [_random_semi_orth(rng, r, r) @ _random_semi_orth(rng, n, r).T for _ in range(K)]
    PB_bar = sum(w * pb for w, pb in zip(probs, PBs))
    PA_bar = sum(w * pa for w, pa in zip(probs, PAs))
    eta_hd = 0.42
    lhs_hd = sum(
        w * _gram_imbalance(B_hd - eta_hd * pb, A_hd - eta_hd * pa)
        for w, pb, pa in zip(probs, PBs, PAs)
    )
    rhs_hd = _gram_imbalance(B_hd, A_hd) - eta_hd * (
        B_hd.T @ PB_bar + PB_bar.T @ B_hd - A_hd @ PA_bar.T - PA_bar @ A_hd.T
    )
    hd_general_err = float(np.linalg.norm(lhs_hd - rhs_hd, ord="fro"))
    _require(hd_general_err < 1e-12, f"High-dim mini-batch expected err={hd_general_err}")

    # Paired zero-mean high-dim mini-batch (16 samples)
    PBs_zm = PBs + [-pb for pb in PBs]
    PAs_zm = PAs + [-pa for pa in PAs]
    w_zm = 1.0 / len(PBs_zm)
    lhs_zm = sum(
        w_zm * _gram_imbalance(B_hd - eta_hd * pb, A_hd - eta_hd * pa)
        for pb, pa in zip(PBs_zm, PAs_zm)
    )
    hd_zm_err = float(np.linalg.norm(lhs_zm - _gram_imbalance(B_hd, A_hd), ord="fro"))
    _require(hd_zm_err < 1e-12, f"High-dim zero-mean invariance err={hd_zm_err}")

    return {
        "ffn4to1_muon_expected_err": max_muon_4to1_err,
        "ffn4to1_sgd_3eta2_err": max_sgd_4to1_err,
        "hd_minibatch_general_err": hd_general_err,
        "hd_minibatch_zero_mean_err": hd_zm_err,
    }


def _cell_3_aligned_svd_closed_form_and_balanced_opt() -> dict[str, Any]:
    rng = np.random.default_rng(202612023)
    m, r, n = 32, 4, 8
    U_B = _random_semi_orth(rng, m, r)
    V_A = _random_semi_orth(rng, n, r)
    R = _random_semi_orth(rng, r, r)
    sig_B = np.array([3.2, 2.4, 1.7, 0.9], dtype=np.float64)
    sig_A = np.array([1.1, 1.8, 0.5, 1.4], dtype=np.float64)
    sig_G = np.array([0.8, 1.5, 2.1, 0.4], dtype=np.float64)

    B = U_B @ np.diag(sig_B) @ R.T
    A = R @ np.diag(sig_A) @ V_A.T
    G = U_B @ np.diag(sig_G) @ V_A.T
    P_B = U_B @ R.T
    P_A = R @ V_A.T

    # Check aligned factor gradients and their exact polar factors
    gradB_err = float(np.linalg.norm(G @ A.T - U_B @ np.diag(sig_G * sig_A) @ R.T, ord="fro"))
    gradA_err = float(np.linalg.norm(B.T @ G - R @ np.diag(sig_B * sig_G) @ V_A.T, ord="fro"))
    polarB_err = float(np.linalg.norm(_polar_factor(G @ A.T) - P_B, ord="fro"))
    polarA_err = float(np.linalg.norm(_polar_factor(B.T @ G) - P_A, ord="fro"))
    _require(gradB_err < 1e-12 and gradA_err < 1e-12, f"Aligned grad err=({gradB_err},{gradA_err})")
    _require(polarB_err < 1e-12 and polarA_err < 1e-12, f"Polar factor err=({polarB_err},{polarA_err})")

    # All-orders closed form across arbitrary eta (including negative and large eta)
    max_closed_err = 0.0
    for eta in (-1.3, 0.25, 2.7):
        I1 = _gram_imbalance(B - eta * P_B, A - eta * P_A)
        diag_expected = (sig_B - sig_A) * (sig_B + sig_A - 2.0 * eta)
        I1_expected = R @ np.diag(diag_expected) @ R.T
        max_closed_err = max(max_closed_err, float(np.linalg.norm(I1 - I1_expected, ord="fro")))
    _require(max_closed_err < 1e-12, f"All-orders SVD closed form err={max_closed_err}")

    # Balanced initialization invariance across all eta + GL(r) global optimality
    B_bal = U_B @ np.diag(sig_B) @ R.T
    A_bal = R @ np.diag(sig_B) @ V_A.T
    max_bal_err = 0.0
    min_gl_surplus = float("inf")
    for eta in (-2.5, 0.0, 0.75, 4.1):
        B1 = B_bal - eta * P_B
        A1 = A_bal - eta * P_A
        max_bal_err = max(max_bal_err, float(np.linalg.norm(_gram_imbalance(B1, A1), ord="fro")))
        G_gl = np.eye(r) + 0.35 * rng.standard_normal((r, r))
        surplus = _lora_cost(B1 @ G_gl, np.linalg.inv(G_gl) @ A1) - _lora_cost(B1, A1)
        min_gl_surplus = min(min_gl_surplus, surplus)
    _require(max_bal_err < 1e-12, f"Balanced invariance err={max_bal_err}")
    _require(min_gl_surplus >= -1e-12, f"GL(r) optimality violated: min_surplus={min_gl_surplus}")

    return {
        "aligned_polarB_err": polarB_err,
        "aligned_polarA_err": polarA_err,
        "max_all_orders_closed_err": max_closed_err,
        "max_balanced_invariance_err": max_bal_err,
        "min_gl_surplus": min_gl_surplus,
    }


def _cell_4_dissipation_contraction_and_overshoot() -> dict[str, Any]:
    rng = np.random.default_rng(202612024)
    m, r, n = 32, 4, 8
    U_B = _random_semi_orth(rng, m, r)
    V_A = _random_semi_orth(rng, n, r)
    R = _random_semi_orth(rng, r, r)
    sig_B = np.array([3.0, 2.5, 1.8, 1.2], dtype=np.float64)
    sig_A = np.array([1.0, 1.5, 0.6, 0.8], dtype=np.float64)  # min sum = 2.0, max sum = 4.0

    B = U_B @ np.diag(sig_B) @ R.T
    A = R @ np.diag(sig_A) @ V_A.T
    P_B = U_B @ R.T
    P_A = R @ V_A.T

    f0 = _frob_sq(_gram_imbalance(B, A))
    max_diss_err = 0.0
    contraction_ratios: dict[str, float] = {}
    for eta in (0.1, 0.5, 1.0, 1.9):
        f1 = _frob_sq(_gram_imbalance(B - eta * P_B, A - eta * P_A))
        diss_formula = float(np.sum(4.0 * eta * (sig_B + sig_A - eta) * ((sig_B - sig_A) ** 2)))
        max_diss_err = max(max_diss_err, abs((f0 - f1) - diss_formula))
        _require(f1 < f0, f"Expected strict contraction at eta={eta}, got f1={f1} >= f0={f0}")
        contraction_ratios[f"eta_{eta}"] = f1 / f0
    _require(max_diss_err < 1e-12, f"Dissipation identity err={max_diss_err}")

    # Planted overshoot adversary: eta = 5.0 > max(sig_B + sig_A) = 4.0 must strictly increase imbalance
    eta_over = 5.0
    f_over = _frob_sq(_gram_imbalance(B - eta_over * P_B, A - eta_over * P_A))
    diss_over = float(np.sum(4.0 * eta_over * (sig_B + sig_A - eta_over) * ((sig_B - sig_A) ** 2)))
    over_err = abs((f0 - f_over) - diss_over)
    _require(over_err < 1e-11, f"Overshoot dissipation identity err={over_err}")
    _require(f_over > f0, f"Overshoot boundary failed: f_over={f_over} <= f0={f0}")

    return {
        "initial_frob_sq": f0,
        "max_dissipation_err": max_diss_err,
        "contraction_ratios": contraction_ratios,
        "overshoot_eta_5_frob_sq": f_over,
        "overshoot_ratio": f_over / f0,
    }


def _cell_5_one_step_balance_and_4to1_rescue() -> dict[str, Any]:
    # Multi-mode rank-4 uniform-sum 1-step exact balance
    rng = np.random.default_rng(202612025)
    m, r, n = 32, 4, 8
    U_B = _random_semi_orth(rng, m, r)
    V_A = _random_semi_orth(rng, n, r)
    R = _random_semi_orth(rng, r, r)
    sig_B = np.array([3.5, 2.8, 2.2, 1.5], dtype=np.float64)
    sig_A = 4.0 - sig_B  # uniform sum = 4.0 => exact balance at eta = 2.0
    B = U_B @ np.diag(sig_B) @ R.T
    A = R @ np.diag(sig_A) @ V_A.T
    P_B = U_B @ R.T
    P_A = R @ V_A.T

    B1 = B - 2.0 * P_B
    A1 = A - 2.0 * P_A
    one_step_r4_err = float(np.linalg.norm(_gram_imbalance(B1, A1), ord="fro"))
    _require(one_step_r4_err < 1e-12, f"Rank-4 1-step exact balance err={one_step_r4_err}")

    # Concrete 4:1 FFN SGD equilibrium rescue matching Lean ffn4to1EqB
    B_eq = np.array([[2.0], [0.0], [0.0], [0.0]], dtype=np.float64)
    A_eq = np.array([[1.0]], dtype=np.float64)
    U_eq = np.array([[1.0], [0.0], [0.0], [0.0]], dtype=np.float64)

    eq_err = float(np.linalg.norm(1.0 * (B_eq.T @ B_eq) - 4.0 * (A_eq @ A_eq.T), ord="fro"))
    _require(eq_err < 1e-14, f"4:1 SGD equilibrium check err={eq_err}")
    s_opt = 1.0 / math.sqrt(2.0)
    cost_eq = _lora_cost(B_eq, A_eq)
    cost_opt = _lora_cost(s_opt * B_eq, (1.0 / s_opt) * A_eq)
    rel_overhead = (cost_eq - cost_opt) / cost_opt
    _require(abs(rel_overhead - 0.25) < 1e-14, f"Expected aspectOverhead 4 = 0.25, got {rel_overhead}")

    # Open interval (0, 3) strict contraction + exact 1-step balance at eta = 3/2
    f_eq0 = _frob_sq(_gram_imbalance(B_eq, A_eq))
    for eta in (0.25, 0.75, 1.5, 2.5):
        f_step = _frob_sq(_gram_imbalance(B_eq - eta * U_eq, A_eq - eta * np.ones((1, 1))))
        _require(f_step < f_eq0, f"4:1 rescue failed strict contraction at eta={eta}")
    rescue_err = float(
        np.linalg.norm(_gram_imbalance(B_eq - 1.5 * U_eq, A_eq - 1.5 * np.ones((1, 1))), ord="fro")
    )
    _require(rescue_err < 1e-14, f"4:1 1-step rescue err={rescue_err}")

    return {
        "rank4_one_step_balance_err": one_step_r4_err,
        "ffn4to1_sgd_cost": cost_eq,
        "ffn4to1_balanced_opt_cost": cost_opt,
        "ffn4to1_sgd_aspect_overhead": rel_overhead,
        "ffn4to1_muon_one_step_rescue_err": rescue_err,
    }


def check() -> dict[str, Any]:
    return {
        "status": "PASS",
        "cell_1_deterministic_second_order_cancel": _cell_1_deterministic_second_order_cancel(),
        "cell_2_minibatch_and_4to1_sgd_vs_muon": _cell_2_minibatch_and_4to1_sgd_vs_muon(),
        "cell_3_aligned_svd_closed_form": _cell_3_aligned_svd_closed_form_and_balanced_opt(),
        "cell_4_dissipation_and_overshoot": _cell_4_dissipation_contraction_and_overshoot(),
        "cell_5_one_step_balance_and_4to1_rescue": _cell_5_one_step_balance_and_4to1_rescue(),
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))


import inspect as _inspect
import unittest as _unittest

class TestMuonLoraBalancing(_unittest.TestCase):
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
