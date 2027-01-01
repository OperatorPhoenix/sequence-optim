"""Standalone `-I -P -B -O`-safe `unittest` suite for `sequence-optim` (`v0.1.0`).

Zero bare `assert`s; verifies all 5 Standing Cross-Library Requirements across all 6 flagship
Arena #13 families on strictly `numpy` + `verification-kernel` (`0` torch in clean venv).
"""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
from fractions import Fraction
import importlib
import io
import json
from pathlib import Path
import pkgutil
import sys
import tempfile
import unittest

import numpy as np
import verification_kernel as vk
import sequence_optim as so
from sequence_optim.cli import main as cli_main


class TestFiveRequirementsAndSixFamilies(unittest.TestCase):
    def test_all_twelve_flagship_certificates_and_negative_counterexamples(self) -> None:
        receipts = so.run_all_certificates()
        self.assertEqual(len(receipts), 12)
        for name, rec in receipts.items():
            so.verify_seq_receipt_integrity(rec)
            self.assertTrue(rec["holds"], name)
            self.assertEqual(rec["certificate_status"], "exact", name)
            self.assertEqual(rec["theorem_applicability"]["c14_contract_version"], "semantic_c14_v3", name)
            self.assertEqual(rec["theorem_applicability"]["applicability_status"], "unconditionally_applicable", name)

        # Three-level Doob separation: Astra Counterexample A (negative weights) & Counterexample B (non-zero mean)
        r_l1_a = so.certify_weighted_pythagorean_identity_exact([-1, 2], [[0, 1], [0, 0]])
        so.verify_seq_receipt_integrity(r_l1_a)
        self.assertTrue(r_l1_a["holds"])
        self.assertEqual(r_l1_a["summary"]["weighted_second_moment_total"], "-1")
        self.assertNotIn("var_total", r_l1_a["summary"])

        r_l2_a = so.certify_probabilistic_variance_decomposition_exact([-1, 2], [[0, 1], [0, 0]])
        so.verify_seq_receipt_integrity(r_l2_a)
        self.assertFalse(r_l2_a["holds"])
        self.assertEqual(r_l2_a["theorem_applicability"]["applicability_status"], "refuted")
        self.assertIsNone(r_l2_a["summary"]["var_total"])

        r_l2_b = so.certify_probabilistic_variance_decomposition_exact(["1/2", "1/2"], [[0, 1, 1], [0, 1, 1]])
        so.verify_seq_receipt_integrity(r_l2_b)
        self.assertFalse(r_l2_b["holds"])
        self.assertEqual(r_l2_b["theorem_applicability"]["applicability_status"], "refuted")
        self.assertEqual(r_l2_b["summary"]["centered_var_total"], "0")
        self.assertEqual(r_l2_b["summary"]["second_moment_total"], "1")

        # Level 3 Doob filtration: Counterexamples A/B refuted, omitted filtration unresolved, bad filtration refuted
        r_l3_a = so.certify_doob_martingale_variance_exact([-1, 2], [[0, 1], [0, 0]])
        self.assertFalse(r_l3_a["holds"])
        self.assertEqual(r_l3_a["theorem_applicability"]["applicability_status"], "refuted")
        self.assertIsNone(r_l3_a["summary"]["var_total"])

        r_l3_b = so.certify_doob_martingale_variance_exact(["1/2", "1/2"], [[0, 1, 1], [0, 1, 1]])
        self.assertFalse(r_l3_b["holds"])
        self.assertEqual(r_l3_b["theorem_applicability"]["applicability_status"], "refuted")
        self.assertEqual(r_l3_b["summary"]["centered_var_total"], "0")

        valid_M = [[Fraction(1, 2), Fraction(1), Fraction(1)], [Fraction(1, 2), Fraction(1), Fraction(1)], [Fraction(1, 2), Fraction(0), Fraction(0)], [Fraction(1, 2), Fraction(0), Fraction(0)]]
        r_l3_unr = so.certify_doob_martingale_variance_exact([Fraction(1, 4)] * 4, valid_M, prefix_filtration=None)
        so.verify_seq_receipt_integrity(r_l3_unr)
        self.assertFalse(r_l3_unr["holds"])
        self.assertEqual(r_l3_unr["theorem_applicability"]["applicability_status"], "unresolved")
        self.assertEqual(r_l3_unr["incompleteness_reasons"], ["unverified_hypothesis:prefix_filtration"])
        self.assertEqual(r_l3_unr["summary"]["highest_verified_level"], "probabilistic_variance_decomposition")

        r_l3_bad_filt = so.certify_doob_martingale_variance_exact([Fraction(1, 4)] * 4, valid_M, prefix_filtration=[[0, 0, 0], [0, 0, 1], [0, 0, 2], [0, 0, 3]])
        so.verify_seq_receipt_integrity(r_l3_bad_filt)
        self.assertFalse(r_l3_bad_filt["holds"])
        self.assertEqual(r_l3_bad_filt["theorem_applicability"]["applicability_status"], "refuted")

        # Condorcet DPO 2/3 dual RPS floors: 8/225 & sharper 1/18
        self.assertEqual(receipts["condorcet_dpo_rps_floor"]["summary"]["rpsPrefs"], "2/3")
        self.assertEqual(receipts["condorcet_dpo_rps_floor"]["summary"]["lower_bound"], "8/225")
        self.assertEqual(receipts["condorcet_dpo_rps_sharp_floor"]["summary"]["rpsPrefs"], "2/3")
        self.assertEqual(receipts["condorcet_dpo_rps_sharp_floor"]["summary"]["lower_bound"], "1/18")
        self.assertIsNotNone(receipts["condorcet_dpo_rps_sharp_floor"]["summary"]["nonpos_edge_index"])

        # Negative counterexamples across all 6 families
        r_dn_bad = so.certify_deltanet_unit_write_exact([Fraction(2), Fraction(0)], [Fraction(1)], [[Fraction(0), Fraction(0)]])
        so.verify_seq_receipt_integrity(r_dn_bad)
        self.assertFalse(r_dn_bad["holds"])
        self.assertEqual(r_dn_bad["theorem_applicability"]["applicability_status"], "refuted")

        r_ns_bad = so.certify_newton_schulz_basin_exact(Fraction(2))
        so.verify_seq_receipt_integrity(r_ns_bad)
        self.assertFalse(r_ns_bad["holds"])
        self.assertIn("hx3", r_ns_bad["theorem_applicability"]["falsified_hypotheses"])

        r_muon_bad = so.certify_muon_lora_second_order_cancel_exact(
            Fraction(1, 2),
            [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
            [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]],
            [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
            [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]],
        )
        so.verify_seq_receipt_integrity(r_muon_bad)
        self.assertFalse(r_muon_bad["holds"])
        self.assertIn("hPB", r_muon_bad["theorem_applicability"]["falsified_hypotheses"])

        r_ch_bad = so.certify_chinchilla_inference_feasibility_exact(6, 100, 2, 10, 5)
        so.verify_seq_receipt_integrity(r_ch_bad)
        self.assertFalse(r_ch_bad["holds"])
        self.assertIn("hfeas", r_ch_bad["theorem_applicability"]["falsified_hypotheses"])

        # Semantic C14 v2 4-state check on GRPO quadratic envelope (unresolved / conditional / refuted)
        scores = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)], [Fraction(1), Fraction(1)], [Fraction(-1), Fraction(2)]]
        g_ro = [Fraction(3), Fraction(-1)]
        r_none = so.certify_grpo_tsd_sum_rule_exact([1, 0, 1, 0], [2, 0, 4, 2], scores, g_ro, Fraction(1, 4), lip_grad_p=None, p0_ro=Fraction(1, 2))
        so.verify_seq_receipt_integrity(r_none)
        self.assertFalse(r_none["holds"])
        self.assertIsNone(r_none["summary"]["upper_bound"])

        r_unb = so.certify_grpo_tsd_sum_rule_exact([1, 0, 1, 0], [2, 0, 4, 2], scores, g_ro, Fraction(1, 4), lip_grad_p="unbounded")
        so.verify_seq_receipt_integrity(r_unb)
        self.assertFalse(r_unb["holds"])
        self.assertEqual(r_unb["summary"]["upper_bound"], "unbounded")

        r_unres = so.certify_grpo_tsd_sum_rule_exact([1, 0, 1, 0], [2, 0, 4, 2], scores, g_ro, Fraction(1, 4), lip_grad_p=Fraction(1))
        so.verify_seq_receipt_integrity(r_unres)
        self.assertFalse(r_unres["holds"])
        self.assertEqual(r_unres["theorem_applicability"]["applicability_status"], "unresolved")

        r_cond = so.certify_grpo_tsd_sum_rule_exact([1, 0, 1, 0], [2, 0, 4, 2], scores, g_ro, Fraction(1, 4), lip_grad_p=Fraction(1), assume_lip_hypotheses=True)
        so.verify_seq_receipt_integrity(r_cond)
        self.assertFalse(r_cond["holds"])
        self.assertTrue(r_cond["conditional_holds"])
        self.assertEqual(r_cond["certificate_status"], "conditional")
        self.assertEqual(r_cond["theorem_applicability"]["applicability_status"], "conditionally_applicable")

        r_ref = so.certify_grpo_tsd_sum_rule_exact([1, 0, 1, 0], [2, 0, 4, 2], scores, g_ro, Fraction(1, 4), lip_grad_p=Fraction(-1))
        so.verify_seq_receipt_integrity(r_ref)
        self.assertFalse(r_ref["holds"])
        self.assertEqual(r_ref["theorem_applicability"]["applicability_status"], "refuted")

    def test_resumable_tsd_exact_dyadic_no_float_drift_and_tamper_refusals(self) -> None:
        # Exact dyadic cancellation + extreme-scale steps (2^-54, 2^54, 1e308) -> zero sum-rule drift fresh & resumed!
        steps = [
            {"z": [1, 0], "rewards": [1.0, 2.0 ** -54], "scores_tr": [[1.0, 0.0], [0.0, 1.0]], "grad_ro": [1.0, 1.0], "eta": 1.0, "grpo_scale": 1.0},
            {"z": [1, 0], "rewards": [2.0 ** 54, 1.0], "scores_tr": [[1.0, 0.0], [0.0, 1.0]], "grad_ro": [1.0, -1.0], "eta": 1.0, "grpo_scale": 1.0},
            {"z": [1, 0], "rewards": [1e308, -1e308], "scores_tr": [[1.0, 0.0], [0.0, 1.0]], "grad_ro": [1.0, 1.0], "eta": 1.0, "grpo_scale": 1.0},
        ]
        fresh = so.audit_grpo_tsd_stream_resumable(steps, source_id="tsd-extreme")
        self.assertEqual(fresh["cum_sum_rule_err_exact"], "0")
        self.assertEqual(fresh["certificate_status"], "exact")

        snaps: list[dict] = []
        with self.assertRaises(TimeoutError):
            so.audit_grpo_tsd_stream_resumable(steps, source_id="tsd-extreme", stop_after_steps=1, checkpoint=lambda s: snaps.append(copy.deepcopy(s)))
        resumed = so.audit_grpo_tsd_stream_resumable(steps, source_id="tsd-extreme", resume=snaps[0])
        self.assertEqual(so.tsd_stream_result_digest(resumed), so.tsd_stream_result_digest(fresh))

        # Mutated input -> refused
        mut_steps = copy.deepcopy(steps)
        mut_steps[0]["rewards"][0] = 2.0
        with self.assertRaises(ValueError):
            so.audit_grpo_tsd_stream_resumable(mut_steps, source_id="tsd-extreme", resume=snaps[0])

        # Tampered checkpoint EVEN WITH recomputed digest -> refused by exact replay!
        bad_snap = copy.deepcopy(snaps[0])
        bad_snap["cum_S_hat_exact"] = "999"
        bad_snap["checkpoint_sha256"] = so.resumable_tsd._checkpoint_digest(bad_snap)
        with self.assertRaises(ValueError):
            so.audit_grpo_tsd_stream_resumable(steps, source_id="tsd-extreme", resume=bad_snap)

        # Nonfinite input -> refused fail-closed
        with self.assertRaises(ValueError):
            so.audit_grpo_tsd_stream_resumable([{"z": [1, 0], "rewards": [float("nan"), 0.0], "scores_tr": [[1.0], [0.0]], "grad_ro": [1.0]}])

    def test_cli_optional_torch_isolation_and_full_import_sweep(self) -> None:
        for argv in (["self-check"], ["inspect"], ["boundary"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            self.assertIsInstance(json.loads(buf.getvalue()), dict)

        imported = []
        for modinfo in pkgutil.walk_packages(so.__path__, prefix="sequence_optim."):
            if modinfo.name.endswith(".__main__"):
                continue
            importlib.import_module(modinfo.name)
            imported.append(modinfo.name)
        self.assertGreaterEqual(len(imported), 20)
        for forbidden in ("torch", "sympy", "scipy", "lightgbm", "economic_networks", "exact_numerics", "algebraic_inference", "relic_lenses"):
            self.assertNotIn(forbidden, sys.modules)
        self.assertFalse(any(m == "tools" or m.startswith("tools.") for m in sys.modules))


if __name__ == "__main__":
    unittest.main()
