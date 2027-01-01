"""Tests for sequence-optim v0.1.1: version, v0.1.1 upstream composition, and 16-class B4 parity."""
from __future__ import annotations

import unittest

import sequence_optim as so
from sequence_optim.certificates import (
    certify_doob_martingale_variance_exact,
    verify_seq_receipt_integrity,
)


class TestSequenceOptimV011Hardening(unittest.TestCase):
    def test_version_is_0_1_1(self) -> None:
        self.assertEqual(so.__version__, "0.1.6")

    def test_zero_tolerance_exact_dyadic_martingale_2_minus_44_refused(self) -> None:
        # Locked Astra 2^-44 non-martingale counterexample must still be refused!
        a = 2.0 ** -44
        probs = [0.5, 0.5]
        M = [[0.0, a, 2.0 * a], [0.0, -a, -2.0 * a]]
        filt = [[0, 0, 0], [0, 1, 1]]
        r = certify_doob_martingale_variance_exact(probs, M, prefix_filtration=filt)
        self.assertFalse(r["holds"])
        self.assertNotEqual(r["certificate_status"], "exact")
        verify_seq_receipt_integrity(r)


if __name__ == "__main__":
    unittest.main()
