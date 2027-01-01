#!/usr/bin/env python3
"""Standalone verification showcase for `sequence-optim` (`import sequence_optim as so`)."""
from __future__ import annotations

import json
from sequence_optim.cli import run_self_check


def main() -> int:
    rep = run_self_check()
    if rep["status"] != "PASS":
        raise RuntimeError(f"sequence-optim self-check failed: {rep}")
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
