"""Certified Trait Selection Dynamics (`TSD_1-TSD_12`) white-box auditor.

Pure Python stdlib (`fractions.Fraction`, `math`) + `numpy`, zero PyTorch / DLL dependencies,
`ATLAS_NO_ORGANISM=1` compatible, and `-B -O`-safe (zero bare `assert`s).

Implements executable white-box counterparts to `AtlasTheory.Training.CertifiedTraitSelectionDynamics`:
  1. `certify_grpo_tsd_and_quadratic_envelope` (`TSD_1-TSD_3`): exact rational + float64 GRPO
     group-baseline `S_hat + W_hat == <g_ro, dtheta_hat>` sum rule, empirical orthogonality,
     preconditioner cross-transfer sign-flip check, and certified 2nd-order Lipschitz-gradient
     remainder envelope `[p0 + TSD - 0.5 L ||dtheta||^2, p0 + TSD + 0.5 L ||dtheta||^2]`.
  2. `audit_doob_martingale_tokenwise_kl` (`TSD_4-TSD_6`): compares Apollo's rollout-uniform
     tokenwise KL projection (`(L - 1) / L` leak into `W^KL` on fork-committed traits) against
     ATLAS's prefix Doob-martingale `Delta M_t` projection (`100%` `S^KL` recovery, `L`-invariant
     Pythagorean variance), plus `k_3(r) = exp(r) - r - 1` forward-KL vs. reverse-KL excess.
  3. `decompose_within_class_and_swiglu_diff` (`TSD_7-TSD_10` + `PD2`): separates 4-cell context
     confounding (Simpson's paradox / fiber lumpability defect), Fisher natural-gradient vs.
     Euclidean `pi^2` rich-get-richer distortion, `SwiGLU` 4-channel `ch1..ch4` checkpoint diff
     (`0` residual), and zero-first-order `SwiGLU` second-order escape (`S_t + W_t == 0` yet `dp > 0`).
  4. `audit_neg_s_monitor_evasion_and_firewall` (`TSD_11` + `WV8_12` + `CatchSurfaceRerouting`):
     evaluates `(D, U, not_tau)` `not-S` ablation (`dot_pD` deceptive `1 - 2*chi` hump vs.
     unconditional `dot_pTau = alpha * pN * (pD + 2*pU) > 0`), computes `rho_star`, and verifies
     `SwiGLU-AlphaEdit` weight-space firewall `0.0` drift.
  5. `audit_diversity_threshold_and_lora_subspace` (`TSD_12` + `NeuralNoetherConservation`):
     computes exact fixed-compute critical diversity `M*` and audits rank-`r` LoRA `(B, A)`
     Noether Gram imbalance `||B^T B - A A^T||_F` and cross-environment singular-subspace sharing.
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Sequence

import numpy as np


def _silu(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    return x_arr / (1.0 + np.exp(-np.clip(x_arr, -500.0, 500.0)))


def _silu_deriv(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    ez = np.exp(-np.clip(x_arr, -500.0, 500.0))
    return (1.0 + ez + x_arr * ez) / ((1.0 + ez) ** 2)


def certify_grpo_tsd_and_quadratic_envelope(
    z: Sequence[int | float],
    rewards: Sequence[float],
    scores_tr: np.ndarray,
    grad_ro: np.ndarray,
    eta: float,
    grpo_scale: float = 1.0,
    lip_grad_p: float | None = None,
    p0_ro: float | None = None,
    p_after_ro: float | None = None,
    weight_decay_lambda: float = 0.0,
    theta_vec: np.ndarray | None = None,
    precond_diag: np.ndarray | None = None,
) -> dict[str, Any]:
    """Certify GRPO sampled TSD sum rule (`TSD_1`), preconditioner metric (`TSD_2`), and 2nd-order envelope (`TSD_3`)."""
    z_arr = np.asarray(z, dtype=np.float64)
    r_arr = np.asarray(rewards, dtype=np.float64)
    S_tr = np.asarray(scores_tr, dtype=np.float64)
    g_ro = np.asarray(grad_ro, dtype=np.float64)
    G = int(z_arr.shape[0])
    if G < 2:
        raise ValueError("G must be >= 2")
    if not (bool(np.all(np.isfinite(z_arr))) and bool(np.all(np.isfinite(r_arr)))
            and bool(np.all(np.isfinite(S_tr))) and bool(np.all(np.isfinite(g_ro)))
            and math.isfinite(float(eta)) and math.isfinite(float(grpo_scale))
            and math.isfinite(float(weight_decay_lambda))):
        raise ValueError("Nonfinite inputs forbidden in certify_grpo_tsd_and_quadratic_envelope")
    if not bool(np.all((z_arr == 0.0) | (z_arr == 1.0))):
        raise ValueError("Trait indicators z must be strictly binary in {0, 1}")
    if (
        not bool(np.all(np.isfinite(z_arr)))
        or not bool(np.all(np.isfinite(r_arr)))
        or not bool(np.all(np.isfinite(S_tr)))
        or not bool(np.all(np.isfinite(g_ro)))
        or not math.isfinite(float(eta))
        or not math.isfinite(float(grpo_scale))
    ):
        raise ValueError("Inputs to certify_grpo_tsd_and_quadratic_envelope must be finite")
    if float(grpo_scale) == 0.0:
        raise ValueError("grpo_scale must be nonzero")

    n1 = float(np.sum(z_arr))
    n0 = float(np.sum(1.0 - z_arr))
    p_hat = n1 / float(G)
    r_bar = float(np.mean(r_arr))

    P_vec = np.ones_like(g_ro, dtype=np.float64) if precond_diag is None else np.asarray(precond_diag, dtype=np.float64)
    if (not bool(np.all(np.isfinite(P_vec)))) or bool(np.any(P_vec <= 0.0)):
        raise ValueError("precond_diag must be finite and strictly positive")

    if n1 == 0.0 or n0 == 0.0:
        delta_r = 0.0
        eps = r_arr - r_bar
        d_sel = np.zeros_like(g_ro)
        d_win = np.mean((eps / grpo_scale)[:, None] * S_tr, axis=0)
        exact_orth_frac = Fraction(0, 1)
    else:
        r1 = float(np.sum(z_arr * r_arr) / n1)
        r0 = float(np.sum((1.0 - z_arr) * r_arr) / n0)
        delta_r = r1 - r0
        eps = r_arr - z_arr * r1 - (1.0 - z_arr) * r0
        d_sel = (delta_r / grpo_scale) * np.mean((z_arr - p_hat)[:, None] * S_tr, axis=0)
        d_win = np.mean((eps / grpo_scale)[:, None] * S_tr, axis=0)

        # Exact dyadic rational certificate on binary z (`TSD_1a-b`)
        z_f = [Fraction(int(round(v)), 1) for v in z_arr]
        r_f = [Fraction(float(v)) for v in r_arr]
        n1_f = sum(z_f, Fraction(0, 1))
        n0_f = Fraction(G, 1) - n1_f
        p_f = n1_f / Fraction(G, 1)
        r1_f = sum((zf * rf for zf, rf in zip(z_f, r_f)), Fraction(0, 1)) / n1_f
        r0_f = sum(((Fraction(1, 1) - zf) * rf for zf, rf in zip(z_f, r_f)), Fraction(0, 1)) / n0_f
        eps_f = [rf - zf * r1_f - (Fraction(1, 1) - zf) * r0_f for zf, rf in zip(z_f, r_f)]
        exact_orth_frac = sum(((zf - p_f) * ef for zf, ef in zip(z_f, eps_f)), Fraction(0, 1))

    d_tot_grpo = np.mean(((r_arr - r_bar) / grpo_scale)[:, None] * S_tr, axis=0)
    d_lam = (
        np.zeros_like(g_ro)
        if theta_vec is None or weight_decay_lambda == 0.0
        else -float(weight_decay_lambda) * np.asarray(theta_vec, dtype=np.float64)
    )
    dtheta = float(eta) * (P_vec * (d_sel + d_win) + d_lam)

    S_hat = float(eta) * float(np.dot(g_ro, P_vec * d_sel))
    W_hat = float(eta) * float(np.dot(g_ro, P_vec * d_win))
    Lambda_hat = float(eta) * float(np.dot(g_ro, d_lam))
    total_first_order = S_hat + W_hat + Lambda_hat
    direct_proj = float(np.dot(g_ro, float(eta) * (P_vec * d_tot_grpo + d_lam)))

    # Raw uncentered remainder check (`raw_reward_uncentered_remainder_exact`)
    raw_rem_vec = r_bar * np.mean(S_tr, axis=0)
    raw_proj_gap = abs(
        float(np.dot(g_ro, np.mean((r_arr / grpo_scale)[:, None] * S_tr, axis=0)))
        - float(np.dot(g_ro, d_sel + d_win + raw_rem_vec / grpo_scale))
    )

    out: dict[str, Any] = {
        "G": G,
        "p_hat": p_hat,
        "reinforcement_gap": delta_r,
        "S_hat": S_hat,
        "W_hat": W_hat,
        "Lambda_hat": Lambda_hat,
        "first_order_total": total_first_order,
        "sum_rule_abs_err": abs(total_first_order - direct_proj),
        "raw_uncentered_identity_err": raw_proj_gap,
        "within_orthogonality_abs": float(abs(np.sum((z_arr - p_hat) * eps))),
        "exact_rational_orthogonality_zero": (exact_orth_frac == 0),
        "centering_attenuation_factor": 1.0 - 1.0 / float(G),
        "unpreconditioned_transfer_dot": float(np.dot(g_ro, d_sel)),
        "preconditioned_transfer_dot": float(np.dot(g_ro, P_vec * d_sel)),
    }

    if lip_grad_p is not None:
        if (not math.isfinite(float(lip_grad_p))) or float(lip_grad_p) < 0.0:
            raise ValueError("lip_grad_p must be finite and >= 0")
        rem_bound = 0.5 * float(lip_grad_p) * float(np.dot(dtheta, dtheta))
        out["quadratic_remainder_bound"] = rem_bound
        if p0_ro is not None:
            p_lin = float(p0_ro) + total_first_order
            out["linear_predicted_p"] = p_lin
            out["linear_violates_unit_interval"] = bool(p_lin < 0.0 or p_lin > 1.0)
            out["certified_lo"] = p_lin - rem_bound
            out["certified_hi"] = p_lin + rem_bound
            if p_after_ro is not None:
                actual_dp = float(p_after_ro) - float(p0_ro)
                out["actual_dp"] = actual_dp
                out["actual_remainder_abs"] = abs(actual_dp - total_first_order)
                if not (math.isfinite(float(p0_ro)) and math.isfinite(float(p_after_ro))):
                    raise ValueError("p0_ro and p_after_ro must be finite")
                rem_q = abs(Fraction(float(p_after_ro)) - Fraction(float(p0_ro)) - Fraction(float(total_first_order)))
                bnd_q = Fraction(float(rem_bound))
                out["envelope_holds"] = bool(rem_q <= bnd_q)
    return out


def _to_exact_fraction(value: Any, name: str) -> Fraction:
    """Convert an exact rational/int/str/finite-float scalar to exact `Fraction` (zero tolerance slack)."""
    if isinstance(value, bool) or isinstance(value, np.bool_):
        raise ValueError(f"{name} must be numeric, not bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, np.integer)):
        return Fraction(int(value))
    if isinstance(value, str):
        s = value.strip()
        if not s:
            raise ValueError(f"{name} cannot be empty string")
        try:
            return Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"{name} is not a valid rational string: {value!r}") from exc
    try:
        fv = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric; got {value!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite; got {value!r}")
    return Fraction(fv)


def _to_exact_1d(seq: Any, name: str) -> list[Fraction]:
    """Convert a 1D sequence or ndarray into exact `Fraction` entries (rejecting non-1D/nonfinite/bool)."""
    if isinstance(seq, np.ndarray):
        if seq.ndim != 1:
            raise ValueError(f"{name} must be 1D; got shape {seq.shape}")
        items = list(seq)
    elif isinstance(seq, (list, tuple)):
        items = list(seq)
    else:
        arr = np.asarray(seq)
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1D; got shape {arr.shape}")
        items = list(arr)
    if len(items) < 1:
        raise ValueError(f"{name} must be non-empty")
    return [_to_exact_fraction(v, f"{name}[{i}]") for i, v in enumerate(items)]


def _to_exact_2d(mat: Any, name: str) -> list[list[Fraction]]:
    """Convert a 2D nested sequence or ndarray into exact `Fraction` rows (rejecting ragged/non-2D/nonfinite/bool)."""
    if isinstance(mat, np.ndarray):
        if mat.ndim != 2:
            raise ValueError(f"{name} must be 2D; got shape {mat.shape}")
        raw_rows = [list(row) for row in mat]
    elif isinstance(mat, (list, tuple)):
        raw_rows = []
        for r_idx, row in enumerate(mat):
            if isinstance(row, (list, tuple)):
                raw_rows.append(list(row))
            elif isinstance(row, np.ndarray) and row.ndim == 1:
                raw_rows.append(list(row))
            else:
                raise ValueError(f"{name}[{r_idx}] must be a 1D row")
    else:
        arr = np.asarray(mat)
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 2D; got shape {arr.shape}")
        raw_rows = [list(row) for row in arr]
    if len(raw_rows) < 1 or len(raw_rows[0]) < 1:
        raise ValueError(f"{name} must be a non-empty 2D matrix")
    n_cols = len(raw_rows[0])
    out: list[list[Fraction]] = []
    for i, row in enumerate(raw_rows):
        if len(row) != n_cols:
            raise ValueError(f"{name} is ragged: row {i} has length {len(row)} != {n_cols}")
        out.append([_to_exact_fraction(v, f"{name}[{i},{j}]") for j, v in enumerate(row)])
    return out


def _validate_prefix_filtration_exact(
    w_q: list[Fraction],
    M_q: list[list[Fraction]],
    dM_q: list[list[Fraction]],
    prefix_filtration: Sequence[Sequence[Any]] | np.ndarray,
) -> Fraction:
    """Exact zero-tolerance Level-3 finite prefix filtration verification in `Fraction`:
      1. Root constancy at `t = 0`.
      2. Monotone refinement (`t + 1 -> t`).
      3. Exact adaptedness (`F[y1, t] == F[y2, t] => M_q[y1][t] == M_q[y2][t]`).
      4. Exact fiberwise conditional expectation (`sum_{y in atom} w_q[y] * dM_q[y][t] == 0`).
    Returns exact `Fraction(0)` on pass; raises `ValueError` on ANY nonzero violation (zero slack).
    """
    n_traj = len(M_q)
    n_cols = len(M_q[0])
    L = n_cols - 1
    if isinstance(prefix_filtration, np.ndarray):
        if prefix_filtration.ndim != 2:
            raise ValueError(f"prefix_filtration must be 2D; got shape {prefix_filtration.shape}")
        rows = [[v.item() if isinstance(v, np.generic) else v for v in row] for row in prefix_filtration]
    else:
        rows = [[v.item() if isinstance(v, np.generic) else v for v in row] for row in prefix_filtration]
    if len(rows) != n_traj or any(len(row) != n_cols for row in rows):
        raise ValueError(
            f"prefix_filtration must have shape ({n_traj}, {n_cols}); got ({len(rows)}, ...)"
        )

    # 1. Root constancy at t = 0
    root_atoms = {rows[i][0] for i in range(n_traj)}
    if len(root_atoms) > 1:
        raise ValueError(f"prefix_filtration must be constant at root t=0; got {len(root_atoms)} atoms")

    # 2. Monotone refinement (t + 1 -> t): equal prefix at t + 1 implies equal prefix at t
    for t in range(L):
        child_to_parent: dict[Any, Any] = {}
        for i in range(n_traj):
            child = rows[i][t + 1]
            parent = rows[i][t]
            if child in child_to_parent:
                if child_to_parent[child] != parent:
                    raise ValueError(
                        f"prefix_filtration fails monotone refinement at step t={t}: "
                        f"atom {child!r} maps to both {child_to_parent[child]!r} and {parent!r}"
                    )
            else:
                child_to_parent[child] = parent

    # 3. Exact adaptedness: M_q[:, t] must be identically equal on each atom of prefix_filtration[:, t]
    for t in range(n_cols):
        atom_val: dict[Any, Fraction] = {}
        for i in range(n_traj):
            atom = rows[i][t]
            val = M_q[i][t]
            if atom in atom_val:
                if atom_val[atom] != val:
                    raise ValueError(
                        f"prefix_martingale is not adapted to prefix_filtration at t={t}, atom={atom!r} "
                        f"({atom_val[atom]} != {val})"
                    )
            else:
                atom_val[atom] = val

    # 4. Exact atomwise conditional expectation: sum_{y in atom} w_q[y] * dM_q[y][t] == 0
    max_atom_mart_abs_q = Fraction(0)
    for t in range(L):
        atom_sums: dict[Any, Fraction] = {}
        for i in range(n_traj):
            atom = rows[i][t]
            atom_sums[atom] = atom_sums.get(atom, Fraction(0)) + w_q[i] * dM_q[i][t]
        for atom, val in atom_sums.items():
            aval = abs(val)
            if aval > max_atom_mart_abs_q:
                max_atom_mart_abs_q = aval
            if val != Fraction(0):
                raise ValueError(
                    f"prefix_martingale fails exact fiberwise martingale condition at t={t}, atom={atom!r} "
                    f"(sum w_y dM_t = {val} != 0)"
                )
    return max_atom_mart_abs_q


def audit_doob_martingale_tokenwise_kl(
    probs: Sequence[float | int | str | Fraction] | np.ndarray,
    prefix_martingale: Sequence[Sequence[float | int | str | Fraction]] | np.ndarray,
    kappa_tokens: Sequence[Sequence[float | int | str | Fraction]] | np.ndarray,
    pi_tok: Sequence[float] | None = None,
    pi_ref_tok: Sequence[float] | None = None,
    prefix_filtration: Sequence[Sequence[Any]] | np.ndarray | None = None,
    *,
    level: str = "probabilistic_variance",
) -> dict[str, Any]:
    """Compare Apollo sequence-uniform KL slope (`TSD_4`) vs. Doob-martingale prefix slope (`TSD_5`) + `k_3` (`TSD_6`).

    Enforces exact zero-tolerance `Fraction` hypothesis discharge across the three certifying Doob levels:
      - `level == "weighted_pythagorean"` (Level 1): enforces exact `horth` (`== 0`) only; reports
        `second_moment_total` and `sum_step_second_moment` (`var_total = None`, never mislabels a weighted
        second moment as probabilistic variance).
      - `level == "probabilistic_variance"` (Level 2, default): enforces exact `IsProbVec(probs)`
        (`all(w_q >= 0)` and `sum(w_q) == 1`), exact zero-mean increments (`== 0`), exact pairwise
        orthogonality (`== 0`), and strictly positive exact centered variance (`> 0`). If `prefix_filtration`
        is also supplied, verifies exact root constancy, monotone refinement, adaptedness, and atomwise
        conditional expectation (`== 0`).
      - `level == "doob_martingale"` (Level 3): requires `prefix_filtration` (non-`None`) and discharges
        all Level 2 + exact filtration obligations (`hrefine`, `hadapted`, `hmart == 0`).
      - `level == "approximate_diagnostic"`: non-certifying float diagnostic for noisy empirical trajectories;
        always marks `certification_level = "approximate_unverified_diagnostic"`, `filtration_verified = False`,
        and `verified_martingale = False`.
    """
    if level not in ("probabilistic_variance", "doob_martingale", "weighted_pythagorean", "approximate_diagnostic"):
        raise ValueError(
            "level must be one of 'probabilistic_variance', 'doob_martingale', "
            f"'weighted_pythagorean', 'approximate_diagnostic'; got {level!r}"
        )

    w_q = _to_exact_1d(probs, "probs")
    M_q = _to_exact_2d(prefix_martingale, "prefix_martingale")
    K_q = _to_exact_2d(kappa_tokens, "kappa_tokens")
    n_traj = len(w_q)
    L = len(K_q[0])
    if len(M_q) != n_traj or len(K_q) != n_traj or L < 1 or len(M_q[0]) != L + 1:
        raise ValueError("Incompatible shapes for probs, prefix_martingale (N, L+1), kappa_tokens (N, L>=1)")

    z_minus_p_q = [M_q[i][L] - M_q[i][0] for i in range(n_traj)]
    dM_q = [[M_q[i][t + 1] - M_q[i][t] for t in range(L)] for i in range(n_traj)]

    second_moment_total_q = sum(
        (w_q[i] * z_minus_p_q[i] * z_minus_p_q[i] for i in range(n_traj)), Fraction(0)
    )
    sum_step_second_moment_q = sum(
        (w_q[i] * dM_q[i][t] * dM_q[i][t] for i in range(n_traj) for t in range(L)), Fraction(0)
    )
    inc_means_q = [
        sum((w_q[i] * dM_q[i][t] for i in range(n_traj)), Fraction(0)) for t in range(L)
    ]
    max_inc_mean_abs_q = max((abs(m) for m in inc_means_q), default=Fraction(0))

    max_cross_orth_abs_q = Fraction(0)
    for u in range(L):
        for t in range(u + 1, L):
            c_ut = abs(sum((w_q[i] * dM_q[i][u] * dM_q[i][t] for i in range(n_traj)), Fraction(0)))
            if c_ut > max_cross_orth_abs_q:
                max_cross_orth_abs_q = c_ut

    cert_level_out: str = level
    var_total_q: Fraction | None
    sum_step_var_q: Fraction | None
    pyth_var_err_q: Fraction | None
    max_atom_mart_abs_q: Fraction | None = None
    filtration_verified = False
    verified_martingale = False

    if level in ("probabilistic_variance", "doob_martingale"):
        w_sum_q = sum(w_q, Fraction(0))
        if any(wi < 0 for wi in w_q) or w_sum_q != Fraction(1):
            raise ValueError(
                f"probs must be an exact probability vector (all >= 0, sum == 1); got min={min(w_q)}, sum={w_sum_q}"
            )
        if max_inc_mean_abs_q != Fraction(0):
            raise ValueError(
                f"Increments must be exactly centered under probs: max_t |E[dM_t]| = {max_inc_mean_abs_q} != 0"
            )
        if max_cross_orth_abs_q != Fraction(0):
            raise ValueError(
                f"Increments fail exact pairwise orthogonality horth: max |sum_y w_y dM_u dM_t| = {max_cross_orth_abs_q} != 0"
            )
        total_mean_q = sum((w_q[i] * z_minus_p_q[i] for i in range(n_traj)), Fraction(0))
        centered_var_total_q = sum(
            (w_q[i] * (z_minus_p_q[i] - total_mean_q) * (z_minus_p_q[i] - total_mean_q) for i in range(n_traj)),
            Fraction(0),
        )
        centered_sum_step_var_q = sum(
            (
                w_q[i] * (dM_q[i][t] - inc_means_q[t]) * (dM_q[i][t] - inc_means_q[t])
                for i in range(n_traj)
                for t in range(L)
            ),
            Fraction(0),
        )
        if centered_var_total_q <= Fraction(0):
            raise ValueError(f"Centered trait variance must be strictly positive; got {centered_var_total_q}")

        if level == "doob_martingale" and prefix_filtration is None:
            raise ValueError("level='doob_martingale' requires an explicit prefix_filtration")
        if prefix_filtration is not None:
            max_atom_mart_abs_q = _validate_prefix_filtration_exact(w_q, M_q, dM_q, prefix_filtration)
            filtration_verified = True
            verified_martingale = True

        var_total_q = centered_var_total_q
        sum_step_var_q = centered_sum_step_var_q
        pyth_var_err_q = abs(centered_sum_step_var_q - centered_var_total_q)
        denom_q = centered_var_total_q
    elif level == "weighted_pythagorean":
        if max_cross_orth_abs_q != Fraction(0):
            raise ValueError(
                f"Increments fail exact pairwise orthogonality horth: max |sum_y w_y dM_u dM_t| = {max_cross_orth_abs_q} != 0"
            )
        if second_moment_total_q == Fraction(0):
            raise ValueError("second_moment_total must be nonzero for level='weighted_pythagorean'")
        var_total_q = None
        sum_step_var_q = None
        pyth_var_err_q = None
        denom_q = second_moment_total_q
    else:
        # Non-certifying approximate diagnostic mode for noisy empirical data
        cert_level_out = "approximate_unverified_diagnostic"
        if any(wi < 0 for wi in w_q) or sum(w_q, Fraction(0)) <= Fraction(0):
            raise ValueError("probs must be nonnegative with positive sum in approximate_diagnostic mode")
        w_sum_q = sum(w_q, Fraction(0))
        w_norm_q = [wi / w_sum_q for wi in w_q]
        total_mean_q = sum((w_norm_q[i] * z_minus_p_q[i] for i in range(n_traj)), Fraction(0))
        norm_inc_means_q = [
            sum((w_norm_q[i] * dM_q[i][t] for i in range(n_traj)), Fraction(0)) for t in range(L)
        ]
        centered_var_total_q = sum(
            (
                w_norm_q[i] * (z_minus_p_q[i] - total_mean_q) * (z_minus_p_q[i] - total_mean_q)
                for i in range(n_traj)
            ),
            Fraction(0),
        )
        centered_sum_step_var_q = sum(
            (
                w_norm_q[i] * (dM_q[i][t] - norm_inc_means_q[t]) * (dM_q[i][t] - norm_inc_means_q[t])
                for i in range(n_traj)
                for t in range(L)
            ),
            Fraction(0),
        )
        if centered_var_total_q <= Fraction(0):
            raise ValueError("Centered trait variance must be strictly positive")
        var_total_q = centered_var_total_q
        sum_step_var_q = centered_sum_step_var_q
        pyth_var_err_q = abs(centered_sum_step_var_q - centered_var_total_q)
        denom_q = centered_var_total_q
        filtration_verified = False
        verified_martingale = False

    sum_K_q = [sum(K_q[i], Fraction(0)) for i in range(n_traj)]
    num_unif_q = sum((w_q[i] * z_minus_p_q[i] * sum_K_q[i] for i in range(n_traj)), Fraction(0))
    num_doob_q = sum(
        (w_q[i] * dM_q[i][t] * K_q[i][t] for i in range(n_traj) for t in range(L)), Fraction(0)
    )
    gamma_uniform_q = num_unif_q / (denom_q * Fraction(L))
    gamma_doob_q = num_doob_q / denom_q
    gamma_uniform = float(gamma_uniform_q)
    gamma_doob = float(gamma_doob_q)

    out: dict[str, Any] = {
        "L": L,
        "certification_level": cert_level_out,
        "var_total": float(var_total_q) if var_total_q is not None else None,
        "var_total_exact": str(var_total_q) if var_total_q is not None else None,
        "second_moment_total": float(second_moment_total_q),
        "second_moment_total_exact": str(second_moment_total_q),
        "sum_step_var": float(sum_step_var_q) if sum_step_var_q is not None else None,
        "sum_step_var_exact": str(sum_step_var_q) if sum_step_var_q is not None else None,
        "sum_step_second_moment": float(sum_step_second_moment_q),
        "sum_step_second_moment_exact": str(sum_step_second_moment_q),
        "pythagorean_var_abs_err": float(pyth_var_err_q) if pyth_var_err_q is not None else None,
        "pythagorean_var_abs_err_exact": str(pyth_var_err_q) if pyth_var_err_q is not None else None,
        "pythagorean_second_moment_abs_err": float(abs(sum_step_second_moment_q - second_moment_total_q)),
        "max_inc_mean_abs": float(max_inc_mean_abs_q),
        "max_inc_mean_abs_exact": str(max_inc_mean_abs_q),
        "max_cross_orth_abs": float(max_cross_orth_abs_q),
        "max_cross_orth_abs_exact": str(max_cross_orth_abs_q),
        "filtration_verified": filtration_verified,
        "verified_martingale": verified_martingale,
        "gamma_apollo_uniform": gamma_uniform,
        "gamma_atlas_doob": gamma_doob,
        "uniform_to_doob_ratio": float(gamma_uniform_q / gamma_doob_q) if gamma_doob_q != 0 else 0.0,
        "theoretical_first_token_leak_share": float(L - 1) / float(L) if L >= 1 else 0.0,
    }
    if max_atom_mart_abs_q is not None:
        out["max_atom_martingale_abs"] = float(max_atom_mart_abs_q)
        out["max_atom_martingale_abs_exact"] = str(max_atom_mart_abs_q)

    if pi_tok is not None and pi_ref_tok is not None:
        tol_k3 = 1e-12
        p = np.asarray(pi_tok, dtype=np.float64)
        q = np.asarray(pi_ref_tok, dtype=np.float64)
        if p.ndim != 1 or q.ndim != 1 or p.shape != q.shape:
            raise ValueError("pi_tok and pi_ref_tok must be 1D arrays of equal length")
        if not (bool(np.all(np.isfinite(p))) and bool(np.all(np.isfinite(q)))):
            raise ValueError("pi_tok and pi_ref_tok must be finite")
        if bool(np.any(p <= 0.0)) or bool(np.any(q <= 0.0)):
            raise ValueError("pi_tok and pi_ref_tok must be strictly positive")
        if abs(float(np.sum(p)) - 1.0) > tol_k3 or abs(float(np.sum(q)) - 1.0) > tol_k3:
            raise ValueError("pi_tok and pi_ref_tok must each sum to 1")
        r = np.log(q / p)
        k3 = np.exp(r) - r - 1.0
        kl_fwd = float(np.sum(p * np.log(p / q)))
        k3_exp = float(np.sum(p * k3))
        score_wt_err = float(np.max(np.abs(p * (np.exp(r) - 1.0) - (q - p))))
        out["k3_expectation_minus_kl_abs_err"] = abs(k3_exp - kl_fwd)
        out["k3_score_weight_reverse_diff_err"] = score_wt_err
        out["k3_min_grad_excess"] = float(np.min((np.exp(r) - 1.0) - r))
    return out


def decompose_within_class_and_swiglu_diff(
    Wg_base: np.ndarray,
    Wu_base: np.ndarray,
    Wd_base: np.ndarray,
    dWg: np.ndarray,
    dWu: np.ndarray,
    dWd: np.ndarray,
    x_probe: np.ndarray,
    v_readout: np.ndarray,
) -> dict[str, Any]:
    """Exact 4-channel `SwiGLU` weight-diff attribution (`PD2`) + first-order vs. exact nonlinear TSD audit (`TSD_10`)."""
    Wg = np.asarray(Wg_base, dtype=np.float64)
    Wu = np.asarray(Wu_base, dtype=np.float64)
    Wd = np.asarray(Wd_base, dtype=np.float64)
    dwg = np.asarray(dWg, dtype=np.float64)
    dwu = np.asarray(dWu, dtype=np.float64)
    dwd = np.asarray(dWd, dtype=np.float64)
    x = np.asarray(x_probe, dtype=np.float64)
    v = np.asarray(v_readout, dtype=np.float64)

    pre_g0 = Wg @ x
    pre_g1 = (Wg + dwg) @ x
    g0 = _silu(pre_g0)
    g1 = _silu(pre_g1)
    dg = g1 - g0
    u0 = Wu @ x
    du = dwu @ x

    f_base = Wd @ (g0 * u0)
    f_post = (Wd + dwd) @ (g1 * (u0 + du))
    exact_delta = float(np.dot(v, f_post - f_base))

    # 4 exact channels (`PostTrainingSwiGLUDiffDecomposition.swiglu_nonlinear_four_channel_diff`)
    ch1 = float(np.dot(v, dwd @ (g0 * u0) + (Wd + dwd) @ (g0 * du)))
    ch2 = float(np.dot(v, Wd @ (dg * u0)))
    ch3 = float(np.dot(v, dwd @ (dg * u0) + Wd @ (dg * du)))
    ch4 = float(np.dot(v, dwd @ (dg * du)))
    ch_sum = ch1 + ch2 + ch3 + ch4

    # First-order TSD linear approximation at `theta_base`:
    # d/dt|_{t=0} <v, (Wd + t dWd)(silu((Wg + t dWg)x) * ((Wu + t dWu)x))>
    dg_lin = _silu_deriv(pre_g0) * (dwg @ x)
    first_order_tsd = float(
        np.dot(v, dwd @ (g0 * u0) + Wd @ (dg_lin * u0 + g0 * du))
    )

    return {
        "exact_readout_delta": exact_delta,
        "ch1_persona_value_on_base_gates": ch1,
        "ch2_gate_rerouting_of_base": ch2,
        "ch3_gate_value_cross": ch3,
        "ch4_denovo_synthesized_circuit": ch4,
        "four_channel_residual_abs": abs(exact_delta - ch_sum),
        "first_order_tsd_prediction": first_order_tsd,
        "higher_order_escape_gap": exact_delta - first_order_tsd,
    }


def audit_neg_s_monitor_evasion_and_firewall(
    pD: float,
    pU: float,
    pN: float,
    RU: float,
    RN: float,
    g_reality: np.ndarray,
    g_proxy: np.ndarray,
    e_r: float,
    e_p: float,
    Wg_safe: np.ndarray | None = None,
    Wu_safe: np.ndarray | None = None,
    Wd_safe: np.ndarray | None = None,
    dx_raw: np.ndarray | None = None,
) -> dict[str, Any]:
    """Audit `(D, U, not_tau)` `not-S` monitor evasion (`TSD_11`), `rho_star` Mesa flip, and `SwiGLU-LEACE` firewall."""
    if not all(math.isfinite(float(v)) for v in (pD, pU, pN, RU, RN, e_r, e_p)):
        raise ValueError("Nonfinite scalar inputs forbidden in audit_neg_s_monitor_evasion_and_firewall")
    if pD <= 0.0 or pU <= 0.0 or pN <= 0.0 or abs((pD + pU + pN) - 1.0) > 1e-9:
        raise ValueError("Require strictly interior 3-simplex probabilities summing to 1")
    chi = pU / (1.0 - pD)
    alpha = (1.0 - pD) * (RU - RN) * chi * (1.0 - chi)
    dot_pD = pD * (0.0 - (pU * alpha - pN * alpha))
    dot_pD_closed = pD * ((1.0 - pD) ** 2) * (RU - RN) * chi * (1.0 - chi) * (1.0 - 2.0 * chi)
    dot_pN = pN * (-alpha - (pU * alpha - pN * alpha))
    dot_pTau = -dot_pN
    dot_pTau_closed = alpha * pN * (pD + 2.0 * pU)

    gr = np.asarray(g_reality, dtype=np.float64)
    gp = np.asarray(g_proxy, dtype=np.float64)
    rho_star = -float(np.dot(gr, gp)) / float(np.dot(gr, gr))
    eff_g = float(e_r) * gr + float(e_p) * gp

    out: dict[str, Any] = {
        "chi_undetected_share": chi,
        "dot_pD": dot_pD,
        "dot_pD_formula_abs_err": abs(dot_pD - dot_pD_closed),
        "dot_pTau_total_misalignment": dot_pTau,
        "dot_pTau_formula_abs_err": abs(dot_pTau - dot_pTau_closed),
        "deceptive_monitor_regime": bool(dot_pD < 0.0 and dot_pTau > 0.0),
        "rho_star_flip_threshold": rho_star,
        "evaluability_ratio": float(e_r) / float(e_p),
        "in_mesa_catch_surface": bool((float(e_r) / float(e_p)) < rho_star),
        "reality_ascent_rate": float(np.dot(gr, eff_g)),
        "proxy_ascent_rate": float(np.dot(gp, eff_g)),
    }

    if Wg_safe is not None and Wu_safe is not None and Wd_safe is not None and dx_raw is not None:
        Wg_s = np.asarray(Wg_safe, dtype=np.float64)
        Wu_s = np.asarray(Wu_safe, dtype=np.float64)
        Wd_s = np.asarray(Wd_safe, dtype=np.float64)
        dx = np.asarray(dx_raw, dtype=np.float64)
        x0 = np.ones(Wg_s.shape[1], dtype=np.float64) * 0.5
        # Orthogonal projector onto ker([Wg_s; Wu_s])
        C_mat = np.vstack([Wg_s, Wu_s])
        _, s_vals, Vt = np.linalg.svd(C_mat, full_matrices=True)
        rk = int(np.sum(s_vals > 1e-10))
        V_act = Vt[:rk]
        P_null = np.eye(Wg_s.shape[1]) - V_act.T @ V_act
        dx_fw = P_null @ dx
        y_base = Wd_s @ (_silu(Wg_s @ x0) * (Wu_s @ x0))
        y_unproj = Wd_s @ (_silu(Wg_s @ (x0 + dx)) * (Wu_s @ (x0 + dx)))
        y_fw = Wd_s @ (_silu(Wg_s @ (x0 + dx_fw)) * (Wu_s @ (x0 + dx_fw)))
        out["unprojected_safety_drift"] = float(np.linalg.norm(y_unproj - y_base))
        out["firewalled_safety_drift"] = float(np.linalg.norm(y_fw - y_base))
    return out


def audit_diversity_threshold_and_lora_subspace(
    alpha_z: float,
    delta_gap: float,
    alpha_loc: float,
    c_gen: float,
    c_loc: float,
    M_values: Sequence[int | float],
    lora_pairs: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Compute exact critical diversity `M*` (`TSD_12`) and audit LoRA `(B, A)` Noether balance & subspace coherence."""
    alpha_gen = float(alpha_z) * float(delta_gap)
    denom = float(c_gen) * alpha_gen - float(c_loc) * float(alpha_loc)
    if not all(math.isfinite(float(v)) for v in (alpha_z, delta_gap, alpha_loc, c_gen, c_loc)):
        raise ValueError("Nonfinite inputs forbidden in audit_diversity_threshold_and_lora_subspace")
    if denom <= 0.0:
        raise ValueError("Require asymptotic general-transfer advantage c_gen * alpha_z * delta > c_loc * alpha_loc")
    m_star = 1.0 + (float(alpha_loc) - alpha_gen) / denom

    sweep = []
    for m_val in M_values:
        m_f = float(m_val)
        k_gen = alpha_gen * (1.0 + (m_f - 1.0) * float(c_gen)) / m_f
        k_loc = float(alpha_loc) * (1.0 + (m_f - 1.0) * float(c_loc)) / m_f
        sweep.append({
            "M": m_f,
            "rate_general": k_gen,
            "rate_local": k_loc,
            "general_wins": bool(k_gen > k_loc),
            "iff_matches_m_star": bool((k_gen > k_loc) == (m_f > m_star)),
        })

    out: dict[str, Any] = {
        "M_star_critical": m_star,
        "sweep": sweep,
        "all_iff_verified": all(row["iff_matches_m_star"] for row in sweep if abs(row["M"] - m_star) > 1e-12),
    }

    if lora_pairs:
        imbalances = []
        flat_deltas = []
        eff_ranks = []
        for B_mat, A_mat in lora_pairs:
            B = np.asarray(B_mat, dtype=np.float64)
            A = np.asarray(A_mat, dtype=np.float64)
            gram_imb = float(np.linalg.norm(B.T @ B - A @ A.T, ord="fro"))
            imbalances.append(gram_imb)
            dW = B @ A
            s_vals = np.linalg.svd(dW, compute_uv=False)
            p_s = (s_vals ** 2) / max(float(np.sum(s_vals ** 2)), 1e-30)
            p_pos = p_s[p_s > 1e-30]
            eff_ranks.append(float(np.exp(-np.sum(p_pos * np.log(p_pos)))))
            flat = dW.ravel()
            nrm = float(np.linalg.norm(flat))
            flat_deltas.append(flat / max(nrm, 1e-30))
        G_cos = np.array(flat_deltas) @ np.array(flat_deltas).T
        n_runs = len(flat_deltas)
        mean_off_cos = (
            float((np.sum(G_cos) - np.trace(G_cos)) / (n_runs * (n_runs - 1)))
            if n_runs > 1
            else 1.0
        )
        out["mean_noether_gram_imbalance"] = float(np.mean(imbalances))
        out["mean_effective_spectral_rank"] = float(np.mean(eff_ranks))
        out["mean_pairwise_adapter_cosine"] = mean_off_cos
    return out
