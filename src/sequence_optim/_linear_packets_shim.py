"""Self-contained exact-Q matrix & linear-system solver (`QMatrix`, `LinearSystem`).

Pure Python stdlib (`fractions.Fraction`), `0` float rounding, `0` bare `assert`s.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, List, Mapping, Optional, Sequence, Tuple


def _exact(value: Any, what: str) -> Fraction:
    if isinstance(value, bool):
        raise ValueError(f"{what} must be int or Fraction, got bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    raise ValueError(f"{what} must be int or Fraction, got {type(value).__name__}")


def _exact_count(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{what} must be a non-negative int")
    return value


@dataclass(frozen=True)
class QMatrix:
    n_rows: int
    n_cols: int
    rows: Tuple[Tuple[Fraction, ...], ...]

    def __post_init__(self) -> None:
        if len(self.rows) != self.n_rows:
            raise ValueError(f"Row count mismatch: {self.n_rows} != {len(self.rows)}")
        for row in self.rows:
            if len(row) != self.n_cols:
                raise ValueError(f"Ragged row: expected {self.n_cols}, got {len(row)}")

    def entry(self, i: int, j: int) -> Fraction:
        return self.rows[i][j]

    def transpose(self) -> "QMatrix":
        return QMatrix(
            self.n_cols,
            self.n_rows,
            tuple(tuple(self.rows[i][j] for i in range(self.n_rows)) for j in range(self.n_cols)),
        )


def qmatrix(rows: Sequence[Sequence[Any]], *, n_rows: Optional[int] = None, n_cols: Optional[int] = None) -> QMatrix:
    body = tuple(tuple(_exact(v, "matrix entry") for v in row) for row in rows)
    r = len(body) if n_rows is None else _exact_count(n_rows, "n_rows")
    c = (len(body[0]) if body else 0) if n_cols is None else _exact_count(n_cols, "n_cols")
    return QMatrix(r, c, body)


def zero_matrix(n_rows: int, n_cols: int) -> QMatrix:
    r, c = _exact_count(n_rows, "n_rows"), _exact_count(n_cols, "n_cols")
    return QMatrix(r, c, tuple(tuple(Fraction(0) for _ in range(c)) for _ in range(r)))


def identity_matrix(n: int) -> QMatrix:
    sz = _exact_count(n, "n")
    return QMatrix(sz, sz, tuple(tuple(Fraction(1 if i == j else 0) for j in range(sz)) for i in range(sz)))


def matrix_mul(left: QMatrix, right: QMatrix) -> QMatrix:
    if left.n_cols != right.n_rows:
        raise ValueError(f"Incompatible shapes: {(left.n_rows, left.n_cols)} vs {(right.n_rows, right.n_cols)}")
    return QMatrix(
        left.n_rows,
        right.n_cols,
        tuple(
            tuple(
                sum((left.rows[i][k] * right.rows[k][j] for k in range(left.n_cols)), Fraction(0))
                for j in range(right.n_cols)
            )
            for i in range(left.n_rows)
        ),
    )


def matrix_sub(left: QMatrix, right: QMatrix) -> QMatrix:
    if (left.n_rows, left.n_cols) != (right.n_rows, right.n_cols):
        raise ValueError("Incompatible shapes for matrix_sub")
    return QMatrix(
        left.n_rows,
        left.n_cols,
        tuple(tuple(left.rows[i][j] - right.rows[i][j] for j in range(left.n_cols)) for i in range(left.n_rows)),
    )


def _rref(rows: List[List[Fraction]], n_cols: int) -> Tuple[List[List[Fraction]], List[int]]:
    mat = [list(r) for r in rows]
    pivot_row = 0
    pivots: List[int] = []
    for col in range(n_cols):
        piv = None
        for r in range(pivot_row, len(mat)):
            if mat[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        mat[pivot_row], mat[piv] = mat[piv], mat[pivot_row]
        lead = mat[pivot_row][col]
        mat[pivot_row] = [v / lead for v in mat[pivot_row]]
        for r in range(len(mat)):
            if r != pivot_row and mat[r][col] != 0:
                fac = mat[r][col]
                mat[r] = [a - fac * b for a, b in zip(mat[r], mat[pivot_row])]
        pivots.append(col)
        pivot_row += 1
        if pivot_row == len(mat):
            break
    return mat, pivots


def matrix_rank(m: QMatrix) -> int:
    _, pivots = _rref([list(r) for r in m.rows], m.n_cols)
    return len(pivots)


@dataclass(frozen=True)
class SolutionSet:
    solvable: bool
    n_unknowns: int
    coefficient_rank: int
    augmented_rank: int
    particular: Optional[Tuple[Fraction, ...]]
    kernel_basis: Tuple[Tuple[Fraction, ...], ...]

    @property
    def dimension(self) -> int:
        return len(self.kernel_basis) if self.solvable else -1


class LinearSystem:
    def __init__(self, n_unknowns: int, *, max_unknowns: int = 20000) -> None:
        self.n_unknowns = _exact_count(n_unknowns, "n_unknowns")
        cap = _exact_count(max_unknowns, "max_unknowns")
        if self.n_unknowns > cap:
            raise ValueError(f"n_unknowns={self.n_unknowns} exceeds max_unknowns={cap}")
        self.rows: List[List[Fraction]] = []
        self.rhs: List[Fraction] = []

    def add_row(self, coefficients: Mapping[int, Fraction], rhs: Fraction) -> None:
        row = [Fraction(0)] * self.n_unknowns
        for idx, val in coefficients.items():
            if not 0 <= idx < self.n_unknowns:
                raise ValueError(f"Unknown index {idx} out of range [0, {self.n_unknowns})")
            row[idx] += _exact(val, "coefficient")
        self.rows.append(row)
        self.rhs.append(_exact(rhs, "rhs"))

    def solve(self) -> SolutionSet:
        n = self.n_unknowns
        aug = [row + [b] for row, b in zip(self.rows, self.rhs)]
        reduced, pivots = _rref(aug, n + 1)
        coeff_rank = len([p for p in pivots if p < n])
        aug_rank = len(pivots)
        solvable = n not in pivots
        particular: Optional[Tuple[Fraction, ...]] = None
        if solvable:
            vals = [Fraction(0)] * n
            for r, col in enumerate(p for p in pivots if p < n):
                vals[col] = reduced[r][n]
            particular = tuple(vals)
        piv_cols = [p for p in pivots if p < n]
        free_cols = [c for c in range(n) if c not in set(piv_cols)]
        basis: List[Tuple[Fraction, ...]] = []
        for free in free_cols:
            vec = [Fraction(0)] * n
            vec[free] = Fraction(1)
            for r, col in enumerate(piv_cols):
                vec[col] = -reduced[r][free]
            basis.append(tuple(vec))
        return SolutionSet(solvable, n, coeff_rank, aug_rank, particular, tuple(basis))
