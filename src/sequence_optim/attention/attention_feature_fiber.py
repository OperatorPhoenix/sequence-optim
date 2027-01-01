"""Exact held-out intervention ranges and attaining forms on a measured feature roster."""

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

from .._linear_packets_shim import QMatrix, matrix_mul, matrix_rank, qmatrix

if __package__:
    from .attention_projection_quotient import _matrix, _solve, _word
else:
    from attention_projection_quotient import _matrix, _solve, _word


def _dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), Fraction(0))


def _basis_rows(matrix):
    indices, independent = [], []
    for i, row in enumerate(matrix.rows):
        candidate = qmatrix([*independent, row], n_cols=matrix.n_cols)
        if matrix_rank(candidate) > len(independent):
            independent.append(row)
            indices.append(i)
    return indices, qmatrix(independent, n_cols=matrix.n_cols)


def _right_inverse(basis):
    """One right inverse of an independent row family, including the empty family."""
    solutions = []
    for j in range(basis.n_rows):
        rhs = [int(i == j) for i in range(basis.n_rows)]
        solutions.append(_solve(basis.rows, rhs, basis.n_cols))
    return qmatrix(solutions, n_cols=basis.n_cols).transpose()


def _lift(rows, table, cols):
    return matrix_mul(matrix_mul(_right_inverse(rows), table), _right_inverse(cols).transpose())


def _new_row(block, coeff, width, target):
    """Choose one additional row under the rank cap or return its forced zero."""
    for row in block.rows:
        value = _dot(row, coeff)
        if value:
            return None, tuple(target * x / value for x in row)
    if matrix_rank(block) == width:
        return Fraction(0), (Fraction(0),) * block.n_cols
    # The contrast is nonzero and is represented in an independent key basis.
    j = next(j for j, x in enumerate(coeff) if x)
    return None, tuple(target / coeff[j] if i == j else Fraction(0) for i in range(block.n_cols))


@dataclass(frozen=True)
class FiberAnswer:
    """None as forced_value means every real target is attainable."""
    forced_value: Fraction | None
    form: QMatrix | None
    rank_minor: tuple
    query_interpolation: tuple | None
    key_interpolation: tuple | None


def measured_contrast(query_features, key_contrasts, observations, width,
                      query, key_contrast, target):
    """Decide the exact attainable set and produce a form for a specified rational target.

    Observations are a fully sampled Cartesian table of source logit differences.
    The pure range is either a singleton or all reals. The emitted rational form
    realizes the rational input target whenever it lies in this range.
    """
    if not isinstance(width, Integral) or isinstance(width, bool) or width < 0:
        raise ValueError("Expected a nonnegative integer width")
    X, Z, observed = _matrix(query_features), _matrix(key_contrasts), _matrix(observations)
    x, z, target = tuple(map(_word, query)), tuple(map(_word, key_contrast)), _word(target)
    if (len(x), len(z), observed.n_rows, observed.n_cols) != (X.n_cols, Z.n_cols, X.n_rows, Z.n_rows):
        raise ValueError("Query, contrast, feature and observation dimensions must agree")
    ix, U = _basis_rows(X)
    iz, V = _basis_rows(Z)
    block = qmatrix([[observed.rows[i][j] for j in iz] for i in ix], n_cols=len(iz))
    base = _lift(U, block, V)
    if matrix_mul(matrix_mul(X, base), Z.transpose()) != observed or matrix_rank(block) > width:
        raise ValueError("The observed table has no realization on these features at the specified width")
    a = _solve(U.transpose().rows, x, len(ix))
    b = _solve(V.transpose().rows, z, len(iz))
    minor_rows, independent = _basis_rows(block)
    minor_cols, _ = _basis_rows(independent.transpose())
    minor = (tuple(ix[i] for i in minor_rows), tuple(iz[j] for j in minor_cols))
    aw = None if a is None else tuple(zip(ix, a))
    bw = None if b is None else tuple(zip(iz, b))
    forced = None
    if width == 0 or not any(x) or not any(z):
        forced = Fraction(0)
    elif a is not None and b is not None:
        forced = _dot(a, [_dot(row, b) for row in block.rows])
    elif b is not None:
        forced, new_row = _new_row(block, b, width, target)
        U = qmatrix([*U.rows, x], n_cols=X.n_cols)
        block = qmatrix([*block.rows, new_row], n_cols=len(iz))
    elif a is not None:
        forced, new_col = _new_row(block.transpose(), a, width, target)
        V = qmatrix([*V.rows, z], n_cols=Z.n_cols)
        block = qmatrix([*block.transpose().rows, new_col], n_cols=len(ix)).transpose()
    else:
        # Neither bordering line has been observed. Replicate a nonzero pivot
        # row and rescale its column, preserving rank and attaining the corner.
        pivot = next(((i, j) for i, row in enumerate(block.rows)
                      for j, value in enumerate(row) if value), None)
        if pivot is None:
            row, col = [0] * len(iz), [0] * len(ix)
        else:
            i, j = pivot
            row = block.rows[i]
            col = [target * old[j] / row[j] for old in block.rows]
        block = qmatrix([*[(*old, last) for old, last in zip(block.rows, col)], (*row, target)])
        U, V = qmatrix([*U.rows, x]), qmatrix([*V.rows, z])
    if forced is not None and forced != target:
        return FiberAnswer(forced, None, minor, aw, bw)
    result = _lift(U, block, V)
    if (matrix_rank(result) > width or matrix_mul(matrix_mul(X, result), Z.transpose()) != observed
            or _dot(x, [_dot(row, z) for row in result.rows]) != target):
        raise ArithmeticError("Constructed counterfactual failed exact replay")
    return FiberAnswer(forced, result, minor, aw, bw)
