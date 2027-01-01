"""Exact score-difference certificates from finite query/key projection words.

The arithmetic is rational on the supplied feature, parameter, scale and
rotary-table words. The matched behavior is ideal real row-softmax on the
given support. A floating-point backend supplies normalized feature words
when the model entry point is used.
"""

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

import numpy as np

from .._linear_packets_shim import LinearSystem, QMatrix, matrix_mul, qmatrix


def _word(x):
    if isinstance(x, Fraction):
        return x
    if isinstance(x, Integral) and not isinstance(x, (bool, np.bool_)):
        return Fraction(int(x))
    if isinstance(x, (float, np.floating)) and np.asarray(x).itemsize <= 8 and np.isfinite(x):
        return Fraction.from_float(float(x))
    raise ValueError("Expected a rational or finite binary16/32/64 word")


def _matrix(x):
    a = np.asarray(x, dtype=object)
    if a.ndim != 2:
        raise ValueError("Expected a rectangular two-dimensional array")
    return qmatrix([[_word(v) for v in row] for row in a],
                   n_rows=a.shape[0], n_cols=a.shape[1])


def _project(features, weights, bias, rotary):
    vectors = matrix_mul(_matrix(features), _matrix(weights))
    b = (Fraction(0),) * vectors.n_cols if bias is None else tuple(map(_word, bias))
    if len(b) != vectors.n_cols:
        raise ValueError("Bias length differs from head width")
    result = [tuple(a + offset for a, offset in zip(row, b)) for row in vectors.rows]
    if rotary is not None:
        cosine, sine, width = rotary
        cosine, sine = _matrix(cosine), _matrix(sine)
        if (not isinstance(width, Integral) or not 0 <= width <= vectors.n_cols or width % 2
                or (cosine.n_rows, cosine.n_cols) != (vectors.n_rows, width)
                or (sine.n_rows, sine.n_cols) != (vectors.n_rows, width)):
            raise ValueError("Invalid split-half rotary table shape")
        half = width // 2
        for i, row in enumerate(result):
            rotated = tuple(-v for v in row[half:width]) + row[:half]
            result[i] = tuple(row[t] * cosine.rows[i][t] + rotated[t] * sine.rows[i][t]
                              for t in range(width)) + row[width:]
    return qmatrix(result, n_rows=vectors.n_rows, n_cols=vectors.n_cols)


def _solve(rows, target, width):
    s = LinearSystem(width, max_unknowns=width)
    for row, label in zip(rows, target, strict=True):
        s.add_row({i: x for i, x in enumerate(row) if x}, label)
    return s.solve().particular


@dataclass(frozen=True)
class AttentionQuotient:
    """Visible anchored scores, optimal free factors and exact rank witnesses."""
    causal: bool
    differences: tuple
    queries: QMatrix
    keys_transposed: QMatrix
    pivot_witnesses: tuple

    @property
    def minimum_width(self):
        return self.queries.n_cols

    def equivalent(self, other):
        """Decide equality of the exact real attention tables on this roster."""
        return self.differences == other.differences

    def to_record(self):
        """Serialize exact fractions and all replay witnesses as JSON-compatible data."""
        def rows(table):
            return [[str(value) for value in row] for row in table]
        return {"causal": self.causal, "differences": rows(self.differences),
                "queries": rows(self.queries.rows), "keys_transposed": rows(self.keys_transposed.rows),
                "pivot_witnesses": [[j, [str(x) for x in weights]] for j, weights in self.pivot_witnesses]}

    @classmethod
    def from_record(cls, record):
        """Reconstruct and check both directions of a recorded width certificate."""
        def rows(table):
            return tuple(tuple(Fraction(value) for value in row) for row in table)
        differences = rows(record["differences"])
        if type(record["causal"]) is not bool or not differences or not differences[-1]:
            raise ValueError("Invalid attention support")
        queries = qmatrix(rows(record["queries"]), n_rows=len(differences))
        keys = qmatrix(rows(record["keys_transposed"]), n_rows=queries.n_cols, n_cols=len(differences[-1]))
        witnesses = tuple((j, tuple(Fraction(x) for x in w)) for j, w in record["pivot_witnesses"])
        if any(type(j) is not int for j, _ in witnesses):
            raise ValueError("Invalid attention pivot")
        result = cls(record["causal"], differences, queries, keys, witnesses)
        if not result.verified():
            raise ValueError("Recorded attention certificate failed exact replay")
        return result

    def verified(self):
        """Replay both the visible products and one separating functional per forced column."""
        a, b = self.queries, self.keys_transposed
        m, n = a.n_rows, b.n_cols
        if (m == 0 or n == 0 or (self.causal and m != n) or a.n_cols != b.n_rows
                or len(self.differences) != m or len(self.pivot_witnesses) != a.n_cols):
            return False
        if any(len(row) != (i + 1 if self.causal else n) or row[0] != 0
               for i, row in enumerate(self.differences)):
            return False
        product = matrix_mul(a, b).rows
        if any(tuple(full[:len(row)]) != row for full, row in zip(product, self.differences)):
            return False
        last = -1
        for j, weights in self.pivot_witnesses:
            if not last < j < n:
                return False
            start = j if self.causal else 0
            if len(weights) != m - start:
                return False
            for c in range(j + 1):
                value = sum(weights[i-start] * self.differences[i][c] for i in range(start, m))
                if value != int(c == j):
                    return False
            last = j
        return True


def _factor(visible, n, causal):
    m = len(visible)
    pivots, witnesses, coordinates = [], [], []
    for j in range(n):
        start = j if causal else 0
        rows = [[visible[i][p] for p in pivots] for i in range(start, m)]
        target = [visible[i][j] for i in range(start, m)]
        coeff = _solve(rows, target, len(pivots))
        if coeff is None:
            # Normalize the dual witness to pair to one with the new column.
            equations = [[row[t] for row in rows] for t in range(len(pivots))] + [target]
            dual = _solve(equations, [0] * len(pivots) + [1], len(target))
            if dual is None:
                raise ArithmeticError("A forced column had no dual witness")
            coeff = (Fraction(0),) * len(pivots) + (Fraction(1),)
            pivots.append(j)
            witnesses.append((j, dual))
        coordinates.append(coeff)
    width = len(pivots)
    left = qmatrix([[row[j] if j < len(row) else Fraction(0) for j in pivots]
                    for row in visible], n_cols=width)
    right = qmatrix([[coords[t] if t < len(coords) else Fraction(0) for coords in coordinates]
                     for t in range(width)], n_cols=n)
    cert = AttentionQuotient(causal, visible, left, right, tuple(witnesses))
    if not cert.verified():
        raise ArithmeticError("Attention width certificate failed exact replay")
    return cert


def read_projection_quotient(query_features, key_features, query_projection, key_projection,
                             *, query_bias=None, key_bias=None, scale=1, causal=False,
                             query_rotary=None, key_rotary=None):
    """Read a single finite head with stored [feature, width] projections.

    Feature rows enter the projections directly. Optional rotary arguments use
    the backend's (cosine, sine, rotated width) split-half convention. Score
    scaling uses the exact value of the supplied scalar word. Causal mode uses
    aligned query/key positions and includes the diagonal.
    """
    q = _project(query_features, query_projection, query_bias, query_rotary)
    k = _project(key_features, key_projection, key_bias, key_rotary)
    scale = _word(scale)
    if (q.n_rows == 0 or k.n_rows == 0 or q.n_cols != k.n_cols or scale <= 0
            or (causal and q.n_rows != k.n_rows)):
        raise ValueError("Incompatible finite head dimensions, causal support or scale")
    scores = matrix_mul(q, k.transpose()).rows
    anchored_keys = qmatrix([[value-base for value, base in zip(row, k.rows[0])]
                             for row in k.rows], n_cols=k.n_cols)
    factored = matrix_mul(q, anchored_keys.transpose()).rows
    visible = tuple(tuple(scale * (value - row[0]) for value in
                          (row[:i+1] if causal else row)) for i, row in enumerate(scores))
    if any(x != scale * factored[i][j] for i, row in enumerate(visible) for j, x in enumerate(row)):
        raise ArithmeticError("Stored projections disagreed with the anchored-key reconstruction")
    return _factor(visible, k.n_rows, causal)


def read_model_head(model, ids, layer, head, *, backend, recon_out=None, causal=None):
    """Read the backend's projections, head biases, scale and position tables.

    The backend reconstructs the layer input from weights. Its normalization
    produces the feature words at which this rational certificate applies.
    """
    raise ImportError('Live model backend norm_forward is optional and not bundled in sequence-optim core')

    if causal is None:
        if backend.name not in {"gpt2", "neox", "llama", "vit"}:
            raise ValueError("Supply the attention support for this backend")
        causal = backend.name != "vit"
    _, _, _, internals = backend.recon(model, ids) if recon_out is None else recon_out
    residual = np.asarray(internals[layer]["resid_in"], dtype=np.float64)
    path = backend.attn_qk_path(model, layer, len(residual))
    if len(path) not in (8, 11, 12):
        raise ValueError("Unsupported backend Q/K path layout")
    gamma, beta, eps, wq, bq, wk, bk, scale = path[:8]
    if not isinstance(head, Integral) or not 0 <= head < wq.shape[1]:
        raise ValueError("Head index outside backend query projection")
    center = path[11] if len(path) == 12 else True
    features = norm_forward(residual, gamma, beta, center, eps)
    rotary = path[8:11] if len(path) >= 11 else None
    return read_projection_quotient(features, features, wq[:, head, :], wk[:, head, :],
        query_bias=None if bq is None else bq[head], key_bias=None if bk is None else bk[head],
        scale=scale, query_rotary=rotary, key_rotary=rotary, causal=causal)
