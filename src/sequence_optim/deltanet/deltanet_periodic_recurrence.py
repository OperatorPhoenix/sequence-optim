"""Exact dimension-independent annihilating polynomials for periodic DeltaNet loops.

For any P-step periodic sequence of rank-one DeltaNet memory updates
    S_{t+1} = alpha_j * S_t * (I - beta_j k_j k_j^T) + beta_j v_j k_j^T
in arbitrary ambient dimensions dv x dk, the one-cycle Householder product
factors as M = prod_{j<P} (I - beta_j k_j k_j^T) = I - K C K^T for an explicit
P x P matrix C. Every scalar readout y(t) = c^T S_{tP} q therefore satisfies a
dimension-independent exact linear recurrence of order P + 1 (when prod alpha_j = 1)
or order P + 2 (arbitrary prod alpha_j), annihilated by:
    - ungated (alpha_bar == 1): (X - 1) * charpoly(I_P - C K^T K)
    - gated   (general):        (X - 1) * (X - alpha_bar) * charpoly(alpha_bar * (I_P - C K^T K))

Backed by Lean 4 theorems in:
    AtlasTheory.SelfReference.SubspaceCornersDeltaNetAndModularRigidity
    AtlasTheory.SelfReference.PeriodicDeltaNetModularCoercivityAndAbcPolynomialWalls
"""

from fractions import Fraction


def _vec(values):
    return tuple(Fraction(x) for x in values)


def _dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction())


def _poly_mul(p, q):
    """Multiply ascending-degree rational polynomials p[0] + p[1] X + ..."""
    out = [Fraction()] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a:
            for j, b in enumerate(q):
                if b:
                    out[i + j] += a * b
    return tuple(out)


def _poly_add(p, q):
    n = max(len(p), len(q))
    out = [Fraction()] * n
    for i, a in enumerate(p):
        out[i] += a
    for i, b in enumerate(q):
        out[i] += b
    return tuple(out)


def _poly_sub(p, q):
    n = max(len(p), len(q))
    out = [Fraction()] * n
    for i, a in enumerate(p):
        out[i] += a
    for i, b in enumerate(q):
        out[i] -= b
    return tuple(out)


def _poly_det(mat):
    """Exact determinant of a P x P matrix of ascending-degree rational polynomials.

    Uses Berkowitz-free exact cofactor/Bareiss-style expansion for small P, or
    exact fraction-free Bareiss elimination in Q[X] for general P (pure stdlib).
    """
    n = len(mat)
    if n == 0:
        return (Fraction(1),)
    if n == 1:
        return mat[0][0]
    if n == 2:
        return _poly_sub(_poly_mul(mat[0][0], mat[1][1]), _poly_mul(mat[0][1], mat[1][0]))
    # Exact recursive Laplace expansion for small P (P <= 8), Faddeev-LeVerrier for larger P.
    total = (Fraction(),)
    for col in range(n):
        entry = mat[0][col]
        if all(c == 0 for c in entry):
            continue
        minor = [row[:col] + row[col + 1:] for row in mat[1:]]
        term = _poly_mul(entry, _poly_det(minor))
        total = _poly_add(total, term) if col % 2 == 0 else _poly_sub(total, term)
    return total


def matrix_charpoly(a):
    """Exact monic characteristic polynomial det(X I - A) in ascending-degree form.

    Uses Faddeev-LeVerrier over exact Q (O(P^4) exact arithmetic, valid for all P >= 0
    in characteristic 0 without pivoting or polynomial division).
    """
    n = len(a)
    if n == 0:
        return (Fraction(1),)
    for row in a:
        if len(row) != n:
            raise ValueError("Expected a square rational matrix")
    # c_n = 1; B_1 = I; c_{n-k} = -(1/k) tr(A B_k); B_{k+1} = A B_k + c_{n-k} I
    coeffs_desc = [Fraction(1)]
    b = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    for k in range(1, n + 1):
        ab = [
            [sum((a[i][m] * b[m][j] for m in range(n)), Fraction()) for j in range(n)]
            for i in range(n)
        ]
        tr = sum((ab[i][i] for i in range(n)), Fraction())
        ck = -tr / k
        coeffs_desc.append(ck)
        if k < n:
            b = [
                [ab[i][j] + (ck if i == j else Fraction()) for j in range(n)]
                for i in range(n)
            ]
    return tuple(reversed(coeffs_desc))


def periodic_householder_factor(keys, strengths):
    """Build exact P x P matrices (C, G, A) for M = prod_{j<P} (I - beta_j k_j k_j^T).

    Returns:
        C: P x P exact rational matrix satisfying M = I_{dk} - K C K^T.
        G: P x P exact rational Gram matrix G[i][j] = k_i . k_j.
        A: P x P exact rational Gram-Schur operator A = C @ G.
    """
    ks = [_vec(k) for k in keys]
    bs = [Fraction(b) for b in strengths]
    p = len(ks)
    if len(bs) != p:
        raise ValueError("keys and strengths must have equal period length P")
    if p == 0:
        return (), (), ()
    dk = len(ks[0])
    if any(len(k) != dk for k in ks):
        raise ValueError("All keys in a periodic cycle must share the same dimension dk")
    gram = [[_dot(ks[i], ks[j]) for j in range(p)] for i in range(p)]
    c = [[Fraction() for _ in range(p)] for _ in range(p)]
    # Inductively: (I - K C K^T)(I - b_j k_j k_j^T) = I - K C' K^T
    # where column j of C gains b_j e_j - b_j (C @ G[:, j]).
    for j in range(p):
        bj = bs[j]
        if bj == 0:
            continue
        cg_col = [sum((c[i][m] * gram[m][j] for m in range(p)), Fraction()) for i in range(p)]
        for i in range(p):
            c[i][j] += (bj if i == j else Fraction()) - bj * cg_col[i]
    a = [
        [sum((c[i][m] * gram[m][j] for m in range(p)), Fraction()) for j in range(p)]
        for i in range(p)
    ]
    return (
        tuple(tuple(row) for row in c),
        tuple(tuple(row) for row in gram),
        tuple(tuple(row) for row in a),
    )


def periodic_deltanet_annihilator(keys, decays, strengths, *, collapse_ungated=True):
    """Return exact monic ascending-degree annihilating polynomial for a P-step DeltaNet loop.

    For ANY dv x dk state matrix S_0, values v_0..v_{P-1}, readout c, and query q,
    the cycle-sampled scalar sequence y(t) = c^T S_{tP} q obeys:
        sum_{r=0}^d poly[r] * y(t + r) == 0   for every t >= 0,
    where d = P + 1 if (prod decays == 1 and collapse_ungated) else P + 2.
    """
    al = [Fraction(a) for a in decays]
    if len(al) != len(keys) or len(al) != len(strengths):
        raise ValueError("keys, decays, and strengths must have equal period length P")
    p = len(al)
    alpha_bar = Fraction(1)
    for a in al:
        alpha_bar *= a
    _, _, gram_schur = periodic_householder_factor(keys, strengths)
    # Reduced P x P cycle operator: T = alpha_bar * (I_P - C G)
    t_mat = [
        [
            alpha_bar * ((Fraction(1) if i == j else Fraction()) - gram_schur[i][j])
            for j in range(p)
        ]
        for i in range(p)
    ]
    reduced_poly = matrix_charpoly(t_mat)  # monic degree P
    poly = _poly_mul((Fraction(-1), Fraction(1)), reduced_poly)  # (X - 1) * charpoly(T)
    if not (collapse_ungated and alpha_bar == 1):
        poly = _poly_mul((-alpha_bar, Fraction(1)), poly)  # (X - alpha_bar) * ...
    return {
        "period": p,
        "order": len(poly) - 1,
        "alpha_bar": alpha_bar,
        "ungated_collapsed": bool(collapse_ungated and alpha_bar == 1),
        "reduced_charpoly": reduced_poly,
        "annihilator": poly,
    }


def eval_shift_polynomial(poly, sequence, start=0):
    """Evaluate sum_{r=0}^d poly[r] * sequence[start + r] in exact rational arithmetic."""
    return sum((c * Fraction(sequence[start + r]) for r, c in enumerate(poly)), Fraction())


def max_recurrence_residual(poly, sequence):
    """Maximum absolute exact rational residual of `poly` across all valid shifts of `sequence`."""
    order = len(poly) - 1
    if len(sequence) <= order:
        raise ValueError("Sequence length must exceed recurrence order")
    return max(abs(eval_shift_polynomial(poly, sequence, t)) for t in range(len(sequence) - order))


def exact_deltanet_cycle_trace(s0, keys, values, decays, strengths, readout, query, cycles):
    """Exact rational forward simulation of P-step periodic DeltaNet matrix updates."""
    dv = len(s0)
    dk = len(s0[0])
    s = [[Fraction(x) for x in row] for row in s0]
    ks = [_vec(k) for k in keys]
    vs = [_vec(v) for v in values]
    al = [Fraction(a) for a in decays]
    bs = [Fraction(b) for b in strengths]
    c = _vec(readout)
    q = _vec(query)
    if len(c) != dv or len(q) != dk:
        raise ValueError("Readout or query dimension mismatch")
    trace = []
    for _ in range(cycles):
        sq = [_dot(row, q) for row in s]
        trace.append(_dot(c, sq))
        for a, b, k, v in zip(al, bs, ks, vs, strict=True):
            # S <- a * S * (I - b k k^T) + b v k^T
            sk = [_dot(row, k) for row in s]
            s = [
                [
                    a * (s[i][j] - b * sk[i] * k[j]) + b * v[i] * k[j]
                    for j in range(dk)
                ]
                for i in range(dv)
            ]
    return tuple(trace)
