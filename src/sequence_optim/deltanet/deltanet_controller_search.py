"""Whole-word equality for finite controllers with affine rational memory and scalar outputs."""

from collections import deque
from fractions import Fraction

from .._linear_packets_shim import matrix_rank, qmatrix


def shortest_affine_witness(alphabet, transitions, reads, first, second):
    """Return a shortest chronological distinguishing word, or None for equality on all words.

    A configuration is (control, memory). Each reads[c] is (row, offset),
    and transitions[c, a] is (destination, matrix, bias). Every declared letter
    must have a transition at every control. All supplied numeric inputs are
    interpreted as rational values, including the exact binary value of floats.
    """
    def vector(items):
        return tuple(map(Fraction, items))

    def dot(x, y):
        return sum((a*b for a, b in zip(x, y, strict=True)), Fraction())

    letters = tuple(alphabet)
    states = tuple(reads)
    state_index = {c: i for i, c in enumerate(states)}
    width = len(first[1])
    dim = (width+1)*len(states)
    initial = [Fraction()] * dim
    for sign, (c, x) in ((1, first), (-1, second)):
        if len(x) != width:
            raise ValueError("unequal input memory dimensions")
        start = (width+1)*state_index[c]
        for j, t in enumerate((*vector(x), Fraction(1))):
            initial[start+j] += sign*t
    output = []
    table = {}
    for i, c in enumerate(states):
        row, offset = reads[c]
        if len(row) != width:
            raise ValueError("readout width disagrees with the memory")
        output.extend((*vector(row), Fraction(offset)))
        for a in letters:
            dest, mat, bias = transitions[c, a]
            matrix = tuple(map(vector, mat))
            bias = vector(bias)
            if len(matrix) != width or len(bias) != width or any(len(v) != width for v in matrix):
                raise ValueError("transition dimensions disagree with the memory")
            table[i, a] = (state_index[dest], matrix, bias)

    def advance(z, a):
        result = [Fraction()] * dim
        for i in range(len(states)):
            start = i*(width+1)
            x, mass = z[start:start+width], z[start+width]
            dest, matrix, bias = table[i, a]
            end = dest*(width+1)
            for j, (row, b) in enumerate(zip(matrix, bias, strict=True)):
                result[end+j] += dot(row, x) + mass*b
            result[end+width] += mass
        return tuple(result)

    queue = deque([(tuple(initial), ())])
    basis = []
    while queue:
        z, word = queue.popleft()
        if dot(output, z):
            return word
        if matrix_rank(qmatrix([*basis, z])) == len(basis):
            continue
        basis.append(z)
        queue.extend((advance(z, a), word + (a,)) for a in letters)
    return None
