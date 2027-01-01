from typing import Any
"""Minimum-norm decoder for a full-row-rank chart of released output-head contrasts."""
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

def _require_torch() -> Any:
    if torch is None:
        raise ImportError('Optional dependency torch is required; install sequence-optim[torch]')
    return torch

def _inference_mode():
    if torch is not None:
        return torch.inference_mode()
    return lambda fn: fn
import numpy as np


def interpolate(head_rows, scores):
    """Return one minimum-norm vector per input and the max observed contrast discrepancy."""
    if head_rows.ndim != 2 or scores.ndim != 2 or scores.shape[1] != len(head_rows) or len(head_rows) < 2:
        raise ValueError("Expected head rows and a corresponding score per input and row")
    if not torch.isfinite(head_rows).all() or not torch.isfinite(scores).all():
        raise ValueError("Nonfinite contrast source")
    w, z = head_rows.double(), scores.double()
    contrast = w[1:] - w[:1]
    observed = z[:, 1:] - z[:, :1]
    gram = contrast @ contrast.T
    factor, info = torch.linalg.cholesky_ex(gram)
    if int(info) != 0:
        raise ValueError("Chart differences are not independent")
    dual = torch.cholesky_solve(observed.T, factor)
    operand = dual.T @ contrast
    discrepancy = (operand @ contrast.T - observed).abs().max().item()
    return operand, discrepancy


def vocabulary_directions(operands, input_rows, output_rows, classes, *, count=10, max_chars=64):
    """Rank released input and output token directions against one reconstructed operand per original."""
    if (input_rows.ndim != 2 or input_rows.shape != output_rows.shape or operands.ndim != 2
            or input_rows.shape[1] != operands.shape[1] or len(classes.labels) != len(input_rows)
            or count < 1 or not torch.isfinite(operands).all()):
        raise ValueError("Incompatible operands and vocabulary directions")
    names = ("input", "output", "joint")
    q = torch.nn.functional.normalize(operands.float(), dim=1)
    scores = {name:np.empty((len(q),len(input_rows)), dtype=np.float32) for name in names}
    for start in range(0,len(input_rows),4096):
        rows = slice(start,start+4096)
        for name, table in (("input",input_rows), ("output",output_rows)):
            block = table[rows].float()
            if not torch.isfinite(block).all():
                raise ValueError("Nonfinite released vocabulary row")
            scores[name][:,rows] = (q @ torch.nn.functional.normalize(block,dim=1).T).numpy()
        scores["joint"][:,rows] = (scores["input"][:,rows] + scores["output"][:,rows]) / 2
    valid = (classes.labels >= 0) & np.array([len(t) <= max_chars for t in classes.vocab])
    result = {}
    for name, table in scores.items():
        ribbons = []
        for row in table:
            order = np.argsort(-row, kind="stable")
            ids = list(classes.ribbon(order[valid[order]], count).values())
            if len(ids) != count:
                raise ValueError("Too few distinct renderable token directions")
            ribbons.append(ids)
        result[name] = ribbons
    return result


def central_depth(responses, preference):
    """Pick a medoid using the centered, unit-length score pattern at each coda depth."""
    z = np.asarray(responses, dtype=np.float64)
    preference = tuple(preference)
    if (z.ndim != 2 or min(z.shape) < 1 or not np.isfinite(z).all()
            or sorted(preference) != list(range(len(z)))):
        raise ValueError("Expected finite depth by feature scores and an ordered list of depths")
    centered = z - z.mean(axis=1, keepdims=True)
    length = np.linalg.norm(centered, axis=1)
    valid = length > 0
    if not valid.any():
        return preference[0]
    unit = np.zeros_like(centered)
    unit[valid] = centered[valid] / length[valid, None]
    # Every valid row has self-similarity one. Keeping it in the common sum
    # makes identical score patterns tie exactly in the implemented arithmetic.
    totals = unit @ unit.sum(axis=0)
    return max((i for i in preference if valid[i]), key=totals.__getitem__)


def spacing_pairs(vocabulary, size):
    """Pair bare lowercase words with their one-leading-space tokens in tokenizer order."""
    if type(size) is not int or size < 2:
        raise ValueError("A word chart needs at least two rows")
    first = {}
    for i, token in enumerate(vocabulary):
        first.setdefault(token, i)
    pairs = []
    for token, bare in first.items():
        if len(token) >= 2 and token.isascii() and token.isalpha() and token.islower():
            spaced = first.get(" " + token)
            if spaced is not None:
                pairs.append((max(bare, spaced), token, bare, spaced))
    if len(pairs) < size:
        raise ValueError("Vocabulary has too few distinct spelling pairs")
    return np.asarray([(b, s) for _, _, b, s in sorted(pairs)[:size]], dtype=np.int64)


@_inference_mode()
def spacing_chart(head, native_logits, classes, pairs, *, paired, size=10):
    """Interpolate one- or two-surface contrasts and score all renderable output classes."""
    pairs = np.asarray(pairs)
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or not np.issubdtype(pairs.dtype, np.integer)
            or len(np.unique(pairs)) != pairs.size or np.any(pairs < 0) or np.any(pairs >= len(head))
            or head.ndim != 2 or native_logits.ndim != 2 or native_logits.shape[1] != len(head)
            or len(classes.vocab) != len(head) or size < 1):
        raise ValueError("Mismatched word chart, vocabulary or native scores")
    bare, spaced = pairs.T
    if (not np.array_equal(classes.labels[bare], classes.labels[spaced]) or np.any(classes.labels[bare] < 0)
            or len(np.unique(classes.labels[bare])) != len(pairs)):
        raise ValueError("The two surface forms must render to the same eligible class")
    words = head[bare].double()
    observed = torch.from_numpy(np.asarray(native_logits[:, bare], dtype=np.float64))
    if paired:
        words = (words + head[spaced].double()) / 2
        observed = (observed + torch.from_numpy(np.asarray(native_logits[:, spaced], dtype=np.float64))) / 2
    operand, solve_error = interpolate(words, observed)
    scores = np.empty((len(operand), len(head)), dtype=np.float64)
    for start in range(0, len(head), 4096):
        block = head[start:start + 4096].double()
        scores[:, start:start + len(block)] = (operand @ block.T).numpy()
    measured = scores[:, bare]
    if paired:
        measured = (measured + scores[:, spaced]) / 2
    target = observed.numpy()
    error = float(np.max(np.abs((measured - measured[:, :1]) - (target - target[:, :1]))))
    eligible = (classes.labels >= 0) & np.array([len(t) <= 64 for t in classes.vocab])
    scores[:, ~eligible] = -np.inf
    ribbons = []
    for row in scores:
        order = np.argsort(-row, kind="stable")
        result = list(classes.ribbon(order[eligible[order]], size).values())
        if len(result) != size:
            raise ValueError("Insufficient renderable spelling classes")
        ribbons.append(result)
    return ribbons, {"max_solve_error": solve_error, "max_full_head_error": error}


def check_read_transfer():
    raise ImportError('Optional coda_trajectory helper requires full workspace checkout')
    z = np.array([[1., 3., 4.], [8., 8., 8.], [1., 3., 4.], [4., 1., 3.]])
    order = (2, 1, 0, 3)
    scaled = z * np.array([4., 1., 8., 2.])[:, None] + np.arange(4)[:, None]
    if (central_depth(z, order), central_depth(scaled, order), central_depth(z * 0, order)) != (2, 2, 2):
        raise AssertionError("Changed shape, ties or flat fallback in the depth selector")
    vocab = ["ab", " cd", "cd", " ab", "ab", "X"]
    pairs = spacing_pairs(vocab, 2)
    if pairs.tolist() != [[2, 1], [0, 3]]:
        raise AssertionError("Tokenizer order or first spelling representative changed")
    classes = SpellingClasses(vocab, lambda _: False)
    eye = torch.eye(2)
    toy = SpellingClasses(["A","B"], lambda _:False)
    same = vocabulary_directions(eye,eye,eye,toy,count=1)
    swapped = vocabulary_directions(eye,eye.flip(0),eye,toy,count=1)
    if (any(lines != [[0],[1]] for lines in same.values())
            or swapped != {"input":[[1],[0]],"output":[[0],[1]],"joint":[[0],[0]]}):
        raise AssertionError("One-source input/output directions or stable ties changed")
    w = torch.tensor([[2.,0.], [0.,1.], [0.,3.], [0.,0.], [2.,0.], [-1.,0.]])
    a = np.array([[10.,5.,5.,0.,10.,0.], [5.,5.,5.,5.,5.,0.]])
    twins, err = spacing_chart(w, a, classes, pairs, paired=True, size=2)
    bare, _ = spacing_chart(w, a, classes, pairs, paired=False, size=2)
    if twins[0] != twins[1] or bare[0] == bare[1] or err["max_full_head_error"] > 1e-12:
        raise AssertionError("An equal and opposite spelling change altered a pair mean")
    try:
        spacing_chart(w, a, classes, pairs[:, ::-1].copy() * 0, paired=True)
    except ValueError:
        return True
    raise AssertionError("An invalid word chart was accepted")


def check():
    w = torch.tensor([[1.,0.,0.],[2.,0.,0.],[1.,3.,0.]], dtype=torch.float64)
    x = torch.tensor([[2.,5.,101.],[1.,-2.,18.]], dtype=torch.float64)
    u, discrepancy = interpolate(w, x @ w.T + 700.)
    if discrepancy > 1e-12 or not torch.allclose(u, x * x.new_tensor([1.,1.,0.]), atol=1e-12, rtol=0):
        raise AssertionError("Retained head differences or orthogonal component changed")
    try:
        interpolate(w[[0,1,1]], x @ w.T)
    except ValueError:
        return True
    raise AssertionError("Rank-deficient chart accepted")
