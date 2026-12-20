"""Per-source log weights, in key order, with an explicit start for the intervention.

This module uses only the Python standard library. It specifies the operation
for one example. The inference implementation batches and vectorizes it.
"""
import math
from numbers import Integral, Real

def _finite(values, *, positive):
    out = tuple(values)
    if not out or not all(isinstance(v, Real) and not isinstance(v, bool)
                          and math.isfinite(v) and (v > 0 if positive else v >= 0) for v in out):
        raise ValueError('invalid nominal amounts or key weights')
    return out

def key_offsets(sources, amounts, *, shape=None):
    """Return additive offsets for visual key columns.

    sources[j] is the source index for a visual key or -1 for a nonvisual
    key. amounts[i] is the target sum of multipliers on source i. Its scale
    matters relative to text. A zero target suppresses direct access.
    shape[j] is an optional positive within-source weight at every column,
    with arbitrary positive placeholders for nonvisual keys.
    """
    ids = tuple(sources)
    totals = _finite(amounts, positive=False)
    if not any(totals):
        raise ValueError('at least one visual source must have positive weight')
    if any(isinstance(i, bool) or not isinstance(i, Integral) or
           not -1 <= i < len(totals) for i in ids):
        raise ValueError('unknown key origin')
    base = (1.0,) * len(ids) if shape is None else _finite(shape, positive=True)
    if len(ids) != len(base):
        raise ValueError('one shape coefficient per key required')
    groups = [[] for _ in totals]
    for j, i in enumerate(ids):
        if i >= 0:
            groups[i].append(j)
    shifts = [0.0] * len(ids)
    for indices, t in zip(groups, totals):
        if not indices and t > 0:
            raise ValueError('a positive target requires at least one surviving key')
        if t == 0:
            for j in indices:
                shifts[j] = -math.inf
            continue
        # Subtract the maximum log weight before exponentiating.
        logs = [math.log(base[j]) for j in indices]
        peak = max(logs)
        normalizer = math.log(math.fsum(math.exp(a - peak) for a in logs))
        offset = math.log(t) - normalizer
        for j, a in zip(indices, logs):
            shifts[j] = offset + (a - peak)
    return tuple(shifts)

def four_conditions(baseline, selected):
    """Return B, M, C, O as pairs of physical counts and nominal totals.

    The caller chooses the *same* within-source mask in B/M and C/O.
    Indices stay in original sequence order. Prefix states may differ
    between the two physical masks. At least one site per group is needed.
    """
    b = _finite(baseline, positive=True)
    a = _finite(selected, positive=True)
    if not all(isinstance(k, Integral) for k in b + a):
        raise ValueError('physical counts must be integers')
    if len(a) != len(b) or sum(a) != sum(b):
        raise ValueError('match the total width and number of sources')
    return {'B': (b,b), 'M': (b,a), 'C': (a,b), 'O': (a,a)}

def mask_slice(offsets, *, start, first_query, stop):
    """Reference causal mask for a suffix or a decode step, without padding.

    All indices count *physical* sequence entries. Rows [first_query, stop)
    attend to keys [0, stop). start is the index of the first instruction
    word. For prefix-only offsets, new columns are treated as nonvisual.
    In a cached model use its original rotary position ids independently.
    """
    if not all(isinstance(k, Integral) and not isinstance(k, bool)
               for k in (start, first_query, stop)):
        raise ValueError('integer indices required')
    if not 0 <= first_query < stop or start < 0:
        raise ValueError('invalid query interval')
    w = tuple(offsets)
    if any(not math.isfinite(v) and v != -math.inf for v in w):
        raise ValueError('mask must be finite or negative infinity')
    def one(q, k):
        if k > q:
            return -math.inf
        if q < start or k >= len(w):
            return 0.0
        return w[k]
    return tuple(tuple(one(q,k) for k in range(stop)) for q in range(first_query,stop))
