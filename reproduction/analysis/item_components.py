"""Fixed-count sensitivity to connected receipt menu items, without resampling."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import choices, history_panel as hp, overlap

GRAPH_HASH = 'bfd994de8248947c20fec504353d97cbf1f9ffea26e3bdd142e4ee6d02d91718'
RUNS = (('I', 'I.'), ('II', 'II.'), ('III', ''))
NAMES = ('A', 'D', 'gains', 'common', 'forward', 'reverse')
METRICS = ('A', 'D', 'net')


def partition(root):
    path = root / 'overlap.json.gz'
    assert sha256(path.read_bytes()).hexdigest() == GRAPH_HASH
    graph = overlap.read(path)
    labels = [r[4] for r in graph['rows']]
    counts = Counter(labels)
    assert len(counts) == 91 and counts.most_common(2) == [(1, 78), (27, 6)]
    assert sum(n == 1 for n in counts.values()) == 80
    isolated = {r[0] for r in graph['rows'] if r[3]}
    outside = {g for g, h in enumerate(labels) if h != 1}
    assert isolated < outside and (len(isolated), len(outside)) == (67, 108)
    return labels, {'full': set(range(186)), 'outside': outside, 'isolated': isolated}


def erasure(values):
    """Apply the pair omission calculation to entire component totals."""
    return overlap.omit(list(values))


def count(low, high):
    """Each row uses B, M, C and O from the same request and execution."""
    assert low.shape == high.shape and low.ndim == 2 and low.shape[1] == 4
    assert all(np.isin(w, (0, 1)).all() for w in (low, high))
    b, m, c, o = high.astype(np.int64).T
    gain = (1 - b) * o
    common = gain * (1 - low[:, 0]) * low[:, 3]
    d = m - c
    start = low[:, 1].astype(np.int64) - low[:, 2].astype(np.int64)
    forward = common * (start == -1) * (d == 1)
    reverse = common * (start == 1) * (d == -1)
    return np.stack([d, gain*d, gain, common, forward, reverse], axis=1).astype(np.int64)


def summary(terms, labels, masks):
    assert terms.shape == (8*len(labels), len(NAMES))
    totals = terms.reshape(len(labels), 8, len(NAMES)).sum(axis=1).tolist()
    results = {}
    for scope, members in masks.items():
        assert members and members <= set(range(len(labels)))
        grouped = [totals[i] for i in sorted(members)]
        values = [sum(x) for x in zip(*grouped, strict=True)]
        a, d, g, j, f, r = values
        assert f+r <= j <= g <= 8*len(members) and abs(d) <= g
        results[scope] = dict(pairs=len(members), **dict(zip(NAMES, values, strict=True)))
    units = defaultdict(list)
    for lab, (a, d, _, _, f, r) in zip(labels, totals, strict=True):
        units[lab].append((a, d, f-r))
    vectors = [tuple(map(sum, zip(*rows, strict=True))) for rows in units.values()]
    results['erase'] = dict(zip(METRICS, map(erasure, zip(*vectors, strict=True)), strict=True))
    return results


def panel_counts(reader, labels, masks):
    records = []
    for grade in hp.GRADES:
        for name, prefix in RUNS:
            endpoints = [np.stack([reader.get(grade, k, t, prefix) for t in hp.BASIC], axis=1)
                         for k in hp.WIDTHS]
            values = summary(count(*endpoints), labels, masks)
            records.append(dict(model=reader.model, grade=grade, run=name, **values))
    return records


def analyze(root=hp.DATA):
    if not __debug__:
        raise RuntimeError('Assertions required.')
    labels, masks = partition(root)
    slot = choices.decide(root)['rktrain3'][0]
    # Panel verifies both historical record sets and all six metadata columns.
    readers = [hp.Panel(size, root) for size in ('3', '7')]
    for key in hp.META:
        assert np.array_equal(readers[0].meta[key], readers[1].meta[key])
    assert readers[0].slot.tolist() == slot
    rows = [r for p in readers for r in panel_counts(p, labels, masks)]
    assert len(rows) == 12
    return dict(components=len(set(labels)), graph_sha256=GRAPH_HASH, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=hp.DATA)
    print(json.dumps(analyze(parser.parse_args().data), indent=2, allow_nan=False))
