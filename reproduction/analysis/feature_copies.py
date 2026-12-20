"""Whole-panel effects of replacing extra vectors on the two recorded receipt layouts."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import choices, history_panel as hp, item_components as ic


def contrast(intact, copies, flags, copy_flags):
    """Grade difference for distinct calls with independently variable flagged grades."""
    x, y, tx, ty = (np.asarray(a) for a in (intact, copies, flags, copy_flags))
    assert 0 < x.size and x.ndim == 1
    assert all(a.shape == x.shape and np.isin(a, (0, 1)).all() for a in (x, y, tx, ty))
    a = int(np.sum(x > y))
    b = int(np.sum(x < y))
    lo = int(np.sum(np.where(tx, 0, x))) - int(np.sum(np.where(ty, 1, y)))
    hi = int(np.sum(np.where(tx, 1, x))) - int(np.sum(np.where(ty, 0, y)))
    assert -x.size <= lo <= a-b <= hi <= x.size
    return dict(intact_only=a, copies_only=b, net=a-b, lo=lo, hi=hi)


def reduction(low, high):
    # The two widths also use disjoint calls.
    return dict(net=low['net']-high['net'], lo=low['lo']-high['hi'], hi=low['hi']-high['lo'])


def compare(p, grade, slot_flip, layout, weight, groups):
    assert layout in ('U', 'V') and weight in (0, 1) and grade in hp.GRADES
    assert type(slot_flip) is bool and groups and groups <= set(range(hp.G))
    a = layout + str(weight)
    b = 'copy' + a
    ix = np.isin(p.meta['group'], list(groups))
    assert ix.sum() == 8 * len(groups)
    levels = {}
    for k in hp.WIDTHS:
        def values(tag):
            return p.get(grade, k, tag, opposite=slot_flip)[ix]

        def flags(tag):
            return p.flagged(k, tag, opposite=slot_flip)[ix]

        tags = (a, b, 'rotate'+a, 'alt'+a, 'F'+str(weight))
        totals = {tag: int(values(tag).sum()) for tag in tags}
        effect = contrast(values(a), values(b), flags(a), flags(b))
        gaps = {tag: total-totals[b] for tag, total in totals.items() if tag != b}
        assert gaps[a] == effect['net']
        levels[str(k)] = dict(counts=totals, versus_copies=gaps, effect=effect)
    delta = reduction(*(levels[str(k)]['effect'] for k in hp.WIDTHS))
    return dict(n=int(ix.sum()), levels=levels, reduction=delta)


def analyze(root=hp.DATA):
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    _, masks = ic.partition(root)
    selected = choices.decide(root)['rktrain3'][0]
    panels = [hp.Panel(m, root) for m in ('3', '7')]
    for field in hp.META:
        assert np.array_equal(panels[0].meta[field], panels[1].meta[field])
    assert panels[0].slot.tolist() == selected
    inputs = product(panels, hp.GRADES, (False, True), ('U', 'V'), (0, 1))
    rows = []
    for p, grade, flip, layout, w in inputs:
        scopes = {key: compare(p, grade, flip, layout, w, groups) for key, groups in masks.items()}
        rows.append(dict(model=p.model, grade=grade, reversed=flip, layout=layout, weight=w, **scopes))
    assert len(rows) == 32
    v = [row for row in rows if row['layout'] == 'V' and not row['reversed']]
    assert len(v) == 8
    minimum = {key: min(r[key]['reduction']['lo'] for r in v) for key in masks}
    return dict(graph_sha256=ic.GRAPH_HASH, min_selected_V_lower=minimum, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=hp.DATA)
    print(json.dumps(analyze(parser.parse_args().data), indent=2, allow_nan=False))
