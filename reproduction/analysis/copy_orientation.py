"""Retrospective direct comparison of the two copyU0 orientations at fixed sites and weights."""
from pathlib import Path
from itertools import product
import argparse
import json

import numpy as np

from . import history_panel as hp, feature_copies, item_components, choices


def counts(p, k, grade, mask):
    """P leaves all selected features intact. R leaves the other image intact."""
    take = lambda fld, tag, flip: p.get(fld, k, tag, opposite=flip)[mask]
    b = take(grade, 'U0', False)
    assert np.array_equal(b, take(grade, 'U0', True))
    a, r = [take(grade, 'copyU0', flip) for flip in (False, True)]
    flags = [p.flagged(k, 'copyU0', opposite=flip)[mask] for flip in (False, True)]
    changes = feature_copies.contrast(a, r, *flags)
    changes['selected_only'] = changes.pop('intact_only')
    changes['opposite_only'] = changes.pop('copies_only')
    totals = dict(selected=int(a.sum()), opposite=int(r.sum()), baseline=int(b.sum()))
    return dict(n=int(mask.sum()), **totals, **changes,
                selected_vs_b=int((a-b).sum()), opposite_vs_b=int((r-b).sum()))


def analyze(root=hp.DATA):
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    graph, scopes = item_components.partition(root)
    assert len(graph) == hp.G
    selected = choices.decide(root)['rktrain3'][0]
    records = []
    for size in ('3', '7'):
        p = hp.Panel(size, root)
        assert p.slot.tolist() == selected
        for k, grade, (scope, members) in product(hp.WIDTHS, hp.GRADES, scopes.items()):
            mask = np.isin(p.meta['group'], list(members))
            total = counts(p, k, grade, mask)
            assert total['n'] == 8 * len(members)
            row = dict(model=size, width=k, grade=grade, scope=scope, total=total)
            for field, n in [('display', 2), ('prompt', 4)]:
                parts = [counts(p, k, grade, mask & (p.meta[field] == i)) for i in range(n)]
                assert all(v['n'] * n == total['n'] for v in parts)
                assert all(sum(v[j] for v in parts) == total[j] for j in total)
                row[field] = parts
            records.append(row)
    assert len(records) == 24
    return dict(rows=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=hp.DATA)
    print(json.dumps(analyze(parser.parse_args().data), indent=2, allow_nan=False))
