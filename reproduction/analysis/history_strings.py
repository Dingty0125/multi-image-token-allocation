"""Within-run M and C strings, with historical answers and gain membership kept separate."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import history_panel as hp

RUN = {'initial': 'I.', 'expanded': 'II.', 'current': ''}
SETS = dict(all=(), low=(96,), high=(384,), both=hp.WIDTHS,
            low_only=hp.WIDTHS, high_only=hp.WIDTHS)


def partition(a, b, changed, mask):
    """All input arrays are boolean. Changed refers to unequal decoded strings."""
    assert all(x.dtype == bool and x.shape == (hp.N,) for x in (a, b, changed, mask))
    assert not np.any((a ^ b) & ~changed)
    selected = mask & changed

    def size(x):
        return int(x.sum())

    z = dict(n=size(mask), different=size(selected),
             m_only=size(selected & a & ~b), c_only=size(selected & ~a & b),
             both_right=size(selected & a & b), both_wrong=size(selected & ~a & ~b))
    assert z['different'] == sum(z[k] for k in ('m_only', 'c_only', 'both_right', 'both_wrong'))
    return z


def anchors(p, grade, flip):
    for source, prefix in RUN.items():
        flags = {k: p.flagged(k, 'U0', prefix, flip) | p.flagged(k, 'V1', prefix, flip)
                 for k in hp.WIDTHS}
        for scope, members in p.membership(grade, prefix, flip).items():
            clear = np.ones(hp.N, bool)
            for k in SETS[scope]:
                clear &= ~flags[k]
            yield source, scope, members.astype(bool), clear


def arm(p, grade, flip, run, width, scopes):
    prefix = RUN[run]

    def pair(field):
        return tuple(p.get(field, width, t, prefix, flip) for t in ('U1', 'V0'))

    a, b = (x.astype(bool) for x in pair(grade))
    changed = np.not_equal(*pair('text'))
    clean = ~(p.flagged(width, 'U1', prefix, flip) | p.flagged(width, 'V0', prefix, flip))
    observed = ('amount', 'cap', 'first', 'length', 'margin')
    if prefix != 'I.':
        observed += ('tokens', 'gaps', 'tie')
    differs = {field: np.not_equal(*pair(field)) for field in observed}
    assert np.all(~differs['amount'] | changed)
    if 'tokens' in differs:
        assert np.all(~changed | differs['tokens'])
    rows = {}
    for source, scope, mask, anchor_clean in scopes:
        z = partition(a, b, changed, mask)
        z['clear'] = partition(a, b, changed, mask & anchor_clean & clean)
        z['other_changes'] = {field: int((mask & v).sum()) for field, v in differs.items()}
        rows.setdefault(source, {})[scope] = z
    assert len(rows) == len(RUN) and all(set(q) == set(SETS) for q in rows.values())
    assert rows['initial']['all'] == rows['expanded']['all'] == rows['current']['all']
    return rows


def analyze(root=hp.DATA):
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    result = {}
    for model in ('3', '7'):
        p = hp.Panel(model, root)
        by_dir = result[model] = {}
        for direction, flip in (('predicted', False), ('reversed', True)):
            by_grade = by_dir[direction] = {}
            for grade in hp.GRADES:
                scopes = list(anchors(p, grade, flip))
                by_grade[grade] = {run: {str(k): arm(p, grade, flip, run, k, scopes)
                                         for k in hp.WIDTHS} for run in RUN}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=hp.DATA)
    print(json.dumps(analyze(parser.parse_args().data), indent=2, allow_nan=False))
