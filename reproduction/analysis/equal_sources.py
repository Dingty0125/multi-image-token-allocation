"""Compare late and early removal of repeated inputs while matching each source's nominal mass."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from . import choices, history_panel as hp, item_components

NAMES = ('copyU', 'hidecopyU', 'F', 'U')
STAGES = 'ADFU'


def linked(a, b, pair):
    """Give each flagged call one grade and keep it fixed within a four-bit pattern."""
    # Stages are A, D, F, U on input. Code bins put the intact control U first.
    powers = np.asarray([4, 2, 1, 8])
    observed = powers @ a
    movable = powers @ b
    result = {}
    lower = np.full(len(pair), 2)
    upper = np.full(len(pair), -2)
    for code in range(16):
        seen = observed == code
        fixed = seen & (movable == 0)
        possible = ((observed ^ code) & (15 ^ movable)) == 0
        assert np.all(~seen | possible)
        direction = int(code == 4) - int(code == 11)
        lower[possible] = np.minimum(lower[possible], direction)
        upper[possible] = np.maximum(upper[possible], direction)
        result[format(code, '04b')] = dict(
            n=int(seen.sum()), groups=int(np.unique(pair[seen]).size), clear=int(fixed.sum()),
            clear_groups=int(np.unique(pair[fixed]).size), possible=int(possible.sum()))
    assert np.all(lower <= upper)
    lo, hi = int(lower.sum()), int(upper.sum())
    net = result['0100']['n'] - result['1011']['n']
    assert lo == result['0100']['clear'] - result['1011']['possible'] <= net
    assert hi == result['0100']['possible'] - result['1011']['clear'] >= net
    return dict(UADF=result, unique=dict(net=net, lo=lo, hi=hi))


def summarize(grades, flags, tokens, text, groups):
    """A, D and F give a three-step path. U is a separate intact comparator."""
    a, b, c, d = [np.asarray(x) for x in (grades, flags, tokens, text)]
    pair = np.asarray(groups)
    assert pair.ndim == 1 and len(pair) > 0
    assert all(z.shape == (4, len(pair)) for z in (a, b, c, d))
    assert np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all()
    assert (c >= 0).all() and (d >= 0).all()
    b = b.astype(bool)
    path = 4*a[0].astype(int) + 2*a[1].astype(int) + a[2].astype(int)
    clear = ~np.any(b[:3], axis=0)
    patterns = {format(x, '03b'): [int(np.sum(path == x)), int(np.sum((path == x) & clear))]
                for x in range(8)}
    levels = {s: int(row.sum()) for s, row in zip(STAGES, a, strict=True)}
    changes = {}
    for i, j in combinations(range(4), 2):
        x, y = a[i], a[j]
        up, down = x > y, x < y
        safe = ~(b[i] | b[j])
        neq, txt, ids = x != y, d[i] != d[j], c[i] != c[j]
        assert np.all((~neq | txt) & (~txt | ids))
        lo = int(np.where(b[i], 0, x).sum()) - int(np.where(b[j], 1, y).sum())
        hi = int(np.where(b[i], 1, x).sum()) - int(np.where(b[j], 0, y).sum())
        net = int(up.sum()) - int(down.sum())
        assert lo <= net == levels[STAGES[i]] - levels[STAGES[j]] <= hi
        changes[STAGES[i]+STAGES[j]] = dict(
            left=int(up.sum()), right=int(down.sum()), net=net, lo=lo, hi=hi,
            tokens=int(ids.sum()), text=int(txt.sum()), grade=int(neq.sum()),
            clear_left=int((up & safe).sum()), clear_right=int((down & safe).sum()),
            pairs=int(np.unique(pair[neq]).size), clear_pairs=int(np.unique(pair[neq & safe]).size))
    assert changes['AD']['net'] + changes['DF']['net'] == changes['AF']['net']
    assert changes['AD']['grade'] + changes['DF']['grade'] == (
        changes['AF']['grade'] + 2*(patterns['010'][0]+patterns['101'][0]))
    return dict(n=len(pair), levels=levels, changes=changes, path=patterns, **linked(a, b, pair))


def analyze(root=hp.DATA):
    if not __debug__:
        raise RuntimeError('Enable assertions.')
    _, scopes = item_components.partition(root)
    selected = choices.decide(root)['rktrain3'][0]
    rows = []
    for model in ('3', '7'):
        p = hp.Panel(model, root)
        group = p.meta['group']
        assert p.slot.tolist() == selected
        masks = {t: np.isin(group, list(subset)) for t, subset in scopes.items()}
        masks.update(preview_hit=p.slot == p.meta['annotated'], preview_miss=p.slot != p.meta['annotated'])
        assert {key: int(z.sum()) for key, z in masks.items()} == dict(
            full=1488, outside=864, isolated=536, preview_hit=1472, preview_miss=16)
        for k, g, w, flip in product(hp.WIDTHS, hp.GRADES, (0, 1), (False, True)):
            tags = [s + str(w) for s in NAMES]

            def data(key):
                return np.stack([p.get(key, k, v, opposite=flip) for v in tags])

            arrays = (data(g), data('cap') | data('tie'), data('tokens'), data('text'))
            out = {t: summarize(*(a[:, m] for a in arrays), group[m]) for t, m in masks.items()}
            for tag in STAGES:
                assert out['full']['levels'][tag] == sum(
                    out[key]['levels'][tag] for key in ('preview_hit', 'preview_miss'))
            rows.append(dict(model=model, width=k, grade=g, weight=w, reversed=flip, scopes=out))
    assert len(rows) == 32
    return dict(stages=dict(zip(STAGES, NAMES, strict=True)), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=hp.DATA)
    print(json.dumps(analyze(parser.parse_args().data), indent=2, allow_nan=False))
