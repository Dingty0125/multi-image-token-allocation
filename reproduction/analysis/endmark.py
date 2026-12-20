"""Sensitivity of fixed pair and gallery comparisons to one final ASCII period."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from . import arrival_inputs as src, arrival_stats as stats

METRICS = stats.METRICS[:2]
PANELS = ('double', 'window', 'triple')
digest = src.digest


def filename(panel, root):
    if panel not in PANELS:
        raise ValueError(panel)
    return root/'arrival'/('endmark-'+panel+'.json.gz')


def bit(x):
    return type(x) is int and x in (0, 1)


def update(groups, action, labels, totals):
    """One physical answer, scored on one or more original records."""
    terminal, reserved, blank, pairs = action
    assert all(bit(x) for x in (terminal, reserved, blank))
    assert reserved+blank <= 1 and groups
    totals.update(calls=1, terminal=terminal)
    old_reserved, old_blank = groups[0][6:]
    assert groups[0][2:] == groups[-1][2:]
    if not terminal:
        assert (old_reserved, old_blank) == (reserved, blank)
    else:
        assert not (old_reserved or old_blank)
    totals.update(new_reserved=reserved-old_reserved, new_blank=blank-old_blank)
    for grade, score, ref in zip(groups, pairs, labels, strict=True):
        src.known.graded(grade)
        assert len(score) == 2 and all(type(x) in (int, float) for x in score)
        count, ends, empty = ref
        assert all(type(x) is int for x in ref)
        assert count > 0 and 0 <= empty <= ends <= count
        old = grade[0]
        if not (terminal or ends):
            assert list(score) == grade[:2]
        grade[:2], grade[6:] = score, [reserved, blank]
        src.known.graded(grade)
        now = grade[0]
        assert not blank or grade[:2] == [0, 0]
        if empty == count:
            assert grade[:2] == [0, 0]
        totals.update(grades=1, exact_before=int(old == 1), exact_after=int(now == 1),
                      gained=int(old < 1 and now == 1), lost=int(old == 1 and now < 1),
                      score_up=int(now > old), score_down=int(now < old))


def replace(panel, views, obj):
    assert obj['schema'] == 1 and obj['panel'] == panel
    assert set(obj) == {'schema', 'panel', 'order', 'data'}
    assert obj['order'] == digest(views)
    copies = deepcopy(views)
    total = {m: Counter() for m in src.READERS}
    references = Counter()
    for g, rows in zip(copies, obj['data'], strict=True):
        n = len(g['questions'])
        for q, row in zip(g['questions'], rows, strict=True):
            assert set(row) == {'answers', 'labels'}
            assert set(row['answers']) == set(src.READERS)
            assert len(q['targets']) == len(row['labels'])
            for c, t, e in row['labels']:
                references.update(records=1, strings=c, periods=t, dropped=e, all_dropped=int(e == c))
            for m, actions in row['answers'].items():
                r = q['readers'][m]
                assert set(actions) == set(r['calls'])
                for arm, value in actions.items():
                    update(r['calls'][arm], value, row['labels'], total[m])
                src.check_read(r, q['targets'], n, panel)
    if panel == 'window':
        for a, b in zip(obj['data'][::2], obj['data'][1::2], strict=True):
            assert [x['labels'] for x in a] == [x['labels'] for x in b]
    assert references['records'] == src.EXPECTED[panel][3]
    for k, x in total.items():
        assert x['calls'] == {'window': 7616, 'double': 7671, 'triple': 4264}[panel]
        assert x['grades'] >= x['calls']
        assert x['exact_after']-x['exact_before'] == x['gained']-x['lost']
    return copies, dict(references=dict(references), counts={k: dict(x) for k, x in total.items()})


def selected(report):
    fields = ['est', 'sim_lo', 'sim_hi', 'direction']
    out = {}
    for key in METRICS:
        original = report['panels'][key]
        row = out[key] = {'levels': original['eligible']}
        for family, names in stats.ci.labels(report['panel']).items():
            item = original[family]
            assert set(item['scores']) == set(names)
            table = {k: item[k] for k in ('planned', 'varied', 'seed', 'draws', 'critical', 'decisions')}
            table['scores'] = {name: {k: v[k] for k in fields if k in v}
                               for name, v in item['scores'].items()}
            row[family] = table
    return out


def report(panel, root=src.DATA):
    views, _ = src.read(panel, root)
    changes = src.known.pages.link.read(filename(panel, root))
    replaced, counters = replace(panel, views, changes)
    before = stats.report(panel, views)
    after = stats.report(panel, replaced)
    assert before['design'] == after['design'] and digest(views) == changes['order']
    return dict(panel=panel, design=before['design'], old=selected(before), changed=selected(after),
                source=digest(changes), **counters)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=PANELS)
    p.add_argument('--data', type=Path, default=src.DATA)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = report(args.panel, args.data)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
