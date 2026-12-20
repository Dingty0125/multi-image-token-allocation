"""Regrade archived responses with one terminal period removed from both sides."""
from argparse import ArgumentParser
from pathlib import Path
from analysis import endmark as calc
from .score import item, read, store_grade
from . import arrival, balanced
from .balanced_compare import mark
from .reserved import scores


def clean(s):
    return s.lower().strip().removesuffix('.').strip()


def references(labels):
    assert labels and all(k.strip() for k in labels)
    out = [clean(k) for k in labels]
    counts = [len(labels), sum(x.strip().endswith('.') for x in labels), out.count('')]
    return [x for x in out if x], counts


def pair(labels, pred, check=None):
    if not labels:
        return [0., 0.]
    before, after = scores(labels, pred)
    if check is not None:
        check(labels, pred, before, after)
    assert all((x == 1.) == bool(y) for x, y in (before, after))
    return [before[0], after[0]]


def two(work, key, root):
    """Retrieve original records in the gallery order used by the width experiment."""
    original, _ = calc.src.known.cohort(root)
    matched = calc.src.matching(original['rows'])
    spec, parts, _, m = balanced.manifest(work, key)
    n = 0
    for i, unit in enumerate(parts):
        obj = read(item(work, key, i))
        prior = read(item(work, spec['source'], i))
        for g, q, old in zip(unit['galleries'], obj['galleries'], prior['galleries'], strict=True):
            rows = list(balanced.layout.check_gallery(old, g, q, m, spec['extra']))
            bases = [ids[0] for ids in matched[n]]
            assert len(bases) == len(q['records'])
            assert rows and len(rows) == sum(map(len, matched[n]))
            out = []
            for ids, rec in zip(matched[n], q['records'], strict=True):
                orig = [original['rows'][i] for i in ids]
                records = [rows[r['iteration']] for r in orig]
                assert all(r['gallery'] == n for r in orig)
                assert all(x[2] is rec for x in records) and sum(x[4] for x in records) == 1
                out.append(([x[0]['labels'] for x in records], rec['answers']))
            yield out
            n += 1
    assert n == len(matched) == 184


def later(work, key):
    _, parts, _, refs = arrival.layout.link_panel(work, key)
    for i, unit in enumerate(parts):
        obj = read(item(work, key, i))
        for g, logged in zip(unit['galleries'], obj['galleries'], strict=True):
            groups = arrival.sel.requests(g, logged)
            rows = []
            for qs, rec in zip(groups, logged['records'], strict=True):
                assert all(q['qsha'] == rec['question_sha'] for q in qs)
                rows.append(([refs[q['qid']]['labels'] for q in qs], rec['answers']))
            yield rows


def generate(panel, work, root, check=None):
    views, _ = calc.src.read(panel, root)
    template = [[dict(answers={}) for _ in g['questions']] for g in views]
    prior = None
    for m in calc.src.READERS:
        if panel == 'double':
            key = 'bpeval'+m
            base, _ = balanced.generate(work, key, root)
            reference = root/calc.src.known.filename(m)
            stream = two(work, key, root)
        else:
            key = calc.src.OUTPUTS[panel]+m
            base, _ = arrival.generate(work, key, root)
            reference = calc.src.folder(root, key)
            stream = later(work, key)
        assert base == calc.src.known.pages.link.read(reference)
        new = []
        for g, outputs, cases in zip(views, template, stream, strict=True):
            for row, q, (refs, answers) in zip(outputs, g['questions'], cases, strict=True):
                new.append(refs)
                keys, counts = zip(*(references(labels) for labels in refs))
                assert row.setdefault('labels', list(counts)) == list(counts)
                record = q['readers'][m]['calls']
                assert set(record) == set(answers)
                table = row['answers'][m] = {}
                for code, v in answers.items():
                    assert record[code] == [mark(v, labels, check) for labels in refs]
                    pred = clean(v['pred'])
                    table[code] = [int(v['pred'].strip().endswith('.')), int(pred == 'none'), int(not pred),
                                   [pair(labels, pred, check) for labels in keys]]
        if prior is None:
            prior = new
        assert prior == new
    if panel == 'window':
        assert len(prior) == 952
        for j in range(0, 952, 8):
            assert prior[j:j+4] == prior[j+4:j+8]
    obj = dict(schema=1, panel=panel, order=calc.digest(views), data=template)
    _, audit = calc.replace(panel, views, obj)
    return obj, audit


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=calc.PANELS)
    p.add_argument('--work', type=Path, default=Path('work'))
    args = p.parse_args()
    root = args.work/'graded'
    obj, info = generate(args.panel, args.work, root)
    store_grade(obj, calc.filename(args.panel, root))
    print(info)
