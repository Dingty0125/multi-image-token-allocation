"""Validate complete reference lists against the upstream evaluator, without exporting strings."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from analysis import reference_menu as menu
from . import references as raw
from .score import read, item

data, p = menu.data, menu.p


def recovered(work, root):
    views, obj, _ = data.read(root)
    expected, audit = raw.generate(work, root)
    assert obj == expected
    parents = {m: 'arweval'+m for m in data.MODELS}
    _, groups, _, source = raw.arrival.layout.link_panel(work, parents['3'])
    strings = []
    for j, group in enumerate(groups):
        prior = {m: read(item(work, k, j))['galleries'] for m, k in parents.items()}
        for i, question in enumerate(group['galleries'][0]['items']):
            labels = source[question['qid']]['labels']
            outputs = [prior[m][d]['records'][i]['answers'][k]['pred'] for d,m,k in data.KEYS]
            entry, values = raw.classify(outputs, labels)
            assert entry == obj['items'][4*j+i]
            strings.append((labels, values))
    return menu.table(views, obj), strings, audit


def check(work, root, report, callback=None):
    rows, strings, prior = recovered(work, root)
    assert len(rows) == len(strings) == 476
    counts = Counter()
    for name, result in report['contrasts'].items():
        est = sum(w*g[k] for net,g,_,_ in rows for k,w in net[name].items())
        assert est/(p.DIV*476) == result['est']
        seen = set()
        for i, ids in result['certificate']:
            assert i not in seen and ids == sorted(set(ids)) and ids
            seen.add(i)
            labels, texts = strings[i]
            net, g, h, sim = rows[i]
            additions = [texts[k] for k in ids]
            assert all(additions) and not set(additions).intersection(map(raw.norm, labels))
            counts.update(keys=1, multi=int(len(ids)>1), additions=len(ids))
            prev = est
            for k, w in net[name].items():
                before, after = raw.scores(labels+additions, texts[k])
                if callback is not None:
                    callback(labels+additions, texts[k], before, after)
                value = data.fixed(before[0])
                assert value == min(h[k], max(g[k], max(sim[a][k] for a in ids)))
                est += w*(value-g[k])
                counts.update(checks=1)
            assert abs(prev) > 0 and (prev > est if prev > 0 else prev < est)
        assert len(seen) == result['changed']
        assert est/(p.DIV*476) == result['at']
        if result['finite'] is not None and result['finite'] > 0:
            assert prev/(p.DIV*476) == result['prior'] and prev*est <= 0
    return dict(**counts, original_checks=prior['reference_checks'])


if __name__ == '__main__':
    args = ArgumentParser(description=__doc__)
    args.add_argument('--work', type=Path, default=Path('work'))
    work = args.parse_args().work
    folder = work/'graded'
    print(check(work, folder, menu.study(folder, check=True)))
