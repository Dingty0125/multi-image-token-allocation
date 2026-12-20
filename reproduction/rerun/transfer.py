"""Reconstruct the matched-reader experiment from both checkpoints' predictions."""
import argparse
import gzip
import json
from pathlib import Path
from .score import (checked, digest, inventory, item, plan, read, request, request_choice,
                    store_grade)
from .wording import response
from analysis import transfer
from crossed_design import GRID, RANK, plan as spatial_plan
from route import two_scores


def predictions(source, items, probe, relay, display):
    """Recompute preview decisions from score pairs. This does not use the target slot."""
    choices = []
    main = probe['orders'][display]
    hints = relay['orders'][display]
    assert main['flip'] == hints['flip'] == display
    for j in range(4):
        sentence = request(source, items, *divmod(j, 2))
        signal = request_choice(sentence, main['signals'])
        clause, full = [two_scores(*v['scores']) for v in hints['signals'][j]]
        pointer = main['prompts'][j]['pointer_full']
        digit = two_scores(*pointer['logits'])
        assert digit == pointer['pick']
        choices.append([signal, clause, full, digit])
    return choices


def matched_panel(source, labels, raw, layout, display):
    """Return scores in display order. Keep the command and numerical bias independent."""
    a, b = raw
    labels = labels[::1-2*display]
    for x, y in zip(a['hints'], b['hints'], strict=True):
        for k in ('all_input_ids', 'user'):
            assert x[k] == y[k]
        assert x['pack']['pos_sha'] == y['pack']['pos_sha']
    panel = []
    for r, order in zip(RANK, raw, strict=True):
        assert order['flip'] == display and order['plan'] == layout
        graded = []
        for hint in order['hints']:
            check = hint['check']
            assert check['verified'] == 2*check['layers']
            assert check['layers'] == {'3b':36, '7b':28}[r]
            assert len(hint['answers']) == len(layout['recipe'])
            graded.append([response(source, labels, y) for y in hint['answers']])
        ranks = []
        for rank in RANK:
            cols = layout['methods'][rank]['outputs']
            assert len(cols) == len(GRID)
            for j, (n, m) in zip(cols, GRID, strict=True):
                row, u, v = layout['recipe'][j]
                positions = layout['ids'][row]
                assert len(set(positions)) == 288 and sum(p < 384 for p in positions) == n
                assert u == m and u+v == 288
            ranks.append([[g[j] for j in cols] for g in graded])
        panel.append(ranks)
    return panel


def generate(root, corpus):
    assert corpus in ('h','c')
    source = 'photo' if corpus == 'h' else 'cord'
    suffix = corpus+'eval'
    for t in plan(['y'+suffix+m for m in '37']):
        checked(t, root)
    groups, _, index = inventory(root, source, 'eval')
    ids = {k: j for j, k in enumerate(sorted(k for k, _ in groups))}
    assert len(ids) == len(groups)
    for m in '37':
        assert read(root/('p'+suffix+m)/'spec.json')['index'] == index
    result = []
    for i, (uid, items) in enumerate(groups):
        def files(prefix):
            return [item(root, prefix+suffix+m, i) for m in '37']
        parents = files('p')
        probes = list(map(read, parents))
        relays = list(map(read, files('r')))
        readers = list(map(read, files('y')))
        links = dict(zip(RANK, map(digest, parents), strict=True))
        for rank, p, r, y, path in zip(RANK, probes, relays, readers, files('r'), strict=True):
            assert p['key'] == r['key'] == y['key'] == uid
            assert p['value'] == r['visual'] == y['visual']
            assert r['parent'] == y['parent'] == links[rank]
            assert y['saliency'] == links and y['relay'] == digest(path)
        orders = []
        for display in (0,1):
            choices = [predictions(source, items, p, r, display)
                       for p, r in zip(probes, relays, strict=True)]
            weights = {rank:p['weights'][::1-2*display]
                       for rank,p in zip(RANK, probes, strict=True)}
            reads = matched_panel(source, items, [y['orders'][display] for y in readers],
                                  spatial_plan(weights), display)
            orders.append(dict(routes=choices, reads=reads))
        result.append(dict(group=ids[uid], orders=orders))
    return dict(source=source, grid=[list(t) for t in GRID], routes=list(transfer.RULES),
                pairs=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus', choices=('h','c'))
    parser.add_argument('--work', type=Path, default=Path('work'))
    parser.add_argument('--require-identical', action='store_true')
    args = parser.parse_args()
    data = generate(args.work, args.corpus)
    file = data['source']+'.json.gz'
    dest = args.work/'graded'/'transfer'/file
    store_grade(data, dest)
    assert json.loads(gzip.decompress(dest.read_bytes())) == data
    identical = data == transfer.load(transfer.DATA/file)
    print(data['source'], len(data['pairs']), 'pairs. Matches archived grades', identical)
    if args.require_identical and not identical:
        raise ValueError('different grades')


if __name__ == '__main__':
    main()
