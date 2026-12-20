"""Regenerate the anonymous overlap counts from verified validation questions only."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter
import gzip
import json
import sys
import unicodedata

if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent/'programs'))
    from analysis import question_groups as tg
else:
    import question_groups as tg
import window_design as d

REVISION = '3e070b8632f856d5d4f6b34f329b1be947bdaeb3'
HASH = 'af8b795a0b30fc560bce510a8c3836b3683bef5cad48c371bb94ad4fd699eb0a'


def roster(work):
    """Only the established identities, lengths, order fingerprints and parquet addresses."""
    raw = (work/'mp_data'/'index.json').read_bytes()
    assert sha256(raw).hexdigest() == HASH
    source = json.loads(raw)
    dataset = source['dataset']
    assert dataset['repo'] == 'jasberr/MP-DocVQA' and dataset['revision'] == REVISION
    assert dataset['split'] == 'val' and len(dataset['files']) == 29
    rows = [d.project(r) for r in source['rows']]
    tables, _, _, _ = d.cohort(rows)
    panels = {}
    for panel in tg.PANELS:
        table = tables[panel]
        order = d.digest(table)
        cases = []
        for unit in table:
            block = []
            for g in unit['galleries']:
                ids = d.distinct_requests(g)
                unique = [g['items'][ids.index(i)]['qsha'] for i in range(d.distinct_count(g))]
                assert unique == list(dict.fromkeys(v['qsha'] for v in g['items']))
                block.append(unique)
            if panel == 'window':
                assert len(block) == 2 and block[0] == block[1]
                cases.append(block[0])
            else:
                cases.extend(block)
        panels[panel] = dict(order=order, cases=cases)
    addresses = defaultdict(dict)
    for r in rows:
        file, idx = r['file'], r['index']
        assert file in dataset['files'] and idx not in addresses[file]
        addresses[file][idx] = (r['qsha'], r['qlen'])
    assert set(addresses) == set(dataset['files'])
    return dataset, addresses, panels


def text_lookup(work, dataset, addresses):
    """Only the question column is projected. Verify all strings at the recorded addresses."""
    import pyarrow.parquet as pq
    root = work/'assets'/dataset['repo']/dataset['revision']
    words = {}
    count = 0
    for name, locs in addresses.items():
        path = root/name
        assert path.stat().st_size == dataset['files'][name]['size']
        table = pq.ParquetFile(path).read(columns=['question'], use_threads=False)
        assert table.column_names == ['question'] and len(locs) == table.num_rows
        for i, q in enumerate(table.column(0).to_pylist()):
            key = sha256(q.encode()).hexdigest()
            assert locs[i] == (key, len(q)) and words.setdefault(key, q) == q
            count += 1
    assert count == 5187
    return words


def export(panels, words):
    result = dict(version=1, panels={})
    for name, panel in panels.items():
        blocks = []
        for j, keys in enumerate(panel['cases']):
            assert len(set(keys)) == len(keys) > 0
            counts = tg.encode([words[k] for k in keys])
            blocks.append(dict(case=j, n=len(keys), counts=counts))
        result['panels'][name] = dict(order=panel['order'], blocks=blocks)
    return result


def independent(panels, words, result):
    """Separate normalization and direct pair enumeration without saving any text."""
    def pieces(q):
        seq = []
        for c in q.casefold():
            if c.isalnum():
                seq.append(c)
            elif seq and seq[-1] != ' ':
                seq.append(' ')
        s = ''.join(seq).rstrip()
        if not s:
            return set()
        return {s[j:j+3] for j in range(max(1, len(s)-2))}
    coded = {k: pieces(q) for k, q in words.items()}
    assert all(coded[k] == tg.grams(q) for k, q in words.items())
    for name, panel in panels.items():
        cells = result['panels'][name]['blocks']
        for case, row in zip(panel['cases'], cells, strict=True):
            check = []
            for a, b in combinations(case, 2):
                common = sum(t in coded[b] for t in coded[a])
                check.append([common, len(coded[b])+len(coded[a])-common])
            assert row['counts'] == check


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    assert __debug__ and not a.out.exists()
    start = perf_counter()
    dataset, addresses, panels = roster(a.work)
    words = text_lookup(a.work, dataset, addresses)
    t0 = perf_counter()
    result = export(panels, words)
    t1 = perf_counter()
    independent(panels, words, result)
    for name, panel in result['panels'].items():
        print(name, panel['order'], len(panel['blocks']), sum(len(b['counts']) for b in panel['blocks']))
    with a.out.open('xb') as fp:
        with gzip.GzipFile(filename='', mode='wb', fileobj=fp, mtime=0) as g:
            g.write(tg.canonical(result))
    assert json.loads(gzip.decompress(a.out.read_bytes())) == result
    print('unicode', unicodedata.unidata_version, 'roster+projection', t0-start, 'encode', t1-t0)
    print('payload-sha256', tg.digest(result))


if __name__ == '__main__':
    main()
