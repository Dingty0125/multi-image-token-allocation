"""Recover the two source-question labels per ChartQA pair without text or images."""
import argparse
from collections import Counter
from pathlib import Path
from .score import read, item, store_grade
from .inputs import check_modules
from design import canonical, design


def generate(root, cache=None):
    cache = root/'cache/snapshots' if cache is None else cache
    blocks = design(cache, 'test')
    assert len(blocks) == 399
    labels = []
    texts, unique_charts, normalized = set(), set(), set()
    mixed = 0
    by_stratum = Counter()
    original = read(root/'obtest3'/'spec.json')
    assert original['source'] == 'imptest3' and original['blocks'] == 399
    for i, (key, hw, candidates) in enumerate(blocks):
        first, second = zip(*candidates, strict=True)
        source = read(item(root, 'imptest3', i))
        observed = read(item(root, 'obtest3', i))
        assert key == observed['key'] == source['key'] and len(observed['reads'])==4
        for j, (a, b, question) in enumerate(zip(first, second, source['questions'], strict=True)):
            assert a.group == b.group and a.row < b.row
            assert a.row == question['row'] and question['source'] == j
            assert all(obs['row'] == a.row and obs['flip'] == k
                       for k, obs in enumerate(observed['reads'][2*j:2*j+2]))
            assert canonical(a.question) != canonical(b.question)
            assert a.group not in unique_charts
            unique_charts.add(a.group)
            texts.add(a.question)
            normalized.add(canonical(a.question))
            if a.stratum != b.stratum:
                mixed += 1
                assert a.stratum == 'human'
            by_stratum[a.stratum] += 1
        labels.append((key, [int(a.stratum=='human') for a in first], hw[0]*hw[1]))
    assert len(unique_charts)==798 and by_stratum==dict(human=603, augmented=195)
    assert len({key for key,_,_ in labels}) == len(blocks)
    data = dict(labels=[v for _,v,_ in sorted(labels)],
                sizes=[n for _,_,n in sorted(labels)], mixed_candidates=mixed,
                unique_charts=len(unique_charts), distinct_texts=len(texts),
                distinct_normalized=len(normalized))
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work', type=Path, default=Path('work'))
    p.add_argument('--cache', type=Path)
    p.add_argument('--require-identical', action='store_true')
    a=p.parse_args()
    check_modules()
    obj=generate(a.work, a.cache)
    dst=a.work/'graded'/'chart_origin.json.gz'
    store_grade(obj, dst)
    print({k:v for k,v in obj.items() if type(v) is int})
    if a.require_identical:
        from analysis.chart_origin import metadata
        if obj != metadata():
            raise ValueError('Source labels changed')
        print('Labels match the archive')


if __name__=='__main__':
    main()
