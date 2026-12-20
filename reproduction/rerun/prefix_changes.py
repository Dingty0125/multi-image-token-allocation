"""Count differences in stored visual and delimiter columns after common-position gathers."""
import argparse
from collections import Counter
from pathlib import Path
import json

DEPTH = {'3': 36, '7': 28}


def aggregate(items, model):
    stats = {}
    depth = DEPTH[model]
    for k in (96, 384):
        tags, visual, leading, prefix, before_core = (Counter() for _ in range(5))
        banks = layers = 0
        for item in items:
            assert len(item['frames']) == 2
            for display in item['frames']:
                assert [row['k'] for row in display] == [96, 384]
                meta = display[int(k == 384)]['meta']
                assert len(meta['orientations']) == 2
                for orientation in meta['orientations']:
                    record = orientation['gather']
                    banks += 1
                    before = record['before']
                    assert 15 <= before <= 15 + 5*k//8
                    assert record['checked'] == 4*depth + 2
                    changes = record['changed']
                    assert len(changes) == len(record['before_physical']) == 2*depth
                    assert changes[:2] == [[0, 0], [0, 0]]
                    leading[before] += 1
                    for j, ((a, b), delta) in enumerate(zip(changes, record['before_physical'], strict=True)):
                        assert 0 <= a <= 5*k//8 and 0 <= b <= 3
                        assert 0 <= delta
                        if j >= 2:
                            layers += 1
                            tags[b] += 1
                            visual[a] += 1
                            prefix[5*k//8 - a] += 1
                        before_core[int(delta != 0)] += 1
        assert banks == len(items)*4 and layers == banks*2*(depth-1)
        def ordered(hist):
            return {str(t): n for t, n in sorted(hist.items())}
        stats[str(k)] = dict(banks=banks, depth=depth, later_tensors=layers,
                            common_leading=ordered(leading), changed_marker=ordered(tags),
                            changed_visual=ordered(visual), unchanged_visual=ordered(prefix),
                            core_leading_element_difference_present=ordered(before_core))
    return stats


def collect(work, development=False):
    result = {}
    for model in ('3','7'):
        root = work / (('accsm' if development else 'acctrain') + model)
        spec = json.loads((root / 'spec.json').read_bytes())
        assert spec['model'] == model + 'b'
        assert spec['blocks'] == (1 if development else 186)
        items = []
        for j in range(spec['blocks']):
            data = json.loads((root / f'{j:04}.json').read_bytes())
            items.append(dict(frames=[[dict(k=r['k'], meta=r['meta']) for r in display]
                                      for display in data['frames']]))
        result[model] = aggregate(items, model)
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('work'))
    parser.add_argument('--development', action='store_true')
    args = parser.parse_args()
    print(json.dumps(collect(args.work, args.development), sort_keys=True))
