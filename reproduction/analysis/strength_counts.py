"""Exact selected counts by ratio and level, distinct from all generated answers."""
import argparse
import json
from . import strength


def count(src):
    strength.validate(src)
    keys = [key if key.endswith('.B') else key[:-2] for key in strength.selected(0)]
    results = {}
    for field in strength.METRICS:
        chosen = dict(zip(keys, strength.subset(src, field).sum(axis=0).tolist(), strict=True))
        levels = {}
        for lev in strength.LEVELS:
            ratios = {}
            for share, ratio in zip(strength.SHARES, strength.RATIO, strict=True):
                ratios[ratio] = {'B': chosen[lev+'.B'],
                                 **{arm:chosen[f'{lev}.{arm}{share}'] for arm in 'MCO'}}
            levels[lev] = ratios
        results[field] = levels
    for suffix in ('first_tie','any_tie'):
        key = 'tie' if suffix == 'first_tie' else 'any_tie'
        results['cap_or_'+suffix] = sum(sum(bool(x or y) for x,y in zip(r['cap'],r[key],strict=True))
                                       for r in src['examples'])
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=('skytrain3','skytrain7'))
    opts = p.parse_args()
    print(json.dumps(count(strength.read(strength.DATA/(opts.key+'.json.gz'))),indent=2))


if __name__=='__main__':
    main()

