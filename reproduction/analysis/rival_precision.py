"""Recheck signs in the two 96-contrast expansions with exact bootstrap scales."""
import argparse
import json
import numpy as np
from . import rivals
from .priced_precision import DRAWS, exact_sd, maxima


def check(field):
    original = rivals.joint(field)
    names = []
    matrices = []
    for domain in rivals.DOMAINS:
        cols = []
        for key in rivals.KEYS:
            if ('photo' if key[2]=='h' else 'cord') != domain:
                continue
            meta, scores = rivals.summarize(rivals.read(key),field)
            assert original['panels'][key] == meta
            for term, series in scores.items():
                names.append(key+'.'+term)
                cols.append(series)
        matrices.append(np.column_stack(cols))
    assert names == original['family']['simultaneous'] and len(names)==96
    mx = maxima(matrices,rivals.SEED,DRAWS)
    low, crit, high = np.quantile(mx,[.9495,.95,.9505])
    scales = np.concatenate([exact_sd(arr) for arr in matrices])
    changes = []
    changed = {}
    for name, sd in zip(names, scales, strict=True):
        old = original['family']['scores'][name]
        block = dict(est=old['est'], se=float(sd))
        if sd>1e-12:
            for side, sign in [('sim_lo',-1),('sim_hi',1)]:
                def limit(c):
                    return float(old['est']+sign*c*sd)
                block[side] = limit(crit)
                block[side+'_original'] = old[side]
                block[side+'_qspan'] = sorted(map(limit,[low,high]))
                if np.sign(old[side])!=np.sign(block[side]):
                    changes.append([name,side])
        changed[name] = block
    tests = {}
    for key,info in original['criteria'].items():
        passes = [changed[key+'.336.'+term].get('sim_lo',0)>0 for term in info['checks']]
        tests[key] = dict(first=info['all'], recheck=all(passes))
    return dict(seed=rivals.SEED,draws=DRAWS,critical=float(crit),scores=changed,
                changes=changes, decisions=tests,metric=field)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true')
    opts=p.parse_args()
    results={metric:check(metric) for metric in ('score','exact')}
    if opts.full:
        print(json.dumps(results,allow_nan=False))
    else:
        for field,result in results.items():
            print(field,'decisions',result['decisions'],'changes',result['changes'])
            for key,v in result['scores'].items():
                if any(abs(v.get(k,100))<0.002 for k in ('sim_lo_original','sim_hi_original')):
                    print(key,*(round(100*v[k],5) for k in ('est','sim_lo','sim_hi','sim_lo_original','sim_hi_original')))
