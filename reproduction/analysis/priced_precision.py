"""Monte Carlo stability of the 112 original menu contrasts with exact resampling scales."""
import argparse
import json
import numpy as np
from . import priced_menus as p

DRAWS = 1_000_000


def exact_sd(values):
    n = len(values)
    return np.linalg.norm(values-values.mean(axis=0),axis=0)/n


def maxima(blocks, seed, draws, chunk=2000):
    # A shared group sample in each domain preserves pairing over readers and budgets.
    stats = np.zeros(draws)
    for mat,s in zip(blocks,np.random.SeedSequence(seed).spawn(len(blocks)),strict=True):
        sd = exact_sd(mat)
        active = sd > 1.e-12
        if not active.any():
            continue
        rng = np.random.default_rng(s)
        scaled = (mat[:,active]-mat[:,active].mean(axis=0))/sd[active]
        for i in range(0,draws,chunk):
            size = min(chunk,draws-i)
            freq = p.bootstrap_counts(len(mat),rng,size)
            value = np.abs(freq@scaled).max(axis=1)
            np.maximum(stats[i:i+size],value,out=stats[i:i+size])
    return stats


def analysis():
    original = p.panel()
    names = []
    blocks = []
    for domain,mark in p.DOMAINS.items():
        cols = []
        for model in '37':
            src = p.rate_limits.read(p.rates.DATA.parent/'limits'/('k'+mark+'eval'+model+'.json.gz'))
            assert src['dataset']==domain
            keys,mat,_ = p.matrices(src,'score')
            names.extend(keys)
            cols.append(mat)
        blocks.append(np.column_stack(cols))
    assert names==original['simultaneous'] and len(names)==112
    std = np.concatenate([exact_sd(z) for z in blocks])
    mx = maxima(blocks,p.SEED,DRAWS)
    low,crit,high = np.quantile(mx,[.9495,.95,.9505])
    result = {}
    changed = []
    for k,s in zip(names,std,strict=True):
        r = original['scores'][k]
        mean = r['est']
        v = {'est':mean,'sd':float(s)}
        if s>1.e-12:
            for side,sign in [('sim_lo',-1),('sim_hi',1)]:
                v[side] = float(mean+sign*crit*s)
                v[side+'_qspan'] = sorted(float(mean+sign*t*s) for t in (low,high))
                v[side+'_original'] = r[side]
                if np.sign(v[side]) != np.sign(r[side]):
                    changed.append([k,side])
        result[k] = v
    return dict(draws=DRAWS,seed=p.SEED,critical=float(crit),quantile_span=[float(low),float(high)],
                inputs=original['inputs'],scores=result,changed=changed)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    z=analysis()
    if args.full:
        print(json.dumps(z,allow_nan=False))
    else:
        print('Draws',z['draws'],'critical value',z['critical'],'sign changes',z['changed'])
        for k,v in z['scores'].items():
            if k.startswith('kdeval'):
                print(k,*[round(100*v[a],5) for a in ('est','sim_lo','sim_hi','sim_hi_original')])
