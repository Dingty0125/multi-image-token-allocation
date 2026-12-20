"""Check Monte Carlo sensitivity of all four-ratio interval families, including the finite tests."""
import argparse
import json
import numpy as np
from . import finite_controls, strength
from .matched_effects import bootstrap_counts
from .panels import intervals, resample
from .priced_precision import DRAWS, exact_sd


def matrices(src,field):
    arr = strength.subset(src,field)
    for j,terms in enumerate(strength.families()[1:]):
        values = arr @ np.stack(list(terms.values()),axis=1)
        yield list(terms),values.reshape(186,8,len(terms)).mean(1),261226+j
    keys,blocks,_ = finite_controls.panel(src,field,True)
    yield keys,blocks[:,:,1],270103


def check(keys,blocks,seed,draws=DRAWS,chunk=2000):
    assert len(set(keys))==len(keys)==blocks.shape[1] and blocks.shape[0]==186
    means = blocks.mean(axis=0)
    sd = exact_sd(blocks)
    use = sd > 1.e-12
    initial = intervals(means,resample(blocks,np.random.default_rng(seed)),keys)
    stats = np.zeros(draws)
    rng = np.random.default_rng(seed)
    if use.any():
        scaled = (blocks[:,use]-means[use])/sd[use]
        for i in range(0,draws,chunk):
            n = min(chunk,draws-i)
            freq = bootstrap_counts(len(blocks),rng,n)
            stats[i:i+n] = np.abs(freq @ scaled).max(axis=1)
    critical = float(np.quantile(stats,.95)) if use.any() else None
    changed = []
    result = {}
    for j,name in enumerate(keys):
        row = initial['scores'][name]
        z = dict(est=float(means[j]),se=float(sd[j]))
        if use[j]:
            for key,sign in [('sim_lo',-1),('sim_hi',1)]:
                z[key] = float(means[j]+sign*critical*sd[j])
                z[key+'_original'] = row[key]
                if np.sign(z[key])!=np.sign(row[key]):
                    changed.append([name,key])
        else:
            assert 'sim_lo' not in row and 'sim_hi' not in row
        result[name] = z
    return dict(scores=result,critical=critical,original_critical=initial['critical'],
                changes=changed,seed=seed,draws=draws)


def report(model):
    (src,), = finite_controls.sources(model)
    out = {}
    for field in strength.METRICS:
        rows = {}
        for group,count,triple in zip(('primary','secondary','finite'),(20,27,30),matrices(src,field),strict=True):
            assert len(triple[0])==count
            rows[group] = check(*triple)
        out[field] = rows
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=int,choices=(3,7),required=True)
    print(json.dumps(report(p.parse_args().model),allow_nan=False))

