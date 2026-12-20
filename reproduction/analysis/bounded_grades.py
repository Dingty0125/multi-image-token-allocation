"""Bounds on each allocation contrast after arbitrary changes to flagged grades, with sampling bands."""
from argparse import ArgumentParser
import json
import numpy as np
from . import finite_controls,strength
from .panels import intervals,resample
from .strength_precision import check

SEED = 270105


def contributions(value,flag,terms):
    if value.ndim!=2 or value.shape!=flag.shape or value.shape[1]!=terms.shape[0]:
        raise ValueError('one grade and flag per shared answer')
    if not np.isin(value,[0,1]).all() or not np.isin(flag,[0,1]).all():
        raise ValueError('binary answer records only')
    flagged = flag.astype(bool)
    known = np.where(flagged,0,value) @ terms
    lower = known+flagged @ np.minimum(terms,0)
    upper = known+flagged @ np.maximum(terms,0)
    measured = value @ terms
    assert np.all(lower<=measured) and np.all(measured<=upper)
    return np.stack([lower,upper],axis=-1)


def matrix(src,field):
    coeff = strength.families()[1]
    names = [name+'.'+side for name in coeff for side in ('lo','hi')]
    terms = np.stack(list(coeff.values()),axis=1)
    v = strength.subset(src,field)
    bad = strength.subset(src,'cap') | strength.subset(src,'any_tie')
    rows = contributions(v,bad,terms)
    assert rows.shape==(1488,20,2) and len(names)==40
    return names,rows.reshape(186,8,40).mean(axis=1)


def outer(initial,precise):
    details = {}
    for k in initial:
        if not k.endswith('.lo'):
            continue
        label = k[:-3]
        low,high = initial[k],initial[label+'.hi']
        alt,other = precise[k],precise[label+'.hi']
        assert low['est']==alt['est']<=high['est']==other['est']
        margin = [low.get('sim_lo'),high.get('sim_hi')]
        fine = [alt.get('sim_lo'),other.get('sim_hi')]
        positive = all(v[0] is not None and v[0]>0 for v in (margin,fine))
        negative = all(v[1] is not None and v[1]<0 for v in (margin,fine))
        details[label] = dict(extremes=[low['est'],high['est']],outer=margin,precision=fine,
                              positive=positive,negative=negative)
    return details


def summarize(src,field):
    labels,x = matrix(src,field)
    reference = intervals(x.mean(0),resample(x,np.random.default_rng(SEED)),labels)
    second = check(labels,x,SEED)
    details = outer(reference['scores'],second['scores'])
    assert len(details)==20
    tests = {}
    for q,name in zip(strength.SHARES,strength.RATIO,strict=True):
        def reverse(low):
            def cell(k):
                return details[f'q{q}.D.{k}']
            return cell(low)['negative'] and cell('n4')['positive'] and cell('n4-'+low)['positive']
        tests[name] = dict(fixed=reverse('f1'),native=reverse('n1'))
    joint = all(tests[ratio]['fixed'] for ratio in ('3:1','7:1'))
    return dict(seed=SEED,summary=details,reversal=tests,joint=joint,original=reference,precise=second)


def report(model):
    (src,), = finite_controls.sources(model)
    return {field:summarize(src,field) for field in ('score','exact')}


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--model',type=int,choices=(3,7),required=True)
    print(json.dumps(report(p.parse_args().model),allow_nan=False))

