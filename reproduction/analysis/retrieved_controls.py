"""Retrospective overall and on-gain contrasts after document retrieval.

This separate four-contrast family leaves the twelve planned contrasts unchanged.
Run python -m analysis.retrieved_controls from the reproduction directory.
"""
import json
from math import fsum

import numpy as np

from . import fetch_application as app, fetch_estimators as ref

COLS = (ref.B, ref.M, ref.C, ref.O)
KEYS = ('overall', 'on_gain')
SEED = 261396
DRAWS = 100_000
ORDER = 95_000
EPS = 1.e-12  # credit units, i.e. 1e-10 points


def terms(bmco):
    """Use per-input grades after record averaging. Return columns in credit units."""
    scores = np.asarray(bmco, float)
    if scores.ndim != 2 or scores.shape[1] != 4 or not len(scores):
        raise ValueError('expected a nonempty array with B, M, C, O columns')
    if not np.isfinite(scores).all() or scores.min() < 0 or scores.max() > 1:
        raise ValueError('invalid grade')
    b,m,c,o = scores.T
    gain = np.maximum(0, o-b)
    cover_m = np.maximum(0, np.minimum(m,o)-b)
    cover_c = np.maximum(0, np.minimum(c,o)-b)
    shared = np.minimum(cover_m, cover_c)
    neither = gain - np.maximum(cover_m, cover_c)
    d = m-c
    h = cover_m-cover_c
    assert (d*h >= 0).all() and (abs(h) <= abs(d)+1e-15).all()
    return dict(B=b, M=m, C=c, O=o, gain=gain, only_M=cover_m-shared, only_C=cover_c-shared,
                both=shared, neither=neither, overall=d, on_gain=h, outside=d-h)


def matrix(bmco):
    vals = terms(bmco)
    return np.column_stack([vals[k] for k in KEYS])


def limits(bmco, flags):
    """Per-input minima and maxima. Each contrast is optimized separately."""
    matrix(bmco)
    flags = np.asarray(flags)
    if flags.shape != np.shape(bmco) or flags.dtype.kind != 'b':
        raise ValueError('need one binary flag per grade')
    low = np.where(flags, 0., bmco)
    high = np.where(flags, 1., bmco)
    # For fixed m,c the absolute size of h increases with the gain interval.
    # For either choice of m,c try the widest and narrowest gain intervals.
    outcomes = []
    for m,c in ((low,high), (high,low)):
        for b,o in ((low,high), (high,low)):
            outcomes.append(matrix(np.column_stack((b[:,0],m[:,1],c[:,2],o[:,3]))))
    y = np.stack(outcomes)
    return y.min(axis=0), y.max(axis=0)


def weighted(w, column):
    return fsum(w*column)/fsum(w)


def describe(rows, metric=0):
    if not rows:
        return dict(inputs=0)
    scores, weights = app.arrays(rows,metric)
    w = np.asarray(weights,float)
    assert np.isfinite(w).all() and w.min()>0
    cols = terms(scores[:,COLS])
    stats = {k:weighted(w,x) for k,x in cols.items()}
    assert abs(stats['gain'] - sum(stats[k] for k in ref.CELLS)) < 1.e-14
    assert abs(stats['only_M']-stats['only_C']-stats['on_gain']) < 1.e-14
    # The earlier independently implemented joint-threshold partition.
    check = ref.per_request(scores)['recovery'][:,ref.STRATA.index('gain')]
    assert np.allclose(check,np.column_stack([cols[k] for k in ref.CELLS]),rtol=0,atol=1e-15)
    return dict(inputs=len(rows),**stats)


def sensitivity(rows):
    scores,weights = app.arrays(rows)
    w = np.asarray(weights,float)
    result = {}
    old_low = old_high = matrix(scores[:,COLS])
    for j,label in enumerate(app.old.TAGS):
        free = np.stack([r['flags'][j] for r in rows])[:,COLS]
        low,high = limits(scores[:,COLS],free)
        assert (low<=old_low).all() and (high>=old_high).all()
        result[label] = {key:[weighted(w,low[:,i]),weighted(w,high[:,i])]
                         for i,key in enumerate(KEYS)}
        old_low,old_high = low,high
    return result


def resample(data, weights, ids, count, rng, draws=DRAWS):
    """Paired ratio estimates preserving inactive groups and input weights."""
    data,weights,ids = np.asarray(data,float),np.asarray(weights,float),np.asarray(ids)
    if data.shape != (len(weights),2) or ids.shape!=weights.shape or weights.ndim!=1:
        raise ValueError('incorrect columns')
    if ids.dtype.kind not in 'iu' or not (0<=ids.min() and ids.max()<count):
        raise ValueError('invalid cluster')
    if not np.isfinite(weights).all() or weights.min()<=0 or not np.isfinite(data).all():
        raise ValueError('invalid input')
    center = np.asarray([weighted(weights,q) for q in data.T])
    mass = weights / fsum(weights)
    arr = np.zeros((count,3))
    np.add.at(arr,ids,np.column_stack((mass[:,None]*(data-center),mass)))
    assert abs(arr[:,2].sum()-1) < 1e-13
    out = np.empty((draws,2))
    for start in range(0,draws,256):
        chunk = out[start:start+256]
        pick = rng.integers(count, size=(len(chunk),count))
        v = arr[pick].sum(axis=1)
        if not (v[:,2]>0).all():
            raise ValueError('zero mass in resampled panel')
        chunk[:] = v[:,:2]/v[:,[2]]
    return center,out,int(np.count_nonzero(arr[:,2]))


def bands(center, deviations, order=ORDER):
    if not (0<order<=len(deviations)) or len(deviations)<2:
        raise ValueError('order must exist')
    sd = deviations.std(axis=0, ddof=1)
    if not np.isfinite(sd).all() or (sd<=0).any() or (np.ptp(deviations,axis=0)<=0).any():
        raise ValueError('no finite nonconstant family')
    maxima = np.max(np.abs(deviations)/sd,axis=1)
    critical = float(np.partition(maxima,order-1)[order-1])
    rows = []
    for value,se in zip(center,sd,strict=True):
        low,high = value-critical*se,value+critical*se
        sign = 1 if low>EPS else -1 if high< -EPS else 0
        rows.append(dict(value=float(value),se=float(se),low=float(low),high=float(high),sign=sign))
    return critical,rows


def family(bank, field, groups):
    rng = np.random.Generator(np.random.PCG64(SEED))
    results = []
    for name,count in zip(app.PANELS,groups,strict=True):
        rows = bank[name]
        grades,w = app.arrays(rows)
        ids = [r[field] for r in rows]
        results.append(resample(matrix(grades[:,COLS]),w,ids,count,rng))
    center = np.concatenate([a for a,_,_ in results])
    delta = np.column_stack([d for _,d,_ in results])
    assert delta.shape==(DRAWS,4)
    critical,info = bands(center,delta)
    out = {}
    for i,k in enumerate(app.PANELS):
        a,b = info[2*i:2*i+2]
        out[k] = dict(overall=a, on_gain=b, opposite=a['sign']*b['sign']==-1)
    return dict(groups=list(groups),active=[z for _,_,z in results],critical=critical,interval=out)


def report():
    assert [ref.ACTIONS[k] for k in COLS] == ['U8','U14','V8','V14']
    source,grades = app.read()
    assert set(grades)=={'physical','actions',*app.PANELS}
    assert grades['physical']==app.checksum(source)
    assert tuple(grades['actions'])==ref.ACTIONS
    assert tuple(app.old.METRICS)==('ANLS','exact','literal','exact_literal')
    panels,bank = {},{}
    for k in app.PANELS:
        rows,_ = app.panel(source,grades,k)
        bank[k] = rows
        metrics = {name:describe(rows,i) for i,name in enumerate(app.old.METRICS)}
        filters = ('drop_repeated',) if k=='long' else app.old.EXTERNAL
        subsets = {name:describe([r for r in rows if name in r['allowed']]) for name in filters}
        panels[k] = dict(metrics=metrics,limits=sensitivity(rows),subsets=subsets)
    primary = family(bank,'unit',app.IDS)
    wider = family(bank,'broad',app.BROAD)
    for k in app.PANELS:
        for rule in primary,wider:
            for key in KEYS:
                assert abs(rule['interval'][k][key]['value']-panels[k]['metrics']['ANLS'][key])<1e-14
    return dict(panels=panels,primary=primary,wider=wider,draws=DRAWS,order=ORDER,seed=SEED)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    print(json.dumps(report(),indent=2,allow_nan=False))
