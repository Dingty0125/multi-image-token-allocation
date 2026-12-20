"""Separate the effects of reader, saliency ranking, command and preview choice."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from .inference import signs
from .panels import intervals, resample

DATA = Path(__file__).resolve().parents[1]/'data'/'transfer'
RULES = ('signed','clause','full','digit')
READERS = ('3','7')
CELLS = ('Z','L','X','U','B','M','Y','C','O','E','Eopp')
ACTIONS = ('B','M','C','O','E')
CHECKS = ('B','M','C','O','X','E')
STATES = ('command','rival','neither')
TERMS = ('IM-I','IC-I','IO-IM','IE-IM')
CROSSED = ('3.3.O','3.7.O','7.3.O','7.7.O','diff.3.O','diff.7.O','rank.3.O','rank.7.O',
           'diff.B','diff.change','3.M-C','7.M-C','diff.M-C','diff.M-B','diff.C-B','diff.X')
ROUTES = tuple('.'.join((r,m,t)) for r in RULES for m in READERS for t in TERMS)
BETWEEN = tuple(r+'.diff.'+t for r in RULES for t in TERMS)
AGREEMENT = tuple(s+'.'+t for s in ('same','both') for t in ('M','C','O','M-C'))
ACROSS = tuple(s+'.'+t for s in ('q','rival','command') for t in ('M-B','C-B','O-B','M-C'))


def cell(arm, favored):
    """Column in a table stored with the first display slot as the physical origin."""
    if favored not in (0, 1):
        raise ValueError('invalid slot')
    j = CELLS.index(arm)
    return j if favored == 0 else (8-j if j < 9 else 19-j)


def load(path):
    x = json.loads(gzip.decompress(path.read_bytes()))
    n = {'photo':136, 'cord':36}[x['source']]
    assert sorted(p['group'] for p in x['pairs']) == list(range(n))
    assert tuple(x['routes']) == RULES
    assert x['grid'] == [[a,b] for a in (36,144,252) for b in (36,144,252)]+[[288,288],[0,0]]
    return x


def tables(data, field):
    # N, display, reader, rank, command, recipe, label in display order.
    def grade(t):
        return t[field] if isinstance(t, dict) else [grade(z) for z in t]
    y = np.asarray([[grade(o['reads']) for o in pair['orders']] for pair in data['pairs']],float)
    p = np.asarray([[o['routes'] for o in pair['orders']] for pair in data['pairs']])
    assert y.shape == (len(p),2,2,2,2,11,2) and p.shape[1:] == (2,2,4,4)
    assert np.isin(p, (0,1)).all() and np.all((y>=0)&(y<=1))
    if field != 'consensus':
        assert np.isin(y, (0,1)).all() and np.all(y.sum(-1)<=1)
    return y, p


def comparison(data, cols, family, exact=False):
    # The original bootstrap indexed groups in sorted order. Sign flips used run order.
    order = np.argsort([p['group'] for p in data['pairs']])
    a = np.column_stack([cols[k] for k in family])
    result = intervals(a.mean(0), resample(a[order], np.random.default_rng(261216)), family)
    result['paired_sign'] = signs(a, family, exact=exact)
    return result


def conflicting(y):
    """Under each command increase the rival's allocation, weight, or both."""
    by_arm, cols = {}, {}
    for arm in CELLS:
        aligned = np.stack([y[:,:,:,:,h,cell(arm,1-h),[h,1-h]] for h in (0,1)],axis=-2)
        # N, display, reader, rank, command, requested/rival.
        assert aligned.shape == (len(y),2,2,2,2,2)
        by_arm[arm] = aligned
        difference = (aligned[...,1]-aligned[...,0]).mean((1,4))
        for i,m in enumerate(READERS):
            for j,k in enumerate(READERS):
                cols[m+'.'+k+'.'+arm] = difference[:,i,j]
            cols[m+'.'+arm] = difference[:,i].mean(1)
            cols['rank.'+m+'.'+arm] = difference[:,i,0]-difference[:,i,1]
    for m in READERS:
        for delta in ('M-C','M-B','C-B','O-B','X-Y'):
            cols[m+'.'+delta] = cols[m+'.'+delta[0]]-cols[m+'.'+delta[2]]
        cols[m+'.change'] = cols[m+'.O-B']
    for k in list(cols):
        if k.startswith('3.'):
            cols['diff.'+k[2:]] = cols[k]-cols['7.'+k[2:]]
    return by_arm, cols


def routed(y, selections):
    """Pass the same predicted ordinal to both readers, including every preview error."""
    cols = {}
    for router in (0,1):
        for k,r in enumerate(RULES):
            name = ('router7.' if router else '')+r+'.'
            votes = selections[:,:,router,:,k]
            hit, outcomes = [], []
            for f in (0,1):
                for j in range(4):
                    target = f^(j//2)^(j%2)
                    d = votes[:,f,j]
                    hit.append(d == target)
                    by_slot = []
                    for h in (0,1):
                        by_slot.append(np.stack([y[:,f,:,:,h,cell(a,h),target] for a in ACTIONS],-1))
                    outcomes.append(np.where(d[:,None,None,None]==0,*by_slot))
            v = np.mean(outcomes,axis=0)
            assert v.shape == (len(y),2,2,5)
            cols[name+'hit'] = np.mean(hit,axis=0)
            cols[name+'first'] = np.mean(votes==0,axis=(1,2))
            for i,m in enumerate(READERS):
                prefix = name+m+'.'
                for j,arm in enumerate(('I','IM','IC','IO','IE')):
                    cols[prefix+arm] = v[:,i,:,j].mean(axis=1)
                    for u,rank in enumerate(READERS):
                        cols[prefix+rank+'.'+arm] = v[:,i,u,j]
                for delta in TERMS:
                    first, last = delta.split('-')
                    cols[prefix+delta] = cols[prefix+first]-cols[prefix+last]
            for t in TERMS:
                cols[name+'diff.'+t] = cols[name+'3.'+t]-cols[name+'7.'+t]
    return cols


def strata(by_arm):
    """Counts and transitions conditional on initially correct readers."""
    states = {}
    for k in CHECKS:
        grades = by_arm[k]
        assert np.isin(grades,(0,1)).all() and (grades.sum(-1)<=1).all()
        labels = np.where(grades[...,0], 0, np.where(grades[...,1], 1, 2))
        states[k] = labels.transpose(0,2,3,1,4).reshape(len(grades),2,2,4)
    same = (states['B']==0).all(1)
    both = np.broadcast_to(same.all(1,keepdims=True), same.shape)
    panels, numer, denom = {}, {}, {}
    for key, mask in [('all',np.ones_like(same)), ('same',same), ('both',both)]:
        tabs = {}
        count = mask.sum((1,2))
        for m, row in enumerate(('3b','7b')):
            for arm in CHECKS:
                prev = states['B'][:,m][mask]
                now = states[arm][:,m][mask]
                bins = np.bincount(3*prev+now, minlength=9)
                assert bins.sum() == count.sum()
                tabs[row+'.'+arm] = bins.reshape(3,3).tolist()
        panels[key] = dict(galleries=int(sum(count>0)),observations=int(count.sum()),
                           possible=mask.size,rank_counts=mask.sum((0,2)).tolist(),
                           transitions=tabs,states=list(STATES))
        if key != 'all':
            for arm in ('M','C','O'):
                rival = ((states[arm]==1)&mask[:,None]).sum((2,3))
                numer[key+'.'+arm] = rival[:,0]-rival[:,1]
                denom[key+'.'+arm] = count
            numer[key+'.M-C'] = numer[key+'.M']-numer[key+'.C']
            denom[key+'.M-C'] = count
    return panels,numer,denom


def conditional(data, by_arm):
    panels, numer, denom = strata(by_arm)
    rng = np.random.default_rng(261216)
    order = np.argsort([p['group'] for p in data['pairs']])
    stack = np.column_stack([col[k] for col in (numer,denom) for k in AGREEMENT])[order]
    a,b = np.split(stack.sum(0),2)
    u,v = np.split(resample(stack,rng),2,axis=1)
    if np.any(b==0) or np.any(v==0):
        return dict(panels=panels, simultaneous=[])
    return dict(panels=panels, **intervals(a/b,u/v,AGREEMENT))


def changes(by_arm):
    table = {}
    for k,g in by_arm.items():
        a = g.mean((1,3,4))
        diff = a[:,0]-a[:,1]
        for label,v in zip(('command','rival','q'), (diff[:,0], diff[:,1], diff[:,1]-diff[:,0])):
            table[label+'.'+k] = v
    return np.column_stack([table[k[:-2]]-table[k[:-3]+k[-1]] for k in ACROSS])


def across(first, second):
    """Receipt minus photograph. Each dataset is resampled independently."""
    rng = np.random.default_rng(261216)
    point = second.mean(0)-first.mean(0)
    boot = []
    for _ in range(100):
        x = first[rng.integers(len(first),size=(100,len(first)))].mean(1)
        y = second[rng.integers(len(second),size=(100,len(second)))].mean(1)
        boot.append(y-x)
    return intervals(point,np.vstack(boot),ACROSS)


def analyze(data, field='score', uncertainty=True):
    grades, decisions = tables(data, field)
    by_arm, effects = conflicting(grades)
    routed_effects = routed(grades, decisions)
    out = {'conflict_means':{k:float(x.mean()) for k,x in effects.items()},
           'route_means':{k:float(x.mean()) for k,x in routed_effects.items()}}
    if uncertainty:
        out.update(crossed=comparison(data,effects,CROSSED,True),
                   routing=comparison(data,routed_effects,ROUTES),
                   between=comparison(data,routed_effects,BETWEEN))
    if field != 'consensus':
        out['agreement'] = conditional(data,by_arm)
    return out, changes(by_arm)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--field',choices=('score','exact'),default='score')
    p.add_argument('--json',action='store_true')
    args = p.parse_args()
    views, history = {}, []
    for src in ('photo','cord'):
        views[src], c = analyze(load(DATA/(src+'.json.gz')), args.field)
        history.append(c)
    views['across'] = across(*history)
    if args.json:
        print(json.dumps(views,indent=2,allow_nan=False))
        return
    for src in ('photo','cord'):
        print(src, 'estimates and simultaneous intervals, points')
        for cat, terms in [('crossed',CROSSED),('between',BETWEEN),('agreement',AGREEMENT)]:
            for term in terms:
                row = views[src][cat].get('scores',{}).get(term)
                if row:
                    band = (row['est'],row.get('sim_lo',float('nan')),row.get('sim_hi',float('nan')))
                    print(f'{term:24}',*(f'{100*x:7.2f}' for x in band))


if __name__ == '__main__':
    main()
