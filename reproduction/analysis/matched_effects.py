"""Paired factorial contrasts across widths, nominal totals and two reader sizes."""
from itertools import combinations
from pathlib import Path
import argparse
from hashlib import sha256
import json
import numpy as np
from . import rates
from .panels import intervals

SEED = 261219
DOMAINS = dict(photo='h',cord='c',mp='d')
READERS = ('3','7')
LEVELS = (*rates.RATES,'mean_n','mean_f')
EFFECTS = ('O-B','M-C','C-B','O-M','M-B','O-C','P','A','I')


def design(a):
    """Final axis has the B,M,C,O order. Each row keeps the observed orientation."""
    b,m,c,o=np.moveaxis(a,-1,0)
    p=((c-b)+(o-m))/2
    w=((m-b)+(o-c))/2
    g=o-b
    d=m-c
    assert np.allclose(p+w,g,atol=1e-12,rtol=0)
    assert np.allclose(w-p,d,atol=1e-12,rtol=0)
    return np.stack((g,d,c-b,o-m,m-b,o-c,p,w,o-c-m+b),axis=-1)


def generate(src,metric):
    rows=src['examples']
    obs=np.array([v[metric] for v in rows]).reshape(len(rows),7,7)
    idx=np.array([[0,1+v['slot'],3+v['slot'],5+v['slot']] for v in rows])
    z=np.take_along_axis(obs,idx[:,None,:],axis=2)
    raw=np.concatenate([z,z[:,:4].mean(1,keepdims=True),z[:,[4,5,6,3]].mean(1,keepdims=True)],axis=1)
    effects=design(raw)
    groups=np.array([r['group'] for r in rows])
    out=np.stack([effects[groups==j].mean(axis=0) for j in range(src['groups'])])
    a=rates.means(src,metric)
    for i,lev in enumerate(rates.RATES):
        for j,e in enumerate(EFFECTS[:6]):
            assert np.allclose(out[:,i,j],a[lev+'.'+e],rtol=0,atol=1e-12)
    return out


def signature(src):
    return [(r['group'],r['slot'],r['annotated']) for r in src['examples']]


def bootstrap_counts(n,rng,draws=10000):
    ids=rng.integers(n,size=(draws,n))
    count=np.bincount((ids+n*np.arange(draws)[:,None]).ravel(),minlength=draws*n).reshape(draws,n)
    assert (count.sum(1)==n).all()
    return count/n


def identify(scores):
    def positive(k):return scores[k].get('sim_lo',0)>0
    def negative(k):return scores[k].get('sim_hi',0)<0
    tests={}
    for k in ('gain','weights','sites','opposed'):
        tests[k]=[]
    for reader in READERS:
        for lev in LEVELS:
            qualified={}
            for domain in DOMAINS:
                key=domain+'.'+reader+'.'+lev
                if not positive(key+'.O-B'):continue
                tests['gain'].append(key)
                if negative(key+'.O-M') and negative(key+'.C-B'):
                    tests['sites'].append(key)
                if negative(key+'.M-B') and negative(key+'.O-C'):
                    tests['weights'].append(key)
                qualified[domain]=int(positive(key+'.M-C'))-int(negative(key+'.M-C'))
            for x,y in combinations(qualified,2):
                if qualified[x]*qualified[y]==-1:
                    a,b=(x,y) if qualified[x]>0 else (y,x)
                    tests['opposed'].append(dict(reader=reader,level=lev,M=a,C=b))
    return dict(positive_joint=tests['gain'],negative_locations=tests['sites'],
                negative_coefficients=tests['weights'],opposing_preferences=tests['opposed'],
                neither_negative=54-len(tests['sites'])-len(tests['weights']))


def joint(metric='score',folder=rates.DATA):
    points=[];sampled=[];names=[];files={}
    for (domain,mark),seed in zip(DOMAINS.items(),np.random.SeedSequence(SEED).spawn(3),strict=True):
        blocks=[];anchor=None
        for m in READERS:
            f=folder/f'k{mark}eval{m}.json.gz'
            src=rates.read(f)
            files[f.name]=sha256(f.read_bytes()).hexdigest()
            assert src['dataset']==domain
            current=signature(src)
            if anchor is not None:assert anchor==current
            anchor=current
            blocks.append(generate(src,metric).reshape(src['groups'],-1))
            names.extend(domain+'.'+m+'.'+lev+'.'+e for lev in LEVELS for e in EFFECTS)
        mat=np.column_stack(blocks)
        assert mat.shape==(src['groups'],162)
        points.extend(mat.mean(0))
        counts=bootstrap_counts(len(mat),np.random.default_rng(seed))
        sampled.append(counts@mat)
    assert len(names)==486
    rep=intervals(np.asarray(points),np.column_stack(sampled),names)
    rep.update(seed=SEED,inputs=files,metric=metric,criteria=identify(rep['scores']))
    return rep


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--literal',action='store_true')
    p.add_argument('--full',action='store_true')
    args=p.parse_args()
    result=joint('exact' if args.literal else 'score')
    if args.full:
        print(json.dumps(result,allow_nan=False))
        return
    print('Maximum standardized bootstrap quantile',result['critical'])
    print('All intervals in fractions. Each condition includes two readers and three tasks.')
    print(json.dumps(result['criteria'],indent=2))
    for k,v in result['scores'].items():
        if k.endswith(('.M-C','.O-B')):
            print(k,*[round(v[t],5) if t in v else None for t in ('est','sim_lo','sim_hi')])

if __name__=='__main__':main()

