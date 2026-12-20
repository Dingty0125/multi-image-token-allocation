"""Paired, whole-component uncertainty for each prespecified group of comparisons."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from fractions import Fraction
import numpy as np
from .grids import DATA, load, table, row_stats
from .panels import intervals,resample

PHOTOS = ('O-B','C-B','M-B','O-C','O-M','M-C','support','weight','interaction','X-Y','M-Y','versus_all')
PAGES = ('O-B','M-B','C-B','O-M','O-C','M-C','X-Y','M-E','H-M','H-E','M-Equal','M-Direct')
PAGE_CONTROLS = ('interaction','E-O','E-C','E-H','C-H','O-Equal','C-Equal','E-Equal','B-Equal',
                 'M-Equal','Dense-Equal','ref.M-C','random.M-C','invert.M-C')
MENU = ('M-Cmax','C-Mmax','O-Mmax','O-Cmax','Mmax-Cmax','Jmax-Omax','Jmax-O','M-Omax','C-Omax',
        'gain','loss','gain.weight','gain.sites','gain.both','gain.neither','gain.weight-sites')
EXTRA = ('C-Wmax','O-Wmax','E-Wmax','Equal-Wmax')
RANGE = (tuple(k+'.'+v for k in ('M','C') for v in ('h','a','u','e'))+
         tuple('diff.'+v for v in ('h','a','u','e','v','r','m','h-m')))
TYPES = ('weight','sites','both','neither')

def families(name):
    native = name.startswith('mppeval')
    primary = PAGES if native else PHOTOS
    if name=='mppevals':
        primary = PAGES[:-1]+('M-Dense',)
    result={'scores':primary,'joint-menu':MENU+(EXTRA if native else ()), 'range':RANGE}
    if native:
        result['sensitivity']=PAGE_CONTROLS
    return result

def compute(row,columns):
    d=row['slot']
    a=row_stats(row,columns)
    if len(row['score'])==13:
        a['Equal']=a['direct.equal']
        a['Dense']=a['direct.dense']
        if 'direct.native' in a:
            a['Direct']=a['direct.native']
        a['invert.M-C']=a['Mopp']-a['Copp']
        a['random.M-C']=(a['M-C']+a['invert.M-C'])/2
        a['ref.M-C']=a['M-C'] if row['annotated']==d else a['invert.M-C']
    else:
        h=table(row['whole_prefix'],d)
        a['versus_all']=a['M-C']-(h['M']-h['C'])
    for contrast in PHOTOS+PAGES+PAGE_CONTROLS+MENU[:9]+EXTRA+('M-Dense',):
        if '-' in contrast and contrast not in a:
            p,q=contrast.split('-')
            if p in a and q in a:
                a[contrast]=a[p]-a[q]
    for name,bits in [('gain',('0101','0011','0111','0001')),
                      ('loss',('1010','1100','1000','1110'))]:
        terms=[a['type.'+k] for k in bits]
        a[name]=sum(terms)
        for t,v in zip(TYPES,terms):
            a[name+'.'+t]=v
        a[name+'.weight-sites']=terms[0]-terms[1]
    assert abs(a['gain']-a['loss']-a['O-B'])<1e-12
    for k in 'MC':
        def term(suffix):
            return a[k+'.'+suffix]
        h=a['D.'+k]/2
        a[k+'.h']=h
        a[k+'.a']=term('range')
        a[k+'.u']=h-term('range')
        a[k+'.r']=term('blind')
        a[k+'.v']=term('choice')
        a[k+'.e']=term('range')-term('choice')
        a[k+'.m']=a[k]
    for suffix in 'hauevrm':
        a['diff.'+suffix]=a['M.'+suffix]-a['C.'+suffix]
    a['diff.h-m']=a['diff.h']-a['diff.m']
    return a

def columns(src):
    cats=families(src['name'])
    wanted=sorted({k for keys in cats.values() for k in keys})
    values=[[] for _ in range(src['groups'])]
    for row in src['examples']:
        result=compute(row,src['columns'])
        values[row['group']].append([result[k] for k in wanted])
    matrix=np.vstack([np.mean(group,axis=0) for group in values])
    return {k:matrix[:,j] for j,k in enumerate(wanted)}

def holm(pvalues):
    xs=sorted(pvalues,key=pvalues.get)
    prev=0.
    out={}
    for j,k in enumerate(xs):
        prev=max(prev,min(1.,(len(xs)-j)*pvalues[k]))
        out[k]=prev
    return out

def exact_flip(values):
    # The binary photograph/receipt means here are multiples of 1/16.
    a=np.rint(values*16).astype(int)
    assert np.allclose(a/16,values,rtol=0,atol=1.e-12)
    counts=Counter({0:1})
    for value in a.tolist():
        updated=Counter()
        for k,num in counts.items():
            updated[k-value]+=num
            updated[k+value]+=num
        counts=updated
    obs=abs(int(a.sum()))
    total=sum(v for k,v in counts.items() if abs(k)>=obs)
    assert sum(counts.values())==1<<len(a)
    return float(Fraction(total,1<<len(a)))

def signs(matrix,names,exact=False):
    if exact:
        p=[exact_flip(col) for col in matrix.T]
    else:
        n,p0=matrix.shape
        if n<=16:
            import itertools
            sgn=np.array(list(itertools.product([-1,1],repeat=n)))
            p=(np.abs(sgn@matrix)>=np.abs(matrix.sum(0))-1.e-11).mean(axis=0)
        else:
            count=100000
            g=np.random.default_rng(261216)
            cutoff=abs(matrix.sum(axis=0))-1e-11
            hits=np.zeros(p0,int)
            for start in range(0,count,500):
                sgn=2*g.integers(2,size=(min(count-start,500),n))-1
                hits+=(np.abs(sgn@matrix)>=cutoff).sum(axis=0)
            p=(hits+1)/(count+1)
    results={}
    for name,v,pval in zip(names,matrix.T,p):
        a=int(sum(v>1e-11))
        b=int(sum(v< -1e-11))
        tail=min(1.,2*sum(math.comb(a+b,t) for t in range(min(a,b)+1))/(1<<(a+b)))
        results[name]=dict(pos=a,neg=b,tie=len(v)-a-b,sign=tail,flip=float(pval))
    for metric in ('sign','flip'):
        adj=holm({k:t[metric] for k,t in results.items()})
        for k,v in adj.items():
            results[k][metric+'_holm']=v
    return results

def analyze_matrix(names,matrix,*,exact=False,permutations=True):
    assert np.isfinite(matrix).all()
    dist=resample(matrix,np.random.default_rng(261216))
    output=intervals(matrix.mean(0),dist,names)
    if permutations:
        output['paired_sign']=signs(matrix,names,exact)
    return output

def run(src,permutations=True):
    cols=columns(src)
    reports={}
    for family,names in families(src['name']).items():
        matrix=np.column_stack([cols[k] for k in names])
        is_exact=family=='scores' and not src['name'].startswith('mppeval')
        reports[family]=analyze_matrix(names,matrix,exact=is_exact,permutations=permutations)
    return reports

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='*')
    parser.add_argument('--json',action='store_true')
    parser.add_argument('--fast',action='store_true',help='omit secondary sign-flip checks')
    parser.add_argument('--data',default=DATA,type=Path)
    args=parser.parse_args()
    paths=sorted(args.data.glob('*.json.gz')) if not args.keys else [args.data/(key+'.json.gz') for key in args.keys]
    all_reports={}
    for path in paths:
        d=load(path)
        all_reports[d['name']]=run(d,permutations=not args.fast)
    if args.json:
        print(json.dumps(all_reports,allow_nan=False,indent=2))
        return
    for key,entries in all_reports.items():
        for family,report in entries.items():
            print(key, family, 'simultaneous 95% intervals in points')
            for name,t in report['scores'].items():
                interval=(f"{100*t['sim_lo']:7.2f} to {100*t['sim_hi']:7.2f}"
                          if 'sim_lo' in t else 'constant sample')
                extra='' if args.fast else f"   Holm flip p = {report['paired_sign'][name]['flip_holm']:.5g}"
                print(f"{name:<22} {100*t['est']:7.2f}    {interval}{extra}")

if __name__=='__main__':
    main()
