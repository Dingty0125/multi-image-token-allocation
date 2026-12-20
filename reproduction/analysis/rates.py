"""Recompute paired comparisons at four retention rates using the seven outputs per rate."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import fmean

DATA = Path(__file__).resolve().parents[1]/'data'/'rates'
ARMS = ('B','M0','M1','C0','C1','O0','O1')
RATES = ('n1','n2','n3','n4','f1','f2','f3')
DOMAINS = ('photo','cord','mp')
SIZES = ((136,1088),(36,288),(173,834))

def read(path):
    src = json.loads(gzip.decompress(path.read_bytes()))
    rows = src['examples']
    assert path.name == src['name']+'.json.gz'
    assert (src['groups'],len(rows)) == SIZES[DOMAINS.index(src['dataset'])]
    assert sorted({row['group'] for row in rows}) == list(range(src['groups']))
    assert tuple(src['columns']) == ARMS and tuple(src['rates']) == RATES
    for row in rows:
        assert row['slot'] in (0,1) and row['annotated'] in (0,1)
        for metric in ('score','exact'):
            assert len(row[metric]) == 49 and all(0 <= v <= 1 for v in row[metric])
        for measure in ('changes','literal'):
            assert len(row[measure]) == 21 and all(v in (0,1) for v in row[measure])
    return src

def row_effects(row, metric):
    grades = row[metric]
    changes = row['changes' if metric=='score' else 'literal']
    d = row['slot']
    for i,tag in enumerate(RATES):
        vals = grades[7*i:7*i+7]
        info = {'B':vals[0]}
        for j,arm in enumerate('MCO'):
            first, second = vals[1+2*j:3+2*j]
            chosen, alternate = (first,second) if d==0 else (second,first)
            h = changes[3*i+j]/2
            v = (chosen-alternate)/2
            assert h >= abs(v)
            info[arm] = chosen
            info[arm+'.h'] = h
            info[arm+'.a'] = abs(v)
            info[arm+'.r'] = (first+second)/2
            info[arm+'.v'] = v
            info[arm+'.u'] = h-abs(v)
            info[arm+'.e'] = abs(v)-v
            info[arm+'.max'] = max(first,second,vals[0])
        for k in ('O-B','M-C','M-B','C-B','O-M','O-C'):
            info[k] = info[k[0]] - info[k[2]]
        for t in ('h','a','r','u','e','v','max'):
            info['diff.'+t] = info['M.'+t] - info['C.'+t]
        assert abs(info['M-C'] - info['diff.r'] - info['diff.h']
                   + info['diff.u'] + info['diff.e']) < 1.e-12
        for name,value in info.items():
            yield tag+'.'+name,value

def means(src,metric='score'):
    groups = defaultdict(list)
    for row in src['examples']:
        groups[row['group']].append(dict(row_effects(row,metric)))
    return {k:[fmean(t[k] for t in groups[i]) for i in range(src['groups'])]
            for k in groups[0][0]}

def report(src,metric):
    effects = means(src,metric)
    return {k:fmean(values) for k,values in effects.items()}

def joint(model=3,metric='score'):
    from .panels import resample,intervals
    import numpy as np
    samples,point,names = [],[],[]
    for dataset,id_,rng in zip(DOMAINS,'hcd',np.random.SeedSequence(261216).spawn(3)):
        src = read(DATA/f'k{id_}eval{model}.json.gz')
        assert src['dataset']==dataset
        terms = means(src,metric)
        mat = np.column_stack([terms[k+'.M-C'] for k in RATES])
        names.extend(dataset+'.'+k+'.M-C' for k in RATES)
        point.extend(mat.mean(0))
        samples.append(resample(mat,np.random.default_rng(rng)))
    return intervals(np.asarray(point),np.hstack(samples),names)

def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exact',action='store_true')
    parser.add_argument('--joint',action='store_true')
    parser.add_argument('--model',choices=(3,7),default=3,type=int)
    args = parser.parse_args()
    metric = 'exact' if args.exact else 'score'
    keys = ('B','M','C','O','M-C','diff.h','diff.a','diff.u')
    print('Component means, in points')
    print('Run'.ljust(14),'Rate', *(k.rjust(9) for k in keys))
    for path in sorted(DATA.glob(f'k?eval{args.model}.json.gz')):
        src = read(path)
        vals = report(src,metric)
        for t in RATES:
            print(src['name'].ljust(14), t.rjust(4), *(f'{100*vals[t+"."+k]:9.3f}' for k in keys))
    if args.joint:
        out = joint(args.model,metric)
        print('M minus C with simultaneous 95% intervals, in points')
        for k,val in out['scores'].items():
            band = (f"{100*val['sim_lo']:7.2f} to {100*val['sim_hi']:7.2f}"
                    if 'sim_lo' in val else 'constant sample')
            print(f"{k:<20} {val['est']*100:7.2f}   {band}")

if __name__=='__main__':
    main()
