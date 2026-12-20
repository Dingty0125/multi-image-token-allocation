"""Stratified paired bootstrap for the seven controlled reader panels. Requires NumPy."""
import argparse
from collections import defaultdict
import json
import numpy as np
from .grids import DATA, component_means, load

SETS = (('mheval3','mheval7'), ('mceval3','mceval7'), ('mppeval3','mppeval7','mppevals'))
EFFECTS = ('O-B','M-B','C-B','O-M','O-C','M-C','interaction','Mmax-Cmax')
EXTRA = ('O-Wmax','O-Equal')

def aligned(goods):
    def signature(d):
        return [(x['group'],x['display'],x['iteration'],x['annotated']) for x in d['examples']]
    ref = signature(goods[0])
    if not all(signature(g)==ref for g in goods):
        raise ValueError('trials and groups do not align between readers')
    if goods[0]['name'].startswith('mp'):
        base = [x['slot'] for x in goods[0]['examples']]
        if not all([x['slot'] for x in g['examples']]==base for g in goods):
            raise ValueError('document readers did not use the same choices')

def coordinates(data, field):
    edges = component_means(data,field)
    out = {name:np.array(edges[name]) for name in EFFECTS}
    if 'O-Wmax' in edges:
        sums = defaultdict(list)
        for r in data['examples']:
            v = r['baseline'][data['columns'].index('equal')] if field=='score' else r['equal_exact']
            sums[r['group']].append(v)
        ref = np.array([np.mean(sums[j]) for j in range(data['groups'])])
        out['O-Wmax'] = np.array(edges['O-Wmax'])
        out['O-Equal'] = np.array(edges['O']) - ref
    return out

def organize(group, field):
    experiments = [load(DATA/(key+'.json.gz')) for key in group]
    aligned(experiments)
    table = {data['name']:coordinates(data,field) for data in experiments}
    measurements = {key+'.'+e:v for key,row in table.items() for e,v in row.items()}
    for e in ('O-B','M-C'):
        measurements[group[0]+'-7.'+e] = table[group[0]][e]-table[group[1]][e]
    return measurements

def resample(matrix, generator, count=10000):
    n,p = matrix.shape
    out = np.empty((count,p),float)
    for i in range(0,count,200):
        sample = generator.integers(n,size=(min(count-i,200),n))
        out[i:i+len(sample)] = matrix[sample].mean(axis=1)
    return out

def intervals(point, dist, names):
    assert len(names) == len(set(names)) == len(point) == dist.shape[1]
    assert np.all(np.isfinite(dist))
    se = dist.std(axis=0,ddof=1)
    varied = se>1e-12
    critical = None
    if varied.any():
        largest = np.max(np.abs((dist[:,varied]-point[varied])/se[varied]),axis=1)
        critical = float(np.quantile(largest,0.95))
    else:
        # An all-constant family supplies no standardized comparison.
        se = np.where(np.ptp(dist,axis=0)==0, 0., se)
    out = {}
    for j,name in enumerate(names):
        value = float(point[j])
        out[name] = {'est':value, 'se':float(se[j])}
        if varied[j]:
            margin = float(se[j])*critical
            out[name].update(sim_lo=value-margin,sim_hi=value+margin)
    return {'critical':critical,'scores':out,'draws':len(dist),'simultaneous':list(names)}

def joint(field='score'):
    seeds = np.random.SeedSequence(261217).spawn(len(SETS))
    names,values,bootstrap = [],[],[]
    for group,seed in zip(SETS,seeds):
        measurements = organize(group,field)
        names.extend(measurements)
        matrix = np.column_stack(tuple(measurements.values()))
        values.extend(matrix.mean(axis=0))
        bootstrap.append(resample(matrix,np.random.default_rng(seed)))
    assert len(names)==68
    return intervals(np.asarray(values),np.column_stack(bootstrap),names)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exact',action='store_true')
    parser.add_argument('--json',action='store_true')
    args=parser.parse_args()
    output=joint('exact' if args.exact else 'score')
    if args.json:
        print(json.dumps(output,indent=2,allow_nan=False))
    else:
        print('Estimate and simultaneous 95% interval, in points')
        for name,t in output['scores'].items():
            band = (f"[{t['sim_lo']*100:7.2f}, {t['sim_hi']*100:7.2f}]"
                    if 'sim_lo' in t else 'constant sample')
            print(f"{name:26} {t['est']*100:7.2f}   {band}")
if __name__=='__main__':
    main()
