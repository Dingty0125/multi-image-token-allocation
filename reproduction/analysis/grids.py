"""Reconstruct four-corner estimates from per-record grades, without any image or model."""
from collections import defaultdict
from pathlib import Path
import gzip
import json
import math
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'grids'
AVERAGE = statistics.fmean

def load(path):
    obj = json.loads(gzip.decompress(path.read_bytes()))
    assert path.name == obj['name']+'.json.gz'
    doc = obj['name'].startswith('mpp')
    expected = (173,834) if doc else (136,1088) if obj['name'][1]=='h' else (36,288)
    rows = obj['examples']
    assert (obj['groups'], len(rows)) == expected
    assert sorted(set(r['group'] for r in rows)) == list(range(expected[0]))
    assert len({(r['group'],r['display'],r['iteration']) for r in rows}) == len(rows)
    if doc:
        assert len(set(r['display'] for r in rows)) == 184
    for r in rows:
        assert r['slot'] in (0,1) and r['annotated'] in (0,1)
        assert len(r['baseline']) == len(obj['columns'])
        for k in ('score','exact','cap'):
            assert len(r[k]) == (13 if doc else 9)
            assert all(0 <= v <= 1 for v in r[k])
        if not doc:
            assert r['display'] == (r['annotated'] ^ (r['iteration']//2) ^ (r['iteration']%2))
    return obj

def table(grades, selected):
    # In the saved 3x3 grid, the rows index the first image's physical
    # count. The columns index its nominal sum of visual multipliers.
    square = grades[:9] if selected==0 else grades[:9][::-1]
    z,l,x,r,b,m,y,c,o = square
    return dict(B=b,M=m,C=c,O=o,X=x,Y=y,Mopp=r,Copp=l,Oopp=z)

def row_stats(r, columns, field='score'):
    g = r[field]
    d = r['slot']
    result = table(g,d)
    b,m,c,o = (result[t] for t in 'BMCO')
    result.update(hit=int(d==r['annotated']), interaction=b+o-m-c,
                  weight=((m-b)+(o-c))/2, support=((c-b)+(o-m))/2)
    for pair in ('O-B','C-B','M-B','O-M','O-C','M-C','X-Y'):
        result[pair] = result[pair[0]] - result[pair[2]]
    assert abs(result['weight'] + result['support'] - result['O-B']) < 1e-12
    assert abs(result['weight'] - result['support'] - result['M-C']) < 1e-12
    for name,left,right in [('M',m,result['Mopp']),('C',c,result['Copp']),('O',o,result['Oopp'])]:
        result[name+'max'] = max(b,left,right)
        result[name+'.range'] = abs(left-right)/2
        result[name+'.choice'] = (left-right)/2
        result[name+'.blind'] = (left+right)/2
    result['Jmax'] = max(g[:9])
    result['Mmax-Cmax'] = result['Mmax'] - result['Cmax']
    if field=='score':
        for k,v in zip(columns,r['baseline']):
            result['direct.'+k] = v
        for j,k in enumerate('MCOX'):
            result['D.'+k] = r['changes'][j]
            result['S.'+k] = r['alignment'][j]
        for k in 'MC':
            assert result['D.'+k] >= 2*result[k+'.range']
    if len(g)==13:
        result.update(E=g[9+d], H=g[11+d], Wmax=max(g[11],g[12],result['Mmax']))
        result['O-Wmax'] = o - result['Wmax']
        result['E-H'] = result['E'] - result['H']
    else:
        advised = table(r['ordinal'],d)
        if field=='score':
            for k in 'BMCO':
                result['I' if k=='B' else 'I'+k] = advised[k]
            result['IM-I'] = advised['M'] - advised['B']
    # A common success threshold gives a joint table, even for ANLS.
    result.update({'type.'+format(j,'04b'):0.0 for j in range(16)})
    last = 0.
    for hi in sorted({0.,b,m,c,o,1.}):
        if hi > last:
            ix = ''.join(str(int(result[k] >= hi)) for k in 'BMCO')
            result['type.'+ix] += hi-last
            last = hi
    return result

def component_means(data,field='score'):
    buckets = defaultdict(list)
    for r in data['examples']:
        buckets[r['group']].append(row_stats(r,data['columns'],field))
    cols = {}
    for k in buckets[0][0]:
        cols[k] = [AVERAGE(v[k] for v in buckets[i]) for i in range(data['groups'])]
    return cols

def estimates(data,field='score'):
    return {k:AVERAGE(v) for k,v in component_means(data,field).items()}

def show():
    report = ('B','M','C','O','O-B','M-C','Mmax-Cmax','O-Wmax')
    print('All scores x 100. Differences in points. Components equally weighted.')
    print('Run'.ljust(14),*(k.rjust(10) for k in report))
    for path in sorted(DATA.glob('*.json.gz')):
        data = load(path)
        results = estimates(data)
        cells = [f'{100*results[k]:10.3f}' if k in results else '         -' for k in report]
        print(data['name'].ljust(14), *cells)
if __name__=='__main__':
    show()
