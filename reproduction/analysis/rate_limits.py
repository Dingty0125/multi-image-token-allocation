"""Point bounds if any capped output, or any first-step tie, receives an arbitrary grade in [0,1]."""
import argparse
import gzip
import json
from statistics import fmean
from collections import defaultdict
from .rates import RATES, ARMS, DATA

MEASURES=('O-B','M-C','C-B','M-B','O-C','O-M')

def read(path):
    item=json.loads(gzip.decompress(path.read_bytes()))
    assert path.name==item['name']+'.json.gz'
    assert item['columns']==list(ARMS) and item['rates']==list(RATES)
    n=item['groups']
    assert sorted(set(v['group'] for v in item['examples']))==list(range(n))
    for row in item['examples']:
        assert row['slot'] in (0,1) and row['annotated'] in (0,1)
        for k in ('score','exact','cap','tie'):
            assert len(row[k])==49 and all(0<=u<=1 for u in row[k])
        assert set(row['cap']+row['tie'])<={0,1}
    return item

def lookup(tag,arm,d):
    assert d in (0,1) and arm in ('B','M','C','O')
    return 7*RATES.index(tag)+ARMS.index('B' if arm=='B' else arm+str(d))

def combine(row,metric,d,flags):
    x=row[metric]
    def get(t,a):
        j=lookup(t,a,d)
        bad=any(row[k][j] for k in flags)
        y=x[j]
        return (0,y,1) if bad else (y,y,y)
    def minus(left,right):
        a,b,c=left
        u,v,w=right
        return a-w,b-v,c-u
    result={}
    for key in MEASURES:
        for t in RATES:
            result[t+'.'+key]=minus(get(t,key[0]),get(t,key[2]))
        for low in ('f1','n1'):
            result['n4-'+low+'.'+key]=minus(result['n4.'+key],result[low+'.'+key])
    return result

def report(item,metric='score',direction='slot',flags=('cap',)):
    parts=defaultdict(list)
    for row in item['examples']:
        d=row[direction]
        parts[row['group']].append(combine(row,metric,d,flags))
    assert len(parts)==item['groups']
    results={}
    for key in parts[0][0]:
        out=[fmean(fmean(v[key][i] for v in part) for part in parts.values()) for i in range(3)]
        assert out[0]<=out[1]+1e-13 and out[1]<=out[2]+1e-13
        results[key]=dict(lo=out[0],est=out[1],hi=out[2])
    return results

def totals(item):
    rows=item['examples']
    return dict(answers=len(rows)*49,caps=sum(sum(s['cap']) for s in rows),
                first_ties=sum(sum(s['tie']) for s in rows),
                both=sum(a*b for s in rows for a,b in zip(s['cap'],s['tie'],strict=True)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--include-first-ties',action='store_true')
    p.add_argument('--exact',action='store_true')
    p.add_argument('--annotated',action='store_true')
    opts=p.parse_args()
    for p in sorted((DATA.parent/'limits').glob('*.json.gz')):
        item=read(p)
        print(item['name'],totals(item))
        result=report(item,'exact' if opts.exact else 'score','annotated' if opts.annotated else 'slot',
                      ('cap','tie') if opts.include_first_ties else ('cap',))
        for t in ('f1','n1','n4','n4-f1','n4-n1'):
            name=t+'.M-C'
            print(name,*(round(100*v,3) for v in result[name].values()))

if __name__=='__main__':main()
