"""Finite bounds for endpoint differences given at least the observed raw routing accuracy."""
import argparse
import json
from collections import defaultdict, Counter
from math import fsum
from .rate_limits import read,lookup
from .rates import DATA

TOL=1e-12

def directional(value):
    return int(value>TOL)-int(value< -TOL)

def limits(a,b,m):
    assert len(a)==len(b)>0 and 0<=m<=len(a)
    base=fsum(a)
    steps=sorted(v-u for u,v in zip(a,b,strict=True))
    lo=steps[:m];hi=steps[len(steps)-m:]
    return dict(full=(base+fsum(min(v,0) for v in steps),base+fsum(max(v,0) for v in steps)),
                upto=(base+fsum(min(v,0) for v in lo),base+fsum(max(v,0) for v in hi)),
                exact=(base+fsum(lo),base+fsum(hi)))

def radius(a,b):
    # Smallest Hamming distance from a to a nonpositive or nonnegative score respectively.
    base=fsum(a)
    s=directional(base)
    if not s:return 0
    v=sorted(s*(r-q) for q,r in zip(a,b,strict=True))
    steps=[]
    for j,t in enumerate(v,1):
        if t>=0:break
        steps.append(t)
        if fsum(steps)+abs(base)<=TOL:return j
    return None

def intervals(row,rate,arm,d,metric,flags):
    j=lookup(rate,arm,d)
    x=row[metric][j]
    return (0.,x,1.) if any(row[k][j] for k in flags) else (x,)*3

def delta(a,b):
    return (a[0]-b[2],a[1]-b[1],a[2]-b[0])

def values(row,rate,d,metric,flags):
    def grade(arm):return intervals(row,rate,arm,d,metric,flags)
    b,m,c=map(grade,'BMC')
    return delta(m,c),delta(c,b)

def terms(row,metric,flags):
    z={}
    for d in (0,1):
        top,hi=values(row,'n4',d,metric,flags)
        z[d]={'n4.M-C':top,'n4.C-B':hi}
        for low in ('n1','f1'):
            bottom,lo=values(row,low,d,metric,flags)
            z[d].update({low+'.M-C':bottom,low+'.C-B':lo,
                         'n4-'+low+'.M-C':delta(top,bottom),
                         low+'-n4.C-B':delta(lo,hi)})
    return z

def coupled_cues(rows,table,m):
    # Each choice is an image identity for a positive cue, reversed for negation.
    # In this class a wrong underlying identity makes exactly four wrong assignments.
    buckets=defaultdict(list)
    within=Counter()
    for j,x in enumerate(rows):
        f=(j%8)//4
        cue=(j%4)//2
        negative=j%2
        assert x['group']==j//8 and x['annotated']==f^cue^negative
        key=(x['group'],cue)
        buckets[key].append(j)
        within[key]+=int(x['annotated']!=x['slot'])
    assert all(len(ix)==4 for ix in buckets.values())
    bound=[]
    for c in (0,2):
        y=[fsum(table[j][0][c] for j in ids) for ids in buckets.values()]
        w=[fsum(table[j][1][c] for j in ids) for ids in buckets.values()]
        bound.append(limits(y,w,m//4)['upto'][c//2])
    return dict(upto=bound,complete_errors=m//4,assignments=len(buckets),
                violations=sum(t not in (0,4) for t in within.values()))

def comparison(item,metric='score',flags=()):
    rows=item['examples']
    n=len(rows)
    sz=Counter(t['group'] for t in rows)
    assert len(sz)==item['groups']
    m=sum(t['slot']!=t['annotated'] for t in rows)
    by_key=defaultdict(list)
    for row in rows:
        z=terms(row,metric,flags)
        w=1/(len(sz)*sz[row['group']])
        d=row['annotated']
        for name in z[0]:
            by_key[name].append(tuple(tuple(w*v for v in z[j][name]) for j in (d,1-d)))
    out={}
    for name,table in by_key.items():
        assert len(table)==n
        left,mid,right=[limits([t[0][c] for t in table],[t[1][c] for t in table],m) for c in range(3)]
        ref=[x[0][1] for x in table]
        wrong=[x[1][1] for x in table]
        actual=[t[r['slot']^r['annotated']][1] for t,r in zip(table,rows,strict=True)]
        inverse=[t[1^(r['slot']^r['annotated'])][1] for t,r in zip(table,rows,strict=True)]
        v=fsum(actual)
        o=dict(estimate=v,reference=fsum(ref),reference_radius=radius(ref,wrong),
               preview_radius=radius(actual,inverse))
        for u in mid:
            a=left[u][0];b=right[u][1]
            assert a-TOL<=mid[u][0]<=v+TOL and v-TOL<=mid[u][1]<=b+TOL
            o[u]=[a,b]
        if item['dataset']!='mp':
            o['coupled']=coupled_cues(rows,table,m)
            assert o['upto'][0]<=o['coupled']['upto'][0]+TOL and o['upto'][1]>=o['coupled']['upto'][1]-TOL
        out[name]=o
    for low in ('n1','f1'):
        for measure,first,last in [('M-C','n4',low),('C-B',low,'n4')]:
            obj=out[first+'-'+last+'.'+measure]
            for key in ('upto','full','exact'):
                a=out[first+'.'+measure][key];b=out[last+'.'+measure][key]
                free=[a[0]-b[1],a[1]-b[0]]
                assert free[0]<=obj[key][0]+TOL and free[1]>=obj[key][1]-TOL
                obj['independent_'+key]=free
    reversal={}
    for low in ('n1','f1'):
        a=out[low+'.M-C']['upto'][1]
        b=out['n4.M-C']['upto'][0]
        reversal[low]=bool(a< -TOL and b>TOL)
    return dict(errors=m,requests=n,groups=item['groups'],flags=list(flags),metric=metric,
                reversal=reversal,contrasts=out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json',action='store_true')
    p.add_argument('--exact',action='store_true')
    p.add_argument('--unknown',choices=('none','cap','union'),default='none')
    opts=p.parse_args()
    flags={'none':(),'cap':('cap',),'union':('cap','tie')}[opts.unknown]
    for path in sorted((DATA.parent/'limits').glob('k?eval?.json.gz'))+sorted((DATA.parent/'receipts').glob('rktrain?.json.gz')):
        s=read(path)
        out=comparison(s,'exact' if opts.exact else 'score',flags)
        if opts.json:
            print(json.dumps({s['name']:out},allow_nan=False))
            continue
        print(s['name'],out['errors'],'of',out['requests'],'preview misses',out['reversal'])
        for j,o in out['contrasts'].items():
            print(j,'estimate, min, max in points',*(round(100*v,3) for v in [o['estimate'],*o['upto']]),
                  'flips from preview',o['preview_radius'])
if __name__=='__main__':main()
