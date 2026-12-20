"""Count ordinary binary gains across measured widths and classify crossed transitions."""
from collections import Counter
from .rates import DATA,read,row_effects
import argparse
import json

SCOPES={'end':('n1','n4'),'all':('n1','n2','n3','n4'),'fixed':('f1','f2','f3','n4'),
        'both':('n1','n2','n3','n4','f1','f2','f3')}
TESTS=('kept','shift','reversal','toward_m','toward_c')


def flags(z,start='n1'):
    a,b=z[start+'.M-C'],z['n4.M-C']
    assert a in (-1,0,1) and b in (-1,0,1)
    return dict(kept=True,shift=a!=b,reversal=a*b==-1,toward_m=(a,b)==(-1,1),
                toward_c=(a,b)==(1,-1))


def counts(data,field,strings=None):
    if data['dataset']=='mp' and field!='exact':raise ValueError('binary outcomes required')
    rows=data['examples']
    results={}
    for mode,rates in SCOPES.items():
        active=Counter();groups={a:set() for a in TESTS}
        transitions=Counter()
        for index,x in enumerate(rows):
            q=dict(row_effects(x,field))
            if any(q[t+'.O-B']!=1 for t in rates):continue
            if strings is not None and not strings[index][mode]:continue
            fl=flags(q,rates[0])
            for t,v in fl.items():
                active[t]+=int(v)
                if v:groups[t].add(x['group'])
            transitions[int(q[rates[0]+'.M-C']),int(q['n4.M-C'])]+=1
        matrix=[[transitions[i,j] for j in (-1,0,1)] for i in (-1,0,1)]
        counts={t:active[t] for t in TESTS}
        assert counts['reversal']==counts['toward_m']+counts['toward_c']
        results[mode]=dict(n=len(rows),groups=data['groups'],cases=counts,
                           represented={k:len(v) for k,v in groups.items()},matrix=matrix)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+')
    args=p.parse_args()
    for k in args.keys:
        data=read(DATA/(k+'.json.gz'))
        print(k,'exact',json.dumps(counts(data,'exact')))
        if data['dataset']!='mp':
            print(k,'primary',json.dumps(counts(data,'score')))
