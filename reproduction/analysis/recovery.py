"""Count recovered gains and changes in the isolated winner. No refitting or new generations."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from . import receipt_rates as rates, layouts, strength, switches


BITS=tuple(product((0,1),repeat=2))
LABELS=('neither','only_C','only_M','both')
LINES=('neither','gain','loss','maintained')
EVENTS=('96.gain','96.M_only','96.C_only','96.net','384.gain','384.M_only','384.C_only','384.net',
        'forward','backward','net','both_gain','g.forward','g.backward','g.net')


def endpoints(grades):
    """At each width the order is B,M,C,O. All outputs are indicators or signed differences."""
    assert len(grades)==8 and set(grades)<={0,1}
    v=[]
    delta=[]
    for k in (0,4):
        b,m,c,o=grades[k:k+4]
        good=(1-b)*o
        v.extend((good,good*m*(1-c),good*(1-m)*c,good*(m-c)))
        delta.append(m-c)
    plus=int(delta==[-1,1])
    minus=int(delta==[1,-1])
    both=v[0]*v[4]
    return tuple(v+[plus,minus,plus-minus,both,both*plus,both*minus,both*(plus-minus)])


@lru_cache(None)
def extrema(masked):
    """Allow every listed variable to move once, including stratum membership via B and O."""
    assert len(masked)==8 and set(masked)<={-1,0,1}
    sets=[(0,1) if v<0 else (v,) for v in masked]
    scenarios=[endpoints(t) for t in product(*sets)]
    return tuple((min(z),max(z)) for z in zip(*scenarios,strict=True))


def table(rows):
    assert len(rows)==1488
    out={}
    for pos,key in ((0,'96'),(4,'384')):
        totals={k:{q:[] for q in LABELS} for k in LINES}
        for i,r in enumerate(rows):
            b,m,c,o=r[pos:pos+4]
            totals[LINES[b*2+o]][LABELS[m*2+c]].append(i)
        cells={}
        for k,v in totals.items():
            n={q:len(u) for q,u in v.items()}
            pairs={q:len({i//8 for i in u}) for q,u in v.items()}
            cells[k]=dict(n=sum(n.values()),pairs=len({i//8 for u in v.values() for i in u}),pattern=n,
                          distinct_pairs=pairs,M=n['both']+n['only_M'],C=n['both']+n['only_C'],
                          net=n['only_M']-n['only_C'])
        net=sum(t['net'] for t in cells.values())
        assert sum(t['n'] for t in cells.values())==len(rows)
        assert net==sum(v[pos+1]-v[pos+2] for v in rows)
        out[key]=dict(net=net,strata=cells)
    return out


def decompose(rows,flags):
    assert len(rows)==len(flags)==1488
    z=table(rows)
    obs=[endpoints(t) for t in rows]
    possible=[extrema(tuple(-1 if f else t for t,f in zip(v,x,strict=True)))
              for v,x in zip(rows,flags,strict=True)]
    events={}
    sets={}
    for j,k in enumerate(EVENTS):
        known=[i for i,x in enumerate(obs) if x[j]]
        total=sum(x[j] for x in obs)
        a,b=[sum(t[j][u] for t in possible) for u in (0,1)]
        assert a<=total<=b
        clear=[i for i in known if not any(flags[i])]
        events[k]=dict(observed=total,min=a,max=b,nonzero=len(known),pairs=len({i//8 for i in known}),
                       stable=sum(obs[i][j] for i in clear),stable_pairs=len({i//8 for i in clear}))
        if k in ('forward','backward','both_gain','g.forward','g.backward'):
            assert len(known)==total
            sets[k]=set(known)
            sets[k+'.clear']=set(clear)
    for n in ('96','384'):
        assert z[n]['strata']['gain']['net']==events[n+'.net']['observed']
        assert z[n]['strata']['gain']['n']==events[n+'.gain']['observed']
    return dict(endpoints=z,events=events,flagged_rows=sum(any(t) for t in flags)),sets


def make(model):
    key='rktrain'+model
    older=rates.read(rates.DATA/(key+'.json.gz'))
    later=strength.read(strength.DATA/('skytrain'+model+'.json.gz'))
    align=layouts.aligned(older,later)
    trace=switches.read(key)
    output={}
    for grade in ('score','exact'):
        output[grade]={}
        for schedule,low in [('fixed','f1'),('native','n1')]:
            sizes=[low,'n4']
            output[grade][schedule]=out={}
            ids={}
            for tag,which,tie in [('original',0,'tie'),('repeat_first',1,'tie'),('repeat_any',1,'any_tie')]:
                sample=[]
                free=[]
                for v in [older,later][which]['examples']:
                    names=[step+'.'+('B' if k=='B' else k+'14.'+str(v['slot'])) for step in sizes for k in 'BMCO']
                    cols=[align[k][which] for k in names]
                    assert len(set(cols))==8
                    sample.append(tuple(int(v[grade][c]) for c in cols))
                    free.append(tuple(int(v[tie][c] or v['cap'][c]) for c in cols))
                out[tag],ids[tag]=decompose(sample,free)
            assert out['repeat_first']['endpoints']==out['repeat_any']['endpoints']
            previous=switches.summarize(older,trace,grade,schedule)
            known=ids['original']
            for key1,k2 in (('forward','toward_M'),('backward','toward_C')):
                assert len(known[key1])==previous['all'][k2]
                assert len(known['g.'+key1])==previous['gain_end'][k2]
            assert len(known['both_gain'])==previous['gain_end']['n']
            first,last=[trace['levels'].index(x) for x in sizes]
            identical={j for j,e in enumerate(trace['vectors']) if e['traces'][first]==e['traces'][last]}
            same=identical&known['both_gain']
            assert len(same)==previous['same_text_end']['n']
            out['same_output']={key1:dict(n=len(known[key1]&same),pairs=len({i//8 for i in known[key1]&same}))
                                for key1 in ('both_gain','g.forward','g.backward')}
            assert out['same_output']['g.forward']['n']==previous['same_text_end']['toward_M']
            overlap={}
            for event,a in known.items():
                b=ids['repeat_any'][event]
                overlap[event]=dict(original=len(a),repeat=len(b),both=len(a&b),
                                    pairs=len({i//8 for i in a&b}),same_amount=sum(older['examples'][i]['same_total'] for i in a&b),
                                    wrong_route=sum(older['examples'][i]['slot']!=older['examples'][i]['annotated'] for i in a&b))
            out['overlap']=overlap
    return output


def all_results():
    return {m:make(m) for m in ('3','7')}


if __name__=='__main__':
    if not __debug__:
        raise ValueError('keep checks enabled')
    ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(all_results(),sort_keys=True,allow_nan=False))
