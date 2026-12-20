"""Deterministic finite perturbations of two 384-site within-image priority lists."""
from hashlib import sha256
from itertools import combinations
from math import isfinite

N=384
K=288
T=1
PIVOTS=16
SEED=261217
KSET=(144,252)
BATCH=8
FAMILIES=('7b','mean','3b')
# Centers are rank orders, not linear combinations of uncalibrated saliencies.
def rank_lists(weights):
    assert set(weights)=={'3b','7b'}
    def desc(w):
        assert len(w)==N and all(isfinite(x) for x in w)
        return sorted(range(N),key=lambda j:(-w[j],j))
    g={name:[desc(w) for w in rows] for name,rows in weights.items()}
    assert all(len(v)==2 for v in g.values())
    mean=[]
    for a,b in zip(g['3b'],g['7b'],strict=True):
        idx=[0]*N
        for row in (a,b):
            for j,s in enumerate(row):
                idx[s]+=j
        mean.append(sorted(range(N),key=lambda i:(idx[i],i)))
    g['mean']=mean
    return g


def key(*a):
    return sha256(('|'.join(str(t) for t in (SEED,*a))).encode()).digest()


def stem(side,k):
    assert side in (0,1) and k in KSET
    size=k if side==T else K-k
    middle=198 if side==T else 90
    lo,hi=(0,middle) if size<middle else (middle,N)
    return size,lo,hi

# Each tuple gives the number of other replacements around the center of a search neighborhood.
DELTAS=(0,1,2,4,8,12,18,24,32,0,8,28)


def neighborhood(g,style,side,k,unit):
    """The set common to all masks at this cutoff, then single-site alternatives."""
    s,lo,hi=stem(side,k)
    order=g[style][side]
    pre=(style,side,k,unit)
    def draw(xs,offset):
        return sorted(xs,key=lambda v:key(*pre,offset,v))
    full=draw(order[lo:s],0)
    late=draw(order[s:hi],1)
    removals=DELTAS[unit]
    # Always retain everything outside the current segment according to the center.
    if unit==0:
        pivot=order[s-1]
    elif unit==9:
        pivot=order[lo]
    else:
        pivot=full[0]
    rest=[v for v in full if v!=pivot][removals:]
    core=sorted(order[:lo]+rest+late[:removals])
    assert len(core)==s-1 and len(set(core))==len(core)
    offered=[v for v in order[lo:hi] if v not in core and v!=pivot]
    choices=[pivot]+offered[:3]+draw(offered[3:],2)[:PIVOTS-4]
    assert len(choices)==len(set(choices))==PIVOTS and set(choices).isdisjoint(core)
    return core,choices


def candidates(g,style,side,k,unit):
    core,choices=neighborhood(g,style,side,k,unit)
    count=k if side==T else K-k
    base=g[style][1-side][:K-count]
    answer=[]
    for p in choices:
        pair=[None,None]
        pair[side]=sorted(core+[p])
        pair[1-side]=sorted(base)
        assert len(pair[T])==k and len(pair[1-T])==K-k
        answer.append(pair)
    return answer


def sorted_ids(pair,display):
    ids=sorted(s+j*N for j in range(2) for s in pair[display^j])
    assert len(set(ids))==len(ids)
    return ids


def mask(perms,k,display):
    assert k in range(K+1)
    return sorted_ids([perms[j][:(k if T==j else K-k)] for j in range(2)],display)


def construct(g,style,side,cuts):
    """Build the full permutations for the plus and minus witnesses."""
    z=g[style][side]
    sections=[]
    for k in KSET:
        pick=cuts[str(k)]
        s,lo,hi=stem(side,k)
        core,pivots=neighborhood(g,style,side,k,pick['unit'])
        x,y=(pivots[j] for j in pick['options'])
        assert x!=y and x not in core and y not in core
        before=[v for v in z[lo:hi] if v in core]
        after=[v for v in z[lo:hi] if v not in core and v not in (x,y)]
        assert len(before)==s-lo-1 and len(after)==hi-s-1
        sections.append((s,lo,hi,before,[x,y],after))
    sections.sort()
    result=[]
    for orientation in (0,1):
        order=[]
        for s,lo,hi,before,pivots,after in sections:
            assert len(order)==lo
            order+=before+pivots[::1-2*orientation]+after
            assert len(order)==hi
        assert sorted(order)==list(range(N))
        ranks=list(g[style])
        ranks[side]=order
        for k in KSET:
            pick=cuts[str(k)]
            want=candidates(g,style,side,k,pick['unit'])[pick['options'][orientation]]
            assert mask(ranks,k,0)==sorted_ids(want,0)
        result.append(ranks)
    verify(result,side)
    return result


def verify(permutations,side):
    a,b=permutations
    assert a[1-side]==b[1-side]
    assert all(sorted(u)==list(range(N)) for v in permutations for u in v)
    clone=list(a[side])
    for cut in KSET:
        n=stem(side,cut)[0]
        clone[n-1],clone[n]=clone[n],clone[n-1]
    assert clone==b[side]
    for display in (0,1):
        for k in range(K+1):
            i,j=mask(a,k,display),mask(b,k,display)
            assert len(i)==len(j)==K
            assert sum(x//N==(T^display) for x in i)==k
            assert len(set(i)^set(j))==2*int(k in KSET)
            assert (i==j)==(k not in KSET)


def contexts(smoke=False):
    if smoke:
        return [('7b',0,0)]
    return [(name,side,unit) for name in FAMILIES for side in (0,1)
            for unit in range(len(DELTAS))]


def policy(k,flip,i):
    """Return ordinary and crossed bias rows for one physical prefix."""
    assert k in KSET
    def row(m):
        w=m if (T^flip)==0 else K-m
        return [i,w,K-w]
    return [row(k),row(396-k)]

def options(series,flips):
    """Enumerate pairs with equal neutral answers and reversed crossed grades."""
    buckets={}
    for rec in series:
        style,side,unit=rec['context']
        for k in KSET:
            blocks=rec['measurements'][str(k)]
            for i,j in combinations(range(PIVOTS),2):
                one=[blocks[f]['answers'][2*i:2*i+2] for f in flips]
                two=[blocks[f]['answers'][2*j:2*j+2] for f in flips]
                if not all(eligible(v) for orient in (one,two) for q in orient for v in q):
                    continue
                if not all(signature(u[0])==signature(v[0]) for u,v in zip(one,two,strict=True)):
                    continue
                # Discovery search explicitly uses the known binary target "no".
                good='no' if k==144 else 'yes'
                other='yes' if k==144 else 'no'
                def is_pair(left,right):
                    return all(q[1]['pred'].casefold()==good for q in left) and all(
                        q[1]['pred'].casefold()==other for q in right)
                if is_pair(one,two):
                    ids=[i,j]
                elif is_pair(two,one):
                    ids=[j,i]
                else:
                    continue
                margins=[float(v['margin']) for orient in (one,two) for q in orient for v in q]
                iconic=all(q[0]['pred'].casefold()==other for q in one)
                buckets.setdefault((style,side,k),[]).append(dict(unit=unit,options=ids,
                    minimum=min(margins),total=sum(margins),ordinary_switch=iconic))
    return buckets


def eligible(v):
    return v['pred'].casefold() in ('yes','no') and not v['capped'] and v['generated']==2


def signature(v):
    return v['pred'],v['generated'],v['capped'],tuple(v['tokens'])


def select(series,flips):
    candidates=options(series,flips)
    pairs=[]
    for style in FAMILIES:
        for side in (0,1):
            values=[candidates.get((style,side,k),[]) for k in KSET]
            if all(values):
                # Maximize the worst first-token gap. Given that gap, prefer
                # ordinary improvements at both cuts, then total margin.
                gap=min(max(t['minimum'] for t in z) for z in values)
                selections=[max((v for v in opts if v['minimum']>=gap),
                                key=lambda z:(z['ordinary_switch'],z['total'])) for opts in values]
                main=dict(style=style,side=side,minimum=gap,flips=list(flips),
                          ordinary_switch=all(x['ordinary_switch'] for x in selections),
                          total=sum(x['total'] for x in selections),
                          cuts=dict(zip(map(str,KSET),selections,strict=True)))
                pairs.append(main)
    report={'choices':[{ 'style':name,'side':side,
            'counts':[len(candidates.get((name,side,k),())) for k in KSET]}
            for name in FAMILIES for side in (0,1)]}
    report['winner']=max(pairs, key=lambda z:(z['minimum'],z['ordinary_switch'],z['total']),default=None)
    return report


def decision(series):
    x={tag:select(series,flips) for tag,flips in [('both',(0,1)),('first',(0,)),('second',(1,))]}
    # Prefer robust two-order examples. Choose single-order candidates in
    # descending margin, subject to a positive gap before any ties.
    def priority(w):
        return (w['minimum']>0,len(w['flips']),w['minimum'],w['ordinary_switch'],w['total'])
    x['choice']=max((z['winner'] for z in x.values() if z['winner']),key=priority,default=None)
    return x


def hybrids(permutations,side):
    """Independently turn on each of the two disjoint priority transpositions."""
    verify(permutations,side)
    ref=permutations[0]
    out={}
    for first in (0,1):
        for second in (0,1):
            v=[list(row) for row in ref]
            for k,bit in zip(KSET,(first,second),strict=True):
                if not bit:
                    continue
                n=stem(side,k)[0]
                v[side][n-1],v[side][n]=v[side][n],v[side][n-1]
            out[str(first)+str(second)]=v
    assert out['00']==ref and out['11']==permutations[1]
    for identity,v in out.items():
        for k in range(K+1):
            source=int(identity[KSET.index(k)]) if k in KSET else 0
            assert mask(v,k,0)==mask(permutations[source],k,0)
    return out

