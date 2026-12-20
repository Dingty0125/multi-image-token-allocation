"""Independent replay of row geometry, generated traces, per-layer checks and development controls."""
from collections import Counter
from math import isfinite
import numpy as np
from . import fetch_reference as ref
from . import arrival_layout as layout
from .balanced_layout import fingerprint,trace
from .geometric import check_sha

DIMS=2048
DEPTH=36
CACHE=36864
EOS=[151643,151645]
NATIVE=(4,19,15,20)


def sequence(y):
    """The last EOS at the length limit is a stop, even if generated == 32."""
    assert len(y['tokens'])==len(y['top'])==len(y['gaps'])==len(y['logits'])>0
    trace({k:v for k,v in y.items() if k!='logits'},EOS)
    assert type(y['generated']) is int and y['generated']==len(y['gaps'])
    assert all(t<151936 for t in y['tokens'])
    for z,g,pair in zip(y['logits'],y['gaps'],y['top'],strict=True):
        a,b=z
        assert all(type(v) is float and isfinite(v) for v in (a,b,g))
        assert a>=b and float(np.float32(a)-np.float32(b))==g
        assert max(pair)<151936
    return y['generated']


def original(entry,visible,stock):
    w=entry['words']
    assert entry['visible']==visible and type(w) is int and 0<w<=512
    assert entry['width']==DIMS
    for name in ('input','ids','user','prompt'):check_sha(entry[name])
    pos,vi,cut=layout.qwen(2,w)
    assert cut==1554 and len(vi)==1536
    pack=entry['pack']
    want=dict(start=15,end=int(pos[0,-1]),pos_sha=fingerprint(pos),text_sha=pack['text_sha'],full_len=pos.shape[-1])
    if stock:want['ids']=True
    check_sha(want['text_sha'])
    assert pack==want
    return pos,vi,cut


def reconstruct(geometry,sites,order):
    pos,vi,cut=geometry
    rows=sites[0]
    non=np.setdiff1d(np.arange(pos.shape[-1]),vi)
    keep=np.asarray([np.sort(np.r_[non,vi[rows[i]]]) for i in order])
    assert keep.shape==(4,402+pos.shape[-1]-cut)
    assert np.all(keep[:,402:]==np.arange(cut,pos.shape[-1]))
    assert np.array_equal(keep[order.index(1)],keep[order.index(2)])
    return keep,pos[:,keep]


def proof(meta,geometry,sites,reverse=False):
    assert meta['prefix']==meta['layers']==DEPTH and meta['immutable']==2*DEPTH
    assert meta['cache']==4*402*CACHE
    check_sha(meta['first'])
    order=[3,2,1,0] if reverse else [0,1,2,3]
    keep,pos=reconstruct(geometry,sites,order)
    layout=meta['positions']
    check_sha(layout['change'])
    assert layout==dict(mapping=ref.content(sites),orig=fingerprint(keep[:,:402]),
                        positions=fingerprint(pos[:,:,:402]),change=layout['change'])


def active(w):
    by=[192,336,336,384]
    return [[384-by[i],by[i]] if w else [by[i],384-by[i]] for i,*_ in ref.confirm_ids(w)]


def output(out,seq,counts):
    assert len(out['answers'])==(4 if counts is None else len(counts))
    steps=max(map(sequence,out['answers']))
    expect=dict(seq=seq)
    if counts is not None:
        expect.update(cut=402,steps=steps,layers=36,verified=72,hooks=steps*36,active=counts)
    assert out['check']==expect
    return steps


def comparison(x,originals,alternatives,match=False,math=False):
    assert set(x)=={'cos','top','max_abs'}
    for p,q,c,t,m in zip(originals,alternatives,x['cos'],x['top'],x['max_abs'],strict=True):
        assert isfinite(c) and -1.001<c<1.001 and isfinite(m) and m>=0
        assert type(t) is bool and t==(p['tokens'][0]==q['tokens'][0])
        if match:assert p==q and t and m==0
        if math:assert c>.99


def sensitivity(checks,meta,geometry,sites,out,counts,view):
    seq=out['check']['seq']
    orig=out['answers']
    refvals=checks['independent']
    for k in ('embeddings','source'):check_sha(refvals[k])
    assert refvals['positions']==fingerprint(reconstruct(geometry,sites,[0,1,2,3])[1])
    for k in ('prefix','suffix'):
        z=checks[k]
        assert z['match'] is True and z['output']==out
        proof(z['meta'],geometry,sites,k=='prefix')
        assert z['meta']['first']==meta['first']
        comparison(z['first'],orig,z['output']['answers'],match=True)
    repeated=2*(1+out['check']['steps'])
    single=checks['single']
    solo=[]
    for rec,c in zip(single['outputs'],counts,strict=True):
        repeated+=output(rec,seq,[c])
        solo.append(rec['answers'][0])
    comparison(single['first'],orig,solo)
    for k in ('math','unforced'):
        z=checks[k]
        repeated+=output(z['output'],seq,None)
        comparison(z['first'],[orig[i] for i in NATIVE],z['output']['answers'],math=(k=='math'))
    for name in ('independent','prefix','suffix','single','math','unforced'):
        assert checks[name]==view[name]
    assert set(checks)=={'independent','prefix','suffix','single','math','unforced'}
    return repeated


def run(record,visible,winner,sites,view=None):
    stock=view is not None
    identity=record['identity']
    assert record['winner']==winner and record['recipe']==ref.confirm_ids(winner)
    geometry=original(identity,visible,stock)
    proof(record['meta'],geometry,sites)
    seq=402+5+identity['words']
    counts=active(winner)
    out=record['output']
    forwards=1+output(out,seq,counts)
    fields={'identity','winner','recipe','meta','output','precision'}
    if stock:
        fields.add('checks')
        assert {k:v for k,v in record.items() if k not in ('checks','precision')}==view['ordinary']
        forwards+=sensitivity(record['checks'],record['meta'],geometry,sites,out,counts,view)
    assert set(record)==fields
    assert record['precision']==dict(initial=True,reader=False,restored=True,forwards=forwards)
    return forwards


def cell(obj,visible,winner,sites,view=None):
    warm=obj['ordinary']
    n=run(warm,visible,winner,sites)
    assert all(type(t) is float and isfinite(t) and t>0 for t in obj['times'])
    counters=Counter()
    if view is not None:
        assert set(obj)=={'ordinary','times','controlled'}
        assert len(obj['times'])==3
        assert all(view[name]==warm for name in ('warm','repeat0','repeat1','repeat2'))
        extra=obj['controlled']
        m=run(extra,visible,winner,sites,view)
        for k in ('output','recipe','meta','winner'):assert extra[k]==warm[k]
        identity=warm['identity']
        assert extra['identity']==dict(identity,pack=dict(identity['pack'],ids=True))
        counters.update(forwards=4*n+m,prefix_rows=28,calls=176)
    else:
        assert set(obj)=={'ordinary','times'} and len(obj['times'])==1
        counters.update(forwards=n,prefix_rows=4,calls=21)
    return counters
