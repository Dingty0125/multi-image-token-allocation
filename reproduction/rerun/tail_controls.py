"""Independent checks of the physical plans, stored-column identities and decode traces."""
from collections import Counter
from itertools import product
from math import isfinite
from .strength import verify_token
from .score import score
import tail_design as d

DEPTH={'3b':36,'7b':28}
BYTES={'3b':36864,'7b':57344}
ARMS=('U','V','copyU','copyV','rotateU','rotateV','altU','altV')
CELLS=('UU','UV','VU','VV','F')


def physical(weights,k,s):
    order=[sorted(range(i*384,(i+1)*384),key=lambda j:(-row[j%384],j)) for i,row in enumerate(weights)]
    def keep(a,b):
        return sorted(order[s][:a]+order[1-s][:b])
    core=keep(k//2,k//8)
    bank=[]
    for i,name in enumerate(ARMS):
        site=keep(k//2,k//2) if i%2==0 else keep(7*k//8,k//8)
        extra=sorted(set(site)-set(core))
        assert len(extra)==3*k//8
        page=extra[0]//384
        assert page==(s if i%2 else 1-s)
        source=[t for t in core if t//384==page]
        v=site[:]
        if i in (2,3):
            # The specified midpoint map at h:a = 1:3 or 4:3.
            if i==2:replacement=[t for t in source for _ in range(3)]
            else:replacement=[t for j,t in enumerate(source) if j%4!=1]
            for dest,orig in zip(extra,replacement,strict=True):v[site.index(dest)]=orig
        if i in (4,5):
            m=len(extra)
            for j,t in enumerate(extra):v[site.index(t)]=extra[(j+m//2)%m]
        if i in (6,7):
            t=sorted(extra,key=order[page].index)
            n=36 if k==96 else 48
            missing=[a for a in order[page] if a not in site]
            site=v=sorted(core+t[:-n]+missing[:n])
        assert len(v)==len(site)==k and set(core)<=set(site)
        bank.append(dict(keep=site,values=v,name=name))
    result=dict(k=k,d=s,core=core,physical=bank)
    assert result==d.supports(weights,k,s)
    return result


def prefix(ids):
    # 15 initial text/delimiter columns, two delimiters between and one following.
    text=[*range(15),399,400,785]
    return sorted(text+[15+i+2*(i//384) for i in ids])


def columns(plan):
    native=[prefix(q['keep']) for q in plan['physical'][:2]]
    core=prefix(plan['core'])
    before=next(j for j,(u,v) in enumerate(zip(*native,strict=True)) if u!=v)
    assert native[0][:before]==core[:before]
    idx=[]
    for seq in native:
        q={x:i for i,x in enumerate(seq)}
        idx.append([q[x] for x in core])
    return d.digest(idx),before


def schedule(k):
    lists=[[],[]]
    for i,suffix in enumerate(ARMS):
        for mode in (['','hide'] if i<4 else ['']):
            for w in range(2):
                for s in (0,1):
                    u=192 if w==0 else (336 if s==0 else 48)
                    lists[s].append(dict(name=mode+suffix+str(w),core=bool(mode),action=[i,u,384-u]))
    r=[]
    for j in range(10):
        for w in (0,1):
            m=192 if w==0 else (336 if j<5 else 48)
            r.append(dict(name=CELLS[j%5]+str(w),d=int(j>=5),action=[j,m,384-m]))
    want=dict(k=k,c=5*k//8,full=lists,compact=r)
    assert want==d.totals(k)
    return want


def counts(k):
    def row(s,tag):
        if tag.startswith('hide') or tag[:-1] in CELLS:
            parts=[k//2,k//8]
        elif tag[-2]=='V':parts=[7*k//8,k//8]
        else:parts=[k//2,k//2]
        return parts[::-1] if s else parts
    q=schedule(k)
    return [[row(s,x['name']) for x in group] for s,group in enumerate(q['full'])]+[
        [row(x['d'],x['name']) for x in q['compact']]]


def verify_meta(meta,plans,k,model):
    depth=DEPTH[model]
    mul=BYTES[model]
    c=k*5//8
    assert meta['exchange']==60*depth and meta['immutable']==8*depth
    assert meta['checks']==3*depth and meta['common']==2*depth
    assert meta['physical_kv']==2*(c+18)*mul and meta['compact_kv']==10*(c+18)*mul
    for expected,plan in zip(meta['orientations'],plans,strict=True):
        assert expected['layout']==d.digest(plan)
        assert expected['kv']==8*(k+18)*mul
        features=expected['features']
        assert features['counts']==[0,0]+[3*k//8]*4+[0,0]
        assert all(len(features[t])==64 for t in ('pos','changed_sha'))
        z=expected['gather']
        assert z['checked']==4*depth+2 and (z['columns'],z['before'])==columns(plan)
        assert len(z['changed'])==len(z['before_physical'])==depth*2
        assert z['changed'][:2]==[[0,0],[0,0]]
        assert all(0<=a<=c and 0<=b<=18 for a,b in z['changed'])
        assert len(z['first'])==2 and all(len(p)==2 and min(p)>.99 and max(p)<1.001 for p in z['first'])
        assert all(isinstance(t,int) and t>=0 for t in z['before_physical'])


def result(obj,expected,k,full_len,spec):
    depth=DEPTH[spec['model']]
    seq=full_len-768+k
    assert len(obj['answers'])==len(expected)
    for a in obj['answers']:verify_token(a,spec['eos'])
    steps=max(a['generated'] for a in obj['answers'])
    assert obj['check']==dict(layers=depth,cut=k+18,seq=seq,verified=depth*2,steps=steps,
                              hooks=steps*depth,active=expected)


def compare(x,y,label):
    a,b=(score('cord',z['pred'],label) for z in (x,y))
    out={k:int(x[k]!=y[k]) for k in ('pred','generated','capped','margin')}
    if 'tokens' in x and 'tokens' in y:
        out.update({k:int(x[k]!=y[k]) for k in ('tokens','gaps')})
    out.update(amount=int(a['correct']!=b['correct']),literal=int(a['strict']!=b['strict']))
    return out


def numerical(x,y,which,label,stats):
    columns=[x[k] for k in ('cos','top','max_abs')]
    for a,b,c,t,f in zip(x['output']['answers'],y['answers'],*columns,strict=True):
        assert isfinite(c) and -1.001<c<1.001 and type(t) is bool and isfinite(f) and f>=0
        assert t==(a['tokens'][0]==b['tokens'][0])
        if which=='math':assert c>.99
        stats.setdefault(which,[]).append(dict(cos=c,top=t,max_abs=f,**compare(a,b,label)))


def controls(t,data,log,spec,label,seq,singletons,stats):
    depth=DEPTH[spec['model']]
    assert t['prefix_reverse']==8*depth and t['reassembly']==8*depth
    k=t['k']
    assert data['k']==k and len(t['controls'])==3
    rows=data['answers'][0]
    active=counts(k)
    lengths=[k,k,5*k//8]
    for j,group in enumerate(t['controls']):
        reverse=group['reverse']
        rev=dict(phase='reversal',batch=j,output=reverse)
        assert next(log)==rev
        result(reverse,active[j][::-1],lengths[j],seq,spec)
        assert rows[j]['answers'][::-1]==reverse['answers']
        assert len(group['single'])==(len(active[j]) if singletons else 0)
        for i,x in enumerate(group['single']):
            assert next(log)==dict(phase='individual',batch=j,i=i,result=x)
            result(x['output'],[active[j][i]],lengths[j],seq,spec)
            numerical(x,dict(answers=[rows[j]['answers'][i]]),'single',label,stats)
    for j,z in enumerate(t['native']):
        native=([active[j][p] for p in (0,4,8,12,16,18,20,22)] if j<2 else
                [active[2][0],active[2][10]])
        result(z['split'],native,lengths[j],seq,spec)
        for name in ('math','default'):
            x=z[name]
            assert next(log)==dict(phase='direct',backend=name,result=x,split=z['split'])
            assert x['output']['check']==dict(width=len(native),length=seq-768+lengths[j])
            for a in x['output']['answers']:verify_token(a,spec['eos'])
            numerical(x,z['split'],name,label,stats)
    assert len(t['native'])==3
