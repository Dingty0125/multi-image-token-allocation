"""Coefficient accounting for frozen or updated routes over two independent image prefixes."""
from itertools import product
import numpy as np
from . import session_policy as sp,arrival_stats as ar,arrival_inputs as src
from .orientation import near
from .balanced_policy import check

WINDOW=('A-W','A-Z','A-Hb','A-Mb','Hb-Mb','A-D','A-Hc','A-Mc','A-Sc','W-Sc')
DOUBLE=('A-W','A-Z','O-Z','A-Ub','Ub-W','A-D','J','W-Z')
TERMS=dict(window=WINDOW,double=DOUBLE)
NAMES=tuple(p+'.'+k for p in TERMS for k in TERMS[p])
assert len(NAMES)==len(set(NAMES))==18


def collect(panel,g,rows,session):
    window=panel=='window'
    assert window==(session is not None)
    traces=[]
    for i,item in enumerate(rows):
        t=item['calls']
        extra=[t['first'],t['second']]
        if window:
            q=session[i]['calls']
            traces.append(extra+[[q[k]] for k in sp.NEW])
        else:traces.append(extra+[t['wide']])
    scores=np.array([[ar.boxes(h) for h in v] for v in traces])
    lengths=np.array([[h[0][2] for h in v] for v in traces])
    assert scores.shape==(len(g['questions']),2+len(sp.NEW) if window else 3,4,5)
    return scores,lengths


def isolated(routes):
    """Each row contains one target answer. Columns identify its actual page."""
    n=len(routes)
    assert n>=2 and all(j in (0,1) for j in routes)
    own=np.eye(2)[list(routes)]/n
    donor=(own.sum(0)[None]-own)/(n-1)
    pair=(own+donor)/2
    explicit=np.zeros_like(pair)
    for i in range(n):
        for j in range(n):
            if i!=j:
                explicit[i,routes[i]]+=.5/(n*(n-1))
                explicit[j,routes[i]]+=.5/(n*(n-1))
    near(explicit,pair)
    out=dict(A=own,O=donor,Ub=pair)
    if n==4:
        # Only the constructed panel uses the same/opposite source meaning.
        cases=[]
        for pairs in sp.GROUPS:
            z=np.zeros_like(own)
            for u,v in pairs:
                for j in (u,v):
                    z[u,routes[j]]+=.125
                    z[v,routes[j]]+=.125
            cases.append(z)
        h,m1,m2=cases
        m=(m1+m2)/2
        same=own[[1,0,3,2]]
        diff=(own[[2,3,0,1]]+own[[3,2,1,0]])/2
        near(h,(own+same)/2)
        near(m,(own+diff)/2)
        near(h-m,(same-diff)/2)
        near(h-m,(own-m)-(own-h))
        near(pair,(h+2*m)/3)
        out.update(Hb=h,Mb=m,Mb1=m1,Mb2=m2,S=same,X=diff)
    return out


def levels(panel,route,full,long,short=None,previous=None):
    n=len(long)
    window=panel=='window'
    k=2+len(sp.NEW) if window else 3
    def iso(x):return np.pad(x,((0,0),(0,k-2)))
    def keep(x):
        assert x.shape==(4,len(sp.LOC)) and not x[:,len(sp.NEW):].any()
        return np.pad(x[:,:len(sp.NEW)],((0,0),(2,0)))
    assert n>=2 and len(full)==len(route)==n
    raw=isolated(route)
    other=isolated(long)
    val={a:iso(raw[a]) for a in ('A','O','Ub')}
    val.update(Z=iso(np.ones((n,2))/(2*n)),D=iso(other['A']),F=iso(isolated(full)['A']))
    if window:
        assert n==4
        val.update({a:iso(raw[a]) for a in ('Hb','Mb','Mb1','Mb2','S','X')})
        val.update(LH=iso(other['Hb']),LM=iso(other['Mb']))
        for menu in sp.MENUS:
            rules,_=sp.matrix(menu,long,short,previous)
            for a in ('Hc','Mc','Sc','AH','AM'):
                key=('soft_' if menu=='ratio' else '')+a
                val[key]=keep(rules[a])
            val['W']=keep(rules['Wc'])
        for t in ('H','M'):
            fixed=val[t+'c']
            first=val['L'+t]
            near(val['A']-fixed,(val['A']-val['D'])+(val['D']-first)+(first-fixed))
            # Header/context bridge reuses exactly the same page assignment in the same row.
            near(fixed[:,[2+sp.LOC['one0'],2+sp.LOC['one1']]],first[:,:2])
        near(val['W'][:,2+sp.LOC['b768']],1/n)
    else:
        val['W']=np.zeros((n,k))
        val['W'][:,2]=1/n
    for v in val.values():
        assert v.shape==(n,k) and v.min()>=-1.e-14
        near(v.sum(1),1/n)
    return val


def contrasts(panel,values):
    net=[]
    for name in TERMS[panel]:
        if name=='J':w=2*values['O']-values['A']-values['Z']
        else:
            a,b=name.split('-')
            w=values[a]-values[b]
        net.append(w)
    return np.stack(net)


def propagate(net,scores):
    """Combine signed weights on repeated calls before changing any uncertain endpoint."""
    assert net.shape[1:]==scores.shape[:2]
    near(net.sum((1,2)),0.)
    flip=scores[:,:,:,[0,2,1,4,3]]
    return check(np.einsum('kij,ijab->kab',np.maximum(net,0),scores)+
                 np.einsum('kij,ijab->kab',np.minimum(net,0),flip))


def route_scores(g,rows,session):
    q=g['questions']
    return dict(route=[r['scores'] for r in rows],full=[r['full'] for r in rows],
                long=[r['scores']['large'] for r in q],
                short=[r['scores'] for r in session] if session else [],
                previous=[r['scores']['small'] for r in q])


def choose(raw):
    return {k:[src.chosen(x,2) for x in v] for k,v in raw.items()}


def tied(panel,raw,chosen,point,table):
    # Vary choices only on exact selector ties. A tie in one call is shared by every use.
    cells=[(k,i) for k in ('route','long','short') for i,r in enumerate(raw[k]) if r[0]==r[1]]
    if not cells:return np.stack((point,point),-1)
    out=[]
    # All nominated differences are affine in choices of individual suppliers.
    # In particular Reserve is descriptive and never enters an inferential contrast.
    for k,i in cells:
        x={name:list(v) for name,v in chosen.items()}
        x[k][i]=1
        w=contrasts(panel,levels(panel,**x))
        out.append(np.einsum('kij,ija->ka',w,table)-point)
    a=np.stack(out)
    lo=point+np.minimum(a,0).sum(0)
    hi=point+np.maximum(a,0).sum(0)
    if len(cells)<=6:
        ys=[]
        for assignment in product((0,1),repeat=len(cells)):
            x={name:list(v) for name,v in chosen.items()}
            for (k,i),v in zip(cells,assignment,strict=True):x[k][i]=v
            eq=contrasts(panel,levels(panel,**x))
            ys.append(np.einsum('kij,ija->ka',eq,table))
        near(lo,np.min(ys,0))
        near(hi,np.max(ys,0))
    return np.stack((lo,hi),-1)


def charges(g,rows,w,lengths):
    # Expected decoder positions per two-question session, including both text branches.
    s=np.mean([q['selector_text'] for q in g['questions']])
    suffix=2*np.mean([r['text']-18 for r in rows])
    prices={}
    for label in ('A','W','Hb','Mb','Ub','LH','LM','D','Hc','Mc','Sc'):
        if label not in w:continue
        headers=18 if label in ('W','Hc','Mc') else 16 if label in ('LH','LM') else 36 if label=='Sc' else 32
        probe={'A':2*(s-32),'W':0,'Hb':s-32,'Mb':s-32,'Ub':s-32,'LH':s,'LM':s,
               'D':2*s,'Hc':s,'Mc':s,'Sc':78+2*(s-78)}[label]
        decode=2*float(np.sum(w[label]*lengths))-2
        assert decode>=-1.e-10
        prices[label]=dict(visual=1536 if label=='D' else 768,header=headers,reader=suffix,scorer=probe,
                           incremental=decode,text=headers+suffix+probe+decode)
    return prices


def view(panel,g,rows,session):
    table,lengths=collect(panel,g,rows,session)
    raw=route_scores(g,rows,session)
    chosen=choose(raw)
    w=levels(panel,**chosen)
    grades=table[:,:,:,0]
    scores={k:np.einsum('ij,ija->a',p,grades) for k,p in w.items()}
    intervals=propagate(contrasts(panel,w),table)
    point=intervals[:,:,0]
    near(contrasts(panel,scores),point)
    options=tied(panel,raw,chosen,point,grades)
    ceiling=grades[:,:2,:].max(1).mean(0)
    assert np.all(ceiling>=scores['A']-1.e-12)
    scores.update(ceiling=ceiling)
    delta=grades[np.arange(len(rows)),chosen['route']]-grades[np.arange(len(rows)),chosen['full']]
    assert not delta[~np.array([a!=b for a,b in zip(chosen['route'],chosen['full'],strict=True)])].any()
    near(delta.mean(0),scores['A']-scores['F'])
    for name,v in [('split_vs_full',delta),('split_vs_long',grades[np.arange(len(rows)),chosen['route']]-
                                                grades[np.arange(len(rows)),chosen['long']])]:
        scores[name+'_gain']=np.maximum(v,0).mean(0)
        scores[name+'_loss']=np.minimum(v,0).mean(0)
    return intervals,options,scores,charges(g,rows,w,lengths)
