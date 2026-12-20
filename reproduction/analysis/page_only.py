"""Inference on fixed page assignments versus the current and another question.

One readout is a physical pair of complete answer grades or agreement with a
page annotation. All competitors differ only by a direction within that pair.
"""
from pathlib import Path
import argparse,json
import numpy as np
from . import page_only_inputs as fixed, same_pages as p, matched_questions as original
from .orientation import bracket,near,linear

SEED=261276
READERS=('page',*p.a.MODELS)
MENUS=tuple(fixed.BANDS)
CELLS=tuple((m,t) for t in MENUS for m in READERS)
TAGS=[m+'.'+t for m,t in CELLS]
INDICES=[0 if m=='page' else p.MENUS.index(m+'.'+t) for m,t in CELLS]
RULES=fixed.RULES
SIGNS=('forward','reverse')
TERMS=('current','borrowed','half')
VARY=('current','other','coin','shared')
DIRECTIONS=tuple(k+'.'+s for k in RULES for s in SIGNS)
LEVELS=(*VARY,*DIRECTIONS)
COLUMNS=['T','R']+[k+'.'+t for k in RULES for t in ('D',*(s+'.'+h for s in SIGNS for h in TERMS))]
LABELS=[tag+'.'+c for tag in TAGS for c in COLUMNS]
assert len(CELLS)==8 and len(COLUMNS)==30 and len(set(LABELS))==240
assert p.a.COLUMNS[:7]==['ordinary','balanced','paid','ratio0','ratio1','one0','one1']
assert p.a.ROUTES==('small','large')


def choices(decision):
    matrix=np.array([[decision[t][key]['first'] for key in RULES] for _,t in CELLS],int)
    assert matrix.shape==(8,4) and np.isin(matrix,(0,1)).all()
    return matrix


def gallery(x,y,h,a):
    """Each column of a contains exactly one decision per cell, fixed in this gallery."""
    n=len(h)
    assert x.shape==y.shape==(n,len(CELLS),3) and h.shape==(n,)
    assert a.shape==(len(CELLS),len(RULES))
    assert n and np.isin(a,(0,1)).all() and np.isin(h,(0,1)).all()
    assert 0<=min(x.min(),y.min()) and max(x.max(),y.max())<=1
    delta=bracket(x+linear(-1,y))
    z=delta[:,:,0]
    u,v=x[:,:,0].mean(0),y[:,:,0].mean(0)
    best,coin=np.maximum(u,v),(u+v)/2
    now=np.where(h[:,None],x[:,:,0],y[:,:,0]).mean(0)
    levels={'current':now,'other':np.zeros_like(now),'coin':coin,'shared':best}
    for j,key in enumerate(RULES):
        for mode,bit in zip(SIGNS,(a[:,j],1-a[:,j]),strict=True):
            value=np.where(bit,u,v)
            assert np.all(value<=best+1e-13)
            near(np.abs(value-coin),.5*np.abs(u-v))
            levels[key+'.'+mode]=value
    assert tuple(levels)==LEVELS
    # A singleton has defined scores for all policies except borrowing.
    # Its unused internal slot never enters a mean for the borrowed policy.
    if n==1:return np.stack(list(levels.values()),axis=1),None,None
    b=original.exchange(h)
    assert np.all((b>=0)&(b<=1))
    near(b,[(int(h.sum())-int(e))/(n-1) for e in h])
    levels['other']=(y[:,:,0]+b[:,None]*z).mean(0)
    h0=h[:,None]
    b0=b[:,None]
    params={'T':h0-.5,'R':b0-.5}
    q=linear(h0-b0,delta).mean(0)
    near(q[:,0],now-levels['other'])
    expected=[now-coin,levels['other']-coin]
    for j,key in enumerate(RULES):
        t=a[:,j]
        params[key+'.D']=t-.5
        expected.append(levels[key+'.forward']-coin)
        for s,bit in zip(SIGNS,(t,1-t),strict=True):
            root=key+'.'+s
            static=levels[root]
            params[root+'.current']=h0-bit
            params[root+'.borrowed']=b0-bit
            params[root+'.half']=2*bit-h0-.5
            expected.extend((now-static,levels['other']-static,2*(static-coin)-(now-coin)))
            # A within-gallery check. The shared direction t is independent of h.
            near(levels['other']-static,(h.mean()-bit)*z.mean(0)-q[:,0]/n)
    assert list(params)==COLUMNS
    coefs=np.stack([np.broadcast_to(t,z.shape) for t in params.values()],axis=2)
    # An occurrence is freed only once, even in twice the static gain minus T.
    terms=linear(coefs,delta[:,:,None,:])
    assert not np.any(terms[coefs==0])
    vector=bracket(terms.mean(0))
    near(vector[:,:,0],np.stack(expected,axis=1))
    return np.stack(list(levels.values()),axis=1),vector,q


def aggregate(data,bits,field,literal):
    rows=data['rows']
    bank=p.table(rows,field,literal)
    matrix=np.zeros((p.G,len(CELLS),len(COLUMNS),3))
    weights=np.zeros((p.G,2))
    levels=np.zeros((2,p.G,len(CELLS),len(LEVELS)))
    baseline=np.zeros((2,p.G,3,2))
    check=np.zeros((p.G,len(CELLS),3))
    n=[0,0]
    seen=set()
    active=set()
    for g,j,w,items in p.groups(rows,True):
        assert j not in seen
        seen.add(j)
        x,y,_,h,_,_,base=p.design(rows,items,bank)
        fixed_bits=choices(bits[j])
        vals,effects,q=gallery(x[:,INDICES],y[:,INDICES],h[:,1],fixed_bits)
        assert np.all((vals>=-1e-13)&(vals<=1+1e-13))
        for k in range(1+int(len(items)>1)):
            baseline[k,g]+=w*base[:,:,[0,2]].mean(0)
            levels[k,g]+=w*vals
            weights[g,k]+=w
            n[k]+=len(items)
        if len(items)>1:
            active.add(j)
            matrix[g]+=w*effects
            check[g]+=w*q
        else:assert effects is None and q is None
    near(weights[:,0],1.)
    den=weights[:,1]
    assert n==[831,813] and len(active)==166 and len(seen)==184 and (den>0).sum()==160
    assert np.all(den>=0) and den.max()<=1+1e-12
    for arr in (levels,baseline):
        remainder=arr[0]-arr[1]
        assert remainder.min()>=-1e-13
        assert np.all(remainder<=(1-den)[:,None,None]+1e-13)
    near(levels[0,:,:,1],levels[1,:,:,1])
    return matrix.reshape(p.G,-1,3),den,levels,baseline,check.sum(0)/den.sum()


def inference(matrix,den):
    assert matrix.shape==(p.G,len(LABELS),3)
    bracket(matrix)
    samples=np.random.default_rng(SEED).integers(p.G,size=(10000,p.G))
    freq=np.stack([np.bincount(d,minlength=p.G) for d in samples])
    assert np.all(freq.sum(1)==p.G)
    total=freq@den
    assert total.min()>0
    point=bracket(matrix.sum(0)/den.sum())
    draws=(freq@matrix[:,:,0])/total[:,None]
    # Repeated page comparisons have different names, but they must agree draw for draw.
    for c in COLUMNS:
        if c.startswith('saliency.'):continue
        i,j=[LABELS.index('page.'+menu+'.'+c) for menu in MENUS]
        near(matrix[:,i],matrix[:,j])
        near(draws[:,i],draws[:,j])
    seen={}
    duplicate=0
    for i,col in enumerate(matrix[:,:,0].T):
        old=seen.setdefault(tuple(col),i)
        if i!=old:
            near(draws[:,i],draws[:,old])
            duplicate+=1
    out=p.panels.intervals(point[:,0],draws,LABELS)
    for name,(v,lo,hi) in zip(LABELS,point,strict=True):
        val=out['scores'][name]
        val.update(adverse=float(lo),favorable=float(hi))
    out.update(seed=SEED,planned=len(LABELS),identical_columns=duplicate,
               varied=sum('sim_lo' in q for q in out['scores'].values()),
               eligible_weight=float(den.mean()),mass_range=[float(total.min()/p.G),float(total.max()/p.G)])
    return out


def sign_test(val):
    if 'sim_lo' not in val:return 'constant'
    if val['sim_lo']>0:return 'positive'
    if val['sim_hi']<0:return 'negative'
    return 'unresolved'


def decision(score):
    assert list(score)==COLUMNS
    t=sign_test(score['T'])
    r=sign_test(score['R'])
    info={}
    for d in DIRECTIONS:
        c={k:sign_test(score[d+'.'+k]) for k in TERMS}
        c['majority']=t=='positive' and c['half']=='positive'
        c['minority']=t=='positive' and c['half']=='negative'
        info[d]=c
    return dict(T=t,R=r,directions=info,
                current_above_all=all(q['current']=='positive' for q in info.values()),
                borrowed_above_all=all(q['borrowed']=='positive' for q in info.values()),
                borrowed_gain_above_all=r=='positive' and all(q['borrowed']=='positive' for q in info.values()),
                below_half_both={k:all(info[k+'.'+s]['minority'] for s in SIGNS) for k in RULES})


def display(levels,baseline,den,matched):
    k=int(matched)
    mass=den.sum() if k else p.G
    v=levels[k].sum(0)/mass
    u=baseline[k].sum(0)/mass
    out={}
    for tag,(m,t),lev in zip(TAGS,CELLS,v,strict=True):
        score=dict(zip(LEVELS,lev.tolist(),strict=True))
        if not matched:score.pop('other')
        assert max(score[z] for z in DIRECTIONS)<=score['shared']+1e-12
        for r in RULES:
            near(score[r+'.forward']+score[r+'.reverse'],2*score['coin'])
        if m!='page':
            refs=dict(zip(('equal384','equal768'),u[p.a.MODELS.index(m)].tolist(),strict=True))
            diff={k:{a:v0-y for a,y in refs.items()} for k,v0 in score.items()}
            out[tag]=dict(levels=score,balanced=refs,minus_balanced=diff)
        else:out[tag]=dict(levels=score)
    return out


def compare(val,prior):
    for k in ('est','adverse','favorable'):near(val[k],prior[k])


def calculate(data,bits,field,literal,prior=None,full=None):
    matrix,den,levels,base,q=aggregate(data,bits,field,literal)
    table=inference(matrix,den)
    table['full']=display(levels,base,den,False)
    table['eligible']=display(levels,base,den,True)
    table['decisions']={}
    for i,(tag,(m,t)) in enumerate(zip(TAGS,CELLS,strict=True)):
        cols={c:table['scores'][tag+'.'+c] for c in COLUMNS}
        lev=table['eligible'][tag]['levels']
        near(cols['T']['est'],lev['current']-lev['coin'])
        near(cols['R']['est'],lev['other']-lev['coin'])
        near(cols['T']['est']-cols['R']['est'],q[i,0])
        check=dict(zip(('est','adverse','favorable'),map(float,q[i]),strict=True))
        for d in DIRECTIONS:
            near(cols[d+'.current']['est'],lev['current']-lev[d])
            near(cols[d+'.borrowed']['est'],lev['other']-lev[d])
            near(cols[d+'.half']['est'],2*(lev[d]-lev['coin'])-cols['T']['est'])
        if m!='page' and prior is not None:
            root=tag+'.large.'
            for new,old in [('T','current_coin'),('R','other_coin')]:
                compare(cols[new],prior['scores'][root+old])
            compare(check,prior['scores'][root+'current_other'])
            for name,value in prior['levels'][tag+'.large'].items():near(lev[name],value)
        if full is not None:
            root=('page' if m=='page' else tag)+'.large'
            prev=full['menus'][root]
            now=table['full'][tag]['levels']
            for a,b in [('predicted','current'),('first','position.forward'),
                        ('second','position.reverse'),('coin','coin'),('shared','shared')]:
                near(prev['levels'][a],now[b])
            near(prev['eligible']['predicted'],lev['current'])
            near(prev['eligible']['other'],lev['other'])
            compare(check,full['analysis']['scores'][root+'.other'])
            if m!='page':
                u=table['full'][tag]['balanced']
                near(u['equal384'],full['controls'][m]['ordinary'])
                near(u['equal768'],full['controls'][m]['paid'])
        table['decisions'][tag]=decision(cols)
    return table


def statistics(bits):
    out={}
    for menu in MENUS:
        results={}
        for k in RULES:
            v=[d[menu][k] for d in bits]
            a=sum(q['first'] for q in v)
            results[k]=dict(first=a,second=len(v)-a)
            if k!='position':
                gap=[abs(t['gap']) for t in v]
                nz=[x for x in gap if x]
                results[k].update(ties=sum(q['tie'] for q in v),minimum_abs=min(gap),
                                  minimum_nonzero=min(nz) if nz else None)
        out[menu]=results
    out['changed']=sum(v['ratio']['saliency']['first']!=v['one']['saliency']['first'] for v in bits)
    return out


def report(root=p.a.DATA,matched=None,full=None):
    data,bits=fixed.read(root)
    out=dict(inputs=dict(galleries=184,eligible_galleries=166,units=831,eligible=813,
                         singletons=18,components=173,eligible_components=160),
             directions=statistics(bits),panels={})
    for method in ('default','literal'):
        for field in ('score','exact'):
            key=method+'.'+field
            literal=method=='literal'
            parent=p.evaluate(data,field,literal) if full is None else full['panels'][key+'.distinct']
            subset=original.calculate(data,field,literal,parent) if matched is None else matched[key]
            out['panels'][key]=calculate(data,bits,field,literal,subset,parent)
    return out


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=p.a.DATA)
    print(json.dumps(report(parser.parse_args().data),allow_nan=False,indent=2))
