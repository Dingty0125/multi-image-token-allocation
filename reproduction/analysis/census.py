"""Answer all pages, then assign physical decisions. All policies reuse one measured table."""
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
import json,argparse
import numpy as np
from .document_answers import (doc,credits,perturb,select,protocol_cost,family,design,
    AUX,AUX_LABELS,PRIMARY,LEVELS,TERMS,METRICS,TAGS,EXTERNAL,PANELS)

FILE='census-answers.json.gz'
SIZES={'external':(121,475,5562,23459),'long':(398,1918,4284,19213)}


def read(root=doc.data.DATA):
    return doc.read(root),doc.data.arrivals.known.pages.link.read(root/FILE)


def coefficients(picks,m,i):
    """One score per page for the current recipient. Every other question counts once."""
    n=len(picks)
    assert 2<=n and m>=2 and 0<=i<n and all(doc.valid_key(t,m) for t in picks)
    donors=Counter(picks)
    donors[picks[i]]-=1
    rows=[]
    for page in range(m):
        c=int(page==picks[i])
        o=F(donors[page],n-1)
        z=F(1,m)
        f=int(page==0)
        s=F(donors[page]+c,n)
        assert s==(c+(n-1)*o)/n
        rows.append((c,o,z,f,s,c-z,2*o-c-z,o-z,c-o,c-f,o-f,2*o-c-f,s-f,s-z))
    assert list(map(sum,zip(*rows)))==[1]*5+[0]*9
    return np.array(rows,dtype=float)


def per_request(answers,picks,i,kind,weight,allowed,text):
    n=len(picks);m=len(answers)
    assert type(text) is int and text>21
    coef=coefficients(picks,m,i)
    x=credits(answers)
    values=x.T@coef
    assert np.allclose(values[:,0],x[picks[i]],atol=1e-13,rtol=0.)
    length,cap,first,tie,reserved,blank=np.asarray([v[0][2:] for v in answers],int).T
    first_mask=(cap+first)>0
    any_mask=(cap+tie)>0
    stability=np.stack([perturb(coef,x[:,0],f) for f in (first_mask,any_mask)])
    changes=F(n-picks.count(picks[i]),n-1)
    assert abs(float(1-changes)-coef[picks[i],1])<1e-12
    if not changes:assert np.max(abs(values[:,TERMS.index('C-O')]))<1e-12
    physical=dict(calls=m,records=sum(map(len,answers)),generated=int(length.sum()),
                  caps=int(cap.sum()),last=int(((length==32)&(cap==0)).sum()),
                  first=int(first.sum()),ties=int(tie.sum()),reserved=int(reserved.sum()),blank=int(blank.sum()),
                  first_or_cap=int(first_mask.sum()),tie_or_cap=int(any_mask.sum()),answer_text=m*text,visual=m*384)
    usage=np.column_stack([length,cap,first,tie,reserved,blank])
    return dict(value=values,weight=weight,stress=stability,changes=changes,kind=kind,text=text,
                costs=coef[:,:len(LEVELS)].T@usage,allowed=allowed,physical=physical)


def row_check(e,q):
    n=len(e['targets']);m=len(e['pixel'])
    assert n>=2 and m>=2 and set(q)=={'file','formats','answers','cells','text'}
    assert e['file']==q['file'] and len(q['answers'])==len(q['formats'])==len(q['text'])==n
    assert q['cells']==[list(range(m)) for _ in range(n)]
    assert all(type(j) is int for r in q['cells'] for j in r)
    for labels,ans in zip(e['targets'],q['answers'],strict=True):
        assert len(ans)==m and all(len(a)==len(labels) for a in ans)
    return [doc.choice(x) for x in e['scores']]


def panel(obj,table,k):
    bank=[];combined=Counter();types=Counter()
    for e,q in zip(obj[k],table[k],strict=True):
        picks=row_check(e,q)
        w=doc.weight(obj,k,e,False)
        cells=[]
        for i,(ans,kind,t) in enumerate(zip(q['answers'],q['formats'],q['text'],strict=True)):
            row=per_request(ans,picks,i,kind,w,select(k,e,kind,i,obj),t)
            cells.append(row)
            combined.update(row['physical'])
            types[kind]+=1
        combined.update(pages=len(e['pixel']),queries=len(picks),displays=1)
        bank.append(cells)
    assert types==({'MP':1918} if k=='long' else dict(Int=123,Float=92,Str=178,List=75,NoneType=7))
    assert tuple(combined[j] for j in ('displays','queries','pages','calls'))==SIZES[k]
    return bank,dict(combined,formats=dict(types))


def summary(bank,variant):
    rows=[r for block in bank for r in block if variant in r['allowed']]
    values=[r['value'] for r in rows]
    mass=sum(r['weight'] for r in rows)
    weights=[r['weight']/mass for r in rows]
    assert sum(weights)==1
    w=np.asarray(weights,float)
    pooled=np.einsum('i,ijk->jk',w,np.asarray(values))
    change=sum(a*r['changes'] for a,r in zip(weights,rows,strict=True))
    scores={}
    for metric,s in zip(METRICS,pooled,strict=True):
        p={key:float(v) for key,v in zip(TERMS,s,strict=True)}
        assert abs(p['J']-(p['O-Z']-p['C-O']))<1e-11 and abs(p['C-O']-p['C']+p['O'])<1e-11
        p['loss_given_change']=p['C-O']/float(change) if change else None
        scores[metric]=p
    stats=dict(requests=len(rows),displays=sum(any(variant in r['allowed'] for r in b) for b in bank),
               mass=str(mass),change=float(change),scores=scores)
    if variant!='main':return stats
    ranges=np.einsum('i,ijkl->jkl',w,np.asarray([r['stress'] for r in rows]))
    stats['stability']={name:{nm:[float(lo),float(hi)] for nm,lo,hi in zip(TERMS,*a,strict=True)}
                        for name,a in zip(TAGS,ranges,strict=True)}
    cost=np.einsum('i,ijk->jk',w,np.asarray([r['costs'] for r in rows]))
    stats['outputs']={key:dict(zip(('steps','caps','first','ties','reserved','blank'),map(float,y),strict=True))
                      for key,y in zip(LEVELS,cost,strict=True)}
    stats['answer_text']=float(sum(p*r['text'] for p,r in zip(weights,rows,strict=True)))
    return stats


def charges(obj,k,banks):
    """Separate exact per-answer exposure from an implementation that can stage page features once."""
    cost=protocol_cost(obj,k)
    mass=sum(r['weight'] for rows in banks for r in rows)
    full=sum(rows[0]['weight']*len(rows)*len(e['pixel']) for rows,e in zip(banks,obj[k],strict=True))/mass
    shared=sum(rows[0]['weight']*len(e['pixel']) for rows,e in zip(banks,obj[k],strict=True))/mass
    assert abs(float(full*192)-cost['current'])<1e-10 and abs(float(shared*192)-cost['share'])<1e-10
    cost.update(uniform=0,first=0,own_pages=float(full),shared_pages=float(shared),single_page=1)
    return cost


def examine(obj,table):
    doc.validate(obj)
    assert set(table)=={'physical','mode',*PANELS}
    assert table['physical']==design.digest(obj) and table['mode']=='census'
    banks={};stats={};audit={};cost={}
    for k in PANELS:
        banks[k],audit[k]=panel(obj,table,k)
        variants=('main','drop_repeated') if k=='long' else ('main',)+EXTERNAL
        stats[k]={v:summary(banks[k],v) for v in variants}
        cost[k]=charges(obj,k,banks[k])
    assert stats['external']['scalar']['requests']==393 and stats['external']['valid']['requests']==470
    assert stats['external']['omit_none']['requests']==468
    for key,count in [('calls',42672),('records',42865),('visual',16386048)]:
        assert sum(v[key] for v in audit.values())==count
    return dict(mode='census',main=family(obj,banks,stats),wider=family(obj,banks,stats,True),
                panels=stats,charge=cost,audit=audit)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=doc.data.DATA)
    opt=p.parse_args()
    print(json.dumps(examine(*read(opt.data)),indent=2,allow_nan=False))
