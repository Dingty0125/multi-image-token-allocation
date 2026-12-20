"""Fixed 66-column study of equal distribution, menu ceilings and execution changes."""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from . import balanced_inputs as a, balanced_policy as policy
from . import bundle_share as historical,same_pages as p,panels
from .orientation import near

SEED=261278
CELLS=historical.CELLS
LABELS=[c+'.'+k for c in CELLS for k in policy.CONTROLS]+[c+'.change' for c in CELLS]
assert len(set(LABELS))==len(LABELS)==66


def boxes(group,rows,names,field,literal):
    d=np.asarray([[rows[i]['calls'][k] for k in names] for i in group],float)
    assert d.shape==(len(group),len(names),8)
    assert np.all(d[:,:,2:]==d[:1,:,2:])
    raw=d[:,:,int(literal)]
    assert field in ('score','exact')
    grade=(raw if field=='score' else (raw==1.)).mean(0)
    x=np.repeat(grade[:,None],5,axis=1)
    # One generated string per duplicate class. A tie or a cap frees its entire mean.
    cap,first,any_tie=d[0,:,3:6].astype(bool).T
    x[cap|first,1:3]=[0.,1.]
    x[cap|any_tie,3:]=[0.,1.]
    return policy.check(x),d[0,:,2]


def prepare(rows,records,prior,groups,m,field,literal):
    n=len(groups)
    fields=a.labels(n)
    grades=[];past=[];lengths=[];bits=[];text=[];extra=[]
    for ids in groups:
        sig={(rows[i]['small'],rows[i]['large'],records[i]['reader_text'],records[i]['extra_text'])
             for i in ids}
        assert len(sig)==1
        small,large,w,e=sig.pop()
        bits.append([1-small,1-large])
        extra.append(e);text.append(w)
        y,z=boxes(ids,records,fields,field,literal)
        grades.append(y)
        lengths.append(z)
        past.append(prior[ids,a.MODELS.index(m)].mean(axis=0))
    return np.array(bits),np.stack(grades),np.stack(past),np.stack(lengths),extra,text


def split(n):
    return str(n) if n in (2,4) else 'other'


def ledger(charges,c,total,weight,n):
    for k,row in charges.items():
        for term,q in row.items():
            total['raw',c,k,term]+=q
            total['weighted',c,k,term]+=weight*q/n


def aggregate(base,table,field,literal):
    rows=base['rows']
    historical_boxes=p.table(rows,field,literal)
    matrix=np.zeros((p.G,len(LABELS),5))
    weights=np.zeros(p.G)
    keep=[defaultdict(float) for _ in (0,1)]
    size=defaultdict(lambda:defaultdict(float))
    counts=Counter()
    mass=defaultdict(float)
    budgets=defaultdict(float)
    schedules=[]
    signatures=set()
    for g,j,w,group in p.groups(rows,True):
        n=len(group)
        part=split(n)
        if n>=2:
            weights[g]+=w
            counts[part,'inputs']+=n
            counts[part,'galleries']+=1
            mass[part]+=w
        for m in a.MODELS:
            records=table[m]['rows']
            bits,y,old,lengths,extra,text=prepare(rows,records,historical_boxes,group,m,field,literal)
            assert old.shape==(n,17,3)
            control,bounds=policy.ceilings(y[:,4:])
            if n>=2:
                schedules.append(dict(group=g,gallery=j,reader=m,weight=w,inputs=n,increment=list(a.dp.spread(n)),
                                      P=control['ceilings']['whole']['P'],F=control['ceilings']['whole']['F']))
            for name,idx in [('ratio',[0,2,3,4]),('one',[0,2,5,6])]:
                c=m+'.'+name
                assert (j,c) not in signatures
                signatures.add((j,c))
                prob,levels,bands=policy.evaluate(bits,name,y,old[:,idx],control,bounds)
                prices=policy.expected_costs(prob,bits,extra,text,lengths,control)
                for k in ('P','F'):near(prices[k]['visual']/n,levels['whole_'+k+'_sites'])
                for scope in range(1+int(n>=2)):
                    for k,v in levels.items():keep[scope][c,k]+=w*v
                if n<2:continue
                ledger(prices,c,budgets,w,n)
                for term,value in bands.items():
                    label=c+'.'+term
                    matrix[g,LABELS.index(label)]+=w*value
                    size[part][label]+=w*value[0]
    assert len(schedules)==166*3 and len(signatures)==184*6
    assert weights.min()>=0 and weights.max()<=1+1.e-12 and np.count_nonzero(weights)==160
    assert sum(counts[k,'inputs'] for k in mass)==813 and sum(counts[k,'galleries'] for k in mass)==166
    den=weights.sum()
    near(den,sum(mass.values()))
    def levels(d,s):
        return {c:{k:v/s for (cell,k),v in d.items() if c==cell} for c in CELLS}
    full=levels(keep[0],p.G)
    main=levels(keep[1],den)
    strata={part:dict(galleries=counts[part,'galleries'],inputs=counts[part,'inputs'],mass=w/den,
                      conditional={k:v/w for k,v in size[part].items()}) for part,w in mass.items()}
    bill={}
    for (scope,c,key,term),v in budgets.items():
        q=bill.setdefault(scope,{}).setdefault(c,{}).setdefault(key,{})
        q[term]=float(v/den if scope=='weighted' else v)
    for c in CELLS:
        for k in ('share','spread','widen','extra','discard','two'):
            near(bill['raw'][c][k]['visual'],384*(813+166))
            near(bill['weighted'][c][k]['requests'],1.)
            near(bill['weighted'][c][k]['visual'],bill['weighted'][c]['share']['visual'])
        for k in ('P','F'):
            near(bill['weighted'][c][k]['visual'],main[c]['whole_'+k+'_sites'])
            assert bill['raw'][c][k]['visual']<=384*(813+166)
    for i,label in enumerate(LABELS):
        c,k=label.rsplit('.',1)
        expected=main[c]['share']-main[c][k] if k!='change' else main[c]['share']-main[c]['widen']-main[c]['historical_gap']
        near(expected,matrix[:,i,0].sum()/den)
        near(expected,sum(v['mass']*v['conditional'][label] for v in strata.values()))
    return policy.check(matrix),weights,dict(full=full,eligible=main,strata=strata,charges=bill,schedules=schedules)


def draws():
    s=np.random.default_rng(SEED).integers(p.G,size=(10000,p.G))
    count=np.array([np.bincount(v,minlength=p.G) for v in s])
    assert count.shape==(10000,173) and np.all(count.sum(1)==p.G)
    return count


def analyze(matrix,weights,count):
    policy.check(matrix)
    assert matrix.shape==(p.G,len(LABELS),5) and weights.shape==(p.G,)
    point=matrix.sum(0)/weights.sum()
    den=count@weights
    assert den.min()>0
    dist=(count@matrix[:,:,0])/den[:,None]
    result=panels.intervals(point[:,0],dist,LABELS)
    varied=0
    for name,(x,l,h,s,t) in zip(LABELS,point,strict=True):
        item=result['scores'][name]
        near(item['est'],x)
        direction='unresolved'
        if 'sim_lo' in item:
            varied+=1
            if item['sim_lo']>0:direction='positive'
            if item['sim_hi']<0:direction='negative'
        else:assert item['se']<=1.e-12
        item.update(adverse=float(l),favorable=float(h),adverse_any=float(s),favorable_any=float(t),direction=direction)
    result.update(seed=SEED,planned=len(LABELS),varied=varied,weight=float(weights.mean()),
                  mass_range=[float(den.min()/p.G),float(den.max()/p.G)])
    return result


def allocation(rows,cost):
    ledger=historical.charges(rows,cost)
    lookup={t['gallery']:t for t in ledger['galleries']}
    for g,j,w,items in p.groups(rows,True):
        n=len(items)
        if n<2:continue
        record=lookup[j]
        assert record['group']==g and record['inputs']==n and record['mass']==w
        seq=a.dp.spread(n)
        menu=a.dp.menu(n)
        assert set(seq)<=set(menu)
        assert sum(384+2*u for u in seq)==record['matched']
        choices={}
        for k in a.pages.ROUTES:
            first=sum(1-rows[ids[0]][k] for ids in items)
            choices[k]=dict(first=first,second=n-first,minority=min(first,n-first),
                            pair_dissent=2*first*(n-first)/(n*(n-1)))
        record.update(increments=list(seq),widths=[384+2*x for x in menu],choices=choices)
    fractions={'selector':{str(k):k/768 for k in (96,192)}}
    for m in a.MODELS:
        v=405 if m=='s' else 768
        fractions[m]={str(k):k/v for k in sorted({0,48,336,384}|{192+t for n in a.SIZES for t in a.dp.menu(n)})}
    ledger['fractions']=fractions
    return ledger


def report(root=a.DATA):
    base,models,cost=a.read(root)
    design=allocation(base['rows'],cost)
    count=draws()
    all_panels={}
    common=None
    for literal in (False,True):
        for field in ('score','exact'):
            name=('literal.' if literal else 'default.')+field
            matrix,weights,info=aggregate(base,models,field,literal)
            if common is None:common=weights.copy()
            near(weights,common)
            near(design['mass'],weights.mean())
            z=analyze(matrix,weights,count)
            all_panels[name]=dict(**z,**info)
    return dict(metadata={m:a.summary(v) for m,v in models.items()},design=design,panels=all_panels)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=a.DATA)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    result=json.dumps(report(args.data),allow_nan=False)
    if args.out:
        with args.out.open('x') as f:f.write(result+'\n')
    else:print(result)
