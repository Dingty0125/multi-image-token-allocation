"""Post-hoc target area with one spatial continuation or an image-specific continuation. Emits aggregates only."""
from collections import Counter
import os,json,math
import PIL,pyarrow
from grid_overlap import roots,locations,inventory,independently,locate
from suffix_design import prefix,rankings

SIZES=(192,336)


def family(a,k):
    """Conditional bounds on total area and the mean for a uniform permutation."""
    fixed=prefix()
    rest=sorted(set(range(len(a)))-set(fixed))
    m=k-len(fixed)
    assert 0<=m<=len(rest)
    v=sorted(a[j] for j in rest)
    base=math.fsum(a[j] for j in fixed)
    r=math.fsum(v)
    assert abs(base+r-1)<1.e-10 and min(v)>=0
    low=base+math.fsum(v[:m])
    high=base+math.fsum(v[len(rest)-m:])
    mu=base+m/len(rest)*r
    assert low-1.e-12<=mu<=high+1.e-12
    return dict(fixed=base,lower=low,upper=high,expected=mu)


def summarize(cohort):
    ranked,sources=roots(cohort)
    loc=locations(cohort)
    assert len(loc)==372 and all(set(r)==set(loc) for r in ranked.values())
    table=[]
    orders=[]
    c=Counter()
    for uid,row in loc.items():
        w,h=row['size']
        c['missing_box']+=int(not row['boxes'])
        c['missing_value']+=int(not row['value_words'])
        c['fallback_to_line']+=int(not row['value_words'] and bool(row['boxes']))
        c['clipped']+=int(any(not (0<=x<=w and 0<=y<=h) for b in row['boxes'] for x,y in b))
        c['multiple_lines']+=int(row['lines']>1)
        area=locate(row)['area']
        assert all(abs(v-r)<1.e-9 for v,r in zip(area,independently(row),strict=True))
        if not sum(area):continue
        table.append([a/sum(area) for a in area])
        p,q=[rankings(ranked[k][uid]) for k in ('S3','S7')]
        assert p['G']==q['G'] and p['J']==q['J']
        orders.append(dict(G=p['G'],J=p['J'],A3=p['A'],A7=q['A']))
    c['zero_area']=len(loc)-len(table)
    assert len(table)==len(orders)>0
    n=len(table)
    mean=lambda seq:math.fsum(seq)/n
    site_average=[mean(v) for v in zip(*table,strict=True)]
    result={}
    for k in SIZES:
        common=family(site_average,k)
        bounds=[family(a,k) for a in table]
        individual={name:mean(v[name] for v in bounds) for name in common}
        for tag in ('expected','fixed'):
            assert abs(individual[tag]-common[tag])<1.e-12
        assert individual['lower']<=common['lower']+1.e-12 and common['upper']<=individual['upper']+1.e-12
        stats={}
        for name in orders[0]:
            if name in ('G','J'):assert len(set(v[name] for v in orders))==1
            obs=[]
            dropped=[]
            upper=left=0
            for weights,rank,b in zip(table,orders,bounds,strict=True):
                ids=rank[name][:k]
                assert ids[:123]==prefix() and len(set(ids))==k
                v=math.fsum(weights[j] for j in ids)
                assert b['lower']-1.e-12<=v<=b['upper']+1.e-12
                obs.append(v)
                dropped.append(len(set(rank['G'][:k])-set(ids)))
                upper+=sum(i<192 for i in ids)
                left+=sum(i%16<8 for i in ids)
            if name in ('G','J'):assert common['lower']-1.e-12<=mean(obs)<=common['upper']+1.e-12
            assert max(dropped)<=min(k-123,384-k)
            stats[name]=dict(mean=mean(obs),any=sum(x>0 for x in obs),all=sum(x>=1-1.e-10 for x in obs),
                             replaced=dict(min=min(dropped),max=max(dropped),sum=sum(dropped),mean=mean(dropped)),
                             upper=upper,left=left,count=n*k)
        result[str(k)]=dict(common=common,individual=individual,observed=stats)
    return dict(images=len(loc),usable=n,diagnostics=dict(c),inputs=sources,summaries=result,
                libraries=dict(pillow=PIL.__version__,pyarrow=pyarrow.__version__))


if __name__=='__main__':
    assert __debug__ and os.environ.get('HF_HUB_OFFLINE')=='1'
    cohort=inventory('.','cord','train')[0]
    assert len(cohort)==186
    print(json.dumps(summarize(cohort),separators=(',',':'),allow_nan=False,sort_keys=True))
