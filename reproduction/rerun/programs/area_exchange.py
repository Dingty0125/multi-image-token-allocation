"""CPU-only controlled reassignment of a frozen collection. No per-receipt outputs."""
from collections import Counter
import json,math,os
import numpy as np
import PIL,pyarrow
from grid_overlap import roots,inventory,locations,independently,locate
from area_math import matched,common_rectangle,intersections
from suffix_design import rankings,prefix


def analyze(cohort):
    ranks,sources=roots(cohort)
    loc=locations(cohort)
    assert len(loc)==372 and all(set(r)==set(loc) for r in ranks.values())
    orders=[]
    extents=[]
    normalized=[]
    c=Counter()
    for uid,row in loc.items():
        w,h=row['size']
        c['missing_box']+=int(not row['boxes'])
        c['missing_value']+=int(not row['value_words'])
        c['fallback_to_line']+=int(not row['value_words'] and bool(row['boxes']))
        c['clipped']+=int(any(not (0<=x<=w and 0<=y<=h) for b in row['boxes'] for x,y in b))
        c['multiple_lines']+=int(row['lines']>1)
        numerators,denominator=intersections(row)
        old=locate(row)['area']
        independent=independently(row)
        for a,b,integer in zip(old,independent,numerators,strict=True):
            assert abs(a-integer/denominator)<1e-9 and abs(b-integer/denominator)<1e-9
            assert (a>0)==(b>0)==(integer>0)
        vec=[x/sum(numerators) for x in numerators]
        assert all(abs(x/sum(old)-y)<1e-12 for x,y in zip(old,vec,strict=True))
        normalized.append(vec)
        extents.append(tuple(row['rect']))
        p,q=[rankings(ranks[k][uid]) for k in ('S3','S7')]
        assert p['G']==q['G'] and p['J']==q['J']
        orders.append(dict(G=p['G'],J=p['J'],A3=p['A'],A7=q['A']))
    c['zero_area']=len(loc)-len(normalized)
    assert c==dict(missing_box=0,missing_value=0,fallback_to_line=0,clipped=1,multiple_lines=1,zero_area=0)
    area=np.asarray(normalized)
    assert area.shape==(372,384)
    rest=orders[0]['G'][123:]
    assert len(rest)==261 and tuple(sorted(rest))==rest
    report={}
    for k in (192,336):
        masks={}
        for key in orders[0]:
            m=np.zeros_like(area)
            for i,rank in enumerate(orders):
                assert rank[key][:123]==prefix()
                m[i,list(rank[key][:k])]=1
            assert np.all(m.sum(1)==k) and np.all(m[:,prefix()]==1)
            if key in ('G','J'):assert (m==m[:1]).all()
            masks[key]=m
        full=matched(area,masks)
        assert full['eligible']==372 and full['donor_pairs']==372*371
        restricted=matched(area,masks,extents)
        report[str(k)]=dict(all=full,within=restricted)
    for k in (192,336):
        report[str(k)]['moments']=common_rectangle(area,rest,k-123)
    return dict(images=len(loc),usable=len(normalized),diagnostics=dict(c),inputs=sources,
                libraries=dict(pillow=PIL.__version__,pyarrow=pyarrow.__version__),
                numpy=np.__version__,summaries=report)


if __name__=='__main__':
    assert __debug__ and os.environ.get('HF_HUB_OFFLINE')=='1'
    cohort=inventory('.','cord','train')[0]
    assert len(cohort)==186
    print(json.dumps(analyze(cohort),separators=(',',':'),allow_nan=False,sort_keys=True))
