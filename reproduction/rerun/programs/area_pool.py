"""Pool sufficient statistics across all 372 images. No per-image identifiers or annotation records."""
import json,os,math
from collections import Counter
from grid_overlap import roots,inventory,locations
from area_math import intersections
from suffix_design import rankings,prefix


def table(cohort):
    assert len(cohort)==186
    scores,sources=roots(cohort)
    loc=locations(cohort)
    area=[];layout=[];all_masks=[]
    for uid,rec in loc.items():
        cell,_=intersections(rec)
        values=[v/sum(cell) for v in cell]
        assert len(values)==384 and abs(sum(values)-1)<1.e-12
        area.append(values)
        layout.append(tuple(rec['rect']))
        all_masks.append({r:rankings(scores['S'+r][uid]) for r in '37'})
    assert len(area)==372
    sizes=Counter(layout)
    group=[j for j,s in enumerate(layout) if sizes[s]>=2]
    out=dict(images=len(area),grid=[24,16],prefix=list(prefix()),inputs=sources,
             area=[math.fsum(a) for a in zip(*area,strict=True)],within=len(group),
             sizes={str(k):v for k,v in Counter(sizes.values()).items()},summaries={})
    for k in (192,336):
        info={}
        for label,reader,rule in [('G','3','G'),('J','3','J'),('A3','3','A'),('A7','7','A')]:
            sets=[set(q[reader][rule][:k]) for q in all_masks]
            assert all(len(x)==k and set(prefix())<=x for x in sets)
            if label in ('G','J'):assert all(v==sets[0] for v in sets)
            counts=[sum(j in m for m in sets) for j in range(384)]
            joint=[math.fsum(w[j] for w,m in zip(area,sets,strict=True) if j in m) for j in range(384)]
            own=[];other=[]
            for i in group:
                # Loop over annotated support sites first. Preserve only two totals across all eligible frames.
                nz=[j for j,v in enumerate(area[i]) if v>0]
                current=math.fsum(area[i][j] for j in nz if j in sets[i])
                donors=[u for u in group if layout[i]==layout[u] and i!=u]
                assert len(donors)==sizes[layout[i]]-1>0
                transferred=math.fsum(area[i][j]*sum(j in sets[u] for u in donors) for j in nz)/len(donors)
                own.append(current);other.append(transferred)
            info[label]=dict(selected=counts,joint=joint,within=[math.fsum(own),math.fsum(other)])
        out['summaries'][str(k)]=info
    return out


if __name__=='__main__':
    assert __debug__ and os.environ.get('HF_HUB_OFFLINE')=='1'
    q=table(inventory('.','cord','train')[0])
    print(json.dumps(q,sort_keys=True,separators=(',',':'),allow_nan=False))
