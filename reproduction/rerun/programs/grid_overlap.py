"""Descriptive annotation overlap after the rank rules have been fixed. Only prints aggregates."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json,math,os
import PIL,pyarrow
from grid_design import SIZES,TAGS,traversal
from polar_design3 import inventory
from receipt_locations import locations
from region_design import locate,priority


def sha(path):return sha256(path.read_bytes()).hexdigest()


def roots(cohort):
    ranks={}
    sources={}
    for label in ('S3','S7'):
        root=Path('rktrain'+label[-1])
        h=sha256()
        h.update(bytes.fromhex(sha(root/'spec.json')))
        table={}
        for i,(uid,rows) in enumerate(cohort):
            p=root/f'{i:04d}.json'
            h.update(bytes.fromhex(sha(p)))
            data=json.loads(p.read_bytes())
            assert data['key']==uid and [t['uid'] for t in rows]==data['uids']
            for j,(ident,w) in enumerate(zip(data['uids'],data['weights'],strict=True)):
                assert ident not in table
                rank=priority(w)
                table[ident]=rank
                for f,g in enumerate(data['galleries']):
                    v=j^f
                    observed=[{x%384 for x in m if x//384==v} for z in g['levels'] for m in z['ids']]
                    for n in SIZES:
                        r=set(rank[:n])
                        assert r in observed and all(t==r for t in observed if len(t)==n)
        ranks[label]=table
        sources[label]=h.hexdigest()
    return ranks,sources


def independently(rect):
    w,h=rect['size']
    x0,y0,x1,y1=rect['rect']
    values=[0.]*384
    for quad in rect['boxes']:
        ix,iy=zip(*quad)
        a,b=[x0+min(1.,max(0.,v/w))*(x1-x0) for v in (min(ix),max(ix))]
        c,d=[y0+min(1.,max(0.,v/h))*(y1-y0) for v in (min(iy),max(iy))]
        for j in range(384):
            y,x=divmod(j,16)
            dx=max(0.,min(b,28*(x+1))-max(a,x*28))
            dy=max(0.,min(d,28*(y+1))-max(c,y*28))
            values[j]+=dx*dy/784
    return values


def summarize(cohort):
    ranks,sources=roots(cohort)
    all_boxes=locations(cohort)
    assert len(all_boxes)==372 and all(set(r)==set(all_boxes) for r in ranks.values())
    values={};c=Counter()
    for uid,row in all_boxes.items():
        w,h=row['size']
        c['missing_box']+=int(not row['boxes'])
        c['missing_value']+=int(not row['value_words'])
        c['fallback_to_line']+=int(not row['value_words'] and bool(row['boxes']))
        c['clipped']+=int(any(not (0<=x<=w and 0<=y<=h) for b in row['boxes'] for x,y in b))
        c['multiple_lines']+=int(row['lines']>1)
        area=locate(row)['area']
        assert all(abs(u-v)<1e-9 for u,v in zip(area,independently(row),strict=True))
        if sum(area)>0:
            values[uid]=[v/sum(area) for v in area]
    c['zero_area']=len(all_boxes)-len(values)
    assert values
    result={}
    labels=TAGS+tuple(ranks)
    for name in labels:
        orders=ranks[name] if name in ranks else {u:traversal(name) for u in all_boxes}
        stats={}
        for n in SIZES:
            per=[]
            upper=left=0
            for u in all_boxes:
                ids=orders[u][:n]
                upper+=sum(j<192 for j in ids)
                left+=sum(j%16<8 for j in ids)
                if u in values:
                    f=math.fsum(values[u][j] for j in ids)
                    assert 0<=f<=1.+1.e-10
                    per.append(f)
            den=372*n
            stats[str(n)]=dict(upper=upper,left=left,count=den,expected=n/384,
                               any=sum(x>0 for x in per),all=sum(x>=1-1.e-10 for x in per),
                               mean=math.fsum(per)/len(per))
        result[name]=stats
    return dict(images=372,usable=len(values),diagnostics=dict(c),summaries=result,inputs=sources,
                libraries=dict(pillow=PIL.__version__,pyarrow=pyarrow.__version__))


def main():
    assert __debug__ and os.environ.get('HF_HUB_OFFLINE')=='1'
    cohort=inventory('.','cord','train')[0]
    assert len(cohort)==186
    print(json.dumps(summarize(cohort),separators=(',',':'),allow_nan=False,sort_keys=True))


if __name__=='__main__':main()
