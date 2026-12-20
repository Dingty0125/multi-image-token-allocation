"""Localized feature and placement controls. All inputs are numeric and independent of transcriptions."""
import math
from itertools import product
WIDTHS=(36,144)
MODES=('S','EE','PP','EP','PE')
PHYSICAL=('S','EE','PP')
TRANSFER=('EP','PE')
WEIGHTS=(144,252)
FAMILY=('f36.EE-PP','f36.EE-S','f36.v','f36.p','f36.v-p','f144.EE-PP','f144.v',
        'v_width','width_change','g36.v','v_prior','at_EE')
def mate(i):return (i+192)%384

def locate(r):
    w,h=r['size']
    a,b,c,d=r['rect']
    assert 0<=a<c<=448 and 0<=b<d<=672
    assert (a,c)==(0,448) or (b,d)==(0,672)
    boxes=[]
    for quad in r['boxes']:
        assert len(quad)==4
        X=[(a+(c-a)*min(w,max(0,v[0]))/w)/28 for v in quad]
        Y=[(b+(d-b)*min(h,max(0,v[1]))/h)/28 for v in quad]
        if max(X)>min(X) and max(Y)>min(Y):boxes.append((min(X),min(Y),max(X),max(Y)))
    if not boxes:return dict(E=[],P=[],area=[0.]*384)
    areas=[];dist=[]
    for i in range(384):
        y,x=divmod(i,16)
        areas.append(sum(max(0.,min(x+1,R)-max(x,L))*max(0.,min(y+1,D)-max(y,U)) for L,U,R,D in boxes))
        dist.append(min(max(0.,L-x-.5,x+.5-R)**2+max(0.,U-y-.5,y+.5-D)**2 for L,U,R,D in boxes))
    assert math.isclose(sum(areas),sum((R-L)*(D-U) for L,U,R,D in boxes),rel_tol=1.e-7)
    select=[]
    for i in sorted(range(384),key=lambda k:(-areas[k],dist[k],k)):
        if mate(i) not in select:select.append(i)
        if len(select)==18:break
    placebo=list(map(mate,select))
    assert len(set(select+placebo))==36
    return dict(E=select,P=placebo,area=areas)

def priority(weights):
    assert len(weights)==384 and all(math.isfinite(x) for x in weights)
    return sorted(range(384),key=lambda i:(-weights[i],i))

def group(definition,rank,n,at):
    assert n in WIDTHS and at in ('E','P','S')
    if at=='S' or not definition['E']:return sorted(rank[:n])
    outside=set(definition['E']+definition['P'])
    keep=[i for i in rank if i not in outside][:n-18]
    return sorted(keep+definition[at])

def entry(stats,ranks,j,n,modal):
    right=group(stats[j],ranks[j],n,modal[-1])
    other=ranks[1-j][:288-n]
    ids=sorted([v+j*384 for v in right]+[v+(1-j)*384 for v in other])
    assert len(set(ids))==len(ids)==288
    return ids

def schedule(stats,weights):
    ranks=list(map(priority,weights))
    stores={name:dict(ids=[],formula=[],cases=[]) for name in ('original','swap0','swap1')}
    for side,n,mode in product((0,1),WIDTHS,MODES):
        move=mode in TRANSFER
        arm=stores['swap'+str(side) if move else 'original']
        ids=entry(stats,ranks,side,n,mode)
        if ids not in arm['ids']:arm['ids'].append(ids)
        row=arm['ids'].index(ids)
        for weight in WEIGHTS:
            a,b=(weight,288-weight)[::1-2*side]
            spec=[row,a,b]
            if spec not in arm['formula']:arm['formula'].append(spec)
            i=arm['formula'].index(spec)
            arm['cases'].append([side,n,mode,weight,i])
    assert sum(len(v['cases']) for v in stores.values())==40
    return stores

def permute(d):
    ids=list(range(384))
    for v,z in zip(d['E'],d['P'],strict=True):ids[v],ids[z]=z,v
    assert sorted(ids)==list(range(384)) and all(ids[ids[j]]==j for j in range(384))
    return ids

