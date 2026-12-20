"""Keep page choices for each recipient. Vary only the mixed partner on eligible paired galleries."""
from fractions import Fraction as F
from collections import Counter
from itertools import product
from . import location_policy as actions,location_inputs as source,mix_inputs as mix

TAGS=('S','10','E','01','11')
READERS=('3','7')
SHIFTS=(2,3)


def eligibility(views):
    assert len(views)==2
    table=[]
    for row in views:
        y=[(v['large'],v['small']) for v in row['questions']]
        assert len(y)==4 and all(v in (0,1) for r in y for v in r)
        table.append(y)
    same=all(y[0]==y[1] and y[2]==y[3] for y in table)
    equal=all(Counter((y[i],y[i^2]))==Counter((y[i],y[i^3])) for y in table for i in range(4))
    assert same==equal
    return same


def intersections(two):
    result=[]
    for shift in SHIFTS:
        z=0
        for g in two:
            masks=[int(g['masks'][f'r{i}.b384'],16) for i in range(4)]
            assert all(v.bit_count()==384 for v in masks)
            for i in (0,1):
                left,right=masks[i],masks[i^shift]
                shared=(left&right).bit_count()
                assert (left^right).bit_count()==2*(384-shared)
                z+=shared
        result.append(z)
    assert all(0<=x<=1536 for x in result)
    return result


def compare(views,records,tag):
    assert len(views)==len(records)==2 and tag in TAGS
    counts=Counter(dict(rows=0,masks=0,strings=0,grades=0,changed_sites=0))
    terms=[];deviation=F()
    for j,(s,g) in enumerate(zip(views,records,strict=True)):
        long,short=([q[key] for q in s['questions']] for key in ('large','small'))
        for i,r in enumerate(g['records']):
            counts['rows']+=1
            dif=[]
            for h,sign in zip(SHIFTS,(1,-1),strict=True):
                donor=i^h
                arm=actions.assign(tag,i,donor,donor,long,short)
                mask=g['masks'][arm]
                call=r['calls'][arm]
                terms.append((F(sign,16),((j,i,mask),call)))
                dif.append((int(mask,16),r['strings'][arm],F(call[0])))
            a,b=dif
            x,y,z=(u!=v for u,v in zip(a,b,strict=True))
            assert z<=y<=x
            counts.update(masks=int(x),strings=int(y),grades=int(z),
                          changed_sites=(a[0]^b[0]).bit_count()//2)
            deviation+=abs(a[2]-b[2])
    assert counts['rows']==8
    score=mix.signed(terms)
    assert 16*abs(score[0])<=deviation<=counts['grades']
    return score,counts,deviation


def direction(x):
    return int(x>0)-int(x<0)


def orient(scores,priority):
    result=[F()]*5
    for v,s in zip(scores,priority,strict=True):
        assert s in (-1,0,1)
        if s==-1:v=[-v[i] for i in (0,2,1,4,3)]
        if s:
            for j,x in enumerate(v):result[j]+=x
    assert result[3]<=result[1]<=result[0]<=result[2]<=result[4]
    return result


def measurements(views,records):
    n=len(views)//2
    assert len(views)==238 and all(len(v)==2*n for v in records.values())
    active=[];similar=[]
    for j in range(n):
        part=slice(2*j,2*j+2)
        active.append(eligibility(views[part]))
        similar.append(intersections(records['3'][part]))
    eligible=sum(active)
    overall={};comparison={}
    for m,tag in product(READERS,TAGS):
        key=m+'.'+tag
        data=records[m]
        old=mix.location(views,data,tag)
        v=[];q=Counter();movement=F()
        for j in range(n):
            part=slice(2*j,2*j+2)
            effect,c,y=compare(views[part],data[part],tag)
            assert effect[0]==old['M1'][j]-old['M2'][j]
            if active[j]:
                q.update(c)
                movement+=y
                if tag in ('S','10'):
                    assert effect==[0]*5 and y==0 and c['masks']==0
            else:effect=[F()]*5
            v.append(effect)
        assert q['rows']==8*eligible
        comparison[key]=(v,q,movement)
    grades=[direction(t[0]) for t in comparison['3.11'][0]]
    overlap=[direction(x-y)*int(b) for (x,y),b in zip(similar,active,strict=True)]
    def rate(x):
        return dict(all=float(x/n),conditional=float(x/eligible) if eligible else None,total=str(x))
    for key,(v,q,movement) in comparison.items():
        best=sum((abs(t[0]) for t in v),F())
        assert 16*best<=movement
        counts={k:q[k] for k in ('rows','masks','strings','grades','changed_sites')}
        levels={k:rate(F(q[k],8)) for k in ('masks','strings','grades','changed_sites')}
        case=overall[key]=dict(maximum=rate(best),counts=counts,physical=levels,absolute=rate(movement/8),
                               cases=[str(t[0]) for t in v])
        for name,priority in [('grade',grades),('overlap',overlap)]:
            y=orient(v,priority)
            assert -best<=y[0]<=best
            if key=='3.11' and name=='grade':assert y[0]==best
            case[name]=dict(gap=rate(y[0]),first=list(map(rate,y[1:3])),any=list(map(rate,y[3:])))
    return dict(cases=n,eligible=eligible,active=active,intersections=similar,
                prioritization=dict(grade=grades,overlap=overlap),results=overall)


def collect(root=source.DATA):
    views,records,_=source.read(root)
    return measurements(views,records)


if __name__=='__main__':
    import argparse,json
    from pathlib import Path
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=source.DATA)
    opt=p.parse_args()
    print(json.dumps(collect(opt.data),indent=2,allow_nan=False))
