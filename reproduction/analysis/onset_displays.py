"""Compare success in both display orders with a separate switch in each order."""
from collections import Counter
from functools import lru_cache
from itertools import product
import json

from rerun import onset_history as base

# Within one display six independent bits suffice, in the order B,O,P-M,P-C,Q-M,Q-C.
# Use -1 for a free bit. The same grades of B and O apply at both onsets.
FIELDS = ("prefix","question","difference","twice","reverse_twice","and_switch","and_reverse")


def values(x,y):
    if x[:2]!=(0,1) or y[:2]!=(0,1):
        return (0,)*len(FIELDS)
    m,c,n,d = (a*b for a,b in zip(x[2:],y[2:],strict=True))
    p,q = m-c,n-d
    return p,q,q-p,int(x[2:]==y[2:]==(0,1,1,0)),int(x[2:]==y[2:]==(1,0,0,1)),int((p,q)==(-1,1)),int((p,q)==(1,-1))


@lru_cache(None)
def options(x):
    return list(product(*[(0,1) if v<0 else (v,) for v in x]))


@lru_cache(None)
def limits(x,y):
    possible={values(a,b) for a in options(x) for b in options(y)}
    return tuple((min(k),max(k)) for k in zip(*possible,strict=True))


def one(xs,mark):
    p,q=xs
    a,b=mark
    assert p[::3]==q[::3] and a[::3]==b[::3]
    raw=(p[0],p[3],*p[1:3],*q[1:3])
    flags=(a[0],a[3],*a[1:3],*b[1:3])
    return raw,tuple(-1 if flag else z for flag,z in zip(flags,raw,strict=True))


def summary(rows,grades,flags):
    examples=[one(x,f) for x,f in zip(grades,flags,strict=True)]
    questions=len(rows)//2
    slots={str(k):dict(all=0,gains=0,p=0,q=0,forward=0,reverse=0) for k in (0,1)}
    for row,(x,_) in zip(rows,examples,strict=True):
        t=slots[str(row["slot"])]
        t["all"]+=1
        if x[:2]==(0,1):
            t["gains"]+=1
            t["p"]+=x[2]-x[3]
            t["q"]+=x[4]-x[5]
            t["forward"]+=int(x[2:]==(0,1,1,0))
            t["reverse"]+=int(x[2:]==(1,0,0,1))
    two=single=consistent=flagged=0
    groups=set()
    sign=[0]*len(FIELDS)
    lo=[0]*len(FIELDS)
    hi=[0]*len(FIELDS)
    pm=pc=qm=qc=forwards=backwards=0
    for g,j in product(range(questions//4),range(4)):
        i=8*g+j
        a,b=rows[i],rows[i+4]
        assert a["group"]==b["group"]==g and a["iteration"]==b["iteration"]==j
        assert (a["display"],b["display"])==(0,1) and a["annotated"]!=b["annotated"]
        (x,z),(y,w)=examples[i],examples[i+4]
        obs=values(x,y)
        flagged+=int(-1 in z or -1 in w)
        for h,(l,r) in enumerate(limits(z,w)):
            assert l<=obs[h]<=r
            lo[h]+=l
            hi[h]+=r
            sign[h]+=obs[h]
        a0,b0=x[:2]==(0,1),y[:2]==(0,1)
        single+=int(a0!=b0)
        if a0 and b0:
            two+=1
            groups.add(g)
            consistent+=int(a["slot"]!=b["slot"])
            pm+=x[2]*y[2]
            pc+=x[3]*y[3]
            qm+=x[4]*y[4]
            qc+=x[5]*y[5]
            forwards+=sum(r[2:]==(0,1,1,0) for r in (x,y))
            backwards+=sum(r[2:]==(1,0,0,1) for r in (x,y))
    assert 2*two+single==sum(v["gains"] for v in slots.values())
    assert sign[:3]==[pm-pc,qm-qc,qm-qc-pm+pc]
    assert 2*sign[3]<=forwards and 2*sign[4]<=backwards
    assert sign[3]<=sign[5] and sign[4]<=sign[6]
    return dict(questions=questions,one=single,both=two,pairs=len(groups),consistent=consistent,
                flagged=flagged,slot=slots,PM=pm,PC=pc,QM=qm,QC=qc,forward_displays=forwards,
                reverse_displays=backwards,counts=dict(zip(FIELDS,sign,strict=True)),
                limits={k:[l,h] for k,l,h in zip(FIELDS,lo,hi,strict=True)})


def analyze():
    supplement=base.read(base.DATA/base.SUPPLEMENT)
    out={}
    for key in base.REFERENCE:
        grid=base.read(base.DATA/"grids"/(key+".json.gz"))
        grades,cap,tie=base.joined(key,grid,supplement[key])
        out[key]={label:summary(grid["examples"],vals.tolist(),(cap|tie).tolist())
                  for label,vals in grades.items()}
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    print(json.dumps(analyze(),sort_keys=True))
