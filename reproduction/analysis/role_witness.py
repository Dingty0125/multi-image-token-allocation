"""Two readers agree on every logit at P and Q but disagree at V and D.

A mathematical construction, separate from fitting or evaluating real models.
Only the final coefficient differs between readers. All checks use fractions.
"""
from fractions import Fraction as F
from itertools import product
import json

from .onset_order import classifier, response


MODES="PVDQ"


def states(k,s,K,mode):
    """Causal uniform base logits, explicit self keys and per-query normalization."""
    assert 0<k<K and 0<s<K and mode in tuple(MODES)
    seq="A"+"p"*k+"BC"+"o"*(K-k)+"D?"
    final={"p":F(s,k),"o":F(K-s,K-k)}
    # The unit impulse is on the first opener. Its key weight is always one.
    w=[final.get(role,F(1)) for role in seq]
    assert sum(w)==K+5
    current=F(0)
    rows=[]
    for i,(role,weight) in enumerate(zip(seq,w,strict=True)):
        current+=weight
        active=(role=="?" or (role in "po" and mode in "PV")
                or (role in "ABCD" and mode in "PD"))
        denom=current if active else F(i+1)
        marker=1/denom
        rows.append((max(F(0),marker+int(role=="p")-1),int(role=="p"),
                     max(F(0),marker+int(role=="B")-1)))
    # Only the second layer's question state enters the readout.
    return tuple((K+5)*sum(wi*r for wi,r in zip(w,col,strict=True))/sum(w)
                 for col in zip(*rows,strict=True))


def diagonal(s):return response(s,s,"P"),F(1,2+s)


def channels(f,s,z,u,v,m,L):
    # Each input-dependent expression here is affine or a ReLU.
    t=F(s-u,v-u)
    (a,b),(c,d)=diagonal(u),diagonal(v)
    x=f-(a+t*(c-a))
    closer=(z-b+t*(b-d))/(b-d)
    def clip(y):return (max(F(0),y)-max(F(0),y-m))/m
    b_visual=clip(x-L*(1-t))-clip(-x-L*t)
    return x,closer,b_visual,closer-b_visual


def witness(K,u,v,direct=True,simple=False):
    assert all(type(a) is int for a in (K,u,v)) and 0<u<v<K
    arms=list(product((u,v),repeat=2))
    points={}
    for mode,(k,s) in product(MODES,arms):
        f=response(k,s,"P" if mode in "PV" else "Q")
        z=F(1,2+(s if mode in "PD" else k))
        if direct:assert states(k,s,K,mode)==(f,s,z)
        points[mode,k,s]=f,s,z
    gaps=[abs(f-diagonal(s)[0]) for (mode,k,s),(f,_,_) in points.items() if k!=s]
    m,L=min(gaps),max(gaps)+1
    slope,intercept=classifier(u,v)
    scale=1+max(abs(f-s*slope-intercept) for f,s,_ in points.values())
    if simple:
        assert (K,u,v)==(288,144,252)
        slope,intercept=F(1,288),F(33,8)
        m,L,scale=F(1,8),F(3),F(4)
    assert 0<m<=min(gaps)<=max(gaps)<L
    assert scale>max(abs(f-s*slope-intercept) for f,s,_ in points.values())
    output={name:{mode:[] for mode in MODES} for name in ("visual","other")}
    for (mode,k,s),p in points.items():
        x,z,b,residual=channels(*p,u,v,m,L)
        r=1 if s==v else -1
        if k==s:
            assert x==z==b==residual==0
        else:
            assert x*r<0 if mode in "PV" else x*r>0
            assert b==(0 if mode in "PV" else r)
            assert z==(0 if mode in "PD" else r)
            assert residual=={"P":0,"V":r,"D":-r,"Q":0}[mode]
        a=p[0]-slope*s-intercept
        q=a+scale*residual
        assert (a==q)==(mode in "PQ" or k==s)
        assert a!=0 and q!=0
        output["visual"][mode].append(a)
        output["other"][mode].append(q)
    answers={name:{mode:"".join(str(int(x>0)) for x in row) for mode,row in rows.items()}
             for name,rows in output.items()}
    for name,early in (("visual","PV"),("other","PD")):
        for mode in MODES:
            assert answers[name][mode]==("0011" if mode in early else "0101")
    for mode in "PQ":assert output["visual"][mode]==output["other"][mode]
    return output,answers


def analyze():
    count=0
    for v in range(2,33):
        for u in range(1,v):
            witness(v+1,u,v,direct=False)
            count+=1
    for K in range(3,10):
        for v in range(2,K):
            for u in range(1,v):witness(K,u,v)
    witness(288,144,252)
    scores,answers=witness(288,144,252,simple=True)
    margin=min(abs(z) for rows in scores.values() for row in rows.values() for z in row)
    assert margin>F(1,16)
    return dict(K=288,low=144,high=252,threshold=["1/288","33/8"],m="1/8",L=3,
                coefficients=[0,4],arm_order="BMCO",quota_pairs_checked=count,
                answers=answers,minimum_margin=float(margin),
                scores={a:{p:list(map(float,r)) for p,r in x.items()} for a,x in scores.items()})


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(),indent=2,sort_keys=True))
