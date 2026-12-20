"""Two deterministic causal attention constructions with exact rational arithmetic."""
from collections import defaultdict
from fractions import Fraction as F
import json

INTERVALS = ((F(56,5),F(61,5)),(F(13),F(30)),(F(359,10),F(37)),(F(39),F(50)))
SETTINGS = ((96,384),(96,96),(384,384))


def instance(k,s,K,T,onset):
    assert 0<k<K and 0<s<T and onset in ('Q','P')
    a,b = (F(s,k),F(T-s,K-k)) if onset=='P' else (F(1),F(1))
    # First-layer values are one only at the initial opener. Each marker has weight one.
    # The query's four delimiters and the query itself contribute five units in layer two.
    x=[F(1)/(1+a*j) for j in range(1,k+1)]
    closer1=1/(2+k*a)
    closer2=1/(4+k*a+(K-k)*b)
    visual=F(s,k)*sum(x)/(T+5)
    marker=F(s,T)+100*closer2-70*closer1
    return visual, marker


def explicit(k,s,K,T,onset):
    """Direct attention over each causal prefix, independently of the series formula."""
    tokens = "A"+"p"*k+"B"+"D"+"o"*(K-k)+"E"+"?"
    suffix={"p":F(s,k),"o":F(T-s,K-k)}
    prefix=suffix if onset=="P" else {}
    impulse=[int(t=="A") for t in tokens]
    denominator=F(0)
    first=[]
    for j,t in enumerate(tokens):
        if t == "?":
            # The question always uses the final visual multipliers, including for Q.
            denominator = sum(suffix.get(u,F(1)) for u in tokens[:j+1])
            assert denominator == T+5
        else:
            denominator+=prefix.get(t,F(1))
        x=sum(impulse[:j+1])/denominator
        first.append([max(F(0),x+int(t==role)-1) for role in 'pBE']+[int(t=='p')])
    assert all(r==[0,0,0,0] for t,r in zip(tokens,first,strict=True) if t in 'ADo?')
    weight=[suffix.get(t,F(1)) for t in tokens]
    assert sum(weight)==T+5
    y,m,n,h=[sum(w*z for w,z in zip(weight,c,strict=True))/sum(weight)
             for c in zip(*first,strict=True)]
    return y,(T+5)*(h/T+100*n-70*m)


def analyze():
    classes=defaultdict(list)
    signatures={}
    for K,T in SETTINGS:
        for onset in 'QP':
            series=[]
            markers=[]
            bins=[]
            for j,arm in enumerate("BMCO"):
                k=(K//2 if j<2 else 7*K//8)
                s=(T//2 if j%2==0 else 7*T//8)
                z,m=instance(k,s,K,T,onset)
                assert (z,m)==explicit(k,s,K,T,onset)
                bins.append(int(z*10000))
                score=int(any(left<1000*z<right for left,right in INTERVALS))
                assert all(1000*z not in ends for ends in INTERVALS)
                series.append(str(score))
                markers.append(str(int(m>F(3,5))))
                classes[z].append((K,T,arm,onset))
            assert ''.join(series)==('0011' if K==96 else '0101')
            if T==384:
                assert ''.join(markers)==('0011' if K==96 and onset=='Q' else '0101')
            signatures[f'{K}.{T}.{onset}']=dict(bins=bins,sites=''.join(series),
                                              closers=''.join(markers) if T==384 else None)
    assert len(classes)==20 and sum(map(len,classes.values()))==24
    assert len({int(10000*x) for x in classes})==20
    duplicates={tuple(v) for v in classes.values() if len(v)>1}
    assert duplicates=={((k,k,a,'Q'),(k,k,a,'P')) for k in (96,384) for a in 'BO'}
    values=sorted(classes)
    gap=min(b-a for a,b in zip(values,values[1:]))
    assert gap>F(1,5000)
    # The hinge basis has an invertible evaluation map: show that the same scalar
    # supports each of 20 independent targets before taking linear combinations.
    for i in range(len(values)):
        y=[int(j==i) for j in range(len(values))]
        slopes=[F(y[j+1]-y[j])/(values[j+1]-values[j]) for j in range(len(values)-1)]
        def relu_head(z):
            return (y[0]+slopes[0]*(z-values[0])
                    +sum((slopes[j]-slopes[j-1])*max(F(0),z-values[j]) for j in range(1,len(slopes))))
        assert list(map(relu_head,values))==y
    return dict(settings=signatures,distinct=len(classes),min_gap=float(gap),
                free_binary_patterns=2**len(classes))


if __name__=='__main__':
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(),sort_keys=True,indent=2))
