"""Independent reconstruction of the photo dose results and every resampling draw.

Rebuild policies from the physical rows as coefficient matrices. For the flag check,
condition only on O and Hard and optimize the other coordinates by sign.
This file imports neither the GPU program nor the main statistical code.
"""
import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
import itertools
import json
from pathlib import Path
import numpy as np

Q = 16777216
DEN = 10**12
LABELS = ["O","Hard","D","U","S4","U4","S36","U36","D*","U*"]
NAMES = ["D*-U*.all","D*-U*.E","S4-U4.all","S4-U4.E",
         "S36-U36.all","S36-U36.E","D-U4.all","D-U4.E","D-U36.all","D-U36.E",
         "majority.D*","majority.U*","majority.S4","majority.U4","majority.S36","majority.U36"]
CUTS = (("familiar",0,136,8),("single",136,293,4),("two",293,519,8),("U",519,693,4))


def distribution(tv):
    # Rows are whole policies. The first eight are deterministic.
    d,u,_,four,_,end = tv
    assert 0 <= u <= four <= end
    weights = np.zeros((10,8),dtype=np.int64)
    for i in range(8):
        weights[i,i] = Q
    target = min(end,d)
    if target == 0:
        weights[8:,0] = Q
    else:
        weights[8,2] = round(Q*Fraction(target,d))
        weights[8,0] = Q-weights[8,2]
        lower,previous = 0,0
        for j,x in [(3,u),(5,four),(7,end)]:
            if x >= target:
                # Round the lower probability. Q is even.
                weights[9,lower] = round(Q*Fraction(x-target,x-previous))
                weights[9,j] = Q-weights[9,lower]
                break
            lower,previous = j,x
    assert np.all(weights.sum(axis=1) == Q) and weights.min() >= 0
    levels = [0,0,*tv]
    a,b = [sum(int(p)*v for p,v in zip(row,levels,strict=True)) for row in weights[-2:]]
    assert max(abs(a-b),abs(a-target*Q),abs(b-target*Q)) <= Q*100000
    return weights


def forms(w,e):
    # Each contrast is an affine function of the eight binary grades once
    # eligibility is fixed. Joint effects must share the same grade.
    a = np.empty((16,8),dtype=np.int64)
    c = np.zeros(16,dtype=np.int64)
    for k,(i,j) in enumerate([(8,9),(4,5),(6,7),(2,5),(2,7)]):
        a[2*k] = w[i]-w[j]
        a[2*k+1] = a[2*k]*e
    a[10:] = 2*e*w[[8,9,4,5,6,7]]
    c[10:] = -e*Q
    return a,c


def ranges(y,free,w):
    lo = np.full(16,Q,dtype=np.int64)
    hi = -lo
    def allowed(i):
        return (0,1) if free[i] else (int(y[i]),)
    for o,h in itertools.product(allowed(0),allowed(1)):
        a,c = forms(w, int(o < h))
        fixed = y.copy()
        fixed[free] = 0
        fixed[:2] = o,h
        rest = free.copy()
        rest[:2] = False
        point = a@fixed+c
        lo = np.minimum(lo,point+np.minimum(a[:,rest],0).sum(axis=1))
        hi = np.maximum(hi,point+np.maximum(a[:,rest],0).sum(axis=1))
    return lo,hi


def get(x):
    p = x["preview"]
    want_large = x["iteration"] in (0,2)
    side = (p.index(max(p)) if want_large else p.index(min(p)))
    assert side == x["slot"]
    cols = [0,10,12,1,3,2,4,11] if side else [8,16,14,7,5,6,13,15]
    def vector(name):
        return np.array([x["primary"][name][i] for i in cols],dtype=np.int64)
    y = vector("score")
    tie,cap = vector("tie"),vector("cap")
    flags = np.maximum(tie,cap)
    dose = x["dose"][side]
    w = distribution(dose)
    e = int(y[1]>y[0])
    a,c = forms(w,e)
    point = a@y+c
    lo,hi = ranges(y,flags.astype(bool),w)
    assert np.all(lo<=point) and np.all(hi>=point)
    hit = w@y
    raw = np.stack((hit, np.maximum(hit-hit[0],0), np.maximum(hit[0]-hit,0), hit-hit[0],
                    np.minimum(np.maximum(hit-hit[0],0),max(hit[1]-hit[0],0)), w@tie, w@cap, w@flags))
    return dict(results=raw, effect=point, lower=lo, upper=hi, group=x["group"], gain=e,
                miss=int(x["annotated"]!=side), dose=dose, weights=w[8:])


def panel(rr,record):
    assert len(rr) == record["n"]
    assert len(set(x["group"] for x in rr)) == record["pairs"]
    assert record["misses"] == sum(x["miss"] for x in rr)
    assert record["E_misses"] == sum(x["gain"]*x["miss"] for x in rr)
    assert record["contrast_units"] == sum(x["effect"] for x in rr).tolist()
    total = sum(x["results"] for x in rr)
    labels = ["hits","gain","loss","net","shared","ties","caps","flags"]
    for i,s in enumerate(labels):
        assert total[i].tolist() == [record["readings"][k][s] for k in LABELS]
    e = [x for x in rr if x["gain"]]
    assert len(e) == record["E"]
    for subset,field in [(rr,"all_shifts"),(e,"E_shifts")]:
        if not subset:
            assert record[field] is None
            continue
        report = record[field]
        frac = sum(x["weights"] for x in subset)
        assert frac[0,[0,2]].tolist() == report["D_weights"]
        assert frac[1,[0,3,5,7]].tolist() == report["U_weights"]
        tv = np.array([x["dose"]+[min(x["dose"][0],x["dose"][-1])] for x in subset],dtype=np.int64)
        assert int(np.sum(tv[:,6]==0)) == report["zero"]
        assert int(np.sum(tv[:,0]>tv[:,5])) == report["clipped_D"]
        assert sum(int(x["weights"][0,0]>0) for x in subset) == report["diluted_D"]
        for col,k in enumerate(LABELS[2:8]+["target"]):
            s = report["tv"][k]
            assert np.quantile(tv[:,col]*4,[.25,.5,.75]).tolist() == s["quartiles_x4"]
            assert int(tv[:,col].sum()) == s["total"]


def check(examples,ref):
    assert ref["unit"]==Q and ref["tv_unit"]==DEN and ref["names"]==NAMES and ref["arms"]==LABELS
    assert (ref["seed"],ref["draws"],ref["chunk"],ref["rank"]) == (26122061,120000,1000,119626)
    assert len(examples)==4220
    parsed = [get(x) for x in examples]
    strata = []
    for label,l,h,n in CUTS:
        subset = [x for x in parsed if l<=x["group"]<h]
        assert [x["group"] for x in subset]==list(np.repeat(np.arange(l,h),n))
        panel(subset,ref["panels"][label])
        if l:
            a = np.array([x["effect"] for x in subset],dtype=np.int64)
            strata.append(np.add.reduceat(a,np.arange(0,len(subset),n)))
    evaluation = [x for x in parsed if x["group"]>=136]
    panel(evaluation,ref["panels"]["evaluation"])
    assert len(evaluation) == 3132 and [len(v) for v in strata] == [157,226,174]
    values = [sum(x[k] for x in evaluation) for k in ("effect","lower","upper")]
    rng = np.random.Generator(np.random.PCG64(26122061))
    chunks = []
    for _ in range(120):
        draws = np.zeros((1000,16),dtype=np.int64)
        for part in strata:
            m = len(part)
            # Use multiplicities of whole pairs, centered at one copy each.
            loc = rng.integers(m,size=1000*m,dtype=np.int64)
            loc += np.repeat(np.arange(1000,dtype=np.int64)*m,m)
            histogram = np.bincount(loc,minlength=1000*m).reshape(1000,m)
            draws += (histogram-1)@part
        chunks.append(abs(draws))
    deviations = np.concatenate(chunks,axis=0)
    rank = (120001*319+319)//320
    assert rank==119626
    assert set(NAMES)==set(ref["tests"])
    for j,k in enumerate(NAMES):
        x = ref["tests"][k]
        measured,low,high = [int(a[j]) for a in values]
        assert x["point"] == measured and x["grades"] == [low,high]
        v = deviations[:,j]
        assert sha256(v.astype("<i8").tobytes()).hexdigest()==x["deviations_sha256"]
        hist,num = np.unique(v,return_counts=True)
        cdf = num.cumsum()
        rid = [int(np.searchsorted(cdf,rank+i)) for i in (-40,0,40)]
        radii = [int(hist[i]) for i in rid]
        r = radii[1]
        assert radii==x["near"] and x["radius"]==r
        assert x["band"]==[measured-r,measured+r]
        assert x["through"]==int(cdf[rid[1]]) and x["below"]==int(cdf[rid[1]]-num[rid[1]])
        verdict = "positive" if low>0 and measured>r else "negative" if high<0 and measured < -r else "open"
        assert verdict==x["status"]
    return dict(records=len(examples),pairs=557, evaluation=len(evaluation), tests=len(NAMES),
                centered_values=int(deviations.size), reassignment_endpoints=2*len(NAMES),
                pair_order=[157,226,174], rank=rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("result",type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("enable assertions")
    records = json.loads(gzip.decompress(args.source.read_bytes()))["examples"]
    report = check(records,json.loads(args.result.read_bytes()))
    print(json.dumps(report,indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
