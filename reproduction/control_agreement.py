"""Locate a change of control ranking on a shared set of corrections.

Supply one grade CSV for the visual start P and one for the question start Q.
Both use group,request,width,B,M,C,O. The two starts must share a width, targets,
images, anchors, preview direction, ranking and grading rule. The caller
verifies protocol alignment. At native totals C at P isolates counts and
M at Q isolates suffix weighting.
"""
from fractions import Fraction as F
from itertools import product
import argparse
import json

import pair_limits
import prefix_pairing
from role_compare import convert, from_paths

BITS=("00","01","10","11")  # k (counts), s (suffix)
FIELDS=("mass","P","Q","shift","forward","reverse")


def aggregate(cells):
    return {k:sum(c[k] for c in cells) for k in FIELDS}


def bounds(cells,v,w):
    """Known k,s table and gain-restricted totals V (011), W (110).

    Bounds apply to freely divisible mass or counts of equally weighted atoms.
    The latter requires integer cell sizes and totals in atom units. These
    statements impose no common model, immutable subset or fixed group totals.
    """
    r=cells["01"]+cells["10"]
    e=cells["00"]+cells["11"]
    if min(*cells.values(),v,w)<0 or max(v,w)>r+e:
        raise ValueError("incompatible totals")
    delta=r+2*cells["11"]-v-w
    lo_v,hi_v=max(0,v-e),min(v,r)
    lo_w,hi_w=max(0,w-e),min(w,r)
    return dict(P_differ=[lo_v-cells["10"],hi_v-cells["10"]],
                Q_differ=[cells["01"]-hi_w,cells["01"]-lo_w],
                shift_differ=[r-hi_v-hi_w,r-lo_v-lo_w],
                shift_agree=[delta-r+lo_v+lo_w,delta-r+hi_v+hi_w])


def marginal_bounds(g,k,s,v,w,counts=False):
    """Sharp individual endpoints when only G,K,S,V,W are given.

    For any feasible disagreement r the cells of k,s are determined. Each
    endpoint in bounds() is piecewise linear with bends only at V,W,G-V,G-W.
    Check endpoints and bends, or the two nearest parity-grid points per bend.
    """
    g,k,s,v,w=(F(str(t)) for t in (g,k,s,v,w))
    if min(g,k,s,v,w)<0 or max(k,s,v,w)>g:
        raise ValueError("incompatible margins")
    lo,hi=abs(k-s),min(k+s,2*g-k-s)
    if counts and any(t.denominator!=1 for t in (g,k,s,v,w)):
        raise ValueError("integer counts required")
    candidates={lo,hi}
    for z in (v,w,g-v,g-w):
        if lo<z<hi:
            if counts:
                below=lo+2*((z-lo)//2)
                candidates.update([below,below+2])
            else:
                candidates.add(z)
    def solve(r):
        both=(k+s-r)/2
        cells={"11":both,"10":k-both,"01":s-both,"00":g-r-both}
        return bounds(cells,v,w)
    values=[solve(r) for r in sorted(candidates)]
    return {key:[min(d[key][0] for d in values),max(d[key][1] for d in values)]
            for key in values[0]}|{"mass_differ":[lo,hi]}


def contribution(v,k,s,w):
    """One binary gain threshold, in order M_P, C_P, M_Q, C_Q."""
    if not all(x in (0,1) for x in (v,k,s,w)):
        raise ValueError("expected four binary grades")
    p,q=v-k,s-w
    if s==k:
        assert p*q<=0 and (2*s-1)*(q-p)>=0
    else:
        assert p in (0,s-k) and q in (0,s-k) and abs(q-p)<=1
    forward=int(p<0<q)
    reverse=int(p>0>q)
    assert forward==int(k==s==1 and v==w==0)
    assert reverse==int(k==s==0 and v==w==1)
    return dict(mass=1,P=p,Q=q,shift=q-p,forward=forward,reverse=reverse)


def partition(matrix,counts=False):
    """Rows P, columns Q. Order within each is neither, C, M, both."""
    if len(matrix)!=4 or any(len(row)!=4 for row in matrix):
        raise ValueError("expected a 4x4 threshold table")
    cells={c:dict.fromkeys(FIELDS,0) for c in BITS}
    v_sum=w_sum=0
    intersections=dict.fromkeys(('kv','sv','kw','sw','vw'),F(0))
    for i,j in product(range(4),repeat=2):
        v,k=divmod(i,2)
        s,w=divmod(j,2)
        mass=F(str(matrix[i][j]))
        if counts and mass.denominator!=1:
            raise ValueError("integer counts required")
        if mass<0:
            raise ValueError("negative mass")
        row=cells[str(k)+str(s)]
        for term,val in contribution(v,k,s,w).items():
            row[term]+=val*mass
        v_sum+=v*mass
        w_sum+=w*mass
        for name,pair in zip(intersections,(k*v,s*v,k*w,s*w,v*w),strict=True):
            intersections[name]+=pair*mass
    eq=aggregate([cells["11"],cells["00"]])
    ne=aggregate([cells["01"],cells["10"]])
    totals=aggregate([eq,ne])
    assert ne["forward"]==ne["reverse"]==0
    assert abs(ne["shift"])<=ne["mass"]
    assert totals["shift"]==totals["Q"]-totals["P"]
    assert totals["shift"]==2*cells["11"]["mass"]+ne["mass"]-v_sum-w_sum
    limits=bounds({k:cells[k]["mass"] for k in BITS},v_sum,w_sum)
    k=cells["10"]["mass"]+cells["11"]["mass"]
    s=cells["01"]["mass"]+cells["11"]["mass"]
    loose=marginal_bounds(totals["mass"],k,s,v_sum,w_sum,counts)
    linked=pair_limits.components({key:cells[key]["mass"] for key in BITS},
                                  v_sum,w_sum,counts=counts,**intersections)
    for label,(a,b) in limits.items():
        low,high=loose[label]
        left,right=linked[label]
        assert low<=a<=left<=right<=b<=high
    for name,terms in (("agree",eq),("differ",ne)):
        for key in ("P","Q","shift"):
            label=key+"_"+name
            if label in limits:
                low,high=linked[label]
                assert low<=terms[key]<=high
    return dict(all=totals,agree=eq,differ=ne,cells=cells,K=k,S=s,V=v_sum,W=w_sum,
                excess=eq["shift"]-ne["shift"],bounds=limits,marginal_bounds=loose,
                intersections=intersections,pair_bounds=linked)


def clipped(b,o,v,k,s,w):
    """Independent threshold-free calculation for one ordered grade sextuple."""
    b,o,v,k,s,w=(F(str(x)) for x in (b,o,v,k,s,w))
    if not 0<=min(b,o,v,k,s,w)<=max(b,o,v,k,s,w)<=1:
        raise ValueError("grades outside [0,1]")
    def credit(x):
        return max(F(0),min(x,o)-b)
    g=credit(o)
    v,k,s,w=map(credit,(v,k,s,w))
    low,high=sorted((s,k))
    def different(x):
        return max(F(0),min(x,high)-low)
    p,q=v-k,s-w
    pl=different(v)-different(k)
    ql=different(s)-different(w)
    pe,qe=p-pl,q-ql
    f=max(0,low-max(v,w))
    r=max(0,min(v,w)-high)
    if p<0<q:
        assert qe-pe>=min(-p,q)>0 and ql>=pl
        assert (pl==0 if k<=s else ql==0)
    if p>0>q:
        assert pe-qe>=min(p,-q)>0 and pl>=ql
        assert (ql==0 if k<=s else pl==0)
    return dict(agree=(g-high+low,pe,qe,qe-pe,f,r),
                differ=(high-low,pl,ql,ql-pl,0,0))


def compare(first,second):
    record=prefix_pairing.compare(first,second)
    common=record["common"]
    m=common["matrix"]
    scores=partition(m)
    assert scores["all"]["mass"]==record["gain"]
    assert scores["all"]["P"]==common["first"] and scores["all"]["Q"]==common["second"]
    assert scores["all"]["forward"]==common["forward"]
    assert scores["all"]["reverse"]==common["reverse"]
    out={k:record[k] for k in ("width","groups","requests","binary","equal_size")}
    out["points"]=scores
    if record["binary"] and record["equal_size"]:
        cm=[[v*record["requests"]/100 for v in row] for row in m]
        assert all(v.denominator==1 for row in cm for v in row)
        out["counts"]=partition(cm,counts=True)
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files",nargs=2,metavar="CSV",help="P followed by Q")
    parser.add_argument("--exact",action="store_true",help="fractions in place of floats")
    opts=parser.parse_args()
    try:
        data=compare(*from_paths(opts.files))
        print(json.dumps(data,default=lambda v:convert(v,opts.exact),indent=2,allow_nan=False))
    except (OSError,ValueError) as exc:
        parser.error(str(exc))
