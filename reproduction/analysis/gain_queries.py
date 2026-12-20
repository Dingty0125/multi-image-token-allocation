"""Exact gain-only summaries of the projected answers. No accuracy estimates for M or C."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from .control_queries import FIELDS,valid_grade
from .control_budget import DATA,TAGS,ENDS,NAMES,SPECS,grades,plan

# Cells are indexed by the bits M, C, with M first.
SINGLE=("b","o","loss","G","neither","C","M","both","H")
PAIR=("common","low_only","high_only","shared","entering","leaving","change","delta_G")
TOL=1e-12


def check(x,y):
    if x is None or y is None:
        if x is not y:raise ValueError("undefined value disagrees")
    elif not math.isclose(x,y,rel_tol=0,abs_tol=TOL):
        raise ValueError("endpoint check failed")


def project(rows,t,mask,rule):
    """Trusted projection. The output contains no skipped controls.

    Record an access before reading a selected M or C. Each stored answer
    may supply both of its grades, never a second charge for the same answer.
    """
    if t not in TAGS or rule not in (*FIELDS,"union") or len(mask)!=len(rows) or any(i not in (0,1) for i in mask):
        raise ValueError("invalid projection")
    fields=FIELDS if rule=="union" else (rule,)
    assigned={k:[] for k in fields}
    logs=bytearray()
    base=7*TAGS.index(t)
    for uid,(r,permit) in enumerate(zip(rows,mask,strict=True)):
        slot=r["slot"]
        if slot not in (0,1):raise ValueError("invalid slot")
        def get(j):
            values=tuple(r[f][base+j] for f in fields)
            if not all(map(valid_grade,values)):raise ValueError("bad requested grade")
            return values
        b,o=get(0),get(5+slot)
        m=c=[None]*len(fields)
        if permit:
            logs.append(1)
            m=get(1+slot)
            c=get(3+slot)
        else:logs.append(0)
        for f,v in zip(fields,zip(b,m,c,o,strict=True),strict=True):
            assigned[f].append((uid,r["group"],v))
    if bytes(logs)!=mask:raise ValueError("access mask mismatch")
    return assigned,dict(M=sum(logs),C=sum(logs),mask_sha256=sha256(logs).hexdigest())


def pieces(v):
    """Disjoint right-closed intervals of a gain, by the four control states."""
    b,o=v[0],v[3]
    if not valid_grade(b) or not valid_grade(o):raise ValueError("missing endpoint")
    if o<=b:return ()
    m,c=v[1],v[2]
    if not valid_grade(m) or not valid_grade(c):raise ValueError("missing control on gain")
    lo,hi=sorted((min(o,max(b,m)),min(o,max(b,c))))
    ans=[]
    if b<lo:ans.append((3,b,lo))
    if lo<hi:ans.append((2 if m>c else 1,lo,hi))
    if hi<o:ans.append((0,hi,o))
    return ans


def single(v):
    cells=[0.]*4
    for i,a,b in pieces(v):cells[i]=b-a
    return (v[0],v[3],max(v[0]-v[3],0),max(v[3]-v[0],0),*cells,cells[2]-cells[1])


def linked(low,high):
    mat=[0.]*16
    for i,a,b in pieces(low):
        for j,x,y in pieces(high):
            mat[4*i+j]=max(0,min(b,y)-max(a,x))
    t=sum(mat)
    h0=single(low)
    h1=single(high)
    lo=sum(mat[8:12])-sum(mat[4:8])
    hi=sum(mat[2::4])-sum(mat[1::4])
    return (t,h0[3]-t,h1[3]-t,hi-lo,h1[-1]-hi,lo-h0[-1],h1[-1]-h0[-1],h1[3]-h0[3],*mat)


def means(part):
    return tuple(math.fsum(z)/len(part) for z in zip(*part,strict=True))


def reduce_rows(rows,other=None,calc=None):
    """Carry full group weights even when no control was queried in a group."""
    if not rows:raise ValueError("empty sample")
    method=calc or (linked if other is not None else single)
    if other is not None and len(rows)!=len(other):raise ValueError("unpaired")
    by_group=defaultdict(list)
    values=[]
    for i,(uid,g,x) in enumerate(rows):
        if uid!=i:raise ValueError("duplicate or out of order")
        if other is not None:
            if other[i][:2]!=(uid,g):raise ValueError("unmatched request")
            z=method(x,other[i][-1])
        else:z=method(x)
        by_group[g].append(z)
        values.append(z)
    reduced={g:means(a) for g,a in by_group.items()}
    return values,reduced,means(list(reduced.values()))


def finish(row):
    s=dict(zip(SINGLE,row,strict=True))
    check(s["G"],sum(row[4:8]))
    check(s["o"]-s["b"],s["G"]-s["loss"])
    check(s["H"],s["M"]-s["C"])
    if abs(s["H"])>s["G"]+TOL:raise ValueError("signed gain outside range")
    s["R"]=s["H"]/s["G"] if s["G"] else None
    return s


def transition(row,low,high):
    s=dict(zip(PAIR,row[:8],strict=True))
    matrix=row[8:]
    if len(matrix)!=16:raise ValueError("not a full transition table")
    s["matrix"]=[list(matrix[j:j+4]) for j in range(0,16,4)]
    s["forward"],s["reverse"]=matrix[6],matrix[9]
    check(s["common"],sum(matrix))
    check(s["common"]+s["low_only"],low["G"])
    check(s["common"]+s["high_only"],high["G"])
    check(s["shared"]+s["entering"]+s["leaving"],s["change"])
    check(s["change"],high["H"]-low["H"])
    check(s["delta_G"],high["G"]-low["G"])
    s["delta_R"]=None if low["R"] is None or high["R"] is None else high["R"]-low["R"]
    return s


def simulate(root=DATA,frozen=None):
    """Replay all five plans. Each plan starts without access to prior results."""
    budget,masks=plan(root)
    if frozen is not None and frozen!=budget:raise ValueError("changed mask plan")
    from .control_validation import reference,verify,compare_summary
    results={f:{"levels":{},"links":{}} for f in FIELDS}
    outcomes={}
    logs={}
    for name in NAMES:
        source=grades(name,root)
        full=reference(source)
        for stage,rule in SPECS:
            detail={}
            log=logs.setdefault(stage+"."+rule,dict(M=0,C=0,settings=0))
            for t in TAGS:
                k=name+"."+t
                cut,access=project(source,t,masks[k][stage,rule],rule)
                charge=budget["settings"][k]["stages"][stage]["plans"][rule]
                if not (charge["mask_sha256"]==access["mask_sha256"] and
                        charge["queried"]==access["M"]==access["C"]):
                    raise ValueError("acquisition mismatch")
                log["M"]+=access["M"]
                log["C"]+=access["C"]
                log["settings"]+=1
                for f,sub in cut.items():detail.setdefault(f,{})[t]=sub
            for f,table in detail.items():
                status=outcomes.setdefault(stage+"."+rule+"."+f,{})
                col=results[f]
                for t in TAGS:
                    k=name+"."+t
                    record=reduce_rows(table[t])
                    verify(status,record,full[f][t],f=="exact" or not name.startswith("kdeval"))
                    z=finish(record[2])
                    z["positive_rows"]=sum(v[3]>0 for v in record[0])
                    compare_summary(status,z,col["levels"].setdefault(k,z))
                for mode,(a,b) in ENDS.items():
                    record=reduce_rows(table[a],table[b])
                    verify(status,record,full[f][mode],f=="exact" or not name.startswith("kdeval"))
                    x,y=[col["levels"][name+"."+t] for t in (a,b)]
                    z=transition(record[2],x,y)
                    compare_summary(status,z,col["links"].setdefault(name+"."+mode,z))
    for (s,r) in SPECS:
        key=s+"."+r
        assert logs[key]["M"]==logs[key]["C"]==budget["all"]["stages"][s]["plans"][r]["queried"]
        assert logs[key]["settings"]==56
    assert len(outcomes)==20 and all(len(d["levels"])==56 and len(d["links"])==16 for d in results.values())
    return dict(endpoints=results,access=logs,checks=outcomes)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(simulate(),indent=2,allow_nan=False))
