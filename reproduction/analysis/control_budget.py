"""Freeze the complete purchase schedule before querying the controls.

The projection reads archives that contain additional columns, but releases
only B and O grades for the graded policy. The other four policies depend only
on the comparison bits. Unit of account: a particular answer record.
"""
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
from .control_queries import FIELDS,RULES,STAGES,valid_grade,text_query,grade_query

DATA=Path(__file__).resolve().parents[1]/"data"
TAGS=("n1","n2","n3","n4","f1","f2","f3")
BLOCKS={"kheval":("photo",136,1088),"kceval":("cord",36,288),
        "kdeval":("mp",173,834),"rktrain":("cord",186,1488)}
NAMES=tuple(p+r for p in BLOCKS for r in "37")
ENDS={"fixed":("f1","n4"),"native":("n1","n4")}
SPECS=tuple((s,r) for s in STAGES for r in RULES)


def load(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def grades(name,root=DATA):
    if name not in NAMES:raise ValueError("unknown panel")
    folder="receipts" if name.startswith("rk") else "rates"
    x=load(root/folder/(name+".json.gz"))
    task,n,q=BLOCKS[name[:-1]]
    if (x["name"],x["dataset"],x["groups"],len(x["examples"]))!=(name,task,n,q):
        raise ValueError("panel mismatch")
    if tuple(x["rates"])!=TAGS or x["columns"]!=["B","M0","M1","C0","C1","O0","O1"]:
        raise ValueError("changed layout")
    return x["examples"]


def bo(rows):
    # The only grade information passed to planning.
    part=[]
    for i,r in enumerate(rows):
        d=r["slot"]
        if type(d) is not int or d not in (0,1) or type(r["group"]) is not int:
            raise ValueError("bad identifier")
        endpoints=[]
        for t in range(7):
            u=tuple(tuple(r[f][7*t+v] for v in (0,5+d)) for f in FIELDS)
            if not all(valid_grade(v) for pair in u for v in pair):
                raise ValueError("invalid baseline or joint grade")
            endpoints.append(u)
        part.append((i,r["group"],d,endpoints))
    return part


def decisions(bits,ends):
    # Bits suffice for every decision through safe. Grades only enter the last stage.
    if len(ends)!=2:raise ValueError("missing grade rule")
    v={(s,f):text_query(bits,f,s) for s in STAGES[:-1] for f in RULES}
    v.update({("graded",f):grade_query(*p) for f,p in zip(FIELDS,ends,strict=True)})
    v["graded","union"]=any(v["graded",f] for f in FIELDS)
    for f in RULES:
        line=[v[s,f] for s in STAGES]
        if line!=sorted(line,reverse=True):
            raise ValueError("mask is not nested or a gain was skipped")
    for s in STAGES:
        if v[s,"union"]!=any(v[s,f] for f in FIELDS):
            raise ValueError("inconsistent union")
    return v


def build(name,table,limited):
    domain,n,q=BLOCKS[name[:-1]]
    if (table["name"],table["task"],table["groups"],len(table["rows"]))!=(name,domain,n,q):
        raise ValueError("predicate panel mismatch")
    if tuple(table["order"])!=TAGS or len(limited)!=q:
        raise ValueError("missing row or width")
    if {x[1] for x in limited}!=set(range(n)):
        raise ValueError("missing group")
    masks={t:{k:bytearray() for k in SPECS} for t in TAGS}
    for i,(p,row) in enumerate(zip(table["rows"],limited,strict=True)):
        uid,g,d,bits=p
        if not all(type(z) is int for z in (uid,g,d)) or uid!=i or (i,g,d)!=row[:3]:
            raise ValueError("changed request, group or direction")
        if len(bits)!=7 or len(row[3])!=7:raise ValueError("missing condition")
        for t,b,e in zip(TAGS,bits,row[3],strict=True):
            m=decisions(b,e)
            for key in SPECS:masks[t][key].append(m[key])
    return {t:{s:bytes(line) for s,line in v.items()} for t,v in masks.items()}


def summarize(masks):
    ds={len(v) for v in masks.values()}
    if set(masks)!=set(SPECS) or len(ds)!=1 or min(ds)<1:raise ValueError("missing record")
    n,=ds
    out={}
    for s in STAGES:
        a,b,u=[masks[s,f] for f in RULES]
        counts=Counter(zip(a,b,strict=True))
        assert len(a)==len(b)==len(u)==n and all(t==max(x,y) for x,y,t in zip(a,b,u,strict=True))
        hist=[counts[x,y] for x,y in [(0,0),(0,1),(1,0),(1,1)]]
        rows={}
        for f in RULES:
            z=masks[s,f]
            q=sum(z)
            g=masks["graded",f]
            missed=sum(k and not t for t,k in zip(z,g,strict=True))
            assert not missed
            rows[f]=dict(queried=q,unneeded=q-sum(g),missed=missed,skipped=n-q,
                         controls=2*q,selected=2*(n+q),mask_sha256=sha256(z).hexdigest())
        out[s]=dict(patterns=hist,plans=rows)
    return dict(rows=n,controls=2*n,selected=4*n,stages=out)


def plan(root=DATA):
    out={}
    all_masks={}
    ids={}
    for name in NAMES:
        limited=bo(grades(name,root))
        p=load(root/"access"/(name+".json.gz"))
        key=[row[:3] for row in limited]
        if ids.setdefault(name[:-1],key)!=key:raise ValueError("readers not aligned")
        for t,mask in build(name,p,limited).items():
            k=name+"."+t
            all_masks[k]=mask
            out[k]=summarize(mask)
    def aggregate(prefix):
        return summarize({q:b"".join(v[q] for k,v in all_masks.items() if k.startswith(prefix))
                          for q in SPECS})
    total=aggregate("")
    assert len(out)==56 and total["rows"]==51772
    panels={k:aggregate(k) for k in BLOCKS}
    return dict(all=total,panels=panels,settings=out),all_masks


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(plan()[0],indent=2,allow_nan=False))
