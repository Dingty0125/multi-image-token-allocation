"""Score both clauses about the same object, with one or both photo orders."""
import argparse
from collections import Counter,defaultdict
import gzip
from itertools import product
import json
import math
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]/"data"
SETS={"fmseen7":("familiar",136,2),"fmnew7":("single",157,1)}
ARMS=("B","O","MP","CP","MQ","CQ")
TERMS=("gain","P","Q","delta")


def measure(bits):
    b,o,m,c,u,v=bits
    gain=int(o>b)
    p,q=gain*(m-c),gain*(u-v)
    return gain,p,q,q-p


def collapse(block):
    """Return actual and feasible conjunctions, one grade per arm with shared anchors."""
    assert len(block) in (2,4)
    actual=[]; permitted=[]
    for j in range(6):
        values=[x[j] for x,f in block]
        actual.append(min(values))
        fixed=[x[j] for x,f in block if not f[j]]
        if len(fixed)==len(block) or 0 in fixed:
            permitted.append((min(fixed),))
        else:
            permitted.append((0,1))
    permitted=tuple(product(*permitted))
    assert tuple(actual) in permitted
    return tuple(actual),permitted


def selected(row,branch):
    a,b=row["preview"]
    assert all(math.isfinite(v) for v in (a,b))
    direction=int(b<a if row["iteration"]%2 else b>a)
    assert direction==row["slot"]
    delta=1-2*direction
    idx=(4,4+delta*4,4+delta,4+delta*3,13+delta,13+delta*3)
    arm=row[branch]
    def pick(k):
        v=arm[k]
        assert len(v)==18 and v[0:9:4]==v[9::4]
        assert all(type(i) is int and 0<=i<=1 for i in v)
        return tuple(v[j] for j in idx)
    flags=tuple(max(x,y) for x,y in zip(pick("tie"),pick("cap"),strict=True))
    return pick("score"),flags


def group(rows,pairs,cues,branch,both):
    items=defaultdict(dict)
    owner={}; previews={}
    for i,row in enumerate(rows):
        grp,display,j=(row[k] for k in ("group","display","iteration"))
        assert (grp*2+display)*2*cues+j==i
        assert display in (0,1) and j in range(2*cues) and grp in range(pairs)
        cue,polarity=divmod(j,2)
        ident=(grp,cue)
        label=row["annotated"]^display^polarity
        assert label in (0,1) and label==owner.setdefault(ident,label)
        if cues==2:assert label==cue
        assert row["preview"]==previews.setdefault((grp,cue,display),row["preview"])
        key=ident if both else (*ident,display)
        pos=(display,polarity)
        assert pos not in items[key]
        items[key][pos]=selected(row,branch)
    assert len(items)==pairs*cues*(1 if both else 2) and len(rows)==pairs*cues*4
    assert all(len(item)==(4 if both else 2) for item in items.values())
    return {k:list(v.values()) for k,v in items.items()}


def report(items):
    successes=Counter(); recovered=Counter(); groups=set(); gains=set()
    matrix=[[0]*4 for _ in range(4)]
    all_failed=0; marked=0
    bounds={k:[0,0] for k in TERMS}
    totals=Counter()
    for key,block in items.items():
        bits,possible=collapse(block)
        marked+=int(any(any(flags) for _,flags in block))
        successes.update(dict(zip(ARMS,bits,strict=True)))
        g,p,q,change=measure(bits)
        if g:
            _,_,m,c,u,v=bits
            matrix[2*m+c][2*u+v]+=1
            groups.add(key[0])
            gains.add(key)
            all_failed+=int(all(not x[0] for x,f in block))
            recovered.update(dict(zip(ARMS[2:],bits[2:],strict=True)))
        vals=[measure(t) for t in possible]
        for i,(k,v) in enumerate(zip(TERMS,(g,p,q,change),strict=True)):
            totals[k]+=v
            bounds[k][0]+=min(t[i] for t in vals)
            bounds[k][1]+=max(t[i] for t in vals)
    assert totals["gain"]==sum(map(sum,matrix))==len(gains)
    assert totals["P"]==recovered["MP"]-recovered["CP"]
    assert totals["Q"]==recovered["MQ"]-recovered["CQ"]
    assert totals["delta"]==totals["Q"]-totals["P"]
    assert all(bounds[t][0]<=totals[t]<=bounds[t][1] for t in TERMS)
    moved=len(gains)-sum(row[i] for i,row in enumerate(matrix))
    return dict(items=len(items),pairs=len({key[0] for key in items}),gain_pairs=len(groups),
                marked=marked,matrix=matrix,all_failed=all_failed,movement=moved,
                forward=matrix[1][2],reverse=matrix[2][1],counts=dict(totals),
                successes=dict(successes),recovered={t:recovered[t] for t in ARMS[2:]},
                bounds=bounds),gains


def analyze(data=ROOT):
    out={}
    for key,(panel,pairs,cues) in SETS.items():
        doc=json.loads(gzip.decompress((data/"photo_match"/(key+".json.gz")).read_bytes()))
        assert (doc["name"],doc["panel"],doc["blocks"],doc["exchange"])==(key,panel,pairs,"all")
        rows=doc["examples"]
        out[key]={}
        for rule in ("display","both"):
            r={}
            gains=[]
            for layout in ("primary","exchange"):
                t,g=report(group(rows,pairs,cues,layout,rule=="both"))
                r[layout]=t
                gains.append(g)
            a,b=gains
            r["membership"]=dict(retained=len(a&b),lost=len(a-b),added=len(b-a),
                                  other=t["items"]-len(a|b))
            out[key][rule]=r
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT)
    print(json.dumps(analyze(p.parse_args().data),allow_nan=False,sort_keys=True))
