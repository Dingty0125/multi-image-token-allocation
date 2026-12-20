"""A matched site change at two suffix weights. No model calls.

All grades in the primary contrasts come from one new physical batch for
each request. The earlier menu supplies an external hindsight comparison
only on the same retained readings and routing decisions.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from typing import NamedTuple
import gzip
import json
import math

from . import mass11 as base
from .photo_pool import law

ARMS=("000","001","Keep","100","101","X","111","Z")
B,M,K,C,R,X,O,Z=range(8)
INDEX=((4,14,7,16,15,6,8,5),(4,12,1,10,11,2,0,3))
TAGS=base.TAGS
SETS=("gain","both_wrong","errors","all")
MASKS=SETS+("correct",)
# Vectors are on the eight new readings. The last contrast changes
# suffix weight at the reallocated sites, keeping nominal prefix sums.
TERMS={"sites252":((R,1),(M,-1)),
       "sites288":((X,1),(K,-1)),
       "change":((X,1),(K,-1),(R,-1),(M,1)),
       "suffix":((X,1),(R,-1))}
EXTRA={"X-Z":((X,1),(Z,-1)),"X-111":((X,1),(O,-1)),
       "Keep-001":((K,1),(M,-1)),"Keep-101":((K,1),(R,-1)),
       "101-111":((R,1),(O,-1)),"Z-111":((Z,1),(O,-1))}
ACTIONS={**TERMS,**EXTRA}
assert len(TERMS)*len(SETS)==16 and len(ACTIONS)==10


class Row(NamedTuple):
    tag:str
    pair:int
    error:int
    y:tuple
    flags:tuple


def projection(entry):
    """Orient by preview only. On a tie, retain the first displayed image."""
    x,y=entry["preview"]
    assert math.isfinite(x) and math.isfinite(y)
    negative=entry["iteration"]%2
    slot=int(y<x if negative else y>x)
    assert slot==entry["slot"] and type(entry["slot"]) is int
    indices=INDEX[slot]
    data=entry["primary"]
    assert set(data)=={"score","votes","length","cap","first","tie"}
    for key,values in data.items():
        assert len(values)==18 and values[:9:4]==values[9::4]
        assert all(type(v) is int for v in values)
        if key in ("score","cap","first","tie"):assert set(values)<={0,1}
    n,least=entry["consensus"],entry["minimum"]
    assert type(n) is type(least) is int and 5<=least<=n<=10
    for hit,count in zip(data["score"],data["votes"],strict=True):
        assert count==n if hit else 0<=count<=10-n
    for length,cap,first,tie in zip(*(data[k] for k in ("length","cap","first","tie")),strict=True):
        assert 1<=length<=24 and (not cap or length==24)
        assert first<=tie and (length>1 or first==tie)
    return (tuple(data["score"][i] for i in indices),
            tuple(data["cap"][i]|data["tie"][i] for i in indices))


def records(root=base.ROOT):
    src=json.loads(gzip.decompress((root/"matched_s/mseval7.json.gz").read_bytes()))
    assert (src["name"],src["panel"],src["blocks"],src["exchange"])==("mseval7","menu",693,"dev")
    old=json.loads(gzip.decompress((root/"mass11/sweval7.json.gz").read_bytes()))["examples"]
    assert len(src["examples"])==len(old)==4220
    repeated=[0,1,4,7,8,9,11,12,13,14,15,17]
    compare=Counter()
    rows=[]
    external=[]
    for r,item,t in zip(src["examples"],old,base.rows(root),strict=True):
        assert set(r)==set(item)
        assert all(r[k]==item[k] for k in item if k not in ("primary","slot","preview"))
        y,f=projection(r)
        compare["different_scores"]+=int(r["preview"]!=item["preview"])
        compare["different_slot"]+=int(r["slot"]!=item["slot"])
        for k in item["primary"]:
            compare["rows_"+k]+=sum(r["primary"][k][i]!=item["primary"][k][i] for i in repeated)
        for a,b in ((B,base.B),(M,base.Q),(K,base.MASS.index(288)),(R,base.R),(O,base.O)):
            compare["selected_grades"]+=int(y[a]!=t.y[b])
            compare["selected_marks"]+=int(f[a]!=t.flags[b])
        compare["different_gains"]+=int((y[B]<y[O])!=t.gain)
        rows.append(Row(t.tag,t.pair,int(r["slot"]!=r["annotated"]),y,f))
        external.append((t.y,t.flags))
    return rows,external,dict(compare)


def include(y):
    b,o=y[B],y[O]
    return dict(gain=(1-b)*o,both_wrong=(1-b)*(1-o),errors=1-b,correct=b,all=1)


def contrasts(y):
    groups=include(y)
    return {(term,m):sum(y[j]*c for j,c in v)*groups[m] for term,v in ACTIONS.items() for m in MASKS}


def choices(y,flags):
    assert len(y)==len(flags) and set(y+flags)<={0,1}
    return product(*((0,1) if free else (v,) for v,free in zip(y,flags,strict=True)))


@lru_cache(maxsize=8192)
def limits(y,flags):
    obs=contrasts(y)
    all_values=[contrasts(v) for v in choices(y,flags)]
    return {k:(v,min(a[k] for a in all_values),max(a[k] for a in all_values)) for k,v in obs.items()}


def panel(rows):
    out={k:Counter() for k in ARMS}
    masks=Counter()
    contrasts_by_set=defaultdict(Counter)
    marks=Counter()
    pairs=set()
    marked=wrong=0
    for row in rows:
        y=row.y
        scope=include(y)
        masks.update(scope)
        pairs.add((row.tag,row.pair))
        wrong+=row.error
        marked+=int(any(row.flags))
        for j,k in enumerate(ARMS):
            out[k].update({m:v*y[j] for m,v in scope.items()})
            out[k]["lost"]+=y[B]*(1-y[j])
            marks[k]+=row.flags[j]
        for (term,m),(obs,low,high) in limits(y,row.flags).items():
            c=contrasts_by_set[term,m]
            c["low"]+=low
            c["high"]+=high
            c["net"]+=obs
            if scope[m]:c[str(obs)]+=1
    details={}
    for term,action in ACTIONS.items():
        curr={}
        for m in MASKS:
            c=contrasts_by_set[term,m]
            counts=[c[str(x)] for x in range(-2,3)]
            net=sum(x*n for x,n in zip(range(-2,3),counts,strict=True))
            assert sum(counts)==masks[m]
            assert net==c["net"]==sum(out[ARMS[j]][m]*v for j,v in action)
            assert c["low"]<=net<=c["high"]
            if term!="change":assert not counts[0] and not counts[-1]
            curr[m]=dict(net=net,low=c["low"],high=c["high"],counts=counts)
        assert curr["all"]["net"]==curr["correct"]["net"]+curr["errors"]["net"]
        assert curr["errors"]["net"]==curr["gain"]["net"]+curr["both_wrong"]["net"]
        details[term]=curr
    for m in MASKS:
        nets={k:v[m]["net"] for k,v in details.items()}
        assert nets["change"]==nets["sites288"]-nets["sites252"]==nets["suffix"]-nets["Keep-001"]
        assert nets["sites288"]+nets["Keep-101"]==nets["suffix"]
    for arm in ARMS:
        v=out[arm]
        assert v["all"]==masks["correct"]+v["errors"]-v["lost"]
        assert v["errors"]==v["gain"]+v["both_wrong"]
    assert out["000"]["errors"]==out["111"]["both_wrong"]==0
    return dict(pairs=len(pairs),n=dict(masks),hits={k:dict(v) for k,v in out.items()},
                contrasts=details,flags=dict(marks),marked=marked,preview_errors=wrong)


def simultaneous(histograms,observed):
    """Use one symmetric integer radius per comparison and a family of 16."""
    central,low,high=observed
    mass=law(histograms)
    total=sum(mass.values())
    assert total==math.prod(sum(h.values())**sum(h.values()) for h in histograms)
    assert sum(x*n for x,n in mass.items())==central*total
    variance=sum(sum(k*k*c for k,c in h.items())-F(sum(k*c for k,c in h.items())**2,sum(h.values()))
                 for h in histograms)
    assert sum((x-central)**2*n for x,n in mass.items())==variance*total
    distance=Counter()
    for y,n in mass.items():distance[abs(y-central)]+=n
    below=0
    for radius in sorted(distance):
        if 320*(below+distance[radius])>=319*total:break
        below+=distance[radius]
    through=below+distance[radius]
    assert 320*below<319*total<=320*through
    passes=int(central>radius and low>0)-int(central<-radius and high<0)
    return dict(histograms=[sorted([k,c] for k,c in h.items()) for h in histograms],
                radius=radius,net=list(observed),below=below,through=through,total=total,
                variance=str(variance),sign=passes)


def family(parts,ev):
    tests={}
    for term in TERMS:
        for m in SETS:
            hs=[]
            for tag in TAGS[1:]:
                groups=Counter()
                for r in parts[tag]:
                    groups[r.pair]+=limits(r.y,r.flags)[term,m][0]
                hs.append(Counter(groups.values()))
            assert [sum(h.values()) for h in hs]==[157,226,174]
            t=ev["contrasts"][term][m]
            obs=[t[k] for k in ("net","low","high")]
            tests[term+"."+m]=simultaneous(hs,obs)
    assert len(tests)==16
    return tests

def hindsight(rows,external):
    """X minus the menu, with one common baseline grade in every assignment.

    For given grades of B, O and X, the other menu grades enter only through
    an OR. Its endpoints suffice for means, extrema, and the win/loss sets.
    """
    sums={m:Counter() for m in MASKS}
    for r,(old,marks) in zip(rows,external,strict=True):
        assert (r.y[B],r.y[O],r.flags[B],r.flags[O])==(old[base.B],old[base.O],marks[base.B],marks[base.O])
        other=[j for j in range(11) if j!=base.B]
        lo=max(old[j]*(1-marks[j]) for j in other)
        hi=max(old[j]|marks[j] for j in other)
        obs=max(old[:11])
        possibility=[]
        for b,o,x in choices((r.y[B],r.y[O],r.y[X]),(r.flags[B],r.flags[O],r.flags[X])):
            for union in {max(b,lo),max(b,hi)}:
                scope=include((b,0,0,0,0,x,o,0))
                possibility.append({m:take*(x-union) for m,take in scope.items()})
        for m,take in include(r.y).items():
            h=sums[m]
            h["win"]+=take*r.y[X]*(1-obs)
            h["lose"]+=take*obs*(1-r.y[X])
            h["both"]+=take*obs*r.y[X]
            h["neither"]+=take*(1-obs)*(1-r.y[X])
            h["low"]+=min(q[m] for q in possibility)
            h["high"]+=max(q[m] for q in possibility)
    for h in sums.values():
        h["net"]=h["win"]-h["lose"]
        assert h["low"]<=h["net"]<=h["high"]
    return {m:dict(h) for m,h in sums.items()}


def link_status(root,diff):
    """Require full cross-run agreement to reuse a grade in the optional comparison."""
    fields={"different_scores","different_slot","selected_grades","selected_marks","different_gains",
            "rows_score","rows_votes","rows_length","rows_cap","rows_first","rows_tie"}
    if set(diff)!=fields or any(type(x) is not int or x!=0 for x in diff.values()):
        return "compact records missing or changed"
    path=root/"matched_s/links.json"
    def unique(items):
        out=dict(items)
        if len(out)!=len(items):
            raise ValueError("duplicate key in cross-run comparison")
        return out

    try:
        doc=json.loads(path.read_bytes(),object_pairs_hook=unique)
    except FileNotFoundError:
        return "no raw comparison file"
    except (OSError,ValueError,RecursionError):
        return "unreadable raw comparison file"
    checked=doc.get("menu") if isinstance(doc,dict) else None
    if not isinstance(checked,dict) or set(checked)!=set(TAGS):
        return "menu missing or incomplete"
    stats=("pred","tokens","gaps","margin","generated","capped","first_logits","tie","grade")
    zeros={"changed_"+k for k in ("eligibility","scores","selected","signal","slot")}
    zeros.update(stats)
    zeros.update("selected_"+k for k in stats)
    for t,values in checked.items():
        pairs,m=base.prior.SIZES[t]
        n=pairs*m
        expected=dict(images=2*pairs,displays=2*pairs,previews=n//2,requests=n,rows=12*n,
                      layout_rows=24*pairs,selected_rows=5*n)
        expected.update({x:0 for x in zeros})
        if values!=expected or any(type(x) is not int for x in values.values()):
            return "raw comparison missing or changed in "+t
    return "matched"


def analyze(root=base.ROOT):
    new,past,diff=records(root)
    rows={s:[] for s in TAGS}
    other={s:[] for s in TAGS}
    for row,e in zip(new,past,strict=True):
        rows[row.tag].append(row)
        other[row.tag].append(e)
    for name,tags in (("evaluation",TAGS[1:]),("pool",TAGS)):
        for source in (rows,other):source[name]=[r for t in tags for r in source[t]]
    out={name:panel(block) for name,block in rows.items()}
    for label,tags in (("evaluation",TAGS[1:]),("pool",TAGS)):
        for m in MASKS:
            assert out[label]["n"][m]==sum(out[t]["n"][m] for t in tags)
            for term in ACTIONS:
                for f in ("net","low","high"):
                    assert out[label]["contrasts"][term][m][f]==sum(out[t]["contrasts"][term][m][f] for t in tags)
    external={}
    status=link_status(root,diff)
    if status=="matched":
        for tag,block in rows.items():
            external[tag]=hindsight(block,other[tag])
            for m,x in external[tag].items():
                assert x["win"]+x["both"]==out[tag]["hits"]["X"][m]
                assert sum(x[k] for k in ("win","lose","both","neither"))==out[tag]["n"][m]
    return dict(panels=out,family=family(rows,out["evaluation"]),link=diff,hindsight_status=status,hindsight=external)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(),sort_keys=True,indent=2))
