"""Descriptive, common-weight marginal comparisons. No inference across panels."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations
import argparse
import json

import anchor_screen as audit
import factor_example as example
from onset_example import photos,pages
from switch_effects import full,six,evaluate

PANELS=("familiar","single","7B-ANLS","Smol-ANLS","7B-exact","Smol-exact","text")
ORDERS=list(permutations((4,2,1)))
ARMS={4:"K",2:"J",1:"S"}


@lru_cache(maxsize=256)
def ordered(y):
    """Independent check of Shapley effects by all six permutations."""
    out=Counter()
    for order in ORDERS:
        prev=0
        for step in order:
            out[ARMS[step]]+=y[prev|step]-y[prev]
            prev|=step
    assert sum(out.values())==6*(y[7]-y[0])
    return {key:F(v,6) for key,v in out.items()}


def crosscheck(rows,panel):
    """Integrate over explicit threshold intervals, including partial scores."""
    summary=evaluate(rows)
    names=("overall","corrections")
    values={k:Counter() for k in names}
    scores={k:Counter() for k in names}
    groups=Counter(r[0] for r in rows)
    assert len(groups)==summary["groups"]
    for g,req,width,amount,y in rows:
        assert amount==F(100,len(groups)*groups[g])
        edges=sorted({F(0),F(1),*(t for t in y if t is not None)})
        for lo,hi in zip(edges,edges[1:]):
            mask=tuple(int(z>=hi) if z is not None else None for z in y)
            weight=amount*(hi-lo)
            profiles={"PP":mask[3]-mask[4],"QQ":mask[1]-mask[6],
                      "QP":mask[1]-mask[4],"PQ":mask[3]-mask[6]}
            assert profiles["PP"]+profiles["QQ"]==profiles["QP"]+profiles["PQ"]
            for pop in names:
                if pop=="corrections" and (mask[0] or not mask[7]):continue
                for name,v in profiles.items():scores[pop][name]+=v*weight
                if summary["complete"]:
                    for k,v in ordered(mask).items():values[pop][k]+=v*weight
                else:
                    # Fill the two missing binary grades at both extremes just to
                    # check that their common value cancels in the difference.
                    for i in range(4):
                        z=mask[:2]+(i%2,)+mask[3:5]+(i//2,)+mask[6:]
                        t=ordered(z)
                        assert 2*(t["S"]-t["K"])==profiles["PP"]+profiles["QQ"]
    for pop in names:
        a=summary[pop]["contrasts"]["S-K"]
        assert (a["alone"],a["removal"])==(scores[pop]["QP"],scores[pop]["PQ"])
        assert 2*a["uniform"]==scores[pop]["PP"]+scores[pop]["QQ"]
        if summary["complete"]:
            assert all(t==values[pop][k] for k,t in summary[pop]["uniform_marginals"].items())
        summary[pop]["pairings"]={k:scores[pop][k] for k in ("PP","QQ","QP","PQ")}
        if panel in ("familiar","single","text"):
            assert len(set(groups.values()))==1
            unit=F(len(rows),100)
            def counts(v):
                if type(v)==dict:return {k:counts(x) for k,x in v.items()}
                if isinstance(v,(F,int)):return v*unit
                return v
            summary[pop]["signed_counts"]=counts(summary[pop])
    return summary


def replay(root,panel,exchange):
    if panel=="text":
        raw=list(example.readings(root,exchange))
        p,q=[list(example.columns(raw,k)) for k in ("P","Q")]
        complete=list(full(example.columns(raw,"full")))
        out=crosscheck(complete,panel)
        reduced=evaluate(six(p,q))
        for key in ("corrections","overall"):
            assert out[key]["contrasts"]["S-K"]==reduced[key]["contrasts"]["S-K"]
        items=audit.linked(p,q)
        screens={}
        for mode in audit.MODES:
            packet=example.packet(raw,mode)
            scores=audit.filled(items,mode,packet)
            for k,score in scores["points"].items():
                x,y={"PP":(3,4),"QQ":(1,6),"QP":(1,4),"PQ":(3,6)}[k]
                signed=0
                for _,v,opp in raw:
                    if mode in audit.FIXED:
                        on=(1-v[0])*v[5] if k=="QP" else (1-v[2])*v[7]
                    else:
                        on=(1-v[0])*v[7]*(1-opp)
                    signed+=on*(v[x]-v[y])
                assert score==F(100*signed,len(raw))
            screens[mode]=scores
        out["screen"]=screens
        return out
    if panel in ("familiar","single"):
        p,q=photos(panel,exchange,root)
    else:
        reader,score=panel.split("-")
        assert not exchange and score in ("ANLS","exact")
        p,q=pages(reader,score=="exact",root)
    return crosscheck(list(six(p,q)),panel)


def analyze(root=example.ROOT,panels=PANELS):
    values={}
    for panel in panels:
        runs={"primary":replay(root,panel,False)}
        if panel in ("familiar","single","text"):
            runs["exchange"]=replay(root,panel,True)
        values[panel]=runs
    return json.loads(json.dumps(values,default=str,allow_nan=False))


if __name__=="__main__":
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root",type=example.Path,default=example.ROOT)
    args.add_argument("--panel",choices=PANELS,action="append")
    a=args.parse_args()
    print(json.dumps(analyze(a.root,a.panel or PANELS),sort_keys=True))
