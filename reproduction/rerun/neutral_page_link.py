"""Count changes on matched 7:1 rows. Only the new layout enters the estimates."""
import argparse
from collections import Counter
from pathlib import Path
import json
from . import page_onset_check as old
from . import neutral_page_check as new
from .score import read,item
from neutral_page_design import indices

# Row numbers count from zero. M uses the old Q start and C the old P start.
LINK={0:0,1:1,3:12,4:4,5:14,7:7,8:8}
for i,j in LINK.items():
    onset,k,s=old.ROWS[j]
    assert new.ROWS[i]==(k,s if onset=="P" else k,s)
assert new.ROWS[4]==new.ROWS[13]
assert len({old.ROWS[j] for j in LINK.values()})==len(LINK)==7


def pair_trace(x,y,cols):
    d=Counter()
    for j in cols:
        k=LINK[j]
        p,q=x["answers"][k],y["answers"][j]
        d["rows"]+=1
        for f in ("tokens","gaps","pred","margin","capped","generated"):
            d[f]+=int(p[f]!=q[f])
        d["first"]+=int((p["margin"]==0)!=(q["margin"]==0))
        d["tie"]+=int((0 in p["gaps"])!=(0 in q["gaps"]))
        d["flag"]+=int((p["capped"] or 0 in p["gaps"])!=(q["capped"] or 0 in q["gaps"]))
        if j in (0,4,8):
            d["fingerprints"]+=1
            d["changed_logits"]+=int(x["anchors"][j//4]!=y["initial"][j])
    return d


def selected(slot):
    b,m,c,_,o=indices(slot,7)
    return (b,m,c,o)


def verify_credit(rows,display,g,targets):
    """Check exact edit fractions from each decoded string before using the estimator."""
    from fractions import Fraction as F
    from analysis.neutral_precision import exact
    from mp_design import lev
    seen=Counter()
    for j,p in enumerate(g["refs"]):
        r=rows[display,j]
        label=[s.lower().strip() for s in targets["items"][j]["labels"]]
        assert label and all(label)
        for a,t,e in zip(g["prompts"][p]["answers"],r["score"],r["exact"],strict=True):
            guess=a["pred"].lower().strip()
            assert max(map(len,[guess]+label))<=100000
            if not guess or guess=="none":
                val=F()
                seen["reserved" if guess else "empty"]+=1
            else:
                val=max(1-F(lev(y,guess),max(len(y),len(guess))) for y in label)
            assert exact(t)==(val if 2*val>=1 else 0) and e==int(val==1)
            seen["verified"]+=1
    return seen


def compare(root,key,prior=None):
    assert key in new.NAMES[2:]
    prior=root if prior is None else prior
    past="po"+key[2:]
    a,b=read(prior/past/"spec.json"),read(root/key/"spec.json")
    allowed={"sources","settings","treatment"}
    assert {k:v for k,v in a.items() if k not in allowed}=={k:v for k,v in b.items() if k not in allowed}
    assert all(a["sources"][k]==b["sources"][k] for k in a["sources"].keys()&b["sources"].keys())
    assert a["treatment"]=="page-onset" and b["treatment"]=="neutral-page"
    left=old.recover(prior,past)[0]["examples"]
    right=new.recover(root,key)[0]["examples"]
    assert len(left)==len(right)==834
    records=[Counter(),Counter()]
    slots={}
    for x,y in zip(left,right,strict=True):
        assert all(x[k]==y[k] for k in new.FIELDS)
        p=x["input_group"]
        assert slots.setdefault(p,x["slot"])==x["slot"]
        for d,cols in zip(records,(LINK,selected(x["slot"])),strict=True):
            for j in cols:
                d["rows"]+=1
                for f in new.EXTRA:
                    d[f]+=int(x[f][LINK[j]]!=y[f][j])
                flag=lambda r,i:bool(r["cap"][i] or r["tie"][i])
                d["flag"]+=int(flag(x,LINK[j])!=flag(y,j))
    assert set(slots)==set(range(831))
    refs=new.selection(read(root/"mp_data/index.json")["rows"],False,0,0)
    assert len(refs)==173
    by={(r["display"],r["iteration"]):r for r in right}
    assert len(by)==834
    checks=Counter(verified=0,empty=0,reserved=0)
    traces=[Counter(),Counter()]
    n=displays=0
    for i in range(173):
        r=read(item(prior,past,i))
        t=read(item(root,key,i))
        assert r["key"]==t["key"]==refs[i]["key"]
        for g,h,w in zip(r["galleries"],t["galleries"],refs[i]["galleries"],strict=True):
            checks.update(verify_credit(by,displays,h,w))
            assert all(g[k]==h[k] for k in ("pages","entries","metadata","keys","first","refs"))
            displays+=1
            for x,y in zip(g["prompts"],h["prompts"],strict=True):
                assert all(x[k]==y[k] for k in ("user_sha","words","suffix","pack"))
                assert y["answers"][4]==y["answers"][13] and y["initial"][4]==y["initial"][13]
                for d,cols in zip(traces,(LINK,selected(slots[n])),strict=True):
                    d.update(pair_trace(x,y,cols))
                n+=1
    assert n==831 and displays==184
    assert checks["verified"]==834*18
    out={"fractions":dict(checks)}
    for label,d,f,k,u in zip(("both","selected"),traces,records,(7,4),(3,2),strict=True):
        assert d["rows"]==831*k and f["rows"]==834*k and d["fingerprints"]==831*u
        assert d["pred"]<=d["tokens"] and d["generated"]<=d["tokens"]
        out[label]=dict(traces=dict(d),grades=dict(f))
    return out


def link(root,prior=None):
    return {k:compare(root,k,prior) for k in new.NAMES[2:]}


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--prior",type=Path)
    p.add_argument("--require-identical",action="store_true")
    args=p.parse_args()
    value=link(args.work,args.prior)
    if args.require_identical:
        assert value==read(new.EXPORT/"links.json")
    print(json.dumps(value,sort_keys=True,indent=2))
