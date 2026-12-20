"""Audit the seven shared 7:1 policies against the previous paired document runs."""
import argparse
from collections import Counter
from itertools import zip_longest
from pathlib import Path
import json

from analysis.neutral_precision import exact
from . import neutral_page_check as old
from . import hard_page_check as new
from .score import read,item,doc_choice
from hard_page_design import indices,layout
from neutral_page_design import layout as previous_layout


# New to previous, with one vote for each distinct assignment in either direction.
LINK={0:0,4:4,8:8,11:2,12:3,14:5,15:6}
assert {new.ROWS[j] for j in LINK}==set(new.ROWS)&set(old.ROWS[:9])
assert all(new.ROWS[j]==old.ROWS[k] for j,k in LINK.items())
assert len({new.ROWS[j] for j in LINK})==7


def selected(slot):
    b,m,_,_,r,_,o,_=indices(slot)
    return b,m,r,o


assert selected(0)==(4,14,15,8) and selected(1)==(4,12,11,0)
assert set(selected(0))|set(selected(1))==set(LINK)


def pair_trace(x,y,cols):
    """Count both changed trajectories and changed decisions, including unmatched tails."""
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
        d["fingerprints"]+=1
        d["changed_logits"]+=int(x["initial"][k]!=y["initial"][j])
        d["old_decisions"]+=len(p["tokens"])
        d["new_decisions"]+=len(q["tokens"])
        d["unmatched_decisions"]+=abs(len(p["tokens"])-len(q["tokens"]))
        for name,field in (("changed_ids","tokens"),("changed_gaps","gaps")):
            d[name]+=sum(a!=b for a,b in zip_longest(p[field],q[field]))
        d["changed_text_same_ids"]+=int(p["tokens"]==q["tokens"] and p["pred"]!=q["pred"])
        d["changed_gaps_same_ids"]+=int(p["tokens"]==q["tokens"] and p["gaps"]!=q["gaps"])
    return d


def pair_grade(x,y,j):
    k=LINK[j]
    d=Counter(rows=1)
    for f in new.EXTRA:
        d[f]+=int(x[f][k]!=y[f][j])
    d["rational_anls"]+=int(exact(x["score"][k])!=exact(y["score"][j]))
    d["flag"]+=int(bool(x["cap"][k] or x["tie"][k])!=bool(y["cap"][j] or y["tie"][j]))
    return d


def pair_layout(g,h,past,current,smol):
    """Rebuild both layouts from the corresponding frozen originals before comparing them."""
    d=Counter(displays=1)
    for key in ("pages","entries","metadata","keys","first","refs"):
        d["changed_"+key]+=int(g[key]!=h[key])
    a,plan,p,(u,v)=old.expected(past,smol)
    b,now,q,(r,s)=new.expected(current,smol)
    assert plan==g["plan"] and now==h["plan"]
    assert a.items()<=g["bank"].items() and b.items()<=h["bank"].items()
    earlier=previous_layout(g["metadata"].get("weights"))
    present=layout(h["metadata"].get("weights"))
    assert old.digest(earlier)==plan and new.digest(present)==now
    for j,k in LINK.items():
        d["rows"]+=1
        d["changed_sites"]+=int(earlier[k]!=present[j])
        for name,x,y in (("position",p[:,k],q[:,j]),("prefix",u[k],r[j]),("suffix",v[k],s[j])):
            d["changed_"+name]+=int(x.tobytes()!=y.tobytes())
    return d


def pair_signal(p,q):
    assert p["qid"]==q["qid"] and p["question_sha"]==q["question_sha"]
    a,b=p["signals"]["ll"],q["signals"]["ll"]
    return Counter(previews=1,changed_signal=int(a!=b),changed_logp=int(a["logp"]!=b["logp"]),
                   changed_scores=int(a["scores"]!=b["scores"]),changed_slot=int(doc_choice(p)!=doc_choice(q)))


def verify_credit(rows,display,g,targets):
    """Check exact edit fractions from each decoded string before using the estimator."""
    from fractions import Fraction as F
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
    past="np"+key[2:]
    a,b=read(prior/past/"spec.json"),read(root/key/"spec.json")
    allowed={"sources","settings","treatment"}
    assert {k:v for k,v in a.items() if k not in allowed}=={k:v for k,v in b.items() if k not in allowed}
    assert all(a["sources"][k]==b["sources"][k] for k in a["sources"].keys()&b["sources"].keys())
    assert a["treatment"]=="neutral-page" and b["treatment"]=="hard-page"
    left=old.recover(prior,past)[0]["examples"]
    right=new.recover(root,key)[0]["examples"]
    assert len(left)==len(right)==834
    records=[Counter(),Counter()]
    traces=[Counter(),Counter()]
    by_row={str(j):dict(neutral=k,traces=Counter(),grades=Counter()) for j,k in LINK.items()}
    slots={}
    for x,y in zip(left,right,strict=True):
        assert all(x[k]==y[k] for k in new.FIELDS)
        p=x["input_group"]
        assert slots.setdefault(p,x["slot"])==x["slot"]
        chosen=selected(x["slot"])
        for j in LINK:
            delta=pair_grade(x,y,j)
            records[0].update(delta)
            by_row[str(j)]["grades"].update(delta)
            if j in chosen:records[1].update(delta)
    assert set(slots)==set(range(831))
    refs=new.selection(read(root/"mp_data/index.json")["rows"],False,0,0)
    assert len(refs)==173
    by={(r["display"],r["iteration"]):r for r in right}
    before={(r["display"],r["iteration"]):r for r in left}
    assert len(by)==len(before)==834
    checks=Counter(verified=0,empty=0,reserved=0)
    prior_checks=checks.copy()
    structure=Counter()
    inputs=Counter()
    n=displays=0
    for i in range(173):
        paths=((prior,past),(root,key),(prior,a["source"]),(root,b["source"]),
               (prior,"mppeval3"),(root,"mppeval3"))
        blocks=[read(item(base,job,i)) for base,job in paths]
        assert all(u["key"]==refs[i]["key"] for u in blocks)
        columns=[u["galleries"] for u in blocks]+[refs[i]["galleries"]]
        for g,h,prev,cur,pr,qr,w in zip(*columns,strict=True):
            checks.update(verify_credit(by,displays,h,w))
            prior_checks.update(verify_credit(before,displays,g,w))
            structure.update(pair_layout(g,h,prev,cur,key.endswith("s")))
            assert pr["pages"]==qr["pages"]==w["pages"]
            for j,(p,q) in enumerate(zip(pr["questions"],qr["questions"],strict=True)):
                inputs.update(pair_signal(p,q))
                assert doc_choice(p)==before[displays,j]["slot"] and doc_choice(q)==by[displays,j]["slot"]
            for x,y in zip(g["prompts"],h["prompts"],strict=True):
                inputs["requests"]+=1
                for field in ("user_sha","words","suffix","pack"):
                    inputs["changed_"+field]+=int(x[field]!=y[field])
                inputs["changed_text"]+=int(x["pack"]["text_sha"]!=y["pack"]["text_sha"])
                chosen=selected(slots[n])
                for j in LINK:
                    delta=pair_trace(x,y,(j,))
                    traces[0].update(delta)
                    by_row[str(j)]["traces"].update(delta)
                    if j in chosen:traces[1].update(delta)
                n+=1
            displays+=1
    assert n==inputs["requests"]==831 and displays==structure["displays"]==184
    assert inputs["previews"]==834 and structure["rows"]==184*7
    assert checks["verified"]==prior_checks["verified"]==834*18
    assert all(r["traces"]["rows"]==831 and r["grades"]["rows"]==834 for r in by_row.values())
    out=dict(fractions=dict(checks),prior_fractions=dict(prior_checks),inputs=dict(inputs),
             layout=dict(structure),by_row=by_row)
    for label,d,f,k in zip(("both","selected"),traces,records,(7,4),strict=True):
        assert d["rows"]==d["fingerprints"]==831*k and f["rows"]==834*k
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
