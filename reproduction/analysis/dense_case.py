"""Grade-only census for one selected request. No sampling interpretation."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json,gzip

WIDTHS=(96,384)
LAYOUTS=("singleton","nine")
GRADES={"amount":0,"string":1,"union":2}
OLD=(24,48,96,144,192,240,288,336,360)
COLS=("r","s","amount","string","category","text","tokens","length","cap","first","tie")
DATA=Path(__file__).resolve().parents[1]/"data"/"receipts"/"dense-case.json.gz"


def axes(k):
    assert k in WIDTHS
    u=[(k//2,s) for s in range(385)]
    v=[(r,192) for r in range(1,k)]
    return u,v,[(7*k//8,336),(k//8,48)]


def category(j):
    if j in OLD:return "historical"
    if j in (0,384):return "suppressed"
    return "extreme" if j<24 or j>360 else "interior"


def distance(j):
    return str(Fraction(j-192,384))


def names(k):
    b=(k//2,192)
    return {"B":b,"M":(b[0],336),"C":(k*7//8,192),"O":(k*7//8,336),
            "mirror":(k//8,48)}


def table(rows,k,layout):
    target=names(k)
    if layout in LAYOUTS:
        a,c,o=axes(k)
        need=[target["B"]]+[q for q in a+c if q!=target["B"]]+o
        assert len(need)==(481 if k==96 else 769)
    else:
        assert layout in ("original","repeat")
        shares=(48,336) if layout=="original" else tuple(z for z in OLD if z!=192)
        need=[target["B"]]+[q for u in shares for q in
            ((k//2,u),(k*u//384,192),(k*u//384,u))]
    assert len(rows)==len(need)==len(set(need))
    out={}
    for row,wanted in zip(rows,need,strict=True):
        assert len(row)==len(COLS)
        r,s,amt,lit,cat,txt,tok,length,cap,first,tie=row
        assert all(type(v) is int for v in (r,s,amt,lit,cat,txt,length,cap,first))
        assert (r,s)==wanted and (r,s) not in out
        assert amt in (0,1) and lit in (0,1) and cat in range(4) and amt==int(cat==0)
        assert 0<length<=24 and cap in (0,1) and first in (0,1) and (not cap or length==24)
        assert txt>=0
        if layout=="original":
            assert tok is None and tie is None
        else:
            assert type(tok) is int and tok>=0 and type(tie) is int and first<=tie<=1
        out[wanted]=dict(grade=[amt,lit,max(amt,lit)],category=cat,text=txt,tokens=tok,
                         length=length,cap=cap,first=first,tie=tie,
                         flag=bool(cap or (first if tie is None else tie)))
    return out


def code(x):
    return [x[k] for k in ("text","tokens","length","cap")]


def compact(x):
    return [x[k] for k in ("text","length","cap")]


def main_pattern(tables,g):
    linked={}
    for layout,values in tables.items():
        passed=[]
        for k in WIDTHS:
            d=names(k)
            for lab in ("B","M","C","O"):
                q=values[k][d[lab]]
                wanted=int(lab in ("O","C" if k==96 else "M"))
                passed.append((q,wanted))
        core=[(q,y) for i,(q,y) in enumerate(passed) if i not in (1,6)]
        ref=linked.setdefault(layout,{})
        ref["controls"]=all(q["grade"][g]==y for q,y in core)
        ref["clear_controls"]=ref["controls"] and all(not q["flag"] for q,y in core)
        ref["chosen_switch"]=all(q["grade"][g]==y for q,y in passed)
        ref["clear_switch"]=ref["chosen_switch"] and all(not q["flag"] for q,y in passed)
        ref["flags"]=sum(q["flag"] for q,y in passed)
        if layout in LAYOUTS:
            a=[q for q,y in passed]
            b=[tables["repeat"][k][names(k)[lab]] for k in WIDTHS for lab in "BMCO"]
            c=[tables["original"][k][names(k)[lab]] for k in WIDTHS for lab in "BMCO"]
            ref["historical"]=all(code(x)==code(y) and compact(x)==compact(z)
                                  for x,y,z in zip(a,b,c,strict=True))
    return linked


def summarize_path(items,ref,g):
    ok=[j for j,v in items if v["grade"][g]]
    assert len(ok)==len(set(ok))
    names=("requested","rival","other","unparsed")
    def counts(rows):
        mass=Counter(v["category"] for _,v in rows)
        return {name:mass[i] for i,name in enumerate(names)}
    failed=[(j,v) for j,v in items if not v["grade"][g]]
    status={}
    for label in ("historical","interior","extreme","suppressed"):
        a=[(j,v) for j,v in items if category(j)==label]
        status[label]=dict(actions=len(a),success=[j for j,x in a if x["grade"][g]],
                           flags=[j for j,x in a if x["flag"]],categories=counts(a))
    def nearest(option):
        z=[j for j in ok if (j-192)*option>0]
        return [] if not z else [min(z,key=lambda x:abs(x-192))]
    z=[j for j in ok if j!=192]
    dist=min((abs(j-192) for j in z),default=None)
    return dict(pass_at=ok,signed=[distance(j) for j in ok],left=nearest(-1),right=nearest(1),
                nearest=[j for j in z if abs(j-192)==dist],n=len(items),amount=counts(items),
                subsets=status,failures=len(failed),
                same_string=sum(v["text"]==ref["text"] for j,v in failed),
                same_tokens=sum(v["tokens"]==ref["tokens"] for j,v in failed),
                same_both=sum(code(v)==code(ref) for j,v in failed),
                flagged=[j for j,v in items if v["flag"]],clear_success=[j for j,v in items
                if v["grade"][g] and not v["flag"]])


def panel(k,table,ref,g):
    a,c,o=axes(k)
    mass=[(s,table[r,s]) for r,s in a]
    sites=[(r*384//k,table[r,s]) for r,s in c]
    matched={f"{u}{v}":[] for u in (0,1) for v in (0,1)}
    for j,x in sites:
        assert mass[j][0]==j
        key=str(mass[j][1]["grade"][g])+str(x["grade"][g])
        matched[key].append(j)
    assert sum(map(len,matched.values()))==k-1
    return dict(M=summarize_path(mass,ref,g),C=summarize_path(sites,ref,g),
                matched=matched,O=[dict(r=r,s=s,passed=table[r,s]["grade"][g],
                                        flagged=table[r,s]["flag"]) for r,s in o])


def challenge(widths,pattern,include_zeros):
    coord=[]
    unflagged=[]
    flags=[]
    for k,arm in ((96,"M"),(384,"C")):
        path=widths[str(k)][arm]
        for key,out in (("pass_at",coord),("clear_success",unflagged),("flagged",flags)):
            out.extend([[k,j] for j in path[key] if include_zeros or 0<j<384])
    replay=[z for z in coord if z[1] in OLD]
    earlier=pattern["controls"] and not replay
    forced="unresolved"
    if pattern["clear_controls"]:
        if unflagged:forced="opposing success"
        elif not flags:forced="no opposing success"
    return dict(controls=pattern["controls"],historical_failure_set_retained=earlier,
                replay_discrepancy=replay,success=coord,clear_success=unflagged,flags=flags,
                missed=coord if earlier else [],forced=forced)


def common(a,b):
    return [q for q in a if q in b]


def analyze(data):
    assert tuple(data["columns"])==COLS and data["ordinal"]==1257
    assert data["slot"]==1 and data["same_total"] is False and data["group"]==157
    assert set(data["runs"])==set(LAYOUTS)|{"original","repeat"}
    tables={}
    tokens={}
    texts={}
    for key,p in data["runs"].items():
        assert set(p)=={"96","384"}
        tables[key]={k:table(p[str(k)],k,key) for k in WIDTHS}
        for rows in tables[key].values():
            for x in rows.values():
                identity=(x["grade"],x["category"])
                assert texts.setdefault(x["text"],identity)==identity
                if x["tokens"] is not None:
                    z=compact(x)
                    assert tokens.setdefault(x["tokens"],z)==z
    assert set(tokens)==set(range(len(tokens))) and set(texts)==set(range(len(texts)))
    ref=tables["repeat"][96][names(96)["B"]]
    assert ref["category"]==1
    out={}
    for grade,g in GRADES.items():
        history=main_pattern(tables,g)
        out[grade]=z=dict(patterns=history)
        for lay in LAYOUTS:
            values=tables[lay]
            widths={str(k):panel(k,values[k],ref,g) for k in WIDTHS}
            z[lay]=dict(widths=widths,**{key:challenge(widths,history[lay],u) for key,u in
                        (("positive",False),("suppression_included",True))})
        for route in ("positive","suppression_included"):
            a,b=[z[lay][route] for lay in LAYOUTS]
            z[route]={key:common(a[key],b[key]) for key in ("success","clear_success","missed")}
            z[route]["controls_both"]=a["controls"] and b["controls"]
    diff={}
    for k in WIDTHS:
        a,b=[tables[u][k] for u in LAYOUTS]
        diff[str(k)]={f:[list(q) for q in a if a[q][f]!=b[q][f]]
                      for f in ("grade","text","tokens","category","length","first","tie","cap")}
    return dict(grades=out,layout_disagreements=diff,strings=len(texts),sequences=len(tokens))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    print(json.dumps(analyze(json.loads(gzip.decompress(DATA.read_bytes()))),allow_nan=False,indent=2))
