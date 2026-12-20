"""Direct visual-key offsets at visual queries, at other prefix queries, or at both or neither.

Eligibility uses shared native anchors within a run. All ten selected calls per question
are fixed before scoring. The repeated layout supplies a drift check, not extra pairs.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path
import argparse
import gzip
import json
import math
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/"data"
GRIDS={"qrseen7":("fmseen7","familiar",136,8),"qrnew7":("fmnew7","single",157,4)}
MODES=("P","V","D","Q")
TERMS=MODES+("Q-V","D-P","Q-D","V-P")
CELLS=("neither","C","M","both")
COUNT=(0,-1,1,0)
MATCHES={"visual":(("P","V"),("D","Q"),("Q-V","D-P")),
         "other":(("P","D"),("V","Q"),("Q-D","V-P"))}
FIELDS=("score","first","tie","cap","votes","length")
DRIFT=("pred","generated","capped","margin","first","score","tokens","gaps","tie","first_logits")
NEW=(0,1,2,3,12,13,14,15,16,17,18,19,20,21)
OLD=(5,7,3,1,14,16,12,10,0,4,8,9,13,17)
SEED=261423
DRAWS=100000
ORDER=95000


def get(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def indices(slot):
    if type(slot) is not int or slot not in (0,1):raise ValueError("invalid choice")
    return (17,18-2*slot)+tuple(2*slot+j for j in (0,1,4,5,8,9,12,13))


def terms(bits):
    b,o,*controls=bits
    assert len(controls)==8
    g=(1-b)*o
    p,v,d,q=[g*(controls[j]-controls[j+1]) for j in range(0,8,2)]
    return g,p,v,d,q,q-v,d-p,q-d,v-p


def state(bits):
    return tuple(2*bits[j]+bits[j+1] for j in range(2,10,2))


@lru_cache(maxsize=60000)
def extremes(pattern):
    allowed=[(0,1) if x==-1 else (x,) for x in pattern]
    table=list(zip(*(terms(z) for z in product(*allowed)),strict=True))
    return tuple(min(c) for c in table),tuple(max(c) for c in table)


def parse(a,slot):
    assert set(a)==set(FIELDS)
    for field in FIELDS:
        x=a[field]
        assert len(x)==22 and x[16:19]==x[19:]
        high={"length":24,"votes":10}.get(field,1)
        assert all(type(v) is int and int(field=="length")<=v<=high for v in x)
    for i in range(22):
        assert a["first"][i]<=a["tie"][i] and a["cap"][i]*24<=a["length"][i]
        assert a["score"][i]*5<=a["votes"][i]
    z=indices(slot)
    bits=tuple(a["score"][i] for i in z)
    flagged=tuple(max(a["tie"][i],a["cap"][i]) for i in z)
    assert len(set(z))==len(bits)==10
    return bits,flagged


def readings(rows,which,n,m):
    # A full joint table over all four outcomes on common native gains.
    freq=Counter()
    stable=Counter()
    change=Counter()
    membership=[]
    tables=[];lo=[];hi=[]
    affected=0
    grades=[]
    calls=0
    for x in rows:
        bits,mark=parse(x[which],x["slot"])
        calls+=sum(mark)
        affected+=int(any(mark))
        z=terms(bits)
        membership.append(z[0])
        tables.append(z)
        grades.append(bits)
        if z[0]:
            p,v,d,q=state(bits)
            freq[f"{p}{v}{d}{q}"]+=1
            if p!=q:
                if (v,d)==(p,q):change["visual"]+=1
                elif (v,d)==(q,p):change["other"]+=1
                else:change["rest"]+=1
            else:
                stable["total"]+=1
                stable["V"]+=int(v!=p)
                stable["D"]+=int(d!=p)
                stable["either"]+=int(v!=p or d!=p)
        pattern=tuple(-1 if free else bit for bit,free in zip(bits,mark,strict=True))
        a,b=extremes(pattern)
        lo.append(a);hi.append(b)
    labels=("gain",)+TERMS
    measurements=np.asarray(tables,dtype=np.int64)
    total=measurements.sum(axis=0)
    assert total[0]==sum(freq.values())==sum(change.values())+stable["total"]
    assert total[4]-total[1]==total[5]+total[8]==total[6]+total[7]
    lower=np.sum(lo,axis=0);upper=np.sum(hi,axis=0)
    assert np.all(lower<=total) and np.all(total<=upper)
    for i,x in enumerate(MODES):
        assert sum(COUNT[int(k[i])]*v for k,v in freq.items())==total[i+1]
    def counts(names,z):return {k:int(z[k]) for k in names}
    keep=np.asarray(membership,dtype=bool)
    arr=np.asarray(grades,dtype=np.int64)
    arms=("B","O","MP","CP","MV","CV","MD","CD","MQ","CQ")
    assert arr.shape==(n*m,10)
    out=dict(records=len(rows),pairs=n,positive_pairs=int(keep.reshape(n,m).any(axis=1).sum()),
             totals=dict(zip(labels,total.tolist(),strict=True)),joint=dict(sorted(freq.items())),
             success=dict(zip(arms,arr.sum(axis=0).tolist(),strict=True)),
             recovered=dict(zip(arms,arr[keep].sum(axis=0).tolist(),strict=True)),
             changes=counts(("visual","other","rest"),change),
             stable=counts(("total","V","D","either"),stable),
             flagged=dict(requests=affected,calls=calls,
                 ranges={k:[int(a),int(b)] for k,a,b in zip(labels,lower,upper,strict=True)}))
    return out,100*measurements[:,1:].reshape(n,m,8).mean(axis=1),membership


def simultaneous(panels,draws=DRAWS,order=ORDER,seed=SEED):
    """Use exact squared ratios for ordering and comparisons to zero and two points.

    The locked pair contributions are half-integer points. Within a panel divide
    each sum by 2*n to obtain points. The common factor draws*(draws-1) in the
    sample variance cancels when ranking the squared standardized deviations.
    """
    rng=np.random.default_rng(seed)
    assert isinstance(rng.bit_generator,np.random.PCG64)
    assert 1<order<=draws
    centers=[];spread=[];scales=[];sizes=[];deviations=[]
    for table in panels:
        n,c=table.shape
        assert n>1 and c==8 and np.isfinite(table).all()
        integers=(2*table).astype(np.int64)
        assert np.array_equal(integers,2*table) and np.max(abs(integers))<=400
        sizes.append(n)
        sums=integers.sum(axis=0)
        centers.extend(sums.tolist())
        scales.extend([2*n]*c)
        dev=np.empty((draws,c),dtype=np.int64)
        for start in range(0,draws,1000):
            k=min(draws-start,1000)
            ids=rng.integers(n,size=(k,n),dtype=np.int64)
            dev[start:start+k]=integers[ids].sum(axis=1)-sums
        for col,x in zip(integers.T,dev.T,strict=True):
            values=x.tolist()
            # Python integer arithmetic, including the products before cancellation.
            s=draws*sum(v*v for v in values)-sum(values)**2
            assert (s>0)==bool(np.ptp(col))
            spread.append(s)
            deviations.append(abs(x))
    # Rank distinct rational values once. Ties remain ties across columns.
    catalogs=[]
    for x,s in zip(deviations,spread,strict=True):
        if s:
            u,inv=np.unique(x,return_inverse=True)
            catalogs.append(([Fraction(d*d,s) for d in u.tolist()],inv))
    critical=maximum=None
    correction=draws*(draws-1)
    if catalogs:
        values=sorted({r for ranks,_ in catalogs for r in ranks})
        ranks={r:i for i,r in enumerate(values)}
        maxima=np.zeros(draws,dtype=np.int64)
        for ratios,inv in catalogs:
            np.maximum(maxima,np.array([ranks[r] for r in ratios])[inv],out=maxima)
        maximum=values[np.partition(maxima,order-1)[order-1]]
        critical=math.sqrt(maximum*correction)
    terms_=[]
    for v,s,scale in zip(centers,spread,scales,strict=True):
        row=dict(value=v/scale,se=None,low=None,high=None,below_zero=False,above_zero=False,above_two=False)
        if s:
            square=maximum*s
            radius=math.sqrt(square)
            # Rationalize the endpoint nearer zero, even for an exact zero.
            far=(abs(v)+radius)/scale
            near=float(v*v-square)/(abs(v)+radius)/scale if far else 0.
            low,high=(near,far) if v>=0 else (-far,-near)
            # Compare endpoints to zero and two before floating-point conversion.
            row.update(se=math.sqrt(s/correction)/scale,low=low,high=high,
                       below_zero=bool(v<0 and v*v>square),above_zero=bool(v>0 and v*v>square),
                       above_two=bool(v>2*scale and (v-2*scale)**2>square))
        terms_.append(row)
    return terms_,dict(seed=seed,draws=draws,order=order,pairs=sizes,contrasts=len(centers),
                       calibrated=len(catalogs),critical=critical)



def decision(panel,interval):
    def test(neg,pos,larger):
        sampling={k:interval[k]["below_zero"] for k in neg}
        sampling.update({k:interval[k]["above_zero"] for k in pos})
        sampling.update({k:interval[k]["above_two"] for k in larger})
        def flags(x):
            n=x["records"]
            f=x["flagged"]["ranges"]
            tests={k:f[k][1]<0 for k in neg}
            tests.update({k:f[k][0]>0 for k in pos})
            tests.update({k:100*f[k][0]>2*n for k in larger})
            return tests
        fixed={k:flags(panel[k]) for k in ("primary","exchange")}
        ok=all(sampling.values()) and all(all(v.values()) for v in fixed.values())
        return dict(sampling=sampling,fixed=fixed,passed=ok and panel["same_grades"])
    return {key:test(*pattern) for key,pattern in MATCHES.items()}


def drift(rows,which,history=None):
    earlier=which=="history_diff"
    ct=14 if earlier else 22
    if earlier:assert history is not None and len(rows)==len(history)
    def check(x,index):
        d=x[which]
        assert set(d)==set(DRIFT)
        assert all(len(v)==ct and all(type(z) is int and z in (0,1) for z in v) for v in d.values())
        a=x["primary"]
        now=a["score"]
        other=history[index]["primary"] if earlier else x["exchange"]
        then=other["score"]
        if earlier:assert then==x["previous"]
        assert len(then)==(18 if earlier else 22)
        left=NEW if earlier else range(ct)
        right=OLD if earlier else range(ct)
        assert d["score"]==[int(now[i]!=then[j]) for i,j in zip(left,right,strict=True)]
        for col,name in (("length","generated"),("cap","capped"),("first","first"),("tie","tie")):
            assert d[name]==[int(a[col][i]!=other[col][j]) for i,j in zip(left,right,strict=True)]
        assert all((a["votes"][i]!=other["votes"][j])<=z
                   for i,j,z in zip(left,right,d["pred"],strict=True))
        for u,v in (("score","pred"),("generated","tokens"),("first","margin"),
                    ("tie","gaps"),("margin","first_logits"),("margin","gaps"),
                    ("pred","tokens"),("capped","tokens"),("generated","gaps")):
            assert all(i<=j for i,j in zip(d[u],d[v],strict=True))
    for i,x in enumerate(rows):check(x,i)
    return dict(checked=ct*len(rows),different={k:sum(sum(x[which][k]) for x in rows) for k in DRIFT})


def membership(old,new):
    keep=sum(a*b for a,b in zip(old,new,strict=True))
    return dict(kept=keep,lost=sum(old)-keep,added=sum(new)-keep,
                neither=len(old)-sum(old)-sum(new)+keep)


def panel(root,name):
    old,label,n,m=GRIDS[name]
    a=get(root/"prefix_roles"/(name+".json.gz"))
    b=get(root/"photo_match"/(old+".json.gz"))
    assert a["name"]==name and b["name"]==old
    assert a["panel"]==b["panel"]==label and a["blocks"]==b["blocks"]==n
    assert a["exchange"]==b["exchange"]=="all"
    rows=a["examples"]
    assert len(rows)==len(b["examples"])==n*m
    directions=get(root/"photo_match"/"preview.json.gz")["prior" if label=="familiar" else "single"]
    assert len(directions)==n*m//2
    missed=fresh_missed=changed=fresh_decisions=0
    cues_changed=margins_changed=logits_changed=0
    largest=0.0
    prev=[]
    layout={}
    for i,(row,prior) in enumerate(zip(rows,b["examples"],strict=True)):
        block,t=divmod(i,m)
        display,prompt=divmod(t,m//2)
        assert (row["group"],row["display"],row["iteration"])==(block,display,prompt)
        assert row["rotation"] in range(4) and layout.setdefault(block,row["rotation"])==row["rotation"]
        for k in ("group","display","iteration","annotated","slot","preview","repeated"):
            assert row[k]==prior[k]
        assert row["previous"]==prior["primary"]["score"]
        original=[yes-no for yes,no in directions[i//2]]
        assert original==row["preview"]
        raw=row["preview_logits"]
        assert len(raw)==2 and all(len(s)==2 and all(math.isfinite(z) for z in s) for s in raw)
        assert row["fresh"]==[yes-no for yes,no in raw]
        if i%2:
            assert raw==rows[i-1]["preview_logits"]
        else:
            # The two clauses share a preview. Count the four logits only once per displayed cue.
            delta=[abs(x-y) for a1,b1 in zip(raw,directions[i//2],strict=True)
                   for x,y in zip(a1,b1,strict=True)]
            logits_changed+=sum(z!=0 for z in delta)
            cues_changed+=int(any(delta))
            margins_changed+=int(row["fresh"]!=original)
            largest=max(largest,max(delta))
        def pick(z):
            u,v=z
            assert math.isfinite(u) and math.isfinite(v)
            return int(v<u if prompt%2 else v>u)
        side=pick(original)
        fresh=pick(row["fresh"])
        assert side==row["slot"] and row["annotated"] in (0,1)
        changed+=int(original!=row["fresh"])
        fresh_decisions+=int(fresh!=side)
        missed+=int(side!=row["annotated"])
        fresh_missed+=int(fresh!=row["annotated"])
        z=row["previous"]
        assert len(z)==18 and z[0:9:4]==z[9::4] and all(v in (0,1) for v in z)
        prev.append((1-z[4])*z[8-8*side])
    assert Counter(layout.values())==Counter(i%4 for i in range(n))
    p,table,g=readings(rows,"primary",n,m)
    r,_,h=readings(rows,"exchange",n,m)
    repeat=drift(rows,"layout_diff")
    history=drift(rows,"history_diff",b["examples"])
    repeat["gains"]=membership(g,h)
    history["gains"]=membership(prev,g)
    exact=repeat["different"]["score"]==0 and g==h
    return dict(panel=label,primary=p,exchange=r,same_grades=exact,repeat=repeat,history=history,
                preview=dict(cues=len(directions),logits=4*len(directions),
                             changed_logits=logits_changed,changed_cues=cues_changed,
                             max_logit_change=largest,changed_margin_cues=margins_changed,
                             requests=len(rows),wrong=missed,fresh_wrong=fresh_missed,
                             score_changes=changed,choice_changes=fresh_decisions)),table


def analyze(root=ROOT):
    root=Path(root)
    reports={};tables=[]
    for name in GRIDS:
        reports[name],t=panel(root,name)
        tables.append(t)
    values,metadata=simultaneous(tables)
    assert len(values)==16
    for i,r in enumerate(reports.values()):
        v=dict(zip(TERMS,values[i*8:i*8+8],strict=True))
        for k in TERMS:
            assert math.isclose(v[k]["value"],100*r["primary"]["totals"][k]/r["primary"]["records"],
                                rel_tol=0,abs_tol=1.e-12)
        r.update(interval=v,decision=decision(r,v))
    common={k:all(r["decision"][k]["passed"] for r in reports.values()) for k in MATCHES}
    assert sum(common.values())<=1
    return dict(terms=list(TERMS),cells=list(CELLS),bootstrap=metadata,panels=reports,common=common)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("keep assertions enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT)
    print(json.dumps(analyze(parser.parse_args().data),allow_nan=False,sort_keys=True))
