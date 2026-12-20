"""Matched starts on pairs of photographs, with panels fixed before running the readers."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import math
from polar_design3 import photo_groups, clean, choose, code, request, parse, quota

N=384
LIMIT=24
LEVELS=(36,144,252)
WIDTH=288
ROWS=tuple((start,k,s) for start in "PQ" for k in LEVELS for s in LEVELS)
DIAGONAL=(0,4,8)
TWINS=tuple((j,k) for j in DIAGONAL for k in range(9,18) if ROWS[k][1]==ROWS[j][1])
assert len(TWINS)==9 and len(ROWS)==18
SIZES={"dev":1,"familiar":136,"single":157}


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def single(meta,audit,old):
    """An eligible cue on just one side. Neither old photos nor their questions are reused."""
    photos=meta['photos']
    info=audit['photos']
    assert set(photos)==set(info)
    freq=Counter(row['rgb'] for row in info.values())
    old_ids={r["uid"] for _,pair in old for r in pair}
    old_questions={r["q"] for _,pair in old for r in pair}
    assert len(old_ids)==304 and len(old_questions)==150
    used=set(old_ids)
    counts=Counter()
    out=[]
    for pair in sorted(meta["paired"],key=lambda p:code("replicate-261219",*p)):
        data=[meta["questions"][str(i)] for i in pair]
        question=data[0]["q"]
        if question!=data[1]["q"] or not question.strip() or question in old_questions:continue
        ids=[str(r["image"]) for r in data]
        if ids[0]==ids[1] or any(i in old_ids or freq[info[i]["rgb"]]!=1 or
                             info[i]["exif"] not in (0,1) for i in ids):continue
        counts["eligible_inputs"]+=1
        a,b=[clean(r["label"]) for r in data]
        if not (a and b and a!=b):continue
        counts["distinct_labels"]+=1
        if any(sum(clean(u)==clean(r["label"]) for u in r["answers"])<5 for r in data):continue
        counts["votes"]+=1
        options=[choose(photos[ids[z]],photos[ids[1-z]],meta["names"],question+" "+a+" "+b)
                 for z in (0,1)]
        if sum(v is not None for v in options)!=1:continue
        counts["one_cue"]+=1
        if any(i in used for i in ids):continue
        used.update(ids)
        labels=[{clean(u) for u in r["answers"] if clean(u)} for r in data]
        disjoint=labels[0].isdisjoint(labels[1])
        counts["disjoint_refs"]+=int(disjoint)
        key=code("replicate-261219",*pair)
        block=[dict(r,**(p or {}),qid=i,disjoint=disjoint,uid=u,file=photos[u]["file"],digest=info[u]["sha"])
               for r,p,i,u in zip(data,options,pair,ids,strict=True)]
        out.append((key,block))
    counts["selected"]=len(out)
    counts["unique_questions"]=len({p[0]["q"] for _,p in out})
    assert len(used)==len(old_ids)+2*len(out)
    return out,dict(counts)


def panels(base="."):
    arrays=[];proof={}
    for root in ("photo_data","photo_audit"):
        raw=(Path(base)/root/"index.json").read_bytes()
        arrays.append(json.loads(raw));proof[root]=sha256(raw).hexdigest()
    meta,audit=arrays
    assert audit["index"]==proof["photo_data"] and audit["archive"]==meta["coco"]["files"]["val2017.zip"]
    old,stats=photo_groups(meta,audit)
    new,counts=single(meta,audit,old)
    assert len(old)==152 and len(new)==157 and counts["one_cue"]==196
    rows=[r for _,pair in old+new for r in pair]
    assert len({r["digest"] for r in rows})==len({r["uid"] for r in rows})==len(rows)
    assert len({audit["photos"][r["uid"]]["rgb"] for r in rows})==len(rows)
    groups={"dev":old[:1],"familiar":old[16:],"single":new}
    assert {k:len(v) for k,v in groups.items()}==SIZES
    return groups,dict(inputs=proof,prior=stats,one=counts,pairs={k:digest(v) for k,v in groups.items()})


def prompts(rows):
    assert len(rows)==2
    texts=[request("photo",rows,j,neg) for j in (0,1) if "query" in rows[j] for neg in (0,1)]
    assert len(set(texts))==len(texts) in (2,4)
    assert all(parse(t)[0]=="photo" and parse(t)[2]==i%2 for i,t in enumerate(texts))
    return texts


def target(rows,j,flip):
    cues=[z for z in (0,1) if "query" in rows[z]]
    assert flip in (0,1) and 0<=j<2*len(cues)
    return cues[j//2]^(j%2)^flip


def layout(weights):
    plan=quota(weights)
    pos=[plan[k//36] for _,k,_ in ROWS]
    for (_,k,_),row in zip(ROWS,pos,strict=True):
        assert len(row)==WIDTH and sorted(set(row))==row and 0<=row[0] and row[-1]<2*N
        assert sum(x<N for x in row)==k
    return pos


def preview_masks(weights):
    return [sorted(z*N+i for i in sorted(range(N),key=lambda j:(-row[j],j))[:48])
            for z,row in enumerate(weights)]


def pair_indices(slot):
    if type(slot) is not int or slot not in (0,1):raise ValueError("predicted photo")
    return (4,5,7,8) if slot==0 else (4,3,1,0)


def recipe(order,pre):
    assert sorted(order)==list(range(18))
    actions=[]
    for row,j in enumerate(order):
        start,k,s=ROWS[j]
        use=k if pre and start=="Q" else s
        actions.append((row,use,WIDTH-use))
    return actions


def stopped(ids,gaps,eos,limit=LIMIT):
    assert eos and type(limit) is int and 1<=limit<=LIMIT
    assert all(type(x) is int and x>=0 for x in eos)
    assert 1<=len(ids)<=limit and len(ids)==len(gaps)
    assert all(type(x) is int and x>=0 for x in ids)
    assert all(type(g) in (float,int) and math.isfinite(g) and g>=0 for g in gaps)
    assert not set(ids[:-1]).intersection(eos)
    cap=ids[-1] not in eos
    assert not cap or len(ids)==limit
    return int(cap),int(gaps[0]==0),int(0 in gaps)


def orders(groups, panel):
    """Fix half exchange per pair, independently of displayed image order and all predictions."""
    def ids(pair):
        # Original pair order in the input blocks is fixed by the historical photograph study.
        return [r['qid'] for r in pair]
    def order(tag):
        return sorted(range(len(groups)),key=lambda j:code(tag,*ids(groups[j][1])))
    layout={i:bool(k%2) for k,i in enumerate(order("photo-primary-order"))}
    check=set(order("photo-order-audit")[:16])
    return [(layout[i],i in check) if panel!="dev" else (False,True) for i in range(len(groups))]


def inventory(base="."):
    """Detailed private pre-inference identities. Keep these outside the anonymous data release."""
    import re
    samples,proof=panels(base)
    check=json.loads((Path(base)/"photo_audit/index.json").read_bytes())["photos"]
    metadata=json.loads((Path(base)/"photo_data/index.json").read_bytes())
    old,_=photo_groups(metadata,dict(photos=check))
    def spaces(t):return re.sub(r"\s+"," ",t.strip()).casefold()
    before={spaces(pair[0]["q"]) for _,pair in old}
    after=[spaces(pair[0]["q"]) for _,pair in samples["single"]]
    each={}
    for panel,pairs in samples.items():
        rows=[]
        for (key,pair),(swap,part) in zip(pairs,orders(pairs,panel),strict=True):
            texts=prompts(pair)
            entries=[dict(qid=r["qid"],image=r["uid"],bytes_sha256=r["digest"],rgb=check[r["uid"]]["rgb"],
                          cue=r.get("query")) for r in pair]
            rows.append(dict(key=key,photos=entries,base=pair[0]["q"],text=texts,
                             swapped=swap,subset=part,slots=[[target(pair,j,flip) for j in range(len(texts))]
                                                            for flip in (0,1)]))
        each[panel]=rows
    return dict(index=proof,normalized_repeats=len(after)-len(set(after)),common=len(before.intersection(after)),data=each)
