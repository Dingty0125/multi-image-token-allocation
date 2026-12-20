"""Count unseen, text-matched pairs before obtaining any model predictions."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import json
from photo_match_design import clean,choose,code,digest,photo_groups,single


def inputs(base):
    src=[(Path(base)/d/"index.json").read_bytes() for d in ("photo_data","photo_audit")]
    meta,audit=map(json.loads,src)
    assert audit["index"]==sha256(src[0]).hexdigest()
    familiar,_=photo_groups(meta,audit)
    other,_=single(meta,audit,familiar)
    assert len(familiar)==152 and len(other)==157
    prior=[x for _,r in familiar+other for x in r]
    oldid={x["uid"] for x in prior}
    forbid={clean(x["q"]) for x in prior}
    assert len(oldid)==618
    info=audit["photos"]
    raw={info[x]["sha"] for x in oldid}
    rgb={info[x]["rgb"] for x in oldid}
    f=Counter(v["rgb"] for v in info.values())
    allowed={uid for uid,d in info.items() if uid not in oldid and d["sha"] not in raw and
            d["rgb"] not in rgb and f[d["rgb"]]==1 and d["exif"] in (0,1)}
    groups=defaultdict(list)
    for i,row in meta["questions"].items():
        a=clean(row["label"])
        q=clean(row["q"])
        if not a or not q or q in forbid or str(row["image"]) not in allowed:continue
        votes=[clean(t) for t in row["answers"]]
        if votes.count(a)<5:continue
        groups[row["q"]].append((int(i),row,a,set(votes)-{""}))
    official={tuple(sorted(p)) for p in meta["paired"]}
    photos=meta["photos"]
    count=Counter(indexed=len(photos),seen=len(oldid),eligible_images=len(allowed),
                  prior_questions=len(forbid),texts=len(groups),questions=sum(map(len,groups.values())))
    events=[]
    for q,lst in groups.items():
        for x,y in combinations(sorted(lst),2):
            i,j=x[0],y[0]
            left,right=str(x[1]["image"]),str(y[1]["image"])
            if left==right or (i,j) in official or x[2]==y[2]:continue
            count["distinct_nonofficial"]+=1
            text=q+" "+x[2]+" "+y[2]
            opts=[choose(photos[a],photos[b],meta["names"],text) for a,b in ((left,right),(right,left))]
            num=sum(t is not None for t in opts)
            if not num:continue
            dis=x[3].isdisjoint(y[3])
            rows=[dict(r[1],**(opt or {}),qid=r[0],disjoint=dis,uid=a,
                   file=photos[a]["file"],digest=info[a]["sha"])
                  for a,r,opt in zip([left,right],[x,y],opts)]
            events.append((code("text-match-261219",i,j),rows,num,dis))
    assert len({k for k,*_ in events})==len(events)
    return sorted(events),dict(count)


def select(events,two=True,strict=True):
    chosen=[]
    used=set()
    seen=set()
    tally=Counter()
    for k,r,n,d in events:
        if (two and n!=2) or (strict and not d):continue
        tally["candidates"]+=1
        text=clean(r[0]["q"])
        ids={a["uid"] for a in r}
        if text in seen or used&ids:continue
        chosen.append((k,r))
        used.update(ids)
        seen.add(text)
        tally["two" if n==2 else "one"]+=1
        tally["disjoint"]+=d
        tally["requests"]+=4*n
        tally["pairs"]+=1
    assert len(seen)==len(chosen)==len(used)//2
    return chosen,dict(tally)
