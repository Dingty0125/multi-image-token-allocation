"""Count disjoint remaining prompts without model outputs or prior results."""
from pathlib import Path
import json
from text_match_pairs import inputs,select,clean,digest
from photo_match_design import photo_groups,single

def inventory(base):
    candidates,pool=inputs(base)
    previous,c=select(candidates)
    assert c["pairs"]==226 and digest(previous)=="4d51d6bbec9bc11ca781f9697a4182558b0940caaaf45c379ef95e7619151e41"
    meta=json.loads((Path(base)/"photo_data/index.json").read_bytes())
    index=json.loads((Path(base)/"photo_audit/index.json").read_bytes())
    audit=index["photos"]
    old,_=photo_groups(meta,index)
    new,_=single(meta,index,old)
    prior=previous+old+new
    known=[a for _,p in prior for a in p]
    used={a["uid"] for a in known}
    asked={clean(a["q"]) for a in known}
    assert len(used)==1070 and len(asked)==533
    left=[(k,r,n,d) for k,r,n,d in candidates if d and clean(r[0]["q"]) not in asked and
          all(a["uid"] not in used for a in r)]
    assert all(n==1 for k,r,n,d in left)
    chosen,stats=select(left,False,True)
    eligible=[a for _,p in chosen for a in p]
    fresh={a["uid"] for a in eligible}
    questions={clean(a["q"]) for a in eligible}
    assert len(fresh)==2*len(questions)==len(eligible) and not used&fresh and not asked&questions
    for key in ("sha","rgb"):
        assert not ({audit[a][key] for a in used}&{audit[a][key] for a in fresh})
    def six(row):
        return sum(clean(t)==clean(row["label"]) for t in row["answers"])>=6
    vocabulary={a["query"] for a in eligible if "query" in a}
    old_others={a["q"] for a in meta["questions"].values() if str(a["image"]) in used}
    return chosen,dict(previous=len(used),base_questions=len(asked),**stats,images=len(fresh),
        cues=len(vocabulary),at_least_six=sum(all(map(six,p)) for _,p in chosen),
        earlier_verbatim=sum(p[0]["q"] in old_others for _,p in chosen),digest=digest(chosen))

if __name__=="__main__":
    print(json.dumps(inventory("private")[1],indent=2))
