"""Recompute enrollment and overlap checks from the two original photo indices."""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys


def inventory(root):
    sys.path.insert(0,str(Path(__file__).resolve().parent/"programs"))
    try:
        from text_factor_inputs import build,encode
        from factor_design import MANIFEST
        from photo_match_design import photo_groups,single
        from polar_design3 import clean,blocked,article
    finally:
        sys.path.pop(0)
    raw,local=build(root)
    assert sha256(encode(raw)).hexdigest()==MANIFEST
    meta,audit=[json.loads((root/d/"index.json").read_bytes()) for d in ("photo_data","photo_audit")]
    pairs,_=photo_groups(meta,audit)
    other,_=single(meta,audit,pairs)
    old=[row for _,p in pairs+other for row in p]
    used={r["uid"] for r in old}
    old_text={clean(r["q"]) for r in old}
    other_questions={r["q"] for r in meta["questions"].values() if str(r["image"]) in used}
    official={j for edge in meta["paired"] for j in edge}
    official_pairs={tuple(sorted(edge)) for edge in meta["paired"]}
    groups=[q["ref"] for q in local["groups"]["text"]]
    sides=[z for pair in groups for z in pair]
    ids={r["uid"] for r in sides}
    texts={clean(r["q"]) for r in sides}
    assert len(used)==618 and len(ids)==len(sides)==452 and not used&ids
    assert len(texts)==len(groups)==226 and not texts&old_text
    assert len({x["qid"] for x in sides})==452
    assert all(x["q"]==y["q"] and tuple(sorted((x["qid"],y["qid"]))) not in official_pairs for x,y in groups)
    for name in ("rgb","sha"):
        assert len({audit["photos"][uid][name] for uid in ids|used})==len(ids|used)
    total=Counter(earlier_images=len(used),earlier_questions=len(old_text),images=len(ids),pairs=len(groups))
    def votes(x):return Counter(clean(t) for t in x["answers"])
    def count(x):return votes(x)[clean(x["label"])]
    by_count=Counter()
    for a,b in groups:
        assert not (set(votes(a))&set(votes(b))- {""})
        total["other_question_on_earlier_image"]+=int(a["q"] in other_questions)
        total["both_six"]+=int(min(count(a),count(b))>=6)
        for row in (a,b):
            q=clean(row["label"])
            freq=votes(row)
            assert sum(freq.values())==10 and freq[q]>=5
            by_count[str(freq[q])]+=1
            total["tied_vote"]+=int(sum(n==freq[q] for n in freq.values())>=2)
            total["official_endpoint"]+=int(row["qid"] in official)
            cue=row["query"]
            assert not any(blocked(cue,clean(x["label"])) for x in (a,b))
            minority=set(freq)-{q,""}
            total["vocabulary_overlap"]+=int(any(blocked(cue,s) for s in minority))
            total["rendered_match"]+=int(clean(article(cue)) in minority)
    return dict(selection=local["selected"],pool=local["counts"],eligibility=dict(total),
                votes=dict(sorted(by_count.items())),rendered=len({p for _,r in raw["groups"]["text"] for p in r["prompts"]}),
                digest=MANIFEST)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(inventory(args.work),indent=2,sort_keys=True))
