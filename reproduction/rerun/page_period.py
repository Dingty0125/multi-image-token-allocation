"""Optional post hoc punctuation sensitivity on the two saved page-onset jobs."""
import argparse
import gzip,json
from pathlib import Path
from analysis import page_onset as base
from . import page_onset_check as raw


def trim(s):
    t=s.lower().strip()
    return t.removesuffix(".").rstrip()


def response(text,labels):
    normal=text.lower().strip()
    source=raw.grade(text,labels)
    modified=raw.grade(trim(text),list(map(trim,labels)))
    period=normal.endswith(".")
    one=bool(period and not source["correct"] and raw.grade(trim(text),labels)["correct"])
    return (source["anls"],source["correct"],int(period),int(one),
            modified["anls"],modified["correct"])


def recover(root,key):
    obj,_,_=raw.recover(root,key)
    cohort=raw.selection(raw.read(root/"mp_data/index.json")["rows"],False,0,0)
    records={(row["display"],row["iteration"]):row for row in obj["examples"]}
    result=[]
    d=0
    for j,c in enumerate(cohort):
        block=raw.read(raw.item(root,key,j))
        for g,h in zip(block["galleries"],c["galleries"],strict=True):
            for step,k in enumerate(g["refs"]):
                row=records[d,step]
                labels=h["items"][step]["labels"]
                answers=g["prompts"][k]["answers"]
                scores=[response(z["pred"],labels) for z in answers]
                old,exact,terminal,hit,value,binary=map(list,zip(*scores,strict=True))
                assert len(scores)==18 and old==row["score"] and exact==row["exact"]
                result.append(dict(**{t:row[t] for t in raw.FIELDS},period=terminal,
                                   rescued=hit,score=value,exact=binary))
            d+=1
    assert d==184 and len(result)==834
    result.sort(key=lambda x:tuple(x[k] for k in raw.FIELDS[:3]))
    return result


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--save",type=Path)
    parser.add_argument("--require-identical",action="store_true")
    a=parser.parse_args()
    rows={k:recover(a.work,k) for k in base.KEYS}
    if a.save:raw.store_grade(rows,a.save)
    if a.require_identical:assert rows==json.loads(gzip.decompress((base.DATA/"page_period.json.gz").read_bytes()))
    print("Verified",sum(len(v)*18 for v in rows.values()),"record-level pairs of scores")


if __name__=="__main__":
    main()
