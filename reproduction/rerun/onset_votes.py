"""Extract counts of matching nonempty annotator answers on both photo grids."""
from pathlib import Path
import argparse
import os
from . import score as source, onset_history as history

FILE="onset_votes.json.gz"


def generate(work,key):
    grid=source.generate(work,key)
    ordered,_,_=source.inventory(work,"photo","eval")
    groups={u:i for i,u in enumerate(sorted(uid for uid,_ in ordered))}
    assert len(groups)==len(ordered)==grid["groups"]==136 and key in source.PHOTO
    out=[]
    for index,(uid,images) in enumerate(ordered):
        group=groups[uid]
        raw=source.read(source.item(work,key,index))
        assert raw["key"]==uid and len(raw["orders"])==len(images)==2
        answers=[[source.clean(x) for x in r["answers"]] for r in images]
        assert all(len(c)==10 and c.count(source.clean(r["label"]))>=5
                   for c,r in zip(answers,images,strict=True))
        disjoint=not (set(answers[0]) & set(answers[1]) - {""})
        assert all(r["disjoint"]==disjoint for r in images)
        for view,record in enumerate(raw["orders"]):
            assert view==record["flip"] and len(record["cases"])==7
            for prompt,case in enumerate(record["cases"][:4]):
                pos=8*group+4*view+prompt
                old=grid["examples"][pos]
                j=old["annotated"]^view
                assert tuple(old[k] for k in history.KEY)==(group,view,prompt)
                assert j==((prompt//2)^(prompt%2))
                a={"group":group,"display":view,"iteration":prompt,"disjoint":int(disjoint)}
                data=case["answers"]
                assert data["all"][::4]==data["text"][::4]
                for k,name,existing in (("all","P","whole_prefix"),("text","Q","score")):
                    assert len(data[k])==9
                    a[name]=[]
                    for c,entry in enumerate(data[k]):
                        t=source.clean(entry["pred"])
                        count=answers[j].count(t) if t else 0
                        z=source.score("photo",entry["pred"],images[j])
                        assert old[existing][c]==z["correct"] and z["count"]==count
                        assert z["consensus"]==min(10,3*count)/10
                        if name=="Q":
                            assert old["consensus"][c]==z["consensus"]
                        a[name].append(count)
                out.append(a)
    out.sort(key=lambda r:tuple(r[k] for k in history.KEY))
    assert len(out)==1088 and sum(x["disjoint"] for x in out)==74*8
    return dict(grid_sha256=history.digest(grid),examples=out)


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,default=Path("work"))
    p.add_argument("--output",type=Path)
    p.add_argument("--require-identical",action="store_true")
    a=p.parse_args()
    os.umask(0o077)
    dest=a.output or a.work/"graded"
    if dest.resolve()==history.DATA.resolve():raise ValueError("use a separate output directory")
    source.check_modules()
    result={k:generate(a.work,k) for k in source.PHOTO}
    if a.require_identical:
        assert result==history.read(history.DATA/FILE)
    source.store_grade(result,dest/FILE)
    print("Verified",sum(len(t["examples"]) for t in result.values()),"photo requests")


if __name__=="__main__":main()
