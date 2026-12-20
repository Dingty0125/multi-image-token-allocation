"""Extract B/O-only comparison predicates from the original sweep for replay.

Usage from this code root:
  python -m rerun.control_projection --work work --dest work/graded/access

The exporter reads joint archives as a trusted projection step. Policy calls
receive only two decoded strings and the task. Never emit prediction strings,
hashes of individual texts, raw identifiers, answer keys, control answers or
grades. The selections use only the prior preview score files.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys
import unicodedata
from analysis.choices import decide
from analysis.control_queries import FIELDS, evidence, text_query, cleaners

sys.path.insert(0,str(Path(__file__).resolve().parent/"programs"))
from fraction_design import schedule,widths
sys.path.pop(0)

SETS={"kheval":("photo","pheval3",136,1088),"kceval":("cord","pceval3",36,288),
      "kdeval":("mp","pages",173,834),"rktrain":("cord","rktrain3",186,1488)}
ORDER=("n1","n2","n3","n4","f1","f2","f3")


def read(path):
    return json.loads(path.read_bytes())


def independent(task,a,b):
    """Alternate formulation using the pinned normalizers on isolated strings."""
    norm,parse=cleaners()
    if task=="mp":
        x,y=a.lower().strip(),b.lower().strip()
        first=last=(x==y, y in ("","none"))
    elif task in ("photo","cord"):
        v,w=(norm(a),norm(b)) if task=="photo" else (parse(a),parse(b))
        first=(v==w,w=="" if task=="photo" else w is None)
        last=(a.strip().casefold()==b.strip().casefold(),not b.strip().casefold())
    else:raise ValueError("domain")
    states=[a==b,*first,*last]
    val=sum((1<<i) for i,k in enumerate(states) if k)
    for field,(match,refuse) in zip(FIELDS,(first,last),strict=True):
        expected=[True,a!=b,not match,not(match or refuse)]
        assert expected==[text_query(val,field,s) for s in ("full","raw","form","safe")]
    return val


def extract(outputs,entry,d,task,tag):
    tab=entry["lookup"]["native" if tag[0]=="n" else "fixed"][d]
    b,o=tab["B"],tab["O"]
    # A second address calculation never sees d as a grade or a target.
    base=7 if tag[0]=="f" else 0
    assert (b,o)==(base,base+3+3*d)
    assert len(outputs)==len(entry["outputs"])
    one,two=outputs[b]["pred"],outputs[o]["pred"]
    bits=evidence(task,one,two)
    assert bits==independent(task,one,two)
    return bits


def build(root,key,choices):
    task,preview,n,total=SETS[key[:-1]]
    folder=root/key
    spec=read(folder/"spec.json")
    assert spec["blocks"]==n and spec["questions"]==total and spec["model"]==key[-1]+"b"
    assert spec["dataset"]==task and spec["backend"]=="math" and not spec["smoke"]
    N=768 if task=="mp" else 384
    settings=[schedule(N,w) for w in widths(N)]
    assert settings==spec["settings"] and settings[-1]["lookup"]["fixed"]==settings[-1]["lookup"]["native"]
    blocks=[folder/f"{i:04d}.json" for i in range(n)]
    assert set(blocks)==set(folder.glob("[0-9]*.json"))
    keys=[read(p)["key"] for p in blocks]
    assert len(set(keys))==n
    slots=choices[preview][0]
    assert len(slots)==total
    rows=[]
    identities=[]
    for g,(id_,path) in enumerate(sorted(zip(keys,blocks,strict=True))):
        src=read(path)
        assert src["key"]==id_
        for h,item in enumerate(src["galleries"]):
            seq=item["levels"]
            assert [x["k"] for x in seq]==list(widths(N))
            for i,group in enumerate(zip(*(u["answers"] for u in seq),strict=True)):
                assert len(group)==4 and len({(u["key"],u["prompt_sha"]) for u in group})==1
                t=len(rows)
                uid=group[0]["key"]
                if task!="mp":assert uid==i and t==g*8+4*h+i
                identities.append((id_,h,uid,group[0]["prompt_sha"]))
                d=slots[t]
                assert d in (0,1)
                bits=[]
                for tag in ORDER:
                    j=int(tag[1])-1
                    vals=group[j]["outputs"]
                    bits.append(extract(vals,settings[j],d,task,tag))
                rows.append([t,g,d,bits])
    assert len(rows)==len(set(identities))==total
    assert {r[1] for r in rows}==set(range(n))
    return dict(name=key,task=task,groups=n,order=list(ORDER),rows=rows),identities


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--work",type=Path,required=True)
    arg.add_argument("--dest",type=Path,required=True)
    arg.add_argument("--data",type=Path,default=Path(__file__).resolve().parents[1]/"data")
    a=arg.parse_args()
    if not __debug__:raise RuntimeError("enable assertions")
    print("Python",sys.version.split()[0],"Unicode",unicodedata.unidata_version)
    choices=decide(a.data)
    a.dest.mkdir(parents=True,exist_ok=True)
    checked=[]
    for base in SETS:
        identity=None
        for r in "37":
            x,names=build(a.work,base+r,choices)
            if identity is not None:assert identity==names
            identity=names
            p=a.dest/(x["name"]+".json.gz")
            checked.append((x,p))
    for x,p in checked:
        if not p.exists():
            with p.open("xb") as out:
                raw=json.dumps(x,separators=(",",":"),allow_nan=False).encode()
                out.write(gzip.compress(raw,compresslevel=9,mtime=0))
        assert json.loads(gzip.decompress(p.read_bytes()))==x
        print(x["name"],len(x["rows"]),len(x["rows"])*7)


if __name__=="__main__":
    main()
