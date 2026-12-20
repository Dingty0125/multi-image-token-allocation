"""Link the mask and boost readings to both prior page grids and Hard.

Only verified worker archives are used. Report discrepancies without any text.
Adjacent historical executions never provide missing grades to the new grid.
"""
from collections import Counter
from pathlib import Path
import gzip
import json

import argparse
import subprocess
import sys
import tempfile
from .inputs import HERE, environment
from analysis.hard_page import FIELDS

AGREE = (0,1,3,5,6,8,9,10,16,17)
HISTORICAL = (0,3,5,8,9,10,16,17)
METRICS = ("score","exact","length","cap","first","tie")


def read(path):
    return json.loads(path.read_bytes())


def packet(key,root):
    target = root/("decomposed_page" if key=="dceval7" else "quota_page" if key.startswith("q") else "hard_page")
    return json.loads(gzip.decompress((target/(key+".json.gz")).read_bytes()))["examples"]


def bind(work, root):
    """Rebuild all packets from the supplied raw directories in isolated processes."""
    if not __debug__:raise RuntimeError("enable assertions")
    with tempfile.TemporaryDirectory() as d:
        for name in ("dceval7", "qaeval7", "qbeval7", "hpeval7"):
            mode = name.startswith("q")
            env = environment()
            env.pop("PYTHONPATH", None)
            if mode:env["PAGE_MENU_GRID"] = name[1]
            module = "rerun.quota_page_check" if mode else "rerun.hard_page_check"
            ref = root/("quota_page" if mode else "hard_page")/(name+".json.gz")
            if name == "dceval7":
                module = "rerun.decomposed_page_check"
                ref = root/"decomposed_page"/(name+".json.gz")
            fresh = Path(d)/ref.name
            subprocess.run([sys.executable, "-B", "-m", module, name,
                            "--work", str(work.resolve()), "--save", str(fresh)],
                           check=True, cwd=HERE.parent, env=env, stdout=sys.stderr)
            if json.loads(gzip.decompress(fresh.read_bytes())) != json.loads(gzip.decompress(ref.read_bytes())):
                raise ValueError(name+" grades differ from the active measurement records")


def compare(lhs,rhs,P,root):
    assert lhs=="dceval7" and rhs in ("qaeval7","qbeval7","hpeval7")
    a,b = [read(P/k/"spec.json") for k in (lhs,rhs)]
    for field in ("model","source","versions","dataset","offset","limit","smoke","eos",
                  "index","origin","blocks","galleries","questions","distinct","revisions"):
        assert a[field]==b[field],field
    common = tuple(i for i,(r,t) in enumerate(zip(a["settings"],b["settings"],strict=True)) if r==[*t,384-t[2]])
    assert common=={"qaeval7":tuple(j for j in range(18) if j not in (2,4,7,13)),"qbeval7":AGREE,"hpeval7":HISTORICAL}[rhs]
    errors = Counter()
    units = Counter()
    for i in range(173):
        x,y = [read(P/k/f"{i:04d}.json") for k in (lhs,rhs)]
        assert x["key"]==y["key"]
        for p,q in zip(x["galleries"],y["galleries"],strict=True):
            units["displays"]+=1
            for k in ("entries","metadata","first","keys","pages","refs"):
                if p[k]!=q[k]:errors[k]+=1
            if rhs in ("qaeval7","qbeval7"):
                assert p["plan"]==q["plan"]
                for k in ("cache_bytes","cut","layers","position","prefix","tags","twins"):
                    if p["bank"][k]!=q["bank"][k]:errors[k]+=1
                # Both complete suffix arrays were independently reconstructed.
                # Only the common rows agree. The entire array digests must differ.
                assert p["bank"]["suffix"]!=q["bank"]["suffix"]
            for r,t in zip(p["prompts"],q["prompts"],strict=True):
                units["inputs"]+=1
                for f in ("pack","user_sha","suffix","words"):
                    if r[f]!=t[f]:errors[f]+=1
                for j in common:
                    units["physical"]+=1
                    if r["check"]["active"][j]!=t["check"]["active"][j]:errors["counts"]+=1
                    if r["initial"][j]!=t["initial"][j]:errors["logits"]+=1
                    v,w = r["answers"][j],t["answers"][j]
                    assert v.keys()==w.keys()
                    for f in v:
                        if v[f]!=w[f]:errors["answer_"+f]+=1
    assert units["inputs"]==831 and units["displays"]==184 and units["physical"]==831*len(common)
    for p,q in zip(packet(lhs,root),packet(rhs,root),strict=True):
        assert all(p[k]==q[k] for k in FIELDS)
        units["references"]+=1
        for j in common:
            units["graded"]+=1
            for f in METRICS:
                if p[f][j]!=q[f][j]:errors["grade_"+f]+=1
    assert units["references"]==834 and units["graded"]==834*len(common)
    return dict(names=[lhs,rhs],columns=list(common),units=dict(units),differences=dict(errors))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    pairs=[("dceval7",k) for k in ("qaeval7","qbeval7","hpeval7")]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=Path("work"))
    parser.add_argument("--grades",type=Path)
    opts=parser.parse_args()
    folder=opts.grades if opts.grades else opts.work/"comparison"
    bind(opts.work, folder)
    report=[compare(a,b,opts.work,folder) for a,b in pairs]
    print(json.dumps(report))
    if any(x["differences"] for x in report[:2]):
        raise SystemExit("Use only the new execution. No enlarged envelopes.")
