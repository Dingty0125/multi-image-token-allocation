"""Check both paired photo panels by supplying only four raw preview logits per cue."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent
READER="from preview_only import cues; import json,sys; print(json.dumps(cues(json.load(sys.stdin),True)))"


def isolated(logits):
    # A fresh process sees an unlabelled list of pairs of (Yes, No) logit pairs.
    payload=json.dumps(logits,allow_nan=False,separators=(",",":")).encode()
    with TemporaryDirectory() as d:
        name=Path(d)/"preview_only.py"
        name.write_bytes((ROOT/name.name).read_bytes())
        raw=subprocess.check_output([sys.executable,"-IBS","-c",
            "import sys; sys.path.insert(0,'.'); "+READER],input=payload,cwd=d,env={},timeout=60)
        assert list(Path(d).iterdir())==[name]
    return json.loads(raw)


def validate(base,decisions=False):
    def read(s):return json.loads(gzip.decompress((base/(s+".json.gz")).read_bytes()))
    data=read("preview")
    assert {k:len(x) for k,x in data.items()}==dict(prior=544,familiar=544,single=314)
    results={k:isolated(x) for k,x in data.items()}
    if decisions:return results
    # Open each score file only after every prediction has been made.
    out={}
    for key,a,b in (("fmseen7","prior","familiar"),("fmnew7","single","single")):
        doc=read(key)
        assert doc["name"]==key
        rows=doc["examples"]
        assert [r["slot"] for r in rows]==results[a]
        changed=ties=errors=0
        for i,r in enumerate(rows):
            assert i%2==r["iteration"]%2
            for source,tag in ((a,"preview"),(b,"fresh")):
                x,y=[u-v for u,v in data[source][i//2]]
                assert r[tag]==[x,y]
                assert results[source][i]==int(y<x if i%2 else y>x)
            errors+=int(r["annotated"]!=results[a][i])
            ties+=int(r["preview"][0]==r["preview"][1])
            changed+=int(results[a][i]!=results[b][i])
        out[key]=dict(checked=len(rows),changes=changed,misses=errors,ties=ties,
                      slots_sha256=sha256(bytes(results[a])).hexdigest())
    return out


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--choices-only",action="store_true")
    args=p.parse_args()
    print(json.dumps(validate(args.data/"photo_match",args.choices_only),sort_keys=True))
