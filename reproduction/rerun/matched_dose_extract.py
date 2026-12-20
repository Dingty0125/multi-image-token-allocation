"""Attach the selected first suffix query's three log masses to each recorded probe hash."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from . import matched_dose_check as raw
from .score import store_grade


def extract(root,data):
    checked=[]
    assert len(data)==4220
    for g in range(693):
        b=raw.read(raw.item(root,"dseval7",g))
        assert len(b["displays"])==2
        for display,v in enumerate(b["displays"]):
            assert v["flip"]==display and len(v["passes"])==1
            for i,r in enumerate(v["passes"][0]["rows"]):
                x=data[len(checked)]
                assert (x["group"],x["display"],x["iteration"])==(g,display,i)
                scores=raw.check_signal(v["signal"][i//2])
                slot=raw.direction(scores,i%2)
                assert slot==x["slot"] and scores==x["preview"]
                probe=r["probe"]
                h=raw.shifts(probe,r["suffix"])
                h.pop("rounded_zeros")
                assert all(x[k]==v for k,v in h.items())
                blob=base64.b64decode(probe["body"],validate=True)
                digest=hashlib.sha256(blob).hexdigest()
                assert digest==x["patch"]
                # Round-trip every first-query byte with explicit flat offsets.
                stride=24*x["queries"]
                base=slot*28*stride
                payload=b"".join(blob[j:j+24] for j in range(base,base+28*stride,stride))
                direct=np.frombuffer(blob,dtype="<f8").reshape(2,28,x["queries"],3)
                assert len(payload)==672 and direct[slot,:,0,:].tobytes()==payload
                checked.append([digest,base64.b64encode(payload).decode("ascii")])
    assert len(checked)==len(data)
    return dict(version="first-28x3-v2",records=checked)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("data",type=Path)
    args=parser.parse_args()
    from .matched_dose_evidence import require
    require(args.work,"dseval7")
    folder=args.data/"matched_dose"
    x=json.loads(gzip.decompress((folder/"dseval7.json.gz").read_bytes()))
    assert x["name"]=="dseval7"
    artifact=extract(args.work,x["examples"])
    path=folder/"first.json.gz"
    store_grade(artifact,path)
    assert json.loads(gzip.decompress(path.read_bytes()))==artifact
    print(len(artifact["records"]),hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
