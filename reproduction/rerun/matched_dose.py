"""Verify completed photo readers, optionally compare to the archived numerical export."""
from pathlib import Path
import argparse
import gzip
import json
from . import matched_dose_check as raw
from .matched_dose_evidence import require
from .score import store_grade
from .inputs import check_modules

DATA=Path(__file__).resolve().parents[1]/"data"/"matched_dose"


def verify(root,name):
    if name=="dseval7":
        from .matched_dose_prepare import attach_grades
        attach_grades(root)
    else:
        require(root,name)
    obj,stats,proofs=raw.recover(root,name)
    if name=="dsdev7":
        assert len(proofs)==180 and min(v["cos"] for v in proofs)>.99
        from math import ceil, fsum
        times=[v for s in stats for v in s["timers"]]
        assert len(times)==24
        projected=ceil(1.4*(3486+fsum(times[:2])+4220*max(times[2:])))+180
        if projected>6800:raise ValueError("projected runtime exceeds 6800 s")
    else:
        projected=None
    calls=sum(len(s["timers"]) for s in stats)
    assert calls==(24 if name=="dsdev7" else 4220)
    assert len(stats)==(4 if name=="dsdev7" else 2)*obj["blocks"]
    return obj,dict(name=name,legacy_violations=sum(v[3][0]>=.0001 for s in stats for v in s["errors"]),
                    normalized_zeros=sum(s["zeros"] for s in stats),pairs=obj["blocks"],requests=len(obj["examples"]),
                    passes=len(stats),one_pass_checks=len(proofs),observer_calls=calls,projected=projected,
                    first_token_changes=sum(not v["top"] for v in proofs))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=raw.NAMES)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--save",type=Path)
    parser.add_argument("--require-identical",action="store_true")
    args=parser.parse_args()
    check_modules()
    data,report=verify(args.work,args.name)
    if args.save or args.require_identical:
        if args.name=="dsdev7":raise ValueError("no development export")
        if args.save:store_grade(data,args.save)
        if args.require_identical:
            assert data==json.loads(gzip.decompress((DATA/(args.name+".json.gz")).read_bytes()))
    print(json.dumps(report,sort_keys=True))
