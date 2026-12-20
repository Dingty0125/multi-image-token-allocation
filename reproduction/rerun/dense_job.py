"""Stage or run the single, selected receipt measurement after its two historical grids."""
import argparse
import json
from pathlib import Path
import os
import shlex
import subprocess
import sys
import time
from .dense_check import verify_run,admission,study,store_grade
from .dense_history import histories,selection_check
from .inputs import prepare,check_modules,environment,check_inputs


def runner(mode):
    key="dlsm3" if mode=="dev" else "dlcase3"
    cmd=[sys.executable,"-B","-u","dense_run.py","--cache","cache/snapshots","--out",key]
    if mode=="dev":cmd.append("--smoke")
    return key,cmd


def admit(root):
    meta,timing,_=verify_run(root,True)
    log=json.loads((root/"dlsm3-clock.json").read_text())
    assert log['exit']==0 and log["elapsed"]>=meta["seconds"]>meta["setup"]
    gate=admission(meta,timing,log["elapsed"])
    print(json.dumps(gate))
    assert gate["launchable"]
    return gate["left"]


def main():
    if not __debug__:raise RuntimeError("enable assertions")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("dev","case"))
    ap.add_argument("--work",type=Path,default=Path("work"))
    ap.add_argument("--run",action="store_true")
    a=ap.parse_args()
    check_modules()
    key,cmd=runner(a.stage)
    print(shlex.join(cmd),flush=True)
    if not a.run:return
    os.umask(0o077)
    root=prepare(a.work)
    check_inputs(root,["3b","receipts"])
    if (root/key).exists():raise FileExistsError(key)
    smoke=a.stage=="dev"
    h=histories(root,smoke)
    if smoke:budget=300
    else:
        selection_check(h)
        budget=admit(root)
    with (root/(key+"-clock.json")).open("x") as stamp:
        status=None
        start=time.perf_counter()
        try:
            status=subprocess.run(cmd,env=environment(),cwd=root,timeout=budget-1).returncode
        finally:
            elapsed=time.perf_counter()-start
            json.dump(dict(exit=status,elapsed=elapsed),stamp)
        assert status==0 and elapsed<=budget
    meta,_,obj=verify_run(root,smoke)
    print(json.dumps(meta))
    if smoke:admit(root)
    else:
        store_grade(obj,root/"graded"/"receipts"/study.DATA.name)
        print(json.dumps(study.analyze(obj),allow_nan=False))


if __name__=="__main__":main()
