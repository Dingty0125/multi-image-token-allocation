"""Run the synthetic CPU-only identity checks in the prepared offline directory."""
import argparse
from pathlib import Path
import subprocess
import sys
from .inputs import prepare, check_inputs, environment
from .matched_dose_prepare import prepare_matched_dose


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,default=Path("work"))
    args=parser.parse_args()
    root=prepare(args.work)
    check_inputs(root,["photos","7b"])
    prepare_matched_dose(root)
    env=environment()
    env.update(CUDA_VISIBLE_DEVICES="")
    from .matched_dose_evidence import seal_fixture
    child=subprocess.run([sys.executable,"-B","-u","tiny_matched_dose.py","cache/snapshots"],
                   env=env,cwd=root,check=True,stdout=subprocess.PIPE)
    seal_fixture(root,child.stdout)
    print(child.stdout.decode("utf8"),end="")


if __name__=="__main__":
    main()
