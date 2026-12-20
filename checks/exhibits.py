"""Regenerate every display in a temporary directory and compare it with the recorded exhibits.

The inputs are both anonymous request-level data and recorded summaries. This is
a check of the displays, separate from replay of the statistical analyses.
"""
import argparse
from pathlib import Path
from math import isclose
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT/"figures"
HASHES = json.loads((ROOT/"checks/chart-hashes.json").read_bytes())
from hashlib import sha256
GRAPHICS = ("controls", "widths", "membership", "prefix", "orientations", "fetch-layout", "onset", "query-roles", "target-pairs", "suffix-menu")
PLOTS = ["gen_fig1_controls", "gen_fig2_widths", "gen_fig3_membership", "gen_fig4_prefix", "gen_fig5_orientations", "gen_fig6_fetch", "gen_fig7_onset", "gen_fig8_roles", "gen_fig9_targets", "gen_fig10_mass11"]


def compare(x, y, here):
    if isinstance(x, dict):
        assert type(y) is dict and x.keys()==y.keys(), here
        for k,v in x.items():
            compare(v,y[k],here+"/"+k)
    elif isinstance(x, list):
        assert type(y) is list and len(x)==len(y), here
        for i,v in enumerate(x):
            compare(v,y[i],here+"/"+str(i))
    elif isinstance(x, float):
        assert isinstance(y,(int,float)) and isclose(x,y,abs_tol=1e-12,rel_tol=1e-12), here
    else:
        assert type(x) is type(y) and x==y, here


def files(root,suffix):
    return {p.stem:p for p in root.glob("*."+suffix)}


def run(cmd,cwd,env):
    x=subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if x.returncode:
        sys.stderr.write(x.stdout+x.stderr)
        raise RuntimeError(cmd)


def rows():
    records={}
    for src in sorted((FIG/"inputs").glob("*-tables.json")):
        for name,entry in json.loads(src.read_bytes()).items():
            assert name not in records and entry["evidence"] and entry["rows"], name
            records[name]=(src,entry)
    assert set(records)==set(files(FIG/"tables","tex"))
    for name,(src,entry) in records.items():
        f=FIG/"tables"/(name+".tex")
        body=f.read_text().split(r"\midrule",1)[1].split(r"\bottomrule",1)[0].strip().splitlines()
        expected=[r if isinstance(r,str) else " & ".join(map(str,r))+r" \\" for r in entry["rows"]]
        assert body==expected,(name,src)
    for name in GRAPHICS:
        file=name+".svg"
        assert sha256((FIG/file).read_bytes()).hexdigest()==HASHES[file],file
    return records


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict-art",action="store_true",help="require identical PDF and SVG bytes from this plotting stack")
    ap.add_argument("--inventory",action="store_true",help="print table sources")
    ap.add_argument("--output",type=Path,help="save the rebuilt tables, PDFs and SVGs in a new directory")
    args=ap.parse_args()
    if args.output and args.output.exists():
        ap.error("choose a new output directory")
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    entries=rows()
    if args.inventory:
        for name,(src,entry) in sorted(entries.items()):
            print(name,src.name,*entry["evidence"])
        return
    env=dict(os.environ)
    for k in ("PYTHONPATH","PYTHONHOME","PYTHONOPTIMIZE"):
        env.pop(k,None)
    env.update(PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        env["MPLCONFIGDIR"]=str(tmp/"matplotlib")
        p=tmp/"figures"
        shutil.copytree(FIG,p,ignore=shutil.ignore_patterns("__pycache__","*.pdf","*.svg","*.tex"))
        shutil.copytree(ROOT/"reproduction",tmp/"reproduction",
                        ignore=shutil.ignore_patterns("__pycache__","*.pyc","work",".git",".venv"))
        for f in (p/"inputs").glob("*.json"):
            if f.stem in {"series","certificate","display-one","access-example","example-prefix","orientations","fetch-layout","onset-illustration","role-illustration"} or f.stem.endswith("-tables"):
                f.unlink()
        cmd=[sys.executable,"-B"]
        scripts=["series",*PLOTS,"main_tables","panels","block_time"]
        scripts+=sorted(t.stem for t in p.glob("*_tables.py") if t.stem!="main_tables")
        for script in scripts:
            run([*cmd,str(p/(script+".py"))],tmp,env)
        generated=files(p/"tables","tex")
        assert set(generated)==set(entries)
        for name,f in generated.items():
            assert f.read_bytes()==(FIG/"tables"/f.name).read_bytes(),name
        inputs=files(FIG/"inputs","json")
        assert inputs.keys()==files(p/"inputs","json").keys()
        for name,f in inputs.items():
            compare(json.loads(f.read_bytes()),json.loads((p/"inputs"/f.name).read_bytes()),name)
        changed=[]
        for name in GRAPHICS:
            for ext in (".pdf",".svg"):
                file=name+ext
                if sha256((p/file).read_bytes()).hexdigest()!=HASHES[file]:
                    changed.append(file)
        if changed:
            print("Plot bytes differ from archived files. Check fonts and library versions.",changed)
            if args.strict_art:
                raise ValueError(changed)
        if args.output:
            args.output.mkdir(parents=True)
            shutil.copytree(p/"tables",args.output/"tables")
            for name in GRAPHICS:
                for ext in (".pdf",".svg"):
                    shutil.copyfile(p/(name+ext),args.output/(name+ext))
    count=sum(isinstance(row,list) for f,x in entries.values() for row in x["rows"])
    print("Rebuilt",len(entries),"table fragments with",count,"rows and",len(GRAPHICS),"plots")
    print("Plot files identical" if not changed else "Plot source values agree, differing graphics bytes reported above")


if __name__=="__main__":
    main()
