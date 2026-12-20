"""Checks for matched-dose model reruns. Keep these outside the study grade files."""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .inputs import MODULES, check_modules, environment

ALLOWED = {"dsdev7":584, "dseval7":7200}
FIXTURE = ".matched-dose-fixture.json"


def sha(p):
    assert p.is_file() and not p.is_symlink()
    return sha256(p.read_bytes()).hexdigest()


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing real file {path.name}")
    return json.loads(path.read_bytes())


def save(path,data):
    body=json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n"
    if path.exists():
        if read(path)!=data:
            raise FileExistsError(path)
    else:
        with path.open("x") as stream:
            stream.write(body)
    assert read(path)==data


def identity(work):
    check_modules()
    # Both stages use the same small files that determine the panel and
    # template. The launcher and tokenizer also recheck the large inputs.
    for k,digest in MODULES.items():
        assert sha(work/Path(k).relative_to("programs"))==digest
    files=["pheval7/spec.json","fill-requests.json","factor-requests.json","hint-requests.json"]
    result={k:sha(work/k) for k in files}
    result["programs"]=sha256(json.dumps(MODULES,sort_keys=True).encode()).hexdigest()
    return result


def seal_fixture(work,stdout):
    lines=stdout.decode("utf8").splitlines()
    assert lines[-1]=="OK"
    assert any(line.startswith("PAIRED ") and "'rows': 180" in line and "'exchanged': 180" in line for line in lines)
    assert any(line.startswith("ONE ") and "'rows': 72" in line for line in lines)
    receipt=work/".matched-dose-fixture.log"
    if receipt.exists():
        assert sha(receipt)==sha256(stdout).hexdigest()
    else:
        with receipt.open("xb") as stream:
            stream.write(stdout)
    save(work/FIXTURE,dict(fingerprint=identity(work),output=sha(receipt)))


def fixture(work):
    assert read(work/FIXTURE)==dict(fingerprint=identity(work),output=sha(work/".matched-dose-fixture.log"))


def validate_log(work,key):
    limit=ALLOWED[key]
    lines=(work/(key+".log")).read_text().splitlines()
    assert len([x for x in lines if x.startswith("ACTIVE_START ")])==1
    assert len([x for x in lines if x.startswith("ACTIVE_STOP ")])==1
    assert lines.count("COMPLETE")==1 and lines[-2]=="COMPLETE"
    begin,a=lines[0].split()
    stop,b,code=lines[-1].split()
    assert (begin,stop,code)==("ACTIVE_START","ACTIVE_STOP","0")
    elapsed=int(b)-int(a)
    assert 0<elapsed<=limit*10**9
    root=work/key
    spec=read(root/"spec.json")
    rows=[json.loads(v) for v in lines if v.startswith("{")]
    boot,*blocks=rows
    assert boot["manifest"]==sha(root/"spec.json") and boot["setup"]>0
    assert len(blocks)==spec["blocks"]==(1 if key=="dsdev7" else 693)
    processed=0
    previous=0.
    for i,v in enumerate(blocks):
        path=root/f"{i:04d}.json"
        assert v["block"]==i+1 and v["blocks"]==len(blocks) and v["sha"]==sha(path)
        assert all(z["memory"]["total"]==v["total"] for x in read(path)["displays"] for z in x["passes"])
        assert 0<v["allocated"]<=v["reserved"]<.9*v["total"] and v["free"]>.1*v["total"]
        assert v["requests"]==(8 if i<136 or 293<=i<519 else 4)
        processed+=v["requests"]
        assert v["processed"]==processed and 0<v["seconds"]<=v["elapsed"]-previous+1.e-6
        assert previous<v["elapsed"] and v["remaining"]==round(v["elapsed"]/processed*(spec["requests"]-processed))
        previous=v["elapsed"]
    assert processed==spec["requests"]==(8 if key=="dsdev7" else 4220)
    assert boot["setup"]+previous <= elapsed/1.e9
    return dict(start_ns=int(a),stop_ns=int(b),wall_seconds=math.ceil(elapsed/1.e9),
                log=sha(work/(key+".log")),outputs=processed,
                free_min=min(v["free"] for v in blocks),reserved=max(v["reserved"] for v in blocks))


def run_worker(task,work):
    fixture(work)
    key=task.key
    assert task.program=="matched_dose_run" and key in ALLOWED
    if key=="dseval7":
        require(work,"dsdev7",tokens=True)
    log=work/(key+".log")
    with log.open("xb") as fp:
        fp.write(f"ACTIVE_START {time.time_ns()}\n".encode())
        fp.flush()
        status=-1
        try:
            child=subprocess.run([sys.executable,"-B","-u",*task.command()],env=environment(),cwd=work,
                                 stdout=fp,stderr=subprocess.STDOUT,check=True,timeout=ALLOWED[key]-2)
            status=child.returncode
        finally:
            fp.write(f"ACTIVE_STOP {time.time_ns()} {status}\n".encode())
    timing=validate_log(work,key)
    save(work/("."+key+".clock.json"),dict(clock=timing,fixture=sha(work/FIXTURE)))
    print(json.dumps(timing,sort_keys=True),flush=True)


def require(work,key,tokens=True):
    from .jobs import checked,registry
    if key not in ALLOWED or not __debug__:
        raise RuntimeError("unknown worker or disabled assertions")
    fixture(work)
    stamp=work/("."+key+".json")
    outputs=read(stamp)
    if checked(registry()[key],work)!=outputs:
        raise ValueError("changed outputs "+key)
    clock=read(work/("."+key+".clock.json"))
    assert clock==dict(clock=validate_log(work,key),fixture=sha(work/FIXTURE))
    if key=="dseval7":
        first=require(work,"dsdev7",tokens=True)
        assert first["stop_ns"]<clock["clock"]["start_ns"]
    if tokens:
        token_record=read(work/("."+key+".tokens.json"))
        assert token_record["stamp"]==sha(stamp)
        validate_tokens(work,key,token_record["verification"])
    return clock["clock"]


def validate_tokens(work,key,record):
    assert record["name"]==key and record["checked"]==(360 if key=="dsdev7" else 75960)
    assert record["checked"]==18*record["prompts"]
    expected={key+"/spec.json",*(f"{key}/{i:04d}.json" for i in range(1 if key=="dsdev7" else 693))}
    assert expected<=set(record["files"])
    for name,digest in record["files"].items():
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        # Licensed local caches may share files by a link.
        if name.startswith("cache/snapshots/"):
            assert sha256((work/name).read_bytes()).hexdigest()==digest
        else:
            assert sha(work/name)==digest
    resources=set(record["files"])-expected
    required={"matched_dose_design.py","hint_design.py","factor_design.py","hint-requests.json",
              "factor-requests.json","fill-requests.json","fill8_design.py","photo_match_design.py","polar_design3.py"}
    folder="cache/snapshots/Qwen/Qwen2.5-VL-7B-Instruct/cc594898137f460bfe9f0759e9844b3ce807cfb5/"
    required.update(folder+f for f in ("config.json","generation_config.json","tokenizer.json","tokenizer_config.json"))
    assert required<=resources
    spec=read(work/key/"spec.json")
    assert spec["blocks"]==len(expected)-1
    count=units=caps=last=0
    for i in range(spec["blocks"]):
        for display in read(work/key/f"{i:04d}.json")["displays"]:
            for branch in display["passes"]:
                for row in branch["rows"]:
                    assert len(row["answers"])==18
                    for a in row["answers"]:
                        assert type(a["generated"]) is int and 0<a["generated"]<=24
                        assert type(a["capped"]) is bool and (not a["capped"] or a["generated"]==24)
                        count+=1
                        units+=a["generated"]
                        caps+=int(a["capped"])
                        last+=int(not a["capped"] and a["generated"]==24)
    for k,v in (("checked",count),("decisions",units),("caps",caps),("eos_at_24",last)):
        assert type(record.get(k)) is int and record[k]==v


def seal_tokens(work,key,record):
    validate_tokens(work,key,record)
    save(work/("."+key+".tokens.json"),dict(stamp=sha(work/("."+key+".json")),verification=record))
