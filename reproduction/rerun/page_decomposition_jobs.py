"""Recreate the independent page mask and boost experiment.

Without --run only prints the command. The complete history of native readers
is needed for a raw replication. Replaying the included grades needs no GPU.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import math
import shutil
import os
import shlex
import subprocess
import sys

from .inputs import check_inputs, prepare, environment
from .jobs import checked, registry

KEYS = ("dcsm7", "dceval7")
ORIGINAL_LIMIT = (900, 6300)


def command(name):
    if name not in KEYS:
        raise ValueError(name)
    dev = name == "dcsm7"
    args = [sys.executable, "-B", "-u", "decomposed_page_run.py",
            "--cache", "cache/snapshots", "--out", name,
            "--offset", "0", "--limit", str(int(dev))]
    if dev:
        args.append("--smoke")
    return args + ["--source", "mpp"+name[2:]]


def _resource_limits(setup, prepared, stress, size):
    if not all(math.isfinite(x) and x > 0 for x in (setup, prepared, stress, size)):
        raise ValueError("invalid development reading")
    projected = math.ceil(180 + 1.25 * (setup + 184 * prepared + 831 * stress))
    disk = max(3 * 2**30, 2**30 + 6 * 831 * size)
    if projected > ORIGINAL_LIMIT[1]:
        raise RuntimeError("development projection exceeds the evaluation limit")
    return dict(projected=projected, disk_min=disk)


def development(work):
    """Rebuild the calibration and check the original resource projection."""
    from .decomposed_page_check import recover
    records, rows, proofs = recover(work, "dcsm7")
    assert not records and len(rows) == 1 and len(proofs) == 36
    assert min(p["cos"] for p in proofs) > .99
    directory = work / "dcsm7"
    log = work / "dcsm7.log"
    lines = log.read_text().splitlines()
    header, block = [json.loads(line) for line in lines if line.startswith("{")]
    assert lines.count("COMPLETE") == 1
    assert header["manifest"] == sha256((directory/"spec.json").read_bytes()).hexdigest()
    assert block["sha"] == sha256((directory/"0000.json").read_bytes()).hexdigest()
    assert block["block"] == block["blocks"] == block["processed"] == 1
    assert block["displays"] == 1 and block["total"] == rows[0]["total"]
    assert 0 < block["allocated"] <= block["reserved"] < .9 * block["total"]
    assert block["free"] * 10 >= block["total"]
    size = log.stat().st_size + sum(p.stat().st_size for p in directory.iterdir())
    limits = _resource_limits(header["setup"], rows[0]["prepared"], rows[0]["stress"], size)
    if shutil.disk_usage(work).free < limits["disk_min"]:
        raise RuntimeError("insufficient free disk for evaluation")
    return limits


def admission(work):
    """Repeat CPU mask and token checks before permitting the full reading."""
    if not __debug__:
        raise RuntimeError("enable assertions")
    limits = development(work)
    env = dict(environment(), CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(work.resolve()))
    for module, names, field, count in (
        ("mass", [], "checks", 2916), ("tokens", ["dcsm7"], "checked", 36)
    ):
        src = Path(__file__).resolve().parent / ("check_decomposed_page_" + module + ".py")
        job = subprocess.run([sys.executable, "-B", str(src), *names], cwd=work, env=env,
                             check=True, stdout=subprocess.PIPE)
        report = json.loads(job.stdout)
        assert report[field] == count
        if module == "tokens":
            assert report["name"] == "dcsm7"
        else:
            assert report["orders"] == 27 and 0 <= report["max_error"] < 1.e-8
    print(json.dumps(limits, sort_keys=True), flush=True)


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=KEYS)
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--run", action="store_true")
    opt = p.parse_args()
    i = KEYS.index(opt.name)
    args = command(opt.name)
    print(shlex.join(args), flush=True)
    if not opt.run:
        return
    os.umask(0o077)
    work = prepare(opt.work)
    if (work / opt.name).exists():
        raise FileExistsError(opt.name)
    check_inputs(work, ["pages", "7b"])
    checked(registry()[args[-1]], work)
    if i == 1:
        checked(registry()["mppeval3"], work)
        for key in ("dcsm7", "qaeval7", "qbeval7", "hpeval7"):
            if not (work / key / "spec.json").is_file():
                raise FileNotFoundError(key)
        if not (work / "dcsm7.finished").is_file():
            raise FileNotFoundError("dcsm7.finished")
        admission(work)
    marker = work / (opt.name + ".finished")
    if marker.exists():
        raise FileExistsError(marker)
    if shutil.disk_usage(work).free < 3 * 2**30:
        raise RuntimeError("less than 3 GiB available")
    log = work / (opt.name + ".log")
    print("Worker log", log, flush=True)
    with log.open("xb") as stream:
        subprocess.run(args, cwd=work, check=True, timeout=ORIGINAL_LIMIT[i] - 2,
                       stdout=stream, stderr=subprocess.STDOUT, env=environment())
    with marker.open("x") as f:
        f.write(opt.name + "\n")


if __name__ == "__main__":
    main()
