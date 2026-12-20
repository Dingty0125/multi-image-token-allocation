"""Recreate one original fixed-prefix menu job in a fresh process.

Without --run only prints the command. The complete history of native readers
is needed for a raw replication. Replaying the included grades needs no GPU.
"""
from pathlib import Path
import argparse
import os
import shlex
import subprocess
import sys

from .inputs import check_inputs, prepare, environment
from .jobs import checked, registry

KEYS = ("qasm7", "qbsm7", "qaeval7", "qbeval7")
ORIGINAL_LIMIT = (900, 900, 5362, 5355)


def command(name):
    if name not in KEYS:
        raise ValueError(name)
    dev = name in KEYS[:2]
    args = [sys.executable, "-B", "-u", "quota_page_run.py",
            "--cache", "cache/snapshots", "--out", name,
            "--offset", "0", "--limit", str(int(dev))]
    if dev:
        args.append("--smoke")
    return args + ["--source", "mpp"+name[2:]]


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
    print("PAGE_MENU_GRID=" + opt.name[1], shlex.join(args), flush=True)
    if not opt.run:
        return
    os.umask(0o077)
    work = prepare(opt.work)
    if (work / opt.name).exists():
        raise FileExistsError(opt.name)
    check_inputs(work, ["pages", "7b"])
    checked(registry()[args[-1]], work)
    if i >= 2:
        checked(registry()["mppeval3"], work)
    for key in KEYS[:i]:
        if not (work / key / "spec.json").is_file():
            raise FileNotFoundError(key)
        if key.endswith("sm7"):
            # A new interpreter per grid prevents retaining the other layout.
            subprocess.run([sys.executable, "-B", "-m", "rerun.quota_page_check",
                            key, "--work", str(work)], check=True,
                           env=dict(environment(), PAGE_MENU_GRID=key[1]))
        else:
            # Do not open A's evaluation answers before both jobs have ended.
            if not (work / (key + ".finished")).is_file():
                raise FileNotFoundError(key + ".finished")
    marker = work / (opt.name + ".finished")
    if marker.exists():
        raise FileExistsError(marker)
    subprocess.run(args, cwd=work, check=True, timeout=ORIGINAL_LIMIT[i] - 2,
                   env=dict(environment(), PAGE_MENU_GRID=opt.name[1]))
    with marker.open("x") as f:
        f.write(opt.name + "\n")


if __name__ == "__main__":
    main()
