"""Test imports and all supported command lines on CPU in a new temporary directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .inputs import prepare, environment
from .jobs import registry

CHECK = r"""
from pathlib import Path
import argparse,importlib,json,os,sys
import torch,transformers
assert not torch.cuda.is_available()
print('torch',torch.__version__,'transformers',transformers.__version__)
class StopAfterParsing(Exception):
    pass
original = argparse.ArgumentParser.parse_args
def parse(self,*args,**kwargs):
    original(self,*args,**kwargs)
    raise StopAfterParsing
argparse.ArgumentParser.parse_args=parse
groups=json.load(sys.stdin)
size=0
for task,commands in groups.items():
    prog=importlib.import_module(task)
    assert Path(prog.__file__).resolve().parent==Path.cwd()
    for argv in commands:
        sys.argv=argv
        try:
            prog.main()
        except StopAfterParsing:
            size+=1
        else:
            raise RuntimeError('entry did not parse options')
import vtc.engine, vtc.data
assert Path(vtc.data.__file__).resolve().parent==Path.cwd()/'vtc'
assert Path(vtc.engine.__file__).resolve().parent==Path.cwd()/'vtc'
print('CPU import and argument checks',len(groups),'programs',size,'command lines')
"""

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--staging',type=Path)
    a = p.parse_args()
    os.umask(0o077)
    groups = {}
    for task in registry().values():
        groups.setdefault(task.program,[]).append(task.command())
    with tempfile.TemporaryDirectory(dir=a.staging) as sandbox:
        folder = prepare(Path(sandbox))
        env = environment()
        env['CUDA_VISIBLE_DEVICES'] = ''
        subprocess.run([sys.executable,'-B','-c',CHECK],env=env,cwd=folder,
                       text=True,input=json.dumps(groups),check=True)

if __name__=='__main__':
    main()
