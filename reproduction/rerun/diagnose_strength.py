"""Reproduce the 7B development controls and report numerical differences without printing reference text."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import shlex
import subprocess
import sys
from .inputs import check_inputs,check_modules,prepare,environment
from .jobs import checked,plan,registry
from .native_check import check

ROOT = Path(__file__).resolve().parents[1]
KEY = 'skysm7'
PATHS = ('split-direct','split-math','direct-math','split-nine')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def summarize(records):
    out = {}
    if {(r['f'],r['k'],r['j']) for r in records} != {
            (d,k,i) for d in (0,1) for k in (96,384) for i in range(4)} or len(records)!=16:
        raise ValueError('expected all sixteen display, width and question combinations')
    for name in PATHS:
        cells = []
        for row in records:
            cos,changed = row['data'][name]
            if len(cos)!=9 or len(changed)!=9 or not set(changed)<={0,1}:
                raise ValueError('nine masks required')
            for i,(t,v) in enumerate(zip(cos,changed,strict=True)):
                if not math.isfinite(t) or abs(t)>1.01:
                    raise ValueError('invalid cosine')
                cells.append((t,v,row['f'],row['k'],row['j'],i))
        out[name] = dict(count=len(cells),minimum=min(x[0] for x in cells),
                         different=sum(x[1] for x in cells),
                         below=[list(x) for x in cells if x[0]<=.99])
    return out


def decode(path):
    raw = path.read_text().splitlines()
    if len(raw)!=17 or raw[-1]!='DONE':
        raise ValueError('incomplete first-logit comparison')
    return [json.loads(x) for x in raw[:-1]]


def original(spec):
    d = json.loads(json.dumps(spec))
    assert d.pop('development_control')=='matched_math_and_default'
    assert d['sources'].pop('strength_math.py')==digest(ROOT/'rerun/programs/strength_math.py')
    buf = (json.dumps(d,allow_nan=False,ensure_ascii=False,sort_keys=True)+'\n').encode()
    return sha256(buf).hexdigest()


def join(work,path):
    records = decode(path)
    full = json.loads((work/KEY/'0000.json').read_bytes())
    spec = json.loads((work/KEY/'spec.json').read_bytes())
    summary = check(work,KEY)
    for row in records:
        q = full['galleries'][row['f']]['levels'][int(row['k']==384)]
        assert q['k']==row['k']
        data = q['answers'][row['j']]['anchors']
        for name,ref in [('split-math',data),('split-direct',data['default'])]:
            cos,changed = row['data'][name]
            assert [round(v,8) for v in ref['cos']]==cos
            assert [int(not t) for t in ref['top']]==changed
    return dict(first=summarize(records),full=summary,log=digest(path),original_spec=original(spec),
                matched_spec=digest(work/KEY/'spec.json'),probe=digest(ROOT/'rerun/programs/strength_probe7b.py'))


def command(mode):
    if mode=='probe':
        return ['strength_probe7b.py']
    if mode=='original':
        return ['strength_run.py','--cache','cache/snapshots','--out','skysm7_original',*registry()[KEY].options]
    raise ValueError('unknown diagnostic')


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('probe','original','join','archive'))
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--run',action='store_true')
    p.add_argument('--require-identical',action='store_true')
    opt = p.parse_args()
    if not __debug__:
        raise RuntimeError('enable assertions')
    check_modules()
    work = opt.work.resolve()
    archive = ROOT/'data/strength/development.json'
    if opt.mode in ('join','archive'):
        if opt.run:
            p.error('reading existing diagnostics does not run inference')
        expected = json.loads(archive.read_bytes())
        if digest(ROOT/'rerun/programs/strength_probe7b.py')!=expected['probe']:
            raise ValueError('diagnostic code differs')
        actual = expected if opt.mode=='archive' else join(work,work/'probe7b.log')
        if opt.require_identical and actual!=expected:
            raise ValueError('development diagnostics changed')
        print(json.dumps(actual,indent=2,allow_nan=False))
        return
    if opt.require_identical:
        p.error('use --require-identical with join')
    exe = [sys.executable,'-B','-u',*command(opt.mode)]
    print(shlex.join(exe),flush=True)
    if not opt.run:
        return
    os.umask(0o077)
    check_inputs(work,['receipts','3b','7b'])
    for task in plan(['rksm7','rksm3']):
        checked(task,work)
    prepare(work)
    env = environment()
    env['ARIS_WORK'] = str(work)
    if opt.mode=='original':
        if (work/'skysm7_original').exists():
            raise FileExistsError('original smoke path already exists')
        subprocess.run(exe,cwd=work,env=env,check=True)
    else:
        path = work/'probe7b.log'
        with path.open('x') as log:
            subprocess.run(exe,cwd=work,env=env,stdout=log,check=True)
        print(json.dumps(summarize(decode(path)),indent=2))


if __name__=='__main__':
    main()

