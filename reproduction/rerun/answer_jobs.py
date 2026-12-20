"""Conditional one-page answer extension after document localization. Print unless --run is set."""
import argparse,os,subprocess,sys,shlex
from pathlib import Path
from . import long_answers as qa
from .inputs import check_modules,check_inputs,prepare,environment


def args(key,mode):
    return ['document_answer.py','--cache','cache/snapshots','--out',key,'--mode',mode]


def run(work,stage,execute=False,limit=qa.LIMIT):
    check_modules()
    if not 0<limit<=qa.LIMIT:raise ValueError('budget')
    dev=stage=='dev'
    key=qa.JOBS[int(not dev)]
    if not execute:
        if dev:print('python -B -u',shlex.join(args(key,'dev')))
        else:
            print('Execute at most one branch after the preflight and one-hour budget check.')
            for mode in qa.d.MODES:print('python -B -u',shlex.join(args(key,mode)))
        return
    os.umask(0o077)
    work=prepare(work)
    check_inputs(work,['pages','3b'])
    if (work/key).exists():raise FileExistsError(work/key)
    qa.sample(work)
    dest=work/qa.DRAW.name
    if dest.is_symlink():raise ValueError('sample path')
    if not dest.exists():
        with dest.open('xb') as f:f.write(qa.DRAW.read_bytes())
    assert qa.digest(dest)==qa.HASH
    if dev:
        qa.source.combined(work)
        mode='dev'
    else:
        plan=qa.decision(work,limit)
        print(plan,flush=True)
        mode=plan['mode']
        if mode is None:raise RuntimeError('neither branch fits')
    call=args(key,mode)
    print('python -B -u',shlex.join(call),flush=True)
    subprocess.run([sys.executable,'-B','-u',*call],cwd=work,env=environment(),
                   timeout=240 if dev else limit,check=True)
    _,z=qa.generate(work,key,limit=limit)
    print(z['counts'],z['reads'],z['probe'])
    if dev:print(qa.decision(work,limit))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('dev','measure'))
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--limit',type=int,default=qa.LIMIT)
    p.add_argument('--run',action='store_true')
    opt=p.parse_args()
    run(opt.work,opt.stage,opt.run,opt.limit)
