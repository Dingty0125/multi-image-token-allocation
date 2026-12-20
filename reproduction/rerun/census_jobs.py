"""Run a distinct complete-table job. Without --run only print the local worker command."""
from . import census_records as c
from .inputs import check_modules,check_inputs,prepare,environment
from pathlib import Path
import argparse,os,subprocess,sys,shlex,time


def command(dev):
    name=c.JOBS[int(not dev)]
    return [sys.executable,'-B','-u','document_census.py','--cache','cache/snapshots',
            '--mode','dev' if dev else 'census','--out',name]


def run(work,stage,execute=False):
    assert __debug__ and stage in ('dev','measure')
    check_modules()
    dev=stage=='dev'
    call=command(dev)
    print(shlex.join(call))
    if not execute:return
    os.umask(0o077)
    work=prepare(work)
    check_inputs(work,['pages','3b'])
    key=c.JOBS[int(not dev)]
    log=work/(key+('.dev.log' if dev else '.log'))
    for p in (log,work/key):
        if p.exists() or p.is_symlink():raise FileExistsError(p)
    if dev:
        c.preflight(work)
    else:
        plan=c.decision(work)
        print(plan,flush=True)
        if not plan['eligible']:raise RuntimeError('ineligible timing projection')
    limit=c.DEV_LIMIT if dev else c.LIMIT
    env=environment()
    with log.open('x') as f:
        print('ACTIVE_START',time.time_ns(),file=f,flush=True)
        status=125
        try:
            result=subprocess.run(call,cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT,
                                  timeout=limit-1,check=False)
            status=result.returncode
            result.check_returncode()
        except subprocess.TimeoutExpired:
            status=124
            raise
        finally:
            print('ACTIVE_STOP',time.time_ns(),status,file=f,flush=True)
    _,z=c.generate(work,key)
    print(z['counts'],z['reads'],z['execution'])
    if dev:print(c.decision(work))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('dev','measure'))
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--run',action='store_true')
    opt=p.parse_args()
    run(opt.work,opt.stage,opt.run)
