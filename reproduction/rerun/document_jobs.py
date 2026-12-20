"""Explicit complete-document input and localization stages. Commands only unless --run is passed."""
from pathlib import Path
import argparse,os,sys,shlex,subprocess
from .inputs import environment,prepare,check_modules,check_inputs
from . import document_scores as trace

COMMANDS={
    'fetch':[('document_source.py --root public-long --phone-github',None)],
    'inventory':[('document_inventory.py --root public-long --out full-pixels.json --workers 3',1400),
                 ('document_check.py --cache cache/snapshots --out full-inputs.json',1300)],
    'dev':[('document_run.py --cache cache/snapshots --out lfsm3 --smoke',360)],
    'shape':[('document_shape.py --cache cache/snapshots --out lfshape3/lfshape3.json',150)],
    'measure':[('document_run.py --cache cache/snapshots --out lfeval3',6500)]}


def go(work,stage,run=False):
    check_modules()
    job=COMMANDS[stage]
    calls=[]
    for s,timeout in job:
        args=shlex.split(s)
        print('python -B -u',shlex.join(args),flush=True)
        calls.append((args,timeout))
    if not run:return
    os.umask(0o077)
    work=prepare(work)
    env=environment()
    if stage in ('inventory','fetch'):env['CUDA_VISIBLE_DEVICES']=''
    if stage!='fetch':
        check_inputs(work,['pages','3b'])
        for t in trace.plan(['aoweval3']):trace.checked(t,work)
    if stage in ('dev','shape','measure'):
        from .document_tables import locked
        locked(work)
        if trace.digest(work/'full-inputs.json')!='82030db5d1da659495f7bf04a23c1a0fe8ece6201edeac40a8e818ade430f77e':
            raise ValueError('different physical input inventory')
    from .document_admission import admit
    if stage=='shape':
        trace.generate(work,'lfsm3')
        (work/'lfshape3').mkdir()
    if stage=='measure':print(admit(work))
    if stage in ('dev','measure'):
        key='lfsm3' if stage=='dev' else 'lfeval3'
        if (work/key).exists():raise FileExistsError(work/key)
    for args,limit in calls:
        subprocess.run([sys.executable,'-B','-u',*args],env=env,cwd=work,timeout=limit,check=True)
    if stage in ('dev','measure'):
        _,z=trace.generate(work,key)
        print(z['counts'],z['timing'],z['checks'],z['prediction'])
        if stage=='dev':
            if any(v['moved'] for r in z['checks'] for v in r['comparisons'].values()):
                print('Original all-ranks condition FAILED. Inspect the records before the separate shape check.')
            else:trace.gate(z)
    if stage=='shape':print(admit(work))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=COMMANDS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--run',action='store_true')
    opt=p.parse_args()
    go(opt.work,opt.stage,opt.run)
