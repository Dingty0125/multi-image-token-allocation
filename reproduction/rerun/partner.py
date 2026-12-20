"""Rebuild the finite feature summaries, checking archives, orientations, slots and all replay links."""
from hashlib import sha256
from pathlib import Path
import argparse,json,re,struct,os,math
from .score import read,digest,item,plan,checked,store_grade,inventory
from analysis import partner as summary

GRID=sha256(struct.pack('<6q',1,48,32,1,48,32)).hexdigest()


def sha(h):
    assert isinstance(h,str) and re.fullmatch('[0-9a-f]{64}',h)


def link(r,slot,a):
    assert set(r)==set(summary.MODES) and slot in (0,1)
    rows={}
    for k,x in r.items():
        sha(x['left'])
        sha(x['right'])
        assert x['same'] is (x['left']==x['right'])
        y={name:v for name,v in x.items() if name not in ('left','right')}
        summary.check(y)
        rows[k]=y
    assert r['layout']['left']==a['separate'][slot]
    assert r['layout']['right']==r['partner']['left']==a['joint'][slot]
    assert r['partner']['right']==r['slots'][('left','right')[slot]]
    return rows


def block(u,v,dev):
    a,b=[g['meta'] for g in v['galleries']]
    assert a['separate']==v['value']==b['separate'][::-1] and a['joint']==b['joint'][::-1]
    assert len(v['value'])==len(a['joint'])==len(u['comparisons'])==2
    assert u['pair']==a['pixels'] and u['grid']==GRID and u['shape']==[2,3]
    assert u['sites']==summary.SITES and u['dimension']==summary.DIM and u['repeated'] is dev
    assert len(u['ordered_pixels'])==len(u['duplicates'])==2
    for h in [a['pixels'],b['pixels'],*u['duplicates'],*u['ordered_pixels']]:sha(h)
    if len(set(u['ordered_pixels']))==2:
        assert len(set([a['pixels'],b['pixels'],*u['duplicates']]))==4
    else:
        assert len(set([a['pixels'],b['pixels'],*u['duplicates']]))==1
    for q in ('setup','seconds'):assert math.isfinite(u[q]) and u[q]>0
    return [link(x,k,a) for k,x in enumerate(u['comparisons'])]


def generate(work,key):
    assert key in summary.KEYS
    for job in plan([key]):checked(job,work)
    s=read(work/key/'spec.json')
    dev=key==summary.KEYS[0]
    src='ezsm3' if dev else 'eztrain3'
    prev=read(work/src/'spec.json')
    assert s['source']==src and s['origin']==digest(work/src/'spec.json')
    assert s['versions']==prev['versions'] and s['model']==prev['model']=='3b'
    assert s['dataset']==prev['dataset']=='cord' and s['smoke'] is dev and prev['smoke'] is dev
    assert s['split']==prev['split']==('dev' if dev else 'train')
    assert s['questions']==0 and s['dtype']=='bfloat16' and s['grid']==[1,48,32]
    assert s['backend']=='sdpa' and s['modes']==list(summary.MODES)
    assert prev['sources'].items()<=s['sources'].items() and set(s['sources'])-set(prev['sources'])=={'partner_run.py'}
    pairs,stats,index=inventory(work,'cord',s['split'])
    if dev:pairs=pairs[:1]
    assert s['stats']==stats==prev['stats'] and s['index']==index==prev['index']
    assert len(pairs)==s['blocks']==prev['blocks']==(1 if dev else 186)
    assert s['images']==2*len(pairs)==len({x['uid'] for _,pair in pairs for x in pair})
    order={uid:j for j,uid in enumerate(sorted(x for x,_ in pairs))}
    assert len(order)==len(pairs)
    obs=[]
    for i,(uid,pair) in enumerate(pairs):
        u=read(item(work,key,i))
        v=read(item(work,src,i))
        assert u['key']==v['key']==uid and u['uids']==v['uids']==[x['uid'] for x in pair]
        assert u['parent']==digest(item(work,src,i))
        for k,m in enumerate(block(u,v,dev)):obs.append(dict(pair=order[uid],slot=k,**m))
    return summary.validate(dict(key=key,pairs=len(pairs),sites=summary.SITES,dimension=summary.DIM,
                                 observations=sorted(obs,key=lambda x:(x['pair'],x['slot']))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=summary.KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    for key in args.keys:
        z=generate(args.work,key)
        path=args.work/'graded'/'partner'/(key+'.json.gz')
        store_grade(z,path)
        assert z==summary.read(path)
        if args.require_identical:assert z==summary.read(summary.DATA/path.name)
        print(json.dumps(summary.report(z),indent=2,allow_nan=False))

