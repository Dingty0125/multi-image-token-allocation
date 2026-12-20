"""Validate the measured schedules, adaptive branches, decoder text and layer payloads."""
from argparse import ArgumentParser
from pathlib import Path
import os
from .score import read,checked,check_modules,plan,item,store_grade
from . import sessions
from analysis import session_cost as cost
from analysis.session_inputs import read_file,src
import session_design as d

KEYS=('ctsm3','ctdev3')


def pair(r,seen):
    method=r['method']
    a,b=r['first'],r['second']
    assert not a['reuse']
    flip=method=='Reserve' and a['choice']!=b['choice']
    assert b['reuse']==(method in ('Cached','Wide') or (method=='Reserve' and not flip))
    assert r['visual']==a['visual']+b['visual']==cost.price(method,flip)
    assert a['reader']==(768 if method=='Wide' else 576 if method=='Balanced' else 288 if method=='NewShort' else 384)
    assert b['reader']==(192 if flip else a['reader'])
    for j,t in enumerate((a,b)):
        which=j^r['order']
        assert t['visual']==t['probe']+(0 if t['reuse'] else t['reader'])
        assert not t['words']%2 and t['text']>0
        whole=t['text']+18*int(t['reuse'])
        assert seen.setdefault((which,'text'),whole)==whole
        assert len(t['tokens'])==4 and all(type(v) is int and v>=0 for v in t['tokens'])
        if method in ('Shared','Cached'):
            assert t['choice']==a['choice']
            assert t['probe']==(384 if j==0 else 0)
        if t['score'] is not None:
            assert t['choice']==src.chosen(t['score'],2)
            split=method in ('NewShort','Reserve')
            large=method in ('Shared','Cached')
            assert not large or j==0
            if not large:assert t['probe']==(0 if split and j else 192)
            raw=t['words']+(78 if split and j else 0)
            assert raw>78 and seen.setdefault((which,'n'),raw)==raw
            assert seen.setdefault((which,large,split),t['score'])==t['score']
        else:
            assert t['words']==t['probe']==0
            assert method in ('Wide','Balanced') or (j and method in ('Shared','Cached'))
            if method in ('Wide','Balanced'):assert t['choice'] is None
        if j==0 and method in ('Cached','Reserve'):
            tag=(r['menu'],which,'cached',t['choice'])
            assert seen.setdefault(tag,t['tokens'])==t['tokens']
        # A hit from the two-question timing path must produce the same tokens as this prompt
        # when encountered first under the very same retained mask.
        if method in ('Cached','Reserve') and t['reuse']:
            tag=(r['menu'],which,'cached',t['choice'])
            assert seen.setdefault(tag,t['tokens'])==t['tokens']
        if method=='Wide':assert seen.setdefault((which,'wide'),t['tokens'])==t['tokens']
        if method in ('Short','NewShort','Balanced'):
            assert seen.setdefault((r['menu'],which,method),t['tokens'])==t['tokens']
    signature=(a,b,r['retained'])
    assert seen.setdefault((r['order'],r['menu'],method),signature)==signature
    return dict(**{k:v for k,v in r.items() if k not in ('first','second')},fallback=flip,
                selector_text=a['words']+b['words'],reader_text=a['text']+b['text'])


def generate(work,key):
    if not __debug__:raise RuntimeError('assertions required')
    assert key in KEYS
    check_modules()
    for step in plan([key]):checked(step,work)
    spec=read(work/key/'spec.json')
    dev=spec['smoke']
    cfg=read(work/'cssm3/spec.json')
    for k in ('index','versions','backend','model','eos','revisions'):assert spec[k]==cfg[k]
    assert spec['sources'].keys()==cfg['sources'].keys()|{'session_time.py'}
    assert cfg['sources'].items()<=spec['sources'].items()
    assert tuple(spec['methods'])==d.METHODS==cost.METHODS
    inputs=d.profile_groups(read(work/'mp_data/index.json')['rows'])
    if dev:inputs=inputs[:1]
    assert d.digest(inputs)==spec['order'] and len(inputs)==spec['blocks']
    rows=[];elapsed=0.
    for i,g in enumerate(inputs):
        v=read(item(work,key,i))
        assert v['seconds']>0 and v['group']==d.digest(g) and v['warm']==(i==0)
        elapsed+=v['seconds']
        seen={}
        rows.append([pair(r,seen) for r in v['rows']])
        for m in cost.MENUS:
            for j in (0,1):
                for rep in (0,1):assert d.timed_order(i,m,j,rep)==cost.order(i,m,j,rep)
    totals=cost.process(rows,len(inputs))
    assert sum(totals.values())==spec['sessions']
    audit=dict(key=key,groups=len(inputs),seconds=elapsed,counts=totals,sessions=spec['sessions'])
    return (None if dev else dict(key=key,version=1,rows=rows)),audit


def save(root,obj):
    dst=cost.folder(root)
    store_grade(obj,dst)
    assert read_file(dst)==obj
    return dst


if __name__=='__main__':
    os.umask(0o077)
    p=ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    a=p.parse_args()
    for key in a.keys:
        obj,z=generate(a.work,key)
        print(z)
        if obj:print(save(a.work/'graded',obj))

