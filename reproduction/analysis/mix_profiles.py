"""Replay or propose paired workloads. All comparisons are conditional on the measured grades."""
import json
from argparse import ArgumentParser
from pathlib import Path
from . import mix_common as c, mix_inputs as src

FROZEN='matched-workloads.json'


def propose(root):
    specs,table,_=src.prepare('window',root)
    return c.schedules(table,c.law.strata(specs))


def collect(part,root=src.DATA,proposals=None):
    if not __debug__:raise RuntimeError('enable assertions')
    anchor,base,_=src.prepare('window',root)
    if proposals is None:proposals=json.loads((root/FROZEN).read_bytes())
    cert=c.schedules(base,c.law.strata(anchor),proposals)
    specs,table,_=src.prepare(part,root)
    assert specs==anchor or (part in ('bank','sessions') and
        [''.join(t for i,t in enumerate(v) if i%3!=2) for v in specs]==anchor)
    for target in cert.values():
        x,y=[list(map(c.F,target['binary'][k])) for k in ('x','y')]
        assert c.balance(anchor,x,y)['identical']
    answer=src.report(part,root)
    answer['joint']=c.transfer(specs,table,cert)
    answer['base_signature']=anchor
    answer['frozen']=src.base.digest(proposals)
    if part=='window':
        for k,v in answer['joint'].items():
            t,s=k.split('.')
            q=cert[t][s]['summary']
            assert v['profile_drift']==0
            for name,row in v['cells'].items():
                if t=='gap':assert row['net'][0]==q['point'][name]
                else:assert [q['point'][name+'.'+d] for d in ('over','under')]==row['against'][t]
        answer['objectives']={k:{t:r['summary'] for t,r in cases.items()} for k,cases in cert.items()}
    return answer


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('part',choices=('propose',*src.PARTS))
    p.add_argument('--data',type=Path,default=src.DATA)
    p.add_argument('--workloads',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.part=='propose':
        assert not args.workloads
        result=propose(args.data)
    else:
        supplied=json.loads(args.workloads.read_bytes()) if args.workloads else None
        result=collect(args.part,args.data,supplied)
    with args.out.open('x') as out:json.dump(result,out,allow_nan=False,separators=(',',':'))
