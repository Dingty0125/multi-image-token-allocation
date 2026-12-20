"""Grade the archived ten-way fixed-mask weight interventions and rederive every coefficient."""
import argparse
import math
import os
from pathlib import Path
from .score import read,plan,checked,digest,item,request,request_choice,inventory,score,store_grade
from analysis import corrections as groups
from correction_design import LABELS,family,weights,fixed,metadata
from observed_design import policy
from mass_design import things
from implicit_design import grade,cases
from polar_design3 import layout


def collect(s,x,f,j,pair,base,prior):
    src=s['dataset']
    chart=src=='charts'
    n=math.prod(base['hw'])
    assert (x['f'],x['j'])==(f,j)
    if chart:
        ref=base['questions'][j]['results'][f]
        old=prior['reads'][2*j+f]
        assert old['row']==pair[j].row and old['flip']==f
        selector=policy(old['weights'],base['weights'][::1-2*f],n)
        assert selector==old['policy'] and selector['original']==ref['masks']['native']
        mask=selector['masks'][0]
        target=j^f
        sel=None
        hist=[old['answers'][k] for k in ('O','C')]
    else:
        ref=base['orders'][f]['prompts'][j]
        old=prior['orders'][f]['cases'][j]
        assert prior['orders'][f]['flip']==base['orders'][f]['flip']==f
        sel=request_choice(request(src,pair,*divmod(j,2)),base['orders'][f]['signals'])
        masks=things(base['weights'][::1-2*f])
        assert masks==prior['orders'][f]['masks']
        mask=masks[8*(1-sel)]
        target=(j//2)^(j%2)^f
        hist=[old['answers']['text'][8-i if not sel else i] for i in (0,1)]
    assert x['ids']==mask and x['picked']==sel
    assert old['user']==x['user']==ref['user'] and old['pack']==x['pack']
    assert set(x['trace'])=={'S','L'}
    values=weights(n,mask,x['trace'])
    meta=metadata(n,mask,values,x['trace'])
    assert meta==x['summary']
    counts=fixed(n,mask)
    length=sum(counts)
    assert length==(n if chart else 288)
    assert set(x['answers'])==set(LABELS) and LABELS[:2]==('O','C')
    rows=[x['answers'][k] for k in LABELS]
    for v in rows:
        assert isinstance(v['pred'],str) and math.isfinite(v['margin']) and v['margin']>=0
        assert 1<=v['generated']<=24 and (not v['capped'] or v['generated']==24)
    steps=max(v['generated'] for v in rows)
    depth,unit={'3b':(36,36864),'7b':(28,57344)}[s['model']]
    assert x['kv']==(length+18)*unit
    check=x['check']
    assert check['layers']==depth and check['verified']==2*depth
    assert check['active']==[counts]*len(rows) and check['hooks']==0
    assert check['steps']==steps and check['cut']==18+length and check['seq']==x['pack']['full_len']-2*n+length
    def mark(v):
        return grade(pair[j],v['pred']) if chart else score(src,v['pred'],pair[target^f])
    a,b=list(map(mark,rows)),list(map(mark,hist))
    drift={'string':[int(h['pred']!=z['pred']) for h,z in zip(hist,rows[:2])]}
    out=dict(request=j,display=f,annotated=target,slot=sel,n=n,counts=counts,drift=drift,
             cross=meta['cross']/meta['removed'],
             cross_fraction=meta['sent']/meta['assigned'] if meta['assigned'] else 0.,
             share=[meta['mass'][k][target]/sum(meta['mass'][k]) for k in LABELS],
             cap=[int(v['capped']) for v in rows],tie=[int(v['margin']==0) for v in rows])
    for k,v in [('score','correct'),('exact','strict')]:
        out[k]=[int(u[v]) for u in a]
        drift[k]=[int(z[v]!=y[v]) for z,y in zip(a[:2],b)]
    if not chart:out['other']=[score(src,v['pred'],pair[1-(target^f)])['correct'] for v in rows]
    return out


def generate(root,key,cache=None):
    if key not in groups.KEYS:raise KeyError(key)
    for t in plan([key]):checked(t,root)
    s=read(root/key/'spec.json')
    src,n,h=groups.COHORTS[key[2]]
    parent=s['source']
    earlier=s['previous']
    chart=src=='charts'
    assert earlier==('obtest'+key[-1] if chart else 'm'+key[2:])
    assert s['labels']==list(LABELS)==list(groups.LABELS) and family(src)==groups.family(chart)
    assert s['dataset']==src and s['max_answer']==24 and s['backend']=='math'
    if chart:
        workload=cases(cache if cache is not None else root/'cache/snapshots','test',0,0)
    else:
        workload=[(k,layout(src),v) for k,v in inventory(root,src,'eval')[0]]
    ids={uid:j for j,uid in enumerate(sorted(k for k,hw,pair in workload))}
    assert len(workload)==s['blocks']==len(ids)==n
    rows=[]
    for i,(uid,hw,pair) in enumerate(workload):
        x,y,z=[read(item(root,k,i)) for k in (key,parent,earlier)]
        assert x['parent']==z['parent']==digest(item(root,parent,i)) and x['prior']==digest(item(root,earlier,i))
        assert x['key']==y['key']==z['key']==uid and x['hw']==list(hw)==y['hw']
        assert x['visual']==z['visual']==y.get('value',y.get('visual'))
        assert len(x['reads'])==h*2
        for r,obs in enumerate(x['reads']):
            rows.append(dict(group=ids[uid],**collect(s,obs,r//h,r%h,pair,y,z)))
    rows.sort(key=lambda r:r['group'])
    return groups.validate(dict(name=key,columns=list(LABELS),dataset=src,groups=n,examples=rows))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=groups.KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    for key in args.keys:
        out=generate(args.work,key)
        dest=args.work/'graded'/'corrections'/(key+'.json.gz')
        store_grade(out,dest)
        assert out==groups.read(dest)
        if args.require_identical:assert out==groups.read(groups.DATA/dest.name)
        print(key,len(out['examples']))

if __name__=='__main__':main()
