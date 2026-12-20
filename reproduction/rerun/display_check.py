"""Recheck the four SS, SG, GS, GG masks and matching answers across cues and polarities."""
from pathlib import Path
from hashlib import sha256
import argparse,json
import numpy as np
from . import ri as raw
from .score import read,item,digest,checked,plan
from analysis import ri,display


def coordinates(pack):
    """Verify all three coordinates at every sequence position. Return just the two images."""
    assert pack['start']==15 and pack['full_len']>785
    a=[(j,)*3 for j in range(15)]
    sites=[]
    for index,base in enumerate((15,41)):
        if index:
            a.extend([(39,)*3,(40,)*3])
        sites.extend(range(len(a),len(a)+384))
        a.extend((base,base+j//16,base+j%16) for j in range(384))
    assert len(a)==785 and len(sites)==768
    a.extend([(65+j,)*3 for j in range(pack['full_len']-785)])
    assert pack['end']==a[-1][0]
    pos=np.asarray(a,dtype='<i8').T
    assert pos.shape==(3,pack['full_len'])
    assert sha256(pos.tobytes(order='C')).hexdigest()==pack['pos_sha']
    return pos[:,sites].tobytes(order='C')


def inspect(gallery,mixed,dev=False):
    assert gallery['meta']==mixed['meta']
    displayed={}
    layout=[]
    drifts=0
    missing=0
    for j,(entry,prior) in enumerate(zip(gallery['answers'],mixed['answers'],strict=True)):
        for word in ('A','W'):
            q=entry[word]
            assert q['key']==prior['key']==j
            assert q['span'][0]==786 and q['pack']['start']==15 and q['pack'].get('ids',False)==dev
            assert q['pack']['full_len']==q['span'][1]+5
            layout.append(coordinates(q['pack']))
            for level,(k,step,table,ref,cfg) in enumerate(zip(ri.WIDTHS,q['levels'],q['membership'],
                    prior['levels'],mixed['configs'],strict=True)):
                assert k==step['k']==ref['k']==cfg['k']
                people=dict(zip(raw.menu(k),step['direct']['answers'],strict=True))
                seen={}
                for tag,m in zip(display.TAGS,(0,3,6,9),strict=True):
                    mask=tuple(raw.ids(table[tag]))
                    assert len(mask)==k and sum(i<384 for i in mask)==k//2
                    assert mask==tuple(cfg['images'][m])==displayed.setdefault((k,tag),mask)
                    record=people[tag]
                    assert record==seen.setdefault(mask,record)
                    if word=='A':
                        old=ref['direct']['answers'][m]
                        drifts+=int(old!=record)
                        missing+=int(old['tokens']!=record['tokens'])
    assert j==3 and len(displayed)==8
    assert len(layout)==8 and len(set(layout))==1
    return dict(packs=len(layout),visual_sha=sha256(layout[0]).hexdigest(),repeats=32,trace=drifts,sequence=missing,
                distinct=[len({displayed[k,t] for t in display.TAGS}) for k in ri.WIDTHS])


def audit(work,key,archived=None):
    assert key in ri.KEYS+ri.SMOKE
    dev=key in ri.SMOKE
    for v in plan([key]):checked(v,work)
    obj,_=raw.generate(work,key)
    if not dev:
        folder=ri.DATA if archived is None else archived/'ri'
        assert obj==ri.read(folder/(key+'.json.gz'))
    spec=read(work/key/'spec.json')
    parent=spec['source']
    assert parent=='mx'+key[2:]
    rows=[]
    evidence=sha256()
    for i in range(spec['blocks']):
        rawpath=item(work,key,i)
        mxpath=item(work,parent,i)
        b=read(rawpath)
        c=read(mxpath)
        assert b['key']==c['key'] and b['parents'][parent]==digest(mxpath)
        evidence.update((digest(rawpath)+' '+digest(mxpath)+'\n').encode())
        for g,h in zip(b['galleries'],c['galleries'],strict=True):
            rows.append(inspect(g,h,dev))
    assert len(rows)==2*spec['blocks']
    assert len({v['visual_sha'] for v in rows})==1
    totals={q:sum(v[q] for v in rows) for q in ('repeats','trace','sequence','packs')}
    assert totals['packs']==8*len(rows)
    for k in ('trace','sequence'):
        fields=[j for j,label in enumerate(ri.LINKS) if label.startswith('repeat.') and label.split('.')[-1] in display.TAGS]
        assert len(fields)==8 and totals[k]==sum(r['changes'][k][j] for j in fields for r in obj['examples'])
    return dict(name=key,actual=len(rows),visual_sha=rows[0]['visual_sha'],raw_and_prior=evidence.hexdigest(),**totals,
                distinct={str(k):[sum(v['distinct'][i]==m for v in rows) for m in range(1,5)]
                          for i,k in enumerate(ri.WIDTHS)})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=ri.KEYS+ri.SMOKE)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--data',type=Path,help='local data root containing ri grade archives')
    a=p.parse_args()
    print(json.dumps([audit(a.work,t,a.data) for t in a.keys],indent=2))
