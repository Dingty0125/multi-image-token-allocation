"""Separate the commanded-image and routed-task effects of wording and key weights."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import gzip
import json

DATA=Path(__file__).resolve().parents[1]/'data'/'wording'
WORDS=('original','last','target','digit')
STYLES=WORDS+('bare',)
DOSES=(1,3,7,31,287,'H')
FAMILY=tuple(metric+'.'+k for metric in ('P','G') for k in WORDS)+(
    'N.last-original','N.target-original','N.digit-original','N.D-original',
    'P.D','G.D','P.D-original','G.D-original','D.R7-R1','D.R31-R7','D.R287-R31','D.RH-R287')
ACROSS=tuple(metric+'.'+k for metric in ('P','G','R7') for k in WORDS)
def index(slot,dose):
    """Column zero is neutral. For each remaining dose, slot 0 then slot 1."""
    if slot not in (0,1):
        raise ValueError('binary slot required')
    return 0 if dose==1 else 2*DOSES.index(dose)-1+slot

def load(path):
    doc=json.loads(gzip.decompress(path.read_bytes()))
    n={('photo','dev'):16,('photo','eval'):136,('cord','dev'):39,('cord','eval'):36}
    assert len(doc['pairs'])==n[doc['source'],doc['split']]
    assert sorted(x['group'] for x in doc['pairs'])==list(range(len(doc['pairs'])))
    assert tuple(doc['style'])==STYLES and tuple(doc['doses'])==DOSES
    for row in doc['pairs']:
        assert len(row['orders'])==2
        for order in row['orders']:
            assert set(order['routes'])==({'signed'} if doc['split']=='dev' else {'signed','clause','full'})
            for choices in order['routes'].values():
                assert len(choices)==4 and set(choices)<=set((0,1))
            assert len(order['reads'])==9
            for prompt in order['reads']:
                for f,y in prompt.items():
                    assert len(y)==11 and all(len(pair)==2 and min(pair)>=0 and max(pair)<=1 for pair in y)
                    if f in ('score','exact'):
                        assert all(sum(pair)<=1 for pair in y)
    return doc

def basic(pair,field):
    vals=defaultdict(list)
    for f,order in enumerate(pair['orders']):
        for i,style in enumerate(STYLES):
            def read(slot,favor,dose,label):
                j=min(8,2*i+slot)
                return order['reads'][j][field][index(favor,dose)][label]
            for d in (0,1):
                against=[]
                for t in DOSES:
                    name=str(t)+'.'+style
                    vals['A'+name].append(read(d,d,t,d))
                    vals['F'+name].append(read(d,d,t,1-d))
                    vals['Q'+name].append(read(d,1-d,t,d))
                    other=read(d,1-d,t,1-d)
                    vals['R'+name].append(other)
                    against.append(other)
                vals['mono.'+style].append(int(against==sorted(against)))
            for k,choices in order['routes'].items():
                tag='' if k=='signed' else k+'.'
                for j,d in enumerate(choices):
                    y=(j//2)^(j%2)^f
                    vals[tag+'base.'+style].append(read(d,d,1,y))
                    vals[tag+'weight.'+style].append(read(d,d,7,y))
                    vals[tag+'opposed.'+style].append(read(d,1-d,7,y))
    v={name:fmean(items) for name,items in vals.items()}
    for style in STYLES:
        v['N.'+style]=v['A1.'+style]
        v['P.'+style]=v['A7.'+style]-v['N.'+style]
        for k in pair['orders'][0]['routes']:
            tag='' if k=='signed' else k+'.'
            v[tag+'G.'+style]=v[tag+'weight.'+style]-v[tag+'base.'+style]
        if field!='consensus':
            for t in DOSES:
                k=str(t)+'.'+style
                v['other_neither'+k]=1-v['Q'+k]-v['R'+k]
                v['self_neither'+k]=1-v['A'+k]-v['F'+k]
    return v

def choose(data):
    if data['split']!='dev':
        raise ValueError('template selection requires the separate development set')
    rows=[basic(t,'score') for t in data['pairs']]
    scores={s:fmean(r['N.'+s] for r in rows) for s in WORDS}
    return max(WORDS,key=scores.get),scores

def expand(data,selected,field='score'):
    if selected not in WORDS:
        raise ValueError('invalid command')
    rows=[]
    for t in data['pairs']:
        v=basic(t,field)
        for k in ('P','G','N'):
            v[k+'.D']=v[k+'.'+selected]
            v[k+'.D-original']=v[k+'.D']-v[k+'.original']
        for k in WORDS[1:]:
            v['N.'+k+'-original']=v['N.'+k]-v['N.original']
        for a,b in ((7,1),(31,7),(287,31),('H',287)):
            v[f'D.R{a}-R{b}']=v[f'R{a}.'+selected]-v[f'R{b}.'+selected]
        rows.append(v)
    return rows

def inference(rows,names,data):
    import numpy as np
    from .inference import analyze_matrix,signs
    # The bootstrap ordered by sorted group ID. The sign flips used the original inventory sequence.
    raw=np.asarray([[r[k] for k in names] for r in rows])
    sorted_rows=raw[np.argsort([t['group'] for t in data['pairs']])]
    result=analyze_matrix(names,sorted_rows,permutations=False)
    result['paired_sign']=signs(raw,names)
    return result

def run(data,dev,field='score',with_intervals=False):
    if data['name'][:2]+data['name'][-1]!=dev['name'][:2]+dev['name'][-1]:
        raise ValueError('wrong corpus or reader for development selection')
    chosen,neutral=choose(dev)
    rows=expand(data,chosen,field)
    means={k:fmean(v[k] for v in rows) for k in rows[0]}
    report=dict(chosen=chosen,development=neutral,means=means)
    if with_intervals and data['split']=='eval':
        report.update(inference(rows,FAMILY,data))
    return report

def across(a,b,with_intervals=False):
    if (a['source']!=b['source'] or a['name'][-1]+b['name'][-1]!='37'
            or a['split']!='eval' or b['split']!='eval'):
        raise ValueError('expected an aligned 3B and 7B evaluation pair')
    rows=[]
    for x,y in zip(a['pairs'],b['pairs'],strict=True):
        assert x['group']==y['group']
        assert [z['routes'] for z in x['orders']]==[z['routes'] for z in y['orders']]
        vx,vy=(basic(v,'score') for v in [x,y])
        rows.append({k:vx[k]-vy[k] for k in ACROSS})
    out=dict(means={k:fmean(r[k] for r in rows) for k in ACROSS})
    if with_intervals:
        out.update(inference(rows,ACROSS,a))
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='*')
    parser.add_argument('--inference',action='store_true')
    parser.add_argument('--json',action='store_true')
    parser.add_argument('--field',choices=('score','exact','consensus'),default='score')
    parser.add_argument('--across',action='store_true')
    a=parser.parse_args()
    keys=a.keys or [p.name.split('.')[0] for p in sorted(DATA.glob('j*eval*.json.gz'))]
    data={k:load(DATA/(k+'.json.gz')) for k in keys}
    out={}
    for k,t in data.items():
        if a.field=='consensus' and t['source']!='photo':
            continue
        dev=load(DATA/(k[:2]+'dev'+k[-1]+'.json.gz'))
        result=run(t,dev,a.field,a.inference)
        out[k]=result
    if a.across:
        if a.field!='score':
            raise ValueError('the cross-reader family uses the main metric')
        for d in ('h','c'):
            names=['j'+d+'eval'+m for m in '37']
            if all(k in data for k in names):
                out[d+'.across']=across(*(data[k] for k in names),with_intervals=a.inference)
    if not out:
        parser.error('no matching grade tables')
    if a.json:
        print(json.dumps(out,indent=2,allow_nan=False))
        return
    for name,res in out.items():
        print(name,'development choice',res.get('chosen','all fixed templates'))
        for k in (ACROSS if 'across' in name else FAMILY):
            v=res.get('scores',{}).get(k,{})
            interval=(f"{100*v['sim_lo']:7.3f} to {100*v['sim_hi']:7.3f}" if 'sim_lo' in v else '')
            print(f"{k:20} {100*res['means'][k]:7.3f} {interval}")

if __name__=='__main__':
    main()
