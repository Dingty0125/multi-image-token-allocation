"""Audit synchronized wall times, per-layer counts and cache footprints from completed development runs."""
import argparse
from collections import Counter
import math,os,re
from pathlib import Path
import numpy as np
from .score import plan,checked,read,item,digest,store_grade
from analysis import service as stats
from block_cost_design import NUM,OUTPUT,METHODS,positions,schedule as block_order
from cost_design import COLD,CONTROL,COUNTS,REPEATS,cycle,dims,orders,need,ideal,schedule,planned_caches
from mp_design import tasks,H,W
from implicit_design import cases
from vtc.data import REVISIONS

HIDDEN={'3b':2048,'7b':3584}
# Layers * KV tensors * KV heads * head width * bytes per BF16 element.
TOKEN={'3b':36*2*2*128*2,'7b':28*2*4*128*2}
def iscode(z):
    return bool(re.fullmatch('[0-9a-f]{64}',z))
def elapsed(row,name,obj,phases):
    ns=obj['ns']
    assert set(ns)==set(phases) and len(ns)==len(phases)
    assert all(type(x)==int and x>0 for x in ns.values())
    assert obj['total']==sum(ns.values())
    assert 0<obj['base']<=obj['peak'] and 0<obj['end']<=obj['peak']
    row[name+'.ms']=obj['total']/1e6
    if 'decode' in ns:row[name+'.first']=(obj['total']-ns['decode'])/1e6
    for k,x in ns.items():row[name+'.'+k+'.ms']=x/1e6
    for k in ('base','end','peak'):row[name+'.'+k]=obj[k]
    row[name+'.extra']=obj['peak']-obj['base']

def source(old,d,src,j):
    if src in ('photo','cord'):
        o=old['orders'][0]
        assert o['flip']==0
        item=o['prompts'][j]
        tag='yn' if src=='photo' else 'll'
        assert item['neg']==j
        return item,o['signals'][item['name']][tag],j
    if src=='charts':
        q=old['questions'][j]
        assert q['results'][0]['flip']==0
        return q['results'][0],q['signals']['ll'],0
    assert src=='mp' and j==0
    return old,old['signals']['ll'],0

def check(x,mode,d,user,rank,sig,flip,phase,c,row):
    control=mode in CONTROL
    saved=phase in ('one','two')
    assert saved==('pack' not in x)
    p=d['pages'];num=d['n']*p
    prefix=14+2*p;cut=prefix+d['k'] if control else 0
    pack=user['pack']
    txt=pack['full_len']-num
    suffix=txt-prefix
    assert pack['start']==15 and suffix>=len(user['user'])>0
    assert pack['end']==prefix+max(d['h'],d['w'])*p+suffix-1
    assert x['prefix']==cut and x['reader_text']==(suffix if control else txt)
    if not saved:
        for k,v in x['pack'].items():assert v==pack[k]
    assert len(x['output'])==4 and all(type(w)==int and 0<=w<152064 for w in x['output'])
    assert iscode(x['logits'])
    r=x['route']
    a,b=ideal(mode,d)
    assert (r is not None)==need(mode,d)
    if r:
        assert r['visual']==b==sig['visual'] and r['neg']==flip
        assert r['steps']==sig.get('steps',0) and r['text']==sig['extra_text']
        assert len(r['scores'])==p and np.isfinite(r['scores']).all()
        assert r['order']==np.argsort((2*flip-1)*np.array(r['scores']),kind='stable').tolist()
        expected=np.argsort((2*flip-1)*np.array(sig['scores']),kind='stable').tolist()
        c['selector_checks']+=1
        c['score_drift']+=int(r['scores']!=sig['scores'])
        c['winner_drift']+=int(r['order'][0]!=expected[0])
        c['top_two_drift']+=int(r['order'][:2]!=expected[:2])
    else:assert b==0
    if x['ids'] is None:
        assert mode=='dense' and a==num
    else:
        ids=x['ids']
        assert mode!='dense' and len(ids)==a and ids==sorted(set(ids)) and 0<=min(ids)<=max(ids)<num
    if mode in ('probe','dense'):
        assert x['counts']==x['nominal']==[]
    else:
        expected=schedule(mode,d,rank,r['order'] if r else None)
        assert (x['ids'],x['counts'],x['nominal'])==expected
        assert sum(x['nominal'])==sum(x['counts'])==a
        for j,(z,t) in enumerate(zip(x['counts'],x['nominal'])):
            assert sum(k//d['n']==j for k in x['ids'])==z
            assert (t>0)==(z>0)
    stages=(['vision'] if phase=='cold' else [])+([] if saved else ['input'])+['route']
    if control and not saved:stages+=['prefix']
    stages+=['pack','suffix' if control else 'prefill','decode']
    k=phase+'.'+mode
    elapsed(row,k,x,stages)
    row[k+'.preview']=b
    row[k+'.preview_text']=r['text'] if r else 0
    row[k+'.probe_visual']=int(mode=='probe')*num
    row[k+'.probe_full']=int(mode=='probe')*pack['full_len']
    row[k+'.probe_entries_per_head']=int(mode=='probe')*num*len(user['user'])
    row[k+'.prefix_positions']=0 if saved else cut
    row[k+'.reader_visual']=0 if saved else a
    row[k+'.resident_visual']=a if saved else 0
    row[k+'.reader_text']=txt if not saved else suffix
    row[k+'.reader_new_kv_positions']=3+row[k+'.reader_text']+row[k+'.reader_visual']

def agreement(saved,other):
    for k in ('ids','counts','nominal','route','prefix','reader_text'):
        assert saved[k]==other[k]
    return dict(same=saved['output']==other['output'],first=saved['output'][0]==other['output'][0],
                logits=saved['logits']==other['logits'])
def compare(row,c,cfg,parent,d,rec,i,rep):
    src=cfg['dataset'];model=cfg['model'];multi=src=='mp'
    p=d['pages'];num=d['n']*p
    weight=np.asarray(parent['weights']).reshape(p,d['n']).tolist()
    rank=orders(weight,d)
    f=rec['frame']
    assert len(f['vision'])==p and all(map(iscode,f['vision']))
    assert f['dtype']=='torch.bfloat16' and f['dimensions']==[num,HIDDEN[model]]
    assert f['bytes']==num*HIDDEN[model]*2
    row['prepare.feature_bytes']=f['bytes']
    if not multi:assert f['vision']==parent.get('value',parent.get('visual'))
    expected=list(cycle(COLD,i,rep))
    assert rec['order']==expected and set(rec['cold'])==set(COLD)
    elapsed(row,'prepare',rec['preparation'],['vision'])
    inputs=rec['inputs']
    assert len(inputs)==(1 if multi else 2)
    assert ('reference' in rec)==cfg['smoke']
    if cfg['smoke']:assert len(rec['reference'])==len(inputs)
    if multi:
        assert not any(x in rec for x in ('saved','fresh','agreement','reuse_order'))
    else:
        order=['saved','fresh'] if (i+rep)%2==0 else ['fresh','saved']
        assert rec['reuse_order']==[s+'.'+n for n in cycle(CONTROL,i,rep) for s in order]
        for k in ('fresh','saved','agreement'):assert set(rec[k])==set(CONTROL)
        assert inputs[0]['user']!=inputs[1]['user']
    for j,user in enumerate(inputs):
        item,sig,flip=source(parent,d,src,j)
        if multi:assert len(user['user'])==item['prompt_tokens']
        else:assert user['user']==item['user']
        assert user['pack'].get('ids',False)==cfg['smoke']
        for name in ('start','full_len','end','pos_sha','text_sha'):
            assert user['pack'][name]==item['pack'][name]
        phase='fresh' if j else 'cold'
        calls=rec[phase];route=calls['M']['route']
        for name,x in calls.items():
            check(x,name,d,user,rank,sig,flip,phase,c,row)
            if x['route']:assert x['route']==route
            if cfg['smoke'] and name in CONTROL:
                assert iscode(x['kv_digest'])
        if not j:
            historical=(item['direct'] if multi else item['masks'])['native']
            actual=calls['probe']['ids']
            assert len(historical)==len(actual)==d['total'] and historical==sorted(set(historical))
            c['probe_rechecks']+=1
            c['probe_difference']+=int(historical!=actual)
            c['probe_ids_replaced']+=len(set(historical)-set(actual))
            c['equal_rechecks']+=int(not multi and src=='charts')
            if not multi and src=='charts':
                assert calls['equal']['ids']==item['masks']['balanced']
        if cfg['smoke']:
            ref=rec['reference'][j];assert set(ref)=={'M','O','B'}
            for name,x in ref.items():
                assert x['same']==(x['reference']['pred']==x['measured']['pred'])
                c['ref_comparisons']+=1;c['ref_drift']+=int(not x['same'])
        if not multi:
            for name,z in rec['saved'].items():
                assert len(z['shots'])==2
                shot=z['shots'][j]
                check(shot,name,d,user,rank,sig,flip,'two' if j else 'one',c,row)
                if cfg['smoke']:
                    assert len(z['kv_digests'])==len(planned_caches(name))
                    idx=route['order'][0] if name in ('E','O') else 0
                    assert z['kv_digests'][idx]==shot['kv_digest']==calls[name]['kv_digest']
                    c['exact_prefix_reads']+=1
                proof=agreement(shot,calls[name])
                assert proof==rec['agreement'][name][j] and all(proof.values())
                c['bit_identical_reads']+=1
    a,b=rec['cold']['hard'],rec['cold']['E']
    assert a['route']==b['route'] and a['ids']==b['ids'] and a['nominal']==b['nominal']
    c['backend_comparisons']+=1
    c['backend_first_drift']+=int(a['output'][0]!=b['output'][0])
    c['backend_trace_drift']+=int(a['output']!=b['output'])
    if not multi:
        for name,z in rec['saved'].items():
            a='build.'+name
            states=len(planned_caches(name));pv=2*d['p'] if need(name,d) else 0
            assert z['bytes']==dict(states=states,kv=TOKEN[model]*(18+d['k'])*states,
                                    preview_values=pv*2*HIDDEN[model],preview_coords=pv*2*8)
            for t,v in z['bytes'].items():row[a+'.'+t]=v
            row[a+'.payload']=sum(v for k,v in z['bytes'].items() if k!='states')
            assert z['backing_storage']>=row[a+'.payload']
            row[a+'.storage']=z['backing_storage']
            row[a+'.encoded_prefix_positions']=states*(18+d['k'])
            elapsed(row,a,z['cost'],['setup']+['prefix'+str(j) for j in range(states)])
            row['two_saved.'+name+'.ms']=sum(row[t] for t in ('prepare.ms',a+'.ms','one.'+name+'.ms','two.'+name+'.ms'))
            row['cold_plus_rebuild.'+name+'.ms']=row['cold.'+name+'.ms']+row['fresh.'+name+'.ms']
            for metric in ('first','ms'):
                row['rebuild_minus_saved.'+name+'.'+metric]=row['fresh.'+name+'.'+metric]-row['two.'+name+'.'+metric]
            row['twocall_delta.'+name+'.ms']=row['two_saved.'+name+'.ms']-row['cold_plus_rebuild.'+name+'.ms']
    c['cycles']+=1
    return row



def layer_profile(t,T,n,layers,unit):
    tag=t['method']
    assert t['peak']>=t['base']>0 and t['wall']>0 and math.isfinite(t['wall'])
    assert re.fullmatch('[0-9a-f]{64}',t['answer'])
    assert len(t['history'])==layers
    w=t['details']
    if tag!='Dense':
        assert 0<=w['original']<=n and w['q']==max(1,min(n-1,w['original']))
        if tag=='C':assert w['weight']==n//2
        if tag=='O':assert w['weight']==w['q']
        if tag=='S':
            assert 0<w['other']<n and w['weight']==(w['other']+w['q'])/2
    else:assert w=={}
    pre=[];dec=[];positions_before=0
    for i,history in enumerate(t['history']):
        if tag=='Dense':expected=[T]
        elif i<2:expected=[T,T] if tag=='S' else [T]
        elif tag=='Raw':expected=[T-n]
        else:expected=[n+18,T-2*n-18]
        seq=[z[0] for z in history]
        assert seq==expected+[1,1,1]
        positions_before+=sum(expected)
        assert all(math.isfinite(x) and x>=0 for _,x in history)
        pre.append(sum(t for _,t in history[:-3]));dec.append(sum(t for _,t in history[-3:]))
    measured=t['units']
    assert measured==positions(tag,n,T,layers)
    expected_stored=T*layers if tag=='Dense' else T*2+(T-n)*(layers-2)
    assert measured==dict(prefill=positions_before,decode=3*layers,cache=expected_stored)
    ans=dict(wall_ms=t['wall']*1.e3,increment_bytes=t['peak']-t['base'],resident_bytes=t['base'],peak_bytes=t['peak'],
             prefill_positions=positions_before,kv_bytes=unit*expected_stored,decode_positions=3*layers,
             prefill_ms=sum(pre),decode_ms=sum(dec))
    assert sum(pre)>0 and sum(dec)>0
    assert ans['wall_ms']+2>=sum(pre)+sum(dec)
    return ans,np.stack([pre,dec])


def load_cuts(root,key,cfg,cache):
    assert cfg['revisions']==REVISIONS and cfg['roles']==list(METHODS)==list(stats.CUT)
    assert cfg['blocks']==2*NUM==16 and cfg['output']==OUTPUT==4
    index=root/'mp_data/index.json'
    assert cfg['index']==digest(index)
    charts=cases(cache if cache is not None else root/'cache/snapshots','dev',NUM,0)
    inputs=[('charts',uid,hw) for uid,hw,items in charts]
    inputs+=[('mp',d['key'],(H,W)) for d in tasks(read(index)['rows'],'dev',0,NUM)]
    depth,unit={'3b':(36,1024),'7b':(28,2048)}[cfg['model']]
    out=[]
    c=Counter()
    for j,(corpus,uid,hw) in enumerate(inputs):
        row=read(item(root,key,j))
        assert row['corpus']==corpus and row['key']==uid and row['depth']==depth
        assert row['n']==math.prod(hw)
        total=row['pack']['full_len']
        n=row['n']
        assert total>18+2*n and row['pack']['start']==15
        assert len(row['runs'])==2
        for part in ('direct','top'):
            assert len({r['details'][part] for seq in row['runs'] for r in seq if r['method']!='Dense'})==1
        seen={}
        reps=[]
        for k,terms in enumerate(row['runs']):
            assert [r['method'] for r in terms]==block_order(j%NUM,k)
            values={}
            for term in terms:
                mode=term['method']
                point,arrays=layer_profile(term,total,n,depth,unit)
                values[mode]=dict(total=point,layers=arrays.tolist())
                c['trials']+=1
                c['seconds']+=term['wall']
                if mode=='Raw':c['clipped']+=int(term['details']['original']!=term['details']['q'])
                if k:c['repeat_drift']+=int(seen[mode]!=term['answer'])
                seen[mode]=term['answer']
            reps.append(values)
        out.append(dict(corpus=corpus,n=n,full=total,reps=reps))
    assert c['trials']==10*NUM*2
    return dict(examples=out,audit=dict(c))


def load_service(root,key,cfg):
    assert cfg['trace']==4 and cfg['profile'] and cfg['backend']=='math'
    assert tuple(cfg['modes'])==COLD==stats.COLD and tuple(cfg['controlled'])==CONTROL==stats.CONTROL
    assert cfg['repeats']==REPEATS==2
    parent=cfg['source']
    orig=read(root/parent/'spec.json')
    assert cfg['versions'].items()<=orig['versions'].items() and cfg['model']==orig['model']
    assert orig['split']=='dev' and not orig['smoke'] and orig['offset']==0
    n=cfg['blocks']
    src=cfg['dataset']
    assert n==COUNTS[src] and (src,n)==stats.SOURCES[key[1]]
    multi=src=='mp'
    c=Counter()
    values=[]
    for i in range(n):
        r=read(item(root,key,i))
        f=item(root,parent,i)
        o=read(f)
        assert r['parent']==digest(f) and r['key']==o['key']
        assert r['preheated']==(i==0) and len(r['runs'])==REPEATS and r['seconds']>0
        h,w=orig['hw'] if multi else o['hw']
        d=dims(src,h,w,o['n'] if multi else 2)
        assert r['dims']==d
        rr=[compare({},c,cfg,o,d,x,i,j) for j,x in enumerate(r['runs'])]
        for name in COLD:
            t,b=[x['cold'][name] for x in r['runs']]
            assert t['ids']==b['ids'] and t['route']==b['route']
            c['repeat_reads']+=1
            c['repeat_first_drift']+=int(t['output'][0]!=b['output'][0])
            c['repeat_trace_drift']+=int(t['output']!=b['output'])
        values.append(rr)
    assert c['cycles']==REPEATS*n and c['bit_identical_reads']==(0 if multi else REPEATS*n*2*len(CONTROL))
    assert c['exact_prefix_reads']==0
    return dict(dataset=src,examples=values,audit=dict(c))


def generate(root,key,cache=None):
    if key not in stats.KEYS:raise KeyError(key)
    for t in plan([key]):checked(t,root)
    cfg=read(root/key/'spec.json')
    assert not cfg['smoke'] and cfg['offset']==cfg['limit']==0
    raw=load_cuts(root,key,cfg,cache) if key.startswith('b2') else load_service(root,key,cfg)
    return stats.validate(dict(**raw,name=key,model=cfg['model'],groups=cfg['blocks'],split='dev',repetitions=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=stats.KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    args=p.parse_args()
    os.umask(0o077)
    for key in args.keys:
        out=generate(args.work,key)
        dest=args.work/'graded'/'service'/(key+'.json.gz')
        store_grade(out,dest)
        assert out==stats.read(dest)
        print(key,out['groups'])

if __name__=='__main__':main()
