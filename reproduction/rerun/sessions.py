"""Rebuild every cached session input and check the physical paths before releasing anonymous scores."""
from argparse import ArgumentParser
from collections import Counter
from math import fsum,isfinite
import os
from pathlib import Path
from analysis import session_inputs as data,session_policy as rules
from .score import read,digest,item,store_grade,plan,checked,check_modules
from .balanced_compare import mark
from . import arrival,arrival_layout as base,arrival_selector as sel
from .geometric import check_sha
import session_design as d
from place_design import population

KEYS=('cssm3','cseval3')


def setup(work,key):
    check_modules()
    for step in plan([key]):checked(step,work)
    spec=read(work/key/'spec.json')
    parent=spec['source']
    previous,old,_,refs=base.link_panel(work,parent)
    for field in ('versions','revisions','index','eos','cap','backend','smoke','split','model','blocks'):
        assert spec[field]==previous[field]
    assert spec['sources'].keys()==previous['sources'].keys()|set(d.FILES)
    assert previous['sources'].items()<=spec['sources'].items()
    assert tuple(spec['columns'])==d.COLUMNS==rules.NEW
    groups=population(read(work/'mp_data/index.json')['rows'],spec['smoke'])
    assert len(groups)==spec['blocks'] and d.digest(groups)==spec['order']
    if spec['smoke']:
        assert old[0]['key']==groups[0]['key']
        for g,o in zip(groups[0]['galleries'],old[0]['galleries'],strict=True):
            assert g['items'][:1]==o['items'] and g['pages']==o['pages']
    else:assert groups==old
    return spec,groups,refs


def audit_payload(x,n,rows,pos):
    assert (x['cut'],x['rows'],x['layers'])==(n,rows,36) and x['pos']==pos
    for k in ('hidden','first','frozen','pos'):check_sha(x[k])
    assert x['kv_bytes']==n*rows*36864
    assert x['logit_bytes']>0 if rows==2 else x['logit_bytes']==0


def checked_mask(out,old,probe,dev):
    assert out['metadata']==old['metadata']==probe['metadata']
    assert out['bank']==probe['bank']
    sel.choices(out['bank'],out['metadata'],2,dev)
    order=base.ranks(out['metadata'],2,False,dev)
    masks={k:old['mask'][k] for k in rules.IN_CACHE}
    for prefix,n,minor in [('s',288,36),('r',192,24)]:
        for name in rules.CHOOSE:
            small=minor if name.startswith('ratio') else 0
            i=int(name[-1])
            ids=sorted(order[i][:n-small]+order[1-i][:small])
            assert len(ids)==len(set(ids))==n
            masks[prefix+name]=ids
    assert d.masks(out['metadata']['weights'])==(masks,out['bank']) and masks==out['mask']
    assert set(out['prefixes'])==set(rules.IN_CACHE)
    for k in rules.IN_CACHE:
        shape=out['records'][0]['shapes'][k]
        audit_payload(out['prefixes'][k],18+len(masks[k]),1,shape['prefix'])
    pool=out['scorer']
    audit_payload(pool,135,2,sel.pos_digest(out['bank']['small'],39))
    if dev:
        r=pool['single']['record']
        trial_split(r,1,True)
        check_probe(pool['single']['check'])
    else:assert 'single' not in pool
    return masks


def trial_split(r,n,dev):
    assert r['steps']==n and 1<=n<=512 and len(r['logp'])==len(r['scores'])==2
    for s,v in zip(r['scores'],r['logp'],strict=True):
        assert len(v)==n and all(isfinite(x) and x<=0 for x in v)
        assert abs(s-fsum(v)/n)<6.e-6
    assert r['rank']==sorted(range(2),key=lambda j:-r['scores'][j])
    if dev:assert 0<=r['recomputed']<.0001


def check_probe(check):
    assert .99<check['first']<=1.00001 and -1.00001<=check['all_min']<=check['first']+1.e-6
    assert 0<=check['alignment']<.0001 and check['max_diff']>=0


def review_scores(r,prior,dev):
    record=r['scores']
    for k in ('large','small'):
        sel.likelihood(record[k],2,k,r['words'],dev)
        if prior is not None:assert record[k]==prior[k]
    new,old=record['split'],record['small']
    trial_split(new,r['words'],dev)
    assert record['drift']==dict(diff=max(abs(a-b) for u,v in zip(new['logp'],old['logp'],strict=True)
                                       for a,b in zip(u,v,strict=True)),
                                 mean=max(abs(a-b) for a,b in zip(new['scores'],old['scores'],strict=True)),
                                 changed=new['rank']!=old['rank'])
    if dev:check_probe(record['check'])
    return new['scores']


def development(row,old,eos):
    z=row['controls']
    manual=base.bp.trace(z['joint']['manual'],eos)
    dense=base.bp.trace(z['dense'],eos)
    v=z['joint']['stock']
    assert v['generated']==v['manual']==manual['tokens'] and v['same'] and v['top1']
    assert v['exact_vision'] and v['cos']>.99 and v['visual_cos']>.999 and v['max_abs']>=0
    assert v['official_x']==v['manual_x']==z['joint']['stock_sha'] and v['ids']==row['ids_sha']
    assert v['pred'].items()<=manual.items() and sorted(v['eos'])==eos
    assert len(v['steps'])==len(v['manual']) and set(z['split'])==set(rules.IN_CACHE)
    if old:assert dense==old['answers']['dense']
    pairs={}
    for k,r in z['split'].items():
        check=base.bp.trace(r['full'],eos)
        answer=row['answers'][k]
        assert .99<r['cos']<=1.00001 and r['maximum']>=0
        assert r['same']==(check==answer) and r['same_ids']==(check['tokens']==answer['tokens'])
        assert r['top1']==(check['tokens'][0]==answer['tokens'][0])
        if old:assert check==old['answers'][k]
        pairs[k]={n:m for n,m in r.items() if n!='full'}
    return dict(cos=v['cos'],changed=manual['tokens']!=dense['tokens'],pairs=pairs,
                chooser=row['scores']['check'],shift=row['scores']['drift'])


def assess(out,ref,route,g,spec,refs,verify,totals,controls,tokenbook,drifts):
    dev=spec['smoke']
    assert len(out['records'])==len(g['items'])==4
    assert len(ref['records'])==len(route['target'])==(1 if dev else 4)
    bank=checked_mask(out,ref,route,dev)
    assert out['repeats']==(56 if dev else 0)
    totals['reverse']+=out['repeats']
    records=[]
    sel.headers(out['records'],[[q] for q in g['items']])
    seen={}
    for i,(r,q) in enumerate(zip(out['records'],g['items'],strict=True)):
        for k in ('ids_sha','input_sha','user_sha'):check_sha(r[k])
        assert r['pack'].get('ids',False)==dev
        old=ref['records'][i] if not dev or not i else None
        if old:
            assert all(old[k]==r[k] for k in old if k not in ('answers','shapes','controls'))
            for k in rules.IN_CACHE:assert old['shapes'][k]==r['shapes'][k]
            totals['anchors']+=1
        extra=base.positions(r,out['metadata'],2,False,bank)
        assert extra>18
        cur=review_scores(r,route['target'][i] if old else None,dev)
        drifts.append(r['scores']['drift'])
        state=(r['input_sha'],r['shapes'],r['answers'])
        assert seen.setdefault(r['ids_sha'],state)==state
        if dev:controls.append(development(r,old,spec['eos']))
        else:
            assert not r['controls'] and q['pages'][0]==g['pages'][i//2^totals['display']]
        snapshots={}
        grades={}
        for k,ids in bank.items():
            val=base.bp.trace(r['answers'][k],spec['eos'])
            assert tokenbook.setdefault(tuple(val['tokens']),val['pred'])==val['pred']
            if k in rules.IN_CACHE:assert r['shapes'][k]['prefix']==out['prefixes'][k]['pos']
            totals.update(calls=1,generated=val['generated'],cap=int(val['capped']),first=int(val['margin']==0),
                          tie=int(0 in val['gaps']),stop32=int(val['generated']==32 and not val['capped']))
            if not dev:
                grades[k]=mark(val,refs[q['qid']]['labels'],verify)
                if k in rules.IN_CACHE:
                    before=old['answers'][k]
                    snapshots[k]=[int(before['tokens'][0]!=val['tokens'][0]),int(before['tokens']!=val['tokens']),
                                  int(before['pred']!=val['pred'])]
        if not dev:records.append(dict(calls=grades,changes=snapshots,scores=cur,reader_text=extra))
    return records


def gate(z):
    assert z['key']=='cssm3' and z['calls']==104 and z['counters']['reverse']==112
    assert z['counters']['anchors']==2 and len(z['controls'])==8
    assert all(r['cos']>.99 and all(v['cos']>.99 for v in r['pairs'].values())
               and r['chooser']['first']>.99 for r in z['controls'])


def generate(work,key,root,verify=None):
    if not __debug__:raise RuntimeError('assertions required')
    assert key in KEYS
    spec,groups,refs=setup(work,key)
    dev=spec['smoke']
    if not dev:
        obj,z=generate(work,'cssm3',root)
        assert obj is None
        gate(z)
        previous,selector=data.old.prior(root,'3')
    table,audit=arrival.generate(work,spec['source'],root)
    if not dev:assert table==previous
    totals=Counter()
    rows=[]
    controls=[]
    book={}
    shifts=[]
    seconds=0.
    for i,unit in enumerate(groups):
        raw=read(item(work,key,i))
        old=item(work,spec['source'],i)
        route=item(work,'aow'+key[2:],i)
        assert raw['key']==unit['key'] and raw['seconds']>0
        seconds+=raw['seconds']
        assert raw['order']==d.digest(unit) and raw['parent']==digest(old) and raw['route']==digest(route)
        assert len(raw['galleries'])==2
        left,right=raw['galleries']
        for k in ('weights','vision','visual'):assert left['metadata'][k]==right['metadata'][k][::-1]
        for a,b in zip(left['records'],right['records'],strict=True):
            for k in ('raw','encoded','ids_sha','user_count','user_sha','pack'):assert a[k]==b[k]
            for k in ('large','small','split'):
                for t in ('scores','logp'):assert a['scores'][k][t]==b['scores'][k][t][::-1]
        parts=zip(raw['galleries'],read(old)['galleries'],read(route)['galleries'],unit['galleries'],strict=True)
        for display,(part,src,picker,g) in enumerate(parts):
            totals['display']=display
            r=assess(part,src,picker,g,spec,refs,verify,totals,controls,book,shifts)
            if not dev:rows.append(r)
    del totals['display']
    assert len(shifts)==8*len(groups) and totals['calls']==spec['calls']
    assert totals['anchors']==(2 if dev else 952)
    z=dict(key=key,groups=len(groups),galleries=len(groups)*2,calls=spec['calls'],seconds=seconds,
           counters=dict(totals),controls=controls,selector_flips=sum(t['changed'] for t in shifts),
           max_token=max(t['diff'] for t in shifts),max_mean=max(t['mean'] for t in shifts))
    if dev:return None,z
    obj=dict(version=1,key=key,order=spec['order'],new=list(data.src.known.CALL),actions=list(rules.NEW),rows=rows,
             selector=data.src.digest(selector),reader=data.src.digest(previous))
    counts=data.validate(obj,previous,selector)
    assert counts['changed_choice']==z['selector_flips']
    for k in ('calls','generated','cap','first','tie'):assert counts[k]==totals[k]
    assert counts['length32']==totals['stop32']+totals['cap']
    return obj,z


def save(root,obj):
    path=data.folder(root)
    store_grade(obj,path)
    assert data.read_file(path)==obj
    return path


if __name__=='__main__':
    os.umask(0o077)
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--work',default=Path('work'),type=Path)
    parser.add_argument('keys',nargs='+',choices=KEYS)
    a=parser.parse_args()
    for key in a.keys:
        obj,z=generate(a.work,key,a.work/'graded')
        print(z)
        if obj is None:gate(z)
        else:print(save(a.work/'graded',obj))

