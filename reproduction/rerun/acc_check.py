"""Check the protected arithmetic, split replay and paired cache study offline."""
from pathlib import Path
from hashlib import sha256
from math import isclose,isfinite
import re,json,math,argparse,gzip,os
import numpy as np
from .score import item,read,digest,inventory,check_modules,checked,plan,store_grade
from .tail_controls import counts,verify_meta,result,schedule,controls,d,DEPTH
from .tail_check import histories,flatten,anonymize,comparison,DATA,FIELDS,references,recipe,older

KEYS=('accsm3','accsm7','acctrain3','acctrain7')


def validate_delta(d):
    assert all(isfinite(x) for x in d.values())
    assert -1.00001<=d['cos']<=1.00001 and -1.00001<=d['centered']<=1.00001
    assert d['top'] in (0,1) and 0<=d['tv']<=1.0000001
    assert 0<=d['sd_difference']<=d['max_abs'] and d['sd_left']>0 and d['sd_right']>0
    close=lambda x,y:isclose(x,y,rel_tol=1e-7,abs_tol=1e-9)
    assert close(d['mean_difference'],d['mean_left']-d['mean_right'])
    assert close(d['sd_difference']**2,d['sd_left']**2+d['sd_right']**2-
                 2*d['sd_left']*d['sd_right']*d['centered'])


def validate_layout(s,width,cut,question,depth,hidden,eos):
    assert s['prefix']==s['mask']==s['stable']==2*depth==len(s['changed'])
    assert all(0<=a<=cut and 0<=b<=question for a,b in s['changed'])
    assert s['calls']==len(s['shape'])==max(s['steps'])+1
    assert all(len(s[k])==width for k in
               ('records','first','split_first','direct_gap','tokens','gaps','steps'))
    for i,record in enumerate(s['records']):
        validate_delta(record)
        path,gaps=s['tokens'][i],s['gaps'][i]
        assert 0<len(path)==len(gaps)==s['steps'][i]<=24 and path[0]==s['split_first'][i]
        assert all(type(v)is int and v>=0 for v in path)
        assert not set(eos).intersection(path[:-1])
        assert path[-1] in eos or len(path)==24
        assert all(isfinite(q) and q>=0 for q in gaps+[s['direct_gap'][i]])
        assert (s['first'][i]==path[0])==bool(record['top'])
    total=0
    for i,group in enumerate(s['shape']):
        q=[cut,question][i] if i<2 else 1
        total+=q
        parts={'position_ids':([3,width,q],'int64'),'attention_mask':([width,1,q,total],'float32')}
        if i<2:parts['inputs_embeds']=([width,q,hidden],'bfloat16')
        else:parts['input_ids']=([width,1],'int64')
        assert set(group)==set(parts)
        for name,(shape,dtype) in parts.items():
            cell=group[name]
            assert cell['shape']==shape and cell['dtype']=='torch.'+dtype
            assert re.fullmatch('[0-9a-f]{64}',cell['hash'])
            stride=1
            for a,b in zip(shape[::-1],cell['stride'][::-1],strict=True):
                assert (a==1 or b==stride) and b>=0
                stride*=a
        # Independently derive the triangular mask, including each cached decoding step.
        m=np.zeros((width,1,q,total),dtype='<f4')
        for j in range(q):m[:,:,j,total-q+j+1:]=-np.inf
        assert sha256(m.tobytes()).hexdigest()==group['attention_mask']['hash']


def validate_archive(s,prior):
    q=prior['result']
    for key in ('cos','max_abs','top'):
        assert [v[key] for v in s['records']]==q[key]
    for key in ('tokens','gaps'):
        assert s[key]==[v[key] for v in prior['split']['answers']]
    assert s['first']==[v['tokens'][0] for v in q['output']['answers']]
    assert s['direct_gap']==[v['margin'] for v in q['output']['answers']]


def specification(root,key):
    if key not in KEYS:raise ValueError(key)
    check_modules()
    for task in plan([key]):checked(task,root)
    smoke='sm' in key
    model=key[-1]+'b'
    source='rk'+key[3:]
    detector=source[:-1]+'3'
    expanded='sky'+key[3:]
    split='dev' if smoke else 'train'
    tasks,stats,index=inventory(root,'cord',split)
    if smoke:tasks=tasks[:1]
    else:
        references(root)
        assert stats==dict(selected=186,distinct=184)
        used={r['uid'] for _,p in tasks for r in p}
        assert len(used)==372
        for where in ('dev','eval'):
            assert used.isdisjoint(r['uid'] for _,p in inventory(root,'cord',where)[0] for r in p)
    s,prev,old=[read(root/n/'spec.json') for n in (key,source,expanded)]
    assert len(tasks)==s['blocks']==prev['blocks']==old['blocks']==(1 if smoke else 186)
    assert s['settings']==[schedule(k) for k in (96,384)]
    assert s['backend']==prev['backend']==old['backend']=='math'
    assert s['revisions']==prev['revisions']
    assert s['index']==prev['index']==old['index']==index and s['stats']==prev['stats']==old['stats']==stats
    assert s['versions']==prev['versions']==old['versions']
    assert s['eos']==old['eos'] and s['model']==prev['model']==old['model']==model
    assert s['source']==old['source']==source and s['retriever']==old['retriever']==detector
    assert s['parents']==old['parents']=={n:digest(root/n/'spec.json') for n in (source,detector)}
    assert old['settings']==[recipe(k) for k in d.WIDTHS]
    assert prev['settings']==[older(384,k) for k in (96,192,288,384)]
    assert prev['sources'].items()<=s['sources'].items()
    required={'bundle_design','cord_probe','design','menu_score','mp_design','mp_run','mp_vision',
              'neighbor_reader','polar_run3','tail_design','tail_reader','tail_checks','tail_run'}
    required.update(('accum_run','operand_diagnostic','split_reference'))
    assert set(s['sources'])==set(prev['sources'])|{m+'.py' for m in required}
    assert s['initial'] is True and s['reader_reduced'] is s['tf32'] is False
    assert s['treatment']=='reduction_off'
    return tasks,s,prev,old


def count_forwards(z):
    """Derive the number of experimental forwards from every recorded greedy path."""
    def calls(output):
        return max(a['generated'] for a in output['answers'])
    total=0
    for grids in z['frames']:
        for g in grids:
            total+=3+sum(calls(o) for q in g['answers'] for o in q)
    for grids in z['controls']:
        for g in grids:
            total+=6  # standard and mirrored banks of three each
            for trial in g['controls']:
                total+=2*calls(trial['reverse'])+sum(calls(v['output']) for v in trial['single'])
            for native,extra in zip(g['native'],g['replay'],strict=True):
                total+=calls(native['split'])+calls(native['math']['output'])+calls(native['default']['output'])
                # One guarded prefill, two direct reads, two complete split paths including prefix.
                total+=3+2*extra['calls']
    assert z['reader_calls']==total
    return total


def reference(grid,log,k,seq,spec):
    n=seq-786
    assert n>0
    sizes=[(8,k),(8,k),(2,5*k//8)]
    for j,((width,keep),native,ref) in enumerate(zip(sizes,grid['native'],grid['replay'],strict=True)):
        assert next(log)==dict(phase='matched',slot=j,record=ref)
        validate_layout(ref,width,keep+18,n,DEPTH[spec['model']],
                        {'3b':2048,'7b':3584}[spec['model']],spec['eos'])
        validate_archive(ref,dict(result=native['math'],split=native['split']))


def recover(root,key):
    tasks,s,prev,old=specification(root,key)
    ids={name:i for i,name in enumerate(sorted(uid for uid,_ in tasks))}
    assert len(ids)==len(tasks)
    meta=[]
    examples=[]
    stats={}
    columns=None
    for i,(uid,pair) in enumerate(tasks):
        info,checks=histories(root,'tail'+key[3:],i,pair,uid,s,prev,old)
        path=item(root,key,i)
        z=read(path)
        assert z['key']==uid and all(z[k]==v for k,v in info.items())
        log_file=path.with_suffix('.log')
        assert digest(log_file)==z['log']
        events=[json.loads(line) for line in log_file.read_text().splitlines()]
        log=iter(events)
        assert next(log)==dict(phase='begin',reduced=True) and next(log)==dict(phase='ready',**info)
        assert next(log)==dict(phase='guarded',reduced=False)
        assert len(z['frames'])==2 and len(z['controls'])==(2 if s['smoke'] else 0)
        for f,(plans,prompts,levels,repeated) in enumerate(checks):
            seen=[{} for _ in range(4)]
            for m,(k,v) in enumerate(zip(d.WIDTHS,z['frames'][f],strict=True)):
                assert next(log)==dict(phase='grid',flip=f,k=k)
                assert v['k']==k and len(v['answers'])==4
                verify_meta(v['meta'],plans[m],k,s['model'])
                for j,(row,(_,seq)) in enumerate(zip(v['answers'],prompts,strict=True)):
                    for a,(batch,active,width) in enumerate(zip(row,counts(k),[k,k,5*k//8],strict=True)):
                        assert next(log)==dict(phase='before',j=j,batch=a)
                        assert next(log)==dict(phase='after',j=j,batch=a,output=batch)
                        result(batch,active,width,seq,s)
                    seen[j].update(flatten(row,k))
                assert next(log)==dict(phase='sealed',sha=d.digest(v))
            for j,(slot,_) in enumerate(prompts):
                initial,repeat=comparison(levels,repeated,j)
                header=list(seen[j])+['I.'+k for k in initial]+['II.'+k for k in repeat]
                if columns is None:columns=header
                assert columns==header and len(set(header))==162
                examples.append(anonymize(ids[uid],f,j,slot,pair,seen[j],initial,repeat))
        if s['smoke']:
            for f,items in enumerate(z['controls']):
                for m,(k,t) in enumerate(zip(d.WIDTHS,items,strict=True)):
                    assert next(log)==dict(phase='control',flip=f,k=k)
                    controls(t,z['frames'][f][m],log,s,pair[0],checks[f][1][0][1],f==0,stats)
                    reference(t,log,k,checks[f][1][0][1],s)
                    assert next(log)==dict(phase='certified',sha=d.digest(t))
        assert next(log)==dict(phase='restored',reduced=True,calls=count_forwards(z))
        assert next(log)==dict(phase='end') and not list(log)
        assert len(events)==(301 if s['smoke'] else 109)
        assert all(math.isfinite(v) and v>0 for v in [z['encode'],z['normal'],z['setup'],*z['grids']])
        assert z['seconds']==z['normal']+z['extra'] and sum(z['grids'])+z['encode']<=z['normal']
        assert 0<z['primary_MB']<=z['peak_MB']<23000 and len(z['grids'])==4
        assert (z['extra']>0)==s['smoke'] and (s['smoke'] or z['extra']==0)
        one={k:z[k] for k in ('setup','encode','grids','normal','extra','primary_MB','peak_MB')}
        meta.append(dict(**one,sha=digest(path),events=len(events)))
    examples.sort(key=lambda x:x['group'])
    assert len(examples)==s['questions']
    if s['smoke']:assert {k:len(v) for k,v in stats.items()}==dict(math=72,default=72,single=136)
    else:
        assert sum(q['slot']!=q['annotated'] for q in examples)==16
        assert sum(q['same_total'] for q in examples)==16 and not stats
    return (dict(name=key,groups=s['blocks'],columns=columns,fields=list(FIELDS),examples=examples),meta,stats)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    records,rows,numerical=recover(args.work,args.key)
    print(len(rows),'pairs',len(records['examples']),'requests',{n:len(v) for n,v in numerical.items()})
    if 'sm' not in args.key:
        dest=args.work/'graded'/'receipts'/(args.key+'.json.gz')
        store_grade(records,dest)
        if args.require_identical:assert records==json.loads(gzip.decompress((DATA/dest.name).read_bytes()))
