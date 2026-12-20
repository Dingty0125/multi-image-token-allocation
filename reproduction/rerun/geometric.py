"""Verify positions, split prefixes, prompts, parent scores and every generated token record."""
import argparse
from hashlib import sha256
from pathlib import Path
import math,os,re
from .score import (amount,clean,score,plan,checked,read,item,digest,inventory,store_grade,request,request_choice)
from .strength import verify_token
from analysis import geometric as result
from geometric_design import masks,positions,RATES,ARMS,CAP

KEYS=['zx'+name+m for name in result.PANELS for m in '3s']
SMOKE=['zx'+d+'sm'+m for d in 'ch' for m in '3s']


def check_sha(x):
    assert re.fullmatch('[0-9a-f]{64}',x)


def direct(row,n,size,eos):
    assert row['check']==dict(length=size,rows=n)
    assert len(row['answers'])==n
    for v in row['answers']:verify_token(v,eos)


def verify_level(row,s,cfg,full_len):
    smol=s['model']=='smol2'
    depth,bytes_at,start,n=(24,196608,29,810) if smol else (36,36864,18,768)
    k=cfg['k']
    assert row['kv']==3*(k+start)*bytes_at
    actions=cfg['schedule']['outputs']
    assert len(row['outputs'])==len(actions)
    for y in row['outputs']:verify_token(y,s['eos'])
    steps=max(v['generated'] for v in row['outputs'])
    sizes=cfg['schedule']['sizes']
    active=[[sizes[j],k-sizes[j]] for j,_,_ in actions]
    check=dict(layers=depth,verified=2*depth,cut=k+start,seq=full_len-n+k,
               hooks=depth*steps if s['smoke'] else 0,steps=steps,active=active)
    assert row['check']==check
    a=row['anchors']
    if not s['smoke']:assert not a
    else:
        assert len(a['top'])==len(a['cos'])==3 and min(a['cos'])>.99 and max(a['cos'])<1.01
        direct(a['direct'],3,full_len-n+k,s['eos'])
        assert a['reverse']['answers'][::-1]==row['outputs']
        assert a['reverse']['check']=={**check,'active':active[::-1]}


def verify_prompt(row,s,text,anchor,j):
    smol=s['model']=='smol2'
    assert row['prompt_sha']==sha256(text.encode()).hexdigest() and row['key']==j
    check_sha(row['user_sha'])
    pack=row['pack']
    check_sha(pack['pos_sha'])
    check_sha(pack['text_sha'])
    length=pack['full_len']
    n=s['settings']['n']
    assert length>2*n+(29 if smol else 18)
    assert pack.get('ids',False)==s['smoke']
    if smol:assert pack['end']==length-1 and 0<=pack['start']<29
    else:
        assert row['user_sha']==sha256(str(anchor['user']).encode('ascii')).hexdigest()
        assert anchor['pack'].items()<=pack.items()
    for level,cfg in zip(row['levels'],s['settings']['levels'],strict=True):
        verify_level(level,s,cfg,length)
    direct(row['full'],1,length,s['eos'])
    direct(row['one'],2,length-2*n+384,s['eos'])
    op=row['official']
    if s['smoke']:
        assert sorted(op['eos'])==s['eos'] and op['cos']>.99 and op['visual_cos']>.999
        for name in ('manual_x','official_x','ids'):check_sha(op[name])
        assert op['same']==(op['manual']==op['generated'])
        assert op['manual']==row['full']['answers'][0]['tokens']
        assert op['exact_vision']==(op['manual_x']==op['official_x'])
        assert 1<=len(op['steps'])==len(op['generated'])<=CAP
    else:assert not op


def answers(row):
    vals=[row['levels'][i]['outputs'][k] for i,k in positions().values()]
    return vals+row['full']['answers']+row['one']['answers']


def code(dataset,pair,target,vals):
    def field(r):
        return r['totals'][0] if dataset=='cord' else r['label']
    normalize=amount if dataset=='cord' else clean
    refs=list(map(field,pair))
    same=normalize(refs[0])==normalize(refs[1])
    literal_same=refs[0].strip().casefold()==refs[1].strip().casefold()
    def mark(v):
        p=v['pred']
        a,b=[score(dataset,p,pair[i]) for i in [target,1-target]]
        return (a['correct'],a['strict'],b['correct'],b['strict'],int(v['capped']),
                int(v['margin']==0),int(0 in v['gaps']),int(normalize(p) in (None,'')))
    z=dict(zip(result.FIELDS,map(list,zip(*map(mark,vals))),strict=True))
    return dict(same=same,literal_same=literal_same,**z)


def generate(root,key,smoke=False):
    if key not in (SMOKE if smoke else KEYS):raise KeyError(key)
    for task in plan([key]):checked(task,root)
    s=read(root/key/'spec.json')
    smol=key.endswith('s')
    src='photo' if key.startswith('zxh') else 'cord'
    parent='rktrain3' if key.startswith('zxtrain') else 'p'+key[2]+('dev3' if smoke else 'eval3')
    assert s['model']==('smol2' if smol else '3b') and s['dataset']==src and s['smoke']==smoke
    assert s['source']==parent and s['selector']=='3b'
    assert s['origin']==digest(root/parent/'spec.json')
    before=read(root/parent/'spec.json')
    assert before['model']=='3b' and not before['smoke']
    assert s['versions'].items()<=before['versions'].items() and before['sources'].items()<=s['sources'].items()
    assert s['settings']==masks(src,smol) and s['backend']=='math' and s['eos'] and s['cap']==CAP==24
    assert RATES==result.RATES and ARMS==result.ARMS and list(positions())==result.COLUMNS[:21]
    records,stats,index=inventory(root,src,s['split'])
    assert stats==s['stats']==before['stats'] and index==s['index']==before['index'] and len(records)==before['blocks']
    if smol:
        f=Path(__file__).with_name('SmolVLM2.json')
        assert s['manifest']==digest(f) and s['longest_edge']==768
        assert all(s[k]==read(f)[k] for k in ('repo','revision'))
    if smoke:records=records[:1]
    assert s['questions']==8*len(records) and len(records)==s['blocks']
    ids={uid:j for j,uid in enumerate(sorted(x[0] for x in records))}
    assert len(ids)==len(records)
    rows=[]
    for i,(uid,pair) in enumerate(records):
        z=read(item(root,key,i))
        src_file=item(root,parent,i)
        before=read(src_file)
        assert z['parent']==digest(src_file) and z['key']==before['key']==uid
        assert before['uids']==[v['uid'] for v in pair] and 0<z['seconds']<math.inf
        assert len(z['views'])==len(before['orders'])==2
        for f,v in enumerate(z['views']):
            info=v['info']
            if smol:
                assert len(info['prefix'])==839 and len(info['visual'])==2 and info['suffix']
                assert info['prefix']==z['views'][0]['info']['prefix']
                assert info['suffix']==z['views'][0]['info']['suffix']
                for x in info['visual']:check_sha(x)
                if smoke:assert info['official'] and info['cos']>.999
            else:assert info==dict(visual=before['value'][::1-2*f])
            feed=before['orders'][f]
            assert feed['flip']==f and len(v['answers'])==len(feed['prompts'])==4
            for j,row in enumerate(v['answers']):
                text=request(src,pair,*divmod(j,2))
                verify_prompt(row,s,text,feed['prompts'][j],j)
                assert row['user_sha']==z['views'][0]['answers'][j]['user_sha']
                slot=request_choice(text,feed['signals'])
                y=(j//2)^(j%2)
                grades=code(src,pair,y,answers(row))
                rows.append(dict(group=ids[uid],display=f,prompt=j,slot=slot,annotated=y^f,**grades))
    rows.sort(key=lambda v:v['group'])
    out=dict(name=key,model=s['model'],dataset=src,columns=result.COLUMNS,groups=len(ids),examples=rows)
    return out if smoke else result.validate(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    args=p.parse_args()
    os.umask(0o077)
    for key in args.keys:
        out=generate(args.work,key)
        dest=args.work/'graded'/'geometric'/(key+'.json.gz')
        store_grade(out,dest)
        assert out==result.read(dest)
        if args.require_identical:assert out==result.read(result.DATA/dest.name)
        print(key,result.summary(out)['route_hits'],out['groups'])

if __name__=='__main__':
    main()
