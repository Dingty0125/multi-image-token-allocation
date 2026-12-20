"""Join one selected request to both existing executions before any new inferences."""
from hashlib import sha256
from math import isfinite
from .score import read,request,score,amount,inventory,digest,checked,plan
from .strength import validate_level,verify_token
from analysis import dense_case as study
from analysis import split_example as example
import dense_design as design
from polar_design3 import pick
from strength_design import recipe
from fraction_design import schedule


def histories(root,smoke,verify=True):
    a,b,i=design.parents(smoke)
    if verify:
        for task in plan([b]):checked(task,root)
    s,t=[read(root/n/'spec.json') for n in (a,b)]
    split='dev' if smoke else 'train'
    tasks,stats,index=inventory(root,'cord',split)
    if smoke:tasks=tasks[:1]
    j,(uid,pair)=design.selection(tasks,smoke)
    assert i==j and stats==s['stats']==t['stats']
    assert index==s['index']==t['index'] and s['versions']==t['versions']
    assert t['parents']=={a:digest(root/a/'spec.json')}
    assert t['settings']==[recipe(k) for k in study.WIDTHS]
    assert s['smoke']==t['smoke']==smoke and s['split']==t['split']==split
    assert t['model']==s['model']=='3b' and (s['sources'].items()<=t['sources'].items())
    assert s['dataset']==t['dataset']=='cord' and s['cap']==t['cap']==24
    file=f'{i:04d}.json'
    old,new=[read(root/n/file) for n in (a,b)]
    assert new['parents']=={a:digest(root/a/file)} and old['detector'] is None
    assert uid==old['key']==new['key'] and old['value']==new['value']
    assert old['uids']==new['uids']==[x['uid'] for x in pair]
    assert design.PROMPT==1
    if not smoke:
        assert design.RANK==157 and i==174 and len(tasks)==186
        assert len({amount(r['totals'][0]) for r in pair})==2
    frames=[]
    for f in ([0,1] if smoke else [0]):
        order=old['orders'][f]
        orig=old['galleries'][f]
        rep=new['galleries'][f]
        assert order['flip']==f and len(rep['levels'])==2 and len(orig['levels'])==4
        for n,step in enumerate((0,3)):
            validate_level(rep['levels'][n],orig['levels'][step],old['weights'][::1-2*f],
                           t['settings'][n],t)
        j=design.PROMPT
        text=request('cord',pair,*divmod(j,2))
        prompt=order['prompts'][j]
        assert prompt['neg']==1 and prompt['prompt_sha']==sha256(text.encode()).hexdigest()
        user=sha256(str(prompt['user']).encode('ascii')).hexdigest()
        for level in orig['levels']+rep['levels']:
            y=level['answers'][j]
            assert y['user_sha']==user and y['prompt_sha']==prompt['prompt_sha']
            assert y['key']==j and y['pack']==prompt['pack']
        ll=order['signals'][prompt['name']]['ll']
        assert all(isfinite(q) for q in ll['scores']) and ll['visual']==96
        d=pick(ll['scores'],True)
        assert d==int(ll['scores'][1]<ll['scores'][0])
        if not smoke:assert d==1
        frames.append(dict(orient=f,prompt=j,slot=d,sweep=design.digest(orig),repeat=design.digest(rep),
                           user_sha=user,prompt_sha=prompt['prompt_sha'],pack=prompt['pack']))
    return dict(a=a,b=b,index=index,stats=stats,key=uid,parents={z:digest(root/z/'spec.json') for z in (a,b)},
                parent_files={z:digest(root/z/file) for z in (a,b)},old=old,new=new,s=s,t=t,
                pair=pair,frames=frames)


def lookup(h,f,expanded,k):
    """Return the historical fixed-total actions in predicted-page coordinates."""
    d=h['frames'][f]['slot']
    if expanded:
        src='new'
        ind=int(k==384)
        label='f1' if k==96 else 'n4'
        config=recipe(k)
        sizes=config['counts']
        acts=config['actions']
        start=config['lookup'][label][0][0]['B']
    else:
        src='old'
        ind=3*int(k==384)
        config=schedule(384,k)
        sizes=config['sizes']
        acts=config['outputs']
        start=config['lookup']['fixed'][0]['B']
    values=h[src]['galleries'][f]['levels'][ind]['answers'][1]['outputs']
    assert len(values)==len(acts)
    out={}
    for j,(row,l,r) in enumerate(acts):
        if j<start:continue
        assert l+r==384
        key=((sizes[row],k-sizes[row])[d],(l,r)[d])
        assert key not in out
        out[key]=values[j]
    assert len(out)==(25 if expanded else 7)
    return out


class Classes:
    def __init__(self,h):
        self.h=h
        self.txt={}
        self.tok={}
        self.pair=h['pair']
        self.requested,self.rival=[amount(self.pair[j]['totals'][0]) for j in (1,0)]
        assert self.requested!=self.rival and None not in (self.requested,self.rival)

    def row(self,r,s,raw,trace=True):
        pred=raw["pred"]
        if trace:verify_token(raw,self.h['t']['eos'])
        assert isinstance(pred,str)
        assert isfinite(raw['margin']) and raw['margin']>=0
        assert 1<=raw['generated']<=24 and (not raw['capped'] or raw['generated']==24)
        z=amount(pred)
        mark=0 if z==self.requested else 1 if z==self.rival else 3 if z is None else 2
        score0=score('cord',pred,self.pair[1])
        assert score0['correct']==int(mark==0)
        t=self.txt.setdefault(pred,len(self.txt))
        u=self.tok.setdefault(tuple(raw['tokens']),len(self.tok)) if trace else None
        return [r,s,score0['correct'],score0['strict'],mark,t,u,raw['generated'],int(raw['capped']),
                int(raw['margin']==0),int(0 in raw['gaps']) if trace else None]

    def historical(self):
        data={}
        for expanded,name in enumerate(('original','repeat')):
            data[name]={}
            for k in study.WIDTHS:
                vals=lookup(self.h,0,expanded,k)
                splits=[j for j in study.OLD if j!=192] if expanded else [48,336]
                keys=[(k//2,192)]+[q for z in splits for q in ((k//2,z),(k*z//384,192),(k*z//384,z))]
                assert set(keys)==set(vals)
                rows=[self.row(*q,vals[q],bool(expanded)) for q in keys]
                study.table(rows,k,name)
                data[name][str(k)]=rows
        return data


def selection_check(h):
    frozen=example.read()
    example.check(frozen)
    assert frozen['row']==1257 and not h['s']['smoke']
    u=Classes(h)
    first=u.historical()
    hist={key:{int(k):study.table(v,int(k),key) for k,v in ds.items()} for key,ds in first.items()}
    for i in study.GRADES.values():
        a=study.main_pattern(hist,i)
        assert all(v['chosen_switch'] and v['clear_switch'] for v in a.values())
    sequence=[]
    for k in (96,384):
        z=lookup(h,0,True,k)
        shares=[(14,1)]+[(j,d) for j in (10,12,14,15) for d in (0,1) if (j,d)!=(14,1)]
        axis=[(j if d==1 else 16-j) for j,d in shares]
        ordered=[(k//2,192),(k*7//8,336)]
        ordered.extend((k//2,j*24) for j in axis)
        ordered.extend((k*j//16,192) for j in axis)
        sequence.extend(z[q] for q in ordered)
    # These are the 36 entries released with the original nine-choice witness.
    texts,tokens={},{}
    for i,x in enumerate(sequence):
        assert texts.setdefault(x['pred'],len(texts))==frozen['answers'][i]
        assert tokens.setdefault(tuple(x['tokens']),len(tokens))==frozen['token_classes'][i]
        row=u.row(1,1,x)
        assert row[4]+1==frozen['marks'][i]
        exact,cap,gap=frozen['measurements'][i]
        assert exact==row[3] and cap==row[8] and gap==min(x['gaps'])
    return len(texts),len(tokens)
