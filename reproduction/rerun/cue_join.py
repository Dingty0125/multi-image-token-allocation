"""Recover text-only matches under all permutations and join audited W and cue runs."""
from pathlib import Path
from itertools import permutations
from collections import Counter
from hashlib import sha256
import argparse
from . import ri as raw, cue_scores as signal
from .score import digest,read,item,store_grade,inventory,request,parse,amount
from .strength import verify_token
from analysis import cue_inputs as a
from ri_design import canonical,transform,same_bag,menu


def schedule(text):
    fields=[]
    for s in text:
        task,term,negative=parse(canonical(s))
        assert task=='cord' and term and type(negative) is int and negative in (0,1)
        fields.append((term,int(negative)))
    return a.matching(fields),fields


def audit(text,w):
    assert len(w)==len(text)==4
    # Make every raw position the supplier and recipient at every possible offset.
    final=None
    for perm in permutations(range(4)):
        plan,detail=schedule([text[i] for i in perm])
        back={law:[perm[dest[perm.index(i)]] for i in range(4)] for law,dest in plan.items()}
        if final is not None:assert final==back
        final=back
        fields=[detail[perm.index(i)] for i in range(4)]
    assert len(set(map(tuple,final.values())))==3
    for i,r in enumerate(w):
        assert r['prompt_sha']==sha256(text[i].encode()).hexdigest()
        f=w[final['L'][i]]
        moves=same_bag(r['user'],f['user'])
        assert len(moves)==2 and f['span']==r['span'] and r['pack']['pos_sha']==f['pack']['pos_sha']
        assert r['ri']==f['ri'] and r['membership']==f['membership']
        for law in ('C','T'):
            assert sorted(w[final[law][i]]['user'])!=sorted(r['user'])
    return final,fields


def extract(record,grade,target,eos,counts):
    # Each distinct row in either batch is a separate physical emission.
    at=record['levels'][-1]
    assert at['k']==384 and at['direct']['check']['rows']==14
    bank=dict(zip(menu(384),at['direct']['answers'],strict=True))
    bank.update(dict(zip(('R0','R1'),record['one']['answers'],strict=True)))
    for k in ('SG','GS','SS','GG','RR'):
        ids=raw.ids(record['membership'][1][k])
        assert len(ids)==384 and sum(i<384 for i in ids)==192
    values=[bank[k] for k in a.ACT]
    for j,x in zip(a.COLS,values,strict=True):
        verify_token(x,eos)
        cap=x['tokens'][-1] not in eos
        tie=min(x['gaps'])==0.
        label=target['totals'][0]
        exact=int(x['pred'].strip().casefold()==label.strip().casefold())
        parsed=int(amount(x['pred'])==amount(label))
        assert amount(label) is not None
        assert (exact,parsed,cap,tie)==tuple(grade[k][j] for k in ('exact','score','cap','tie'))
        counts['regraded']+=1
        counts['cap']+=int(cap)
        counts['tie']+=int(tie)
        counts['ambiguous']+=int(cap or tie)
    out=dict(generated=[x['generated'] for x in values],amount=[],text=[],sequence=[])
    for i in (0,2):
        x,y=values[i:i+2]
        out['amount'].append(int(amount(x['pred'])!=amount(y['pred'])))
        out['text'].append(int(x['pred']!=y['pred']))
        out['sequence'].append(int(x['tokens']!=y['tokens']))
    return out


def generate(work,base):
    for k in (*a.ri.KEYS,'cptrain3'):
        assert read(work/k/'spec.json')['blocks']==186
    signal.gate(signal.generate(work,'cpsm3')[1])
    calls,meta=signal.generate(work,'cptrain3')
    grades={}
    eos={}
    for m in a.READERS:
        key='ritrain'+m
        fresh,_=raw.generate(work,key)
        grades[m]=a.ri.read(base/'ri'/(key+'.json.gz'))
        assert fresh==grades[m]
        eos[m]=read(work/key/'spec.json')['eos']
    cases,_,_=inventory(work,'cord','train')
    mapping={u:i for i,u in enumerate(sorted(k for k,_ in cases))}
    assert len(mapping)==len(cases)==186
    counts=Counter()
    bykey={}
    for i,(uid,pair) in enumerate(cases):
        g=mapping[uid]
        src={m:read(item(work,'ritrain'+m,i)) for m in a.READERS}
        det=read(item(work,'cptrain3',i))
        assert all(src[m]['key']==uid==det['key'] for m in a.READERS)
        for order in range(2):
            text=[transform(request('cord',pair,*divmod(j,2))) for j in range(4)]
            records={m:[r['W'] for r in src[m]['galleries'][order]['answers']] for m in a.READERS}
            schedule3,fields=audit(text,records['3'])
            assert (schedule3,fields)==audit(text,records['7'])
            counts['permutations']+=48
            # From here on the text-only plan is frozen. Verify the construction separately.
            chosen=[]
            cues=[]
            for c in range(2):
                cue=fields[2*c][0]
                assert fields[2*c+1][0]==cue==pair[c]['query']
                sub=calls[4*i+2*order+c]
                assert (sub['group'],sub['order'],sub['cue'])==(i,order,c)
                x=det['orders'][order]['records'][cue]
                assert sub['long']==x['48']['ll']['scores'] and sub['short']==x['24']['ll']['scores']
                cues.append({k:sub[k] for k in ('long','short','steps')})
            for j,(word,b) in enumerate(fields):
                assert b==j%2 and len({tuple(r[j]['user']) for r in records.values()})==1
                positive=j//2
                y=positive^b
                for law,match in schedule3.items():
                    k=match[j]
                    assert (y==(k//2^(k%2)))==(law=='C')
                outputs={}
                for m in a.READERS:
                    r=records[m][j]
                    y0=grades[m]['examples'][8*g+4*order+j]
                    assert y0['annotated']==(y^order)
                    outputs[m]=extract(r,y0,pair[y],eos[m],counts)
                chosen.append(dict(cue=positive,negative=b,reader_text=records['3'][j]['pack']['full_len']-768,outputs=outputs))
            assert (g,order) not in bykey
            bykey[g,order]=dict(group=g,order=order,cues=cues,partners=schedule3,rows=chosen)
    assert counts['permutations']==17856 and counts['regraded']==23808
    obj=dict(version=1,columns=list(a.ACT),displays=[bykey[k] for k in sorted(bykey)])
    a.check(obj,grades)
    return obj,dict(**counts,selector=meta)


def save(base,obj):
    dest=base/a.DATA.name/a.FILENAME
    store_grade(obj,dest)
    return dest


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    t=p.parse_args()
    root=t.work/'graded'
    obj,checks=generate(t.work,root)
    save(root,obj)
    assert a.read(root)[0]==obj
    if t.require_identical:assert obj==a.read()[0]
    print(checks)
