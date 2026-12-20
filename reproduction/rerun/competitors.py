"""Reconstruct categorical responses and check all selected answers against original endpoint grades."""
from hashlib import sha256
import argparse
from pathlib import Path
from analysis import competitors as a,rates,rate_limits
from .score import read,item,inventory,request,amount,clean,score,store_grade
from .rate_limits import enrich
from .receipt_rates import generate as receipts


def classify(dataset,pred,target,other):
    x=score(dataset,pred,target)
    y=score(dataset,pred,other)
    result=[]
    for field in ('correct','strict'):
        assert x[field]+y[field]<=1
        result.append('T' if x[field] else ('R' if y[field] else 'U'))
    result.append(int(dataset=='cord' and amount(pred) is None))
    return result


def generate(root,key):
    if key not in a.KEYS:raise KeyError(key)
    alt=key.startswith('rk')
    source=receipts(root,key) if alt else enrich(root,key)
    dataset=source['dataset']
    groups,_,_=inventory(root,dataset,'train' if alt else 'eval')
    ids={uid:i for i,uid in enumerate(sorted(uid for uid,_ in groups))}
    assert len(ids)==len(groups)==source['groups'] and len(source['examples'])==8*len(groups)
    settings=read(root/key/'spec.json')['settings']
    rows=[]
    for i,(uid,labels) in enumerate(groups):
        def normalized(label):
            return amount(label['totals'][0]) if dataset=='cord' else clean(label['label'])
        same=normalized(labels[0])==normalized(labels[1])
        data=read(item(root,key,i))
        assert data['key']==uid and len(data['galleries'])==2
        for f,g in enumerate(data['galleries']):
            for j,outputs in enumerate(zip(*(z['answers'] for z in g['levels']),strict=True)):
                v=4*f+j
                r=source['examples'][ids[uid]*8+v]
                assert r['group']==ids[uid]
                x,b=divmod(j,2)
                assert r['annotated']==(x^b^f)
                s=request(dataset,labels,x,b)
                assert len(outputs)==4 and all(t['key']==j and t['prompt_sha']==sha256(s.encode()).hexdigest() for t in outputs)
                if alt:assert r['same_total']==same
                if same:
                    assert alt
                    continue
                target=labels[x^b]
                rival=labels[1^(x^b)]
                d=r['slot']
                rec=dict(group=ids[uid],position=v,pick=d,source=r['annotated'],
                         score='',exact='',cap=[],tie=[],fail=[])
                for t in rates.RATES:
                    level=int(t[1])-1
                    config=settings[level]['lookup']['native' if t[0]=='n' else 'fixed'][d]
                    for action in 'MC':
                        idx=rate_limits.lookup(t,action,d)
                        prediction=outputs[level]['outputs'][config[action]]
                        use,literal,invalid=classify(dataset,prediction['pred'],target,rival)
                        assert (use=='T')==r['score'][idx] and (literal=='T')==r['exact'][idx]
                        assert r['cap'][idx]==int(prediction['capped'])
                        assert r['tie'][idx]==int(prediction['margin']==0)
                        if alt:assert invalid==r['fail'][idx]
                        rec['score']+=use
                        rec['exact']+=literal
                        rec['cap'].append(r['cap'][idx])
                        rec['tie'].append(r['tie'][idx])
                        rec['fail'].append(invalid)
                rows.append(rec)
    rows.sort(key=lambda r:(r['group'],r['position']))
    full={}
    for metric in ('score','exact'):
        avg=rates.report(source,metric)
        full[metric]=[avg[t+'.M-C'] if '-' not in t else avg['n4.M-C']-avg[t[-2:]+'.M-C']
                      for t in a.LEVELS]
    summary=dict(name=key,dataset=dataset,schedule=list(rates.RATES),rows=rows,
                 groups=len(groups),eligible=len({r['group'] for r in rows}),full=full)
    return summary,source


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('keys',nargs='+',choices=a.KEYS)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--require-identical',action='store_true')
    opts=p.parse_args()
    for key in opts.keys:
        z,base=generate(opts.work,key)
        dest=opts.work/'graded'/'competitors'/(key+'.json.gz')
        store_grade(z,dest)
        assert a.read(dest)==z
        if opts.require_identical:assert a.read(a.DATA/dest.name)==z
        print(key,z['groups'],z['eligible'],len(z['rows']))
