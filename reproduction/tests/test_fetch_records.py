"""Simulate the exact pilot file and token schema using invented grades on artificial grids."""
from base64 import b64encode
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from rerun import fetch_records as r,fetch_grades as grade
from rerun.fetch import fetch_design as d

a=r.geo
Z='0'*64


def path(steps):
    return dict(tokens=[23]*(steps-1)+[151645],top=[[23,44]]*(steps-1)+[[151645,23]],
                logits=[[9.,8.]]*steps,gaps=[1.]*steps,margin=1.,pred='test',capped=False,generated=steps)


def simulation(w,words,sal,visible):
    # Build marker positions from explicit original grid offsets.
    pos,vi,cut=a.layout.qwen(2,words)
    pack=dict(start=15,end=int(pos[0,-1]),pos_sha=a.fingerprint(pos),text_sha=Z,full_len=pos.shape[1])
    mine=dict(visible=visible,words=words,width=2048,pack=pack,ids=Z,user=Z,input=Z,prompt=Z)
    layouts=d.layouts(r.ref.ranks(sal),w)
    masks=layouts[0]
    seq=words+407
    recipe=d.branch(w)
    def counts(i):
        n=sum(u<768 for u in masks[i])
        return [n,384-n]
    def direct(rows):
        return dict(answers=[path(1+i%3) for i in rows],check=dict(seq=seq))
    def split(rows):
        t=direct(rows)
        size=max(z['generated'] for z in t['answers'])
        t['check'].update(steps=size,cut=402,hooks=size*36,layers=36,verified=72,
                          active=[counts(recipe[i][0]) for i in rows])
        return t
    all21=split(range(21))
    ix=np.array([sorted([*range(15),783,784,1553,*[15+j+2*(j//768) for j in row]])
                 for row in masks],dtype='<i8')
    full=np.hstack([ix,np.tile(np.arange(1554,1559+words),(4,1))])
    def meta(rev):
        index=ix[::-1] if rev else ix
        proof=dict(orig=a.fingerprint(index),positions=a.fingerprint(pos[:,index]),
                   change=Z,mapping=r.ref.content(layouts))
        return dict(layers=36,prefix=36,first=Z,cache=4*402*36864,immutable=72,positions=proof)
    def comparison(n):
        return dict(cos=[1.]*n,top=[True]*n,max_abs=[0.]*n)
    single=[split([j]) for j in range(21)]
    controls=dict(independent=dict(positions=a.fingerprint(pos[:,full]),embeddings=Z,source=Z),
                  prefix=dict(output=all21,meta=meta(True),match=True,first=comparison(21)),
                  suffix=dict(output=all21,meta=meta(False),match=True,first=comparison(21)),
                  single=dict(outputs=single,first=comparison(21)))
    for k in ('math','unforced'):
        controls[k]=dict(output=direct([4,19,15,20]),first=comparison(4))
    rec=dict(identity=mine,winner=w,recipe=[list(t) for t in recipe],meta=meta(False),output=all21)
    flags=dict(initial=True,reader=False,restored=True,forwards=4)
    warm=dict(**rec,precision=flags)
    stock=deepcopy(rec)
    stock['identity']['pack']['ids']=True
    out=dict(**stock,precision=dict(flags,forwards=60),checks=controls)
    view=dict(warm=warm,repeat0=warm,repeat1=warm,repeat2=warm,ordinary=stock,**controls)
    return dict(ordinary=warm,controlled=out,times=[.6,.7,.8]),view


def write(file,v):
    file.write_text(json.dumps(v,sort_keys=True))
    return r.digest(file)


def fixture(root):
    work=root/'listsm3'
    work.mkdir()
    origin=root/'lfsm3'
    origin.mkdir()
    events=[dict(event='setup',mode='dev',spec=Z),dict(event='model',setup=2.,load=3.,peak=98765)]
    commits=[]
    proofs=[]
    prompts=[]
    counter=Counter()
    time=5.
    groups={}
    for i,(m,words,w) in enumerate(((19,43,1),(9,31,0))):
        k=('external','long')[i]
        times=dict(setup=2.,load=3.,seconds=9.,peak=98765)
        meta=dict(panel=k,id=i,input=i,unit=i)
        sal=np.arange(768,dtype='<f4')
        codes=b64encode(sal.tobytes()).decode()
        ranking=r.ref.content(list(range(767,-1,-1)))
        values=dict(saliency=codes,feature=Z)
        pix=[[Z,False] for j in range(m)]
        visible=dict(words=words-10,raw=Z,encoded=Z,question_sha=Z)
        scores=([0.,1.] if w else [1.,0.])+[-1.]*(m-2)
        full=r.ref.rerank(scores)[0]
        q=dict(visible=visible,original=dict(rank=full,scores=scores))
        base=dict(**meta,pixels=pix,queries=[q],visual=[values]*m)
        parent=write(origin/f'{i:04d}.json',base)
        pages=[dict(slot=t,order=ranking,pixel=pix[t],feature=Z,first=.2,seconds=.22) for t in range(2)]
        array=[]
        for side in (w,1-w):
            cell,view=simulation(side,words,[sal.tolist()]*2,visible)
            r.decodes(cell,counter)
            array.append(cell)
            for name in r.CHECKS:
                path=work/f'check_{i}_0_{side}_{name}.json'
                h=write(path,view[name])
                time+=.1
                events.append(dict(event='check',name=path.name,sha=h,seconds=time))
        prompts.append(dict(prompt=Z,words=words,user=Z,ids=Z))
        block=dict(**meta,**times,pages=pages,parent=parent,pixels=r.ref.content(pix),
                   inputs=[dict(index=0,winner=w,pair=[0,1],cells=array)])
        h=write(work/f'{i:04d}.json',block)
        time+=9.
        commits.append(h)
        proofs.append(parent)
        events.append(dict(event='saved',block=i+1,total=2,panel=k,sha=h,peak=98765,seconds=time,
                          inputs=i+1,calls=(i+1)*352,pages=19+i*9,selected=(i+1)*2,remaining=1-i))
        groups[k,i]=[(Z,'MP' if i else 'Int',[['test']])]
    files=r.ref.content(proofs)
    (work/'spec.json').write_text('{}')
    cpu=dict(cpu='PASS',ids=dict(dev=dict(files=files,prompts=r.ref.content(prompts),count=2)),
             sources=dict(r.sources(),fetch_cpu=r.digest(r.FOLDER/'fetch_cpu.py')))
    (root/'list_cpu.log').write_text(r.CPU_CHECK+'\n'+json.dumps(cpu)+'\n')
    write(root/'listsm3-decodes.log',dict(decodes=dict(files=r.ref.content(commits),counts=counter)))
    events.append(dict(event='COMPLETE',calls=704,seconds=time+1,peak=98765,files=files,prompts=r.ref.content(prompts)))
    lines=['ACTIVE_START 10000000000',*map(json.dumps,events),'ACTIVE_STOP 40000000001 0']
    (root/'listsm3.log').write_text('\n'.join(lines)+'\n')
    return files,groups


class Replay(unittest.TestCase):
    def test_synthetic_dev(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            files,groups=fixture(root)
            saved=({'files':files},{'timing':{}})
            warm=r.digest(root/'listsm3/check_0_0_1_warm.json')
            with patch.object(r,'EARLIER_WARM',warm),patch.object(r.ref,'recount',return_value=saved),patch.object(r,'specification',return_value=Z),\
                    patch.object(grade,'references',return_value=groups):
                record=r.check(root,'dev')
                self.assertEqual(record['counts']['calls'],704)
                self.assertEqual(record['counts']['forwards'],304)
                self.assertEqual(record['clock']['charged'],31)
                self.assertEqual(record['carry'],14)
                self.assertEqual(record['forecast']['D'],45)
                self.assertEqual(record['forecast']['remaining'],7155)
                with patch.object(r,'EARLIER_WARM',Z):
                    with self.assertRaises(AssertionError):r.check(root,'dev')
                cpu=root/'list_cpu.log'
                saved_cpu=cpu.read_text()
                cpu.write_text(saved_cpu.replace(r.CPU_CHECK,''))
                with self.assertRaises(AssertionError):r.check(root,'dev')
                cpu.write_text(saved_cpu)
                self.assertEqual(record['decoded_from_blocks']['calls'],452)
                self.assertTrue(record['forecast']['fits'])
                _,val=grade.evaluate(root,record)
                self.assertEqual(val['math']['min_cos'],1.)
                log=root/'listsm3.log'
                old=log.read_text()
                log.write_text(old.replace('40000000001 0','40000000001 137'))
                with self.assertRaises(AssertionError):r.check(root,'dev')
                log.write_text(old)
                f=root/'listsm3/0001.json'
                row=r.read(f)
                row['inputs'][0]['cells'][1]['ordinary']['output']['answers'][7]['logits'][0][1]=9.
                write(f,row)
                with self.assertRaises(AssertionError):r.check(root,'dev')
                with self.assertRaises(AssertionError):grade.evaluate(root,record)

    def test_seconds(self):
        self.assertEqual(r.duration(100,1000000100),1)
        self.assertEqual(r.duration(100,1000000101),2)
        with self.assertRaises(AssertionError):r.duration(100,100)


if __name__=='__main__':unittest.main()
