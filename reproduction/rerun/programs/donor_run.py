"""Replace two rank bands with contextual vectors from a disjoint donor receipt."""
from hashlib import sha256
from pathlib import Path
import argparse,json,os,time
import torch,transformers
from vtc import data
from vtc.data import MODELS,root_for
from vtc.engine import Engine
from probe import save_json,fingerprint
from polar_design3 import inventory,layout,request
from polar3 import inputs
from chart_vision import vision
from cord_pack import bits
from donor_design import CAP,TAG,assign,rules
from donor_pack import display


def load(path):
    return json.loads(path.read_bytes())


def metadata(x,smoke):
    # No target, generated strings, reference amounts, grades or chosen direction.
    m={key:x[key] for key in ('key','uids','value','weights')}
    m['orders']=[dict(flip=t['flip'],prompts=[dict(user=r['user'],pack=r['pack']) for r in t['prompts']])
                 for t in x['orders']]
    if not smoke:
        m['layouts']=[t['levels'][3]['ids'][1:] for t in x['galleries']]
    return m


def task(e,records,parents,block,images,smoke):
    h,w=layout('cord')
    encoded={}
    pictures={}
    cfg={}
    for j in block:
        uid,pair=records[j]
        previous=parents[j]
        assert uid==previous['key'] and [r['uid'] for r in pair]==previous['uids']
        pics=[images[x['uid']] for x in pair]
        feat=[vision(e,img,smoke) for img in pics]
        z=[(v[0],v[1].tolist()) for v in feat]
        assert [x[1] for x in z]==previous['weights']
        assert [bits(x[0]) for x in z]==previous['value']
        encoded[j]=z
        pictures[j]=pics
        cfg[j]=sorted([0,1],key=lambda x:pair[x]['uid'])
    result=[]
    for j,other in [block,block[::-1]]:
        uid,pair=records[j]
        recipient=parents[j]
        donor=[encoded[other][z] for z in cfg[other]]
        texts=[request('cord',pair,*divmod(i,2)) for i in range(4)]
        views=[]
        for f,k in enumerate([1,-1]):
            order=recipient['orders'][f]
            assert order['flip']==f
            views.append(display(e,h,w,pictures[j][::k],texts,encoded[j][::k],donor,order['prompts'],smoke))
            if not smoke:
                assert recipient['layouts'][f]==[views[-1]['layouts'][i]['keep'] for i in (0,7)]
        result.append(dict(index=j,key=uid,donor_index=other,donor_order=cfg[other],views=views))
    return result


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',choices=['pcdev3','pcdev7','rktrain3','rktrain7'],required=True)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    assert os.getenv('HF_HUB_OFFLINE')=='1' and not torch.backends.cuda.matmul.allow_tf32
    assert a.offset==0 and a.limit==int(a.smoke) and a.source.startswith('pcdev')==a.smoke
    source=a.source
    model=source[-1]+'b'
    detector=source[:-1]+'3'
    split='dev' if a.smoke else 'train'
    records,stats,index=inventory('.','cord',split)
    versions=dict(torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name())
    parents={}
    sources={}
    for main in dict.fromkeys([source,detector]):
        path=Path(main)/'spec.json'
        spec=load(path)
        assert spec['revisions']==data.REVISIONS and not spec['smoke']
        assert not spec['limit'] and not spec['offset'] and spec['model']==main[-1]+'b'
        assert spec['index']==index and spec['stats']==stats
        assert spec['blocks']==len(records) and spec['split']==split
        assert all(spec['versions'][k]==v for k,v in versions.items())
        for filename,val in spec['sources'].items():
            assert filename==Path(filename).name
            package=Path(data.__file__).parent if filename in ('data.py','diversity.py','engine.py') else Path('.')
            assert sources.setdefault(filename,val)==val==fingerprint(package/filename)
        parents[main]=fingerprint(path)
    for filename in ['donor_design','donor_pack','donor_run','retained_bank','neighbor_reader','coverage_reader',
                     'coverage_design','natural_design','mass_design','one_gallery','chart_vision','bundle_pack',
                     'cord_pack','polar3','polar_design3','probe']:
        name=filename+'.py'
        h=fingerprint(name)
        assert sources.setdefault(name,h)==h
    if a.smoke:records=records[:2]
    blocks=assign([[x['uid'] for x in pair] for _,pair in records])
    assert len(blocks)==(1 if a.smoke else 93)
    manifest=''.join('|'.join(sorted(x['uid'] for x in records[i][1]))+'\n' for b in blocks for i in b)
    digest=sha256(manifest.encode('ascii')).hexdigest()
    if not a.smoke:assert digest=='7fcac12472f4ad784e6f962270aa286ae99db8642c75439d29448ba0b2fc4ddb'
    e=Engine(root_for(a.cache,MODELS[model]))
    spec=dict(dataset='cord',model=model,split=split,limit=a.limit,offset=0,smoke=a.smoke,
              source=source,origin=parents[source],retriever=detector,signal=parents[detector],parents=parents,
              blocks=len(blocks),questions=16*len(blocks),stats=stats,index=index,tag=TAG,
              versions=versions,sources=sources,eos=sorted(e.eos),pairs=blocks,manifest=digest,cap=CAP,settings=rules(),backend='math')
    a.out.mkdir(exist_ok=True)
    path=a.out/'spec.json'
    if path.exists():assert load(path)==spec
    else:save_json(path,spec)
    print('config',fingerprint(path),'blocks',len(blocks),flush=True)
    images=inputs(records,'cord')
    cohort=[(uid,[dict(uid=z['uid'],query=z['query']) for z in pair]) for uid,pair in records]
    start=time.perf_counter()
    done=0
    for i,block in enumerate(blocks):
        path=a.out/f'{i:04d}.json'
        files={k:[Path(k)/f'{j:04d}.json' for j in block] for k in parents}
        refs={k:[fingerprint(x) for x in ps] for k,ps in files.items()}
        if path.exists():
            hold=load(path)
            assert hold['block']==block and hold['hashes']==refs
            continue
        old={j:load(f) for j,f in zip(block,files[source],strict=True)}
        if source!=detector:
            for t,j in enumerate(block):
                orig=load(files[detector][t])
                assert old[j]['key']==orig['key'] and old[j]['uids']==orig['uids']
                if not a.smoke:assert old[j]['detector']==refs[detector][t]
                for x,y in zip(old[j]['orders'],orig['orders'],strict=True):
                    assert all(g['user']==f['user'] for g,f in zip(x['prompts'],y['prompts'],strict=True))
        tick=time.perf_counter()
        result=task(e,cohort,{j:metadata(old[j],a.smoke) for j in block},block,images,a.smoke)
        save_json(path,dict(block=block,hashes=refs,recipients=result,seconds=time.perf_counter()-tick))
        done+=1
        dt=time.perf_counter()-start
        print(json.dumps(dict(block=i+1,total_blocks=len(blocks),questions=(i+1)*16,seconds=round(dt,2),
              remaining=round(dt/done*(len(blocks)-i-1)),peak_MB=round(torch.cuda.max_memory_allocated()/1.e6))),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
