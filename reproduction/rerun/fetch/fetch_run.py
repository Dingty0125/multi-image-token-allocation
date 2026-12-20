"""One no-resume process for the two calibration displays or the complete two-panel comparison."""
import argparse,json,os
from pathlib import Path
from time import perf_counter
import torch
from vtc import data
from vtc.engine import Engine
from probe import fingerprint,save_json
from cord_pack import bits
from document_inputs import pixels
from document_pdf import describe
from document_measure import packed,now
from window_design import rank,digest
from mp_vision import vision
import document_run as scan
import fetch_design as d
import fetch_inventory as roster
from fetch_reader import read,setting


def peak():
    b=torch.cuda.max_memory_allocated()
    assert 0<b<23000000000
    return b


def encode(eng,image,source):
    setting(True)
    v,w,diag=vision(eng,image,False)
    assert v.dtype==torch.bfloat16 and v.shape==(768,2048)
    assert w.dtype==torch.float32 and bits(v)==source['feature']
    assert packed(w)==source['saliency']
    assert all(source['check'][k]==value for k,value in diag.items())
    return v,rank([w.tolist()],1)[0]


def materialize(eng,images,base,needed,dev):
    pages={}
    log=[]
    for i,(img,a,h) in enumerate(zip(images,base['visual'],base['pixels'],strict=True)):
        # Consume and verify even unselected image slots.
        assert describe(img)==h
        if i not in needed:continue
        t=now()
        v,idx=encode(eng,img,a)
        initial=now()-t
        if dev:
            t=now()
            again,check=encode(eng,img,a)
            used=now()-t
            assert torch.equal(v,again) and idx==check
        else:used=initial
        pages[i]=(v,img,idx)
        log.append(dict(slot=i,order=digest(idx),feature=bits(v),pixel=h,first=initial,seconds=used))
    assert sorted(needed)==list(pages)
    return pages,log


def simple(e,args,side):
    t=now()
    rec=read(e,*args,side)
    return rec,now()-t


def controlled(e,args,side,log):
    # A single untimed warmup, then three synchronized readings and separate accuracy controls.
    warm,_=simple(e,args,side)
    log('warm',warm)
    times=[]
    for j in range(3):
        rec,value=simple(e,args,side)
        log('repeat'+str(j),rec)
        assert rec==warm
        times.append(value)
    check=read(e,*args,side,stock=True,event=log)
    ordinary={k:v for k,v in check.items() if k not in ('precision','checks','identity')}
    assert all(warm[k]==v for k,v in ordinary.items())
    identity=check['identity'].copy()
    stock=identity.pop('pack').copy()
    assert stock.pop('ids') is True and stock==warm['identity']['pack']
    assert all(warm['identity'][k]==v for k,v in identity.items())
    return dict(ordinary=warm,times=times,controlled=check)


def collect(eng,images,words,base,dev,recorder):
    ranks=[]
    needed=set()
    for q in base['queries']:
        loc=q['original']
        full,pair,winner=d.select(loc['scores'])
        assert full==loc['rank'] and len(full)==len(base['pixels'])
        ranks.append((pair,winner))
        needed.update(pair)
    pages,log=materialize(eng,images,base,needed,dev)
    records=[]
    for j,(raw,q,(pair,winner)) in enumerate(zip(words,base['queries'],ranks,strict=True)):
        (v,img,idx)=zip(*(pages[i] for i in pair),strict=True)
        args=(v,img,raw,q['visible'],idx)
        expected=roster.prompt(eng,raw,q['visible'])
        if dev:
            assert len(words)==1
            objects=[]
            for side in (winner,1-winner):
                def trace(key,value):
                    recorder(j,side,key,value)
                objects.append(controlled(eng,args,side,trace))
        else:
            obj,cost=simple(eng,args,winner)
            objects=[dict(ordinary=obj,times=[cost])]
        for cell in objects:
            assert all(cell['ordinary']['identity'][k]==v for k,v in expected.items())
        records.append(dict(index=j,pair=pair,winner=winner,cells=objects))
    return dict(pages=log,inputs=records,pixels=digest(base['pixels']))


def emit(**row):
    print(json.dumps(row,allow_nan=False),flush=True)


@torch.inference_mode()
def run(args):
    start=perf_counter()
    assert d.LIMIT==32
    assert os.environ.get('HF_HUB_OFFLINE')=='1' and torch.cuda.device_count()==1
    setting(True)
    torch.set_num_threads(2)
    mode=args.mode
    dev=mode=='dev'
    folder=Path(d.PARENT[mode])
    spec,expected=roster.config(mode)
    out=args.out
    out.mkdir()
    save_json(out/'spec.json',spec)
    header=fingerprint(out/'spec.json')
    emit(event='setup',mode=mode,spec=header)
    groups=roster.groups(args.root,expected,dev)
    setup=perf_counter()-start
    e=Engine(data.root_for(args.cache,data.MODELS['3b']))
    assert e.net.dtype==torch.bfloat16 and sorted(set(e.eos))==list(d.EOS)
    assert e.net.config.text_config._attn_implementation=='sdpa'
    assert e.net.config.text_config.num_hidden_layers==36
    setting(True)
    load=now()-start-setup
    emit(event='model',setup=setup,load=load,peak=peak())
    seen=total=selected=inputs=calls=0
    origins=[]
    prompts=[]
    for k in d.PANELS:
        for item,meta in zip(groups[k],expected[k],strict=True):
            t=now()
            path=folder/f'{seen:04d}.json'
            base=scan.read(path)
            scan.validate(base,k,meta,seen)
            origins.append(fingerprint(path))
            def trace(j,side,key,value):
                target=out/f'check_{seen}_{j}_{side}_{key}.json'
                assert not target.exists()
                save_json(target,value)
                emit(event='check',name=target.name,sha=fingerprint(target),seconds=now()-start)
            rec=collect(e,pixels(k,args.root,item),item[3],base,dev,trace)
            for q in rec['inputs']:
                identity=q['cells'][0]['ordinary']['identity']
                prompts.append({k:identity[k] for k in ('prompt','user','words','ids')})
            n=len(rec['inputs'])
            assert n==len(item[3]) and (n==1)==dev
            total+=len(item[2])
            selected+=len(rec['pages'])
            inputs+=n
            calls+=n*(2*(4*21+4*21+8) if dev else 21)
            setting(True)
            row=dict(**rec,id=seen,panel=k,input=item[0],unit=item[1],parent=origins[-1],
                     setup=setup,load=load,seconds=now()-t,peak=peak())
            dest=out/path.name
            save_json(dest,row)
            seen+=1
            elapsed=now()-start
            emit(event='saved',block=seen,total=spec['blocks'],sha=fingerprint(dest),panel=k,
                 pages=total,selected=selected,inputs=inputs,calls=calls,seconds=elapsed,peak=peak(),
                 remaining=round((spec['blocks']-seen)*elapsed/seen))
    assert (seen,total,selected,inputs)==d.TOTAL[mode] and calls==(704 if dev else 50253)
    assert roster.config(mode)[0]==spec and fingerprint(out/'spec.json')==header
    assert digest(origins)==args.files and digest(prompts)==args.prompts
    emit(event='COMPLETE',calls=calls,peak=peak(),files=digest(origins),prompts=digest(prompts),
         seconds=now()-start)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--mode',choices=d.TOTAL,required=True)
    parser.add_argument('--root',type=Path,default=Path('public-long'))
    parser.add_argument('--files',required=True)
    parser.add_argument('--prompts',required=True)
    run(parser.parse_args())
