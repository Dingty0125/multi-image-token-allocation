"""Bind the original scan, physical questions and program identities before reading."""
from hashlib import sha256
from pathlib import Path
import struct
from probe import fingerprint
from bundle_pack import user_template
from cord_pack import encode
import document_run as scan
from document_inputs import get_inputs,key
from window_selector import question_key
from window_design import digest
from mp_design import cue
import fetch_design as d

ADD=('fetch_design','fetch_inventory','fetch_reader','fetch_run',
     'tail_design','tail_reader','neighbor_reader','operand_diagnostic')


def prompt(e,text,visible):
    assert question_key(e,text)==visible
    requested=cue(text.strip())
    full=user_template(e,requested,2)
    left,right=full.split(requested)
    a,b,c=[encode(e,w) for w in (left,requested,right)]
    assert a+b+c==encode(e,full) and a.count(e.image_id)==2 and e.image_id not in b+c
    assert len(a)==20 and len(c)==5
    dense=[t for item in a+b+c for t in ([item]*768 if item==e.image_id else [item])]
    assert len(dense)==1554+len(b)+5 and dense[15]==dense[785]==e.image_id
    return dict(prompt=sha256(requested.encode()).hexdigest(),words=len(b),
                user=sha256(str(b).encode('ascii')).hexdigest(),
                ids=sha256(struct.pack('<%dq'%len(dense),*dense)).hexdigest())


def groups(root,expected,dev):
    index=scan.read(scan.INDEX)['rows']
    inventory=scan.read(scan.ARCHIVE)
    values={}
    for k in d.PANELS:
        values[k]=get_inputs(k,root,index,inventory,dev)
        for item,meta in zip(values[k],expected[k],strict=True):
            assert (item[0],item[1])==(meta['index'],meta['unit'])
            assert [key(w) for w in item[3]]==[r['key'] for r in meta['questions']]
            assert len(item[2])==len(meta['positions'])
    return values


def recover(e,data,expected,mode):
    """CPU preflight produces only a digest of each split's question commitments."""
    seen=0
    directory=Path(d.PARENT[mode])
    entries=[]
    files=[]
    for k in d.PANELS:
        for item,meta in zip(data[k],expected[k],strict=True):
            path=directory/f'{seen:04d}.json'
            base=scan.read(path)
            scan.validate(base,k,meta,seen)
            for raw,r in zip(item[3],base['queries'],strict=True):
                entries.append(prompt(e,raw,r['visible']))
            files.append(fingerprint(path))
            seen+=1
    assert (seen,len(entries))==(d.TOTAL[mode][0],d.TOTAL[mode][3])
    return dict(files=digest(files),prompts=digest(entries),count=len(entries))


def config(mode):
    dev=mode=='dev'
    folder=Path(d.PARENT[mode])
    parent,expected=scan.config(dev)
    assert parent==scan.read(folder/'spec.json')
    src=parent['sources'].copy()
    for name in ADD:
        f=name+'.py'
        assert f not in src
        src[f]=fingerprint(f)
    assert scan.read(scan.PARENT)['eos']==list(d.EOS)
    design=dict(levels=list(d.LEVELS),actions=d.NAMES,rows=list(d.ROWS),
                limit=d.LIMIT,eos=list(d.EOS),slots=2,grid=[32,24],keep=384,scan=192)
    spec=dict(sources=src,mode=mode,model='3b',treatment='fetch',parents={folder.name:fingerprint(folder/'spec.json')},
              versions=parent['versions'],extras=parent['extras'],pymupdf=parent['pymupdf'],
              revisions=parent['revisions'],index=parent['index'],inventory=parent['inventory'],
              inputs=parent['inputs'],design=design,blocks=parent['blocks'],order=parent['order'])
    return spec,expected
