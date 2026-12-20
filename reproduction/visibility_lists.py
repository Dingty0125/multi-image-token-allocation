"""Prepare two fully partitioned passes from three original request files. No grading inputs."""
import json
import re
from pathlib import Path
from hashlib import sha256

INPUTS=[
 ("fill","fill",293,"ca567261fa985772d44571ee034384a76d006dc487e93f2a9dd4111eb8f3eaed"),
 ("factor","text",226,"c7e5b4a2da7448c149cfe67901268bc1e8905f4cd126b4ee3def585b80de1493"),
 ("hint","hint",174,"607dbdf2fbe7cb59c0ca72bc2d0d3014e402d74b74e8f9368ef6b9634a1453a2")]
SEEDS=(2614951,2614952)
WORKERS=16


def mix(*keys):
    return sha256("|".join(map(str,keys)).encode("ascii")).hexdigest()


def subjects(root):
    pairs=[]
    ids=set()
    for name,panel,n,signature in INPUTS:
        body=(Path(root)/(name+"-requests.json")).read_bytes()
        assert sha256(body).hexdigest()==signature
        records=json.loads(body)["groups"][panel]
        assert len(records)==n
        for j,(opaque,item) in enumerate(records):
            assert opaque not in ids
            ids.add(opaque)
            terms=[]
            prompts=item["prompts"]
            assert len(prompts)==(4 if panel=="text" or (panel=="fill" and j<136) else 2)
            for i in range(0,len(prompts),2):
                a=prompts[i]
                assert a.startswith("Use the photo with ") and a.replace("with ","without ",1)==prompts[i+1]
                term=a[19:a.index(".")]
                assert re.fullmatch("[a-z ]+",term) and term not in terms
                terms.append(term)
            assert len(item["images"])==2
            pairs.append((name,j,item["images"],terms))
    assert len(ids)==len(pairs)==693
    assert len({v["file"] for _,_,images,_ in pairs for v in images})==1386
    assert len({v["digest"] for _,_,images,_ in pairs for v in images})==1386
    assert sum(len(terms) for _,_,_,terms in pairs)==1055
    return pairs


def arrange(pairs, seed):
    """Independently permute jobs and workers. One cyclic run per pair prevents co-exposure."""
    rank=sorted(range(len(pairs)),key=lambda i:mix(seed,"order",i))
    worker=sorted(range(WORKERS),key=lambda i:mix(seed,"assignment",i))
    pools=[[] for _ in worker]
    k=0
    for i in rank:
        name,j,images,terms=pairs[i]
        cells=[(t,d) for t in range(len(terms)) for d in (0,1)]
        cells.sort(key=lambda cell:mix(seed,"cell",i,*cell))
        for t,d in cells:
            key="v"+mix(seed,"item",i,t,d)[:14]
            w=worker[k%WORKERS]
            pools[w].append((key,i,t,d,terms[t],images[d]))
            k+=1
    assert k==2110 and set(map(len,pools))=={131,132}
    for a in pools:
        assert len({r[1] for r in a})==len(a)
        a.sort(key=lambda r:mix(seed,"presentation",r[0]))
    return pools

def main():
    """With licensed inputs, recreate the 32 lists in a fresh private directory."""
    import argparse,os,zipfile
    p=argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("work",type=Path,help="folder with fill-, factor- and hint-requests.json")
    p.add_argument("photos",type=Path,help="official COCO val2017.zip")
    p.add_argument("out",type=Path,help="new local directory, never add to a repository")
    args=p.parse_args()
    os.umask(0o077)
    if not __debug__:raise RuntimeError("enable assertions")
    pairs=subjects(args.work)
    h=sha256()
    with args.photos.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    if h.hexdigest()!="4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05":
        raise ValueError("unexpected COCO archive")
    args.out.mkdir()
    with zipfile.ZipFile(args.photos) as photos:
        for seed in SEEDS:
            for u,task in enumerate(arrange(pairs,seed)):
                dest=args.out/("set"+mix(seed,"session",u)[:10])
                dest.mkdir()
                rows=[]
                for handle,i,t,d,term,photo in task:
                    name=photo["file"]
                    assert re.fullmatch("[0-9]{12}[.]jpg",name)
                    data=photos.read("val2017/"+name)
                    assert sha256(data).hexdigest()==photo["digest"]
                    rows.append([handle,term,len(data)])
                    with (dest/(handle+".jpg")).open("xb") as w:w.write(data)
                text=json.dumps(rows,separators=(",",":"))+"\n"
                with (dest/"items.json").open("xb") as w:w.write(text.encode("ascii"))
                with (dest/"instructions.txt").open("xb") as w:
                    w.write(Path(__file__).with_name("visibility_rubric.txt").read_bytes())
    print("32 local lists created. Keep each assignment separate.")


if __name__=="__main__":
    main()
