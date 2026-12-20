"""Small official 2017 VQA 2.0 validation text archives. No proxy. Bind ETag, verify against public mirror."""
import requests,hashlib,os,json,zipfile
from pathlib import Path
from vqa_sources import urls
RES=Path('assets/vqa2017')
CATALOG={'Complementary_Pairs':(772608,'1a38f2ceb51d0004fdfdd609fa645b4c'),
         'Questions':(3494929,'b9d3a3147866ec65b7e000a4767cc8aa'),
         'Annotations':(10518930,'4607184e3d7f057ed22f65ca55038e6b')}
MIRROR={'Questions':(20247670,'f34d9c9909dea76700d361baddd63dd47b4494945097459b542d9fe840244811'),
        'Annotations':(171762489,'0564650e712b34c246e4ad142894692bf2e45dee8e9cc6ebb2cedbe85731c4bf')}
def name(k):return 'v2_'+k+'_Val_mscoco.zip'
def verified(k):
    dest=RES/name(k);size,tag=CATALOG[k]
    assert dest.is_file() and dest.stat().st_size==size and hashlib.md5(dest.read_bytes()).hexdigest()==tag
    with zipfile.ZipFile(dest) as z:
        f,=[x for x in z.namelist() if x.endswith('.json') and '/' not in x and not x.startswith('.')]
        assert z.getinfo(f).file_size<200000000
        data=z.read(f)
    return f,data
def main():
    os.umask(0o077)
    RES.mkdir(parents=True,exist_ok=True)
    with requests.Session() as s:
        s.trust_env=False
        for k,(size,tag) in CATALOG.items():
            url,=[x for x in urls() if x.endswith('/'+name(k))]
            dest=RES/name(k)
            if not dest.exists():
                with s.get(url,stream=True,timeout=(6,60),headers={'Accept-Encoding':'identity','If-Match':'"'+tag+'"'}) as r:
                    r.raise_for_status()
                    assert r.status_code==200 and int(r.headers['Content-Length'])==size
                    body=r.raw.read(size+1)
                    assert len(body)==size and hashlib.md5(body).hexdigest()==tag
                    with dest.open('xb') as stream:stream.write(body)
            f,data=verified(k)
            meta=dict(archive=name(k),bytes=size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                      payload=f,length=len(data),content=hashlib.sha256(data).hexdigest())
            if k in MIRROR:meta['mirror_agrees']=(len(data),meta['content'])==MIRROR[k]
            print(json.dumps(meta),flush=True)
            del data
if __name__=='__main__':main()
