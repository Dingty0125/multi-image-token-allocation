"""Two public COCO 2017 archives. Read val only and no executable dataset material."""
from pathlib import Path
import sys,os,shutil,json,argparse,requests
sys.path.insert(0,str(Path(os.environ['ARIS_WORK'])/'ops'))
from mirror import valid,transfer
DB={
  "dataset": "MS COCO 2017",
  "catalogue": "tensorflow/datasets/tensorflow_datasets/url_checksums/coco.txt",
  "blob": "0bd2c4e99a5a66f5f73b46b51547b93e61e9bd96",
  "files": {
    "annotations_trainval2017.zip": {
      "publisher": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
      "size": 252907541,
      "sha256": "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
    },
    "val2017.zip": {
      "publisher": "http://images.cocodataset.org/zips/val2017.zip",
      "size": 815585330,
      "sha256": "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"
    }
  }
}
ROOT=Path('assets/coco2017')
COMMITS={'val2017.zip':'fbbee70f52f540987cca6936c9f1d7b1ff969ad1','annotations_trainval2017.zip':'5200d2cffae8121713bec767b4693bdafc0eeb0b'}
def sites(name):
    for rev in ('main',COMMITS[name]):
        for suffix in ('?download=true',''):
            yield 'hf-mirror/'+rev[:8],f'https://hf-mirror.com/datasets/pcuenq/coco-2017-mirror/resolve/{rev}/{name}{suffix}'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('probe','fetch','verify'))
    a=p.parse_args()
    missing=[]
    os.umask(0o077)
    with requests.Session() as session:
        session.trust_env=False
        for name,entry in DB['files'].items():
            dest=ROOT/name
            if valid(dest,entry):
                print('VERIFIED',name,entry['size'],flush=True);continue
            if a.mode=='verify':
                missing.append(name);continue
            assert not dest.exists()
            if a.mode=='fetch':assert shutil.disk_usage(Path.cwd()).free>5*2**30+entry['size']
            for label,url in sites(name):
                try:
                    h=transfer(session,url,{},entry,dest,a.mode=='fetch')
                except (requests.RequestException,ValueError,OSError) as exc:
                    status=getattr(getattr(exc,'response',None),'status_code',None)
                    print('MISS',name,label,type(exc).__name__,status,flush=True)
                    continue
                print('FETCHED' if a.mode=='fetch' else 'PROBE',name,label,h,entry['size'],flush=True)
                break
            else:missing.append(name)
    if missing:raise SystemExit('Missing '+', '.join(missing))
    print('OK mode',a.mode,flush=True)
if __name__=='__main__':main()
