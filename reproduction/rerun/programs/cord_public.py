"""CORD-v2 from naver-clova-ix (CC BY 4.0). Read public parquet, no code downloads."""
from pathlib import Path
import argparse,os,sys,hashlib,json,requests,shutil
sys.path.insert(0,str(Path(os.environ['ARIS_WORK'])/'ops'))
from mirror import valid,transfer

DB={
  "repo": "naver-clova-ix/cord-v2",
  "revision": "7f0115a4b758a71d6473b8d085751692da2fef98",
  "license": "cc-by-4.0",
  "files": {
    "data/test-00000-of-00001-9c204eb3f4e11791.parquet": {
      "size": 234202795,
      "sha256": "51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7"
    },
    "data/train-00000-of-00004-b4aaeceff1d90ecb.parquet": {
      "size": 490224630,
      "sha256": "da3994eee1bf9bd3c57f0d53a72c3a6812c8696c5ba26245987949ddf73483cc"
    },
    "data/train-00001-of-00004-7dbbe248962764c5.parquet": {
      "size": 441418432,
      "sha256": "cce4def16a0d6a6c75f80be712f7494c56c318a8829b712f5c62650155c9e58e"
    },
    "data/train-00002-of-00004-688fe1305a55e5cc.parquet": {
      "size": 443802181,
      "sha256": "591e2db8fe8b1d364b054f46e8c375b7f00e72578914ba46a573b6858162cab2"
    },
    "data/train-00003-of-00004-2d0cd200555ed7fd.parquet": {
      "size": 455555434,
      "sha256": "1ffd9de8d6fbcee7630fd4cdfedff05b9b7fabc0fae4fc17557c5fe7cf178748"
    },
    "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet": {
      "size": 242080800,
      "sha256": "0d0f6dac11fdcc549de2746aa9f53136a3bc22a2a1aff2b0b847f7622ad60c15"
    }
  }
}
ROOT=Path('assets')/DB['repo']/DB['revision']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('probe','fetch','verify'))
    p.add_argument('--only',choices=('test','validation','train','all'),default='all')
    a=p.parse_args()
    os.umask(0o077)
    missing=[]
    with requests.Session() as client:
        client.trust_env=False
        for name,m in DB['files'].items():
            if a.only!='all' and not name.startswith('data/'+a.only+'-'):continue
            dest=ROOT/name
            if valid(dest,m):
                print('OK',name,m['size'],flush=True)
                continue
            if a.mode=='verify':
                missing.append(name)
                continue
            assert not dest.exists()
            if a.mode=='fetch':assert shutil.disk_usage(Path.cwd()).free>5*2**30+m['size']
            sites=[('hf-mirror/'+rev[:8],f"https://hf-mirror.com/datasets/{DB['repo']}/resolve/{rev}/{name}{q}")
                   for rev in ('main',DB['revision']) for q in ('?download=true','')]
            sites.append(('modelscope',f"https://modelscope.cn/datasets/{DB['repo']}/resolve/master/{name}"))
            for origin,url in sites:
                try:
                    h=transfer(client,url,{},m,dest,a.mode=='fetch')
                except (requests.RequestException,ValueError,OSError) as exc:
                    status=getattr(getattr(exc,'response',None),'status_code',None)
                    print('MISS',name,origin,type(exc).__name__,status,flush=True)
                    continue
                print('FETCHED' if a.mode=='fetch' else 'PROBE',name,origin,h,m['size'],flush=True)
                break
            else:missing.append(name)
    if missing:raise SystemExit('Missing '+', '.join(missing))
    print('OK mode',a.mode,a.only,flush=True)
if __name__=='__main__':main()
