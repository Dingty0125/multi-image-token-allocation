"""MP-DocVQA validation only. Public community parquet. No remote code."""
from pathlib import Path
import argparse,os,sys,hashlib,json,requests,shutil
sys.path.insert(0,str(Path(os.environ['ARIS_WORK'])/'ops'))
from mirror import valid,transfer

DB={
  "repo": "jasberr/MP-DocVQA",
  "revision": "3e070b8632f856d5d4f6b34f329b1be947bdaeb3",
  "split": "val",
  "files": {
    "data/val-00000-of-00029.parquet": {
      "size": 124420230,
      "sha256": "fd8f499d5d4491d2729a7fcabf2c00081b8162ff61e8bb4c969afd97e9977af7"
    },
    "data/val-00001-of-00029.parquet": {
      "size": 255412525,
      "sha256": "493d31bb7b99da676876e4350b27f15ca3e4273518493a09fc799f31d5a3609b"
    },
    "data/val-00002-of-00029.parquet": {
      "size": 181304702,
      "sha256": "659eb78ea52a915142a1319d30526326e60e4f365d512cc92f2b40436b575d30"
    },
    "data/val-00003-of-00029.parquet": {
      "size": 241620199,
      "sha256": "7ae191c1b6e8aaad2568597841960c9bff3772e327b19576b2a3b65401b401d7"
    },
    "data/val-00004-of-00029.parquet": {
      "size": 146979318,
      "sha256": "27a725ed64a080acb497da459f30e959d3ace915a1ef3d29cdfd63c0348374c2"
    },
    "data/val-00005-of-00029.parquet": {
      "size": 186295968,
      "sha256": "84f2b7fbbd2b23fe17f41069eac882d8d015d188dd1ffad3db437cb053a0e362"
    },
    "data/val-00006-of-00029.parquet": {
      "size": 227267931,
      "sha256": "7e3473b2aff48537759d0d5bd13879a086b66677511e720341941a22546c6534"
    },
    "data/val-00007-of-00029.parquet": {
      "size": 133145091,
      "sha256": "56d3b823c4d8bff10c1e22ea4db0e75eca9f0889b2deae12180448d2eb0ed71c"
    },
    "data/val-00008-of-00029.parquet": {
      "size": 88529724,
      "sha256": "792486f158506b80225d5e87a55066a906c2b64d2459827555878f8ca45b61e4"
    },
    "data/val-00009-of-00029.parquet": {
      "size": 143341651,
      "sha256": "89b520212c4794131061a548e114fb25a668715b414f11ac879c05d59ddb4e4d"
    },
    "data/val-00010-of-00029.parquet": {
      "size": 186660460,
      "sha256": "b9024420d4dcbdd6795aca162333c8026e549b8686239d6d1104f2b3bdd470ae"
    },
    "data/val-00011-of-00029.parquet": {
      "size": 110542613,
      "sha256": "63bf195f7125025b88c0b97daab5346aca867cee14ae6d5f2f078a358974461e"
    },
    "data/val-00012-of-00029.parquet": {
      "size": 152219234,
      "sha256": "fb8879fa5e7143e71f51f38d4c07d01c569b52b27edfae266722b13d1bccc9ae"
    },
    "data/val-00013-of-00029.parquet": {
      "size": 188794207,
      "sha256": "d4abb6d41ac6113cec16bd0adcf69b319ced79f13c7a9f462e14a2a4016f7f92"
    },
    "data/val-00014-of-00029.parquet": {
      "size": 138726162,
      "sha256": "d4283b1e02537e647afc244200f4246158675bbfa348713e9ec27258336bfa9f"
    },
    "data/val-00015-of-00029.parquet": {
      "size": 78386169,
      "sha256": "7bc075904677fd5d707382d2ece96a21a11d0a71a92b9e38cb8a6fe0ade0518c"
    },
    "data/val-00016-of-00029.parquet": {
      "size": 106639047,
      "sha256": "d12ba231ce7338953887335cf446d81a48babd493f64f86fabc9c87b97c1a039"
    },
    "data/val-00017-of-00029.parquet": {
      "size": 53286317,
      "sha256": "19a5eb7ada4492ba729c654c2add5b3717ecbe46b01ab451dc492edc2f2ea631"
    },
    "data/val-00018-of-00029.parquet": {
      "size": 115237096,
      "sha256": "6dcdff08161ed690fbbe605868a31fe5c7ceefa31b0609af8cbdf06cb2aeb0ac"
    },
    "data/val-00019-of-00029.parquet": {
      "size": 185212623,
      "sha256": "9e22595fbd703082f531ac3c69b50672edf85c4b294a62151385d8932428f5bd"
    },
    "data/val-00020-of-00029.parquet": {
      "size": 100078676,
      "sha256": "e242a8c92367f93571abb15c3f1d86a4c8f7dded47d295c5a61e26343ab550cb"
    },
    "data/val-00021-of-00029.parquet": {
      "size": 177956461,
      "sha256": "72d47de3207fe92661ed670e8888e666fe28fca12b693195feb7e4c5ea5fe81b"
    },
    "data/val-00022-of-00029.parquet": {
      "size": 123260938,
      "sha256": "719ec7a4457d82c8fe96bf209e918fb8704de34cf2af070693f5f32141f67547"
    },
    "data/val-00023-of-00029.parquet": {
      "size": 291313462,
      "sha256": "30c0a5951dd22bb41960fbe45d6c5ee32f3c230ed6e15d9af5e8c71274308bd1"
    },
    "data/val-00024-of-00029.parquet": {
      "size": 282349304,
      "sha256": "d27b453fb9277cf974bbef43d029f4e41408c2d118a1c8c2b4e5b8be23979eca"
    },
    "data/val-00025-of-00029.parquet": {
      "size": 238449701,
      "sha256": "c16a697656c5d30baeee7f0ea48c165a6b527a25f2410a16b24beefc2183ef52"
    },
    "data/val-00026-of-00029.parquet": {
      "size": 115979394,
      "sha256": "b1ca40e905715db90ca07cf0ff8465834337460f5e3d957e748ce6623282b2b3"
    },
    "data/val-00027-of-00029.parquet": {
      "size": 214076910,
      "sha256": "dd0e2de061537be3e206036b61a33122e4ff1276b9ffa7446d4bf3075811facb"
    },
    "data/val-00028-of-00029.parquet": {
      "size": 102526328,
      "sha256": "1162562e7f3761a1dcc132a3eb9a02682616f2d9f91013e685df31466b425ffa"
    }
  }
}
ROOT=Path('assets')/DB['repo']/DB['revision']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('probe','fetch','verify'))
    p.add_argument('--only',choices=('probe','all','first'),default='all')
    a=p.parse_args()
    os.umask(0o077)
    missing=[]
    with requests.Session() as client:
        client.trust_env=False
        for name,m in DB['files'].items():
            if a.only=='probe' and name not in list(DB['files'])[::14]:continue
            if a.only=='first' and name!=next(iter(DB['files'])):continue
            dest=ROOT/name
            if valid(dest,m):
                print('OK',name,m['size'],flush=True)
                continue
            if a.mode=='verify':
                missing.append(name)
                continue
            assert not dest.exists()
            if a.mode=='fetch':assert shutil.disk_usage(Path.cwd()).free>7*2**30+m['size']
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
