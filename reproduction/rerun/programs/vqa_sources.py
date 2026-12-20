"""Inspect only public validation data metadata. No user network credentials or code."""
import requests,hashlib,os,sys
from pathlib import Path
def urls():
    base='https://hf-mirror.com/datasets/mao1207/vqa2/resolve/main/'
    for v in ('v2_OpenEnded_mscoco_val2014_questions.json','v2_mscoco_val2014_annotations.json'):
        yield base+v+'?download=true'
    for name in ('Complementary_Pairs','Questions','Annotations'):
        yield 'https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/v2_'+name+'_Val_mscoco.zip'
def main():
    with requests.Session() as session:
        session.trust_env=False
        for url in urls():
            try:
                with session.get(url,stream=True,headers={'Range':'bytes=0-15','Accept-Encoding':'identity'},timeout=(5,9)) as r:
                    print(url.split('/')[-1],r.status_code,r.headers.get('Content-Length'),r.headers.get('Content-Range'),str(r.headers.get('ETag'))[:50],flush=True)
            except (requests.RequestException,OSError,ValueError) as e:
                print(type(e).__name__,url.split('/')[-1],flush=True)
if __name__=='__main__':main()
