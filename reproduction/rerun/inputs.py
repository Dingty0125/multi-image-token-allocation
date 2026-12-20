"""List, verify or obtain the public inputs selected on the command line."""
from dataclasses import dataclass
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .ops.mirror import valid,transfer

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE/'inputs.json').read_bytes())
MODULES = json.loads((HERE/'modules.json').read_bytes())
CATEGORIES = {'photos':('coco','vqa'), 'receipts':('cord',),
              'pages':('mp',), 'charts':('chart',), '3b':('qwen3',),
              '7b':('qwen7',), 'smol2':('smol',)}
INDEX = {'photos':(('photo_index.py',),('photo_audit.py',)),
         'receipts':(('cord_index.py','cord_data'),),
         'pages':(('mp_index.py',),('mp_flags.py',))}
OUTPUT = {'photo_index.py':'photo_data','photo_audit.py':'photo_audit',
          'cord_index.py':'cord_data','mp_index.py':'mp_data','mp_flags.py':'mp_flags'}

@dataclass(frozen=True)
class Asset:
    source: str
    relative: Path
    name: str
    record: dict

    def urls(self, mirror):
        obj = SOURCES[self.source]
        if self.source=='vqa':
            yield 'https://cvmlp.s3.amazonaws.com/vqa/mscoco/vqa/'+self.name
            return
        repo = obj['repo']
        rev = self.record.get('revision',obj['revision'])
        category = 'datasets/' if obj['kind']=='datasets' else ''
        path = f'{category}{repo}/resolve/{rev}/{self.name}'
        if mirror:
            yield 'https://hf-mirror.com/'+path+'?download=true'
            yield 'https://hf-mirror.com/'+path
            if self.source!='coco':
                yield f'https://modelscope.cn/{obj["kind"]}/{repo}/resolve/master/{self.name}'
        else:
            yield 'https://huggingface.co/'+path

def paths(groups):
    for tag in dict.fromkeys(groups):
        for key in CATEGORIES[tag]:
            obj = SOURCES[key]
            if key=='vqa':
                folder = Path('assets/vqa2017')
            elif key=='coco':
                folder = Path('assets/coco2017')
            else:
                top = 'assets' if key in ('cord','mp','smol') else 'cache/snapshots'
                folder = Path(top)/obj['repo']/obj['revision']
            for filename,meta in obj['files'].items():
                rel = folder/filename
                if rel.is_absolute() or '..' in rel.parts:
                    raise ValueError('unsafe input path')
                yield Asset(key,rel,filename,meta)

def check_modules():
    if not __debug__:
        raise RuntimeError('the scientific checks require a Python build with assertions enabled')
    if not MODULES:
        raise ValueError('empty module list')
    for name,digest in MODULES.items():
        f = HERE/name
        if not f.is_relative_to(HERE/'programs') or '..' in f.parts or not name.endswith('.py'):
            raise ValueError(name)
        if f.is_symlink() or sha256(f.read_bytes()).hexdigest()!=digest:
            raise ValueError('source changed '+name)

def prepare(work):
    """Stage original modules in an isolated writable directory, leaving the package unchanged."""
    check_modules()
    work = Path(work).resolve()
    if work==HERE.parent or work.is_relative_to(HERE):
        raise ValueError('choose a work directory outside the package source')
    work.mkdir(parents=True,exist_ok=True)
    jobs = [(HERE/name,work/Path(name).relative_to('programs')) for name in MODULES]
    jobs.append((HERE/'SmolVLM2.json',work/'SmolVLM2.json'))
    for src,dst in jobs:
        dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.is_symlink() or not dst.resolve().is_relative_to(work):
            raise ValueError(str(dst))
        if dst.exists():
            if dst.read_bytes()!=src.read_bytes():
                raise ValueError('different code in existing work directory '+str(dst))
            continue
        with dst.open('xb') as f:
            f.write(src.read_bytes())
    return work

def environment():
    env = os.environ.copy()
    env.pop('PYTHONOPTIMIZE',None)
    env.update(ARIS_WORK=str(HERE),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    return env

def check_inputs(work,groups):
    missing = [a.relative for a in paths(groups) if not valid(work/a.relative,a.record)]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing or incorrect inputs. First is {missing[0]}')

def fetch(groups,work,mirror):
    # Fetch using only explicit, public URLs. No account token or remote model code.
    import requests
    with requests.Session() as client:
        client.trust_env = False
        for a in paths(groups):
            target = work/a.relative
            if valid(target,a.record):
                continue
            if target.exists() or target.is_symlink():
                raise FileExistsError(f'will not overwrite {target}')
            if shutil.disk_usage(work).free<a.record['size']+256*1024**2:
                raise OSError('insufficient free space')
            print('Downloading',a.relative,flush=True)
            for address in a.urls(mirror):
                try:
                    transfer(client,address,{},a.record,target,True)
                except (requests.RequestException,ValueError,OSError) as exc:
                    print('Failed',a.name,type(exc).__name__,flush=True)
                else:
                    break
            if not valid(target,a.record):
                raise RuntimeError('cannot verify '+str(a.relative))
    print('All requested files passed byte and checksum checks.')

def build_indexes(work,groups):
    check_inputs(work,groups)
    for category in dict.fromkeys(groups):
        for task in INDEX.get(category,()):
            path = work/OUTPUT[task[0]]/'index.json'
            marker = work/('.'+OUTPUT[task[0]]+'.sha256')
            if path.exists() and marker.exists():
                if sha256(path.read_bytes()).hexdigest()!=marker.read_text().strip():
                    raise ValueError('index digest changed '+str(path))
                print('Reusing verified index',path.parent.name)
                continue
            if path.exists() or marker.exists():
                raise FileExistsError('incomplete or unrelated index '+str(path))
            subprocess.run([sys.executable,'-B','-u',*task],cwd=work,env=environment(),check=True)
            with marker.open('x') as stream:
                stream.write(sha256(path.read_bytes()).hexdigest()+'\n')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('list','verify','fetch','index'))
    p.add_argument('groups',nargs='+',choices=tuple(CATEGORIES))
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--mirror',action='store_true',help='use byte-checked mirrors for Hub assets')
    a = p.parse_args()
    os.umask(0o077)
    check_modules()
    if a.action=='list':
        assets = list(paths(a.groups))
        for item in assets:
            print(item.record['size'],str(item.relative),item.record['sha256'] or 'git:'+item.record['git_blob'])
        print(len(assets),'files,',sum(x.record['size'] for x in assets),'bytes')
    elif a.action=='verify':
        check_inputs(a.work,a.groups)
        print('These inputs match the source manifest.')
    else:
        work = prepare(a.work)
        if a.action=='fetch':
            fetch(a.groups,work,a.mirror)
        else:
            build_indexes(work,a.groups)

if __name__=='__main__':
    main()
