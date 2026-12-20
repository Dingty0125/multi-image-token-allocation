"""Verify the byte manifest, JSON records and bundled module index with only Python."""
from hashlib import sha256
from pathlib import Path, PurePosixPath
import argparse
import ast
import gzip
import json
import re

ROOT = Path(__file__).resolve().parent
MANIFEST = 'CHECKSUMS.sha256'


def parse(text):
    items={}
    for line in text.splitlines():
        obj=re.fullmatch(r'([0-9a-f]{64})  ([-a-zA-Z0-9_./]+)',line)
        if not obj:
            raise ValueError('invalid manifest row')
        code,name=obj.groups()
        path=PurePosixPath(name)
        if (name in (MANIFEST,'.') or name in items or path.is_absolute()
                or name!=path.as_posix() or '..' in path.parts):
            raise ValueError('invalid or duplicate path '+name)
        items[name]=code
    if not items:
        raise ValueError('empty manifest')
    return items


def inventory(root):
    root=Path(root)
    for path in sorted(root.rglob('*')):
        name=path.relative_to(root)
        if name.parts[0] in ('work','.git','.venv','.pytest_cache') or '__pycache__' in name.parts:
            continue
        if path.name in ('.DS_Store','.gitkeep') or name.as_posix()==MANIFEST:
            continue
        if path.is_symlink():
            raise ValueError('unexpected link '+str(name))
        if path.is_file():
            yield name.as_posix()


def strict_json(payload):
    def fail(value):
        raise ValueError('invalid JSON constant '+str(value))
    def unique(pairs):
        if len(pairs)!=len(dict(pairs)):
            raise ValueError('repeated field in JSON object')
        return dict(pairs)
    return json.loads(payload,object_pairs_hook=unique,parse_constant=fail)


def verify(root,exact=False):
    root=Path(root).resolve()
    items=parse((root/MANIFEST).read_text(encoding='ascii'))
    if exact:
        extra=set(inventory(root))-set(items)
        if extra:
            raise ValueError('extra files '+', '.join(sorted(extra)))
    data=0
    for name,digest in items.items():
        f=root/name
        if f.resolve()!=f or not f.is_file():
            raise ValueError('missing file or link '+name)
        payload=f.read_bytes()
        if sha256(payload).hexdigest()!=digest:
            raise ValueError('checksum mismatch '+name)
        if name.endswith('.py'):
            ast.parse(payload,filename=name)
        if name.endswith('.json.gz'):
            strict_json(gzip.decompress(payload))
        if name.endswith('.json'):
            strict_json(payload)
        if name.startswith('data/'):
            data+=1
    if 'rerun/modules.json' not in items:
        raise ValueError('missing program inventory')
    programs=strict_json((root/'rerun/modules.json').read_bytes())
    names={k for k in items if k.startswith('rerun/programs/') and k.endswith('.py')}
    if not names or names!={'rerun/'+k for k in programs}:
        raise ValueError('program inventory differs')
    for path,code in programs.items():
        if items['rerun/'+path]!=code:
            raise ValueError('program digest differs '+path)
    return dict(files=len(items),data=data,programs=len(programs))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--strict',action='store_true',help='also flag extra files outside local working directories')
    opts=p.parse_args()
    print('Verified',verify(ROOT,opts.strict))
