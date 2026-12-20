"""Verify the included first-request KV record or repeat the nine cache readings."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import subprocess
import sys

from .inputs import check_inputs,check_modules,environment,prepare,MODULES
from .jobs import checked,registry

RECORD=Path(__file__).resolve().parents[1]/'data'/'execution'/'paired-kv.json'
SOURCE='preview_cache_check.py'
EXPECT={'B384':384,'S384':192,'B576':576,'S576':384,'L576':192,
        'B768':768,'S768':576,'L768':384,'dense':1536}


def verify_record(blob):
    if blob['source']!=MODULES['programs/'+SOURCE] or blob['layers']!=36:
        raise ValueError('wrong cache program or layer count')
    if blob['records'].keys()!=EXPECT.keys():
        raise ValueError('expected all nine policies')
    for name,x in blob['records'].items():
        k=EXPECT[name]
        n=k+44  # First development request in the fixed prompt
        expected=dict(reader=k,prefill=n,bytes=36864*n,added=3*36864)
        if x!=expected:
            raise ValueError('unexpected cache sizes for '+name)
    return blob


def run(work):
    if not __debug__:
        raise RuntimeError('enable assertions before running the GPU program')
    work=prepare(work)
    check_inputs(work,('pages','3b'))
    seal=work/'.mpdev3.json'
    if not seal.is_file() or json.loads(seal.read_bytes())!=checked(registry()['mpdev3'],work):
        raise ValueError('complete the development control mpdev3 first')
    proc=subprocess.run([sys.executable,'-B',SOURCE,'--cache','cache/snapshots'],
                        cwd=work,env=environment(),stdout=subprocess.PIPE,text=True,check=True)
    rows=[x.removeprefix('PAYLOAD_OK ') for x in proc.stdout.splitlines() if x.startswith('PAYLOAD_OK ')]
    if len(rows)!=1:
        raise ValueError('missing or repeated cache certificate')
    return verify_record(json.loads(rows[0]))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('work'))
    parser.add_argument('--run',action='store_true',help='repeat the measurement on prepared GPU inputs')
    opts=parser.parse_args()
    os.umask(0o077)
    check_modules()
    record=verify_record(json.loads(RECORD.read_bytes()))
    if opts.run and run(opts.work)!=record:
        raise ValueError('cache record does not match')
    print('GPU replay matched' if opts.run else 'Stored arithmetic checked',sha256(RECORD.read_bytes()).hexdigest())
    print(json.dumps(record,indent=2,sort_keys=True))


if __name__=='__main__':
    main()

