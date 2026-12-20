"""Reproduce one offline stage of the two-page reader after a full document scan.

The default only displays a plan. Each explicit --run invocation starts at
most one process. It never downloads data, replaces an existing log, queues
the evaluation, or launches the next stage.
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import re
import subprocess
import sys
import time

from . import inputs
from .fetch import fetch_design as design
from . import fetch_records as records
from .score import digest


EXTRA = (*records.LOCAL, 'fetch_cpu', 'fetch_decodes')
STAGES = ('prepare', 'cpu', 'dev', 'decode-dev', 'panel', 'decode-panel')
CACHE = ['--cache', 'cache/snapshots']


def prepare(work):
    """Use the original scan worker modules plus the six separate treatment files."""
    work = inputs.prepare(work)
    for name in EXTRA:
        origin = records.FOLDER/(name+'.py')
        dest = work/origin.name
        if origin.is_symlink() or dest.is_symlink():
            raise ValueError('unexpected symbolic link for '+name)
        if not dest.exists():
            with dest.open('xb') as f:
                f.write(origin.read_bytes())
        if digest(dest) != digest(origin):
            raise ValueError('different staged source for '+name)
    return work


def budget(dev):
    """Require a complete successful development record before computing the allowed wall."""
    forecast = dev['forecast']
    recent = dev['clock']['charged']
    if (type(recent) is not int or recent <= 0 or dev.get('carry') != records.FAILED_SECONDS
            or dev.get('ordinary_match') is not True):
        raise ValueError('development record does not include the stopped process and replay')
    charged = recent + records.FAILED_SECONDS
    if (dev['mode'] != 'dev' or not forecast['fits'] or type(charged) is not int
            or not 0 < charged <= 900 or forecast['D'] != charged
            or not 0 < forecast['P'] <= 7200-charged or forecast['remaining'] != 7200-charged
            or not 0 < dev['clock']['peak'] < 23_000_000_000
            or not .99 < dev['calibration']['math']['min_cos']):
        raise ValueError('development does not authorize evaluation')
    return 7200-charged


def confirm(work, mode):
    """Get commitments from the completed offline CPU pass and the original full scan."""
    inventory, _ = records.ref.recount(work, design.PARENT[mode])
    files = inventory['files']
    prompts = records.stamp_cpu(work/'list_cpu.log', mode, design.TOTAL[mode][3], files)
    if not all(re.fullmatch('[a-f0-9]{64}', x) for x in (files, prompts)):
        raise ValueError('invalid commitments')
    return ['--files', files, '--prompts', prompts]


def log_one(work, args, path, seconds, gpu):
    """Capture one invocation and preserve failures for inspection."""
    env = inputs.environment()
    if not gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    timeout = seconds-2 if gpu else seconds
    if path.is_symlink():
        raise ValueError('symbolic link in log path')
    with path.open('x', encoding='utf-8') as log:
        if gpu:
            print('ACTIVE_START', time.time_ns(), file=log, flush=True)
        rc = 125
        try:
            run = subprocess.run([sys.executable, '-B', '-u', *args], cwd=work, env=env,
                                 stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
            rc = run.returncode
            run.check_returncode()
        except subprocess.TimeoutExpired:
            rc = 124
            raise
        finally:
            if gpu:
                print('ACTIVE_STOP', time.time_ns(), rc, file=log, flush=True)
    print(path, digest(path))


def invoke(stage, work, run=False):
    if not __debug__:
        raise RuntimeError('run with assertions enabled')
    if stage not in STAGES:
        raise ValueError(stage)
    inputs.check_modules()
    print('Stage', stage, 'in', work, flush=True)
    if not run:
        print('Preview only. See FETCH.md for inputs, limits and order.')
        return
    os.umask(0o077)
    work = prepare(work)
    if stage == 'prepare':
        print('Staged worker files. No assets or model calls.')
        return
    inputs.check_inputs(work, ['pages', '3b'])
    if stage == 'cpu':
        from . import document_tables as tables
        # This application is conditional on the archival ranking. Refuse
        # to silently substitute another documented or generated ranking.
        original, _ = tables.combined(work)
        if original != tables.arrivals.known.pages.link.read(tables.TARGET):
            raise ValueError('different historical inputs or scores')
        log_one(work, ['fetch_cpu.py', *CACHE], work/'list_cpu.log', 600, False)
        for mode in records.KEY:
            print(mode, *confirm(work, mode))
        return
    mode = stage.removeprefix('decode-')
    name = records.KEY[mode]
    log = work/(name+'.log')
    if stage.startswith('decode-'):
        last = log.read_text().splitlines()[-1]
        if not re.fullmatch('ACTIVE_STOP [0-9]+ 0', last):
            raise ValueError('incomplete run')
        args = ['fetch_decodes.py', *CACHE, '--mode', mode, '--run', name]
        log_one(work, args, work/(name+'-decodes.log'), 600, False)
        return
    if (work/name).exists() or (work/name).is_symlink():
        raise FileExistsError(work/name)
    limit = 900 - records.FAILED_SECONDS
    if mode == 'panel':
        from .fetch_grades import replay
        _, recorded = replay(work, 'dev')
        limit = budget(recorded)
    args = ['fetch_run.py', *CACHE, '--mode', mode, '--out', name, *confirm(work, mode)]
    log_one(work, args, log, limit, True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--work', type=Path, default=Path('work'))
    parser.add_argument('--run', action='store_true')
    opt = parser.parse_args()
    invoke(opt.stage, opt.work, opt.run)
