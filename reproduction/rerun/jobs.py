"""Exact, serial GPU invocations. The default action prints a plan."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import argparse
import json
import os
import shlex
import subprocess
import sys

from .inputs import INDEX, OUTPUT, MODULES, check_modules, check_inputs, environment, prepare


@dataclass(frozen=True)
class Job:
    key: str
    program: str
    model: str
    data: str
    split: str
    blocks: int
    options: tuple
    requires: tuple

    def command(self):
        # onset_run fixes offset and length from --smoke; the worker rejects partial panels.
        args = self.options[4:] if self.program == 'onset_run' else self.options
        if self.program in ('photo_match_run','prefix_role_run','factor_run','hint_run','fill8_run','mass11_run','matched_s_run','hard_photo_run','split_weights_run','ordinary_suffix_run','matched_dose_run'):
            args=self.options[self.options.index('--panel'):]
        return [self.program+'.py','--cache','cache/snapshots','--out',self.key,*args]


def registry():
    jobs = {}
    def add(key, program, corpus, split, blocks, *, model=None, parent=None, hint=None,
            requires=(), smoke=False, limit=0, source=None, treatment=None, offset=0, screen=None):
        model = model or {'3':'3b','7':'7b','s':'smol2'}[key[-1]]
        params = ['--offset',str(offset),'--limit',str(1 if smoke else limit)]
        if smoke:
            params.append('--smoke')
        if parent:
            params.extend(['--source',parent])
            if program=='geometric_run':
                params.extend(['--model',model])
        else:
            params.extend(['--model',model,'--split',split])
        if hint:
            params.extend(['--hint',hint])
        if source:
            params.extend(['--source',source])
        if treatment:
            params.extend(['--treatment',treatment])
        if screen:
            params.extend(['--screen',screen])
        deps = tuple(dict.fromkeys(v for v in (parent,hint,screen,*requires) if v))
        if key in jobs or key in deps:
            raise KeyError(key)
        if 'programs/'+program+'.py' not in MODULES:
            raise KeyError(program)
        jobs[key] = Job(key,program,model,corpus,split,(2 if program=='block_cost_run' else 1) if smoke else blocks,tuple(params),deps)

    add('cpsm3','cue_run','receipts','dev',1,parent='rksm3',smoke=True)
    add('cptrain3','cue_run','receipts','train',186,parent='rktrain3',requires=('cpsm3',))
    add('dupsm3','partner_run','receipts','dev',1,parent='ezsm3',smoke=True)
    add('duptrain3','partner_run','receipts','train',186,parent='eztrain3',requires=('dupsm3',))
    for m in '37':
        for d,corpus,source,n,dev in [('h','photos','photo',136,16),('c','receipts','cord',36,39)]:
            for tag in ('sm','dev','eval'):
                sm = tag=='sm'
                part = 'eval' if tag=='eval' else 'dev'
                size = n if part=='eval' else dev
                p = 'p'+d+part+m
                add('p'+d+tag+m,'polar3',corpus,part,size,source=source,smoke=sm)
                extras=('j'+d+'dev'+m,'r'+d+'eval3') if part=='eval' else ()
                add('j'+d+tag+m,'wording_run',corpus,part,size,parent=p,smoke=sm,
                    requires=('p'+d+part+'3',*extras))
                if tag=='dev':
                    continue
                r = 'r'+d+tag+m
                add(r,'relay',corpus,part,size,parent=p,smoke=sm)
                for prefix,script in [('m','mass3'),('t','share3')]:
                    suffix = 'ck' if sm and prefix=='m' else tag
                    add(prefix+d+suffix+m,script,corpus,part,size,parent=p,hint=r,smoke=sm)
                add('y'+d+tag+m,'crossed2',corpus,part,size,parent=p,smoke=sm,
                    requires=(r,'p'+d+part+'3','p'+d+part+'7'))
                add('k'+d+tag+m,'fraction_run',corpus,part,size,parent=p,smoke=sm,
                    requires=('p'+d+part+'3',))
        for tag,split,size,limit in [('sm','dev',1,1),('dev','dev',24,24),('test','test',399,0)]:
            add('imp'+tag+m,'implicit2','charts',split,size,smoke=tag=='sm',limit=limit)
            if tag!='dev':
                add('ob'+tag+m,'observed','charts',split,size,parent='imp'+split+m,smoke=tag=='sm')
    for m in '37s':
        for tag in ('sm','eval'):
            sm = tag=='sm'
            split = 'dev' if sm else 'eval'
            key = 'mpp'+tag+m
            add(key,'native_pairs2','pages',split,173,smoke=sm,
                requires=('mpp'+tag+'3',) if m!='3' and not sm else ())
            if m!='s':
                add('kd'+tag+m,'fraction_run','pages',split,173,parent=key,smoke=sm)
    for m in '37':
        for stage,split,blocks in [('sm','dev',1),('train','train',186),('eval','eval',36)]:
            if stage=='train':parents=('rktrain'+m,'rktrain3')
            else:parents=('kc'+stage+m,'pc'+split+m,'pc'+split+'3')
            add('vf'+stage+m,'visual_function_run','receipts',split,blocks,
                requires=parents,smoke=stage=='sm')
        add('mpdev'+m,'mp','pages','dev',32)
        add('mpeval'+m,'mp','pages','eval',364)
        for sm in (True,False):
            route=('pcdev3' if sm else 'pceval3') if m=='3' else ('rksm3' if sm else 'rktrain3')
            add(('rksm' if sm else 'rktrain')+m,'receipt_rates','receipts','dev' if sm else 'train',186,
                requires=(route,),smoke=sm)
            stage='sm' if sm else 'dev'
            add('b2l'+stage+m,'block_cost_run','charts+pages','dev',16,smoke=sm)
            for d,corpus,seed,n in [('h','photos','ph',16),('c','receipts','pc',16),
                                    ('q','charts','imp',24),('d','pages','mp',32)]:
                add('l'+d+stage+m,'cost_run2',corpus,'dev',n,parent=seed+'dev'+m,smoke=sm)
            for d,corpus,seed,n in [('h','photos','ph',136),('c','receipts','pc',36),
                                    ('q','charts','imp',399),('d','pages','mp',173)]:
                part='dev' if sm else ('test' if d=='q' else 'eval')
                tag='sm' if sm else part
                p=seed+part+m
                if d in 'hcd':
                    trunk=('mpp'+tag+m) if d=='d' else p
                    extra=(trunk[:-1]+'3',)
                    if not sm and d!='d':extra+=('m'+d+tag+m,)
                    add('sd'+d+tag+m,'side_run',corpus,part,n,parent=trunk,requires=('k'+d+tag+m,*extra),smoke=sm)
                    add('e2'+d+tag+m,'edge_run',corpus,part,n,parent=trunk,requires=extra,smoke=sm)
                    add('e3'+d+tag+m,'edge_run',corpus,part,n,parent=trunk,screen='e2'+d+tag+m,smoke=sm)
                if d in 'qd':
                    pair=('mpp'+tag+m) if d=='d' else p
                    for prefix,prog in [('v','presentation_run'),('b2','twoblock_run')]:
                        add(prefix+d+tag+m,prog,corpus,part,n,parent=pair,smoke=sm)
                    for prefix,t in [('n','mass'),('u','share')]:
                        add(prefix+d+tag+m,'natural2',corpus,part,364 if d=='d' else n,
                            parent=p,smoke=sm,treatment=t)
                if d!='d':
                    prev='ob'+tag+m if d=='q' else 'm'+d+('ck' if sm else part)+m
                    add('u2'+d+tag+m,'correction_run',corpus,part,n,parent=p,requires=(prev,),smoke=sm)
                    if d=='q':
                        add('og'+tag+m,'origin_run',corpus,part,n,parent=p,requires=(prev,),smoke=sm)
    add('wtsm3','neighbor_search','photos','dev',1,parent='phdev3',requires=('phdev7',),smoke=True)
    add('wtsearch3','neighbor_search','photos','eval',1,parent='pheval3',limit=1,offset=118,
        requires=('pheval7','yheval3'))
    add('wtretest3','neighbor_retest','photos','eval',1,parent='pheval3',limit=1,offset=118,
        requires=('wtsearch3',))
    add('wtjoint3','neighbor_both','photos','eval',1,parent='pheval3',limit=1,offset=118,
        requires=('wtsearch3',))
    add('wtwidth3','neighbor_widths','photos','eval',1,parent='pheval3',limit=1,offset=118,
        requires=('wtsearch3','wtretest3'))
    add('wtfull3','neighbor_full','photos','eval',1,parent='pheval3',limit=1,offset=118,
        requires=('wtretest3','wtjoint3'))
    add('flipsm3','endpoint_retest','photos','eval',1,parent='kheval3',smoke=True)
    add('flips3','endpoint_retest','photos','eval',16,parent='kheval3')
    add('pwsm3','preview_width','pages','dev',1,parent='mppsm3',smoke=True)
    add('pweval3','preview_width','pages','eval',173,parent='mppeval3',requires=('pwsm3',))
    add('ptsm3','preview_execution','pages','dev',1,parent='mpdev3',smoke=True)
    add('ptdev3','preview_execution','pages','dev',32,parent='mpdev3',requires=('ptsm3',))
    add('pasm3','preview_execution','pages','dev',1,parent='pwsm3',requires=('ptdev3',),smoke=True)
    add('paeval3','preview_execution','pages','eval',173,parent='pweval3',requires=('pasm3','kdeval3'))
    add('dmsm3','document_mix','pages','dev',1,parent='pasm3',smoke=True)
    add('dmeval3','document_mix','pages','eval',173,parent='paeval3',requires=('dmsm3',))
    for m in '37s':
        add('bpsm'+m,'balanced_run','pages','dev',1,parent='mppsm'+m,
            requires=('mppsm3','pwsm3'),smoke=True)
        add('bpeval'+m,'balanced_run','pages','eval',173,parent='mppeval'+m,
            requires=('mppeval3','pweval3','bpsm3','bpsm7','bpsms','kdeval3','kdeval7','paeval3','dmeval3'))
    for m in '37':
        add('skysm'+m,'strength_math' if m=='7' else 'strength_run','receipts','dev',1,parent='rksm'+m,requires=('rksm3',),smoke=True)
        add('skytrain'+m,'strength_run','receipts','train',186,parent='rktrain'+m,
            requires=('rktrain3','skysm'+m))
        add('tailsm'+m,'tail_run','receipts','dev',1,parent='rksm'+m,
            requires=('rksm3','skysm'+m),smoke=True)
        add('accsm'+m,'accum_run','receipts','dev',1,parent='rksm'+m,
            requires=('rksm3','skysm'+m,*(['accsm3'] if m=='7' else [])),smoke=True)
        add('acctrain'+m,'accum_run','receipts','train',186,parent='rktrain'+m,
            requires=('rktrain3','skytrain'+m,'accsm3','accsm7',*(['acctrain3'] if m=='7' else [])))
        add('atsm'+m,'audit_timing','receipts','dev',1,parent='rksm'+m,
            requires=('rksm3','ezsm3','ezsm7'),smoke=True)
        add('attrain'+m,'audit_timing','receipts','train',186,parent='rktrain'+m,
            requires=('rktrain3','atsm'+m))
        add('sfsm'+m,'suffix_run','receipts','dev',1,parent='mxsm'+m,
            requires=('ezsm'+m,'rksm'+m,'rksm3'),smoke=True)
        add('sftrain'+m,'suffix_run','receipts','train',186,parent='mxtrain'+m,
            requires=('eztrain'+m,'rktrain'+m,'rktrain3','sfsm3','sfsm7'))
        add('grsm'+m,'grid_run','receipts','dev',1,parent='mxsm'+m,
            requires=('ezsm'+m,'rksm'+m,'rksm3'),smoke=True)
        add('grtrain'+m,'grid_run','receipts','train',186,parent='mxtrain'+m,
            requires=('eztrain'+m,'rktrain'+m,'rktrain3','grsm3','grsm7'))
        add('rism'+m,'ri_dual_run' if m=='7' else 'ri_run','receipts','dev',1,parent='mxsm'+m,
            requires=('ezsm'+m,'rksm'+m,'rksm3'),smoke=True)
        add('ritrain'+m,'ri_run','receipts','train',186,parent='mxtrain'+m,
            requires=('eztrain'+m,'rktrain'+m,'rktrain3','rism3','rism7'))
        add('mxsm'+m,'mixed_run' if m=='3' else 'mixed_dual_run','receipts','dev',1,parent='ezsm'+m,requires=('rksm'+m,'rksm3'),smoke=True)
        add('mxtrain'+m,'mixed_run','receipts','train',186,parent='eztrain'+m,
            requires=('rktrain'+m,'rktrain3','mxsm3','mxsm7'))
        add('ezsm'+m,'encoding_run','receipts','dev',1,parent='rksm'+m,requires=('rksm3',),smoke=True)
        add('eztrain'+m,'encoding_run','receipts','train',186,parent='rktrain'+m,
            requires=('rktrain3','ezsm'+m,*(['zxtrain3'] if m=='3' else [])))
        add('growsm'+m,'growth_run','receipts','dev',1,parent='rksm'+m,requires=('rksm3',),smoke=True)
        add('growtrain'+m,'growth_run','receipts','train',186,parent='rktrain'+m,
            requires=('rktrain3','growsm'+m))
        add('dnsm'+m,'donor_run','receipts','dev',1,parent='pcdev'+m,requires=('pcdev3',),smoke=True)
        add('dntrain'+m,'donor_run','receipts','train',93,parent='rktrain'+m,
            requires=('rktrain3','dnsm'+m))
    for m in '37':
        add('chsm'+m,'channel_run','pages','dev',1,source='arwsm'+m,smoke=True,
            requires=('arwsm'+m,))
        add('cheval'+m,'channel_run','pages','eval',119,source='arweval'+m,
            requires=('arweval'+m,'chsm3','chsm7','plsm3','plsm7'))
        add('plsm'+m,'place_run','pages','dev',1,source='arwsm'+m,smoke=True,
            requires=('arwsm'+m,))
        add('pleval'+m,'place_run','pages','eval',119,source='arweval'+m,
            requires=('arweval'+m,'plsm3','plsm7'))
    add('bksm3','bank_run','pages','dev',1,source='cssm3',smoke=True,requires=('cssm3',))
    add('bkeval3','bank_run','pages','eval',292,source='cseval3',
        requires=('bksm3','cseval3','bpeval3','aodeval3'))
    add('cssm3','session_run','pages','dev',1,source='arwsm3',smoke=True,
        requires=('arwsm3','aowsm3'))
    add('ctsm3','session_time','pages','dev',1,source='cssm3',smoke=True,requires=('cssm3',))
    add('ctdev3','session_time','pages','dev',21,source='cssm3',requires=('cssm3','ctsm3'))
    add('cseval3','session_run','pages','eval',119,source='arweval3',
        requires=('arweval3','aoweval3','cssm3','ctsm3'))
    for panel,sel,rd,n in [('double','aod',None,173),('triple','aot','art',80),('window','aow','arw',119)]:
        for tag,split in [('sm','dev'),('eval','eval')]:
            sm=tag=='sm'
            source=('pw'+tag+'3') if panel=='double' else 'mpdev3'
            prior=('mpp'+tag+'3',) if panel=='double' else ()
            gate=() if sm else (sel+'sm3',)+(() if not rd else tuple(rd+'sm'+m for m in '37s'))
            selector=sel+tag+'3'
            add(selector,'window_run','pages',split,n,source=source,treatment=panel,smoke=sm,
                requires=(source,'mpdev3','mppsm3',*prior,*gate))
            if not rd:continue
            for m in '37s':
                add(rd+tag+m,'window_run','pages',split,n,source=selector,treatment=panel,smoke=sm,
                    requires=(selector,'mpdev3','mppsm'+m,*gate))
    for m in '3s':
        for d,corpus,n in [('h','photos',136),('c','receipts',36)]:
            add('zx'+d+'sm'+m,'geometric_run',corpus,'dev',1,parent='p'+d+'dev3',smoke=True)
            add('zx'+d+'eval'+m,'geometric_run',corpus,'eval',n,parent='p'+d+'eval3',
                requires=('ezsm3' if (d,m)==('c','3') else 'zx'+d+'sm'+m,'k'+d+'eval3'))
        add('zxtrain'+m,'geometric_run','receipts','train',186,parent='rktrain3',requires=('ezsm3' if m=='3' else 'zxcsms',))
    add('oism3','onset_run','receipts','dev',1,parent='rksm3',requires=('skysm3',),smoke=True)
    add('oitrain3','onset_run','receipts','train',186,parent='rktrain3',
        requires=('oism3','skytrain3'))
    for m in ('s','7'):
        add('posm'+m,'page_onset_run','pages','dev',1,parent='mppsm'+m,smoke=True)
        add('poeval'+m,'page_onset_run','pages','eval',173,parent='mppeval'+m,
            requires=('posms','posm7','mppeval3'))
    # Fixed whole-panel commands. Preserve calibration and dependency order on every replay.
    for name,panel,n,needs in (
        ('fmsm7','dev',1,('phdev7','pheval7')),
        ('fmseen7','familiar',136,('fmsm7','mheval7')),
        ('fmnew7','single',157,('fmseen7',))):
        dev=panel=='dev'
        opts=('--offset','0','--limit',str(int(dev)))+(('--smoke',) if dev else ())
        opts+=('--panel',panel,'--exchange','all')
        assert name not in jobs and 'programs/photo_match_run.py' in MODULES
        jobs[name]=Job(name,'photo_match_run','7b','photos','dev' if dev else 'eval',n,opts,needs)
    for name,panel,n,needs in (
        ('qrsm7','dev',1,('fmsm7',)),
        ('qrseen7','familiar',136,('qrsm7','fmseen7')),
        ('qrnew7','single',157,('qrseen7','fmnew7'))):
        dev=panel=='dev'
        opts=('--offset','0','--limit',str(int(dev)))+(('--smoke',) if dev else ())
        opts+=('--panel',panel,'--exchange','all')
        assert name not in jobs and 'programs/prefix_role_run.py' in MODULES
        jobs[name]=Job(name,'prefix_role_run','7b','photos','dev' if dev else 'eval',n,opts,needs)
    for name,panel,n,needs in (("fxsm7","dev",1,()),("fxtext7","text",226,("fxsm7",))):
        dev=panel=="dev"
        opts=("--offset","0","--limit",str(int(dev)))+(("--smoke",) if dev else ())
        opts+=("--panel",panel,"--exchange","all")
        assert name not in jobs and "programs/factor_run.py" in MODULES
        jobs[name]=Job(name,"factor_run","7b","photos","dev" if dev else "eval",n,opts,needs)
    for name,panel,n,needs in (("htsm7","dev",1,()),("hteval7","hint",174,("htsm7",))):
        dev=panel=="dev"
        opts=("--offset","0","--limit",str(int(dev)))+(("--smoke",) if dev else ())
        opts+=("--panel",panel,"--exchange","all")
        assert name not in jobs and "programs/hint_run.py" in MODULES
        jobs[name]=Job(name,"hint_run","7b","photos","dev" if dev else "eval",n,opts,needs)

    for name,panel,n,needs in (("fpsm7","dev",1,()),("fppair7","fill",293,("fpsm7",))):
        dev=panel=="dev"
        opts=("--offset","0","--limit",str(int(dev)))+(("--smoke",) if dev else ())
        opts+=("--panel",panel,"--exchange","all")
        assert name not in jobs and "programs/fill8_run.py" in MODULES
        jobs[name]=Job(name,"fill8_run","7b","photos","dev" if dev else "eval",n,opts,needs)
    for m in ('s','7'):
        add('npsm'+m,'neutral_page_run','pages','dev',1,parent='mppsm'+m,smoke=True)
        add('npeval'+m,'neutral_page_run','pages','eval',173,parent='mppeval'+m,
            requires=('npsms','npsm7','mppeval3'))
    for name,panel,n,needs in (("swsm7","dev",1,()),("sweval7","menu",693,("swsm7",))):
        dev=panel=="dev"
        opts=("--offset","0","--limit",str(int(dev)))+(("--smoke",) if dev else ())
        opts+=("--panel",panel,"--exchange","all" if dev else "dev")
        assert name not in jobs and "programs/mass11_run.py" in MODULES
        jobs[name]=Job(name,"mass11_run","7b","photos","dev" if dev else "eval",n,opts,needs)
    for name,panel,n,needs in (("mssm7","dev",1,()),("mseval7","menu",693,("mssm7",))):
        dev=panel=="dev"
        opts=("--offset","0","--limit",str(int(dev)))+(("--smoke",) if dev else ())
        opts+=("--panel",panel,"--exchange","all" if dev else "dev")
        assert name not in jobs and "programs/matched_s_run.py" in MODULES
        jobs[name]=Job(name,"matched_s_run","7b","photos","dev" if dev else "eval",n,opts,needs)
    for name,panel,n,needs in (("hfsm7","dev",1,()),("hfeval7","menu",693,("hfsm7",))):
        dev=panel=="dev"
        opts=("--offset","0","--limit",str(int(dev)))+(("--smoke",) if dev else ())
        opts+=("--panel",panel,"--exchange","all" if dev else "dev")
        assert name not in jobs and "programs/hard_photo_run.py" in MODULES
        jobs[name]=Job(name,"hard_photo_run","7b","photos","dev" if dev else "eval",n,opts,needs)
    for name,panel,n,needs in (("twsm7","dev",1,()),("tweval7","menu",693,("twsm7",))):
        dev=panel=="dev"
        opts=("--offset","0","--limit",str(int(dev)))+(("--smoke",) if dev else ())
        opts+=("--panel",panel,"--exchange","all" if dev else "dev")
        assert name not in jobs and "programs/split_weights_run.py" in MODULES
        jobs[name]=Job(name,"split_weights_run","7b","photos","dev" if dev else "eval",n,opts,needs)
    for name,panel,n,needs in (("ossm7","dev",1,()),("oseval7","menu",693,("ossm7",))):
        dev=panel=="dev"
        opts=("--offset","0","--limit",str(int(dev)))+(("--smoke",) if dev else ())
        opts+=("--panel",panel,"--exchange","all" if dev else "dev")
        assert name not in jobs and "programs/ordinary_suffix_run.py" in MODULES
        jobs[name]=Job(name,"ordinary_suffix_run","7b","photos","dev" if dev else "eval",n,opts,needs)
    for name,panel,n,needs in (("dsdev7","dev",1,()),("dseval7","menu",693,("dsdev7",))):
        dev=panel=="dev"
        opts=("--offset","0","--limit",str(int(dev)))+(("--smoke",) if dev else ())
        opts+=("--panel",panel,"--exchange","all" if dev else "dev")
        assert name not in jobs and "programs/matched_dose_run.py" in MODULES
        jobs[name]=Job(name,"matched_dose_run","7b","photos","dev" if dev else "eval",n,opts,needs)
    for m in ('s','7'):
        add('hpsm'+m,'hard_page_run','pages','dev',1,parent='mppsm'+m,smoke=True)
        add('hpeval'+m,'hard_page_run','pages','eval',173,parent='mppeval'+m,
            requires=('hpsms','hpsm7','mppeval3'))
    return jobs


def plan(request):
    options = registry()
    result = {}
    def visit(name,trail):
        if name in trail:
            raise ValueError('dependency cycle')
        if name in result:
            return
        if name not in options:
            raise KeyError('unknown job '+name)
        task = options[name]
        for dep in task.requires:
            visit(dep,trail+(name,))
        result[name] = task
    for name in request:
        visit(name,())
    return list(result.values())


def checked(task,work):
    path = work/task.key
    spec = json.loads((path/'spec.json').read_bytes())
    assert spec['blocks']==task.blocks and spec['model']==task.model and spec['split']==task.split
    roles=task.program=='prefix_role_run'
    hint=task.program=='hint_run'
    factor=task.program=='factor_run'
    fill=task.program=='fill8_run'
    sweep=task.program=='mass11_run'
    suppression=task.program=='matched_s_run'
    hardphoto=task.program=='hard_photo_run'
    weights=task.program=='split_weights_run'
    ordinary=task.program=='ordinary_suffix_run'
    dose=task.program=='matched_dose_run'
    matched=dose or ordinary or weights or hardphoto or suppression or sweep or fill or roles or hint or factor or task.program=='photo_match_run'
    if matched:
        assert 'offset' not in spec and 'limit' not in spec
        assert spec['panel']==task.options[-3] and spec['exchange']==task.options[-1]==('dev' if task.key in ('sweval7','mseval7','hfeval7','tweval7','oseval7','dseval7') else 'all')
        assert spec['dataset']=='photo' and task.model=='7b'
        assert spec['treatment']==('matched-dose' if dose else 'ordinary-suffix' if ordinary else 'split-weights' if weights else 'hard-photo' if hardphoto else 'matched-suppression' if suppression else 'eleven-suffix' if sweep else 'complete-eight' if fill else 'hint-factor' if hint else 'text-factor' if factor else 'prefix-roles' if roles else 'photo-match')
        assert spec['requests']=={'dev':16 if hint else 8,'familiar':1088,'single':628,'fill':1716,'menu':4220,'text':1808,'hint':2784}[spec['panel']]
        assert (spec['cap'],spec['sites'],spec['width'],spec['backend'])==(24,384,288,'math')
        assert spec['initial'] is True and spec['reader_reduced'] is spec['tf32'] is False
        if hint:
            from .hint_check import ROWS
            assert spec["settings"]==[list(row) for row in ROWS]
            assert spec["inputs"]["manifest"]==sha256((work/"hint-requests.json").read_bytes()).hexdigest()
            assert not list(path.glob("*.incomplete"))
            assert {"factor_run.py","factor_grid.py","factor_journal.py","factor_design.py",
                    "factor_replay.py","photo_match_design.py","hint_run.py","hint_design.py"}<=spec["sources"].keys()
        elif sweep:
            from .mass11_check import ROWS,panels,orders,digest
            groups,proof=panels(work)
            assert spec["settings"]==[list(row) for row in ROWS] and spec["inputs"]==proof
            assert spec["orders"]==digest(orders(groups[spec["panel"]],spec["panel"]))
            assert not list(path.glob("*.incomplete"))
            assert {"mass11_run.py","mass11_design.py","mass11_replay.py","mass11_grid.py",
                    "factor_run.py","factor_journal.py","factor_design.py","fill8_design.py",
                    "hint_design.py","photo_match_design.py"}<=spec["sources"].keys()
        elif suppression:
            from .matched_s_check import ROWS,panels,orders,digest
            groups,proof=panels(work)
            assert spec["settings"]==[list(row) for row in ROWS] and spec["inputs"]==proof
            assert spec["orders"]==digest(orders(groups[spec["panel"]],spec["panel"]))
            assert not list(path.glob("*.incomplete"))
            assert {"matched_s_run.py","matched_s_design.py","matched_s_replay.py","matched_s_grid.py",
                    "factor_run.py","factor_journal.py","factor_design.py","fill8_design.py",
                    "hint_design.py","photo_match_design.py"}<=spec["sources"].keys()
        elif hardphoto:
            from .hard_photo_check import ROWS,panels,orders,digest
            groups,proof=panels(work)
            assert spec["settings"]==[list(row) for row in ROWS] and spec["inputs"]==proof
            assert spec["orders"]==digest(orders(groups[spec["panel"]],spec["panel"]))
            assert not list(path.glob("*.incomplete"))
            assert {"hard_photo_run.py","hard_photo_design.py","hard_photo_replay.py","hard_photo_grid.py",
                    "factor_run.py","factor_journal.py","factor_design.py","fill8_design.py",
                    "hint_design.py","photo_match_design.py"}<=spec["sources"].keys()
        elif weights:
            from .split_weights_check import ROWS,panels,orders,digest
            groups,proof=panels(work)
            assert spec["settings"]==[list(row) for row in ROWS] and spec["inputs"]==proof
            assert spec["orders"]==digest(orders(groups[spec["panel"]],spec["panel"]))
            assert not list(path.glob("*.incomplete"))
            assert {"split_weights_run.py","split_weights_design.py","split_weights_replay.py","split_weights_grid.py",
                    "factor_run.py","factor_journal.py","factor_design.py","fill8_design.py",
                    "hint_design.py","photo_match_design.py"}<=spec["sources"].keys()
        elif ordinary:
            from .ordinary_suffix_check import ROWS,panels,orders,digest
            groups,proof=panels(work)
            assert spec["settings"]==[list(row) for row in ROWS] and spec["inputs"]==proof
            assert spec["orders"]==digest(orders(groups[spec["panel"]],spec["panel"]))
            assert not list(path.glob("*.incomplete"))
            assert {"ordinary_suffix_run.py","ordinary_suffix_design.py","ordinary_suffix_replay.py","ordinary_suffix_grid.py",
                    "factor_run.py","factor_journal.py","factor_design.py","fill8_design.py",
                    "hint_design.py","photo_match_design.py"}<=spec["sources"].keys()
        elif dose:
            from .matched_dose_check import ROWS,panels,orders,digest
            groups,proof=panels(work)
            assert spec["settings"]==[list(row) for row in ROWS] and spec["inputs"]==proof
            assert spec["orders"]==digest(orders(groups[spec["panel"]],spec["panel"]))
            assert not list(path.glob("*.incomplete"))
            assert {"matched_dose_run.py","matched_dose_design.py","matched_dose_replay.py","matched_dose_grid.py",
                    "factor_run.py","factor_journal.py","factor_design.py","fill8_design.py",
                    "hint_design.py","photo_match_design.py"}<=spec["sources"].keys()
        elif fill:
            from .factor_check import ROWS
            assert spec["settings"]==[list(row) for row in ROWS]
            assert spec["inputs"]["manifest"]==sha256((work/"fill-requests.json").read_bytes()).hexdigest()
            assert not list(path.glob("*.incomplete"))
            assert {"factor_run.py","factor_grid.py","factor_journal.py","factor_design.py",
                    "factor_replay.py","photo_match_design.py","fill8_run.py","fill8_design.py"}<=spec["sources"].keys()
        elif factor:
            from .factor_check import ROWS
            assert spec["settings"]==[list(row) for row in ROWS]
            assert spec["inputs"]["manifest"]==sha256((work/"factor-requests.json").read_bytes()).hexdigest()
            assert not list(path.glob("*.incomplete"))
            assert {"factor_run.py","factor_grid.py","factor_journal.py","factor_design.py",
                    "factor_replay.py","photo_match_design.py"}<=spec["sources"].keys()
        elif roles:
            rows=[[a,k,s] for a in "PVDQ" for k,s in ((144,252),(252,144),(144,36),(36,144))]
            assert spec['settings']==rows+[[a,k,k] for a in "PQ" for k in (36,144,252)]
            assert {'prefix_role_run.py','prefix_role_grid.py','prefix_role_design.py','prefix_role_replay.py',
                    'photo_match_grid.py','photo_match_design.py'}<=spec['sources'].keys()
        else:
            assert spec['settings']==[[a,k,s] for a in "PQ" for k in (36,144,252) for s in (36,144,252)]
            assert {'photo_match_run.py','photo_match_grid.py','photo_match_design.py','photo_match_replay.py'}<=spec['sources'].keys()
        assert spec['origin']==sha256((work/'pheval7/spec.json').read_bytes()).hexdigest()
        assert {f.name for f in path.glob('*.log')}=={f'{j:04d}.log' for j in range(task.blocks)}
        for i in range(task.blocks):
            f=path/f'{i:04d}.json'
            assert json.loads(f.read_bytes())['log']==sha256(f.with_suffix('.log').read_bytes()).hexdigest()
    else:
        assert spec['offset']==int(task.options[1]) and spec['limit']==int(task.options[3])
    assert spec['smoke']==('--smoke' in task.options)
    for k in ('source','hint','treatment'):
        if '--'+k in task.options:
            assert spec[k]==task.options[task.options.index('--'+k)+1]
    for name,digest in spec['sources'].items():
        prefix = 'vtc/' if name in ('engine.py','data.py','diversity.py') else ''
        assert MODULES['programs/'+prefix+name]==digest,(task.key,name)
    if 'origin' in spec and not matched:
        assert spec['origin']==sha256((work/spec['source']/'spec.json').read_bytes()).hexdigest()
    if 'retriever' in spec and 'signal' in spec:
        assert spec['retriever'] in task.requires
        assert spec['signal']==sha256((work/spec['retriever']/'spec.json').read_bytes()).hexdigest()
    if 'previous_sha' in spec:
        assert spec['previous'] in task.requires
        assert spec['previous_sha']==sha256((work/spec['previous']/'spec.json').read_bytes()).hexdigest()
    if 'hint_sha' in spec:
        assert spec['hint_sha']==sha256((work/spec['hint']/'spec.json').read_bytes()).hexdigest()
    if task.program=='cue_run':
        assert spec['source']==('rksm3' if spec['smoke'] else 'rktrain3') and spec['model']=='3b'
        assert spec['widths']==[48,24] and spec['candidates']==2 and spec['per_width']==4*task.blocks
        assert spec['questions']==8*task.blocks and spec['backend']=='default_sdpa' and spec['dataset']=='cord'
        origin=json.loads((work/spec['source']/'spec.json').read_bytes())
        assert all(spec[k]==origin[k] for k in ('versions','index','revisions','stats','split','blocks','smoke'))
        assert origin['sources'].items()<=spec['sources'].items()
        assert {'cue_run.py','cue_proof.py','mp_design.py'}<=spec['sources'].keys()
    if task.program=='audit_timing':
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest()
                                 for k in (spec['source'],spec['retriever'])}
        assert spec['columns']==8 and spec['boundary']==320 and spec['widths']==[96,384]
        assert set(('audit_timing.py','audit_order.py','paired_sign.py'))<=spec['sources'].keys()
    if task.program=='bank_run':
        dev=spec['smoke']
        deps=('cssm3',) if dev else ('cseval3','bpeval3','aodeval3')
        assert set(deps)<=set(task.requires) and spec['source']==deps[0]
        assert spec['dataset']=='mp' and spec['backend']=='default_sdpa' and task.model=='3b'
        assert spec['cap']==32 and spec['treatment']=='page-bank' and spec['retained']==384
        assert spec['per_page']==768 and spec['sessions'] in ((8,) if dev else (0,168))
        assert (spec['inputs'],spec['calls'])==((8,24) if dev else (1783,4397))
        assert 'bksm3' in task.requires or dev
        assert {'bank_time.py','bank_run.py','bank_design.py','bank_core.py','session_time.py'}<=spec['sources'].keys()
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest() for k in deps}
    if task.program in ('session_run','session_time'):
        assert spec['dataset']=='mp' and spec['backend']=='default_sdpa' and task.model=='3b'
        assert {'place_design.py','session_run.py','session_pack.py','session_core.py',
                'session_design.py','window_run.py'}<=spec['sources'].keys()
        if task.program=='session_run':
            deps=('arw'+task.key[2:],'aow'+task.key[2:])
            assert spec['cap']==32 and spec['treatment']=='sessions'
            assert spec['per_page']==768 and spec['cached']==5 and spec['uncached']==8
            assert spec['inputs']==task.blocks*8 and spec['calls']==task.blocks*104
            if not spec['smoke']:assert {'cssm3','ctsm3'}<=set(task.requires)
        else:
            deps=('cssm3',)
            assert spec['treatment']=='session-time' and spec['cap']==4 and spec['fixed']
            assert spec['sessions']==56*task.blocks and 'session_time.py' in spec['sources']
            if not spec['smoke']:assert 'ctsm3' in task.requires
        assert set(deps)<=set(task.requires) and spec['source']==deps[0]
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest() for k in deps}
    if task.program=='channel_run':
        source='arw'+task.key[2:]
        assert spec['source']==source and source in task.requires
        assert spec['parents']=={source:sha256((work/source/'spec.json').read_bytes()).hexdigest()}
        assert spec['cap']==32 and spec['backend']=='math_sdpa_split'
        assert spec['treatment']=='channels' and spec['dataset']=='mp' and len(spec['order'])==64
        assert spec['inputs']==8*task.blocks and spec['calls']==spec['inputs']*9
        assert spec['controls']==(96 if spec['smoke'] else 0)
        assert spec['per_page']==768 and spec['counts']==[48,192,336]
        assert spec['actions']==['ratio1','b384','ratio0']
        assert spec['recipes']==[[p,w,384-w] for p in range(3) for w in spec['counts']]
        assert {'retained_bank.py','channel_design.py','channel_pack.py','channel_run.py'}<=spec['sources'].keys()
        if not spec['smoke']:assert {'chsm3','chsm7','plsm3','plsm7'}<=set(task.requires)
    if task.program=='place_run':
        source='arw'+task.key[2:]
        assert spec['source']==source and source in task.requires
        assert spec['parents']=={source:sha256((work/source/'spec.json').read_bytes()).hexdigest()}
        assert spec['cap']==32 and spec['backend']=='default_sdpa'
        assert spec['treatment']=='locations' and spec['dataset']=='mp' and len(spec['order'])==64
        assert spec['inputs']==8*task.blocks and spec['calls']==(128 if spec['smoke'] else 14280)
        assert spec['per_page']==768 and spec['prototypes']==16 and spec['epsilon']==1.e-6
        assert set(('place_design.py','place_pack.py','place_run.py','window_run.py'))<=spec['sources'].keys()
        if not spec['smoke']:assert {'plsm3','plsm7'}<=set(task.requires)
    if task.program=='window_run':
        phase='sm' if spec['smoke'] else 'eval'
        selector=task.key[:3] in ('aot','aow','aod')
        assert selector==spec['select'] and spec['cap']==32 and spec['backend']=='default_sdpa'
        assert len(spec['order'])==len(spec['donors'])==64 and spec['dataset']=='mp'
        deps=[spec['source'],'mpdev3','mppsm'+task.key[-1]]
        if spec['treatment']=='double':deps.append('mpp'+phase+'3')
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest() for k in deps}
        assert set(deps)<=set(task.requires)
        assert set(('window_run.py','window_design.py','window_proof.py','window_reader.py',
                    'window_selector.py','balanced_pack.py'))<=spec['sources'].keys()
        actions=spec['answers'] if not selector else spec['external']+spec['previews']
        stages={'aod':(33,6719),'aot':(34,3248),'aow':(4,1904),'arw':(16,7616),'art':(25,4264)}
        assert actions==stages[task.key[:3]][int(not spec['smoke'])]
    if task.program=='balanced_run':
        phase='sm' if spec['smoke'] else 'eval'
        deps=(spec['source'],'mpp'+phase+'3','pw'+phase+'3')
        assert spec['source']=='mpp'+phase+task.key[-1]
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest() for k in deps}
        assert spec['cap']==32 and spec['backend']=='default_sdpa' and spec['dataset']=='mp'
        shape=tuple(spec[k] for k in ('galleries','questions','unique','actions'))
        assert shape==((1,1,1,26) if spec['smoke'] else (184,834,831,7671))
        assert set(('balanced_design.py','balanced_pack.py','balanced_run.py','ordinary_proof3.py'))<=spec['sources'].keys()
        assert set(deps)<=set(task.requires)
    if task.program=='document_mix':
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest()
                                 for k in (p+task.key[2:] for p in ('pa','pw','mpp'))}
        assert spec['preview']==192 and spec['cap']==32 and spec['backend']=='default_sdpa'
        assert spec['questions']==(1 if spec['smoke'] else 834) and len(set(spec['procedures']))==12
        assert set(('document_mix_design.py','document_mix.py','ordinary_proof3.py'))<=spec['sources'].keys()
    if task.program=='suffix_run':
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest()
                                 for k in (spec['source'],spec['rank'],spec['retriever'],spec['layout_key'])}
        assert spec['orders']==['G','A','J'] and spec['widths']==[384] and spec['prefix']==123
        assert spec['backend']=='math' and spec['direct_backend']=='default_sdpa'
        assert spec['questions']==8*task.blocks and len(set(spec['direct']))==14
        assert set(('suffix_pack.py','suffix_design.py','suffix_run.py'))<=spec['sources'].keys()
    if task.program=='grid_run':
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest()
                                 for k in (spec['source'],spec['rank'],spec['retriever'],spec['layout_key'])}
        assert spec['orders']==['G','H','V','X'] and spec['widths']==[96,384]
        assert spec['backend']=='math' and spec['direct_backend']=='default_sdpa'
        assert spec['questions']==8*task.blocks
        assert set(('grid_pack.py','grid_design.py','grid_run.py'))<=spec['sources'].keys()
    if task.program in ('ri_run','ri_dual_run'):
        if task.program=='ri_dual_run':
            from . import score  # Initialize the same packaged program path as the grader.
            from ri_controls import original
            assert task.key=='rism7' and spec['smoke'] and spec['model']=='7b'
            original(spec)
        else:assert task.key!='rism7' and 'development_control' not in spec
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest()
                                 for k in (spec['source'],spec['rank'],spec['retriever'],spec['layout_key'])}
        assert spec['orders']==['SS','SG','SR','GS','GG','GR','RS','RG','RR'] and spec['widths']==[96,384]
        assert spec['backend']=='math' and spec['direct_backend']=='default_sdpa'
        assert spec['eps']==1e-6 and spec['prototypes']==16 and spec['questions']==16*task.blocks
        assert set(('ri_pack.py','ri_design.py','ri_run.py'))<=spec['sources'].keys()
    if task.program in ('mixed_run','mixed_dual_run'):
        if task.program=='mixed_dual_run':
            assert task.key=='mxsm7' and spec['model']=='7b' and spec['smoke'] is True
            assert spec['development_control']=='mixed_7b_matched_math' and len(spec['diagnostic'])==64
            assert {'mixed_dual_run.py','mixed_dual.py','mixed_controls.py','mixed_diagnosis.py'}<=spec['sources'].keys()
        else:assert task.key!='mxsm7' and 'development_control' not in spec
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest()
                                 for k in (spec['source'],spec['rank'],spec['retriever'])}
        assert spec['orders']==['SS','SG','GS','GG'] and spec['widths']==[96,384]
        assert spec['backend']=='math' and spec['direct_backend']=='default_sdpa'
        assert set(('mixed_pack.py','mixed_design.py','mixed_run.py'))<=spec['sources'].keys()
    if task.program=='partner_run':
        assert task.key in ('dupsm3','duptrain3') and spec['questions']==0 and spec['images']==2*task.blocks
        assert spec['dtype']=='bfloat16' and spec['grid']==[1,48,32] and spec['backend']=='sdpa'
        assert spec['modes']==['partner','slots','layout'] and 'partner_run.py' in spec['sources']
        assert spec['source']==('ezsm3' if spec['smoke'] else 'eztrain3')
        assert spec['versions']==json.loads((work/spec['source']/'spec.json').read_bytes())['versions']
    if task.program=='encoding_run':
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest()
                                 for k in (spec['source'],spec['retriever'])}
        assert spec['modes']==(['saliency','spatial'] if task.model=='3b' else ['saliency'])
        assert 'encoding_run.py' in spec['sources']
    if task.program=='page_onset_run':
        assert task.key in ('posms','posm7','poevals','poeval7') and spec['source']=='mpp'+task.key[2:]
        assert spec['treatment']=='page-onset' and spec['backend']=='math' and spec['cap']==32
        assert spec['initial'] is True and spec['reader_reduced'] is spec['tf32'] is False
        assert spec['distinct']==(1 if spec['smoke'] else 831)
        assert spec['questions']==(1 if spec['smoke'] else 834)
        assert spec['per_page']==(405 if task.model=='smol2' else 768)
        assert spec['settings']==[[a,k,s] for a in "PQ" for k in (48,192,336) for s in (48,192,336)]
        assert {'page_onset_run.py','page_onset_design.py','page_onset_grid.py','page_onset_replay.py'}<=spec['sources'].keys()
        assert {f.name for f in path.glob('*.log')}=={f'{j:04d}.log' for j in range(task.blocks)}
        for i in range(task.blocks):
            f=path/f'{i:04d}.json'
            assert json.loads(f.read_bytes())['log']==sha256(f.with_suffix('.log').read_bytes()).hexdigest()
    if task.program=='neutral_page_run':
        assert task.key in ('npsms','npsm7','npevals','npeval7') and spec['source']=='mpp'+task.key[2:]
        assert spec['treatment']=='neutral-page' and spec['backend']=='math' and spec['cap']==32
        assert spec['initial'] is True and spec['reader_reduced'] is spec['tf32'] is False
        assert spec['distinct']==(1 if spec['smoke'] else 831)
        assert spec['questions']==(1 if spec['smoke'] else 834)
        assert spec['per_page']==(405 if task.model=='smol2' else 768)
        rows=[]
        for l,r in ((48,336),(96,288)):
            rows.extend([[l,l,l],[l,192,192],[l,192,l],[192,192,l],[192,192,192],
                         [192,192,r],[r,192,r],[r,192,192],[r,r,r]])
        assert spec['settings']==rows
        assert {'neutral_page_run.py','neutral_page_design.py','neutral_page_grid.py','neutral_page_replay.py'}<=spec['sources'].keys()
        assert {f.name for f in path.glob('*.log')}=={f'{j:04d}.log' for j in range(task.blocks)}
        for i in range(task.blocks):
            f=path/f'{i:04d}.json'
            assert json.loads(f.read_bytes())['log']==sha256(f.with_suffix('.log').read_bytes()).hexdigest()
    if task.program=='hard_page_run':
        assert task.key in ('hpsms','hpsm7','hpevals','hpeval7') and spec['source']=='mpp'+task.key[2:]
        assert spec['treatment']=='hard-page' and spec['backend']=='math' and spec['cap']==32
        assert spec['initial'] is True and spec['reader_reduced'] is spec['tf32'] is False
        assert spec['distinct']==(1 if spec['smoke'] else 831)
        assert spec['questions']==(1 if spec['smoke'] else 834)
        assert spec['per_page']==(405 if task.model=='smol2' else 768)
        rows=[(1,1,1),(4,4,0),(1,4,0),(1,1,0),(4,4,4),(7,7,8),(7,4,8),(4,4,8),(7,7,7),
              (1,1,1),(0,0,0),(1,4,1),(4,4,1),(4,4,4),(4,4,7),(7,4,7),(8,8,8),(7,7,7)]
        assert spec['settings']==[[48*x for x in r] for r in rows]
        assert {'hard_page_run.py','hard_page_design.py','hard_page_grid.py','hard_page_replay.py'}<=spec['sources'].keys()
        assert {f.name for f in path.glob('*.log')}=={f'{j:04d}.log' for j in range(task.blocks)}
        for i in range(task.blocks):
            f=path/f'{i:04d}.json'
            assert json.loads(f.read_bytes())['log']==sha256(f.with_suffix('.log').read_bytes()).hexdigest()
    if task.program=='onset_run':
        assert task.key in ('oism3','oitrain3') and spec['source']=='rk'+task.key[2:]
        assert spec['treatment']=='onset' and spec['backend']=='math' and spec['cap']==24
        assert spec['initial'] is True and spec['reader_reduced'] is spec['tf32'] is False
        assert spec['questions']==8*task.blocks and spec['retriever']==spec['source']
        assert spec['parents']=={spec['source']:spec['origin']}
        assert {'onset_run.py','onset_spec.py','onset_grid.py','onset_reference.py'}<=spec['sources'].keys()
        assert [(u['k'],u['total'],u['slot']) for u in spec['settings']]==[
            (96,384,0),(96,384,1),(96,96,0),(96,96,1),(384,384,0),(384,384,1)]
    if task.program in ('tail_run','accum_run'):
        extended=task.program=='accum_run'
        assert spec['questions']==8*task.blocks and spec['source']=='rk'+task.key[3 if extended else 4:]
        assert spec['treatment']==('reduction_off' if extended else 'histories')
        assert spec['backend']=='math' and spec['cap']==24
        if extended:
            assert spec['initial'] is True and spec['reader_reduced'] is spec['tf32'] is False
            assert {'accum_run.py','split_reference.py','operand_diagnostic.py'}<=spec['sources'].keys()
        assert spec['retriever']==spec['source'][:-1]+'3'
        assert spec['parents']=={k:sha256((work/k/'spec.json').read_bytes()).hexdigest()
                                 for k in (spec['source'],spec['retriever'])}
        assert [a['k'] for a in spec['settings']]==[96,384]
        assert {'tail_run.py','tail_checks.py','tail_reader.py','tail_design.py'}<=spec['sources'].keys()
        assert {f.name for f in path.glob('*.log')}=={f'{j:04d}.log' for j in range(task.blocks)}
    if task.program=='strength_math':
        assert task.key=='skysm7' and spec['development_control']=='matched_math_and_default'
        assert 'strength_math.py' in spec['sources']
    if task.program=='edge_run':
        if '--screen' in task.options:
            parent=task.options[task.options.index('--screen')+1]
            assert spec['screen']==parent and parent in task.requires
            p=work/parent
            assert spec['sealed']==sha256((p/'spec.json').read_bytes()).hexdigest()
            assert spec['blocks_sha']==[sha256((p/f'{i:04d}.json').read_bytes()).hexdigest() for i in range(task.blocks)]
            prior=json.loads((p/'spec.json').read_bytes())
            assert set(spec)-set(prior)=={'screen','sealed','blocks_sha'} and all(spec[k]==v for k,v in prior.items())
        else:
            assert 'screen' not in spec
    files = sorted(path.glob('*.json'))
    expected = {'spec.json'} | {f'{j:04d}.json' for j in range(task.blocks)}
    if task.program in ('neighbor_search','neighbor_retest','neighbor_widths','neighbor_both','neighbor_full'):
        for m,seals in spec['archive'].items():
            base=work/(spec['source'][:-1]+m[0])
            for label,f in [('spec','spec.json'),('group',f"{spec['offset']:04d}.json")]:
                assert seals[label]==sha256((base/f).read_bytes()).hexdigest()
        if task.program=='neighbor_full':
            entries=spec['locked']
            assert [e['source'] for e in entries]==['wtretest3','wtjoint3']
            expected={'spec.json'}
            for i,e in enumerate(entries):
                assert e['source'] in task.requires
                f=work/e['source']/'spec.json'
                assert e['origin_hash']==sha256(f.read_bytes()).hexdigest()
                assert e['permutations']==json.loads(f.read_bytes())['permutations']
                n=770-int(e['sides'][0]!=e['sides'][1])
                expected|={f'{i}{j}{k:02d}.json' for j in (0,1) for k in range((n+31)//32)}
        elif task.program=='neighbor_search':
            n=1 if spec['smoke'] else 72
            assert len(spec['contexts'])==n
            expected={'spec.json','discovery.json'}|{f'{i:04d}.json' for i in range(n)}
            discovery=json.loads((path/'discovery.json').read_bytes())
            assert discovery['digests']==[sha256((path/f'{i:04d}.json').read_bytes()).hexdigest() for i in range(n)]
        else:
            expected={'spec.json','checks0.json','checks1.json'}|{f'{i:04d}.json' for i in range(8)}
            if task.program=='neighbor_widths':
                expected={'spec.json','0000.json','0001.json'}
                assert 'wtretest3' in task.requires
                assert spec['verification']==sha256((work/'wtretest3'/'spec.json').read_bytes()).hexdigest()
            elif task.program=='neighbor_both':
                expected.add('joint.json')
                assert spec['joint']==sha256((path/'joint.json').read_bytes()).hexdigest()
            assert spec['search'] in task.requires
            assert spec['seal']==sha256((work/spec['search']/'discovery.json').read_bytes()).hexdigest()
            assert spec['parent']==sha256((work/spec['search']/'spec.json').read_bytes()).hexdigest()
    if {f.name for f in files}!=expected:
        raise ValueError('unexpected output set for '+task.key)
    return {f.name:sha256(f.read_bytes()).hexdigest() for f in files}


def execute(tasks,work):
    if any(t.program=='tail_run' for t in tasks):
        raise ValueError('original calibration closed after a failed 7B control')
    if any(t.program=='accum_run' and t.split=='train' for t in tasks):
        from .acc_check import DATA
        if not all((DATA/('acctrain'+m+'.json.gz')).is_file() for m in '37'):
            raise ValueError('no complete paired panel in this archive')
    groups = sorted({v for t in tasks for v in (*t.data.split('+'),t.model)})
    check_inputs(work,groups)
    for category in groups:
        for op in INDEX.get(category,()):
            folder = OUTPUT[op[0]]
            f = work/folder/'index.json'
            marker = work/('.'+folder+'.sha256')
            if not marker.is_file() or sha256(f.read_bytes()).hexdigest()!=marker.read_text().strip():
                raise ValueError('index required for '+category)
    for task in tasks:
        stamp = work/('.'+task.key+'.json')
        if stamp.exists():
            if checked(task,work)!=json.loads(stamp.read_bytes()):
                raise ValueError('archived outputs changed for '+task.key)
            if task.program=="matched_dose_run":
                from .matched_dose_evidence import require
                require(work,task.key,tokens=False)
            print('Reusing checked job',task.key)
            continue
        if (work/task.key).exists():
            raise FileExistsError('found outputs without completion seal '+task.key)
        if task.key in ('cheval3','cheval7'):
            from .channel_history import report as channel_history
            for m in '37':
                channel_history(work,m)
        if task.key=='cptrain3':
            from .cue_scores import generate as check_cues, gate
            gate(check_cues(work,'cpsm3')[1])
        if task.key in ('ritrain3','ritrain7'):
            from .ri_dual_checks import require_both
            require_both(work)
        if task.program=='accum_run' and task.split=='train':
            from .acc_check import recover
            for stage in ('accsm3','accsm7'):
                recover(work,stage)
        if task.program=="mass11_run":
            from .mass11_prepare import prepare_mass11
            prepare_mass11(work)
            if task.key=="sweval7":
                from .mass11_check import recover
                recover(work,"swsm7")
        if task.program=="matched_s_run":
            from .matched_s_prepare import prepare_matched_s
            prepare_matched_s(work)
            if task.key=="mseval7":
                from .matched_s_check import recover
                recover(work,"mssm7")
        if task.program=="hard_photo_run":
            from .hard_photo_prepare import prepare_hard_photo
            prepare_hard_photo(work)
            if task.key=="hfeval7":
                from .hard_photo_check import recover
                recover(work,"hfsm7")
        if task.program=="split_weights_run":
            from .split_weights_prepare import prepare_split_weights
            prepare_split_weights(work)
            if task.key=="tweval7":
                from .split_weights_check import recover
                recover(work,"twsm7")
        if task.program=="ordinary_suffix_run":
            from .ordinary_suffix_prepare import prepare_ordinary_suffix
            prepare_ordinary_suffix(work)
            if task.key=="oseval7":
                from .ordinary_suffix_check import recover
                recover(work,"ossm7")
        if task.program=="matched_dose_run":
            from .matched_dose_prepare import prepare_matched_dose
            from shutil import disk_usage
            if disk_usage(work).free < 6442450944:
                raise ValueError("matched-dose reruns need at least 6 GiB free")
            prepare_matched_dose(work)
            if task.key=="dseval7":
                from .matched_dose import verify as verify_dose
                verify_dose(work,"dsdev7")
        if task.program=="fill8_run":
            from .fill8_prepare import prepare_fill8
            prepare_fill8(work)
            if task.key=="fppair7":
                from .fill8_check import recover
                recover(work,"fpsm7")
        if task.program=="factor_run":
            from .factor_prepare import prepare_factor
            prepare_factor(work)
            if task.key=="fxtext7":
                from .factor_check import recover
                recover(work,"fxsm7")
        if task.program=="hint_run":
            from .hint_prepare import prepare_hint
            prepare_hint(work)
            if task.key=="hteval7":
                from .hint_check import recover
                recover(work,"htsm7")
        if task.key in ('qrseen7','qrnew7'):
            from .prefix_role_check import recover
            recover(work,'qrsm7')
        if task.key in ('fmseen7','fmnew7'):
            from .photo_match_check import recover
            recover(work,'fmsm7')
        if task.key in ('poeval7','poevals'):
            from .page_onset_check import recover
            for calibration in ('posms','posm7'):recover(work,calibration)
        if task.key in ('npeval7','npevals'):
            from .neutral_page_check import recover
            for calibration in ('npsms','npsm7'):recover(work,calibration)
        if task.key in ('hpeval7','hpevals'):
            from .hard_page_check import recover
            for calibration in ('hpsms','hpsm7'):recover(work,calibration)
        if task.key=='oitrain3':
            from .onset_check import recover
            recover(work,'oism3')
        print('Running',task.key,flush=True)
        if task.program=="matched_dose_run":
            from .matched_dose_evidence import run_worker
            run_worker(task,work)
        else:
            subprocess.run([sys.executable,'-B','-u',*task.command()],
                           env=environment(),cwd=work,check=True,timeout={'cpsm3':540,'cptrain3':2700,'rism7':600,'chsm3':240,'chsm7':240,
                                                                      'twsm7':598,'tweval7':7198,
                                                                      'ossm7':598,'oseval7':7198}.get(task.key))
        outputs = checked(task,work)
        with stamp.open('x') as stream:
            json.dump(outputs,stream,indent=2,sort_keys=True)


def main():
    check_modules()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names',nargs='*')
    p.add_argument('--run',action='store_true',help='execute on a CUDA machine with cached assets')
    p.add_argument('--work',type=Path,default=Path('work'))
    args = p.parse_args()
    if not args.names:
        print('Named targets')
        print(' '.join(sorted(registry())))
        return
    tasks = plan(args.names)
    groups = sorted({v for task in tasks for v in (*task.data.split('+'),task.model)})
    print('Required inputs',*groups)
    for task in tasks:
        print(task.key,task.blocks,'blocks',shlex.join(['python','-B',*task.command()]))
    if args.run:
        os.umask(0o077)
        execute(tasks,prepare(args.work))

if __name__=='__main__':
    main()
