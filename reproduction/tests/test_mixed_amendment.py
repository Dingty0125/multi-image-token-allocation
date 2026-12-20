"""Pure CPU fault injections for the scoped matched-backend gate."""
import copy,sys,unittest
from pathlib import Path
from rerun.inputs import HERE
sys.path.insert(0,str(HERE/'programs'))
import mixed_controls as rules
try:import numpy
except ImportError:numpy=None


def fixture():
    spec=dict(model='7b',dataset='cord',questions=8,blocks=1,smoke=True,split='dev',source='ezsm7',
              development_control=rules.CONTROL,direct_backend='default_sdpa',backend='math',eos=[91],
              versions={},parents={},sources={n:None for n in rules.EXTRA})
    diag=dict(sources={rules.EXTRA[0]:None},parents={},versions={},records=[])
    for point in rules.COORDS:
        keys=dict(zip(('f','j','k','tag'),point))
        row=dict(**keys,tests={},x='2'*64,positions='3'*64,
                 hashes={k:format(i+1,'064x') for i,k in enumerate(rules.REFS)})
        for name in rules.REFS[1:]:
            out=[]
            for i in range(3):
                coord=(*point,i)
                cos=.98 if coord in rules.INITIAL_FAILURES.get(name,()) else .99998
                first=[14+i,14+i+int(coord in rules.INITIAL_FIRST[name])]
                out.append(dict(cos=cos,max_abs=1.,first=first))
            row['tests']['split-'+name]=out
        diag['records'].append(row)
    spec['diagnostic']=rules.digest(diag)
    return spec,diag


def generation(first):
    return dict(tokens=[first,91],gaps=[1.,0.],pred=str(first),margin=1.,generated=2,capped=False)


def batch(tokens,seq):
    return dict(answers=[generation(t) for t in tokens],check=dict(rows=len(tokens),length=seq))


def info(n,x,y):
    return dict(rows=n,before=x,after=x,math=y,repetitions=2)


def fake_level(key,ref):
    from fraction_design import schedule
    k=key[2]
    shift=3*('SS','SG','GS','GG').index(key[3])
    seq=810-768+k
    cfg=dict(k=k,schedule=schedule(384,k))
    plan=cfg['schedule']
    evidence=rules.context(ref)
    inputs=plan['outputs']
    counts=[[plan['sizes'][i],k-plan['sizes'][i]] for i,_,_ in inputs]
    outputs=[generation(14+n//3) for n in range(len(inputs))]
    check=dict(cut=k+18,seq=seq,layers=28,verified=56,steps=2,hooks=56,active=counts)
    back=dict(answers=outputs[::-1],check=dict(check,active=counts[::-1]))
    pointers=evidence['hashes']
    step=dict(kv=3*(k+18)*57344,outputs=outputs,check=check,evidence=evidence,
              replayed=info(3,pointers['triple'],pointers['three_math']))
    ids=lambda name:[r['first'][1] for r in evidence['tests'][name]]
    for field,path in [('anchors','triple'),('combined','combined'),('three_math','three_math'),
                        ('combined_math','combined_math')]:
        step[field]=rules.contract(evidence,path)
    step['anchors'].update(direct=batch(ids('triple'),seq),reverse=back)
    step['three_math'].update(direct=batch(ids('three_math'),seq))
    n=16 if k==96 else 14
    level=dict(k=k,replayed=info(n,'1'*64,'2'*64))
    for field,tag in [('direct','combined'),('math','combined_math')]:
        whole=[17]*n
        whole[shift:shift+3]=ids(tag)
        level[field]=batch(whole,seq)
    return level,step,cfg,slice(shift,shift+3)


class TestGate(unittest.TestCase):
    def test_grid(self):
        spec,d=fixture()
        self.assertEqual(len(rules.preflight(spec,d)),64)
        for name,v in (('model','3b'),('source','eztrain7'),('split','train'),('smoke',False),
                       ('development_control','other'),('direct_backend','math'),('questions',1488)):
            with self.assertRaises(AssertionError):rules.preflight(dict(spec,**{name:v}),d)

    def test_first_choices_and_cosines(self):
        spec,d=fixture()
        for name,ix,obj in [('combined',0,dict(cos=.99)),('triple',1,dict(cos=.98,first=[15,41])),
                             ('combined_math',1,dict(cos=.99)),('three_math',0,dict(first=[14,89])),
                             ('combined',0,dict(cos=float('nan'))),('three_math',0,dict(max_abs=-1.))]:
            item=copy.deepcopy(d['records'][0])
            item['tests']['split-'+name][ix].update(obj)
            trial=copy.deepcopy(d)
            trial['records'][0]=item
            if obj.get('cos',0)==obj.get('cos',0):
                with self.assertRaises(AssertionError):
                    rules.preflight(dict(spec,diagnostic=rules.digest(trial)),trial)
            else:
                with self.assertRaises(AssertionError):rules.context(item)

    def test_order_and_reference(self):
        spec,d=fixture()
        a=d['records'][5]
        b=copy.deepcopy(rules.context(a))
        b['positions']='4'*64
        with self.assertRaises(AssertionError):rules.require_match(b,a,rules.COORDS[5])
        for n in rules.REFS:
            b=copy.deepcopy(rules.context(a))
            b['hashes'][n]='b'*64
            with self.assertRaises(AssertionError):rules.require_match(b,a,rules.COORDS[5])
        d['records'][5],d['records'][6]=d['records'][6],d['records'][5]
        with self.assertRaises(AssertionError):rules.preflight(dict(spec,diagnostic=rules.digest(d)),d)


@unittest.skipIf(numpy is None,'numerical dependencies required for raw rerun modules')
class TestFull(unittest.TestCase):
    @staticmethod
    def apply(tamper=None):
        from collections import Counter
        from rerun import mixed_dual_checks as q
        s,d=fixture()
        stats=dict(official=8,misses=0,replay_drift=dict(rows=168,trace=0),
                   triple=Counter(),combined=Counter(),exceptions=[])
        refs=q.development(s,'mxsm7',dict(diagnostic=d),stats)
        grade=lambda r:(r,int(r=='14'),int(r=='14'))
        for coord,ref in refs.items():
            level,step,cfg,ix=fake_level(coord,ref)
            if tamper is not None:tamper(level,step)
            if coord[-1]=='SS':
                n=len(level['direct']['answers'])
                q.supplement(s,level,n,810-768+coord[2],grade,stats)
            q.verify_bank(s,level,step,cfg,810,stats,list(coord),ix,grade,ref)
        assert q.decision(stats) is False
        return stats

    def test_rejects_disabled_checks(self):
        import subprocess
        probe="""from rerun.mixed import generate
from rerun.mixed_dual_checks import decision
for call in (lambda:generate(None,'mxsm7'),lambda:decision({})):
    try:call()
    except RuntimeError as e:
        if 'assertions enabled' not in str(e):raise
    else:raise ValueError('unchecked decision')
"""
        subprocess.run([sys.executable,'-B','-O','-c',probe],cwd=HERE.parent,check=True)

    def test_four_references(self):
        t=self.apply()
        self.assertTrue(t['matched_control_pass'])
        self.assertFalse(t['registered_default_pass'])
        self.assertEqual(len(t['low']),2)
        self.assertEqual(t['effects']['combined_defaults_math']['pairs'],240)
        self.assertEqual(t['effects']['sole_defaults_math']['pairs'],48)

    def test_bad_trace(self):
        for tamper in (
            lambda x,y:x['replayed'].update(after='b'*64),
            lambda x,y:y['anchors']['reverse']['answers'][0]['tokens'].__setitem__(0,51),
            lambda x,y:y['three_math']['direct']['answers'][0]['tokens'].__setitem__(0,51),
            lambda x,y:y['anchors']['cos'].__setitem__(0,.94),
            lambda x,y:y['combined_math']['cos'].__setitem__(0,1.),
            lambda x,y:x['direct']['answers'][0]['tokens'].__setitem__(0,51),
            lambda x,y:y['check'].update(hooks=1),
            lambda x,y:y['replayed'].update(math='e'*64),
        ):
            with self.assertRaises(AssertionError):self.apply(tamper)

