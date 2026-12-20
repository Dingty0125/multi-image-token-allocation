from pathlib import Path
import json
import math
import subprocess
import sys
import tempfile
import unittest
from analysis import choices as c
from rerun.choices import strip


class Traps(dict):
    def __getitem__(self,key):
        if key not in self:raise AssertionError('used an unlisted field '+str(key))
        return super().__getitem__(key)


class Rebuild(unittest.TestCase):
    def test_polarity(self):
        for u,v in [(1,0),(-2,1),(-5,-5)]:
            self.assertEqual(c.direction([u,v],False),int(v>u))
            self.assertEqual(c.direction([u,v],True),int(u>v))
        for p in [(math.inf,1),(1,math.nan),(2,False),(2,),(2,3,4)]:
            with self.assertRaises(ValueError):c.direction(p,True)
        with self.assertRaises(ValueError):c.direction([0,1],0)

    def test_no_label_access(self):
        p=[Traps(neg=v,name=k) for k in 'AB' for v in (False,True)]
        o=[Traps(prompts=p,signals=Traps(A=0,B=1)),Traps(prompts=p,signals=Traps(A=2,B=3))]
        self.assertEqual(strip(Traps(orders=o)),list(range(4)))
        p[0]['neg']=True
        with self.assertRaises(AssertionError):strip(Traps(orders=o))

    def test_choices_with_no_other_files(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for f in ['preview.json.gz','cue_scores.json.gz']:
                (root/f).write_bytes((c.DATA/f).read_bytes())
            original=c.decide(root)
            self.assertEqual(sum(len(x) for x,y in original.values()),5074)
            self.assertEqual(sum(y for x,y in original.values()),4)
            self.assertEqual(c.decide(),original)
            cmd=[sys.executable,'-B','-S','-m','analysis.choices','--decisions-only','--data',str(root)]
            self.assertEqual(json.loads(subprocess.check_output(cmd,cwd=c.DATA.parent)),
                             {k:r for k,(r,t) in original.items()})
            with self.assertRaises(ValueError):c.audit(original,root)

    def test_selected_record_uses_original_choice(self):
        picks=c.decide()['rktrain3'][0]
        record=c.load(c.DATA/'receipts/dense-case.json.gz')
        c.selected_record(picks,record)
        self.assertIn('receipts/dense-case',c.audit(c.decide())['rktrain3']['records'])
        for edits in [dict(ordinal=-1),dict(ordinal=1256),dict(group=158),
                      dict(slot=1-record['slot']),dict(slot=True)]:
            with self.subTest(edit=edits), self.assertRaises(ValueError):
                c.selected_record(picks,{**record,**edits})
        altered=picks.copy()
        altered[record['ordinal']]=1-record['slot']
        with self.assertRaises(ValueError):c.selected_record(altered,record)

    def test_all_tables(self):
        reconstructed=c.decide()
        report=c.audit(reconstructed)
        self.assertEqual(set(report),set(c.NAMES)|{'pages'})
        self.assertEqual(report['pages']['hits'],708)
        self.assertEqual(report['rktrain3']['misses'],16)
        self.assertEqual(report['pceval7']['different_from_3b'],12)
        self.assertEqual(report['pheval7']['different_from_3b'],88)
        found={f for obj in report.values() for f in obj['records']}
        for d in ['grids','ordinary','rates','limits','receipts','strength','page_onset']:
            for p in (c.DATA/d).glob('*.json.gz'):
                key=d+'/'+p.name.split('.')[0]
                self.assertIn(key,found)
        self.assertIn('receipts/oitrain3',report['rktrain3']['records'])
        for name in ('poeval7','poevals'):
            self.assertIn('page_onset/'+name,report['pages']['records'])
        a,b=reconstructed['pages']
        a[8]=1-a[8]
        with self.assertRaisesRegex(ValueError,'mismatch'):c.audit(reconstructed)

    def test_annotation_is_posthoc(self):
        picks=[0,1,0,0]
        a=[dict(slot=d,annotated=d) for d in picks]
        b=[dict(slot=d,annotated=1-d) for d in picks]
        self.assertEqual(c.compare(picks,a),4)
        self.assertEqual(c.compare(picks,b),0)
        self.assertEqual(picks,[0,1,0,0])
