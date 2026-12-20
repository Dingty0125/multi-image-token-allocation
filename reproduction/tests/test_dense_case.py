"""Synthetic unit tests for the selected-request protocol, without model outputs."""
import json
import unittest

from rerun.dense_check import design,study,sequence,rules,formula,verify_token,Classes


def result(q,correct,original):
    a=int(correct)
    return [*q,a,a,1-a,a,None if original else a,7,0,0,None if original else 0]


def fixture():
    """Both winners recover at the chosen splits, no other success."""
    data=dict(columns=list(study.COLS),slot=1,ordinal=1257,group=157,same_total=False,runs={})
    for label in ("original","repeat","singleton","nine"):
        series=data["runs"][label]={}
        for k in (96,384):
            t=study.names(k)
            if label in study.LAYOUTS:
                domain=design.choices(k)
            else:
                widths=(48,336) if label=="original" else [j for j in study.OLD if j!=192]
                domain=[t["B"]]+[q for j in widths for q in ((k//2,j),(k*j//384,192),(k*j//384,j))]
            yes={t["O"],t["C" if k==96 else "M"]}
            series[str(k)]=[result(q,q in yes,label=="original") for q in domain]
    return data


def find(data,label,k,r,s):
    return next(q for q in data["runs"][label][str(k)] if q[:2]==[r,s])


class DenseGrid(unittest.TestCase):
    def test_order(self):
        for sm in (True,False):
            pairs=design.plan(sm)
            self.assertEqual([v['layout'] for v in pairs],['singleton']*2+['nine']*2)
            for p in pairs:
                k=p["k"]
                packs=p['batches']
                self.assertEqual(json.loads(json.dumps(packs)),sequence(k,p['layout'],sm))
                for z in packs:
                    for d in (0,1):
                        ph=design.physical(k,d,z)
                        self.assertEqual(ph,rules(k,d,z))
            self.assertEqual(sum(len(p) for x in pairs for p in x['batches']),60 if sm else 2654)

    def test_orientation(self):
        for k in (96,384):
            self.assertEqual(design.physical(k,1,[(7*k//8,336)]),([k//8],[[0,48,336]],1))
            self.assertEqual(design.physical(k,0,[(7*k//8,336)]),([7*k//8],[[0,336,48]],1))
            self.assertEqual(design.physical(k,1,[(k//2,0)])[1],[[0,384,0]])
            packs=design.packs(k,"nine",False)
            counts,recipe,n=design.physical(k,1,packs[0])
            self.assertEqual(counts,[k//2]*9)
            self.assertEqual([v[0] for v in recipe],[0]*9)
            self.assertEqual(n,1)
            bad=[packs[0][0],*packs[0][:-1]]
            with self.assertRaises(AssertionError):design.physical(k,1,bad)
        weights=[[0.]*384]*2
        self.assertEqual(design.masks(96,design.order(weights),[1])[0],[0,*range(384,479)])

    def test_missing_or_duplicate(self):
        for change in ('missing','b','swapped'):
            x=fixture()
            rows=x['runs']['nine']['96']
            if change=='missing':rows.pop()
            if change=='b':rows[2]=rows[0]
            if change=='swapped':rows[1],rows[2]=rows[2],rows[1]
            with self.assertRaises(AssertionError):study.analyze(x)

    def test_flags(self):
        x=fixture()
        p=study.analyze(x)['grades']['amount']
        self.assertTrue(p['patterns']['singleton']['clear_switch'])
        self.assertEqual(p['nine']['positive']['forced'],'no opposing success')
        # The old winner stays successful but an unmeasured tie becomes free.
        find(x,'nine',96,48,59)[10]=1
        p=study.analyze(x)['grades']['amount']
        self.assertEqual(p['nine']['positive']['forced'],'unresolved')
        self.assertEqual(p['singleton']['positive']['forced'],'no opposing success')
        # Freeing B alone invalidates a forced precondition.
        q=find(x,'singleton',384,192,192)
        q[10]=q[9]=1
        p=study.analyze(x)['grades']['amount']
        self.assertFalse(p['patterns']['singleton']['clear_controls'])
        self.assertEqual(p['singleton']['positive']['forced'],'unresolved')

    def test_suppression(self):
        x=fixture()
        find(x,'singleton',96,48,0)[:]=result([48,0],True,False)
        p=study.analyze(x)['grades']['union']
        self.assertEqual(p['singleton']['positive']['success'],[])
        self.assertEqual(p['singleton']['suppression_included']['missed'],[[96,0]])
        self.assertEqual(p['suppression_included']['success'],[])
        find(x,'nine',96,48,0)[:]=result([48,0],True,False)
        p=study.analyze(x)['grades']['union']
        self.assertEqual(p['suppression_included']['success'],[[96,0]])

    def test_nearest_fractions(self):
        x=fixture()
        for m in (1,95,177,207,383):
            find(x,"nine",384,m,192)[:]=result([m,192],True,False)
        z=study.analyze(x)['grades']['amount']['nine']
        self.assertEqual(z['positive']['forced'],'opposing success')
        q=z['widths']['384']['C']
        self.assertEqual(q['nearest'],[177,207])
        self.assertEqual(q['left'],[177])
        self.assertEqual(q['right'],[207])
        self.assertEqual(q['subsets']['extreme']['success'],[1,383])
        self.assertEqual(sum(len(v) for v in z['widths']['384']['matched'].values()),383)
        find(x,"nine",384,48,192)[:]=result([48,192],True,False)
        z=study.analyze(x)['grades']['amount']['nine']['positive']
        self.assertEqual(z['replay_discrepancy'],[[384,48]])
        self.assertFalse(z['historical_failure_set_retained'])
        self.assertEqual(z['missed'],[])

    def test_tokens_and_format(self):
        eos=[9]
        row=dict(pred='12.0',generated=24,capped=False,tokens=[1]*23+[9],margin=1.,gaps=[1.]*23+[0.])
        verify_token(row,eos)
        u=Classes(dict(pair=[{'totals':['10']},{'totals':['12.00']}],t={'eos':eos}))
        code=u.row(48,1,row)
        self.assertEqual(code[2:5],[1,0,0])
        self.assertEqual(code[-3:],[0,0,1])
        row.update(capped=True,tokens=[1]*24)
        verify_token(row,eos)
        self.assertEqual(u.row(48,1,row)[8],1)
        for update in (dict(capped=False),dict(tokens=[9]*24),dict(gaps=[float('nan')]*24)):
            with self.assertRaises(AssertionError):verify_token({**row,**update},eos)

    def test_projection(self):
        runs={(i,s,k):[.2,.3] for i in (0,1) for s in study.LAYOUTS for k in study.WIDTHS}
        start=formula(runs,130,185)
        self.assertTrue(start['eligible'])
        self.assertEqual(start['projection'],893)
        runs[1,'singleton',384]=[1.,2.]
        self.assertFalse(formula(runs,130,185)['eligible'])



class ProgressChecks(unittest.TestCase):
    def test_partial(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from rerun import dense_check as dc
        with TemporaryDirectory() as name:
            root=Path(name)
            out=root/'dlsm3'
            out.mkdir()
            (out/'spec.json').write_text('{}')
            group=design.plan(True)[0]
            with self.assertRaises(InterruptedError):
                with design.Progress(out) as j:
                    j.begin(1,group,0)
                    j.mark('forward',output={'trace':[1,2]})
                    j.mark('accepted')
                    j.begin(1,group,1)
                    j.mark('reverse-start')
                    raise InterruptedError
            path=root/'dlsm3.progress.jsonl'
            raw=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(raw[2]['output'],{'trace':[1,2]})
            self.assertEqual(raw[-1],dict(phase='failed',during='reverse-start',
                 error='InterruptedError',where=dict(orientation=1,k=96,layout='singleton',batch=1)))
            with self.assertRaises(FileExistsError):design.Progress(out)
            with patch.object(dc,'histories',return_value={}),patch.object(dc,'check_modules'):
                with self.assertRaises(AssertionError):dc.verify_run(root,True)

    def test_timing(self):
        from rerun.dense_check import admission
        runs={(i,label,k):[.69] for i in range(2)
              for label in design.LAYOUTS for k in (96,384)}
        gate=admission(dict(setup=115,seconds=210),runs,259.99)
        self.assertEqual((gate['setup'],gate['charged'],gate['projection'],gate['left']),
                         (165,260,2166,2140))
        self.assertFalse(gate['eligible'] or gate['launchable'])
        edge=admission(dict(setup=115,seconds=210),runs,247.)
        self.assertTrue(edge['eligible'])
        self.assertEqual(edge['projection'],edge['left'])
        self.assertFalse(edge['launchable'])
        with self.assertRaises(AssertionError):
            admission(dict(setup=115,seconds=210),runs,209.999)


if __name__=='__main__':unittest.main()
