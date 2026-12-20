"""Verify the temporal and grade identities without a model."""
from copy import deepcopy
from dataclasses import asdict
import unittest
from analysis import audit_timing as a
from controls.paired_sign import SignAudit


def fixture(n=40):
    ts=[SignAudit(n),SignAudit(n)]
    rows=[]
    for i in range(n):
        views=[dict(total=24,joint=7,audit=8,context=9)]*2
        times=dict(total=66,features=10,grade=4,resumed=0,elapsed=(i+1)*83,peak=102,setup=3)
        scores=[-8,4]
        for t,v in zip(ts,scores):
            if t.decision is None:t.observe(v)
        rows.append(dict(step=i+1,views=views,times=times,net=scores,
                         decisions=[asdict(t.decision) if t.decision else None for t in ts]))
    return rows


def request(j,f):
    base=dict(length=[5]*14,score=[0]*14,exact=[0]*14,fail=[0]*14,tie=[0]*14,cap=[0]*14)
    return dict(prompt=j,display=f,slot=1,annotated=f^(j//2)^(j%2),old=base,
                new=dict(deepcopy(base),any_tie=[0]*14),text=[0]*14,value=[0]*14)


class TimeTests(unittest.TestCase):
    def test_charge(self):
        data=fixture()
        z=a.stream(data)
        self.assertTrue(z['continuous'])
        self.assertEqual(z['endpoints']['96']['net'],-320)
        self.assertEqual(z['endpoints']['384']['net'],160)
        low,hi=[z['endpoints'][str(k)]['decision']['groups'] for k in a.WIDTHS]
        self.assertLess(low,hi)
        self.assertEqual(z['first'],hi)
        self.assertLess(hi,len(data))
        self.assertAlmostEqual(z['extra_fraction'],hi/len(data))
        self.assertAlmostEqual(z['extra_over_base'],hi*16/(len(data)*42))
        self.assertAlmostEqual(z['full_over_base'],16/42)
        self.assertAlmostEqual(z['elapsed_fraction'],hi/len(data))
        self.assertFalse(z['endpoints']['96']['wrong'])
        self.assertEqual(round(z['stop']['gap']*1e9),hi*4)
        self.assertEqual(round(z['stop']['elapsed']*1e9),hi*83)

    def test_attack(self):
        for name in ('net','decisions','step','features','elapsed','resumed','joint','context','total','setup','peak'):
            data=fixture()
            b=data[22]
            if name=='net':data[0]['net'][0]=8
            elif name=='decisions':b[name][0]['sign']=0
            elif name=='step':b[name]=24
            elif name in ('joint','context'):b['views'][0][name]+=1
            elif name=='setup':b['times'][name]+=1
            elif name=='peak':b['times'][name]-=1
            elif name=='resumed':b['times'][name]=19
            elif name=='features':b['times'][name]=99
            else:b['times'][name]=5
            with self.subTest(name=name),self.assertRaises(AssertionError):a.stream(data)

    def test_resumed(self):
        data=fixture()
        for b in data[22:]:
            b['times'].update(resumed=22,elapsed=74*(b['step']-22),peak=77,setup=4)
        z=a.stream(data)
        self.assertFalse(z['continuous'])
        self.assertNotIn('elapsed',z['stop'])
        self.assertNotIn('elapsed',z['full'])
        self.assertIsNone(z['elapsed_fraction'])
        self.assertEqual(z['full']['total'],66*40/1.e9)

    def test_keeps_early_error(self):
        data=fixture(90)
        for k in range(36,90):data[k]['net'][0]=8
        z=a.stream(data)
        self.assertEqual(z['endpoints']['96']['net'],144)
        self.assertEqual(z['endpoints']['96']['census'],1)
        self.assertTrue(z['endpoints']['96']['wrong'])

    def test_sign_from_slot(self):
        queries=[request(j,f) for f in range(2) for j in range(4)]
        row=dict(net=[8,-8],group=0,examples=queries)
        for x in queries:
            for i in (2,11):
                x['new']['score'][i]=1
                x['text'][i]=1
                x['value'][i]=1
        y=a.grades([row],None)
        self.assertEqual(y['totals']['change_score'],16)
        self.assertEqual(y['changes']['384']['joint']['score'],0)
        self.assertEqual(y['changes']['96']['audit']['score'],8)
        self.assertEqual(y['selected']['new']['384']['C'],8)
        self.assertEqual(y['selected']['new']['96']['M'],8)
        for k in ('slot','text','length','cap','tie','grade','value'):
            b=deepcopy(row);u=b['examples'][2]
            if k=='slot':u['slot']=0
            elif k in ('text','value'):u[k][2]=0
            elif k=='grade':b['net'][1]+=1
            elif k=='length':u['old']['length'][0]=0
            else:u['new'][k][0]=1
            with self.subTest(k=k),self.assertRaises(AssertionError):a.grades([b],None)

    def test_grade_link(self):
        x=request(0,0)
        ref={k:x[k] for k in ('display','prompt','slot','annotated')}
        ref.update({k:[0]*49 for k in ('score','exact','fail','cap','tie')})
        for i,j in [(0,28),(6,34),(7,21),(13,27)]:
            x['old']['score'][i]=1
            x['new']['score'][i]=1
            with self.assertRaises(AssertionError):a.compare(x,ref)
            ref['score'][j]=1
            a.compare(x,ref)

    def test_data(self):
        for name in a.KEYS:
            path=a.DATA/(name+'.json.gz')
            if not path.is_file():continue
            obj=a.read(path)
            s=a.summarize(obj)
            self.assertEqual(s['grades']['totals']['answers'],20832)
            self.assertEqual(s['grades']['totals']['misses'],16)
            b=obj['blocks']
            b[0],b[1]=b[1],b[0]
            with self.assertRaises(AssertionError):a.summarize(obj)


if __name__=='__main__':unittest.main()
