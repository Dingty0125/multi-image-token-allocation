import itertools
import random
import unittest

try:
    from analysis import common_share as s
except ModuleNotFoundError as exc:
    if exc.name!='numpy':raise
    s=None


def make(j,rng=None):
    val={};tok={};gate={}
    for k in s.actions():
        v=rng.randrange(2) if rng else 1
        val[k]=[v,0,0,0,0,0]
        tok[k]=[v,1]
        gate[k]=[[0.4,0.4,0.,0.5]]*3
    for k in 'LH':
        val['I'+k]=list(val[k+'B']);tok['I'+k]=list(tok[k+'B'])
    return dict(group=j//8,display=j%8//4,prompt=j%4,slot=j%2,annotated=[0,1,1,0,1,0,0,1][j%8],
                same_total=False,values=val,tokens=tok,gate=gate)


def direct(row):
    d=str(row['slot'])
    point=[]
    for suffix in ['','_L','_H']:
        low,high=[[row['values'][e+x+d+suffix][0] for x in 'MC'] for e in 'LH']
        v=low[0]-low[1];w=high[0]-high[1]
        point.extend((v,w,w-v))
    return point+[point[5]-point[2],point[8]-point[2]]


@unittest.skipIf(s is None,'Requires NumPy')
class TestCommonShare(unittest.TestCase):
    def test_joint(self):
        rng=random.Random(138)
        rows=[make(j,rng) for j in range(64)]
        r=s.joint(rows,0)
        self.assertEqual(len(r['scores']),11)
        self.assertEqual(r['draws'],10000)
        for key,v in zip(s.NAMES,zip(*map(direct,rows)),strict=True):
            self.assertEqual(r['scores'][key]['net'],sum(v))
            counts=[sum(v[j:j+8]) for j in range(0,64,8)]
            expected=sum(abs(sum(i*j for i,j in zip(counts,sign)))>=abs(sum(v))
                         for sign in itertools.product((-1,1),repeat=8))/256
            self.assertAlmostEqual(r['paired'][key]['flip'],expected)

    def test_nonrandom(self):
        rows=[make(j) for j in range(8)]
        data=dict(groups=1,partition='dev',reader='3b',dataset='cord',columns=list(s.COLUMNS),examples=rows)
        v=s.report(data)
        self.assertEqual(v['counts']['scored'],256)
        for f in ('primary','literal'):
            z=v[f]['joint']
            self.assertFalse(any(z['reversal'].values()));self.assertIsNone(z['critical'])
            self.assertTrue(all(v=='unresolved' for v in z['verdict'].values()))
            self.assertEqual(set(z['scores']),set(s.NAMES))

    def test_identity(self):
        rows=[make(j) for j in range(8)]
        data=dict(groups=1,partition='dev',reader='3b',dataset='cord',columns=list(s.COLUMNS),examples=rows)
        rows[0]['gate']['IH'][0]=[0.40000012,0.40000012,0.,0.5]
        s.validate(data)
        rows[0]['gate']['IH'][0]=[0.400006,0.400006,0.,0.5]
        with self.assertRaises(AssertionError):s.validate(data)
        rows[0]['gate']['IH'][0]=[0.4,0.4,0.,0.5]
        rows[0]['tokens']['IH'][0]=3
        with self.assertRaises(AssertionError):s.validate(data)

    def test_divergence(self):
        rows=[make(j) for j in range(8)]
        rows[1]['tokens']['HM1_L']=[1,7]
        rows[3]['tokens']['LC1_L']=[0,1]
        z=s.divergence(rows)
        self.assertEqual(z['ordinary']['four'],{0:8})
        self.assertEqual(z['low']['four'],{0:6,1:1,2:1})
        self.assertEqual(z['low']['pairs']['LM-LC'],{0:7,1:1})
        self.assertEqual(z['low']['pairs']['HM-HC'],{0:7,2:1})
        self.assertEqual(z['high']['four'],{0:8})

    def test_reversal(self):
        rows=[make(j) for j in range(100*8)]
        for j,row in enumerate(rows):
            for z in ('','_L','_H'):
                q=str(row['slot'])
                row['values']['LM'+q+z][0]=int(j%29==0)
                row['values']['HC'+q+z][0]=int(j%31==0)
        v=s.joint(rows,0)
        self.assertTrue(all(v['reversal'].values()))
        self.assertEqual(v['scores']['high-ordinary']['est'],0.)
        self.assertNotIn('sim_hi',v['scores']['high-ordinary'])

    def test_bounds(self):
        rng=random.Random(14)
        for j in range(24):
            row=make(j,rng)
            keys=[a+str(row['slot'])+r for a in ('LM','HC','HM','LC') for r in ('','_L','_H')]
            changed=rng.sample(keys,5)
            for k in changed:row['values'][k][-1]=1
            point,lo,hi=s.row_scores(row,0,(3,5))
            self.assertEqual(point,direct(row))
            outcomes=[]
            for v in itertools.product((0,1),repeat=len(changed)):
                for k,y in zip(changed,v):row['values'][k][0]=y
                outcomes.append(direct(row))
            self.assertEqual(lo,list(map(min,zip(*outcomes))))
            self.assertEqual(hi,list(map(max,zip(*outcomes))))

    def test_timing(self):
        self.assertEqual(s.first_change([0,1],[0,2]),1)
        self.assertEqual(s.first_change([0],[0,1]),1)
        self.assertIsNone(s.first_change([0,1],[0,1]))

if __name__=='__main__':unittest.main()

