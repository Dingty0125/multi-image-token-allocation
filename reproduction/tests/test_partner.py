"""Pure CPU checks of slot-specific links, coverage counts and edge cases."""
import unittest
from rerun import partner as p

def fixture():
    sha=lambda t:format(t,'064x')
    def delta(i,j):
        return dict(left=sha(i),right=sha(j),same=i==j,changed=0 if i==j else 9,
                    sites=0 if i==j else 3,max_abs=0. if i==j else .1,min_cos=1. if i==j else .9)
    sig=[sha(5),sha(6)]
    a=dict(pixels=sha(1),joint=[sha(3),sha(4)],separate=sig)
    b=dict(pixels=sha(2),joint=a['joint'][::-1],separate=sig[::-1])
    v=dict(galleries=[dict(meta=t) for t in (a,b)],value=sig)
    comparisons=[dict(partner=delta(3,3),slots=delta(3,7),layout=delta(5,3)),
                 dict(partner=delta(4,9),slots=delta(8,9),layout=delta(6,4))]
    u=dict(pair=a['pixels'],grid=p.GRID,shape=[2,3],dimension=2048,sites=384,repeated=True,
           ordered_pixels=[sha(11),sha(12)],duplicates=[sha(13),sha(14)],seconds=1.,setup=9.,
           comparisons=comparisons)
    return u,v


def export(u,v):
    trials=p.block(u,v,True)
    rows=[dict(pair=0,slot=i,**r) for i,r in enumerate(trials)]
    return dict(key='dupsm3',observations=rows,pairs=1,dimension=2048,sites=384)


class TestPartner(unittest.TestCase):
    def test_slots(self):
        z=p.summary.report(export(*fixture()))
        self.assertEqual(z['sites'],768)
        self.assertEqual(z['elements'],1572864)
        self.assertEqual(z['partner'],dict(images=1,pairs=1,sites=3,elements=9,max_abs=.1,min_cos=.9))
        self.assertEqual(z['slots'],dict(images=2,pairs=1,sites=6,elements=18,max_abs=.1,min_cos=.9))
        self.assertEqual(z['layout'],z['slots'])

    def test_signed_zero(self):
        u,v=fixture()
        u['comparisons'][1]['partner'].update(changed=1,sites=1,max_abs=0.,min_cos=1.)
        self.assertEqual(p.summary.report(export(u,v))['partner']['images'],1)

    def test_wrong_slot(self):
        for k in (0,1):
            u,v=fixture()
            c=u['comparisons'][k]
            c['partner'].update(right=c['slots'][('right','left')[k]],same=False,sites=2,changed=3)
            with self.assertRaises(AssertionError):export(u,v)

    def test_previous(self):
        u,v=fixture()
        v['galleries'][1]['meta']['joint'].reverse()
        with self.assertRaises(AssertionError):export(u,v)
        with self.assertRaises(AssertionError):p.block(*fixture(),False)
        u,v=fixture()
        u['grid']='0'*64
        with self.assertRaises(AssertionError):export(u,v)

    def test_bad_inputs(self):
        for q in (dict(changed=1,sites=0),dict(changed=2049,sites=1),dict(same=True),dict(max_abs=-1.),
                  dict(min_cos=float('nan')),dict(sites=True),dict(min_cos=1.1),dict(changed=1.)):
            u,v=fixture()
            u['comparisons'][0]['layout'].update(q)
            with self.assertRaises(AssertionError):export(u,v)

    def test_count(self):
        z=export(*fixture())
        z['observations'][1]['slot']=0
        with self.assertRaises(AssertionError):p.summary.report(z)
        z=export(*fixture())
        z['key']='duptrain3'
        with self.assertRaises(AssertionError):p.summary.report(z)

