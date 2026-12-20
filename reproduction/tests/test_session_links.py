"""The edge case and the cluster definitions should fail closed on bad inputs."""
from copy import deepcopy
import unittest
from analysis.session_links import connected, groups, report
from rerun import session_probe as probe


class TextClusters(unittest.TestCase):
    def test_transitive(self):
        self.assertEqual(connected([[0],[1],[2,3],[1,2],[4],[4,0,1],[5]]),[[0,1,2,3,4,5],[6]])
        self.assertEqual(connected([]),[])
        self.assertEqual(connected([[2,4],[3],[5,2],[6],[4,2]]),[[0,2,4],[1],[3]])

    def test_archived(self):
        self.assertEqual(len(groups()),108)
        r=report()
        self.assertEqual((r['pairs'],r['groups']),(119,108))
        for f in r['panels'].values():
            self.assertEqual(len(f['scores']),35)
        s=r['panels']['default.score']['scores']
        self.assertAlmostEqual(s['one.Hc-Wc']['est'],-0.03744,places=5)
        self.assertLess(s['one.Hc-Wc']['sim_lo'],0)
        self.assertGreater(s['one.Hc-Wc']['sim_hi'],0)
        for q in ('ratio','one'):
            self.assertGreater(s[q+'.Hc-Sc']['sim_lo'],0)
            self.assertLess(s[q+'.Mc-Sc']['sim_hi'],0)

    def test_reversal_control(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            work=Path(d)
            root=work/'cssm3'
            root.mkdir()
            import json
            bundle={'version':1,'program':probe.digest(probe.HERE/'programs/session_single.py'),'panels':[]}
            galleries=[]
            for t in range(2):
                seq=[dict(steps=i+3,scores=[t,i]) for i in range(4)]
                test={'first':.99999,'alignment':1e-7}
                s={'steps':1,'logp':[t,t]}
                base={'rows':2,'hidden':str(t)}
                galleries.append(dict(metadata={'visual':t},bank={'small':t},
                                      scorer=dict(**base,single=dict(record=s,check=test)),
                                      records=[dict(scores={'split':r}) for r in seq]))
                a=[dict(index=0,values=s,test=test)]
                a.extend(dict(index=i+1,values=r) for i,r in enumerate(seq))
                bundle['panels'].append(dict(visual=t,chosen=t,passes=[dict(rows=a,state=base),dict(rows=a[::-1],state=base)]))
            for k,n,v in [('prior','0000',dict(galleries=galleries)),('spec','spec',{})]:
                f=root/(n+'.json')
                f.write_text(json.dumps(v))
                bundle[k]=probe.digest(f)
            self.assertEqual(probe.check(work,bundle)['reverse'],10)
            for fault in range(3):
                bad=deepcopy(bundle)
                b=bad['panels'][1]['passes'][1]
                if fault==0:b['rows']=b['rows'][1:]
                if fault==1:b['rows'].reverse()
                if fault==2:b['state']={'rows':2}
                with self.assertRaises(AssertionError):
                    probe.check(work,bad)
