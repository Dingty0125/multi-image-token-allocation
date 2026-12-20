import unittest

try:
    from analysis import strength, strength_counts
except ModuleNotFoundError as err:
    if err.name != 'numpy':
        raise
    strength = None


@unittest.skipIf(strength is None, 'Requires NumPy')
class DirectionChecks(unittest.TestCase):
    def sample(self):
        records = []
        for i in range(1488):
            g,d,p = i//8,i//4%2,i%4
            row = dict(group=g,display=d,prompt=p,slot=i%2,annotated=d^(p//2)^(p%2),
                       same_total=g<2,drift={k:[0]*21 for k in strength.CHECKS})
            row.update({k:[0]*75 for k in strength.FIELDS})
            records.append(row)
        return dict(name='skytrain3',partition='train',dataset='cord',groups=186,
                    examples=records,columns=strength.columns(),overlap=strength.overlap())

    def test_specific_direction(self):
        src = self.sample()
        # Same numerical direction, selected for the first request only.
        for r in src['examples'][:2]:
            j = src['overlap'].index('f1.C14.0')
            for key in ('score','string'):
                r['drift'][key][j] = 1
        # Only literal grading changes for a different, selected direction.
        j = src['overlap'].index('n4.M14.1')
        for key in ('exact','string'):
            src['examples'][3]['drift'][key][j] = 1
        out = strength.report(strength.validate(src),permutations=False)
        self.assertEqual(out['drift'],dict(string=3,score=2,exact=1))
        self.assertEqual(out['score']['new_minus_old']['f1']['D'],1/1488)
        self.assertEqual(out['score']['new_minus_old']['n4']['D'],0)
        self.assertEqual(out['exact']['new_minus_old']['n4']['D'],-1/1488)
        self.assertEqual(out['exact']['new_minus_old']['f1']['D'],0)

    def test_counts_share_one_baseline(self):
        src = self.sample()
        for i,k in enumerate(['f1.B','n1.M12.1','n1.M12.1','n4.C15.1']):
            j = src['columns'].index(k)
            v = src['examples'][i]
            v['exact'][j] = v['score'][j] = v['any_tie'][j] = 1
            v['tie'][j] = v['cap'][j] = int(i==2)
        ans = strength_counts.count(src)
        self.assertEqual(ans['cap_or_first_tie'],1)
        self.assertEqual(ans['cap_or_any_tie'],4)
        for field in strength.METRICS:
            self.assertEqual([row['B'] for row in ans[field]['f1'].values()],[1]*4)
            self.assertEqual(ans[field]['n1']['3:1'],dict(B=0,M=1,C=0,O=0))
            self.assertEqual(ans[field]['n4']['15:1'],dict(B=0,M=0,C=1,O=0))
            self.assertEqual(sum(sum(r.values()) for levels in ans[field].values() for r in levels.values()),6)

