"""Four joint grades and signed differences for aggregation of identical source labels."""
from itertools import product
import sys
from main_tables import emit, LOCATORS
from series import HERE, load, write
sys.path.insert(0, str(HERE.parent/'reproduction'))
from analysis.equal_sources import analyze


def bounds(d):
    return '$['+str(d['lo'])+','+str(d['hi'])+']$'


def events():
    summary = analyze()
    assert summary == load('equal-sources')
    rows = []
    for m, grade, w, k in product(('3', '7'), ('score', 'literal'), range(2), (96, 384)):
        row, = [a for a in summary['rows'] if a['model'] == m and not a['reversed']
                and a['grade'] == grade and a['weight'] == w and a['width'] == k]
        part = row['scopes']['full']
        ad, cells = part['changes']['AD'], part['UADF']
        if k == 96 and rows:
            rows.append(r'\midrule' if w == 0 else r'\addlinespace[2pt]')
        values = [m+'B' if k == 96 and w == 0 and grade == 'score' else '',
                  ('Amt.' if grade == 'score' else 'Lit.') if k == 96 and w == 0 else '',
                  str(w) if k == 96 else '', str(k)]
        for arm in 'UADF':
            values.append(str(part['levels'][arm]))
        for key in ('', 'clear_'):
            values.append(str(ad[key+'left'])+'/'+str(ad[key+'right']))
        values += [str(ad['pairs']), bounds(ad)]
        values += [str(cells['0100']['n'])+'/'+str(cells['1011']['n']), bounds(part['unique']),
                   str(cells['0101']['n'])]
        assert ad['net'] == part['levels']['A'] - part['levels']['D']
        assert len(values) == 15
        rows.append(values)
    emit('equal-stages', 'llrrrrrrrrrrrrr', [
        r'&&&&\multicolumn{4}{c}{Correct}&\multicolumn{4}{c}{Only A or only D}&\multicolumn{3}{c}{Joint grades in order UADF}\\',
        r'\cmidrule(lr){5-8}\cmidrule(lr){9-12}\cmidrule(lr){13-15}',
        r'Size & Grade & $w$ & $K$ & U & A & D & F & A/D & Clear & Pairs & Flags & 0100/1011 & Flags & 0101 \\'],
        rows, ['equal-sources/rows'], 3.3, 'footnotesize', 1.06)


if __name__ == '__main__':
    events()
    write('equal-tables', LOCATORS)
    print(list(LOCATORS))
