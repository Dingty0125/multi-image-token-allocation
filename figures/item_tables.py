"""Finite sensitivity of the receipt controls to repeated menu items."""
import sys
from main_tables import emit, LOCATORS
from series import HERE, load, write
sys.path.insert(0, str(HERE.parent/'reproduction'))
from analysis import item_components as items


def signed(n):
    return f'${n:+d}$' if n else '0'


def counts(x):
    return [signed(x['A']), signed(x['D']), f"{x['gains']}/{x['common']}",
            f"{x['forward']}/{x['reverse']}"]


def render(report):
    assert len(report['rows']) == 12 and report['components'] == 91
    rows = []
    for i, rec in enumerate(report['rows']):
        if i and i%3 == 0:
            rows.append(r'\midrule' if i == 6 else r'\addlinespace[3pt]')
        model = rec['model']+'B' if i%6 == 0 else ''
        grade = dict(score='Amt.',literal='Lit.')[rec['grade']] if i%3 == 0 else ''
        cells = [model, grade, rec['run']]
        for key,n in [('full',186),('outside',108),('isolated',67)]:
            assert rec[key]['pairs'] == n
            cells.extend(counts(rec[key]))
        cells.append('/'.join(str(rec['erase'][k]) if rec['erase'][k] is not None else '--'
                              for k in ('A','D','net')))
        rows.append(cells)
    emit('item-groups', 'llc'+'r'*13, [
         r'&&& \multicolumn{4}{c}{All 186 pairs} & \multicolumn{4}{c}{Outside largest (108)} & '
         r'\multicolumn{4}{c}{Isolated (67)} & All \\',
         ''.join(r'\cmidrule(lr){%d-%d}' % (j,j+3) for j in (4,8,12))+r'\cmidrule(lr){16-16}',
         r'Size & Grade & Run & '+3*(r'Net & $D$ & Gains & Sw. & ')+r'Erase \\'],
         rows, ['item-components/rows'], 3.2, 'small', 1.06)
    write('item-tables', LOCATORS)


if __name__ == '__main__':
    report = items.analyze()
    assert report == load('item-components')
    render(report)
    print(list(LOCATORS))
