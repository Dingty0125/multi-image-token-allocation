"""Missed gain and exact ratio certificates on the two document panels."""
from fractions import Fraction as F
import sys
from main_tables import emit, LOCATORS
from series import HERE, load, write
sys.path.insert(0, str(HERE.parent/'reproduction'))
from analysis import missed_credit as missed, verify_credit as checker
from analysis.fetch_application import read


def scaled(x):
    """Round the exact value in points to two decimals."""
    cents = round(10000*F(x))
    whole, part = divmod(abs(cents), 100)
    return "$"+("-" if cents < 0 else "")+str(whole)+f".{part:02d}$"


def render():
    panel_names = (("long", "MP"), ("external", "Ext."))
    labels = ("ANLS", "Exact", "Lit.", "Lit. ex.")
    modes = ("Fixed", "First", "Any")
    summary = missed.audit(HERE.parent / 'reproduction' / 'data' / 'transfer')
    assert summary == load('missed-credit')
    assert checker.audit(*read(), summary, load('fetch-answers')) == 24
    rows = []
    for panel, title in panel_names:
        for j, (key, name) in enumerate(zip(missed.GRADES, labels, strict=True)):
            if rows:
                rows.append(r'\midrule' if j == 0 else r'\addlinespace[2pt]')
            for i, (tag, mode) in enumerate(zip(missed.CONDITIONS, modes, strict=True)):
                data = summary['panels'][panel][key][tag]
                row = [title if j == i == 0 else '', name if i == 0 else '', mode,
                       str(data['forced']), str(data['full'])]
                row += [scaled(data[v]) for v in ('G_min', 'lead_min', 'L_min')]
                lo, hi = map(scaled, data["covered"])
                row.append(r'$['+lo.strip('$')+','+hi.strip('$')+r']$')
                assert F(data['G_min']) > 0 and len(data['share']) == 2
                row += [scaled(item['t']) for item in data['share']]
                rows.append(row)
    emit('missed-credit', 'lllrrrrrrrr', [
        r'&&&\multicolumn{2}{c}{Guaranteed}&\multicolumn{3}{c}{Minimum (points)}&Covered&\multicolumn{2}{c}{$100L/G$}\\',
        r'\cmidrule(lr){4-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}\cmidrule(lr){10-11}',
        r'Panel & Grade & Rule & Strict & Full & $G$ & Lead & $L$ & $G-L$ & Low & High \\'],
        rows, ['missed-credit/panels/{long,external}'], 4.85, 'footnotesize', 1.02)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("enable assertions")
    render()
    write('ceiling-tables', LOCATORS)
    print(list(LOCATORS))
