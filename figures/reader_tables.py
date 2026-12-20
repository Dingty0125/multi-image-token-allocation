"""Regenerate the frozen natural-document comparison and display-level costs.

Inputs are the scan and two-page grade tables. Fractions are displayed as
points. Only the two-panel family has simultaneous intervals. The remaining
displays are descriptive.
"""
import sys

from main_tables import emit, LOCATORS
from series import HERE, load, write

sys.path.insert(0, str(HERE.parent/'reproduction'))
from analysis import fetch_application as app, fetch_estimators as estim
from analysis import batch_winners as shared, recheck_fetch


PANELS = (('long', 'MP'), ('external', 'Ext.'))
TERMS = ('$o-b$', '$o-m$', '$o-x$', '$o-t$', '$o-Z$', '$2L-G$')
GRADES = (('ANLS', 'ANLS'), ('exact', 'Exact'), ('literal', 'Lit.'), ('exact_literal', 'Lit. ex.'))
SPLIT = r'\midrule'
SPACE = r'\addlinespace[2pt]'


def pt(x, d=2, signed=False):
    if x is None:
        return '---'
    if d == 2 and 0.0005 <= abs(100*x) < 0.005:
        d = 3
    value = 100*x if round(100*x, d) else 0.
    result = f'{value:+.{d}f}' if signed and value else f'{value:.{d}f}'
    return '$'+result+'$'


def interval(a, b):
    if a is None:
        assert b is None
        return '---'
    assert a <= b
    x, y = [pt(t).strip('$') for t in (a, b)]
    return '$['+x+','+y+']$'


def direction(r):
    if not r['se']:
        assert r['sign'] == 0
        return r'$\circ$'
    return {1: '$+$', -1: '$-$', 0: r'$\cdot$'}[r['sign']]


def simultaneous(report):
    rows = []
    for panel, label in PANELS:
        if rows:
            rows.append(SPLIT)
        src = report['panels'][panel]
        for j, (term, title) in enumerate(zip(estim.TERMS, TERMS, strict=True)):
            tag = panel+'.'+term
            u, v = (report[name]['interval'][tag] for name in ('primary', 'wider'))
            assert abs(u['value'] - v['value']) < 1e-13
            a = [label if not j else '', title, pt(u['value'], signed=True), pt(u['se'])]
            for estimate in (u, v):
                a += [interval(estimate['low'], estimate['high']), direction(estimate)]
            for flag in ('first_or_cap', 'tie_or_cap'):
                lo, hi = src['stress'][flag]['limits'][term]
                assert lo-1e-13 <= u['value'] <= hi+1e-13
                a.append(interval(lo, hi))
            rows.append(a)
    emit('reader-effects', 'llrrrcrcrr', [
        r'&&&& \multicolumn{2}{c}{Original groups} & \multicolumn{2}{c}{Broader groups} & '
        r'\multicolumn{2}{c}{Tie or cap bounds} \\',
        r'\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}',
        r'Panel & Effect & Est. & SE & 95\% limits & Sign & 95\% limits & Sign & First & Any \\'],
        rows, ['fetch-answers/primary', 'fetch-answers/wider', 'fetch-answers/panels/*/stress'],
        3.2, 'small', 1.08)


def policies(report):
    rows = []
    for j, action in enumerate(estim.ACTIONS):
        if j in (9, 18, 20):
            rows.append(SPLIT)
        tag = {'U8': 'B', 'U14': 'M', 'V8': 'C', 'V14': 'O'}.get(action, '')
        row = [action, tag, (768 if action == 'Hard16' else 576 if action.startswith('V') else 0)]
        for panel, _ in PANELS:
            p = report['panels'][panel]
            row.extend(pt(p['scores'][key]['levels'][action]) for key, _ in GRADES)
            row.append(f"{p['cost']['billing'][action]['length']:.2f}")
            row.append(p['stress']['tie_or_cap']['actions'][j])
        rows.append(row)
    sub = 'ANLS & Exact & Lit. & Lit. ex. & Steps & Flags'
    emit('reader-actions', 'lcr'+'r'*12, [
        r'&&& \multicolumn{6}{c}{MP} & \multicolumn{6}{c}{External} \\',
        r'\cmidrule(lr){4-9}\cmidrule(lr){10-15}',
        'Read & Key & KiB & '+sub+' & '+sub+r' \\'],
        rows, ['fetch-answers/panels/*/{scores,cost,stress}'], 3.0, 'footnotesize', 1.04)


def gains(report):
    rows = []
    for panel, label in PANELS:
        if rows:
            rows.append(SPLIT)
        for metric, code in GRADES:
            s = report['panels'][panel]['scores'][metric]
            assert abs(s['U_gain']+s['X_gain']+s['L']-s['G']) < 1e-13
            cells = s['recovery']['gain']
            assert abs(sum(cells.values())-s['G']) < 1e-13
            assert abs(s['primary']['O-Z']-s['L']+s['reverse']) < 1e-13
            row = [label if metric == 'ANLS' else '', code]
            row += [pt(s[k]) for k in ('G', 'loss', 'L5', 'LW', 'U_gain', 'X_gain', 'L', 'reverse')]
            row.append(pt(s['ratios']['L/G']))
            row += [pt(cells[k]) for k in ('only_M', 'only_C', 'both', 'neither')]
            rows.append(row)
    emit('reader-coverage', 'll'+'r'*13, [
        r'&&\multicolumn{2}{c}{O vs B} & \multicolumn{2}{c}{Uncovered} & \multicolumn{3}{c}{Parts of $G$} & '
        r'\multicolumn{2}{c}{Menu} & \multicolumn{4}{c}{Fixed controls on $G$} \\',
        r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}\cmidrule(lr){12-15}',
        r'Panel & Grade & $G$ & Loss & $U_5$ & $U_9$ & U & Extra X & $L$ & Rev. & \% lost & M & C & Both & None \\'],
        rows, ['fetch-answers/panels/*/scores/*'], 2.9, 'footnotesize', 1.07)


def diagnostics(report):
    names = dict(earlier='Winner earlier', later='Winner later', winner='Label on winner',
                 runner='Label on runner-up', miss='Label outside pair', invalid='Invalid index',
                 conflict='Conflicting labels', drop_repeated='No repeated pages',
                 omit_none='No None type', scalar='Scalar only', valid='Valid index',
                 drop_invalid='All indices valid in file', omit_mismatch='No file mismatch',
                 drop_issue='No reported issue', drop_anomaly='No anomaly', omit_all='Combined file exclusions')
    rows = []
    side = ('earlier', 'later')
    label = ('winner', 'runner', 'miss', 'invalid', 'conflict')
    for panel, tag in PANELS:
        if rows:
            rows.append(SPLIT)
        data = report['panels'][panel]['groups']
        for keys in (side, label, ('drop_repeated',) if panel == 'long' else app.old.EXTERNAL):
            if keys != side:
                rows.append(SPACE)
            if keys in (side, label):
                assert sum(data[k]['inputs'] for k in keys) == report['panels'][panel]['counts']['inputs']
                assert abs(sum(data[k].get('mass', 0) for k in keys)-1) < 1e-12
            for name in keys:
                d = data[name]
                row = [tag if name == 'earlier' else '', names[name], d['inputs']]
                if d['inputs']:
                    row.extend([pt(d['mass'], 1)])
                    row.extend(pt(d['grades'][k]) for k in ('B', 'M', 'C', 'X14', 'O', 'Hard16', 'Z', 'G', 'L'))
                else:
                    row.extend(['---']*10)
                rows.append(row)
    emit('reader-slices', 'll'+'r'*11, [
        r'Panel & Subset & Inputs & Mass & B & M & C & X14 & O & Hard & $Z$ & $G$ & $L$ \\'],
        rows, ['fetch-answers/panels/*/groups'], 3.35, 'footnotesize', 1.01)


def repeated(report, batch):
    rows = []
    for panel, label in PANELS:
        src = batch[panel]
        c = src['counts']
        m = src['means']
        q = report['panels'][panel]['scores']['ANLS']
        for k in ('G', 'L', 'O', 'X14'):
            assert abs(m[k]-q[k]) < 1e-13
        assert src['extra_KiB'] == dict(X14=0, plurality=c['displays']*576, O=c['winner_slots']*576)
        row = [label, c['displays'], c['winner_slots'], c['multiple_winners'], c['hit_inputs']]
        row.extend(pt(m[key]) for key in ('R_star', 'R_P', 'R_X', 'X14', 'plurality', 'O'))
        rows.append(row)
    emit('reader-shared', 'l'+'r'*10, [
        r'& \multicolumn{4}{c}{Batch counts} & \multicolumn{3}{c}{Uncovered gains} & '
        r'\multicolumn{3}{c}{Study ANLS} \\',
        r'\cmidrule(lr){2-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}',
        r'Panel & $D$ & $J$ & Multi & Hits & $R_*$ & $R_P$ & $R_X$ & X14 & One & O \\'],
        rows, ['batch-answers/{long,external}/{counts,means,extra_KiB}'], 4.1, 'small', 1.075)


def summary(report):
    """Column order follows the two data sets, not the direction of the estimates."""
    rows = []
    for term, title in zip(estim.TERMS, TERMS, strict=True):
        row = [title]
        for key, _ in PANELS:
            value = report['primary']['interval'][key+'.'+term]
            row.extend([pt(value['value']), interval(value['low'], value['high'])])
        rows.append(row)
    rows.append(SPLIT)
    for term in ('G', 'L'):
        pair = [pt(report['panels'][k]['scores']['ANLS'][term]) for k, _ in PANELS]
        rows.append(['$'+term+'$', pair[0], '', pair[1], ''])
    # Reserve one final decimal place in the MP estimate column. Keep the small
    # signed majority contrast visible without shifting the other decimal points.
    for row in rows:
        if isinstance(row,list):
            precision=len(row[1].strip('$').split('.')[1])
            assert precision in (2,3)
            if precision==2:row[1]=row[1][:-1]+r'\phantom{0}$'
    emit('reader-main', 'lrrrr', [
        r'& \multicolumn{2}{c}{MP-DocVQA} & \multicolumn{2}{c}{MMLongBench-Doc} \\',
        r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
        r'& Est. & 95\% limits & Est. & 95\% limits \\'],
        rows, ['fetch-answers/primary/interval',
               'fetch-answers/panels/{long,external}/scores/ANLS/{G,L}'],
        2.6, 'footnotesize', 1.06)


def render(report, batch):
    summary(report)
    simultaneous(report)
    policies(report)
    gains(report)
    diagnostics(report)
    repeated(report, batch)
    write('reader-tables', LOCATORS)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    a, b = app.read()
    results = app.examine(a, b)
    # Compare the regenerated table records. Only the interval endpoints
    # depend on floating-point reductions across bootstrap draws.
    reported = load('fetch-answers')
    recheck_fetch.audit(a, b, reported)
    tab = shared.audit(a, b, results)
    assert tab == load('batch-answers')
    render(results, tab)
    print(list(LOCATORS))
