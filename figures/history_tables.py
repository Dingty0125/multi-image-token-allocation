"""Reproduce protected histories from the two paired anonymous panels."""
from itertools import product
import sys

from main_tables import emit, LOCATORS
from series import HERE, load, write

sys.path.insert(0, str(HERE.parent/'reproduction'))
from analysis import history_panel as data, history_exact, history_primary
from analysis import history_paths as decomposition, history_transfer as links


BOTH = ('3', '7')
GRADES = (('score', 'Amt.'), ('literal', 'Lit.'))
RUNS = (('initial', 'I'), ('expanded', 'II'), ('current', 'III'))
N = 1488
BREAK = r'\midrule'
LINE = r'\addlinespace[2pt]'
EFFECT = ('Extra on prediction', 'Extra on other', 'Copy attenuation', 'Fresh core', 'Prefix origin')
ACTIONS = (
    ('U', r'$U$ intact'), ('V', r'$V$ intact'),
    ('copyU', r'$U$ copied'), ('copyV', r'$V$ copied'),
    ('rotateU', r'$U$ rotated'), ('rotateV', r'$V$ rotated'),
    ('altU', r'$U$ new ranks'), ('altV', r'$V$ new ranks'),
    ('hideU', r'$U$ masked'), ('hideV', r'$V$ masked'),
    ('hidecopyU', r'$U$ copied, masked'), ('hidecopyV', r'$V$ copied, masked'),
    ('UU', r'$UU$ gathered'), ('UV', r'$UV$ gathered'),
    ('VU', r'$VU$ gathered'), ('VV', r'$VV$ gathered'), ('F', r'$F$ fresh')
)


def sign(x, decimals=2):
    number = f'{x:+.{decimals}f}' if round(x, decimals) else f'{0:.{decimals}f}'
    return '$'+number+'$'


def interval(a, b):
    assert a <= b
    return f'$[{a:.2f},{b:.2f}]$'


def counts(item):
    a, b = (item[key]['requests'] for key in ('observed', 'clear'))
    assert 0 <= b <= a
    return f'{a} ({b})'


def main_family(record):
    assert record['requests'] == N and record['units_per_grade'] == 2
    rows = []
    for m in BOTH:
        if rows:
            rows.append(BREAK)
        for j, name in enumerate(history_primary.NAMES):
            cells = [m+'B' if j == 0 else '', EFFECT[j]]
            for g, _ in GRADES:
                entry = record['families'][g]['estimates'][m+'.'+name]
                p = entry['point']
                assert abs(p - entry['numerator']*50/N) < 1e-12
                mark = {'positive': '+', 'negative': '-', 'open': r'\cdot',
                        'constant': r'\circ'}[entry['sign']]
                ci = '---' if 'lo' not in entry else interval(entry['lo'], entry['hi'])
                susceptibility = interval(entry['flag_min'], entry['flag_max'])
                cells.extend([sign(p), ci, '$'+mark+'$', susceptibility])
            rows.append(cells)
    emit('history-effects', 'llrrcrrrcr', [
        r'& & \multicolumn{4}{c}{Parsed amount} & \multicolumn{4}{c}{Literal match} \\',
        r'\cmidrule(lr){3-6}\cmidrule(lr){7-10}',
        r'Model & Comparison & Est. & 95\% limits & Sign & Flags & Est. & 95\% limits & Sign & Flags \\'],
        rows, ['history-primary/families/{score,literal}/estimates'], 3.0, 'small', 1.08)


def levels(paths):
    rows = []
    assert {t+str(w) for t, _ in ACTIONS for w in (0, 1)} == set(data.TAGS)
    for j, (tag, label) in enumerate(ACTIONS):
        if j in (2, 8, 12, 16):
            rows.append(LINE)
        row = [label]
        for m, k, w in product(BOTH, (96, 384), (0, 1)):
            cell = paths[m]['levels'][f'current.{k}.{tag}{w}']
            a, b = cell['score'], cell['literal']
            assert 0 <= a <= N and 0 <= b <= N
            row.append(f'{a}/{b}')
        rows.append(row)
    pair = r'$w=0$ & $w=1$'
    emit('history-levels', 'l'+'r'*8, [
        r'& \multicolumn{2}{c}{3B, 96} & \multicolumn{2}{c}{3B, 384} & '
        r'\multicolumn{2}{c}{7B, 96} & \multicolumn{2}{c}{7B, 384} \\',
        ''.join(r'\cmidrule(lr){%d-%d}' % (k, k+1) for k in range(2, 9, 2)),
        'Prefix & '+' & '.join([pair]*4)+r' \\'],
        rows, ['analysis.history_paths/predicted/levels/current'], 3.3, 'small', 1.035)


def repeat(paths, transitions):
    rows = []
    for m, (g, grade) in product(BOTH, GRADES):
        if rows:
            rows.append(BREAK if g == 'score' else LINE)
        t = transitions[m][g]['predicted']
        for s, label in RUNS:
            q = paths[m][g]['paths'][s]
            z = t['transitions'][s][s]
            assert q['both']['requests'] == z['common']['requests']
            assert z['signed_change'] + z['departures'] + z['entrants'] == z['high'] - z['low']
            row = [m+'B' if label == 'I' else '', grade if label == 'I' else '', label,
                   *(q[x]['requests'] for x in ('low', 'high', 'both'))]
            for key, i, j in (('forward', 1, 2), ('reverse', 2, 1)):
                v = t['persistence'][key]
                a = v['marginals'][s]
                obs = a['observed']['requests']
                lo = a['minimum']['requests']
                hi = a['maximum']['requests']
                assert lo <= obs == z['matrix'][i][j] <= hi
                assert lo == z['clear_matrix'][i][j]
                row.extend([obs, a['observed']['pairs'], f'$[{lo},{hi}]$'])
            row.extend([sign(z['signed_change'], 0), sign(z['departures']+z['entrants'], 0)])
            rows.append(row)
    emit('history-repeats', 'llc'+'r'*11, [
        r'&&& \multicolumn{3}{c}{Corrections} & \multicolumn{3}{c}{Sites to weights}'
        r' & \multicolumn{3}{c}{Weights to sites} & \multicolumn{2}{c}{Change} \\',
        r'\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}\cmidrule(lr){13-14}',
        r'Model & Grade & Run & 96 & 384 & Both & $n$ & Pairs & Flags & $n$ & Pairs & Flags & Same & In/out \\'],
        rows, ['analysis.history_transfer/grades/*/predicted/{transitions,persistence}',
               'analysis.history_paths/predicted/*/paths'], 4.1, 'small', 1.04)


def bridge(paths):
    rows = []
    for m, (g, grade) in product(BOTH, GRADES):
        if rows:
            rows.append(BREAK if g == 'score' else LINE)
        group = paths[m][g]['paths']['current']['both']
        for k, label in (('96', '96'), ('384', '384'), ('delta', r'$\Delta$')):
            e = {x: y['units'] for x, y in group['current_effects'][k].items()}
            assert sum(e[x] for x in decomposition.STEPS) == sum(e[x] for x in decomposition.COPY) == e['total']
            assert e['visual'] + e['nonvisual'] == e['history'] == e['diagonal'] - e['weight']
            row = [m+'B' if k == '96' else '', grade if k == '96' else '', label]
            fields = ['total', *decomposition.STEPS, 'history', 'visual', 'nonvisual', 'weight', 'copies']
            row.extend(sign(e[key]/4, (2 if e[key] % 2 else 1) if e[key] % 4 else 0) for key in fields)
            rows.append(row)
    emit('history-paths', 'llr'+'r'*13, [
        r'&&&&\multicolumn{7}{c}{From $M$ to $C$ through the fresh core} & '
        r'\multicolumn{4}{c}{Compact prefix} & Copies \\',
        r'\cmidrule(lr){5-11}\cmidrule(lr){12-15}\cmidrule(lr){16-16}',
        r'Model & Grade & $K$ & $M{-}C$ & 1 & 2 & 3 & 4 & 5 & 6 & 7 & Hist. & Vis. & Mark. & Wt. & $M_D{-}C_A$ \\'],
        rows, ['analysis.history_paths/predicted/*/paths/current/both/current_effects'], 2.7, 'footnotesize', 1.075)


def switches(transitions):
    rows = []
    for m in BOTH:
        if rows:
            rows.append(BREAK)
        t = transitions[m]['score']['predicted']
        for stage, label in RUNS:
            for direction, direction_code in (('forward', r'$C\to M$'), ('reverse', r'$M\to C$')):
                count = t['persistence'][direction]['marginals'][stage]['observed']['requests']
                row = [m+'B' if direction == 'forward' and stage == 'initial' else '',
                       label if direction == 'forward' else '', direction_code, count]
                for variant in links.REPLACEMENTS:
                    rec = t['probes'][stage][direction][variant]
                    assert sum(map(sum, rec['matrix'])) == count
                    assert rec['both']['observed']['requests'] == rec['matrix'][1][1]
                    row.append(counts(rec['both']) if count else '---')
                rows.append(row)
    emit('history-probes', 'lcc'+'r'*8, [
        r'Model & Source & Switch & $n$ & Intact & Copy & Rotate & Ranks & Mask & Gather & Fresh \\'],
        rows, ['analysis.history_transfer/grades/score/predicted/probes'], 4.3, 'small', 1.06)


def origins(transitions):
    rows = []
    for m, (context, label) in product(BOTH, (('full', 'All'), ('common', 'Both'))):
        if rows:
            rows.append(BREAK if context == 'full' else LINE)
        t = transitions[m]['score']['predicted']['detail'][context]
        for k, w in product((96, 384), (0, 1)):
            data = t['cache'][f'{k}.{w}']
            assert sum(data['all']) == t['size']['requests']
            first = k == 96 and w == 0
            row = [m+'B' if first else '', label if first else '', t['size']['requests'] if first else '', k, w]
            for key in ('visual_U', 'visual_V', 'nonvisual_U', 'nonvisual_V'):
                z = data['splits'][key]
                for rule in ('compact', 'agreement'):
                    row.append(counts(z[rule]))
            rows.append(row)
    pair = 'Swap & Agree'
    emit('history-origins', 'llrrr'+'r'*8, [
        r'&&&&& \multicolumn{2}{c}{Visual $U$} & \multicolumn{2}{c}{Visual $V$} & '
        r'\multicolumn{2}{c}{Markers $U$} & \multicolumn{2}{c}{Markers $V$} \\',
        ''.join(r'\cmidrule(lr){%d-%d}' % (k, k+1) for k in (6, 8, 10, 12)),
        r'Model & Set & $n$ & $K$ & $w$ & '+' & '.join([pair]*4)+r' \\'],
        rows, ['analysis.history_transfer/grades/score/predicted/detail/{full,common}/cache'], 3.0, 'footnotesize', 1.08)


def agreement(transitions):
    rows = []
    for m in BOTH:
        if rows:
            rows.append(BREAK)
        scope = transitions[m]['score']['predicted']['detail']
        for name, label in (('full', 'All'), ('common', 'Both'), ('forward', r'$C\to M$'), ('reverse', r'$M\to C$')):
            z = scope[name]
            n = z['size']['requests']
            row = [m+'B' if name == 'full' else '', label, n]
            for group in ('history', 'predicted', 'other', 'tail'):
                for direction in ('forward', 'reverse'):
                    cell = z['union'][group+'.'+direction]
                    row.append(counts(cell) if n else '---')
            rows.append(row)
    emit('history-conjunctions', 'llr'+'r'*8, [
        r'&&& \multicolumn{2}{c}{Prefix} & \multicolumn{2}{c}{Predicted extras} & '
        r'\multicolumn{2}{c}{Other extras} & \multicolumn{2}{c}{Either set of extras} \\',
        ''.join(r'\cmidrule(lr){%d-%d}' % (k, k+1) for k in (4, 6, 8, 10)),
        r'Model & Set & $n$ & $U$ & $V$ & Direct & Reverse & Direct & Reverse & Direct & Reverse \\'],
        rows, ['analysis.history_transfer/grades/score/predicted/detail/*/union'], 4.0, 'small', 1.06)


def comparison_rows(paths):
    """Same shape or stored states. Count each request at both widths and both weights."""
    output = []
    pairs = (('hideU', 'UU', r'Mask $U$ vs.\ $UU$'),
             ('hideV', 'VV', r'Mask $V$ vs.\ $VV$'),
             ('hideU', 'hideV', r'Mask $U$ vs.\ mask $V$'),
             ('UU', 'VV', r'$UU$ vs.\ $VV$'))
    for m in BOTH:
        for a,b,label in pairs:
            records = [paths[m]['transitions'][k][a+w+'-'+b+w]
                       for k in ('96','384') for w in '01']
            values = [sum(r[key] for r in records) for key in ('tokens','text','amount')]
            assert 0 <= values[2] <= values[1] <= values[0] <= 4*N
            for g,_ in GRADES:
                pos,neg = [sum(r[g][key]['requests'] for r in records)
                           for key in ('advantage','disadvantage')]
                right,wrong = [sum(r[g]['changed_and_both_'+key] for r in records)
                               for key in ('right','wrong')]
                assert pos+neg+right+wrong == values[1]
                assert sum(r[g]['signed'] for r in records) == pos-neg
                values += [pos,neg,right,wrong]
            output.append((m,a,b,label,values))
    return output


def discrepancy(paths):
    rows = []
    for i,(m,_,_,label,values) in enumerate(comparison_rows(paths)):
        if i == 4:
            rows.append(BREAK)
        rows.append([m+'B' if i%4 == 0 else '', label, *values])
    emit('history-discrepancy', 'll'+'r'*11, [
        r'&&\multicolumn{3}{c}{Changed}&\multicolumn{4}{c}{Parsed amount}&'
        r'\multicolumn{4}{c}{Literal match}\\',
        r'\cmidrule(lr){3-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}',
        r'Size & Comparison & IDs & Text & Value & Left & Right & Both & Neither & '
        r'Left & Right & Both & Neither \\'],
        rows, ['analysis.history_paths/predicted/transitions/{96,384}'], 3.5, 'small', 1.02)


def render(estimates, paths, transitions):
    main_family(estimates)
    levels(paths)
    repeat(paths, transitions)
    bridge(paths)
    switches(transitions)
    origins(transitions)
    agreement(transitions)
    discrepancy(paths)
    write('history-tables', LOCATORS)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    panels = [data.Panel(m) for m in BOTH]
    estimates = history_exact.analyze(panels)
    assert estimates == load('history-primary')
    paths = {p.model: decomposition.analyze(p)['predicted'] for p in panels}
    transitions = {p.model: links.analyze(p)['grades'] for p in panels}
    render(estimates, paths, transitions)
    print(list(LOCATORS))
