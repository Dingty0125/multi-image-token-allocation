"""Exact scalar example. The entries are computed with rational arithmetic."""
import sys
from fractions import Fraction as F

from matplotlib.patches import Circle, Rectangle

from series import HERE, write
from paper_plot_style import canvas, line, label, export, INK, BLUE, RUST, FADE, RULE, WIDTH

sys.path.insert(0, str(HERE.parent/'reproduction'))
from controls.history_example import bank, run, CORE, U, V, tokens


def source():
    rows = {}
    physical = tokens(7, 4)
    assert len(physical) == 15
    for name, order in (('U', U), ('V', V)):
        before, after = bank(order)
        row = {'input': [], 'visible': []}
        for k in physical:
            row['input'].append(str(before[k]) if k in order else '')
            row['visible'].append(str(after[k]) if k in CORE else 'x' if k in order else '')
        rows[name] = row
    values = run()
    assert values[4, 4] == values[7, 1]
    assert all(a == 0 for a, b in values[4, 4].values())
    out = {k:str(b) for k, (a,b) in values[4, 4].items()}
    assert values[4, 4]['UU'][-1] == F(1,52)
    return dict(sites=rows, question=out, threshold='1/104')


def picture(records):
    fig, ax = canvas(148)
    split = 330
    line(ax, 0, WIDTH, .8, INK, .9)
    line(ax, 0, WIDTH, 147, INK, .9)
    label(ax, 0, 11, 'Which prefix states can the question read?', 10.8, 'left', True)
    label(ax, split+12, 11, 'Question value after layer 2', 10.6, 'left', True)
    ax.plot([split, split], [6, 142], color=RULE, lw=.55)
    step = 16.95
    def point(i):
        return 66 + i*step
    # Same columns refer to the same original locations across both layouts.
    for left, right, title in ((1, 7, 'Image 1'), (10, 13, 'Image 2')):
        label(ax, (point(left)+point(right))/2, 26, title, 9.3)
        line(ax, point(left)-7, point(right)+7, 32, RULE)
    for j in (0, 8, 9, 14):
        label(ax, point(j), 26, 'End' if j in (8,14) else 'Start', 7.5, color=FADE)
    for phase, key, y in (('input','U',44),('input','V',62),
                          ('visible','U',87),('visible','V',105)):
        name = key+(' input' if phase == 'input' else ' layer 1')
        label(ax, 0, y, name, 9.6, 'left', True)
        for i, val in enumerate(records['sites'][key][phase]):
            if val == '':
                continue
            x = point(i)
            if val == 'x':
                for s in (-1, 1):
                    ax.plot([x-3.0,x+3.0], [y-3.0*s,y+3.0*s], color=FADE, lw=.95)
                continue
            is_marker = i in (0,8,9,14)
            fill = RUST if val == '1/4' else BLUE if val == '1' else 'white'
            stroke = RUST if val == '1/4' else BLUE if val == '1' else INK
            shape = (Circle((x,y), 7.5) if is_marker else Rectangle((x-6.8,y-6.8),13.6,13.6))
            shape.set(facecolor=fill, edgecolor=stroke, linewidth=.68)
            ax.add_patch(shape)
            label(ax, x, y+.4, val, 8.3 if len(val)>1 else 9.7, color=INK if fill=='white' else 'white',
                  bold=fill!='white')
    line(ax, 0, split-10, 74, RULE)
    label(ax, 0, 125, 'Squares show visual sites. Circles mark image boundaries.', 9.15, 'left')
    label(ax, 0, 138, 'Blank positions are absent. Crosses mark sites hidden from the question.', 9.15, 'left')
    x = [split+41, split+93, split+141]
    label(ax, (x[1]+x[2])/2, 26, 'Markers from', 9.8, bold=True)
    line(ax, x[1]-20, x[2]+20, 34, RULE)
    label(ax, x[0], 45, 'Visuals', 9.6, bold=True)
    for j, key in enumerate(('U', 'V')):
        label(ax, x[j+1], 45, key, 10, bold=True)
    line(ax, split+12, WIDTH, 54, INK)
    for i, a in enumerate(('U','V')):
        y = 67+22*i
        label(ax, x[0], y, 'From '+a, 10.0)
        for j, b in enumerate(('U','V')):
            val = records['question'][a+b]
            label(ax, x[j+1], y, val, 11.7, bold=(val != '0'), color=RUST if val != '0' else INK)
    line(ax, split+12, WIDTH, 102, INK)
    label(ax, split+12, 117, 'Only the last visible marker differs.', 9.45, 'left', True)
    label(ax, split+12, 134, r'$\frac{1}{4}\,/\,(8+4+1)=\frac{1}{52}$', 12.0, 'left')
    export(fig, 'prefix')


if __name__ == '__main__':
    obj = source()
    write('example-prefix', obj)
    picture(obj)
