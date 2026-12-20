"""Reconstruct source choices from numeric scores on standard input.

Each constructed cue has one positive and one negative question, in that
order. The polarity is part of the visible prompt. A document question has
one vector of log likelihoods in page order. Positions are zero based.
"""
from collections import Counter
import json
from math import isfinite
import sys


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def vector(values, width=None, likelihood=False):
    require(type(values) is list and len(values) >= 2, "need at least two scores")
    require(width is None or width == len(values), "inconsistent score width")
    for x in values:
        require(type(x) in (int, float) and isfinite(x), "invalid score")
        require(not likelihood or x <= 0, "positive log probability")
    return values


def cues(rows, photo):
    choices = []
    for row in rows:
        if photo:
            require(type(row) is list and len(row) == 2, "two images per cue")
            scores = vector([pair[0] - pair[1] for pair in (vector(a, 2) for a in row)], 2)
        else:
            scores = vector(row, 2, likelihood=True)
        # max and min both return the first index on a tie.
        choices.append(max(range(2), key=scores.__getitem__))
        choices.append(min(range(2), key=scores.__getitem__))
    return choices


def retrieve(display):
    require(type(display) is list and len(display) > 0, "no questions")
    n = len(vector(display[0]))
    selected, wins = [], Counter()
    for row in display:
        vector(row, n, likelihood=True)
        # A stable sort on the negative score preserves slot order on ties.
        first, second = sorted(range(n), key=lambda i: -row[i])[:2]
        selected.append([min(first, second), max(first, second), int(first > second)])
        wins[first] += 1
    # One enriched slot when a complete batch of queries is available.
    common = min(i for i, count in wins.items() if count == max(wins.values()))
    return {'pairs': selected, 'plurality': common}


def decide(data):
    keys = {'photos', 'test', 'receipts', 'pages', 'long', 'external'}
    require(type(data) is dict and set(data) == keys, "unexpected input fields")
    require(all(type(rows) is list and rows for rows in data.values()), "empty panel")
    plan = {key: cues(data[key], key == 'photos') for key in ('photos', 'test', 'receipts')}
    plan['pages'] = [int(b > a) for a, b in
                     (vector(row, 2, likelihood=True) for row in data['pages'])]
    for name in ('long', 'external'):
        plan[name] = [retrieve(display) for display in data[name]]
    return plan


if __name__ == '__main__':
    print(json.dumps(decide(json.load(sys.stdin)), sort_keys=True, separators=(',', ':')))
