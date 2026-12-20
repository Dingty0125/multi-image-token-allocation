"""A one-text-key, equal-logit attention probe, using the worker on CPU."""
if not __debug__:raise RuntimeError("enable assertions")
from pathlib import Path
from hashlib import sha256
import os
import json
import torch
from decomposed_page_design import recipe, selected, ROWS
from retained_bank import offsets


def evaluate():
    # The expected triples are independent of the recipe under test.
    totals = [(384, 0), (336, 48), (336, 0), (384, 48),
              (384, 0), (96, 288), (360, 24), (372, 12)]
    names = ["H", "O", "D", "U", "Z", "96", "360", "372"]
    expected = {}
    for slot, columns in enumerate([[16, 8, 13, 7, 5, 6, 14, 15],
                                    [10, 0, 4, 2, 3, 1, 11, 12]]):
        assert selected(slot) == tuple(columns)
        for i, j in enumerate(columns):
            expected[j] = (slot, i)
        expected[columns[1]+9] = (slot, 1)
    assert set(expected) == set(range(18))
    generator = torch.Generator().manual_seed(26122055)
    schedules = [list(range(18)), list(reversed(range(18)))]
    schedules += [torch.randperm(18, generator=generator).tolist() for _ in range(25)]
    attempts = 0
    maxerr = 0.
    for order in schedules:
        tags = []
        for j in order:
            slot, index = expected[j]
            k = 384 if index == 0 else 336
            if slot:
                k = 384 - k
            assert ROWS[j][:2] == (k, k)
            tags.append(list(range(k)) + [-1] + list(range(768, 768+384-k)))
        tags = torch.tensor(tags)
        for pre in (True, False):
            index, bias, sizes = offsets(tags, 768, recipe(order, pre), None)
            assert index.tolist() == list(range(18))
            weights = torch.softmax(bias.double(), dim=1)
            for row, j in enumerate(order):
                slot, i = expected[j]
                a, b = totals[i] if not pre else (totals[0] if i == 0 else totals[1])
                x, y = [(tags[row] >= 0) & (tags[row] < 768), tags[row] >= 768][::1-2*slot]
                text = tags[row] < 0
                assert int(text.sum()) == 1 and not bias[row, text].any()
                assert sizes[row] == [int(x.sum()), int(y.sum())][::1-2*slot]
                if not pre and names[i] in ("D", "Z"):
                    assert int(y.sum()) == 48 and torch.isneginf(bias[row, y]).all()
                if pre:
                    assert not bias[row].any()
                if i == 0:
                    assert not y.any() and not bias[row].any()
                for mask, n in ((x, a), (y, b), (text, 1)):
                    value = float(weights[row, mask].sum())
                    err = abs(value-n/(1+a+b))
                    assert err < 1.e-8 and (n != 0 or value == 0)
                    maxerr = max(maxerr, err)
                    attempts += 1
    assert attempts == 2916
    return dict(checks=attempts, orders=len(schedules), max_error=maxerr,
                code={n:sha256(Path(n).read_bytes()).hexdigest()
                      for n in ("decomposed_page_design.py","retained_bank.py")})


if __name__ == "__main__":
    assert __debug__ and os.getenv("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_available()
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True))
