"""Reconstruct every two-receipt prefix from the pinned tokenizer only. No image/model loading."""
from hashlib import sha1, sha256
from pathlib import Path
import argparse
import json
import os


def verify(work, cache, inventory):
    assert __debug__
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    from transformers import AutoProcessor, __version__
    output = {}
    common = set()
    for model in ('3', '7'):
        root = work / ('rktrain' + model)
        spec = json.loads((root / 'spec.json').read_bytes())
        assert spec['versions']['transformers'] == __version__ and spec['blocks'] == 186
        meta = inventory['qwen' + model]
        revision = meta['revision']
        assert spec['revisions'][meta['repo']] == revision
        path = cache / meta['repo'] / revision
        checks = {}
        for name in ('chat_template.json', 'tokenizer.json', 'tokenizer_config.json', 'config.json',
                     'merges.txt', 'vocab.json', 'preprocessor_config.json'):
            body = (path / name).read_bytes()
            fingerprint = sha1(b'blob ' + str(len(body)).encode() + b'\0' + body).hexdigest()
            assert meta['files'][name]['git_blob'] == fingerprint
            checks[name] = sha256(body).hexdigest()
        proc = AutoProcessor.from_pretrained(path, use_fast=False, local_files_only=True)
        config = json.loads((path / 'config.json').read_bytes())
        start, image, end = [config[key + '_token_id'] for key in ('vision_start', 'image', 'vision_end')]
        assert len({start, image, end}) == 3
        tokenizer = proc.tokenizer
        def encode(s):
            return tokenizer(s, add_special_tokens=False).input_ids
        seen = 0
        count = 0
        for i in range(spec['blocks']):
            item = json.loads((root / f'{i:04}.json').read_bytes())
            assert len(item['orders']) == 2
            for order in item['orders']:
                assert len(order['prompts']) == 4
                for entry in order['prompts']:
                    seen += 1
                    tokens = entry['user']
                    prompt = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    assert sha256(prompt.encode()).hexdigest() == entry['prompt_sha'] and encode(prompt) == tokens
                    content = [{'type':'image'}, {'type':'image'}, {'type':'text', 'text':prompt}]
                    text = proc.apply_chat_template([{'role':'user','content':content}], tokenize=False,
                                                    add_generation_prompt=True)
                    left, right = text.split(prompt)
                    prefix = encode(left)
                    assert encode(text) == prefix + tokens + encode(right)
                    assert prefix.count(image) == 2 and image not in tokens + encode(right)
                    assert len(prefix) == 20 and prefix[-6:] == [start, image, end, start, image, end]
                    extended = [a for t in prefix for a in ([t]*384 if t == image else [t])]
                    other = [i for i,t in enumerate(extended) if t != image]
                    assert other == [*range(15), 399, 400, 785]
                    assert [extended[i] for i in other[15:]] == [end, start, end]
                    chk = entry['pack']
                    assert chk['start'] == 15 and chk['full_len'] == len(extended) + len(tokens) + len(encode(right))
                    common.add(tuple(extended))
                    count += len(other)
        assert seen == 1488 and count == seen * 18 and len(common) == 1
        output[model] = dict(requests=seen, revision=revision, assets=checks)
    return dict(readers=output, transformers=__version__, n_prefixes=len(common),
                before_first=15, remaining=[399,400,785], roles=['vision_end','vision_start','vision_end'],
                template_sha256=sha256(json.dumps(next(iter(common))).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=Path('work'))
    parser.add_argument('--cache', type=Path)
    args = parser.parse_args()
    inventory = json.loads(Path(__file__).with_name('inputs.json').read_bytes())
    result = verify(args.work, args.cache or args.work / 'cache' / 'snapshots', inventory)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
