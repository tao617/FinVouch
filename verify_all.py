"""Verify curated FinVouch evidence offline, without inference or third-party packages."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    for relative, metadata in manifest['files'].items():
        path = ROOT / relative
        require(path.is_file(), f'Missing file: {relative}')
        data = path.read_bytes()
        require(len(data) == metadata['bytes'] and sha(data) == metadata['sha256'],
                f'File identity mismatch: {relative}')
    print(f"PASS: {len(manifest['files'])} manifest file identities", flush=True)

    package = ROOT / 'method/engines/qwen/src/finverify_rs'
    effective = {str(path.relative_to(package)): sha(path.read_bytes()) for path in package.rglob('*.py')}
    for path in (ROOT / 'method/full/campaign-source').glob('*.py'):
        effective[path.name] = sha(path.read_bytes())
    registered = json.loads((ROOT / 'method/full/recorded-python-sha256.json').read_bytes())
    require(effective == registered and len(effective) == 69, 'Frozen Qwen3.5-27B Full source registry differs')
    print('PASS: 69/69 registered Qwen3.5-27B Full Python sources', flush=True)

    benchmark = json.loads((ROOT / 'benchmark/testmini.json').read_bytes())
    ids = {row['example_id'] for row in benchmark}
    require(len(benchmark) == len(ids) == 700, 'Benchmark coverage')
    require(len({row['report'] for row in benchmark}) == 255, 'Benchmark filing count')
    require(Counter(row['subset'] for row in benchmark) == {'ie': 250, 'numeric': 250, 'knowledge': 200}, 'Benchmark subsets')
    for subset in ('ie', 'numeric', 'knowledge'):
        counts = Counter(row['entailment_label'] for row in benchmark if row['subset'] == subset)
        require(counts[True] == counts[False], f'Unbalanced benchmark subset: {subset}')
    projection = ''.join(f"{r['example_id']}\t{r['subset']}\t{'entailed' if r['entailment_label'] else 'refuted'}\n"
                         for r in sorted(benchmark, key=lambda row: row['example_id']))
    require(sha(projection.encode()) == '1e517ced6b7b057206348de2cd8e8c02f30a6ee2a6fcb1a8d1db6785dd1ca773', 'Official benchmark projection differs')

    seeds = json.loads((ROOT / 'method/configs/baseline_top10/findver.json').read_bytes())
    indexed = {row['example_id']: row for row in seeds['items']}
    require(len(indexed) == len(seeds['items']) == 700 and set(indexed) == ids, 'Frozen initial-evidence coverage')
    for row in benchmark:
        seed = indexed[row['example_id']]
        require(seed['report'] == row['report'] and seed['query_sha256'] == sha(row['statement'].encode()), 'Seed claim/filing mismatch')
        require(0 < len(seed['paragraph_ids']) <= 10 and len(set(seed['paragraph_ids'])) == len(seed['paragraph_ids']), 'Seed block count')
    panel = json.loads((ROOT / 'method/experiments/dense-r1s1-20261112/panels/testmini.json').read_bytes())['tasks']
    require([(row['statement'], row['report']) for row in panel] == [(row['statement'], row['report']) for row in benchmark], 'Public panel order differs')

    cases = json.loads((ROOT / 'scoring/supplement/case_evidence.json').read_bytes())
    for case in cases:
        report = json.loads((ROOT / 'benchmark/reports' / case['report']).read_bytes())
        blocks = {row['id']: row for row in report['context']}
        for block in case['blocks']:
            require(block['context'] == blocks[block['id']]['context'], f"Case excerpt differs: {case['example_id']}, block {block['id']}")
    print('PASS: 700 benchmark claims, 255 filing identities, frozen Top-10 and case original blocks', flush=True)

    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    for arguments in (
        [str(ROOT / 'scoring/verify_current_paper.py')],
        [str(ROOT / 'verify_manuscript.py'), '--manuscript', str(ROOT / 'reference/experiments.tex'),
         '--supplement', str(ROOT / 'scoring'), '--source-predictions', str(ROOT / 'verification/latest-manuscript-predictions.csv')],
    ):
        subprocess.run([sys.executable, *arguments], cwd=ROOT, env=environment, check=True)
    print('PASS: complete offline evidence verification; no model inference', flush=True)


if __name__ == '__main__':
    main()
