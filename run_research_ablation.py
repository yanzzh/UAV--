"""Controlled, bounded multi-seed development of the unvisited-neighbor mask."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--resume', type=Path, help='Resume an existing ablation directory using completed logs')
    args = parser.parse_args()
    if args.episodes < 1 or not 1 <= args.workers <= 3:
        parser.error('Positive episodes and 1..3 workers required')
    output = args.resume.resolve() if args.resume else ROOT / 'runs' / 'ablation_v1' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if args.resume:
        existing = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
        if existing['episodes'] != args.episodes:
            raise ValueError('Resume episodes must match saved manifest')
    else:
        output.mkdir(parents=True)
    cases = [(seed, preferred) for preferred in (False, True) for seed in (42, 43, 44)]
    manifest = dict(seeds=[42, 43, 44], episodes=args.episodes, eval_scenarios_per_deadline=5,
                    eps_decay=2000., varied_factor='prefer_unvisited', validation_only=True,
                    note='Development pilot; conditioned connected training, not final test or superiority claim')
    if not args.resume:
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('OUTPUT:', output, flush=True)

    def run_case(seed, preferred):
        label = f'{"unvisited" if preferred else "recent"}_seed{seed}'
        command = [sys.executable, str(ROOT / 'run_research_stage1.py'), 'train',
                   '--episodes', str(args.episodes), '--scenarios', '5', '--seed', str(seed),
                   '--eps-decay', '2000', '--connected-training']
        if preferred:
            command.append('--prefer-unvisited')
        environment = dict(os.environ, PYTHONIOENCODING='utf-8')
        completed = [p for p in sorted(output.glob(label + '*.log'))
                     if any(line.startswith('COMPLETE: ') for line in p.read_text(encoding='utf-8').splitlines())]
        if completed:
            log = completed[-1]
        else:
            previous = list(output.glob(label + '*.log'))
            log = output / (label + (f'.retry{len(previous)}' if previous else '') + '.log')
            with log.open('w', encoding='utf-8') as handle:
                proc = subprocess.run(command, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(f'{label} failed: see {log}')
        lines = log.read_text(encoding='utf-8').splitlines()
        experiment = Path(next(line[len('OUTPUT: '):] for line in lines if line.startswith('OUTPUT: ')))
        if not experiment.exists():
            # Shell pipelines can re-encode non-ASCII parent directories;
            # the unique ASCII basename still identifies the local artifact.
            experiment = ROOT / 'runs' / 'research_v3' / experiment.name
        saved = json.loads((experiment / 'manifest.json').read_text(encoding='utf-8'))
        if saved['args']['seed'] != seed or saved['args']['prefer_unvisited'] != preferred or saved['args']['episodes'] != args.episodes:
            raise ValueError(f'Cached run parameters mismatch for {label}')
        report = json.loads((experiment / 'report.json').read_text(encoding='utf-8'))
        best = max(report['validation'], key=lambda v: (v['macro']['on_time_rate'], v['macro']['success_rate'],
                                                       -v['macro']['avg_delay'], -v['macro']['avg_hops']))
        return dict(label=label, seed=seed, prefer_unvisited=preferred, experiment=str(experiment),
                    best_episode=best['episode'], selected_validation=best['macro'],
                    final_validation=report['validation'][-1]['macro'],
                    exploration_steps=report['exploration_steps'])

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(run_case, *case) for case in cases]
        for job in as_completed(pending):
            row = job.result()
            results.append(row)
            print('COMPLETE:', row['label'], row['selected_validation'], flush=True)
            (output / 'progress.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    paired = []
    for seed in (42, 43, 44):
        old = next(r for r in results if r['seed'] == seed and not r['prefer_unvisited'])
        new = next(r for r in results if r['seed'] == seed and r['prefer_unvisited'])
        paired.append(dict(seed=seed, selected_delta=new['selected_validation']['on_time_rate'] - old['selected_validation']['on_time_rate'],
                           final_delta=new['final_validation']['on_time_rate'] - old['final_validation']['on_time_rate']))
    report = dict(cases=results, paired_seed_differences=paired,
                  mean_selected_delta=float(np.mean([r['selected_delta'] for r in paired])),
                  std_selected_delta=float(np.std([r['selected_delta'] for r in paired], ddof=1)),
                  note='Small shared validation set; no statistical superiority or test-set claim')
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('COMPLETE ALL:', output, flush=True)


if __name__ == '__main__':
    main()
