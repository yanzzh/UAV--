"""Scenario-paired exploratory analysis, clustering deadline variants by seed."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def paired_stat(delta, rng):
    delta = np.asarray(delta, dtype=float)
    bootstrap = delta[rng.randint(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
    return dict(count=len(delta), mean_difference=float(delta.mean()),
                bootstrap_95_percentile_interval=[float(x) for x in np.percentile(bootstrap, [2.5, 97.5])],
                positive_difference_scenarios=int((delta > 0).sum()), negative_difference_scenarios=int((delta < 0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text(encoding='utf-8'))
    rng = np.random.RandomState(17)
    methods = ('geographic', 'speed_max', 'deadline_speed', 'twohop_budget')
    deadlines = (100, 200, 350, 600)
    analysis = dict(exploratory=True, multiple_comparison_adjustment=False,
                    uncertainty='scenario sampling only; excludes simulator/model uncertainty', scenes={})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (scene, content) in zip(axes, report['matrix'].items()):
        cells = content['cells']
        analysis['scenes'][scene] = {}
        for method in methods:
            values = [cells[f'{d}ms_{method}']['summary']['on_time_rate'] for d in deadlines]
            ax.plot(deadlines, values, marker='o', label=method)
        count = cells['100ms_geographic']['summary']['count']
        ax.set(title=f'{scene} ({count} scenarios)', xlabel='Deadline (ms)', ylabel='On-time delivery ratio', ylim=(-.02, 1.02))
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
        for candidate in ('deadline_speed', 'twohop_budget'):
            for reference in ('geographic', 'speed_max'):
                per_deadline = {}
                vectors = []
                expected_seeds = None
                for d in deadlines:
                    a = {r['scenario_seed']: r['on_time'] for r in cells[f'{d}ms_{candidate}']['episodes']}
                    b = {r['scenario_seed']: r['on_time'] for r in cells[f'{d}ms_{reference}']['episodes']}
                    if set(a) != set(b):
                        raise ValueError('Unpaired scenario sets')
                    seeds = sorted(a)
                    if expected_seeds is not None and seeds != expected_seeds:
                        raise ValueError('Deadline variants must share scenario seeds')
                    expected_seeds = seeds
                    delta = np.array([float(a[s]) - float(b[s]) for s in seeds])
                    vectors.append(delta)
                    per_deadline[str(d)] = paired_stat(delta, rng)
                # Resample seeds, keeping all four deadline variants together.
                macro = paired_stat(np.asarray(vectors).mean(axis=0), rng)
                analysis['scenes'][scene][candidate + '_vs_' + reference] = dict(per_deadline=per_deadline, macro=macro)
    fig.suptitle('Development validation only; intervals exploratory, not confirmatory')
    fig.tight_layout()
    fig.savefig(args.directory / 'budget_controls.png', dpi=180)
    plt.close(fig)
    (args.directory / 'paired_analysis.json').write_text(json.dumps(analysis, indent=2), encoding='utf-8')
    print(args.directory / 'paired_analysis.json')
    for scene, comparisons in analysis['scenes'].items():
        print(scene, 'twohop vs geographic', comparisons['twohop_budget_vs_geographic']['macro'])


if __name__ == '__main__':
    main()
