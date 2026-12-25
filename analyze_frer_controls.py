"""Scenario-paired development estimates; packets within a scenario are correlated."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from audit_frer_report import audit_frer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    path = args.directory/'report.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    for case in report['cases']:
        audit_frer(case)
    rng = np.random.default_rng(9017)
    comparisons = []
    for period in (50., 200.):
        for fault in (False, True):
            for method in ('geographic', 'speed_max', 'twohop_budget'):
                cases = [c for c in report['cases'] if
                         (c['period_ms'], c['fault'], c['method']) == (period, fault, method)]
                values = {(c['seed'], c['arm']): float(np.mean([r['on_time'] for r in c['original_packets']])) for c in cases}
                seeds = sorted({c['seed'] for c in cases})
                for reference in ('single', 'arq3', 'copy2_same'):
                    delta = np.asarray([values[s, 'copy2_diverse']-values[s, reference] for s in seeds])
                    boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
                    comparisons.append(dict(period_ms=period, fault=fault, method=method,
                        candidate='copy2_diverse', reference=reference, scenarios=len(seeds),
                        on_time_delta=float(delta.mean()), ci95=np.quantile(boot, [.025, .975]).tolist()))
    result = dict(comparisons=comparisons, audit_passed=True,
                  report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  note='Scenario-cluster paired percentile bootstrap; exploratory, no multiplicity correction; not equal resource budgets')
    (args.directory/'paired_analysis.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
    colors = dict(single='#777777', arq3='#0072b2', copy2_same='#e69f00', copy2_diverse='#009e73')
    markers = dict(geographic='o', speed_max='s', twohop_budget='^')
    labels = dict(geographic='Geo', speed_max='Speed', twohop_budget='2-hop')
    for ax, (period, fault) in zip(axes.flat, [(50., False), (50., True), (200., False), (200., True)]):
        for row in report['summary']:
            if (row['period_ms'], row['fault']) != (period, fault):
                continue
            x, y = row['attempts_per_original'], 100*row['on_time_rate']
            ax.scatter(x, y, color=colors[row['arm']], marker=markers[row['method']], s=65)
            ax.annotate(labels[row['method']], (x, y), xytext=(3, 3), textcoords='offset points', fontsize=7)
        ax.set_title(f'Period {period:g} ms; common outage: {fault}')
        ax.set_xlabel('Transmission attempts per original packet')
        ax.set_ylabel('On-time original packets (%)')
        ax.set_ylim(-2, 102)
        ax.grid(alpha=.2)
    handles = [plt.Line2D([], [], marker='o', linestyle='', color=color, label=arm) for arm, color in colors.items()]
    fig.legend(handles=handles, loc='lower center', ncol=4)
    fig.suptitle('Fixed-routing protection controls (development scenarios)')
    fig.tight_layout(rect=(0, .05, 1, .96))
    fig.savefig(args.directory/'reliability_cost.png', dpi=180)
    plt.close(fig)
    print('Audited cases:', len(report['cases']))
    print('Original packets:', sum(len(c['original_packets']) for c in report['cases']))
    print('Physical copies:', sum(len(c['copy_simulation']['packets']) for c in report['cases']))
    print('Paired comparisons:', len(comparisons), '(saved to paired_analysis.json)')


if __name__ == '__main__':
    main()
