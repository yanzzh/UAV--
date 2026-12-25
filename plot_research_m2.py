"""Standalone scientific figures from saved M2 development results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix', type=Path)
    parser.add_argument('concurrent', type=Path)
    args = parser.parse_args()
    matrix = json.loads((args.matrix / 'report.json').read_text(encoding='utf-8'))
    concurrent = json.loads((args.concurrent / 'report.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, scene in zip(axes, ('strict_random', 'connected_diagnostic')):
        cells = matrix['matrix'][scene]['cells']
        for method in ('geographic', 'min_delay', 'deadline_risk', 'ts_gnn_ddqn'):
            deadlines = [100, 200, 350, 600]
            values = [cells[f'{d}ms_{method}']['summary']['on_time_rate'] for d in deadlines]
            ax.plot(deadlines, values, marker='o', label=method)
        count = next(iter(cells.values()))['summary']['count']
        ax.set(title=scene + f' ({count} scenarios; development only)', xlabel='Deadline (ms)', ylabel='On-time delivery ratio', ylim=(-.02, 1.02))
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.matrix / 'deadline_comparison.png', dpi=180)
    plt.close(fig)
    rows = concurrent['summary']
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [(50., False), (50., True), (200., False), (200., True)]
    x = np.arange(len(labels))
    for offset, method in enumerate(('geographic', 'min_delay', 'deadline_risk')):
        values = [next(r['on_time_rate'] for r in rows if r['period_ms'] == p and r['fault'] == f and r['method'] == method) for p, f in labels]
        ax.bar(x + (offset - 1) * .23, values, width=.23, label=method)
    ax.set_xticks(x, [f'{p:g}ms period\n{"outage" if f else "no outage"}' for p, f in labels])
    ax.set(ylabel='On-time delivery ratio', ylim=(0, 1), title=f'Half-duplex shared resources ({rows[0]["count"]} packets/cell)')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.concurrent / 'outage_comparison.png', dpi=180)
    plt.close(fig)
    print(args.matrix / 'deadline_comparison.png')
    print(args.concurrent / 'outage_comparison.png')


if __name__ == '__main__':
    main()
