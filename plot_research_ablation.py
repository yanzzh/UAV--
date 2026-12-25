"""Display all seeds rather than hiding unstable improvements in a mean."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    report = json.loads((args.directory / 'report.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    seeds = sorted({r['seed'] for r in report['cases']})
    for ax, metric in zip(axes, ('selected_validation', 'final_validation')):
        for offset, preferred in enumerate((False, True)):
            values = [next(r[metric]['on_time_rate'] for r in report['cases'] if r['seed'] == seed and r['prefer_unvisited'] == preferred) for seed in seeds]
            ax.bar(np.arange(len(seeds)) + (offset - .5) * .35, values, .35,
                   label='unvisited preferred' if preferred else 'recent visit mask')
        ax.set_xticks(np.arange(len(seeds)), seeds)
        ax.set(title=metric.replace('_', ' '), xlabel='Training seed', ylabel='Macro on-time ratio', ylim=(0, 1))
        ax.legend(fontsize=8)
    fig.suptitle('Development only: 5 validation scenarios x 4 deadlines; no test-set claim')
    fig.tight_layout()
    path = args.directory / 'paired_seed_comparison.png'
    fig.savefig(path, dpi=180)
    print(path)


if __name__ == '__main__':
    main()
