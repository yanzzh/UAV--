"""Compare paired outcomes; report diagnostic flags without claiming causation."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    data = json.loads(args.report.read_text(encoding='utf-8'))
    analysis = {}
    for scene, methods in data['reports'].items():
        model = methods['ts_gnn_ddqn']['episodes']
        greedy = methods['geographic']['episodes']
        analysis[scene] = {}
        for name, report in methods.items():
            rows = report['episodes']
            analysis[scene][name] = dict(
                **report['summary'],
                repeated_node_episodes=sum(len(r['path']) > len(set(r['path'])) for r in rows),
                repeated_node_visits=sum(len(r['path']) - len(set(r['path'])) for r in rows),
                initially_unreachable_failures=sum(not r['initially_reachable'] and not r['on_time'] for r in rows))
        losses = [(a, b) for a, b in zip(model, greedy) if not a['on_time'] and b['on_time']]
        wins = [(a, b) for a, b in zip(model, greedy) if a['on_time'] and not b['on_time']]
        analysis[scene]['paired_difference'] = dict(model_only_wins=len(wins), greedy_only_wins=len(losses),
            examples=[dict(seed=a['seed'], model_path=a['path'], greedy_path=b['path'],
                           model_reason=a['reason'], greedy_reason=b['reason']) for a, b in losses[:3]])
        if losses and 'initial_positions' in losses[0][0]:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            for ax, (a, b) in zip(axes, losses[:2]):
                positions = np.asarray(a['initial_positions'])
                ax.scatter(*positions.T, s=15, color='gray')
                for row, color, label in ((a, 'tab:red', 'TS-GNN/DDQN'), (b, 'tab:blue', 'Geographic')):
                    xy = positions[row['path']]
                    ax.plot(*xy.T, color=color, alpha=.65, label=f"{label}: {row['hop_count']} hops")
                ax.set_title(f"Seed {a['seed']} (initial positions)")
                ax.set_aspect('equal')
                ax.legend()
            fig.tight_layout()
            fig.savefig(args.report.parent / (args.report.stem + '_' + scene + '_paths.png'), dpi=160)
            plt.close(fig)
    output = args.report.with_name(args.report.stem + '_analysis.json')
    output.write_text(json.dumps(analysis, indent=2, ensure_ascii=False), encoding='utf-8')
    print(output)
    for scene, result in analysis.items():
        print(scene, result['paired_difference'])


if __name__ == '__main__':
    main()
