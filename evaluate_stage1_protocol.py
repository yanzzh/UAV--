"""Evaluate a selected checkpoint against local baselines under paired scenarios."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from stage1_routing.experiment_protocol import evaluate_paired
from stage1_routing.ts_gnn_router import TSGNNRouterAgent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', type=Path)
    parser.add_argument('--episodes', type=int, default=50)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    args = parser.parse_args()
    config = json.loads((args.experiment / 'config.json').read_text(encoding='utf-8'))
    env_config = dict(config['env_config'])
    env_config['service_class'] = ServiceClass[env_config['service_class']]
    agent = TSGNNRouterAgent(config['agent_config'])
    agent.load(str(args.experiment / 'checkpoints' / 'best_model.pth'))
    reports = {}
    for connected in (False, True):
        label = 'strict_random' if not connected else 'connected_diagnostic'
        reports[label] = evaluate_paired(EnhancedRoutingEnv(env_config), agent,
                                         args.episodes, args.split, connected)
        for name, report in reports[label].items():
            print(label, name, report['summary'], flush=True)
    output = args.experiment / ('protocol_' + args.split + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json')
    output.write_text(json.dumps(dict(split=args.split, checkpoint='best_model.pth',
                                      protocol='paired_initial_snapshot_v1', reports=reports),
                                 indent=2, ensure_ascii=False), encoding='utf-8')
    print('OUTPUT:', output, flush=True)


if __name__ == '__main__':
    main()
