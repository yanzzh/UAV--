"""Predeclared development training controls; never reads formal test scenarios."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import uuid

import numpy as np
import torch

from common.packet import Packet
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline
from stage1_routing.packet_route_simulator import PacketRouteSimulator
from stage1_routing.train_router import GNNTrainer, GNNTrainingConfig
from stage1_routing.ts_gnn_router import TSGNNRouterAgent, local_deadline_action

ROOT = Path(__file__).resolve().parent
DEADLINES = (100., 200., 350.)
ARMS = {
    'existing': dict(lr=1e-4, batch_size=8, train_start_size=64, optimize_interval=4,
                     eps_decay=12000., target_update_per_step=False, exploration_prior_prob=0.),
    'tuned_uniform': dict(lr=3e-4, batch_size=16, train_start_size=128, optimize_interval=4,
                          eps_decay=1500., target_update_per_step=True, exploration_prior_prob=0.),
    'guided': dict(lr=3e-4, batch_size=16, train_start_size=128, optimize_interval=4,
                   eps_decay=1500., target_update_per_step=True, exploration_prior_prob=.8),
}


class Teacher:
    def select_action(self, obs, training=False):
        return local_deadline_action(obs)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(profile, policy, count, seed_base):
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    rows = []
    try:
        env = EnhancedRoutingEnv(profile)
        for seed in range(seed_base, seed_base+count):
            seed_all(seed)
            env.reset()
            if not env._is_connected():
                raise RuntimeError('Connectivity generation exhausted; do not silently accept or replace')
            snapshot = env.get_snapshot()
            for deadline in DEADLINES:
                env.load_snapshot(snapshot)
                agent = LocalBaseline(env, policy) if isinstance(policy, str) else policy
                result = PacketRouteSimulator(env, agent).route_packet(
                    Packet(str(seed), 1, env.source, env.destination, 12000, deadline)).to_dict()
                rows.append(dict(scenario_seed=seed, deadline_ms=deadline, **result))
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
    delivered = [r for r in rows if r['success']]
    metrics = dict(count=len(rows), on_time_rate=float(np.mean([r['on_time'] for r in rows])),
        success_rate=float(np.mean([r['success'] for r in rows])),
        delivered_delay_ms=float(np.mean([r['total_delay_ms'] for r in delivered])) if delivered else None,
        mean_lifetime_ms=float(np.mean([r['total_delay_ms'] for r in rows])),
        attempts_per_packet=float(np.mean([r['transmission_attempts'] for r in rows])),
        repeated_node_rate=float(np.mean([len(r['path'])>len(set(r['path'])) for r in rows])),
        failure_counts=dict(Counter(r['reason'] for r in rows)))
    return dict(metrics=metrics, episodes=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43])
    parser.add_argument('--selection-scenarios', type=int, default=8)
    parser.add_argument('--assessment-scenarios', type=int, default=30)
    parser.add_argument('--profile', type=Path, default=ROOT/'configs/conference_connected_v1.json')
    args = parser.parse_args()
    if not 1 <= args.episodes <= 3000 or not 1 <= args.selection_scenarios <= 100 or not 1 <= args.assessment_scenarios <= 100:
        parser.error('Use bounded development counts')
    if any(not 0 <= s < 100000 for s in args.seeds):
        parser.error('Training seeds must be below 100000')
    profile = json.loads(args.profile.read_text(encoding='utf-8'))
    output = ROOT/'runs/routing_optimization_v1'/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    files = ['run_routing_optimization.py', 'stage1_routing/ts_gnn_router.py',
        'stage1_routing/train_router.py', 'stage1_routing/enhanced_routing_env.py',
        'stage1_routing/packet_route_simulator.py', 'stage1_routing/experiment_protocol.py',
        'stage1_routing/budget_policies.py', 'stage1_routing/routing_metrics.py', 'common/packet.py']
    hashes = {}
    for file in files:
        target = output/'source_snapshot'/file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/file, target)
        hashes[file] = hashlib.sha256(target.read_bytes()).hexdigest()
    (output/'manifest.json').write_text(json.dumps(dict(profile=profile, arms=ARMS,
        args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        selection_seed_base=118000, assessment_seed_base=119000,
        deadlines_ms=DEADLINES, validation_only=True, fixed_link_attempts=1,
        source_sha256=hashes, profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        python=__import__('sys').version, torch=torch.__version__,
        limitations=['single-packet training/evaluation; offered-load assessment pending',
                     'strict expiry: success rate equals on-time rate, not eventual delivery',
                     'critical source archive, not a standalone project distribution']), indent=2), encoding='utf-8')
    print('OUTPUT:', output, flush=True)
    report = dict(baselines={}, runs=[])
    for method in ('geographic', 'min_delay', 'speed_max', 'deadline_speed', 'twohop_budget', 'local_teacher'):
        report['baselines'][method] = evaluate(profile, Teacher() if method=='local_teacher' else method,
                                               args.assessment_scenarios, 119000)
        print('baseline', method, report['baselines'][method]['metrics'], flush=True)
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for seed in args.seeds:
        for arm, changes in ARMS.items():
            seed_all(seed)
            config = GNNTrainingConfig()
            config.env_config.update(profile)
            config.training_deadlines_ms = DEADLINES
            config.num_episodes = args.episodes
            config.eval_interval = 100
            config.eval_episodes = args.selection_scenarios
            config.validation_seed_base = 118000
            config.agent_config.update(changes)
            folder = output/f'{arm}_seed_{seed}'
            config.save_dir, config.checkpoint_dir, config.log_dir = str(folder), str(folder/'checkpoints'), str(folder/'logs')
            trainer = GNNTrainer(config)
            torch.set_num_threads(2)
            history, selection, best_key, best_episode = [], [], None, None
            try:
                for episode in range(args.episodes+1):
                    if episode == 0 or episode%100 == 0 or episode==args.episodes:
                        evaluation = evaluate(profile, trainer.agent, args.selection_scenarios, 118000)
                        metrics = evaluation['metrics']
                        key = (metrics['on_time_rate'], -metrics['attempts_per_packet'], -metrics['mean_lifetime_ms'])
                        selection.append(dict(episode=episode, metrics=metrics))
                        if best_key is None or key>best_key:
                            best_key, best_episode = key, episode
                            trainer.agent.save(str(folder/'checkpoints/best_model.pth'))
                        print(seed, arm, 'episode', episode, metrics, flush=True)
                    if episode==args.episodes:
                        break
                    result = trainer.train_episode()
                    history.append(dict(episode=episode+1, deadline_ms=trainer.env.deadline, **result))
                trainer.agent.save(str(folder/'checkpoints/final_model.pth'))
                steps = trainer.agent.steps_done
                optimizer_steps = int(next(iter(trainer.agent.optimizer.state.values()))['step'].item()) if trainer.agent.optimizer.state else 0
                final_epsilon = config.agent_config['eps_end']+(config.agent_config['eps_start']-config.agent_config['eps_end'])*math.exp(-steps/config.agent_config['eps_decay'])
                trainer.agent.load(str(folder/'checkpoints/best_model.pth'))
                assessment = evaluate(profile, trainer.agent, args.assessment_scenarios, 119000)
                record = dict(seed=seed, arm=arm, best_episode=best_episode, selection=selection,
                    training=history, optimizer_steps=optimizer_steps, exploration_steps=steps,
                    final_epsilon=final_epsilon, assessment=assessment)
                (folder/'report.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
                report['runs'].append(record)
                (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
                print('ASSESSMENT', seed, arm, assessment['metrics'], flush=True)
            finally:
                trainer.writer.close()
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
