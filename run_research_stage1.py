"""Versioned development matrix and bounded multi-deadline training (not test)."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import uuid

import networkx as nx
import numpy as np
import torch

from common.flow import Flow
from common.packet import Packet
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.experiment_protocol import LocalBaseline, selection_key
from stage1_routing.packet_route_simulator import PacketRouteSimulator
from stage1_routing.train_router import GNNTrainer, GNNTrainingConfig
from stage1_routing.ts_gnn_router import TSGNNRouterAgent
from stage1_routing.scenario_diagnostics import diagnose_scenario

ROOT = Path(__file__).resolve().parent
DEADLINES = (100., 200., 350., 600.)
METHODS = ('random', 'geographic', 'min_delay', 'deadline_risk', 'speed_max', 'deadline_speed', 'twohop_budget')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def summary(rows):
    good = [r for r in rows if r['on_time']]
    return dict(count=len(rows), on_time_rate=float(np.mean([r['on_time'] for r in rows])),
                reason_counts=dict(Counter(r['reason'] for r in rows)),
                avg_hops=float(np.mean([r['hop_count'] for r in rows])),
                avg_attempts=float(np.mean([r['transmission_attempts'] for r in rows])),
                delivered_delay_ms=float(np.mean([r['total_delay_ms'] for r in good])) if good else None,
                repeated_node_episodes=sum(len(r['path']) > len(set(r['path'])) for r in rows))


def baseline_matrix(profile, count, agent=None, seed_base=100000, selected_methods=None):
    results = {}
    methods = tuple(selected_methods or METHODS) + (('ts_gnn_ddqn',) if agent is not None else ())
    for connected in (False, True):
        label = 'connected_diagnostic' if connected else 'strict_random'
        env = EnhancedRoutingEnv(dict(profile, require_connected_topology=connected))
        buckets = {(deadline, method): [] for deadline in DEADLINES for method in methods}
        reachable = []
        for seed in range(seed_base, seed_base + count):
            seed_all(seed)
            env.reset()
            snapshot = env.get_snapshot()
            reachable.append(nx.has_path(nx.from_numpy_array(env._connectivity_mask), env.source, env.destination))
            for deadline in DEADLINES:
                env.load_snapshot(snapshot)
                diagnostic = diagnose_scenario(env, deadline)
                for method in methods:
                    env.load_snapshot(snapshot)
                    p = Packet(str(seed), seed, env.source, env.destination, 12000, deadline)
                    policy = agent if method == 'ts_gnn_ddqn' else LocalBaseline(env, method)
                    row = PacketRouteSimulator(env, policy).route_packet(p).to_dict()
                    buckets[deadline, method].append(dict(scenario_seed=seed, diagnostic=diagnostic, **row))
        results[label] = dict(initially_reachable_rate=float(np.mean(reachable)), cells={})
        for (deadline, method), rows in buckets.items():
            key = f'{int(deadline)}ms_{method}'
            results[label]['cells'][key] = dict(summary=summary(rows), episodes=rows)
            results[label]['cells'][key]['summary']['diagnostic_counts'] = dict(Counter(r['diagnostic']['diagnostic_label'] for r in rows))
            eligible = [r for r in rows if r['diagnostic']['diagnostic_label'] == 'static_nominal_within_budget']
            results[label]['cells'][key]['summary']['nominal_eligible_count'] = len(eligible)
            results[label]['cells'][key]['summary']['on_time_rate_nominal_eligible'] = float(np.mean([r['on_time'] for r in eligible])) if eligible else None
            print(label, key, results[label]['cells'][key]['summary'], flush=True)
    return results


def stream_diagnostic(profile, count):
    # A serial packet processor with scheduled arrivals; not concurrent MAC or FRER.
    results = {}
    for connected in (False, True):
        for method in METHODS:
            seed_all(100500)
            env = EnhancedRoutingEnv(dict(profile, require_connected_topology=connected))
            env.reset()
            env.advance_time(1000.)
            initial_reachable = nx.has_path(nx.from_numpy_array(env._connectivity_mask), env.source, env.destination)
            flow = Flow(1, env.source, env.destination, 350., 1, 1., 12000, 'control', period_ms=50.)
            rows = PacketRouteSimulator(env, LocalBaseline(env, method)).run_flow(flow, count)
            records = [dict(creation_time_ms=r.packet.creation_time_ms, **r.to_dict()) for r in rows]
            key = ('connected_' if connected else 'strict_') + method
            results[key] = dict(initially_reachable=initial_reachable, summary=summary(records),
                                final_time_ms=env.simulation_time_ms, episodes=records)
    return results


def train_development(profile, output, seed, episodes, eval_count, connected, eps_decay=12000.):
    seed_all(seed)
    config = GNNTrainingConfig()
    config.env_config.update(profile)
    config.env_config['require_connected_topology'] = connected
    config.training_deadlines_ms = DEADLINES
    config.num_episodes = episodes
    config.agent_config.update(train_start_size=64, optimize_interval=4, eps_decay=eps_decay)
    config.save_dir = str(output)
    config.checkpoint_dir = str(output / 'checkpoints')
    config.log_dir = str(output / 'logs')
    trainer = GNNTrainer(config)
    torch.set_num_threads(2)
    before = [p.detach().clone() for p in trainer.agent.policy_net.parameters()]
    history, validation = [], []
    best = (-float('inf'),) * 4
    try:
        for episode in range(episodes + 1):
            if episode == 0 or episode % 50 == 0 or episode == episodes:
                cells = []
                saved_deadline = config.env_config['deadline']
                for deadline in DEADLINES:
                    config.env_config['deadline'] = deadline
                    metrics = trainer.evaluate(eval_count, seed_base=101000)
                    cells.append(dict(deadline_ms=deadline, **metrics))
                config.env_config['deadline'] = saved_deadline
                avg = {key: float(np.mean([c[key] for c in cells]))
                       for key in ('on_time_rate', 'success_rate', 'avg_delay', 'avg_hops')}
                validation.append(dict(episode=episode, cells=cells, macro=avg))
                if selection_key(avg) > best:
                    best = selection_key(avg)
                    trainer.agent.save(str(output / 'checkpoints' / 'best_model.pth'))
                print(f'seed={seed} episode={episode} validation={avg}', flush=True)
            if episode == episodes:
                break
            row = trainer.train_episode()
            if not all(np.isfinite(row[k]) for k in ('reward', 'loss', 'delay')):
                raise RuntimeError(f'Non-finite result: {row}')
            history.append(dict(episode=episode + 1, deadline_ms=trainer.env.deadline, **row))
        changed = any(not torch.equal(a, b) for a, b in zip(before, trainer.agent.policy_net.parameters()))
        if not changed:
            raise RuntimeError('No parameter update')
        trainer.agent.save(str(output / 'checkpoints' / 'final_model.pth'))
        return dict(seed=seed, parameter_update=changed, training=history, validation=validation,
                    training_deadlines_ms=DEADLINES, start_size=64, optimize_interval=4,
                    connected_training=connected, exploration_steps=trainer.agent.steps_done)
    finally:
        trainer.writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['matrix', 'train'])
    parser.add_argument('--scenarios', type=int, default=10)
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--connected-training', action='store_true')
    parser.add_argument('--checkpoint', type=str, help='Optional trained checkpoint for paired matrix')
    parser.add_argument('--prefer-unvisited', action='store_true', help='Single-factor candidate mask ablation')
    parser.add_argument('--eps-decay', type=float, default=12000.)
    parser.add_argument('--scenario-seed-base', type=int, default=100000)
    parser.add_argument('--methods', nargs='+', choices=METHODS)
    parser.add_argument('--skip-serial-stream', action='store_true')
    parser.add_argument('--profile', type=Path, default=ROOT/'configs/research_v3.json')
    args = parser.parse_args()
    if min(args.scenarios, args.episodes, args.eps_decay) <= 0 or args.scenarios > 1000:
        parser.error('Positive counts required, scenarios <= 1000')
    if args.scenario_seed_base < 100000 or args.scenario_seed_base + args.scenarios > 200000:
        parser.error('Development scenarios must remain in validation range [100000,200000)')
    profile = json.loads(args.profile.read_text(encoding='utf-8'))
    profile['prefer_unvisited'] = args.prefer_unvisited
    output = ROOT / 'runs' / profile.get('scenario_protocol', profile.get('simulation_revision', 'research')) / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + args.mode + '_' + uuid.uuid4().hex[:10])
    output.mkdir(parents=True)
    source_files = ['stage1_routing/enhanced_routing_env.py', 'stage1_routing/train_router.py',
                    'stage1_routing/ts_gnn_router.py', 'stage1_routing/packet_route_simulator.py',
                    'stage1_routing/experiment_protocol.py', 'run_research_stage1.py']
    source_files.append('stage1_routing/scenario_diagnostics.py')
    source_files.append('stage1_routing/budget_policies.py')
    manifest = dict(profile=profile, args={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}, validation_only=True,
                    profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
                    python=__import__('sys').version, torch=torch.__version__,
                    hashes={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in source_files})
    agent = None
    if args.checkpoint:
        checkpoint = Path(args.checkpoint)
        manifest['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        agent = TSGNNRouterAgent()
        agent.load(str(checkpoint))
        torch.set_num_threads(2)
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('OUTPUT:', output, flush=True)
    if args.mode == 'matrix':
        report = dict(matrix=baseline_matrix(profile, args.scenarios, agent, args.scenario_seed_base, args.methods),
                      stream=None if args.skip_serial_stream else stream_diagnostic(profile, 10))
    else:
        report = train_development(profile, output, args.seed, args.episodes, args.scenarios,
                                   args.connected_training or profile.get('require_connected_topology', False), args.eps_decay)
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
