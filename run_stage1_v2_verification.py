"""Controlled development verification for Stage 1 v2 (research_v5):
1) Shared action-layer hop deadline feasibility gate + destination retention
2) Local 1-hop busy/queue observability (13-dim node / 9-dim edge)
3) Concurrent-flow RL training alignment under ConcurrentPacketSimulator

Uses validation-range development seeds only (never touches 200000+ test seeds).
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import shutil
import uuid

import numpy as np
import torch

from audit_concurrent_report import audit_case
from stage1_routing.concurrent_trainer import (
    evaluate_concurrent_scenarios,
    train_concurrent_episode,
)
from stage1_routing.ts_gnn_router import TSGNNRouterAgent

ROOT = Path(__file__).resolve().parent


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=120)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43])
    parser.add_argument('--selection-scenarios', type=int, default=10)
    parser.add_argument('--eval-scenarios', type=int, default=10)
    parser.add_argument('--selection-seed-base', type=int, default=121000)
    parser.add_argument('--eval-seed-base', type=int, default=120100)
    parser.add_argument('--eval-interval', type=int, default=40)
    parser.add_argument('--profile', type=Path, default=ROOT / 'configs' / 'conference_connected_v2.json')
    args = parser.parse_args()

    if any(not 0 <= s < 100000 for s in args.seeds):
        parser.error('Training seeds must be in [0, 100000)')
    if not (100000 <= args.selection_seed_base < 200000 and 100000 <= args.eval_seed_base < 200000):
        parser.error('Development seeds must stay within [100000, 200000)')

    profile = json.loads(args.profile.read_text(encoding='utf-8'))
    output = ROOT / 'runs' / 'stage1_v2_verification' / (
        datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid.uuid4().hex[:10]
    )
    output.mkdir(parents=True)

    sources = [
        'run_stage1_v2_verification.py',
        'stage1_routing/enhanced_routing_env.py',
        'stage1_routing/concurrent_simulator.py',
        'stage1_routing/concurrent_trainer.py',
        'stage1_routing/ts_gnn_router.py',
        'stage1_routing/budget_policies.py',
        'stage1_routing/experiment_protocol.py',
        'audit_concurrent_report.py',
    ]
    source_sha = {}
    for file in sources:
        target = output / 'source_snapshot' / file
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / file, target)
        source_sha[file] = hashlib.sha256(target.read_bytes()).hexdigest()

    selection_seeds = list(range(args.selection_seed_base, args.selection_seed_base + args.selection_scenarios))
    eval_seeds = list(range(args.eval_seed_base, args.eval_seed_base + args.eval_scenarios))

    agent_cfg = {
        'node_feature_dim': profile['graph_node_feature_dim'],
        'edge_feature_dim': profile['graph_edge_feature_dim'],
        'action_dim': profile['max_neighbors'],
        'hidden_dim': 96,
        'num_layers': 1,
        'gamma': 0.995,
        'lr': 3e-4,
        'batch_size': 32,
        'memory_size': 50000,
        'eps_start': 1.0,
        'eps_end': 0.05,
        'eps_decay': 2500.0,
        'tau': 0.005,
        'train_start_size': 256,
        'optimize_interval': 4,
        'exploration_prior_prob': 0.7,
    }

    manifest = dict(
        profile=profile,
        agent_config=agent_cfg,
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        selection_seeds=selection_seeds,
        eval_seeds=eval_seeds,
        validation_only=True,
        source_sha256=source_sha,
        profile_sha256=hashlib.sha256(args.profile.read_bytes()).hexdigest(),
        torch=torch.__version__,
    )
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('OUTPUT:', output, flush=True)

    torch.set_num_threads(2)

    # 1. Evaluate all baselines under identical research_v5 rules (shared mask + destination retention)
    baselines = {}
    for name in ('geographic', 'speed_max', 'deadline_speed', 'local_teacher', 'load_aware_deadline'):
        res = evaluate_concurrent_scenarios(
            profile,
            name,
            eval_seeds,
            periods_ms=(50.0, 200.0),
            deadlines_ms=(200.0, 350.0),
            packets_per_case=6,
            audit_fn=audit_case,
        )
        baselines[name] = res['metrics']
        print('BASELINE', name, res['metrics'], flush=True)

    # 2. Train concurrent-flow TS-GNN models and evaluate frozen best checkpoints
    runs = []
    for seed in args.seeds:
        seed_all(seed)
        agent = TSGNNRouterAgent(agent_cfg)
        folder = output / f'concurrent_gnn_seed_{seed}'
        ckpt_dir = folder / 'checkpoints'
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        step_counter = [0]
        history = []
        selection_log = []
        best_key = None
        best_ep = 0

        for ep in range(args.episodes + 1):
            if ep == 0 or ep % args.eval_interval == 0 or ep == args.episodes:
                sel = evaluate_concurrent_scenarios(
                    profile,
                    agent,
                    selection_seeds,
                    periods_ms=(50.0, 200.0),
                    deadlines_ms=(200.0, 350.0),
                    packets_per_case=6,
                    audit_fn=audit_case,
                )['metrics']
                key = (sel['on_time_rate'], -sel['mean_waiting_ms'], -sel['attempts_per_packet'])
                selection_log.append(dict(episode=ep, metrics=sel))
                if best_key is None or key > best_key:
                    best_key, best_ep = key, ep
                    agent.save(str(ckpt_dir / 'best_model.pth'))
                print(f'SEED {seed} EP {ep} SEL:', sel, flush=True)
            if ep == args.episodes:
                break
            tr = train_concurrent_episode(
                profile,
                agent,
                deadlines_ms=(150.0, 200.0, 350.0),
                periods_ms=(50.0, 100.0, 200.0),
                packets_per_episode=6,
                optimize_interval=agent_cfg['optimize_interval'],
                target_update_per_step=True,
                step_counter=step_counter,
            )
            history.append(dict(episode=ep + 1, **tr))

        agent.save(str(ckpt_dir / 'final_model.pth'))
        best_path = ckpt_dir / 'best_model.pth'
        agent.load(str(best_path))
        ev = evaluate_concurrent_scenarios(
            profile,
            agent,
            eval_seeds,
            periods_ms=(50.0, 200.0),
            deadlines_ms=(200.0, 350.0),
            packets_per_case=6,
            audit_fn=audit_case,
        )
        rec = dict(
            seed=seed,
            best_episode=best_ep,
            best_sha256=hashlib.sha256(best_path.read_bytes()).hexdigest(),
            total_transitions=step_counter[0],
            selection=selection_log,
            eval_metrics=ev['metrics'],
        )
        runs.append(rec)
        (folder / 'report.json').write_text(json.dumps(dict(rec, training=history), indent=2), encoding='utf-8')
        print(f'EVAL SEED {seed} (best_ep={best_ep}):', ev['metrics'], flush=True)

    summary = dict(baselines=baselines, runs=runs, audit_passed=True)
    (output / 'report.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
