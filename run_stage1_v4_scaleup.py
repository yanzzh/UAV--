"""Stage 1.4 scaled-up controlled run on research_v5:
Extends the v3 rb_survival arm to 500 episodes / 4 seeds / 25-episode selection
interval, and compares against an rb_time_penalty arm that adds an explicit
-100 target for already-doomed waits (budget exhausted before terminal).
Baselines are re-run under the current source snapshot for a fair reference.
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

ARMS = {
    'rb_surv_out1': dict(
        training_mode='rb_survival',
        rb_time_penalty=False,
        agent_overrides=dict(
            hidden_dim=64,
            num_layers=1,
            message_direction='outgoing',
            rb_survival=True,
            gamma=0.995,
            lr=3e-4,
            batch_size=32,
            tau=0.01,
            eps_decay=3500.0,
            exploration_prior_prob=0.7,
        ),
    ),
    'rb_surv_tp': dict(
        training_mode='rb_survival',
        rb_time_penalty=True,
        agent_overrides=dict(
            hidden_dim=64,
            num_layers=1,
            message_direction='outgoing',
            rb_survival=True,
            rb_time_penalty=True,
            gamma=0.995,
            lr=3e-4,
            batch_size=32,
            tau=0.01,
            eps_decay=3500.0,
            exploration_prior_prob=0.7,
        ),
    ),
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=list(ARMS), default=list(ARMS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--eval-interval', type=int, default=25)
    parser.add_argument('--selection-scenarios', type=int, default=12)
    parser.add_argument('--eval-scenarios', type=int, default=10)
    parser.add_argument('--selection-seed-base', type=int, default=121000)
    parser.add_argument('--eval-seed-base', type=int, default=120100)
    parser.add_argument('--skip-baselines', action='store_true')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--tag', type=str, default='scaleup')
    parser.add_argument('--profile', type=Path, default=ROOT / 'configs' / 'conference_connected_v2.json')
    args = parser.parse_args()

    if any(not 0 <= s < 100000 for s in args.seeds):
        parser.error('Training seeds must be in [0, 100000)')
    if not (100000 <= args.selection_seed_base < 200000 and 100000 <= args.eval_seed_base < 200000):
        parser.error('Development seeds must stay in [100000, 200000)')

    profile = json.loads(args.profile.read_text(encoding='utf-8'))
    output = ROOT / 'runs' / 'stage1_v4_scaleup' / (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{args.tag}_{uuid.uuid4().hex[:8]}"
    )
    output.mkdir(parents=True)

    sources = [
        'run_stage1_v4_scaleup.py',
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

    manifest = dict(
        profile=profile,
        arms={k: ARMS[k] for k in args.arms},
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

    torch.set_num_threads(max(1, args.threads))

    baselines = {}
    if not args.skip_baselines:
        for name in ('geographic', 'speed_max', 'deadline_speed', 'load_aware_deadline'):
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

    runs = []
    for arm_name in args.arms:
        arm_spec = ARMS[arm_name]
        training_mode = arm_spec['training_mode']
        agent_cfg = {
            'node_feature_dim': profile['graph_node_feature_dim'],
            'edge_feature_dim': profile['graph_edge_feature_dim'],
            'action_dim': profile['max_neighbors'],
            'memory_size': 50000,
            'eps_start': 1.0,
            'eps_end': 0.05,
            'train_start_size': 256,
            'optimize_interval': 4,
            **arm_spec['agent_overrides'],
        }
        for seed in args.seeds:
            seed_all(seed)
            agent = TSGNNRouterAgent(agent_cfg)
            folder = output / f'{arm_name}_seed_{seed}'
            ckpt_dir = folder / 'checkpoints'
            ckpt_dir.mkdir(parents=True, exist_ok=True)

            step_counter = [0]
            history = []
            selection_log = []
            best_key = None
            best_ep = 0
            # Consecutive decline counter: used to detect late-training strategy
            # degradation (seed43-type in v3) without changing selection rules.
            decline_streak = 0
            last_on_time = None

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
                    if last_on_time is not None and sel['on_time_rate'] < last_on_time:
                        decline_streak += 1
                    else:
                        decline_streak = 0
                    last_on_time = sel['on_time_rate']
                    if best_key is None or key > best_key:
                        best_key, best_ep = key, ep
                        agent.save(str(ckpt_dir / 'best_model.pth'))
                    print(f'[{arm_name} seed={seed} ep={ep} decline={decline_streak}] SEL:', sel, flush=True)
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
                    training_mode=training_mode,
                    rb_time_penalty=arm_spec['rb_time_penalty'],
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
                arm=arm_name,
                seed=seed,
                best_episode=best_ep,
                best_sha256=hashlib.sha256(best_path.read_bytes()).hexdigest(),
                total_transitions=step_counter[0],
                max_decline_streak=decline_streak,
                selection=selection_log,
                eval_metrics=ev['metrics'],
            )
            runs.append(rec)
            (folder / 'report.json').write_text(json.dumps(dict(rec, training=history), indent=2), encoding='utf-8')
            print(f'[{arm_name} seed={seed} best_ep={best_ep}] EVAL:', ev['metrics'], flush=True)

    summary = dict(baselines=baselines, runs=runs, audit_passed=True)
    (output / 'report.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
