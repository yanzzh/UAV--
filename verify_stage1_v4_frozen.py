"""Stage 1.4 frozen-model paired verification on fresh scenarios (seeds 120200+).

Evaluates the 4 best rb_surv_tp checkpoints (equal-weight ensemble is NOT
assumed; each seed is reported separately), the teacher baselines, and the
rb_surv_out1 arm for reference, on new topology seeds disjoint from
selection (121000+) and prior development eval (120100-120109).
Reports per-scenario paired differences and exploratory 95% intervals.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from audit_concurrent_report import audit_case
from stage1_routing.concurrent_trainer import evaluate_concurrent_scenarios
from stage1_routing.ts_gnn_router import TSGNNRouterAgent

ROOT = Path(__file__).resolve().parent


def load_agent(ckpt_path, profile):
    agent = TSGNNRouterAgent({
        'node_feature_dim': profile['graph_node_feature_dim'],
        'edge_feature_dim': profile['graph_edge_feature_dim'],
        'action_dim': profile['max_neighbors'],
    })
    agent.load(str(ckpt_path))
    return agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--arms', nargs='+', default=['rb_surv_tp', 'rb_surv_out1'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    parser.add_argument('--eval-scenarios', type=int, default=10)
    parser.add_argument('--eval-seed-base', type=int, default=120200)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--tag', type=str, default='v4_frozen_recheck')
    args = parser.parse_args()

    if not (120200 <= args.eval_seed_base < 1000000):
        parser.error('Frozen recheck seeds must be >= 120200 to stay disjoint from prior development ranges')


    run_dir = args.run_dir.resolve()
    profile = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))['profile']
    output = ROOT / 'runs' / 'stage1_v4_frozen_recheck' / f'{args.tag}_{args.eval_seed_base}'
    output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(max(1, args.threads))
    eval_seeds = list(range(args.eval_seed_base, args.eval_seed_base + args.eval_scenarios))

    results = {}

    # Baselines on the same fresh seeds
    for name in ('geographic', 'speed_max', 'deadline_speed', 'load_aware_deadline'):
        res = evaluate_concurrent_scenarios(
            profile, name, eval_seeds,
            periods_ms=(50.0, 200.0), deadlines_ms=(200.0, 350.0),
            packets_per_case=6, audit_fn=audit_case,
        )
        results[name] = res
        print('BASELINE', name, res['metrics'], flush=True)

    # Frozen model checkpoints, one per training seed
    for arm in args.arms:
        for seed in args.seeds:
            ckpt = run_dir / f'{arm}_seed_{seed}' / 'checkpoints' / 'best_model.pth'
            if not ckpt.exists():
                print('MISSING', ckpt, flush=True)
                continue
            agent = load_agent(ckpt, profile)
            res = evaluate_concurrent_scenarios(
                profile, agent, eval_seeds,
                periods_ms=(50.0, 200.0), deadlines_ms=(200.0, 350.0),
                packets_per_case=6, audit_fn=audit_case,
            )
            results[f'{arm}_seed_{seed}'] = res
            print('MODEL', f'{arm}_seed_{seed}',
                  'sha256=', hashlib.sha256(ckpt.read_bytes()).hexdigest()[:16],
                  res['metrics'], flush=True)

    # Paired per-scenario on-time differences vs the teacher, with
    # exploratory 95% intervals over independent topology seeds.
    teacher = results['load_aware_deadline']['cases']

    def paired_diff(entry):
        by_key = {(c['seed'], c['period_ms'], c['deadline_ms']): c for c in entry['cases']}
        diffs = []
        for c in teacher:
            key = (c['seed'], c['period_ms'], c['deadline_ms'])
            m = by_key.get(key)
            if m is None:
                continue
            pm = sum(p['on_time'] for p in m['packets']) / len(m['packets'])
            pt = sum(p['on_time'] for p in c['packets']) / len(c['packets'])
            diffs.append(pm - pt)
        diffs = np.asarray(diffs, dtype=np.float64)
        if len(diffs) == 0:
            return None
        # Cluster by topology seed: mean per seed, then t-interval over seeds.
        seeds_sorted = sorted({c['seed'] for c in teacher})
        per_seed = []
        for s in seeds_sorted:
            vals = [d for d, c in zip(diffs, teacher) if c['seed'] == s]
            per_seed.append(np.mean(vals))
        per_seed = np.asarray(per_seed)
        mean = float(np.mean(per_seed))
        sd = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0
        half = 1.96 * sd / np.sqrt(len(per_seed)) if len(per_seed) > 1 else float('nan')
        return dict(mean_pp=mean * 100.0, ci_lo_pp=(mean - half) * 100.0,
                    ci_hi_pp=(mean + half) * 100.0, n_scenarios=len(per_seed))

    paired = {}
    for key, res in results.items():
        if key == 'load_aware_deadline':
            continue
        d = paired_diff(res)
        if d is not None:
            paired[key] = d
            print('PAIRED', key, d, flush=True)

    payload = dict(
        run_dir=str(run_dir),
        eval_seeds=eval_seeds,
        baselines={k: v['metrics'] for k, v in results.items()
                   if k in ('geographic', 'speed_max', 'deadline_speed', 'load_aware_deadline')},
        models={k: v['metrics'] for k, v in results.items() if k not in ('geographic', 'speed_max', 'deadline_speed', 'load_aware_deadline')},
        paired_vs_teacher=paired,
    )
    (output / 'report.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print('COMPLETE:', output, flush=True)


if __name__ == '__main__':
    main()
