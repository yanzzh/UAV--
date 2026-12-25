"""Scenario-paired assessment and learning curves for completed development runs."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from run_routing_optimization import evaluate
from stage1_routing.ts_gnn_router import TSGNNRouterAgent


def scenario_rates(evaluation):
    grouped = {}
    for row in evaluation['episodes']:
        grouped.setdefault(row['scenario_seed'], []).append(float(row['on_time']))
    return {k:float(np.mean(v)) for k,v in grouped.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    path = args.directory/'report.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    manifest = json.loads((args.directory/'manifest.json').read_text(encoding='utf-8'))
    expected = {(s,a) for s in manifest['args']['seeds'] for a in manifest['arms']}
    if {(r['seed'],r['arm']) for r in report['runs']} != expected:
        raise RuntimeError('Incomplete planned runs; do not summarize a selected subset')
    rng = np.random.default_rng(19017)
    pairs = []
    checkpoint_hashes = {}
    replayed = 0
    for run in report['runs']:
        checkpoint = args.directory/f"{run['arm']}_seed_{run['seed']}/checkpoints/best_model.pth"
        checkpoint_hashes[f"{run['arm']}_seed_{run['seed']}"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        agent = TSGNNRouterAgent()
        agent.load(str(checkpoint))
        torch.set_num_threads(2)
        replay_count = min(2, manifest['args']['assessment_scenarios'])
        replay = evaluate(manifest['profile'], agent, replay_count, manifest['assessment_seed_base'])
        recorded = [r for r in run['assessment']['episodes'] if r['scenario_seed']<manifest['assessment_seed_base']+replay_count]
        if len(replay['episodes']) != len(recorded) or len(recorded) != replay_count*len(manifest['deadlines_ms']):
            raise AssertionError('Incomplete checkpoint replay cohort')
        for actual, original in zip(replay['episodes'], recorded):
            for field in ('scenario_seed','deadline_ms','path','reason','on_time','transmission_attempts'):
                if actual[field] != original[field]:
                    raise AssertionError(f'Checkpoint replay mismatch: {field}')
            if abs(actual['total_delay_ms']-original['total_delay_ms'])>1e-8:
                raise AssertionError('Checkpoint replay timing mismatch')
            replayed += 1
        candidate = scenario_rates(run['assessment'])
        for method, baseline in report['baselines'].items():
            control = scenario_rates(baseline)
            if candidate.keys() != control.keys():
                raise AssertionError('Unpaired assessment scenarios')
            delta = np.asarray([candidate[k]-control[k] for k in sorted(candidate)])
            draws = delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
            pairs.append(dict(seed=run['seed'], arm=run['arm'], reference=method,
                on_time_delta=float(delta.mean()), exploratory_ci95=np.quantile(draws,[.025,.975]).tolist()))
    aggregates = []
    for arm in manifest['arms']:
        rows = [r for r in report['runs'] if r['arm']==arm]
        rates = [r['assessment']['metrics']['on_time_rate'] for r in rows]
        aggregates.append(dict(arm=arm, training_seeds=len(rows), on_time_rates=rates,
            mean=float(np.mean(rates)), sample_sd=float(np.std(rates,ddof=1)) if len(rates)>1 else None,
            best_episodes=[r['best_episode'] for r in rows],
            optimizer_steps=[r['optimizer_steps'] for r in rows], final_epsilons=[r['final_epsilon'] for r in rows]))
    result = dict(aggregates=aggregates, scenario_paired=pairs,
        frozen_checkpoint_sha256=checkpoint_hashes, replayed_episodes=replayed,
        report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        note='Development; only two training initializations. Scenario bootstrap per run; no multiplicity correction, not formal test superiority.')
    # Earlier trainer config.json files stored its default evaluation schedule,
    # while the external experiment loop used the manifest schedule. Preserve
    # those original files and explicitly archive the actual executed schedule.
    schedule = dict(selection_seed_base=manifest['selection_seed_base'],
                    selection_scenarios=manifest['args']['selection_scenarios'],
                    selection_interval_episodes=100, include_initial_and_final=True,
                    assessment_seed_base=manifest['assessment_seed_base'],
                    assessment_scenarios=manifest['args']['assessment_scenarios'],
                    note='External experiment loop schedule takes precedence over trainer default schedule fields')
    (args.directory/'effective_evaluation_schedule.json').write_text(json.dumps(schedule,indent=2),encoding='utf-8')
    (args.directory/'paired_analysis.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    seeds = manifest['args']['seeds']
    fig, axes = plt.subplots(1,len(seeds),figsize=(6*len(seeds),4),squeeze=False,sharey=True)
    for ax, seed in zip(axes.flat,seeds):
        for run in report['runs']:
            if run['seed']==seed:
                ax.plot([s['episode'] for s in run['selection']],
                        [100*s['metrics']['on_time_rate'] for s in run['selection']],marker='o',label=run['arm'])
        ax.set_title(f'Training seed {seed}')
        ax.set_xlabel('Training episodes')
        ax.set_ylabel('Selection-set on-time rate (%)')
        ax.grid(alpha=.2)
        ax.set_ylim(-2,102)
        ax.legend()
    fig.suptitle('Predeclared training controls; selection set only')
    fig.tight_layout()
    fig.savefig(args.directory/'learning_curves.png',dpi=180)
    plt.close(fig)
    for row in aggregates:
        print(json.dumps(row))
    print('BASELINES:',json.dumps({k:v['metrics']['on_time_rate'] for k,v in report['baselines'].items()}))


if __name__ == '__main__':
    main()
