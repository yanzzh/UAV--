"""Bounded stage-1 trial with isolated, fixed-seed validation and saved evidence."""
import argparse
import json
import os
from pathlib import Path
import random
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage1_routing.train_router import GNNTrainer, GNNTrainingConfig
from stage1_routing.experiment_protocol import selection_key


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate(trainer, seed, episodes):
    return trainer.evaluate(episodes, seed_base=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=300)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval-episodes', type=int, default=50)
    parser.add_argument('--audit', type=Path, help='Re-evaluate best/final checkpoints from a trial')
    parser.add_argument('--reward-mode', choices=['original', 'progress'], default='original')
    args = parser.parse_args()
    if args.episodes < 1 or args.eval_episodes < 1:
        parser.error('episode counts must be positive')
    seed_all(args.seed)
    config = GNNTrainingConfig()
    config.num_episodes = args.episodes
    config.env_config.update(reward_mode=args.reward_mode, queue_reference_ms=10.0)
    # Retain the 40-node training scenario and default exploration schedule.
    root = Path(__file__).resolve().parent
    output = root / 'runs' / 'stage1_trial' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + f'_seed{args.seed}')
    config.save_dir = str(output)
    config.checkpoint_dir = str(output / 'checkpoints')
    config.log_dir = str(output / 'logs')
    trainer = GNNTrainer(config)
    torch.set_num_threads(2)
    initial = [p.detach().clone() for p in trainer.agent.policy_net.parameters()]
    records, evaluations = [], []
    best_score = (-float('inf'),) * 4
    try:
        if args.audit:
            paired = {'initial': validate(trainer, 100042, args.eval_episodes)}
            for label in ('best', 'final'):
                trainer.agent.load(str(args.audit / 'checkpoints' / (label + '_model.pth')))
                paired[label] = validate(trainer, 100042, args.eval_episodes)
                print(label, paired[label], flush=True)
            with open(args.audit / 'paired_validation.json', 'w', encoding='utf-8') as handle:
                json.dump(dict(validation_seed=100042, episodes=args.eval_episodes,
                               seed=args.seed, metrics=paired), handle, indent=2)
            print('PAIRED AUDIT:', args.audit, flush=True)
            return
        for episode in range(args.episodes + 1):
            if episode == 0 or episode % 50 == 0 or episode == args.episodes:
                metrics = validate(trainer, 100042, args.eval_episodes)
                evaluations.append(dict(episode=episode, **metrics))
                # Comparable across reward ablations: no reward-dependent terms.
                score = selection_key(metrics)
                if score > best_score:
                    best_score = score
                    trainer.agent.save(os.path.join(config.checkpoint_dir, 'best_model.pth'))
                print(f'Episode {episode}: validation success={metrics["success_rate"]:.1%}, '
                      f'on_time={metrics["on_time_rate"]:.1%}, reward={metrics["avg_reward"]:.2f}', flush=True)
            if episode == args.episodes:
                break
            result = trainer.train_episode()
            if not all(np.isfinite(result[key]) for key in ('loss', 'reward', 'delay')):
                raise RuntimeError(f'Non-finite training result at episode {episode}: {result}')
            records.append(dict(episode=episode + 1, **result))
            for key in ('loss', 'reward', 'delay', 'hops'):
                trainer.writer.add_scalar(f'Train/{key}', result[key], episode + 1)
        changed = any(not torch.equal(a, b) for a, b in zip(initial, trainer.agent.policy_net.parameters()))
        if not changed:
            raise RuntimeError('No model parameter update occurred')
        trainer.agent.save(os.path.join(config.checkpoint_dir, 'final_model.pth'))
        report = dict(seed=args.seed, validation_seed=100042, validation_episodes=args.eval_episodes,
                      torch_version=torch.__version__, device=str(trainer.agent.device),
                      parameter_update=changed, training=records, validation=evaluations,
                      note='Validation only; no held-out test or baseline superiority claim.')
        report['simulation_version'] = 'time_queue_v2'
        report['reward_mode'] = args.reward_mode
        report['selection_rule'] = 'lexicographic_on_time_success_negative_delay_negative_hops'
        with open(output / 'report.json', 'w', encoding='utf-8') as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, key in zip(axes.flat[:3], ('reward', 'loss', 'delay')):
            ax.plot([r[key] for r in records], alpha=.7)
            ax.set_title('Train ' + key)
        axes.flat[3].plot([r['episode'] for r in evaluations], [r['on_time_rate'] for r in evaluations], marker='o')
        axes.flat[3].set_title('Fixed validation on-time rate')
        fig.tight_layout()
        fig.savefig(output / 'curves.png', dpi=150)
        plt.close(fig)
        print('OUTPUT:', output, flush=True)
    finally:
        trainer.writer.close()


if __name__ == '__main__':
    main()
