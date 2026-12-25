"""Exercise stage-1 learning and checkpoint round-trip using a small scenario."""

import os
import random
import tempfile

import numpy as np
import torch

from stage1_routing.train_router import GNNTrainer, GNNTrainingConfig
from stage1_routing.ts_gnn_router import TSGNNRouterAgent


def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    config = GNNTrainingConfig()
    config.env_config.update(num_nodes=10, area_size=1000.0, comm_range=600.0,
                             graph_max_nodes=10, max_steps=15)
    config.agent_config.update(hidden_dim=32, batch_size=2, train_start_size=2,
                               optimize_interval=1, memory_size=100)
    with tempfile.TemporaryDirectory(prefix='stage1-smoke-') as output:
        config.save_dir = output
        config.checkpoint_dir = os.path.join(output, 'checkpoints')
        config.log_dir = os.path.join(output, 'logs')
        trainer = GNNTrainer(config)
        try:
            before = [p.detach().clone() for p in trainer.agent.policy_net.parameters()]
            for _ in range(5):
                result = trainer.train_episode()
                if not np.isfinite(result['loss']):
                    raise AssertionError('Non-finite loss')
            if not any(not torch.equal(a, b) for a, b in
                       zip(before, trainer.agent.policy_net.parameters())):
                raise AssertionError('Training did not update model parameters')
            path = os.path.join(config.checkpoint_dir, 'smoke.pth')
            trainer.agent.save(path)
            restored = TSGNNRouterAgent(config.agent_config)
            restored.load(path)
            for key, value in trainer.agent.policy_net.state_dict().items():
                torch.testing.assert_close(value, restored.policy_net.state_dict()[key])
            metrics = trainer.evaluate(num_episodes=3)
            print('PASS: 5 training episodes, parameter update, checkpoint round-trip')
            print('Evaluation:', metrics)
        finally:
            trainer.writer.close()


if __name__ == '__main__':
    main()
