import unittest
from unittest.mock import patch

import numpy as np
import torch

from stage1_routing.ts_gnn_router import TSGNNRouterAgent, local_deadline_action


def observation(budget):
    nodes = np.zeros((3, 11), dtype=np.float32)
    nodes[:, 5] = [1., .5, .6]
    nodes[0, 6] = budget
    edges = np.zeros((3, 3, 7), dtype=np.float32)
    edges[0, 1, 1:3] = [.2, .6]
    edges[0, 2, 1:3] = [.35, .99]
    return dict(node_features=nodes, node_mask=np.ones(3, dtype=np.float32),
                edge_features=edges, edge_mask=np.ones((3,3), dtype=np.float32), candidate_mask=np.ones(2),
                candidate_node_indices=np.array([1, 2]))


class RoutingOptimizationTests(unittest.TestCase):
    def test_observation_only_teacher_changes_with_budget(self):
        self.assertEqual(local_deadline_action(observation(.5)), 0)
        self.assertEqual(local_deadline_action(observation(1.)), 1)

    def test_teacher_respects_candidate_mask(self):
        obs = observation(.5)
        obs['candidate_mask'][0] = 0
        self.assertEqual(local_deadline_action(obs), 1)

    def test_guided_exploration_does_not_call_network(self):
        agent = TSGNNRouterAgent(dict(hidden_dim=8, num_layers=1, eps_start=1., eps_end=1., exploration_prior_prob=1.))
        with patch.object(agent.policy_net, 'forward', side_effect=AssertionError('unexpected forward')):
            self.assertEqual(agent.select_action(observation(1.), training=True), 1)
        self.assertEqual(agent.steps_done, 1)

    def test_invalid_prior_probability(self):
        with self.assertRaises(ValueError):
            TSGNNRouterAgent(dict(exploration_prior_prob=1.1))

    def test_evaluation_uses_network_even_with_full_exploration_prior(self):
        agent = TSGNNRouterAgent(dict(hidden_dim=8, num_layers=1, exploration_prior_prob=1.))
        with patch.object(agent.policy_net, 'forward', return_value=torch.tensor([[10.,0.]], device=agent.device)):
            self.assertEqual(agent.select_action(observation(1.), training=False), 0)
        self.assertEqual(agent.steps_done, 0)
