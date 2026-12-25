import unittest

import numpy as np

from stage1_routing.enhanced_routing_env import LinkQuality
from stage1_routing.experiment_protocol import LocalBaseline
from test_stage1 import environment


class BudgetPolicyTests(unittest.TestCase):
    def fixture(self, deadline):
        env = environment(area_size=1000., comm_range=2000.)
        env.current_node, env.destination, env.deadline, env.accumulated_delay = 0, 4, deadline, 0.
        env.node_positions[:] = [[0, 0], [200, 0], [500, 0], [800, 0], [1000, 0]]
        env._invalidate_topology_cache()
        env._refresh_topology_cache()
        env._cached_action_neighbors = [(1, LinkQuality(-50, 30, .1, 48.8, 10.)),
                                        (2, LinkQuality(-50, 30, .1, 98.8, 10.))]
        obs = dict(candidate_mask=np.array([1, 1, 0, 0]), candidate_node_indices=np.array([1, 2, -1, -1]),
                   node_mask=np.ones(5), node_features=np.zeros((5, 11)),
                   edge_mask=np.zeros((5, 5)), edge_features=np.zeros((5, 5, 7)))
        obs['node_features'][:, 5] = np.array([1000, 800, 500, 200, 0]) / (1000. * np.sqrt(2.))
        obs['node_features'][4, 8] = 1
        obs['edge_mask'][1, 3] = 1
        obs['edge_features'][1, 3, 1] = 10. / deadline
        obs['edge_features'][1, 3, 2] = .9
        return env, obs

    def test_one_hop_speed_differs_from_two_hop_budget(self):
        env, obs = self.fixture(100.)
        self.assertEqual(LocalBaseline(env, 'speed_max').select_action(obs), 1)
        self.assertEqual(LocalBaseline(env, 'twohop_budget').select_action(obs), 0)

    def test_budget_changes_choice_without_changing_link_cost(self):
        env, obs = self.fixture(100.)
        self.assertEqual(LocalBaseline(env, 'twohop_budget').select_action(obs), 0)
        env, obs = self.fixture(300.)
        self.assertEqual(LocalBaseline(env, 'twohop_budget').select_action(obs), 1)

    def test_mask_is_respected(self):
        env, obs = self.fixture(100.)
        obs['candidate_mask'][0] = 0
        for method in ('speed_max', 'deadline_speed', 'twohop_budget'):
            self.assertEqual(LocalBaseline(env, method).select_action(obs), 1)

    def test_no_candidates_returns_wait_fallback(self):
        env, obs = self.fixture(100.)
        obs['candidate_mask'][:] = 0
        self.assertEqual(LocalBaseline(env, 'twohop_budget').select_action(obs), 0)

    def test_twohop_does_not_use_nonexistent_edge(self):
        env, obs = self.fixture(100.)
        obs['edge_mask'][:] = 0
        self.assertEqual(LocalBaseline(env, 'twohop_budget').select_action(obs), 1)

    def test_forecast_is_observable_without_changing_choice(self):
        env, obs = self.fixture(100.)
        policy = LocalBaseline(env, 'twohop_budget')
        self.assertEqual(policy.select_action(obs), 0)
        self.assertEqual(policy.last_decision['mode'], 'forecast_within_budget')
        self.assertAlmostEqual(policy.last_decision['estimated_remaining_ms'], 75.)
        self.assertGreater(policy.last_decision['on_time_proxy'], 0.)
        self.assertEqual(policy.last_decision['forecast_hops'], 2)
