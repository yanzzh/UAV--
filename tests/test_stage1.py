"""Deterministic boundary and mathematical-contract tests for stage 1."""
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from common.packet import Packet
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, LinkQuality
from stage1_routing.packet_route_simulator import PacketRouteSimulator
from stage1_routing.ts_gnn_router import GraphMessageLayer, TSGNNRouterAgent
from stage1_routing.experiment_protocol import evaluate_paired


def environment(**overrides):
    random.seed(12)
    np.random.seed(12)
    config = dict(num_nodes=5, area_size=100., comm_range=200.,
                  graph_max_nodes=5, max_neighbors=4, max_steps=5,
                  enable_time_driven_mobility=False, enable_queue_dynamics=False)
    config.update(overrides)
    env = EnhancedRoutingEnv(config)
    env.reset()
    return env


def packet(source=0, destination=1, deadline=1000., created=0.):
    return Packet('test', 1, source, destination, 12000, deadline,
                  creation_time_ms=created)


LINK = LinkQuality(rssi=-50, snr=30, packet_loss=0., delay=2., bandwidth=10.)


class EnvironmentTests(unittest.TestCase):
    def test_snapshot_restores_packet_endpoints(self):
        env = environment()
        env.start_packet(packet(source=1, destination=3))
        snapshot = env.get_snapshot()
        env.start_packet(packet(source=2, destination=4))
        env.load_snapshot(snapshot)
        self.assertEqual((env.source, env.destination, env.current_node), (1, 3, 1))

    def test_progress_reward_closed_walk_is_costly(self):
        env = environment(reward_mode='progress')
        env.start_packet(packet(destination=4))
        env.current_node = 0
        outward = env._calculate_reward(1, LINK)
        env.current_node = 1
        backward = env._calculate_reward(0, LINK)
        self.assertLess(outward + backward, 0.)

    def test_propagation_delay_units(self):
        env = environment(enable_queue_dynamics=False, comm_range=2000.)
        env.node_positions[0] = [0., 0.]
        env.node_positions[1] = [1000., 0.]
        env._invalidate_topology_cache()
        quality = env._estimate_link_quality_deterministic(0, 1)
        self.assertAlmostEqual(quality.delay, 6. + 1000. / 300000.)

    def test_queue_service_scales_with_time(self):
        env = environment(enable_queue_dynamics=True, queue_bg_arrival_rate=0.)
        env.node_queue[:] = 10.
        env.node_service_rates[:] = 1.
        env.advance_time(20.)
        np.testing.assert_allclose(env.node_queue, 8.)
        env._update_queues(selected_node=1)
        self.assertEqual(env.node_queue[1], 9.)
        self.assertEqual(env.node_queue[0], 8.)

    def test_queue_updates_once_per_hop(self):
        env = environment(enable_queue_dynamics=True, queue_bg_arrival_rate=0.)
        env.start_packet(packet())
        env.node_queue[:] = 10.
        env.node_service_rates[:] = 1.
        env._cached_action_neighbors = [(1, LINK)]
        env.step(0, return_state=False)
        self.assertAlmostEqual(env.node_queue[0], 10. - 3.2 / 10., places=5)
        self.assertAlmostEqual(env.node_queue[1], 11. - 3.2 / 10., places=5)

    def test_strict_protocol_keeps_disconnected_scenarios_and_repeats(self):
        env = environment(comm_range=.0001, max_steps=2)
        policy = unittest.mock.Mock()
        policy.select_action.return_value = 0
        first = evaluate_paired(env, policy, count=2, connected=False)
        second = evaluate_paired(env, policy, count=2, connected=False)
        self.assertEqual(first, second)
        self.assertFalse(env.require_connected_topology)
        for report in first.values():
            self.assertEqual(report['summary']['count'], 2)
            self.assertEqual(report['summary']['initially_reachable_rate'], 0.)
            self.assertEqual(report['summary']['on_time_rate'], 0.)

    def test_graph_and_vector_masks_share_recent_visit_policy(self):
        env = environment()
        neighbors = env._get_neighbors()
        env.visited_times[neighbors[0][0]] = env.step_count
        with patch.object(env, '_get_neighbors', return_value=neighbors):
            expected = env.get_action_mask()
            obs = env.prepare_decision_observation()
        np.testing.assert_array_equal(obs['candidate_mask'], expected)
        self.assertEqual(obs['candidate_mask'][0], 0)

    def test_wait_then_forward_includes_wait_in_delivery(self):
        env = environment()
        p = packet()
        env.start_packet(p)
        env._cached_action_neighbors = []
        env.step(0, return_state=False)
        env._cached_action_neighbors = [(1, LINK)]
        _, _, _, info = env.step(0, return_state=False)
        self.assertAlmostEqual(info['delay'], env.no_neighbor_wait_ms + 3.2)
        self.assertAlmostEqual(p.delivered_time_ms - p.creation_time_ms, info['delay'])

    def test_time_driven_mobility_uses_milliseconds(self):
        env = environment(enable_time_driven_mobility=True)
        env.node_positions[:] = 50.
        env.node_velocities[:] = [2., 0.]
        moving = next(i for i in range(env.num_nodes) if i not in (env.source, env.destination))
        env.advance_time(100.)
        self.assertAlmostEqual(env.node_positions[moving, 0], 50.2)

    def test_observation_dimensions_and_mapping(self):
        env = environment()
        obs = env.prepare_decision_observation()
        self.assertEqual(obs['node_features'].shape, (5, 11))
        self.assertEqual(obs['edge_features'].shape, (5, 5, 7))
        action = int(np.flatnonzero(obs['candidate_mask'])[0])
        selected = env._cached_action_neighbors[action][0]
        env.step(action, return_state=False)
        self.assertEqual(env.current_node, selected)

    def test_arrival_serialization_and_path(self):
        env = environment()
        p = packet()
        env.start_packet(p)
        env._cached_action_neighbors = [(1, LINK)]
        _, _, done, info = env.step(0, return_state=False)
        self.assertTrue(done)
        self.assertEqual(info['reason'], 'success')
        self.assertEqual(p.path, [0, 1])
        self.assertEqual(info['hops'], 1)
        self.assertAlmostEqual(info['delay'], 3.2)
        self.assertAlmostEqual(env.simulation_time_ms, 3.2)
        self.assertEqual(p.status, 'DELIVERED')

    def test_late_arrival(self):
        env = environment()
        p = packet(deadline=1.)
        env.start_packet(p)
        env._cached_action_neighbors = [(1, LINK)]
        _, _, done, info = env.step(0, return_state=False)
        self.assertTrue(done)
        self.assertEqual(info['reason'], 'timeout_success')
        self.assertEqual(p.status, 'DEADLINE_MISS')

    def test_wait_counts_toward_deadline(self):
        env = environment()
        env.start_packet(packet(deadline=4.))
        env._cached_action_neighbors = []
        _, _, done, info = env.step(0, return_state=False)
        self.assertTrue(done)
        self.assertEqual(info['reason'], 'timeout')
        self.assertEqual(info['delay'], env.no_neighbor_wait_ms)

    def test_wait_respects_max_steps(self):
        env = environment(max_steps=1)
        env.start_packet(packet())
        env._cached_action_neighbors = []
        _, _, done, info = env.step(0, return_state=False)
        self.assertTrue(done)
        self.assertEqual(info['reason'], 'max_steps')

    def test_invalid_actions_do_not_forward(self):
        for action in [-1, 99, 1.5]:
            with self.subTest(action=action):
                env = environment(max_steps=1)
                env.start_packet(packet())
                env._cached_action_neighbors = [(1, LINK)]
                _, _, done, info = env.step(action, return_state=False)
                self.assertEqual(env.current_node, 0)
                self.assertEqual(info['hops'], 0)
                self.assertTrue(done)

    def test_forwarding_timeout_and_step_limit(self):
        for deadline, expected in [(1., 'timeout'), (1000., 'max_steps')]:
            env = environment(max_steps=1)
            env.start_packet(packet(destination=4, deadline=deadline))
            env._cached_action_neighbors = [(1, LINK)]
            _, _, done, info = env.step(0, return_state=False)
            self.assertTrue(done)
            self.assertEqual(info['reason'], expected)

    def test_new_packet_preserves_network_and_age(self):
        env = environment()
        positions = env.node_positions.copy()
        env.advance_time(10.)
        env.start_packet(packet(source=2, destination=3, created=2.))
        self.assertEqual((env.source, env.current_node, env.destination), (2, 2, 3))
        self.assertEqual(env.accumulated_delay, 8.)
        self.assertEqual(env.simulation_time_ms, 10.)
        np.testing.assert_array_equal(positions, env.node_positions)

    def test_simulator_own_budget(self):
        env = environment()
        agent = unittest.mock.Mock()
        agent.select_action.return_value = 0
        with patch.object(env, 'prepare_decision_observation', return_value={'candidate_mask': np.zeros(4)}), \
             patch.object(env, '_get_neighbors', return_value=[]):
            result = PacketRouteSimulator(env, agent, max_steps=1).route_packet(packet())
        self.assertEqual(result.reason, 'max_steps')
        self.assertFalse(result.success)


class FixedQ(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = nn.Parameter(torch.tensor(values, dtype=torch.float32))

    def forward(self, obs):
        return self.values.expand(obs['candidate_mask'].shape[0], -1).masked_fill(
            obs['candidate_mask'] == 0, -1e9)


class ModelTests(unittest.TestCase):
    def test_unimplemented_algorithm_flags_are_rejected(self):
        for option in ('use_per', 'use_dueling'):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, 'not implemented'):
                TSGNNRouterAgent({option: True})

    def setUp(self):
        torch.manual_seed(3)
        self.agent = TSGNNRouterAgent(dict(hidden_dim=8, num_layers=1, action_dim=4,
                                         batch_size=1, train_start_size=1, gamma=.5))
        self.obs = environment().prepare_decision_observation()

    def test_eval_does_not_advance_exploration(self):
        self.agent.select_action(self.obs, training=False)
        self.assertEqual(self.agent.steps_done, 0)

    def test_action_mask_and_all_masked_finite(self):
        self.obs['candidate_mask'][:] = 0
        self.obs['candidate_mask'][2] = 1
        self.assertEqual(self.agent.select_action(self.obs, training=False), 2)
        self.obs['candidate_mask'][:] = 0
        self.assertTrue(np.isfinite(self.agent.predict_q_values(self.obs)).all())
        self.assertEqual(self.agent.select_action(self.obs, training=False), 0)

    def test_padding_cannot_send_messages(self):
        layer = GraphMessageLayer(4)
        nodes = torch.randn(1, 3, 4)
        edges = torch.randn(1, 3, 3, 4)
        mask = torch.tensor([[1., 1., 0.]])
        edge_mask = torch.ones(1, 3, 3)
        expected = layer(nodes, edges, edge_mask, mask)
        nodes[:, 2] = 1e4
        actual = layer(nodes, edges, edge_mask, mask)
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.equal(actual[:, 2], torch.zeros(1, 4)))

    def test_directed_edge_flows_from_sender_to_receiver(self):
        layer = GraphMessageLayer(4)
        nodes = torch.randn(1, 3, 4)
        edges = torch.randn(1, 3, 3, 4)
        links = torch.zeros(1, 3, 3)
        links[:, 0, 1] = 1
        before = layer(nodes, edges, links, torch.ones(1, 3))
        nodes[:, 0] += 10
        after = layer(nodes, edges, links, torch.ones(1, 3))
        self.assertFalse(torch.allclose(before[:, 1], after[:, 1]))
        torch.testing.assert_close(before[:, 2], after[:, 2])

    def test_ddqn_targets(self):
        for terminal, no_actions, target in [(False, False, 6.), (True, False, 1.), (False, True, 1.)]:
            with self.subTest(terminal=terminal, no_actions=no_actions):
                agent = self.agent
                agent.memory.memory.clear()
                agent.policy_net = FixedQ([2., 5., 0., 0.]).to(agent.device)
                agent.target_net = FixedQ([20., 10., 0., 0.]).to(agent.device)
                agent.optimizer = torch.optim.SGD(agent.policy_net.parameters(), lr=0.)
                self.obs['candidate_mask'][:] = [1, 1, 0, 0]
                next_obs = {k: v.copy() for k, v in self.obs.items()}
                if no_actions:
                    next_obs['candidate_mask'][:] = 0
                agent.store_transition(self.obs, 0, None if terminal else next_obs, 1.)
                # policy selects action 1; target evaluates 10, so y = 1 + .5*10.
                expected = torch.nn.functional.smooth_l1_loss(torch.tensor([2.]), torch.tensor([target])).item()
                self.assertAlmostEqual(agent.optimize_model(), expected)


if __name__ == '__main__':
    unittest.main()
