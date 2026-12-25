import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
import torch

from test_stage1 import environment, FixedQ
from stage1_routing.ts_gnn_router import TSGNNRouterAgent, GraphTransition
from stage1_routing.train_router import GNNTrainer
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from common.packet import Packet
from test_stage1 import LINK


class FixTests(unittest.TestCase):
    def test_reflection_does_not_depend_on_event_partition(self):
        env = environment()
        env.node_positions[1] = [97., 10.]
        env.node_velocities[1] = [23., -7.]
        before = env.get_snapshot()
        env._update_positions(dt=11.)
        position, velocity = env.node_positions[1].copy(), env.node_velocities[1].copy()
        env.load_snapshot(before)
        for _ in range(22):
            env._update_positions(dt=.5)
        __import__('numpy').testing.assert_allclose(env.node_positions[1], position, atol=1e-9)
        __import__('numpy').testing.assert_allclose(env.node_velocities[1], velocity, atol=1e-9)
        self.assertAlmostEqual(position[0], 50.)

    def test_velocity_points_inward_at_exact_boundary(self):
        env = environment()
        env.node_positions[1] = [90., 10.]
        env.node_velocities[1] = [10., -10.]
        env._update_positions(dt=1.)
        self.assertEqual(list(env.node_positions[1]), [100., 0.])
        self.assertEqual(list(env.node_velocities[1]), [-10., 10.])

    def test_multistep_bellman_discount(self):
        agent = TSGNNRouterAgent(dict(hidden_dim=8, num_layers=1, action_dim=4,
                                     batch_size=1, train_start_size=1, gamma=.5))
        obs = environment().prepare_decision_observation()
        obs['candidate_mask'][:] = [1, 1, 0, 0]
        agent.policy_net = FixedQ([2., 5., 0., 0.]).to(agent.device)
        agent.target_net = FixedQ([20., 10., 0., 0.]).to(agent.device)
        agent.optimizer = torch.optim.SGD(agent.policy_net.parameters(), lr=0.)
        agent.store_transition(obs, 0, obs, 1., discount_steps=3)
        # y=1 + .5**3*10=2.25; Huber(2,2.25)=.03125.
        self.assertAlmostEqual(agent.optimize_model(), .03125)
        self.assertEqual(GraphTransition(obs, 0, None, 1.).discount_steps, 1)

    def test_invalid_discount_is_rejected(self):
        agent = TSGNNRouterAgent(dict(hidden_dim=8, num_layers=1))
        with self.assertRaises(ValueError):
            agent.store_transition(None, 0, None, 0., discount_steps=0)

    def test_training_bridges_wait_until_next_decision(self):
        env = SimpleNamespace(source=0, destination=1, deadline=1000., max_steps=3, step_count=0)
        env.reset = lambda: None
        env.bind_packet = lambda packet: None
        observations = iter([{'candidate_mask': np.ones(1)}, {'candidate_mask': np.zeros(1)}, {'candidate_mask': np.ones(1)}])
        env.prepare_decision_observation = lambda: next(observations)
        def step(action, return_state=False):
            env.step_count += 1
            rewards = [1., -2., 3.]
            return None, rewards[env.step_count - 1], env.step_count == 3, {'reason': 'success' if env.step_count == 3 else 'waiting'}
        env.step = step
        trainer = object.__new__(GNNTrainer)
        trainer.env, trainer.train_step_count = env, 0
        trainer.config = SimpleNamespace(env_config={'max_steps': 3}, packet_size_bits=12000)
        trainer.agent = Mock()
        trainer.agent.config = {'gamma': .5, 'optimize_interval': 1, 'target_update_per_step': True}
        trainer.agent.select_action.return_value = 0
        trainer.agent.optimize_model.return_value = .1
        result = trainer.train_episode()
        transitions = trainer.agent.store_transition.call_args_list
        self.assertEqual(len(transitions), 2)
        self.assertEqual(transitions[0].args[3:], (0., 2))
        self.assertEqual(transitions[1].args[3:], (3., 1))
        self.assertEqual(result['reward'], 2.)
        self.assertEqual(trainer.agent.update_target_network.call_count, 2)

    def test_concurrent_policy_receives_the_current_packet(self):
        env = environment(strict_deadline=True)
        seen = []
        class Policy:
            def select_action(self, obs, training=False):
                seen.append(env.current_packet_id)
                self_outer.assertEqual(env.current_packet.packet_id, env.current_packet_id)
                self_outer.assertEqual(env.current_packet.current_time_ms, env.simulation_time_ms)
                return 0
        self_outer = self
        packets = [Packet(pid, 1, 0, 1, 12000, 100.) for pid in ('a', 'b')]
        with patch.object(env, '_get_neighbors', return_value=[(1, LINK)]):
            ConcurrentPacketSimulator(env, lambda e: Policy()).run(packets)
        self.assertEqual(seen, ['a', 'b'])

    def test_nonfinite_event_times_are_rejected(self):
        env = environment(strict_deadline=True)
        engine = ConcurrentPacketSimulator(env, lambda e: Mock())
        with self.assertRaises(ValueError):
            engine.run([Packet('bad', 1, 0, 1, 12000, float('nan'))])
        with self.assertRaises(ValueError):
            ConcurrentPacketSimulator(env, lambda e: Mock(), [(0., 1., {999})])
