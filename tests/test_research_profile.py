"""Contracts for the versioned research environment and periodic arrivals."""
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from common.flow import Flow
from stage1_routing.enhanced_routing_env import LinkQuality
from stage1_routing.experiment_protocol import LocalBaseline, selection_key
from stage1_routing.packet_route_simulator import PacketRouteSimulator
from stage1_routing.train_router import GNNTrainer, GNNTrainingConfig
from test_stage1 import environment, packet, LINK


def research_env(**kwargs):
    flags = dict(strict_deadline=True, sample_link_loss=True,
                 align_link_observation=True, reward_mode='deadline')
    flags.update(kwargs)
    return environment(**flags)


class ResearchTests(unittest.TestCase):
    def test_timeout_aborts_hop_without_forwarding(self):
        env = research_env()
        p = packet(deadline=1.)
        env.start_packet(p)
        env._cached_action_neighbors = [(1, LINK)]
        _, reward, done, info = env.step(0, return_state=False)
        self.assertTrue(done)
        self.assertEqual((info['reason'], reward), ('timeout', -100.))
        self.assertEqual(p.path, [0])
        self.assertEqual(env.simulation_time_ms, 1.)
        self.assertTrue(info['attempted_transmission'])

    def test_deadline_exact_arrival_succeeds(self):
        env = research_env()
        env.start_packet(packet(deadline=3.2))
        env._cached_action_neighbors = [(1, LINK)]
        _, reward, done, info = env.step(0, return_state=False)
        self.assertTrue(done)
        self.assertEqual((info['reason'], reward), ('success', 100.))

    def test_wait_stops_at_deadline(self):
        env = research_env()
        env.start_packet(packet(deadline=2.))
        env._cached_action_neighbors = []
        _, reward, done, info = env.step(0, return_state=False)
        self.assertTrue(done)
        self.assertEqual(env.simulation_time_ms, 2.)
        self.assertEqual(reward, -100.)

    def test_real_loss_consumes_time_but_does_not_forward(self):
        env = research_env()
        p = packet()
        env.start_packet(p)
        env._cached_action_neighbors = [(1, LinkQuality(-50, 30, 1., 2., 10.))]
        _, reward, done, info = env.step(0, return_state=False)
        self.assertTrue(done)
        self.assertEqual(info['reason'], 'link_loss')
        self.assertAlmostEqual(info['delay'], 3.2)
        self.assertEqual(p.path, [0])
        self.assertEqual(reward, -100.)

    def test_graph_cost_matches_execution_sample(self):
        env = research_env()
        env.start_packet(packet())
        with patch.object(env, '_get_neighbors', return_value=[(1, LINK)]):
            obs = env.prepare_decision_observation()
        local = obs['candidate_node_indices'][0]
        self.assertAlmostEqual(obs['edge_features'][0, local, 1], 3.2 / env.deadline)
        self.assertAlmostEqual(obs['edge_features'][0, local, 3], 1.)

    def test_periodic_arrivals_do_not_slip_after_transmission(self):
        env = research_env()
        policy = LocalBaseline(env, 'geographic')
        flow = Flow(1, 0, 1, 1000., 1, 1., 12000, 'control', period_ms=2.)
        with patch.object(env, '_get_neighbors', return_value=[(1, LINK)]):
            rows = PacketRouteSimulator(env, policy).run_flow(flow, 3)
        self.assertEqual([r.packet.creation_time_ms for r in rows], [0., 2., 4.])
        np.testing.assert_allclose([r.total_delay_ms for r in rows], [3.2, 4.4, 5.6])

    def test_validation_is_isolated_and_effective_config_is_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = GNNTrainingConfig()
            config.env_config.update(num_nodes=5, graph_max_nodes=5, area_size=100., comm_range=200., max_steps=5)
            config.agent_config.update(hidden_dim=8)
            config.save_dir = tmp
            config.checkpoint_dir = str(Path(tmp) / 'checkpoints')
            config.log_dir = str(Path(tmp) / 'logs')
            trainer = GNNTrainer(config)
            try:
                trainer.env.reset()
                original = trainer.env
                positions = original.node_positions.copy()
                py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
                a = trainer.evaluate(2)
                b = trainer.evaluate(2)
                self.assertEqual(a, b)
                self.assertIs(trainer.env, original)
                np.testing.assert_array_equal(positions, original.node_positions)
                self.assertEqual(random.getstate(), py_state)
                np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
                self.assertTrue(torch.equal(torch.get_rng_state(), torch_state))
                saved = json.loads((Path(tmp) / 'config.json').read_text(encoding='utf-8'))
                self.assertIn('strict_deadline', saved['env_config'])
                self.assertEqual(trainer.agent.steps_done, 0)
            finally:
                trainer.writer.close()

    def test_selection_is_independent_of_reward_scale(self):
        a = dict(on_time_rate=.8, success_rate=.8, avg_delay=100., avg_hops=5, std_reward=1.)
        self.assertEqual(selection_key(a), selection_key(dict(a, std_reward=100000.)))
        self.assertGreater(selection_key(a), selection_key(dict(a, on_time_rate=.7)))

    def test_default_training_entry_saves_selected_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = GNNTrainingConfig()
            config.env_config.update(num_nodes=5, graph_max_nodes=5, area_size=100., comm_range=200., max_steps=5)
            config.agent_config.update(hidden_dim=8, batch_size=2, train_start_size=2, optimize_interval=1)
            config.num_episodes, config.eval_interval, config.eval_episodes = 2, 1, 1
            config.save_dir = tmp
            config.checkpoint_dir = str(Path(tmp) / 'checkpoints')
            config.log_dir = str(Path(tmp) / 'logs')
            trainer = GNNTrainer(config)
            try:
                trainer.train()
                self.assertTrue((Path(config.checkpoint_dir) / 'best_model.pth').exists())
                self.assertTrue((Path(config.checkpoint_dir) / 'final_model.pth').exists())
            finally:
                trainer.writer.close()
                __import__('matplotlib.pyplot', fromlist=['plt']).close('all')
