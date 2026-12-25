import unittest
from unittest.mock import patch

import numpy as np

from common.packet import Packet
from stage1_routing.enhanced_routing_env import LinkQuality
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.experiment_protocol import LocalBaseline
from stage2_frer.concurrent_frer import ConcurrentFRERSimulator, SourceBranchPolicy
from audit_frer_report import audit_frer
from test_stage1 import environment


class ConcurrentFRERTests(unittest.TestCase):
    def simulate(self, deadline=100., loss=0., randoms=None):
        env = environment(strict_deadline=True, sample_link_loss=True)
        quality = LinkQuality(-50, 30, loss, 2., 10.)
        class Direct:
            def select_action(self, obs, training=False):
                return 0
        engine = ConcurrentFRERSimulator(env, lambda e, index: Direct())
        with patch.object(env, '_get_neighbors', return_value=[(1, quality)]), \
             patch.object(np.random, 'random', side_effect=randoms or [1., 1.]):
            report = engine.run([Packet('original-0-copy-0', 1, 0, 1, 12000, deadline)])
        audit_frer(report)
        return report

    def test_shared_source_serializes_and_destination_eliminates(self):
        report = self.simulate()
        root = report['original_packets'][0]
        self.assertEqual(root['packet_id'], 'original-0-copy-0')
        self.assertEqual(root['accepted_packets'], 1)
        self.assertEqual(root['duplicate_packets'], 1)
        self.assertEqual(root['transmission_attempts'], 2)
        self.assertAlmostEqual(root['first_arrival_delay_ms'], 3.2)
        self.assertAlmostEqual(root['service_time_ms'], 6.4)
        self.assertEqual([r['destination_action'] for r in report['copy_simulation']['packets']],
                         ['ACCEPT', 'DROP_DUPLICATE'])

    def test_original_deadline_is_not_restarted_for_backup(self):
        report = self.simulate(deadline=4.)
        copies = report['copy_simulation']['packets']
        self.assertEqual(copies[1]['reason'], 'timeout')
        self.assertAlmostEqual(copies[1]['total_delay_ms'], 4.)
        self.assertEqual(report['original_packets'][0]['duplicate_packets'], 0)
        self.assertAlmostEqual(report['original_packets'][0]['service_time_ms'], 4.)

    def test_backup_recovers_without_double_counting_originals(self):
        report = self.simulate(loss=.5, randoms=[0., 1.])
        root = report['original_packets'][0]
        self.assertTrue(root['on_time'])
        self.assertEqual(root['accepted_packets'], 1)
        self.assertEqual(root['duplicate_packets'], 0)
        self.assertAlmostEqual(root['first_arrival_delay_ms'], 6.4)

    def test_all_copies_fail(self):
        root = self.simulate(loss=1., randoms=[0., 0.])['original_packets'][0]
        self.assertFalse(root['on_time'])
        self.assertIsNone(root['first_arrival_delay_ms'])
        self.assertEqual(root['accepted_packets'], 0)

    def test_invalid_copy_budget(self):
        for copies in (0, 1.5, 5):
            with self.assertRaises(ValueError):
                ConcurrentFRERSimulator(None, None, copies=copies)

    def test_audit_detects_omitted_backup_cost(self):
        report = self.simulate()
        report['original_packets'][0]['transmission_attempts'] = 1
        with self.assertRaises(AssertionError):
            audit_frer(report)

    def test_branch_stays_selected_while_waiting_for_busy_receiver(self):
        env = environment()
        env.hop_count = 0
        env._cached_action_neighbors = [(1, None), (2, None)]
        class Primary:
            def select_action(self, obs, training=False):
                return 0
        policy = SourceBranchPolicy(env, Primary(), 1)
        obs = {'candidate_mask': np.array([True, True])}
        self.assertEqual(policy.select_action(obs), 1)
        self.assertEqual(policy.select_action(obs), 1)
        env.hop_count = 1
        self.assertEqual(policy.select_action(obs), 0)

    def test_one_copy_matches_unprotected_engine(self):
        env = environment(strict_deadline=True, sample_link_loss=True)
        snapshot = env.get_snapshot()
        packet = Packet('a', 1, 0, 1, 12000, 100.)
        direct = ConcurrentPacketSimulator(env, lambda e: LocalBaseline(e, 'geographic')).run([packet])
        env.load_snapshot(snapshot)
        wrapped = ConcurrentFRERSimulator(env, lambda e, i: LocalBaseline(e, 'geographic'), copies=1).run([packet])
        audit_frer(wrapped)
        a, b = direct['packets'][0], wrapped['copy_simulation']['packets'][0]
        for field in ('reason', 'on_time', 'total_delay_ms', 'waiting_ms', 'path', 'transmission_attempts'):
            self.assertEqual(a[field], b[field])

    def test_hop_context_is_updated_after_forwarding(self):
        env = environment(strict_deadline=True, sample_link_loss=False)
        seen = []
        quality = LinkQuality(-50, 30, 0., 2., 10.)
        class Policy:
            def select_action(self, obs, training=False):
                seen.append(env.hop_count)
                return 0
        with patch.object(env, '_get_neighbors', side_effect=lambda: [(env.current_node+1, quality)]):
            ConcurrentPacketSimulator(env, lambda e: Policy()).run([Packet('a', 1, 0, 2, 12000, 100.)])
        self.assertEqual(seen, [0, 1])


if __name__ == '__main__':
    unittest.main()
