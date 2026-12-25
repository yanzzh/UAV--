import unittest
from unittest.mock import patch

import numpy as np

from common.packet import Packet
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.enhanced_routing_env import LinkQuality
from stage1_routing.experiment_protocol import LocalBaseline
from test_stage1 import environment
from audit_concurrent_report import audit_case


class RetryTests(unittest.TestCase):
    def run_packet(self, deadline=100., loss=1., randoms=None):
        env = environment(strict_deadline=True, sample_link_loss=True, max_link_attempts=3, retry_backoff_ms=1.)
        quality = LinkQuality(-50, 30, loss, 2., 10.)
        engine = ConcurrentPacketSimulator(env, lambda e: LocalBaseline(e, 'geographic'))
        with patch.object(env, '_get_neighbors', return_value=[(1, quality)]), \
             patch.object(env, '_calculate_link_quality', return_value=quality):
            if randoms is None:
                report = engine.run([Packet('a', 1, 0, 1, 12000, deadline)])
            else:
                with patch.object(np.random, 'random', side_effect=randoms):
                    report = engine.run([Packet('a', 1, 0, 1, 12000, deadline)])
        audit_case(report)
        return report

    def test_three_failures_have_real_time_and_attempt_cost(self):
        report = self.run_packet()
        row = report['packets'][0]
        self.assertEqual(row['reason'], 'link_loss')
        self.assertEqual(row['transmission_attempts'], 3)
        self.assertEqual(row['retry_attempts'], 2)
        self.assertAlmostEqual(row['total_delay_ms'], 11.6)
        self.assertAlmostEqual(row['waiting_ms'], 2.)

    def test_second_attempt_can_recover(self):
        row = self.run_packet(loss=.5, randoms=[0., 1.])['packets'][0]
        self.assertTrue(row['on_time'])
        self.assertEqual(row['path'], [0, 1])
        self.assertEqual(row['transmission_attempts'], 2)
        self.assertAlmostEqual(row['total_delay_ms'], 7.4)

    def test_deadline_during_backoff_cancels_retry(self):
        row = self.run_packet(deadline=3.5)['packets'][0]
        self.assertEqual(row['reason'], 'timeout')
        self.assertEqual(row['transmission_attempts'], 1)
        self.assertAlmostEqual(row['total_delay_ms'], 3.5)

    def test_deadline_during_first_service_has_no_free_retry(self):
        row = self.run_packet(deadline=1.)['packets'][0]
        self.assertEqual(row['reason'], 'timeout')
        self.assertEqual(row['retry_attempts'], 0)
        self.assertEqual(row['transmission_attempts'], 1)

    def test_invalid_retry_budget_is_rejected(self):
        env = environment(strict_deadline=True, max_link_attempts=1.5)
        with self.assertRaises(ValueError):
            ConcurrentPacketSimulator(env, lambda e: None)

    def test_retry_trace_keeps_its_own_packet_metadata(self):
        env = environment(strict_deadline=True, sample_link_loss=True, max_link_attempts=3, retry_backoff_ms=1.)
        quality = LinkQuality(-50, 30, .5, 2., 10.)
        good = LinkQuality(-50, 30, 0., 2., 10.)
        class Policy:
            def select_action(self, obs, training=False):
                self.last_decision = {'packet': env.current_packet_id}
                return 0
        def neighbors():
            return [(1, quality)] if env.current_node == 0 else [(3, good)]
        with patch.object(env, '_get_neighbors', side_effect=neighbors), \
             patch.object(env, '_calculate_link_quality', return_value=quality), \
             patch.object(np.random, 'random', side_effect=[0., 1., 1.]):
            report = ConcurrentPacketSimulator(env, lambda e: Policy()).run([
                Packet('a', 1, 0, 1, 12000, 100.), Packet('b', 2, 2, 3, 12000, 100.)])
        retry = next(r for r in report['services'] if r['link_attempt_index'] == 2)
        self.assertEqual(retry['decision']['packet'], 'a')
