import unittest
from unittest.mock import patch

import numpy as np

from common.packet import Packet
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.experiment_protocol import LocalBaseline
from stage1_routing.scenario_diagnostics import diagnose_scenario
from stage1_routing.enhanced_routing_env import LinkQuality
from test_stage1 import environment, LINK


def new_env(**kwargs):
    return environment(strict_deadline=True, sample_link_loss=True,
                       align_link_observation=True, **kwargs)


def pkt(pid, source=0, destination=1, deadline=100., arrival=0.):
    return Packet(pid, 1, source, destination, 12000, deadline, creation_time_ms=arrival)


class EventTests(unittest.TestCase):
    def test_unvisited_preference_is_shared_and_can_backtrack(self):
        env = new_env(prefer_unvisited=True)
        env.visited = {0, 1}
        env.visited_times = {0: 0, 1: 0}
        env.step_count = 5
        neighbors = [(1, LINK), (2, LINK)]
        self.assertEqual(env._neighbor_action_mask(neighbors)[:2], [0, 1])
        env.visited.add(2)
        env.visited_times[2] = 0
        self.assertEqual(env._neighbor_action_mask(neighbors)[:2], [1, 1])

    def run_case(self, packets, mapping, outages=()):
        env = new_env()
        def neighbors():
            return mapping.get(env.current_node, [])
        with patch.object(env, '_get_neighbors', side_effect=neighbors):
            return ConcurrentPacketSimulator(env, lambda e: LocalBaseline(e, 'geographic'), outages).run(packets)

    def test_same_sender_is_serialized(self):
        report = self.run_case([pkt('a'), pkt('b')], {0: [(1, LINK)]})
        a, b = report['packets']
        self.assertAlmostEqual(a['total_delay_ms'], 3.2)
        self.assertAlmostEqual(b['total_delay_ms'], 6.4)
        self.assertAlmostEqual(b['waiting_ms'], 3.2)
        self.assertEqual(b['transmission_attempts'], 1)

    def test_disjoint_links_overlap(self):
        report = self.run_case([pkt('a'), pkt('b', 2, 3)], {0: [(1, LINK)], 2: [(3, LINK)]})
        np.testing.assert_allclose([p['total_delay_ms'] for p in report['packets']], [3.2, 3.2])
        self.assertEqual([s['start_ms'] for s in report['services']], [0., 0.])

    def test_shared_receiver_contends(self):
        report = self.run_case([pkt('a'), pkt('b', 2, 1)], {0: [(1, LINK)], 2: [(1, LINK)]})
        starts = [s['start_ms'] for s in report['services']]
        np.testing.assert_allclose(starts, [0., 3.2])

    def test_deadline_cancels_service_and_releases_resource(self):
        report = self.run_case([pkt('a', deadline=1.), pkt('b')], {0: [(1, LINK)]})
        a, b = report['packets']
        self.assertEqual(a['reason'], 'timeout')
        self.assertEqual(a['path'], [0])
        self.assertEqual(a['total_delay_ms'], 1.)
        self.assertAlmostEqual(b['total_delay_ms'], 4.2)
        self.assertAlmostEqual(report['services'][1]['start_ms'], 1.)

    def test_exact_deadline_completion_precedes_expiry(self):
        report = self.run_case([pkt('a', deadline=3.2)], {0: [(1, LINK)]})
        self.assertTrue(report['packets'][0]['on_time'])

    def test_queued_expiry_does_not_transmit(self):
        report = self.run_case([pkt('a'), pkt('b', deadline=1.)], {0: [(1, LINK)]})
        self.assertEqual(report['packets'][1]['reason'], 'timeout')
        self.assertEqual(report['packets'][1]['transmission_attempts'], 0)
        self.assertEqual(report['packets'][1]['waiting_ms'], 1.)

    def test_common_outage_affects_disjoint_transmissions(self):
        report = self.run_case([pkt('a'), pkt('b', 2, 3)], {0: [(1, LINK)], 2: [(3, LINK)]},
                               outages=[(1., 2., {1, 3})])
        self.assertEqual([p['reason'] for p in report['packets']], ['correlated_fault', 'correlated_fault'])

    def test_loss_is_real_and_resource_is_not_held_forever(self):
        bad = LinkQuality(-50, 30, 1., 2., 10.)
        report = self.run_case([pkt('a'), pkt('b')], {0: [(1, bad)]})
        self.assertEqual([p['reason'] for p in report['packets']], ['link_loss', 'link_loss'])
        self.assertAlmostEqual(report['final_time_ms'], 6.4)

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unique'):
            self.run_case([pkt('a'), pkt('a')], {0: [(1, LINK)]})

    def test_static_diagnostics_are_labels_not_dynamic_guarantees(self):
        env = new_env()
        easy = diagnose_scenario(env, 10000.)
        hard = diagnose_scenario(env, .01)
        self.assertEqual(easy['diagnostic_label'], 'static_nominal_within_budget')
        self.assertEqual(hard['diagnostic_label'], 'static_optimistic_exceeds_budget')
        self.assertGreaterEqual(easy['nominal_static_delay_ms'], easy['optimistic_static_delay_ms'])
        env._connectivity_mask[:] = False
        self.assertEqual(diagnose_scenario(env, 100.)['diagnostic_label'], 'initially_unreachable')

    def test_deadline_baseline_changes_with_budget(self):
        env = new_env(comm_range=2000.)
        env.destination = 1
        env.node_positions[1] = [100., 0.]
        env.node_positions[2] = [0., 0.]
        env._cached_action_neighbors = [(1, LinkQuality(-50, 30, .01, 60., 10.)),
                                        (2, LinkQuality(-50, 30, .2, 5., 10.))]
        policy = LocalBaseline(env, 'deadline_risk')
        obs = {'candidate_mask': np.array([1, 1])}
        env.deadline, env.accumulated_delay = 100., 0.
        self.assertEqual(policy.select_action(obs), 0)
        env.deadline = 45.
        self.assertEqual(policy.select_action(obs), 1)
