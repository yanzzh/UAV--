import unittest
from unittest.mock import patch

from common.packet import Packet
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.experiment_protocol import LocalBaseline
from test_stage1 import environment, LINK


class WaitDiagnosticTests(unittest.TestCase):
    def run_case(self, packets, mapping, collect=True):
        env = environment(strict_deadline=True, sample_link_loss=False)
        with patch.object(env, '_get_neighbors', side_effect=lambda: mapping.get(env.current_node, [])):
            return ConcurrentPacketSimulator(env, lambda e: LocalBaseline(e,'geographic'),
                                             collect_diagnostics=collect).run(packets)

    def test_same_sender_wait_is_measured_without_changing_outcome(self):
        packets = [Packet(p,1,0,1,12000,100.) for p in ('a','b')]
        original = self.run_case(packets,{0:[(1,LINK)]},False)
        diagnostic = self.run_case(packets,{0:[(1,LINK)]})
        for old,new in zip(original['packets'],diagnostic['packets']):
            for field in ('reason','path','waiting_ms','total_delay_ms','transmission_attempts'):
                self.assertEqual(old[field],new[field])
            self.assertAlmostEqual(sum(new['wait_breakdown_ms'].values()),new['waiting_ms'])
        self.assertAlmostEqual(diagnostic['packets'][1]['wait_breakdown_ms']['sender_busy'],3.2)

    def test_busy_receiver_is_separate_from_no_neighbors(self):
        packets = [Packet('a',1,0,1,12000,100.),Packet('b',1,2,1,12000,100.)]
        report = self.run_case(packets,{0:[(1,LINK)],2:[(1,LINK)]})
        self.assertAlmostEqual(report['packets'][1]['wait_breakdown_ms']['selected_receiver_busy'],3.2)

    def test_no_candidate_wait_until_expiry(self):
        report = self.run_case([Packet('a',1,0,1,12000,3.)],{})
        row = report['packets'][0]
        self.assertEqual(row['reason'],'timeout')
        self.assertEqual(row['transmission_attempts'],0)
        self.assertAlmostEqual(row['wait_breakdown_ms']['no_candidates'],3.)

    def test_queued_fifo_wait_is_accounted(self):
        report = self.run_case([Packet(p,1,0,1,12000,100.) for p in ('a','b','c')],{0:[(1,LINK)]})
        row = report['packets'][2]
        self.assertAlmostEqual(row['wait_breakdown_ms']['fifo_predecessor'],3.2)
        self.assertAlmostEqual(row['wait_breakdown_ms']['sender_busy'],3.2)
        self.assertAlmostEqual(sum(row['wait_breakdown_ms'].values()),row['waiting_ms'])
