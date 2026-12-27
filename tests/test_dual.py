import unittest
from unittest.mock import patch

import numpy as np

from test_stage1 import LINK
from test_concurrent_simulator import new_env, pkt
from run_dual import PROFILE, DualEnv
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.experiment_protocol import LocalBaseline
from audit_concurrent_report import audit_case


class DualTests(unittest.TestCase):
    def execute(self, scheduler, packets):
        env = new_env(scheduler=scheduler)
        with patch.object(env, '_get_neighbors', return_value=[(1, LINK)]):
            result = ConcurrentPacketSimulator(env, lambda e: LocalBaseline(e,'geographic')).run(packets)
        audit_case(result)
        return result

    def test_priority_and_edf(self):
        a,b,c = pkt('a'),pkt('b',arrival=.5),pkt('c',deadline=20,arrival=1.)
        c.priority = 1
        for name,expected in [('fifo','abc'),('aging','acb'),('edf','acb')]:
            r = self.execute(name,[a,b,c])
            self.assertEqual(''.join(s['packet_id'] for s in r['services']), expected)

    def test_paced_keeps_deadline(self):
        a,b = pkt('a',deadline=8),pkt('b',arrival=1.)
        r = self.execute('paced',[a,b])
        self.assertEqual(r['packets'][0]['reason'],'timeout')
        self.assertEqual(r['packets'][0]['waiting_ms'],8)
        self.assertAlmostEqual(r['packets'][1]['waiting_ms'],15)

    def test_guard_accounts_for_rejection(self):
        r=self.execute('guard',[pkt('a',deadline=.001),pkt('b',arrival=1.)])
        self.assertEqual(r['packets'][0]['reason'],'guard_drop')
        self.assertFalse(r['packets'][0]['on_time'])
        self.assertEqual(r['packets'][1]['reason'],'success')

    def test_reject_unknown_scheduler(self):
        with self.assertRaises(ValueError):
            self.execute('bad',[pkt('a')])

    def test_fast_matches_full(self):
        for n in (60,80):
            np.random.seed(n)
            e=DualEnv(dict(PROFILE,num_nodes=n))
            e.reset()
            for i in range(0,n,7):
                e.current_node=i
                e.node_busy_remaining_ms=np.arange(n)*.2
                e.node_queue=np.arange(n)%4
                fast=e.prepare_decision_observation()
                ref=e.get_graph_observation()
                for k in fast:
                    np.testing.assert_allclose(fast[k],ref[k],atol=1e-6)
