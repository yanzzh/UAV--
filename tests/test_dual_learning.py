import unittest
from unittest.mock import patch
import torch
import numpy as np
from test_concurrent_simulator import new_env, pkt
from test_stage1 import LINK
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.dual_ddqn import GraphQ, double_target
from stage1_routing.experiment_protocol import LocalBaseline
from audit_concurrent_report import audit_case


class LearningTests(unittest.TestCase):
    def test_target_selection_separate_and_masked(self):
        def scores(a):
            return lambda *_:torch.tensor(a).reshape(1,3,1)
        y=double_target(scores([3.,2.,9.]),scores([1.,4.,7.]),(),torch.tensor([[True,True,False]]))
        self.assertEqual(y.item(),1.)

    def test_masked_edges_ignored(self):
        m=GraphQ()
        x=torch.randn(2,15)
        z=torch.randn(2,4,9)
        mask=torch.tensor([[True,False,True,False],[False]*4])
        y=m(x,z,mask)
        self.assertTrue(torch.isfinite(y).all())
        z[~mask]=1000.
        torch.testing.assert_close(m(x,z,mask),y)
        torch.testing.assert_close(m(x,z.flip(1),mask.flip(1)),y)

    def test_reserve_accounting(self):
        for name in ('reserve','fair'):
            e=new_env(scheduler=name)
            with patch.object(e,'_get_neighbors',return_value=[(1,LINK)]):
                r=ConcurrentPacketSimulator(e,lambda env:LocalBaseline(env,'geographic')).run(
                    [pkt('x',deadline=.00001),pkt('y',arrival=1.)])
            audit_case(r)
            self.assertEqual([p['reason'] for p in r['packets']],['guard_drop','success'])
            self.assertEqual(r['packets'][0]['transmission_attempts'],0)
