import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from stage1_routing.dual_teacher import continuation
from stage1_routing.dual_learning import Ranked
from stage1_routing.dual_ddqn import GraphQ
from stage1_routing.concurrent_simulator import ConcurrentPacketSimulator
from stage1_routing.experiment_protocol import LocalBaseline
from test_concurrent_simulator import new_env,pkt
from test_stage1 import LINK
from audit_concurrent_report import audit_case
from run_dual import PROFILE,DualEnv


class TestRankDual(unittest.TestCase):
    def test_continuation_blocks_sender(self):
        a=np.zeros((4,4),bool)
        a[0,[1,2]]=True
        a[2,3]=True
        e=SimpleNamespace(num_nodes=4,_connectivity_mask=a|a.T,current_node=0,
            destination=3,_distance_matrix=np.ones((4,4)),comm_range=10.)
        distance=continuation(e)
        self.assertEqual(distance[1],500)
        self.assertTrue(0<distance[2]<500)

    def test_policy_obeys_mask_without_oracle(self):
        np.random.seed(207)
        env=DualEnv(dict(PROFILE,max_link_attempts=2))
        env.reset()
        env.current_packet=pkt('data')
        policy=Ranked(env,[GraphQ().eval()],'rank')
        with patch('stage1_routing.dual_teacher.continuation',side_effect=AssertionError):
            for node in range(10):
                env.current_node=node
                obs=env.prepare_decision_observation()
                if obs['candidate_mask'].any():
                    self.assertTrue(obs['candidate_mask'][policy.select_action(obs)])

    def test_rejection_limits_by_flow(self):
        for scheduler in ('quota','soft','pressure'):
            env=new_env(scheduler=scheduler)
            packets=[pkt(str(i),deadline=.05) for i in range(25)]
            for i,p in enumerate(packets):
                p.flow_id=1 if i<16 else 2
            env.comm_range=1.
            env.node_positions[0]=[0.,0.]
            env.node_positions[1]=[90.,90.]
            env._invalidate_topology_cache()
            with patch.object(env,'_get_neighbors',return_value=[(1,LINK)]):
                result=ConcurrentPacketSimulator(env,lambda e:LocalBaseline(e,'geographic')).run(packets)
            audit_case(result)
            counts=[sum(v['flow_id']==fid and v['reason']=='guard_drop' for v in result['packets']) for fid in (1,2)]
            self.assertEqual(counts,[1,0] if scheduler=='quota' else [0,0])
