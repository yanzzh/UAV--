import copy
import unittest
import numpy as np
from run_dual import PROFILE,DualEnv,EnhancedRoutingEnv
from stage1_routing.concurrent_simulator import choose_mode

class V6Tests(unittest.TestCase):
    def test_switch(self):
        for ages,avg,mode in [([],12,'fifo'),([20],9,'fifo'),([0,1],1,'fifo'),
                              ([0,4],1,'soft'),([0,1],3,'soft'),([0,2],7,'quota'),
                              ([0,15],1,'quota'),([0,1,2],0,'quota')]:
            self.assertEqual(choose_mode(ages,avg),mode)

    def test_motion(self):
        np.random.seed(137101)
        fast=DualEnv(dict(PROFILE))
        fast.reset()
        slow=copy.deepcopy(fast)
        for dt in (.001,.2,1000.,.03):
            fast._update_positions(dt)
            EnhancedRoutingEnv._update_positions(slow,dt)
            np.testing.assert_array_equal(fast.node_positions,slow.node_positions)
            np.testing.assert_array_equal(fast.node_velocities,slow.node_velocities)
