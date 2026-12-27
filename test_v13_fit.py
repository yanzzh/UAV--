"""Deterministic head-of-line checks using real half-duplex event handling."""
import unittest,sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path('runs/v13src').resolve()))
from sim13 import ConcurrentPacketSimulator
from common.packet import Packet
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv,LinkQuality
from audit_concurrent_report import audit_case

class First:
    def select_action(self,obs,training=False):
        return 0

def run(scheduler,duration,recipient=3):
    env=EnhancedRoutingEnv(dict(strict_deadline=True,align_link_observation=True,
        scheduler=scheduler,num_nodes=5,area_size=100.,comm_range=200.,
        graph_max_nodes=5,max_neighbors=4,max_steps=5,sample_link_loss=False,
        enable_time_driven_mobility=False,enable_queue_dynamics=False))
    env.reset()
    def neighbors():
        delay=duration if env.current_node==2 else 2.
        return [(env.destination,LinkQuality(rssi=-50,snr=30,packet_loss=0.,delay=delay,bandwidth=10.))]
    packets=[Packet(name,1,u,v,12000,100.,creation_time_ms=t)
             for name,u,v,t in [('occupied',2,1,0.),('head',0,1,.1),('other',0,recipient,.2)]]
    engine=ConcurrentPacketSimulator(env,lambda _:First())
    with patch.object(env,'_get_neighbors',side_effect=neighbors):
        result=engine.run(packets)
    audit_case(result)
    return {x['packet_id']:x['start_ms'] for x in result['services']},engine.fitted

class Fits(unittest.TestCase):
    def test_fills_without_delaying_head(self):
        ref,_=run('fifo',6.)
        for mode in ('fit','fitcap'):
            a,count=run(mode,6.)
            self.assertEqual(count,1)
            self.assertAlmostEqual(a['other'],.2)
            self.assertAlmostEqual(a['head'],ref['head'])
    def test_rejects_too_long_for_gap(self):
        a,n=run('fit',2.)
        self.assertFalse(n)
        self.assertGreater(a['other'],a['head'])
    def test_same_busy_receiver(self):
        a,n=run('fit',6.,1)
        self.assertFalse(n)
        self.assertGreater(a['other'],a['head'])
if __name__=='__main__':unittest.main()
