"""Training-only static continuation labels. Not imported by inference."""
import heapq
import numpy as np
from .dual_learning import Collector


def continuation(e):
    # Reverse shortest service-time paths, excluding immediate return via the sender.
    u,v=np.nonzero(e._connectivity_mask)
    ratio=e._distance_matrix[u,v]/e.comm_range
    p=.025+.1*ratio**2
    t=3+1.2/np.maximum((1-ratio)*(1-p),1.e-6)
    times=(1+p)*t+.35*np.maximum(t-10,0)+.8
    adj=[[] for _ in range(e.num_nodes)]
    for i,j,w in zip(u.tolist(),v.tolist(),times.tolist()):
        if i!=e.current_node and j!=e.current_node:
            adj[i].append((j,w))
    d=[500.]*e.num_nodes
    d[e.destination]=0.
    heap=[(0.,e.destination)]
    while heap:
        now,i=heapq.heappop(heap)
        if now>d[i]:continue
        for j,w in adj[i]:
            if now+w<d[j]:
                d[j]=now+w
                heapq.heappush(heap,(now+w,j))
    return d


class LabeledCollector(Collector):
    def __init__(self,e,seed):
        super().__init__(e,seed)
        self.labels={}
        self.cache={}

    def select_action(self,obs,training=False):
        a=super().select_action(obs,training)
        e=self.e
        key=(e.current_node,int(e.simulation_time_ms//25))
        if key not in self.cache:self.cache[key]=continuation(e)
        d=self.cache[key]
        values=np.full(e.max_neighbors,1.e6)
        for j in np.flatnonzero(obs['candidate_mask']):
            i,l=e._cached_action_neighbors[j]
            t=l.delay+e._transmission_delay_ms(l)
            cost=t*(1+l.packet_loss)+.35*max(0,t-10)+.8
            values[j]=cost+d[i]+e.node_busy_remaining_ms[i]+8*e.node_queue[i]
        self.labels.setdefault(e.current_packet_id,[]).append(
            np.minimum(40.,values-values.min()).astype('f'))
        return a

    def save(self,path,result):
        super().save(path,result)
        y=[x for p in result['packets'] for x in self.labels.get(p['packet_id'],[])]
        np.save(path.with_suffix('.npy'),np.stack(y))
