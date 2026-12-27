"""Vectorized local graph for the fixed research_v5 dual-flow profile only."""
import numpy as np
from .enhanced_routing_env import EnhancedRoutingEnv


class DualEnv(EnhancedRoutingEnv):
    def prepare_decision_observation(self):
        mask = np.asarray(self.get_action_mask(), np.float32)
        if not (self.config['explicit_queue_events'] and self.config['align_link_observation']
                and self.config.get('enable_local_load_features') and self.graph_edge_feature_dim == 9):
            return self.get_graph_observation()
        n, k = self.graph_max_nodes, self.max_neighbors
        first = [i for i,_ in self._cached_action_neighbors]
        ids = [self.current_node]+first
        # Deterministic quality is strictly decreasing with distance in this profile.
        dist = self._distance_matrix
        for i in first:
            adj = np.flatnonzero(self._connectivity_mask[i])
            for j in adj[np.argsort(dist[i,adj],kind='stable')][:n]:
                if len(ids)<n and j not in ids:
                    ids.append(int(j))
        ids = np.array(ids)
        m = len(ids)
        nodes = np.zeros((n,13),np.float32)
        edges = np.zeros((n,n,9),np.float32)
        edge_mask = np.zeros((n,n),np.float32)
        indices = np.full(k,-1,np.int64)
        indices[:len(first)] = np.arange(1,len(first)+1)
        budget = self.deadline-self.accumulated_delay
        for j,i in enumerate(ids):
            nodes[j] = self._build_graph_node_feature(i,self.current_node,budget/self.deadline,first)
        if self._connectivity_mask[ids].sum(1).max()>n:
            return self.get_graph_observation()
        a,b = np.nonzero(self._connectivity_mask[np.ix_(ids,ids)])
        u,v = ids[a],ids[b]
        d = dist[u,v]
        ratio = d/self.comm_range
        loss = .025 + .1*ratio**2
        bw = 10*(1-ratio)*(1-loss)
        delay = 3+d/300000
        snr = 40*(1-ratio)
        rssi = np.clip(-20-20*np.log10(np.maximum(d/10,1)),-100,-30)
        for j,(_,link) in enumerate(self._cached_action_neighbors):
            # np.nonzero iterates row zero first, in candidate order.
            loss[j],bw[j],delay[j],snr[j],rssi[j] = link.packet_loss,link.bandwidth,link.delay,link.snr,link.rssi
        score = (rssi+100)/70*.3+snr/40*.3+(1-loss)*.2+1/(1+delay/100)*.2
        cost = delay+self.current_packet_size_bits/(np.maximum(bw,1e-6)*1000)
        future = self.node_positions[v]-self.node_positions[u]+3*(self.node_velocities[v]-self.node_velocities[u])
        stable = np.where(ratio>=1,0,.5*(1-ratio)+.5*np.maximum(0,1-np.linalg.norm(future,axis=1)/self.comm_range))
        prog = (dist[u,self.destination]-dist[v,self.destination])/self.comm_range
        edge_mask[a,b] = 1
        edges[a,b] = np.clip(np.column_stack((score,cost/self.deadline,1-loss,bw/10,stable,
            .5+.5*prog,v==self.destination,cost/max(budget,1e-6),
            self.node_busy_remaining_ms[v]/max(budget,1e-6))),0,[1,2,1,1,1,1,1,2,2])
        return dict(candidate_mask=mask,candidate_node_indices=indices,node_features=nodes,
                    node_mask=(np.arange(n)<m).astype(np.float32),edge_features=edges,edge_mask=edge_mask)

    def _update_positions(self, dt=0.1):
        # Same reflected motion as the scalar environment, evaluated in bulk.
        mobile = np.ones(self.num_nodes, bool)
        mobile[[self.source,self.destination]] = False
        v = self.node_velocities[mobile]
        phase = (self.node_positions[mobile]+v*dt) % (2*self.area_size)
        pos = np.minimum(phase,2*self.area_size-phase)
        v *= np.where(phase<self.area_size,1.,-1.)
        v = np.where(np.abs(pos)<=1e-10,np.abs(v),v)
        v = np.where(np.abs(pos-self.area_size)<=1e-10,-np.abs(v),v)
        self.node_positions[mobile] = pos
        self.node_velocities[mobile] = v
        self._invalidate_topology_cache()
        self._refresh_topology_cache()
