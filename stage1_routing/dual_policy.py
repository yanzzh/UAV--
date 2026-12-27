"""Queue-aware local forwarding. No topology oracle, fault or future traffic."""
import numpy as np


class DualPolicy:
    def __init__(self, env, name, agent=None):
        self.e, self.name, self.agent = env, name, agent
        self.last_decision = None

    def select_action(self, obs, training=False):
        e = self.e
        valid = np.flatnonzero(obs['candidate_mask'])
        d0 = e._get_distance(e.current_node,e.destination)
        choices = []
        for a in valid:
            node,link = e._cached_action_neighbors[a]
            dist = e._get_distance(node,e.destination)
            cost = (link.delay+e._transmission_delay_ms(link))*(1+link.packet_loss)
            cost += e.node_busy_remaining_ms[node]+8*e.node_queue[node]
            speed = (d0-dist)/cost
            if self.name != 'aware' and node != e.destination:
                i = obs['candidate_node_indices'][a]
                js = np.flatnonzero(obs['edge_mask'][i])
                js = js[js!=0]
                best = 0.
                if len(js):
                    feat = obs['node_features'][js]
                    edge = obs['edge_features'][i,js]
                    extra = edge[:,1]*e.deadline*(2-edge[:,2])
                    extra += np.maximum(0,feat[:,12]*e.deadline-cost)+8*feat[:,4]*e.queue_state_norm
                    end = feat[:,5]*(e.area_size*np.sqrt(2))
                    best = np.max((d0-end)/(cost+extra))
                speed = .35*speed+.65*best
            choices.append((speed,d0-dist,-int(a)))
        self.choices=choices
        best=max(choices)
        if best[0]<=0:
            best=max(choices,key=lambda x:x[1])
        elif self.agent is not None:
            # Consult the frozen GNN only for near ties (within 15% of best).
            shortlist = [-x[2] for x in choices if x[0] >= .85*best[0]]
            if len(shortlist)>1:
                action = self.agent.select_action(obs,training=False)
                if action in shortlist:
                    return action
        return -best[2]
