"""Local first-decision features and a small conditional probability model.

Predicts an expert's *whole-packet* outcome, not an individual link or an
arbitrary future routing policy. No seed, topology oracle or outcome is input.
"""
import numpy as np
import torch
from torch import nn

from stage1_routing.experiment_protocol import LocalBaseline

EXPERTS = ('speed_max', 'deadline_speed', 'twohop_budget')
FEATURE_NAMES = (
    'deadline_600', 'budget_fraction', 'destination_distance', 'local_nodes', 'local_edges',
    'candidate_count', 'queue_mean', 'queue_max', 'frontier_ratio', 'forecast_time_budget',
    'forecast_progress', 'forecast_cost_budget', 'survival_proxy', 'on_time_proxy', 'forecast_hops',
    'mean_link_loss', 'min_link_loss', 'best_speed_over_required', 'mean_hop_cost_budget',
    'best_progress', 'local_velocity', 'expert_speed', 'expert_deadline', 'expert_twohop')


def local_risk_features(env, obs, forecast, method):
    valid = np.flatnonzero(obs['candidate_mask'])
    if method not in EXPERTS or not len(valid) or not forecast:
        raise ValueError('Features require a supported expert and a valid first decision')
    budget = max(float(env.deadline - env.accumulated_delay), 1e-6)
    distance = max(float(env._get_distance(env.current_node, env.destination)), 1e-6)
    nodes = obs['node_features'][obs['node_mask'] > 0]
    links = [env._cached_action_neighbors[int(a)] for a in valid]
    costs = np.array([q.delay + env._transmission_delay_ms(q) for _, q in links])
    progress = np.array([distance - env._get_distance(n, env.destination) for n, _ in links])
    eta = forecast.get('estimated_remaining_ms')
    values = [env.deadline / 600., budget / env.deadline,
              distance / (env.area_size * np.sqrt(2.)), len(nodes) / len(obs['node_mask']),
              obs['edge_mask'].sum() / max(len(nodes) ** 2, 1), len(valid) / len(obs['candidate_mask']),
              nodes[:, 4].mean(), nodes[:, 4].max(), nodes[:, 5].min() / max(float(obs['node_features'][0, 5]), 1e-6),
              min(float(eta) / budget, 10.) if eta is not None else 10.,
              forecast['forecast_progress_m'] / env.comm_range, min(forecast['forecast_cost_ms'] / budget, 10.),
              forecast.get('survival_proxy') or 0., forecast['on_time_proxy'], forecast['forecast_hops'] / 2.,
              np.mean([q.packet_loss for _, q in links]), min(q.packet_loss for _, q in links),
              min(float((progress / np.maximum(costs, 1e-6)).max()) * budget / distance, 10.),
              min(float(costs.mean()) / budget, 10.), float(progress.max()) / env.comm_range,
              np.linalg.norm(nodes[:, 2:4], axis=1).mean()]
    values.extend(float(method == m) for m in EXPERTS)
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (len(FEATURE_NAMES),) or not np.isfinite(array).all():
        raise ValueError('Invalid risk features')
    return array


class ConditionalRiskNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(len(FEATURE_NAMES), 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.network(x).squeeze(-1)


class RiskPredictor:
    def __init__(self, path):
        checkpoint = torch.load(path, map_location='cpu')
        if checkpoint['feature_names'] != list(FEATURE_NAMES):
            raise ValueError('Feature schema mismatch')
        self.net = ConditionalRiskNet()
        self.net.load_state_dict(checkpoint['weights'])
        self.net.eval()
        self.mean, self.scale = checkpoint['mean'], checkpoint['scale']
        self.slope, self.intercept = checkpoint['slope'], checkpoint['intercept']

    def predict(self, features):
        x = torch.as_tensor(np.asarray(features), dtype=torch.float32)
        with torch.inference_mode():
            z = self.net((x - self.mean) / self.scale)
            return torch.sigmoid(self.slope * z + self.intercept).numpy()


class SourceExpertSelector:
    """Select one fixed routing expert per packet using only initial local state."""
    def __init__(self, env, predictor):
        self.env, self.predictor = env, predictor
        self.experts = {m: LocalBaseline(env, m) for m in EXPERTS}
        self.active = {}
        self.last_decision = None

    def select_action(self, obs, training=False):
        key = self.env.current_packet_id
        if key not in self.active or key is None and self.env.step_count == 0:
            features, actions = [], []
            for method in EXPERTS:
                policy = self.experts[method]
                actions.append(policy.select_action(obs, training=False))
                features.append(local_risk_features(self.env, obs, policy.last_decision, method))
            probabilities = self.predictor.predict(features)
            selected = int(np.argmax(probabilities))
            self.active[key] = EXPERTS[selected]
            action = actions[selected]
        else:
            action = self.experts[self.active[key]].select_action(obs, training=False)
        self.last_decision = dict(self.experts[self.active[key]].last_decision or {}, selected_expert=self.active[key])
        return action
