import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from stage1_routing.risk_predictor import FEATURE_NAMES, ConditionalRiskNet, RiskPredictor, local_risk_features
from stage1_routing.experiment_protocol import LocalBaseline
import test_budget_policies as budget_fixtures


class RiskTests(unittest.TestCase):
    def test_features_use_local_state_not_oracle_labels(self):
        env, obs = budget_fixtures.BudgetPolicyTests().fixture(100.)
        policy = LocalBaseline(env, 'twohop_budget')
        policy.select_action(obs)
        x = local_risk_features(env, obs, policy.last_decision, 'twohop_budget')
        self.assertEqual(x.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(any('seed' in name or 'outcome' in name or 'reachable' in name for name in FEATURE_NAMES))
        self.assertEqual(list(x[-3:]), [0., 0., 1.])

    def test_saved_predictor_roundtrip(self):
        torch.manual_seed(1)
        net = ConditionalRiskNet().eval()
        x = torch.randn(3, len(FEATURE_NAMES))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'risk.pt'
            torch.save(dict(weights=net.state_dict(), mean=torch.zeros(len(FEATURE_NAMES)),
                            scale=torch.ones(len(FEATURE_NAMES)), slope=.5, intercept=-.2,
                            feature_names=list(FEATURE_NAMES)), path)
            predicted = RiskPredictor(path).predict(x.numpy())
            with torch.no_grad():
                expected = torch.sigmoid(.5 * net(x) - .2).numpy()
            np.testing.assert_allclose(predicted, expected, atol=1e-7)
