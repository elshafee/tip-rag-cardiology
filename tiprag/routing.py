"""The two routers. Both let a text rule decide first and use a classifier for the remaining cases."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import NODES
from .rules import rule_v1, rule_v2

CONFIDENCE = 0.85  # Naive Bayes decides alone at or above this probability


class RouterV1:
    """Rules, then Naive Bayes, then geometric mean fusion with XGBoost (Eq. 2 of the paper)."""

    def __init__(self, mask):
        self.mask = np.asarray(mask, bool)

    def fit(self, X, y):
        from xgboost import XGBClassifier  # imported here: its OpenMP runtime clashes with PyTorch
        self.nb = GaussianNB().fit(X[:, self.mask], y)
        self.xgb = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1, random_state=0, n_jobs=4)
        self.xgb.fit(X[:, self.mask], y)
        return self

    def intent(self, X):
        """Node predicted by Naive Bayes alone."""
        return [NODES[i] for i in self.nb.predict_proba(X[:, self.mask]).argmax(1)]

    def route(self, X, texts, use_rules=True):
        p_nb = self.nb.predict_proba(X[:, self.mask])
        p_xgb = self.xgb.predict_proba(X[:, self.mask])
        nodes = []
        for text, p, q in zip(texts, p_nb, p_xgb):
            node = rule_v1(text) if use_rules else None
            if node is None:
                node = NODES[int(p.argmax() if p.max() >= CONFIDENCE else np.sqrt(p * q).argmax())]
            nodes.append(node)
        return nodes


class RouterV2:
    """Rules, then logistic regression on all 768 dimensions of the cleaned text. No WOA, Naive Bayes or XGBoost."""

    def fit(self, X, y):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)).fit(X, y)
        return self

    def intent(self, X):
        return [NODES[i] for i in self.model.predict(X)]

    def route(self, X, texts):
        return [rule_v2(text) or node for text, node in zip(texts, self.intent(X))]
