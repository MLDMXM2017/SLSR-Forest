import numpy as np

class ProgressiveFeatureSelector:

    def __init__(self, feat_importance):
        rank = np.argsort(feat_importance)[::-1]
        self.feature_rank = rank
        self.d = len(rank)
        self.P = None
        self.r = None

    def set_P(self, P):
        self.P = P

    def set_r(self, r):
        self.r = r

    def select_features(self, X, ids=None):
        rank = self.feature_rank[:int(round(self.d * self.r))]
        select_x = X[:, rank]
        if ids is not None:
            return np.hstack((select_x, self.P[ids]))
        else:
            return np.hstack((select_x, self.P))
