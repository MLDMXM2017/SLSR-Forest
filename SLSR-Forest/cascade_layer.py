import numpy as np

class CascadeLayer(object):

    def __init__(self, layer_id):
        self.layer_id   = layer_id
        self.estimators = []

    def add_estimator(self, estimator):
        if estimator != None:
            self.estimators.append(estimator)

    def predict_proba(self, x_set):
       proba = None
       for i in range(len(self.estimators)):
           est = self.estimators[i]
           x = x_set[i]
           proba = est.predict_proba(x) if proba is None else np.hstack((proba, est.predict_proba(x)))
       return proba

    def _predict_proba(self, x_set):
       proba = None
       for i in range(len(self.estimators)):
           est = self.estimators[i]
           x_test = x_set[i]
           proba = est.predict_proba(x_test) if proba is None else proba + est.predict_proba(x_test)
       proba /= len(self.estimators)
       return proba
