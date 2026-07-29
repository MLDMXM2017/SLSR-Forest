import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.decomposition import TruncatedSVD

from cascade_layer import CascadeLayer
from logger import get_logger
from k_fold_wrapper import KFoldWrapper
from progressive_feature_selector import ProgressiveFeatureSelector

from collections import Counter

import pickle

LOGGER = get_logger("SLSRForest")

class SLSRForest(object):

    def __init__(self, config):
        self.random_state      = config["random_state"]
        self.L                 = config["max_layers"]
        self.T                 = config["early_stop_rounds"]
        self.if_stacking       = config["if_stacking"]
        self.if_save_model     = config["if_save_model"]
        self.eval_func         = config["train_evaluation"]
        self.estimator_configs = config["estimator_configs"]
        self.n_fold            = config["n_fold"]
        self.layers = []
        self.feature_selectors = {}

    def train_base_classifier(self, x_train, y_train, train_ids, val_ids, fs, layer_id, index, config, random_state):

        Z = None
        print("svd transform")
        svd = TruncatedSVD(n_components=100, random_state=0)
        Z = svd.fit_transform(x_train)
        k_fold_est = KFoldWrapper(layer_id, index, config, random_state=random_state)
        y_proba = k_fold_est.fit(x_train, y_train, train_ids, val_ids, Z, fs)
        return k_fold_est, y_proba

    def fit(self, x_train, y_train):
        x, n_feature, n_label = self.preprocess(x_train, y_train)
        x_set = [x.copy() for i in range(4)]
        all_train_ids = []
        all_val_ids = []
        skf = StratifiedKFold(n_splits = self.n_fold, shuffle=True, random_state=self.random_state)
        cv = [(t,v) for (t,v) in skf.split(x_train, y_train)]
        for i in range(len(self.estimator_configs)):
            train_ids = []
            val_ids = []
            for k in range(self.n_fold):
                train_id, val_id = cv[k]
                train_ids.append(train_id)
                val_ids.append(val_id)
            all_train_ids.append(train_ids)
            all_val_ids.append(val_ids)

        evaluate = self.eval_func
        l_star = 0
        l = 0
        E_star = 0.0

        while l < self.L:
            P_l = np.zeros((x.shape[0], n_label * len(self.estimator_configs)))

            current_layer = CascadeLayer(l)
            LOGGER.info("-----------------------------------------layer-{}--------------------------------------------".format(current_layer.layer_id))
            LOGGER.info("The shape of x_train is {}".format(x_train.shape))

            P_bar_l = np.zeros((x_train.shape[0], n_label))
            for index in range(len(self.estimator_configs)):
                config = self.estimator_configs[index].copy()
                x_train = x_set[index]
                if current_layer.layer_id == 0:
                    k_fold_est, y_proba = self.train_base_classifier(x_train, y_train, train_ids, val_ids, None,
                                                          current_layer.layer_id, index, config.copy(), self.random_state)
                else:
                    r = 1
                    r_star = None
                    k_fold_est = None
                    k_fold_evaluation = 0
                    fs_id = current_layer.layer_id - 1
                    while r > 0.2:
                        LOGGER.info("test proportion " + str(r))
                        self.feature_selectors[fs_id][index].set_r(r)
                        afs = self.feature_selectors[fs_id][index]
                        a_k_fold, y_proba = self.train_base_classifier(x_train, y_train, train_ids, val_ids, afs,
                                                            current_layer.layer_id, index, config.copy(), self.random_state)
                        label_tmp = self.category[np.argmax(y_proba, axis=1)]
                        a_evaluation = evaluate(y_train, label_tmp)
                        if a_evaluation > k_fold_evaluation:
                            k_fold_est = a_k_fold
                            k_fold_evaluation = a_evaluation
                            r_star = r
                            r = round(r - 0.2, 1)
                        else:
                            break
                    self.feature_selectors[fs_id][index].set_r(r_star)
                    x_set[index] = self.feature_selectors[fs_id][index].select_features(x_train)

                current_layer.add_estimator(k_fold_est)
                P_l[:, index * n_label:index * n_label + n_label] += y_proba
                P_bar_l += y_proba

            P_bar_l /= len(self.estimator_configs)
            label_tmp = self.category[np.argmax(P_bar_l, axis=1)]
            E_l = evaluate(y_train,label_tmp)

            if E_l - E_star > 0:
                l_star = current_layer.layer_id
                E_star = E_l
            LOGGER.info("The evaluation[{}] of layer_{} is {:.4f}".format(evaluate.__name__, l, E_l))

            self.layers.append(current_layer)

            if current_layer.layer_id - l_star >= self.T:
                self.layers = self.layers[0:l_star + 1]
                LOGGER.info("training finish...")
                LOGGER.info("best_layer: {}, current_layer:{}, save layers: {}".format(l_star, current_layer.layer_id, len(self.layers)))
                break

            if E_l == 1.0:
                LOGGER.info("training finish...")
                LOGGER.info("best_layer: {}, current_layer:{}, save layers: {}".format(l_star, current_layer.layer_id, len(self.layers)))
                break

            a_fss = []
            for i in range(len(current_layer.estimators)):
                feat_importance = None
                for j in range(len(current_layer.estimators[i].estimators)):
                    if feat_importance is None:
                        feat_importance = current_layer.estimators[i].estimators[j].feature_importances_
                    else:
                        feat_importance += current_layer.estimators[i].estimators[j].feature_importances_
                a_fs = ProgressiveFeatureSelector(feat_importance)
                a_fs.set_P(P_l)
                a_fss.append(a_fs)
            self.feature_selectors[current_layer.layer_id] = a_fss

            l += 1

    def get_feature_importance(self, n_original_features):
        importance_array = np.zeros(n_original_features)

        for layer_id, lyr in enumerate(self.layers):
            for est_idx, kfw in enumerate(lyr.estimators):
                raw_importance = None
                for fold_est in kfw.estimators:
                    if fold_est is None:
                        continue
                    fi = fold_est.feature_importances_
                    if raw_importance is None:
                        raw_importance = fi.copy()
                    else:
                        raw_importance += fi

                if raw_importance is None:
                    continue

                if layer_id == 0:
                    n_orig = min(len(raw_importance), n_original_features)
                    importance_array[:n_orig] += raw_importance[:n_orig]
                else:
                    fs = self.feature_selectors[layer_id - 1][est_idx]
                    n_selected = int(round(fs.d * fs.r))
                    selected_ranks = fs.feature_rank[:n_selected]
                    feat_importance_for_selected = raw_importance[:n_selected]

                    for local_idx, orig_idx in enumerate(selected_ranks):
                        if orig_idx < n_original_features:
                            importance_array[orig_idx] += feat_importance_for_selected[local_idx]

        return importance_array

    def predict(self, x):
        prob = self.predict_proba(x)
        label = self.category[np.argmax(prob,axis=1)]
        return label, prob


    def predict_proba(self, x):
       x_test = x.copy()
       x_test = x_test.reshape((x.shape[0],-1))
       x_set = [x_test.copy() for i in range(4)]
       x_test_proba = None
       for index in range(len(self.layers)):
           if index == len(self.layers) - 1:
               x_test_proba = self.layers[index]._predict_proba(x_set)
           else:
               x_test_proba = self.layers[index].predict_proba(x_set)
               for i in range(len(self.layers[index].estimators)):
                   self.feature_selectors[index][i].set_P(x_test_proba)
                   x_set[i] = self.feature_selectors[index][i].select_features(x_set[i])
       return x_test_proba

    def preprocess(self, x_train, y_train):
        x_train = x_train.reshape((x_train.shape[0], -1))
        category = np.unique(y_train)
        self.category = category
        n_feature = x_train.shape[1]
        n_label = len(np.unique(y_train))
        LOGGER.info("Begin to train....")
        LOGGER.info("the shape of training samples: {}".format(x_train.shape))
        LOGGER.info("use {} as training evaluation".format(self.eval_func.__name__))
        LOGGER.info("stacking: {}, save model: {}".format(self.if_stacking, self.if_save_model))
        return x_train, n_feature, n_label
