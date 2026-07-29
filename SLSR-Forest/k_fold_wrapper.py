from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from imblearn.ensemble import BalancedRandomForestClassifier

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

from myimblearn.over_sampling import SMOTE
from collections import Counter

from logger import get_logger

LOGGER_2 = get_logger("KFoldWrapper")

class KFoldWrapper(object):

    def __init__(self, layer_id, index, config, random_state):
        self.config = config
        self.name = "layer_{}, estimstor_{}, {}".format(layer_id, index, self.config["type"])
        if random_state is not None:
            self.random_state = (random_state + hash(self.name)) % 1000000007
        else:
            self.random_state = None
        self.n_fold = self.config["n_fold"]
        self.estimators = [None for i in range(self.config["n_fold"])]
        self.config.pop("n_fold")
        self.estimator_class = globals()[self.config["type"]]
        self.config.pop("type")

    def _init_estimator(self):
        estimator_args = self.config
        est_args = estimator_args.copy()
        return self.estimator_class(**est_args)

    def fit(self, x, y, train_ids, val_ids, Z, fs):
        alpha = 1.1

        unique_classes = np.unique(y)
        C = len(unique_classes)

        y_probas = np.zeros((x.shape[0], C))

        for k in range(self.n_fold):
            est = self._init_estimator()
            train_id = train_ids[k]
            val_id = val_ids[k]
            y_train = y[train_id]

            if fs is not None:
                x_train = fs.select_features(x[train_id], train_id)
                x_val = fs.select_features(x[val_id], val_id)
            else:
                x_train = x[train_id]
                x_val = x[val_id]

            if Z is not None:
                class_counts = Counter(y_train)
                print(f"  Fold {k}: Class distribution before SMOTE: {dict(class_counts)}")

                if C == 2:
                    c_max = max(class_counts, key=class_counts.get)
                    minority_class = min(class_counts, key=class_counts.get)

                    majority_count = class_counts[c_max]
                    minority_count = class_counts[minority_class]

                    if minority_count > 0:
                        target_minority_samples = int(minority_count * alpha)

                        sampling_strategy = {minority_class: target_minority_samples}

                        sampler = SMOTE(sampling_strategy=sampling_strategy,
                                       random_state=self.random_state if hasattr(self, 'random_state') else 0)

                        x_train, y_train = sampler.fit_resample(x_train, y_train, Z[train_id])

                        new_counts = Counter(y_train)
                        print(f"    After SMOTE: {dict(new_counts)}")
                    else:
                        print(f"    Warning: Minority class has 0 samples, skipping SMOTE")

                elif C > 2:
                    sampling_strategy_dict = {}
                    c_max = max(class_counts, key=class_counts.get)

                    for class_label, count in class_counts.items():
                        if class_label == c_max:
                            continue
                        target_samples = int(count * alpha)
                        sampling_strategy_dict[class_label] = target_samples

                    print(f"    Multi-class classification ({C} classes)")
                    print(f"    Oversample ratio: {alpha:.1f}x for all classes")
                    print(f"    Target samples: {sampling_strategy_dict}")

                    sampler = SMOTE(sampling_strategy=sampling_strategy_dict,
                                   random_state=self.random_state if hasattr(self, 'random_state') else 0)

                    x_train, y_train = sampler.fit_resample(x_train, y_train, Z[train_id])

                    new_counts = Counter(y_train)
                    print(f"    After SMOTE: {dict(new_counts)}")

                else:
                    print(f"    Warning: Only 1 class present, skipping SMOTE")

            est.fit(x_train, y_train)

            y_proba = est.predict_proba(x_val)
            y_pred = est.predict(x_val)

            acc = accuracy_score(y[val_id], y_pred)
            f1 = f1_score(y[val_id], y_pred, average="macro")

            LOGGER_2.info(f"{self.name}, n_fold_{k}, Accuracy={acc:.4f}, f1_score={f1:.4f}")

            y_probas[val_id] += y_proba
            self.estimators[k] = est

        final_predictions = np.argmax(y_probas, axis=1)
        final_acc = accuracy_score(y, final_predictions)
        final_f1 = f1_score(y, final_predictions, average="macro")

        LOGGER_2.info(f"{self.name}, wrapper, Accuracy={final_acc:.4f}, f1_score={final_f1:.4f}")
        LOGGER_2.info("----------")

        return y_probas

    def predict_proba(self, x_test):
        proba = None
        for est in self.estimators:
            if proba is None:
                proba = est.predict_proba(x_test)
            else:
                proba += est.predict_proba(x_test)
        proba /= self.n_fold
        return proba
