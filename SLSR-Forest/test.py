from slsr_forest import SLSRForest
from evaluation import f1_macro

import os
import time
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, matthews_corrcoef, average_precision_score

def get_config(configs):
    config = {}
    config["random_state"]=0
    config["max_layers"]=100
    config["early_stop_rounds"]=1
    config["if_stacking"]=False
    config["if_save_model"]=False
    config["train_evaluation"]=f1_macro
    config["estimator_configs"]=[]
    config["n_fold"] = 5

    for i in range(len(configs)):
        config["estimator_configs"].append(configs[i])
    return config

datasets_dir = os.path.join(os.path.dirname(__file__), 'datasets')

datasets = ['Meljuso']

configs_RF = {"n_fold":5,"type":"RandomForestClassifier",
              "n_estimators":50,"max_depth":None, "n_jobs": -1}
configs_BRF = {"n_fold":5,"type":"BalancedRandomForestClassifier",
               "n_estimators":50,"max_depth":None, "n_jobs": -1}

for cell_line in datasets:
    x = np.load(os.path.join(datasets_dir, f'{cell_line}_X.npy'))
    y = np.load(os.path.join(datasets_dir, f'{cell_line}_y.npy'))

    print(f"\n{'='*60}")
    print(f"Dataset: {cell_line}, X={x.shape}, Y={y.shape}")
    print(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"{'='*60}")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=42)

    configs = [configs_RF.copy(), configs_RF.copy(), configs_BRF.copy(), configs_BRF.copy()]
    config = get_config(configs)
    model = SLSRForest(config)

    beginTime = time.process_time()
    model.fit(x_train, y_train)
    trainTime = time.process_time() - beginTime

    beginTime = time.process_time()
    y_pred, y_prob = model.predict(x_test)
    testTime = time.process_time() - beginTime

    n_classes = len(np.unique(y_test))

    f1_ma = f1_score(y_test, y_pred, average='macro')
    mcc = matthews_corrcoef(y_test, y_pred)

    aupr_scores = []
    for class_idx in range(n_classes):
        y_test_binary = (y_test == class_idx).astype(int)
        try:
            aupr_class = average_precision_score(y_test_binary, y_prob[:, class_idx])
        except:
            aupr_class = 0.0
        aupr_scores.append(aupr_class)
    aupr_macro = np.mean(aupr_scores) if aupr_scores else 0.0

    print(f"\nResults for {cell_line}:")
    print(f"  F1 (macro):  {f1_ma:.4f}")
    print(f"  MCC:         {mcc:.4f}")
    print(f"  AUPR (macro):{aupr_macro:.4f}")
    print(f"  Train time:  {trainTime:.2f}s")
    print(f"  Test time:   {testTime:.2f}s")
