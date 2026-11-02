import pandas as pd
from xgboost import XGBClassifier

from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score

from data_utils import (load_training_data, prepare_features)

train_data = load_training_data()

X_train, y_train = prepare_features(train_data)

groups = train_data["scenario_id"]

cv = GroupKFold(n_splits=3)

print("\n===== XGBOOST CROSS-VALIDATION SETUP ======")

print("Training row:", len(X_train))
print("Training features:", X_train.shape[1])
print("Unique scenarios:", groups.nunique())
print("CV folds:", cv.n_splits)

assert X_train.shape[1] == 30
assert groups.nunique() >= cv.n_splits

configurations = [
    {
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators" : 300,
        "min_child_weight": 3
    },
    {
        "max_depth": 8,
        "learning_rate": 0.05,
        "n_estimators" : 300,
        "min_child_weight": 1
    },
    {
        "max_depth": 6,
        "learning_rate": 0.03,
        "n_estimators" : 500,
        "min_child_weight": 1
    },
]

results = []

for config in configurations:
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train, groups),
        start=1
    ):

        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]

        X_fold_val = X_train.iloc[val_idx]
        y_fold_val = y_train.iloc[val_idx] 

        negative_count = (y_fold_train == 0).sum()
        positive_count = (y_fold_train == 1).sum()

        scale_pos_weight = negative_count / positive_count

        model = XGBClassifier(
            n_estimators=config["n_estimators"],
            learning_rate=config["learning_rate"],
            max_depth=config["max_depth"],
            min_child_weight=config["min_child_weight"],
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=2, 
            random_state=42
        )

        model.fit( X_fold_train, y_fold_train)

        probabilities = model.predict_proba(X_fold_val)[:, 1]

        ap = average_precision_score(y_fold_val, probabilities)
        
        fold_scores.append(ap)

        print(f"Config: {config} | Fold: {fold} | AP: {ap}")

    mean_ap = sum(fold_scores) / len(fold_scores)

    results.append({
        **config,
        "mean_ap": mean_ap
    }) 

results_df = pd.DataFrame(results)

print("\n====== XGBOOST CV RESULTS =====")
print(
    results_df.sort_values(
        "mean_ap",
        ascending=False
    ).to_string(index=False)
)
