import pandas as pd
from pathlib import Path

from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from data_utils import (load_training_data, prepare_features)

train_data = load_training_data()

X_train, y_train = prepare_features(train_data)

groups = train_data["scenario_id"]

cv = GroupKFold(n_splits=3)

print("\n===== RANDOM FOREST CV SETUP =====")
print("Training rows:", len(X_train))
print("Training features:", X_train.shape[1])
print("Unique scenarios:", groups.nunique())
print("Cross-validation folds:", cv.n_splits)

assert X_train.shape[1] == 30

print("Feature verification passed!")

configurations = [
    {"max_depth": 10, "min_samples_leaf": 5}, 
    {"max_depth": 12, "min_samples_leaf": 10}, 
    {"max_depth": 16, "min_samples_leaf": 5}, 
]

results = []

for config in configurations:

    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train, groups),
        start=1
    ):
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"],
            class_weight="balanced_subsample",
            n_jobs=2, 
            random_state=42
        )

        model.fit(
            X_train.iloc[train_idx],
            y_train.iloc[train_idx]
        )

        probabilities = model.predict_proba(
            X_train.iloc[val_idx]
        )[:, 1]

        ap = average_precision_score(y_train.iloc[val_idx], probabilities)
        
        fold_scores.append(ap)

        print(f"Config: {config} | Fold: {fold} | AP: {ap}")

    mean_ap = sum(fold_scores) / len(fold_scores)

    results.append({
        **config,
        "mean_ap": mean_ap
    })

results_df = pd.DataFrame(results)

print("\n====== RANDOM FOREST CV RESULTS =====")
print(
    results_df.sort_values(
        "mean_ap",
        ascending=False
    ).to_string(index=False)
)