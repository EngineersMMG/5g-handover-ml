
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

from data_utils import (
    load_train_validation_data,
    prepare_features,
)

from evaluation_utils import evaluate_event_warnings


# ============================================================
# 1. LOAD DATA USING SHARED UTILITIES
# ============================================================

train_data, validation_data = load_train_validation_data()

X_train, y_train = prepare_features(train_data)
X_validation, y_validation = prepare_features(validation_data)

print("\n===== RANDOM FOREST DATASET =====")

print("Training rows:", len(train_data))
print("Validation rows:", len(validation_data))

print(
    "Training scenarios:",
    train_data["scenario_id"].nunique()
)

print(
    "Validation scenarios:",
    validation_data["scenario_id"].nunique()
)

print("Training features:", X_train.shape[1])
print("Validation features:", X_validation.shape[1])

assert X_train.shape[1] == 30
assert X_train.columns.equals(X_validation.columns)

assert set(train_data["scenario_id"]).isdisjoint(
    set(validation_data["scenario_id"])
)

print("Data and feature checks passed!")


# ============================================================
# 2. TRAIN TUNED RANDOM FOREST
# ============================================================

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=16,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=42,
)

print("\n===== RANDOM FOREST TRAINING =====")
print(model)

model.fit(X_train, y_train)

print("Training complete!")


# ============================================================
# 3. SAVE TRAINED MODEL
# ============================================================

model_dir = Path("models")
model_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(
    model,
    model_dir / "random_forest.joblib"
)

print("Random Forest model saved successfully!")


# ============================================================
# 4. VALIDATION PREDICTIONS
# ============================================================

y_pred_default = model.predict(X_validation)

y_prob = model.predict_proba(X_validation)[:, 1]

print("\n===== DEFAULT MODEL PERFORMANCE =====")

print(
    "Confusion matrix:\n",
    confusion_matrix(y_validation, y_pred_default)
)

print(
    "Accuracy:",
    accuracy_score(y_validation, y_pred_default)
)

print(
    "Precision:",
    precision_score(y_validation, y_pred_default)
)

print(
    "Recall:",
    recall_score(y_validation, y_pred_default)
)

print(
    "F1:",
    f1_score(y_validation, y_pred_default)
)


# ============================================================
# 5. VALIDATION AVERAGE PRECISION
# ============================================================

average_precision = average_precision_score(
    y_validation,
    y_prob
)

print("\n===== AVERAGE PRECISION =====")
print(f"Average Precision: {average_precision:.6f}")


# ============================================================
# 6. BEST ROW-LEVEL F1 THRESHOLD
# ============================================================

precisions, recalls, thresholds = precision_recall_curve(
    y_validation,
    y_prob
)

f1_scores = (
    2 * precisions[:-1] * recalls[:-1]
    /
    (precisions[:-1] + recalls[:-1] + 1e-12)
)

best_index = int(np.argmax(f1_scores))

best_threshold = float(thresholds[best_index])

y_pred_tuned = (
    y_prob >= best_threshold
).astype(int)

print("\n===== BEST ROW-LEVEL F1 THRESHOLD =====")

print(f"Best threshold: {best_threshold:.6f}")
print(f"Best F1: {f1_scores[best_index]:.6f}")

print(
    f"Precision: "
    f"{precision_score(y_validation, y_pred_tuned):.6f}"
)

print(
    f"Recall: "
    f"{recall_score(y_validation, y_pred_tuned):.6f}"
)

print(
    f"F1: "
    f"{f1_score(y_validation, y_pred_tuned):.6f}"
)

print(
    f"Accuracy: "
    f"{accuracy_score(y_validation, y_pred_tuned):.6f}"
)

print(
    "Confusion matrix:\n",
    confusion_matrix(y_validation, y_pred_tuned)
)


# ============================================================
# 7. FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    "importance",
    ascending=False
)

print("\n===== TOP 10 IMPORTANT FEATURES =====")

print(
    feature_importance.head(10).to_string(index=False)
)


# ============================================================
# 8. EVALUATE BEST-F1 THRESHOLD AT EVENT LEVEL
# ============================================================

best_f1_event_result = evaluate_event_warnings(
    validation_data,
    y_prob,
    best_threshold
)

print("\n===== RANDOM FOREST EVENT DETECTION =====")

print(
    "Detected handovers:",
    best_f1_event_result["detected_handovers"]
)

print(
    "Missed handovers:",
    best_f1_event_result["missed_handovers"]
)

print(
    f"Event recall: "
    f"{best_f1_event_result['event_recall']:.4%}"
)

print("\n===== RANDOM FOREST ALARM ANALYSIS =====")

print(
    "Useful episodes:",
    best_f1_event_result["useful_alarm_episodes"]
)

print(
    "False alarm episodes:",
    best_f1_event_result["false_alarm_episodes"]
)

print(
    "Total episodes:",
    best_f1_event_result["total_alarm_episodes"]
)

print(
    f"Episode precision: "
    f"{best_f1_event_result['episode_precision']:.4%}"
)


# ============================================================
# 9. THRESHOLD COMPARISON
# ============================================================

candidate_thresholds = [
    0.680,
    0.682,
    0.684,
    0.686,
    0.688,
    0.690,
    0.695,
    0.700,
]

threshold_results = []

print("\n===== EVALUATING CANDIDATE THRESHOLDS =====")

for threshold in candidate_thresholds:

    result = evaluate_event_warnings(
        validation_data,
        y_prob,
        threshold
    )

    threshold_results.append(result)

    print(
        f"Threshold: {threshold:.6f} | "
        f"Event recall: {result['event_recall']:.4%} | "
        f"False episodes: {result['false_alarm_episodes']} | "
        f"Episode precision: {result['episode_precision']:.4%}"
    )


# ============================================================
# 10. DISPLAY THRESHOLD COMPARISON
# ============================================================

threshold_results_df = pd.DataFrame(threshold_results)

assert len(threshold_results_df) == len(candidate_thresholds)

print("\n===== RANDOM FOREST THRESHOLD COMPARISON =====")

print(
    threshold_results_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)


# ============================================================
# 11. SELECT VALIDATION OPERATING THRESHOLD
# ============================================================

# Our validation requirement:
# Event recall >= 99.5%
# Minimize false alarm episodes among eligible thresholds.

eligible_thresholds = threshold_results_df[
    threshold_results_df["event_recall"] >= 0.995
].copy()

print("\n===== RANDOM FOREST THRESHOLD SELECTION =====")

if eligible_thresholds.empty:

    selected_threshold = None

    print(
        "No candidate threshold satisfies "
        "the 99.5% event-recall requirement."
    )

else:

    eligible_thresholds = eligible_thresholds.sort_values(
        by=[
            "false_alarm_episodes",
            "episode_precision"
        ],
        ascending=[True, False]
    )

    selected = eligible_thresholds.iloc[0]

    selected_threshold = float(selected["threshold"])

    print(
        f"Selected threshold: {selected_threshold:.6f}"
    )

    print(
        f"Event recall: {selected['event_recall']:.4%}"
    )

    print(
        f"Episode precision: "
        f"{selected['episode_precision']:.4%}"
    )

    print(
        "Detected handovers:",
        int(selected["detected_handovers"])
    )

    print(
        "Missed handovers:",
        int(selected["missed_handovers"])
    )

    print(
        "Useful alarm episodes:",
        int(selected["useful_alarm_episodes"])
    )

    print(
        "False alarm episodes:",
        int(selected["false_alarm_episodes"])
    )

    total_handovers = int(
        validation_data["handover_event"].sum()
    )

    assert (
        int(selected["detected_handovers"])
        + int(selected["missed_handovers"])
        == total_handovers
    )


# ============================================================
# 12. FINAL RANDOM FOREST SUMMARY
# ============================================================

print("\n========== RANDOM FOREST SUMMARY ==========")

print("Trees:", model.n_estimators)
print("Maximum depth:", model.max_depth)
print("Minimum samples per leaf:", model.min_samples_leaf)

print(
    f"Average Precision: {average_precision:.6f}"
)

print(
    f"Best row-F1 threshold: {best_threshold:.6f}"
)

print(
    f"Row precision at best F1: "
    f"{precision_score(y_validation, y_pred_tuned):.4%}"
)

print(
    f"Row recall at best F1: "
    f"{recall_score(y_validation, y_pred_tuned):.4%}"
)

print(
    f"Row F1: "
    f"{f1_score(y_validation, y_pred_tuned):.6f}"
)

if selected_threshold is not None:

    print(
        f"Selected event threshold: "
        f"{selected_threshold:.6f}"
    )

else:

    print("Selected event threshold: None")

print("===========================================")