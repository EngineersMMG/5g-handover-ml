import pandas as pd
from xgboost import XGBClassifier
import numpy as np

from sklearn.metrics import confusion_matrix
from sklearn.metrics import average_precision_score
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.inspection import permutation_importance

data = pd.read_csv("data/processed/feature-dataset.csv")
train_scenarios = pd.read_csv("data/splits/train_scenarios.csv")["scenario_id"]
validation_scenarios = pd.read_csv("data/splits/validation_scenarios.csv")["scenario_id"]

train_data = data[data["scenario_id"].isin(train_scenarios)].copy()
validation_data = data[data["scenario_id"].isin(validation_scenarios)].copy()

print("Train rows:", len(train_data))
print("Validation rows:", len(validation_data))

target = "handover_next_1s"

metadata_columns=["scenario_id", "run_id", "repeat_id", "time_s", "handover_event", target]

X_train = train_data.drop(columns=metadata_columns)
y_train = train_data[target]

X_validation = validation_data.drop(columns=metadata_columns)
y_validation = validation_data[target]

print("X train shape:", X_train.shape)
print("y train shape:", y_train.shape)
print("X validation shape:", X_validation.shape)
print("y validation shape:", y_validation.shape)

print("\n======== XGBOOST FEATURE CHECK =========")
print("Training features:", X_train.shape[1])
print("Validation features:", X_validation.shape[1])

assert X_train.shape[1] == 30
assert X_train.columns.equals(X_validation.columns)

assert set(train_data["scenario_id"]).isdisjoint(
    set(validation_data["scenario_id"])
)

print("Feature and scenario checks passed!")

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()
scale_pos_weight = negative_count / positive_count
print("Negative samples:", negative_count)
print("Positive samples:", positive_count)
print("scale_pos_weight:", scale_pos_weight)

model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    min_child_weight=1,
    objective="binary:logistic",
    eval_metric="aucpr",
    tree_method="hist",
    n_jobs=2,
    random_state=42
)
print(model)

print("Training XGBoost...")
model.fit(X_train, y_train)
print("Training complete.")

y_pred = model.predict(X_validation)
y_prob = model.predict_proba(X_validation)[:, 1]

print(y_pred[:10])
print(y_prob[:10])

cm = confusion_matrix(y_validation, y_pred)
print(cm)

average_precision = average_precision_score(y_validation, y_prob)
print("Average Precision:", average_precision)

precisions, recalls, thresholds = precision_recall_curve(
    y_validation,
    y_prob
)

f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
print("F1 scores:", f1_scores)

best_index = np.argmax(f1_scores)

best_threshold = thresholds[best_index]

print("Best threshold:", best_threshold)
print("Best F1:", f1_scores[best_index])
print("Precision at best threshold:", precisions[best_index])
print("Recall at best threshold:", recalls[best_index])

y_pred_tuned = (y_prob >= best_threshold).astype(int)

cm_tuned = confusion_matrix(y_validation, y_pred_tuned)
print(cm)
print(cm_tuned)

print(
    "Tuned precision:", 
    precision_score(y_validation, y_pred_tuned)
)
print(
    "Tuned recall:", 
    recall_score(y_validation, y_pred_tuned)
)
print(
    "Tuned F1:", 
    f1_score(y_validation, y_pred_tuned)
)
print(
    "Default accuracy:",
    accuracy_score(y_validation, y_pred)
)
print(
    "Tuned accuracy:",
    accuracy_score(y_validation, y_pred_tuned)
)

feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": model.feature_importances_
})
feature_importance = feature_importance.sort_values(
    "importance",
    ascending=False
)
print(feature_importance.head(10))


#sample_indices = X_validation.sample(n=30000, random_state=42).index

#X_perm = X_validation.loc[sample_indices]
#y_perm = y_validation.loc[sample_indices]
#print("Permutation sample", X_perm.shape)
#print("Target sample", y_perm.shape)

#perm_result = permutation_importance(
#    model,
#    X_perm,
#    y_perm,
#    scoring="average_precision",
#    n_repeats=3,
#    random_state=42,
#    n_jobs=-1
#)

#perm_importance = pd.DataFrame({
#    "feature": X_perm.columns,
#    "importance_mean": perm_result.importances_mean,
#    "importance_std": perm_result.importances_std
#})
#perm_importance = perm_importance.sort_values(
#    "importance_mean",
#    ascending=False
#)
#print(perm_importance.head(10))

#X_train_ablation = X_train.drop(columns=["serving_cell_is_2"])
#X_validation_ablation = X_validation.drop(columns=["serving_cell_is_2"])
#print(X_train_ablation.shape)
#print(X_validation_ablation.shape)

#model_ablation = XGBClassifier(
#    n_estimators=300,
#    learning_rate=0.05,
#    max_depth=6,
#    subsample=0.8,
#    colsample_bytree=0.8,
#    scale_pos_weight=scale_pos_weight,
#    objective="binary:logistic",
#    eval_metric="aucpr",
#    tree_method="hist",
#    n_jobs=-1,
#    random_state=42
#)
#print("Training ablation XGBoost...")
#model_ablation.fit(X_train_ablation, y_train, eval_set=[(X_validation_ablation, y_validation)], verbose=50)
#print("Training complete.")

#y_prob_ablation = model_ablation.predict_proba(X_validation_ablation)[:, 1]
#ap_ablation = average_precision_score(y_validation, y_prob_ablation)
#print("Original AP:", average_precision)
#print("Ablation AP:", ap_ablation)

#precisions_ablation, recalls_ablation, thresholds_ablation = precision_recall_curve(
#    y_validation,
#    y_prob_ablation
#)

#f1_scores_ablation = (
#    2 
#    * precisions_ablation[:-1] 
#    * recalls_ablation[:-1] 
#    / (
#        precisions_ablation[:-1]
#        + recalls_ablation[:-1] 
#        + 1e-12
#    )
#)
#print("F1 scores ablation:", f1_scores_ablation)

#best_index_ablation = np.argmax(f1_scores_ablation)

#best_threshold_ablation = thresholds_ablation[best_index_ablation]

#print("Ablation best threshold:", best_threshold_ablation)
#print("Ablation best F1:", f1_scores_ablation[best_index_ablation])
#print("Ablation precision:", precisions_ablation[best_index_ablation])
#print("Ablation recall:", recalls_ablation[best_index_ablation])

#y_pred_ablation_tuned = (
#    y_prob_ablation >= best_threshold_ablation
#).astype(int)
#print("Verified ablation F1:",
#f1_score(y_validation,y_pred_ablation_tuned))


# XGBOOST EVENT-LEVEL AND ALARM EVALUATION

validation_data["handover_probability"] = y_prob

def evaluation_threshold(validation_data, threshold):

    validation_data["prediction"] = (
        validation_data["handover_probability"] >= threshold
    ).astype(int)

    detected = 0
    useful = 0 
    false = 0 

    total_events = int(validation_data["handover_event"].sum())

    for run_id, run_data in validation_data.groupby("run_id"):

        run_data = run_data.sort_values("time_s")

        handover_times = run_data.loc[
            run_data["handover_event"] == 1,
            "time_s"
        ].to_numpy()

        # A. Detect handovers using the preceding 1-second window
        for ho_time in handover_times:

            prior_window = run_data[
                (run_data["time_s"] >= ho_time - 1.0)
                &
                (run_data["time_s"] < ho_time)
            ]

            if (prior_window["prediction"] == 1).any():
                detected += 1
            
        # B. Count contiguous alarm episodes once per run
        alarms = run_data["prediction"] == 1

        episode_ids = alarms.ne(
            alarms.shift(fill_value=False)
        ).cumsum()

        for _, episode in run_data.loc[alarms].groupby(episode_ids[alarms]):

            start_time = episode["time_s"].iloc[0]
            end_time = episode["time_s"].iloc[-1]

            is_useful = np.any(
                (start_time < handover_times)
                &
                (handover_times <= end_time + 1.0)
            )

            if is_useful:
                useful += 1
            else:
                false += 1
    
    missed = total_events - detected
    total_episodes = useful + false

    event_recall = (
        detected / total_events if total_events > 0 else 0.0 
    )

    episode_precision = (
        useful / total_episodes if total_episodes > 0 else 0.0 
    )

    positive_rows = int(validation_data["prediction"].sum())
    
    assert 0 <= detected <= total_events
    assert total_episodes <= positive_rows

    return {
        "threshold": threshold,
        "event_recall": event_recall,
        "detected_handovers": detected,
        "missed_handovers": missed,
        "useful_episodes": useful,
        "false_episodes": false,
        "total_episodes": total_episodes,
        "episode_precision": episode_precision
    }


#=======================================================
# XGBOOST THRESHOLD COMPARISON
#=======================================================

candidate_thresholds = [0.60, 0.70, 0.75, 0.78, float(best_threshold), 0.82, 0.85, 0.88, 0.90, 0.93]

threshold_results = []

for threshold in candidate_thresholds:

    result = evaluation_threshold(validation_data, threshold)

    threshold_results.append(result)

    print(
        f"Threshold: {threshold:.6f} | "
        f"Event recall: {result['event_recall']:.4%} | "
        f"False episodes: {result['false_episodes']} | "
        f"Episode precision: {result['episode_precision']:.4%}"
    )

threshold_results_df = pd.DataFrame(threshold_results)

assert len(threshold_results_df) == len(candidate_thresholds)

print("\n======= XGBOOST THRESHOLD COMPARISON ======")
print(
    threshold_results_df.to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}" 
    )
)

#=======================================================
# SELECT VALIDATION OPERATING THRESHOLD
#=======================================================

eligible_thresholds = threshold_results_df[
    threshold_results_df["event_recall"] >= 0.995
].copy()

print("\n=========== XGBOOST THRESHOLD SELECTION ========")

if eligible_thresholds.empty:

    print(
        "No tested threshold satisfies "
        "the 99.5% event-recall requirement"
    )

else:

    eligible_thresholds = eligible_thresholds.sort_values(
        by=["false_episodes", "episode_precision"],
        ascending=[True, False]
    )

    selected = eligible_thresholds.iloc[0]

    print(f"Selected threshold: {selected['threshold']:.6f}")
    print(f"Event recall: {selected['event_recall']:.4%}")
    print(f"Episode precision: {selected['episode_precision']:.4%}")
    print(f"Detected handovers: {int(selected['detected_handovers'])}")
    print(f"Missed handovers: {int(selected['missed_handovers'])}")
    print(f"Useful episodes: {int(selected['useful_episodes'])}")
    print(f"False episodes: {int(selected['false_episodes'])}")