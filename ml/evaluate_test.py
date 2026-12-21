import pandas as pd
import joblib

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from data_utils import (
    load_test_data,
    prepare_features
)

from evaluation_utils import evaluate_event_warnings

from evaluate_warning_lead_time import (
    MODEL_DIR,
    OUTPUT_DIR,
    OPERATING_THRESHOLDS,
    analyze_events,
    summarize_model
)

test_data = load_test_data()

X_test, y_test = prepare_features(test_data)

# Load saved models

logistic_model = joblib.load(
    MODEL_DIR / "logistic_tuned.joblib"
)

forest_model = joblib.load(
    MODEL_DIR / "random_forest.joblib"
)

xgboost_model = XGBClassifier()

xgboost_model.load_model(
    str(MODEL_DIR / "xgboost.json")
)

print("All models loaded successfully!")

# Generate test probabilities

model_probabilities = {
    "Logistic Regression":
        logistic_model.predict_proba(X_test)[:, 1],

    "Random Forest":
        forest_model.predict_proba(X_test)[:, 1],

    "XGBoost":
        xgboost_model.predict_proba(X_test)[:, 1],
}

print("Test predictions generated successfully!")

test_results = []
all_events = []

for model_name, probabilities in model_probabilities.items():

    threshold = OPERATING_THRESHOLDS[model_name]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Row-level evaluation

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    row_metrics = {
        "accuracy": accuracy_score(y_test, predictions),

        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),

        "average_precision": average_precision_score(
            y_test, probabilities
        ),

        "row_precision": precision_score(
            y_test, predictions, zero_division=0
        ),

        "row_recall": recall_score(
            y_test, predictions, zero_division=0
        ),

        "row_f1": f1_score(
            y_test, predictions, zero_division=0
        ),

        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }

    # Event-level evaluation

    event_metrics = evaluate_event_warnings(
        test_data,
        probabilities,
        threshold
    )

    # Warning lead-time evaluation

    events = analyze_events(
        test_data,
        probabilities,
        threshold,
        model_name
    )

    warning_metrics = summarize_model(
        events,
        threshold
    )

    # Verify consistency

    assert (
        warning_metrics["detected"]
        == event_metrics["detected_handovers"]
    )

    assert (
        warning_metrics["missed"]
        == event_metrics["missed_handovers"]
    )

    assert (
        warning_metrics["strict_detected"]
        <= warning_metrics["detected"]
    )

    test_results.append({
        **row_metrics,
        **event_metrics,
        **warning_metrics
    })

    all_events.append(events)

test_results_df = pd.DataFrame(test_results)

print("\n===== FINAL TEST ROW-LEVEL PERFORMANCE =====")

row_columns = [
    "model",
    "threshold",
    "accuracy",
    "balanced_accuracy",
    "average_precision",
    "row_precision",
    "row_recall",
    "row_f1"
]

print(
    test_results_df[row_columns].to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\n===== FINAL TEST EVENT-LEVEL PERFORMANCE =====")

event_columns = [
    "model",
    "detected_handovers",
    "missed_handovers",
    "event_recall",
    "useful_alarm_episodes",
    "false_alarm_episodes",
    "episode_precision"
]

print(
    test_results_df[event_columns].to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\n===== FINAL TEST INDEPENDENT WARNINGS =====")

warning_columns = [
    "model",
    "strict_detected",
    "strict_missed",
    "strict_no_prior_samples",
    "strict_event_recall",
    "strict_mean_first_lead_s",
    "strict_median_first_lead_s",
    "strict_fresh_warning_rate"
]

print(
    test_results_df[warning_columns].to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

print("\n===== FINAL TEST EARLY WARNING COVERAGE =====")

coverage_columns = [
    "model",
    "strict_coverage_at_least_0_2s",
    "strict_coverage_at_least_0_4s",
    "strict_coverage_at_least_0_6s",
    "strict_coverage_at_least_0_8s"
]

print(
    test_results_df[coverage_columns].to_string(
        index=False,
        float_format=lambda value: f"{value:.6f}"
    )
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

summary_path = OUTPUT_DIR / "test_model_comparison.csv"

events_path = OUTPUT_DIR / "test_warning_lead_time_events.csv"

test_results_df.to_csv(
    summary_path,
    index=False
)

test_events_df = pd.concat(
    all_events,
    ignore_index=True
)

test_events_df.to_csv(
    events_path,
    index=False
)

print("\n===== FINAL TEST REPORTS SAVED =====")

print(summary_path)
print(events_path)
